#include "bench.hpp"
#include "bench_gpu_common.cuh"
#include "gemma4_vit/gemma4_vit.hpp"
#include "l2_flush.hpp"
#include "unified_embedder/unified_embedder.hpp"
#include "warp.h"
#include "warp/attn/attn.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/pdl_state.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/vmm_moe_arena.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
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
using bench_detail::open_bench_warp;
using bench_detail::OpenedBenchWarp;
using bench_detail::ScopedCpuPin;
using bench_detail::ScopedCudaEvent;
using bench_detail::ScopedCudaStream;
using bench_detail::ScopedDeviceMem;
using bench_detail::warp_check;

constexpr std::string_view kSuiteName = "vision";
constexpr std::string_view kUnifiedSuiteName = "unified_embedder";

constexpr size_t kBorrowPages = 180U;
constexpr size_t kBorrowMoeTargetPages = 200U;
constexpr size_t kBorrowMoeMinPages = kBorrowMoeTargetPages - kBorrowPages;
constexpr size_t kBorrowSlabPages = 8U;
constexpr uint64_t kBorrowMoeBlobStrideBytes = 3ULL * kMiB;
constexpr uint32_t kBorrowMoeNumExperts = 140U;
constexpr auto kVmmWarmupMinDuration = std::chrono::milliseconds(100);

constexpr int kVitEmbed = 1152;
constexpr int kVitHeads = 16;
constexpr int kVitHdReal = 72;
constexpr int kVitHdPad = 80;
constexpr int kVitFfn = 4304;
constexpr int kVitOutDim = 2816;
constexpr int kVitNumLayers = 27;
constexpr int kVitPatchSize = 16;
constexpr int kVitPoolKernel = 3;
constexpr size_t kCublasWorkspaceBytes = 32ULL * kMiB;

constexpr int kSwaHeads = 16;
constexpr int kSwaKvHeads = 8;
constexpr int kSwaHd = 256;
constexpr int kSwaWindow = 1024;
constexpr int kSwaQ = 512;
constexpr int kSwaSpanStart = 120;
constexpr int kSwaSpanEnd = 400;

[[nodiscard]] VmmStreamHandle to_vmm_stream(cudaStream_t s) noexcept {
    return reinterpret_cast<VmmStreamHandle>(s);
}

template <typename T> [[nodiscard]] T* vmm_ptr(VmmDevicePtr va) noexcept {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<T*>(static_cast<uintptr_t>(va));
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

[[nodiscard]] std::optional<double> compute_mfu_pct(double flops, double p50_ms,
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

class ScopedEncoderCallbacks {
  public:
    ScopedEncoderCallbacks(ScratchArena& scratch, ScratchArena::EncoderBorrowReclaimFn reclaim_cb,
                           ScratchArena::EncoderBorrowReleaseFn release_cb)
        : scratch_(scratch) {
        scratch_.set_encoder_borrow_reclaim_callback(std::move(reclaim_cb));
        scratch_.set_encoder_borrow_release_callback(std::move(release_cb));
    }

    ~ScopedEncoderCallbacks() noexcept {
        scratch_.set_encoder_borrow_reclaim_callback({});
        scratch_.set_encoder_borrow_release_callback({});
    }

    ScopedEncoderCallbacks(const ScopedEncoderCallbacks&) = delete;
    ScopedEncoderCallbacks& operator=(const ScopedEncoderCallbacks&) = delete;
    ScopedEncoderCallbacks(ScopedEncoderCallbacks&&) = delete;
    ScopedEncoderCallbacks& operator=(ScopedEncoderCallbacks&&) = delete;

  private:
    ScratchArena& scratch_;
};

__device__ __forceinline__ float hash_unit_f32_vision(uint64_t idx, uint32_t seed) noexcept {
    uint32_t x = static_cast<uint32_t>(idx) ^ (seed * 0x9E3779B9U);
    x ^= x >> 16U;
    x *= 0x7FEB352DU;
    x ^= x >> 15U;
    x *= 0x846CA68BU;
    x ^= x >> 16U;
    return static_cast<float>(x & 0x00FFFFFFU) / static_cast<float>(0x01000000U);
}

__global__ void fill_padded_hd80_bf16_kernel(__nv_bfloat16* dst, int total_rows, int n_heads,
                                             int hd_real, int hd_pad, uint32_t seed) {
    const size_t total = static_cast<size_t>(total_rows) * static_cast<size_t>(n_heads) *
                         static_cast<size_t>(hd_pad);
    const size_t tid = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < total; i += stride) {
        const int lane = static_cast<int>(i % static_cast<size_t>(hd_pad));
        dst[i] = (lane < hd_real) ? __float2bfloat16(-0.5F + hash_unit_f32_vision(i, seed))
                                  : __float2bfloat16(0.0F);
    }
}

void fill_padded_hd80_bf16(__nv_bfloat16* dst, int total_rows, int n_heads, int hd_real, int hd_pad,
                           uint32_t seed, cudaStream_t stream) {
    const size_t total = static_cast<size_t>(total_rows) * static_cast<size_t>(n_heads) *
                         static_cast<size_t>(hd_pad);
    constexpr int kThreads = 256;
    const auto blocks =
        static_cast<unsigned int>(std::min<size_t>(65535U, (total + kThreads - 1U) / kThreads));
    fill_padded_hd80_bf16_kernel<<<blocks, kThreads, 0, stream>>>(dst, total_rows, n_heads, hd_real,
                                                                  hd_pad, seed);
    cuda_check(cudaGetLastError(), "fill_padded_hd80_bf16_kernel");
}

// ---- .warp vision section metadata & layout loader ----

struct LoadedVisionSection {
    encoders::gemma4_vit::Gemma4ViTConfig vit_cfg{};
    PinnedWarpArena pinned;
    encoders::gemma4_vit::VisionWeightSource host_src{};
};

[[nodiscard]] std::pair<size_t, size_t>
require_vision_tensor(const WarpTensorIndex& index, std::string_view name, uint64_t section_bytes,
                      std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        throw BenchError(std::format("missing vision tensor '{}' in tensors.index", name));
    }
    if (desc->section != kSectionVision || desc->codec != WarpCodec::BF16) {
        throw BenchError(std::format("vision tensor '{}' expected vision/BF16", name));
    }
    if (desc->shape.size() != expected_shape.size() ||
        !std::equal(desc->shape.begin(), desc->shape.end(), expected_shape.begin())) {
        throw BenchError(std::format("vision tensor '{}' shape mismatch", name));
    }
    uint64_t end_off = 0ULL;
    if ((desc->data_offset % encoders::gemma4_vit::kVisionAlignBytes) != 0ULL ||
        !checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_bytes) {
        throw BenchError(std::format("vision tensor '{}' alignment/bounds violation", name));
    }
    return {static_cast<size_t>(desc->data_offset), static_cast<size_t>(desc->data_size)};
}

[[nodiscard]] LoadedVisionSection load_vision_section_from_warp(const OpenedBenchWarp& opened) {
    using namespace encoders::gemma4_vit;

    const SectionEntry* vision_sec = opened.file.find_section(kSectionVision);
    if (vision_sec == nullptr) {
        throw BenchError(".warp file missing required 'vision' section for --suite vision");
    }

    const std::string meta_text =
        unwrap_result(opened.file.read_section_text("meta"), "read_section_text(meta)");
    const nlohmann::json meta = nlohmann::json::parse(meta_text, nullptr, false);
    if (meta.is_discarded() || !meta.is_object() || !meta.contains("vision_config") ||
        !meta["vision_config"].is_object()) {
        throw BenchError(".warp meta missing vision_config object");
    }
    const nlohmann::json& vc = meta["vision_config"];

    LoadedVisionSection out{};
    out.vit_cfg = Gemma4ViTConfig{
        .num_layers = vc.at("num_layers").get<int>(),
        .ffn_dim = vc.at("intermediate_size").get<int>(),
        .out_dim = vc.at("vision_out_dim").get<int>(),
        .patch_size = vc.at("patch_size").get<int>(),
        .pooling_kernel_size = vc.at("pooling_kernel_size").get<int>(),
        .max_soft_tokens = vc.at("max_soft_tokens").get<int>(),
        .rope_theta = static_cast<float>(vc.at("rope_theta").get<double>()),
        .rms_norm_eps = static_cast<float>(vc.at("rms_norm_eps").get<double>()),
    };
    const int hidden = vc.at("hidden_size").get<int>();
    const int head_dim = vc.at("head_dim").get<int>();
    const size_t pos_emb_size = vc.at("position_embedding_size").get<size_t>();
    const bool fused_projections = vc.at("fused_projections").get<bool>();
    const auto layer_offsets = vc.at("layer_offsets").get<std::vector<uint64_t>>();
    const auto layer_sizes = vc.at("layer_sizes").get<std::vector<uint64_t>>();

    if (out.vit_cfg.num_layers != kVitNumLayers || hidden != kVitEmbed || head_dim != kVitHdReal ||
        out.vit_cfg.ffn_dim != kVitFfn || out.vit_cfg.out_dim != kVitOutDim ||
        out.vit_cfg.patch_size != kVitPatchSize ||
        out.vit_cfg.pooling_kernel_size != kVitPoolKernel || !fused_projections ||
        layer_offsets.size() != static_cast<size_t>(kVitNumLayers) ||
        layer_sizes.size() != static_cast<size_t>(kVitNumLayers)) {
        throw BenchError("vision_config geometry mismatch against 27L/1152H Gemma4ViT26b");
    }

    PinnedLoadOptions pin_opts{};
    pin_opts.register_mode = HostRegisterMode::Portable;
    out.pinned =
        unwrap_result(PinnedWarpLoader::load_section(opened.file, kSectionVision, pin_opts),
                      "PinnedWarpLoader::load_section(vision)");

    const uint64_t sec_bytes = vision_sec->size;
    const auto e = static_cast<uint64_t>(hidden);
    const auto ffn = static_cast<uint64_t>(out.vit_cfg.ffn_dim);
    const auto out_dim = static_cast<uint64_t>(out.vit_cfg.out_dim);
    const auto hd = static_cast<uint64_t>(head_dim);
    const auto patch_dim = 3ULL * static_cast<uint64_t>(out.vit_cfg.patch_size) *
                           static_cast<uint64_t>(out.vit_cfg.patch_size);

    const std::array<uint64_t, 2U> input_shape{e, patch_dim};
    const std::array<uint64_t, 3U> pos_shape{2ULL, static_cast<uint64_t>(pos_emb_size), e};
    const std::array<uint64_t, 1U> e_shape{e};
    const std::array<uint64_t, 1U> hd_shape{hd};
    const std::array<uint64_t, 2U> proj_shape{out_dim, e};

    const auto in_proj =
        require_vision_tensor(opened.index, "model.vision_tower.patch_embedder.input_proj.weight",
                              sec_bytes, input_shape);
    const auto pos_emb = require_vision_tensor(
        opened.index, "model.vision_tower.patch_embedder.position_embedding_table", sec_bytes,
        pos_shape);
    const auto std_b =
        require_vision_tensor(opened.index, "model.vision_tower.std_bias", sec_bytes, e_shape);
    const auto std_s =
        require_vision_tensor(opened.index, "model.vision_tower.std_scale", sec_bytes, e_shape);
    const auto emb_proj = require_vision_tensor(
        opened.index, "model.embed_vision.embedding_projection.weight", sec_bytes, proj_shape);

    VisionWeightSource src{};
    src.is_vram_resident = false;
    src.host_base = out.pinned.data();
    src.host_total_bytes = out.pinned.size();
    const auto reg_ranges = out.pinned.registered_ranges();
    src.pinned_ranges.reserve(reg_ranges.size());
    for (const auto r : reg_ranges) {
        src.pinned_ranges.push_back(PinnedRangeSpan{.base = r.data(), .size = r.size()});
    }
    src.non_layer = VisionNonLayerOffsets{
        .input_proj = in_proj.first,
        .input_proj_bytes = in_proj.second,
        .position_embedding_table = pos_emb.first,
        .position_embedding_size = pos_emb_size,
        .std_bias = std_b.first,
        .std_scale = std_s.first,
        .embed_vision_proj = emb_proj.first,
        .embed_vision_proj_bytes = emb_proj.second,
    };

    const std::array<uint64_t, 2U> ee_shape{e, e};
    const std::array<uint64_t, 2U> qkv_shape{3ULL * e, e};
    const std::array<uint64_t, 2U> gu_shape{2ULL * ffn, e};
    const std::array<uint64_t, 2U> e_ffn_shape{e, ffn};

    src.layers.reserve(static_cast<size_t>(kVitNumLayers));
    for (int l = 0; l < kVitNumLayers; ++l) {
        const uint64_t l_off = layer_offsets[static_cast<size_t>(l)];
        const uint64_t l_sz = layer_sizes[static_cast<size_t>(l)];
        src.layers.push_back(EncoderLayerBlob{
            .byte_offset = static_cast<size_t>(l_off),
            .byte_size = static_cast<size_t>(l_sz),
        });
        const std::string p = std::format("model.vision_tower.encoder.layers.{}.", l);
        auto check_rel = [&](std::string_view suffix, std::span<const uint64_t> shape,
                             size_t& slot_off) {
            const auto [abs_off, sz] =
                require_vision_tensor(opened.index, p + std::string(suffix), sec_bytes, shape);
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
        check_rel("mlp.gate_up_proj.weight", gu_shape, lo.gate_up_proj);
        check_rel("self_attn.o_proj.weight", ee_shape, lo.o_proj);
        check_rel("post_attention_layernorm.weight", e_shape, lo.post_attention_layernorm);
        check_rel("pre_feedforward_layernorm.weight", e_shape, lo.pre_feedforward_layernorm);
        check_rel("mlp.down_proj.weight", e_ffn_shape, lo.down_proj);
        check_rel("post_feedforward_layernorm.weight", e_shape, lo.post_feedforward_layernorm);
    }

    out.host_src = std::move(src);
    return out;
}

// ---- Section 1: EncoderRegion 180-page VMM borrow/unmap/restore ----

void benchmark_encoder_region_borrow_and_restore(const GpuBenchContext& ctx,
                                                 const VisionBenchOptions& options,
                                                 std::vector<BenchCase>& cases_out) {
    const VmmDriverOps ops =
        unwrap_vmm(make_cuda_vmm_driver_ops(options.device_index), "make_cuda_vmm_driver_ops");
    const ScopedCudaStream compute_stream;

    // Exact tight reservoir: 1 Zero-Page + 8 slab pages + 200 VA_MoE pages -> 0 spare pages,
    // forcing a full 180-page VA_MoE retract on acquire and 180-page expand_tail_pages on drop.
    constexpr uint64_t kMaxPages = kBorrowSlabPages + kBorrowMoeTargetPages + 1ULL;
    const std::unique_ptr<PhysicalPageReservoir> reservoir =
        unwrap_vmm(PhysicalPageReservoir::create(
                       ops,
                       PhysicalPageReservoirConfig{
                           .max_pages = kMaxPages,
                           .desktop_reserve_bytes = ctx.probe_res.desktop_reserve_bytes,
                           .pinned_mmu_vram_bytes_provider = {},
                           .init_stream = to_vmm_stream(compute_stream.stream),
                       }),
                   "PhysicalPageReservoir::create(borrow)");

    StreamQuiescer quiescer(ops);
    const ScopedStreamRegistration reg_comp(quiescer, to_vmm_stream(compute_stream.stream));

    ScratchArena scratch =
        unwrap_vmm(ScratchArena::create(*reservoir, quiescer,
                                        ScratchArenaConfig{
                                            .slab_bytes = kBorrowSlabPages * kVmmPageBytes,
                                            .encoder_region_bytes = 256ULL * kVmmPageBytes,
                                            .persistent_bytes = 0ULL,
                                        }),
                   "ScratchArena::create(borrow)");

    MoeArenaConfig moe_cfg{};
    moe_cfg.num_layers = 1U;
    moe_cfg.num_experts = kBorrowMoeNumExperts;
    moe_cfg.blob_stride_bytes = kBorrowMoeBlobStrideBytes;
    moe_cfg.backing_mode = MoeBackingMode::HybridPinned;
    moe_cfg.min_pages = kBorrowMoeMinPages;
    moe_cfg.max_pages = kBorrowMoeTargetPages;
    moe_cfg.default_compute_stream = to_vmm_stream(compute_stream.stream);

    const std::unique_ptr<MoeArena> moe_arena =
        unwrap_vmm(MoeArena::create(*reservoir, quiescer, moe_cfg), "MoeArena::create(borrow)");
    warp_check(moe_arena->expand_tail_pages(kBorrowMoeTargetPages),
               "MoeArena::expand_tail_pages(init)");
    cuda_check(cudaStreamSynchronize(compute_stream.stream), "cudaStreamSynchronize(borrow init)");

    const ScopedEncoderCallbacks cb_guard(
        scratch,
        [&](size_t needed_pages) -> warp_status_t {
            const size_t got = moe_arena->reclaim_pages(needed_pages);
            return (got >= needed_pages) ? WARP_OK : WARP_REFUSED_CAPACITY;
        },
        [&](size_t /*released_pages*/) {
            (void)moe_arena->expand_tail_pages(kBorrowMoeTargetPages);
        });

    auto run_one_borrow_cycle = [&]() {
        ScopedEncoderBorrow borrow =
            unwrap_vmm(ScopedEncoderBorrow::acquire_auto(scratch, kBorrowPages),
                       "ScopedEncoderBorrow::acquire_auto(180p)");
        if (borrow.page_count() != kBorrowPages || scratch.encoder_mapped_pages() != kBorrowPages ||
            moe_arena->stats().mapped_pages != kBorrowMoeMinPages) {
            throw BenchError("EncoderRegion 180-page borrow invariant violated");
        }
        borrow.reset();
        if (scratch.encoder_mapped_pages() != 0U ||
            moe_arena->stats().mapped_pages != kBorrowMoeTargetPages) {
            throw BenchError("EncoderRegion post-drop restoration left residual pages");
        }
    };

    const ScopedCpuPin cpu_pin(ctx.probe_res);
    BenchSampleWindow window(ctx);
    const auto warmup_deadline = std::chrono::steady_clock::now() + kVmmWarmupMinDuration;
    for (int i = 0; i < options.warmup || std::chrono::steady_clock::now() < warmup_deadline; ++i) {
        run_one_borrow_cycle();
    }

    PinnedHostMemory::global().reset_peak();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(options.iters));
    for (int i = 0; i < options.iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        run_one_borrow_cycle();
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        if (i == 0 || (i + 1) == options.iters) {
            window.sample_peak();
        }
    }
    const double pinned_mib =
        static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;
    BenchCase bc = make_l1_bench_case(kSuiteName, "encoder_region_borrow_unmap_180p",
                                      "encoder_region_borrow_unmap_180p", "us", "lower_is_better",
                                      compute_stats(samples), window.finish());
    bc.pinned_ram_peak_mib = pinned_mib;
    bc.extras.emplace("borrowed_pages", static_cast<uint64_t>(kBorrowPages));
    bc.extras.emplace("residual_pages", static_cast<uint64_t>(scratch.encoder_mapped_pages()));
    cases_out.push_back(std::move(bc));
}

// ---- Section 2: Non-Paged HD=72->80 Bidirectional Varlen FA2 (UnpadStoreEpilogue<80, 72>) ----

struct NonPagedShapeSpec {
    const char* tag;
    std::vector<int32_t> cu_seqlens;
    bool flush_l2;
};

void benchmark_fa2_nonpaged_hd80(const GpuBenchContext& ctx, const ProberRoofline& roofline,
                                 const VisionBenchOptions& options,
                                 std::vector<BenchCase>& cases_out) {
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

    const attn::AttnNonPagedConfig cfg{
        .n_head = kVitHeads,
        .n_kv = kVitHeads,
        .head_dim = kVitHdPad,
        .attn_scale = 1.0F,
        .mask = attn::AttnNonPagedMask::BidirectionalVarlen,
    };
    warp_check(attn::attn_nonpaged_prepare(cfg), "attn_nonpaged_prepare(hd80)");

    constexpr int kMaxRows = 4 * 2520;
    const size_t pad_elems = static_cast<size_t>(kMaxRows) * kVitHeads * kVitHdPad;
    const size_t unpad_elems = static_cast<size_t>(kMaxRows) * kVitHeads * kVitHdReal;

    const ScopedDeviceMem q_buf(pad_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem k_buf(pad_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem v_buf(pad_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem out_unpad(unpad_elems * sizeof(__nv_bfloat16));

    fill_padded_hd80_bf16(static_cast<__nv_bfloat16*>(q_buf.ptr), kMaxRows, kVitHeads, kVitHdReal,
                          kVitHdPad, 101U, stream.stream);
    fill_padded_hd80_bf16(static_cast<__nv_bfloat16*>(k_buf.ptr), kMaxRows, kVitHeads, kVitHdReal,
                          kVitHdPad, 102U, stream.stream);
    fill_padded_hd80_bf16(static_cast<__nv_bfloat16*>(v_buf.ptr), kMaxRows, kVitHeads, kVitHdReal,
                          kVitHdPad, 103U, stream.stream);
    cuda_check(cudaMemsetAsync(out_unpad.ptr, 0, out_unpad.bytes, stream.stream),
               "memset(out_unpad)");
    cuda_check(cudaStreamSynchronize(stream.stream), "sync(fa2_hd80 init)");

    const std::array<NonPagedShapeSpec, 3> shapes{{
        {.tag = "m630", .cu_seqlens = {0, 630}, .flush_l2 = true},
        {.tag = "m2520", .cu_seqlens = {0, 2520}, .flush_l2 = false},
        {.tag = "4x2520", .cu_seqlens = {0, 2520, 5040, 7560, 10080}, .flush_l2 = false},
    }};

    for (const NonPagedShapeSpec& spec : shapes) {
        const int total_q = spec.cu_seqlens.back();
        std::vector<attn::AttnNonPagedQTileDesc> h_tiles;
        warp_check(attn::build_nonpaged_varlen_q_tiles(spec.cu_seqlens, spec.cu_seqlens, total_q,
                                                       total_q, h_tiles),
                   "build_nonpaged_varlen_q_tiles(hd80)");
        const ScopedDeviceMem d_tiles(h_tiles.size() * sizeof(attn::AttnNonPagedQTileDesc));
        cuda_check(cudaMemcpyAsync(d_tiles.ptr, h_tiles.data(), d_tiles.bytes,
                                   cudaMemcpyHostToDevice, stream.stream),
                   "cudaMemcpyAsync(hd80 tiles)");
        cuda_check(cudaStreamSynchronize(stream.stream), "sync(hd80 tiles)");

        // Hardware padded-MMA FLOPs (kVitHdPad=80); compute_vit_27l_flops uses algorithmic
        // kVitHdReal=72 for full-encoder MFU.
        const double flops = attn::attn_nonpaged_tiles_active_flops(kVitHeads, kVitHdPad, h_tiles);

        const attn::AttnNonPagedParams fused_params{
            .q = static_cast<const __nv_bfloat16*>(q_buf.ptr),
            .k = static_cast<const __nv_bfloat16*>(k_buf.ptr),
            .v = static_cast<const __nv_bfloat16*>(v_buf.ptr),
            .out = static_cast<__nv_bfloat16*>(out_unpad.ptr),
            .total_q = total_q,
            .total_k = total_q,
            .d_tiles = static_cast<const attn::AttnNonPagedQTileDesc*>(d_tiles.ptr),
            .num_q_tiles = static_cast<int>(h_tiles.size()),
            .cfg = cfg,
            .unpadded_head_dim = kVitHdReal,
        };

        CaseTelemetry tel;
        const std::vector<double> samples = measure_timed_case(
            timing, spec.flush_l2,
            [&]() {
                const PdlScope pdl_scope;
                warp_check(attn::attn_nonpaged_bf16(fused_params, stream.stream),
                           "attn_nonpaged_bf16(hd80 fused)");
            },
            tel);
        const BenchStats stats = compute_stats(samples);
        cases_out.push_back(
            make_l1_bench_case(kSuiteName, std::format("fa2_nonpaged_hd80_{}", spec.tag),
                               "fa2_nonpaged_hd80_latency", "ms", "lower_is_better", stats, tel,
                               std::nullopt, compute_mfu_pct(flops, stats.p50, roofline)));
    }
}

// ---- Section 3: Paged SWA swa_hybrid_span ----

void benchmark_swa_hybrid_span(const GpuBenchContext& ctx, const ProberRoofline& roofline,
                               const VisionBenchOptions& options,
                               std::vector<BenchCase>& cases_out) {
    const VmmDriverOps ops =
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

    const attn::AttnLayerConfig cfg{
        .n_head = kSwaHeads,
        .n_kv = kSwaKvHeads,
        .head_dim = kSwaHd,
        .window_size = kSwaWindow,
        .attn_scale = 1.0F,
        .k_eq_v = false,
        .kv_layout = attn::kDefaultSwaKvLayout,
        .sub_block_bytes = attn::kDefaultSwaSubBlockBytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = 1,
    };
    warp_check(attn::attn_prepare(cfg), "attn_prepare(swa hybrid)");

    // 512 tokens / 8 tok/blk = 64 blocks = 4 MiB = 2 pages (+1 Zero-Page in reservoir).
    constexpr int kNumLogicalBlocks = kSwaQ / 8;
    const std::unique_ptr<PhysicalPageReservoir> reservoir =
        unwrap_vmm(PhysicalPageReservoir::create(
                       ops,
                       PhysicalPageReservoirConfig{
                           .max_pages = 3ULL,
                           .desktop_reserve_bytes = ctx.probe_res.desktop_reserve_bytes,
                           .pinned_mmu_vram_bytes_provider = {},
                           .init_stream = to_vmm_stream(stream.stream),
                       }),
                   "PhysicalPageReservoir::create(swa)");
    StreamQuiescer quiescer(ops);
    const ScopedStreamRegistration reg(quiescer, to_vmm_stream(stream.stream));

    KvArena kv_arena = unwrap_vmm(KvArena::create(*reservoir, quiescer,
                                                  KvArenaConfig{
                                                      .va_capacity_bytes = 4ULL * kMiB,
                                                      .sub_block_bytes = cfg.sub_block_bytes,
                                                      .max_pages = std::nullopt,
                                                  }),
                                  "KvArena::create(swa)");

    std::vector<uint32_t> block_ids;
    block_ids.reserve(static_cast<size_t>(kNumLogicalBlocks) + 1U);
    for (int i = 0; i < kNumLogicalBlocks; ++i) {
        block_ids.push_back(unwrap_vmm(kv_arena.acquire_block(), "KvArena::acquire_block"));
    }
    std::mt19937 rng(2026U);
    std::shuffle(block_ids.begin(), block_ids.end(), rng);
    block_ids.push_back(kv_arena.guard_block_id());

    const ScopedDeviceMem d_bt(block_ids.size() * sizeof(uint32_t));
    warp_check(kv_arena.upload_block_table_async(
                   static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(d_bt.ptr)),
                   block_ids.size(), block_ids, to_vmm_stream(stream.stream)),
               "KvArena::upload_block_table_async");

    const VirtualArena& va = kv_arena.virtual_arena();
    const size_t elems_per_page = static_cast<size_t>(kVmmPageBytes) / sizeof(__nv_bfloat16);
    for (size_t p = 0U; p < kv_arena.total_virtual_pages(); ++p) {
        if (va.is_page_mapped(p)) {
            fill_bf16_device(vmm_ptr<__nv_bfloat16>(va.page_va(p)), elems_per_page, -0.5F, 1.0F,
                             200U + static_cast<uint32_t>(p), stream.stream);
        }
    }

    const size_t qo_elems = static_cast<size_t>(kSwaQ) * kSwaHeads * kSwaHd;
    const ScopedDeviceMem q_buf(qo_elems * sizeof(__nv_bfloat16));
    const ScopedDeviceMem out_buf(qo_elems * sizeof(__nv_bfloat16));
    fill_bf16_device(static_cast<__nv_bfloat16*>(q_buf.ptr), qo_elems, -0.5F, 1.0F, 301U,
                     stream.stream);
    cuda_check(cudaMemsetAsync(out_buf.ptr, 0, out_buf.bytes, stream.stream), "memset(swa out)");

    const attn::AttnBidirSpan h_span{.start = kSwaSpanStart, .end = kSwaSpanEnd};
    const ScopedDeviceMem d_span(sizeof(attn::AttnBidirSpan));
    cuda_check(
        cudaMemcpyAsync(d_span.ptr, &h_span, sizeof(h_span), cudaMemcpyHostToDevice, stream.stream),
        "cudaMemcpyAsync(bidir_span)");
    cuda_check(cudaStreamSynchronize(stream.stream), "sync(swa init)");

    const attn::AttnKvTableDeviceView kv_view{
        .kv_base_va = vmm_ptr<void>(kv_arena.base_va()),
        .d_block_tables = static_cast<const uint32_t*>(d_bt.ptr),
        .max_logical_blocks_per_seq = kNumLogicalBlocks + 1,
        .guard_block_id = kv_arena.guard_block_id(),
    };

    const attn::AttnPrefillParams base_512{
        .q = static_cast<const __nv_bfloat16*>(q_buf.ptr),
        .out = static_cast<__nv_bfloat16*>(out_buf.ptr),
        .q_len = kSwaQ,
        .q_offset = 0,
        .kv_len = kSwaQ,
        .seq_id = 0,
        .kv_table = kv_view,
        .cfg = cfg,
    };

    attn::AttnPrefillParams hybrid_params = base_512;
    hybrid_params.d_bidir_spans = static_cast<const attn::AttnBidirSpan*>(d_span.ptr);
    hybrid_params.num_bidir_spans = 1;

    {
        CaseTelemetry tel;
        const std::vector<double> samples = measure_timed_case(
            timing, true,
            [&]() {
                warp_check(attn::attn_prefill_paged_bf16(hybrid_params, stream.stream),
                           "attn_prefill_paged_bf16(swa_hybrid_span)");
            },
            tel);
        const BenchStats stats = compute_stats(samples);
        const double span_len = static_cast<double>(kSwaSpanEnd - kSwaSpanStart);
        const double extra_pairs = span_len * (span_len - 1.0) * 0.5;
        const double flops =
            attn::attn_active_flops(kSwaHeads, kSwaHd, kSwaQ, 0, kSwaQ, kSwaWindow) +
            (4.0 * static_cast<double>(kSwaHeads) * static_cast<double>(kSwaHd) * extra_pairs);
        cases_out.push_back(make_l1_bench_case(
            kSuiteName, "swa_hybrid_span_1img_280", "swa_prefill_latency", "ms", "lower_is_better",
            stats, tel, std::nullopt, compute_mfu_pct(flops, stats.p50, roofline)));
    }

    {
        CaseTelemetry tel;
        const std::vector<double> samples = measure_timed_case(
            timing, true,
            [&]() {
                warp_check(attn::attn_prefill_paged_bf16(base_512, stream.stream),
                           "attn_prefill_paged_bf16(swa_text_only)");
            },
            tel);
        const BenchStats stats = compute_stats(samples);
        const double flops =
            attn::attn_active_flops(kSwaHeads, kSwaHd, kSwaQ, 0, kSwaQ, kSwaWindow);
        cases_out.push_back(make_l1_bench_case(
            kSuiteName, "swa_text_only_pp512", "swa_prefill_latency", "ms", "lower_is_better",
            stats, tel, std::nullopt, compute_mfu_pct(flops, stats.p50, roofline)));
    }
}

// ---- Section 4: Full 27L Gemma4ViT + embed_vision ----

[[nodiscard]] double compute_vit_27l_flops(const encoders::gemma4_vit::Gemma4ViTConfig& cfg,
                                           int num_images, int patches_per_img) noexcept {
    const double k = static_cast<double>(num_images);
    const double m_img = static_cast<double>(patches_per_img);
    const double m_tot = k * m_img;
    const double soft_tot =
        m_tot / static_cast<double>(cfg.pooling_kernel_size * cfg.pooling_kernel_size);
    const double e = static_cast<double>(kVitEmbed);
    const double ffn = static_cast<double>(cfg.ffn_dim);
    const double out_d = static_cast<double>(cfg.out_dim);
    const double patch_k =
        3.0 * static_cast<double>(cfg.patch_size) * static_cast<double>(cfg.patch_size);

    const double patch_embed_flops = 2.0 * m_tot * e * patch_k;
    const double layer_gemm_flops = (2.0 * m_tot * (3.0 * e) * e) +   // QKV
                                    (2.0 * m_tot * e * e) +           // O
                                    (2.0 * m_tot * (2.0 * ffn) * e) + // gate_up
                                    (2.0 * m_tot * e * ffn);          // down
    const double layer_attn_flops =
        4.0 * static_cast<double>(kVitHeads) * static_cast<double>(kVitHdReal) * k * m_img * m_img;
    const double embed_vision_flops = 2.0 * soft_tot * out_d * e;
    return patch_embed_flops +
           (static_cast<double>(cfg.num_layers) * (layer_gemm_flops + layer_attn_flops)) +
           embed_vision_flops;
}

struct SyntheticRgbBatch {
    PinnedWarpArena arena;
    std::vector<encoders::gemma4_vit::VisionImageInput> images;
};

[[nodiscard]] SyntheticRgbBatch make_synthetic_rgb_batch(int num_images, int width, int height) {
    const size_t img_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3U;
    const size_t total_bytes = img_bytes * static_cast<size_t>(num_images);

    SyntheticRgbBatch batch{};
    batch.arena = unwrap_result(PinnedWarpArena::allocate_unregistered(total_bytes),
                                "PinnedWarpArena::allocate_unregistered(rgb8)");
    unwrap_result(batch.arena.register_with_cuda(HostRegisterMode::Portable),
                  "PinnedWarpArena::register_with_cuda(rgb8)");

    auto* const base = reinterpret_cast<uint8_t*>(batch.arena.data());
    batch.images.reserve(static_cast<size_t>(num_images));
    for (int i = 0; i < num_images; ++i) {
        uint8_t* const ptr = base + (static_cast<size_t>(i) * img_bytes);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t off =
                    (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) *
                    3U;
                ptr[off + 0U] = static_cast<uint8_t>((x * 7 + y * 13 + i * 31) & 0xFF);
                ptr[off + 1U] = static_cast<uint8_t>((x * 11 + y * 5 + i * 53 + 64) & 0xFF);
                ptr[off + 2U] = static_cast<uint8_t>((x * 3 + y * 17 + i * 97 + 128) & 0xFF);
            }
        }
        batch.images.push_back(encoders::gemma4_vit::VisionImageInput{
            .width = width,
            .height = height,
            .host_rgb8 = ptr,
            .rgb8_bytes = img_bytes,
        });
    }
    return batch;
}

void benchmark_gemma4_vit_27l(const GpuBenchContext& ctx, const ProberRoofline& roofline,
                              const OpenedBenchWarp& opened, const VisionBenchOptions& options,
                              std::vector<BenchCase>& cases_out) {
    using namespace encoders::gemma4_vit;

    LoadedVisionSection vision = load_vision_section_from_warp(opened);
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

    // 320 pages = 640 MiB reservoir: 96 slab pages (192 MiB fits K=4 VRAM activations with 0
    // borrow) + up to 223 EncoderRegion pages (fits K=4 2-slot streaming + sliced pos_emb).
    const std::unique_ptr<PhysicalPageReservoir> reservoir =
        unwrap_vmm(PhysicalPageReservoir::create(
                       ops,
                       PhysicalPageReservoirConfig{
                           .max_pages = 320ULL,
                           .desktop_reserve_bytes = ctx.probe_res.desktop_reserve_bytes,
                           .pinned_mmu_vram_bytes_provider = {},
                           .init_stream = to_vmm_stream(compute_stream.stream),
                       }),
                   "PhysicalPageReservoir::create(vit)");

    StreamQuiescer quiescer(ops);
    const ScopedStreamRegistration reg_comp(quiescer, to_vmm_stream(compute_stream.stream));
    const ScopedStreamRegistration reg_copy(quiescer, to_vmm_stream(copy_stream.stream));

    ScratchArena scratch =
        unwrap_vmm(ScratchArena::create(*reservoir, quiescer,
                                        ScratchArenaConfig{
                                            .slab_bytes = 192ULL * kMiB,
                                            .encoder_region_bytes = 512ULL * kMiB,
                                            .persistent_bytes = 0ULL,
                                        }),
                   "ScratchArena::create(vit)");

    const ScopedDeviceMem cublas_ws(kCublasWorkspaceBytes);
    CublasLtPipelineState cublas_state;
    warp_check(cublas_state.init(CublasLtSession::shared(), static_cast<std::byte*>(cublas_ws.ptr),
                                 cublas_ws.bytes),
               "CublasLtPipelineState::init(vit)");
    CublasLtExecutor cublas(CublasLtSession::shared());

    warp_check(Gemma4ViT26b::prepare(vision.vit_cfg, cublas, cublas_state, compute_stream.stream),
               "Gemma4ViT26b::prepare");

    constexpr size_t kMaxOutElems = 4U * 280U * static_cast<size_t>(kVitOutDim);
    const ScopedDeviceMem d_out_embeds(kMaxOutElems * sizeof(__nv_bfloat16));

    // Exact Gemma 4 aspect-aligned 280-soft-token image size (960 x 672 -> 60*42 = 2520 patches).
    const SyntheticRgbBatch batch_1x2520 = make_synthetic_rgb_batch(1, 960, 672);
    const SyntheticRgbBatch batch_2x2520 = make_synthetic_rgb_batch(2, 960, 672);
    const SyntheticRgbBatch batch_4x2520 = make_synthetic_rgb_batch(4, 960, 672);

    auto run_vit_once = [&](const VisionWeightSource& src, std::span<const VisionImageInput> imgs,
                            Gemma4ViTRunStats& stats_out) {
        warp_check(Gemma4ViT26b::encode(vision.vit_cfg, src, imgs,
                                        static_cast<__nv_bfloat16*>(d_out_embeds.ptr), scratch,
                                        cublas, cublas_state, compute_stream.stream,
                                        copy_stream.stream, nullptr, nullptr, &stats_out),
                   "Gemma4ViT26b::encode");
        if (scratch.encoder_mapped_pages() != 0U) {
            throw BenchError("Gemma4ViT26b::encode left residual mapped EncoderRegion pages");
        }
    };

    auto attach_vit_extras = [&](BenchCase& bc, const Gemma4ViTRunStats& st) {
        bc.extras.emplace("total_patches", static_cast<uint64_t>(st.total_patches));
        bc.extras.emplace("total_soft_tokens", static_cast<uint64_t>(st.total_soft_tokens));
        bc.extras.emplace("borrowed_pages", static_cast<uint64_t>(st.encoder_borrowed_pages));
        bc.extras.emplace("borrow_time_us", st.encoder_borrow_time_us);
    };

    // 4A. VRAM-resident case (allocate 1.07 GiB VRAM vision copy in an inner scope and free it
    //     immediately afterwards so EncoderRegion cases report pure transient VRAM peaks).
    {
        CudaDeviceArena vram_weights =
            unwrap_result(CudaDeviceArena::allocate(vision.pinned.size()),
                          "CudaDeviceArena::allocate(vision vram)");
        const auto vram_va =
            static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(vram_weights.data()));
        warp_check(vision_copy_h2d_async(vram_va, vision.host_src.host_base,
                                         vision.host_src.host_total_bytes,
                                         vision.host_src.pinned_ranges, copy_stream.stream),
                   "vision_copy_h2d_async(vram)");
        cuda_check(cudaStreamSynchronize(copy_stream.stream), "sync(vision vram copy)");

        VisionWeightSource vram_src = vision.host_src;
        vram_src.is_vram_resident = true;
        vram_src.vram_base = vram_va;
        vram_src.vram_total_bytes = vram_weights.size();
        vram_src.host_base = nullptr;
        vram_src.host_total_bytes = 0U;
        vram_src.pinned_ranges.clear();

        Gemma4ViTRunStats stats{};
        CaseTelemetry tel;
        const std::vector<double> samples = measure_timed_case(
            timing, false, [&]() { run_vit_once(vram_src, batch_1x2520.images, stats); }, tel);
        const BenchStats bstats = compute_stats(samples);
        const double flops = compute_vit_27l_flops(vision.vit_cfg, 1, 2520);
        BenchCase bc =
            make_l1_bench_case(kSuiteName, "gemma4_vit_27l_vram_1img_2520",
                               "gemma4_vit_27l_latency", "ms", "lower_is_better", bstats, tel,
                               std::nullopt, compute_mfu_pct(flops, bstats.p50, roofline));
        attach_vit_extras(bc, stats);
        cases_out.push_back(std::move(bc));
    }

    // 4B. EncoderRegion 2-slot streaming from PinnedWarpArena (1.07 GiB VRAM copy freed).
    PinnedHostMemory::global().reset_peak();
    const double pinned_mib =
        static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;

    struct EncBatchEntry {
        const char* canonical_id;
        int k;
        const SyntheticRgbBatch* batch;
    };
    const std::array<EncBatchEntry, 3> enc_batches{{
        {.canonical_id = "gemma4_vit_27l_enc_region_1img_2520", .k = 1, .batch = &batch_1x2520},
        {.canonical_id = "gemma4_vit_27l_enc_region_2img_5040", .k = 2, .batch = &batch_2x2520},
        {.canonical_id = "gemma4_vit_27l_enc_region_4img_10080", .k = 4, .batch = &batch_4x2520},
    }};

    for (const EncBatchEntry& eb : enc_batches) {
        Gemma4ViTRunStats stats{};
        CaseTelemetry tel;
        const std::vector<double> samples = measure_timed_case(
            timing, false, [&]() { run_vit_once(vision.host_src, eb.batch->images, stats); }, tel);
        const BenchStats bstats = compute_stats(samples);
        const double flops = compute_vit_27l_flops(vision.vit_cfg, eb.k, 2520);
        BenchCase bc = make_l1_bench_case(kSuiteName, eb.canonical_id, "gemma4_vit_27l_latency",
                                          "ms", "lower_is_better", bstats, tel, std::nullopt,
                                          compute_mfu_pct(flops, bstats.p50, roofline));
        bc.pinned_ram_peak_mib = pinned_mib;
        attach_vit_extras(bc, stats);
        cases_out.push_back(std::move(bc));
    }
}

} // namespace

BenchResult run_vision_bench(const VisionBenchOptions& options) {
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

    const GpuBenchContext ctx(options.device_index);
    BenchResult result = ctx.make_result();
    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});

    const OpenedBenchWarp opened = open_bench_warp(options.file_path);
    result.model_id = opened.model_id;
    result.model_sha256 = opened.file.header_sha256_hex();

    benchmark_encoder_region_borrow_and_restore(ctx, options, result.cases);
    benchmark_fa2_nonpaged_hd80(ctx, roofline, options, result.cases);
    benchmark_swa_hybrid_span(ctx, roofline, options, result.cases);
    benchmark_gemma4_vit_27l(ctx, roofline, opened, options, result.cases);

    finalize_result_telemetry(result);
    return result;
}

namespace {

struct ScopedDisableTimingEvent {
    cudaEvent_t event = nullptr;

    ScopedDisableTimingEvent() {
        cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                   "cudaEventCreateWithFlags(DisableTiming)");
    }

    ~ScopedDisableTimingEvent() noexcept {
        if (event != nullptr) {
            (void)cudaEventDestroy(event);
        }
    }

    ScopedDisableTimingEvent(const ScopedDisableTimingEvent&) = delete;
    ScopedDisableTimingEvent& operator=(const ScopedDisableTimingEvent&) = delete;
    ScopedDisableTimingEvent(ScopedDisableTimingEvent&&) = delete;
    ScopedDisableTimingEvent& operator=(ScopedDisableTimingEvent&&) = delete;
};

struct LoadedUnifiedSection {
    encoders::unified_embedder::UnifiedEmbedderConfig vis_cfg{};
    encoders::unified_embedder::UnifiedEmbedderConfig aud_cfg{};
    ScopedDeviceMem d_weights;
    encoders::unified_embedder::UnifiedVisionWeights vis_weights{};
    encoders::unified_embedder::UnifiedAudioWeights aud_weights{};
};

[[nodiscard]] size_t require_unified_tensor(const WarpTensorIndex& index, std::string_view name,
                                            uint64_t section_bytes,
                                            std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        throw BenchError(std::format("missing gemma4_unified tensor '{}' in tensors.index", name));
    }
    if (desc->section != kSectionGemma4Unified || desc->codec != WarpCodec::BF16) {
        throw BenchError(
            std::format("gemma4_unified tensor '{}' expected gemma4_unified/BF16", name));
    }
    if (desc->shape.size() != expected_shape.size() ||
        !std::equal(desc->shape.begin(), desc->shape.end(), expected_shape.begin())) {
        throw BenchError(std::format("gemma4_unified tensor '{}' shape mismatch", name));
    }
    uint64_t end_off = 0ULL;
    if ((desc->data_offset % encoders::unified_embedder::kUnifiedAlignBytes) != 0ULL ||
        !checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_bytes) {
        throw BenchError(
            std::format("gemma4_unified tensor '{}' alignment/bounds violation", name));
    }
    return static_cast<size_t>(desc->data_offset);
}

[[nodiscard]] LoadedUnifiedSection load_unified_section_from_warp(const OpenedBenchWarp& opened) {
    using namespace encoders::unified_embedder;

    const SectionEntry* unified_sec = opened.file.find_section(kSectionGemma4Unified);
    if (unified_sec == nullptr) {
        throw BenchError(
            ".warp file missing required 'gemma4_unified' section for --suite unified_embedder");
    }

    const std::string meta_text =
        unwrap_result(opened.file.read_section_text("meta"), "read_section_text(meta)");
    const nlohmann::json meta = nlohmann::json::parse(meta_text, nullptr, false);
    if (meta.is_discarded() || !meta.is_object() || !meta.contains("vision_config") ||
        !meta["vision_config"].is_object() || !meta.contains("audio_config") ||
        !meta["audio_config"].is_object()) {
        throw BenchError(".warp meta missing vision_config or audio_config object");
    }

    const nlohmann::json& vc = meta["vision_config"];
    const nlohmann::json& ac = meta["audio_config"];

    UnifiedEmbedderConfig vis_cfg{
        .patch_size = vc.at("patch_size").get<int>(),
        .pooling_kernel_size = vc.at("pooling_kernel_size").get<int>(),
        .max_soft_tokens = vc.at("max_soft_tokens").get<int>(),
        .mm_embed_dim = vc.at("mm_embed_dim").get<int>(),
        .mm_posemb_size = vc.at("mm_posemb_size").get<int>(),
        .output_proj_dims = vc.at("output_proj_dims").get<int>(),
        .layer_norm_eps = static_cast<float>(vc.at("layer_norm_eps").get<double>()),
        .rms_norm_eps = static_cast<float>(vc.at("rms_norm_eps").get<double>()),
        .audio_embed_dim = ac.at("audio_embed_dim").get<int>(),
        .audio_samples_per_token = ac.at("audio_samples_per_token").get<int>(),
    };
    UnifiedEmbedderConfig aud_cfg = vis_cfg;
    aud_cfg.rms_norm_eps = static_cast<float>(ac.at("rms_norm_eps").get<double>());

    LoadedUnifiedSection out{};
    out.vis_cfg = vis_cfg;
    out.aud_cfg = aud_cfg;
    out.d_weights = ScopedDeviceMem(static_cast<size_t>(unified_sec->size));
    (void)unwrap_result(WarpVramStreamer::stream_section(opened.file, kSectionGemma4Unified,
                                                         out.d_weights.ptr, out.d_weights.bytes),
                        "WarpVramStreamer::stream_section(gemma4_unified)");

    const auto* const base = static_cast<const std::byte*>(out.d_weights.ptr);
    const uint64_t sec_bytes = unified_sec->size;
    const auto p_dim = static_cast<uint64_t>(vis_cfg.patch_dim());
    const auto mm_e = static_cast<uint64_t>(vis_cfg.mm_embed_dim);
    const auto pos_n = static_cast<uint64_t>(vis_cfg.mm_posemb_size);
    const auto out_d = static_cast<uint64_t>(vis_cfg.output_proj_dims);
    const auto aud_d = static_cast<uint64_t>(vis_cfg.audio_embed_dim);

    const std::array<uint64_t, 1U> p_shape{p_dim};
    const std::array<uint64_t, 2U> dense_shape{mm_e, p_dim};
    const std::array<uint64_t, 1U> mm_shape{mm_e};
    const std::array<uint64_t, 3U> pos_shape{pos_n, 2ULL, mm_e};
    const std::array<uint64_t, 2U> vproj_shape{out_d, mm_e};
    const std::array<uint64_t, 2U> aproj_shape{out_d, aud_d};

    auto tensor_ptr = [&](std::string_view name,
                          std::span<const uint64_t> shape) -> const __nv_bfloat16* {
        const size_t off = require_unified_tensor(opened.index, name, sec_bytes, shape);
        return reinterpret_cast<const __nv_bfloat16*>(base + off);
    };

    out.vis_weights = UnifiedVisionWeights{
        .patch_ln1_weight = tensor_ptr("model.vision_embedder.patch_ln1.weight", p_shape),
        .patch_ln1_bias = tensor_ptr("model.vision_embedder.patch_ln1.bias", p_shape),
        .patch_dense_weight = tensor_ptr("model.vision_embedder.patch_dense.weight", dense_shape),
        .patch_dense_bias = tensor_ptr("model.vision_embedder.patch_dense.bias", mm_shape),
        .patch_ln2_weight = tensor_ptr("model.vision_embedder.patch_ln2.weight", mm_shape),
        .patch_ln2_bias = tensor_ptr("model.vision_embedder.patch_ln2.bias", mm_shape),
        .pos_embedding = tensor_ptr("model.vision_embedder.pos_embedding", pos_shape),
        .pos_norm_weight = tensor_ptr("model.vision_embedder.pos_norm.weight", mm_shape),
        .pos_norm_bias = tensor_ptr("model.vision_embedder.pos_norm.bias", mm_shape),
        .embedding_projection_weight =
            tensor_ptr("model.embed_vision.embedding_projection.weight", vproj_shape),
    };
    out.aud_weights = UnifiedAudioWeights{
        .embedding_projection_weight =
            tensor_ptr("model.embed_audio.embedding_projection.weight", aproj_shape),
    };
    return out;
}

struct SyntheticUnifiedRgbBatch {
    PinnedWarpArena arena;
    std::vector<encoders::unified_embedder::UnifiedVisionImageInput> images;
};

[[nodiscard]] SyntheticUnifiedRgbBatch make_synthetic_unified_rgb_batch(int num_images, int width,
                                                                        int height) {
    const size_t img_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3U;
    const size_t total_bytes = img_bytes * static_cast<size_t>(num_images);

    SyntheticUnifiedRgbBatch batch{};
    batch.arena = unwrap_result(PinnedWarpArena::allocate_unregistered(total_bytes),
                                "PinnedWarpArena::allocate_unregistered(unified rgb8)");
    unwrap_result(batch.arena.register_with_cuda(HostRegisterMode::Portable),
                  "PinnedWarpArena::register_with_cuda(unified rgb8)");

    auto* const base = reinterpret_cast<uint8_t*>(batch.arena.data());
    batch.images.reserve(static_cast<size_t>(num_images));
    for (int i = 0; i < num_images; ++i) {
        uint8_t* const ptr = base + (static_cast<size_t>(i) * img_bytes);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t off =
                    (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) *
                    3U;
                ptr[off + 0U] = static_cast<uint8_t>((x * 7 + y * 13 + i * 31) & 0xFF);
                ptr[off + 1U] = static_cast<uint8_t>((x * 11 + y * 5 + i * 53 + 64) & 0xFF);
                ptr[off + 2U] = static_cast<uint8_t>((x * 3 + y * 17 + i * 97 + 128) & 0xFF);
            }
        }
        batch.images.push_back(encoders::unified_embedder::UnifiedVisionImageInput{
            .width = width,
            .height = height,
            .host_rgb8 = ptr,
            .rgb8_bytes = img_bytes,
        });
    }
    return batch;
}

struct SyntheticUnifiedAudioBatch {
    PinnedWarpArena arena;
    std::vector<encoders::unified_embedder::UnifiedAudioClipInput> clips;
    size_t total_samples = 0U;
};

[[nodiscard]] SyntheticUnifiedAudioBatch
make_synthetic_unified_audio_batch(std::span<const size_t> clip_samples) {
    size_t total_samples = 0U;
    for (const size_t n : clip_samples) {
        total_samples += n;
    }
    const size_t total_bytes = total_samples * sizeof(float);

    SyntheticUnifiedAudioBatch batch{};
    batch.total_samples = total_samples;
    batch.arena = unwrap_result(PinnedWarpArena::allocate_unregistered(total_bytes),
                                "PinnedWarpArena::allocate_unregistered(unified pcm)");
    unwrap_result(batch.arena.register_with_cuda(HostRegisterMode::Portable),
                  "PinnedWarpArena::register_with_cuda(unified pcm)");

    auto* const base = reinterpret_cast<float*>(batch.arena.data());
    batch.clips.reserve(clip_samples.size());
    size_t cursor = 0U;
    for (size_t c = 0U; c < clip_samples.size(); ++c) {
        const size_t n = clip_samples[c];
        float* const ptr = base + cursor;
        const float freq = 220.0F + (static_cast<float>(c) * 110.0F);
        constexpr float kTwoPi = 6.283185307179586F;
        for (size_t i = 0U; i < n; ++i) {
            const float t = static_cast<float>(i) / 16000.0F;
            ptr[i] = (0.35F * std::sin(kTwoPi * freq * t)) +
                     (0.15F * std::sin(kTwoPi * (2.0F * freq) * t));
        }
        batch.clips.push_back(encoders::unified_embedder::UnifiedAudioClipInput{
            .host_pcm = ptr,
            .num_samples = n,
        });
        cursor += n;
    }
    return batch;
}

[[nodiscard]] double
compute_unified_vision_flops(const encoders::unified_embedder::UnifiedEmbedderConfig& cfg,
                             int total_tokens) noexcept {
    const double n = static_cast<double>(total_tokens);
    const double p = static_cast<double>(cfg.patch_dim());
    const double e = static_cast<double>(cfg.mm_embed_dim);
    const double d = static_cast<double>(cfg.output_proj_dims);
    return (2.0 * n * e * p) + (2.0 * n * d * e);
}

[[nodiscard]] uint64_t
compute_unified_vision_dram_bytes(const encoders::unified_embedder::UnifiedEmbedderConfig& cfg,
                                  int num_images, int width, int height,
                                  int total_tokens) noexcept {
    const auto n = static_cast<uint64_t>(total_tokens);
    const auto p = static_cast<uint64_t>(cfg.patch_dim());
    const auto e = static_cast<uint64_t>(cfg.mm_embed_dim);
    const auto d = static_cast<uint64_t>(cfg.output_proj_dims);
    const auto gw = static_cast<uint64_t>(width / cfg.patch_side());
    const auto gh = static_cast<uint64_t>(height / cfg.patch_side());
    constexpr uint64_t kBf16 = sizeof(__nv_bfloat16);

    const uint64_t weights_bytes =
        ((2ULL * p) + (e * p) + e + (2ULL * e) + ((gw + gh) * e) + (2ULL * e) + (d * e)) * kBf16;
    const uint64_t rgb_bytes = static_cast<uint64_t>(num_images) * static_cast<uint64_t>(width) *
                               static_cast<uint64_t>(height) * 3ULL;
    const uint64_t act_bytes = ((2ULL * n * p) + (4ULL * n * e) + (n * d)) * kBf16;
    return weights_bytes + rgb_bytes + act_bytes;
}

[[nodiscard]] double
compute_unified_audio_flops(const encoders::unified_embedder::UnifiedEmbedderConfig& cfg,
                            int total_tokens) noexcept {
    const double m = static_cast<double>(total_tokens);
    const double d = static_cast<double>(cfg.output_proj_dims);
    const double a = static_cast<double>(cfg.audio_embed_dim);
    return 2.0 * m * d * a;
}

[[nodiscard]] uint64_t
compute_unified_audio_dram_bytes(const encoders::unified_embedder::UnifiedEmbedderConfig& cfg,
                                 size_t total_samples, int total_tokens) noexcept {
    const auto m = static_cast<uint64_t>(total_tokens);
    const auto d = static_cast<uint64_t>(cfg.output_proj_dims);
    const auto a = static_cast<uint64_t>(cfg.audio_embed_dim);
    constexpr uint64_t kBf16 = sizeof(__nv_bfloat16);

    const uint64_t weight_bytes = d * a * kBf16;
    const uint64_t pcm_bytes = static_cast<uint64_t>(total_samples) * sizeof(float);
    const uint64_t act_bytes = ((2ULL * m * a) + (m * d)) * kBf16;
    return weight_bytes + pcm_bytes + act_bytes;
}

void benchmark_unified_embedder(const GpuBenchContext& ctx, const ProberRoofline& roofline,
                                const OpenedBenchWarp& opened,
                                const UnifiedEmbedderBenchOptions& options,
                                std::vector<BenchCase>& cases_out) {
    using namespace encoders::unified_embedder;

    LoadedUnifiedSection unified = load_unified_section_from_warp(opened);

    const ScopedCudaStream compute_stream;
    const ScopedCudaStream copy_stream;
    const ScopedCudaEvent start_event;
    const ScopedCudaEvent stop_event;
    const ScopedDisableTimingEvent dma_done_event;
    const ScopedDisableTimingEvent scratch_ready_event;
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

    const ScopedDeviceMem cublas_ws(kCublasWorkspaceBytes);
    CublasLtPipelineState cublas_state;
    warp_check(cublas_state.init(CublasLtSession::shared(), static_cast<std::byte*>(cublas_ws.ptr),
                                 cublas_ws.bytes),
               "CublasLtPipelineState::init(unified)");
    CublasLtExecutor cublas(CublasLtSession::shared());
    warp_check(
        UnifiedEmbedder::prepare(unified.vis_cfg, cublas, cublas_state, compute_stream.stream),
        "UnifiedEmbedder::prepare");

    constexpr int kUnifiedImgW = 960;
    constexpr int kUnifiedImgH = 672;
    const SyntheticUnifiedRgbBatch vis_k1 =
        make_synthetic_unified_rgb_batch(1, kUnifiedImgW, kUnifiedImgH);
    const SyntheticUnifiedRgbBatch vis_k2 =
        make_synthetic_unified_rgb_batch(2, kUnifiedImgW, kUnifiedImgH);
    const SyntheticUnifiedRgbBatch vis_k4 =
        make_synthetic_unified_rgb_batch(4, kUnifiedImgW, kUnifiedImgH);

    constexpr std::array<size_t, 1U> kAud1s{16000U};
    constexpr std::array<size_t, 1U> kAud10s{160000U};
    constexpr std::array<size_t, 1U> kAud30s{480000U};
    constexpr std::array<size_t, 1U> kAud120s{1920000U};
    constexpr std::array<size_t, 2U> kAud2x30s{480000U, 480000U};

    const SyntheticUnifiedAudioBatch aud_1s = make_synthetic_unified_audio_batch(kAud1s);
    const SyntheticUnifiedAudioBatch aud_10s = make_synthetic_unified_audio_batch(kAud10s);
    const SyntheticUnifiedAudioBatch aud_30s = make_synthetic_unified_audio_batch(kAud30s);
    const SyntheticUnifiedAudioBatch aud_120s = make_synthetic_unified_audio_batch(kAud120s);
    const SyntheticUnifiedAudioBatch aud_2x30s = make_synthetic_unified_audio_batch(kAud2x30s);

    size_t vis_k4_scratch = 0U;
    size_t aud_120s_scratch = 0U;
    size_t aud_2x30s_scratch = 0U;
    warp_check(UnifiedEmbedder::required_vision_scratch_bytes(unified.vis_cfg, vis_k4.images, false,
                                                              vis_k4_scratch),
               "required_vision_scratch_bytes(k4)");
    warp_check(UnifiedEmbedder::required_audio_scratch_bytes(unified.aud_cfg, aud_120s.clips,
                                                             aud_120s_scratch),
               "required_audio_scratch_bytes(120s)");
    warp_check(UnifiedEmbedder::required_audio_scratch_bytes(unified.aud_cfg, aud_2x30s.clips,
                                                             aud_2x30s_scratch),
               "required_audio_scratch_bytes(2x30s)");

    const size_t max_scratch_bytes =
        std::max({vis_k4_scratch, aud_120s_scratch, aud_2x30s_scratch});
    const ScopedDeviceMem d_scratch(max_scratch_bytes);

    constexpr size_t kMaxOutTokens = 3000U;
    const ScopedDeviceMem d_out_embeds(kMaxOutTokens *
                                       static_cast<size_t>(unified.vis_cfg.output_proj_dims) *
                                       sizeof(__nv_bfloat16));
    const double pinned_mib =
        static_cast<double>(PinnedHostMemory::global().peak_pinned_bytes()) / kBytesPerMib;

    struct VisionCaseEntry {
        const char* id;
        int num_images;
        int total_tokens;
        const SyntheticUnifiedRgbBatch* batch;
    };
    const std::array<VisionCaseEntry, 3U> vis_cases{{
        {.id = "unified_vis_k1_n280", .num_images = 1, .total_tokens = 280, .batch = &vis_k1},
        {.id = "unified_vis_k2_n560", .num_images = 2, .total_tokens = 560, .batch = &vis_k2},
        {.id = "unified_vis_k4_n1120", .num_images = 4, .total_tokens = 1120, .batch = &vis_k4},
    }};

    for (const VisionCaseEntry& vc : vis_cases) {
        CaseTelemetry tel;
        const std::vector<double> samples = measure_timed_case(
            timing, true,
            [&]() {
                warp_check(UnifiedEmbedder::encode_vision(
                               unified.vis_cfg, unified.vis_weights, vc.batch->images,
                               static_cast<__nv_bfloat16*>(d_out_embeds.ptr),
                               static_cast<std::byte*>(d_scratch.ptr), d_scratch.bytes, cublas,
                               cublas_state, compute_stream.stream, dma_done_event.event, nullptr),
                           "UnifiedEmbedder::encode_vision");
            },
            tel);
        const BenchStats stats = compute_stats(samples);
        const double flops = compute_unified_vision_flops(unified.vis_cfg, vc.total_tokens);
        const uint64_t dram_bytes = compute_unified_vision_dram_bytes(
            unified.vis_cfg, vc.num_images, kUnifiedImgW, kUnifiedImgH, vc.total_tokens);
        BenchCase bc = make_l1_bench_case(kUnifiedSuiteName, vc.id, "unified_vision_latency", "ms",
                                          "lower_is_better", stats, tel,
                                          compute_bw_mbu_pct(dram_bytes, stats.p50, roofline),
                                          compute_mfu_pct(flops, stats.p50, roofline));
        bc.pinned_ram_peak_mib = pinned_mib;
        bc.extras.emplace("num_images", static_cast<uint64_t>(vc.num_images));
        bc.extras.emplace("total_soft_tokens", static_cast<uint64_t>(vc.total_tokens));
        bc.extras.emplace("image_width", static_cast<uint64_t>(kUnifiedImgW));
        bc.extras.emplace("image_height", static_cast<uint64_t>(kUnifiedImgH));
        cases_out.push_back(std::move(bc));
    }

    struct AudioCaseEntry {
        const char* id;
        int total_tokens;
        const SyntheticUnifiedAudioBatch* batch;
    };
    const std::array<AudioCaseEntry, 5U> aud_cases{{
        {.id = "unified_aud_1s", .total_tokens = 25, .batch = &aud_1s},
        {.id = "unified_aud_10s", .total_tokens = 250, .batch = &aud_10s},
        {.id = "unified_aud_30s", .total_tokens = 750, .batch = &aud_30s},
        {.id = "unified_aud_120s", .total_tokens = 3000, .batch = &aud_120s},
        {.id = "unified_aud_2x30s", .total_tokens = 1500, .batch = &aud_2x30s},
    }};

    for (const AudioCaseEntry& ac : aud_cases) {
        CaseTelemetry tel;
        const std::vector<double> samples = measure_timed_case(
            timing, true,
            [&]() {
                warp_check(UnifiedEmbedder::encode_audio(
                               unified.aud_cfg, unified.aud_weights, ac.batch->clips,
                               static_cast<__nv_bfloat16*>(d_out_embeds.ptr),
                               static_cast<std::byte*>(d_scratch.ptr), d_scratch.bytes, cublas,
                               cublas_state, compute_stream.stream, copy_stream.stream,
                               dma_done_event.event, scratch_ready_event.event, nullptr),
                           "UnifiedEmbedder::encode_audio");
            },
            tel);
        const BenchStats stats = compute_stats(samples);
        const double flops = compute_unified_audio_flops(unified.aud_cfg, ac.total_tokens);
        const uint64_t dram_bytes = compute_unified_audio_dram_bytes(
            unified.aud_cfg, ac.batch->total_samples, ac.total_tokens);
        BenchCase bc = make_l1_bench_case(kUnifiedSuiteName, ac.id, "unified_audio_latency", "ms",
                                          "lower_is_better", stats, tel,
                                          compute_bw_mbu_pct(dram_bytes, stats.p50, roofline),
                                          compute_mfu_pct(flops, stats.p50, roofline));
        bc.pinned_ram_peak_mib = pinned_mib;
        bc.extras.emplace("num_clips", static_cast<uint64_t>(ac.batch->clips.size()));
        bc.extras.emplace("total_samples", static_cast<uint64_t>(ac.batch->total_samples));
        bc.extras.emplace("total_soft_tokens", static_cast<uint64_t>(ac.total_tokens));
        cases_out.push_back(std::move(bc));
    }
}

} // namespace

BenchResult run_unified_embedder_bench(const UnifiedEmbedderBenchOptions& options) {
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

    const GpuBenchContext ctx(options.device_index);
    BenchResult result = ctx.make_result();
    const ProberRoofline roofline = result.prober_roofline.value_or(ProberRoofline{});

    const OpenedBenchWarp opened = open_bench_warp(options.file_path);
    result.model_id = opened.model_id;
    result.model_sha256 = opened.file.header_sha256_hex();

    benchmark_unified_embedder(ctx, roofline, opened, options, result.cases);

    finalize_result_telemetry(result);
    return result;
}

} // namespace warp
