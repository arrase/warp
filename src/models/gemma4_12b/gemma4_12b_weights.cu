#include "gemma4_12b_weights.hpp"

#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/vmm.hpp"
#include "warp/warp_format.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::models::gemma4_12b {
namespace {

inline constexpr uint64_t kKvArenaVaCapacityBytes = 4ULL * kGiB;
inline constexpr uint64_t kScratchAlign = 256ULL;

class ScopedCudaStream {
  public:
    ScopedCudaStream() = default;
    ~ScopedCudaStream() noexcept {
        if (handle_ != nullptr) {
            (void)cudaStreamSynchronize(handle_);
            (void)cudaStreamDestroy(handle_);
        }
    }

    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;

    [[nodiscard]] cudaError_t create() noexcept {
        return cudaStreamCreateWithFlags(&handle_, cudaStreamNonBlocking);
    }
    [[nodiscard]] cudaStream_t get() const noexcept { return handle_; }

  private:
    cudaStream_t handle_ = nullptr;
};

[[nodiscard]] Result<const void*>
resolve_bf16_tensor(const WarpTensorIndex& index, std::string_view name,
                    std::string_view expected_section, const std::byte* section_base,
                    uint64_t section_bytes, std::span<const uint64_t> expected_shape) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<const void*>::failure(
            std::format("missing tensor '{}' in tensors.index", name));
    }
    if (desc->section != expected_section) {
        return Result<const void*>::failure(std::format(
            "tensor '{}' in section '{}' (expected '{}')", name, desc->section, expected_section));
    }
    if (desc->codec != WarpCodec::BF16) {
        return Result<const void*>::failure(std::format(
            "tensor '{}' has codec '{}' (expected BF16)", name, warp_codec_name(desc->codec)));
    }
    if (desc->shape.size() != expected_shape.size() ||
        !std::equal(desc->shape.begin(), desc->shape.end(), expected_shape.begin())) {
        return Result<const void*>::failure(std::format("tensor '{}' shape mismatch", name));
    }
    uint64_t end_off = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_bytes) {
        return Result<const void*>::failure(
            std::format("tensor '{}' payload exceeds section '{}'", name, expected_section));
    }
    return Result<const void*>::success(static_cast<const void*>(section_base + desc->data_offset));
}

[[nodiscard]] Result<Int4WeightView>
resolve_int4_tensor(const WarpTensorIndex& index, std::string_view name,
                    const std::byte* dense_base, uint64_t dense_bytes, int64_t expected_n,
                    int64_t expected_k, uint64_t& active_bytes_accum) {
    const WarpTensorDesc* desc = index.find(name);
    if (desc == nullptr) {
        return Result<Int4WeightView>::failure(
            std::format("missing INT4 tensor '{}' in tensors.index", name));
    }
    if (desc->section != "dense" || desc->codec != WarpCodec::INT4_SYM_G32) {
        return Result<Int4WeightView>::failure(
            std::format("tensor '{}' expected dense/INT4_SYM_G32", name));
    }
    if (desc->shape.size() != 2U || desc->shape[0] != static_cast<uint64_t>(expected_n) ||
        desc->shape[1] != static_cast<uint64_t>(expected_k)) {
        return Result<Int4WeightView>::failure(
            std::format("tensor '{}' expected shape [{}, {}]", name, expected_n, expected_k));
    }
    uint64_t codes_end = 0ULL;
    uint64_t scales_end = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, codes_end) ||
        codes_end > dense_bytes ||
        !checked_add_u64(desc->scales_offset, desc->scales_size, scales_end) ||
        scales_end > dense_bytes) {
        return Result<Int4WeightView>::failure(
            std::format("INT4 tensor '{}' payload exceeds dense section", name));
    }
    active_bytes_accum += desc->data_size + desc->scales_size;
    return Result<Int4WeightView>::success(Int4WeightView{
        .codes = reinterpret_cast<const uint8_t*>(dense_base + desc->data_offset),
        .scales = reinterpret_cast<const uint16_t*>(dense_base + desc->scales_offset),
        .n = expected_n,
        .k = expected_k,
    });
}

[[nodiscard]] Result<kernels::RopeTab>
build_and_upload_rope_table(ScratchArena& scratch, int head_dim, int rotary_pairs, double theta,
                            int64_t max_positions, cudaStream_t stream) {
    const size_t lo_count = kernels::rope_lo_floats(rotary_pairs);
    const size_t hi_count = kernels::rope_hi_floats(rotary_pairs, max_positions);
    std::vector<float> h_lo(lo_count);
    std::vector<float> h_hi(hi_count);
    if (const warp_status_t st =
            kernels::build_rope_table(head_dim, rotary_pairs, theta, max_positions, h_lo, h_hi);
        st != WARP_OK) {
        return Result<kernels::RopeTab>::failure("failed to build RoPE table on host");
    }

    auto lo_slice = scratch.alloc(lo_count * sizeof(float), kScratchAlign);
    if (!lo_slice.ok()) {
        return Result<kernels::RopeTab>::failure("VA_Scratch exhausted allocating RoPE lo table");
    }
    auto hi_slice = scratch.alloc(hi_count * sizeof(float), kScratchAlign);
    if (!hi_slice.ok()) {
        return Result<kernels::RopeTab>::failure("VA_Scratch exhausted allocating RoPE hi table");
    }

    auto* d_lo = reinterpret_cast<float*>(lo_slice.value->va);
    auto* d_hi = reinterpret_cast<float*>(hi_slice.value->va);
    if (cudaMemcpyAsync(d_lo, h_lo.data(), lo_count * sizeof(float), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaMemcpyAsync(d_hi, h_hi.data(), hi_count * sizeof(float), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess) {
        return Result<kernels::RopeTab>::failure("failed to upload RoPE tables to VA_Scratch");
    }

    return Result<kernels::RopeTab>::success(kernels::RopeTab{
        .lo = d_lo,
        .hi = d_hi,
        .head_dim = head_dim,
        .rotary_pairs = rotary_pairs,
        .max_positions = max_positions,
    });
}

} // namespace

Result<std::unique_ptr<Gemma4_12bWeights>>
Gemma4_12bWeights::load(const Gemma4_12bOptions& options) {
    if (options.warp_path.empty()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "Gemma4_12bOptions::warp_path must not be empty");
    }
    if (options.scheduler.max_context_tokens <= 0 || options.scheduler.max_chunk_tokens <= 0 ||
        options.scheduler.max_batch <= 0) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "Gemma4_12bOptions::scheduler has invalid dimensions");
    }

    auto file_res = WarpFile::open(options.warp_path);
    if (!file_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::format(
            "failed to open .warp file '{}': {}", options.warp_path.string(), file_res.error));
    }
    const WarpFile& warp_file = *file_res.value;

    auto meta_res = warp_file.read_section_text("meta");
    if (!meta_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to read .warp meta section: {}", meta_res.error));
    }
    auto vocab_res = WarpVocabTable::load_from_warp(warp_file);
    if (!vocab_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to load .warp tokenizer: {}", vocab_res.error));
    }
    auto cfg_res = parse_gemma4_12b_config(*meta_res.value, *vocab_res.value);
    if (!cfg_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(cfg_res.error));
    }
    auto idx_res = warp_file.load_tensor_index();
    if (!idx_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to load tensors.index: {}", idx_res.error));
    }

    const Gemma4_12bConfig& cfg = *cfg_res.value;
    if (options.scheduler.max_context_tokens > cfg.dims.max_position_embeddings) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("max_context_tokens ({}) exceeds model max_position_embeddings ({})",
                        options.scheduler.max_context_tokens, cfg.dims.max_position_embeddings));
    }

    auto out = std::make_unique<Gemma4_12bWeights>(PrivateTag{});
    out->vocab_ = std::move(*vocab_res.value);
    out->config_ = std::move(*cfg_res.value);

    if (options.preprobed_result != nullptr) {
        if (options.preprobed_result->struct_size != sizeof(warp_prober_result_t) ||
            options.preprobed_result->device_index != options.device_index ||
            options.preprobed_result->sm_count == 0U ||
            options.preprobed_result->vram_total_bytes == 0ULL) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                "Gemma4_12bOptions::preprobed_result is invalid or mismatches device_index");
        }
        out->prober_result_ = *options.preprobed_result;
    } else {
        // Probe real hardware & derive TierBudget + roofline INT4 crossover.
        warp_prober_options_t probe_opts{};
        probe_opts.struct_size = sizeof(warp_prober_options_t);
        probe_opts.device_index = options.device_index;
        probe_opts.flags = WARP_PROBER_FLAG_NONE;
        out->prober_result_.struct_size = sizeof(warp_prober_result_t);
        if (const warp_status_t st = warp_prober_run(&probe_opts, &out->prober_result_);
            st != WARP_OK) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("warp_prober_run failed (status={})", static_cast<int>(st)));
        }
    }

    const TierBudgetOutcome tb_out = compute_tier_budget(TierBudgetInput{
        .vram_total_bytes = out->prober_result_.vram_total_bytes,
        .vram_free_bytes = out->prober_result_.vram_free_bytes,
        .desktop_reserve_bytes = out->prober_result_.desktop_reserve_bytes,
        .sm_count = out->prober_result_.sm_count,
    });
    if (!tb_out.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "compute_tier_budget failed for detected GPU");
    }
    out->tier_budget_ = *tb_out.budget;
    out->int4_cal_ = kernels::calibrate_int4_gemm_from_roofline(
        static_cast<int>(out->prober_result_.sm_count), out->prober_result_.bf16_tflops,
        out->prober_result_.int8_tops);

    (void)PinnedHostMemory::global(out->prober_result_.max_pinned_ram_budget_bytes);

    auto vmm_ops_res = make_cuda_vmm_driver_ops(options.device_index);
    if (!vmm_ops_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("make_cuda_vmm_driver_ops failed: {}", vmm_ops_res.error));
    }
    out->vmm_ops_ = *vmm_ops_res.value;

    ScopedCudaStream init_stream;
    if (init_stream.create() != cudaSuccess) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "failed to create init CUDA stream");
    }

    PhysicalPageReservoirConfig res_cfg =
        make_cuda_reservoir_config(out->tier_budget_, out->prober_result_.desktop_reserve_bytes,
                                   reinterpret_cast<VmmStreamHandle>(init_stream.get()));
    auto res_out = PhysicalPageReservoir::create(out->vmm_ops_, std::move(res_cfg));
    if (!res_out.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("PhysicalPageReservoir::create failed: {}", res_out.error));
    }
    out->reservoir_ = std::move(*res_out.value);
    out->quiescer_ = std::make_unique<StreamQuiescer>(out->vmm_ops_);
    out->graphs_budget_ =
        std::make_unique<CudaGraphsPoolBudget>(out->tier_budget_.cuda_graphs_pool_bytes);

    // Configure SWA and Global attention layouts (Phase 06 Gate A winners).
    out->swa_attn_cfg_ = attn::AttnLayerConfig{
        .n_head = out->config_.dims.num_attention_heads,
        .n_kv = out->config_.num_key_value_heads,
        .head_dim = out->config_.head_dim,
        .window_size = out->config_.sliding_window,
        .attn_scale = 1.0F,
        .k_eq_v = false,
        .kv_layout = attn::kDefaultSwaKvLayout,
        .sub_block_bytes = attn::kDefaultSwaSubBlockBytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = options.scheduler.max_chunk_tokens,
    };
    out->global_attn_cfg_ = attn::AttnLayerConfig{
        .n_head = out->config_.dims.num_attention_heads,
        .n_kv = out->config_.num_global_key_value_heads,
        .head_dim = out->config_.global_head_dim,
        .window_size = 0,
        .attn_scale = 1.0F,
        .k_eq_v = true,
        .kv_layout = attn::kDefaultGlobalKvLayout,
        .sub_block_bytes = attn::kDefaultGlobalSubBlockBytes,
        .ring_capacity_tokens = 0,
        .max_chunk_tokens = options.scheduler.max_chunk_tokens,
    };

    attn::KvBlockGeometry swa_geom{};
    attn::KvBlockGeometry global_geom{};
    if (attn::compute_kv_block_geometry(out->swa_attn_cfg_, swa_geom) != WARP_OK ||
        attn::compute_kv_block_geometry(out->global_attn_cfg_, global_geom) != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "failed to compute Gemma 4 KV block geometry");
    }
    // Gate A winner: Static Ring + CoW SWA paging with O(W) fixed block table (+1 block straddle
    // margin so unaligned chunks up to max_chunk_tokens never alias a live SWA window block).
    const int align_tok = std::lcm(swa_geom.block_tokens, global_geom.block_tokens);
    const int min_ring = (out->config_.sliding_window - 1) + options.scheduler.max_chunk_tokens +
                         (swa_geom.block_tokens - 1);
    out->swa_attn_cfg_.ring_capacity_tokens = ((min_ring + align_tok - 1) / align_tok) * align_tok;

    const WarpTensorIndex& tensor_idx = *idx_res.value;
    const WarpTensorDesc* lm_head_desc = tensor_idx.find("model.language_model.lm_head.weight");
    out->uses_mxfp8_lm_head_ = !options.force_tied_bf16_lm_head && lm_head_desc != nullptr &&
                               lm_head_desc->codec == WarpCodec::MXFP8;

    // Stream dense section into VMM VirtualArena.
    const SectionEntry* dense_sec = warp_file.find_section("dense");
    const SectionEntry* emb_sec = warp_file.find_section("embeddings");
    if (dense_sec == nullptr || emb_sec == nullptr) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            ".warp file missing required 'dense' or 'embeddings' section");
    }

    uint64_t dense_load_bytes = dense_sec->size;
    if (!out->uses_mxfp8_lm_head_ && lm_head_desc != nullptr && lm_head_desc->section == "dense" &&
        lm_head_desc->data_offset > 0ULL && lm_head_desc->data_offset <= dense_sec->size) {
        bool all_other_before_lm_head = true;
        for (const auto& t : tensor_idx.tensors) {
            if (t.section != "dense" || t.name == lm_head_desc->name) {
                continue;
            }
            uint64_t end_data = 0ULL;
            uint64_t end_scales = 0ULL;
            if (!checked_add_u64(t.data_offset, t.data_size, end_data) ||
                !checked_add_u64(t.scales_offset, t.scales_size, end_scales) ||
                end_data > lm_head_desc->data_offset || end_scales > lm_head_desc->data_offset) {
                all_other_before_lm_head = false;
                break;
            }
        }
        if (all_other_before_lm_head) {
            dense_load_bytes = lm_head_desc->data_offset;
        }
    }

    const uint64_t dense_va_bytes = round_up_u64(dense_load_bytes, kVmmPageBytes);
    auto dense_arena_res = VirtualArena::create(*out->reservoir_, *out->quiescer_,
                                                VirtualArenaConfig{.virtual_bytes = dense_va_bytes,
                                                                   .trailing_guard_pages = 1U,
                                                                   .internal_guard_pages = {}});
    if (!dense_arena_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to reserve dense VirtualArena: {}", dense_arena_res.error));
    }
    out->dense_arena_ = std::move(*dense_arena_res.value);
    if (const warp_status_t st = out->dense_arena_.map_range(0U, out->dense_arena_.usable_pages());
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::format(
            "failed to map dense VirtualArena pages (status={})", static_cast<int>(st)));
    }
    const uint64_t dense_aligned_read =
        std::min(dense_sec->stored_size, round_up_u64(dense_load_bytes, kWarpAlign4K));
    if (auto sr = WarpVramStreamer::stream_range(
            warp_file, dense_sec->offset, dense_load_bytes, dense_aligned_read,
            reinterpret_cast<void*>(out->dense_arena_.base_va()), out->dense_arena_.usable_bytes());
        !sr.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to stream dense section to VRAM: {}", sr.error));
    }

    // Load embeddings into PortableMapped Pinned Host RAM (MXFP8 lm_head) or VRAM (tied BF16).
    const std::byte* emb_base = nullptr;
    if (out->uses_mxfp8_lm_head_) {
        PinnedLoadOptions pin_opts{};
        pin_opts.register_mode = HostRegisterMode::PortableMapped;
        auto pin_res = PinnedWarpLoader::load_section(warp_file, "embeddings", pin_opts);
        if (!pin_res.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::format(
                "failed to load embeddings into PortableMapped pinned RAM: {}", pin_res.error));
        }
        out->embed_pinned_arena_ = std::move(*pin_res.value);
        emb_base = static_cast<const std::byte*>(out->embed_pinned_arena_.device_ptr());
    } else {
        const uint64_t emb_va_bytes = round_up_u64(emb_sec->size, kVmmPageBytes);
        auto emb_arena_res = VirtualArena::create(*out->reservoir_, *out->quiescer_,
                                                  VirtualArenaConfig{.virtual_bytes = emb_va_bytes,
                                                                     .trailing_guard_pages = 1U,
                                                                     .internal_guard_pages = {}});
        if (!emb_arena_res.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("failed to reserve embeddings VirtualArena: {}", emb_arena_res.error));
        }
        out->embed_vram_arena_ = std::move(*emb_arena_res.value);
        if (const warp_status_t st =
                out->embed_vram_arena_.map_range(0U, out->embed_vram_arena_.usable_pages());
            st != WARP_OK) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::format(
                "failed to map embeddings VirtualArena pages (status={})", static_cast<int>(st)));
        }
        if (auto sr = WarpVramStreamer::stream_section(
                warp_file, "embeddings", reinterpret_cast<void*>(out->embed_vram_arena_.base_va()),
                out->embed_vram_arena_.usable_bytes());
            !sr.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("failed to stream embeddings section to VRAM: {}", sr.error));
        }
        emb_base = reinterpret_cast<const std::byte*>(out->embed_vram_arena_.base_va());
    }

    // Create demand-paged SWA & Global KV arenas + 224 MiB ScratchArena.
    auto swa_kv_res = KvArena::create(*out->reservoir_, *out->quiescer_,
                                      KvArenaConfig{.va_capacity_bytes = kKvArenaVaCapacityBytes,
                                                    .sub_block_bytes = kKvSubBlock64KiB});
    if (!swa_kv_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to create SWA KvArena: {}", swa_kv_res.error));
    }
    out->swa_kv_arena_ = std::move(*swa_kv_res.value);

    auto global_kv_res = KvArena::create(*out->reservoir_, *out->quiescer_,
                                         KvArenaConfig{.va_capacity_bytes = kKvArenaVaCapacityBytes,
                                                       .sub_block_bytes = kKvSubBlock64KiB});
    if (!global_kv_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to create Global KvArena: {}", global_kv_res.error));
    }
    out->global_kv_arena_ = std::move(*global_kv_res.value);

    auto scratch_res = ScratchArena::create(
        *out->reservoir_, *out->quiescer_,
        ScratchArenaConfig{.slab_bytes = out->tier_budget_.va_scratch_bytes,
                           .encoder_region_bytes = kVmmDefaultEncoderRegionBytes});
    if (!scratch_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to create ScratchArena: {}", scratch_res.error));
    }
    out->scratch_arena_ = std::move(*scratch_res.value);

    // Resolve all tensor pointers strictly from tensors.index.
    const auto* dense_base = reinterpret_cast<const std::byte*>(out->dense_arena_.base_va());
    const uint64_t dense_bytes = dense_load_bytes;
    const uint64_t emb_bytes = emb_sec->size;
    const auto vocab_u64 = static_cast<uint64_t>(out->config_.dims.vocab_size);
    const auto hidden_u64 = static_cast<uint64_t>(out->config_.dims.hidden_size);
    const auto ffn_u64 = static_cast<uint64_t>(out->config_.dims.intermediate_size);

    const std::array<uint64_t, 2U> emb_shape{vocab_u64, hidden_u64};
    auto emb_res = resolve_bf16_tensor(tensor_idx, "model.language_model.embed_tokens.weight",
                                       "embeddings", emb_base, emb_bytes, emb_shape);
    if (!emb_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(emb_res.error));
    }
    out->embed_table_ = static_cast<const __nv_bfloat16*>(*emb_res.value);

    const std::array<uint64_t, 1U> hidden_shape{hidden_u64};
    auto fnorm_res = resolve_bf16_tensor(tensor_idx, "model.language_model.norm.weight", "dense",
                                         dense_base, dense_bytes, hidden_shape);
    if (!fnorm_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(fnorm_res.error));
    }
    out->final_norm_w_ = *fnorm_res.value;
    out->final_norm_dtype_ = kernels::WarpElemDType::BF16;

    uint64_t active_weight_bytes = 0ULL;
    if (out->uses_mxfp8_lm_head_) {
        if (lm_head_desc->section != "dense" || lm_head_desc->shape.size() != 2U ||
            lm_head_desc->shape[0] != vocab_u64 || lm_head_desc->shape[1] != hidden_u64) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                "lm_head.weight MXFP8 descriptor shape/section mismatch");
        }
        uint64_t c_end = 0ULL;
        uint64_t s_end = 0ULL;
        if (!checked_add_u64(lm_head_desc->data_offset, lm_head_desc->data_size, c_end) ||
            c_end > dense_bytes ||
            !checked_add_u64(lm_head_desc->scales_offset, lm_head_desc->scales_size, s_end) ||
            s_end > dense_bytes) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                "lm_head.weight MXFP8 payload exceeds dense section");
        }
        out->lm_head_mxfp8_ = Mxfp8WeightView{
            .codes = dense_base + lm_head_desc->data_offset,
            .scales = dense_base + lm_head_desc->scales_offset,
            .n = vocab_u64,
            .k = hidden_u64,
        };
        active_weight_bytes += lm_head_desc->data_size + lm_head_desc->scales_size;
    } else {
        out->lm_head_bf16_ = reinterpret_cast<const std::byte*>(out->embed_table_);
        active_weight_bytes += vocab_u64 * hidden_u64 * sizeof(uint16_t);
    }

    const std::array<uint64_t, 1U> scalar_shape{1ULL};
    out->layers_.resize(static_cast<size_t>(out->config_.dims.num_hidden_layers));
    for (int l = 0; l < out->config_.dims.num_hidden_layers; ++l) {
        const bool is_global = out->config_.layers.is_global[static_cast<size_t>(l)];
        const int hd = is_global ? out->config_.global_head_dim : out->config_.head_dim;
        const int n_kv =
            is_global ? out->config_.num_global_key_value_heads : out->config_.num_key_value_heads;
        const int64_t q_dim =
            static_cast<int64_t>(out->config_.dims.num_attention_heads) * static_cast<int64_t>(hd);
        const int64_t qkv_n = q_dim + (static_cast<int64_t>(is_global ? 1 : 2) *
                                       static_cast<int64_t>(n_kv) * static_cast<int64_t>(hd));
        const std::string pfx = std::format("model.language_model.layers.{}.", l);

        Gemma4LayerWeights& lw = out->layers_[static_cast<size_t>(l)];
        lw.is_global = is_global;
        lw.group_idx = out->config_.layers.group_index[static_cast<size_t>(l)];

        auto in_norm = resolve_bf16_tensor(tensor_idx, pfx + "input_layernorm.weight", "dense",
                                           dense_base, dense_bytes, hidden_shape);
        if (!in_norm.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(in_norm.error));
        }
        lw.input_layernorm_w = *in_norm.value;
        lw.input_layernorm_dtype = kernels::WarpElemDType::BF16;

        const std::string qkv_name =
            pfx + (is_global ? "self_attn.qk_proj.weight" : "self_attn.qkv_proj.weight");
        auto qkv = resolve_int4_tensor(tensor_idx, qkv_name, dense_base, dense_bytes, qkv_n,
                                       out->config_.dims.hidden_size, active_weight_bytes);
        if (!qkv.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(qkv.error));
        }
        lw.qkv_or_qk_proj = *qkv.value;

        const std::array<uint64_t, 1U> hd_shape{static_cast<uint64_t>(hd)};
        auto qn = resolve_bf16_tensor(tensor_idx, pfx + "self_attn.q_norm.weight", "dense",
                                      dense_base, dense_bytes, hd_shape);
        auto kn = resolve_bf16_tensor(tensor_idx, pfx + "self_attn.k_norm.weight", "dense",
                                      dense_base, dense_bytes, hd_shape);
        if (!qn.ok() || !kn.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                !qn.ok() ? std::move(qn.error) : std::move(kn.error));
        }
        lw.q_norm_w = static_cast<const __nv_bfloat16*>(*qn.value);
        lw.k_norm_w = static_cast<const __nv_bfloat16*>(*kn.value);

        auto o_proj = resolve_int4_tensor(tensor_idx, pfx + "self_attn.o_proj.weight", dense_base,
                                          dense_bytes, out->config_.dims.hidden_size, q_dim,
                                          active_weight_bytes);
        if (!o_proj.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(o_proj.error));
        }
        lw.o_proj = *o_proj.value;

        auto post_attn = resolve_bf16_tensor(tensor_idx, pfx + "post_attention_layernorm.weight",
                                             "dense", dense_base, dense_bytes, hidden_shape);
        auto pre_ffw = resolve_bf16_tensor(tensor_idx, pfx + "pre_feedforward_layernorm.weight",
                                           "dense", dense_base, dense_bytes, hidden_shape);
        auto post_ffw = resolve_bf16_tensor(tensor_idx, pfx + "post_feedforward_layernorm.weight",
                                            "dense", dense_base, dense_bytes, hidden_shape);
        auto lscalar = resolve_bf16_tensor(tensor_idx, pfx + "layer_scalar", "dense", dense_base,
                                           dense_bytes, scalar_shape);
        if (!post_attn.ok() || !pre_ffw.ok() || !post_ffw.ok() || !lscalar.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("layer {} missing or non-BF16 norm/layer_scalar weight", l));
        }
        lw.post_attn_norm_w = *post_attn.value;
        lw.post_attn_norm_dtype = kernels::WarpElemDType::BF16;
        lw.pre_ffw_norm_w = *pre_ffw.value;
        lw.pre_ffw_norm_dtype = kernels::WarpElemDType::BF16;
        lw.post_ffw_norm_w = *post_ffw.value;
        lw.post_ffw_norm_dtype = kernels::WarpElemDType::BF16;
        lw.layer_scalar = *lscalar.value;
        lw.layer_scalar_dtype = kernels::WarpElemDType::BF16;

        auto gate_up = resolve_int4_tensor(tensor_idx, pfx + "mlp.gate_up_proj.weight", dense_base,
                                           dense_bytes, static_cast<int64_t>(ffn_u64 * 2ULL),
                                           out->config_.dims.hidden_size, active_weight_bytes);
        auto down = resolve_int4_tensor(tensor_idx, pfx + "mlp.down_proj.weight", dense_base,
                                        dense_bytes, out->config_.dims.hidden_size,
                                        static_cast<int64_t>(ffn_u64), active_weight_bytes);
        if (!gate_up.ok() || !down.ok()) {
            return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
                std::format("layer {} missing MLP INT4 weight", l));
        }
        lw.gate_up_proj = *gate_up.value;
        lw.down_proj = *down.value;
    }

    // Build and upload SWA & Global RoPE tables into VA_Scratch.
    const int swa_rot_pairs = static_cast<int>(std::llround(
        static_cast<double>(out->config_.head_dim / 2) * out->config_.rope.sliding_partial_factor));
    const int global_rot_pairs =
        static_cast<int>(std::llround(static_cast<double>(out->config_.global_head_dim / 2) *
                                      out->config_.rope.full_partial_factor));

    auto swa_rope = build_and_upload_rope_table(
        out->scratch_arena_, out->config_.head_dim, swa_rot_pairs, out->config_.rope.sliding_theta,
        options.scheduler.max_context_tokens, init_stream.get());
    if (!swa_rope.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(swa_rope.error));
    }
    out->swa_rope_tab_ = *swa_rope.value;

    auto global_rope = build_and_upload_rope_table(
        out->scratch_arena_, out->config_.global_head_dim, global_rot_pairs,
        out->config_.rope.full_theta, options.scheduler.max_context_tokens, init_stream.get());
    if (!global_rope.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::move(global_rope.error));
    }
    out->global_rope_tab_ = *global_rope.value;

    // Initialize cuBLASLt workspace, pipeline, and prepare lm_head GEMM on real weights.
    const CublasLtWorkspaceLayout ws_layout = derive_cublaslt_workspace_layout(out->tier_budget_);
    auto ws_res = CudaDeviceArena::allocate(ws_layout.per_workspace_bytes);
    if (!ws_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("failed to allocate cuBLASLt workspace: {}", ws_res.error));
    }
    out->cublaslt_workspace_ = std::move(*ws_res.value);
    if (const warp_status_t st = out->cublaslt_pipeline_.init(
            CublasLtSession::shared(), static_cast<std::byte*>(out->cublaslt_workspace_.data()),
            out->cublaslt_workspace_.size());
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            std::format("CublasLtPipelineState::init failed (status={})", static_cast<int>(st)));
    }

    out->lm_head_key_ = CublasLtAlgoKey{
        .precision = out->uses_mxfp8_lm_head_ ? CublasLtPrecision::MXFP8 : CublasLtPrecision::BF16,
        .n = vocab_u64,
        .k = hidden_u64,
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
    };
    const CublasLtPrepareSpec lm_spec{
        .key = out->lm_head_key_,
        .weight_sample = out->uses_mxfp8_lm_head_ ? out->lm_head_mxfp8_.codes : out->lm_head_bf16_,
        .weight_scale_sample = out->uses_mxfp8_lm_head_ ? out->lm_head_mxfp8_.scales : nullptr,
    };
    if (const warp_status_t st = out->cublaslt_executor_.prepare_one(out->cublaslt_pipeline_,
                                                                     lm_spec, init_stream.get());
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(std::format(
            "CublasLtExecutor::prepare_one failed for lm_head (status={})", static_cast<int>(st)));
    }
    if (cudaStreamSynchronize(init_stream.get()) != cudaSuccess) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "failed to synchronize init stream after weight/RoPE/cuBLASLt setup");
    }

    size_t free_now = 0U;
    size_t total_now = 0U;
    if (cudaMemGetInfo(&free_now, &total_now) != cudaSuccess) {
        return Result<std::unique_ptr<Gemma4_12bWeights>>::failure(
            "cudaMemGetInfo failed after Gemma 4 weight load");
    }
    const uint64_t pinned_mmu = PinnedHostMemory::global().active_mmu_vram_overhead_bytes();
    const uint64_t reserved = out->prober_result_.desktop_reserve_bytes + pinned_mmu +
                              out->tier_budget_.cuda_graphs_pool_bytes;
    const uint64_t avail_vram = sat_sub_u64(static_cast<uint64_t>(free_now), reserved);
    const uint64_t live_cap = 1ULL + static_cast<uint64_t>(out->reservoir_->created_pages()) +
                              (avail_vram / kVmmPageBytes);
    out->reservoir_->set_max_pages(std::min(out->reservoir_->max_pages(), live_cap));

    const uint64_t vram_weights_bytes =
        (out->dense_arena_.mapped_pages() + out->embed_vram_arena_.mapped_pages()) * kVmmPageBytes;
    const uint64_t swa_active_bytes = attn::estimate_model_kv_bytes(
        out->config_.num_swa_layers, out->swa_attn_cfg_, 0, out->global_attn_cfg_,
        options.scheduler.max_context_tokens, 1);

    out->model_info_ = scheduler::EngineModelInfo{
        .model_id = out->config_.model_id,
        .vocab_size = out->config_.dims.vocab_size,
        .hidden_size = out->config_.dims.hidden_size,
        .num_layers = out->config_.dims.num_hidden_layers,
        .max_context_tokens = options.scheduler.max_context_tokens,
        .uses_mxfp8_lm_head = out->uses_mxfp8_lm_head_,
        .vram_weights_bytes = vram_weights_bytes,
        .active_weight_bytes_per_token = active_weight_bytes,
        .kv_bytes_per_token_per_seq = static_cast<uint64_t>(out->config_.num_global_layers) *
                                      static_cast<uint64_t>(global_geom.bytes_per_token_total),
        .swa_active_kv_bytes_per_seq = swa_active_bytes,
    };

    return Result<std::unique_ptr<Gemma4_12bWeights>>::success(std::move(out));
}

} // namespace warp::models::gemma4_12b
