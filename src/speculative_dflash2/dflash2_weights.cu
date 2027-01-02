#include "dflash2_weights.hpp"

#include "warp/checked_math.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::speculative_dflash2 {
namespace {

inline constexpr size_t kDefaultMinSlotsVa = 64U;
inline constexpr size_t kScratchAlign = static_cast<size_t>(kWarpPlaneAlign); // 256 B

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

[[nodiscard]] bool is_aligned_256(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (kScratchAlign - 1U)) == 0U;
}

[[nodiscard]] size_t pages_for_slots(size_t num_slots, uint64_t slot_ring_bytes) noexcept {
    uint64_t total_bytes = 0ULL;
    uint64_t rounded = 0ULL;
    if (!checked_mul_u64(static_cast<uint64_t>(num_slots), slot_ring_bytes, total_bytes) ||
        !checked_align_up_pow2(total_bytes, kVmmPageBytes, rounded)) {
        return 0U;
    }
    return static_cast<size_t>(rounded / kVmmPageBytes);
}

[[nodiscard]] uint64_t slots_va_bytes_for(size_t min_slots, uint64_t slot_ring_bytes) noexcept {
    const size_t va_slots = std::max(min_slots, kDefaultMinSlotsVa);
    uint64_t total_bytes = 0ULL;
    uint64_t rounded = 0ULL;
    if (checked_mul_u64(static_cast<uint64_t>(va_slots), slot_ring_bytes, total_bytes) &&
        checked_align_up_pow2(total_bytes, kVmmPageBytes, rounded)) {
        return rounded;
    }
    if (!checked_mul_u64(static_cast<uint64_t>(min_slots), slot_ring_bytes, total_bytes) ||
        !checked_align_up_pow2(total_bytes, kVmmPageBytes, rounded)) {
        return 0ULL;
    }
    return rounded;
}

[[nodiscard]] Result<const __nv_bfloat16*>
resolve_bf16_body_tensor(const WarpTensorIndex& idx, std::string_view name, const std::byte* base,
                         uint64_t body_bytes, std::span<const uint64_t> expected_shape,
                         bool require_256_align) {
    const WarpTensorDesc* desc = idx.find(name);
    if (desc == nullptr) {
        return Result<const __nv_bfloat16*>::failure(
            std::format("missing DFlash 2 tensor '{}'", name));
    }
    if (desc->section != kSectionDrafterDflash2 || desc->codec != WarpCodec::BF16) {
        return Result<const __nv_bfloat16*>::failure(
            std::format("DFlash 2 tensor '{}' expected {}/BF16 (got {}/{})", name,
                        kSectionDrafterDflash2, desc->section, warp_codec_name(desc->codec)));
    }
    if (desc->shape.size() != expected_shape.size() ||
        !std::equal(desc->shape.begin(), desc->shape.end(), expected_shape.begin())) {
        return Result<const __nv_bfloat16*>::failure(
            std::format("DFlash 2 tensor '{}' shape mismatch", name));
    }
    uint64_t elem_count = 1ULL;
    for (const uint64_t d : expected_shape) {
        if (!checked_mul_u64(elem_count, d, elem_count)) {
            return Result<const __nv_bfloat16*>::failure(
                std::format("DFlash 2 tensor '{}' element count overflow", name));
        }
    }
    uint64_t expected_bytes = 0ULL;
    uint64_t end_off = 0ULL;
    if (!checked_mul_u64(elem_count, sizeof(uint16_t), expected_bytes) ||
        desc->data_size != expected_bytes ||
        !checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > body_bytes) {
        return Result<const __nv_bfloat16*>::failure(
            std::format("DFlash 2 tensor '{}' payload exceeds body bounds", name));
    }
    const std::byte* ptr = base + desc->data_offset;
    if (require_256_align && !is_aligned_256(ptr)) {
        return Result<const __nv_bfloat16*>::failure(
            std::format("DFlash 2 tensor '{}' is not 256-byte aligned", name));
    }
    return Result<const __nv_bfloat16*>::success(reinterpret_cast<const __nv_bfloat16*>(ptr));
}

struct PendingFp8ScaleRef {
    Dflash2LinearWeight* weight = nullptr;
    size_t scale_slot = 0U;
};

[[nodiscard]] Result<Dflash2LinearWeight>
resolve_body_linear(const WarpTensorIndex& idx, std::string_view name, const std::byte* base,
                    uint64_t body_bytes, Dflash2BodyCodec body_codec, int64_t expected_n,
                    int64_t expected_k, std::vector<float>& fp8_host_scales,
                    std::vector<PendingFp8ScaleRef>& fp8_pending,
                    Dflash2LinearWeight& target_slot) {
    const WarpTensorDesc* desc = idx.find(name);
    if (desc == nullptr) {
        return Result<Dflash2LinearWeight>::failure(
            std::format("missing DFlash 2 linear '{}'", name));
    }
    const WarpCodec expected_codec = (body_codec == Dflash2BodyCodec::Nvfp4Planes)
                                         ? WarpCodec::NVFP4_PLANES
                                         : WarpCodec::FP8;
    if (desc->section != kSectionDrafterDflash2 || desc->codec != expected_codec) {
        return Result<Dflash2LinearWeight>::failure(
            std::format("DFlash 2 linear '{}' expected {}/{} (got {}/{})", name,
                        kSectionDrafterDflash2, warp_codec_name(expected_codec), desc->section,
                        warp_codec_name(desc->codec)));
    }
    if (desc->shape.size() != 2U || desc->shape[0] != static_cast<uint64_t>(expected_n) ||
        desc->shape[1] != static_cast<uint64_t>(expected_k)) {
        return Result<Dflash2LinearWeight>::failure(
            std::format("DFlash 2 linear '{}' expected shape [{}, {}]", name, expected_n,
                        expected_k));
    }
    if (!std::isfinite(desc->global_scale) || desc->global_scale <= 0.0F) {
        return Result<Dflash2LinearWeight>::failure(
            std::format("DFlash 2 linear '{}' missing finite positive global_scale", name));
    }

    uint64_t codes_end = 0ULL;
    if (!checked_add_u64(desc->data_offset, desc->data_size, codes_end) || codes_end > body_bytes) {
        return Result<Dflash2LinearWeight>::failure(
            std::format("DFlash 2 linear '{}' codes exceed body bounds", name));
    }
    const std::byte* codes_ptr = base + desc->data_offset;
    if (!is_aligned_256(codes_ptr)) {
        return Result<Dflash2LinearWeight>::failure(
            std::format("DFlash 2 linear '{}' codes are not 256-byte aligned", name));
    }

    const std::byte* scales_ptr = nullptr;
    if (body_codec == Dflash2BodyCodec::Nvfp4Planes) {
        const uint64_t exp_codes =
            warp_nvfp4_codes_bytes(static_cast<uint64_t>(expected_n),
                                   static_cast<uint64_t>(expected_k));
        const uint64_t exp_scales =
            warp_nvfp4_scale_bytes(static_cast<uint64_t>(expected_n),
                                   static_cast<uint64_t>(expected_k));
        uint64_t scales_end = 0ULL;
        if (exp_codes == 0ULL || exp_scales == 0ULL || desc->data_size != exp_codes ||
            desc->scales_size != exp_scales ||
            !checked_add_u64(desc->scales_offset, desc->scales_size, scales_end) ||
            scales_end > body_bytes) {
            return Result<Dflash2LinearWeight>::failure(
                std::format("DFlash 2 NVFP4 linear '{}' payload/scale bounds invalid", name));
        }
        scales_ptr = base + desc->scales_offset;
        if (!is_aligned_256(scales_ptr)) {
            return Result<Dflash2LinearWeight>::failure(
                std::format("DFlash 2 NVFP4 linear '{}' scales are not 256-byte aligned", name));
        }
    } else {
        uint64_t exp_codes = 0ULL;
        if (!checked_mul_u64(static_cast<uint64_t>(expected_n), static_cast<uint64_t>(expected_k),
                             exp_codes) ||
            desc->data_size != exp_codes) {
            return Result<Dflash2LinearWeight>::failure(
                std::format("DFlash 2 FP8 linear '{}' payload size mismatch", name));
        }
        const size_t slot = fp8_host_scales.size();
        fp8_host_scales.push_back(desc->global_scale);
        fp8_pending.push_back(PendingFp8ScaleRef{.weight = &target_slot, .scale_slot = slot});
    }

    target_slot = Dflash2LinearWeight{
        .codes = codes_ptr,
        .scales = scales_ptr,
        .global_scale = desc->global_scale,
        .n = expected_n,
        .k = expected_k,
        .codec = body_codec,
    };
    return Result<Dflash2LinearWeight>::success(target_slot);
}

[[nodiscard]] Result<uint64_t>
resolve_codebook_rel_offset(const WarpTensorIndex& idx, std::string_view name,
                            uint64_t vram_body_bytes, uint64_t section_size, uint64_t vocab_size,
                            uint64_t selector_rank) {
    const WarpTensorDesc* desc = idx.find(name);
    if (desc == nullptr) {
        return Result<uint64_t>::failure(std::format("missing DFlash 2 codebook '{}'", name));
    }
    if (desc->section != kSectionDrafterDflash2 || desc->codec != WarpCodec::BF16) {
        return Result<uint64_t>::failure(
            std::format("DFlash 2 codebook '{}' expected {}/BF16", name, kSectionDrafterDflash2));
    }
    if (desc->shape.size() != 2U || desc->shape[0] != vocab_size ||
        desc->shape[1] != selector_rank) {
        return Result<uint64_t>::failure(std::format(
            "DFlash 2 codebook '{}' expected shape [{}, {}]", name, vocab_size, selector_rank));
    }
    uint64_t expected_bytes = 0ULL;
    uint64_t end_off = 0ULL;
    if (!checked_mul_u64(vocab_size, selector_rank * sizeof(uint16_t), expected_bytes) ||
        desc->data_size != expected_bytes || desc->data_offset < vram_body_bytes ||
        !checked_add_u64(desc->data_offset, desc->data_size, end_off) || end_off > section_size) {
        return Result<uint64_t>::failure(
            std::format("DFlash 2 codebook '{}' out of pinned codebook range", name));
    }
    return Result<uint64_t>::success(desc->data_offset - vram_body_bytes);
}

void try_build_kv_slice_from_qkv(const Dflash2LinearWeight& qkv, int64_t q_dim, int64_t kv_dim,
                                 Dflash2LinearWeight& out_kv_slice, bool& out_has_slice) noexcept {
    out_kv_slice = Dflash2LinearWeight{};
    out_has_slice = false;

    const int64_t kv_total = kv_dim * 2LL;
    if (qkv.codec == Dflash2BodyCodec::Nvfp4Planes) {
        if ((q_dim % kernels::kNvfp4GemmRowAlign) != 0LL ||
            (kv_total % kernels::kNvfp4GemmRowAlign) != 0LL) {
            return;
        }
        const uint64_t codes_off =
            warp_nvfp4_codes_bytes(static_cast<uint64_t>(q_dim), static_cast<uint64_t>(qkv.k));
        const size_t scales_off = warp_nvfp4_scale_index(static_cast<uint64_t>(q_dim), 0ULL,
                                                         static_cast<uint64_t>(qkv.k));
        const std::byte* k_codes = qkv.codes + codes_off;
        const std::byte* k_scales = qkv.scales + scales_off;
        if (!is_aligned_256(k_codes) || !is_aligned_256(k_scales)) {
            return;
        }
        out_kv_slice = Dflash2LinearWeight{
            .codes = k_codes,
            .scales = k_scales,
            .global_scale = qkv.global_scale,
            .n = kv_total,
            .k = qkv.k,
            .codec = qkv.codec,
        };
        out_has_slice = true;
        return;
    }

    if ((q_dim % kernels::kFp8GemmRowAlign) != 0LL ||
        (kv_total % kernels::kFp8GemmRowAlign) != 0LL) {
        return;
    }
    const std::byte* k_codes =
        qkv.codes + (static_cast<size_t>(q_dim) * static_cast<size_t>(qkv.k));
    if (!is_aligned_256(k_codes)) {
        return;
    }
    out_kv_slice = Dflash2LinearWeight{
        .codes = k_codes,
        .scales = qkv.scales, // resolved together with qkv when FP8 scale table is bound
        .global_scale = qkv.global_scale,
        .n = kv_total,
        .k = qkv.k,
        .codec = qkv.codec,
    };
    out_has_slice = true;
}

[[nodiscard]] bool push_aligned(size_t& cursor, size_t bytes, size_t& out_off) noexcept {
    if (!checked_align_up_pow2(cursor, kScratchAlign, out_off)) {
        return false;
    }
    return checked_add(out_off, std::max<size_t>(1U, bytes), cursor);
}

} // namespace

DFlash2Weights::~DFlash2Weights() noexcept {
    release_ctx_staging();
}

Result<std::unique_ptr<DFlash2Weights>>
DFlash2Weights::create(const WarpFile& warp_file, PhysicalPageReservoir& reservoir,
                       StreamQuiescer& quiescer, size_t max_batch, bool start_mapped) {
    if (max_batch == 0U) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            "DFlash2Weights::create requires max_batch > 0");
    }

    const SectionEntry* sec_dflash2 = warp_file.find_section(kSectionDrafterDflash2);
    if (sec_dflash2 == nullptr || sec_dflash2->size == 0ULL) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            ".warp file missing non-empty 'drafter/dflash2' section");
    }
    const SectionEntry* sec_vocab = warp_file.find_section(kSectionDrafterVocab);
    if (sec_vocab == nullptr || sec_vocab->size == 0ULL) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            ".warp file missing non-empty 'drafter/vocab' section");
    }
    if ((sec_dflash2->offset % kWarpAlign4K) != 0ULL) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            "drafter/dflash2 section offset must be 4 KiB aligned");
    }

    auto meta_res = warp_file.read_section_text("meta");
    if (!meta_res.ok()) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            std::format("failed to read .warp meta section: {}", meta_res.error));
    }

    Dflash2Config cfg{};
    if (const warp_status_t st = parse_dflash2_config_from_meta_json(*meta_res.value, cfg);
        st != WARP_OK) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            std::format("failed to parse DFlash 2 meta.drafter (status={})", static_cast<int>(st)));
    }

    uint64_t expected_sec_size = 0ULL;
    if (!checked_add_u64(cfg.vram_body_bytes, cfg.pinned_codebook_bytes, expected_sec_size) ||
        sec_dflash2->size != expected_sec_size) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            std::format("drafter/dflash2 section size ({}) != vram_body_bytes ({}) + "
                        "pinned_codebook_bytes ({})",
                        sec_dflash2->size, cfg.vram_body_bytes, cfg.pinned_codebook_bytes));
    }

    auto vocab_bytes_res = warp_file.read_section_bytes(kSectionDrafterVocab);
    if (!vocab_bytes_res.ok()) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            std::format("failed to read drafter/vocab section: {}", vocab_bytes_res.error));
    }
    const std::span<const uint8_t> vocab_u8(
        reinterpret_cast<const uint8_t*>(vocab_bytes_res.value->data()),
        vocab_bytes_res.value->size());
    Dflash2VocabTable vocab_table{};
    if (const warp_status_t st = parse_dflash2_vocab_section(vocab_u8, vocab_table);
        st != WARP_OK) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            std::format("failed to parse drafter/vocab section (status={})", static_cast<int>(st)));
    }
    if (vocab_table.vocab_size != cfg.vocab_size ||
        vocab_table.shortlist_count != cfg.vocab_shortlist_size ||
        vocab_table.ctx_ring_rows != cfg.ctx_ring_rows ||
        vocab_table.padded_rows != cfg.padded_head_rows) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            "drafter/vocab geometry disagrees with meta.drafter");
    }

    Dflash2Footprint footprint{};
    if (const warp_status_t st =
            compute_dflash2_footprint(cfg, max_batch, footprint, kDflash2DefaultTapPrefillCap,
                                      kDflash2DefaultTapDecodeCap);
        st != WARP_OK) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(std::format(
            "failed to compute DFlash 2 footprint (status={})", static_cast<int>(st)));
    }

    hc::LayerTapConfig tap_cfg{};
    tap_cfg.tap_layers.fill(0U);
    for (uint32_t i = 0U; i < cfg.num_target_layers; ++i) {
        tap_cfg.tap_layers[i] = cfg.target_layer_ids[i] + 1U;
    }
    tap_cfg.num_tap_layers = cfg.num_target_layers;
    tap_cfg.hidden_size = cfg.hidden_size;
    tap_cfg.prefill_lane_capacity = kDflash2DefaultTapPrefillCap;
    tap_cfg.decode_lane_capacity = kDflash2DefaultTapDecodeCap;

    hc::LayerTapLayout tap_layout{};
    if (const warp_status_t st = hc::compute_layer_tap_layout(tap_cfg, tap_layout); st != WARP_OK) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(std::format(
            "failed to compute DFlash 2 LayerTapLayout (status={})", static_cast<int>(st)));
    }

    auto idx_res = warp_file.load_tensor_index();
    if (!idx_res.ok()) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            std::format("failed to load tensors.index: {}", idx_res.error));
    }
    const WarpTensorIndex& idx = *idx_res.value;

    const uint64_t slots_va_bytes = slots_va_bytes_for(max_batch, footprint.vram_slot_ring_bytes);
    if (slots_va_bytes == 0ULL) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            "DFlash 2 slots VirtualArena size overflow");
    }

    auto fixed_res = VirtualArena::create(reservoir, quiescer,
                                          VirtualArenaConfig{
                                              .virtual_bytes = footprint.vram_fixed_vmm_bytes,
                                              .trailing_guard_pages = 1U,
                                              .internal_guard_pages = {},
                                          });
    if (!fixed_res.ok()) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            std::format("failed to reserve DFlash 2 fixed VirtualArena: {}", fixed_res.error));
    }

    auto slots_res = VirtualArena::create(reservoir, quiescer,
                                          VirtualArenaConfig{
                                              .virtual_bytes = slots_va_bytes,
                                              .trailing_guard_pages = 1U,
                                              .internal_guard_pages = {},
                                          });
    if (!slots_res.ok()) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            std::format("failed to reserve DFlash 2 slots VirtualArena: {}", slots_res.error));
    }

    auto out = std::make_unique<DFlash2Weights>(PrivateTag{});
    out->warp_path_ = warp_file.path();
    out->reservoir_ = &reservoir;
    out->quiescer_ = &quiescer;
    out->section_offset_ = sec_dflash2->offset;
    out->section_size_ = sec_dflash2->size;
    out->config_ = cfg;
    out->footprint_ = footprint;
    out->vocab_table_ = std::move(vocab_table);
    out->layer_tap_cfg_ = tap_cfg;
    out->tap_layout_ = tap_layout;
    out->max_batch_ = max_batch;
    out->fixed_arena_ = std::move(*fixed_res.value);
    out->slots_arena_ = std::move(*slots_res.value);

    const int64_t kv_dim =
        static_cast<int64_t>(cfg.num_kv_heads) * static_cast<int64_t>(cfg.head_dim);
    out->per_layer_kv_elems_ = static_cast<int64_t>(footprint.ring_capacity_cells) * kv_dim;
    out->ring_slot_stride_elems_ =
        static_cast<int64_t>(footprint.vram_slot_ring_bytes / sizeof(__nv_bfloat16));

    if (const warp_status_t st = out->ctx_rows_.init(out->vocab_table_); st != WARP_OK) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            std::format("failed to initialize Dflash2CtxRows (status={})", static_cast<int>(st)));
    }

    // Resolve all VRAM body tensor views against fixed_arena_.base_va() [0, vram_body_bytes).
    auto* const fixed_base = reinterpret_cast<std::byte*>(out->fixed_arena_.base_va());
    const uint64_t body_bytes = cfg.vram_body_bytes;
    const auto h_u64 = static_cast<uint64_t>(cfg.hidden_size);
    const auto inter_u64 = static_cast<uint64_t>(cfg.intermediate_size);
    const auto q_dim_u64 =
        static_cast<uint64_t>(cfg.num_heads) * static_cast<uint64_t>(cfg.head_dim);
    const auto kv_dim_u64 =
        static_cast<uint64_t>(cfg.num_kv_heads) * static_cast<uint64_t>(cfg.head_dim);
    const auto conv_proj_rows =
        4ULL * static_cast<uint64_t>(cfg.hidden_size / cfg.conv_group_size);
    const auto fc_in_cols =
        static_cast<int64_t>(cfg.num_target_layers) * static_cast<int64_t>(cfg.hidden_size);

    std::vector<PendingFp8ScaleRef> fp8_pending;
    out->layers_.resize(cfg.num_layers);

    if (auto r = resolve_body_linear(idx, "drafter.dflash2.fc.weight", fixed_base, body_bytes,
                                     cfg.body_codec, static_cast<int64_t>(h_u64), fc_in_cols,
                                     out->fp8_host_scales_, fp8_pending, out->fc_);
        !r.ok()) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(r.error));
    }

    const std::array<uint64_t, 1U> hidden_1d{h_u64};
    const std::array<uint64_t, 1U> head_1d{static_cast<uint64_t>(cfg.head_dim)};
    const std::array<uint64_t, 3U> conv_base_3d{2ULL, static_cast<uint64_t>(cfg.conv_kernel_size),
                                                h_u64};
    const std::array<uint64_t, 2U> conv_proj_2d{conv_proj_rows, h_u64};
    const std::array<uint64_t, 2U> sel_proj_2d{static_cast<uint64_t>(cfg.selector_rank), h_u64};

    auto hnorm_res = resolve_bf16_body_tensor(idx, "drafter.dflash2.hidden_norm.weight", fixed_base,
                                              body_bytes, hidden_1d, false);
    if (!hnorm_res.ok()) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(hnorm_res.error));
    }
    out->hidden_norm_w_ = *hnorm_res.value;

    auto fnorm_res = resolve_bf16_body_tensor(idx, "drafter.dflash2.norm.weight", fixed_base,
                                              body_bytes, hidden_1d, false);
    if (!fnorm_res.ok()) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(fnorm_res.error));
    }
    out->final_norm_w_ = *fnorm_res.value;

    auto sproj_res = resolve_bf16_body_tensor(
        idx, "drafter.dflash2.candidate_selector.hidden_projection.weight", fixed_base, body_bytes,
        sel_proj_2d, true);
    if (!sproj_res.ok()) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(sproj_res.error));
    }
    out->selector_hidden_proj_w_ = *sproj_res.value;

    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        const std::string pfx = std::format("drafter.dflash2.layers.{}.", l);
        Dflash2LayerWeights& lw = out->layers_[l];

        auto in_norm = resolve_bf16_body_tensor(idx, pfx + "input_layernorm.weight", fixed_base,
                                                body_bytes, hidden_1d, false);
        auto a_base = resolve_bf16_body_tensor(idx, pfx + "attention_conv.base_kernel", fixed_base,
                                               body_bytes, conv_base_3d, false);
        auto a_proj = resolve_bf16_body_tensor(idx, pfx + "attention_conv.kernel_projection.weight",
                                               fixed_base, body_bytes, conv_proj_2d, true);
        auto q_norm = resolve_bf16_body_tensor(idx, pfx + "self_attn.q_norm.weight", fixed_base,
                                               body_bytes, head_1d, false);
        auto k_norm = resolve_bf16_body_tensor(idx, pfx + "self_attn.k_norm.weight", fixed_base,
                                               body_bytes, head_1d, false);
        auto p_norm = resolve_bf16_body_tensor(idx, pfx + "post_attention_layernorm.weight",
                                               fixed_base, body_bytes, hidden_1d, false);
        auto m_base = resolve_bf16_body_tensor(idx, pfx + "mlp_conv.base_kernel", fixed_base,
                                               body_bytes, conv_base_3d, false);
        auto m_proj = resolve_bf16_body_tensor(idx, pfx + "mlp_conv.kernel_projection.weight",
                                               fixed_base, body_bytes, conv_proj_2d, true);
        if (!in_norm.ok() || !a_base.ok() || !a_proj.ok() || !q_norm.ok() || !k_norm.ok() ||
            !p_norm.ok() || !m_base.ok() || !m_proj.ok()) {
            return Result<std::unique_ptr<DFlash2Weights>>::failure(
                std::format("failed to resolve DFlash 2 layer {} BF16 tensors", l));
        }

        lw.input_layernorm_w = *in_norm.value;
        lw.attn_conv_base_w = *a_base.value;
        lw.attn_conv_proj_w = *a_proj.value;
        lw.q_norm_w = *q_norm.value;
        lw.k_norm_w = *k_norm.value;
        lw.post_attention_layernorm_w = *p_norm.value;
        lw.mlp_conv_base_w = *m_base.value;
        lw.mlp_conv_proj_w = *m_proj.value;

        if (cfg.fused_qkv) {
            if (auto r = resolve_body_linear(
                    idx, pfx + "self_attn.qkv_proj.weight", fixed_base, body_bytes, cfg.body_codec,
                    static_cast<int64_t>(q_dim_u64 + (2ULL * kv_dim_u64)),
                    static_cast<int64_t>(h_u64), out->fp8_host_scales_, fp8_pending, lw.qkv_proj);
                !r.ok()) {
                return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(r.error));
            }
            try_build_kv_slice_from_qkv(lw.qkv_proj, static_cast<int64_t>(q_dim_u64),
                                        static_cast<int64_t>(kv_dim_u64), lw.kv_proj_slice,
                                        lw.has_sliced_kv_proj);
        } else {
            if (auto r = resolve_body_linear(idx, pfx + "self_attn.q_proj.weight", fixed_base,
                                             body_bytes, cfg.body_codec,
                                             static_cast<int64_t>(q_dim_u64),
                                             static_cast<int64_t>(h_u64), out->fp8_host_scales_,
                                             fp8_pending, lw.q_proj);
                !r.ok()) {
                return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(r.error));
            }
            if (auto r = resolve_body_linear(idx, pfx + "self_attn.k_proj.weight", fixed_base,
                                             body_bytes, cfg.body_codec,
                                             static_cast<int64_t>(kv_dim_u64),
                                             static_cast<int64_t>(h_u64), out->fp8_host_scales_,
                                             fp8_pending, lw.k_proj);
                !r.ok()) {
                return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(r.error));
            }
            if (auto r = resolve_body_linear(idx, pfx + "self_attn.v_proj.weight", fixed_base,
                                             body_bytes, cfg.body_codec,
                                             static_cast<int64_t>(kv_dim_u64),
                                             static_cast<int64_t>(h_u64), out->fp8_host_scales_,
                                             fp8_pending, lw.v_proj);
                !r.ok()) {
                return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(r.error));
            }
        }

        if (auto r = resolve_body_linear(idx, pfx + "self_attn.o_proj.weight", fixed_base,
                                         body_bytes, cfg.body_codec, static_cast<int64_t>(h_u64),
                                         static_cast<int64_t>(q_dim_u64), out->fp8_host_scales_,
                                         fp8_pending, lw.o_proj);
            !r.ok()) {
            return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(r.error));
        }

        if (cfg.fused_gate_up) {
            if (auto r = resolve_body_linear(idx, pfx + "mlp.gate_up_proj.weight", fixed_base,
                                             body_bytes, cfg.body_codec,
                                             static_cast<int64_t>(inter_u64 * 2ULL),
                                             static_cast<int64_t>(h_u64), out->fp8_host_scales_,
                                             fp8_pending, lw.gate_up_proj);
                !r.ok()) {
                return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(r.error));
            }
        } else {
            if (auto r = resolve_body_linear(idx, pfx + "mlp.gate_proj.weight", fixed_base,
                                             body_bytes, cfg.body_codec,
                                             static_cast<int64_t>(inter_u64),
                                             static_cast<int64_t>(h_u64), out->fp8_host_scales_,
                                             fp8_pending, lw.gate_proj);
                !r.ok()) {
                return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(r.error));
            }
            if (auto r = resolve_body_linear(idx, pfx + "mlp.up_proj.weight", fixed_base,
                                             body_bytes, cfg.body_codec,
                                             static_cast<int64_t>(inter_u64),
                                             static_cast<int64_t>(h_u64), out->fp8_host_scales_,
                                             fp8_pending, lw.up_proj);
                !r.ok()) {
                return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(r.error));
            }
        }

        if (auto r = resolve_body_linear(idx, pfx + "mlp.down_proj.weight", fixed_base, body_bytes,
                                         cfg.body_codec, static_cast<int64_t>(h_u64),
                                         static_cast<int64_t>(inter_u64), out->fp8_host_scales_,
                                         fp8_pending, lw.down_proj);
            !r.ok()) {
            return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(r.error));
        }
    }

    auto pred_off = resolve_codebook_rel_offset(
        idx, "drafter.dflash2.candidate_selector.predecessor_codebook", body_bytes,
        sec_dflash2->size, cfg.vocab_size, cfg.selector_rank);
    if (!pred_off.ok()) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(pred_off.error));
    }
    auto succ_off = resolve_codebook_rel_offset(
        idx, "drafter.dflash2.candidate_selector.successor_codebook", body_bytes, sec_dflash2->size,
        cfg.vocab_size, cfg.selector_rank);
    if (!succ_off.ok()) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(std::move(succ_off.error));
    }
    out->pred_cb_rel_offset_ = *pred_off.value;
    out->succ_cb_rel_offset_ = *succ_off.value;

    // Partition fixed_arena_ strictly within [0, footprint.vram_fixed_vmm_bytes):
    // [body] | [layer_tap_staging] | [base_pred_cb] | [base_succ_cb] | [col_of] | [working_scratch]
    size_t cursor = static_cast<size_t>(body_bytes);
    size_t off_tap = 0U;
    size_t off_base_pred = 0U;
    size_t off_base_succ = 0U;
    size_t off_col_of = 0U;
    size_t off_working = 0U;
    const size_t single_base_cb_bytes =
        static_cast<size_t>(footprint.vram_base_codebook_bytes / 2ULL);
    if (!push_aligned(cursor, tap_layout.total_bytes, off_tap) ||
        !push_aligned(cursor, single_base_cb_bytes, off_base_pred) ||
        !push_aligned(cursor, single_base_cb_bytes, off_base_succ) ||
        !push_aligned(cursor, static_cast<size_t>(footprint.vram_col_of_bytes), off_col_of) ||
        !checked_align_up_pow2(cursor, kScratchAlign, off_working) ||
        off_working >= out->fixed_arena_.usable_bytes()) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            "DFlash 2 fixed VirtualArena layout exceeds vram_fixed_vmm_bytes");
    }

    out->d_layer_tap_va_ = fixed_base + off_tap;
    out->d_base_pred_cb_ = reinterpret_cast<__nv_bfloat16*>(fixed_base + off_base_pred);
    out->d_base_succ_cb_ = reinterpret_cast<__nv_bfloat16*>(fixed_base + off_base_succ);
    out->d_col_of_ = reinterpret_cast<int32_t*>(fixed_base + off_col_of);
    out->d_working_scratch_va_ = fixed_base + off_working;
    out->working_scratch_bytes_ = out->fixed_arena_.usable_bytes() - off_working;

    // Carve persistent control prefix inside working_scratch (all 256 B aligned):
    // [d_row_ids] | [d_mask_embed] | [d_beta_zero] | [d_fp8_scales (if FP8)] | [drafter_scratch]
    size_t ws_cursor = 0U;
    size_t off_row_ids = 0U;
    size_t off_mask_embed = 0U;
    size_t off_beta_zero = 0U;
    size_t off_fp8_scales = 0U;
    size_t off_drafter_scratch = 0U;
    const size_t row_ids_bytes = static_cast<size_t>(cfg.padded_head_rows) * sizeof(int32_t);
    const size_t mask_embed_bytes = static_cast<size_t>(cfg.hidden_size) * sizeof(__nv_bfloat16);
    const size_t fp8_scales_bytes = out->fp8_host_scales_.size() * kScratchAlign;
    const bool ws_ok =
        push_aligned(ws_cursor, row_ids_bytes, off_row_ids) &&
        push_aligned(ws_cursor, mask_embed_bytes, off_mask_embed) &&
        push_aligned(ws_cursor, sizeof(float), off_beta_zero) &&
        ((fp8_scales_bytes == 0U) || push_aligned(ws_cursor, fp8_scales_bytes, off_fp8_scales)) &&
        checked_align_up_pow2(ws_cursor, kScratchAlign, off_drafter_scratch) &&
        off_drafter_scratch < out->working_scratch_bytes_;
    if (!ws_ok) {
        return Result<std::unique_ptr<DFlash2Weights>>::failure(
            "DFlash 2 persistent control prefix exceeds working_scratch");
    }

    out->d_row_ids_ = reinterpret_cast<int32_t*>(out->d_working_scratch_va_ + off_row_ids);
    out->d_mask_embed_ =
        reinterpret_cast<__nv_bfloat16*>(out->d_working_scratch_va_ + off_mask_embed);
    out->d_beta_zero_ = reinterpret_cast<float*>(out->d_working_scratch_va_ + off_beta_zero);
    if (fp8_scales_bytes > 0U) {
        out->d_fp8_scales_ = out->d_working_scratch_va_ + off_fp8_scales;
        for (const PendingFp8ScaleRef& ref : fp8_pending) {
            ref.weight->scales = out->d_fp8_scales_ + (ref.scale_slot * kScratchAlign);
        }
        if (cfg.fused_qkv) {
            for (Dflash2LayerWeights& lw : out->layers_) {
                if (lw.has_sliced_kv_proj) {
                    lw.kv_proj_slice.scales = lw.qkv_proj.scales;
                }
            }
        }
    }
    out->d_drafter_scratch_va_ = out->d_working_scratch_va_ + off_drafter_scratch;
    out->drafter_scratch_bytes_ = out->working_scratch_bytes_ - off_drafter_scratch;

    if (start_mapped) {
        if (const warp_status_t st = out->map_and_load_from_file(warp_file); st != WARP_OK) {
            return Result<std::unique_ptr<DFlash2Weights>>::failure(std::format(
                "failed to map and load DFlash 2 weights (status={})", static_cast<int>(st)));
        }
    }

    return Result<std::unique_ptr<DFlash2Weights>>::success(std::move(out));
}

void DFlash2Weights::release_ctx_staging() noexcept {
    if (ctx_stage_in_flight_) {
        if (ev_ctx_rows_done_ != nullptr) {
            (void)cudaEventSynchronize(ev_ctx_rows_done_);
        }
        (void)ctx_rows_.abort_stage(ctx_stage_gen_);
        ctx_stage_in_flight_ = false;
        ctx_stage_gen_ = 0ULL;
    }
    if (ev_ctx_rows_done_ != nullptr) {
        (void)cudaEventDestroy(ev_ctx_rows_done_);
        ev_ctx_rows_done_ = nullptr;
    }
    if (h_ctx_ring_stage_ != nullptr) {
        (void)cudaFreeHost(h_ctx_ring_stage_);
        h_ctx_ring_stage_ = nullptr;
    }
}

void DFlash2Weights::unmap_all_rollback() noexcept {
    release_ctx_staging();
    pinned_codebooks_ = PinnedWarpArena{};
    d_full_pred_cb_ = nullptr;
    d_full_succ_cb_ = nullptr;
    mask_embed_cached_ = false;
    mapped_ = false;
    if (slots_arena_.valid() && slots_arena_.mapped_pages() > 0U) {
        (void)slots_arena_.unmap_range(0U, slots_arena_.mapped_pages());
    }
    if (fixed_arena_.valid() && fixed_arena_.mapped_pages() > 0U) {
        (void)fixed_arena_.unmap_range(0U, fixed_arena_.mapped_pages());
    }
}

warp_status_t DFlash2Weights::map_and_load_from_file(const WarpFile& wf) noexcept {
    try {
        const size_t slot_pages = pages_for_slots(max_batch_, footprint_.vram_slot_ring_bytes);
        if (slot_pages == 0U || slot_pages > slots_arena_.usable_pages()) {
            return WARP_ERR_INVALID_ARG;
        }

        if (const warp_status_t st = fixed_arena_.map_range(0U, fixed_arena_.usable_pages());
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = slots_arena_.map_range(0U, slot_pages); st != WARP_OK) {
            unmap_all_rollback();
            return st;
        }

        // 1. Stream contiguous VRAM body [0, vram_body_bytes) directly into fixed_arena_.
        if (auto sr = WarpVramStreamer::stream_range(
                wf, section_offset_, config_.vram_body_bytes, config_.vram_body_bytes,
                reinterpret_cast<void*>(fixed_arena_.base_va()),
                static_cast<size_t>(config_.vram_body_bytes));
            !sr.ok()) {
            unmap_all_rollback();
            return WARP_ERR_IO;
        }

        // 2. Load full codebooks [vram_body_bytes, size) into PortableMapped Pinned Host RAM.
        PinnedLoadOptions pin_opts{};
        pin_opts.register_mode = HostRegisterMode::PortableMapped;
        pin_opts.register_order = RegisterOrder::PostRead;
        auto pin_res = PinnedWarpLoader::load_range(
            wf, section_offset_ + config_.vram_body_bytes, config_.pinned_codebook_bytes, pin_opts);
        if (!pin_res.ok()) {
            unmap_all_rollback();
            return WARP_ERR_OUT_OF_MEMORY;
        }
        if (pin_res.value->device_ptr() == nullptr || pin_res.value->data() == nullptr) {
            unmap_all_rollback();
            return WARP_ERR_CUDA;
        }
        pinned_codebooks_ = std::move(*pin_res.value);

        const auto* full_host = pinned_codebooks_.data();
        const auto* full_dev = static_cast<const std::byte*>(pinned_codebooks_.device_ptr());
        d_full_pred_cb_ =
            reinterpret_cast<const __nv_bfloat16*>(full_dev + pred_cb_rel_offset_);
        d_full_succ_cb_ =
            reinterpret_cast<const __nv_bfloat16*>(full_dev + succ_cb_rel_offset_);

        // 3. Gather 24,000-row VRAM base codebooks on CPU and upload H2D (0 numerical drift).
        const size_t row_bytes = static_cast<size_t>(config_.selector_rank) * sizeof(__nv_bfloat16);
        const size_t shortlist_count = vocab_table_.base_ids.size();
        const size_t single_base_bytes = shortlist_count * row_bytes;
        std::vector<std::byte> host_base_cb(single_base_bytes);

        const std::byte* const src_pred = full_host + pred_cb_rel_offset_;
        for (size_t i = 0U; i < shortlist_count; ++i) {
            const size_t tok = static_cast<size_t>(vocab_table_.base_ids[i]);
            std::memcpy(host_base_cb.data() + (i * row_bytes), src_pred + (tok * row_bytes),
                        row_bytes);
        }
        if (const cudaError_t err = cudaMemcpy(d_base_pred_cb_, host_base_cb.data(),
                                               single_base_bytes, cudaMemcpyHostToDevice);
            err != cudaSuccess) {
            unmap_all_rollback();
            return cuda_to_warp(err);
        }

        const std::byte* const src_succ = full_host + succ_cb_rel_offset_;
        for (size_t i = 0U; i < shortlist_count; ++i) {
            const size_t tok = static_cast<size_t>(vocab_table_.base_ids[i]);
            std::memcpy(host_base_cb.data() + (i * row_bytes), src_succ + (tok * row_bytes),
                        row_bytes);
        }
        if (const cudaError_t err = cudaMemcpy(d_base_succ_cb_, host_base_cb.data(),
                                               single_base_bytes, cudaMemcpyHostToDevice);
            err != cudaSuccess) {
            unmap_all_rollback();
            return cuda_to_warp(err);
        }

        // 4. Upload col_of [vocab_size].
        if (const cudaError_t err =
                cudaMemcpy(d_col_of_, vocab_table_.col_of.data(),
                           vocab_table_.col_of.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            err != cudaSuccess) {
            unmap_all_rollback();
            return cuda_to_warp(err);
        }

        // 5. Zero-initialize tap staging, working scratch, and mapped KV ring pages once at load
        //    time so initcheck stays 100% clean (including cuBLASLt TMA epilogue outputs).
        if (const cudaError_t err = cudaMemset(d_layer_tap_va_, 0, tap_layout_.total_bytes);
            err != cudaSuccess) {
            unmap_all_rollback();
            return cuda_to_warp(err);
        }
        if (const cudaError_t err = cudaMemset(d_working_scratch_va_, 0, working_scratch_bytes_);
            err != cudaSuccess) {
            unmap_all_rollback();
            return cuda_to_warp(err);
        }
        if (const cudaError_t err =
                cudaMemset(reinterpret_cast<void*>(slots_arena_.base_va()), 0,
                           slot_pages * kVmmPageBytes);
            err != cudaSuccess) {
            unmap_all_rollback();
            return cuda_to_warp(err);
        }

        // 6. Upload FP8 per-tensor weight scales (256 B-spaced for cuBLASLt) if FP8 body codec.
        if (!fp8_host_scales_.empty()) {
            std::vector<std::byte> scale_buf(fp8_host_scales_.size() * kScratchAlign,
                                             std::byte{0U});
            for (size_t i = 0U; i < fp8_host_scales_.size(); ++i) {
                std::memcpy(scale_buf.data() + (i * kScratchAlign), &fp8_host_scales_[i],
                            sizeof(float));
            }
            if (const cudaError_t err = cudaMemcpy(d_fp8_scales_, scale_buf.data(),
                                                   scale_buf.size(), cudaMemcpyHostToDevice);
                err != cudaSuccess) {
                unmap_all_rollback();
                return cuda_to_warp(err);
            }
        }

        // 7. Upload initial padded d_row_ids [base_ids, ctx_ring, -1 sentinels].
        std::vector<int32_t> init_rows(config_.padded_head_rows, -1);
        if (const warp_status_t st = ctx_rows_.build_padded_row_ids(init_rows); st != WARP_OK) {
            unmap_all_rollback();
            return st;
        }
        if (const cudaError_t err =
                cudaMemcpy(d_row_ids_, init_rows.data(), init_rows.size() * sizeof(int32_t),
                           cudaMemcpyHostToDevice);
            err != cudaSuccess) {
            unmap_all_rollback();
            return cuda_to_warp(err);
        }

        // 8. Allocate tiny pinned host staging + event for async dynamic ctx_rows updates.
        void* raw_ctx_stage = nullptr;
        if (const cudaError_t err =
                cudaHostAlloc(&raw_ctx_stage, static_cast<size_t>(config_.ctx_ring_rows) *
                                                  sizeof(int32_t),
                              cudaHostAllocPortable);
            err != cudaSuccess) {
            unmap_all_rollback();
            return cuda_to_warp(err);
        }
        h_ctx_ring_stage_ = static_cast<int32_t*>(raw_ctx_stage);

        if (const cudaError_t err =
                cudaEventCreateWithFlags(&ev_ctx_rows_done_, cudaEventDisableTiming);
            err != cudaSuccess) {
            unmap_all_rollback();
            return cuda_to_warp(err);
        }

        if (const cudaError_t err = cudaStreamSynchronize(nullptr); err != cudaSuccess) {
            unmap_all_rollback();
            return cuda_to_warp(err);
        }

        mask_embed_cached_ = false;
        mapped_ = true;
        return WARP_OK;
    } catch (const std::bad_alloc&) {
        unmap_all_rollback();
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        unmap_all_rollback();
        return WARP_ERR_INTERNAL;
    }
}

warp_status_t DFlash2Weights::set_mapped(bool mapped) noexcept {
    if (mapped == mapped_) {
        return WARP_OK;
    }
    if (!fixed_arena_.valid() || !slots_arena_.valid()) {
        return WARP_ERR_INTERNAL;
    }

    if (!mapped) {
        release_ctx_staging();
        const warp_status_t st_slots =
            (slots_arena_.mapped_pages() > 0U)
                ? slots_arena_.unmap_range(0U, slots_arena_.mapped_pages())
                : WARP_OK;
        const warp_status_t st_fixed =
            (fixed_arena_.mapped_pages() > 0U)
                ? fixed_arena_.unmap_range(0U, fixed_arena_.mapped_pages())
                : WARP_OK;
        pinned_codebooks_ = PinnedWarpArena{};
        d_full_pred_cb_ = nullptr;
        d_full_succ_cb_ = nullptr;
        mask_embed_cached_ = false;
        if (st_slots != WARP_OK) {
            return st_slots;
        }
        if (st_fixed != WARP_OK) {
            return st_fixed;
        }
        mapped_ = false;
        return WARP_OK;
    }

    try {
        auto file_res = WarpFile::open(warp_path_);
        if (!file_res.ok()) {
            return WARP_ERR_IO;
        }
        const WarpFile& wf = *file_res.value;
        const SectionEntry* sec = wf.find_section(kSectionDrafterDflash2);
        if (sec == nullptr || sec->offset != section_offset_ || sec->size != section_size_) {
            return WARP_ERR_IO;
        }
        return map_and_load_from_file(wf);
    } catch (const std::bad_alloc&) {
        unmap_all_rollback();
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        unmap_all_rollback();
        return WARP_ERR_INTERNAL;
    }
}

warp_status_t DFlash2Weights::resize_slots(size_t new_max_batch) noexcept {
    if (new_max_batch == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    if (new_max_batch == max_batch_) {
        return WARP_OK;
    }

    const size_t new_pages = pages_for_slots(new_max_batch, footprint_.vram_slot_ring_bytes);
    if (new_pages == 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    Dflash2Footprint updated_fp{};
    if (const warp_status_t st =
            compute_dflash2_footprint(config_, new_max_batch, updated_fp,
                                      kDflash2DefaultTapPrefillCap, kDflash2DefaultTapDecodeCap);
        st != WARP_OK) {
        return st;
    }

    if (!mapped_) {
        if (new_pages > slots_arena_.usable_pages()) {
            const uint64_t new_va_bytes =
                slots_va_bytes_for(new_max_batch, footprint_.vram_slot_ring_bytes);
            if (new_va_bytes == 0ULL) {
                return WARP_ERR_INVALID_ARG;
            }
            try {
                auto fresh = VirtualArena::create(*reservoir_, *quiescer_,
                                                  VirtualArenaConfig{
                                                      .virtual_bytes = new_va_bytes,
                                                      .trailing_guard_pages = 1U,
                                                      .internal_guard_pages = {},
                                                  });
                if (!fresh.ok()) {
                    return fresh.status;
                }
                slots_arena_ = std::move(*fresh.value);
            } catch (const std::bad_alloc&) {
                return WARP_ERR_OUT_OF_MEMORY;
            } catch (...) {
                return WARP_ERR_INTERNAL;
            }
        }
        max_batch_ = new_max_batch;
        footprint_ = updated_fp;
        return WARP_OK;
    }

    const size_t old_pages = slots_arena_.mapped_pages();
    if (new_pages <= slots_arena_.usable_pages()) {
        if (new_pages > old_pages) {
            if (const warp_status_t st =
                    slots_arena_.map_range(old_pages, new_pages - old_pages);
                st != WARP_OK) {
                return st;
            }
            auto* new_ptr = reinterpret_cast<void*>(slots_arena_.page_va(old_pages));
            const size_t new_bytes = (new_pages - old_pages) * kVmmPageBytes;
            if (const cudaError_t err = cudaMemset(new_ptr, 0, new_bytes); err != cudaSuccess) {
                (void)slots_arena_.unmap_range(old_pages, new_pages - old_pages);
                return cuda_to_warp(err);
            }
            if (const cudaError_t err = cudaStreamSynchronize(nullptr); err != cudaSuccess) {
                (void)slots_arena_.unmap_range(old_pages, new_pages - old_pages);
                return cuda_to_warp(err);
            }
        } else if (new_pages < old_pages) {
            if (const warp_status_t st =
                    slots_arena_.unmap_range(new_pages, old_pages - new_pages);
                st != WARP_OK) {
                return st;
            }
        }
        max_batch_ = new_max_batch;
        footprint_ = updated_fp;
        return WARP_OK;
    }

    // Need a wider VA reservation: quiesce, preserve active slots in a fresh VirtualArena, swap.
    try {
        const uint64_t new_va_bytes =
            slots_va_bytes_for(new_max_batch, footprint_.vram_slot_ring_bytes);
        if (new_va_bytes == 0ULL) {
            return WARP_ERR_INVALID_ARG;
        }
        auto fresh = VirtualArena::create(*reservoir_, *quiescer_,
                                          VirtualArenaConfig{
                                              .virtual_bytes = new_va_bytes,
                                              .trailing_guard_pages = 1U,
                                              .internal_guard_pages = {},
                                          });
        if (!fresh.ok()) {
            return fresh.status;
        }
        VirtualArena next_arena = std::move(*fresh.value);
        if (const warp_status_t st = next_arena.map_range(0U, new_pages); st != WARP_OK) {
            return st;
        }
        if (const cudaError_t err =
                cudaMemset(reinterpret_cast<void*>(next_arena.base_va()), 0,
                           new_pages * kVmmPageBytes);
            err != cudaSuccess) {
            (void)next_arena.unmap_range(0U, new_pages);
            return cuda_to_warp(err);
        }
        const size_t preserve_slots = std::min(max_batch_, new_max_batch);
        const size_t copy_bytes =
            preserve_slots * static_cast<size_t>(footprint_.vram_slot_ring_bytes);
        if (copy_bytes > 0U) {
            const warp_status_t q_st =
                quiescer_->quiesce_and_run([]() noexcept { return WARP_OK; });
            if (q_st != WARP_OK) {
                (void)next_arena.unmap_range(0U, new_pages);
                return q_st;
            }
            if (const cudaError_t err = cudaMemcpy(
                    reinterpret_cast<void*>(next_arena.base_va()),
                    reinterpret_cast<const void*>(slots_arena_.base_va()), copy_bytes,
                    cudaMemcpyDeviceToDevice);
                err != cudaSuccess) {
                (void)next_arena.unmap_range(0U, new_pages);
                return cuda_to_warp(err);
            }
        }
        if (const cudaError_t err = cudaStreamSynchronize(nullptr); err != cudaSuccess) {
            (void)next_arena.unmap_range(0U, new_pages);
            return cuda_to_warp(err);
        }
        slots_arena_ = std::move(next_arena);
        max_batch_ = new_max_batch;
        footprint_ = updated_fp;
        return WARP_OK;
    } catch (const std::bad_alloc&) {
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return WARP_ERR_INTERNAL;
    }
}

warp_status_t DFlash2Weights::cache_mask_embed(const __nv_bfloat16* d_embed_tokens_bf16,
                                               int32_t vocab_size, int32_t hidden_size,
                                               cudaStream_t stream) noexcept {
    if (!mapped_ || d_mask_embed_ == nullptr) {
        return WARP_ERR_BUSY;
    }
    if (d_embed_tokens_bf16 == nullptr || vocab_size != static_cast<int32_t>(config_.vocab_size) ||
        hidden_size != static_cast<int32_t>(config_.hidden_size)) {
        return WARP_ERR_INVALID_ARG;
    }

    const __nv_bfloat16* const src =
        d_embed_tokens_bf16 +
        (static_cast<size_t>(config_.mask_token_id) * static_cast<size_t>(config_.hidden_size));
    const size_t bytes = static_cast<size_t>(config_.hidden_size) * sizeof(__nv_bfloat16);
    if (const cudaError_t err =
            cudaMemcpyAsync(d_mask_embed_, src, bytes, cudaMemcpyDefault, stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    mask_embed_cached_ = true;
    return WARP_OK;
}

warp_status_t DFlash2Weights::sync_ctx_rows_async(cudaStream_t stream) noexcept {
    if (!mapped_ || d_row_ids_ == nullptr || h_ctx_ring_stage_ == nullptr ||
        ev_ctx_rows_done_ == nullptr) {
        return WARP_ERR_BUSY;
    }

    if (ctx_stage_in_flight_) {
        const cudaError_t q = cudaEventQuery(ev_ctx_rows_done_);
        if (q == cudaSuccess) {
            (void)ctx_rows_.complete_stage(ctx_stage_gen_);
            ctx_stage_in_flight_ = false;
            ctx_stage_gen_ = 0ULL;
        } else if (q == cudaErrorNotReady) {
            return WARP_OK;
        } else {
            (void)ctx_rows_.abort_stage(ctx_stage_gen_);
            ctx_stage_in_flight_ = false;
            ctx_stage_gen_ = 0ULL;
            return cuda_to_warp(q);
        }
    }

    const std::span<int32_t> stage_span(h_ctx_ring_stage_, config_.ctx_ring_rows);
    const std::optional<uint64_t> gen = ctx_rows_.try_begin_stage(stage_span);
    if (!gen.has_value()) {
        return WARP_OK;
    }

    int32_t* const dst = d_row_ids_ + config_.vocab_shortlist_size;
    const size_t copy_bytes = static_cast<size_t>(config_.ctx_ring_rows) * sizeof(int32_t);
    if (const cudaError_t err =
            cudaMemcpyAsync(dst, h_ctx_ring_stage_, copy_bytes, cudaMemcpyHostToDevice, stream);
        err != cudaSuccess) {
        (void)ctx_rows_.abort_stage(*gen);
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaEventRecord(ev_ctx_rows_done_, stream); err != cudaSuccess) {
        (void)ctx_rows_.abort_stage(*gen);
        return cuda_to_warp(err);
    }

    ctx_stage_in_flight_ = true;
    ctx_stage_gen_ = *gen;
    return WARP_OK;
}

__nv_bfloat16* DFlash2Weights::layer_ring_k(uint32_t layer_idx, size_t slot_idx) const noexcept {
    if (!mapped_ || layer_idx >= config_.num_layers || slot_idx >= max_batch_) {
        return nullptr;
    }
    auto* const base = reinterpret_cast<__nv_bfloat16*>(slots_arena_.base_va());
    const int64_t off = (static_cast<int64_t>(slot_idx) * ring_slot_stride_elems_) +
                        (static_cast<int64_t>(layer_idx * 2U) * per_layer_kv_elems_);
    return base + off;
}

__nv_bfloat16* DFlash2Weights::layer_ring_v(uint32_t layer_idx, size_t slot_idx) const noexcept {
    if (!mapped_ || layer_idx >= config_.num_layers || slot_idx >= max_batch_) {
        return nullptr;
    }
    auto* const base = reinterpret_cast<__nv_bfloat16*>(slots_arena_.base_va());
    const int64_t off = (static_cast<int64_t>(slot_idx) * ring_slot_stride_elems_) +
                        (static_cast<int64_t>((layer_idx * 2U) + 1U) * per_layer_kv_elems_);
    return base + off;
}

} // namespace warp::speculative_dflash2
