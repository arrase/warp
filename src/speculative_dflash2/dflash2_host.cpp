#include "dflash2_types.hpp"

#include "warp/checked_math.hpp"
#include "warp/json_parse_helpers.hpp"
#include "warp/noexcept_mutex_lock.hpp"
#include "warp/warp_format.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace warp::speculative_dflash2 {
namespace {

using warp::json_helpers::read_bool;
using warp::json_helpers::read_f64;
using warp::json_helpers::read_pos_u32;
using warp::json_helpers::read_pos_u64;
using warp::json_helpers::read_u64;

constexpr uint32_t kMaxInt32U32 = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
constexpr int64_t kMaxPrefillPromptLen = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) -
                                         static_cast<int64_t>(kDflash2BlockSize);

struct CoreFootprintBytes {
    uint64_t ring_capacity_cells = 0ULL;
    uint64_t vram_body_bytes = 0ULL;
    uint64_t vram_base_codebook_bytes = 0ULL;
    uint64_t vram_col_of_bytes = 0ULL;
    uint64_t vram_slot_ring_bytes = 0ULL;
    uint64_t pinned_full_codebook_bytes = 0ULL;
};

[[nodiscard]] bool is_valid_body_codec(Dflash2BodyCodec codec) noexcept {
    return codec == Dflash2BodyCodec::Nvfp4Planes || codec == Dflash2BodyCodec::Fp8;
}

// Validate transformer backbone dimensions, GQA divisibility, window, and block size.
[[nodiscard]] bool validate_backbone_geometry(const Dflash2Config& cfg,
                                              uint64_t& out_kv_dim) noexcept {
    if (cfg.num_layers == 0U || cfg.num_layers > kDflash2MaxLayers) {
        return false;
    }
    if (cfg.hidden_size == 0U || cfg.hidden_size > kDflash2MaxRows || cfg.intermediate_size == 0U ||
        cfg.intermediate_size > kDflash2MaxRows) {
        return false;
    }
    if (cfg.num_heads == 0U || cfg.num_kv_heads == 0U || cfg.head_dim == 0U ||
        (cfg.head_dim % 2U) != 0U || (cfg.num_heads % cfg.num_kv_heads) != 0U) {
        return false;
    }
    if (uint64_t q_dim = 0ULL; !checked_mul(static_cast<uint64_t>(cfg.num_heads),
                                            static_cast<uint64_t>(cfg.head_dim), q_dim) ||
                               !checked_mul(static_cast<uint64_t>(cfg.num_kv_heads),
                                            static_cast<uint64_t>(cfg.head_dim), out_kv_dim) ||
                               q_dim != cfg.hidden_size || out_kv_dim > kDflash2MaxRows) {
        return false;
    }
    return cfg.sliding_window != 0U && cfg.sliding_window <= kDflash2MaxRows &&
           cfg.block_size == kDflash2BlockSize;
}

// Validate dynamic convolution, candidate selector, and shortlist head row alignment.
[[nodiscard]] bool validate_selector_and_shortlist(const Dflash2Config& cfg) noexcept {
    const Dflash2ConvSelectorConfig& sel = cfg.selector;
    const Dflash2ShortlistConfig& sl = cfg.shortlist;
    if (sel.conv_kernel_size != kDflash2ConvKernelSize || sel.conv_group_size == 0U ||
        (cfg.hidden_size % sel.conv_group_size) != 0U ||
        (4ULL * (static_cast<uint64_t>(cfg.hidden_size) / sel.conv_group_size)) > kDflash2MaxRows) {
        return false;
    }
    if (sel.selector_rank == 0U || sel.selector_rank > kDflash2MaxRows ||
        sel.selector_top_k != kDflash2SelectorTopK) {
        return false;
    }
    if (cfg.vocab_size == 0U || cfg.vocab_size > kMaxInt32U32 ||
        sl.mask_token_id >= cfg.vocab_size) {
        return false;
    }
    if (uint64_t min_head_rows = 0ULL;
        !checked_add(static_cast<uint64_t>(sl.vocab_shortlist_size),
                     static_cast<uint64_t>(sl.ctx_ring_rows), min_head_rows) ||
        sl.padded_head_rows == 0U || (sl.padded_head_rows % kDflash2HeadRowAlign) != 0U ||
        static_cast<uint64_t>(sl.padded_head_rows) < min_head_rows) {
        return false;
    }
    return sl.vocab_shortlist_size >= sel.selector_top_k &&
           sl.vocab_shortlist_size <= cfg.vocab_size && sl.ctx_ring_rows != 0U;
}

// Validate normalization/RoPE invariants, body codec, and strictly ascending target tap layers.
[[nodiscard]] bool validate_norm_codec_and_taps(const Dflash2Config& cfg) noexcept {
    const Dflash2NormRopeConfig& nr = cfg.norm_rope;
    const Dflash2TargetTaps& taps = cfg.taps;
    if (nr.use_gemma_norm || !std::isfinite(nr.rms_norm_eps) || nr.rms_norm_eps <= 0.0F ||
        !std::isfinite(nr.rope_theta) || nr.rope_theta <= 0.0F ||
        !std::isfinite(nr.partial_rotary_factor) || nr.partial_rotary_factor != 1.0F ||
        !is_valid_body_codec(cfg.body_codec)) {
        return false;
    }
    if (taps.num_target_layers == 0U || taps.num_target_layers > kDflash2MaxTargetLayers) {
        return false;
    }
    if (uint64_t fc_in_cols = 0ULL;
        !checked_mul(static_cast<uint64_t>(taps.num_target_layers),
                     static_cast<uint64_t>(cfg.hidden_size), fc_in_cols) ||
        fc_in_cols > kDflash2MaxK) {
        return false;
    }
    for (uint32_t i = 1U; i < taps.num_target_layers; ++i) {
        if (taps.target_layer_ids[i] <= taps.target_layer_ids[i - 1U]) {
            return false;
        }
    }
    return true;
}

// Validate full DFlash 2 configuration and compute overflow-checked core VRAM/pinned byte sizes.
[[nodiscard]] bool validate_and_compute_core(const Dflash2Config& cfg,
                                             CoreFootprintBytes& out) noexcept {
    uint64_t kv_dim = 0ULL;
    if (!validate_backbone_geometry(cfg, kv_dim) || !validate_selector_and_shortlist(cfg) ||
        !validate_norm_codec_and_taps(cfg)) {
        return false;
    }

    uint64_t ring_cap = 0ULL;
    uint64_t slot_ring_bytes = 0ULL;
    uint64_t base_cb_bytes = 0ULL;
    uint64_t full_cb_bytes = 0ULL;
    uint64_t col_of_bytes = 0ULL;
    uint64_t aligned_body_bytes = 0ULL;

    if (!checked_add(static_cast<uint64_t>(cfg.sliding_window), kDflash2RingSlack, ring_cap) ||
        ring_cap > kMaxInt32U32 || !checked_mul(ring_cap, kv_dim, slot_ring_bytes) ||
        !checked_mul(slot_ring_bytes, uint64_t{4}, slot_ring_bytes) ||
        !checked_mul(slot_ring_bytes, static_cast<uint64_t>(cfg.num_layers), slot_ring_bytes) ||
        !checked_mul(static_cast<uint64_t>(cfg.shortlist.vocab_shortlist_size),
                     static_cast<uint64_t>(cfg.selector.selector_rank), base_cb_bytes) ||
        !checked_mul(base_cb_bytes, uint64_t{4}, base_cb_bytes) ||
        !checked_mul(static_cast<uint64_t>(cfg.vocab_size),
                     static_cast<uint64_t>(cfg.selector.selector_rank), full_cb_bytes) ||
        !checked_mul(full_cb_bytes, uint64_t{4}, full_cb_bytes) ||
        !checked_mul(static_cast<uint64_t>(cfg.vocab_size), uint64_t{sizeof(int32_t)},
                     col_of_bytes) ||
        !checked_align_up_pow2(cfg.artifact.vram_body_bytes, uint64_t{kWarpAlign4K},
                               aligned_body_bytes)) {
        return false;
    }

    if (cfg.artifact.pinned_codebook_bytes != 0ULL &&
        cfg.artifact.pinned_codebook_bytes != full_cb_bytes) {
        return false;
    }

    out = CoreFootprintBytes{
        .ring_capacity_cells = ring_cap,
        .vram_body_bytes = aligned_body_bytes,
        .vram_base_codebook_bytes = base_cb_bytes,
        .vram_col_of_bytes = col_of_bytes,
        .vram_slot_ring_bytes = slot_ring_bytes,
        .pinned_full_codebook_bytes = full_cb_bytes,
    };
    return true;
}

[[nodiscard]] bool read_optional_bool(const nlohmann::json& obj, std::string_view key,
                                      bool default_val, bool& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        out = default_val;
        return true;
    }
    if (!it->is_boolean()) {
        return false;
    }
    out = it->get<bool>();
    return true;
}

[[nodiscard]] bool parse_target_layer_ids_json(const nlohmann::json& dr,
                                               std::array<uint32_t, kDflash2MaxTargetLayers>& out,
                                               uint32_t& out_count) {
    out.fill(0U);
    out_count = 0U;

    const auto it = dr.find("target_layer_ids");
    if (it == dr.end() || !it->is_array() || it->empty() || it->size() > kDflash2MaxTargetLayers) {
        return false;
    }

    for (size_t i = 0U; i < it->size(); ++i) {
        const nlohmann::json& item = (*it)[i];
        if (item.is_boolean() || !item.is_number_integer()) {
            return false;
        }
        uint64_t val = 0ULL;
        if (item.is_number_unsigned()) {
            val = item.get<uint64_t>();
        } else {
            const int64_t signed_val = item.get<int64_t>();
            if (signed_val < 0LL) {
                return false;
            }
            val = static_cast<uint64_t>(signed_val);
        }
        if (val > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        out[i] = static_cast<uint32_t>(val);
    }
    out_count = static_cast<uint32_t>(it->size());
    return true;
}

} // namespace

warp_status_t validate_dflash2_config(const Dflash2Config& cfg) noexcept {
    CoreFootprintBytes unused{};
    return validate_and_compute_core(cfg, unused) ? WARP_OK : WARP_ERR_INVALID_ARG;
}

warp_status_t parse_dflash2_config_from_meta_json(std::string_view meta_json, Dflash2Config& out) {
    out = Dflash2Config{};
    if (meta_json.empty()) {
        return WARP_ERR_FORMAT;
    }

    const nlohmann::json doc =
        nlohmann::json::parse(meta_json.begin(), meta_json.end(), nullptr, false);
    if (doc.is_discarded() || !doc.is_object()) {
        return WARP_ERR_FORMAT;
    }

    const auto dr_it = doc.find("drafter");
    if (dr_it == doc.end() || dr_it->is_null()) {
        return WARP_ERR_NOT_FOUND;
    }
    if (!dr_it->is_object()) {
        return WARP_ERR_FORMAT;
    }
    const nlohmann::json& dr = *dr_it;

    if (const auto type_it = dr.find("type"); type_it == dr.end() || !type_it->is_string() ||
                                              type_it->get_ref<const std::string&>() != "dflash2") {
        return WARP_ERR_FORMAT;
    }

    Dflash2Config parsed{};
    uint64_t mask_id_u64 = 0ULL;
    double rms_eps = 0.0;
    double rope_theta = 0.0;
    double partial_rotary = 0.0;

    if (!read_pos_u32(dr, "num_layers", parsed.num_layers) ||
        !read_pos_u32(dr, "hidden_size", parsed.hidden_size) ||
        !read_pos_u32(dr, "intermediate_size", parsed.intermediate_size) ||
        !read_pos_u32(dr, "num_heads", parsed.num_heads) ||
        !read_pos_u32(dr, "num_kv_heads", parsed.num_kv_heads) ||
        !read_pos_u32(dr, "head_dim", parsed.head_dim) ||
        !read_pos_u32(dr, "sliding_window", parsed.sliding_window) ||
        !read_pos_u32(dr, "block_size", parsed.block_size) ||
        !read_pos_u32(dr, "conv_kernel_size", parsed.selector.conv_kernel_size) ||
        !read_pos_u32(dr, "conv_group_size", parsed.selector.conv_group_size) ||
        !read_pos_u32(dr, "selector_rank", parsed.selector.selector_rank) ||
        !read_pos_u32(dr, "selector_top_k", parsed.selector.selector_top_k) ||
        !read_u64(dr, "mask_token_id", mask_id_u64) ||
        mask_id_u64 > std::numeric_limits<uint32_t>::max() ||
        !read_pos_u32(dr, "vocab_size", parsed.vocab_size) ||
        !read_pos_u32(dr, "vocab_shortlist_size", parsed.shortlist.vocab_shortlist_size) ||
        !read_pos_u32(dr, "ctx_ring_rows", parsed.shortlist.ctx_ring_rows) ||
        !read_pos_u32(dr, "padded_head_rows", parsed.shortlist.padded_head_rows) ||
        !read_bool(dr, "is_causal", parsed.is_causal) ||
        !read_bool(dr, "use_gemma_norm", parsed.norm_rope.use_gemma_norm) ||
        !read_optional_bool(dr, "fused_qkv", false, parsed.fused_qkv) ||
        !read_optional_bool(dr, "fused_gate_up", true, parsed.fused_gate_up) ||
        !read_f64(dr, "rms_norm_eps", rms_eps) || !read_f64(dr, "rope_theta", rope_theta) ||
        !read_f64(dr, "partial_rotary_factor", partial_rotary) ||
        !read_pos_u64(dr, "vram_body_bytes", parsed.artifact.vram_body_bytes) ||
        !read_pos_u64(dr, "pinned_codebook_bytes", parsed.artifact.pinned_codebook_bytes) ||
        !parse_target_layer_ids_json(dr, parsed.taps.target_layer_ids,
                                     parsed.taps.num_target_layers)) {
        return WARP_ERR_FORMAT;
    }

    parsed.shortlist.mask_token_id = static_cast<uint32_t>(mask_id_u64);
    parsed.norm_rope.rms_norm_eps = static_cast<float>(rms_eps);
    parsed.norm_rope.rope_theta = static_cast<float>(rope_theta);
    parsed.norm_rope.partial_rotary_factor = static_cast<float>(partial_rotary);

    const auto codec_it = dr.find("body_codec");
    if (codec_it == dr.end() || !codec_it->is_string()) {
        return WARP_ERR_FORMAT;
    }
    if (const std::string_view codec_name = codec_it->get_ref<const std::string&>();
        codec_name == warp_codec_name(WarpCodec::NVFP4_PLANES)) {
        parsed.body_codec = Dflash2BodyCodec::Nvfp4Planes;
    } else if (codec_name == warp_codec_name(WarpCodec::FP8)) {
        parsed.body_codec = Dflash2BodyCodec::Fp8;
    } else {
        return WARP_ERR_FORMAT;
    }

    if ((parsed.artifact.vram_body_bytes % kWarpAlign4K) != 0ULL) {
        return WARP_ERR_FORMAT;
    }

    if (const warp_status_t st = validate_dflash2_config(parsed); st != WARP_OK) {
        return st;
    }

    out = parsed;
    return WARP_OK;
}

warp_status_t compute_dflash2_footprint(const Dflash2Config& cfg, size_t max_batch,
                                        Dflash2Footprint& out, uint32_t tap_prefill_cap,
                                        uint32_t tap_decode_cap) noexcept {
    out = Dflash2Footprint{};
    if (max_batch == 0U || tap_prefill_cap == 0U || tap_decode_cap == 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    CoreFootprintBytes core{};
    if (!validate_and_compute_core(cfg, core)) {
        return WARP_ERR_INVALID_ARG;
    }

    uint64_t tap_rows_per_layer = 0ULL;
    uint64_t tap_total_rows = 0ULL;
    uint64_t tap_elems = 0ULL;
    uint64_t tap_raw_bytes = 0ULL;
    uint64_t tap_staging_bytes = 0ULL;
    if (!checked_add(static_cast<uint64_t>(tap_prefill_cap), static_cast<uint64_t>(tap_decode_cap),
                     tap_rows_per_layer) ||
        !checked_mul(static_cast<uint64_t>(cfg.taps.num_target_layers), tap_rows_per_layer,
                     tap_total_rows) ||
        !checked_mul(tap_total_rows, static_cast<uint64_t>(cfg.hidden_size), tap_elems) ||
        !checked_mul(tap_elems, uint64_t{sizeof(uint16_t)}, tap_raw_bytes) ||
        !checked_align_up_pow2(tap_raw_bytes, kWarpPlaneAlign, tap_staging_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    uint64_t vram_fixed_raw = 0ULL;
    uint64_t vram_fixed_vmm = 0ULL;
    uint64_t all_slot_rings = 0ULL;
    uint64_t vram_slots_vmm = 0ULL;
    uint64_t vram_total_vmm = 0ULL;
    if (!checked_add(core.vram_body_bytes, core.vram_base_codebook_bytes, vram_fixed_raw) ||
        !checked_add(vram_fixed_raw, core.vram_col_of_bytes, vram_fixed_raw) ||
        !checked_add(vram_fixed_raw, tap_staging_bytes, vram_fixed_raw) ||
        !checked_add(vram_fixed_raw, kDflash2WorkingScratchBytes, vram_fixed_raw) ||
        !checked_align_up_pow2(vram_fixed_raw, uint64_t{kWarpAlign2M}, vram_fixed_vmm) ||
        !checked_mul(static_cast<uint64_t>(max_batch), core.vram_slot_ring_bytes, all_slot_rings) ||
        !checked_align_up_pow2(all_slot_rings, uint64_t{kWarpAlign2M}, vram_slots_vmm) ||
        !checked_add(vram_fixed_vmm, vram_slots_vmm, vram_total_vmm)) {
        return WARP_ERR_INVALID_ARG;
    }

    out = Dflash2Footprint{
        .ring_capacity_cells = core.ring_capacity_cells,
        .vram_body_bytes = core.vram_body_bytes,
        .vram_base_codebook_bytes = core.vram_base_codebook_bytes,
        .vram_col_of_bytes = core.vram_col_of_bytes,
        .vram_slot_ring_bytes = core.vram_slot_ring_bytes,
        .vram_tap_staging_bytes = tap_staging_bytes,
        .vram_working_scratch_bytes = kDflash2WorkingScratchBytes,
        .vram_fixed_vmm_bytes = vram_fixed_vmm,
        .vram_slots_vmm_bytes = vram_slots_vmm,
        .vram_total_vmm_bytes = vram_total_vmm,
        .pinned_full_codebook_bytes = core.pinned_full_codebook_bytes,
    };
    return WARP_OK;
}

warp_status_t parse_dflash2_vocab_section(std::span<const uint8_t> bytes, Dflash2VocabTable& out) {
    out = Dflash2VocabTable{};
    if (bytes.size() < sizeof(Dflash2VocabHeader)) {
        return WARP_ERR_FORMAT;
    }

    Dflash2VocabHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(Dflash2VocabHeader));

    if (hdr.magic != kDflash2VocabMagic || hdr.version != kDflash2VocabVersion ||
        hdr.reserved != 0U) {
        return WARP_ERR_FORMAT;
    }
    if (hdr.vocab_size == 0U || hdr.vocab_size > kMaxInt32U32 ||
        hdr.shortlist_count < kDflash2SelectorTopK || hdr.shortlist_count > hdr.vocab_size ||
        hdr.ctx_ring_rows == 0U) {
        return WARP_ERR_FORMAT;
    }

    if (uint64_t expected_padded = 0ULL;
        !checked_add(static_cast<uint64_t>(hdr.shortlist_count),
                     static_cast<uint64_t>(hdr.ctx_ring_rows), expected_padded) ||
        !checked_align_up_pow2(expected_padded, static_cast<uint64_t>(kDflash2HeadRowAlign),
                               expected_padded) ||
        (hdr.padded_rows % kDflash2HeadRowAlign) != 0U ||
        static_cast<uint64_t>(hdr.padded_rows) != expected_padded) {
        return WARP_ERR_FORMAT;
    }

    if (uint64_t expected_bytes = 0ULL;
        !checked_mul(static_cast<uint64_t>(hdr.shortlist_count), uint64_t{sizeof(uint32_t)},
                     expected_bytes) ||
        !checked_add(uint64_t{sizeof(Dflash2VocabHeader)}, expected_bytes, expected_bytes) ||
        bytes.size() != expected_bytes) {
        return WARP_ERR_FORMAT;
    }

    std::vector<uint32_t> base_ids(hdr.shortlist_count);
    std::vector col_of(hdr.vocab_size, int32_t{-1});
    for (uint32_t i = 0U; i < hdr.shortlist_count; ++i) {
        uint32_t id = 0U;
        const size_t off = sizeof(Dflash2VocabHeader) + (static_cast<size_t>(i) * sizeof(uint32_t));
        std::memcpy(&id, bytes.data() + off, sizeof(id));
        if (id >= hdr.vocab_size) {
            return WARP_ERR_FORMAT;
        }
        if (i > 0U && id <= base_ids[i - 1U]) {
            return WARP_ERR_FORMAT;
        }
        base_ids[i] = id;
        col_of[id] = static_cast<int32_t>(i);
    }

    out.vocab_size = hdr.vocab_size;
    out.shortlist_count = hdr.shortlist_count;
    out.ctx_ring_rows = hdr.ctx_ring_rows;
    out.padded_rows = hdr.padded_rows;
    out.base_ids = std::move(base_ids);
    out.col_of = std::move(col_of);
    return WARP_OK;
}

Dflash2CtxRows::Dflash2CtxRows(const Dflash2VocabTable& vocab) {
    (void)init(vocab);
}

warp_status_t Dflash2CtxRows::init(const Dflash2VocabTable& vocab) {
    const std::scoped_lock lock(mu_);
    if (stage_in_flight_) {
        return WARP_ERR_BUSY;
    }

    if (vocab.vocab_size == 0U || vocab.vocab_size > kMaxInt32U32 ||
        vocab.shortlist_count < kDflash2SelectorTopK || vocab.shortlist_count > vocab.vocab_size ||
        vocab.ctx_ring_rows == 0U || vocab.base_ids.size() != vocab.shortlist_count ||
        vocab.col_of.size() != vocab.vocab_size) {
        return WARP_ERR_INVALID_ARG;
    }

    if (uint64_t min_rows = 0ULL;
        !checked_add(static_cast<uint64_t>(vocab.shortlist_count),
                     static_cast<uint64_t>(vocab.ctx_ring_rows), min_rows) ||
        vocab.padded_rows == 0U || (vocab.padded_rows % kDflash2HeadRowAlign) != 0U ||
        static_cast<uint64_t>(vocab.padded_rows) < min_rows) {
        return WARP_ERR_INVALID_ARG;
    }

    std::vector state(vocab.vocab_size, kTokenUnlisted);
    for (uint32_t i = 0U; i < vocab.shortlist_count; ++i) {
        const uint32_t id = vocab.base_ids[i];
        if (id >= vocab.vocab_size || (i > 0U && id <= vocab.base_ids[i - 1U]) ||
            !std::cmp_equal(vocab.col_of[id], i)) {
            return WARP_ERR_INVALID_ARG;
        }
        state[id] = kTokenListed;
    }

    base_ids_ = vocab.base_ids;
    token_state_ = std::move(state);
    ring_.assign(vocab.ctx_ring_rows, -1);
    staging_ring_.assign(vocab.ctx_ring_rows, -1);
    vocab_size_ = vocab.vocab_size;
    shortlist_count_ = vocab.shortlist_count;
    ctx_ring_rows_ = vocab.ctx_ring_rows;
    padded_rows_ = vocab.padded_rows;
    active_count_ = 0U;
    write_cursor_ = 0ULL;
    generation_ = 0ULL;
    committed_generation_ = 0ULL;
    in_flight_generation_ = 0ULL;
    stage_in_flight_ = false;
    initialized_ = true;
    return WARP_OK;
}

bool Dflash2CtxRows::note_token_locked(int32_t token_id) noexcept {
    if (!initialized_ || token_id < 0 || std::cmp_greater_equal(token_id, vocab_size_)) {
        return false;
    }
    const auto idx = static_cast<size_t>(token_id);
    if (token_state_[idx] != kTokenUnlisted) {
        return false;
    }

    const auto slot_idx = static_cast<size_t>(write_cursor_ % ctx_ring_rows_);
    if (const int32_t evicted = ring_[slot_idx]; evicted >= 0) {
        token_state_[static_cast<size_t>(evicted)] = kTokenUnlisted;
    } else {
        ++active_count_;
    }
    ring_[slot_idx] = token_id;
    token_state_[idx] = kTokenInCtxRing;
    ++write_cursor_;
    ++generation_;
    return true;
}

bool Dflash2CtxRows::note_token(int32_t token_id) noexcept {
    const NoexceptMutexLock lock(mu_);
    return note_token_locked(token_id);
}

uint32_t Dflash2CtxRows::note_prompt(std::span<const int32_t> tokens,
                                     uint32_t max_prompt_rows) noexcept {
    const NoexceptMutexLock lock(mu_);
    if (!initialized_ || tokens.empty() || max_prompt_rows == 0U) {
        return 0U;
    }

    size_t from = 0U;
    uint32_t distinct = 0U;
    size_t i = tokens.size();
    while (i > 0U) {
        --i;
        const int32_t t = tokens[i];
        if (t < 0 || std::cmp_greater_equal(t, vocab_size_)) {
            continue;
        }
        const auto idx = static_cast<size_t>(t);
        if (token_state_[idx] != kTokenUnlisted) {
            continue;
        }
        if (distinct == max_prompt_rows) {
            from = i + 1U;
            break;
        }
        token_state_[idx] = kTokenPromptMark;
        ++distinct;
    }

    if (distinct == 0U) {
        return 0U;
    }

    uint32_t inserted = 0U;
    for (size_t j = from; j < tokens.size(); ++j) {
        const int32_t t = tokens[j];
        if (t < 0 || std::cmp_greater_equal(t, vocab_size_)) {
            continue;
        }
        const auto idx = static_cast<size_t>(t);
        if (token_state_[idx] != kTokenPromptMark) {
            continue;
        }
        token_state_[idx] = kTokenUnlisted;
        if (note_token_locked(t)) {
            ++inserted;
        }
    }
    return inserted;
}

warp_status_t Dflash2CtxRows::build_padded_row_ids(std::span<int32_t> out_rows) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (!initialized_ || out_rows.size() != padded_rows_) {
        return WARP_ERR_INVALID_ARG;
    }

    for (uint32_t i = 0U; i < shortlist_count_; ++i) {
        out_rows[i] = static_cast<int32_t>(base_ids_[i]);
    }
    std::ranges::copy(ring_, out_rows.subspan(shortlist_count_).begin());
    std::ranges::fill(out_rows.subspan(shortlist_count_ + ctx_ring_rows_), -1);
    return WARP_OK;
}

std::optional<uint64_t> Dflash2CtxRows::try_begin_stage_impl(std::span<int32_t> external_dst,
                                                             bool has_external_dst) noexcept {
    const NoexceptMutexLock lock(mu_);
    if (!initialized_ || stage_in_flight_ || generation_ == committed_generation_) {
        return std::nullopt;
    }
    if (has_external_dst && external_dst.size() != ctx_ring_rows_) {
        return std::nullopt;
    }
    std::ranges::copy(ring_, staging_ring_.begin());
    if (has_external_dst) {
        std::ranges::copy(ring_, external_dst.begin());
    }
    stage_in_flight_ = true;
    in_flight_generation_ = generation_;
    return in_flight_generation_;
}

std::optional<uint64_t> Dflash2CtxRows::try_begin_stage() noexcept {
    return try_begin_stage_impl({}, false);
}

std::optional<uint64_t> Dflash2CtxRows::try_begin_stage(std::span<int32_t> dst_ctx_rows) noexcept {
    return try_begin_stage_impl(dst_ctx_rows, true);
}

warp_status_t Dflash2CtxRows::complete_stage(uint64_t gen) noexcept {
    const NoexceptMutexLock lock(mu_);
    if (!initialized_ || !stage_in_flight_ || in_flight_generation_ != gen) {
        return WARP_ERR_INVALID_ARG;
    }
    committed_generation_ = gen;
    stage_in_flight_ = false;
    return WARP_OK;
}

warp_status_t Dflash2CtxRows::abort_stage(uint64_t gen) noexcept {
    const NoexceptMutexLock lock(mu_);
    if (!initialized_ || !stage_in_flight_ || in_flight_generation_ != gen) {
        return WARP_ERR_INVALID_ARG;
    }
    stage_in_flight_ = false;
    return WARP_OK;
}

void Dflash2CtxRows::reset() noexcept {
    const NoexceptMutexLock lock(mu_);
    if (!initialized_) {
        return;
    }
    bool cleared_any = false;
    for (int32_t& slot : ring_) {
        if (slot >= 0) {
            token_state_[static_cast<size_t>(slot)] = kTokenUnlisted;
            slot = -1;
            cleared_any = true;
        }
    }
    active_count_ = 0U;
    write_cursor_ = 0ULL;
    if (cleared_any) {
        ++generation_;
    }
}

bool Dflash2CtxRows::is_initialized() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return initialized_;
}

uint64_t Dflash2CtxRows::generation() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return generation_;
}

uint64_t Dflash2CtxRows::committed_generation() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return committed_generation_;
}

bool Dflash2CtxRows::stage_in_flight() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return stage_in_flight_;
}

uint32_t Dflash2CtxRows::active_ctx_count() const noexcept {
    const NoexceptMutexLock lock(mu_);
    return active_count_;
}

bool Dflash2CtxRows::is_active_ctx_token(int32_t token_id) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (!initialized_ || token_id < 0 || std::cmp_greater_equal(token_id, vocab_size_)) {
        return false;
    }
    return token_state_[static_cast<size_t>(token_id)] == kTokenInCtxRing;
}

bool Dflash2CtxRows::is_listed_token(int32_t token_id) const noexcept {
    const NoexceptMutexLock lock(mu_);
    if (!initialized_ || token_id < 0 || std::cmp_greater_equal(token_id, vocab_size_)) {
        return false;
    }
    return token_state_[static_cast<size_t>(token_id)] == kTokenListed;
}

warp_status_t compute_dflash2_prefill_tail_plan(int64_t prompt_len, uint32_t sliding_window,
                                                int64_t& out_tail_start, int32_t& out_tail_len,
                                                int32_t& out_min_pos) noexcept {
    out_tail_start = 0LL;
    out_tail_len = 0;
    out_min_pos = 0;

    if (prompt_len < 0LL || prompt_len > kMaxPrefillPromptLen || sliding_window == 0U ||
        sliding_window > kMaxInt32U32) {
        return WARP_ERR_INVALID_ARG;
    }

    const auto window = static_cast<int64_t>(sliding_window);
    const int64_t tail_len = std::min(prompt_len, window);
    const int64_t tail_start = prompt_len - tail_len;

    out_tail_start = tail_start;
    out_tail_len = static_cast<int32_t>(tail_len);
    out_min_pos = static_cast<int32_t>(tail_start);
    return WARP_OK;
}

} // namespace warp::speculative_dflash2
