#include "dflash2_drafter.hpp"
#include "dflash2_types.hpp"
#include "dflash2_weights.hpp"
#include "golden.hpp"
#include "qwen4_35b/qwen4_35b_engine.hpp"
#include "qwen4_35b/qwen4_35b_mrope.hpp"
#include "qwen4_35b/qwen4_35b_runner.hpp"
#include "warp.h"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/hash.hpp"
#include "warp/hc/hc_types.hpp"
#include "warp/scheduler/scheduler_pipe_a.hpp"
#include "warp/vmm_types.hpp"
#include "warp/warp_convert.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_vocab.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <llguidance.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warp::speculative_dflash2 {
namespace {

using models::qwen4_35b::Qwen4ImageGrid;
using models::qwen4_35b::Qwen4TargetViews;
using models::qwen4_35b::Qwen4_35bBackend;
using models::qwen4_35b::Qwen4_35bOptions;
using models::qwen4_35b::compute_qwen4_mrope_delta;
using models::qwen4_35b::make_qwen4_image_grid;
using scheduler::EngineMemorySnapshot;
using scheduler::EngineMetrics;
using scheduler::GenerationRequest;
using scheduler::MediaSpanDesc;
using scheduler::PipeAEngineFacade;
using scheduler::SchedulerConfig;
using scheduler::SchedulerPipeA;
using scheduler::StepEvent;

constexpr int32_t kTokEndOfText = 248044;
constexpr int32_t kTokImStart = 248045;
constexpr int32_t kTokImEnd = 248046;
constexpr int32_t kTokImagePad = 248056;
constexpr int32_t kVocabSize = 248320;
constexpr uint64_t kExpectedPinnedDrafterBytes = 254279680ULL;
constexpr uint64_t kExpectedSlotRingBytes = 10813440ULL; // 5 * 2 * 2112 * 2 * 128 * 2 B
constexpr uint16_t kNanBf16Bits = 0x7FC1U;
constexpr uint32_t kSentinelF32Bits = 0x7FC01234U;
constexpr int32_t kSentinelI32 = -999;

[[nodiscard]] std::filesystem::path source_root() {
    return std::filesystem::path(WARP_SOURCE_DIR);
}

[[nodiscard]] std::optional<std::filesystem::path>
resolve_dflash2_warp_path(std::string& skip_reason) {
    std::filesystem::path candidate;
    if (const char* env_path = std::getenv("WARP_DFLASH2_TEST_WARP");
        env_path != nullptr && env_path[0] != '\0') {
        candidate = std::filesystem::path(env_path);
        if (!std::filesystem::is_regular_file(candidate)) {
            skip_reason = std::format("WARP_DFLASH2_TEST_WARP does not exist: {}",
                                      candidate.string());
            return std::nullopt;
        }
    } else {
        const std::filesystem::path p23 =
            source_root() / ".warp_golden" / "phase23" / "qwen4_35b_dflash2_nvfp4.warp";
        const std::filesystem::path fallback =
            source_root() / ".warp_golden" / "qwen4:35b-a3b.warp";
        if (std::filesystem::is_regular_file(p23)) {
            candidate = p23;
        } else if (std::filesystem::is_regular_file(fallback)) {
            candidate = fallback;
        } else {
            skip_reason = std::format("missing Qwen4 DFlash 2 .warp ({} or {})", p23.string(),
                                      fallback.string());
            return std::nullopt;
        }
    }

    auto opened = WarpFile::open(candidate);
    if (!opened.ok()) {
        skip_reason = std::format("failed to open {}: {}", candidate.string(), opened.error);
        return std::nullopt;
    }
    const WarpFile& wf = *opened.value;
    if (wf.find_section(kSectionDrafterDflash2) == nullptr ||
        wf.find_section(kSectionDrafterVocab) == nullptr) {
        skip_reason = std::format(
            "{} lacks '{}' or '{}' sections (pre-Phase-23 .warp without embedded DFlash 2)",
            candidate.string(), kSectionDrafterDflash2, kSectionDrafterVocab);
        return std::nullopt;
    }
    return candidate;
}

[[nodiscard]] const warp_prober_result_t& cached_gpu_prober() {
    static const warp_prober_result_t kProber = [] {
        warp_prober_options_t p_opts{};
        p_opts.struct_size = sizeof(warp_prober_options_t);
        p_opts.device_index = 0;
        p_opts.flags = WARP_PROBER_FLAG_SKIP_BENCHMARKS;
        warp_prober_result_t res{};
        res.struct_size = sizeof(warp_prober_result_t);
        EXPECT_EQ(warp_prober_run(&p_opts, &res), WARP_OK);
        return res;
    }();
    return kProber;
}

[[nodiscard]] std::unique_ptr<core::PipelineARuntime> create_test_runtime() {
    auto rt_res = core::PipelineARuntime::create(cached_gpu_prober(), 0);
    EXPECT_TRUE(rt_res.ok()) << rt_res.error;
    return rt_res.ok() ? std::move(*rt_res.value) : nullptr;
}

[[nodiscard]] SchedulerConfig make_dflash2_scheduler_cfg(int max_batch = 1, int max_context = 2048,
                                                         int max_chunk = 128,
                                                         warp_speculative_mode_t spec =
                                                             WARP_SPECULATIVE_ENABLED,
                                                         bool enable_prefix_cache = false) {
    SchedulerConfig cfg{};
    cfg.max_batch = max_batch;
    cfg.max_context_tokens = max_context;
    cfg.max_chunk_tokens = max_chunk;
    cfg.eval_lm_head_micro_batch = 8;
    cfg.enable_prefix_cache = enable_prefix_cache;
    cfg.enable_cuda_graphs = false;
    cfg.speculative = spec;
    cfg.vision_mode = WARP_VISION_MODE_ENCODER_REGION;
    cfg.kv_codec = WARP_KV_CODEC_INT8;
    cfg.ple_placement = WARP_PLE_PLACEMENT_AUTO;
    cfg.is_hybrid_elastic =
        (cached_gpu_prober().tier_default_profile == WARP_PROFILE_HYBRID_ELASTIC);
    return cfg;
}

[[nodiscard]] Dflash2TargetViews to_dflash2_target_views(const Qwen4TargetViews& tv) noexcept {
    return Dflash2TargetViews{
        .d_lm_head_fp8 = tv.d_lm_head_fp8,
        .d_lm_head_scale_inv = tv.d_lm_head_scale_inv,
        .d_embed_tokens_bf16 = tv.d_embed_tokens_bf16,
        .embed_is_uva = tv.embed_is_uva,
        .vocab_size = tv.vocab_size,
        .hidden_size = tv.hidden_size,
    };
}

struct Qwen4DflashBundle {
    std::unique_ptr<PipeAEngineFacade> facade;
    SchedulerPipeA* scheduler = nullptr;
    Qwen4_35bBackend* backend = nullptr;
    DFlash2Drafter* drafter = nullptr;
};

[[nodiscard]] Qwen4DflashBundle create_qwen4_dflash2_bundle(core::PipelineARuntime& runtime,
                                                            const std::filesystem::path& warp_path,
                                                            const SchedulerConfig& cfg) {
    Qwen4_35bOptions opts{};
    opts.warp_path = warp_path;
    opts.scheduler = cfg;
    opts.runtime = &runtime;

    auto be_res = Qwen4_35bBackend::create(opts);
    EXPECT_TRUE(be_res.ok()) << be_res.error;
    if (!be_res.ok()) {
        return {};
    }

    Qwen4DflashBundle bundle{};
    bundle.backend = be_res.value->get();
    bundle.drafter = bundle.backend->dflash2_drafter();
    EXPECT_NE(bundle.drafter, nullptr);

    auto eng_res = SchedulerPipeA::create(std::move(*be_res.value), cfg);
    EXPECT_TRUE(eng_res.ok()) << eng_res.error;
    if (!eng_res.ok()) {
        return {};
    }
    bundle.facade = std::move(*eng_res.value);
    bundle.scheduler = static_cast<SchedulerPipeA*>(bundle.facade.get());
    return bundle;
}

// ---- GPU sentinel / deterministic pattern / NaN poison kernels ----

__global__ void fill_u16_pattern_kernel(uint16_t* dst, size_t count, uint16_t bits) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < count; i += stride) {
        dst[i] = bits;
    }
}

__global__ void fill_u32_pattern_kernel(uint32_t* dst, size_t count, uint32_t bits) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < count; i += stride) {
        dst[i] = bits;
    }
}

__global__ void fill_det_bf16_kernel(__nv_bfloat16* dst, size_t count, uint32_t salt, float scale) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < count; i += stride) {
        const uint32_t h = (static_cast<uint32_t>(i) * 2654435761U) ^ (salt * 2246822519U);
        const int32_t signed_v = static_cast<int32_t>(h & 0xFFU) - 128;
        dst[i] = __float2bfloat16_rn((static_cast<float>(signed_v) / 128.0F) * scale);
    }
}

void fill_bf16_bits(__nv_bfloat16* dst, size_t count, uint16_t bits, cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_u16_pattern_kernel<<<blocks, kThreads, 0U, stream>>>(reinterpret_cast<uint16_t*>(dst),
                                                              count, bits);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

void fill_u32_bits(void* dst, size_t count, uint32_t bits, cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_u32_pattern_kernel<<<blocks, kThreads, 0U, stream>>>(static_cast<uint32_t*>(dst), count,
                                                              bits);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

void fill_det_bf16(__nv_bfloat16* dst, size_t count, uint32_t salt, float scale,
                   cudaStream_t stream) {
    if (count == 0U) {
        return;
    }
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_det_bf16_kernel<<<blocks, kThreads, 0U, stream>>>(dst, count, salt, scale);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

[[nodiscard]] void* mutable_scratch_ptr(DFlash2Drafter& drafter, const void* dev_ptr) {
    DFlash2Weights* const w = drafter.weights();
    EXPECT_NE(w, nullptr);
    std::byte* const base = w->drafter_scratch_va();
    const auto off = static_cast<size_t>(static_cast<const std::byte*>(dev_ptr) - base);
    EXPECT_LT(off, w->drafter_scratch_bytes());
    return base + off;
}

void fill_decode_tap_lane_det(DFlash2Drafter& drafter, uint32_t salt, cudaStream_t stream) {
    const hc::LayerTapLayout& layout = drafter.weights()->layer_tap_layout();
    auto* const d_decode_tap =
        reinterpret_cast<__nv_bfloat16*>(drafter.layer_tap_va() + layout.decode_lane_offset);
    const size_t elems = layout.decode_lane_bytes / sizeof(__nv_bfloat16);
    fill_det_bf16(d_decode_tap, elems, salt, 0.25F, stream);
}

void fill_slot_rings_det(DFlash2Drafter& drafter, size_t num_slots, uint32_t salt,
                         cudaStream_t stream) {
    DFlash2Weights* const w = drafter.weights();
    const Dflash2Config& cfg = w->config();
    const size_t ring_elems = static_cast<size_t>(w->ring_capacity_cells()) *
                              static_cast<size_t>(cfg.num_kv_heads) *
                              static_cast<size_t>(cfg.head_dim);
    for (size_t s = 0U; s < num_slots; ++s) {
        for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
            const uint32_t layer_salt =
                salt ^ (static_cast<uint32_t>(s) * 131U) ^ (l * 17U);
            fill_det_bf16(w->layer_ring_k(l, s), ring_elems, layer_salt + 1U, 0.10F, stream);
            fill_det_bf16(w->layer_ring_v(l, s), ring_elems, layer_salt + 2U, 0.10F, stream);
        }
    }
}

void poison_drafter_outputs(DFlash2Drafter& drafter, size_t batch_size, cudaStream_t stream) {
    const size_t n_tok = batch_size * static_cast<size_t>(kDflash2DraftTokens);
    const size_t n_topk = n_tok * static_cast<size_t>(kDflash2SelectorTopK);
    fill_u32_bits(mutable_scratch_ptr(drafter, drafter.d_draft_tokens_out()), n_tok,
                  std::bit_cast<uint32_t>(kSentinelI32), stream);
    fill_u32_bits(mutable_scratch_ptr(drafter, drafter.d_draft_topk_ids_out()), n_topk,
                  std::bit_cast<uint32_t>(kSentinelI32), stream);
    fill_u32_bits(mutable_scratch_ptr(drafter, drafter.d_draft_topk_probs_out()), n_topk,
                  kSentinelF32Bits, stream);
    fill_u32_bits(mutable_scratch_ptr(drafter, drafter.d_draft_conf_out()), n_tok, kSentinelF32Bits,
                  stream);
}

struct DraftStepOutputs {
    std::vector<int32_t> tokens;
    std::vector<int32_t> topk_ids;
    std::vector<float> topk_probs;
    std::vector<float> conf;
};

[[nodiscard]] DraftStepOutputs download_and_validate_outputs(const DFlash2Drafter& drafter,
                                                             size_t batch_size,
                                                             cudaStream_t stream) {
    const size_t n_tok = batch_size * static_cast<size_t>(kDflash2DraftTokens);
    const size_t n_topk = n_tok * static_cast<size_t>(kDflash2SelectorTopK);
    DraftStepOutputs out{};
    out.tokens.resize(n_tok);
    out.topk_ids.resize(n_topk);
    out.topk_probs.resize(n_topk);
    out.conf.resize(n_tok);

    EXPECT_EQ(cudaMemcpyAsync(out.tokens.data(), drafter.d_draft_tokens_out(),
                              n_tok * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpyAsync(out.topk_ids.data(), drafter.d_draft_topk_ids_out(),
                              n_topk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpyAsync(out.topk_probs.data(), drafter.d_draft_topk_probs_out(),
                              n_topk * sizeof(float), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpyAsync(out.conf.data(), drafter.d_draft_conf_out(), n_tok * sizeof(float),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    for (size_t i = 0U; i < n_tok; ++i) {
        EXPECT_NE(out.tokens[i], kSentinelI32) << "untouched draft_tokens sentinel at " << i;
        EXPECT_GE(out.tokens[i], 0);
        EXPECT_LT(out.tokens[i], kVocabSize);
        EXPECT_NE(std::bit_cast<uint32_t>(out.conf[i]), kSentinelF32Bits)
            << "untouched draft_conf sentinel at " << i;
        EXPECT_TRUE(std::isfinite(out.conf[i])) << "non-finite draft_conf at " << i;
    }
    for (size_t i = 0U; i < n_topk; ++i) {
        EXPECT_NE(out.topk_ids[i], kSentinelI32) << "untouched topk_ids sentinel at " << i;
        EXPECT_GE(out.topk_ids[i], 0);
        EXPECT_LT(out.topk_ids[i], kVocabSize);
        EXPECT_NE(std::bit_cast<uint32_t>(out.topk_probs[i]), kSentinelF32Bits)
            << "untouched topk_probs sentinel at " << i;
        EXPECT_TRUE(std::isfinite(out.topk_probs[i])) << "non-finite topk_probs at " << i;
    }
    return out;
}

void expect_bit_exact_outputs(const DraftStepOutputs& a, const DraftStepOutputs& b,
                              std::string_view label) {
    ASSERT_EQ(a.tokens.size(), b.tokens.size()) << label;
    ASSERT_EQ(a.topk_ids.size(), b.topk_ids.size()) << label;
    ASSERT_EQ(a.topk_probs.size(), b.topk_probs.size()) << label;
    ASSERT_EQ(a.conf.size(), b.conf.size()) << label;

    EXPECT_EQ(a.tokens, b.tokens) << label << " draft_tokens_out mismatch";
    EXPECT_EQ(a.topk_ids, b.topk_ids) << label << " draft_topk_ids_out mismatch";
    for (size_t i = 0U; i < a.topk_probs.size(); ++i) {
        EXPECT_EQ(std::bit_cast<uint32_t>(a.topk_probs[i]),
                  std::bit_cast<uint32_t>(b.topk_probs[i]))
            << label << " draft_topk_probs_out bit mismatch at " << i;
    }
    for (size_t i = 0U; i < a.conf.size(); ++i) {
        EXPECT_EQ(std::bit_cast<uint32_t>(a.conf[i]), std::bit_cast<uint32_t>(b.conf[i]))
            << label << " draft_conf_out bit mismatch at " << i;
    }
}

// ---- Qwen4 tiktoken + llguidance helper ----

struct LlgTokenizerDeleter {
    void operator()(LlgTokenizer* tok) const noexcept { llg_free_tokenizer(tok); }
};
using UniqueLlgTokenizer = std::unique_ptr<LlgTokenizer, LlgTokenizerDeleter>;

struct LlgMatcherDeleter {
    void operator()(LlgMatcher* matcher) const noexcept { llg_free_matcher(matcher); }
};
using UniqueLlgMatcher = std::unique_ptr<LlgMatcher, LlgMatcherDeleter>;

class Qwen4GreedyTokenizer {
  public:
    Qwen4GreedyTokenizer(const WarpVocabTable& vocab,
                         const std::unordered_set<int32_t>& special_ids) {
        byte_tokens_.fill(0U);
        const size_t vocab_size = vocab.vocab_size();
        piece_map_.reserve(vocab_size);
        for (size_t id = 0U; id < vocab_size; ++id) {
            const auto i32_id = static_cast<int32_t>(id);
            if (special_ids.contains(i32_id)) {
                continue;
            }
            const std::string_view raw = vocab.raw_piece(i32_id);
            if (raw.empty()) {
                continue;
            }
            if (raw.size() == 1U) {
                byte_tokens_[static_cast<uint8_t>(raw[0])] = static_cast<uint32_t>(id);
            }
            max_piece_len_ = std::max(max_piece_len_, raw.size());
            piece_map_.try_emplace(std::string(raw), static_cast<uint32_t>(id));
        }
    }

    static size_t tokenize_cb(const void* user_data, const uint8_t* input, size_t input_len,
                              uint32_t* out_tokens, size_t out_cap) noexcept {
        const auto* self = static_cast<const Qwen4GreedyTokenizer*>(user_data);
        size_t count = 0U;
        size_t pos = 0U;
        while (pos < input_len) {
            uint32_t tok = self->byte_tokens_[input[pos]];
            size_t step = 1U;
            const size_t max_len = std::min(input_len - pos, self->max_piece_len_);
            for (size_t len = max_len; len >= 1U; --len) {
                const std::string_view cand(reinterpret_cast<const char*>(input + pos), len);
                if (const auto it = self->piece_map_.find(cand); it != self->piece_map_.end()) {
                    tok = it->second;
                    step = len;
                    break;
                }
            }
            if (out_tokens != nullptr && count < out_cap) {
                out_tokens[count] = tok;
            }
            ++count;
            pos += step;
        }
        return count;
    }

  private:
    StringMap<uint32_t> piece_map_;
    std::array<uint32_t, 256U> byte_tokens_{};
    size_t max_piece_len_ = 1U;
};

struct Qwen4LlgHelper {
    WarpVocabTable vocab;
    std::unique_ptr<Qwen4GreedyTokenizer> greedy_tok;
    UniqueLlgTokenizer llg_tok;

    void init_from_warp(const std::filesystem::path& warp_path) {
        auto opened = WarpFile::open(warp_path);
        ASSERT_TRUE(opened.ok()) << opened.error;
        const WarpFile& wf = *opened.value;

        auto vocab_res = WarpVocabTable::load_from_warp(wf);
        ASSERT_TRUE(vocab_res.ok()) << vocab_res.error;
        vocab = std::move(*vocab_res.value);

        auto meta_res = wf.read_section_text("meta");
        ASSERT_TRUE(meta_res.ok()) << meta_res.error;
        const nlohmann::json meta = nlohmann::json::parse(*meta_res.value, nullptr, false);
        ASSERT_FALSE(meta.is_discarded());
        ASSERT_TRUE(meta.is_object());

        std::unordered_set<int32_t> special_ids;
        const auto tc_it = meta.find("tokenizer_config");
        ASSERT_NE(tc_it, meta.end());
        ASSERT_TRUE(tc_it->is_object());
        const auto atd_it = tc_it->find("added_tokens_decoder");
        ASSERT_NE(atd_it, tc_it->end());
        ASSERT_TRUE(atd_it->is_object());
        for (const auto& [id_str, item] : atd_it->items()) {
            ASSERT_TRUE(item.is_object());
            int32_t id = -1;
            const char* beg = id_str.data();
            const char* end = beg + id_str.size();
            const auto [ptr, ec] = std::from_chars(beg, end, id);
            ASSERT_EQ(ec, std::errc{});
            ASSERT_EQ(ptr, end);
            ASSERT_GE(id, 0);
            special_ids.insert(id);
        }

        const size_t v_size = vocab.vocab_size();
        std::vector<uint32_t> token_lens;
        std::vector<uint8_t> token_bytes;
        token_lens.reserve(v_size);
        token_bytes.reserve(v_size * 6U);
        for (size_t id = 0U; id < v_size; ++id) {
            const auto i32_id = static_cast<int32_t>(id);
            const std::string_view raw = vocab.raw_piece(i32_id);
            if (raw.empty()) {
                token_lens.push_back(0U);
                continue;
            }
            if (special_ids.contains(i32_id)) {
                token_bytes.push_back(0xFFU);
                token_bytes.insert(token_bytes.end(), raw.begin(), raw.end());
                token_lens.push_back(static_cast<uint32_t>(raw.size() + 1U));
            } else {
                token_bytes.insert(token_bytes.end(), raw.begin(), raw.end());
                token_lens.push_back(static_cast<uint32_t>(raw.size()));
            }
        }

        greedy_tok = std::make_unique<Qwen4GreedyTokenizer>(vocab, special_ids);
        const std::array<LlgToken, 1U> extra_eos = {static_cast<LlgToken>(kTokEndOfText)};
        LlgTokenizerInitV2 init{};
        init.struct_size = sizeof(LlgTokenizerInitV2);
        init.vocab_size = static_cast<uint32_t>(v_size);
        init.tok_eos = static_cast<LlgToken>(kTokImEnd);
        init.token_lens = token_lens.data();
        init.token_bytes = token_bytes.data();
        init.tokenizer_json = nullptr;
        init.tokenize_fn = &Qwen4GreedyTokenizer::tokenize_cb;
        init.tokenize_user_data = greedy_tok.get();
        init.use_approximate_greedy_tokenize_fn = false;
        init.tok_eos_extra = extra_eos.data();
        init.tok_eos_extra_count = static_cast<uint32_t>(extra_eos.size());

        std::array<char, 512U> err_buf{};
        llg_tok.reset(llg_new_tokenizer_v2(&init, err_buf.data(), err_buf.size()));
        ASSERT_NE(llg_tok, nullptr) << "llg_new_tokenizer_v2 failed: " << err_buf.data();

        // Sanity-verify special token marker round-trip against Qwen4 IDs.
        EXPECT_EQ(encode("\xFF<|im_start|>"), (std::vector<int32_t>{kTokImStart}));
        EXPECT_EQ(encode("\xFF<|im_end|>"), (std::vector<int32_t>{kTokImEnd}));
        EXPECT_EQ(encode("\xFF<|image_pad|>"), (std::vector<int32_t>{kTokImagePad}));
    }

    [[nodiscard]] std::vector<int32_t> encode(std::string_view marked_text) const {
        const auto* bytes = reinterpret_cast<const uint8_t*>(marked_text.data());
        const size_t n =
            llg_tokenize_bytes_marker(llg_tok.get(), bytes, marked_text.size(), nullptr, 0U);
        EXPECT_GT(n, 0U);
        std::vector<uint32_t> raw(n);
        const size_t written = llg_tokenize_bytes_marker(llg_tok.get(), bytes, marked_text.size(),
                                                         raw.data(), raw.size());
        EXPECT_EQ(written, n);
        std::vector<int32_t> out(n);
        for (size_t i = 0U; i < n; ++i) {
            out[i] = static_cast<int32_t>(raw[i]);
        }
        return out;
    }

    [[nodiscard]] UniqueLlgMatcher make_matcher(const char* kind, const char* grammar) const {
        LlgConstraintInit init{};
        llg_constraint_init_set_defaults(&init, llg_tok.get());
        init.log_stderr_level = 0U;
        init.log_buffer_level = 0U;
        UniqueLlgMatcher m(llg_new_matcher(&init, kind, grammar));
        EXPECT_NE(m, nullptr);
        if (m != nullptr) {
            EXPECT_FALSE(llg_matcher_is_error(m.get()))
                << (llg_matcher_get_error(m.get()) != nullptr ? llg_matcher_get_error(m.get())
                                                              : "");
        }
        return m;
    }

    [[nodiscard]] std::string decode_stripping_eos(std::span<const int32_t> tokens) const {
        std::vector<int32_t> trimmed;
        trimmed.reserve(tokens.size());
        for (const int32_t tok : tokens) {
            if (tok == kTokImEnd || tok == kTokEndOfText) {
                break;
            }
            trimmed.push_back(tok);
        }
        return vocab.decode_tokens(trimmed);
    }
};

[[nodiscard]] std::vector<StepEvent> run_single_req(PipeAEngineFacade& engine,
                                                    const GenerationRequest& req) {
    std::vector<StepEvent> events;
    EXPECT_EQ(engine.submit(req), WARP_OK);
    EXPECT_EQ(engine.run_until_idle([&](const StepEvent& ev) { events.push_back(ev); }), WARP_OK);
    return events;
}

[[nodiscard]] std::vector<StepEvent> filter_token_events(std::span<const StepEvent> events) {
    std::vector<StepEvent> out;
    out.reserve(events.size());
    for (const StepEvent& ev : events) {
        EXPECT_EQ(ev.status, WARP_OK);
        if (ev.token_id >= 0) {
            EXPECT_LT(ev.token_id, kVocabSize);
            EXPECT_TRUE(std::isfinite(ev.logprob));
            out.push_back(ev);
        }
    }
    return out;
}

[[nodiscard]] std::vector<int32_t> extract_tokens(std::span<const StepEvent> events) {
    std::vector<int32_t> toks;
    toks.reserve(events.size());
    for (const StepEvent& ev : events) {
        EXPECT_EQ(ev.status, WARP_OK);
        if (ev.token_id >= 0) {
            EXPECT_LT(ev.token_id, kVocabSize);
            toks.push_back(ev.token_id);
        }
    }
    return toks;
}

[[nodiscard]] GenerationRequest make_greedy_req(uint64_t id, std::vector<int32_t> prompt,
                                                int32_t max_new_tokens) {
    GenerationRequest req{};
    req.request_id = id;
    req.prompt_tokens = std::move(prompt);
    req.max_new_tokens = max_new_tokens;
    req.sampling.temperature = 0.0F;
    req.sampling.top_logprobs = 4U;
    req.reasoning.enable_thinking = false;
    return req;
}

void expect_greedy_parity_hybrid_safe(std::span<const StepEvent> events_on,
                                      std::span<const StepEvent> events_off, std::string_view label,
                                      bool require_exact) {
    const std::vector<StepEvent> on = filter_token_events(events_on);
    const std::vector<StepEvent> off = filter_token_events(events_off);
    if (require_exact) {
        std::vector<int32_t> toks_on;
        std::vector<int32_t> toks_off;
        toks_on.reserve(on.size());
        toks_off.reserve(off.size());
        for (const StepEvent& ev : on) {
            toks_on.push_back(ev.token_id);
        }
        for (const StepEvent& ev : off) {
            toks_off.push_back(ev.token_id);
        }
        EXPECT_EQ(toks_on, toks_off) << label << " greedy exact parity mismatch";
        return;
    }

    const size_t min_len = std::min(on.size(), off.size());
    size_t k = 0U;
    while (k < min_len && on[k].token_id == off[k].token_id) {
        ++k;
    }

    double sum_lp_diff = 0.0;
    for (size_t i = 0U; i < k; ++i) {
        const float d = std::abs(on[i].logprob - off[i].logprob);
        sum_lp_diff += static_cast<double>(d);
        // Single-token top-8/256 HYBRID_ELASTIC router tie flips shift up to ~1.20 nats even
        // between two DFlash-2-OFF runs; enforce tight mean drift (<= 0.15) plus per-token cap.
        EXPECT_LE(d, 1.25F) << label << " prefix logprob drift at token " << i
                            << " (tok=" << on[i].token_id << ", on=" << on[i].logprob
                            << ", off=" << off[i].logprob << ")";
    }
    if (k > 0U) {
        EXPECT_LE(sum_lp_diff / static_cast<double>(k), 0.15)
            << label << " mean prefix logprob drift over " << k << " matching tokens";
    }

    if (k == min_len) {
        EXPECT_EQ(on.size(), off.size()) << label << " greedy output length mismatch";
        return;
    }

    // Token 0 comes straight from prefill and must always match; later positions on 256-expert
    // top-8 HYBRID_ELASTIC MoE may flip a close tie when MoeArena online promotions move experts
    // between GPU and CPU between runs (even between two DFlash-2-OFF runs).
    EXPECT_GE(k, 1U) << label << " immediate token-0 divergence (on=" << on[0].token_id
                     << ", off=" << off[0].token_id << ")";

    const StepEvent& on_ev = on[k];
    const StepEvent& off_ev = off[k];

    bool on_in_off = false;
    for (uint32_t j = 0U; j < off_ev.top_count; ++j) {
        if (off_ev.top_logprobs[j].token_id == on_ev.token_id) {
            on_in_off = true;
            break;
        }
    }

    bool off_in_on = false;
    float lp_on_for_off_tok = 0.0F;
    for (uint32_t j = 0U; j < on_ev.top_count; ++j) {
        if (on_ev.top_logprobs[j].token_id == off_ev.token_id) {
            off_in_on = true;
            lp_on_for_off_tok = on_ev.top_logprobs[j].logprob;
            break;
        }
    }

    EXPECT_TRUE(on_in_off) << label << " at token " << k << ": on token " << on_ev.token_id
                           << " not in off top_logprobs";
    EXPECT_TRUE(off_in_on) << label << " at token " << k << ": off token " << off_ev.token_id
                           << " not in on top_logprobs";

    ASSERT_GE(off_ev.top_count, 2U) << label << " missing off top_logprobs at token " << k;
    ASSERT_GE(on_ev.top_count, 2U) << label << " missing on top_logprobs at token " << k;
    const float off_margin = off_ev.top_logprobs[0].logprob - off_ev.top_logprobs[1].logprob;
    const float on_margin = on_ev.top_logprobs[0].logprob - on_ev.top_logprobs[1].logprob;
    EXPECT_LE(std::min(off_margin, on_margin), 0.60F)
        << label << " divergence at token " << k << " is not a close tie (off_margin=" << off_margin
        << ", on_margin=" << on_margin << ")";

    if (off_in_on) {
        EXPECT_LE(std::abs(lp_on_for_off_tok - off_ev.logprob), 0.70F)
            << label << " logprob drift for off token " << off_ev.token_id << " at token " << k
            << " (lp_on=" << lp_on_for_off_tok << ", lp_off=" << off_ev.logprob << ")";
    }
}

void assert_zero_global_kv_leaks(Qwen4_35bBackend& backend, size_t base_live, const char* label) {
    EXPECT_EQ(backend.runtime_refs().global_kv_arena->live_blocks(), base_live)
        << label << " Global KV block leak";
}

[[nodiscard]] MediaSpanDesc make_rgb8_media_span(const std::vector<uint8_t>& rgb,
                                                 int32_t token_offset, int32_t token_count,
                                                 uint32_t height, uint32_t width) {
    MediaSpanDesc sp{};
    sp.kind = static_cast<uint32_t>(WARP_MEDIA_IMAGE_RGB8);
    sp.token_offset = token_offset;
    sp.token_count = token_count;
    sp.dim0 = height;
    sp.dim1 = width;
    sp.dim2 = 3U;
    sp.host_bytes = reinterpret_cast<const std::byte*>(rgb.data());
    sp.byte_length = rgb.size();

    auto h_res = Sha256Hasher::create();
    EXPECT_TRUE(h_res.ok()) << h_res.error;
    if (h_res.ok()) {
        EXPECT_TRUE(h_res.value->update(std::as_bytes(std::span(rgb))).ok());
        const auto dig = h_res.value->finalize();
        EXPECT_TRUE(dig.ok()) << dig.error;
        if (dig.ok()) {
            std::memcpy(&sp.content_hash_lo, dig.value->data(), sizeof(uint64_t));
            std::memcpy(&sp.content_hash_hi, dig.value->data() + sizeof(uint64_t),
                        sizeof(uint64_t));
        }
    }
    return sp;
}

// ============================================================================
// Test 1: CUDA Graph vs Eager Bit-Exact Equivalence (B = 1 + Ring Wrap + B = 2)
// ============================================================================

TEST(DFlash2E2eGpuTest, CudaGraphVsEagerEquivalence) {
    std::string skip_reason;
    const auto warp_path = resolve_dflash2_warp_path(skip_reason);
    if (!warp_path.has_value()) {
        GTEST_SKIP() << skip_reason;
    }

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);
    const cudaStream_t stream = rt->compute_stream();

    const SchedulerConfig cfg = make_dflash2_scheduler_cfg(
        /*max_batch=*/2, /*max_context=*/2048, /*max_chunk=*/128, WARP_SPECULATIVE_ENABLED,
        /*enable_prefix_cache=*/false);
    Qwen4DflashBundle bundle = create_qwen4_dflash2_bundle(*rt, *warp_path, cfg);
    ASSERT_NE(bundle.drafter, nullptr);
    DFlash2Drafter& drafter = *bundle.drafter;
    ASSERT_TRUE(drafter.is_ready());
    EXPECT_EQ(drafter.weights()->ring_capacity_cells(), 2112U);

    struct B1Case {
        const char* name;
        Dflash2GpuSlotMeta meta;
        float temperature;
        uint64_t seed;
        uint32_t salt;
    };

    constexpr uint64_t kSeed = 0x2026DF1A54000001ULL;
    const std::array<B1Case, 8U> b1_cases{{
        {"pos16_keep1_T0",
         Dflash2GpuSlotMeta{.pos0 = 16,
                            .min_pos = 0,
                            .keep = 1,
                            .anchor_token_id = 9707,
                            .commit_src_row = 0,
                            .commit_pos0 = 15},
         0.0F, kSeed, 11U},
        {"pos16_keep1_T08",
         Dflash2GpuSlotMeta{.pos0 = 16,
                            .min_pos = 0,
                            .keep = 1,
                            .anchor_token_id = 9707,
                            .commit_src_row = 0,
                            .commit_pos0 = 15},
         0.8F, kSeed, 12U},
        {"pos32_keep3_T0",
         Dflash2GpuSlotMeta{.pos0 = 32,
                            .min_pos = 0,
                            .keep = 3,
                            .anchor_token_id = 15235,
                            .commit_src_row = 1,
                            .commit_pos0 = 29},
         0.0F, kSeed, 21U},
        {"pos32_keep3_T08",
         Dflash2GpuSlotMeta{.pos0 = 32,
                            .min_pos = 8,
                            .keep = 3,
                            .anchor_token_id = 15235,
                            .commit_src_row = 1,
                            .commit_pos0 = 29},
         0.8F, kSeed + 1ULL, 22U},
        {"pos96_keep5_T0",
         Dflash2GpuSlotMeta{.pos0 = 96,
                            .min_pos = 24,
                            .keep = 5,
                            .anchor_token_id = 1000,
                            .commit_src_row = 2,
                            .commit_pos0 = 91},
         0.0F, kSeed, 31U},
        {"pos96_keep5_T08",
         Dflash2GpuSlotMeta{.pos0 = 96,
                            .min_pos = 24,
                            .keep = 5,
                            .anchor_token_id = 1000,
                            .commit_src_row = 2,
                            .commit_pos0 = 91},
         0.8F, kSeed + 2ULL, 32U},
        {"pos2120_wrap_keep8_T0",
         Dflash2GpuSlotMeta{.pos0 = 2120,
                            .min_pos = 200,
                            .keep = 8,
                            .anchor_token_id = 5000,
                            .commit_src_row = 0,
                            .commit_pos0 = 2112},
         0.0F, kSeed, 41U},
        {"pos2120_wrap_keep8_T08",
         Dflash2GpuSlotMeta{.pos0 = 2120,
                            .min_pos = 200,
                            .keep = 8,
                            .anchor_token_id = 5000,
                            .commit_src_row = 0,
                            .commit_pos0 = 2112},
         0.8F, kSeed + 3ULL, 42U},
    }};

    uint64_t graphs_reserved_after_b1 = 0ULL;
    for (size_t i = 0U; i < b1_cases.size(); ++i) {
        const B1Case& tc = b1_cases[i];
        const std::array<Dflash2GpuSlotMeta, 1U> meta_arr{tc.meta};

        // Eager run on deterministic ring + tap state with sentinel-prefilled outputs.
        fill_decode_tap_lane_det(drafter, tc.salt, stream);
        fill_slot_rings_det(drafter, 1U, tc.salt + 100U, stream);
        poison_drafter_outputs(drafter, 1U, stream);
        ASSERT_EQ(drafter.run_commit_and_draft_step(meta_arr, tc.temperature, tc.seed,
                                                    /*use_graph=*/false, stream),
                  WARP_OK)
            << tc.name;
        const DraftStepOutputs eager_out = download_and_validate_outputs(drafter, 1U, stream);

        // Graph run on identical pre-step ring + tap state with sentinel-prefilled outputs.
        fill_decode_tap_lane_det(drafter, tc.salt, stream);
        fill_slot_rings_det(drafter, 1U, tc.salt + 100U, stream);
        poison_drafter_outputs(drafter, 1U, stream);
        ASSERT_EQ(drafter.run_commit_and_draft_step(meta_arr, tc.temperature, tc.seed,
                                                    /*use_graph=*/true, stream),
                  WARP_OK)
            << tc.name;
        const DraftStepOutputs graph_out = download_and_validate_outputs(drafter, 1U, stream);

        EXPECT_TRUE(drafter.has_captured_graph(1U)) << tc.name;
        if (i == 0U) {
            graphs_reserved_after_b1 = rt->graphs_budget().reserved_bytes();
            EXPECT_GT(graphs_reserved_after_b1, 0ULL);
        } else {
            EXPECT_EQ(rt->graphs_budget().reserved_bytes(), graphs_reserved_after_b1)
                << tc.name << " triggered unexpected graph recapture";
        }
        expect_bit_exact_outputs(graph_out, eager_out, tc.name);
    }

    // B = 2 batched graph vs eager equivalence (both T = 0.0 and T = 0.8, including ring wrap).
    const std::array<Dflash2GpuSlotMeta, 2U> b2_meta{{
        Dflash2GpuSlotMeta{.pos0 = 16,
                           .min_pos = 0,
                           .keep = 3,
                           .anchor_token_id = 9707,
                           .commit_src_row = 0,
                           .commit_pos0 = 13},
        Dflash2GpuSlotMeta{.pos0 = 2120,
                           .min_pos = 200,
                           .keep = 8,
                           .anchor_token_id = 15235,
                           .commit_src_row = 8,
                           .commit_pos0 = 2112},
    }};

    uint64_t graphs_reserved_after_b2 = 0ULL;
    for (const float temp : {0.0F, 0.8F}) {
        const uint32_t salt = (temp == 0.0F) ? 701U : 702U;
        const char* label = (temp == 0.0F) ? "B2_T0" : "B2_T08";

        fill_decode_tap_lane_det(drafter, salt, stream);
        fill_slot_rings_det(drafter, 2U, salt + 100U, stream);
        poison_drafter_outputs(drafter, 2U, stream);
        ASSERT_EQ(drafter.run_commit_and_draft_step(b2_meta, temp, kSeed + 99ULL,
                                                    /*use_graph=*/false, stream),
                  WARP_OK)
            << label;
        const DraftStepOutputs eager_b2 = download_and_validate_outputs(drafter, 2U, stream);

        fill_decode_tap_lane_det(drafter, salt, stream);
        fill_slot_rings_det(drafter, 2U, salt + 100U, stream);
        poison_drafter_outputs(drafter, 2U, stream);
        ASSERT_EQ(drafter.run_commit_and_draft_step(b2_meta, temp, kSeed + 99ULL,
                                                    /*use_graph=*/true, stream),
                  WARP_OK)
            << label;
        const DraftStepOutputs graph_b2 = download_and_validate_outputs(drafter, 2U, stream);

        EXPECT_TRUE(drafter.has_captured_graph(2U)) << label;
        if (temp == 0.0F) {
            graphs_reserved_after_b2 = rt->graphs_budget().reserved_bytes();
            EXPECT_GT(graphs_reserved_after_b2, graphs_reserved_after_b1);
        } else {
            EXPECT_EQ(rt->graphs_budget().reserved_bytes(), graphs_reserved_after_b2)
                << "B=2 triggered unexpected graph recapture";
        }
        expect_bit_exact_outputs(graph_b2, eager_b2, label);
    }
}

// ============================================================================
// Test 1b: Real 81-Tensor Clean-Room Oracle Parity on DFlash2Drafter
// ============================================================================

TEST(DFlash2E2eGpuTest, RealOracleParityCheck) {
    std::string skip_reason;
    const auto warp_path = resolve_dflash2_warp_path(skip_reason);
    if (!warp_path.has_value()) {
        GTEST_SKIP() << skip_reason;
    }
    const std::filesystem::path trace_dir =
        source_root() / ".warp_golden" / "phase23" / "dflash2_trace_real";
    if (!std::filesystem::is_regular_file(trace_dir / "manifest.json")) {
        GTEST_SKIP() << "missing " << (trace_dir / "manifest.json");
    }

    auto pkg_res = GoldenPackage::open(trace_dir);
    ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
    const GoldenPackage& pkg = *pkg_res.value;

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);
    const cudaStream_t stream = rt->compute_stream();

    const SchedulerConfig cfg = make_dflash2_scheduler_cfg(
        /*max_batch=*/1, /*max_context=*/512, /*max_chunk=*/128, WARP_SPECULATIVE_ENABLED, false);
    Qwen4DflashBundle bundle = create_qwen4_dflash2_bundle(*rt, *warp_path, cfg);
    ASSERT_NE(bundle.drafter, nullptr);
    DFlash2Drafter& drafter = *bundle.drafter;
    DFlash2Weights* weights = drafter.weights();
    ASSERT_NE(weights, nullptr);

    const auto anchor_id_t = pkg.read_i32("inputs.anchor_id_i32");
    const auto pos0_t = pkg.read_i32("inputs.pos0_i32");
    const auto min_pos_t = pkg.read_i32("inputs.min_pos_i32");
    const auto commit_pos_t = pkg.read_i32("inputs.commit_positions_i32");
    const auto commit_taps_t = pkg.read_f32("inputs.commit_taps_bf16");
    const auto row_ids_t = pkg.read_i32("inputs.row_ids_padded_i32");
    const auto ref_sel_toks_t = pkg.read_i32("trace.selected_tokens_i32");
    const auto ref_head_ids_t = pkg.read_i32("trace.head_topk_ids_i32");
    ASSERT_TRUE(anchor_id_t.ok()) << anchor_id_t.error;
    ASSERT_TRUE(pos0_t.ok()) << pos0_t.error;
    ASSERT_TRUE(min_pos_t.ok()) << min_pos_t.error;
    ASSERT_TRUE(commit_pos_t.ok()) << commit_pos_t.error;
    ASSERT_TRUE(commit_taps_t.ok()) << commit_taps_t.error;
    ASSERT_TRUE(row_ids_t.ok()) << row_ids_t.error;
    ASSERT_TRUE(ref_sel_toks_t.ok()) << ref_sel_toks_t.error;
    ASSERT_TRUE(ref_head_ids_t.ok()) << ref_head_ids_t.error;

    const int32_t anchor_id = (*anchor_id_t.value)[0];
    const int32_t pos0 = (*pos0_t.value)[0];
    const int32_t min_pos = (*min_pos_t.value)[0];
    const std::vector<int32_t>& commit_pos = *commit_pos_t.value;
    const std::vector<float>& commit_taps_f32 = *commit_taps_t.value;
    std::vector<__nv_bfloat16> commit_taps(commit_taps_f32.size());
    for (size_t i = 0U; i < commit_taps_f32.size(); ++i) {
        commit_taps[i] = __float2bfloat16_rn(commit_taps_f32[i]);
    }
    const std::vector<int32_t>& row_ids = *row_ids_t.value;
    const std::vector<int32_t>& ref_sel_toks = *ref_sel_toks_t.value;
    const std::vector<int32_t>& ref_head_ids = *ref_head_ids_t.value;

    // Upload exact oracle row_ids and commit_taps [5, 8, 2048] into decode_tap_lane.
    ASSERT_EQ(cudaMemcpyAsync(weights->d_row_ids(), row_ids.data(),
                              row_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    const hc::LayerTapConfig tap_cfg = weights->layer_tap_config();
    auto* tap_dst = const_cast<__nv_bfloat16*>(weights->d_decode_tap_lane());
    const uint32_t h = weights->config().hidden_size;
    for (uint32_t l = 0U; l < tap_cfg.num_tap_layers; ++l) {
        const size_t src_off = static_cast<size_t>(l) * 8U * static_cast<size_t>(h);
        const size_t dst_off =
            static_cast<size_t>(l) * static_cast<size_t>(tap_cfg.decode_lane_capacity) * h;
        ASSERT_EQ(cudaMemcpyAsync(tap_dst + dst_off, commit_taps.data() + src_off,
                                  8U * h * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
    }

    const Dflash2GpuSlotMeta meta{
        .pos0 = pos0,
        .min_pos = min_pos,
        .keep = 8,
        .anchor_token_id = anchor_id,
        .commit_src_row = 0,
        .commit_pos0 = commit_pos[0],
        .reserved = {0, 0},
    };
    const std::array<Dflash2GpuSlotMeta, 1U> meta_arr{meta};
    poison_drafter_outputs(drafter, 1U, stream);
    ASSERT_EQ(drafter.run_commit_and_draft_step(meta_arr, 0.0F, 0ULL, /*use_graph=*/true, stream),
              WARP_OK);
    const DraftStepOutputs got = download_and_validate_outputs(drafter, 1U, stream);

    int exact_sel = 0;
    int top1_head = 0;
    int in_top16 = 0;
    for (size_t j = 0U; j < 7U; ++j) {
        const int32_t g_tok = got.tokens[j];
        const int32_t r_tok = ref_sel_toks[j];
        if (g_tok == r_tok) {
            ++exact_sel;
        }
        if (got.topk_ids[j * 16U] == ref_head_ids[j * 16U]) {
            ++top1_head;
        }
        for (size_t k = 0U; k < 16U; ++k) {
            if (got.topk_ids[(j * 16U) + k] == r_tok) {
                ++in_top16;
                break;
            }
        }
    }
    const bool is_fp8 = (weights->config().body_codec == Dflash2BodyCodec::Fp8);
    EXPECT_GE(top1_head, is_fp8 ? 5 : 3)
        << warp_path->filename().string() << ": exact_sel=" << exact_sel
        << "/7 top1_head=" << top1_head << "/7 ref_in_got_top16=" << in_top16 << "/7";
    EXPECT_GE(in_top16, is_fp8 ? 6 : 4)
        << warp_path->filename().string() << ": exact_sel=" << exact_sel
        << "/7 top1_head=" << top1_head << "/7 ref_in_got_top16=" << in_top16 << "/7";
}

// ============================================================================
// Test 2: Greedy T = 0 Token-for-Token Parity (DFlash 2 ON vs OFF, Prose + Code)
// ============================================================================

TEST(DFlash2E2eGpuTest, GreedyTokenParityOnVsOff) {
    std::string skip_reason;
    const auto warp_path = resolve_dflash2_warp_path(skip_reason);
    if (!warp_path.has_value()) {
        GTEST_SKIP() << skip_reason;
    }

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    Qwen4LlgHelper llg{};
    ASSERT_NO_FATAL_FAILURE(llg.init_from_warp(*warp_path));

    const std::vector<int32_t> prose_prompt = llg.encode(
        "\xFF<|im_start|>user\n"
        "Explain clearly how ocean tides arise from the gravitational pull of the Moon and Sun."
        "\xFF<|im_end|>\n\xFF<|im_start|>assistant\n\xFF<think>\n\n\xFF</think>\n\n");
    const std::vector<int32_t> code_prompt = llg.encode(
        "\xFF<|im_start|>user\n"
        "Write a concise C++20 binary search function over std::span<const int> with a short "
        "example.\xFF<|im_end|>\n\xFF<|im_start|>assistant\n\xFF<think>\n\n\xFF</think>\n\n");

    const SchedulerConfig off_cfg = make_dflash2_scheduler_cfg(
        /*max_batch=*/1, /*max_context=*/2048, /*max_chunk=*/128, WARP_SPECULATIVE_DISABLED,
        /*enable_prefix_cache=*/false);
    Qwen4DflashBundle bundle = create_qwen4_dflash2_bundle(*rt, *warp_path, off_cfg);
    ASSERT_NE(bundle.scheduler, nullptr);
    ASSERT_NE(bundle.drafter, nullptr);
    const size_t base_kv = bundle.backend->runtime_refs().global_kv_arena->live_blocks();

    const std::vector<StepEvent> ev_prose_off =
        run_single_req(*bundle.facade, make_greedy_req(1ULL, prose_prompt, 128));
    const std::vector<StepEvent> ev_code_off =
        run_single_req(*bundle.facade, make_greedy_req(2ULL, code_prompt, 128));
    ASSERT_GT(extract_tokens(ev_prose_off).size(), 16U);
    ASSERT_GT(extract_tokens(ev_code_off).size(), 16U);
    assert_zero_global_kv_leaks(*bundle.backend, base_kv, "greedy-off");

    SchedulerConfig on_cfg = off_cfg;
    on_cfg.speculative = WARP_SPECULATIVE_ENABLED;
    ASSERT_EQ(bundle.facade->reconfigure(
                  on_cfg, 0U, bundle.backend->runtime_refs().global_kv_arena->max_pages()),
              WARP_OK);
    ASSERT_EQ(bundle.scheduler->active_speculative_mode(), WARP_SPECULATIVE_ENABLED);
    ASSERT_TRUE(bundle.drafter->is_ready());

    const EngineMetrics m_before = bundle.facade->metrics();
    const std::vector<StepEvent> ev_prose_on =
        run_single_req(*bundle.facade, make_greedy_req(3ULL, prose_prompt, 128));
    const std::vector<StepEvent> ev_code_on =
        run_single_req(*bundle.facade, make_greedy_req(4ULL, code_prompt, 128));
    const EngineMetrics m_after = bundle.facade->metrics();

    expect_greedy_parity_hybrid_safe(ev_prose_on, ev_prose_off, "prose-128",
                                     /*require_exact=*/false);
    // Code prefix (first 16 tokens) must match bit-for-bit; full 128-token sequence must obey
    // strict mutual top-4 & logprob parity under HYBRID_ELASTIC online MoE promotions.
    const std::vector<StepEvent> code_on_tok_ev = filter_token_events(ev_code_on);
    {
        const std::vector<int32_t> code_on_toks = extract_tokens(ev_code_on);
        const std::vector<int32_t> code_off_toks = extract_tokens(ev_code_off);
        const size_t exact_n = std::min<size_t>({16U, code_on_toks.size(), code_off_toks.size()});
        EXPECT_EQ(std::vector<int32_t>(code_on_toks.begin(),
                                       code_on_toks.begin() + static_cast<ptrdiff_t>(exact_n)),
                  std::vector<int32_t>(code_off_toks.begin(),
                                       code_off_toks.begin() + static_cast<ptrdiff_t>(exact_n)))
            << "code-16 greedy exact prefix mismatch";
    }
    expect_greedy_parity_hybrid_safe(ev_code_on, ev_code_off, "code-128", /*require_exact=*/false);
    EXPECT_GT(m_after.spec.draft_tokens_total, m_before.spec.draft_tokens_total);
    EXPECT_GT(m_after.spec.accepted_tokens_total, m_before.spec.accepted_tokens_total);
    EXPECT_GT(m_after.spec.verify_steps_total, m_before.spec.verify_steps_total);
    EXPECT_TRUE(bundle.drafter->has_captured_graph(1U));
    assert_zero_global_kv_leaks(*bundle.backend, base_kv, "greedy-on");

    // Forced 0% acceptance streak (ForceZeroAccept): exact bit-for-bit parity vs Normal DFlash 2
    // (same M=8 verify & MoeArena state, verifying rollback/rewind invariants) + hybrid-safe
    // parity vs OFF + 0 accepted + 0 KV leaks.
    bundle.scheduler->set_forced_verify_mode(speculative::ForcedVerifyMode::ForceZeroAccept);
    const EngineMetrics m_zero_before = bundle.facade->metrics();
    const std::vector<StepEvent> ev_zero =
        run_single_req(*bundle.facade, make_greedy_req(5ULL, code_prompt, 24));
    const EngineMetrics m_zero_after = bundle.facade->metrics();
    const std::vector<StepEvent> zero_tok_ev = filter_token_events(ev_zero);
    const std::vector<StepEvent> code_off_tok_ev = filter_token_events(ev_code_off);
    EXPECT_GT(m_zero_after.spec.draft_tokens_total, m_zero_before.spec.draft_tokens_total);
    EXPECT_EQ(m_zero_after.spec.accepted_tokens_total, m_zero_before.spec.accepted_tokens_total)
        << "ForceZeroAccept must accept 0 draft tokens";
    ASSERT_FALSE(zero_tok_ev.empty());
    ASSERT_LE(zero_tok_ev.size(), code_on_tok_ev.size());
    ASSERT_LE(zero_tok_ev.size(), code_off_tok_ev.size());
    expect_greedy_parity_hybrid_safe(
        zero_tok_ev, std::span<const StepEvent>(code_on_tok_ev.data(), zero_tok_ev.size()),
        "force-zero-vs-normal-code", /*require_exact=*/true);
    expect_greedy_parity_hybrid_safe(
        zero_tok_ev, std::span<const StepEvent>(code_off_tok_ev.data(), zero_tok_ev.size()),
        "force-zero-vs-off-code", /*require_exact=*/false);
    assert_zero_global_kv_leaks(*bundle.backend, base_kv, "greedy-force-zero");

    // Forced 100% acceptance streak (ForceFullAccept): all drafts accepted + 0 KV leaks.
    bundle.scheduler->set_forced_verify_mode(speculative::ForcedVerifyMode::ForceFullAccept);
    const EngineMetrics m_full_before = bundle.facade->metrics();
    const std::vector<StepEvent> ev_full =
        run_single_req(*bundle.facade, make_greedy_req(6ULL, code_prompt, 24));
    const EngineMetrics m_full_after = bundle.facade->metrics();
    const uint64_t full_drafted =
        m_full_after.spec.draft_tokens_total - m_full_before.spec.draft_tokens_total;
    const uint64_t full_accepted =
        m_full_after.spec.accepted_tokens_total - m_full_before.spec.accepted_tokens_total;
    EXPECT_GT(full_drafted, 0ULL);
    EXPECT_EQ(full_accepted, full_drafted) << "ForceFullAccept must accept 100% of draft tokens";
    EXPECT_FALSE(extract_tokens(ev_full).empty());
    assert_zero_global_kv_leaks(*bundle.backend, base_kv, "greedy-force-full");

    bundle.scheduler->set_forced_verify_mode(speculative::ForcedVerifyMode::Normal);
}

// ============================================================================
// Test 3: Prefix Cache Coherence + Stale Pre-Hit KV Ring NaN Poison Red Control
// ============================================================================

TEST(DFlash2E2eGpuTest, PrefixCacheCoherenceAndStaleTapRedControl) {
    std::string skip_reason;
    const auto warp_path = resolve_dflash2_warp_path(skip_reason);
    if (!warp_path.has_value()) {
        GTEST_SKIP() << skip_reason;
    }

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);
    const cudaStream_t stream = rt->compute_stream();

    Qwen4LlgHelper llg{};
    ASSERT_NO_FATAL_FAILURE(llg.init_from_warp(*warp_path));

    const SchedulerConfig off_cfg = make_dflash2_scheduler_cfg(
        /*max_batch=*/2, /*max_context=*/2048, /*max_chunk=*/128, WARP_SPECULATIVE_DISABLED,
        /*enable_prefix_cache=*/true);
    Qwen4DflashBundle bundle = create_qwen4_dflash2_bundle(*rt, *warp_path, off_cfg);
    ASSERT_NE(bundle.scheduler, nullptr);
    ASSERT_NE(bundle.drafter, nullptr);

    const int block_toks = bundle.backend->attn_geometry().global_block_tokens_override;
    ASSERT_GT(block_toks, 0);
    const int hit_cells = ((192 + block_toks - 1) / block_toks) * block_toks;
    ASSERT_GE(hit_cells, 192);

    // Construct a realistic shared prefix of exact aligned length hit_cells >= 192.
    std::vector<int32_t> prefix = llg.encode("\xFF<|im_start|>user\n");
    const std::vector<int32_t> body = llg.encode(
        "Modern GPU inference engines separate physical memory residency from virtual addressing "
        "using 2 MiB VMM arenas, allowing KV cache pages and speculative drafter rings to grow "
        "and shrink without reallocating fixed virtual addresses or invalidating CUDA graphs. ");
    ASSERT_FALSE(body.empty());
    while (static_cast<int>(prefix.size()) < hit_cells) {
        prefix.insert(prefix.end(), body.begin(), body.end());
    }
    prefix.resize(static_cast<size_t>(hit_cells));

    const std::vector<int32_t> other_suffix = llg.encode(
        "First, summarize the virtual addressing advantage in one concise sentence."
        "\xFF<|im_end|>\n\xFF<|im_start|>assistant\n\xFF<think>\n\n\xFF</think>\n\n");
    const std::vector<int32_t> target_suffix = llg.encode(
        "Now list three concrete engineering benefits described in the passage above."
        "\xFF<|im_end|>\n\xFF<|im_start|>assistant\n\xFF<think>\n\n\xFF</think>\n\n");
    ASSERT_FALSE(other_suffix.empty());
    ASSERT_FALSE(target_suffix.empty());
    ASSERT_NE(other_suffix[0], target_suffix[0]);

    std::vector<int32_t> prompt_warm = prefix;
    prompt_warm.insert(prompt_warm.end(), other_suffix.begin(), other_suffix.end());
    std::vector<int32_t> prompt_target = prefix;
    prompt_target.insert(prompt_target.end(), target_suffix.begin(), target_suffix.end());

    // 1. Baseline DFlash 2 OFF on prefix + target_suffix.
    const std::vector<StepEvent> events_off =
        run_single_req(*bundle.facade, make_greedy_req(1ULL, prompt_target, 64));
    ASSERT_GT(extract_tokens(events_off).size(), 8U);

    // 2. Switch to DFlash 2 ON and clear cache so only prompt_warm populates the prefix cache.
    SchedulerConfig on_cfg = off_cfg;
    on_cfg.speculative = WARP_SPECULATIVE_ENABLED;
    ASSERT_EQ(bundle.facade->reconfigure(
                  on_cfg, 0U, bundle.backend->runtime_refs().global_kv_arena->max_pages()),
              WARP_OK);
    ASSERT_EQ(bundle.facade->clear_cache(), WARP_OK);
    ASSERT_TRUE(bundle.drafter->is_ready());

    // 3. Warm the prefix cache with prefix + other_suffix.
    (void)extract_tokens(run_single_req(*bundle.facade, make_greedy_req(2ULL, prompt_warm, 8)));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    // 4. Red control: poison drafter KV ring cells [0 .. hit_cells) with BF16 NaN (0x7FC1) across
    //    every layer and every slot so any stale pre-hit read would immediately contaminate output.
    DFlash2Weights* const w = bundle.drafter->weights();
    ASSERT_NE(w, nullptr);
    const Dflash2Config& dcfg = w->config();
    const size_t kv_dim =
        static_cast<size_t>(dcfg.num_kv_heads) * static_cast<size_t>(dcfg.head_dim);
    const size_t poison_elems = static_cast<size_t>(hit_cells) * kv_dim;
    for (size_t s = 0U; s < w->max_batch(); ++s) {
        for (uint32_t l = 0U; l < dcfg.num_layers; ++l) {
            fill_bf16_bits(w->layer_ring_k(l, s), poison_elems, kNanBf16Bits, stream);
            fill_bf16_bits(w->layer_ring_v(l, s), poison_elems, kNanBf16Bits, stream);
        }
    }
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    uint16_t check_nan = 0U;
    ASSERT_EQ(cudaMemcpy(&check_nan, w->layer_ring_k(0U, 0U), sizeof(uint16_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(check_nan, kNanBf16Bits);

    // 5. Run prefix + target_suffix with DFlash 2 ON -> must hit prefix cache, stay finite, and
    //    match DFlash 2 OFF token-for-token without reading the poisoned [0 .. hit_cells) cells.
    const EngineMetrics m_before = bundle.facade->metrics();
    const std::vector<StepEvent> events_on =
        run_single_req(*bundle.facade, make_greedy_req(3ULL, prompt_target, 64));
    const EngineMetrics m_after = bundle.facade->metrics();

    EXPECT_GT(m_after.prefix_cache_hits, m_before.prefix_cache_hits);
    EXPECT_EQ(m_after.prefix_cache_hit_tokens - m_before.prefix_cache_hit_tokens,
              static_cast<uint64_t>(hit_cells));
    EXPECT_GT(m_after.spec.draft_tokens_total, m_before.spec.draft_tokens_total);
    expect_greedy_parity_hybrid_safe(events_on, events_off, "prefix-cache-hit",
                                     /*require_exact=*/false);

    // Confirm drafter confidence outputs are finite and cell 0 remained untouched (0x7FC1).
    std::array<float, kDflash2DraftTokens> last_conf{};
    ASSERT_EQ(cudaMemcpy(last_conf.data(), bundle.drafter->d_draft_conf_out(),
                         last_conf.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (const float c : last_conf) {
        EXPECT_TRUE(std::isfinite(c));
    }
    uint16_t after_nan = 0U;
    ASSERT_EQ(cudaMemcpy(&after_nan, w->layer_ring_k(0U, 0U), sizeof(uint16_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(after_nan, kNanBf16Bits);
}

// ============================================================================
// Test 4: Multi-Slot B = 2 Concurrent Parity (Zero Cross-Slot Contamination)
// ============================================================================

TEST(DFlash2E2eGpuTest, MultiSlotBatch2Parity) {
    std::string skip_reason;
    const auto warp_path = resolve_dflash2_warp_path(skip_reason);
    if (!warp_path.has_value()) {
        GTEST_SKIP() << skip_reason;
    }

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    Qwen4LlgHelper llg{};
    ASSERT_NO_FATAL_FAILURE(llg.init_from_warp(*warp_path));

    const std::vector<int32_t> prose_prompt = llg.encode(
        "\xFF<|im_start|>user\n"
        "Describe why mountain climates are cooler than sea-level valleys in one short paragraph."
        "\xFF<|im_end|>\n\xFF<|im_start|>assistant\n\xFF<think>\n\n\xFF</think>\n\n");
    const std::vector<int32_t> code_prompt = llg.encode(
        "\xFF<|im_start|>user\n"
        "Implement a C++20 constexpr gcd function using Euclidean remainder and show two calls."
        "\xFF<|im_end|>\n\xFF<|im_start|>assistant\n\xFF<think>\n\n\xFF</think>\n\n");

    const SchedulerConfig off_cfg = make_dflash2_scheduler_cfg(
        /*max_batch=*/2, /*max_context=*/2048, /*max_chunk=*/128, WARP_SPECULATIVE_DISABLED,
        /*enable_prefix_cache=*/false);
    Qwen4DflashBundle bundle = create_qwen4_dflash2_bundle(*rt, *warp_path, off_cfg);
    ASSERT_NE(bundle.scheduler, nullptr);
    ASSERT_NE(bundle.drafter, nullptr);
    const size_t base_kv = bundle.backend->runtime_refs().global_kv_arena->live_blocks();

    auto run_pair = [&](uint64_t id0, uint64_t id1) {
        std::unordered_map<uint64_t, std::vector<StepEvent>> out;
        EXPECT_EQ(bundle.facade->submit(make_greedy_req(id0, prose_prompt, 64)), WARP_OK);
        EXPECT_EQ(bundle.facade->submit(make_greedy_req(id1, code_prompt, 64)), WARP_OK);
        EXPECT_EQ(bundle.facade->run_until_idle([&](const StepEvent& ev) {
            EXPECT_EQ(ev.status, WARP_OK);
            out[ev.request_id].push_back(ev);
        }),
                  WARP_OK);
        return out;
    };

    const auto off_pair = run_pair(10ULL, 11ULL);
    ASSERT_GT(extract_tokens(off_pair.at(10ULL)).size(), 8U);
    ASSERT_GT(extract_tokens(off_pair.at(11ULL)).size(), 8U);
    assert_zero_global_kv_leaks(*bundle.backend, base_kv, "batch2-off");

    SchedulerConfig on_cfg = off_cfg;
    on_cfg.speculative = WARP_SPECULATIVE_ENABLED;
    ASSERT_EQ(bundle.facade->reconfigure(
                  on_cfg, 0U, bundle.backend->runtime_refs().global_kv_arena->max_pages()),
              WARP_OK);
    EXPECT_EQ(bundle.drafter->vram_slot_ring_bytes(), kExpectedSlotRingBytes);

    const EngineMetrics m_before = bundle.facade->metrics();
    const auto on_pair = run_pair(20ULL, 21ULL);
    const EngineMetrics m_after = bundle.facade->metrics();

    expect_greedy_parity_hybrid_safe(on_pair.at(20ULL), off_pair.at(10ULL), "B=2 slot 0 (prose)",
                                     /*require_exact=*/false);
    expect_greedy_parity_hybrid_safe(on_pair.at(21ULL), off_pair.at(11ULL), "B=2 slot 1 (code)",
                                     /*require_exact=*/false);
    EXPECT_GT(m_after.spec.draft_tokens_total, m_before.spec.draft_tokens_total);
    EXPECT_GT(m_after.spec.accepted_tokens_total, m_before.spec.accepted_tokens_total);
    assert_zero_global_kv_leaks(*bundle.backend, base_kv, "batch2-on");
}

// ============================================================================
// Test 5: Multimodal <|image_pad|> + Non-Zero M-RoPE Delta Parity
// ============================================================================

TEST(DFlash2E2eGpuTest, MultimodalImagePadParity) {
    std::string skip_reason;
    const auto warp_path = resolve_dflash2_warp_path(skip_reason);
    if (!warp_path.has_value()) {
        GTEST_SKIP() << skip_reason;
    }

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    Qwen4LlgHelper llg{};
    ASSERT_NO_FATAL_FAILURE(llg.init_from_warp(*warp_path));

    const SchedulerConfig off_cfg = make_dflash2_scheduler_cfg(
        /*max_batch=*/1, /*max_context=*/2048, /*max_chunk=*/128, WARP_SPECULATIVE_DISABLED,
        /*enable_prefix_cache=*/false);
    Qwen4DflashBundle bundle = create_qwen4_dflash2_bundle(*rt, *warp_path, off_cfg);
    ASSERT_NE(bundle.scheduler, nullptr);
    ASSERT_NE(bundle.drafter, nullptr);
    if (!bundle.facade->media_capabilities().vision.supported) {
        GTEST_SKIP() << "vision encoder not present in " << warp_path->string();
    }
    const size_t base_kv = bundle.backend->runtime_refs().global_kv_arena->live_blocks();

    // 64x64 RGB8 image -> grid_h=4, grid_w=4 -> 4 merged <|image_pad|> tokens, mrope_delta = -2.
    constexpr uint32_t kImgH = 64U;
    constexpr uint32_t kImgW = 64U;
    constexpr int32_t kImgTokens = 4;
    std::vector<uint8_t> rgb(kImgH * kImgW * 3U);
    for (size_t i = 0U; i < rgb.size(); ++i) {
        rgb[i] = static_cast<uint8_t>((i * 37U + 11U) & 0xFFU);
    }

    std::vector<int32_t> prompt_mm = llg.encode("\xFF<|im_start|>user\n\xFF<|vision_start|>");
    const auto img_offset = static_cast<int32_t>(prompt_mm.size());
    for (int32_t i = 0; i < kImgTokens; ++i) {
        prompt_mm.push_back(kTokImagePad);
    }
    const std::vector<int32_t> tail = llg.encode(
        "\xFF<|vision_end|>Describe the colors and geometric pattern in this image concisely."
        "\xFF<|im_end|>\n\xFF<|im_start|>assistant\n\xFF<think>\n\n\xFF</think>\n\n");
    prompt_mm.insert(prompt_mm.end(), tail.begin(), tail.end());

    const MediaSpanDesc span_check =
        make_rgb8_media_span(rgb, img_offset, kImgTokens, kImgH, kImgW);
    auto grid_res = make_qwen4_image_grid(span_check, 16, 2);
    ASSERT_TRUE(grid_res.ok()) << grid_res.error;
    auto delta_res = compute_qwen4_mrope_delta(static_cast<int32_t>(prompt_mm.size()),
                                               std::span<const Qwen4ImageGrid>(&(*grid_res.value),
                                                                               1U));
    ASSERT_TRUE(delta_res.ok()) << delta_res.error;
    ASSERT_NE(*delta_res.value, 0);

    auto make_mm_req = [&](uint64_t req_id) {
        GenerationRequest req = make_greedy_req(req_id, prompt_mm, 64);
        req.media_spans.push_back(make_rgb8_media_span(rgb, img_offset, kImgTokens, kImgH, kImgW));
        return req;
    };

    const std::vector<StepEvent> events_off = run_single_req(*bundle.facade, make_mm_req(100ULL));
    ASSERT_GT(extract_tokens(events_off).size(), 8U);
    EXPECT_GE(bundle.facade->metrics().vision.vision_images_total, 1ULL);
    assert_zero_global_kv_leaks(*bundle.backend, base_kv, "mm-off");

    SchedulerConfig on_cfg = off_cfg;
    on_cfg.speculative = WARP_SPECULATIVE_ENABLED;
    ASSERT_EQ(bundle.facade->reconfigure(
                  on_cfg, 0U, bundle.backend->runtime_refs().global_kv_arena->max_pages()),
              WARP_OK);

    const EngineMetrics m_before = bundle.facade->metrics();
    const std::vector<StepEvent> events_on = run_single_req(*bundle.facade, make_mm_req(101ULL));
    const EngineMetrics m_after = bundle.facade->metrics();

    expect_greedy_parity_hybrid_safe(events_on, events_off, "multimodal-image-pad",
                                     /*require_exact=*/false);
    EXPECT_GT(m_after.vision.vision_images_total, m_before.vision.vision_images_total);
    EXPECT_GT(m_after.spec.draft_tokens_total, m_before.spec.draft_tokens_total);
    assert_zero_global_kv_leaks(*bundle.backend, base_kv, "mm-on");
}

// ============================================================================
// Test 6: Stochastic Sparse Top-K + llguidance JSON Schema 0% Forbidden Leak
// ============================================================================

TEST(DFlash2E2eGpuTest, StochasticSparseTopKAndLlguidanceZeroLeak) {
    std::string skip_reason;
    const auto warp_path = resolve_dflash2_warp_path(skip_reason);
    if (!warp_path.has_value()) {
        GTEST_SKIP() << skip_reason;
    }

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);

    Qwen4LlgHelper llg{};
    ASSERT_NO_FATAL_FAILURE(llg.init_from_warp(*warp_path));

    const SchedulerConfig cfg = make_dflash2_scheduler_cfg(
        /*max_batch=*/1, /*max_context=*/2048, /*max_chunk=*/128, WARP_SPECULATIVE_ENABLED,
        /*enable_prefix_cache=*/false);
    Qwen4DflashBundle bundle = create_qwen4_dflash2_bundle(*rt, *warp_path, cfg);
    ASSERT_NE(bundle.scheduler, nullptr);
    ASSERT_NE(bundle.drafter, nullptr);
    EXPECT_TRUE(bundle.drafter->provides_sparse_topk_distributions());
    const size_t base_kv = bundle.backend->runtime_refs().global_kv_arena->live_blocks();

    // Part A: Unconstrained stochastic T = 0.8 (top_p = 0.95, top_k = 20, fixed seed).
    {
        GenerationRequest req{};
        req.request_id = 1ULL;
        req.prompt_tokens = llg.encode(
            "\xFF<|im_start|>user\n"
            "Write a short paragraph about how compilers optimize loops."
            "\xFF<|im_end|>\n\xFF<|im_start|>assistant\n\xFF<think>\n\n\xFF</think>\n\n");
        req.max_new_tokens = 64;
        req.sampling.temperature = 0.8F;
        req.sampling.top_p = 0.95F;
        req.sampling.top_k = 20;
        req.sampling.seed = 20260423ULL;
        req.sampling.top_logprobs = 5U;
        req.reasoning.enable_thinking = false;

        const EngineMetrics m_before = bundle.facade->metrics();
        const std::vector<StepEvent> events = run_single_req(*bundle.facade, req);
        const EngineMetrics m_after = bundle.facade->metrics();
        const std::vector<int32_t> toks = extract_tokens(events);

        ASSERT_GT(toks.size(), 8U);
        for (const StepEvent& ev : events) {
            EXPECT_EQ(ev.status, WARP_OK);
            EXPECT_TRUE(std::isfinite(ev.logprob));
            for (uint32_t k = 0U; k < ev.top_count; ++k) {
                EXPECT_GE(ev.top_logprobs[k].token_id, 0);
                EXPECT_LT(ev.top_logprobs[k].token_id, kVocabSize);
                EXPECT_TRUE(std::isfinite(ev.top_logprobs[k].logprob));
            }
        }
        EXPECT_GT(m_after.spec.draft_tokens_total, m_before.spec.draft_tokens_total);
        EXPECT_GT(m_after.spec.accepted_tokens_total, m_before.spec.accepted_tokens_total);
        assert_zero_global_kv_leaks(*bundle.backend, base_kv, "stoch-sparse-topk");
    }

    // Part B: llguidance JSON schema constrained generation at T = 0.0 and T = 0.8 with
    //         top_logprobs = 5 and independent step-by-step mask verification (0% leak).
    constexpr const char* kJsonSchema =
        R"({"type":"object","properties":{)"
        R"("name":{"type":"string","minLength":1,"maxLength":24},)"
        R"("count":{"type":"integer","minimum":0,"maximum":999})"
        R"(},"required":["name","count"],"additionalProperties":false})";

    const std::vector<int32_t> json_prompt = llg.encode(
        "\xFF<|im_start|>user\n"
        "Return a JSON object with fields name set to \"warp\" and count set to 42."
        "\xFF<|im_end|>\n\xFF<|im_start|>assistant\n\xFF<think>\n\n\xFF</think>\n\n");

    for (const float temp : {0.0F, 0.8F}) {
        const char* label = (temp == 0.0F) ? "llg-json-T0" : "llg-json-T08";
        UniqueLlgMatcher matcher = llg.make_matcher("json_schema", kJsonSchema);
        ASSERT_NE(matcher, nullptr);

        GenerationRequest req{};
        req.request_id = (temp == 0.0F) ? 10ULL : 11ULL;
        req.prompt_tokens = json_prompt;
        req.max_new_tokens = 96;
        req.sampling.temperature = temp;
        req.sampling.top_p = (temp > 0.0F) ? 0.95F : 1.0F;
        req.sampling.top_k = (temp > 0.0F) ? 20 : 0;
        req.sampling.seed = 4242ULL;
        req.sampling.top_logprobs = 5U;
        req.reasoning.enable_thinking = false;
        req.grammar_matcher = matcher.release();

        const std::vector<StepEvent> events = run_single_req(*bundle.facade, req);
        ASSERT_FALSE(events.empty()) << label;

        UniqueLlgMatcher oracle = llg.make_matcher("json_schema", kJsonSchema);
        ASSERT_NE(oracle, nullptr);
        const size_t mask_bytes = llg_matcher_get_mask_byte_size(oracle.get());
        std::vector<uint32_t> mask_words(mask_bytes / sizeof(uint32_t), 0U);
        size_t checked_top_lp = 0U;

        for (size_t i = 0U; i < events.size(); ++i) {
            const StepEvent& ev = events[i];
            EXPECT_EQ(ev.status, WARP_OK) << label << " step " << i;
            EXPECT_TRUE(std::isfinite(ev.logprob)) << label << " non-finite logprob at " << i;
            if (ev.token_id < 0) {
                continue;
            }
            if (llg_matcher_is_stopped(oracle.get())) {
                break;
            }
            ASSERT_EQ(llg_matcher_compute_mask_into(oracle.get(), mask_words.data(), mask_bytes), 0)
                << label;
            const auto utok = static_cast<uint32_t>(ev.token_id);
            const bool tok_allowed = ((mask_words[utok >> 5U] >> (utok & 31U)) & 1U) != 0U;
            EXPECT_TRUE(tok_allowed)
                << label << " grammar-forbidden token leaked at step " << i << ": " << ev.token_id;

            for (uint32_t k = 0U; k < ev.top_count; ++k) {
                const int32_t tid = ev.top_logprobs[k].token_id;
                EXPECT_TRUE(std::isfinite(ev.top_logprobs[k].logprob))
                    << label << " non-finite top_logprob at step " << i;
                ASSERT_GE(tid, 0);
                ASSERT_LT(tid, kVocabSize);
                const auto ut = static_cast<uint32_t>(tid);
                const bool allowed = ((mask_words[ut >> 5U] >> (ut & 31U)) & 1U) != 0U;
                EXPECT_TRUE(allowed)
                    << label << " forbidden top_logprob token leaked at step " << i << ": " << tid;
                ++checked_top_lp;
            }
            ASSERT_EQ(llg_matcher_consume_token(oracle.get(), utok), 0) << label;
        }
        EXPECT_GT(checked_top_lp, 0U) << label;

        const std::string decoded = llg.decode_stripping_eos(extract_tokens(events));
        const nlohmann::json parsed = nlohmann::json::parse(decoded, nullptr, false);
        ASSERT_FALSE(parsed.is_discarded()) << label << " invalid JSON: " << decoded;
        ASSERT_TRUE(parsed.is_object()) << label << " expected object: " << decoded;
        EXPECT_EQ(parsed.size(), 2U) << label << " unexpected properties: " << decoded;
        ASSERT_TRUE(parsed.contains("name") && parsed["name"].is_string()) << decoded;
        ASSERT_TRUE(parsed.contains("count") && parsed["count"].is_number_integer()) << decoded;
        assert_zero_global_kv_leaks(*bundle.backend, base_kv, label);
    }
}

// ============================================================================
// Test 7: Negative Red Controls, Budget Exhaustion, granted_k < 7, Reconfigure & Park
// ============================================================================

TEST(DFlash2E2eGpuTest, NegativeRedControlsAndReconfigureParkZeroLeak) {
    std::string skip_reason;
    const auto warp_path = resolve_dflash2_warp_path(skip_reason);
    if (!warp_path.has_value()) {
        GTEST_SKIP() << skip_reason;
    }

    auto rt = create_test_runtime();
    ASSERT_NE(rt, nullptr);
    const cudaStream_t stream = rt->compute_stream();

    Qwen4LlgHelper llg{};
    ASSERT_NO_FATAL_FAILURE(llg.init_from_warp(*warp_path));

    const SchedulerConfig on_cfg = make_dflash2_scheduler_cfg(
        /*max_batch=*/1, /*max_context=*/2048, /*max_chunk=*/128, WARP_SPECULATIVE_ENABLED,
        /*enable_prefix_cache=*/false);
    Qwen4DflashBundle bundle = create_qwen4_dflash2_bundle(*rt, *warp_path, on_cfg);
    ASSERT_NE(bundle.scheduler, nullptr);
    ASSERT_NE(bundle.drafter, nullptr);
    const size_t base_kv = bundle.backend->runtime_refs().global_kv_arena->live_blocks();
    const size_t global_max_pages = bundle.backend->runtime_refs().global_kv_arena->max_pages();

    // 1. Verify initial VRAM + Pinned RAM footprint with DFlash 2 enabled.
    const EngineMemorySnapshot snap_init = bundle.facade->memory_snapshot();
    const uint64_t expected_vram = snap_init.vram_drafter_bytes;
    EXPECT_GT(expected_vram, 0ULL);
    EXPECT_EQ(snap_init.pinned_drafter_bytes, kExpectedPinnedDrafterBytes);
    EXPECT_EQ(snap_init.vram_drafter_slot_bytes, kExpectedSlotRingBytes);

    // 2. Structural invalid-arg red controls on run_commit_and_draft_step.
    const Dflash2GpuSlotMeta valid_meta{
        .pos0 = 16,
        .min_pos = 0,
        .keep = 4,
        .anchor_token_id = 9707,
        .commit_src_row = 0,
        .commit_pos0 = 12,
    };
    EXPECT_EQ(bundle.drafter->run_commit_and_draft_step(
                  std::span<const Dflash2GpuSlotMeta>{}, 0.0F, 0ULL, false, stream),
              WARP_ERR_INVALID_ARG);
    const std::array<Dflash2GpuSlotMeta, 2U> over_batch{valid_meta, valid_meta};
    EXPECT_EQ(bundle.drafter->run_commit_and_draft_step(over_batch, 0.0F, 0ULL, false, stream),
              WARP_ERR_INVALID_ARG);
    Dflash2GpuSlotMeta bad_keep = valid_meta;
    bad_keep.keep = static_cast<int32_t>(kDflash2BlockSize) + 1;
    EXPECT_EQ(bundle.drafter->run_commit_and_draft_step(std::span(&bad_keep, 1U), 0.0F, 0ULL, false,
                                                        stream),
              WARP_ERR_INVALID_ARG);
    Dflash2GpuSlotMeta bad_pos = valid_meta;
    bad_pos.pos0 = -1;
    EXPECT_EQ(bundle.drafter->run_commit_and_draft_step(std::span(&bad_pos, 1U), 0.0F, 0ULL, false,
                                                        stream),
              WARP_ERR_INVALID_ARG);
    Dflash2GpuSlotMeta bad_commit_span = valid_meta;
    bad_commit_span.commit_src_row = static_cast<int32_t>(kDflash2DefaultTapDecodeCap) - 2;
    bad_commit_span.keep = 4;
    EXPECT_EQ(bundle.drafter->run_commit_and_draft_step(std::span(&bad_commit_span, 1U), 0.0F, 0ULL,
                                                        false, stream),
              WARP_ERR_INVALID_ARG);

    // Prove invalid calls did not corrupt state: capture clean budgeted output on pristine ring.
    const std::array<Dflash2GpuSlotMeta, 1U> one_meta{valid_meta};
    fill_decode_tap_lane_det(*bundle.drafter, 77U, stream);
    poison_drafter_outputs(*bundle.drafter, 1U, stream);
    ASSERT_EQ(bundle.drafter->run_commit_and_draft_step(one_meta, 0.0F, 999ULL,
                                                        /*use_graph=*/true, stream),
              WARP_OK);
    const DraftStepOutputs budgeted_out =
        download_and_validate_outputs(*bundle.drafter, 1U, stream);
    EXPECT_TRUE(bundle.drafter->has_captured_graph(1U));

    // 3. Live reconfigure -> WARP_SPECULATIVE_DISABLED: 0 B VRAM and 0 B Pinned RAM.
    SchedulerConfig off_cfg = on_cfg;
    off_cfg.speculative = WARP_SPECULATIVE_DISABLED;
    ASSERT_EQ(bundle.facade->reconfigure(off_cfg, 0U, global_max_pages), WARP_OK);
    const EngineMemorySnapshot snap_off = bundle.facade->memory_snapshot();
    EXPECT_EQ(snap_off.vram_drafter_bytes, 0ULL);
    EXPECT_EQ(snap_off.pinned_drafter_bytes, 0ULL);
    EXPECT_FALSE(bundle.drafter->is_ready());

    // 4. CudaGraphsPoolBudget(0 B) exhaustion red control (standalone DFlash2Drafter while
    //    backend drafter is unmapped so VRAM stays bounded).
    {
        CudaGraphsPoolBudget zero_budget(0ULL);
        Dflash2Options z_opts{};
        z_opts.warp_file = &bundle.backend->weights().warp_file();
        z_opts.reservoir = &rt->reservoir();
        z_opts.quiescer = &rt->quiescer();
        z_opts.graphs_budget = &zero_budget;
        z_opts.cublaslt = &rt->cublaslt_executor();
        z_opts.cublaslt_pipeline = &rt->cublaslt_pipeline();
        z_opts.target_views = to_dflash2_target_views(bundle.backend->target_views());
        z_opts.sm_count = rt->prober_result().sm_count;
        z_opts.max_batch = 1U;
        z_opts.start_enabled = true;

        auto z_res = DFlash2Drafter::create(z_opts);
        ASSERT_TRUE(z_res.ok()) << z_res.error;
        DFlash2Drafter& zero_drafter = *(*z_res.value);

        fill_decode_tap_lane_det(zero_drafter, 77U, stream);
        EXPECT_EQ(zero_drafter.prepare_for_capture(128, stream), WARP_REFUSED_CAPACITY);
        EXPECT_FALSE(zero_drafter.has_captured_graph(1U));
        EXPECT_EQ(zero_budget.reserved_bytes(), 0ULL);

        EXPECT_EQ(zero_drafter.run_commit_and_draft_step(one_meta, 0.0F, 999ULL,
                                                         /*use_graph=*/true, stream),
                  WARP_REFUSED_CAPACITY);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_FALSE(zero_drafter.has_captured_graph(1U));
        EXPECT_EQ(zero_budget.reserved_bytes(), 0ULL);

        // Eager fallback succeeds with 0 graph reservations and bit-exact match vs budgeted.
        poison_drafter_outputs(zero_drafter, 1U, stream);
        ASSERT_EQ(zero_drafter.run_commit_and_draft_step(one_meta, 0.0F, 999ULL,
                                                         /*use_graph=*/false, stream),
                  WARP_OK);
        const DraftStepOutputs zero_eager_out =
            download_and_validate_outputs(zero_drafter, 1U, stream);
        EXPECT_FALSE(zero_drafter.has_captured_graph(1U));
        EXPECT_EQ(zero_budget.reserved_bytes(), 0ULL);
        expect_bit_exact_outputs(zero_eager_out, budgeted_out, "zero-budget-eager-vs-budgeted");

        // draft_batch() gracefully falls back to eager on WARP_REFUSED_CAPACITY without failing
        // live inference and leaves graph reservations at 0 B.
        speculative::NeuralDraftRequest db_req{};
        db_req.slot_idx = 0;
        db_req.seq_id = 0;
        db_req.draft_len = static_cast<int>(kDflash2DraftTokens);
        db_req.anchor_position = 16;
        db_req.kv_len_before = 16;
        db_req.anchor_token_id = 9707;
        db_req.temperature = 0.0F;
        db_req.seed = 999ULL;
        const std::array<speculative::NeuralDraftRequest, 1U> db_reqs{db_req};
        std::array<speculative::NeuralDraftResult, 1U> db_outs{};
        EXPECT_EQ(zero_drafter.draft_batch(db_reqs, db_outs, stream), WARP_OK);
        EXPECT_FALSE(db_outs[0].used_cuda_graph);
        EXPECT_EQ(db_outs[0].proposal.draft_len, static_cast<int>(kDflash2DraftTokens));
        for (int k = 0; k < db_outs[0].proposal.draft_len; ++k) {
            EXPECT_GE(db_outs[0].proposal.token_ids[static_cast<size_t>(k)], 0);
            EXPECT_LT(db_outs[0].proposal.token_ids[static_cast<size_t>(k)], kVocabSize);
        }
        EXPECT_FALSE(zero_drafter.has_captured_graph(1U));
        EXPECT_EQ(zero_budget.reserved_bytes(), 0ULL);
    }

    // 5. Capture DFlash 2 OFF greedy baselines for max_tokens = 5 (granted_k < 7) and 32.
    const std::vector<int32_t> prompt = llg.encode(
        "\xFF<|im_start|>user\n"
        "List the first five prime numbers and briefly explain what a prime number is."
        "\xFF<|im_end|>\n\xFF<|im_start|>assistant\n\xFF<think>\n\n\xFF</think>\n\n");

    const std::vector<StepEvent> ev_off_5 =
        run_single_req(*bundle.facade, make_greedy_req(201ULL, prompt, 5));
    const std::vector<StepEvent> ev_off_32 =
        run_single_req(*bundle.facade, make_greedy_req(202ULL, prompt, 32));
    ASSERT_EQ(extract_tokens(ev_off_5).size(), 5U);
    ASSERT_GT(extract_tokens(ev_off_32).size(), 8U);

    // 6. Live reconfigure back -> WARP_SPECULATIVE_ENABLED: exact VRAM + Pinned restored.
    ASSERT_EQ(bundle.facade->reconfigure(on_cfg, 0U, global_max_pages), WARP_OK);
    const EngineMemorySnapshot snap_re = bundle.facade->memory_snapshot();
    EXPECT_EQ(snap_re.vram_drafter_bytes, expected_vram);
    EXPECT_EQ(snap_re.pinned_drafter_bytes, kExpectedPinnedDrafterBytes);
    EXPECT_TRUE(bundle.drafter->is_ready());

    // 7. Valid runtime granted_k < 7 (max_tokens = 5): exact token-for-token parity vs OFF.
    const std::vector<StepEvent> ev_on_5 =
        run_single_req(*bundle.facade, make_greedy_req(203ULL, prompt, 5));
    expect_greedy_parity_hybrid_safe(ev_on_5, ev_off_5, "max_tokens=5 (granted_k < 7)",
                                     /*require_exact=*/true);

    // 8. RAM_PARKED 0 B leak check (including idempotent double on_weights_parked()) ->
    //    on_weights_reactivated() -> exact restore + greedy parity.
    ASSERT_EQ(bundle.facade->on_before_park(), WARP_OK);
    bundle.facade->on_weights_parked();
    bundle.backend->on_weights_parked();
    const EngineMemorySnapshot snap_parked = bundle.facade->memory_snapshot();
    EXPECT_EQ(snap_parked.vram_drafter_bytes, 0ULL);
    EXPECT_EQ(snap_parked.pinned_drafter_bytes, 0ULL);
    EXPECT_FALSE(bundle.drafter->is_ready());

    ASSERT_EQ(bundle.facade->on_weights_reactivated(), WARP_OK);
    const EngineMemorySnapshot snap_unparked = bundle.facade->memory_snapshot();
    EXPECT_EQ(snap_unparked.vram_drafter_bytes, expected_vram);
    EXPECT_EQ(snap_unparked.pinned_drafter_bytes, kExpectedPinnedDrafterBytes);
    EXPECT_TRUE(bundle.drafter->is_ready());

    const std::vector<StepEvent> ev_on_32 =
        run_single_req(*bundle.facade, make_greedy_req(204ULL, prompt, 32));
    expect_greedy_parity_hybrid_safe(ev_on_32, ev_off_32, "post-unpark-32",
                                     /*require_exact=*/false);
    assert_zero_global_kv_leaks(*bundle.backend, base_kv, "reconfigure-park-unpark");
}

} // namespace
} // namespace warp::speculative_dflash2
