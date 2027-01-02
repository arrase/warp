#include "dflash2_drafter.hpp"

#include "dflash2_head_topk.hpp"
#include "dflash2_kernels.hpp"
#include "warp/checked_math.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace warp::speculative_dflash2 {
namespace {

inline constexpr size_t kScratchAlign = static_cast<size_t>(kWarpPlaneAlign); // 256 B
inline constexpr size_t kPrivateCublasLtWorkspaceBytes = 4ULL * kMiB;
inline constexpr int64_t kWindowPrepareMaxM = 64LL;
inline constexpr size_t kDefaultMaxPrefillSubRows = 64U;

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

[[nodiscard]] bool push_aligned(size_t& cursor, size_t bytes, size_t& out_off) noexcept {
    if (!checked_align_up_pow2(cursor, kScratchAlign, out_off)) {
        return false;
    }
    return checked_add(out_off, std::max<size_t>(1U, bytes), cursor);
}

[[nodiscard]] size_t fp8_act_scratch_bytes(int64_t m, int64_t k) noexcept {
    size_t codes = 0U;
    size_t scale_off = 0U;
    size_t amax_off = 0U;
    size_t total = 0U;
    if (m <= 0LL || k <= 0LL ||
        !checked_mul(static_cast<size_t>(m), static_cast<size_t>(k), codes) ||
        !checked_align_up_pow2(codes, kScratchAlign, scale_off) ||
        !checked_add(scale_off, kScratchAlign, amax_off) ||
        !checked_add(amax_off, kScratchAlign + kernels::kActAmaxScratchBytes, total)) {
        return 0U;
    }
    return total;
}

[[nodiscard]] size_t body_linear_scratch_bytes(const Dflash2LinearWeight& w, int64_t m,
                                               int sm_count) noexcept {
    size_t needed = 0U;
    if (w.codec == Dflash2BodyCodec::Nvfp4Planes) {
        needed = std::max(needed, kernels::nvfp4_w4a16_scratch_bytes(m, w.n, w.k, sm_count));
        needed = std::max(needed, kernels::nvfp4_act_scratch_layout(m, w.k).total_bytes);
    } else {
        needed = std::max(needed, kernels::fp8_w8a16_scratch_bytes(m, w.n, w.k, sm_count));
        needed = std::max(needed, fp8_act_scratch_bytes(m, w.k));
    }
    return needed;
}

[[nodiscard]] bool is_target_views_empty(const Dflash2TargetViews& v) noexcept {
    return v.d_lm_head_fp8 == nullptr && v.d_lm_head_scale_inv == nullptr &&
           v.d_embed_tokens_bf16 == nullptr && v.vocab_size == 0 && v.hidden_size == 0;
}

[[nodiscard]] bool is_target_views_matching(const Dflash2TargetViews& v,
                                            const Dflash2Config& cfg) noexcept {
    return v.d_lm_head_fp8 != nullptr && v.d_lm_head_scale_inv != nullptr &&
           v.d_embed_tokens_bf16 != nullptr &&
           v.vocab_size == static_cast<int32_t>(cfg.vocab_size) &&
           v.hidden_size == static_cast<int32_t>(cfg.hidden_size);
}

[[nodiscard]] bool target_views_equal(const Dflash2TargetViews& a,
                                      const Dflash2TargetViews& b) noexcept {
    return a.d_lm_head_fp8 == b.d_lm_head_fp8 && a.d_lm_head_scale_inv == b.d_lm_head_scale_inv &&
           a.d_embed_tokens_bf16 == b.d_embed_tokens_bf16 && a.embed_is_uva == b.embed_is_uva &&
           a.vocab_size == b.vocab_size && a.hidden_size == b.hidden_size;
}

void append_unique_spec(std::vector<CublasLtPrepareSpec>& specs,
                        const CublasLtPrepareSpec& candidate) {
    for (const CublasLtPrepareSpec& existing : specs) {
        if (existing.key == candidate.key) {
            return;
        }
    }
    specs.push_back(candidate);
}

struct StreamSyncOnError {
    cudaStream_t stream = nullptr;
    bool armed = false;

    explicit StreamSyncOnError(cudaStream_t s) noexcept : stream(s) {}
    ~StreamSyncOnError() noexcept {
        if (armed) {
            (void)cudaStreamSynchronize(stream);
        }
    }

    StreamSyncOnError(const StreamSyncOnError&) = delete;
    StreamSyncOnError& operator=(const StreamSyncOnError&) = delete;
    StreamSyncOnError(StreamSyncOnError&&) = delete;
    StreamSyncOnError& operator=(StreamSyncOnError&&) = delete;
};

} // namespace

DFlash2Drafter::~DFlash2Drafter() noexcept {
    invalidate_graphs();
    release_runtime_resources();
}

Result<std::unique_ptr<DFlash2Drafter>> DFlash2Drafter::create(const Dflash2Options& opts) {
    if (opts.warp_file == nullptr || opts.reservoir == nullptr || opts.quiescer == nullptr ||
        opts.cublaslt == nullptr || opts.sm_count == 0U || opts.max_batch == 0U ||
        opts.max_batch > kMaxSupportedSlots || !std::isfinite(opts.draft_temp_scale) ||
        opts.draft_temp_scale < 0.0F) {
        return Result<std::unique_ptr<DFlash2Drafter>>::failure(
            "Dflash2Options missing required runtime pointers or valid geometry");
    }

    auto weights_res = DFlash2Weights::create(*opts.warp_file, *opts.reservoir, *opts.quiescer,
                                              opts.max_batch, opts.start_enabled);
    if (!weights_res.ok()) {
        return Result<std::unique_ptr<DFlash2Drafter>>::failure(std::move(weights_res.error));
    }

    const Dflash2Config& cfg = (*weights_res.value)->config();
    if (!is_target_views_empty(opts.target_views) &&
        !is_target_views_matching(opts.target_views, cfg)) {
        return Result<std::unique_ptr<DFlash2Drafter>>::failure(
            "Dflash2Options::target_views incompatible with drafter/dflash2 config");
    }

    auto out = std::make_unique<DFlash2Drafter>(PrivateTag{});
    out->weights_ = std::move(*weights_res.value);
    out->quiescer_ = opts.quiescer;
    out->graphs_budget_ = opts.graphs_budget;
    out->cublaslt_ = opts.cublaslt;
    out->shared_cublaslt_pipeline_ = opts.cublaslt_pipeline;
    out->compute_stream_ = opts.compute_stream;
    out->target_views_ = opts.target_views;
    out->sm_count_ = opts.sm_count;
    out->max_batch_ = opts.max_batch;
    out->draft_temp_scale_ = opts.draft_temp_scale;
    out->slots_.assign(opts.max_batch, SlotState{});

    if (opts.start_enabled) {
        if (const warp_status_t st = out->alloc_runtime_resources(); st != WARP_OK) {
            (void)out->weights_->set_mapped(false);
            return Result<std::unique_ptr<DFlash2Drafter>>::failure(std::format(
                "failed to allocate DFlash 2 runtime resources (status={})", static_cast<int>(st)));
        }
        if (const warp_status_t st = out->ensure_kernels_prepared(false, out->compute_stream_);
            st != WARP_OK) {
            out->release_runtime_resources();
            (void)out->weights_->set_mapped(false);
            return Result<std::unique_ptr<DFlash2Drafter>>::failure(std::format(
                "failed to prepare DFlash 2 kernels/cuBLASLt (status={})", static_cast<int>(st)));
        }
        if (out->target_views_valid()) {
            if (const warp_status_t st = out->ensure_mask_embed_cached(out->compute_stream_);
                st != WARP_OK) {
                out->release_runtime_resources();
                (void)out->weights_->set_mapped(false);
                return Result<std::unique_ptr<DFlash2Drafter>>::failure(std::format(
                    "failed to cache DFlash 2 mask embedding (status={})", static_cast<int>(st)));
            }
            if (const cudaError_t err = cudaStreamSynchronize(out->compute_stream_);
                err != cudaSuccess) {
                out->release_runtime_resources();
                (void)out->weights_->set_mapped(false);
                return Result<std::unique_ptr<DFlash2Drafter>>::failure(
                    "failed to synchronize after DFlash 2 initialization");
            }
        }
    }

    return Result<std::unique_ptr<DFlash2Drafter>>::success(std::move(out));
}

int DFlash2Drafter::max_draft_tokens() const noexcept {
    return static_cast<int>(kDflash2DraftTokens);
}

bool DFlash2Drafter::is_ready() const noexcept {
    return weights_ != nullptr && weights_->is_mapped() && active_cublaslt_pipeline_ != nullptr &&
           active_cublaslt_pipeline_->valid() && d_ctrl_ != nullptr && h_ctrl_ring_ != nullptr;
}

uint64_t DFlash2Drafter::vram_bytes() const noexcept {
    return (weights_ != nullptr) ? weights_->vram_bytes() : 0ULL;
}

uint64_t DFlash2Drafter::pinned_bytes() const noexcept {
    return (weights_ != nullptr) ? weights_->pinned_bytes() : 0ULL;
}

std::byte* DFlash2Drafter::layer_tap_va() const noexcept {
    return (weights_ != nullptr) ? weights_->layer_tap_va() : nullptr;
}

hc::LayerTapConfig DFlash2Drafter::layer_tap_config() const noexcept {
    return (weights_ != nullptr) ? weights_->layer_tap_config() : hc::LayerTapConfig{};
}

uint64_t DFlash2Drafter::vram_slot_ring_bytes() const noexcept {
    return (weights_ != nullptr) ? weights_->slot_ring_bytes() : 0ULL;
}

const Dflash2Config& DFlash2Drafter::config() const noexcept {
    return weights_->config();
}

bool DFlash2Drafter::target_views_valid() const noexcept {
    return weights_ != nullptr && is_target_views_matching(target_views_, weights_->config());
}

bool DFlash2Drafter::has_captured_graph(size_t batch_size) const noexcept {
    for (const CapturedGraph& g : captured_graphs_) {
        if (g.batch_size == batch_size && g.exec != nullptr) {
            return true;
        }
    }
    return false;
}

void DFlash2Drafter::invalidate_graphs() noexcept {
    for (CapturedGraph& g : captured_graphs_) {
        if (g.exec != nullptr) {
            (void)cudaGraphExecDestroy(g.exec);
            g.exec = nullptr;
        }
        if (g.budget_reserved && graphs_budget_ != nullptr) {
            (void)graphs_budget_->release(kEstimatedBytesPerGraph);
            g.budget_reserved = false;
        }
    }
    captured_graphs_.clear();
}

void DFlash2Drafter::set_cuda_graphs_enabled(bool enabled) noexcept {
    if (cuda_graphs_enabled_ == enabled) {
        return;
    }
    cuda_graphs_enabled_ = enabled;
    if (!enabled) {
        invalidate_graphs();
    }
}

void DFlash2Drafter::update_target_views(const Dflash2TargetViews& views) noexcept {
    if (target_views_equal(target_views_, views)) {
        return;
    }
    if (quiescer_ != nullptr && !captured_graphs_.empty()) {
        (void)quiescer_->quiesce_and_run([]() noexcept { return WARP_OK; });
    }
    invalidate_graphs();
    target_views_ = views;
    if (weights_ != nullptr) {
        weights_->invalidate_mask_embed();
    }
}

warp_status_t DFlash2Drafter::alloc_runtime_resources() noexcept {
    release_runtime_resources();

    try {
        if (shared_cublaslt_pipeline_ != nullptr) {
            if (!shared_cublaslt_pipeline_->valid()) {
                return WARP_ERR_INVALID_ARG;
            }
            active_cublaslt_pipeline_ = shared_cublaslt_pipeline_;
        } else {
            auto ws_res = CudaDeviceArena::allocate(kPrivateCublasLtWorkspaceBytes);
            if (!ws_res.ok()) {
                return WARP_ERR_OUT_OF_MEMORY;
            }
            own_cublaslt_workspace_ = std::move(*ws_res.value);
            if (const warp_status_t st = own_cublaslt_pipeline_.init(
                    CublasLtSession::shared(),
                    static_cast<std::byte*>(own_cublaslt_workspace_.data()),
                    own_cublaslt_workspace_.size());
                st != WARP_OK) {
                own_cublaslt_workspace_ = CudaDeviceArena{};
                return st;
            }
            active_cublaslt_pipeline_ = &own_cublaslt_pipeline_;
        }

        // Carve fixed control + output banks out of weights_->drafter_scratch_va() (0 B extra).
        std::byte* const base = weights_->drafter_scratch_va();
        const size_t total_avail = weights_->drafter_scratch_bytes();
        if (base == nullptr || total_avail == 0U) {
            release_runtime_resources();
            return WARP_ERR_INTERNAL;
        }

        const size_t draft_tok_bytes =
            kMaxSupportedSlots * static_cast<size_t>(kDflash2DraftTokens) * sizeof(int32_t);
        const size_t topk_id_bytes = kMaxSupportedSlots * static_cast<size_t>(kDflash2DraftTokens) *
                                     static_cast<size_t>(kDflash2SelectorTopK) * sizeof(int32_t);
        const size_t topk_prob_bytes = kMaxSupportedSlots *
                                       static_cast<size_t>(kDflash2DraftTokens) *
                                       static_cast<size_t>(kDflash2SelectorTopK) * sizeof(float);
        const size_t conf_bytes =
            kMaxSupportedSlots * static_cast<size_t>(kDflash2DraftTokens) * sizeof(float);

        size_t cursor = 0U;
        size_t off_ctrl = 0U;
        size_t off_draft_tok = 0U;
        size_t off_topk_ids = 0U;
        size_t off_topk_probs = 0U;
        size_t off_conf = 0U;
        size_t off_overlay = 0U;

        const bool ok = push_aligned(cursor, sizeof(StepControlBlock), off_ctrl) &&
                        push_aligned(cursor, draft_tok_bytes, off_draft_tok) &&
                        push_aligned(cursor, topk_id_bytes, off_topk_ids) &&
                        push_aligned(cursor, topk_prob_bytes, off_topk_probs) &&
                        push_aligned(cursor, conf_bytes, off_conf) &&
                        checked_align_up_pow2(cursor, kScratchAlign, off_overlay) &&
                        off_overlay < total_avail;
        if (!ok) {
            release_runtime_resources();
            return WARP_ERR_INTERNAL;
        }

        d_ctrl_ = reinterpret_cast<StepControlBlock*>(base + off_ctrl);
        d_draft_tokens_out_ = reinterpret_cast<int32_t*>(base + off_draft_tok);
        d_draft_topk_ids_out_ = reinterpret_cast<int32_t*>(base + off_topk_ids);
        d_draft_topk_probs_out_ = reinterpret_cast<float*>(base + off_topk_probs);
        d_draft_conf_out_ = reinterpret_cast<float*>(base + off_conf);
        d_overlay_base_ = base + off_overlay;
        overlay_bytes_ = total_avail - off_overlay;

        // Verify at least B == 1 fits cleanly inside overlay_bytes_.
        TransientPlan check_b1{};
        if (!build_transient_plan(1U, check_b1)) {
            release_runtime_resources();
            return WARP_ERR_INTERNAL;
        }

        // Allocate tiny host-pinned control ring + D2H staging (0 B drift on PinnedHostMemory).
        void* raw_ring = nullptr;
        if (const cudaError_t err = cudaHostAlloc(
                &raw_ring, kStageRingDepth * sizeof(StepControlBlock), cudaHostAllocPortable);
            err != cudaSuccess) {
            release_runtime_resources();
            return cuda_to_warp(err);
        }
        h_ctrl_ring_ = static_cast<StepControlBlock*>(raw_ring);
        for (size_t i = 0U; i < kStageRingDepth; ++i) {
            h_ctrl_ring_[i] = StepControlBlock{};
        }
        ctrl_ring_cursor_ = 0U;

        for (cudaEvent_t& ev : ev_ctrl_ring_done_) {
            if (const cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
                err != cudaSuccess) {
                release_runtime_resources();
                return cuda_to_warp(err);
            }
        }

        void* raw_toks = nullptr;
        if (const cudaError_t err =
                cudaHostAlloc(&raw_toks, draft_tok_bytes, cudaHostAllocPortable);
            err != cudaSuccess) {
            release_runtime_resources();
            return cuda_to_warp(err);
        }
        h_draft_tokens_ = static_cast<int32_t*>(raw_toks);

        void* raw_conf = nullptr;
        if (const cudaError_t err = cudaHostAlloc(&raw_conf, conf_bytes, cudaHostAllocPortable);
            err != cudaSuccess) {
            release_runtime_resources();
            return cuda_to_warp(err);
        }
        h_draft_conf_ = static_cast<float*>(raw_conf);

        return WARP_OK;
    } catch (const std::bad_alloc&) {
        release_runtime_resources();
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        release_runtime_resources();
        return WARP_ERR_INTERNAL;
    }
}

void DFlash2Drafter::release_runtime_resources() noexcept {
    for (cudaEvent_t& ev : ev_ctrl_ring_done_) {
        if (ev != nullptr) {
            (void)cudaEventSynchronize(ev);
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    if (h_ctrl_ring_ != nullptr) {
        (void)cudaFreeHost(h_ctrl_ring_);
        h_ctrl_ring_ = nullptr;
    }
    if (h_draft_tokens_ != nullptr) {
        (void)cudaFreeHost(h_draft_tokens_);
        h_draft_tokens_ = nullptr;
    }
    if (h_draft_conf_ != nullptr) {
        (void)cudaFreeHost(h_draft_conf_);
        h_draft_conf_ = nullptr;
    }

    own_cublaslt_pipeline_.reset();
    own_cublaslt_workspace_ = CudaDeviceArena{};
    active_cublaslt_pipeline_ = nullptr;

    d_ctrl_ = nullptr;
    d_draft_tokens_out_ = nullptr;
    d_draft_topk_ids_out_ = nullptr;
    d_draft_topk_probs_out_ = nullptr;
    d_draft_conf_out_ = nullptr;
    d_overlay_base_ = nullptr;
    overlay_bytes_ = 0U;

    base_kernels_prepared_ = false;
    prefill_cublaslt_prepared_ = false;
    graph_warmed_ = false;
    graph_warmed_stream_ = nullptr;
    decode_tap_valid_ = true;
}

warp_status_t DFlash2Drafter::ensure_mask_embed_cached(cudaStream_t stream) noexcept {
    if (!is_ready()) {
        return WARP_ERR_BUSY;
    }
    if (weights_->mask_embed_cached()) {
        return WARP_OK;
    }
    if (!target_views_valid()) {
        return WARP_ERR_INVALID_ARG;
    }
    return weights_->cache_mask_embed(target_views_.d_embed_tokens_bf16, target_views_.vocab_size,
                                      target_views_.hidden_size, stream);
}

void DFlash2Drafter::append_base_cublaslt_specs(std::vector<CublasLtPrepareSpec>& specs) const {
    const Dflash2Config& cfg = weights_->config();
    const Dflash2LayerWeights& l0 = weights_->layers()[0];
    const uint32_t sm_target = active_cublaslt_pipeline_->sm_count_target();
    const uint64_t conv_proj_n =
        4ULL * static_cast<uint64_t>(cfg.hidden_size / cfg.selector.conv_group_size);
    append_unique_spec(specs,
                       CublasLtPrepareSpec{
                           .key =
                               CublasLtAlgoKey{
                                   .precision = CublasLtPrecision::BF16,
                                   .n = conv_proj_n,
                                   .k = static_cast<uint64_t>(cfg.hidden_size),
                                   .regime = CublasLtRegime::Decode,
                                   .output_dtype = CublasLtOutputDtype::FP32,
                                   .output_layout = CublasLtOutputLayout::RowMajor,
                                   .pointer_mode = CublasLtPointerMode::Host,
                                   .sm_count_target = sm_target,
                               },
                           .weight_sample = reinterpret_cast<const std::byte*>(l0.attn_conv_proj_w),
                           .weight_scale_sample = nullptr,
                       });
    append_unique_spec(specs, CublasLtPrepareSpec{
                                  .key =
                                      CublasLtAlgoKey{
                                          .precision = CublasLtPrecision::BF16,
                                          .n = static_cast<uint64_t>(cfg.selector.selector_rank),
                                          .k = static_cast<uint64_t>(cfg.hidden_size),
                                          .regime = CublasLtRegime::Decode,
                                          .output_dtype = CublasLtOutputDtype::FP32,
                                          .output_layout = CublasLtOutputLayout::RowMajor,
                                          .pointer_mode = CublasLtPointerMode::Host,
                                          .sm_count_target = sm_target,
                                      },
                                  .weight_sample = reinterpret_cast<const std::byte*>(
                                      weights_->selector_hidden_proj_w()),
                                  .weight_scale_sample = nullptr,
                              });
}

warp_status_t DFlash2Drafter::ensure_kernels_prepared(bool need_prefill_cublaslt,
                                                      cudaStream_t stream) noexcept {
    if (!is_ready()) {
        return WARP_ERR_BUSY;
    }

    const bool do_base = !base_kernels_prepared_;
    const bool do_prefill = need_prefill_cublaslt && !prefill_cublaslt_prepared_;
    if (!do_base && !do_prefill) {
        return WARP_OK;
    }

    const cudaStream_t eff_stream = (stream != nullptr) ? stream : compute_stream_;
    const Dflash2Config& cfg = weights_->config();
    const Dflash2LayerWeights& l0 = weights_->layers()[0];
    const uint32_t sm_target = active_cublaslt_pipeline_->sm_count_target();

    if (do_base) {
        if (cfg.body_codec == Dflash2BodyCodec::Nvfp4Planes) {
            if (const warp_status_t st = kernels::nvfp4_w4a16_window_prepare(kWindowPrepareMaxM);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const warp_status_t st = kernels::fp8_w8a16_window_prepare(kWindowPrepareMaxM);
                st != WARP_OK) {
                return st;
            }
        }
    }

    try {
        std::vector<CublasLtPrepareSpec> specs;
        specs.reserve(8U);

        if (do_base) {
            append_base_cublaslt_specs(specs);
        }

        if (do_prefill) {
            const CublasLtPrecision body_prec = (cfg.body_codec == Dflash2BodyCodec::Nvfp4Planes)
                                                    ? CublasLtPrecision::NVFP4
                                                    : CublasLtPrecision::FP8;
            const CublasLtPointerMode body_pm = (cfg.body_codec == Dflash2BodyCodec::Nvfp4Planes)
                                                    ? CublasLtPointerMode::Device
                                                    : CublasLtPointerMode::Host;

            auto add_prefill_linear = [&](const Dflash2LinearWeight& w) {
                append_unique_spec(specs,
                                   CublasLtPrepareSpec{
                                       .key =
                                           CublasLtAlgoKey{
                                               .precision = body_prec,
                                               .n = static_cast<uint64_t>(w.n),
                                               .k = static_cast<uint64_t>(w.k),
                                               .regime = CublasLtRegime::Prefill,
                                               .output_dtype = CublasLtOutputDtype::BF16,
                                               .output_layout = CublasLtOutputLayout::RowMajor,
                                               .pointer_mode = body_pm,
                                               .sm_count_target = sm_target,
                                           },
                                       .weight_sample = w.codes,
                                       .weight_scale_sample = w.scales,
                                   });
            };

            add_prefill_linear(weights_->fc());
            if (cfg.fused_qkv) {
                if (l0.has_sliced_kv_proj) {
                    add_prefill_linear(l0.kv_proj_slice);
                } else {
                    add_prefill_linear(l0.qkv_proj);
                }
            } else {
                add_prefill_linear(l0.k_proj);
                add_prefill_linear(l0.v_proj);
            }
        }

        if (!specs.empty()) {
            if (const warp_status_t st =
                    cublaslt_->prepare(*active_cublaslt_pipeline_, specs, eff_stream, do_base);
                st != WARP_OK) {
                return st;
            }
        }
    } catch (const std::bad_alloc&) {
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return WARP_ERR_INTERNAL;
    }

    if (do_base) {
        base_kernels_prepared_ = true;
        graph_warmed_ = true;
        graph_warmed_stream_ = eff_stream;
    }
    if (do_prefill) {
        prefill_cublaslt_prepared_ = true;
    }
    return WARP_OK;
}

warp_status_t DFlash2Drafter::ensure_graph_warmed(cudaStream_t stream) noexcept {
    if (const warp_status_t st = ensure_kernels_prepared(false, stream); st != WARP_OK) {
        return st;
    }
    if (graph_warmed_ && graph_warmed_stream_ == stream) {
        return WARP_OK;
    }
    try {
        std::vector<CublasLtPrepareSpec> specs;
        specs.reserve(2U);
        append_base_cublaslt_specs(specs);
        if (const warp_status_t st =
                cublaslt_->warmup_for_graph_capture(*active_cublaslt_pipeline_, specs, stream);
            st != WARP_OK) {
            return st;
        }
    } catch (const std::bad_alloc&) {
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return WARP_ERR_INTERNAL;
    }
    graph_warmed_ = true;
    graph_warmed_stream_ = stream;
    return WARP_OK;
}

bool DFlash2Drafter::build_transient_plan(size_t batch_size, TransientPlan& out) const noexcept {
    out = TransientPlan{};
    if (batch_size == 0U || d_overlay_base_ == nullptr || overlay_bytes_ == 0U) {
        return false;
    }

    const Dflash2Config& cfg = weights_->config();
    const Dflash2LayerWeights& l0 = weights_->layers()[0];
    const auto m = static_cast<int64_t>(batch_size * static_cast<size_t>(cfg.block_size));
    const auto draft_cols =
        static_cast<int32_t>(batch_size * static_cast<size_t>(kDflash2DraftTokens));
    const auto h = static_cast<size_t>(cfg.hidden_size);
    const auto inter = static_cast<size_t>(cfg.intermediate_size);
    const auto q_dim = static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(cfg.head_dim);
    const auto kv_dim = static_cast<size_t>(cfg.num_kv_heads) * static_cast<size_t>(cfg.head_dim);
    const auto dyn_cols = 4U * static_cast<size_t>(cfg.hidden_size / cfg.selector.conv_group_size);
    const auto m_sz = static_cast<size_t>(m);
    const int sm_i = static_cast<int>(sm_count_);

    // ---- Overlay 1: Commit Phase ----------------------------------------------------------------
    size_t c_cur = 0U;
    size_t off_packed = 0U;
    size_t off_fc_out = 0U;
    size_t off_fc_norm = 0U;
    size_t off_ctx_k = 0U;
    size_t off_ctx_v = 0U;
    size_t off_ctx_qkv = 0U;
    size_t off_commit_gs = 0U;

    const size_t packed_bytes =
        m_sz * static_cast<size_t>(cfg.taps.num_target_layers) * h * sizeof(__nv_bfloat16);
    const size_t hidden_bf16_bytes = m_sz * h * sizeof(__nv_bfloat16);
    const size_t kv_bf16_bytes = m_sz * kv_dim * sizeof(__nv_bfloat16);
    const size_t qkv_bf16_bytes = m_sz * (q_dim + (2U * kv_dim)) * sizeof(__nv_bfloat16);

    size_t commit_gs = body_linear_scratch_bytes(weights_->fc(), m, sm_i);
    if (cfg.fused_qkv) {
        commit_gs = std::max(commit_gs,
                             body_linear_scratch_bytes(
                                 l0.has_sliced_kv_proj ? l0.kv_proj_slice : l0.qkv_proj, m, sm_i));
    } else {
        commit_gs = std::max(commit_gs, body_linear_scratch_bytes(l0.k_proj, m, sm_i));
        commit_gs = std::max(commit_gs, body_linear_scratch_bytes(l0.v_proj, m, sm_i));
    }

    bool ok1 = push_aligned(c_cur, packed_bytes, off_packed) &&
               push_aligned(c_cur, hidden_bf16_bytes, off_fc_out) &&
               push_aligned(c_cur, hidden_bf16_bytes, off_fc_norm);
    if (ok1) {
        if (cfg.fused_qkv) {
            const size_t ctx_bytes = l0.has_sliced_kv_proj ? (2U * kv_bf16_bytes) : qkv_bf16_bytes;
            ok1 = push_aligned(c_cur, ctx_bytes, off_ctx_qkv);
        } else {
            ok1 = push_aligned(c_cur, kv_bf16_bytes, off_ctx_k) &&
                  push_aligned(c_cur, kv_bf16_bytes, off_ctx_v);
        }
    }
    if (ok1 && commit_gs > 0U) {
        ok1 = push_aligned(c_cur, commit_gs, off_commit_gs);
    }
    if (!ok1 || c_cur > overlay_bytes_) {
        return false;
    }

    // ---- Overlay 2: Draft Transformer Layers ----------------------------------------------------
    size_t d_cur = 0U;
    size_t off_xn = 0U;
    size_t off_x_res = 0U;
    size_t off_dyn = 0U;
    size_t off_conv_in = 0U;
    size_t off_sub_out = 0U;
    size_t off_body_gs = 0U;

    size_t body_gs = body_linear_scratch_bytes(l0.o_proj, m, sm_i);
    if (cfg.fused_qkv) {
        body_gs = std::max(body_gs, body_linear_scratch_bytes(l0.qkv_proj, m, sm_i));
    } else {
        body_gs = std::max(body_gs, body_linear_scratch_bytes(l0.q_proj, m, sm_i));
        body_gs = std::max(body_gs, body_linear_scratch_bytes(l0.k_proj, m, sm_i));
        body_gs = std::max(body_gs, body_linear_scratch_bytes(l0.v_proj, m, sm_i));
    }
    if (cfg.fused_gate_up) {
        body_gs = std::max(body_gs, body_linear_scratch_bytes(l0.gate_up_proj, m, sm_i));
    } else {
        body_gs = std::max(body_gs, body_linear_scratch_bytes(l0.gate_proj, m, sm_i));
        body_gs = std::max(body_gs, body_linear_scratch_bytes(l0.up_proj, m, sm_i));
    }
    body_gs = std::max(body_gs, body_linear_scratch_bytes(l0.down_proj, m, sm_i));

    bool ok2 = push_aligned(d_cur, hidden_bf16_bytes, off_xn) &&
               push_aligned(d_cur, m_sz * h * sizeof(float), off_x_res) &&
               push_aligned(d_cur, m_sz * dyn_cols * sizeof(float), off_dyn) &&
               push_aligned(d_cur, hidden_bf16_bytes, off_conv_in) &&
               push_aligned(d_cur, hidden_bf16_bytes, off_sub_out);
    if (ok2 && body_gs > 0U) {
        ok2 = push_aligned(d_cur, body_gs, off_body_gs);
    }
    if (!ok2 || d_cur > overlay_bytes_) {
        return false;
    }

    // Sub-Overlay 2A: Attention
    size_t a_cur = d_cur;
    size_t off_q = 0U;
    size_t off_k = 0U;
    size_t off_v = 0U;
    size_t off_qkv = 0U;
    size_t off_q_rot = 0U;
    size_t off_attn_out = 0U;
    size_t off_attn_scratch = 0U;
    const size_t q_bf16_bytes = m_sz * q_dim * sizeof(__nv_bfloat16);

    bool ok2a = true;
    if (cfg.fused_qkv) {
        ok2a = push_aligned(a_cur, qkv_bf16_bytes, off_qkv);
    } else {
        ok2a = push_aligned(a_cur, q_bf16_bytes, off_q) &&
               push_aligned(a_cur, kv_bf16_bytes, off_k) &&
               push_aligned(a_cur, kv_bf16_bytes, off_v);
    }
    ok2a = ok2a && push_aligned(a_cur, q_bf16_bytes, off_q_rot) &&
           push_aligned(a_cur, q_bf16_bytes, off_attn_out) &&
           checked_align_up_pow2(a_cur, kScratchAlign, off_attn_scratch) &&
           off_attn_scratch < overlay_bytes_;
    if (!ok2a) {
        return false;
    }

    const uint32_t rec_splits = dflash2_ring_attn_num_splits(cfg.sliding_window, cfg.block_size,
                                                             static_cast<uint32_t>(batch_size),
                                                             cfg.num_kv_heads, sm_count_);
    const size_t per_split_bytes = dflash2_ring_attn_scratch_bytes(
        static_cast<uint32_t>(batch_size), cfg.block_size, cfg.num_heads, cfg.head_dim, 1U);
    if (rec_splits == 0U || per_split_bytes == 0U) {
        return false;
    }
    const size_t avail_attn = overlay_bytes_ - off_attn_scratch;
    const size_t max_splits = avail_attn / per_split_bytes;
    if (max_splits == 0U) {
        return false;
    }
    const uint32_t num_splits = std::min(rec_splits, static_cast<uint32_t>(max_splits));

    // Sub-Overlay 2B: MLP
    size_t m_cur = d_cur;
    size_t off_gate_up = 0U;
    size_t off_gate = 0U;
    size_t off_up = 0U;
    size_t off_swiglu = 0U;
    const size_t inter_bf16_bytes = m_sz * inter * sizeof(__nv_bfloat16);
    bool ok2b = true;
    if (cfg.fused_gate_up) {
        ok2b = push_aligned(m_cur, 2U * inter_bf16_bytes, off_gate_up);
    } else {
        ok2b = push_aligned(m_cur, inter_bf16_bytes, off_gate) &&
               push_aligned(m_cur, inter_bf16_bytes, off_up);
    }
    ok2b = ok2b && push_aligned(m_cur, inter_bf16_bytes, off_swiglu);
    if (!ok2b || m_cur > overlay_bytes_) {
        return false;
    }

    // ---- Overlay 3: Final Head + Candidate Selector (starts strictly after d_xn) ----------------
    size_t h_cur = 0U;
    if (!checked_align_up_pow2(off_xn + hidden_bf16_bytes, kScratchAlign, h_cur)) {
        return false;
    }
    size_t off_topk_logits = 0U;
    size_t off_h_proj = 0U;
    size_t off_head_scratch = 0U;
    size_t off_pairs_scratch = 0U;
    const size_t topk_logits_bytes = static_cast<size_t>(draft_cols) *
                                     static_cast<size_t>(cfg.selector.selector_top_k) *
                                     sizeof(float);
    const size_t h_proj_bytes = static_cast<size_t>(draft_cols) *
                                static_cast<size_t>(cfg.selector.selector_rank) * sizeof(float);
    const size_t head_scratch_bytes = dflash2_head_topk_scratch_bytes(
        static_cast<int32_t>(cfg.shortlist.padded_head_rows), draft_cols,
        static_cast<int32_t>(cfg.selector.selector_top_k));
    const size_t pairs_scratch_bytes =
        (batch_size == 1U) ? dflash2_selector_pairs_scratch_bytes(1U, kDflash2DraftTokens,
                                                                  cfg.selector.selector_top_k)
                           : 0U;

    if (head_scratch_bytes == 0U) {
        return false;
    }
    bool ok3 = push_aligned(h_cur, topk_logits_bytes, off_topk_logits) &&
               push_aligned(h_cur, h_proj_bytes, off_h_proj) &&
               push_aligned(h_cur, head_scratch_bytes, off_head_scratch);
    if (ok3 && pairs_scratch_bytes > 0U) {
        ok3 = push_aligned(h_cur, pairs_scratch_bytes, off_pairs_scratch);
    }
    if (!ok3 || h_cur > overlay_bytes_) {
        return false;
    }

    out.d_packed_tap = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_packed);
    out.d_fc_out = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_fc_out);
    out.d_fc_norm = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_fc_norm);
    if (cfg.fused_qkv) {
        out.d_ctx_qkv = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_ctx_qkv);
    } else {
        out.d_ctx_k = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_ctx_k);
        out.d_ctx_v = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_ctx_v);
    }
    out.d_commit_gemm_scratch = (commit_gs > 0U) ? (d_overlay_base_ + off_commit_gs) : nullptr;
    out.commit_gemm_scratch_bytes = commit_gs;

    out.d_xn = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_xn);
    out.d_x_res = reinterpret_cast<float*>(d_overlay_base_ + off_x_res);
    out.d_dyn = reinterpret_cast<float*>(d_overlay_base_ + off_dyn);
    out.d_conv_in = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_conv_in);
    out.d_sub_out = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_sub_out);
    out.d_body_gemm_scratch = (body_gs > 0U) ? (d_overlay_base_ + off_body_gs) : nullptr;
    out.body_gemm_scratch_bytes = body_gs;

    if (cfg.fused_qkv) {
        out.d_qkv = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_qkv);
    } else {
        out.d_q = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_q);
        out.d_k = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_k);
        out.d_v = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_v);
    }
    out.d_q_rot = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_q_rot);
    out.d_attn_out = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_attn_out);
    out.d_attn_partial_scratch = reinterpret_cast<float*>(d_overlay_base_ + off_attn_scratch);
    out.attn_num_splits = num_splits;

    if (cfg.fused_gate_up) {
        out.d_gate_up = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_gate_up);
    } else {
        out.d_gate = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_gate);
        out.d_up = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_up);
    }
    out.d_swiglu = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_swiglu);

    out.d_topk_logits = reinterpret_cast<float*>(d_overlay_base_ + off_topk_logits);
    out.d_h_proj = reinterpret_cast<float*>(d_overlay_base_ + off_h_proj);
    out.d_head_topk_scratch = static_cast<void*>(d_overlay_base_ + off_head_scratch);
    out.head_topk_scratch_bytes = head_scratch_bytes;
    out.d_pairs_scratch = (pairs_scratch_bytes > 0U)
                              ? reinterpret_cast<float*>(d_overlay_base_ + off_pairs_scratch)
                              : nullptr;

    return true;
}

size_t DFlash2Drafter::max_prefill_sub_rows(size_t cap_rows) const noexcept {
    const Dflash2Config& cfg = weights_->config();
    const Dflash2LayerWeights& l0 = weights_->layers()[0];
    const auto h = static_cast<size_t>(cfg.hidden_size);
    const auto q_dim = static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(cfg.head_dim);
    const auto kv_dim = static_cast<size_t>(cfg.num_kv_heads) * static_cast<size_t>(cfg.head_dim);
    const int sm_i = static_cast<int>(sm_count_);

    size_t sub = std::min(cap_rows, kDefaultMaxPrefillSubRows);
    while (sub >= 1U) {
        const auto m = static_cast<int64_t>(sub);
        const size_t packed_bytes =
            sub * static_cast<size_t>(cfg.taps.num_target_layers) * h * sizeof(__nv_bfloat16);
        const size_t hidden_bytes = sub * h * sizeof(__nv_bfloat16);
        const size_t kv_bytes = sub * kv_dim * sizeof(__nv_bfloat16);
        const size_t qkv_bytes = sub * (q_dim + (2U * kv_dim)) * sizeof(__nv_bfloat16);

        size_t gs = body_linear_scratch_bytes(weights_->fc(), m, sm_i);
        if (cfg.fused_qkv) {
            const Dflash2LinearWeight& kv_w =
                l0.has_sliced_kv_proj ? l0.kv_proj_slice : l0.qkv_proj;
            gs = std::max(gs, body_linear_scratch_bytes(kv_w, m, sm_i));
        } else {
            gs = std::max(gs, body_linear_scratch_bytes(l0.k_proj, m, sm_i));
            gs = std::max(gs, body_linear_scratch_bytes(l0.v_proj, m, sm_i));
        }

        size_t cur = 0U;
        size_t unused = 0U;
        bool fits = push_aligned(cur, packed_bytes, unused) &&
                    push_aligned(cur, hidden_bytes, unused) &&
                    push_aligned(cur, hidden_bytes, unused);
        if (fits) {
            if (cfg.fused_qkv) {
                fits =
                    push_aligned(cur, l0.has_sliced_kv_proj ? (2U * kv_bytes) : qkv_bytes, unused);
            } else {
                fits = push_aligned(cur, kv_bytes, unused) && push_aligned(cur, kv_bytes, unused);
            }
        }
        if (fits && gs > 0U) {
            fits = push_aligned(cur, gs, unused);
        }
        if (fits && cur <= overlay_bytes_) {
            return sub;
        }
        if (sub == 1U) {
            break;
        }
        sub /= 2U;
    }
    return 0U;
}

warp_status_t DFlash2Drafter::run_body_linear_bf16(const __nv_bfloat16* x,
                                                   const Dflash2LinearWeight& w, __nv_bfloat16* out,
                                                   int64_t m, bool allow_window_gemm,
                                                   std::byte* gemm_scratch,
                                                   size_t gemm_scratch_bytes,
                                                   cudaStream_t stream) const noexcept {
    const int sm_i = static_cast<int>(sm_count_);

    if (w.codec == Dflash2BodyCodec::Nvfp4Planes) {
        const bool can_window = allow_window_gemm && ((w.n % kernels::kNvfp4GemmRowAlign) == 0LL) &&
                                ((w.k % kernels::kNvfp4GemmKAlign) == 0LL);
        if (can_window) {
            const size_t sk_bytes = kernels::nvfp4_w4a16_scratch_bytes(m, w.n, w.k, sm_i);
            if (sk_bytes > gemm_scratch_bytes) {
                return WARP_ERR_INVALID_ARG;
            }
            return kernels::nvfp4_w4a16_window_gemm_bf16(
                x, reinterpret_cast<const uint8_t*>(w.codes),
                reinterpret_cast<const uint8_t*>(w.scales), w.global_scale, out, m, w.n, w.k, sm_i,
                (sk_bytes > 0U) ? static_cast<void*>(gemm_scratch) : nullptr, sk_bytes, stream);
        }

        const kernels::Nvfp4ActScratchLayout act = kernels::nvfp4_act_scratch_layout(m, w.k);
        if (act.total_bytes == 0U || act.total_bytes > gemm_scratch_bytes ||
            gemm_scratch == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        auto* const a_codes = reinterpret_cast<uint8_t*>(gemm_scratch + act.codes_offset);
        auto* const a_scales = reinterpret_cast<uint8_t*>(gemm_scratch + act.scales_offset);
        auto* const a_amax = static_cast<void*>(gemm_scratch + act.amax_scratch_offset);
        auto* const a_alpha = reinterpret_cast<float*>(gemm_scratch + act.alpha_offset);

        if (const warp_status_t q_st = kernels::act_nvfp4_g16_bf16(
                x, a_codes, a_scales, nullptr, a_alpha, w.global_scale, m, w.k, a_amax,
                kernels::kActAmaxScratchBytes, stream, 0.0F);
            q_st != WARP_OK) {
            return q_st;
        }

        const CublasLtAlgoKey key{
            .precision = CublasLtPrecision::NVFP4,
            .n = static_cast<uint64_t>(w.n),
            .k = static_cast<uint64_t>(w.k),
            .regime = CublasLtRegime::Prefill,
            .output_dtype = CublasLtOutputDtype::BF16,
            .output_layout = CublasLtOutputLayout::RowMajor,
            .pointer_mode = CublasLtPointerMode::Device,
            .sm_count_target = active_cublaslt_pipeline_->sm_count_target(),
        };
        const CublasLtOperands ops{
            .m = static_cast<uint64_t>(m),
            .weight = w.codes,
            .activation = reinterpret_cast<const std::byte*>(a_codes),
            .output = reinterpret_cast<std::byte*>(out),
            .residual = nullptr,
            .weight_scales = w.scales,
            .activation_scales = reinterpret_cast<const std::byte*>(a_scales),
            .alpha = 1.0F,
            .beta = 0.0F,
            .alpha_dev = a_alpha,
            .beta_dev = weights_->d_beta_zero(),
        };
        return cublaslt_->execute(*active_cublaslt_pipeline_, key, ops, stream);
    }

    // FP8 body codec path.
    const bool can_window = allow_window_gemm && ((w.n % kernels::kFp8GemmRowAlign) == 0LL) &&
                            ((w.k % kernels::kFp8GemmKAlign) == 0LL);
    if (can_window) {
        const size_t sk_bytes = kernels::fp8_w8a16_scratch_bytes(m, w.n, w.k, sm_i);
        if (sk_bytes > gemm_scratch_bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        return kernels::fp8_w8a16_window_gemm_bf16(
            x, reinterpret_cast<const uint8_t*>(w.codes), w.global_scale, out, m, w.n, w.k, sm_i,
            (sk_bytes > 0U) ? static_cast<void*>(gemm_scratch) : nullptr, sk_bytes, stream);
    }

    const size_t req_fp8 = fp8_act_scratch_bytes(m, w.k);
    if (req_fp8 == 0U || req_fp8 > gemm_scratch_bytes || gemm_scratch == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    size_t scale_off = 0U;
    (void)checked_align_up_pow2(static_cast<size_t>(m) * static_cast<size_t>(w.k), kScratchAlign,
                                scale_off);
    auto* const a_codes = reinterpret_cast<uint8_t*>(gemm_scratch);
    auto* const a_scale = reinterpret_cast<float*>(gemm_scratch + scale_off);
    auto* const a_amax = static_cast<void*>(gemm_scratch + scale_off + kScratchAlign);

    if (const warp_status_t q_st = kernels::act_fp8_bf16(
            x, a_codes, a_scale, m, w.k, a_amax, kernels::kActAmaxScratchBytes, stream, 0.0F);
        q_st != WARP_OK) {
        return q_st;
    }

    const CublasLtAlgoKey key{
        .precision = CublasLtPrecision::FP8,
        .n = static_cast<uint64_t>(w.n),
        .k = static_cast<uint64_t>(w.k),
        .regime = CublasLtRegime::Prefill,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
        .sm_count_target = active_cublaslt_pipeline_->sm_count_target(),
    };
    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(m),
        .weight = w.codes,
        .activation = reinterpret_cast<const std::byte*>(a_codes),
        .output = reinterpret_cast<std::byte*>(out),
        .residual = nullptr,
        .weight_scales = w.scales,
        .activation_scales = reinterpret_cast<const std::byte*>(a_scale),
        .alpha = 1.0F,
        .beta = 0.0F,
    };
    return cublaslt_->execute(*active_cublaslt_pipeline_, key, ops, stream);
}

warp_status_t DFlash2Drafter::run_bf16_to_f32_proj(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                                   float* out, int64_t m, int64_t n, int64_t k,
                                                   cudaStream_t stream) const noexcept {
    const CublasLtAlgoKey key{
        .precision = CublasLtPrecision::BF16,
        .n = static_cast<uint64_t>(n),
        .k = static_cast<uint64_t>(k),
        .regime = CublasLtRegime::Decode,
        .output_dtype = CublasLtOutputDtype::FP32,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
        .sm_count_target = active_cublaslt_pipeline_->sm_count_target(),
    };
    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(m),
        .weight = reinterpret_cast<const std::byte*>(w),
        .activation = reinterpret_cast<const std::byte*>(x),
        .output = reinterpret_cast<std::byte*>(out),
        .residual = nullptr,
        .weight_scales = nullptr,
        .activation_scales = nullptr,
        .alpha = 1.0F,
        .beta = 0.0F,
    };
    return cublaslt_->execute(*active_cublaslt_pipeline_, key, ops, stream);
}

warp_status_t DFlash2Drafter::run_commit_slots_body(size_t batch_size,
                                                    const Dflash2GpuSlotMeta* d_meta,
                                                    size_t ring_slot_offset,
                                                    const TransientPlan& plan,
                                                    cudaStream_t stream) const noexcept {
    const Dflash2Config& cfg = weights_->config();
    const hc::LayerTapConfig& tap_cfg = weights_->layer_tap_config();
    const auto m = static_cast<int64_t>(batch_size * static_cast<size_t>(cfg.block_size));
    const auto q_dim = static_cast<int64_t>(cfg.num_heads) * static_cast<int64_t>(cfg.head_dim);
    const auto kv_dim = static_cast<int64_t>(cfg.num_kv_heads) * static_cast<int64_t>(cfg.head_dim);

    if (const warp_status_t st = dflash2_pack_tap_slots_bf16(
            weights_->d_decode_tap_lane(), d_meta, plan.d_packed_tap, cfg.taps.num_target_layers,
            tap_cfg.decode_lane_capacity, cfg.hidden_size, static_cast<uint32_t>(batch_size),
            cfg.block_size, stream);
        st != WARP_OK) {
        return st;
    }

    if (const warp_status_t st = run_body_linear_bf16(
            plan.d_packed_tap, weights_->fc(), plan.d_fc_out, m, /*allow_window_gemm=*/true,
            plan.d_commit_gemm_scratch, plan.commit_gemm_scratch_bytes, stream);
        st != WARP_OK) {
        return st;
    }

    if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
            plan.d_fc_out, weights_->hidden_norm_w(), kernels::WarpElemDType::BF16, true,
            plan.d_fc_norm, m, static_cast<int>(cfg.hidden_size), cfg.norm_rope.rms_norm_eps,
            stream, 0.0F);
        st != WARP_OK) {
        return st;
    }

    const auto& layers = weights_->layers();
    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        const Dflash2LayerWeights& lw = layers[l];
        const __nv_bfloat16* k_in = nullptr;
        const __nv_bfloat16* v_in = nullptr;
        int64_t kv_stride = kv_dim;

        if (cfg.fused_qkv) {
            if (lw.has_sliced_kv_proj) {
                if (const warp_status_t st =
                        run_body_linear_bf16(plan.d_fc_norm, lw.kv_proj_slice, plan.d_ctx_qkv, m,
                                             /*allow_window_gemm=*/true, plan.d_commit_gemm_scratch,
                                             plan.commit_gemm_scratch_bytes, stream);
                    st != WARP_OK) {
                    return st;
                }
                k_in = plan.d_ctx_qkv;
                v_in = plan.d_ctx_qkv + kv_dim;
                kv_stride = 2LL * kv_dim;
            } else {
                if (const warp_status_t st = run_body_linear_bf16(
                        plan.d_fc_norm, lw.qkv_proj, plan.d_ctx_qkv, m, /*allow_window_gemm=*/true,
                        plan.d_commit_gemm_scratch, plan.commit_gemm_scratch_bytes, stream);
                    st != WARP_OK) {
                    return st;
                }
                k_in = plan.d_ctx_qkv + q_dim;
                v_in = plan.d_ctx_qkv + q_dim + kv_dim;
                kv_stride = q_dim + (2LL * kv_dim);
            }
        } else {
            if (const warp_status_t st = run_body_linear_bf16(
                    plan.d_fc_norm, lw.k_proj, plan.d_ctx_k, m, /*allow_window_gemm=*/true,
                    plan.d_commit_gemm_scratch, plan.commit_gemm_scratch_bytes, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = run_body_linear_bf16(
                    plan.d_fc_norm, lw.v_proj, plan.d_ctx_v, m, /*allow_window_gemm=*/true,
                    plan.d_commit_gemm_scratch, plan.commit_gemm_scratch_bytes, stream);
                st != WARP_OK) {
                return st;
            }
            k_in = plan.d_ctx_k;
            v_in = plan.d_ctx_v;
            kv_stride = kv_dim;
        }

        const Dflash2CtxKvWriteParams kv_params{
            .k_in = k_in,
            .v_in = v_in,
            .k_norm_w = lw.k_norm_w,
            .d_meta = d_meta,
            .ring_k = weights_->layer_ring_k(l, ring_slot_offset),
            .ring_v = weights_->layer_ring_v(l, ring_slot_offset),
            .kv_row_stride = kv_stride,
            .ring_slot_stride_elems = weights_->ring_slot_stride_elems(),
            .num_slots = static_cast<uint32_t>(batch_size),
            .rows_per_slot = cfg.block_size,
            .prefill_slot_idx = 0U,
            .prefill_pos0 = 0,
            .guard_by_keep = true,
            .num_kv_heads = cfg.num_kv_heads,
            .head_dim = cfg.head_dim,
            .ring_cap = weights_->ring_capacity_cells(),
            .rms_norm_eps = cfg.norm_rope.rms_norm_eps,
            .rope_theta = cfg.norm_rope.rope_theta,
        };
        if (const warp_status_t st = dflash2_ctx_kv_norm_rope_ring_write_bf16(kv_params, stream);
            st != WARP_OK) {
            return st;
        }
    }

    return WARP_OK;
}

warp_status_t DFlash2Drafter::run_draft_body(size_t batch_size, const Dflash2GpuSlotMeta* d_meta,
                                             const uint64_t* d_seeds, const float* d_temps,
                                             size_t ring_slot_offset, size_t out_lane_offset,
                                             const TransientPlan& plan,
                                             cudaStream_t stream) const noexcept {
    const Dflash2Config& cfg = weights_->config();
    const auto& layers = weights_->layers();
    const auto num_slots = static_cast<uint32_t>(batch_size);
    const auto m = static_cast<int64_t>(batch_size * static_cast<size_t>(cfg.block_size));
    const auto draft_cols =
        static_cast<int64_t>(batch_size * static_cast<size_t>(kDflash2DraftTokens));
    const auto h_i64 = static_cast<int64_t>(cfg.hidden_size);
    const auto q_dim = static_cast<int64_t>(cfg.num_heads) * static_cast<int64_t>(cfg.head_dim);
    const auto kv_dim = static_cast<int64_t>(cfg.num_kv_heads) * static_cast<int64_t>(cfg.head_dim);
    const auto dyn_n = static_cast<int64_t>(4U * (cfg.hidden_size / cfg.selector.conv_group_size));
    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(cfg.head_dim));

    // 1. Build [B * 8, H] FP32 residual [anchor, mask x 7] + fused Layer 0 input_layernorm -> d_xn.
    if (const warp_status_t st = dflash2_build_draft_inputs_f32(
            target_views_.d_embed_tokens_bf16, weights_->d_mask_embed(), d_meta, plan.d_x_res,
            layers[0].input_layernorm_w, plan.d_xn, num_slots, cfg.block_size, cfg.hidden_size,
            cfg.vocab_size, cfg.norm_rope.rms_norm_eps, stream);
        st != WARP_OK) {
        return st;
    }

    // 2. 5 causal sliding-window layers with dyn_conv2 + Gate B1 fused post_add_rmsnorm.
    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        const Dflash2LayerWeights& lw = layers[l];

        // 2a. Attention dynamic conv kernel projection (BF16 -> FP32 cuBLASLt, Gate A3 winner).
        if (const warp_status_t st = run_bf16_to_f32_proj(plan.d_xn, lw.attn_conv_proj_w,
                                                          plan.d_dyn, m, dyn_n, h_i64, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = dflash2_dyn_conv2_pre_bf16(
                plan.d_xn, lw.attn_conv_base_w, plan.d_dyn, plan.d_conv_in, num_slots,
                cfg.block_size, cfg.hidden_size, cfg.selector.conv_group_size, stream);
            st != WARP_OK) {
            return st;
        }

        // 2b. Q/K/V projections (fused or split).
        const __nv_bfloat16* q_in = nullptr;
        const __nv_bfloat16* k_in = nullptr;
        const __nv_bfloat16* v_in = nullptr;
        int64_t q_stride = q_dim;
        int64_t kv_stride = kv_dim;
        if (cfg.fused_qkv) {
            if (const warp_status_t st = run_body_linear_bf16(
                    plan.d_conv_in, lw.qkv_proj, plan.d_qkv, m, /*allow_window_gemm=*/true,
                    plan.d_body_gemm_scratch, plan.body_gemm_scratch_bytes, stream);
                st != WARP_OK) {
                return st;
            }
            q_in = plan.d_qkv;
            k_in = plan.d_qkv + q_dim;
            v_in = plan.d_qkv + q_dim + kv_dim;
            q_stride = q_dim + (2LL * kv_dim);
            kv_stride = q_stride;
        } else {
            if (const warp_status_t st = run_body_linear_bf16(
                    plan.d_conv_in, lw.q_proj, plan.d_q, m, /*allow_window_gemm=*/true,
                    plan.d_body_gemm_scratch, plan.body_gemm_scratch_bytes, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = run_body_linear_bf16(
                    plan.d_conv_in, lw.k_proj, plan.d_k, m, /*allow_window_gemm=*/true,
                    plan.d_body_gemm_scratch, plan.body_gemm_scratch_bytes, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = run_body_linear_bf16(
                    plan.d_conv_in, lw.v_proj, plan.d_v, m, /*allow_window_gemm=*/true,
                    plan.d_body_gemm_scratch, plan.body_gemm_scratch_bytes, stream);
                st != WARP_OK) {
                return st;
            }
            q_in = plan.d_q;
            k_in = plan.d_k;
            v_in = plan.d_v;
        }

        __nv_bfloat16* const ring_k = weights_->layer_ring_k(l, ring_slot_offset);
        __nv_bfloat16* const ring_v = weights_->layer_ring_v(l, ring_slot_offset);

        // 2c. Q/K RMSNorm + 1D NeoX RoPE + circular ring write.
        const Dflash2QkvPrepParams qkv_prep{
            .q_in = q_in,
            .k_in = k_in,
            .v_in = v_in,
            .q_norm_w = lw.q_norm_w,
            .k_norm_w = lw.k_norm_w,
            .d_meta = d_meta,
            .q_out = plan.d_q_rot,
            .ring_k = ring_k,
            .ring_v = ring_v,
            .q_row_stride = q_stride,
            .kv_row_stride = kv_stride,
            .ring_slot_stride_elems = weights_->ring_slot_stride_elems(),
            .num_slots = num_slots,
            .block_size = cfg.block_size,
            .num_heads = cfg.num_heads,
            .num_kv_heads = cfg.num_kv_heads,
            .head_dim = cfg.head_dim,
            .ring_cap = weights_->ring_capacity_cells(),
            .rms_norm_eps = cfg.norm_rope.rms_norm_eps,
            .rope_theta = cfg.norm_rope.rope_theta,
        };
        if (const warp_status_t st = dflash2_qkv_norm_rope_ring_write_bf16(qkv_prep, stream);
            st != WARP_OK) {
            return st;
        }

        // 2d. Circular-ring sliding-window GQA attention (HD = 128).
        const Dflash2RingAttnParams attn_params{
            .q = plan.d_q_rot,
            .ring_k = ring_k,
            .ring_v = ring_v,
            .d_meta = d_meta,
            .partial_scratch = plan.d_attn_partial_scratch,
            .out = plan.d_attn_out,
            .ring_slot_stride_elems = weights_->ring_slot_stride_elems(),
            .num_slots = num_slots,
            .block_size = cfg.block_size,
            .num_heads = cfg.num_heads,
            .num_kv_heads = cfg.num_kv_heads,
            .head_dim = cfg.head_dim,
            .sliding_window = cfg.sliding_window,
            .ring_cap = weights_->ring_capacity_cells(),
            .num_splits = plan.attn_num_splits,
            .is_causal = cfg.is_causal,
            .attn_scale = attn_scale,
        };
        if (const warp_status_t st = dflash2_ring_window_attn_bf16(attn_params, stream);
            st != WARP_OK) {
            return st;
        }

        // 2e. Output projection + Gate B1 fused post-attn dyn_conv2 residual add + post_attn norm.
        if (const warp_status_t st = run_body_linear_bf16(
                plan.d_attn_out, lw.o_proj, plan.d_sub_out, m, /*allow_window_gemm=*/true,
                plan.d_body_gemm_scratch, plan.body_gemm_scratch_bytes, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = dflash2_dyn_conv2_post_add_rmsnorm_f32_bf16(
                plan.d_x_res, plan.d_sub_out, lw.attn_conv_base_w, plan.d_dyn,
                lw.post_attention_layernorm_w, plan.d_xn, num_slots, cfg.block_size,
                cfg.hidden_size, cfg.selector.conv_group_size, cfg.norm_rope.rms_norm_eps, false,
                stream);
            st != WARP_OK) {
            return st;
        }

        // 2f. MLP dynamic conv kernel projection (BF16 -> FP32 cuBLASLt, Gate A3 winner).
        if (const warp_status_t st = run_bf16_to_f32_proj(plan.d_xn, lw.mlp_conv_proj_w, plan.d_dyn,
                                                          m, dyn_n, h_i64, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = dflash2_dyn_conv2_pre_bf16(
                plan.d_xn, lw.mlp_conv_base_w, plan.d_dyn, plan.d_conv_in, num_slots,
                cfg.block_size, cfg.hidden_size, cfg.selector.conv_group_size, stream);
            st != WARP_OK) {
            return st;
        }

        // 2g. MLP gate/up + SwiGLU + down_proj.
        if (cfg.fused_gate_up) {
            if (const warp_status_t st = run_body_linear_bf16(
                    plan.d_conv_in, lw.gate_up_proj, plan.d_gate_up, m, /*allow_window_gemm=*/true,
                    plan.d_body_gemm_scratch, plan.body_gemm_scratch_bytes, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st =
                    kernels::swiglu_bf16(plan.d_gate_up, plan.d_swiglu, m,
                                         static_cast<int>(cfg.intermediate_size), stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const warp_status_t st = run_body_linear_bf16(
                    plan.d_conv_in, lw.gate_proj, plan.d_gate, m, /*allow_window_gemm=*/true,
                    plan.d_body_gemm_scratch, plan.body_gemm_scratch_bytes, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = run_body_linear_bf16(
                    plan.d_conv_in, lw.up_proj, plan.d_up, m, /*allow_window_gemm=*/true,
                    plan.d_body_gemm_scratch, plan.body_gemm_scratch_bytes, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st =
                    kernels::swiglu_bf16(plan.d_gate, plan.d_up, plan.d_swiglu, m,
                                         static_cast<int>(cfg.intermediate_size), stream);
                st != WARP_OK) {
                return st;
            }
        }

        if (const warp_status_t st = run_body_linear_bf16(
                plan.d_swiglu, lw.down_proj, plan.d_sub_out, m, /*allow_window_gemm=*/true,
                plan.d_body_gemm_scratch, plan.body_gemm_scratch_bytes, stream);
            st != WARP_OK) {
            return st;
        }

        // 2h. Gate B1 fused post-MLP dyn_conv2 residual add + next norm.
        // On the final layer, skips anchor row 0 and writes [B * 7, H] contiguously into plan.d_xn.
        const bool is_last_layer = (l + 1U) == cfg.num_layers;
        const __nv_bfloat16* const next_norm_w =
            is_last_layer ? weights_->final_norm_w() : layers[l + 1U].input_layernorm_w;
        if (const warp_status_t st = dflash2_dyn_conv2_post_add_rmsnorm_f32_bf16(
                plan.d_x_res, plan.d_sub_out, lw.mlp_conv_base_w, plan.d_dyn, next_norm_w,
                plan.d_xn, num_slots, cfg.block_size, cfg.hidden_size, cfg.selector.conv_group_size,
                cfg.norm_rope.rms_norm_eps, is_last_layer, stream);
            st != WARP_OK) {
            return st;
        }
    }

    // 3. Gate B2 baseline sm_120 FP8 shortlist head_topk over target lm_head (25,088 rows).
    const size_t tok_off = out_lane_offset * static_cast<size_t>(kDflash2DraftTokens);
    const size_t topk_off = tok_off * static_cast<size_t>(cfg.selector.selector_top_k);
    int32_t* const draft_tok_dst = d_draft_tokens_out_ + tok_off;
    int32_t* const topk_ids_dst = d_draft_topk_ids_out_ + topk_off;
    float* const topk_probs_dst = d_draft_topk_probs_out_ + topk_off;
    float* const conf_dst = d_draft_conf_out_ + tok_off;

    const Dflash2HeadTopKParams head_params{
        .d_x_bf16 = plan.d_xn, // [B * 7, H] final_norm
        .d_lm_head_fp8 = target_views_.d_lm_head_fp8,
        .d_lm_head_scale_inv = target_views_.d_lm_head_scale_inv,
        .d_row_ids = weights_->d_row_ids(),
        .padded_rows = static_cast<int32_t>(cfg.shortlist.padded_head_rows),
        .cols = static_cast<int32_t>(draft_cols),
        .hidden_size = static_cast<int32_t>(cfg.hidden_size),
        .vocab_size = static_cast<int32_t>(cfg.vocab_size),
        .top_k = static_cast<int32_t>(cfg.selector.selector_top_k),
        .d_topk_ids_out = topk_ids_dst,
        .d_topk_logits_out = plan.d_topk_logits,
        .d_scratch = plan.d_head_topk_scratch,
        .scratch_bytes = plan.head_topk_scratch_bytes,
        .use_pdl = true,
    };
    if (const warp_status_t st = dflash2_head_topk_fp8_sm120(head_params, stream); st != WARP_OK) {
        return st;
    }

    // 4. candidate_selector.hidden_projection (BF16 -> FP32 cuBLASLt, Gate A3 winner).
    if (const warp_status_t st = run_bf16_to_f32_proj(
            plan.d_xn, weights_->selector_hidden_proj_w(), plan.d_h_proj, draft_cols,
            static_cast<int64_t>(cfg.selector.selector_rank), h_i64, stream);
        st != WARP_OK) {
        return st;
    }

    // 5. Gate C1 bilinear candidate_path + Philox selector.
    const Dflash2SelectorParams sel_params{
        .topk_ids = topk_ids_dst,
        .topk_logits = plan.d_topk_logits,
        .h_proj = plan.d_h_proj,
        .pred_base_cb = weights_->d_base_pred_cb(),
        .succ_base_cb = weights_->d_base_succ_cb(),
        .pred_full_cb = weights_->d_full_pred_cb(),
        .succ_full_cb = weights_->d_full_succ_cb(),
        .col_of = weights_->d_col_of(),
        .d_meta = d_meta,
        .pairs_scratch = plan.d_pairs_scratch,
        .draft_tokens_out = draft_tok_dst,
        .draft_topk_ids_out = topk_ids_dst,
        .draft_topk_probs_out = topk_probs_dst,
        .draft_conf_out = conf_dst,
        .d_seeds = d_seeds,
        .d_temperatures = d_temps,
        .seed = 0ULL,
        .temperature = 0.0F,
        .num_slots = num_slots,
        .num_drafts = kDflash2DraftTokens,
        .top_k = cfg.selector.selector_top_k,
        .selector_rank = cfg.selector.selector_rank,
        .vocab_size = cfg.vocab_size,
    };
    if (batch_size == 1U) {
        return dflash2_candidate_path_parallel(sel_params, stream);
    }
    return dflash2_candidate_path_slots(sel_params, stream);
}

warp_status_t DFlash2Drafter::stage_control_block(const StepControlBlock& host_blk,
                                                  cudaStream_t stream) noexcept {
    const size_t idx = ctrl_ring_cursor_;
    ctrl_ring_cursor_ = (ctrl_ring_cursor_ + 1U) % kStageRingDepth;

    const cudaEvent_t ev = ev_ctrl_ring_done_[idx];
    if (ev != nullptr) {
        const cudaError_t q = cudaEventQuery(ev);
        if (q == cudaErrorNotReady) {
            if (const cudaError_t sync_err = cudaEventSynchronize(ev); sync_err != cudaSuccess) {
                return cuda_to_warp(sync_err);
            }
        } else if (q != cudaSuccess) {
            return cuda_to_warp(q);
        }
    }

    std::memcpy(&h_ctrl_ring_[idx], &host_blk, sizeof(StepControlBlock));
    if (const cudaError_t err = cudaMemcpyAsync(
            d_ctrl_, &h_ctrl_ring_[idx], sizeof(StepControlBlock), cudaMemcpyHostToDevice, stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (ev != nullptr) {
        if (const cudaError_t err = cudaEventRecord(ev, stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }
    return WARP_OK;
}

warp_status_t DFlash2Drafter::ensure_captured_graph(size_t batch_size, cudaStream_t stream,
                                                    cudaGraphExec_t& out_exec) noexcept {
    out_exec = nullptr;
    for (const CapturedGraph& g : captured_graphs_) {
        if (g.batch_size == batch_size && g.exec != nullptr) {
            out_exec = g.exec;
            return WARP_OK;
        }
    }

    if (!is_ready()) {
        return WARP_ERR_BUSY;
    }
    if (!target_views_valid()) {
        return WARP_ERR_INVALID_ARG;
    }

    TransientPlan plan{};
    if (!build_transient_plan(batch_size, plan)) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t st = ensure_graph_warmed(stream); st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = ensure_mask_embed_cached(stream); st != WARP_OK) {
        return st;
    }

    bool reserved = false;
    if (graphs_budget_ != nullptr) {
        if (const warp_status_t st = graphs_budget_->try_reserve(kEstimatedBytesPerGraph);
            st != WARP_OK) {
            return st;
        }
        reserved = true;
    }

    auto release_budget = [&]() noexcept {
        if (reserved && graphs_budget_ != nullptr) {
            (void)graphs_budget_->release(kEstimatedBytesPerGraph);
            reserved = false;
        }
    };

    if (const cudaError_t beg_err =
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        beg_err != cudaSuccess) {
        release_budget();
        return cuda_to_warp(beg_err);
    }

    warp_status_t body_st = WARP_OK;
    {
        const PdlScope pdl_scope;
        body_st = run_commit_slots_body(batch_size, d_ctrl_->meta, 0U, plan, stream);
        if (body_st == WARP_OK) {
            body_st = run_draft_body(batch_size, d_ctrl_->meta, d_ctrl_->seeds,
                                     d_ctrl_->temperatures, 0U, 0U, plan, stream);
        }
    }

    cudaGraph_t graph = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
    if (body_st != WARP_OK || end_err != cudaSuccess || graph == nullptr) {
        if (graph != nullptr) {
            (void)cudaGraphDestroy(graph);
        }
        release_budget();
        return (body_st != WARP_OK) ? body_st : cuda_to_warp(end_err);
    }

    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0ULL);
    (void)cudaGraphDestroy(graph);
    if (inst_err != cudaSuccess || exec == nullptr) {
        if (exec != nullptr) {
            (void)cudaGraphExecDestroy(exec);
        }
        release_budget();
        return cuda_to_warp(inst_err);
    }

    if (const cudaError_t up_err = cudaGraphUpload(exec, stream); up_err != cudaSuccess) {
        (void)cudaGraphExecDestroy(exec);
        release_budget();
        return cuda_to_warp(up_err);
    }

    try {
        captured_graphs_.push_back(CapturedGraph{
            .batch_size = batch_size,
            .exec = exec,
            .budget_reserved = reserved,
        });
    } catch (const std::bad_alloc&) {
        (void)cudaGraphExecDestroy(exec);
        release_budget();
        return WARP_ERR_OUT_OF_MEMORY;
    }

    out_exec = exec;
    return WARP_OK;
}

warp_status_t DFlash2Drafter::set_enabled(bool enabled) noexcept {
    if (weights_ == nullptr || quiescer_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    if (enabled == is_ready()) {
        return WARP_OK;
    }

    if (!enabled) {
        const warp_status_t q_st = quiescer_->quiesce_and_run([]() noexcept { return WARP_OK; });
        if (q_st != WARP_OK) {
            return q_st;
        }
        invalidate_graphs();
        release_runtime_resources();
        for (SlotState& s : slots_) {
            s = SlotState{};
        }
        return weights_->set_mapped(false);
    }

    if (const warp_status_t st = weights_->set_mapped(true); st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_runtime_resources(); st != WARP_OK) {
        (void)weights_->set_mapped(false);
        return st;
    }
    if (const warp_status_t st = ensure_kernels_prepared(false, compute_stream_); st != WARP_OK) {
        release_runtime_resources();
        (void)weights_->set_mapped(false);
        return st;
    }
    if (target_views_valid()) {
        if (const warp_status_t st = ensure_mask_embed_cached(compute_stream_); st != WARP_OK) {
            release_runtime_resources();
            (void)weights_->set_mapped(false);
            return st;
        }
        if (const cudaError_t err = cudaStreamSynchronize(compute_stream_); err != cudaSuccess) {
            release_runtime_resources();
            (void)weights_->set_mapped(false);
            return cuda_to_warp(err);
        }
    }
    decode_tap_valid_ = true;
    for (SlotState& s : slots_) {
        s = SlotState{};
    }
    return WARP_OK;
}

warp_status_t DFlash2Drafter::resize_slots(size_t new_max_batch) noexcept {
    if (new_max_batch == 0U || new_max_batch > kMaxSupportedSlots || weights_ == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (new_max_batch == max_batch_) {
        return WARP_OK;
    }

    if (quiescer_ != nullptr && !captured_graphs_.empty()) {
        const warp_status_t q_st = quiescer_->quiesce_and_run([]() noexcept { return WARP_OK; });
        if (q_st != WARP_OK) {
            return q_st;
        }
    }
    invalidate_graphs();

    if (const warp_status_t st = weights_->resize_slots(new_max_batch); st != WARP_OK) {
        return st;
    }
    try {
        slots_.resize(new_max_batch);
    } catch (const std::bad_alloc&) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    max_batch_ = new_max_batch;
    return WARP_OK;
}

warp_status_t DFlash2Drafter::prepare_for_capture(int max_kv_len, cudaStream_t stream) {
    if (!is_ready()) {
        return WARP_ERR_BUSY;
    }
    if (max_kv_len <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t st = ensure_graph_warmed(stream); st != WARP_OK) {
        return st;
    }

    if (target_views_valid()) {
        if (const warp_status_t st = ensure_mask_embed_cached(stream); st != WARP_OK) {
            return st;
        }
        if (cuda_graphs_enabled_) {
            cudaGraphExec_t exec = nullptr;
            if (const warp_status_t st = ensure_captured_graph(1U, stream, exec); st != WARP_OK) {
                return st;
            }
        }
    }
    return WARP_OK;
}

warp_status_t DFlash2Drafter::note_prompt(int slot_idx, std::span<const int32_t> tokens) noexcept {
    if (weights_ == nullptr || slot_idx < 0 || static_cast<size_t>(slot_idx) >= max_batch_) {
        return WARP_ERR_INVALID_ARG;
    }
    slots_[static_cast<size_t>(slot_idx)].active = true;
    (void)weights_->ctx_rows().note_prompt(tokens);
    return WARP_OK;
}

warp_status_t DFlash2Drafter::on_prefix_hit_restore(int slot_idx, int hit_tokens,
                                                    cudaStream_t stream) noexcept {
    (void)stream;
    if (weights_ == nullptr || slot_idx < 0 || static_cast<size_t>(slot_idx) >= max_batch_ ||
        hit_tokens < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    SlotState& st = slots_[static_cast<size_t>(slot_idx)];
    st.active = true;
    st.min_pos = hit_tokens;
    st.has_pending_commit = false;
    st.pending_commit_src_row = 0;
    st.pending_commit_pos0 = 0;
    st.pending_commit_keep = 0;
    return WARP_OK;
}

warp_status_t DFlash2Drafter::on_slot_reset(int slot_idx, cudaStream_t stream) noexcept {
    (void)stream;
    if (weights_ == nullptr || slot_idx < 0 || static_cast<size_t>(slot_idx) >= max_batch_) {
        return WARP_ERR_INVALID_ARG;
    }

    slots_[static_cast<size_t>(slot_idx)] = SlotState{};

    const bool any_active =
        std::ranges::any_of(slots_, [](const SlotState& s) noexcept { return s.active; });
    if (!any_active) {
        weights_->ctx_rows().reset();
    }
    return WARP_OK;
}

warp_status_t DFlash2Drafter::commit_prefill_taps(int slot_idx, int prompt_len, int chunk_offset,
                                                  int chunk_len, cudaStream_t stream) noexcept {
    if (!is_ready()) {
        return WARP_ERR_BUSY;
    }
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= max_batch_ || prompt_len < 0 ||
        chunk_offset < 0 || chunk_len < 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const hc::LayerTapConfig& tap_cfg = weights_->layer_tap_config();
    if (static_cast<int64_t>(chunk_offset) + static_cast<int64_t>(chunk_len) >
        static_cast<int64_t>(prompt_len)) {
        return WARP_ERR_INVALID_ARG;
    }

    const Dflash2Config& cfg = weights_->config();
    int64_t tail_start = 0LL;
    int32_t tail_len = 0;
    int32_t plan_min_pos = 0;
    if (const warp_status_t st =
            compute_dflash2_prefill_tail_plan(static_cast<int64_t>(prompt_len), cfg.sliding_window,
                                              tail_start, tail_len, plan_min_pos);
        st != WARP_OK) {
        return st;
    }

    SlotState& slot = slots_[static_cast<size_t>(slot_idx)];
    slot.active = true;
    slot.min_pos = std::max(slot.min_pos, plan_min_pos);
    slot.has_pending_commit = false;
    slot.pending_commit_keep = 0;

    if (chunk_len == 0 || tail_len == 0) {
        return WARP_OK;
    }
    if (static_cast<uint32_t>(chunk_len) > tap_cfg.prefill_lane_capacity) {
        slot.min_pos = std::max(slot.min_pos, chunk_offset + chunk_len);
        return WARP_OK;
    }

    const int64_t eff_tail_start =
        std::max<int64_t>(tail_start, static_cast<int64_t>(slot.min_pos));
    const int64_t chunk_beg = static_cast<int64_t>(chunk_offset);
    const int64_t chunk_end = chunk_beg + static_cast<int64_t>(chunk_len);
    const int64_t ov_beg = std::max(chunk_beg, eff_tail_start);
    const int64_t ov_end = std::min(chunk_end, static_cast<int64_t>(prompt_len));
    if (ov_beg >= ov_end) {
        return WARP_OK;
    }

    const auto ov_len = static_cast<size_t>(ov_end - ov_beg);
    const size_t max_sub = max_prefill_sub_rows(ov_len);
    if (max_sub == 0U) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    const int64_t m_switch = (cfg.body_codec == Dflash2BodyCodec::Nvfp4Planes)
                                 ? kernels::kDefaultNvfp4MSwitch
                                 : kernels::kDefaultFp8MSwitch;
    const bool use_prefill_cublas = max_sub >= static_cast<size_t>(m_switch);
    if (const warp_status_t st = ensure_kernels_prepared(use_prefill_cublas, stream);
        st != WARP_OK) {
        return st;
    }

    const auto h = static_cast<size_t>(cfg.hidden_size);
    const auto q_dim = static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(cfg.head_dim);
    const auto kv_dim = static_cast<size_t>(cfg.num_kv_heads) * static_cast<size_t>(cfg.head_dim);
    const auto& layers = weights_->layers();
    const Dflash2LayerWeights& l0 = layers[0];
    const auto row_in_lane_base = static_cast<uint32_t>(ov_beg - chunk_beg);
    const int sm_i = static_cast<int>(sm_count_);

    const PdlScope pdl_scope;
    for (size_t done = 0U; done < ov_len; done += max_sub) {
        const size_t sub = std::min(max_sub, ov_len - done);
        const auto sub_i64 = static_cast<int64_t>(sub);
        const size_t packed_bytes =
            sub * static_cast<size_t>(cfg.taps.num_target_layers) * h * sizeof(__nv_bfloat16);
        const size_t hidden_bytes = sub * h * sizeof(__nv_bfloat16);
        const size_t kv_bytes = sub * kv_dim * sizeof(__nv_bfloat16);
        const size_t qkv_bytes = sub * (q_dim + (2U * kv_dim)) * sizeof(__nv_bfloat16);

        size_t gs = body_linear_scratch_bytes(weights_->fc(), sub_i64, sm_i);
        if (cfg.fused_qkv) {
            const Dflash2LinearWeight& kv_w =
                l0.has_sliced_kv_proj ? l0.kv_proj_slice : l0.qkv_proj;
            gs = std::max(gs, body_linear_scratch_bytes(kv_w, sub_i64, sm_i));
        } else {
            gs = std::max(gs, body_linear_scratch_bytes(l0.k_proj, sub_i64, sm_i));
            gs = std::max(gs, body_linear_scratch_bytes(l0.v_proj, sub_i64, sm_i));
        }

        size_t cur = 0U;
        size_t off_packed = 0U;
        size_t off_fc_out = 0U;
        size_t off_fc_norm = 0U;
        size_t off_ctx_k = 0U;
        size_t off_ctx_v = 0U;
        size_t off_ctx_qkv = 0U;
        size_t off_gs = 0U;
        bool ok = push_aligned(cur, packed_bytes, off_packed) &&
                  push_aligned(cur, hidden_bytes, off_fc_out) &&
                  push_aligned(cur, hidden_bytes, off_fc_norm);
        if (ok) {
            if (cfg.fused_qkv) {
                ok = push_aligned(cur, l0.has_sliced_kv_proj ? (2U * kv_bytes) : qkv_bytes,
                                  off_ctx_qkv);
            } else {
                ok = push_aligned(cur, kv_bytes, off_ctx_k) &&
                     push_aligned(cur, kv_bytes, off_ctx_v);
            }
        }
        if (ok && gs > 0U) {
            ok = push_aligned(cur, gs, off_gs);
        }
        if (!ok || cur > overlay_bytes_) {
            return WARP_ERR_OUT_OF_MEMORY;
        }

        auto* const d_packed = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_packed);
        auto* const d_fc_out = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_fc_out);
        auto* const d_fc_norm = reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_fc_norm);
        auto* const d_ctx_k =
            cfg.fused_qkv ? nullptr : reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_ctx_k);
        auto* const d_ctx_v =
            cfg.fused_qkv ? nullptr : reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_ctx_v);
        auto* const d_ctx_qkv =
            cfg.fused_qkv ? reinterpret_cast<__nv_bfloat16*>(d_overlay_base_ + off_ctx_qkv)
                          : nullptr;
        std::byte* const d_gs = (gs > 0U) ? (d_overlay_base_ + off_gs) : nullptr;

        const bool allow_win = sub_i64 < m_switch;

        if (const warp_status_t st = dflash2_pack_tap_bf16(
                weights_->d_prefill_tap_lane(), d_packed, cfg.taps.num_target_layers,
                tap_cfg.prefill_lane_capacity, cfg.hidden_size,
                row_in_lane_base + static_cast<uint32_t>(done), static_cast<uint32_t>(sub), stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = run_body_linear_bf16(d_packed, weights_->fc(), d_fc_out,
                                                          sub_i64, allow_win, d_gs, gs, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
                d_fc_out, weights_->hidden_norm_w(), kernels::WarpElemDType::BF16, true, d_fc_norm,
                sub_i64, static_cast<int>(cfg.hidden_size), cfg.norm_rope.rms_norm_eps, stream,
                0.0F);
            st != WARP_OK) {
            return st;
        }

        const auto sub_pos0 = static_cast<int32_t>(ov_beg + static_cast<int64_t>(done));
        for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
            const Dflash2LayerWeights& lw = layers[l];
            const __nv_bfloat16* k_in = nullptr;
            const __nv_bfloat16* v_in = nullptr;
            int64_t kv_stride = static_cast<int64_t>(kv_dim);

            if (cfg.fused_qkv) {
                if (lw.has_sliced_kv_proj) {
                    if (const warp_status_t st =
                            run_body_linear_bf16(d_fc_norm, lw.kv_proj_slice, d_ctx_qkv, sub_i64,
                                                 allow_win, d_gs, gs, stream);
                        st != WARP_OK) {
                        return st;
                    }
                    k_in = d_ctx_qkv;
                    v_in = d_ctx_qkv + kv_dim;
                    kv_stride = static_cast<int64_t>(2U * kv_dim);
                } else {
                    if (const warp_status_t st =
                            run_body_linear_bf16(d_fc_norm, lw.qkv_proj, d_ctx_qkv, sub_i64,
                                                 allow_win, d_gs, gs, stream);
                        st != WARP_OK) {
                        return st;
                    }
                    k_in = d_ctx_qkv + q_dim;
                    v_in = d_ctx_qkv + q_dim + kv_dim;
                    kv_stride = static_cast<int64_t>(q_dim + (2U * kv_dim));
                }
            } else {
                if (const warp_status_t st = run_body_linear_bf16(
                        d_fc_norm, lw.k_proj, d_ctx_k, sub_i64, allow_win, d_gs, gs, stream);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = run_body_linear_bf16(
                        d_fc_norm, lw.v_proj, d_ctx_v, sub_i64, allow_win, d_gs, gs, stream);
                    st != WARP_OK) {
                    return st;
                }
                k_in = d_ctx_k;
                v_in = d_ctx_v;
            }

            const Dflash2CtxKvWriteParams kv_params{
                .k_in = k_in,
                .v_in = v_in,
                .k_norm_w = lw.k_norm_w,
                .d_meta = nullptr,
                .ring_k = weights_->layer_ring_k(l, 0U),
                .ring_v = weights_->layer_ring_v(l, 0U),
                .kv_row_stride = kv_stride,
                .ring_slot_stride_elems = weights_->ring_slot_stride_elems(),
                .num_slots = 1U,
                .rows_per_slot = static_cast<uint32_t>(sub),
                .prefill_slot_idx = static_cast<uint32_t>(slot_idx),
                .prefill_pos0 = sub_pos0,
                .guard_by_keep = false,
                .num_kv_heads = cfg.num_kv_heads,
                .head_dim = cfg.head_dim,
                .ring_cap = weights_->ring_capacity_cells(),
                .rms_norm_eps = cfg.norm_rope.rms_norm_eps,
                .rope_theta = cfg.norm_rope.rope_theta,
            };
            if (const warp_status_t st =
                    dflash2_ctx_kv_norm_rope_ring_write_bf16(kv_params, stream);
                st != WARP_OK) {
                return st;
            }
        }
    }

    return WARP_OK;
}

warp_status_t
DFlash2Drafter::on_slots_committed_taps(std::span<const speculative::NeuralCommitTapDesc> commits,
                                        cudaStream_t stream) noexcept {
    if (!is_ready()) {
        return WARP_ERR_BUSY;
    }
    if (commits.empty()) {
        return WARP_OK;
    }
    if (commits.size() > max_batch_) {
        return WARP_ERR_INVALID_ARG;
    }

    const Dflash2Config& cfg = weights_->config();
    const hc::LayerTapConfig& tap_cfg = weights_->layer_tap_config();
    std::array<bool, kMaxSupportedSlots> seen{};
    bool taps_missing = !decode_tap_valid_;
    for (const speculative::NeuralCommitTapDesc& c : commits) {
        if (c.slot_idx < 0 || static_cast<size_t>(c.slot_idx) >= max_batch_ ||
            seen[static_cast<size_t>(c.slot_idx)] || c.decode_row_offset < 0 || c.commit_pos0 < 0 ||
            c.committed_tokens <= 0 || c.committed_tokens > static_cast<int>(cfg.block_size) ||
            (static_cast<int64_t>(c.commit_pos0) + static_cast<int64_t>(c.committed_tokens)) >
                static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            return WARP_ERR_INVALID_ARG;
        }
        seen[static_cast<size_t>(c.slot_idx)] = true;
        if ((static_cast<int64_t>(c.decode_row_offset) + static_cast<int64_t>(c.committed_tokens)) >
            static_cast<int64_t>(tap_cfg.decode_lane_capacity)) {
            taps_missing = true;
        }
    }

    // Defer commit into the immediately following commit + draft CUDA Graph. If a prior chunk from
    // decode_lane (e.g. multi-chunk ff_tokens) is still pending, flush it immediately while
    // decode_lane still holds its rows so no context gap is created.
    bool any_existing = false;
    for (const speculative::NeuralCommitTapDesc& c : commits) {
        const SlotState& s = slots_[static_cast<size_t>(c.slot_idx)];
        if (s.has_pending_commit && s.pending_commit_keep > 0) {
            any_existing = true;
            break;
        }
    }
    if (any_existing) {
        if (const warp_status_t fst = flush_pending_taps(stream); fst != WARP_OK) {
            return fst;
        }
    }
    if (taps_missing) {
        for (const speculative::NeuralCommitTapDesc& c : commits) {
            SlotState& s = slots_[static_cast<size_t>(c.slot_idx)];
            s.active = true;
            s.has_pending_commit = false;
            s.pending_commit_keep = 0;
            s.min_pos = std::max(s.min_pos, c.commit_pos0 + c.committed_tokens);
        }
        return WARP_OK;
    }
    for (const speculative::NeuralCommitTapDesc& c : commits) {
        SlotState& s = slots_[static_cast<size_t>(c.slot_idx)];
        s.active = true;
        s.has_pending_commit = true;
        s.pending_commit_src_row = c.decode_row_offset;
        s.pending_commit_pos0 = c.commit_pos0;
        s.pending_commit_keep = c.committed_tokens;
    }
    return WARP_OK;
}

warp_status_t DFlash2Drafter::flush_pending_taps(cudaStream_t stream) noexcept {
    if (!is_ready()) {
        return WARP_OK;
    }
    size_t pending_count = 0U;
    std::array<size_t, kMaxSupportedSlots> pending_slots{};
    StepControlBlock host_blk{};
    for (size_t s = 0U; s < max_batch_; ++s) {
        const SlotState& st = slots_[s];
        if (!st.has_pending_commit || st.pending_commit_keep <= 0) {
            continue;
        }
        pending_slots[pending_count] = s;
        host_blk.meta[pending_count] = Dflash2GpuSlotMeta{
            .pos0 = st.pending_commit_pos0 + st.pending_commit_keep,
            .min_pos = st.min_pos,
            .keep = st.pending_commit_keep,
            .anchor_token_id = 0,
            .commit_src_row = st.pending_commit_src_row,
            .commit_pos0 = st.pending_commit_pos0,
            .reserved = {0, 0},
        };
        ++pending_count;
    }
    if (pending_count == 0U) {
        return WARP_OK;
    }

    if (const warp_status_t st = ensure_kernels_prepared(false, stream); st != WARP_OK) {
        return st;
    }
    TransientPlan single_plan{};
    if (!build_transient_plan(1U, single_plan)) {
        return WARP_ERR_INTERNAL;
    }
    if (const warp_status_t st = stage_control_block(host_blk, stream); st != WARP_OK) {
        return st;
    }

    {
        const PdlScope pdl_scope;
        for (size_t i = 0U; i < pending_count; ++i) {
            if (const warp_status_t st = run_commit_slots_body(
                    1U, d_ctrl_->meta + i, pending_slots[i], single_plan, stream);
                st != WARP_OK) {
                return st;
            }
        }
    }
    for (size_t i = 0U; i < pending_count; ++i) {
        SlotState& st = slots_[pending_slots[i]];
        st.has_pending_commit = false;
        st.pending_commit_keep = 0;
    }
    return WARP_OK;
}

warp_status_t DFlash2Drafter::draft_tokens(const speculative::NeuralDraftRequest& request,
                                           speculative::NeuralDraftResult& out,
                                           cudaStream_t stream) {
    const std::array<speculative::NeuralDraftRequest, 1U> reqs{request};
    std::array<speculative::NeuralDraftResult, 1U> outs{};
    const warp_status_t st = draft_batch(reqs, outs, stream);
    out = outs[0];
    return st;
}

warp_status_t DFlash2Drafter::draft_batch(std::span<const speculative::NeuralDraftRequest> requests,
                                          std::span<speculative::NeuralDraftResult> outs,
                                          cudaStream_t stream) {
    if (!is_ready()) {
        return WARP_ERR_BUSY;
    }
    if (requests.size() != outs.size()) {
        return WARP_ERR_INVALID_ARG;
    }
    if (requests.empty()) {
        return WARP_OK;
    }
    if (requests.size() > max_batch_ || !target_views_valid()) {
        return WARP_ERR_INVALID_ARG;
    }

    const Dflash2Config& cfg = weights_->config();
    const size_t b = requests.size();

    std::array<bool, kMaxSupportedSlots> seen{};
    bool contiguous_0_to_b = true;
    for (size_t i = 0U; i < b; ++i) {
        outs[i] = speculative::NeuralDraftResult{};
        const speculative::NeuralDraftRequest& req = requests[i];
        if (req.slot_idx < 0 || static_cast<size_t>(req.slot_idx) >= max_batch_ ||
            seen[static_cast<size_t>(req.slot_idx)] || req.draft_len <= 0 ||
            req.draft_len > static_cast<int>(kDflash2DraftTokens) || req.kv_len_before < 0 ||
            req.anchor_position < 0 || !std::isfinite(req.temperature) || req.temperature < 0.0F) {
            return WARP_ERR_INVALID_ARG;
        }
        if (req.d_anchor_token_id == nullptr &&
            (req.anchor_token_id < 0 ||
             static_cast<uint32_t>(req.anchor_token_id) >= cfg.vocab_size)) {
            return WARP_ERR_INVALID_ARG;
        }
        seen[static_cast<size_t>(req.slot_idx)] = true;
        if (static_cast<size_t>(req.slot_idx) >= b) {
            contiguous_0_to_b = false;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();

    for (const speculative::NeuralDraftRequest& req : requests) {
        slots_[static_cast<size_t>(req.slot_idx)].active = true;
        if (req.anchor_token_id >= 0) {
            (void)weights_->ctx_rows().note_token(req.anchor_token_id);
        }
    }

    if (const warp_status_t st = ensure_kernels_prepared(false, stream); st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = ensure_mask_embed_cached(stream); st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = weights_->sync_ctx_rows_async(stream); st != WARP_OK) {
        return st;
    }

    TransientPlan batched_plan{};
    const bool use_batched = contiguous_0_to_b && build_transient_plan(b, batched_plan);

    StepControlBlock host_blk{};

    for (size_t i = 0U; i < b; ++i) {
        const speculative::NeuralDraftRequest& req = requests[i];
        const auto slot_u = static_cast<size_t>(req.slot_idx);
        const size_t lane = use_batched ? slot_u : i;
        SlotState& st = slots_[slot_u];

        const int32_t pos0 = (req.kv_len_before > 0) ? req.kv_len_before : req.anchor_position;
        const int32_t eff_min_pos = std::min(st.min_pos, pos0);
        const bool want_sparse = req.output_sparse_topk && (req.temperature > 0.0F);
        const float eff_temp = want_sparse ? (req.temperature * draft_temp_scale_) : 0.0F;

        host_blk.meta[lane] = Dflash2GpuSlotMeta{
            .pos0 = pos0,
            .min_pos = eff_min_pos,
            .keep = st.has_pending_commit ? st.pending_commit_keep : 0,
            .anchor_token_id = (req.anchor_token_id >= 0) ? req.anchor_token_id : 0,
            .commit_src_row = st.has_pending_commit ? st.pending_commit_src_row : 0,
            .commit_pos0 = st.has_pending_commit ? st.pending_commit_pos0 : 0,
            .reserved = {0, 0},
        };
        host_blk.seeds[lane] = req.seed;
        host_blk.temperatures[lane] = eff_temp;
    }

    StreamSyncOnError sync_guard(stream);
    if (const warp_status_t st = stage_control_block(host_blk, stream); st != WARP_OK) {
        return st;
    }
    sync_guard.armed = true;

    for (size_t i = 0U; i < b; ++i) {
        const speculative::NeuralDraftRequest& req = requests[i];
        if (req.d_anchor_token_id != nullptr) {
            const size_t lane = use_batched ? static_cast<size_t>(req.slot_idx) : i;
            if (const cudaError_t err =
                    cudaMemcpyAsync(&d_ctrl_->meta[lane].anchor_token_id, req.d_anchor_token_id,
                                    sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }
    }

    bool used_graph = false;
    if (use_batched) {
        if (cuda_graphs_enabled_) {
            cudaGraphExec_t exec = nullptr;
            const warp_status_t cap_st = ensure_captured_graph(b, stream, exec);
            if (cap_st == WARP_OK) {
                if (const cudaError_t err = cudaGraphLaunch(exec, stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                used_graph = true;
            } else if (cap_st != WARP_REFUSED_CAPACITY) {
                return cap_st;
            }
        }
        if (!used_graph) {
            const PdlScope pdl_scope;
            if (const warp_status_t st =
                    run_commit_slots_body(b, d_ctrl_->meta, 0U, batched_plan, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st =
                    run_draft_body(b, d_ctrl_->meta, d_ctrl_->seeds, d_ctrl_->temperatures, 0U, 0U,
                                   batched_plan, stream);
                st != WARP_OK) {
                return st;
            }
        }
    } else {
        TransientPlan single_plan{};
        if (!build_transient_plan(1U, single_plan)) {
            return WARP_ERR_INTERNAL;
        }
        const PdlScope pdl_scope;
        for (size_t i = 0U; i < b; ++i) {
            const auto ring_slot = static_cast<size_t>(requests[i].slot_idx);
            if (const warp_status_t st =
                    run_commit_slots_body(1U, d_ctrl_->meta + i, ring_slot, single_plan, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st =
                    run_draft_body(1U, d_ctrl_->meta + i, d_ctrl_->seeds + i,
                                   d_ctrl_->temperatures + i, ring_slot, i, single_plan, stream);
                st != WARP_OK) {
                return st;
            }
        }
    }

    for (const speculative::NeuralDraftRequest& req : requests) {
        SlotState& st = slots_[static_cast<size_t>(req.slot_idx)];
        st.has_pending_commit = false;
        st.pending_commit_keep = 0;
    }

    for (size_t i = 0U; i < b; ++i) {
        const speculative::NeuralDraftRequest& req = requests[i];
        if (req.d_draft_tokens_out != nullptr) {
            const size_t out_lane = use_batched ? static_cast<size_t>(req.slot_idx) : i;
            const int32_t* const src =
                d_draft_tokens_out_ + (out_lane * static_cast<size_t>(kDflash2DraftTokens));
            const size_t copy_bytes = static_cast<size_t>(req.draft_len) * sizeof(int32_t);
            if (const cudaError_t err = cudaMemcpyAsync(req.d_draft_tokens_out, src, copy_bytes,
                                                        cudaMemcpyDeviceToDevice, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }
    }

    const size_t total_tok_elems = b * static_cast<size_t>(kDflash2DraftTokens);
    if (const cudaError_t err =
            cudaMemcpyAsync(h_draft_tokens_, d_draft_tokens_out_, total_tok_elems * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err =
            cudaMemcpyAsync(h_draft_conf_, d_draft_conf_out_, total_tok_elems * sizeof(float),
                            cudaMemcpyDeviceToHost, stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t sync_err = cudaStreamSynchronize(stream); sync_err != cudaSuccess) {
        return cuda_to_warp(sync_err);
    }
    sync_guard.armed = false;

    const auto t1 = std::chrono::steady_clock::now();
    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    const uint64_t time_us = (elapsed_us > 0) ? static_cast<uint64_t>(elapsed_us) : 0ULL;

    for (size_t i = 0U; i < b; ++i) {
        const speculative::NeuralDraftRequest& req = requests[i];
        speculative::NeuralDraftResult& res = outs[i];
        const size_t out_lane = use_batched ? static_cast<size_t>(req.slot_idx) : i;
        const size_t tok_base = out_lane * static_cast<size_t>(kDflash2DraftTokens);
        const size_t topk_base = tok_base * static_cast<size_t>(cfg.selector.selector_top_k);

        res.proposal.draft_len = req.draft_len;
        res.proposal.source = speculative::DraftSource::Neural;
        float min_conf = 1.0F;
        for (int k = 0; k < req.draft_len; ++k) {
            res.proposal.token_ids[static_cast<size_t>(k)] =
                h_draft_tokens_[tok_base + static_cast<size_t>(k)];
            min_conf = std::min(min_conf, h_draft_conf_[tok_base + static_cast<size_t>(k)]);
        }
        res.proposal.min_confidence = min_conf;

        const bool emit_sparse = req.output_sparse_topk && (req.temperature > 0.0F);
        res.proposal.has_draft_probs = emit_sparse;
        res.d_draft_logits = nullptr;
        res.d_draft_topk_ids = emit_sparse ? (d_draft_topk_ids_out_ + topk_base) : nullptr;
        res.d_draft_topk_probs = emit_sparse ? (d_draft_topk_probs_out_ + topk_base) : nullptr;
        res.draft_topk_k = emit_sparse ? static_cast<uint8_t>(cfg.selector.selector_top_k) : 0U;
        res.drafter_time_us = time_us;
        res.used_cuda_graph = used_graph;
    }

    return WARP_OK;
}

warp_status_t
DFlash2Drafter::run_commit_and_draft_step(std::span<const Dflash2GpuSlotMeta> host_meta,
                                          float temperature, uint64_t seed, bool use_graph,
                                          cudaStream_t stream) noexcept {
    if (!is_ready()) {
        return WARP_ERR_BUSY;
    }
    if (host_meta.empty() || host_meta.size() > max_batch_ || !target_views_valid() ||
        !std::isfinite(temperature) || temperature < 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }

    const Dflash2Config& cfg = weights_->config();
    const hc::LayerTapConfig& tap_cfg = weights_->layer_tap_config();
    for (const Dflash2GpuSlotMeta& m : host_meta) {
        if (m.pos0 < 0 || m.min_pos < 0 || m.keep < 0 ||
            m.keep > static_cast<int32_t>(cfg.block_size) || m.anchor_token_id < 0 ||
            static_cast<uint32_t>(m.anchor_token_id) >= cfg.vocab_size) {
            return WARP_ERR_INVALID_ARG;
        }
        if (m.keep > 0 && (m.commit_pos0 < 0 || m.commit_src_row < 0 ||
                           (static_cast<int64_t>(m.commit_src_row) + static_cast<int64_t>(m.keep)) >
                               static_cast<int64_t>(tap_cfg.decode_lane_capacity))) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const size_t b = host_meta.size();
    TransientPlan plan{};
    if (!build_transient_plan(b, plan)) {
        return WARP_ERR_INVALID_ARG;
    }

    if (const warp_status_t st = ensure_kernels_prepared(false, stream); st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = ensure_mask_embed_cached(stream); st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = weights_->sync_ctx_rows_async(stream); st != WARP_OK) {
        return st;
    }

    StepControlBlock host_blk{};
    for (size_t i = 0U; i < b; ++i) {
        host_blk.meta[i] = host_meta[i];
        host_blk.seeds[i] = seed;
        host_blk.temperatures[i] = temperature;
    }
    if (const warp_status_t st = stage_control_block(host_blk, stream); st != WARP_OK) {
        return st;
    }

    if (use_graph && cuda_graphs_enabled_) {
        cudaGraphExec_t exec = nullptr;
        if (const warp_status_t st = ensure_captured_graph(b, stream, exec); st != WARP_OK) {
            return st;
        }
        return cuda_to_warp(cudaGraphLaunch(exec, stream));
    }

    const PdlScope pdl_scope;
    if (const warp_status_t st = run_commit_slots_body(b, d_ctrl_->meta, 0U, plan, stream);
        st != WARP_OK) {
        return st;
    }
    return run_draft_body(b, d_ctrl_->meta, d_ctrl_->seeds, d_ctrl_->temperatures, 0U, 0U, plan,
                          stream);
}

} // namespace warp::speculative_dflash2
