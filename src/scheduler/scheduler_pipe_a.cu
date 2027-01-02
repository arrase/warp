#include "warp/scheduler/scheduler_pipe_a.hpp"

#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace warp::scheduler {
namespace {

inline constexpr size_t kStageFieldAlign = 256U;
inline constexpr size_t kBiasEntriesPerRowCap = 256U;
inline constexpr size_t kMaxScoreChunkEntries = 512U;
inline constexpr size_t kMaxFfTokensQuery = 512U;

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

[[nodiscard]] bool align_up_size(size_t value, size_t align, size_t& out) noexcept {
    return checked_align_up_pow2(value, align, out);
}

struct DynamicLayout {
    int max_bucket_rows = 1;
    int max_meta_rows = 1;
    int max_swa_blocks_per_seq = 0;
    int max_global_blocks_per_seq = 0;
    int swa_layer_stride_entries = 0;
    int global_layer_stride_entries = 0;
    size_t max_bias_entries = 0U;
    size_t token_ids_off = 0U;
    size_t positions_off = 0U;
    size_t kv_lens_off = 0U;
    size_t row_to_seq_off = 0U;
    size_t row_params_off = 0U;
    size_t bias_entries_off = 0U;
    size_t swa_tables_off = 0U;
    size_t global_tables_off = 0U;
    size_t stage_total_bytes = 0U;
    size_t mask_words_per_slot = 0U;
    size_t mask_bytes_per_slot = 0U;
    size_t mask_stride_bytes = 0U;
    size_t total_mask_bytes = 0U;
    size_t res_bytes = 0U;
    size_t sampling_scratch_bytes = 0U;
    size_t forced_targets_bytes = 0U;
    size_t forced_outputs_bytes = 0U;
    size_t total_persistent_bytes = 0U;
};

[[nodiscard]] warp_status_t compute_dynamic_layout(PipeAModelBackend& backend,
                                                   const SchedulerConfig& cfg,
                                                   DynamicLayout& out) noexcept {
    out = DynamicLayout{};
    if (cfg.max_batch <= 0 || cfg.max_context_tokens <= 0 || cfg.max_chunk_tokens <= 0 ||
        cfg.eval_lm_head_micro_batch <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const int32_t vocab_size = backend.model_info().vocab_size;
    if (vocab_size <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    const BackendAttnGeometry attn_geom = backend.attn_geometry();
    const BackendOutputBuffers out_bufs = backend.output_buffers();

    out.max_bucket_rows =
        std::max(std::max(cfg.max_batch, select_decode_bucket(cfg.max_batch, cfg.max_batch)),
                 kMaxFfDecodeRows);
    out.max_meta_rows = std::max(cfg.max_chunk_tokens, out.max_bucket_rows);
    out.max_bias_entries = static_cast<size_t>(out.max_bucket_rows) * kBiasEntriesPerRowCap;

    if (attn_geom.num_swa_layers > 0) {
        if (attn_geom.swa_attn_config == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        attn::KvBlockGeometry swa_geom{};
        if (const warp_status_t st =
                attn::compute_kv_block_geometry(*attn_geom.swa_attn_config, swa_geom);
            st != WARP_OK) {
            return st;
        }
        const int ring_cap = attn_geom.swa_attn_config->ring_capacity_tokens;
        if (ring_cap <= 0 || (ring_cap % swa_geom.block_tokens) != 0) {
            return WARP_ERR_INVALID_ARG;
        }
        out.max_swa_blocks_per_seq = ring_cap / swa_geom.block_tokens;
        out.swa_layer_stride_entries = cfg.max_batch * out.max_swa_blocks_per_seq;
    }

    if (attn_geom.num_global_layers > 0) {
        int global_block_tokens = attn_geom.global_block_tokens_override;
        if (global_block_tokens <= 0) {
            if (attn_geom.global_attn_config == nullptr) {
                return WARP_ERR_INVALID_ARG;
            }
            attn::KvBlockGeometry global_geom{};
            if (const warp_status_t st =
                    attn::compute_kv_block_geometry(*attn_geom.global_attn_config, global_geom);
                st != WARP_OK) {
                return st;
            }
            global_block_tokens = global_geom.block_tokens;
        }
        out.max_global_blocks_per_seq =
            (cfg.max_context_tokens + global_block_tokens - 1) / global_block_tokens;
        out.global_layer_stride_entries = cfg.max_batch * out.max_global_blocks_per_seq;
    }

    size_t cursor = 0U;
    auto push_field = [&](size_t bytes, size_t& out_off) noexcept -> bool {
        if (!align_up_size(cursor, kStageFieldAlign, out_off)) {
            return false;
        }
        return checked_add(out_off, bytes, cursor);
    };

    const size_t swa_table_entries = static_cast<size_t>(attn_geom.num_swa_layers) *
                                     static_cast<size_t>(out.swa_layer_stride_entries);
    const size_t global_table_entries = static_cast<size_t>(attn_geom.num_global_layers) *
                                        static_cast<size_t>(out.global_layer_stride_entries);

    if (!push_field(static_cast<size_t>(out.max_meta_rows) * sizeof(int32_t), out.token_ids_off) ||
        !push_field(static_cast<size_t>(out.max_meta_rows) * sizeof(int32_t), out.positions_off) ||
        !push_field(static_cast<size_t>(out.max_meta_rows) * sizeof(int32_t), out.kv_lens_off) ||
        !push_field(static_cast<size_t>(out.max_meta_rows) * sizeof(int32_t), out.row_to_seq_off) ||
        !push_field(static_cast<size_t>(out.max_bucket_rows) *
                        sizeof(sampling::DeviceSamplingRowParams),
                    out.row_params_off) ||
        !push_field(out.max_bias_entries * sizeof(sampling::LogitBiasEntry),
                    out.bias_entries_off) ||
        !push_field(std::max<size_t>(1U, swa_table_entries) * sizeof(uint32_t),
                    out.swa_tables_off) ||
        !push_field(std::max<size_t>(1U, global_table_entries) * sizeof(uint32_t),
                    out.global_tables_off) ||
        !align_up_size(cursor, kStageFieldAlign, out.stage_total_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    out.mask_words_per_slot = (static_cast<size_t>(vocab_size) + 31U) / 32U;
    out.mask_bytes_per_slot = out.mask_words_per_slot * sizeof(uint32_t);
    if (!align_up_size(out.mask_bytes_per_slot, kStageFieldAlign, out.mask_stride_bytes) ||
        !checked_mul(static_cast<size_t>(cfg.max_batch), out.mask_stride_bytes,
                     out.total_mask_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    out.res_bytes =
        static_cast<size_t>(out.max_bucket_rows) * sizeof(sampling::SamplingTokenResult);
    const int max_samp_rows =
        std::max({out.max_bucket_rows, cfg.eval_lm_head_micro_batch, out_bufs.max_logits_rows});
    out.sampling_scratch_bytes = sampling::sampling_scratch_bytes(max_samp_rows);
    const int max_forced_rows = std::max(1, out_bufs.max_logits_rows);
    out.forced_targets_bytes = static_cast<size_t>(max_forced_rows) * sizeof(int32_t);
    out.forced_outputs_bytes =
        static_cast<size_t>(max_forced_rows) * sizeof(sampling::ForcedScoreRowOutput);

    size_t persist_sum = 0U;
    const std::array<size_t, 6U> persist_slices = {
        out.stage_total_bytes,      out.total_mask_bytes,     out.res_bytes,
        out.sampling_scratch_bytes, out.forced_targets_bytes, out.forced_outputs_bytes,
    };
    for (const size_t sz : persist_slices) {
        size_t aligned = 0U;
        if (!align_up_size(sz, kStageFieldAlign, aligned) ||
            !checked_add(persist_sum, aligned, persist_sum)) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    out.total_persistent_bytes = persist_sum;
    return WARP_OK;
}

template <typename T>
[[nodiscard]] warp_status_t alloc_persistent_typed(ScratchArena& scratch, size_t bytes,
                                                   ScopedPersistentScratch& handle_out,
                                                   T*& ptr_out) {
    size_t aligned_bytes = 0U;
    if (bytes == 0U || !align_up_size(bytes, kStageFieldAlign, aligned_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }
    auto res = ScopedPersistentScratch::allocate(scratch, aligned_bytes, kStageFieldAlign);
    if (!res.ok()) {
        return WARP_REFUSED_CAPACITY;
    }
    handle_out = std::move(*res.value);
    ptr_out = reinterpret_cast<T*>(handle_out.va());
    return WARP_OK;
}

[[nodiscard]] PrefixCacheConfig build_prefix_cache_config(PipeAModelBackend& backend,
                                                          const SchedulerConfig& cfg) {
    const BackendAttnGeometry attn_geom = backend.attn_geometry();
    const MediaCapabilities media_caps = backend.media_info().capabilities;
    PrefixCacheConfig out{};
    out.swa_layers = attn_geom.num_swa_layers;
    out.global_layers = attn_geom.num_global_layers;
    out.enabled = cfg.enable_prefix_cache;
    out.vision_is_causal = media_caps.vision.vision_is_causal;
    out.require_recurrent_snapshot = attn_geom.has_recurrent_state;

    if (out.swa_layers > 0 && attn_geom.swa_attn_config != nullptr) {
        attn::KvBlockGeometry swa_geom{};
        if (attn::compute_kv_block_geometry(*attn_geom.swa_attn_config, swa_geom) == WARP_OK) {
            out.swa_block_tokens = swa_geom.block_tokens;
        }
        out.swa_window_size = attn_geom.swa_attn_config->window_size;
        out.swa_ring_capacity_tokens = attn_geom.swa_attn_config->ring_capacity_tokens;
    }
    if (out.global_layers > 0) {
        if (attn_geom.global_block_tokens_override > 0) {
            out.global_block_tokens = attn_geom.global_block_tokens_override;
        } else if (attn_geom.global_attn_config != nullptr) {
            attn::KvBlockGeometry global_geom{};
            if (attn::compute_kv_block_geometry(*attn_geom.global_attn_config, global_geom) ==
                WARP_OK) {
                out.global_block_tokens = global_geom.block_tokens;
            }
        }
    }
    if (attn_geom.has_recurrent_state) {
        if (RecurrentPrefixHooks* const hooks = backend.recurrent_prefix_hooks();
            hooks != nullptr) {
            out.snapshot_ops.has_snapshot = [hooks](PrefixHash key) noexcept {
                return hooks->has_prefix_snapshot(key);
            };
            out.snapshot_ops.on_evicted = [hooks](PrefixHash key) noexcept {
                hooks->on_prefix_snapshot_evicted(key);
            };
        }
    }
    return out;
}

[[nodiscard]] int32_t compute_mrope_delta_for_prefix(std::span<const MediaSpanDesc> spans,
                                                     const VisionCapabilities& vis, int hit_tokens,
                                                     int32_t hit_mrope_delta,
                                                     int logical_len) noexcept {
    int32_t delta = hit_mrope_delta;
    if (!vis.vision_is_causal || vis.side_multiple == 0U) {
        return delta;
    }
    for (const MediaSpanDesc& span : spans) {
        if (span.kind != static_cast<uint32_t>(WARP_MEDIA_IMAGE_RGB8)) {
            continue;
        }
        const int span_end = span.token_offset + span.token_count;
        if (span_end > hit_tokens && span_end <= logical_len) {
            const uint32_t llm_h = span.dim0 / vis.side_multiple;
            const uint32_t llm_w = span.dim1 / vis.side_multiple;
            delta += static_cast<int32_t>(std::max(llm_h, llm_w)) - span.token_count;
        }
    }
    return delta;
}

class BackendSlotGuard {
  public:
    BackendSlotGuard(RecurrentPrefixHooks* hooks, size_t slot_idx, uint64_t request_id) noexcept
        : hooks_(hooks), slot_idx_(slot_idx), request_id_(request_id) {}
    ~BackendSlotGuard() noexcept {
        if (allocated_ && hooks_ != nullptr) {
            hooks_->on_slot_released(slot_idx_, request_id_);
        }
    }

    BackendSlotGuard(const BackendSlotGuard&) = delete;
    BackendSlotGuard& operator=(const BackendSlotGuard&) = delete;

    void mark_allocated() noexcept { allocated_ = true; }

  private:
    RecurrentPrefixHooks* hooks_ = nullptr;
    size_t slot_idx_ = 0U;
    uint64_t request_id_ = 0ULL;
    bool allocated_ = false;
};

class SequenceKvReleaseGuard {
  public:
    SequenceKvReleaseGuard(PrefixCache& cache, SequenceKvState& state) noexcept
        : cache_(cache), state_(state) {}
    ~SequenceKvReleaseGuard() noexcept { cache_.release_sequence(state_); }

    SequenceKvReleaseGuard(const SequenceKvReleaseGuard&) = delete;
    SequenceKvReleaseGuard& operator=(const SequenceKvReleaseGuard&) = delete;

  private:
    PrefixCache& cache_;
    SequenceKvState& state_;
};

class StreamSyncOnExit {
  public:
    explicit StreamSyncOnExit(cudaStream_t stream) noexcept : stream_(stream) {}
    ~StreamSyncOnExit() noexcept {
        if (armed_ && stream_ != nullptr) {
            (void)cudaStreamSynchronize(stream_);
        }
    }

    StreamSyncOnExit(const StreamSyncOnExit&) = delete;
    StreamSyncOnExit& operator=(const StreamSyncOnExit&) = delete;

    void arm() noexcept { armed_ = true; }
    void disarm() noexcept { armed_ = false; }
    [[nodiscard]] bool& armed_flag() noexcept { return armed_; }

  private:
    cudaStream_t stream_ = nullptr;
    bool armed_ = false;
};

[[nodiscard]] std::vector<std::pair<int, int>> compute_layer_segments(int num_layers,
                                                                      uint32_t requested_segments) {
    const int segs = std::max(
        1, std::min(num_layers, static_cast<int>(std::max<uint32_t>(1U, requested_segments))));
    std::vector<std::pair<int, int>> out;
    out.reserve(static_cast<size_t>(segs));
    const int base = num_layers / segs;
    const int rem = num_layers % segs;
    int cur = 0;
    for (int s = 0; s < segs; ++s) {
        const int len = base + ((s < rem) ? 1 : 0);
        out.emplace_back(cur, cur + len);
        cur += len;
    }
    return out;
}

[[nodiscard]] warp_status_t wait_pace_stream(cudaStream_t stream,
                                             const std::atomic<uint32_t>* pipe_b_pending) noexcept {
    // Busy-poll stream completion directly when pace_depth == 0 (avoiding per-segment
    // cudaEventRecord commands in the GPU pushbuffer), yielding to blocking sync as soon as
    // Pipeline B arrives so libcuda's context lock stays uncontended for P0-Ultra launches.
    for (;;) {
        if (pipe_b_pending != nullptr && pipe_b_pending->load(std::memory_order_acquire) > 0U) {
            return cuda_to_warp(cudaStreamSynchronize(stream));
        }
        const cudaError_t q = cudaStreamQuery(stream);
        if (q == cudaSuccess) {
            return WARP_OK;
        }
        if (q != cudaErrorNotReady) {
            return cuda_to_warp(q);
        }
        __builtin_ia32_pause();
    }
}

[[nodiscard]] warp_status_t wait_pace_event(cudaEvent_t ev,
                                            const std::atomic<uint32_t>* pipe_b_pending) noexcept {
    // Busy-poll when Pipeline B is idle to avoid OS futex wakeup gaps between sub-millisecond
    // segments, but yield to blocking sync immediately once Pipeline B arrives so libcuda's
    // context lock stays uncontended for P0-Ultra launches.
    for (;;) {
        if (pipe_b_pending != nullptr && pipe_b_pending->load(std::memory_order_acquire) > 0U) {
            return cuda_to_warp(cudaEventSynchronize(ev));
        }
        const cudaError_t q = cudaEventQuery(ev);
        if (q == cudaSuccess) {
            return WARP_OK;
        }
        if (q != cudaErrorNotReady) {
            return cuda_to_warp(q);
        }
        __builtin_ia32_pause();
    }
}

[[nodiscard]] StepEvent make_grammar_error_event(uint64_t request_id,
                                                 sampling::ReasoningPhase phase) noexcept {
    StepEvent ev{};
    ev.request_id = request_id;
    ev.token_id = -1;
    ev.logprob = -std::numeric_limits<float>::infinity();
    ev.phase = phase;
    ev.is_finished = true;
    ev.is_forced = false;
    ev.status = WARP_ERR_GRAMMAR;
    ev.grammar_mutated = true;
    ev.finish_reason = WARP_FINISH_ERROR;
    return ev;
}

[[nodiscard]] StepEvent make_terminal_step_event(uint64_t request_id,
                                                 sampling::ReasoningPhase phase,
                                                 warp_finish_reason_t reason) noexcept {
    StepEvent ev{};
    ev.request_id = request_id;
    ev.token_id = -1;
    ev.logprob = 0.0F;
    ev.phase = phase;
    ev.is_finished = true;
    ev.is_forced = false;
    ev.status = WARP_OK;
    ev.finish_reason = reason;
    return ev;
}

[[nodiscard]] speculative::SuffixDrafterConfig
build_suffix_drafter_config(const PipeAModelBackend& backend, const SchedulerConfig& cfg) {
    speculative::SuffixDrafterConfig s{};
    s.max_seq_slots = std::max(1, cfg.max_batch);
    s.max_spec_tokens = speculative::kMaxSpecDraftTokens;
    const BackendMediaInfo media = backend.media_info();
    s.ignored_token_ranges.assign(media.ignored_token_ranges.begin(),
                                  media.ignored_token_ranges.begin() +
                                      static_cast<std::ptrdiff_t>(media.ignored_token_range_count));
    return s;
}

[[nodiscard]] speculative::DraftPolicyConfig
build_draft_policy_config(PipeAModelBackend& backend, const SchedulerConfig& cfg) noexcept {
    speculative::DraftPolicyConfig p{};
    p.mode = cfg.speculative;
    p.max_seq_slots = std::max(1, cfg.max_batch);
    p.max_draft_tokens = speculative::kMaxSpecDraftTokens;
    p.is_hybrid_elastic =
        cfg.is_hybrid_elastic || !backend.attn_geometry().supports_full_resident_graphs;
    const speculative::NeuralDrafter* drafter = backend.neural_drafter();
    p.has_neural_drafter = (drafter != nullptr && drafter->is_ready());
    p.neural_cost_model = (drafter != nullptr) ? drafter->cost_model()
                                               : speculative::DraftCostModel::AutoregressiveLinear;
    p.suffix_override_min_len =
        (p.neural_cost_model == speculative::DraftCostModel::FixedBlock) ? 4 : 0;
    return p;
}

class SpecStepRollbackGuard {
  public:
    SpecStepRollbackGuard(SchedulerCore& core, const DecodePlan& plan) noexcept
        : core_(core), plan_(plan) {}
    ~SpecStepRollbackGuard() noexcept {
        if (armed_) {
            core_.rollback_speculative_decode_step(plan_);
        }
    }

    SpecStepRollbackGuard(const SpecStepRollbackGuard&) = delete;
    SpecStepRollbackGuard& operator=(const SpecStepRollbackGuard&) = delete;

    void disarm() noexcept { armed_ = false; }

  private:
    SchedulerCore& core_;
    const DecodePlan& plan_;
    bool armed_ = true;
};

class MediaReleaseGuard {
  public:
    MediaReleaseGuard(PipeAModelBackend& backend, uint64_t request_id,
                      bool& has_backend_media) noexcept
        : backend_(backend), request_id_(request_id), has_backend_media_(has_backend_media) {}
    ~MediaReleaseGuard() noexcept {
        if (armed_) {
            release_now();
        }
    }

    MediaReleaseGuard(const MediaReleaseGuard&) = delete;
    MediaReleaseGuard& operator=(const MediaReleaseGuard&) = delete;

    void disarm() noexcept { armed_ = false; }

    void release_now() noexcept {
        if (has_backend_media_) {
            backend_.release_request_media(request_id_);
            has_backend_media_ = false;
        }
        armed_ = false;
    }

  private:
    PipeAModelBackend& backend_;
    uint64_t request_id_ = 0ULL;
    bool& has_backend_media_;
    bool armed_ = true;
};

class ScopedBoolFlag {
  public:
    explicit ScopedBoolFlag(bool& flag) noexcept : flag_(flag) { flag_ = true; }
    ~ScopedBoolFlag() noexcept { flag_ = false; }

    ScopedBoolFlag(const ScopedBoolFlag&) = delete;
    ScopedBoolFlag& operator=(const ScopedBoolFlag&) = delete;

    void release() noexcept { flag_ = false; }

  private:
    bool& flag_;
};

[[nodiscard]] warp_status_t
validate_media_span_capabilities(std::span<const MediaSpanDesc> spans,
                                 const VisionCapabilities& vis_caps,
                                 const AudioCapabilities& aud_caps) noexcept {
    for (const MediaSpanDesc& span : spans) {
        if (span.kind == static_cast<uint32_t>(WARP_MEDIA_IMAGE_RGB8)) {
            if (!vis_caps.supported) {
                return WARP_ERR_UNSUPPORTED;
            }
        } else if (span.kind == static_cast<uint32_t>(WARP_MEDIA_AUDIO_PCM16K)) {
            if (!aud_caps.supported) {
                return WARP_ERR_UNSUPPORTED;
            }
        } else {
            return WARP_ERR_UNSUPPORTED;
        }
    }
    return WARP_OK;
}

[[nodiscard]] bool validate_forced_score_media_spans(std::span<const MediaSpanDesc> spans,
                                                     int total_tokens, int chunk_size,
                                                     bool vision_is_causal) noexcept {
    int64_t prev_end = 0;
    for (const MediaSpanDesc& span : spans) {
        if (span.token_offset < 0 || span.token_count <= 0 ||
            (is_bidir_media_span(span, vision_is_causal) && span.token_count > chunk_size)) {
            return false;
        }
        const auto s = static_cast<int64_t>(span.token_offset);
        const int64_t e = s + static_cast<int64_t>(span.token_count);
        if (e > static_cast<int64_t>(total_tokens) || s < prev_end) {
            return false;
        }
        prev_end = e;
    }
    return true;
}

} // namespace

Result<std::unique_ptr<PipeAEngineFacade>>
SchedulerPipeA::create(std::unique_ptr<PipeAModelBackend> backend, const SchedulerConfig& config,
                       const RunnerTraceHooks* trace_hooks) {
    if (!backend) {
        return Result<std::unique_ptr<PipeAEngineFacade>>::failure(
            "SchedulerPipeA::create requires a non-null PipeAModelBackend");
    }
    if (config.max_batch <= 0 || config.max_context_tokens <= 0 || config.max_chunk_tokens <= 0 ||
        config.eval_lm_head_micro_batch <= 0) {
        return Result<std::unique_ptr<PipeAEngineFacade>>::failure(
            "SchedulerPipeA::create received invalid SchedulerConfig dimensions");
    }

    SchedulerConfig effective = config;
    if (!backend->attn_geometry().supports_full_resident_graphs) {
        effective.enable_cuda_graphs = false;
    }

    const PrefixCacheConfig cache_cfg = build_prefix_cache_config(*backend, effective);
    auto engine = std::make_unique<SchedulerPipeA>(PrivateTag{}, std::move(backend), effective,
                                                   cache_cfg, trace_hooks);
    if (const warp_status_t st = engine->init_gpu_resources(); st != WARP_OK) {
        return Result<std::unique_ptr<PipeAEngineFacade>>::failure(
            "SchedulerPipeA failed to initialize GPU staging and stream resources (status=" +
            std::to_string(static_cast<int>(st)) + ")");
    }
    return Result<std::unique_ptr<PipeAEngineFacade>>::success(std::move(engine));
}

SchedulerPipeA::SchedulerPipeA(PrivateTag, std::unique_ptr<PipeAModelBackend> backend,
                               const SchedulerConfig& effective_config,
                               const PrefixCacheConfig& cache_cfg,
                               const RunnerTraceHooks* trace_hooks)
    : backend_(std::move(backend)), config_(effective_config), trace_hooks_(trace_hooks),
      prefix_cache_(cache_cfg, backend_->runtime_refs().swa_kv_arena,
                    backend_->runtime_refs().global_kv_arena),
      core_(config_, prefix_cache_, *backend_->runtime_refs().graphs_budget),
      slot_rt_(static_cast<size_t>(config_.max_batch)),
      suffix_drafter_(std::make_unique<speculative::SuffixDrafter>(
          build_suffix_drafter_config(*backend_, config_))),
      draft_policy_(build_draft_policy_config(*backend_, config_)) {}

SchedulerPipeA::~SchedulerPipeA() noexcept {
    invalidate_graphs();
    release_spec_resources();
    if (backend_) {
        for (size_t i = 0U; i < slot_rt_.size(); ++i) {
            SlotRuntime& rt = slot_rt_[i];
            if (rt.has_backend_media) {
                backend_->release_request_media(rt.request_id);
                rt.has_backend_media = false;
            }
            if (rt.backend_slot_allocated) {
                if (RecurrentPrefixHooks* const hooks = backend_->recurrent_prefix_hooks();
                    hooks != nullptr) {
                    hooks->on_slot_released(i, rt.request_id);
                }
                rt.backend_slot_allocated = false;
            }
        }
    }

    if (mask_ready_event_ != nullptr) {
        (void)cudaEventDestroy(mask_ready_event_);
        mask_ready_event_ = nullptr;
    }
    for (cudaEvent_t& ev : pace_events_) {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    if (mask_stream_registered_ && backend_) {
        (void)backend_->runtime_refs().quiescer->unregister_stream(
            reinterpret_cast<VmmStreamHandle>(mask_copy_stream_));
        mask_stream_registered_ = false;
    }
    if (mask_copy_stream_ != nullptr) {
        if (streams_from_green_ctx_ && backend_ &&
            backend_->runtime_refs().green_ctx_partition != nullptr) {
            (void)backend_->runtime_refs().green_ctx_partition->destroy_stream(
                reinterpret_cast<VmmStreamHandle>(mask_copy_stream_));
        } else {
            (void)cudaStreamDestroy(mask_copy_stream_);
        }
        mask_copy_stream_ = nullptr;
    }
    if (stream_registered_ && backend_) {
        (void)backend_->runtime_refs().quiescer->unregister_stream(
            reinterpret_cast<VmmStreamHandle>(stream_));
        stream_registered_ = false;
    }
    if (stream_ != nullptr) {
        if (streams_from_green_ctx_ && backend_ &&
            backend_->runtime_refs().green_ctx_partition != nullptr) {
            (void)backend_->runtime_refs().green_ctx_partition->destroy_stream(
                reinterpret_cast<VmmStreamHandle>(stream_));
        } else {
            (void)cudaStreamDestroy(stream_);
        }
        stream_ = nullptr;
    }
}

void SchedulerPipeA::invalidate_graphs() noexcept {
    if (mask_copy_stream_ != nullptr) {
        (void)cudaStreamSynchronize(mask_copy_stream_);
    }
    if (stream_ != nullptr) {
        (void)cudaStreamSynchronize(stream_);
    }
    for (auto& [bucket, entry] : captured_graphs_) {
        for (cudaGraphExec_t exec : entry.segments) {
            if (exec != nullptr) {
                (void)cudaGraphExecDestroy(exec);
            }
        }
        core_.release_captured_graph(bucket);
    }
    captured_graphs_.clear();
    graphs_captured_segmented_ = false;
    core_.clear_captured_graphs();
    if (backend_) {
        backend_->invalidate_graphs();
    }
}

void SchedulerPipeA::set_preempt_config(PreemptConfig cfg) noexcept {
    const bool prev_segmented = use_segmented_decode_graphs();
    const uint32_t prev_segments = preempt_cfg_.decode_graph_segments;
    const bool prev_has_pending = (preempt_cfg_.pipe_b_pending != nullptr);
    const std::atomic<uint32_t>* prev_active = preempt_cfg_.pipe_b_active_models;
    preempt_cfg_ = std::move(cfg);
    const bool graphs_changed = (use_segmented_decode_graphs() != prev_segmented) ||
                                (preempt_cfg_.decode_graph_segments != prev_segments) ||
                                ((preempt_cfg_.pipe_b_pending != nullptr) != prev_has_pending) ||
                                (preempt_cfg_.pipe_b_active_models != prev_active);
    if (graphs_changed) {
        invalidate_graphs();
    }
}

bool SchedulerPipeA::cooperative_preempt_enabled() const noexcept {
    if (preempt_cfg_.pipe_b_pending == nullptr || streams_from_green_ctx_ ||
        backend_->attn_geometry().num_transformer_layers <= 1) {
        return false;
    }
    return preempt_cfg_.pipe_b_active_models == nullptr ||
           preempt_cfg_.pipe_b_active_models->load(std::memory_order_acquire) > 0U;
}

bool SchedulerPipeA::use_segmented_decode_graphs() const noexcept {
    return cooperative_preempt_enabled() &&
           preempt_cfg_.decode_mode == PreemptDecodeMode::SegmentedGraph &&
           preempt_cfg_.decode_graph_segments > 1U;
}

warp_status_t SchedulerPipeA::maybe_yield_for_pipe_b(StreamQuiescer::ExecutionGuard& exec_guard,
                                                     bool& sync_armed) {
    if (preempt_cfg_.pipe_b_pending == nullptr ||
        preempt_cfg_.pipe_b_pending->load(std::memory_order_acquire) == 0U) {
        return WARP_OK;
    }
    // Never execute safe-point arena mutations mid-step (could retract VA_MoE or park a model
    // mid-forward); if a safepoint is pending, finish the current step promptly instead of waiting.
    if (preempt_cfg_.safe_point_pending != nullptr &&
        preempt_cfg_.safe_point_pending->load(std::memory_order_acquire)) {
        return WARP_OK;
    }

    if (sync_armed) {
        const cudaError_t sync_err = cudaStreamSynchronize(stream_);
        sync_armed = false;
        if (sync_err != cudaSuccess) {
            return cuda_to_warp(sync_err);
        }
    }

    // Release ExecutionGuard so StreamQuiescer (e.g., Pipeline B EncoderRegion borrow) never
    // stalls behind a yielded Pipeline A step, then wait until Pipeline B drains or a safepoint
    // arrives.
    exec_guard = StreamQuiescer::ExecutionGuard{};
    if (preempt_cfg_.preempt_yields_out != nullptr) {
        preempt_cfg_.preempt_yields_out->fetch_add(1ULL, std::memory_order_relaxed);
    }

    constexpr auto kMaxYieldWait = std::chrono::microseconds(4000);
    const auto deadline = std::chrono::steady_clock::now() + kMaxYieldWait;
    const auto should_wake = [&]() noexcept {
        return preempt_cfg_.pipe_b_pending->load(std::memory_order_acquire) == 0U ||
               (preempt_cfg_.safe_point_pending != nullptr &&
                preempt_cfg_.safe_point_pending->load(std::memory_order_acquire));
    };

    if (preempt_cfg_.yield_mu != nullptr && preempt_cfg_.yield_cv != nullptr) {
        std::unique_lock<std::mutex> lk(*preempt_cfg_.yield_mu);
        (void)preempt_cfg_.yield_cv->wait_until(lk, deadline, should_wake);
    } else {
        constexpr auto kPollStep = std::chrono::microseconds(25);
        while (!should_wake() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(kPollStep);
        }
    }

    exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
    return WARP_OK;
}

warp_status_t SchedulerPipeA::launch_prefill_forward(const PrefillRunArgs& args, uint16_t* norm_out,
                                                     bool compute_all_norm_rows,
                                                     StreamQuiescer::ExecutionGuard& exec_guard,
                                                     bool& sync_armed) {
    if (!cooperative_preempt_enabled() ||
        preempt_cfg_.decode_mode == PreemptDecodeMode::MonolithicGraph) {
        return backend_->forward_prefill_chunk(args, norm_out, compute_all_norm_rows, stream_);
    }

    const int num_layers = backend_->attn_geometry().num_transformer_layers;
    const uint32_t pace_depth = preempt_cfg_.pace_depth;
    for (int l = 0; l < num_layers; ++l) {
        if (l > 0) {
            if (pace_depth == 0U) {
                if (const warp_status_t st = wait_pace_stream(stream_, preempt_cfg_.pipe_b_pending);
                    st != WARP_OK) {
                    return st;
                }
                sync_armed = false;
            } else if (l >= 2) {
                if (const warp_status_t st =
                        wait_pace_event(pace_events_[static_cast<size_t>((l - 2) & 1)],
                                        preempt_cfg_.pipe_b_pending);
                    st != WARP_OK) {
                    return st;
                }
            }
        }
        if (const warp_status_t st = maybe_yield_for_pipe_b(exec_guard, sync_armed);
            st != WARP_OK) {
            return st;
        }
        sync_armed = true;
        PrefillRunArgs seg_args = args;
        seg_args.layer_range = LayerRangeSpec{
            .layer_begin = l,
            .layer_end = l + 1,
            .run_embed = (l == 0),
            .run_final_norm = (l + 1 == num_layers),
        };
        if (const warp_status_t st =
                backend_->forward_prefill_chunk(seg_args, norm_out, compute_all_norm_rows, stream_);
            st != WARP_OK) {
            return st;
        }
        if (pace_depth > 0U && l + 1 < num_layers) {
            if (const cudaError_t err =
                    cudaEventRecord(pace_events_[static_cast<size_t>(l & 1)], stream_);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }
    }
    return WARP_OK;
}

warp_status_t SchedulerPipeA::launch_decode_forward(const DecodeRunArgs& eager_args,
                                                    bool& launch_graph_inout, int bucket_rows,
                                                    StreamQuiescer::ExecutionGuard& exec_guard,
                                                    bool& sync_armed) {
    if (launch_graph_inout && cooperative_preempt_enabled() &&
        preempt_cfg_.decode_mode == PreemptDecodeMode::AdaptiveEager &&
        preempt_cfg_.pipe_b_pending->load(std::memory_order_acquire) > 0U) {
        launch_graph_inout = false;
    }

    const uint32_t pace_depth = preempt_cfg_.pace_depth;

    if (launch_graph_inout) {
        const CapturedDecodeBucket& bucket = captured_graphs_.at(bucket_rows);
        if (bucket.segments.size() == 1U) {
            sync_armed = true;
            if (const cudaError_t err = cudaGraphLaunch(bucket.segments[0], stream_);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            return WARP_OK;
        }
        for (size_t s = 0U; s < bucket.segments.size(); ++s) {
            if (s > 0U) {
                if (pace_depth == 0U) {
                    if (const warp_status_t st =
                            wait_pace_stream(stream_, preempt_cfg_.pipe_b_pending);
                        st != WARP_OK) {
                        return st;
                    }
                    sync_armed = false;
                } else if (s >= 2U) {
                    if (const warp_status_t st = wait_pace_event(pace_events_[(s - 2U) & 1U],
                                                                 preempt_cfg_.pipe_b_pending);
                        st != WARP_OK) {
                        return st;
                    }
                }
            }
            if (const warp_status_t st = maybe_yield_for_pipe_b(exec_guard, sync_armed);
                st != WARP_OK) {
                return st;
            }
            sync_armed = true;
            if (const cudaError_t err = cudaGraphLaunch(bucket.segments[s], stream_);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            if (pace_depth > 0U && s + 1U < bucket.segments.size()) {
                if (const cudaError_t err = cudaEventRecord(pace_events_[s & 1U], stream_);
                    err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
            }
        }
        return WARP_OK;
    }

    if (const warp_status_t st =
            backend_->prepare_for_capture(eager_args.total_rows, eager_args.max_kv_len, stream_);
        st != WARP_OK) {
        return st;
    }

    float* const d_logits = backend_->output_buffers().d_decode_logits;
    if (cooperative_preempt_enabled() &&
        preempt_cfg_.decode_mode != PreemptDecodeMode::MonolithicGraph) {
        const BackendAttnGeometry geom = backend_->attn_geometry();
        const auto ranges =
            compute_layer_segments(geom.num_transformer_layers,
                                   std::max<uint32_t>(2U, preempt_cfg_.decode_graph_segments));
        const bool slice_lm_head = (geom.lm_head_vocab_slices > 1);
        for (size_t s = 0U; s < ranges.size(); ++s) {
            if (s > 0U) {
                if (pace_depth == 0U) {
                    if (const warp_status_t st =
                            wait_pace_stream(stream_, preempt_cfg_.pipe_b_pending);
                        st != WARP_OK) {
                        return st;
                    }
                    sync_armed = false;
                } else if (s >= 2U) {
                    if (const warp_status_t st = wait_pace_event(pace_events_[(s - 2U) & 1U],
                                                                 preempt_cfg_.pipe_b_pending);
                        st != WARP_OK) {
                        return st;
                    }
                }
            }
            if (const warp_status_t st = maybe_yield_for_pipe_b(exec_guard, sync_armed);
                st != WARP_OK) {
                return st;
            }
            sync_armed = true;
            const PdlScope pdl_scope;
            DecodeRunArgs seg_args = eager_args;
            seg_args.layer_range = LayerRangeSpec{
                .layer_begin = ranges[s].first,
                .layer_end = ranges[s].second,
                .run_embed = (s == 0U),
                .run_final_norm = (s + 1U == ranges.size()),
            };
            if (const warp_status_t st = backend_->forward_decode_batch(
                    seg_args, slice_lm_head ? nullptr : d_logits, stream_);
                st != WARP_OK) {
                return st;
            }
            if (pace_depth > 0U && (s + 1U < ranges.size() || slice_lm_head)) {
                if (const cudaError_t err = cudaEventRecord(pace_events_[s & 1U], stream_);
                    err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
            }
        }
        if (slice_lm_head) {
            if (pace_depth == 0U) {
                if (const warp_status_t st = wait_pace_stream(stream_, preempt_cfg_.pipe_b_pending);
                    st != WARP_OK) {
                    return st;
                }
                sync_armed = false;
            }
            return launch_lm_head_forward(nullptr, eager_args.total_rows, d_logits, exec_guard,
                                          sync_armed);
        }
        return WARP_OK;
    }

    sync_armed = true;
    const PdlScope pdl_scope;
    return backend_->forward_decode_batch(eager_args, d_logits, stream_);
}

warp_status_t SchedulerPipeA::launch_lm_head_forward(const uint16_t* d_norm_bf16, int64_t rows,
                                                     float* d_logits_out,
                                                     StreamQuiescer::ExecutionGuard& exec_guard,
                                                     bool& sync_armed) {
    const int lm_slices = backend_->attn_geometry().lm_head_vocab_slices;
    if (!cooperative_preempt_enabled() ||
        preempt_cfg_.decode_mode == PreemptDecodeMode::MonolithicGraph || lm_slices <= 1) {
        sync_armed = true;
        return backend_->forward_lm_head_rows(d_norm_bf16, rows, d_logits_out, stream_);
    }

    const uint32_t pace_depth = preempt_cfg_.pace_depth;
    for (int c = 0; c < lm_slices; ++c) {
        if (c > 0) {
            if (pace_depth == 0U) {
                if (const warp_status_t st = wait_pace_stream(stream_, preempt_cfg_.pipe_b_pending);
                    st != WARP_OK) {
                    return st;
                }
                sync_armed = false;
            } else if (c >= 2) {
                if (const warp_status_t st =
                        wait_pace_event(pace_events_[static_cast<size_t>((c - 2) & 1)],
                                        preempt_cfg_.pipe_b_pending);
                    st != WARP_OK) {
                    return st;
                }
            }
        }
        if (const warp_status_t st = maybe_yield_for_pipe_b(exec_guard, sync_armed);
            st != WARP_OK) {
            return st;
        }
        sync_armed = true;
        if (const warp_status_t st =
                backend_->forward_lm_head_rows_slice(d_norm_bf16, rows, c, d_logits_out, stream_);
            st != WARP_OK) {
            return st;
        }
        if (pace_depth > 0U && c + 1 < lm_slices) {
            if (const cudaError_t err =
                    cudaEventRecord(pace_events_[static_cast<size_t>(c & 1)], stream_);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }
    }
    return WARP_OK;
}

void SchedulerPipeA::release_spec_resources() noexcept {
    if (mask_copy_stream_ != nullptr) {
        (void)cudaStreamSynchronize(mask_copy_stream_);
    }
    if (stream_ != nullptr) {
        (void)cudaStreamSynchronize(stream_);
    }
    spec_device_buf_.reset();
    spec_draft_logits_buf_.reset();
    spec_host_buf_.reset();
    d_slot_last_x_norm_ = nullptr;
    d_decode_x_norm_buf_ = nullptr;
    d_spec_row_params_ = nullptr;
    d_spec_results_ = nullptr;
    d_spec_bitmasks_ = nullptr;
    spec_host_params_off_ = 0U;
    spec_host_results_off_ = 0U;
    spec_host_bitmasks_off_ = 0U;
    spec_alloc_max_batch_ = 0;
    spec_alloc_max_rows_ = 0;
    spec_alloc_has_xnorm_ = false;
    for (SlotRuntime& rt : slot_rt_) {
        rt.has_last_x_norm = false;
    }
}

warp_status_t SchedulerPipeA::ensure_spec_resources() {
    const speculative::NeuralDrafter* const drafter = backend_->neural_drafter();
    const bool need_xnorm = (drafter != nullptr && drafter->requires_target_x_norm());
    if (spec_device_buf_.data != nullptr && spec_host_buf_.data != nullptr &&
        spec_alloc_max_batch_ == config_.max_batch && spec_alloc_max_rows_ == max_bucket_rows_ &&
        spec_alloc_has_xnorm_ == need_xnorm) {
        return WARP_OK;
    }

    release_spec_resources();

    const int hidden_size = backend_->model_info().hidden_size;
    if (hidden_size <= 0 || config_.max_batch <= 0 || max_bucket_rows_ <= 0 ||
        mask_stride_bytes_ == 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    size_t dev_cursor = 0U;
    auto push_field = [](size_t& cur, size_t bytes, size_t& out_off) noexcept -> bool {
        if (!align_up_size(cur, kStageFieldAlign, out_off)) {
            return false;
        }
        return checked_add(out_off, std::max<size_t>(1U, bytes), cur);
    };

    const size_t params_bytes =
        static_cast<size_t>(max_bucket_rows_) * sizeof(sampling::SpecVerifyRowParams);
    const size_t results_bytes =
        static_cast<size_t>(max_bucket_rows_) * sizeof(sampling::SpecVerifyRowOutput);
    size_t masks_bytes = 0U;
    if (!checked_mul(static_cast<size_t>(max_bucket_rows_), mask_stride_bytes_, masks_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    size_t dev_params_off = 0U;
    size_t dev_results_off = 0U;
    size_t dev_masks_off = 0U;
    size_t dev_slot_xnorm_off = 0U;
    size_t dev_dec_xnorm_off = 0U;
    size_t dev_total_bytes = 0U;

    const size_t slot_xnorm_bytes = static_cast<size_t>(config_.max_batch) *
                                    static_cast<size_t>(hidden_size) * sizeof(uint16_t);
    const size_t dec_xnorm_bytes =
        static_cast<size_t>(max_bucket_rows_) * static_cast<size_t>(hidden_size) * sizeof(uint16_t);

    bool ok = push_field(dev_cursor, params_bytes, dev_params_off) &&
              push_field(dev_cursor, results_bytes, dev_results_off) &&
              push_field(dev_cursor, masks_bytes, dev_masks_off);
    if (ok && need_xnorm) {
        ok = push_field(dev_cursor, slot_xnorm_bytes, dev_slot_xnorm_off) &&
             push_field(dev_cursor, dec_xnorm_bytes, dev_dec_xnorm_off);
    }
    if (!ok || !align_up_size(dev_cursor, kStageFieldAlign, dev_total_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    size_t host_cursor = 0U;
    size_t host_params_off = 0U;
    size_t host_results_off = 0U;
    size_t host_masks_off = 0U;
    size_t host_total_bytes = 0U;
    if (!push_field(host_cursor, params_bytes, host_params_off) ||
        !push_field(host_cursor, results_bytes, host_results_off) ||
        !push_field(host_cursor, masks_bytes, host_masks_off) ||
        !align_up_size(host_cursor, kStageFieldAlign, host_total_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    SpecDeviceBuffer new_dev;
    void* raw_dev = nullptr;
    if (const cudaError_t err = cudaMalloc(&raw_dev, dev_total_bytes); err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    new_dev.data = static_cast<std::byte*>(raw_dev);
    new_dev.bytes = dev_total_bytes;

    SpecPinnedBuffer new_host;
    void* raw_host = nullptr;
    if (const cudaError_t err = cudaHostAlloc(&raw_host, host_total_bytes, cudaHostAllocPortable);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    new_host.data = static_cast<std::byte*>(raw_host);
    new_host.bytes = host_total_bytes;

    std::memset(new_host.data, 0, host_total_bytes);
    std::memset(new_host.data + host_masks_off, 0xFF, masks_bytes);

    if (const cudaError_t err = cudaMemsetAsync(new_dev.data, 0, dev_total_bytes, stream_);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err =
            cudaMemsetAsync(new_dev.data + dev_masks_off, 0xFF, masks_bytes, stream_);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaStreamSynchronize(stream_); err != cudaSuccess) {
        return cuda_to_warp(err);
    }

    spec_device_buf_ = std::move(new_dev);
    spec_host_buf_ = std::move(new_host);
    d_spec_row_params_ =
        reinterpret_cast<sampling::SpecVerifyRowParams*>(spec_device_buf_.data + dev_params_off);
    d_spec_results_ =
        reinterpret_cast<sampling::SpecVerifyRowOutput*>(spec_device_buf_.data + dev_results_off);
    d_spec_bitmasks_ = spec_device_buf_.data + dev_masks_off;
    d_slot_last_x_norm_ =
        need_xnorm ? reinterpret_cast<uint16_t*>(spec_device_buf_.data + dev_slot_xnorm_off)
                   : nullptr;
    d_decode_x_norm_buf_ =
        need_xnorm ? reinterpret_cast<uint16_t*>(spec_device_buf_.data + dev_dec_xnorm_off)
                   : nullptr;
    spec_host_params_off_ = host_params_off;
    spec_host_results_off_ = host_results_off;
    spec_host_bitmasks_off_ = host_masks_off;
    spec_alloc_max_batch_ = config_.max_batch;
    spec_alloc_max_rows_ = max_bucket_rows_;
    spec_alloc_has_xnorm_ = need_xnorm;
    return WARP_OK;
}

warp_status_t SchedulerPipeA::ensure_spec_draft_logits_buffer(int rows) {
    const int vocab_size = backend_->model_info().vocab_size;
    if (rows <= 0 || vocab_size <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    size_t elems = 0U;
    size_t bytes = 0U;
    if (!checked_mul(static_cast<size_t>(rows), static_cast<size_t>(vocab_size), elems) ||
        !checked_mul(elems, sizeof(float), bytes)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (spec_draft_logits_buf_.data != nullptr && spec_draft_logits_buf_.bytes >= bytes) {
        return WARP_OK;
    }

    SpecDeviceBuffer new_buf;
    void* raw = nullptr;
    if (const cudaError_t err = cudaMalloc(&raw, bytes); err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    new_buf.data = static_cast<std::byte*>(raw);
    new_buf.bytes = bytes;
    if (const cudaError_t err = cudaMemsetAsync(new_buf.data, 0, bytes, stream_);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaStreamSynchronize(stream_); err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    spec_draft_logits_buf_ = std::move(new_buf);
    return WARP_OK;
}

void SchedulerPipeA::sync_speculative_state_after_reconfigure() {
    const speculative::NeuralDrafter* const drafter = backend_->neural_drafter();
    const bool need_xnorm = (drafter != nullptr && drafter->requires_target_x_norm());
    if (active_speculative_mode() == WARP_SPECULATIVE_DISABLED) {
        release_spec_resources();
    } else if (spec_device_buf_.data != nullptr &&
               (spec_alloc_max_batch_ != config_.max_batch ||
                spec_alloc_max_rows_ != max_bucket_rows_ || spec_alloc_has_xnorm_ != need_xnorm)) {
        release_spec_resources();
    }
    suffix_drafter_ = std::make_unique<speculative::SuffixDrafter>(
        build_suffix_drafter_config(*backend_, config_));
    (void)draft_policy_.reconfigure(build_draft_policy_config(*backend_, config_));
}

void SchedulerPipeA::release_dynamic_resources() noexcept {
    if (mask_copy_stream_ != nullptr) {
        (void)cudaStreamSynchronize(mask_copy_stream_);
    }
    if (stream_ != nullptr) {
        (void)cudaStreamSynchronize(stream_);
    }
    stage_scratch_.reset();
    bitmasks_scratch_.reset();
    sampling_results_scratch_.reset();
    sampling_scratch_.reset();
    forced_targets_scratch_.reset();
    forced_outputs_scratch_.reset();
    d_stage_base_ = nullptr;
    d_bitmasks_ = nullptr;
    d_sampling_results_ = nullptr;
    d_sampling_scratch_ = nullptr;
    d_sampling_scratch_bytes_ = 0U;
    d_forced_targets_ = nullptr;
    d_forced_outputs_ = nullptr;
    host_stage_.reset();
    host_results_.reset();
    host_bitmasks_.reset();
}

warp_status_t SchedulerPipeA::alloc_dynamic_resources(const SchedulerConfig& cfg) {
    DynamicLayout dyn{};
    if (const warp_status_t st = compute_dynamic_layout(*backend_, cfg, dyn); st != WARP_OK) {
        return st;
    }

    ScratchArena& scratch = *backend_->runtime_refs().scratch_arena;
    if (dyn.total_persistent_bytes > scratch.persistent_free_bytes()) {
        return WARP_REFUSED_CAPACITY;
    }

    // Allocate into local RAII temporaries so any failure leaks zero persistent/pinned bytes.
    ScopedPersistentScratch new_stage_scratch;
    ScopedPersistentScratch new_bitmasks_scratch;
    ScopedPersistentScratch new_sampling_results_scratch;
    ScopedPersistentScratch new_sampling_scratch;
    ScopedPersistentScratch new_forced_targets_scratch;
    ScopedPersistentScratch new_forced_outputs_scratch;
    std::byte* new_d_stage_base = nullptr;
    std::byte* new_d_bitmasks = nullptr;
    sampling::SamplingTokenResult* new_d_sampling_results = nullptr;
    void* new_d_sampling_scratch = nullptr;
    int32_t* new_d_forced_targets = nullptr;
    sampling::ForcedScoreRowOutput* new_d_forced_outputs = nullptr;

    if (const warp_status_t st = alloc_persistent_typed(scratch, dyn.stage_total_bytes,
                                                        new_stage_scratch, new_d_stage_base);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_persistent_typed(scratch, dyn.total_mask_bytes,
                                                        new_bitmasks_scratch, new_d_bitmasks);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_persistent_typed(
            scratch, dyn.res_bytes, new_sampling_results_scratch, new_d_sampling_results);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_persistent_typed(
            scratch, dyn.sampling_scratch_bytes, new_sampling_scratch, new_d_sampling_scratch);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_persistent_typed(
            scratch, dyn.forced_targets_bytes, new_forced_targets_scratch, new_d_forced_targets);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_persistent_typed(
            scratch, dyn.forced_outputs_bytes, new_forced_outputs_scratch, new_d_forced_outputs);
        st != WARP_OK) {
        return st;
    }

    PinnedHostMemory& pinned_mgr = PinnedHostMemory::global();
    auto stg = pinned_mgr.reserve_unregistered(dyn.stage_total_bytes);
    if (!stg.ok()) {
        return stg.status;
    }
    if (auto pin = stg.block->pin_with_cuda(HostRegisterMode::Portable); !pin.ok()) {
        return WARP_ERR_CUDA;
    }

    auto rbuf = pinned_mgr.reserve_unregistered(dyn.res_bytes);
    if (!rbuf.ok()) {
        return rbuf.status;
    }
    if (auto pin = rbuf.block->pin_with_cuda(HostRegisterMode::Portable); !pin.ok()) {
        return WARP_ERR_CUDA;
    }

    auto hmask = pinned_mgr.reserve_unregistered(dyn.total_mask_bytes);
    if (!hmask.ok()) {
        return hmask.status;
    }
    if (auto pin = hmask.block->pin_with_cuda(HostRegisterMode::Portable); !pin.ok()) {
        return WARP_ERR_CUDA;
    }

    if (const cudaError_t err =
            cudaMemsetAsync(new_d_bitmasks, 0xFF, dyn.total_mask_bytes, stream_);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaStreamSynchronize(stream_); err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const warp_status_t st =
            backend_->prepare_for_capture(dyn.max_bucket_rows, cfg.max_context_tokens, stream_);
        st != WARP_OK) {
        return st;
    }

    max_bucket_rows_ = dyn.max_bucket_rows;
    max_meta_rows_ = dyn.max_meta_rows;
    max_bias_entries_ = dyn.max_bias_entries;
    max_swa_blocks_per_seq_ = dyn.max_swa_blocks_per_seq;
    max_global_blocks_per_seq_ = dyn.max_global_blocks_per_seq;
    swa_layer_stride_entries_ = dyn.swa_layer_stride_entries;
    global_layer_stride_entries_ = dyn.global_layer_stride_entries;
    mask_words_per_slot_ = dyn.mask_words_per_slot;
    mask_bytes_per_slot_ = dyn.mask_bytes_per_slot;
    mask_stride_bytes_ = dyn.mask_stride_bytes;
    stage_layout_ = StageLayout{
        .token_ids_off = dyn.token_ids_off,
        .positions_off = dyn.positions_off,
        .kv_lens_off = dyn.kv_lens_off,
        .row_to_seq_off = dyn.row_to_seq_off,
        .row_params_off = dyn.row_params_off,
        .bias_entries_off = dyn.bias_entries_off,
        .swa_tables_off = dyn.swa_tables_off,
        .global_tables_off = dyn.global_tables_off,
        .total_bytes = dyn.stage_total_bytes,
    };

    stage_scratch_ = std::move(new_stage_scratch);
    bitmasks_scratch_ = std::move(new_bitmasks_scratch);
    sampling_results_scratch_ = std::move(new_sampling_results_scratch);
    sampling_scratch_ = std::move(new_sampling_scratch);
    forced_targets_scratch_ = std::move(new_forced_targets_scratch);
    forced_outputs_scratch_ = std::move(new_forced_outputs_scratch);
    d_stage_base_ = new_d_stage_base;
    d_bitmasks_ = new_d_bitmasks;
    d_sampling_results_ = new_d_sampling_results;
    d_sampling_scratch_ = new_d_sampling_scratch;
    d_sampling_scratch_bytes_ = dyn.sampling_scratch_bytes;
    d_forced_targets_ = new_d_forced_targets;
    d_forced_outputs_ = new_d_forced_outputs;

    host_stage_ = std::move(*stg.block);
    std::memset(host_stage_.data(), 0, stage_layout_.total_bytes);
    fill_all_block_tables_guard();

    host_results_ = std::move(*rbuf.block);
    host_bitmasks_ = std::move(*hmask.block);
    std::memset(host_bitmasks_.data(), 0xFF, dyn.total_mask_bytes);
    return WARP_OK;
}

warp_status_t SchedulerPipeA::init_gpu_resources() {
    const BackendRuntimeRefs rt = backend_->runtime_refs();
    if (rt.green_ctx_partition != nullptr) {
        streams_from_green_ctx_ = true;
        auto main_s = rt.green_ctx_partition->create_backfill_stream();
        if (!main_s.ok()) {
            return main_s.status;
        }
        stream_ = reinterpret_cast<cudaStream_t>(*main_s.value);
    } else if (const cudaError_t err = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
               err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const warp_status_t st =
            rt.quiescer->register_stream(reinterpret_cast<VmmStreamHandle>(stream_));
        st != WARP_OK) {
        return st;
    }
    stream_registered_ = true;

    if (rt.green_ctx_partition != nullptr) {
        auto mask_s = rt.green_ctx_partition->create_backfill_stream();
        if (!mask_s.ok()) {
            return mask_s.status;
        }
        mask_copy_stream_ = reinterpret_cast<cudaStream_t>(*mask_s.value);
    } else if (const cudaError_t err =
                   cudaStreamCreateWithFlags(&mask_copy_stream_, cudaStreamNonBlocking);
               err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const warp_status_t st =
            rt.quiescer->register_stream(reinterpret_cast<VmmStreamHandle>(mask_copy_stream_));
        st != WARP_OK) {
        return st;
    }
    mask_stream_registered_ = true;

    if (rt.green_ctx_partition == nullptr && rt.pipe_b_pending != nullptr) {
        preempt_cfg_.pipe_b_pending = rt.pipe_b_pending;
        preempt_cfg_.preempt_yields_out = rt.pipe_a_preempt_yields;
        preempt_cfg_.safe_point_pending = rt.safe_point_pending;
        preempt_cfg_.yield_mu = rt.yield_mu;
        preempt_cfg_.yield_cv = rt.yield_cv;
        preempt_cfg_.pipe_b_active_models = rt.pipe_b_active_models;
    }

    if (const cudaError_t err =
            cudaEventCreateWithFlags(&mask_ready_event_, cudaEventDisableTiming);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    for (cudaEvent_t& ev : pace_events_) {
        if (const cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    return alloc_dynamic_resources(config_);
}

warp_status_t SchedulerPipeA::ensure_slot_sampler(size_t slot_idx) {
    const RequestSlot& slot = core_.slot(slot_idx);
    SlotRuntime& rt = slot_rt_[slot_idx];
    if (rt.initialized && rt.request_id == slot.request_id) {
        return WARP_OK;
    }
    clear_slot_runtime(slot_idx);
    const warp_status_t st =
        rt.sampler.init(backend_->model_info().vocab_size, slot.sampling, backend_->dialect(),
                        slot.reasoning, slot.max_new_tokens, backend_->vocab_table().token_flags());
    if (st != WARP_OK) {
        return st;
    }
    if (auto it = pending_llg_.find(slot.request_id); it != pending_llg_.end()) {
        rt.llg = std::move(it->second);
        pending_llg_.erase(it);
    }
    if (pending_answer_now_.erase(slot.request_id) > 0U) {
        rt.sampler.request_answer_now();
    }
    rt.request_id = slot.request_id;
    rt.sampling_step_idx = 0ULL;
    rt.initialized = true;
    return WARP_OK;
}

void SchedulerPipeA::clear_slot_runtime(size_t slot_idx) noexcept {
    if (slot_idx < slot_rt_.size()) {
        if (slot_rt_[slot_idx].has_backend_media && backend_) {
            backend_->release_request_media(slot_rt_[slot_idx].request_id);
        }
        if (slot_rt_[slot_idx].backend_slot_allocated && backend_) {
            if (RecurrentPrefixHooks* const hooks = backend_->recurrent_prefix_hooks();
                hooks != nullptr) {
                hooks->on_slot_released(slot_idx, slot_rt_[slot_idx].request_id);
            } else if (speculative::NeuralDrafter* const drafter = backend_->neural_drafter();
                       drafter != nullptr && drafter->is_ready() && drafter->uses_layer_taps()) {
                (void)drafter->on_slot_reset(static_cast<int>(slot_idx), nullptr);
            }
        }
        slot_rt_[slot_idx] = SlotRuntime{};
    }
    if (suffix_drafter_ != nullptr) {
        (void)suffix_drafter_->reset_slot(slot_idx);
    }
    draft_policy_.reset_slot(slot_idx);
}

void SchedulerPipeA::record_llg_cpu_latency(uint64_t latency_ns) noexcept {
    validate_ns_ring_[validate_ns_head_] = latency_ns;
    validate_ns_head_ = (validate_ns_head_ + 1U) % kValidateLatencyCap;
    if (validate_ns_count_ < kValidateLatencyCap) {
        ++validate_ns_count_;
    }
}

void SchedulerPipeA::fill_all_block_tables_guard() {
    const BackendAttnGeometry attn_geom = backend_->attn_geometry();
    const BackendRuntimeRefs rt = backend_->runtime_refs();
    std::byte* base = host_stage_ptr();
    if (attn_geom.num_swa_layers > 0 && swa_layer_stride_entries_ > 0 &&
        rt.swa_kv_arena != nullptr) {
        auto* dst = reinterpret_cast<uint32_t*>(base + stage_layout_.swa_tables_off);
        const size_t total = static_cast<size_t>(attn_geom.num_swa_layers) *
                             static_cast<size_t>(swa_layer_stride_entries_);
        std::fill_n(dst, total, rt.swa_kv_arena->guard_block_id());
    }
    if (attn_geom.num_global_layers > 0 && global_layer_stride_entries_ > 0 &&
        rt.global_kv_arena != nullptr) {
        auto* dst = reinterpret_cast<uint32_t*>(base + stage_layout_.global_tables_off);
        const size_t total = static_cast<size_t>(attn_geom.num_global_layers) *
                             static_cast<size_t>(global_layer_stride_entries_);
        std::fill_n(dst, total, rt.global_kv_arena->guard_block_id());
    }
}

void SchedulerPipeA::pack_slot_block_tables(size_t slot_idx, const SequenceKvState& kv_state) {
    const BackendAttnGeometry attn_geom = backend_->attn_geometry();
    const BackendRuntimeRefs rt = backend_->runtime_refs();
    std::byte* base = host_stage_ptr();
    const int swa_layers = attn_geom.num_swa_layers;
    if (swa_layers > 0 && max_swa_blocks_per_seq_ > 0 && rt.swa_kv_arena != nullptr) {
        auto* swa_dst = reinterpret_cast<uint32_t*>(base + stage_layout_.swa_tables_off);
        const uint32_t guard = rt.swa_kv_arena->guard_block_id();
        const auto max_b = static_cast<size_t>(max_swa_blocks_per_seq_);
        const auto layer_stride = static_cast<size_t>(swa_layer_stride_entries_);
        for (int l = 0; l < swa_layers; ++l) {
            uint32_t* row_dst =
                swa_dst + (static_cast<size_t>(l) * layer_stride) + (slot_idx * max_b);
            std::fill_n(row_dst, max_b, guard);
            if (static_cast<size_t>(l) < kv_state.swa_block_tables.size()) {
                const auto& src = kv_state.swa_block_tables[static_cast<size_t>(l)];
                const size_t n = std::min(src.size(), max_b);
                if (n > 0U) {
                    std::memcpy(row_dst, src.data(), n * sizeof(uint32_t));
                }
            }
        }
    }

    const int global_layers = attn_geom.num_global_layers;
    if (global_layers > 0 && max_global_blocks_per_seq_ > 0 && rt.global_kv_arena != nullptr) {
        auto* global_dst = reinterpret_cast<uint32_t*>(base + stage_layout_.global_tables_off);
        const uint32_t guard = rt.global_kv_arena->guard_block_id();
        const auto max_b = static_cast<size_t>(max_global_blocks_per_seq_);
        const auto layer_stride = static_cast<size_t>(global_layer_stride_entries_);
        for (int l = 0; l < global_layers; ++l) {
            uint32_t* row_dst =
                global_dst + (static_cast<size_t>(l) * layer_stride) + (slot_idx * max_b);
            std::fill_n(row_dst, max_b, guard);
            if (static_cast<size_t>(l) < kv_state.global_block_tables.size()) {
                const auto& src = kv_state.global_block_tables[static_cast<size_t>(l)];
                const size_t n = std::min(src.size(), max_b);
                if (n > 0U) {
                    std::memcpy(row_dst, src.data(), n * sizeof(uint32_t));
                }
            }
        }
    }
}

warp_status_t SchedulerPipeA::upload_stage_async(size_t bytes) {
    if (const cudaError_t err = cudaMemcpyAsync(d_stage_base_, host_stage_.data(), bytes,
                                                cudaMemcpyHostToDevice, stream_);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    return WARP_OK;
}

warp_status_t SchedulerPipeA::launch_sampling_tail(int rows, uint32_t max_top_logprobs,
                                                   cudaStream_t stream) noexcept {
    float* const d_logits = backend_->output_buffers().d_decode_logits;
    const int vocab_size = backend_->model_info().vocab_size;
    const float softcap = backend_->attn_geometry().final_logit_softcap;
    const auto* d_row_params = reinterpret_cast<const sampling::DeviceSamplingRowParams*>(
        d_stage_base_ + stage_layout_.row_params_off);
    const auto* d_bias_entries = reinterpret_cast<const sampling::LogitBiasEntry*>(
        d_stage_base_ + stage_layout_.bias_entries_off);

    return sampling::sample_post_lm_head_fused_f32(
        d_logits, d_row_params, d_bias_entries, d_sampling_results_, d_sampling_scratch_,
        d_sampling_scratch_bytes_, rows, vocab_size, max_top_logprobs, softcap, stream);
}

warp_status_t SchedulerPipeA::launch_sampling_single_row(int logits_row, int param_idx,
                                                         uint32_t top_logprobs,
                                                         cudaStream_t stream) noexcept {
    const int vocab_size = backend_->model_info().vocab_size;
    float* const d_row_logits = backend_->output_buffers().d_decode_logits +
                                (static_cast<size_t>(logits_row) * static_cast<size_t>(vocab_size));
    const float softcap = backend_->attn_geometry().final_logit_softcap;
    const auto* d_row_params = reinterpret_cast<const sampling::DeviceSamplingRowParams*>(
                                   d_stage_base_ + stage_layout_.row_params_off) +
                               param_idx;
    const auto* d_bias_entries = reinterpret_cast<const sampling::LogitBiasEntry*>(
        d_stage_base_ + stage_layout_.bias_entries_off);

    const size_t per_row_scratch = sampling::sampling_scratch_bytes(1);
    void* const row_scratch = static_cast<std::byte*>(d_sampling_scratch_) +
                              (static_cast<size_t>(param_idx) * per_row_scratch);
    return sampling::sample_post_lm_head_fused_f32(
        d_row_logits, d_row_params, d_bias_entries, d_sampling_results_ + param_idx, row_scratch,
        per_row_scratch, 1, vocab_size, top_logprobs, softcap, stream);
}

warp_status_t
SchedulerPipeA::compute_and_upload_masks_overlapped(std::span<SampledSlotMeta> metas) {
    bool any_mask_copied = false;
    StreamSyncOnExit mask_sync_on_exit(mask_copy_stream_);
    const int32_t vocab_size = backend_->model_info().vocab_size;
    const sampling::ReasoningDialect& dialect = backend_->dialect();

    for (SampledSlotMeta& m : metas) {
        if (!m.will_sample || !m.needs_mask) {
            continue;
        }
        SlotRuntime& rt = slot_rt_[m.slot_idx];
        uint32_t* const h_mask = host_bitmask_ptr(static_cast<size_t>(m.param_idx));
        ++llg_mask_count_;
        const auto t0 = std::chrono::steady_clock::now();
        const warp_status_t mask_st = rt.llg.compute_step_mask_checked(
            h_mask, mask_bytes_per_slot_, vocab_size, m.is_idle_fork, dialect);
        const auto t1 = std::chrono::steady_clock::now();
        m.llg_cpu_ns += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        if (mask_st != WARP_OK) {
            m.mask_error = true;
            continue;
        }
        if (const cudaError_t err =
                cudaMemcpyAsync(dev_bitmask_ptr(static_cast<size_t>(m.param_idx)), h_mask,
                                mask_bytes_per_slot_, cudaMemcpyHostToDevice, mask_copy_stream_);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        mask_sync_on_exit.arm();
        any_mask_copied = true;
    }

    if (any_mask_copied) {
        if (const cudaError_t err = cudaEventRecord(mask_ready_event_, mask_copy_stream_);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const cudaError_t err = cudaStreamWaitEvent(stream_, mask_ready_event_, 0U);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        mask_sync_on_exit.disarm();
    }
    return WARP_OK;
}

void SchedulerPipeA::commit_sampled_slot(SampledSlotMeta& meta,
                                         const sampling::SamplingTokenResult& gpu_res,
                                         int kv_len_after, std::vector<StepEvent>& out_events,
                                         bool& out_finished,
                                         std::vector<PendingFfEnqueue>& out_ff_enqueues) {
    const RequestSlot& slot = core_.slot(meta.slot_idx);
    SlotRuntime& rt = slot_rt_[meta.slot_idx];
    const sampling::ReasoningDialect& dialect = backend_->dialect();

    if (meta.mask_error) {
        out_events.push_back(make_grammar_error_event(slot.request_id, meta.pre_phase));
        out_finished = true;
        return;
    }

    if (meta.needs_mask && meta.is_idle_fork) {
        if (const std::optional<int32_t> thought_tok = rt.llg.expected_idle_thought_token(dialect);
            thought_tok.has_value() && gpu_res.sampled_id == *thought_tok) {
            meta.bypassed_idle_thought = true;
        }
    }
    if (meta.bypassed_idle_thought) {
        rt.llg.observe_idle_thought_token();
    }

    const bool was_in_tool_call = rt.sampler.controller().in_tool_call();
    StepEvent ev =
        rt.sampler.consume_gpu_result(slot.request_id, gpu_res, meta.is_reasoning_forced);
    ++rt.sampling_step_idx;

    if (meta.needs_mask && !meta.bypassed_idle_thought) {
        ev.grammar_mutated = true;
    }

    const bool hit_ctx = (kv_len_after >= config_.max_context_tokens);
    bool llg_stopped_now = false;
    std::vector<int32_t> new_ff;

    if (ev.status == WARP_OK && rt.llg.has_matcher()) {
        const bool tool_just_triggered = rt.llg.config().lazy_tool_trigger &&
                                         !rt.llg.tool_triggered() && !was_in_tool_call &&
                                         rt.sampler.controller().in_tool_call();
        const bool thought_just_closed =
            (meta.pre_phase != sampling::ReasoningPhase::Answer) &&
            (rt.sampler.phase() == sampling::ReasoningPhase::Answer) &&
            rt.llg.is_active_for_phase(sampling::ReasoningPhase::Answer);

        const bool record_overlapped_cpu =
            meta.needs_mask || tool_just_triggered || thought_just_closed;

        if (tool_just_triggered) {
            const auto t0 = std::chrono::steady_clock::now();
            if (rt.llg.on_tool_trigger(dialect.tool_call_start_seq) != WARP_OK) {
                ev.status = WARP_ERR_GRAMMAR;
                ev.is_finished = true;
            } else if (rt.llg.is_stopped_cleanly()) {
                llg_stopped_now = true;
            } else if (!ev.is_finished && !hit_ctx) {
                if (rt.llg.compute_and_consume_ff_tokens(new_ff, kMaxFfTokensQuery) != WARP_OK) {
                    ev.status = WARP_ERR_GRAMMAR;
                    ev.is_finished = true;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            meta.llg_cpu_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        } else if (meta.needs_mask && !meta.bypassed_idle_thought) {
            const auto t0 = std::chrono::steady_clock::now();
            if (rt.llg.consume_token(static_cast<uint32_t>(ev.token_id)) != WARP_OK) {
                ev.status = WARP_ERR_GRAMMAR;
                ev.is_finished = true;
            } else if (rt.llg.is_stopped_cleanly()) {
                llg_stopped_now = true;
            } else if (!ev.is_finished && !hit_ctx) {
                if (rt.llg.compute_and_consume_ff_tokens(new_ff, kMaxFfTokensQuery) != WARP_OK) {
                    ev.status = WARP_ERR_GRAMMAR;
                    ev.is_finished = true;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            meta.llg_cpu_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        } else if (thought_just_closed && !ev.is_finished && !hit_ctx) {
            const auto t0 = std::chrono::steady_clock::now();
            if (rt.llg.compute_and_consume_ff_tokens(new_ff, kMaxFfTokensQuery) != WARP_OK) {
                ev.status = WARP_ERR_GRAMMAR;
                ev.is_finished = true;
            }
            const auto t1 = std::chrono::steady_clock::now();
            meta.llg_cpu_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        }

        if (record_overlapped_cpu && ev.status == WARP_OK) {
            record_llg_cpu_latency(meta.llg_cpu_ns);
        }
    }

    if (ev.status != WARP_OK) {
        ev.is_finished = true;
        ev.finish_reason = WARP_FINISH_ERROR;
    } else if (llg_stopped_now) {
        ev.is_finished = true;
        ev.finish_reason = WARP_FINISH_GRAMMAR_STOP;
    } else if (!meta.is_reasoning_forced && rt.sampler.controller().is_stop_token(ev.token_id)) {
        ev.is_finished = true;
        ev.finish_reason = WARP_FINISH_STOP;
    } else if (ev.is_finished || hit_ctx) {
        ev.is_finished = true;
        ev.finish_reason = WARP_FINISH_LENGTH;
    } else {
        ev.finish_reason = WARP_FINISH_NONE;
    }

    out_events.push_back(ev);
    out_finished = ev.is_finished;

    if (out_finished || new_ff.empty()) {
        return;
    }

    llg_ff_tokens_total_ += static_cast<uint64_t>(new_ff.size());
    const bool stopped_after_ff = rt.llg.is_stopped_cleanly();
    const int rem_gen = std::max(0, slot.max_new_tokens - rt.sampler.generated_tokens());
    const int rem_ctx = std::max(0, config_.max_context_tokens - kv_len_after);
    const int max_emit = std::min(rem_gen, rem_ctx);

    if (stopped_after_ff || std::cmp_greater_equal(new_ff.size(), max_emit)) {
        const size_t emit_n = std::min<size_t>(new_ff.size(), static_cast<size_t>(max_emit));
        for (size_t i = 0U; i < emit_n; ++i) {
            sampling::SamplingTokenResult syn{};
            syn.sampled_id = new_ff[i];
            syn.sampled_logprob = 0.0F;
            StepEvent fev = rt.sampler.consume_gpu_result(slot.request_id, syn, false);
            ++rt.sampling_step_idx;
            fev.is_forced = true;
            fev.grammar_mutated = true;
            fev.logprob = 0.0F;

            const bool is_last_emitted = (i + 1U == emit_n);
            const bool completed_all_ff = (i + 1U == new_ff.size());
            if (fev.status != WARP_OK) {
                fev.is_finished = true;
                fev.finish_reason = WARP_FINISH_ERROR;
            } else if (rt.sampler.controller().is_stop_token(fev.token_id)) {
                fev.is_finished = true;
                fev.finish_reason = (stopped_after_ff && completed_all_ff)
                                        ? WARP_FINISH_GRAMMAR_STOP
                                        : WARP_FINISH_STOP;
            } else if (is_last_emitted) {
                fev.is_finished = true;
                fev.finish_reason = (stopped_after_ff && completed_all_ff)
                                        ? WARP_FINISH_GRAMMAR_STOP
                                        : WARP_FINISH_LENGTH;
            } else {
                fev.finish_reason = WARP_FINISH_NONE;
            }

            out_events.push_back(fev);
            if (fev.is_finished) {
                out_finished = true;
                return;
            }
        }
        out_finished = true;
        return;
    }

    out_ff_enqueues.push_back(PendingFfEnqueue{
        .slot_idx = meta.slot_idx,
        .tokens = std::move(new_ff),
        .grammar_stopped = stopped_after_ff,
    });
}

warp_status_t SchedulerPipeA::capture_decode_graph(int bucket_rows) {
    if (const warp_status_t st =
            backend_->prepare_for_capture(bucket_rows, config_.max_context_tokens, stream_);
        st != WARP_OK) {
        return st;
    }

    std::byte* base = host_stage_ptr();
    auto* tok_ids = reinterpret_cast<int32_t*>(base + stage_layout_.token_ids_off);
    auto* positions = reinterpret_cast<int32_t*>(base + stage_layout_.positions_off);
    auto* kv_lens = reinterpret_cast<int32_t*>(base + stage_layout_.kv_lens_off);
    auto* row_to_seq = reinterpret_cast<int32_t*>(base + stage_layout_.row_to_seq_off);
    auto* row_params =
        reinterpret_cast<sampling::DeviceSamplingRowParams*>(base + stage_layout_.row_params_off);

    for (int r = 0; r < bucket_rows; ++r) {
        tok_ids[r] = -1;
        positions[r] = -1;
        kv_lens[r] = 0;
        row_to_seq[r] = -1;
        row_params[r] = sampling::DeviceSamplingRowParams{};
    }
    fill_all_block_tables_guard();

    const DecodeRunArgs graph_args{
        .d_token_ids =
            reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.token_ids_off),
        .d_positions =
            reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.positions_off),
        .d_kv_lens = reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.kv_lens_off),
        .d_row_to_seq =
            reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.row_to_seq_off),
        .d_swa_block_tables =
            reinterpret_cast<const uint32_t*>(d_stage_base_ + stage_layout_.swa_tables_off),
        .d_global_block_tables =
            reinterpret_cast<const uint32_t*>(d_stage_base_ + stage_layout_.global_tables_off),
        .max_swa_blocks_per_seq = max_swa_blocks_per_seq_,
        .max_global_blocks_per_seq = max_global_blocks_per_seq_,
        .swa_layer_stride_entries = swa_layer_stride_entries_,
        .global_layer_stride_entries = global_layer_stride_entries_,
        .total_rows = bucket_rows,
        .max_kv_len = config_.max_context_tokens,
        .d_final_norm_out_optional = d_decode_x_norm_buf_,
        .trace_hooks = nullptr,
    };

    auto run_body = [&]() -> warp_status_t {
        const PdlScope pdl_scope;
        return backend_->forward_decode_batch(graph_args,
                                              backend_->output_buffers().d_decode_logits, stream_);
    };

    {
        StreamSyncOnExit warmup_sync(stream_);
        if (const cudaError_t err = cudaMemcpyAsync(d_stage_base_, base, stage_layout_.total_bytes,
                                                    cudaMemcpyHostToDevice, stream_);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        warmup_sync.arm();

        // 1 eager warmup on zero-KV dummy rows so zero KV state is mutated.
        if (const warp_status_t st = run_body(); st != WARP_OK) {
            return st;
        }
        const cudaError_t sync_err = cudaStreamSynchronize(stream_);
        warmup_sync.disarm();
        if (sync_err != cudaSuccess) {
            return cuda_to_warp(sync_err);
        }
    }

    auto capture_one_segment = [&](auto&& body_fn, cudaGraphExec_t& exec_out) -> warp_status_t {
        if (const cudaError_t err =
                cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        const warp_status_t body_st = body_fn();
        cudaGraph_t graph = nullptr;
        const cudaError_t end_err = cudaStreamEndCapture(stream_, &graph);
        if (body_st != WARP_OK || end_err != cudaSuccess || graph == nullptr) {
            if (graph != nullptr) {
                (void)cudaGraphDestroy(graph);
            }
            return (body_st != WARP_OK) ? body_st : cuda_to_warp(end_err);
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0ULL);
        (void)cudaGraphDestroy(graph);
        if (inst_err != cudaSuccess || exec == nullptr) {
            if (exec != nullptr) {
                (void)cudaGraphExecDestroy(exec);
            }
            return cuda_to_warp(inst_err);
        }
        exec_out = exec;
        return WARP_OK;
    };

    CapturedDecodeBucket bucket{};
    const bool segmented = use_segmented_decode_graphs();
    if (segmented) {
        const BackendAttnGeometry geom = backend_->attn_geometry();
        const auto ranges =
            compute_layer_segments(geom.num_transformer_layers, preempt_cfg_.decode_graph_segments);
        const int lm_slices = geom.lm_head_vocab_slices;
        const bool slice_lm_head = (lm_slices > 1);
        bucket.segments.reserve(ranges.size() +
                                (slice_lm_head ? static_cast<size_t>(lm_slices) : 0U));
        float* const d_logits = backend_->output_buffers().d_decode_logits;
        for (size_t s = 0U; s < ranges.size(); ++s) {
            cudaGraphExec_t seg_exec = nullptr;
            const warp_status_t cap_st = capture_one_segment(
                [&]() -> warp_status_t {
                    const PdlScope pdl_scope;
                    DecodeRunArgs seg_args = graph_args;
                    seg_args.layer_range = LayerRangeSpec{
                        .layer_begin = ranges[s].first,
                        .layer_end = ranges[s].second,
                        .run_embed = (s == 0U),
                        .run_final_norm = (s + 1U == ranges.size()),
                    };
                    return backend_->forward_decode_batch(
                        seg_args, slice_lm_head ? nullptr : d_logits, stream_);
                },
                seg_exec);
            if (cap_st != WARP_OK) {
                for (cudaGraphExec_t e : bucket.segments) {
                    (void)cudaGraphExecDestroy(e);
                }
                return cap_st;
            }
            bucket.segments.push_back(seg_exec);
        }
        if (slice_lm_head) {
            for (int c = 0; c < lm_slices; ++c) {
                cudaGraphExec_t seg_exec = nullptr;
                const warp_status_t cap_st = capture_one_segment(
                    [&]() -> warp_status_t {
                        return backend_->forward_lm_head_rows_slice(nullptr, bucket_rows, c,
                                                                    d_logits, stream_);
                    },
                    seg_exec);
                if (cap_st != WARP_OK) {
                    for (cudaGraphExec_t e : bucket.segments) {
                        (void)cudaGraphExecDestroy(e);
                    }
                    return cap_st;
                }
                bucket.segments.push_back(seg_exec);
            }
        }
    } else {
        cudaGraphExec_t exec = nullptr;
        if (const warp_status_t cap_st = capture_one_segment(run_body, exec); cap_st != WARP_OK) {
            return cap_st;
        }
        bucket.segments.push_back(exec);
    }

    graphs_captured_segmented_ = segmented;
    captured_graphs_.emplace(bucket_rows, std::move(bucket));
    return WARP_OK;
}

warp_status_t SchedulerPipeA::submit(const GenerationRequest& req) {
    const MediaCapabilities media_caps = backend_->media_info().capabilities;
    if (const warp_status_t media_st =
            validate_media_span_capabilities(req.media_spans, media_caps.vision, media_caps.audio);
        media_st != WARP_OK) {
        return media_st;
    }
    const int32_t vocab_size = backend_->model_info().vocab_size;
    if (const warp_status_t st = sampling::validate_sampling_params(req.sampling, vocab_size);
        st != WARP_OK) {
        return st;
    }
    const sampling::ReasoningDialect& dialect = backend_->dialect();
    const size_t thought_start_bias = (dialect.thought_start_seq.size() == 1U) ? 1U : 0U;
    const size_t fixed_biases = dialect.suppress_token_ids.size() + thought_start_bias;
    if (fixed_biases > kBiasEntriesPerRowCap ||
        req.sampling.logit_bias.size() > (kBiasEntriesPerRowCap - fixed_biases)) {
        return WARP_ERR_INVALID_ARG;
    }
    for (const int32_t tok : req.prompt_span()) {
        if (tok < 0 || tok >= vocab_size) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    const warp_status_t st = core_.submit(req);
    if (st != WARP_OK) {
        return st;
    }
    if (req.grammar_matcher != nullptr) {
        pending_llg_.emplace(
            req.request_id,
            LlgSlotController(req.grammar_matcher,
                              LlgSlotConfig{.gate_after_thought = req.grammar_after_thought,
                                            .lazy_tool_trigger = req.grammar_lazy_tool_trigger}));
    }
    return WARP_OK;
}

warp_status_t SchedulerPipeA::encode_request_media_with_kv_eviction(
    uint64_t request_id, std::span<const MediaSpanDesc> uncached_spans) {
    const warp_status_t st =
        backend_->encode_request_media(request_id, uncached_spans, vision_metrics_, stream_);
    if (st != WARP_ERR_OUT_OF_MEMORY && st != WARP_REFUSED_CAPACITY) {
        return st;
    }

    uint64_t total_uncached_tokens = 0ULL;
    for (const MediaSpanDesc& span : uncached_spans) {
        if (span.token_count > 0) {
            total_uncached_tokens += static_cast<uint64_t>(span.token_count);
        }
    }
    const auto hidden = static_cast<uint64_t>(std::max(0, backend_->model_info().hidden_size));
    const uint64_t embed_bytes = total_uncached_tokens * hidden * sizeof(uint16_t);
    const size_t needed_pages = std::max<size_t>(
        1U, static_cast<size_t>(round_up_u64(embed_bytes, kVmmPageBytes) / kVmmPageBytes));
    if (prefix_cache_.evict_unpinned_pages(needed_pages) == 0U) {
        return st;
    }
    return backend_->encode_request_media(request_id, uncached_spans, vision_metrics_, stream_);
}

warp_status_t SchedulerPipeA::execute_prefill_step(const PrefillPlan& plan,
                                                   const StepCallback& on_event) {
    if (const warp_status_t st = ensure_slot_sampler(plan.slot_idx); st != WARP_OK) {
        return st;
    }

    RequestSlot& slot = core_.mutable_slot(plan.slot_idx);
    SlotRuntime& rt = slot_rt_[plan.slot_idx];
    const VisionCapabilities vis_caps = backend_->media_info().capabilities.vision;

    const bool has_recurrent = backend_->attn_geometry().has_recurrent_state;
    RecurrentPrefixHooks* const rec_hooks = backend_->recurrent_prefix_hooks();
    speculative::NeuralDrafter* const drafter = backend_->neural_drafter();
    const bool uses_layer_taps =
        (drafter != nullptr && drafter->is_ready() && drafter->uses_layer_taps());
    if (!rt.backend_slot_allocated) {
        if (rec_hooks != nullptr) {
            const auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
            if (const warp_status_t st =
                    rec_hooks->on_slot_allocated(plan.slot_idx, slot.request_id, stream_);
                st != WARP_OK) {
                return st;
            }
        } else if (uses_layer_taps) {
            const auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
            if (const warp_status_t st =
                    drafter->on_slot_reset(static_cast<int>(plan.slot_idx), stream_);
                st != WARP_OK) {
                return st;
            }
        }
        rt.backend_slot_allocated = true;
    }

    if (slot.prefix_hit_tokens > 0 && !rt.prefix_hit_restored &&
        slot.kv_state.matched_prefix_hash.has_value()) {
        int32_t restored_delta = 0;
        warp_status_t restore_st = WARP_OK;
        if (rec_hooks != nullptr) {
            const auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
            restore_st =
                rec_hooks->on_prefix_hit_restore(plan.slot_idx, *slot.kv_state.matched_prefix_hash,
                                                 slot.prefix_hit_tokens, restored_delta, stream_);
            if (restore_st != WARP_OK) {
                (void)cudaStreamSynchronize(stream_);
            }
        } else if (uses_layer_taps) {
            const auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
            restore_st = drafter->on_prefix_hit_restore(static_cast<int>(plan.slot_idx),
                                                        slot.prefix_hit_tokens, stream_);
            if (restore_st != WARP_OK) {
                (void)cudaStreamSynchronize(stream_);
            }
        }
        if (restore_st != WARP_OK) {
            if (rt.backend_slot_allocated) {
                if (rec_hooks != nullptr) {
                    rec_hooks->on_slot_released(plan.slot_idx, slot.request_id);
                }
                rt.backend_slot_allocated = false;
            }
            return restore_st;
        }
        if (!has_recurrent) {
            restored_delta = compute_mrope_delta_for_prefix(slot.media.spans, vis_caps, 0, 0,
                                                            slot.prefix_hit_tokens);
        }
        rt.prefix_hit_restored = true;
        rt.prefix_hit_mrope_delta = restored_delta;
        rt.mrope_position_delta = restored_delta;
        rt.last_published_prefix_tokens = slot.prefix_hit_tokens;
    }

    // Encode all uncached media spans once per request outside the StreamQuiescer execution guard,
    // because backend EncoderRegion borrowing / VA_MoE restoration calls quiesce_and_run().
    if (!rt.media_prepared && !slot.media.spans.empty()) {
        const auto prompt_len = static_cast<int>(slot.prompt_span().size());
        std::vector<MediaSpanDesc> uncached_spans;
        uncached_spans.reserve(slot.media.spans.size());
        for (const MediaSpanDesc& span : slot.media.spans) {
            const int span_end = span.token_offset + span.token_count;
            if (span_end > slot.prefilled_tokens && span.token_offset < prompt_len) {
                uncached_spans.push_back(span);
            }
        }
        if (!uncached_spans.empty()) {
            if (const warp_status_t st =
                    encode_request_media_with_kv_eviction(slot.request_id, uncached_spans);
                st != WARP_OK) {
                const uint64_t failed_req_id = slot.request_id;
                backend_->release_request_media(failed_req_id);
                if (st == WARP_ERR_INVALID_ARG || st == WARP_ERR_OUT_OF_MEMORY ||
                    st == WARP_REFUSED_CAPACITY) {
                    const sampling::ReasoningPhase pre_phase = rt.sampler.phase();
                    pending_llg_.erase(failed_req_id);
                    pending_answer_now_.erase(failed_req_id);
                    pending_cancel_ids_.erase(failed_req_id);
                    clear_slot_runtime(plan.slot_idx);
                    (void)core_.cancel(failed_req_id);
                    if (on_event) {
                        StepEvent ev{};
                        ev.request_id = failed_req_id;
                        ev.token_id = -1;
                        ev.logprob = 0.0F;
                        ev.phase = pre_phase;
                        ev.is_finished = true;
                        ev.is_forced = false;
                        ev.status = st;
                        ev.finish_reason = WARP_FINISH_ERROR;
                        on_event(ev);
                    }
                    return WARP_OK;
                }
                return st;
            }
            rt.has_backend_media = true;
        }
        for (MediaSpanDesc& span : slot.media.spans) {
            span.host_bytes = nullptr;
            span.byte_length = 0U;
        }
        if (slot.media.on_consumed) {
            auto cb = std::move(slot.media.on_consumed);
            slot.media.on_consumed = nullptr;
            cb();
        }
        rt.media_prepared = true;
    }

    MediaReleaseGuard media_release_guard(*backend_, plan.request_id, rt.has_backend_media);

    if (uses_layer_taps && plan.q_offset == slot.prefix_hit_tokens) {
        if (const warp_status_t st =
                drafter->note_prompt(static_cast<int>(plan.slot_idx), slot.prompt_span());
            st != WARP_OK) {
            return st;
        }
    }

    const bool run_sampling = plan.is_final_prompt_chunk && slot.max_new_tokens > 0;
    const bool capture_prefill_xnorm = run_sampling &&
                                       (active_speculative_mode() != WARP_SPECULATIVE_DISABLED) &&
                                       (drafter != nullptr && drafter->requires_target_x_norm());
    if (capture_prefill_xnorm) {
        if (const warp_status_t st = ensure_spec_resources(); st != WARP_OK) {
            return st;
        }
    }

    const std::vector<attn::AttnBidirSpan> chunk_bidir_spans = collect_chunk_bidir_spans(
        slot.media.spans, plan.q_offset, plan.q_offset + plan.chunk_len, vis_caps.vision_is_causal);
    const int32_t chunk_in_mrope_delta =
        compute_mrope_delta_for_prefix(slot.media.spans, vis_caps, slot.prefix_hit_tokens,
                                       rt.prefix_hit_mrope_delta, plan.q_offset);

    SampledSlotMeta meta{};
    meta.slot_idx = plan.slot_idx;
    meta.logits_row = 0;
    meta.param_idx = 0;
    meta.will_sample = run_sampling;
    meta.pre_phase = rt.sampler.phase();

    sampling::SamplingTokenResult sampled_res{};

    {
        auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
        StreamSyncOnExit sync_on_exit(stream_);

        std::byte* base = host_stage_ptr();
        auto* tok_ids = reinterpret_cast<int32_t*>(base + stage_layout_.token_ids_off);
        auto* positions = reinterpret_cast<int32_t*>(base + stage_layout_.positions_off);
        auto* row_to_seq = reinterpret_cast<int32_t*>(base + stage_layout_.row_to_seq_off);

        for (int i = 0; i < plan.chunk_len; ++i) {
            tok_ids[i] = plan.chunk_tokens[static_cast<size_t>(i)];
            positions[i] = plan.q_offset + i + chunk_in_mrope_delta;
            row_to_seq[i] = static_cast<int32_t>(plan.slot_idx);
        }

        uint32_t top_lp = 0U;
        if (run_sampling) {
            auto* row_params = reinterpret_cast<sampling::DeviceSamplingRowParams*>(
                base + stage_layout_.row_params_off);
            auto* bias_dst =
                reinterpret_cast<sampling::LogitBiasEntry*>(base + stage_layout_.bias_entries_off);

            const std::optional<int32_t> forced = rt.sampler.next_forced_token();
            meta.is_reasoning_forced = forced.has_value();

            if (!meta.is_reasoning_forced && rt.llg.has_matcher()) {
                const bool active = rt.llg.is_active_for_phase(meta.pre_phase);
                const bool idle_fork = rt.llg.needs_idle_fork_handling(meta.pre_phase);
                meta.is_idle_fork = idle_fork;
                if (active || idle_fork) {
                    meta.needs_mask = true;
                }
            }

            const std::vector<sampling::LogitBiasEntry> biases = rt.sampler.effective_logit_bias();
            if (biases.size() > max_bias_entries_) {
                return WARP_ERR_INVALID_ARG;
            }
            if (!biases.empty()) {
                std::memcpy(bias_dst, biases.data(),
                            biases.size() * sizeof(sampling::LogitBiasEntry));
            }

            const sampling::SamplingParams& sp = rt.sampler.sampling_params();
            top_lp = sp.top_logprobs;
            row_params[0] = sampling::DeviceSamplingRowParams{
                .temperature = sp.temperature,
                .top_k = sp.top_k,
                .top_p = sp.top_p,
                .min_p = sp.min_p,
                .seed = sp.seed,
                .step_idx = rt.sampling_step_idx,
                .top_logprobs = sp.top_logprobs,
                .forced_token_id = forced.value_or(-1),
                .bias_slice = {.offset = 0, .count = static_cast<int32_t>(biases.size())},
                .d_bitmask = meta.needs_mask ? dev_bitmask_ptr(0U) : nullptr,
                .flags = 0U,
            };
        }

        pack_slot_block_tables(plan.slot_idx, slot.kv_state);
        if (const warp_status_t st = upload_stage_async(stage_layout_.total_bytes); st != WARP_OK) {
            return st;
        }
        sync_on_exit.arm();

        const PrefillRunArgs args{
            .d_token_ids =
                reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.token_ids_off),
            .d_positions =
                reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.positions_off),
            .d_row_to_seq =
                reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.row_to_seq_off),
            .d_swa_block_tables =
                reinterpret_cast<const uint32_t*>(d_stage_base_ + stage_layout_.swa_tables_off),
            .d_global_block_tables =
                reinterpret_cast<const uint32_t*>(d_stage_base_ + stage_layout_.global_tables_off),
            .max_swa_blocks_per_seq = max_swa_blocks_per_seq_,
            .max_global_blocks_per_seq = max_global_blocks_per_seq_,
            .swa_layer_stride_entries = swa_layer_stride_entries_,
            .global_layer_stride_entries = global_layer_stride_entries_,
            .seq_id = static_cast<int>(plan.slot_idx),
            .q_offset = plan.q_offset,
            .chunk_len = plan.chunk_len,
            .kv_len_after = plan.kv_len_after,
            .d_residual_out_optional = nullptr,
            .trace_hooks = trace_hooks_,
            .request_id = plan.request_id,
            .bidir_spans = chunk_bidir_spans,
            .layer_range = {},
            .mrope = {.d_positions_3d = nullptr, .position_delta = chunk_in_mrope_delta},
            .mutate_state = true,
        };

        const BackendOutputBuffers out_bufs = backend_->output_buffers();
        uint16_t* const norm_out = run_sampling ? out_bufs.d_prefill_norm : nullptr;
        if (const warp_status_t st =
                launch_prefill_forward(args, norm_out, /*compute_all_norm_rows=*/false, exec_guard,
                                       sync_on_exit.armed_flag());
            st != WARP_OK) {
            return st;
        }
        if (uses_layer_taps) {
            if (const warp_status_t st = drafter->commit_prefill_taps(
                    static_cast<int>(plan.slot_idx), static_cast<int>(slot.prompt_span().size()),
                    plan.q_offset, plan.chunk_len, stream_);
                st != WARP_OK) {
                return st;
            }
        }

        if (run_sampling) {
            if (capture_prefill_xnorm && d_slot_last_x_norm_ != nullptr) {
                const size_t xnorm_bytes =
                    static_cast<size_t>(backend_->model_info().hidden_size) * sizeof(uint16_t);
                if (const cudaError_t err =
                        cudaMemcpyAsync(dev_slot_last_x_norm(plan.slot_idx), norm_out, xnorm_bytes,
                                        cudaMemcpyDeviceToDevice, stream_);
                    err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
            }
            if (const warp_status_t st = launch_lm_head_forward(
                    norm_out, 1LL, out_bufs.d_decode_logits, exec_guard, sync_on_exit.armed_flag());
                st != WARP_OK) {
                return st;
            }
            if (meta.needs_mask) {
                if (const warp_status_t st =
                        compute_and_upload_masks_overlapped(std::span<SampledSlotMeta>(&meta, 1U));
                    st != WARP_OK) {
                    return st;
                }
            }
            {
                const PdlScope pdl_scope;
                if (const warp_status_t st = launch_sampling_tail(1, top_lp, stream_);
                    st != WARP_OK) {
                    return st;
                }
            }
            if (const cudaError_t err = cudaMemcpyAsync(host_results_ptr(), d_sampling_results_,
                                                        sizeof(sampling::SamplingTokenResult),
                                                        cudaMemcpyDeviceToHost, stream_);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }

        const cudaError_t sync_err = cudaStreamSynchronize(stream_);
        sync_on_exit.disarm();
        if (sync_err != cudaSuccess) {
            return cuda_to_warp(sync_err);
        }
        if (run_sampling) {
            sampled_res = host_results_ptr()[0];
            if (capture_prefill_xnorm && d_slot_last_x_norm_ != nullptr) {
                rt.has_last_x_norm = true;
            }
        }
    }

    rt.mrope_position_delta =
        compute_mrope_delta_for_prefix(slot.media.spans, vis_caps, slot.prefix_hit_tokens,
                                       rt.prefix_hit_mrope_delta, plan.kv_len_after);

    const int saved_hit_tokens = slot.prefix_hit_tokens;
    const int32_t saved_hit_mrope_delta = rt.prefix_hit_mrope_delta;
    std::vector<MediaSpanDesc> saved_spans;
    if (plan.is_final_prompt_chunk && vis_caps.vision_is_causal && !slot.media.spans.empty()) {
        saved_spans = slot.media.spans;
    }

    auto maybe_publish_prefix_snapshot =
        [&](const PublishedPrefixInfo& pub, std::span<const MediaSpanDesc> spans) -> warp_status_t {
        if (!pub.valid || pub.published_tokens <= rt.last_published_prefix_tokens ||
            pub.published_tokens != plan.kv_len_after) {
            return WARP_OK;
        }
        if (rec_hooks != nullptr) {
            const int32_t pub_delta = compute_mrope_delta_for_prefix(
                spans, vis_caps, saved_hit_tokens, saved_hit_mrope_delta, pub.published_tokens);
            const auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
            const warp_status_t snap_st = rec_hooks->on_prefix_publish_snapshot(
                plan.slot_idx, pub.hash, pub.published_tokens, pub_delta, stream_);
            const cudaError_t sync_err = cudaStreamSynchronize(stream_);
            if (snap_st != WARP_OK) {
                return snap_st;
            }
            if (sync_err != cudaSuccess) {
                return cuda_to_warp(sync_err);
            }
        }
        rt.last_published_prefix_tokens = pub.published_tokens;
        return WARP_OK;
    };

    if (!plan.is_final_prompt_chunk) {
        PublishedPrefixInfo pub{};
        const warp_status_t st = core_.complete_prefill_chunk(plan, std::nullopt, false, &pub);
        if (st == WARP_OK) {
            if (const warp_status_t snap_st = maybe_publish_prefix_snapshot(pub, slot.media.spans);
                snap_st != WARP_OK) {
                return snap_st;
            }
            media_release_guard.disarm();
        }
        return st;
    }

    media_release_guard.release_now();

    if (!run_sampling) {
        PublishedPrefixInfo pub{};
        const warp_status_t st = core_.complete_prefill_chunk(plan, std::nullopt, true, &pub);
        if (st != WARP_OK) {
            clear_slot_runtime(plan.slot_idx);
            return st;
        }
        const std::array<SlotCommitDesc, 1U> commits = {SlotCommitDesc{
            .slot_idx = plan.slot_idx,
            .request_id = plan.request_id,
            .committed_tokens = 0,
            .kv_len_after = plan.kv_len_after,
            .is_speculative = false,
            .slot_released = true,
        }};
        if (const warp_status_t cst = backend_->on_slots_committed(commits, stream_);
            cst != WARP_OK) {
            clear_slot_runtime(plan.slot_idx);
            return cst;
        }
        if (const warp_status_t snap_st = maybe_publish_prefix_snapshot(pub, saved_spans);
            snap_st != WARP_OK) {
            clear_slot_runtime(plan.slot_idx);
            return snap_st;
        }
        clear_slot_runtime(plan.slot_idx);
        return WARP_OK;
    }

    std::vector<StepEvent> events;
    std::vector<PendingFfEnqueue> ff_enqueues;
    bool slot_finished = false;
    std::optional<int32_t> next_token_opt;

    commit_sampled_slot(meta, sampled_res, plan.kv_len_after, events, slot_finished, ff_enqueues);
    if (!events.empty()) {
        next_token_opt = events[0].token_id;
    }

    const bool final_grammar_stopped = slot.grammar.stopped;
    const sampling::ReasoningPhase final_phase = rt.sampler.phase();
    PublishedPrefixInfo pub{};
    if (const warp_status_t st =
            core_.complete_prefill_chunk(plan, next_token_opt, slot_finished, &pub);
        st != WARP_OK) {
        return st;
    }

    const bool slot_released = (core_.slot(plan.slot_idx).phase == SlotPhase::Free ||
                                core_.slot(plan.slot_idx).request_id != plan.request_id);
    const std::array<SlotCommitDesc, 1U> commits = {SlotCommitDesc{
        .slot_idx = plan.slot_idx,
        .request_id = plan.request_id,
        .committed_tokens = static_cast<int>(events.size()),
        .kv_len_after = plan.kv_len_after,
        .is_speculative = false,
        .slot_released = slot_released,
    }};
    if (const warp_status_t st = backend_->on_slots_committed(commits, stream_); st != WARP_OK) {
        if (slot_released) {
            clear_slot_runtime(plan.slot_idx);
        }
        return st;
    }
    if (const warp_status_t snap_st = maybe_publish_prefix_snapshot(pub, saved_spans);
        snap_st != WARP_OK) {
        if (slot_released) {
            clear_slot_runtime(plan.slot_idx);
        }
        return snap_st;
    }

    if (slot_released) {
        const warp_finish_reason_t fallback_reason =
            final_grammar_stopped ? WARP_FINISH_GRAMMAR_STOP : WARP_FINISH_LENGTH;
        if (!events.empty()) {
            events.back().is_finished = true;
            if (events.back().finish_reason == WARP_FINISH_NONE) {
                events.back().finish_reason = fallback_reason;
            }
        } else {
            events.push_back(
                make_terminal_step_event(plan.request_id, final_phase, fallback_reason));
        }
        clear_slot_runtime(plan.slot_idx);
    } else {
        if (suffix_drafter_ != nullptr) {
            (void)suffix_drafter_->reset_slot(plan.slot_idx);
            (void)suffix_drafter_->ingest_tokens(plan.slot_idx,
                                                 core_.slot(plan.slot_idx).prompt_span());
            for (const StepEvent& ev : events) {
                if (ev.token_id >= 0) {
                    (void)suffix_drafter_->ingest_tokens(
                        plan.slot_idx, std::span<const int32_t>(&ev.token_id, 1U));
                }
            }
        }
        draft_policy_.reset_slot(plan.slot_idx);
        for (const PendingFfEnqueue& enq : ff_enqueues) {
            core_.enqueue_ff_tokens(enq.slot_idx, enq.tokens, enq.grammar_stopped);
        }
    }

    if (on_event) {
        for (const StepEvent& ev : events) {
            on_event(ev);
        }
    }
    return WARP_OK;
}

warp_status_t SchedulerPipeA::execute_decode_step(const DecodePlan& plan,
                                                  const StepCallback& on_event) {
    const int live_rows = plan.live_rows;
    const size_t slot_count = plan.slot_indices.size();
    for (size_t s = 0U; s < slot_count; ++s) {
        if (const warp_status_t st = ensure_slot_sampler(plan.slot_indices[s]); st != WARP_OK) {
            return st;
        }
    }

    speculative::NeuralDrafter* const drafter = backend_->neural_drafter();
    const bool capture_decode_xnorm = (active_speculative_mode() != WARP_SPECULATIVE_DISABLED) &&
                                      (drafter != nullptr && drafter->requires_target_x_norm());
    if (capture_decode_xnorm) {
        if (const warp_status_t st = ensure_spec_resources(); st != WARP_OK) {
            return st;
        }
    }

    bool launch_graph = plan.use_cuda_graph && !(live_rows > static_cast<int>(slot_count) &&
                                                 backend_->attn_geometry().has_recurrent_state);
    std::vector<SampledSlotMeta> metas(slot_count);
    std::vector<sampling::SamplingTokenResult> sampled_results(slot_count);
    std::vector<uint32_t> slot_top_lp(slot_count, 0U);
    bool any_sampled = false;
    bool all_identity_rows = (static_cast<int>(slot_count) == live_rows);

    if (!captured_graphs_.empty() && use_segmented_decode_graphs() != graphs_captured_segmented_) {
        invalidate_graphs();
    }

    {
        auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
        StreamSyncOnExit sync_on_exit(stream_);

        // Lazily capture graph before packing the live step into the staging buffer.
        const int bucket_rows = launch_graph ? plan.graph_bucket_rows : live_rows;
        if (launch_graph && !captured_graphs_.contains(bucket_rows)) {
            if (core_.should_capture_graph(bucket_rows)) {
                if (const warp_status_t st = capture_decode_graph(bucket_rows); st != WARP_OK) {
                    core_.release_captured_graph(bucket_rows);
                    return st;
                }
            } else {
                launch_graph = false;
            }
        }

        std::byte* base = host_stage_ptr();
        auto* tok_ids = reinterpret_cast<int32_t*>(base + stage_layout_.token_ids_off);
        auto* positions = reinterpret_cast<int32_t*>(base + stage_layout_.positions_off);
        auto* kv_lens = reinterpret_cast<int32_t*>(base + stage_layout_.kv_lens_off);
        auto* row_to_seq = reinterpret_cast<int32_t*>(base + stage_layout_.row_to_seq_off);
        auto* row_params = reinterpret_cast<sampling::DeviceSamplingRowParams*>(
            base + stage_layout_.row_params_off);
        auto* bias_dst =
            reinterpret_cast<sampling::LogitBiasEntry*>(base + stage_layout_.bias_entries_off);

        for (int r = 0; r < live_rows; ++r) {
            const auto ru = static_cast<size_t>(r);
            const int32_t seq_idx = plan.row_to_seq[ru];
            const int32_t delta = (seq_idx >= 0 && static_cast<size_t>(seq_idx) < slot_rt_.size())
                                      ? slot_rt_[static_cast<size_t>(seq_idx)].mrope_position_delta
                                      : 0;
            tok_ids[r] = plan.token_ids[ru];
            positions[r] = plan.positions[ru] + delta;
            kv_lens[r] = plan.kv_lens[ru];
            row_to_seq[r] = seq_idx;
        }

        size_t bias_cursor = 0U;
        uint32_t max_top_lp = 0U;
        bool any_needs_mask = false;

        for (size_t s = 0U; s < slot_count; ++s) {
            const DecodeSlotSlice sl = plan.slot_slices.empty()
                                           ? DecodeSlotSlice{.slot_idx = plan.slot_indices[s],
                                                             .start_row = static_cast<int>(s),
                                                             .row_count = 1,
                                                             .ff_token_count = 0,
                                                             .sample_last_row = true}
                                           : plan.slot_slices[s];
            const RequestSlot& slot = core_.slot(sl.slot_idx);
            SlotRuntime& rt = slot_rt_[sl.slot_idx];

            pack_slot_block_tables(sl.slot_idx, slot.kv_state);

            SampledSlotMeta& m = metas[s];
            m.slot_idx = sl.slot_idx;
            m.logits_row = sl.start_row + sl.row_count - 1;
            m.param_idx = static_cast<int>(s);
            m.will_sample = sl.sample_last_row;
            m.pre_phase = rt.sampler.phase();

            if (!m.will_sample || m.logits_row != m.param_idx) {
                all_identity_rows = false;
            }
            if (!m.will_sample) {
                row_params[s] = sampling::DeviceSamplingRowParams{};
                continue;
            }
            any_sampled = true;

            const std::optional<int32_t> forced = rt.sampler.next_forced_token();
            m.is_reasoning_forced = forced.has_value();

            if (!m.is_reasoning_forced && rt.llg.has_matcher()) {
                const bool active = rt.llg.is_active_for_phase(m.pre_phase);
                const bool idle_fork = rt.llg.needs_idle_fork_handling(m.pre_phase);
                m.is_idle_fork = idle_fork;
                if (active || idle_fork) {
                    m.needs_mask = true;
                    any_needs_mask = true;
                }
            }

            const std::vector<sampling::LogitBiasEntry> biases = rt.sampler.effective_logit_bias();
            if (bias_cursor + biases.size() > max_bias_entries_) {
                return WARP_ERR_INVALID_ARG;
            }
            if (!biases.empty()) {
                std::memcpy(bias_dst + bias_cursor, biases.data(),
                            biases.size() * sizeof(sampling::LogitBiasEntry));
            }

            const sampling::SamplingParams& sp = rt.sampler.sampling_params();
            slot_top_lp[s] = sp.top_logprobs;
            max_top_lp = std::max(max_top_lp, sp.top_logprobs);
            row_params[s] = sampling::DeviceSamplingRowParams{
                .temperature = sp.temperature,
                .top_k = sp.top_k,
                .top_p = sp.top_p,
                .min_p = sp.min_p,
                .seed = sp.seed,
                .step_idx = rt.sampling_step_idx + static_cast<uint64_t>(sl.ff_token_count),
                .top_logprobs = sp.top_logprobs,
                .forced_token_id = forced.value_or(-1),
                .bias_slice = {.offset = static_cast<int32_t>(bias_cursor),
                               .count = static_cast<int32_t>(biases.size())},
                .d_bitmask = m.needs_mask ? dev_bitmask_ptr(s) : nullptr,
                .flags = 0U,
            };
            bias_cursor += biases.size();
        }

        // Zero-write dummy row invariant: pos = -1, seq = -1, kv_len = 0, tok = -1.
        for (int r = live_rows; r < bucket_rows; ++r) {
            tok_ids[r] = -1;
            positions[r] = -1;
            kv_lens[r] = 0;
            row_to_seq[r] = -1;
        }
        for (size_t r = slot_count; r < static_cast<size_t>(bucket_rows); ++r) {
            row_params[r] = sampling::DeviceSamplingRowParams{};
        }

        if (const warp_status_t st = upload_stage_async(stage_layout_.total_bytes); st != WARP_OK) {
            return st;
        }
        sync_on_exit.arm();

        const DecodeRunArgs eager_args{
            .d_token_ids =
                reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.token_ids_off),
            .d_positions =
                reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.positions_off),
            .d_kv_lens =
                reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.kv_lens_off),
            .d_row_to_seq =
                reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.row_to_seq_off),
            .d_swa_block_tables =
                reinterpret_cast<const uint32_t*>(d_stage_base_ + stage_layout_.swa_tables_off),
            .d_global_block_tables =
                reinterpret_cast<const uint32_t*>(d_stage_base_ + stage_layout_.global_tables_off),
            .max_swa_blocks_per_seq = max_swa_blocks_per_seq_,
            .max_global_blocks_per_seq = max_global_blocks_per_seq_,
            .swa_layer_stride_entries = swa_layer_stride_entries_,
            .global_layer_stride_entries = global_layer_stride_entries_,
            .total_rows = live_rows,
            .max_kv_len = plan.max_kv_len,
            .d_final_norm_out_optional = d_decode_x_norm_buf_,
            .trace_hooks = trace_hooks_,
            .layer_range = {},
            .mutate_state = true,
            .is_speculative_verify = false,
        };
        if (drafter != nullptr && drafter->is_ready() && drafter->uses_layer_taps()) {
            if (cooperative_preempt_enabled() &&
                preempt_cfg_.decode_mode != PreemptDecodeMode::MonolithicGraph) {
                if (const warp_status_t y_st =
                        maybe_yield_for_pipe_b(exec_guard, sync_on_exit.armed_flag());
                    y_st != WARP_OK) {
                    return y_st;
                }
                sync_on_exit.arm();
            }
            if (const warp_status_t fst = drafter->flush_pending_taps(stream_); fst != WARP_OK) {
                return fst;
            }
        }
        if (const warp_status_t st = launch_decode_forward(eager_args, launch_graph, bucket_rows,
                                                           exec_guard, sync_on_exit.armed_flag());
            st != WARP_OK) {
            return st;
        }

        // Gate A (GraphOverlappedMask): compute CPU masks + H2D on mask_copy_stream_ while GPU
        // executes the 48-layer decode forward pass.
        if (any_needs_mask) {
            if (const warp_status_t st = compute_and_upload_masks_overlapped(metas);
                st != WARP_OK) {
                return st;
            }
        }

        if (any_sampled) {
            const PdlScope pdl_scope;
            if (all_identity_rows) {
                if (const warp_status_t st =
                        launch_sampling_tail(static_cast<int>(slot_count), max_top_lp, stream_);
                    st != WARP_OK) {
                    return st;
                }
            } else {
                for (size_t s = 0U; s < slot_count; ++s) {
                    if (!metas[s].will_sample) {
                        continue;
                    }
                    if (const warp_status_t st = launch_sampling_single_row(
                            metas[s].logits_row, metas[s].param_idx, slot_top_lp[s], stream_);
                        st != WARP_OK) {
                        return st;
                    }
                }
            }

            sampling::SamplingTokenResult* const host_res = host_results_ptr();
            if (const cudaError_t err =
                    cudaMemcpyAsync(host_res, d_sampling_results_,
                                    slot_count * sizeof(sampling::SamplingTokenResult),
                                    cudaMemcpyDeviceToHost, stream_);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }

        const cudaError_t sync_err = cudaStreamSynchronize(stream_);
        sync_on_exit.disarm();
        if (sync_err != cudaSuccess) {
            return cuda_to_warp(sync_err);
        }
        if (any_sampled) {
            std::memcpy(sampled_results.data(), host_results_ptr(),
                        slot_count * sizeof(sampling::SamplingTokenResult));
        }
    }

    std::vector<int32_t> next_tokens(slot_count, -1);
    auto finished_flags = std::make_unique<bool[]>(slot_count);
    std::vector<uint64_t> slot_req_ids(slot_count, 0ULL);
    std::vector<int> slot_kv_after(slot_count, 0);
    std::vector<int> slot_row_counts(slot_count, 0);
    std::vector<int32_t> slot_mrope_deltas(slot_count, 0);
    std::vector<bool> slot_grammar_stopped(slot_count, false);
    std::vector<sampling::ReasoningPhase> slot_phases(slot_count, sampling::ReasoningPhase::Answer);
    std::vector<std::vector<StepEvent>> per_slot_events(slot_count);
    std::vector<PendingFfEnqueue> ff_enqueues;

    for (size_t s = 0U; s < slot_count; ++s) {
        const DecodeSlotSlice sl = plan.slot_slices.empty()
                                       ? DecodeSlotSlice{.slot_idx = plan.slot_indices[s],
                                                         .start_row = static_cast<int>(s),
                                                         .row_count = 1,
                                                         .ff_token_count = 0,
                                                         .sample_last_row = true}
                                       : plan.slot_slices[s];
        const RequestSlot& slot = core_.slot(sl.slot_idx);
        SlotRuntime& rt = slot_rt_[sl.slot_idx];
        const int kv_len_after = slot.kv_len + sl.row_count;
        std::vector<StepEvent>& slot_events = per_slot_events[s];
        slot_req_ids[s] = slot.request_id;
        slot_kv_after[s] = kv_len_after;
        slot_row_counts[s] = sl.row_count;
        slot_mrope_deltas[s] = rt.mrope_position_delta;
        slot_grammar_stopped[s] = slot.grammar.stopped;

        const bool ff_finished =
            (sl.ff_token_count > 0) &&
            consume_ff_burst_tokens(slot.request_id,
                                    std::span<const int32_t>(plan.token_ids)
                                        .subspan(static_cast<size_t>(sl.start_row + 1),
                                                 static_cast<size_t>(sl.ff_token_count)),
                                    rt.sampler, rt.sampling_step_idx, slot_events);
        if (ff_finished) {
            finished_flags[s] = true;
            slot_phases[s] = rt.sampler.phase();
            continue;
        }

        if (metas[s].will_sample) {
            const size_t sampled_ev_idx = slot_events.size();
            bool fin = false;
            commit_sampled_slot(metas[s], sampled_results[s], kv_len_after, slot_events, fin,
                                ff_enqueues);
            finished_flags[s] = fin;
            next_tokens[s] =
                (sampled_ev_idx < slot_events.size()) ? slot_events[sampled_ev_idx].token_id : -1;
        } else {
            const auto next_idx = static_cast<size_t>(sl.ff_token_count);
            if (next_idx < slot.grammar.pending_ff_tokens.size() && !rt.sampler.is_finished() &&
                kv_len_after <= config_.max_context_tokens) {
                const int32_t next_ff = slot.grammar.pending_ff_tokens[next_idx];
                sampling::SamplingTokenResult syn{};
                syn.sampled_id = next_ff;
                syn.sampled_logprob = 0.0F;
                StepEvent fev = rt.sampler.consume_gpu_result(slot.request_id, syn, false);
                ++rt.sampling_step_idx;
                fev.is_forced = true;
                fev.grammar_mutated = true;
                fev.logprob = 0.0F;
                const bool last_pending = (next_idx + 1U == slot.grammar.pending_ff_tokens.size());
                if (fev.status != WARP_OK) {
                    fev.is_finished = true;
                    fev.finish_reason = WARP_FINISH_ERROR;
                } else if (last_pending && slot.grammar.stopped) {
                    fev.is_finished = true;
                    fev.finish_reason = WARP_FINISH_GRAMMAR_STOP;
                } else if (rt.sampler.controller().is_stop_token(next_ff)) {
                    fev.is_finished = true;
                    fev.finish_reason = WARP_FINISH_STOP;
                } else if (fev.is_finished || kv_len_after >= config_.max_context_tokens) {
                    fev.is_finished = true;
                    fev.finish_reason = WARP_FINISH_LENGTH;
                } else {
                    fev.finish_reason = WARP_FINISH_NONE;
                }
                finished_flags[s] = fev.is_finished;
                next_tokens[s] = next_ff;
                slot_events.push_back(fev);
            } else {
                finished_flags[s] = true;
                const warp_finish_reason_t reason =
                    slot.grammar.stopped ? WARP_FINISH_GRAMMAR_STOP : WARP_FINISH_LENGTH;
                if (!slot_events.empty()) {
                    slot_events.back().is_finished = true;
                    slot_events.back().finish_reason = reason;
                } else {
                    slot_events.push_back(
                        make_terminal_step_event(slot.request_id, rt.sampler.phase(), reason));
                }
            }
        }
        slot_phases[s] = rt.sampler.phase();
    }

    DecodePlan effective_plan = plan;
    effective_plan.use_cuda_graph = launch_graph;
    std::vector<PublishedPrefixInfo> published_prefixes;
    if (const warp_status_t st = core_.complete_decode_step(
            effective_plan, next_tokens, std::span<const bool>(finished_flags.get(), slot_count),
            &published_prefixes);
        st != WARP_OK) {
        for (size_t s = 0U; s < slot_count; ++s) {
            const size_t slot_idx = plan.slot_indices[s];
            if (core_.slot(slot_idx).phase == SlotPhase::Free ||
                core_.slot(slot_idx).request_id != slot_req_ids[s]) {
                clear_slot_runtime(slot_idx);
            }
        }
        return st;
    }

    std::vector<SlotCommitDesc> commits(slot_count);
    std::vector<uint8_t> slot_released_flags(slot_count, 0U);
    const int hidden_size = backend_->model_info().hidden_size;
    {
        const auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
        for (size_t s = 0U; s < slot_count; ++s) {
            const size_t slot_idx = plan.slot_indices[s];
            const DecodeSlotSlice sl = plan.slot_slices.empty()
                                           ? DecodeSlotSlice{.slot_idx = slot_idx,
                                                             .start_row = static_cast<int>(s),
                                                             .row_count = 1,
                                                             .ff_token_count = 0,
                                                             .sample_last_row = true}
                                           : plan.slot_slices[s];
            const bool is_released = finished_flags[s] ||
                                     core_.slot(slot_idx).phase == SlotPhase::Free ||
                                     core_.slot(slot_idx).request_id != slot_req_ids[s];
            slot_released_flags[s] = is_released ? 1U : 0U;
            commits[s] = SlotCommitDesc{
                .slot_idx = slot_idx,
                .request_id = slot_req_ids[s],
                .committed_tokens = slot_row_counts[s],
                .kv_len_after = slot_kv_after[s],
                .is_speculative = false,
                .slot_released = is_released,
            };
            if (is_released) {
                const warp_finish_reason_t fallback_reason =
                    slot_grammar_stopped[s] ? WARP_FINISH_GRAMMAR_STOP : WARP_FINISH_LENGTH;
                if (!per_slot_events[s].empty()) {
                    per_slot_events[s].back().is_finished = true;
                    if (per_slot_events[s].back().finish_reason == WARP_FINISH_NONE) {
                        per_slot_events[s].back().finish_reason = fallback_reason;
                    }
                } else {
                    per_slot_events[s].push_back(
                        make_terminal_step_event(slot_req_ids[s], slot_phases[s], fallback_reason));
                }
            } else {
                if (suffix_drafter_ != nullptr) {
                    for (const StepEvent& ev : per_slot_events[s]) {
                        if (ev.token_id >= 0) {
                            (void)suffix_drafter_->ingest_tokens(
                                slot_idx, std::span<const int32_t>(&ev.token_id, 1U));
                        }
                    }
                }
                if (capture_decode_xnorm && d_decode_x_norm_buf_ != nullptr &&
                    d_slot_last_x_norm_ != nullptr && sl.row_count > 0) {
                    const int last_row = sl.start_row + sl.row_count - 1;
                    const uint16_t* src_row =
                        d_decode_x_norm_buf_ +
                        (static_cast<size_t>(last_row) * static_cast<size_t>(hidden_size));
                    const size_t xnorm_bytes = static_cast<size_t>(hidden_size) * sizeof(uint16_t);
                    if (const cudaError_t err =
                            cudaMemcpyAsync(dev_slot_last_x_norm(slot_idx), src_row, xnorm_bytes,
                                            cudaMemcpyDeviceToDevice, stream_);
                        err != cudaSuccess) {
                        return cuda_to_warp(err);
                    }
                    slot_rt_[slot_idx].has_last_x_norm = true;
                }
            }
        }
    }

    for (const PendingFfEnqueue& enq : ff_enqueues) {
        if (core_.slot(enq.slot_idx).phase == SlotPhase::Decoding) {
            core_.enqueue_ff_tokens(enq.slot_idx, enq.tokens, enq.grammar_stopped);
        }
    }

    const warp_status_t commit_st = backend_->on_slots_committed(commits, stream_);
    warp_status_t tap_st = WARP_OK;
    if (commit_st == WARP_OK && drafter != nullptr && drafter->is_ready() &&
        drafter->uses_layer_taps()) {
        const auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
        std::vector<int> slot_rem(slot_count, 0);
        std::vector<int> slot_row_off(slot_count, 0);
        std::vector<int> slot_pos0(slot_count, 0);
        bool any_remaining = false;
        for (size_t s = 0U; s < slot_count; ++s) {
            if (slot_released_flags[s] != 0U) {
                continue;
            }
            const DecodeSlotSlice sl = plan.slot_slices.empty()
                                           ? DecodeSlotSlice{.slot_idx = plan.slot_indices[s],
                                                             .start_row = static_cast<int>(s),
                                                             .row_count = 1,
                                                             .ff_token_count = 0,
                                                             .sample_last_row = true}
                                           : plan.slot_slices[s];
            if (sl.row_count > 0) {
                slot_rem[s] = sl.row_count;
                slot_row_off[s] = sl.start_row;
                slot_pos0[s] = slot_kv_after[s] - sl.row_count;
                any_remaining = true;
            }
        }
        std::vector<speculative::NeuralCommitTapDesc> tap_batch;
        tap_batch.reserve(slot_count);
        while (any_remaining && tap_st == WARP_OK) {
            tap_batch.clear();
            any_remaining = false;
            for (size_t s = 0U; s < slot_count; ++s) {
                if (slot_rem[s] <= 0) {
                    continue;
                }
                const int chunk = std::min(slot_rem[s], speculative::kMaxSpecVerifyTokens);
                tap_batch.push_back(speculative::NeuralCommitTapDesc{
                    .slot_idx = static_cast<int>(plan.slot_indices[s]),
                    .decode_row_offset = slot_row_off[s],
                    .commit_pos0 = slot_pos0[s],
                    .committed_tokens = chunk,
                });
                slot_row_off[s] += chunk;
                slot_pos0[s] += chunk;
                slot_rem[s] -= chunk;
                if (slot_rem[s] > 0) {
                    any_remaining = true;
                }
            }
            if (!tap_batch.empty()) {
                tap_st = drafter->on_slots_committed_taps(tap_batch, stream_);
            }
        }
    }
    warp_status_t snap_st = WARP_OK;
    if (RecurrentPrefixHooks* const rec_hooks = backend_->recurrent_prefix_hooks();
        commit_st == WARP_OK && tap_st == WARP_OK && rec_hooks != nullptr &&
        published_prefixes.size() == slot_count) {
        const auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
        for (size_t s = 0U; s < slot_count; ++s) {
            const size_t slot_idx = plan.slot_indices[s];
            const PublishedPrefixInfo& pub = published_prefixes[s];
            if (pub.valid &&
                pub.published_tokens > slot_rt_[slot_idx].last_published_prefix_tokens &&
                pub.published_tokens == slot_kv_after[s]) {
                snap_st = rec_hooks->on_prefix_publish_snapshot(
                    slot_idx, pub.hash, pub.published_tokens, slot_mrope_deltas[s], stream_);
                const cudaError_t sync_err = cudaStreamSynchronize(stream_);
                if (snap_st != WARP_OK) {
                    break;
                }
                if (sync_err != cudaSuccess) {
                    snap_st = cuda_to_warp(sync_err);
                    break;
                }
                slot_rt_[slot_idx].last_published_prefix_tokens = pub.published_tokens;
            }
        }
    }

    for (size_t s = 0U; s < slot_count; ++s) {
        if (slot_released_flags[s] != 0U) {
            clear_slot_runtime(plan.slot_indices[s]);
        }
    }
    if (commit_st != WARP_OK) {
        return commit_st;
    }
    if (tap_st != WARP_OK) {
        return tap_st;
    }
    if (snap_st != WARP_OK) {
        return snap_st;
    }

    if (on_event) {
        for (size_t s = 0U; s < slot_count; ++s) {
            for (const StepEvent& ev : per_slot_events[s]) {
                on_event(ev);
            }
        }
    }
    return WARP_OK;
}

warp_status_t SchedulerPipeA::execute_speculative_step(std::span<const size_t> decode_slots,
                                                       const StepCallback& on_event) {
    const size_t initial_slot_count = decode_slots.size();
    for (const size_t slot_idx : decode_slots) {
        if (const warp_status_t st = ensure_slot_sampler(slot_idx); st != WARP_OK) {
            return st;
        }
    }
    if (const warp_status_t st = ensure_spec_resources(); st != WARP_OK) {
        return st;
    }

    const int32_t vocab_size = backend_->model_info().vocab_size;
    const int32_t hidden_size = backend_->model_info().hidden_size;
    const sampling::ReasoningDialect& dialect = backend_->dialect();
    speculative::NeuralDrafter* const drafter = backend_->neural_drafter();
    const bool neural_ready = (drafter != nullptr && drafter->is_ready());
    const TargetFrozenKvViews frozen_views = backend_->target_frozen_kv_views();

    // ---- Stage 1: Draft Proposal (SuffixDrafter -> NeuralDrafter under DraftPolicy) ----
    struct SlotDraftPlan {
        size_t slot_idx = 0U;
        speculative::DraftSource source = speculative::DraftSource::None;
        std::array<int32_t, static_cast<size_t>(speculative::kMaxSpecDraftTokens)> tokens{};
        int draft_len = 0;
        const float* d_draft_logits = nullptr;
        const int32_t* d_draft_topk_ids = nullptr;
        const float* d_draft_topk_probs = nullptr;
        uint8_t draft_topk_k = 0U;
        uint64_t drafter_time_us = 0ULL;
        bool grammar_active = false;
        bool is_idle_fork = false;
        bool is_reasoning_forced = false;
        bool grammar_truncated = false;
        bool mask_error = false;
        uint64_t llg_cpu_ns = 0ULL;
        sampling::ReasoningPhase pre_phase = sampling::ReasoningPhase::Answer;
        bool was_in_tool_call = false;
    };

    std::vector<SlotDraftPlan> draft_plans(initial_slot_count);
    std::vector<int> requested_k(initial_slot_count, 0);
    std::vector<int> granted_k(initial_slot_count, 0);
    std::vector<speculative::DraftDecision> decisions(initial_slot_count);

    for (size_t s = 0U; s < initial_slot_count; ++s) {
        const size_t slot_idx = decode_slots[s];
        const RequestSlot& slot = core_.slot(slot_idx);
        SlotRuntime& rt = slot_rt_[slot_idx];
        SlotDraftPlan& dp = draft_plans[s];
        dp.slot_idx = slot_idx;
        dp.pre_phase = rt.sampler.phase();
        dp.was_in_tool_call = rt.sampler.controller().in_tool_call();

        const std::optional<int32_t> forced = rt.sampler.next_forced_token();
        dp.is_reasoning_forced = forced.has_value();
        if (!dp.is_reasoning_forced && rt.llg.has_matcher()) {
            dp.grammar_active = rt.llg.is_active_for_phase(dp.pre_phase);
            dp.is_idle_fork = rt.llg.needs_idle_fork_handling(dp.pre_phase);
        }

        const int rem_ctx = std::max(0, config_.max_context_tokens - slot.kv_len);
        const int rem_gen = std::max(0, slot.max_new_tokens - slot.generated_tokens);
        const int chunk_extra = std::max(0, config_.max_chunk_tokens - 1);
        const bool block_spec = dp.is_reasoning_forced || dp.is_idle_fork || slot.grammar.stopped ||
                                dp.pre_phase == sampling::ReasoningPhase::Forcing ||
                                dp.pre_phase == sampling::ReasoningPhase::WaitingUtf8;
        const int slot_max_k = block_spec
                                   ? 0
                                   : std::min({speculative::kMaxSpecDraftTokens, chunk_extra,
                                               std::max(0, rem_ctx - 1), std::max(0, rem_gen - 1)});
        if (slot_max_k <= 0) {
            continue;
        }

        const bool can_use_neural = neural_ready &&
                                    (!drafter->requires_target_x_norm() ||
                                     (rt.has_last_x_norm && d_slot_last_x_norm_ != nullptr)) &&
                                    slot.kv_len > 0 && slot.last_token_id >= 0 &&
                                    slot.last_token_id < vocab_size;
        const speculative::DraftPolicyRequest pol_req{
            .slot_idx = slot_idx,
            .max_draft_len = slot_max_k,
            .active_batch_size = static_cast<int>(initial_slot_count),
            .grammar_forbids_suffix = false,
            .grammar_forbids_neural = !can_use_neural,
        };
        decisions[s] = draft_policy_.choose_draft(pol_req, suffix_drafter_.get());

        if (forced_verify_mode_ != speculative::ForcedVerifyMode::Normal &&
            decisions[s].target_k == 0) {
            if (can_use_neural) {
                decisions[s].source = speculative::DraftSource::Neural;
                const int forced_width =
                    (drafter->cost_model() == speculative::DraftCostModel::FixedBlock)
                        ? drafter->max_draft_tokens()
                        : 4;
                decisions[s].target_k = std::min(forced_width, slot_max_k);
            } else if (suffix_drafter_ != nullptr) {
                speculative::DraftProposal forced_prop{};
                if (suffix_drafter_->propose(slot_idx, slot_max_k, forced_prop) &&
                    forced_prop.draft_len > 0) {
                    decisions[s].source = speculative::DraftSource::Suffix;
                    decisions[s].target_k = forced_prop.draft_len;
                    decisions[s].suffix_proposal = forced_prop;
                }
            }
        }
        requested_k[s] = std::max(0, decisions[s].target_k);
    }

    if (const warp_status_t st =
            speculative::allocate_batch_draft_budgets(requested_k, kMaxSpecBatchRows, granted_k);
        st != WARP_OK) {
        return st;
    }

    std::vector<size_t> neural_plan_indices;
    std::vector<speculative::NeuralDraftRequest> neural_reqs;
    int prob_slot_count = 0;
    int total_prob_rows = 0;

    for (size_t s = 0U; s < initial_slot_count; ++s) {
        SlotDraftPlan& dp = draft_plans[s];
        const int k = granted_k[s];
        if (k <= 0) {
            continue;
        }
        if (decisions[s].source == speculative::DraftSource::Suffix) {
            dp.source = speculative::DraftSource::Suffix;
            dp.draft_len = std::min(k, decisions[s].suffix_proposal.draft_len);
            for (int j = 0; j < dp.draft_len; ++j) {
                dp.tokens[static_cast<size_t>(j)] =
                    decisions[s].suffix_proposal.token_ids[static_cast<size_t>(j)];
            }
        } else if (decisions[s].source == speculative::DraftSource::Neural && neural_ready) {
            const SlotRuntime& rt = slot_rt_[dp.slot_idx];
            const sampling::SamplingParams& sp = rt.sampler.sampling_params();
            const bool want_probs =
                (forced_verify_mode_ == speculative::ForcedVerifyMode::Normal) &&
                (sp.temperature > 0.0F) && (sp.top_k != 1) &&
                drafter->provides_draft_distributions();
            if (want_probs) {
                ++prob_slot_count;
                total_prob_rows += k;
            }
            neural_plan_indices.push_back(s);
        }
    }

    if (!neural_plan_indices.empty()) {
        if (prob_slot_count > 1) {
            if (const warp_status_t st = ensure_spec_draft_logits_buffer(total_prob_rows);
                st != WARP_OK) {
                return st;
            }
        }

        auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
        StreamSyncOnExit sync_on_exit(stream_);

        std::byte* h_base = host_stage_ptr();
        if (frozen_views.last_swa_group_idx >= 0 || frozen_views.last_global_group_idx >= 0) {
            for (const size_t s : neural_plan_indices) {
                const size_t slot_idx = draft_plans[s].slot_idx;
                pack_slot_block_tables(slot_idx, core_.slot(slot_idx).kv_state);
            }
        }

        const uint32_t* d_last_swa_tbl = nullptr;
        if (frozen_views.last_swa_group_idx >= 0 && swa_layer_stride_entries_ > 0) {
            const size_t layer_off = static_cast<size_t>(frozen_views.last_swa_group_idx) *
                                     static_cast<size_t>(swa_layer_stride_entries_) *
                                     sizeof(uint32_t);
            const size_t copy_bytes =
                static_cast<size_t>(swa_layer_stride_entries_) * sizeof(uint32_t);
            if (const cudaError_t err =
                    cudaMemcpyAsync(d_stage_base_ + stage_layout_.swa_tables_off + layer_off,
                                    h_base + stage_layout_.swa_tables_off + layer_off, copy_bytes,
                                    cudaMemcpyHostToDevice, stream_);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            d_last_swa_tbl = reinterpret_cast<const uint32_t*>(
                d_stage_base_ + stage_layout_.swa_tables_off + layer_off);
        }

        const uint32_t* d_last_global_tbl = nullptr;
        if (frozen_views.last_global_group_idx >= 0 && global_layer_stride_entries_ > 0) {
            const size_t layer_off = static_cast<size_t>(frozen_views.last_global_group_idx) *
                                     static_cast<size_t>(global_layer_stride_entries_) *
                                     sizeof(uint32_t);
            const size_t copy_bytes =
                static_cast<size_t>(global_layer_stride_entries_) * sizeof(uint32_t);
            if (const cudaError_t err =
                    cudaMemcpyAsync(d_stage_base_ + stage_layout_.global_tables_off + layer_off,
                                    h_base + stage_layout_.global_tables_off + layer_off,
                                    copy_bytes, cudaMemcpyHostToDevice, stream_);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            d_last_global_tbl = reinterpret_cast<const uint32_t*>(
                d_stage_base_ + stage_layout_.global_tables_off + layer_off);
        }
        sync_on_exit.arm();

        neural_reqs.reserve(neural_plan_indices.size());
        int prob_row_cursor = 0;
        for (const size_t s : neural_plan_indices) {
            const SlotDraftPlan& dp = draft_plans[s];
            const RequestSlot& slot = core_.slot(dp.slot_idx);
            const SlotRuntime& rt = slot_rt_[dp.slot_idx];
            const sampling::SamplingParams& sp = rt.sampler.sampling_params();
            const int k = granted_k[s];
            const bool want_probs =
                (forced_verify_mode_ == speculative::ForcedVerifyMode::Normal) &&
                (sp.temperature > 0.0F) && (sp.top_k != 1) &&
                drafter->provides_draft_distributions();
            const bool want_sparse_topk =
                (forced_verify_mode_ == speculative::ForcedVerifyMode::Normal) &&
                (sp.temperature > 0.0F) && (sp.top_k != 1) &&
                drafter->provides_sparse_topk_distributions();
            const bool want_stochastic = want_probs || want_sparse_topk;
            float* logits_dst = nullptr;
            if (want_probs && prob_slot_count > 1) {
                logits_dst =
                    reinterpret_cast<float*>(spec_draft_logits_buf_.data) +
                    (static_cast<size_t>(prob_row_cursor) * static_cast<size_t>(vocab_size));
                prob_row_cursor += k;
            }
            neural_reqs.push_back(speculative::NeuralDraftRequest{
                .slot_idx = static_cast<int>(dp.slot_idx),
                .seq_id = static_cast<int>(dp.slot_idx),
                .draft_len = k,
                .anchor_position = slot.kv_len + rt.mrope_position_delta,
                .kv_len_before = slot.kv_len,
                .anchor_token_id = slot.last_token_id,
                .d_target_x_norm =
                    (d_slot_last_x_norm_ != nullptr) ? dev_slot_last_x_norm(dp.slot_idx) : nullptr,
                .kv =
                    speculative::NeuralDraftKvViews{
                        .d_swa_block_table = d_last_swa_tbl,
                        .d_global_block_table = d_last_global_tbl,
                        .max_swa_blocks_per_seq = max_swa_blocks_per_seq_,
                        .max_global_blocks_per_seq = max_global_blocks_per_seq_,
                    },
                .output_draft_probs = want_probs,
                .output_sparse_topk = want_sparse_topk,
                .d_draft_logits_out = logits_dst,
                .temperature = want_stochastic ? sp.temperature : 0.0F,
                .seed = want_stochastic ? sp.seed : 0ULL,
                .step_idx = want_stochastic ? static_cast<uint64_t>(slot.generated_tokens) : 0ULL,
            });
        }

        if (cooperative_preempt_enabled() &&
            preempt_cfg_.decode_mode != PreemptDecodeMode::MonolithicGraph) {
            if (const warp_status_t y_st =
                    maybe_yield_for_pipe_b(exec_guard, sync_on_exit.armed_flag());
                y_st != WARP_OK) {
                return y_st;
            }
            sync_on_exit.arm();
        }
        std::vector<speculative::NeuralDraftResult> neural_outs(neural_reqs.size());
        if (const warp_status_t st = drafter->draft_batch(neural_reqs, neural_outs, stream_);
            st != WARP_OK) {
            return st;
        }
        sync_on_exit.disarm();

        for (size_t i = 0U; i < neural_plan_indices.size(); ++i) {
            SlotDraftPlan& dp = draft_plans[neural_plan_indices[i]];
            const speculative::NeuralDraftResult& res = neural_outs[i];
            dp.source = speculative::DraftSource::Neural;
            dp.draft_len = std::min(res.proposal.draft_len, speculative::kMaxSpecDraftTokens);
            for (int j = 0; j < dp.draft_len; ++j) {
                dp.tokens[static_cast<size_t>(j)] = res.proposal.token_ids[static_cast<size_t>(j)];
            }
            dp.d_draft_logits = res.d_draft_logits;
            dp.d_draft_topk_ids = res.d_draft_topk_ids;
            dp.d_draft_topk_probs = res.d_draft_topk_probs;
            dp.draft_topk_k = res.draft_topk_k;
            dp.drafter_time_us = res.drafter_time_us;
        }
    }

    // Grammar pre-validation (SuffixDrafter and NeuralDrafter never bypass active grammar).
    for (SlotDraftPlan& dp : draft_plans) {
        int clean_len = 0;
        while (clean_len < dp.draft_len) {
            const int32_t tok = dp.tokens[static_cast<size_t>(clean_len)];
            if (tok < 0 || tok >= vocab_size) {
                break;
            }
            ++clean_len;
        }
        dp.draft_len = clean_len;

        if (!dp.grammar_active || dp.draft_len <= 0) {
            continue;
        }
        SlotRuntime& rt = slot_rt_[dp.slot_idx];
        std::array<uint32_t, static_cast<size_t>(speculative::kMaxSpecDraftTokens)> u32_toks{};
        for (int j = 0; j < dp.draft_len; ++j) {
            u32_toks[static_cast<size_t>(j)] =
                static_cast<uint32_t>(dp.tokens[static_cast<size_t>(j)]);
        }
        uint64_t val_ns = 0ULL;
        ++llg_validate_count_;
        const int32_t valid =
            rt.llg.validate_tokens(u32_toks.data(), static_cast<size_t>(dp.draft_len), &val_ns);
        dp.llg_cpu_ns += val_ns;
        record_llg_cpu_latency(val_ns);
        if (valid < 0) {
            dp.mask_error = true;
            dp.grammar_truncated = true;
            dp.draft_len = 0;
        } else if (valid < dp.draft_len) {
            llg_reject_count_ += static_cast<uint64_t>(dp.draft_len - valid);
            dp.draft_len = valid;
            dp.grammar_truncated = true;
        }
    }

    // ---- Stage 2: Target Verify Forward (NT = 1 + K, sum_i NT_i <= 16) ----
    std::vector<std::span<const int32_t>> per_slot_drafts(static_cast<size_t>(config_.max_batch));
    std::vector<size_t> slot_to_plan_idx(static_cast<size_t>(config_.max_batch),
                                         initial_slot_count);
    for (size_t s = 0U; s < initial_slot_count; ++s) {
        const SlotDraftPlan& dp = draft_plans[s];
        slot_to_plan_idx[dp.slot_idx] = s;
        if (dp.draft_len > 0) {
            per_slot_drafts[dp.slot_idx] =
                std::span<const int32_t>(dp.tokens.data(), static_cast<size_t>(dp.draft_len));
        }
    }

    StepPlan step_plan{};
    if (const warp_status_t st = core_.build_speculative_decode_step(per_slot_drafts, step_plan);
        st != WARP_OK) {
        return st;
    }
    if (step_plan.kind != StepKind::DecodeBatch) {
        return dispatch_step_plan(step_plan, on_event);
    }

    const DecodePlan& plan = step_plan.decode;
    SpecStepRollbackGuard rollback_guard(core_, plan);
    ScopedBoolFlag in_spec_guard(in_spec_step_);

    const int live_rows = plan.live_rows;
    const size_t slot_count = plan.slot_indices.size();
    const BackendAttnGeometry spec_attn_geom = backend_->attn_geometry();
    bool launch_graph = plan.use_cuda_graph && spec_attn_geom.supports_full_resident_graphs &&
                        !spec_attn_geom.has_recurrent_state;

    std::vector<int> spec_consumed_drafts(slot_count, 0);
    std::vector<int> slot_llg_stopped_at_draft(slot_count, -1);
    std::vector<uint8_t> slot_needs_mask(slot_count, 0U);
    std::vector<uint8_t> slot_mask_error(slot_count, 0U);
    std::vector<uint8_t> slot_is_idle_fork(slot_count, 0U);
    std::vector<uint8_t> slot_is_reasoning_forced(slot_count, 0U);
    std::vector<uint64_t> slot_llg_cpu_ns(slot_count, 0ULL);

    auto rollback_spec_llg = [&]() noexcept {
        for (size_t s = 0U; s < slot_count; ++s) {
            if (spec_consumed_drafts[s] > 0) {
                SlotRuntime& rt = slot_rt_[plan.slot_indices[s]];
                if (rt.llg.has_matcher() && !rt.llg.is_error()) {
                    (void)rt.llg.rollback(static_cast<size_t>(spec_consumed_drafts[s]));
                }
                spec_consumed_drafts[s] = 0;
            }
        }
    };

    if (!captured_graphs_.empty() && use_segmented_decode_graphs() != graphs_captured_segmented_) {
        invalidate_graphs();
    }

    float verify_ms = 0.0F;
    {
        auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
        StreamSyncOnExit sync_on_exit(stream_);

        const int bucket_rows = launch_graph ? plan.graph_bucket_rows : live_rows;
        if (launch_graph && !captured_graphs_.contains(bucket_rows)) {
            if (core_.should_capture_graph(bucket_rows)) {
                if (const warp_status_t st = capture_decode_graph(bucket_rows); st != WARP_OK) {
                    core_.release_captured_graph(bucket_rows);
                    return st;
                }
            } else {
                launch_graph = false;
            }
        }

        std::byte* base = host_stage_ptr();
        auto* tok_ids = reinterpret_cast<int32_t*>(base + stage_layout_.token_ids_off);
        auto* positions = reinterpret_cast<int32_t*>(base + stage_layout_.positions_off);
        auto* kv_lens = reinterpret_cast<int32_t*>(base + stage_layout_.kv_lens_off);
        auto* row_to_seq = reinterpret_cast<int32_t*>(base + stage_layout_.row_to_seq_off);
        auto* bias_dst =
            reinterpret_cast<sampling::LogitBiasEntry*>(base + stage_layout_.bias_entries_off);
        sampling::SpecVerifyRowParams* h_spec_params = host_spec_row_params_ptr();

        for (int r = 0; r < live_rows; ++r) {
            const auto ru = static_cast<size_t>(r);
            const int32_t seq_idx = plan.row_to_seq[ru];
            const int32_t delta = (seq_idx >= 0 && static_cast<size_t>(seq_idx) < slot_rt_.size())
                                      ? slot_rt_[static_cast<size_t>(seq_idx)].mrope_position_delta
                                      : 0;
            tok_ids[r] = plan.token_ids[ru];
            positions[r] = plan.positions[ru] + delta;
            kv_lens[r] = plan.kv_lens[ru];
            row_to_seq[r] = seq_idx;
        }
        for (int r = live_rows; r < bucket_rows; ++r) {
            tok_ids[r] = -1;
            positions[r] = -1;
            kv_lens[r] = 0;
            row_to_seq[r] = -1;
        }

        size_t bias_cursor = 0U;
        uint32_t max_top_lp = 0U;
        bool any_needs_mask = false;

        for (size_t s = 0U; s < slot_count; ++s) {
            const DecodeSlotSlice& sl = plan.slot_slices[s];
            const RequestSlot& slot = core_.slot(sl.slot_idx);
            SlotRuntime& rt = slot_rt_[sl.slot_idx];
            const size_t dp_idx = slot_to_plan_idx[sl.slot_idx];
            const SlotDraftPlan* dp =
                (dp_idx < draft_plans.size()) ? &draft_plans[dp_idx] : nullptr;

            pack_slot_block_tables(sl.slot_idx, slot.kv_state);

            const std::optional<int32_t> forced = rt.sampler.next_forced_token();
            slot_is_reasoning_forced[s] = forced.has_value() ? 1U : 0U;
            if (dp != nullptr) {
                slot_mask_error[s] = dp->mask_error ? 1U : 0U;
                slot_is_idle_fork[s] = dp->is_idle_fork ? 1U : 0U;
                slot_llg_cpu_ns[s] = dp->llg_cpu_ns;
                if (!forced.has_value() && (dp->grammar_active || dp->is_idle_fork)) {
                    slot_needs_mask[s] = 1U;
                    any_needs_mask = true;
                }
            }

            const std::vector<sampling::LogitBiasEntry> biases = rt.sampler.effective_logit_bias();
            if (bias_cursor + biases.size() > max_bias_entries_) {
                return WARP_ERR_INVALID_ARG;
            }
            if (!biases.empty()) {
                std::memcpy(bias_dst + bias_cursor, biases.data(),
                            biases.size() * sizeof(sampling::LogitBiasEntry));
            }
            const sampling::DeviceLogitBiasSlice bias_slice{
                .offset = static_cast<int32_t>(bias_cursor),
                .count = static_cast<int32_t>(biases.size()),
            };
            bias_cursor += biases.size();

            const sampling::SamplingParams& sp = rt.sampler.sampling_params();
            max_top_lp = std::max(max_top_lp, sp.top_logprobs);

            const int draft_k = sl.spec_draft_count;
            const float* slot_draft_logits =
                (dp != nullptr && dp->source == speculative::DraftSource::Neural)
                    ? dp->d_draft_logits
                    : nullptr;
            const bool grammar_disarms_sparse =
                (slot_needs_mask[s] != 0U) || (dp != nullptr && dp->grammar_truncated);
            const uint8_t slot_topk_k =
                (!grammar_disarms_sparse && dp != nullptr &&
                 dp->source == speculative::DraftSource::Neural && dp->draft_topk_k > 0U &&
                 dp->d_draft_topk_ids != nullptr && dp->d_draft_topk_probs != nullptr)
                    ? dp->draft_topk_k
                    : 0U;

            for (int j = 0; j < sl.row_count; ++j) {
                const int r = sl.start_row + j;
                const bool is_draft_row = (j < draft_k);
                const int32_t draft_tok =
                    is_draft_row ? plan.token_ids[static_cast<size_t>(r + 1)] : -1;
                const float* row_draft_logits =
                    (is_draft_row && slot_draft_logits != nullptr)
                        ? (slot_draft_logits +
                           (static_cast<size_t>(j) * static_cast<size_t>(vocab_size)))
                        : nullptr;
                const bool use_sparse_topk = is_draft_row && (slot_topk_k > 0U);
                const int32_t* row_topk_ids =
                    use_sparse_topk ? (dp->d_draft_topk_ids +
                                       (static_cast<size_t>(j) * static_cast<size_t>(slot_topk_k)))
                                    : nullptr;
                const float* row_topk_probs =
                    use_sparse_topk ? (dp->d_draft_topk_probs +
                                       (static_cast<size_t>(j) * static_cast<size_t>(slot_topk_k)))
                                    : nullptr;
                const bool use_full = (!use_sparse_topk) && (row_draft_logits != nullptr);
                const sampling::SpecRejectMode reject_mode =
                    use_sparse_topk ? sampling::SpecRejectMode::SparseTopK
                                    : (use_full ? sampling::SpecRejectMode::FullDistribution
                                                : sampling::SpecRejectMode::PointMass);

                h_spec_params[r] = sampling::SpecVerifyRowParams{
                    .sample_params =
                        sampling::DeviceSamplingRowParams{
                            .temperature = sp.temperature,
                            .top_k = sp.top_k,
                            .top_p = sp.top_p,
                            .min_p = sp.min_p,
                            .seed = sp.seed,
                            .step_idx = rt.sampling_step_idx + static_cast<uint64_t>(j),
                            .top_logprobs = sp.top_logprobs,
                            .forced_token_id = (j == 0) ? forced.value_or(-1) : -1,
                            .bias_slice = bias_slice,
                            .d_bitmask = (slot_needs_mask[s] != 0U && slot_mask_error[s] == 0U)
                                             ? dev_spec_bitmask_ptr(static_cast<size_t>(r))
                                             : nullptr,
                            .flags = 0U,
                        },
                    .draft_token_id = draft_tok,
                    .d_draft_logits = row_draft_logits,
                    .draft_temperature = (sp.temperature > 0.0F) ? sp.temperature : 1.0F,
                    .reject_mode = static_cast<uint8_t>(reject_mode),
                    .forced_mode = static_cast<uint8_t>(forced_verify_mode_),
                    .d_draft_topk_ids = row_topk_ids,
                    .d_draft_topk_probs = row_topk_probs,
                    .draft_topk_k = static_cast<uint8_t>(use_sparse_topk ? slot_topk_k : 0U),
                };
            }
        }

        if (const warp_status_t st = upload_stage_async(stage_layout_.total_bytes); st != WARP_OK) {
            return st;
        }
        if (const cudaError_t err = cudaMemcpyAsync(d_spec_row_params_, h_spec_params,
                                                    static_cast<size_t>(live_rows) *
                                                        sizeof(sampling::SpecVerifyRowParams),
                                                    cudaMemcpyHostToDevice, stream_);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        sync_on_exit.arm();

        const auto verify_t0 = std::chrono::steady_clock::now();

        const DecodeRunArgs eager_args{
            .d_token_ids =
                reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.token_ids_off),
            .d_positions =
                reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.positions_off),
            .d_kv_lens =
                reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.kv_lens_off),
            .d_row_to_seq =
                reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.row_to_seq_off),
            .d_swa_block_tables =
                reinterpret_cast<const uint32_t*>(d_stage_base_ + stage_layout_.swa_tables_off),
            .d_global_block_tables =
                reinterpret_cast<const uint32_t*>(d_stage_base_ + stage_layout_.global_tables_off),
            .max_swa_blocks_per_seq = max_swa_blocks_per_seq_,
            .max_global_blocks_per_seq = max_global_blocks_per_seq_,
            .swa_layer_stride_entries = swa_layer_stride_entries_,
            .global_layer_stride_entries = global_layer_stride_entries_,
            .total_rows = live_rows,
            .max_kv_len = plan.max_kv_len,
            .d_final_norm_out_optional = d_decode_x_norm_buf_,
            .trace_hooks = trace_hooks_,
            .layer_range = {},
            .mutate_state = true,
            .is_speculative_verify = true,
        };
        if (drafter != nullptr && drafter->is_ready() && drafter->uses_layer_taps()) {
            if (cooperative_preempt_enabled() &&
                preempt_cfg_.decode_mode != PreemptDecodeMode::MonolithicGraph) {
                if (const warp_status_t y_st =
                        maybe_yield_for_pipe_b(exec_guard, sync_on_exit.armed_flag());
                    y_st != WARP_OK) {
                    return y_st;
                }
                sync_on_exit.arm();
            }
            if (const warp_status_t fst = drafter->flush_pending_taps(stream_); fst != WARP_OK) {
                return fst;
            }
        }
        if (const warp_status_t st = launch_decode_forward(eager_args, launch_graph, bucket_rows,
                                                           exec_guard, sync_on_exit.armed_flag());
            st != WARP_OK) {
            return st;
        }

        // ---- Stage 3a: Overlapped per-row llguidance mask_j computation & H2D upload ----
        if (any_needs_mask) {
            bool any_mask_copied = false;
            StreamSyncOnExit mask_sync_on_exit(mask_copy_stream_);

            for (size_t s = 0U; s < slot_count; ++s) {
                if (slot_needs_mask[s] == 0U || slot_mask_error[s] != 0U) {
                    continue;
                }
                const DecodeSlotSlice& sl = plan.slot_slices[s];
                SlotRuntime& rt = slot_rt_[sl.slot_idx];
                const int draft_k = sl.spec_draft_count;
                const bool idle_fork = (slot_is_idle_fork[s] != 0U);

                for (int j = 0; j < sl.row_count; ++j) {
                    const int r = sl.start_row + j;
                    uint32_t* const h_mask = host_spec_bitmask_ptr(static_cast<size_t>(r));

                    if (j > 0 && rt.llg.is_stopped_cleanly()) {
                        slot_llg_stopped_at_draft[s] = j - 1;
                        // Fill remaining unused row masks cleanly by copying the previous mask.
                        const uint32_t* prev_mask =
                            host_spec_bitmask_ptr(static_cast<size_t>(r - 1));
                        for (int rem = j; rem < sl.row_count; ++rem) {
                            const int rr = sl.start_row + rem;
                            uint32_t* dst_m = host_spec_bitmask_ptr(static_cast<size_t>(rr));
                            std::memcpy(dst_m, prev_mask, mask_bytes_per_slot_);
                            if (const cudaError_t err =
                                    cudaMemcpyAsync(dev_spec_bitmask_ptr(static_cast<size_t>(rr)),
                                                    dst_m, mask_bytes_per_slot_,
                                                    cudaMemcpyHostToDevice, mask_copy_stream_);
                                err != cudaSuccess) {
                                rollback_spec_llg();
                                return cuda_to_warp(err);
                            }
                            mask_sync_on_exit.arm();
                            any_mask_copied = true;
                        }
                        break;
                    }

                    ++llg_mask_count_;
                    const auto t0 = std::chrono::steady_clock::now();
                    const warp_status_t mask_st = rt.llg.compute_step_mask_checked(
                        h_mask, mask_bytes_per_slot_, vocab_size, idle_fork, dialect);
                    const auto t1 = std::chrono::steady_clock::now();
                    slot_llg_cpu_ns[s] += static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
                    if (mask_st != WARP_OK) {
                        slot_mask_error[s] = 1U;
                        break;
                    }
                    if (const cudaError_t err = cudaMemcpyAsync(
                            dev_spec_bitmask_ptr(static_cast<size_t>(r)), h_mask,
                            mask_bytes_per_slot_, cudaMemcpyHostToDevice, mask_copy_stream_);
                        err != cudaSuccess) {
                        rollback_spec_llg();
                        return cuda_to_warp(err);
                    }
                    mask_sync_on_exit.arm();
                    any_mask_copied = true;

                    if (j < draft_k) {
                        const int32_t draft_tok = plan.token_ids[static_cast<size_t>(r + 1)];
                        const auto ct0 = std::chrono::steady_clock::now();
                        const warp_status_t c_st =
                            rt.llg.consume_token(static_cast<uint32_t>(draft_tok));
                        const auto ct1 = std::chrono::steady_clock::now();
                        slot_llg_cpu_ns[s] += static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(ct1 - ct0)
                                .count());
                        if (c_st != WARP_OK) {
                            slot_mask_error[s] = 1U;
                            break;
                        }
                        ++spec_consumed_drafts[s];
                    }
                }
            }

            if (any_mask_copied) {
                if (const cudaError_t err = cudaEventRecord(mask_ready_event_, mask_copy_stream_);
                    err != cudaSuccess) {
                    rollback_spec_llg();
                    return cuda_to_warp(err);
                }
                if (const cudaError_t err = cudaStreamWaitEvent(stream_, mask_ready_event_, 0U);
                    err != cudaSuccess) {
                    rollback_spec_llg();
                    return cuda_to_warp(err);
                }
                mask_sync_on_exit.disarm();
            }
        }

        // ---- Stage 3b: GPU Lossless Speculative Verification & Residual Resampling ----
        if (cooperative_preempt_enabled() &&
            preempt_cfg_.decode_mode != PreemptDecodeMode::MonolithicGraph) {
            if (const warp_status_t y_st =
                    maybe_yield_for_pipe_b(exec_guard, sync_on_exit.armed_flag());
                y_st != WARP_OK) {
                rollback_spec_llg();
                return y_st;
            }
            sync_on_exit.arm();
        }
        {
            const PdlScope pdl_scope;
            const auto* d_bias_entries = reinterpret_cast<const sampling::LogitBiasEntry*>(
                d_stage_base_ + stage_layout_.bias_entries_off);
            if (const warp_status_t st = sampling::speculative_verify_and_resample_f32(
                    backend_->output_buffers().d_decode_logits, d_spec_row_params_, d_bias_entries,
                    d_spec_results_, d_sampling_scratch_, d_sampling_scratch_bytes_, live_rows,
                    vocab_size, max_top_lp, backend_->attn_geometry().final_logit_softcap, stream_);
                st != WARP_OK) {
                rollback_spec_llg();
                return st;
            }
        }

        if (const cudaError_t err = cudaMemcpyAsync(host_spec_results_ptr(), d_spec_results_,
                                                    static_cast<size_t>(live_rows) *
                                                        sizeof(sampling::SpecVerifyRowOutput),
                                                    cudaMemcpyDeviceToHost, stream_);
            err != cudaSuccess) {
            rollback_spec_llg();
            return cuda_to_warp(err);
        }

        const cudaError_t sync_err = cudaStreamSynchronize(stream_);
        sync_on_exit.disarm();
        if (sync_err != cudaSuccess) {
            rollback_spec_llg();
            return cuda_to_warp(sync_err);
        }

        const auto verify_t1 = std::chrono::steady_clock::now();
        verify_ms = static_cast<float>(
                        std::chrono::duration_cast<std::chrono::microseconds>(verify_t1 - verify_t0)
                            .count()) *
                    1.0e-3F;
    }

    // ---- Stage 3c: Host prefix accept/reject walk & LlgSlotController synchronization ----
    struct SlotCommitBuffers {
        std::array<int32_t, static_cast<size_t>(kMaxSpecVerifyRows)> tokens{};
        std::array<float, static_cast<size_t>(kMaxSpecVerifyRows)> logprobs{};
        std::array<uint32_t, static_cast<size_t>(kMaxSpecVerifyRows)> top_counts{};
        std::array<std::array<sampling::TopLogprobEntry, sampling::kMaxTopLogprobs>,
                   static_cast<size_t>(kMaxSpecVerifyRows)>
            top_logprobs{};
        std::array<uint8_t, static_cast<size_t>(kMaxSpecVerifyRows)> grammar_mutated{};
        std::array<uint8_t, static_cast<size_t>(kMaxSpecVerifyRows)> is_forced{};
        std::array<warp_finish_reason_t, static_cast<size_t>(kMaxSpecVerifyRows)> finish_reasons{};
        int count = 0;
        int accepted_drafts = 0;
        int grammar_consumed_total = 0;
        bool slot_grammar_mutated = false;
        bool bypassed_idle_thought = false;
        bool cancelled = false;
        warp_status_t error_status = WARP_OK;
    };

    std::vector<SlotCommitBuffers> commit_bufs(slot_count);
    std::vector<SpecSlotCommitInput> commit_inputs(slot_count);
    const sampling::SpecVerifyRowOutput* h_results = host_spec_results_ptr();

    for (size_t s = 0U; s < slot_count; ++s) {
        const DecodeSlotSlice& sl = plan.slot_slices[s];
        const RequestSlot& slot = core_.slot(sl.slot_idx);
        SlotRuntime& rt = slot_rt_[sl.slot_idx];
        SlotCommitBuffers& cb = commit_bufs[s];
        const size_t dp_idx = slot_to_plan_idx[sl.slot_idx];
        const SlotDraftPlan* dp = (dp_idx < draft_plans.size()) ? &draft_plans[dp_idx] : nullptr;
        const int draft_k = sl.spec_draft_count;

        if (pending_cancel_ids_.erase(slot.request_id) > 0U) {
            if (spec_consumed_drafts[s] > 0 && rt.llg.has_matcher() && !rt.llg.is_error()) {
                (void)rt.llg.rollback(static_cast<size_t>(spec_consumed_drafts[s]));
            }
            cb.cancelled = true;
            SpecSlotCommitInput cancel_in{};
            cancel_in.slot_idx = sl.slot_idx;
            cancel_in.sampler = &rt.sampler;
            cancel_in.sampling_step_idx = &rt.sampling_step_idx;
            cancel_in.cancelled = true;
            commit_inputs[s] = cancel_in;
            continue;
        }

        if (slot_mask_error[s] != 0U) {
            if (spec_consumed_drafts[s] > 0 && rt.llg.has_matcher() && !rt.llg.is_error()) {
                (void)rt.llg.rollback(static_cast<size_t>(spec_consumed_drafts[s]));
            }
            cb.error_status = WARP_ERR_GRAMMAR;
            cb.slot_grammar_mutated = true;
            SpecSlotCommitInput err_in{};
            err_in.slot_idx = sl.slot_idx;
            err_in.sampler = &rt.sampler;
            err_in.sampling_step_idx = &rt.sampling_step_idx;
            err_in.grammar_mutated = true;
            err_in.error_status = WARP_ERR_GRAMMAR;
            commit_inputs[s] = err_in;
            continue;
        }

        int accepted = 0;
        for (int j = 0; j < draft_k; ++j) {
            const sampling::SpecVerifyRowOutput& out = h_results[sl.start_row + j];
            if (out.accepted != 0U) {
                ++accepted;
            } else {
                break;
            }
        }

        bool stopped_on_accepted_draft = false;
        int cand_count = accepted + 1;
        if (slot_llg_stopped_at_draft[s] >= 0 && accepted >= (slot_llg_stopped_at_draft[s] + 1)) {
            accepted = slot_llg_stopped_at_draft[s] + 1;
            cand_count = accepted;
            stopped_on_accepted_draft = true;
        }

        cb.count = cand_count;
        cb.accepted_drafts = accepted;

        for (int j = 0; j < cand_count; ++j) {
            const sampling::SamplingTokenResult& tres = h_results[sl.start_row + j].token_result;
            const auto ju = static_cast<size_t>(j);
            cb.tokens[ju] = tres.sampled_id;
            cb.logprobs[ju] = tres.sampled_logprob;
            cb.top_counts[ju] = tres.top_count;
            cb.top_logprobs[ju] = tres.top_entries;
            cb.is_forced[ju] = (j == 0 && slot_is_reasoning_forced[s] != 0U) ? 1U : 0U;
            cb.finish_reasons[ju] = WARP_FINISH_NONE;
        }

        if (slot_needs_mask[s] != 0U) {
            if (slot_is_idle_fork[s] != 0U) {
                const std::optional<int32_t> thought_tok =
                    rt.llg.expected_idle_thought_token(dialect);
                if (thought_tok.has_value() && cb.tokens[0] == *thought_tok) {
                    cb.bypassed_idle_thought = true;
                    rt.llg.observe_idle_thought_token();
                } else {
                    const auto ct0 = std::chrono::steady_clock::now();
                    const warp_status_t c_st =
                        rt.llg.consume_token(static_cast<uint32_t>(cb.tokens[0]));
                    const auto ct1 = std::chrono::steady_clock::now();
                    slot_llg_cpu_ns[s] += static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(ct1 - ct0).count());
                    if (c_st != WARP_OK) {
                        cb.error_status = WARP_ERR_GRAMMAR;
                    } else {
                        cb.grammar_consumed_total = 1;
                        if (rt.llg.is_stopped_cleanly()) {
                            cb.finish_reasons[0] = WARP_FINISH_GRAMMAR_STOP;
                        }
                    }
                }
            } else if (stopped_on_accepted_draft) {
                cb.grammar_consumed_total = cand_count;
                cb.finish_reasons[static_cast<size_t>(cand_count - 1)] = WARP_FINISH_GRAMMAR_STOP;
            } else {
                const int rollback_n = spec_consumed_drafts[s] - accepted;
                const auto ct0 = std::chrono::steady_clock::now();
                warp_status_t g_st = WARP_OK;
                if (rollback_n > 0) {
                    g_st = rt.llg.rollback(static_cast<size_t>(rollback_n));
                }
                if (g_st == WARP_OK) {
                    const int32_t bonus_tok = cb.tokens[static_cast<size_t>(accepted)];
                    g_st = rt.llg.consume_token(static_cast<uint32_t>(bonus_tok));
                }
                const auto ct1 = std::chrono::steady_clock::now();
                slot_llg_cpu_ns[s] += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(ct1 - ct0).count());
                if (g_st != WARP_OK) {
                    cb.error_status = WARP_ERR_GRAMMAR;
                } else {
                    cb.grammar_consumed_total = accepted + 1;
                    if (rt.llg.is_stopped_cleanly()) {
                        cb.finish_reasons[static_cast<size_t>(accepted)] = WARP_FINISH_GRAMMAR_STOP;
                    }
                }
            }
        }

        const bool tok_mutated = (slot_needs_mask[s] != 0U) && !cb.bypassed_idle_thought;
        cb.slot_grammar_mutated = tok_mutated || (dp != nullptr && dp->grammar_truncated);
        for (int j = 0; j < cand_count; ++j) {
            cb.grammar_mutated[static_cast<size_t>(j)] = tok_mutated ? 1U : 0U;
        }

        const auto cnt_u = static_cast<size_t>(cb.count);
        commit_inputs[s] = SpecSlotCommitInput{
            .slot_idx = sl.slot_idx,
            .sampler = &rt.sampler,
            .sampling_step_idx = &rt.sampling_step_idx,
            .accepted_tokens = (cb.error_status == WARP_OK)
                                   ? std::span<const int32_t>(cb.tokens.data(), cnt_u)
                                   : std::span<const int32_t>{},
            .token_logprobs = (cb.error_status == WARP_OK)
                                  ? std::span<const float>(cb.logprobs.data(), cnt_u)
                                  : std::span<const float>{},
            .top_counts = (cb.error_status == WARP_OK)
                              ? std::span<const uint32_t>(cb.top_counts.data(), cnt_u)
                              : std::span<const uint32_t>{},
            .top_logprobs =
                (cb.error_status == WARP_OK)
                    ? std::span<
                          const std::array<sampling::TopLogprobEntry, sampling::kMaxTopLogprobs>>(
                          cb.top_logprobs.data(), cnt_u)
                    : std::span<
                          const std::array<sampling::TopLogprobEntry, sampling::kMaxTopLogprobs>>{},
            .token_grammar_mutated =
                (cb.error_status == WARP_OK)
                    ? std::span<const uint8_t>(cb.grammar_mutated.data(), cnt_u)
                    : std::span<const uint8_t>{},
            .token_is_forced = (cb.error_status == WARP_OK)
                                   ? std::span<const uint8_t>(cb.is_forced.data(), cnt_u)
                                   : std::span<const uint8_t>{},
            .token_finish_reasons =
                (cb.error_status == WARP_OK)
                    ? std::span<const warp_finish_reason_t>(cb.finish_reasons.data(), cnt_u)
                    : std::span<const warp_finish_reason_t>{},
            .grammar_mutated = cb.slot_grammar_mutated,
            .cancelled = false,
            .error_status = cb.error_status,
        };
    }

    // ---- Stage 4: DraftPolicy Online Update (excluding grammar_mutated windows from EWMA/K) ----
    for (size_t s = 0U; s < slot_count; ++s) {
        const SlotCommitBuffers& cb = commit_bufs[s];
        if (cb.cancelled || cb.error_status != WARP_OK) {
            continue;
        }
        const DecodeSlotSlice& sl = plan.slot_slices[s];
        const size_t dp_idx = slot_to_plan_idx[sl.slot_idx];
        const SlotDraftPlan* dp = (dp_idx < draft_plans.size()) ? &draft_plans[dp_idx] : nullptr;
        const speculative::PolicyStepObservation obs{
            .slot_idx = sl.slot_idx,
            .source = (dp != nullptr && sl.spec_draft_count > 0) ? dp->source
                                                                 : speculative::DraftSource::None,
            .drafted_tokens = sl.spec_draft_count,
            .accepted_tokens = std::min(cb.accepted_drafts, sl.spec_draft_count),
            .drafter_ms =
                (dp != nullptr) ? (static_cast<float>(dp->drafter_time_us) * 1.0e-3F) : 0.0F,
            .verify_ms = verify_ms,
            .grammar_mutated = cb.slot_grammar_mutated,
        };
        (void)draft_policy_.observe_step(obs);
    }

    // ---- Stage 5: Transactional commit_slots(KV) + x_norm capture + SuffixDrafter ingest ----
    std::vector<StepEvent> emitted_events;
    emitted_events.reserve(static_cast<size_t>(live_rows));
    auto collect_event = [&emitted_events](const StepEvent& ev) { emitted_events.push_back(ev); };

    std::vector<int32_t> slot_mrope_deltas(slot_count, 0);
    std::vector<uint64_t> slot_req_ids(slot_count, 0ULL);
    for (size_t s = 0U; s < slot_count; ++s) {
        const size_t slot_idx = plan.slot_slices[s].slot_idx;
        slot_mrope_deltas[s] = slot_rt_[slot_idx].mrope_position_delta;
        slot_req_ids[s] = core_.slot(slot_idx).request_id;
    }

    DecodePlan effective_plan = plan;
    effective_plan.use_cuda_graph = launch_graph;
    std::vector<SpecSlotCommitResult> commit_results;

    rollback_guard.disarm();
    const warp_status_t commit_st =
        core_.commit_slots(effective_plan, commit_inputs, collect_event, commit_results);
    in_spec_guard.release();
    if (commit_st != WARP_OK) {
        for (size_t s = 0U; s < slot_count; ++s) {
            const size_t slot_idx = plan.slot_slices[s].slot_idx;
            if (core_.slot(slot_idx).phase == SlotPhase::Free ||
                core_.slot(slot_idx).request_id != slot_req_ids[s]) {
                clear_slot_runtime(slot_idx);
            }
        }
        return commit_st;
    }

    std::vector<SlotCommitDesc> commits(slot_count);
    std::vector<speculative::NeuralCommitTapDesc> tap_commits;
    const bool commit_taps = (neural_ready && drafter->uses_layer_taps());
    if (commit_taps) {
        tap_commits.reserve(slot_count);
    }
    {
        const auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
        for (size_t s = 0U; s < slot_count; ++s) {
            const DecodeSlotSlice& sl = plan.slot_slices[s];
            const SpecSlotCommitResult& cr = commit_results[s];
            const SlotCommitBuffers& cb = commit_bufs[s];
            commits[s] = SlotCommitDesc{
                .slot_idx = sl.slot_idx,
                .request_id = cr.request_id,
                .committed_tokens = cr.actual_committed_count,
                .kv_len_after = cr.kv_len_after,
                .is_speculative = true,
                .slot_released = cr.slot_released,
            };

            if (cr.slot_released) {
                continue;
            }

            SlotRuntime& rt = slot_rt_[sl.slot_idx];
            if (cb.grammar_consumed_total > cr.actual_committed_count && rt.llg.has_matcher() &&
                !rt.llg.is_error()) {
                (void)rt.llg.rollback(
                    static_cast<size_t>(cb.grammar_consumed_total - cr.actual_committed_count));
            }

            if (cr.actual_committed_count > 0) {
                if (suffix_drafter_ != nullptr) {
                    (void)suffix_drafter_->ingest_tokens(
                        sl.slot_idx,
                        std::span<const int32_t>(cb.tokens.data(),
                                                 static_cast<size_t>(cr.actual_committed_count)));
                }
                if (commit_taps) {
                    tap_commits.push_back(speculative::NeuralCommitTapDesc{
                        .slot_idx = static_cast<int>(sl.slot_idx),
                        .decode_row_offset = sl.start_row,
                        .commit_pos0 = cr.kv_len_after - cr.actual_committed_count,
                        .committed_tokens = cr.actual_committed_count,
                    });
                }
                if (d_decode_x_norm_buf_ != nullptr && d_slot_last_x_norm_ != nullptr) {
                    const int last_row = sl.start_row + cr.actual_committed_count - 1;
                    const uint16_t* src_row =
                        d_decode_x_norm_buf_ +
                        (static_cast<size_t>(last_row) * static_cast<size_t>(hidden_size));
                    const size_t xnorm_bytes = static_cast<size_t>(hidden_size) * sizeof(uint16_t);
                    if (const cudaError_t err =
                            cudaMemcpyAsync(dev_slot_last_x_norm(sl.slot_idx), src_row, xnorm_bytes,
                                            cudaMemcpyDeviceToDevice, stream_);
                        err != cudaSuccess) {
                        return cuda_to_warp(err);
                    }
                    rt.has_last_x_norm = true;
                }
            }
        }
    }

    const warp_status_t be_commit_st = backend_->on_slots_committed(commits, stream_);
    warp_status_t tap_st = WARP_OK;
    if (be_commit_st == WARP_OK && !tap_commits.empty()) {
        const auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
        tap_st = drafter->on_slots_committed_taps(tap_commits, stream_);
    }
    warp_status_t snap_st = WARP_OK;
    if (RecurrentPrefixHooks* const rec_hooks = backend_->recurrent_prefix_hooks();
        be_commit_st == WARP_OK && tap_st == WARP_OK && rec_hooks != nullptr) {
        const auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
        for (size_t s = 0U; s < slot_count; ++s) {
            const DecodeSlotSlice& sl = plan.slot_slices[s];
            const PublishedPrefixInfo& pub = commit_results[s].published_prefix;
            if (pub.valid &&
                pub.published_tokens > slot_rt_[sl.slot_idx].last_published_prefix_tokens &&
                pub.published_tokens == commit_results[s].kv_len_after) {
                snap_st = rec_hooks->on_prefix_publish_snapshot(
                    sl.slot_idx, pub.hash, pub.published_tokens, slot_mrope_deltas[s], stream_);
                const cudaError_t sync_err = cudaStreamSynchronize(stream_);
                if (snap_st != WARP_OK) {
                    break;
                }
                if (sync_err != cudaSuccess) {
                    snap_st = cuda_to_warp(sync_err);
                    break;
                }
                slot_rt_[sl.slot_idx].last_published_prefix_tokens = pub.published_tokens;
            }
        }
    }

    for (size_t s = 0U; s < slot_count; ++s) {
        if (commit_results[s].slot_released) {
            clear_slot_runtime(plan.slot_slices[s].slot_idx);
        }
    }
    if (be_commit_st != WARP_OK) {
        return be_commit_st;
    }
    if (tap_st != WARP_OK) {
        return tap_st;
    }
    if (snap_st != WARP_OK) {
        return snap_st;
    }

    // ---- Stage 6: llg_matcher_compute_ff_tokens Enqueue & lazy tool trigger ----
    for (size_t s = 0U; s < slot_count; ++s) {
        const DecodeSlotSlice& sl = plan.slot_slices[s];
        const SpecSlotCommitResult& cr = commit_results[s];
        if (cr.slot_released) {
            if (slot_needs_mask[s] != 0U && !commit_bufs[s].bypassed_idle_thought &&
                commit_bufs[s].error_status == WARP_OK) {
                record_llg_cpu_latency(slot_llg_cpu_ns[s]);
            }
            continue;
        }
        SlotRuntime& rt = slot_rt_[sl.slot_idx];
        if (!rt.llg.has_matcher()) {
            continue;
        }
        const size_t dp_idx = slot_to_plan_idx[sl.slot_idx];
        const SlotDraftPlan* dp = (dp_idx < draft_plans.size()) ? &draft_plans[dp_idx] : nullptr;
        const bool was_in_tool_call = (dp != nullptr) ? dp->was_in_tool_call : false;
        const sampling::ReasoningPhase pre_phase =
            (dp != nullptr) ? dp->pre_phase : sampling::ReasoningPhase::Answer;

        const bool tool_just_triggered = rt.llg.config().lazy_tool_trigger &&
                                         !rt.llg.tool_triggered() && !was_in_tool_call &&
                                         rt.sampler.controller().in_tool_call();
        const bool thought_just_closed =
            (pre_phase != sampling::ReasoningPhase::Answer) &&
            (rt.sampler.phase() == sampling::ReasoningPhase::Answer) &&
            rt.llg.is_active_for_phase(sampling::ReasoningPhase::Answer);
        const bool grammar_active_now =
            (slot_needs_mask[s] != 0U && !commit_bufs[s].bypassed_idle_thought) ||
            tool_just_triggered || thought_just_closed;
        if (!grammar_active_now) {
            continue;
        }

        const auto find_last_event = [&](uint64_t req_id) -> StepEvent* {
            for (auto it = emitted_events.rbegin(); it != emitted_events.rend(); ++it) {
                if (it->request_id == req_id) {
                    return &(*it);
                }
            }
            return nullptr;
        };

        std::vector<int32_t> new_ff;
        bool grammar_err = false;
        const auto t0 = std::chrono::steady_clock::now();
        if (tool_just_triggered) {
            if (rt.llg.on_tool_trigger(dialect.tool_call_start_seq) != WARP_OK) {
                grammar_err = true;
            }
        }
        if (!grammar_err && !rt.llg.is_stopped_cleanly()) {
            if (rt.llg.compute_and_consume_ff_tokens(new_ff, kMaxFfTokensQuery) != WARP_OK) {
                grammar_err = true;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        slot_llg_cpu_ns[s] += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

        if (grammar_err) {
            if (StepEvent* ev = find_last_event(cr.request_id); ev != nullptr) {
                ev->status = WARP_ERR_GRAMMAR;
                ev->is_finished = true;
                ev->finish_reason = WARP_FINISH_ERROR;
            }
            (void)core_.cancel(cr.request_id);
            clear_slot_runtime(sl.slot_idx);
            continue;
        }

        record_llg_cpu_latency(slot_llg_cpu_ns[s]);

        const bool stopped_after_ff = rt.llg.is_stopped_cleanly();
        if (new_ff.empty() && stopped_after_ff) {
            if (StepEvent* ev = find_last_event(cr.request_id); ev != nullptr) {
                ev->is_finished = true;
                ev->finish_reason = WARP_FINISH_GRAMMAR_STOP;
            }
            (void)core_.cancel(cr.request_id);
            clear_slot_runtime(sl.slot_idx);
            continue;
        }
        if (!new_ff.empty()) {
            llg_ff_tokens_total_ += static_cast<uint64_t>(new_ff.size());
            core_.enqueue_ff_tokens(sl.slot_idx, new_ff, stopped_after_ff);
        }
    }

    if (on_event) {
        for (const StepEvent& ev : emitted_events) {
            on_event(ev);
        }
    }
    return WARP_OK;
}

warp_status_t SchedulerPipeA::dispatch_step_plan(const StepPlan& plan,
                                                 const StepCallback& on_event) {
    switch (plan.kind) {
    case StepKind::Idle:
        return WARP_OK;
    case StepKind::PrefillChunk:
        return execute_prefill_step(plan.prefill, on_event);
    case StepKind::DecodeBatch:
        return execute_decode_step(plan.decode, on_event);
    case StepKind::CapacityReject:
        pending_llg_.erase(plan.reject.request_id);
        pending_answer_now_.erase(plan.reject.request_id);
        pending_cancel_ids_.erase(plan.reject.request_id);
        if (plan.reject.slot_idx < slot_rt_.size() &&
            slot_rt_[plan.reject.slot_idx].request_id == plan.reject.request_id) {
            clear_slot_runtime(plan.reject.slot_idx);
        }
        if (on_event) {
            StepEvent ev{};
            ev.request_id = plan.reject.request_id;
            ev.token_id = -1;
            ev.status = plan.reject.status;
            ev.is_finished = true;
            ev.finish_reason = WARP_FINISH_ERROR;
            on_event(ev);
        }
        return WARP_OK;
    }
    return WARP_ERR_INTERNAL;
}

warp_status_t SchedulerPipeA::step(const StepCallback& on_event) {
    if (active_speculative_mode() != WARP_SPECULATIVE_DISABLED && !core_.has_pending_prefill()) {
        const std::vector<size_t> decode_slots = core_.active_decode_slots();
        if (!decode_slots.empty() &&
            decode_slots.size() < static_cast<size_t>(speculative::kMaxSpecBatchRows)) {
            const bool any_ff_pending =
                std::ranges::any_of(decode_slots, [this](size_t idx) noexcept {
                    return !core_.slot(idx).grammar.pending_ff_tokens.empty();
                });
            if (!any_ff_pending) {
                return execute_speculative_step(decode_slots, on_event);
            }
        }
    }

    StepPlan plan{};
    if (const warp_status_t st = core_.plan_next_step(plan); st != WARP_OK) {
        return st;
    }
    return dispatch_step_plan(plan, on_event);
}

warp_status_t SchedulerPipeA::run_until_idle(const StepCallback& on_event) {
    while (core_.has_active_or_waiting()) {
        if (const warp_status_t st = step(on_event); st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

warp_status_t SchedulerPipeA::cancel(uint64_t request_id) {
    const std::optional<size_t> slot_idx = core_.find_slot(request_id);
    if (in_spec_step_ && slot_idx.has_value() && core_.slot(*slot_idx).spec.kv_snapshot.active) {
        pending_cancel_ids_.insert(request_id);
        pending_llg_.erase(request_id);
        pending_answer_now_.erase(request_id);
        return WARP_OK;
    }
    const warp_status_t st = core_.cancel(request_id);
    if (st == WARP_OK) {
        pending_llg_.erase(request_id);
        pending_answer_now_.erase(request_id);
        pending_cancel_ids_.erase(request_id);
        if (slot_idx.has_value()) {
            clear_slot_runtime(*slot_idx);
        }
    }
    return st;
}

warp_status_t SchedulerPipeA::answer_now(uint64_t request_id) {
    const std::optional<size_t> slot_idx = core_.find_slot(request_id);
    if (!slot_idx.has_value()) {
        return WARP_ERR_INVALID_ARG;
    }
    SlotRuntime& rt = slot_rt_[*slot_idx];
    if (rt.initialized && rt.request_id == request_id) {
        rt.sampler.request_answer_now();
    } else {
        pending_answer_now_.insert(request_id);
    }
    return WARP_OK;
}

warp_status_t SchedulerPipeA::clear_cache() {
    if (stream_ != nullptr) {
        (void)cudaStreamSynchronize(stream_);
    }
    core_.clear_cache();
    if (RecurrentPrefixHooks* const hooks = backend_->recurrent_prefix_hooks(); hooks != nullptr) {
        hooks->clear_cache();
    }
    validate_ns_count_ = 0U;
    validate_ns_head_ = 0U;
    (void)backend_->runtime_refs().reservoir->trim_free_pool(0U);
    return WARP_OK;
}

warp_status_t SchedulerPipeA::score_forced(const ForcedScoreRequest& req, ForcedScoreResult& out) {
    out = ForcedScoreResult{};
    return score_forced_impl(req, nullptr, &out);
}

warp_status_t SchedulerPipeA::score_forced_chunks(const ForcedScoreRequest& req,
                                                  const ScoreChunkCallback& on_chunk) {
    if (!on_chunk) {
        return WARP_ERR_INVALID_ARG;
    }
    return score_forced_impl(req, &on_chunk, nullptr);
}

warp_status_t SchedulerPipeA::score_forced_impl(const ForcedScoreRequest& req,
                                                const ScoreChunkCallback* on_chunk,
                                                ForcedScoreResult* full_out) {
    const int32_t vocab_size = backend_->model_info().vocab_size;
    const int32_t hidden_size = backend_->model_info().hidden_size;

    const BackendOutputBuffers out_bufs = backend_->output_buffers();
    if (req.token_ids.size() < 2U ||
        std::cmp_greater(req.token_ids.size(), config_.max_context_tokens) || req.chunk_size <= 0 ||
        req.chunk_size > config_.max_chunk_tokens || req.lm_head_micro_batch <= 0 ||
        req.lm_head_micro_batch > out_bufs.max_logits_rows) {
        return WARP_ERR_INVALID_ARG;
    }
    for (const int32_t tok : req.token_ids) {
        if (tok < 0 || tok >= vocab_size) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    SequenceKvState seq_kv{};
    const SequenceKvReleaseGuard kv_guard(prefix_cache_, seq_kv);
    const MediaCapabilities media_caps = backend_->media_info().capabilities;
    const VisionCapabilities& vis_caps = media_caps.vision;

    const int total_tokens = static_cast<int>(req.token_ids.size());
    if (!req.media_spans.empty()) {
        if (const warp_status_t media_st =
                validate_media_span_capabilities(req.media_spans, vis_caps, media_caps.audio);
            media_st != WARP_OK) {
            return media_st;
        }
        if (req.chunk_size == 1 ||
            !validate_forced_score_media_spans(req.media_spans, total_tokens, req.chunk_size,
                                               vis_caps.vision_is_causal)) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    const bool use_cache = req.use_prefix_cache && config_.enable_prefix_cache;
    // Lookup on first N-1 tokens so hit_tokens <= N-2 (aligned down), guaranteeing >= 1 target.
    const std::span<const int32_t> lookup_tokens =
        std::span<const int32_t>(req.token_ids).first(req.token_ids.size() - 1U);
    const int hit_tokens =
        use_cache ? prefix_cache_.lookup_and_pin(lookup_tokens, seq_kv, req.media_spans) : 0;

    const bool has_recurrent = backend_->attn_geometry().has_recurrent_state;
    const size_t max_slots = slot_rt_.size();
    size_t score_slot_idx = max_slots;
    for (size_t i = 0U; i < max_slots; ++i) {
        if (core_.slot(i).phase == SlotPhase::Free && !slot_rt_[i].backend_slot_allocated) {
            score_slot_idx = i;
            break;
        }
    }
    if (score_slot_idx == max_slots) {
        if (has_recurrent) {
            return WARP_ERR_BUSY;
        }
        score_slot_idx = 0U;
    }

    const uint64_t score_req_id = req.request_id;
    RecurrentPrefixHooks* const rec_hooks = backend_->recurrent_prefix_hooks();
    BackendSlotGuard backend_slot_guard(rec_hooks, score_slot_idx, score_req_id);
    int32_t score_hit_mrope_delta = 0;
    int last_published_tokens = hit_tokens;
    {
        if (rec_hooks != nullptr) {
            const auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
            if (const warp_status_t st =
                    rec_hooks->on_slot_allocated(score_slot_idx, score_req_id, stream_);
                st != WARP_OK) {
                return st;
            }
            backend_slot_guard.mark_allocated();
            if (hit_tokens > 0 && seq_kv.matched_prefix_hash.has_value()) {
                if (const warp_status_t st = rec_hooks->on_prefix_hit_restore(
                        score_slot_idx, *seq_kv.matched_prefix_hash, hit_tokens,
                        score_hit_mrope_delta, stream_);
                    st != WARP_OK) {
                    (void)cudaStreamSynchronize(stream_);
                    return st;
                }
            }
        }
        if (hit_tokens > 0 && seq_kv.matched_prefix_hash.has_value() && !has_recurrent) {
            score_hit_mrope_delta =
                compute_mrope_delta_for_prefix(req.media_spans, vis_caps, 0, 0, hit_tokens);
        }
    }
    bool has_backend_media = false;
    if (!req.media_spans.empty()) {
        std::vector<MediaSpanDesc> uncached_spans;
        uncached_spans.reserve(req.media_spans.size());
        for (const MediaSpanDesc& span : req.media_spans) {
            const int span_end = span.token_offset + span.token_count;
            if (span_end > hit_tokens && span.token_offset < total_tokens) {
                uncached_spans.push_back(span);
            }
        }
        if (!uncached_spans.empty()) {
            if (const warp_status_t st =
                    encode_request_media_with_kv_eviction(score_req_id, uncached_spans);
                st != WARP_OK) {
                backend_->release_request_media(score_req_id);
                return st;
            }
            has_backend_media = true;
        }
        if (req.on_media_consumed) {
            req.on_media_consumed();
        }
    }
    MediaReleaseGuard media_release_guard(*backend_, score_req_id, has_backend_media);

    const int rem_tokens = total_tokens - hit_tokens;
    const int num_targets = std::max(0, (total_tokens - 1) - hit_tokens);
    const bool capture_logits = (full_out != nullptr) && req.capture_full_logits;
    const bool has_logit_hook =
        (full_out != nullptr) &&
        (trace_hooks_ != nullptr && trace_hooks_->on_lm_head_logits != nullptr);
    const bool need_post_softcap_logits = capture_logits || has_logit_hook;

    if (full_out != nullptr) {
        full_out->prefix_hit_tokens = static_cast<uint64_t>(hit_tokens);
        full_out->target_logprobs.reserve(static_cast<size_t>(num_targets));
        full_out->argmax_ids.reserve(static_cast<size_t>(num_targets));
        if (capture_logits) {
            full_out->full_logits.resize(static_cast<size_t>(rem_tokens) *
                                         static_cast<size_t>(vocab_size));
        }
    }

    const float softcap = backend_->attn_geometry().final_logit_softcap;
    float* const d_logits = out_bufs.d_decode_logits;
    std::vector<sampling::ForcedScoreRowOutput> host_forced_out(
        static_cast<size_t>(std::max(1, req.lm_head_micro_batch)));
    double sum_logprob = 0.0;

    // Fixed 4 KiB streaming chunk accumulator (512 * 8 B) for score_forced_chunks.
    std::array<warp_score_entry_t, kMaxScoreChunkEntries> chunk_buf{};
    size_t chunk_fill = 0U;
    uint32_t emitted_targets = 0U;

    auto flush_chunk = [&]() -> warp_status_t {
        if (on_chunk == nullptr || chunk_fill == 0U) {
            return WARP_OK;
        }
        const uint32_t offset = emitted_targets;
        const bool is_final = (emitted_targets + static_cast<uint32_t>(chunk_fill)) >=
                              static_cast<uint32_t>(num_targets);
        const warp_status_t st =
            (*on_chunk)(offset, std::span<const warp_score_entry_t>(chunk_buf.data(), chunk_fill),
                        static_cast<uint32_t>(hit_tokens), is_final);
        emitted_targets += static_cast<uint32_t>(chunk_fill);
        chunk_fill = 0U;
        return st;
    };

    auto push_score_entry = [&](const sampling::ForcedScoreRowOutput& row) -> warp_status_t {
        if (full_out != nullptr) {
            const double lp = static_cast<double>(row.target_logprob);
            full_out->target_logprobs.push_back(lp);
            full_out->argmax_ids.push_back(row.argmax_id);
            sum_logprob += lp;
        }
        if (on_chunk != nullptr) {
            chunk_buf[chunk_fill++] = warp_score_entry_t{
                .target_logprob = row.target_logprob,
                .argmax_id = row.argmax_id,
            };
            if (chunk_fill == kMaxScoreChunkEntries) {
                return flush_chunk();
            }
        }
        return WARP_OK;
    };

    if (req.chunk_size == 1 && req.media_spans.empty()) {
        if (const warp_status_t st = backend_->prepare_for_capture(1, total_tokens, stream_);
            st != WARP_OK) {
            return st;
        }
        std::byte* base = host_stage_ptr();
        auto* tok_ids = reinterpret_cast<int32_t*>(base + stage_layout_.token_ids_off);
        auto* positions = reinterpret_cast<int32_t*>(base + stage_layout_.positions_off);
        auto* kv_lens = reinterpret_cast<int32_t*>(base + stage_layout_.kv_lens_off);
        auto* row_to_seq = reinterpret_cast<int32_t*>(base + stage_layout_.row_to_seq_off);

        for (int pos = hit_tokens; pos < total_tokens; ++pos) {
            if (const warp_status_t st = prefix_cache_.allocate_blocks_for_range(seq_kv, pos, 1);
                st != WARP_OK) {
                return st;
            }
            const bool has_target = (pos < (total_tokens - 1));
            {
                const auto exec_guard =
                    backend_->runtime_refs().quiescer->acquire_execution_guard();
                StreamSyncOnExit sync_on_exit(stream_);

                tok_ids[0] = req.token_ids[static_cast<size_t>(pos)];
                positions[0] = pos + score_hit_mrope_delta;
                kv_lens[0] = pos + 1;
                row_to_seq[0] = static_cast<int32_t>(score_slot_idx);
                pack_slot_block_tables(score_slot_idx, seq_kv);

                if (const cudaError_t err =
                        cudaMemcpyAsync(d_stage_base_, base, stage_layout_.total_bytes,
                                        cudaMemcpyHostToDevice, stream_);
                    err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                sync_on_exit.arm();

                const DecodeRunArgs args{
                    .d_token_ids = reinterpret_cast<const int32_t*>(d_stage_base_ +
                                                                    stage_layout_.token_ids_off),
                    .d_positions = reinterpret_cast<const int32_t*>(d_stage_base_ +
                                                                    stage_layout_.positions_off),
                    .d_kv_lens =
                        reinterpret_cast<const int32_t*>(d_stage_base_ + stage_layout_.kv_lens_off),
                    .d_row_to_seq = reinterpret_cast<const int32_t*>(d_stage_base_ +
                                                                     stage_layout_.row_to_seq_off),
                    .d_swa_block_tables = reinterpret_cast<const uint32_t*>(
                        d_stage_base_ + stage_layout_.swa_tables_off),
                    .d_global_block_tables = reinterpret_cast<const uint32_t*>(
                        d_stage_base_ + stage_layout_.global_tables_off),
                    .max_swa_blocks_per_seq = max_swa_blocks_per_seq_,
                    .max_global_blocks_per_seq = max_global_blocks_per_seq_,
                    .swa_layer_stride_entries = swa_layer_stride_entries_,
                    .global_layer_stride_entries = global_layer_stride_entries_,
                    .total_rows = 1,
                    .max_kv_len = pos + 1,
                    .trace_hooks = trace_hooks_,
                };

                if (speculative::NeuralDrafter* const drafter = backend_->neural_drafter();
                    drafter != nullptr && drafter->is_ready() && drafter->uses_layer_taps()) {
                    if (const warp_status_t fst = drafter->flush_pending_taps(stream_);
                        fst != WARP_OK) {
                        return fst;
                    }
                }
                {
                    const PdlScope pdl_scope;
                    if (const warp_status_t st =
                            backend_->forward_decode_batch(args, d_logits, stream_);
                        st != WARP_OK) {
                        return st;
                    }
                }

                if (has_target) {
                    const int32_t target = req.token_ids[static_cast<size_t>(pos + 1)];
                    if (const cudaError_t err =
                            cudaMemcpyAsync(d_forced_targets_, &target, sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream_);
                        err != cudaSuccess) {
                        return cuda_to_warp(err);
                    }
                    if (const warp_status_t st = sampling::forced_target_logprobs_f32(
                            d_logits, d_forced_targets_, d_forced_outputs_, d_sampling_scratch_,
                            d_sampling_scratch_bytes_, 1, vocab_size, softcap, stream_);
                        st != WARP_OK) {
                        return st;
                    }
                    if (const cudaError_t err =
                            cudaMemcpyAsync(host_forced_out.data(), d_forced_outputs_,
                                            sizeof(sampling::ForcedScoreRowOutput),
                                            cudaMemcpyDeviceToHost, stream_);
                        err != cudaSuccess) {
                        return cuda_to_warp(err);
                    }
                }

                if (need_post_softcap_logits) {
                    if (softcap > 0.0F) {
                        if (const warp_status_t st =
                                kernels::logit_softcap_f32(d_logits, vocab_size, softcap, stream_);
                            st != WARP_OK) {
                            return st;
                        }
                    }
                    if (has_logit_hook) {
                        const cudaError_t hook_err = cudaStreamSynchronize(stream_);
                        sync_on_exit.disarm();
                        if (hook_err != cudaSuccess) {
                            return cuda_to_warp(hook_err);
                        }
                        trace_hooks_->on_lm_head_logits(d_logits, 1LL);
                    }
                    if (capture_logits) {
                        const size_t dst_off =
                            static_cast<size_t>(pos - hit_tokens) * static_cast<size_t>(vocab_size);
                        if (const cudaError_t err =
                                cudaMemcpyAsync(full_out->full_logits.data() + dst_off, d_logits,
                                                static_cast<size_t>(vocab_size) * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream_);
                            err != cudaSuccess) {
                            return cuda_to_warp(err);
                        }
                        sync_on_exit.arm();
                    }
                }

                const cudaError_t sync_err = cudaStreamSynchronize(stream_);
                sync_on_exit.disarm();
                if (sync_err != cudaSuccess) {
                    return cuda_to_warp(sync_err);
                }
            }
            if (has_target) {
                if (const warp_status_t st = push_score_entry(host_forced_out[0]); st != WARP_OK) {
                    return st;
                }
            }

            if (use_cache) {
                PublishedPrefixInfo pub{};
                if (const warp_status_t st = prefix_cache_.publish_prefix_blocks(
                        seq_kv, req.token_ids, pos + 1, req.media_spans, &pub);
                    st != WARP_OK) {
                    return st;
                }
                if (pub.valid && pub.published_tokens > last_published_tokens &&
                    pub.published_tokens == (pos + 1)) {
                    if (rec_hooks != nullptr) {
                        const int32_t pub_delta = compute_mrope_delta_for_prefix(
                            req.media_spans, vis_caps, hit_tokens, score_hit_mrope_delta,
                            pub.published_tokens);
                        const auto exec_guard =
                            backend_->runtime_refs().quiescer->acquire_execution_guard();
                        const warp_status_t st = rec_hooks->on_prefix_publish_snapshot(
                            score_slot_idx, pub.hash, pub.published_tokens, pub_delta, stream_);
                        const cudaError_t sync_err = cudaStreamSynchronize(stream_);
                        if (st != WARP_OK) {
                            return st;
                        }
                        if (sync_err != cudaSuccess) {
                            return cuda_to_warp(sync_err);
                        }
                    }
                    last_published_tokens = pub.published_tokens;
                }
            }
        }
        if (const warp_status_t st = flush_chunk(); st != WARP_OK) {
            return st;
        }
    } else {
        const std::vector<ForcedScoreChunkPlan> chunks = plan_media_aligned_score_chunks(
            hit_tokens, total_tokens, req.chunk_size, req.lm_head_micro_batch, req.media_spans,
            vis_caps.vision_is_causal);
        std::byte* base = host_stage_ptr();
        auto* tok_ids = reinterpret_cast<int32_t*>(base + stage_layout_.token_ids_off);
        auto* positions = reinterpret_cast<int32_t*>(base + stage_layout_.positions_off);
        auto* row_to_seq = reinterpret_cast<int32_t*>(base + stage_layout_.row_to_seq_off);

        for (const ForcedScoreChunkPlan& chunk : chunks) {
            const int q_offset = hit_tokens + chunk.q_offset;
            const int chunk_len = chunk.chunk_len;
            const int kv_len_after = q_offset + chunk_len;

            const std::vector<attn::AttnBidirSpan> chunk_bidir_spans = collect_chunk_bidir_spans(
                req.media_spans, q_offset, kv_len_after, vis_caps.vision_is_causal);
            const int32_t chunk_in_mrope_delta = compute_mrope_delta_for_prefix(
                req.media_spans, vis_caps, hit_tokens, score_hit_mrope_delta, q_offset);

            if (const warp_status_t st =
                    prefix_cache_.allocate_blocks_for_range(seq_kv, q_offset, chunk_len);
                st != WARP_OK) {
                return st;
            }
            uint16_t* const norm_buf = out_bufs.d_prefill_norm;
            {
                auto exec_guard = backend_->runtime_refs().quiescer->acquire_execution_guard();
                StreamSyncOnExit sync_on_exit(stream_);

                for (int i = 0; i < chunk_len; ++i) {
                    tok_ids[i] = req.token_ids[static_cast<size_t>(q_offset + i)];
                    positions[i] = q_offset + i + chunk_in_mrope_delta;
                    row_to_seq[i] = static_cast<int32_t>(score_slot_idx);
                }
                pack_slot_block_tables(score_slot_idx, seq_kv);

                if (const cudaError_t err =
                        cudaMemcpyAsync(d_stage_base_, base, stage_layout_.total_bytes,
                                        cudaMemcpyHostToDevice, stream_);
                    err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                sync_on_exit.arm();

                const PrefillRunArgs args{
                    .d_token_ids = reinterpret_cast<const int32_t*>(d_stage_base_ +
                                                                    stage_layout_.token_ids_off),
                    .d_positions = reinterpret_cast<const int32_t*>(d_stage_base_ +
                                                                    stage_layout_.positions_off),
                    .d_row_to_seq = reinterpret_cast<const int32_t*>(d_stage_base_ +
                                                                     stage_layout_.row_to_seq_off),
                    .d_swa_block_tables = reinterpret_cast<const uint32_t*>(
                        d_stage_base_ + stage_layout_.swa_tables_off),
                    .d_global_block_tables = reinterpret_cast<const uint32_t*>(
                        d_stage_base_ + stage_layout_.global_tables_off),
                    .max_swa_blocks_per_seq = max_swa_blocks_per_seq_,
                    .max_global_blocks_per_seq = max_global_blocks_per_seq_,
                    .swa_layer_stride_entries = swa_layer_stride_entries_,
                    .global_layer_stride_entries = global_layer_stride_entries_,
                    .seq_id = static_cast<int>(score_slot_idx),
                    .q_offset = q_offset,
                    .chunk_len = chunk_len,
                    .kv_len_after = kv_len_after,
                    .d_residual_out_optional = nullptr,
                    .trace_hooks = trace_hooks_,
                    .request_id = score_req_id,
                    .bidir_spans = chunk_bidir_spans,
                    .layer_range = {},
                    .mrope = {.d_positions_3d = nullptr, .position_delta = chunk_in_mrope_delta},
                    .mutate_state = true,
                };

                if (const warp_status_t st =
                        launch_prefill_forward(args, norm_buf, /*compute_all_norm_rows=*/true,
                                               exec_guard, sync_on_exit.armed_flag());
                    st != WARP_OK) {
                    return st;
                }

                const cudaError_t sync_err = cudaStreamSynchronize(stream_);
                sync_on_exit.disarm();
                if (sync_err != cudaSuccess) {
                    return cuda_to_warp(sync_err);
                }
            }

            if (kv_len_after == total_tokens) {
                media_release_guard.release_now();
            }

            for (const MicroBatchRange& mb : chunk.lm_head_micro_batches) {
                const int global_start = hit_tokens + mb.global_offset;
                const int scored_in_mb =
                    std::max(0, std::min(mb.count, (total_tokens - 1) - global_start));
                const int lm_rows = need_post_softcap_logits ? mb.count : scored_in_mb;
                if (lm_rows <= 0) {
                    continue;
                }

                {
                    const auto exec_guard =
                        backend_->runtime_refs().quiescer->acquire_execution_guard();
                    StreamSyncOnExit sync_on_exit(stream_);

                    const uint16_t* row_ptr = norm_buf + (static_cast<size_t>(mb.local_offset) *
                                                          static_cast<size_t>(hidden_size));
                    if (const warp_status_t st =
                            backend_->forward_lm_head_rows(row_ptr, lm_rows, d_logits, stream_);
                        st != WARP_OK) {
                        return st;
                    }
                    sync_on_exit.arm();

                    if (scored_in_mb > 0) {
                        const int32_t* targets_src =
                            req.token_ids.data() + static_cast<size_t>(global_start + 1);
                        if (const cudaError_t err =
                                cudaMemcpyAsync(d_forced_targets_, targets_src,
                                                static_cast<size_t>(scored_in_mb) * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, stream_);
                            err != cudaSuccess) {
                            return cuda_to_warp(err);
                        }
                        if (const warp_status_t st = sampling::forced_target_logprobs_f32(
                                d_logits, d_forced_targets_, d_forced_outputs_, d_sampling_scratch_,
                                d_sampling_scratch_bytes_, scored_in_mb, vocab_size, softcap,
                                stream_);
                            st != WARP_OK) {
                            return st;
                        }
                        if (const cudaError_t err =
                                cudaMemcpyAsync(host_forced_out.data(), d_forced_outputs_,
                                                static_cast<size_t>(scored_in_mb) *
                                                    sizeof(sampling::ForcedScoreRowOutput),
                                                cudaMemcpyDeviceToHost, stream_);
                            err != cudaSuccess) {
                            return cuda_to_warp(err);
                        }
                    }

                    if (need_post_softcap_logits) {
                        const int64_t total_elems =
                            static_cast<int64_t>(lm_rows) * static_cast<int64_t>(vocab_size);
                        if (softcap > 0.0F) {
                            if (const warp_status_t st = kernels::logit_softcap_f32(
                                    d_logits, total_elems, softcap, stream_);
                                st != WARP_OK) {
                                return st;
                            }
                        }
                        if (has_logit_hook) {
                            const cudaError_t hook_err = cudaStreamSynchronize(stream_);
                            sync_on_exit.disarm();
                            if (hook_err != cudaSuccess) {
                                return cuda_to_warp(hook_err);
                            }
                            trace_hooks_->on_lm_head_logits(d_logits, lm_rows);
                        }
                        if (capture_logits) {
                            const size_t dst_off = static_cast<size_t>(global_start - hit_tokens) *
                                                   static_cast<size_t>(vocab_size);
                            if (const cudaError_t err = cudaMemcpyAsync(
                                    full_out->full_logits.data() + dst_off, d_logits,
                                    static_cast<size_t>(total_elems) * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream_);
                                err != cudaSuccess) {
                                return cuda_to_warp(err);
                            }
                            sync_on_exit.arm();
                        }
                    }

                    const cudaError_t sync_err = cudaStreamSynchronize(stream_);
                    sync_on_exit.disarm();
                    if (sync_err != cudaSuccess) {
                        return cuda_to_warp(sync_err);
                    }
                }

                for (int r = 0; r < scored_in_mb; ++r) {
                    if (const warp_status_t st =
                            push_score_entry(host_forced_out[static_cast<size_t>(r)]);
                        st != WARP_OK) {
                        return st;
                    }
                }
            }

            if (const warp_status_t st = flush_chunk(); st != WARP_OK) {
                return st;
            }

            if (use_cache) {
                PublishedPrefixInfo pub{};
                if (const warp_status_t st = prefix_cache_.publish_prefix_blocks(
                        seq_kv, req.token_ids, kv_len_after, req.media_spans, &pub);
                    st != WARP_OK) {
                    return st;
                }
                if (pub.valid && pub.published_tokens > last_published_tokens &&
                    pub.published_tokens == kv_len_after) {
                    if (rec_hooks != nullptr) {
                        const int32_t pub_delta = compute_mrope_delta_for_prefix(
                            req.media_spans, vis_caps, hit_tokens, score_hit_mrope_delta,
                            pub.published_tokens);
                        const auto exec_guard =
                            backend_->runtime_refs().quiescer->acquire_execution_guard();
                        const warp_status_t st = rec_hooks->on_prefix_publish_snapshot(
                            score_slot_idx, pub.hash, pub.published_tokens, pub_delta, stream_);
                        const cudaError_t sync_err = cudaStreamSynchronize(stream_);
                        if (st != WARP_OK) {
                            return st;
                        }
                        if (sync_err != cudaSuccess) {
                            return cuda_to_warp(sync_err);
                        }
                    }
                    last_published_tokens = pub.published_tokens;
                }
            }
        }
    }

    media_release_guard.release_now();

    if (full_out != nullptr && !full_out->target_logprobs.empty()) {
        const double mean_nll =
            -(sum_logprob / static_cast<double>(full_out->target_logprobs.size()));
        full_out->ppl = std::exp(mean_nll);
    }
    return WARP_OK;
}

EngineMetrics SchedulerPipeA::metrics() const {
    const BackendRuntimeRefs rt = backend_->runtime_refs();
    EngineMetrics m = core_.metrics();
    m.vram_weights_bytes = backend_->model_info().vram_weights_bytes;
    const uint64_t swa_mapped = (rt.swa_kv_arena != nullptr)
                                    ? static_cast<uint64_t>(rt.swa_kv_arena->mapped_pages())
                                    : 0ULL;
    const uint64_t global_mapped = (rt.global_kv_arena != nullptr)
                                       ? static_cast<uint64_t>(rt.global_kv_arena->mapped_pages())
                                       : 0ULL;
    m.vram_kv_bytes = (swa_mapped + global_mapped) * kVmmPageBytes;
    m.llg.validate_count = llg_validate_count_;
    m.llg.mask_count = llg_mask_count_;
    m.llg.reject_count = llg_reject_count_;
    m.llg.ff_tokens_total = llg_ff_tokens_total_;
    if (validate_ns_count_ > 0U) {
        std::vector<uint64_t> samples(validate_ns_ring_.begin(),
                                      validate_ns_ring_.begin() +
                                          static_cast<std::ptrdiff_t>(validate_ns_count_));
        const size_t mid = samples.size() / 2U;
        std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(mid),
                         samples.end());
        m.llg.validate_p50_ns = samples[mid];
    }
    const speculative::SpeculativeStepStats sp = draft_policy_.stats();
    m.spec.draft_tokens_total = sp.draft_tokens;
    m.spec.accepted_tokens_total = sp.accepted_tokens;
    m.spec.verify_steps_total = sp.verify_steps;
    m.spec.suffix_hits_total = sp.suffix_hits;
    m.spec.drafter_time_us = sp.drafter_time_us;
    backend_->fill_backend_metrics(m);
    m.vision = vision_metrics_;
    return m;
}

const EngineModelInfo& SchedulerPipeA::model_info() const {
    return backend_->model_info();
}

const sampling::ReasoningDialect& SchedulerPipeA::dialect() const {
    return backend_->dialect();
}

warp_status_t SchedulerPipeA::reconfigure(const SchedulerConfig& new_cfg, size_t new_swa_max_pages,
                                          size_t new_global_max_pages) {
    if (new_cfg.max_batch <= 0 || new_cfg.max_context_tokens <= 0 ||
        new_cfg.max_chunk_tokens <= 0 || new_cfg.eval_lm_head_micro_batch <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (core_.active_slot_count() != 0U || core_.waiting_count() != 0U) {
        return WARP_ERR_BUSY;
    }

    const BackendRuntimeRefs rt = backend_->runtime_refs();
    SchedulerConfig effective = new_cfg;
    if (!backend_->attn_geometry().supports_full_resident_graphs) {
        effective.enable_cuda_graphs = false;
    }

    const SchedulerConfig old_cfg = config_;
    const size_t old_swa_max_pages =
        (rt.swa_kv_arena != nullptr) ? rt.swa_kv_arena->max_pages() : 0U;
    const size_t old_global_max_pages =
        (rt.global_kv_arena != nullptr) ? rt.global_kv_arena->max_pages() : 0U;
    const size_t swa_mapped_pages =
        (rt.swa_kv_arena != nullptr) ? rt.swa_kv_arena->mapped_pages() : 0U;
    const size_t global_mapped_pages =
        (rt.global_kv_arena != nullptr) ? rt.global_kv_arena->mapped_pages() : 0U;

    if (mask_copy_stream_ != nullptr) {
        (void)cudaStreamSynchronize(mask_copy_stream_);
    }
    if (stream_ != nullptr) {
        (void)cudaStreamSynchronize(stream_);
    }

    const bool batch_changed = (effective.max_batch != old_cfg.max_batch);
    const bool chunk_changed = (effective.max_chunk_tokens != old_cfg.max_chunk_tokens);
    const bool micro_batch_changed =
        (effective.eval_lm_head_micro_batch != old_cfg.eval_lm_head_micro_batch);
    const bool ctx_changed = (effective.max_context_tokens != old_cfg.max_context_tokens);
    const bool kv_codec_changed = (effective.kv_codec != old_cfg.kv_codec);
    const bool spec_or_moe_changed =
        (effective.speculative != old_cfg.speculative) ||
        (effective.vision_mode != old_cfg.vision_mode) ||
        (effective.ple_placement != old_cfg.ple_placement) ||
        (effective.moe_max_pages != old_cfg.moe_max_pages) ||
        (effective.moe_vram_budget_bytes != old_cfg.moe_vram_budget_bytes) ||
        (effective.is_hybrid_elastic != old_cfg.is_hybrid_elastic);

    // Delta-aware selective reconfig (Gate A2 winner): when no dynamic buffer dimensions changed
    // (e.g., prefix_cache/speculative/MoE/cuda_graphs toggle or KV page cap rebalance only).
    if (!batch_changed && !chunk_changed && !micro_batch_changed && !ctx_changed &&
        !kv_codec_changed) {
        if (spec_or_moe_changed || (!effective.enable_cuda_graphs && old_cfg.enable_cuda_graphs)) {
            invalidate_graphs();
        }
        if (!effective.enable_prefix_cache) {
            prefix_cache_.clear();
            if (RecurrentPrefixHooks* const hooks = backend_->recurrent_prefix_hooks();
                hooks != nullptr) {
                hooks->clear_cache();
            }
        } else if (swa_mapped_pages > new_swa_max_pages ||
                   global_mapped_pages > new_global_max_pages) {
            (void)prefix_cache_.evict_until_pages_at_most(new_swa_max_pages, new_global_max_pages);
        }
        if (const warp_status_t st =
                backend_->reconfigure(effective, new_swa_max_pages, new_global_max_pages);
            st != WARP_OK) {
            return st;
        }
        if (!backend_->attn_geometry().supports_full_resident_graphs) {
            effective.enable_cuda_graphs = false;
        }
        if (const warp_status_t st = core_.reconfigure(effective); st != WARP_OK) {
            (void)backend_->reconfigure(old_cfg, old_swa_max_pages, old_global_max_pages);
            return st;
        }
        (void)prefix_cache_.reconfigure(build_prefix_cache_config(*backend_, effective));
        config_ = effective;
        sync_speculative_state_after_reconfigure();
        return WARP_OK;
    }

    // Selective context / KV-codec reconfig (Gate A2 winner): preserves valid unpinned PrefixCache
    // blocks when codec is unchanged, and rebuilds only RoPE + stage buffers.
    if (!batch_changed && !chunk_changed && !micro_batch_changed &&
        (ctx_changed || kv_codec_changed)) {
        invalidate_graphs();
        if (kv_codec_changed || !effective.enable_prefix_cache) {
            prefix_cache_.clear();
            if (RecurrentPrefixHooks* const hooks = backend_->recurrent_prefix_hooks();
                hooks != nullptr) {
                hooks->clear_cache();
            }
        } else if (swa_mapped_pages > new_swa_max_pages ||
                   global_mapped_pages > new_global_max_pages) {
            (void)prefix_cache_.evict_until_pages_at_most(new_swa_max_pages, new_global_max_pages);
        }

        ScratchArena& scratch = *rt.scratch_arena;
        stage_scratch_.reset();
        d_stage_base_ = nullptr;

        if (const warp_status_t be_st =
                backend_->reconfigure(effective, new_swa_max_pages, new_global_max_pages);
            be_st != WARP_OK) {
            (void)alloc_persistent_typed(scratch, stage_layout_.total_bytes, stage_scratch_,
                                         d_stage_base_);
            return be_st;
        }

        DynamicLayout dyn{};
        warp_status_t stage_st = compute_dynamic_layout(*backend_, effective, dyn);
        size_t stage_aligned = 0U;
        if (stage_st == WARP_OK &&
            (!align_up_size(dyn.stage_total_bytes, kStageFieldAlign, stage_aligned) ||
             stage_aligned > scratch.persistent_free_bytes())) {
            stage_st = WARP_REFUSED_CAPACITY;
        }

        ScopedPersistentScratch new_stage_scratch;
        std::byte* new_d_stage_base = nullptr;
        PinnedHostMemory::CudaPinned new_host_stage;
        auto reserve_pinned_stage = [](size_t bytes,
                                       PinnedHostMemory::CudaPinned& out) -> warp_status_t {
            auto stg = PinnedHostMemory::global().reserve_unregistered(bytes);
            if (!stg.ok()) {
                return stg.status;
            }
            if (auto pin = stg.block->pin_with_cuda(HostRegisterMode::Portable); !pin.ok()) {
                return WARP_ERR_CUDA;
            }
            out = std::move(*stg.block);
            return WARP_OK;
        };
        if (stage_st == WARP_OK) {
            stage_st = alloc_persistent_typed(scratch, dyn.stage_total_bytes, new_stage_scratch,
                                              new_d_stage_base);
        }
        bool host_stage_released = false;
        if (stage_st == WARP_OK) {
            host_stage_.reset();
            host_stage_released = true;
            stage_st = reserve_pinned_stage(dyn.stage_total_bytes, new_host_stage);
        }
        if (stage_st == WARP_OK) {
            stage_st = backend_->prepare_for_capture(dyn.max_bucket_rows,
                                                     effective.max_context_tokens, stream_);
        }
        if (stage_st != WARP_OK) {
            new_stage_scratch.reset();
            new_host_stage.reset();
            (void)backend_->reconfigure(old_cfg, old_swa_max_pages, old_global_max_pages);
            (void)alloc_persistent_typed(scratch, stage_layout_.total_bytes, stage_scratch_,
                                         d_stage_base_);
            if (host_stage_released &&
                reserve_pinned_stage(stage_layout_.total_bytes, host_stage_) == WARP_OK) {
                std::memset(host_stage_.data(), 0, stage_layout_.total_bytes);
                fill_all_block_tables_guard();
            }
            (void)backend_->prepare_for_capture(max_bucket_rows_, old_cfg.max_context_tokens,
                                                stream_);
            return stage_st;
        }

        max_swa_blocks_per_seq_ = dyn.max_swa_blocks_per_seq;
        swa_layer_stride_entries_ = dyn.swa_layer_stride_entries;
        max_global_blocks_per_seq_ = dyn.max_global_blocks_per_seq;
        global_layer_stride_entries_ = dyn.global_layer_stride_entries;
        stage_layout_ = StageLayout{
            .token_ids_off = dyn.token_ids_off,
            .positions_off = dyn.positions_off,
            .kv_lens_off = dyn.kv_lens_off,
            .row_to_seq_off = dyn.row_to_seq_off,
            .row_params_off = dyn.row_params_off,
            .bias_entries_off = dyn.bias_entries_off,
            .swa_tables_off = dyn.swa_tables_off,
            .global_tables_off = dyn.global_tables_off,
            .total_bytes = dyn.stage_total_bytes,
        };
        stage_scratch_ = std::move(new_stage_scratch);
        d_stage_base_ = new_d_stage_base;
        host_stage_ = std::move(new_host_stage);
        std::memset(host_stage_.data(), 0, stage_layout_.total_bytes);
        fill_all_block_tables_guard();

        (void)prefix_cache_.reconfigure(build_prefix_cache_config(*backend_, effective));
        if (!backend_->attn_geometry().supports_full_resident_graphs) {
            effective.enable_cuda_graphs = false;
        }
        (void)core_.reconfigure(effective);
        config_ = effective;
        sync_speculative_state_after_reconfigure();
        return WARP_OK;
    }

    // Batch/chunk/micro-batch dimension changes: preserve PrefixCache when chunk size & codec are
    // unchanged and cache stays enabled; rebuild dynamic staging/bitmask/sampling buffers.
    invalidate_graphs();
    release_spec_resources();
    if (chunk_changed || kv_codec_changed || !effective.enable_prefix_cache) {
        prefix_cache_.clear();
        if (RecurrentPrefixHooks* const hooks = backend_->recurrent_prefix_hooks();
            hooks != nullptr) {
            hooks->clear_cache();
        }
    } else if (swa_mapped_pages > new_swa_max_pages || global_mapped_pages > new_global_max_pages) {
        (void)prefix_cache_.evict_until_pages_at_most(new_swa_max_pages, new_global_max_pages);
    }

    release_dynamic_resources();

    if (const warp_status_t be_st =
            backend_->reconfigure(effective, new_swa_max_pages, new_global_max_pages);
        be_st != WARP_OK) {
        (void)alloc_dynamic_resources(old_cfg);
        return be_st;
    }

    if (const warp_status_t dyn_st = alloc_dynamic_resources(effective); dyn_st != WARP_OK) {
        release_dynamic_resources();
        (void)backend_->reconfigure(old_cfg, old_swa_max_pages, old_global_max_pages);
        (void)alloc_dynamic_resources(old_cfg);
        return dyn_st;
    }

    if (!backend_->attn_geometry().supports_full_resident_graphs) {
        effective.enable_cuda_graphs = false;
    }
    (void)prefix_cache_.reconfigure(build_prefix_cache_config(*backend_, effective));
    (void)core_.reconfigure(effective);
    config_ = effective;
    for (size_t i = 0U; i < slot_rt_.size(); ++i) {
        clear_slot_runtime(i);
    }
    slot_rt_.clear();
    slot_rt_.resize(static_cast<size_t>(effective.max_batch));
    pending_llg_.clear();
    pending_answer_now_.clear();
    pending_cancel_ids_.clear();
    sync_speculative_state_after_reconfigure();
    return WARP_OK;
}

std::vector<VirtualArena*> SchedulerPipeA::weight_arenas() {
    return backend_->weight_arenas();
}

warp_status_t SchedulerPipeA::on_before_park() {
    if (core_.active_slot_count() != 0U || core_.waiting_count() != 0U) {
        return WARP_ERR_BUSY;
    }
    if (stream_ != nullptr) {
        (void)cudaStreamSynchronize(stream_);
    }
    invalidate_graphs();
    release_spec_resources();
    core_.clear_cache();
    if (RecurrentPrefixHooks* const hooks = backend_->recurrent_prefix_hooks(); hooks != nullptr) {
        hooks->clear_cache();
    }
    const BackendRuntimeRefs rt = backend_->runtime_refs();
    const size_t swa_mapped = (rt.swa_kv_arena != nullptr) ? rt.swa_kv_arena->mapped_pages() : 0U;
    const size_t global_mapped =
        (rt.global_kv_arena != nullptr) ? rt.global_kv_arena->mapped_pages() : 0U;
    if (swa_mapped > 0U || global_mapped > 0U) {
        return WARP_ERR_BUSY;
    }
    return WARP_OK;
}

void SchedulerPipeA::on_weights_parked() noexcept {
    backend_->on_weights_parked();
}

warp_status_t SchedulerPipeA::on_weights_reactivated() noexcept {
    const warp_status_t st = backend_->on_weights_reactivated();
    if (st == WARP_OK) {
        (void)draft_policy_.reconfigure(build_draft_policy_config(*backend_, config_));
    }
    return st;
}

size_t SchedulerPipeA::reclaimable_kv_pages() const noexcept {
    return prefix_cache_.reclaimable_unpinned_pages();
}

size_t SchedulerPipeA::evict_unpinned_kv_pages(size_t target_pages) {
    return prefix_cache_.evict_unpinned_pages(target_pages);
}

warp_status_t SchedulerPipeA::set_kv_max_pages(size_t new_swa_max_pages,
                                               size_t new_global_max_pages) {
    const BackendRuntimeRefs rt = backend_->runtime_refs();
    const size_t swa_mapped = (rt.swa_kv_arena != nullptr) ? rt.swa_kv_arena->mapped_pages() : 0U;
    const size_t global_mapped =
        (rt.global_kv_arena != nullptr) ? rt.global_kv_arena->mapped_pages() : 0U;
    if (swa_mapped > new_swa_max_pages || global_mapped > new_global_max_pages) {
        (void)prefix_cache_.evict_until_pages_at_most(new_swa_max_pages, new_global_max_pages);
    }
    const size_t old_swa = (rt.swa_kv_arena != nullptr) ? rt.swa_kv_arena->max_pages() : 0U;
    if (rt.swa_kv_arena != nullptr) {
        if (const warp_status_t st = rt.swa_kv_arena->shrink_to_max_pages(new_swa_max_pages);
            st != WARP_OK) {
            return st;
        }
    }
    if (rt.global_kv_arena != nullptr) {
        if (const warp_status_t st = rt.global_kv_arena->shrink_to_max_pages(new_global_max_pages);
            st != WARP_OK) {
            if (rt.swa_kv_arena != nullptr) {
                rt.swa_kv_arena->set_max_pages(old_swa);
            }
            return st;
        }
    }
    return WARP_OK;
}

EngineMemorySnapshot SchedulerPipeA::memory_snapshot() const noexcept {
    const BackendRuntimeRefs rt = backend_->runtime_refs();
    const BackendMemoryStats be_mem = backend_->memory_stats();
    const uint64_t swa_mapped =
        (rt.swa_kv_arena != nullptr)
            ? (static_cast<uint64_t>(rt.swa_kv_arena->mapped_pages()) * kVmmPageBytes)
            : 0ULL;
    const uint64_t global_mapped =
        (rt.global_kv_arena != nullptr)
            ? (static_cast<uint64_t>(rt.global_kv_arena->mapped_pages()) * kVmmPageBytes)
            : 0ULL;
    const uint64_t swa_max =
        (rt.swa_kv_arena != nullptr) ? static_cast<uint64_t>(rt.swa_kv_arena->max_pages()) : 0ULL;
    const uint64_t global_max = (rt.global_kv_arena != nullptr)
                                    ? static_cast<uint64_t>(rt.global_kv_arena->max_pages())
                                    : 0ULL;
    const uint64_t kv_budget = (swa_max + global_max) * kVmmPageBytes;
    const uint64_t persist_scratch = be_mem.persistent_scratch_bytes +
                                     static_cast<uint64_t>(stage_scratch_.size_bytes()) +
                                     static_cast<uint64_t>(bitmasks_scratch_.size_bytes()) +
                                     static_cast<uint64_t>(sampling_results_scratch_.size_bytes()) +
                                     static_cast<uint64_t>(sampling_scratch_.size_bytes()) +
                                     static_cast<uint64_t>(forced_targets_scratch_.size_bytes()) +
                                     static_cast<uint64_t>(forced_outputs_scratch_.size_bytes());
    const uint64_t pinned_staging = static_cast<uint64_t>(host_stage_.mapped_size()) +
                                    static_cast<uint64_t>(host_results_.mapped_size()) +
                                    static_cast<uint64_t>(host_bitmasks_.mapped_size());
    return EngineMemorySnapshot{
        .kv_swa_mapped_bytes = swa_mapped,
        .kv_global_mapped_bytes = global_mapped,
        .kv_budget_bytes = kv_budget,
        .graphs_reserved_bytes = core_.graphs_reserved_bytes(),
        .persistent_scratch_bytes = persist_scratch,
        .pinned_staging_bytes = pinned_staging,
        .vram_moe_bytes = be_mem.vram_moe_bytes,
        .vram_drafter_bytes = be_mem.vram_drafter_bytes,
        .pinned_drafter_bytes = be_mem.pinned_drafter_bytes,
        .vram_drafter_slot_bytes = be_mem.vram_drafter_slot_bytes,
        .vram_vision_bytes = be_mem.vram_vision_bytes,
        .pinned_vision_bytes = be_mem.pinned_vision_bytes,
        .vram_gdn_bytes = be_mem.vram_gdn_bytes,
        .pinned_gdn_snapshot_bytes = be_mem.pinned_gdn_snapshot_bytes,
        .host_ple_bytes = be_mem.host_ple_bytes,
        .moe_hot_experts = be_mem.moe_hot_experts,
        .moe_total_experts = be_mem.moe_total_experts,
    };
}

EngineAvailability SchedulerPipeA::availability() const noexcept {
    const auto [swa_blocks, global_blocks] = core_.available_kv_blocks();
    const auto slot_count = static_cast<size_t>(std::max(1, core_.config().max_batch));
    bool active_prefill = std::ranges::any_of(
        slot_rt_, [](const SlotRuntime& rt) noexcept { return rt.has_backend_media; });
    for (size_t i = 0U; !active_prefill && i < slot_count; ++i) {
        const RequestSlot& slot = core_.slot(i);
        if (slot.phase == SlotPhase::Prefilling && slot.prefilled_tokens > 0 &&
            std::cmp_less(slot.prefilled_tokens, slot.prompt_span().size())) {
            active_prefill = true;
        }
    }
    return EngineAvailability{
        .available_slots = core_.available_slots(),
        .available_swa_kv_blocks = swa_blocks,
        .available_global_kv_blocks = global_blocks,
        .has_active_prefill = active_prefill,
    };
}

EngineArenaHandles SchedulerPipeA::arena_handles() noexcept {
    return backend_->arena_handles();
}

size_t SchedulerPipeA::restore_borrowed_moe_pages(size_t max_pages) {
    return backend_->restore_borrowed_moe_pages(max_pages);
}

MediaCapabilities SchedulerPipeA::media_capabilities() const noexcept {
    return backend_->media_info().capabilities;
}

warp_speculative_mode_t SchedulerPipeA::active_speculative_mode() const noexcept {
    const warp_speculative_mode_t mode = config_.speculative;
    if (mode == WARP_SPECULATIVE_DISABLED) {
        return WARP_SPECULATIVE_DISABLED;
    }
    const speculative::NeuralDrafter* drafter = backend_->neural_drafter();
    const bool has_ready_drafter = (drafter != nullptr && drafter->is_ready());
    if (mode == WARP_SPECULATIVE_AUTO || mode == WARP_SPECULATIVE_ENABLED) {
        return has_ready_drafter ? WARP_SPECULATIVE_ENABLED : WARP_SPECULATIVE_SUFFIX_ONLY;
    }
    return mode;
}

} // namespace warp::scheduler
