#include "warp/scheduler/scheduler_pipe_a.hpp"

#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/pdl_state.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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
#include <utility>
#include <vector>

namespace warp::scheduler {
namespace {

inline constexpr size_t kStageFieldAlign = 256U;
inline constexpr size_t kBiasEntriesPerRowCap = 256U;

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

[[nodiscard]] PrefixCacheConfig build_prefix_cache_config(const PipeAModelBackend& backend,
                                                          const SchedulerConfig& cfg) {
    PrefixCacheConfig out{};
    out.swa_layers = backend.num_swa_layers();
    out.global_layers = backend.num_global_layers();
    out.enabled = cfg.enable_prefix_cache;

    if (out.swa_layers > 0) {
        attn::KvBlockGeometry swa_geom{};
        if (attn::compute_kv_block_geometry(backend.swa_attn_config(), swa_geom) == WARP_OK) {
            out.swa_block_tokens = swa_geom.block_tokens;
        }
        out.swa_window_size = backend.swa_attn_config().window_size;
        out.swa_ring_capacity_tokens = backend.swa_attn_config().ring_capacity_tokens;
    }
    if (out.global_layers > 0) {
        attn::KvBlockGeometry global_geom{};
        if (attn::compute_kv_block_geometry(backend.global_attn_config(), global_geom) == WARP_OK) {
            out.global_block_tokens = global_geom.block_tokens;
        }
    }
    return out;
}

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
    [[nodiscard]] bool is_armed() const noexcept { return armed_; }

  private:
    cudaStream_t stream_ = nullptr;
    bool armed_ = false;
};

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
    if (!backend->supports_full_resident_graphs()) {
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
      prefix_cache_(cache_cfg, backend_->swa_kv_arena(), backend_->global_kv_arena()),
      core_(config_, prefix_cache_, backend_->graphs_budget()),
      slot_rt_(static_cast<size_t>(config_.max_batch)) {}

SchedulerPipeA::~SchedulerPipeA() noexcept {
    if (stream_ != nullptr) {
        (void)cudaStreamSynchronize(stream_);
    }
    for (auto& [bucket, exec] : captured_graphs_) {
        if (exec != nullptr) {
            (void)cudaGraphExecDestroy(exec);
        }
        core_.release_captured_graph(bucket);
    }
    captured_graphs_.clear();

    if (stream_registered_ && backend_) {
        (void)backend_->quiescer().unregister_stream(reinterpret_cast<VmmStreamHandle>(stream_));
        stream_registered_ = false;
    }
    if (stream_ != nullptr) {
        (void)cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

warp_status_t SchedulerPipeA::init_gpu_resources() {
    if (const cudaError_t err = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const warp_status_t st =
            backend_->quiescer().register_stream(reinterpret_cast<VmmStreamHandle>(stream_));
        st != WARP_OK) {
        return st;
    }
    stream_registered_ = true;

    max_bucket_rows_ =
        std::max(config_.max_batch, select_decode_bucket(config_.max_batch, config_.max_batch));
    max_meta_rows_ = std::max(config_.max_chunk_tokens, max_bucket_rows_);
    max_bias_entries_ = static_cast<size_t>(max_bucket_rows_) * kBiasEntriesPerRowCap;

    if (backend_->num_swa_layers() > 0) {
        attn::KvBlockGeometry swa_geom{};
        if (const warp_status_t st =
                attn::compute_kv_block_geometry(backend_->swa_attn_config(), swa_geom);
            st != WARP_OK) {
            return st;
        }
        const int ring_cap = backend_->swa_attn_config().ring_capacity_tokens;
        if (ring_cap <= 0 || (ring_cap % swa_geom.block_tokens) != 0) {
            return WARP_ERR_INVALID_ARG;
        }
        max_swa_blocks_per_seq_ = ring_cap / swa_geom.block_tokens;
        swa_layer_stride_entries_ = config_.max_batch * max_swa_blocks_per_seq_;
    }

    if (backend_->num_global_layers() > 0) {
        attn::KvBlockGeometry global_geom{};
        if (const warp_status_t st =
                attn::compute_kv_block_geometry(backend_->global_attn_config(), global_geom);
            st != WARP_OK) {
            return st;
        }
        max_global_blocks_per_seq_ =
            (config_.max_context_tokens + global_geom.block_tokens - 1) / global_geom.block_tokens;
        global_layer_stride_entries_ = config_.max_batch * max_global_blocks_per_seq_;
    }

    // Compute fixed-VA single-DMA staging layout (256 B aligned per field).
    size_t cursor = 0U;
    auto push_field = [&](size_t bytes, size_t& out_off) -> bool {
        if (!align_up_size(cursor, kStageFieldAlign, out_off)) {
            return false;
        }
        return checked_add(out_off, bytes, cursor);
    };

    const size_t swa_table_entries = static_cast<size_t>(backend_->num_swa_layers()) *
                                     static_cast<size_t>(swa_layer_stride_entries_);
    const size_t global_table_entries = static_cast<size_t>(backend_->num_global_layers()) *
                                        static_cast<size_t>(global_layer_stride_entries_);

    if (!push_field(static_cast<size_t>(max_meta_rows_) * sizeof(int32_t),
                    stage_layout_.token_ids_off) ||
        !push_field(static_cast<size_t>(max_meta_rows_) * sizeof(int32_t),
                    stage_layout_.positions_off) ||
        !push_field(static_cast<size_t>(max_meta_rows_) * sizeof(int32_t),
                    stage_layout_.kv_lens_off) ||
        !push_field(static_cast<size_t>(max_meta_rows_) * sizeof(int32_t),
                    stage_layout_.row_to_seq_off) ||
        !push_field(static_cast<size_t>(max_bucket_rows_) *
                        sizeof(sampling::DeviceSamplingRowParams),
                    stage_layout_.row_params_off) ||
        !push_field(max_bias_entries_ * sizeof(sampling::LogitBiasEntry),
                    stage_layout_.bias_entries_off) ||
        !push_field(std::max<size_t>(1U, swa_table_entries) * sizeof(uint32_t),
                    stage_layout_.swa_tables_off) ||
        !push_field(std::max<size_t>(1U, global_table_entries) * sizeof(uint32_t),
                    stage_layout_.global_tables_off) ||
        !align_up_size(cursor, kStageFieldAlign, stage_layout_.total_bytes)) {
        return WARP_ERR_INVALID_ARG;
    }

    ScratchArena& scratch = backend_->scratch_arena();
    auto stage_slice = scratch.alloc(stage_layout_.total_bytes, kStageFieldAlign);
    if (!stage_slice.ok()) {
        return stage_slice.status;
    }
    d_stage_base_ = reinterpret_cast<std::byte*>(stage_slice.value->va);

    const size_t res_bytes =
        static_cast<size_t>(max_bucket_rows_) * sizeof(sampling::SamplingTokenResult);
    auto res_slice = scratch.alloc(res_bytes, kStageFieldAlign);
    if (!res_slice.ok()) {
        return res_slice.status;
    }
    d_sampling_results_ = reinterpret_cast<sampling::SamplingTokenResult*>(res_slice.value->va);

    const int max_samp_rows =
        std::max({max_bucket_rows_, config_.eval_lm_head_micro_batch, backend_->max_logits_rows()});
    d_sampling_scratch_bytes_ = sampling::sampling_scratch_bytes(max_samp_rows);
    auto samp_slice = scratch.alloc(d_sampling_scratch_bytes_, kStageFieldAlign);
    if (!samp_slice.ok()) {
        return samp_slice.status;
    }
    d_sampling_scratch_ = reinterpret_cast<void*>(samp_slice.value->va);

    const int max_forced_rows = std::max(1, backend_->max_logits_rows());
    auto ft_slice =
        scratch.alloc(static_cast<size_t>(max_forced_rows) * sizeof(int32_t), kStageFieldAlign);
    if (!ft_slice.ok()) {
        return ft_slice.status;
    }
    d_forced_targets_ = reinterpret_cast<int32_t*>(ft_slice.value->va);

    auto fo_slice =
        scratch.alloc(static_cast<size_t>(max_forced_rows) * sizeof(sampling::ForcedScoreRowOutput),
                      kStageFieldAlign);
    if (!fo_slice.ok()) {
        return fo_slice.status;
    }
    d_forced_outputs_ = reinterpret_cast<sampling::ForcedScoreRowOutput*>(fo_slice.value->va);

    PinnedHostMemory& pinned_mgr = PinnedHostMemory::global();
    auto stg = pinned_mgr.reserve_unregistered(stage_layout_.total_bytes);
    if (!stg.ok()) {
        return stg.status;
    }
    if (auto pin = stg.block->pin_with_cuda(HostRegisterMode::Portable); !pin.ok()) {
        return WARP_ERR_CUDA;
    }
    host_stage_ = std::move(*stg.block);
    std::memset(host_stage_.data(), 0, stage_layout_.total_bytes);
    fill_all_block_tables_guard();

    auto rbuf = pinned_mgr.reserve_unregistered(res_bytes);
    if (!rbuf.ok()) {
        return rbuf.status;
    }
    if (auto pin = rbuf.block->pin_with_cuda(HostRegisterMode::Portable); !pin.ok()) {
        return WARP_ERR_CUDA;
    }
    host_results_ = std::move(*rbuf.block);

    return backend_->prepare_for_capture(max_bucket_rows_, config_.max_context_tokens, stream_);
}

warp_status_t SchedulerPipeA::ensure_slot_sampler(size_t slot_idx) {
    const RequestSlot& slot = core_.slot(slot_idx);
    SlotRuntime& rt = slot_rt_[slot_idx];
    if (rt.initialized && rt.request_id == slot.request_id) {
        return WARP_OK;
    }
    rt = SlotRuntime{};
    const warp_status_t st =
        rt.sampler.init(backend_->model_info().vocab_size, slot.sampling, backend_->dialect(),
                        slot.reasoning, slot.max_new_tokens, backend_->vocab_table().token_flags());
    if (st != WARP_OK) {
        return st;
    }
    rt.request_id = slot.request_id;
    rt.sampling_step_idx = 0ULL;
    rt.initialized = true;
    return WARP_OK;
}

void SchedulerPipeA::clear_slot_runtime(size_t slot_idx) noexcept {
    if (slot_idx < slot_rt_.size()) {
        slot_rt_[slot_idx] = SlotRuntime{};
    }
}

void SchedulerPipeA::fill_all_block_tables_guard() {
    std::byte* base = host_stage_ptr();
    if (backend_->num_swa_layers() > 0 && swa_layer_stride_entries_ > 0) {
        auto* dst = reinterpret_cast<uint32_t*>(base + stage_layout_.swa_tables_off);
        const size_t total = static_cast<size_t>(backend_->num_swa_layers()) *
                             static_cast<size_t>(swa_layer_stride_entries_);
        std::fill_n(dst, total, backend_->swa_kv_arena().guard_block_id());
    }
    if (backend_->num_global_layers() > 0 && global_layer_stride_entries_ > 0) {
        auto* dst = reinterpret_cast<uint32_t*>(base + stage_layout_.global_tables_off);
        const size_t total = static_cast<size_t>(backend_->num_global_layers()) *
                             static_cast<size_t>(global_layer_stride_entries_);
        std::fill_n(dst, total, backend_->global_kv_arena().guard_block_id());
    }
}

void SchedulerPipeA::pack_slot_block_tables(size_t slot_idx, const SequenceKvState& kv_state) {
    std::byte* base = host_stage_ptr();
    const int swa_layers = backend_->num_swa_layers();
    if (swa_layers > 0 && max_swa_blocks_per_seq_ > 0) {
        auto* swa_dst = reinterpret_cast<uint32_t*>(base + stage_layout_.swa_tables_off);
        const uint32_t guard = backend_->swa_kv_arena().guard_block_id();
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

    const int global_layers = backend_->num_global_layers();
    if (global_layers > 0 && max_global_blocks_per_seq_ > 0) {
        auto* global_dst = reinterpret_cast<uint32_t*>(base + stage_layout_.global_tables_off);
        const uint32_t guard = backend_->global_kv_arena().guard_block_id();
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
    float* const d_logits = backend_->d_decode_logits_buffer();
    const int vocab_size = backend_->model_info().vocab_size;
    const float softcap = backend_->final_logit_softcap();
    const auto* d_row_params = reinterpret_cast<const sampling::DeviceSamplingRowParams*>(
        d_stage_base_ + stage_layout_.row_params_off);
    const auto* d_bias_entries = reinterpret_cast<const sampling::LogitBiasEntry*>(
        d_stage_base_ + stage_layout_.bias_entries_off);

    return sampling::sample_post_lm_head_fused_f32(
        d_logits, d_row_params, d_bias_entries, d_sampling_results_, d_sampling_scratch_,
        d_sampling_scratch_bytes_, rows, vocab_size, max_top_logprobs, softcap, stream);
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
        .trace_hooks = nullptr,
    };

    auto run_body = [&]() -> warp_status_t {
        const PdlScope pdl_scope;
        return backend_->forward_decode_batch(graph_args, backend_->d_decode_logits_buffer(),
                                              stream_);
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

    if (const cudaError_t err = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    const warp_status_t body_st = run_body();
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

    captured_graphs_.emplace(bucket_rows, exec);
    return WARP_OK;
}

warp_status_t SchedulerPipeA::submit(const GenerationRequest& req) {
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
    for (const int32_t tok : req.prompt_tokens) {
        if (tok < 0 || tok >= vocab_size) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    return core_.submit(req);
}

warp_status_t SchedulerPipeA::execute_prefill_step(const PrefillPlan& plan,
                                                   const StepCallback& on_event) {
    if (const warp_status_t st = ensure_slot_sampler(plan.slot_idx); st != WARP_OK) {
        return st;
    }

    const RequestSlot& slot = core_.slot(plan.slot_idx);
    SlotRuntime& rt = slot_rt_[plan.slot_idx];
    const bool run_sampling = plan.is_final_prompt_chunk && slot.max_new_tokens > 0;
    bool was_forced = false;
    sampling::SamplingTokenResult sampled_res{};

    {
        const auto exec_guard = backend_->quiescer().acquire_execution_guard();
        StreamSyncOnExit sync_on_exit(stream_);

        std::byte* base = host_stage_ptr();
        auto* tok_ids = reinterpret_cast<int32_t*>(base + stage_layout_.token_ids_off);
        auto* positions = reinterpret_cast<int32_t*>(base + stage_layout_.positions_off);
        auto* row_to_seq = reinterpret_cast<int32_t*>(base + stage_layout_.row_to_seq_off);

        for (int i = 0; i < plan.chunk_len; ++i) {
            tok_ids[i] = plan.chunk_tokens[static_cast<size_t>(i)];
            positions[i] = plan.q_offset + i;
            row_to_seq[i] = static_cast<int32_t>(plan.slot_idx);
        }

        uint32_t top_lp = 0U;
        if (run_sampling) {
            auto* row_params = reinterpret_cast<sampling::DeviceSamplingRowParams*>(
                base + stage_layout_.row_params_off);
            auto* bias_dst =
                reinterpret_cast<sampling::LogitBiasEntry*>(base + stage_layout_.bias_entries_off);

            const std::optional<int32_t> forced = rt.sampler.next_forced_token();
            was_forced = forced.has_value();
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
                .d_bitmask = nullptr,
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
        };

        void* const norm_out = run_sampling ? backend_->d_prefill_norm_buffer() : nullptr;
        if (const warp_status_t st = backend_->forward_prefill_chunk(
                args, norm_out, /*compute_all_norm_rows=*/false, stream_);
            st != WARP_OK) {
            return st;
        }

        if (run_sampling) {
            if (const warp_status_t st = backend_->forward_lm_head_rows(
                    norm_out, 1LL, backend_->d_decode_logits_buffer(), stream_);
                st != WARP_OK) {
                return st;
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
        }
    }

    if (!plan.is_final_prompt_chunk) {
        return core_.complete_prefill_chunk(plan, std::nullopt, false);
    }

    if (!run_sampling) {
        const warp_status_t st = core_.complete_prefill_chunk(plan, std::nullopt, true);
        clear_slot_runtime(plan.slot_idx);
        return st;
    }

    StepEvent ev = rt.sampler.consume_gpu_result(plan.request_id, sampled_res, was_forced);
    ++rt.sampling_step_idx;

    if (const warp_status_t st = core_.complete_prefill_chunk(plan, ev.token_id, ev.is_finished);
        st != WARP_OK) {
        return st;
    }
    if (core_.slot(plan.slot_idx).phase == SlotPhase::Free ||
        core_.slot(plan.slot_idx).request_id != plan.request_id) {
        ev.is_finished = true;
        clear_slot_runtime(plan.slot_idx);
    }
    if (on_event) {
        on_event(ev);
    }
    return WARP_OK;
}

warp_status_t SchedulerPipeA::execute_decode_step(const DecodePlan& plan,
                                                  const StepCallback& on_event) {
    const int live_rows = plan.live_rows;
    for (int r = 0; r < live_rows; ++r) {
        if (const warp_status_t st = ensure_slot_sampler(plan.slot_indices[static_cast<size_t>(r)]);
            st != WARP_OK) {
            return st;
        }
    }

    bool launch_graph = plan.use_cuda_graph;
    std::vector<bool> was_forced(static_cast<size_t>(live_rows), false);
    std::vector<sampling::SamplingTokenResult> sampled_results(static_cast<size_t>(live_rows));

    {
        const auto exec_guard = backend_->quiescer().acquire_execution_guard();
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

        size_t bias_cursor = 0U;
        uint32_t max_top_lp = 0U;

        for (int r = 0; r < live_rows; ++r) {
            const auto ru = static_cast<size_t>(r);
            const size_t slot_idx = plan.slot_indices[ru];
            const RequestSlot& slot = core_.slot(slot_idx);
            SlotRuntime& rt = slot_rt_[slot_idx];

            tok_ids[r] = plan.token_ids[ru];
            positions[r] = plan.positions[ru];
            kv_lens[r] = plan.kv_lens[ru];
            row_to_seq[r] = plan.row_to_seq[ru];

            const std::optional<int32_t> forced = rt.sampler.next_forced_token();
            was_forced[ru] = forced.has_value();

            const std::vector<sampling::LogitBiasEntry> biases = rt.sampler.effective_logit_bias();
            if (bias_cursor + biases.size() > max_bias_entries_) {
                return WARP_ERR_INVALID_ARG;
            }
            if (!biases.empty()) {
                std::memcpy(bias_dst + bias_cursor, biases.data(),
                            biases.size() * sizeof(sampling::LogitBiasEntry));
            }

            const sampling::SamplingParams& sp = rt.sampler.sampling_params();
            max_top_lp = std::max(max_top_lp, sp.top_logprobs);
            row_params[r] = sampling::DeviceSamplingRowParams{
                .temperature = sp.temperature,
                .top_k = sp.top_k,
                .top_p = sp.top_p,
                .min_p = sp.min_p,
                .seed = sp.seed,
                .step_idx = rt.sampling_step_idx,
                .top_logprobs = sp.top_logprobs,
                .forced_token_id = forced.value_or(-1),
                .bias_slice = {.offset = static_cast<int32_t>(bias_cursor),
                               .count = static_cast<int32_t>(biases.size())},
                .d_bitmask = nullptr,
            };
            bias_cursor += biases.size();

            pack_slot_block_tables(slot_idx, slot.kv_state);
        }

        // Zero-write dummy row invariant: pos = -1, seq = -1, kv_len = 0, tok = -1.
        for (int r = live_rows; r < bucket_rows; ++r) {
            tok_ids[r] = -1;
            positions[r] = -1;
            kv_lens[r] = 0;
            row_to_seq[r] = -1;
            row_params[r] = sampling::DeviceSamplingRowParams{};
        }

        if (const warp_status_t st = upload_stage_async(stage_layout_.total_bytes); st != WARP_OK) {
            return st;
        }
        sync_on_exit.arm();

        if (launch_graph) {
            const cudaGraphExec_t exec = captured_graphs_.at(bucket_rows);
            if (const cudaError_t err = cudaGraphLaunch(exec, stream_); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            const PdlScope pdl_scope;
            if (const warp_status_t st = launch_sampling_tail(live_rows, max_top_lp, stream_);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const warp_status_t st =
                    backend_->prepare_for_capture(live_rows, plan.max_kv_len, stream_);
                st != WARP_OK) {
                return st;
            }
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
                .d_global_block_tables = reinterpret_cast<const uint32_t*>(
                    d_stage_base_ + stage_layout_.global_tables_off),
                .max_swa_blocks_per_seq = max_swa_blocks_per_seq_,
                .max_global_blocks_per_seq = max_global_blocks_per_seq_,
                .swa_layer_stride_entries = swa_layer_stride_entries_,
                .global_layer_stride_entries = global_layer_stride_entries_,
                .total_rows = live_rows,
                .max_kv_len = plan.max_kv_len,
                .trace_hooks = trace_hooks_,
            };
            const PdlScope pdl_scope;
            if (const warp_status_t st = backend_->forward_decode_batch(
                    eager_args, backend_->d_decode_logits_buffer(), stream_);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = launch_sampling_tail(live_rows, max_top_lp, stream_);
                st != WARP_OK) {
                return st;
            }
        }

        sampling::SamplingTokenResult* const host_res = host_results_ptr();
        if (const cudaError_t err = cudaMemcpyAsync(host_res, d_sampling_results_,
                                                    static_cast<size_t>(live_rows) *
                                                        sizeof(sampling::SamplingTokenResult),
                                                    cudaMemcpyDeviceToHost, stream_);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }

        const cudaError_t sync_err = cudaStreamSynchronize(stream_);
        sync_on_exit.disarm();
        if (sync_err != cudaSuccess) {
            return cuda_to_warp(sync_err);
        }
        std::memcpy(sampled_results.data(), host_res,
                    static_cast<size_t>(live_rows) * sizeof(sampling::SamplingTokenResult));
    }

    std::vector<int32_t> sampled_tokens(static_cast<size_t>(live_rows));
    auto finished_flags = std::make_unique<bool[]>(static_cast<size_t>(live_rows));
    std::vector<StepEvent> events(static_cast<size_t>(live_rows));

    for (int r = 0; r < live_rows; ++r) {
        const auto ru = static_cast<size_t>(r);
        const size_t slot_idx = plan.slot_indices[ru];
        const RequestSlot& slot = core_.slot(slot_idx);
        SlotRuntime& rt = slot_rt_[slot_idx];

        StepEvent ev =
            rt.sampler.consume_gpu_result(slot.request_id, sampled_results[ru], was_forced[ru]);
        ++rt.sampling_step_idx;
        if ((slot.kv_len + 1) >= config_.max_context_tokens) {
            ev.is_finished = true;
        }
        sampled_tokens[ru] = ev.token_id;
        finished_flags[ru] = ev.is_finished;
        events[ru] = ev;
    }

    DecodePlan effective_plan = plan;
    effective_plan.use_cuda_graph = launch_graph;
    if (const warp_status_t st = core_.complete_decode_step(
            effective_plan, sampled_tokens,
            std::span<const bool>(finished_flags.get(), static_cast<size_t>(live_rows)));
        st != WARP_OK) {
        return st;
    }

    for (int r = 0; r < live_rows; ++r) {
        const auto ru = static_cast<size_t>(r);
        const size_t slot_idx = plan.slot_indices[ru];
        if (finished_flags[ru] || core_.slot(slot_idx).phase == SlotPhase::Free ||
            core_.slot(slot_idx).request_id != events[ru].request_id) {
            events[ru].is_finished = true;
            clear_slot_runtime(slot_idx);
        }
    }
    if (on_event) {
        for (int r = 0; r < live_rows; ++r) {
            on_event(events[static_cast<size_t>(r)]);
        }
    }
    return WARP_OK;
}

warp_status_t SchedulerPipeA::step(const StepCallback& on_event) {
    StepPlan plan{};
    if (const warp_status_t st = core_.plan_next_step(plan); st != WARP_OK) {
        return st;
    }
    switch (plan.kind) {
    case StepKind::Idle:
        return WARP_OK;
    case StepKind::PrefillChunk:
        return execute_prefill_step(plan.prefill, on_event);
    case StepKind::DecodeBatch:
        return execute_decode_step(plan.decode, on_event);
    }
    return WARP_ERR_INTERNAL;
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
    const warp_status_t st = core_.cancel(request_id);
    if (st == WARP_OK && slot_idx.has_value()) {
        clear_slot_runtime(*slot_idx);
    }
    return st;
}

warp_status_t SchedulerPipeA::answer_now(uint64_t request_id) {
    const std::optional<size_t> slot_idx = core_.find_slot(request_id);
    if (!slot_idx.has_value()) {
        return WARP_ERR_INVALID_ARG;
    }
    if (const warp_status_t st = ensure_slot_sampler(*slot_idx); st != WARP_OK) {
        return st;
    }
    slot_rt_[*slot_idx].sampler.request_answer_now();
    return WARP_OK;
}

warp_status_t SchedulerPipeA::clear_cache() {
    core_.clear_cache();
    (void)backend_->reservoir().trim_free_pool(0U);
    return WARP_OK;
}

warp_status_t SchedulerPipeA::score_forced(const ForcedScoreRequest& req, ForcedScoreResult& out) {
    out = ForcedScoreResult{};
    const int32_t vocab_size = backend_->model_info().vocab_size;
    const int32_t hidden_size = backend_->model_info().hidden_size;

    if (req.token_ids.size() < 2U ||
        std::cmp_greater(req.token_ids.size(), config_.max_context_tokens) || req.chunk_size <= 0 ||
        req.chunk_size > config_.max_chunk_tokens || req.lm_head_micro_batch <= 0 ||
        req.lm_head_micro_batch > backend_->max_logits_rows()) {
        return WARP_ERR_INVALID_ARG;
    }
    for (const int32_t tok : req.token_ids) {
        if (tok < 0 || tok >= vocab_size) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    SequenceKvState seq_kv{};
    const SequenceKvReleaseGuard kv_guard(prefix_cache_, seq_kv);

    const int total_tokens = static_cast<int>(req.token_ids.size());
    const bool use_cache = req.use_prefix_cache && config_.enable_prefix_cache;
    // Lookup on first N-1 tokens so hit_tokens <= N-2 (aligned down), guaranteeing >= 1 target.
    const std::span<const int32_t> lookup_tokens =
        std::span<const int32_t>(req.token_ids).first(req.token_ids.size() - 1U);
    const int hit_tokens = use_cache ? prefix_cache_.lookup_and_pin(lookup_tokens, seq_kv) : 0;
    out.prefix_hit_tokens = static_cast<uint64_t>(hit_tokens);

    const int rem_tokens = total_tokens - hit_tokens;
    const int num_targets = std::max(0, (total_tokens - 1) - hit_tokens);
    out.target_logprobs.reserve(static_cast<size_t>(num_targets));
    out.argmax_ids.reserve(static_cast<size_t>(num_targets));

    const bool has_logit_hook =
        (trace_hooks_ != nullptr && trace_hooks_->on_lm_head_logits != nullptr);
    const bool need_post_softcap_logits = req.capture_full_logits || has_logit_hook;
    if (req.capture_full_logits) {
        out.full_logits.resize(static_cast<size_t>(rem_tokens) * static_cast<size_t>(vocab_size));
    }

    const float softcap = backend_->final_logit_softcap();
    float* const d_logits = backend_->d_decode_logits_buffer();
    std::vector<sampling::ForcedScoreRowOutput> host_forced_out(
        static_cast<size_t>(std::max(1, req.lm_head_micro_batch)));
    double sum_logprob = 0.0;

    if (req.chunk_size == 1) {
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
                const auto exec_guard = backend_->quiescer().acquire_execution_guard();
                StreamSyncOnExit sync_on_exit(stream_);

                tok_ids[0] = req.token_ids[static_cast<size_t>(pos)];
                positions[0] = pos;
                kv_lens[0] = pos + 1;
                row_to_seq[0] = 0;
                pack_slot_block_tables(0U, seq_kv);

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
                    if (req.capture_full_logits) {
                        const size_t dst_off =
                            static_cast<size_t>(pos - hit_tokens) * static_cast<size_t>(vocab_size);
                        if (const cudaError_t err =
                                cudaMemcpyAsync(out.full_logits.data() + dst_off, d_logits,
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
                const double lp = static_cast<double>(host_forced_out[0].target_logprob);
                out.target_logprobs.push_back(lp);
                out.argmax_ids.push_back(host_forced_out[0].argmax_id);
                sum_logprob += lp;
            }

            if (use_cache) {
                if (const warp_status_t st =
                        prefix_cache_.publish_prefix_blocks(seq_kv, req.token_ids, pos + 1);
                    st != WARP_OK) {
                    return st;
                }
            }
        }
    } else {
        const std::vector<ForcedScoreChunkPlan> chunks =
            plan_forced_score_chunks(rem_tokens, req.chunk_size, req.lm_head_micro_batch);
        std::byte* base = host_stage_ptr();
        auto* tok_ids = reinterpret_cast<int32_t*>(base + stage_layout_.token_ids_off);
        auto* positions = reinterpret_cast<int32_t*>(base + stage_layout_.positions_off);
        auto* row_to_seq = reinterpret_cast<int32_t*>(base + stage_layout_.row_to_seq_off);

        for (const ForcedScoreChunkPlan& chunk : chunks) {
            const int q_offset = hit_tokens + chunk.q_offset;
            const int chunk_len = chunk.chunk_len;
            const int kv_len_after = q_offset + chunk_len;

            if (const warp_status_t st =
                    prefix_cache_.allocate_blocks_for_range(seq_kv, q_offset, chunk_len);
                st != WARP_OK) {
                return st;
            }
            {
                const auto exec_guard = backend_->quiescer().acquire_execution_guard();
                StreamSyncOnExit sync_on_exit(stream_);

                for (int i = 0; i < chunk_len; ++i) {
                    tok_ids[i] = req.token_ids[static_cast<size_t>(q_offset + i)];
                    positions[i] = q_offset + i;
                    row_to_seq[i] = 0;
                }
                pack_slot_block_tables(0U, seq_kv);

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
                    .seq_id = 0,
                    .q_offset = q_offset,
                    .chunk_len = chunk_len,
                    .kv_len_after = kv_len_after,
                    .d_residual_out_optional = nullptr,
                    .trace_hooks = trace_hooks_,
                };

                void* const norm_buf = backend_->d_prefill_norm_buffer();
                if (const warp_status_t st = backend_->forward_prefill_chunk(
                        args, norm_buf, /*compute_all_norm_rows=*/true, stream_);
                    st != WARP_OK) {
                    return st;
                }

                const auto* norm_u16 = static_cast<const uint16_t*>(norm_buf);
                for (const MicroBatchRange& mb : chunk.lm_head_micro_batches) {
                    const int global_start = hit_tokens + mb.global_offset;
                    const int scored_in_mb =
                        std::max(0, std::min(mb.count, (total_tokens - 1) - global_start));
                    const int lm_rows = need_post_softcap_logits ? mb.count : scored_in_mb;
                    if (lm_rows <= 0) {
                        continue;
                    }

                    const uint16_t* row_ptr = norm_u16 + (static_cast<size_t>(mb.local_offset) *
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
                        if (req.capture_full_logits) {
                            const size_t dst_off = static_cast<size_t>(global_start - hit_tokens) *
                                                   static_cast<size_t>(vocab_size);
                            if (const cudaError_t err = cudaMemcpyAsync(
                                    out.full_logits.data() + dst_off, d_logits,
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
                    for (int r = 0; r < scored_in_mb; ++r) {
                        const double lp = static_cast<double>(
                            host_forced_out[static_cast<size_t>(r)].target_logprob);
                        out.target_logprobs.push_back(lp);
                        out.argmax_ids.push_back(host_forced_out[static_cast<size_t>(r)].argmax_id);
                        sum_logprob += lp;
                    }
                }

                if (sync_on_exit.is_armed()) {
                    const cudaError_t sync_err = cudaStreamSynchronize(stream_);
                    sync_on_exit.disarm();
                    if (sync_err != cudaSuccess) {
                        return cuda_to_warp(sync_err);
                    }
                }
            }

            if (use_cache) {
                if (const warp_status_t st =
                        prefix_cache_.publish_prefix_blocks(seq_kv, req.token_ids, kv_len_after);
                    st != WARP_OK) {
                    return st;
                }
            }
        }
    }

    if (!out.target_logprobs.empty()) {
        const double mean_nll = -(sum_logprob / static_cast<double>(out.target_logprobs.size()));
        out.ppl = std::exp(mean_nll);
    }
    return WARP_OK;
}

EngineMetrics SchedulerPipeA::metrics() const {
    EngineMetrics m = core_.metrics();
    m.vram_weights_bytes = backend_->model_info().vram_weights_bytes;
    m.vram_kv_bytes =
        (backend_->swa_kv_arena().mapped_pages() + backend_->global_kv_arena().mapped_pages()) *
        kVmmPageBytes;
    return m;
}

const EngineModelInfo& SchedulerPipeA::model_info() const {
    return backend_->model_info();
}

const sampling::ReasoningDialect& SchedulerPipeA::dialect() const {
    return backend_->dialect();
}

} // namespace warp::scheduler
