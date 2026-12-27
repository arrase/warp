#include "gemma4_26b_runner.hpp"

#include "gemma4_mtp_drafter.hpp"
#include "warp/attn/attn.hpp"
#include "warp/checked_math.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/moe_dispatch.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_int4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"
#include "warp/scheduler/scheduler_core.hpp"
#include "warp/scheduler/scheduler_pipe_a.hpp"
#include "warp/warp_convert.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace warp::models::gemma4_26b {
namespace {

inline constexpr uint64_t kScratchAlign = 256ULL;
inline constexpr uint64_t kMinStageMarginBytes = 16ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kExpertPoolSpinUs = 200U;

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

template <typename T>
[[nodiscard]] warp_status_t alloc_scratch_typed(ScratchArena& scratch, size_t count,
                                                T*& out_ptr) noexcept {
    const size_t bytes = std::max<size_t>(1U, count) * sizeof(T);
    auto slice = scratch.alloc(bytes, kScratchAlign);
    if (!slice.ok()) {
        return slice.status;
    }
    out_ptr = reinterpret_cast<T*>(slice.value->va);
    return WARP_OK;
}

[[nodiscard]] bool is_stream_capturing(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone;
}

struct ScopedExpertPoolStep {
    kernels::ExpertPool* pool = nullptr;

    explicit ScopedExpertPoolStep(kernels::ExpertPool* p) noexcept : pool(p) {
        if (pool != nullptr) {
            pool->begin_step();
        }
    }
    ~ScopedExpertPoolStep() noexcept {
        if (pool != nullptr) {
            pool->quiesce();
        }
    }

    ScopedExpertPoolStep(const ScopedExpertPoolStep&) = delete;
    ScopedExpertPoolStep& operator=(const ScopedExpertPoolStep&) = delete;
};

[[nodiscard]] attn::AttnKvTableDeviceView
make_layer_kv_view(const Gemma4_26bLayerWeights& layer, const Gemma4_26bWeights& weights,
                   const uint32_t* d_swa_tables, const uint32_t* d_global_tables,
                   int max_swa_blocks_per_seq, int max_global_blocks_per_seq,
                   int swa_layer_stride_entries, int global_layer_stride_entries) noexcept {
    if (layer.is_global) {
        const size_t offset =
            static_cast<size_t>(layer.group_idx) * static_cast<size_t>(global_layer_stride_entries);
        return attn::AttnKvTableDeviceView{
            .kv_base_va = reinterpret_cast<void*>(weights.global_kv_arena().base_va()),
            .d_block_tables = d_global_tables + offset,
            .max_logical_blocks_per_seq = max_global_blocks_per_seq,
            .guard_block_id = weights.global_kv_arena().guard_block_id(),
        };
    }
    const size_t offset =
        static_cast<size_t>(layer.group_idx) * static_cast<size_t>(swa_layer_stride_entries);
    return attn::AttnKvTableDeviceView{
        .kv_base_va = reinterpret_cast<void*>(weights.swa_kv_arena().base_va()),
        .d_block_tables = d_swa_tables + offset,
        .max_logical_blocks_per_seq = max_swa_blocks_per_seq,
        .guard_block_id = weights.swa_kv_arena().guard_block_id(),
    };
}

} // namespace

Gemma4_26bBackend::Gemma4_26bBackend(PrivateTag,
                                     std::unique_ptr<Gemma4_26bWeights> weights) noexcept
    : weights_(std::move(weights)) {}

Gemma4_26bBackend::~Gemma4_26bBackend() noexcept {
    invalidate_graphs();
    drafter_.reset();

    if (weights_) {
        if (weights_->copy_stream() != nullptr) {
            (void)cudaStreamSynchronize(weights_->copy_stream());
        }
        (void)cudaStreamSynchronize(weights_->runtime().compute_stream());
    }

    if (ev_cold_worklist_ready_ != nullptr) {
        (void)cudaEventDestroy(ev_cold_worklist_ready_);
        ev_cold_worklist_ready_ = nullptr;
    }
    if (ev_stage2b_ready_ != nullptr) {
        (void)cudaEventDestroy(ev_stage2b_ready_);
        ev_stage2b_ready_ = nullptr;
    }
    for (cudaEvent_t& ev : ev_bank_ready_) {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    for (cudaEvent_t& ev : ev_bank_done_) {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    for (cudaEvent_t& ev : ev_moe_start_) {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    for (cudaEvent_t& ev : ev_moe_end_) {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    if (expert_pool_) {
        expert_pool_->quiesce();
        expert_pool_.reset();
    }
}

Result<std::unique_ptr<Gemma4_26bBackend>>
Gemma4_26bBackend::create(const Gemma4_26bOptions& options) {
    auto weights_res = Gemma4_26bWeights::load(options);
    if (!weights_res.ok()) {
        return Result<std::unique_ptr<Gemma4_26bBackend>>::failure(std::move(weights_res.error));
    }

    auto backend = std::make_unique<Gemma4_26bBackend>(PrivateTag{}, std::move(*weights_res.value));
    backend->current_cfg_ = options.scheduler;
    backend->moe_trace_hooks_ = options.moe_trace_hooks;

    if (const warp_status_t st = backend->init_runtime_resources(); st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_26bBackend>>::failure(std::format(
            "failed to initialize Gemma 4 26B IPC/event/ExpertPool resources (status={})",
            static_cast<int>(st)));
    }
    if (const warp_status_t st = backend->alloc_scratch_buffers(options.scheduler); st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_26bBackend>>::failure(
            std::format("failed to allocate Gemma 4 26B aliased VA_Scratch buffers (status={})",
                        static_cast<int>(st)));
    }
    if (const warp_status_t st = backend->prepare_for_capture(
            static_cast<int>(backend->max_w4a16_m_), options.scheduler.max_context_tokens, nullptr);
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_26bBackend>>::failure(
            std::format("failed to prepare Gemma 4 26B attention/W4A16/MoE kernels (status={})",
                        static_cast<int>(st)));
    }

    // Construct official FROZEN_KV_MTP QAT drafter when 'drafter/mtp' is embedded in .warp.
    if (backend->weights_->warp_file().find_section(kSectionDrafterMtp) != nullptr) {
        const bool start_enabled = (options.scheduler.speculative == WARP_SPECULATIVE_ENABLED ||
                                    options.scheduler.speculative == WARP_SPECULATIVE_AUTO);
        speculative::mtp::Gemma4MtpOptions mtp_opts{};
        mtp_opts.warp_file = &backend->weights_->warp_file();
        mtp_opts.reservoir = &backend->weights_->reservoir();
        mtp_opts.quiescer = &backend->weights_->quiescer();
        mtp_opts.cublaslt = &backend->weights_->cublaslt_executor();
        mtp_opts.swa_kv_arena = &backend->weights_->swa_kv_arena();
        mtp_opts.global_kv_arena = &backend->weights_->global_kv_arena();
        mtp_opts.swa_attn_cfg = backend->weights_->swa_attn_cfg();
        mtp_opts.global_attn_cfg = backend->weights_->global_attn_cfg();
        mtp_opts.target_views = backend->target_frozen_kv_views();
        mtp_opts.sm_count = static_cast<int>(backend->weights_->prober_result().sm_count);
        mtp_opts.max_context_tokens = options.scheduler.max_context_tokens;
        mtp_opts.start_enabled = start_enabled;
        mtp_opts.cublaslt_pipeline = &backend->weights_->cublaslt_pipeline();

        auto drafter_res = speculative::mtp::Gemma4MtpDrafter::create(mtp_opts);
        if (!drafter_res.ok()) {
            return Result<std::unique_ptr<Gemma4_26bBackend>>::failure(
                std::format("failed to create Gemma 4 26B MTP drafter: {}", drafter_res.error));
        }
        backend->drafter_ = std::move(*drafter_res.value);
    }

    return Result<std::unique_ptr<Gemma4_26bBackend>>::success(std::move(backend));
}

warp_status_t Gemma4_26bBackend::init_runtime_resources() {
    const Gemma4_26bConfig& mc = weights_->config();
    const size_t h = static_cast<size_t>(mc.dims.hidden_size);
    const size_t num_experts = static_cast<size_t>(mc.dims.num_experts);
    const size_t num_layers = static_cast<size_t>(mc.dims.num_hidden_layers);
    const size_t cold_elems = static_cast<size_t>(kernels::kMoeMaxColdTokens) * h;

    // Single PortableMapped PinnedWarpArena backing all host<->GPU IPC structs (0 B in VA_Scratch).
    size_t cursor = 0U;
    auto push_slice = [&](size_t bytes, size_t& off_out) noexcept {
        off_out = static_cast<size_t>(round_up_u64(cursor, kScratchAlign));
        cursor = off_out + bytes;
    };

    size_t x_off = 0U;
    size_t y_off = 0U;
    size_t wl_off = 0U;
    size_t ptr0_off = 0U;
    size_t ptr1_off = 0U;
    size_t cnt_off = 0U;
    push_slice(cold_elems * sizeof(uint16_t), x_off);
    push_slice(cold_elems * sizeof(float), y_off);
    push_slice(sizeof(kernels::CpuColdWorklist), wl_off);
    push_slice(num_experts * sizeof(const void*), ptr0_off);
    push_slice(num_experts * sizeof(const void*), ptr1_off);
    push_slice(num_layers * num_experts * sizeof(uint32_t), cnt_off);
    const size_t total_ipc_bytes = static_cast<size_t>(round_up_u64(cursor, kScratchAlign));

    auto ipc_res = PinnedWarpArena::allocate_unregistered(total_ipc_bytes);
    if (!ipc_res.ok()) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    host_ipc_pinned_ = std::move(*ipc_res.value);
    if (auto reg = host_ipc_pinned_.register_with_cuda(HostRegisterMode::PortableMapped);
        !reg.ok()) {
        return WARP_ERR_CUDA;
    }
    std::memset(host_ipc_pinned_.data(), 0, host_ipc_pinned_.size());

    std::byte* const h_base = host_ipc_pinned_.data();
    auto* const d_base = static_cast<std::byte*>(host_ipc_pinned_.device_ptr());
    h_x_moe_bf16_host_ = reinterpret_cast<uint16_t*>(h_base + x_off);
    h_y_cpu_f32_host_ = reinterpret_cast<float*>(h_base + y_off);
    h_y_cpu_f32_dev_ = reinterpret_cast<float*>(d_base + y_off);
    h_worklist_host_ = reinterpret_cast<kernels::CpuColdWorklist*>(h_base + wl_off);
    h_worklist_dev_ = reinterpret_cast<kernels::CpuColdWorklist*>(d_base + wl_off);
    h_stream_ptrs_pinned_[0] = reinterpret_cast<const void**>(h_base + ptr0_off);
    h_stream_ptrs_pinned_[1] = reinterpret_cast<const void**>(h_base + ptr1_off);
    h_online_counts_pinned_ = reinterpret_cast<uint32_t*>(h_base + cnt_off);

    if (cudaEventCreateWithFlags(&ev_cold_worklist_ready_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_stage2b_ready_, cudaEventDisableTiming) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }
    for (size_t b = 0U; b < 2U; ++b) {
        if (cudaEventCreateWithFlags(&ev_bank_ready_[b], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_bank_done_[b], cudaEventDisableTiming) != cudaSuccess) {
            return WARP_ERR_CUDA;
        }
    }
    ev_moe_start_.resize(num_layers, nullptr);
    ev_moe_end_.resize(num_layers, nullptr);
    for (size_t l = 0U; l < num_layers; ++l) {
        if (cudaEventCreateWithFlags(&ev_moe_start_[l], cudaEventDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_moe_end_[l], cudaEventDefault) != cudaSuccess) {
            return WARP_ERR_CUDA;
        }
    }

    // Spawn ExpertPool ONLY in HYBRID_ELASTIC (0 threads in FULL_RESIDENT).
    if (weights_->is_hybrid_elastic()) {
        const warp_prober_result_t& prober = weights_->prober_result();
        const size_t n_workers =
            std::min<size_t>(prober.cpu_worker_count, static_cast<size_t>(WARP_PROBER_MAX_WORKERS));
        std::vector<uint32_t> cpu_ids(prober.worker_cpu_ids, prober.worker_cpu_ids + n_workers);
        expert_pool_ = std::make_unique<kernels::ExpertPool>(kernels::CpuMoeConfig{
            .worker_cpu_ids = std::move(cpu_ids),
            .isa_override = std::nullopt,
            .lazy_start = true,
            .spin_us = kExpertPoolSpinUs,
        });
    }

    return WARP_OK;
}

warp_status_t Gemma4_26bBackend::alloc_scratch_buffers(const scheduler::SchedulerConfig& cfg) {
    const Gemma4_26bConfig& mc = weights_->config();
    const int max_bucket = std::max(
        std::max(cfg.max_batch, scheduler::select_decode_bucket(cfg.max_batch, cfg.max_batch)),
        scheduler::kMaxFfDecodeRows);

    max_chunk_tokens_ = cfg.max_chunk_tokens;
    max_decode_rows_ = max_bucket;
    max_logits_rows_ = std::max(max_bucket, cfg.eval_lm_head_micro_batch);
    max_w4a16_m_ =
        std::max<int64_t>(std::max<int64_t>(1LL, weights_->int4_cal().m_switch - 1LL), max_bucket);
    max_context_tokens_ = cfg.max_context_tokens;

    const int64_t max_rows = std::max(max_chunk_tokens_, max_decode_rows_);
    const auto rows_u = static_cast<size_t>(max_rows);
    const auto h = static_cast<size_t>(mc.dims.hidden_size);
    const auto ffn = static_cast<size_t>(mc.dims.intermediate_size);
    const auto top_k = static_cast<size_t>(mc.dims.top_k_experts);
    const auto swa_qkv =
        static_cast<size_t>(mc.dims.num_attention_heads + (2 * mc.num_key_value_heads)) *
        static_cast<size_t>(mc.head_dim);
    const auto global_qk =
        static_cast<size_t>(mc.dims.num_attention_heads + mc.num_global_key_value_heads) *
        static_cast<size_t>(mc.global_head_dim);
    const size_t max_qkv_cols = std::max(swa_qkv, global_qk);
    const size_t max_q_cols = static_cast<size_t>(mc.dims.num_attention_heads) *
                              static_cast<size_t>(std::max(mc.head_dim, mc.global_head_dim));
    const int sm_count = static_cast<int>(weights_->prober_result().sm_count);

    ScratchArena& scratch = weights_->scratch_arena();
    scratch.reset_all();
    const uint64_t transient_cap = scratch.transient_bytes();

    // ---- Slab 0: cross-stage fixed-VA buffers (~11 MiB at max_rows=512) ----
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, d_residual_f32_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, d_norm_bf16_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, d_branch_bf16_);
        st != WARP_OK) {
        return st;
    }
    const ScratchMark stage1_base = scratch.mark();
    const uint64_t slab0_bytes = scratch.used_bytes();

    // ---- Stage 1 (Attention): aliased at stage_base ----
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * max_qkv_cols, d_qkv_bf16_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * max_q_cols, d_q_rot_bf16_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            alloc_scratch_typed(scratch, rows_u * max_q_cols, d_attn_out_bf16_);
        st != WARP_OK) {
        return st;
    }
    const size_t max_attn_q8_k = std::max(h, max_q_cols);
    if (const warp_status_t st =
            alloc_scratch_typed(scratch, rows_u * max_attn_q8_k, d_attn_q8_codes_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(
            scratch, rows_u * (max_attn_q8_k / static_cast<size_t>(kernels::kQuantGroupSize)),
            d_attn_q8_scales_);
        st != WARP_OK) {
        return st;
    }

    d_attn_w4a16_scratch_bytes_ = std::max({
        kernels::w4a16_decode_scratch_bytes(max_w4a16_m_, static_cast<int64_t>(swa_qkv),
                                            mc.dims.hidden_size, sm_count),
        kernels::w4a16_decode_scratch_bytes(max_w4a16_m_, static_cast<int64_t>(global_qk),
                                            mc.dims.hidden_size, sm_count),
        kernels::w4a16_decode_scratch_bytes(max_w4a16_m_, mc.dims.hidden_size,
                                            static_cast<int64_t>(max_q_cols), sm_count),
    });
    d_attn_w4a16_scratch_ = nullptr;
    if (d_attn_w4a16_scratch_bytes_ > 0U) {
        auto sl = scratch.alloc(d_attn_w4a16_scratch_bytes_, kScratchAlign);
        if (!sl.ok()) {
            return sl.status;
        }
        d_attn_w4a16_scratch_ = reinterpret_cast<void*>(sl.value->va);
    }

    const int swa_max_active =
        attn::compute_active_kv_len(max_context_tokens_, weights_->swa_attn_cfg().window_size);
    const int global_max_active =
        attn::compute_active_kv_len(max_context_tokens_, weights_->global_attn_cfg().window_size);
    d_attn_split_scratch_bytes_ = std::max(
        attn::attn_decode_scratch_bytes(max_decode_rows_, mc.dims.num_attention_heads, mc.head_dim,
                                        swa_max_active, mc.num_key_value_heads, sm_count),
        attn::attn_decode_scratch_bytes(max_decode_rows_, mc.dims.num_attention_heads,
                                        mc.global_head_dim, global_max_active,
                                        mc.num_global_key_value_heads, sm_count));
    d_attn_split_scratch_ = nullptr;
    if (d_attn_split_scratch_bytes_ > 0U) {
        auto sl = scratch.alloc(d_attn_split_scratch_bytes_, kScratchAlign);
        if (!sl.ok()) {
            return sl.status;
        }
        d_attn_split_scratch_ = reinterpret_cast<void*>(sl.value->va);
    }
    const uint64_t stage1_end = scratch.used_bytes();
    if (const warp_status_t st = scratch.reset(stage1_base); st != WARP_OK) {
        return st;
    }

    // ---- Stage 2 (Parallel Dense MLP + MoE + Prefill Streaming): aliased at stage_base ----
    const ScratchMark stage2_base = scratch.mark();
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, d_pre_ffw2_bf16_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * top_k, d_topk_indices_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * top_k, d_topk_weights_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, d_moe_out_bf16_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, d_moe_accum_f32_);
        st != WARP_OK) {
        return st;
    }
    const ScratchMark stage2_sub_base = scratch.mark();

    // Sub-Stage 2A (Dense MLP + Router): mutually exclusive with Sub-Stage 2B.
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, d_router_in_bf16_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * ffn * 2U, d_gate_up_bf16_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            alloc_scratch_typed(scratch, static_cast<size_t>(max_w4a16_m_) * ffn, d_geglu_bf16_);
        st != WARP_OK) {
        return st;
    }
    const size_t max_ffn_q8_k = std::max(h, ffn);
    if (const warp_status_t st =
            alloc_scratch_typed(scratch, rows_u * max_ffn_q8_k, d_ffn_q8_codes_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(
            scratch, rows_u * (max_ffn_q8_k / static_cast<size_t>(kernels::kQuantGroupSize)),
            d_ffn_q8_scales_);
        st != WARP_OK) {
        return st;
    }
    d_ffn_w4a16_scratch_bytes_ =
        std::max(kernels::w4a16_decode_scratch_bytes(max_w4a16_m_, static_cast<int64_t>(ffn * 2U),
                                                     mc.dims.hidden_size, sm_count),
                 kernels::w4a16_decode_scratch_bytes(max_w4a16_m_, mc.dims.hidden_size,
                                                     static_cast<int64_t>(ffn), sm_count));
    d_ffn_w4a16_scratch_ = nullptr;
    if (d_ffn_w4a16_scratch_bytes_ > 0U) {
        auto sl = scratch.alloc(d_ffn_w4a16_scratch_bytes_, kScratchAlign);
        if (!sl.ok()) {
            return sl.status;
        }
        d_ffn_w4a16_scratch_ = reinterpret_cast<void*>(sl.value->va);
    }
    const kernels::MoeRouterScratchLayout router_lay =
        kernels::moe_router_scratch_layout(max_rows, weights_->moe_geom(), /*fp32_logits=*/true);
    if (router_lay.total_bytes == 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    d_router_scratch_bytes_ = router_lay.total_bytes;
    {
        auto sl = scratch.alloc(d_router_scratch_bytes_, kScratchAlign);
        if (!sl.ok()) {
            return sl.status;
        }
        d_router_scratch_ = reinterpret_cast<void*>(sl.value->va);
    }
    const uint64_t stage2a_end = scratch.used_bytes();
    if (const warp_status_t st = scratch.reset(stage2_sub_base); st != WARP_OK) {
        return st;
    }

    // Sub-Stage 2B (MoE Dispatch + Double-Buffered MoePrefillStreamCoordinator Slab).
    size_t max_moe_disp_bytes = 0U;
    for (int64_t pm = 1LL; pm <= max_rows; ++pm) {
        const kernels::MoeInt4DispatchScratchLayout lay = kernels::moe_int4_dispatch_scratch_layout(
            pm, weights_->moe_geom(), weights_->moe_cal());
        if (lay.total_bytes == 0U) {
            return WARP_ERR_INVALID_ARG;
        }
        max_moe_disp_bytes = std::max(max_moe_disp_bytes, lay.total_bytes);
    }
    d_moe_dispatch_scratch_bytes_ = max_moe_disp_bytes;
    {
        auto sl = scratch.alloc(d_moe_dispatch_scratch_bytes_, kScratchAlign);
        if (!sl.ok()) {
            return sl.status;
        }
        d_moe_dispatch_scratch_ = reinterpret_cast<void*>(sl.value->va);
    }

    const uint64_t used_before_stream = scratch.used_bytes();
    if (used_before_stream + kMinStageMarginBytes > transient_cap) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    const uint64_t avail_stream_bytes = transient_cap - kMinStageMarginBytes - used_before_stream;
    const uint64_t blob_stride = weights_->moe_blob_layout().blob_stride_bytes;
    const size_t max_slots_fit = static_cast<size_t>(avail_stream_bytes / (2ULL * blob_stride));
    const size_t batch_slots =
        std::min<size_t>(max_slots_fit, static_cast<size_t>(mc.dims.num_experts));
    if (batch_slots == 0U) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    const uint64_t stream_slab_bytes = 2ULL * static_cast<uint64_t>(batch_slots) * blob_stride;
    auto stream_sl = scratch.alloc(stream_slab_bytes, kScratchAlign);
    if (!stream_sl.ok()) {
        return stream_sl.status;
    }
    auto coord_res = MoePrefillStreamCoordinator::create(
        stream_sl.value->va, stream_sl.value->size_bytes, blob_stride, batch_slots);
    if (!coord_res.ok()) {
        return coord_res.status;
    }
    prefill_stream_coord_ = *coord_res.value;
    const uint64_t stage2b_end = scratch.used_bytes();
    if (const warp_status_t st = scratch.reset(stage2_base); st != WARP_OK) {
        return st;
    }

    // ---- Stage 3 (Post-L29 lm_head & Sampling): allocated last so cursor stays at ~75 MiB ----
    if (const warp_status_t st = alloc_scratch_typed(scratch,
                                                     static_cast<size_t>(max_logits_rows_) *
                                                         static_cast<size_t>(mc.dims.vocab_size),
                                                     d_decode_logits_);
        st != WARP_OK) {
        return st;
    }
    d_lm_mxfp8_codes_ = nullptr;
    d_lm_mxfp8_scales_ = nullptr;
    if (weights_->uses_mxfp8_lm_head()) {
        if (const warp_status_t st = alloc_scratch_typed(
                scratch, static_cast<size_t>(max_logits_rows_) * h, d_lm_mxfp8_codes_);
            st != WARP_OK) {
            return st;
        }
        const size_t scale_bytes =
            kernels::mxfp8_scale_buffer_bytes(max_logits_rows_, mc.dims.hidden_size);
        if (const warp_status_t st = alloc_scratch_typed(scratch, scale_bytes, d_lm_mxfp8_scales_);
            st != WARP_OK) {
            return st;
        }
    }
    const uint64_t stage3_end = scratch.used_bytes();

    // Enforce >= 16 MiB headroom below VA_Scratch transient capacity across every aliased stage.
    const uint64_t peak_bytes = std::max({stage1_end, stage2a_end, stage2b_end, stage3_end});
    if (peak_bytes + kMinStageMarginBytes > transient_cap) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    scratch_budget_ = Gemma4_26bScratchBudget{
        .transient_capacity_bytes = transient_cap,
        .slab0_bytes = slab0_bytes,
        .stage1_attn_end_bytes = stage1_end,
        .stage2a_ffn_end_bytes = stage2a_end,
        .stage2b_moe_end_bytes = stage2b_end,
        .stage3_lm_head_end_bytes = stage3_end,
        .peak_bytes = peak_bytes,
        .remaining_margin_bytes = transient_cap - peak_bytes,
        .prefill_stream_batch_slots = batch_slots,
    };
    return WARP_OK;
}

warp_status_t Gemma4_26bBackend::prepare_for_capture(int max_decode_rows, int max_kv_len,
                                                     cudaStream_t stream) {
    if (max_decode_rows <= 0 || max_kv_len <= 0 || max_kv_len > max_context_tokens_) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!attn_prepared_) {
        if (const warp_status_t st = attn::attn_prepare(weights_->swa_attn_cfg()); st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = attn::attn_prepare(weights_->global_attn_cfg());
            st != WARP_OK) {
            return st;
        }
        attn_prepared_ = true;
    }
    const int64_t target_m = std::max<int64_t>(max_decode_rows, max_w4a16_m_);
    if (target_m > prepared_w4a16_m_) {
        if (const warp_status_t st = kernels::w4a16_decode_prepare(target_m); st != WARP_OK) {
            return st;
        }
        prepared_w4a16_m_ = target_m;
    }
    const int64_t target_moe_m = std::max<int64_t>(64LL, target_m);
    if (target_moe_m > prepared_moe_m_) {
        if (const warp_status_t st = kernels::moe_int4_dispatch_prepare(target_moe_m);
            st != WARP_OK) {
            return st;
        }
        prepared_moe_m_ = target_moe_m;
    }
    if (drafter_ != nullptr && drafter_->is_ready()) {
        if (const warp_status_t st = drafter_->prepare_for_capture(max_kv_len, stream);
            st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

warp_status_t Gemma4_26bBackend::embed_gather_tokens(const int32_t* d_token_ids, int64_t rows,
                                                     cudaStream_t stream) noexcept {
    const Gemma4_26bConfig& mc = weights_->config();
    return kernels::embed_gather_bf16_to_f32(weights_->embed_table(), d_token_ids, d_residual_f32_,
                                             rows, mc.dims.hidden_size, mc.dims.vocab_size,
                                             mc.norm.embed_scale, stream);
}

warp_status_t Gemma4_26bBackend::run_layer_ffn_entry(int layer_idx, int64_t rows, bool use_w4a8,
                                                     CublasLtRegime router_regime,
                                                     cudaStream_t stream) {
    const Gemma4_26bConfig& mc = weights_->config();
    const Gemma4_26bLayerWeights& lw = weights_->layers()[static_cast<size_t>(layer_idx)];
    const int h = mc.dims.hidden_size;
    const float eps = mc.norm.rms_norm_eps;

    const kernels::ParallelFfnInputsF32Params in_p{
        .x_residual_f32 = d_residual_f32_,
        .w_pre_ffw_1 = lw.pre_ffw_norm_w,
        .w_pre_ffw_1_dtype = lw.pre_ffw_norm_dtype,
        .w_pre_ffw_2 = lw.pre_ffw_2_norm_w,
        .w_pre_ffw_2_dtype = lw.pre_ffw_2_norm_dtype,
        .w_router_scale = lw.router_scale,
        .w_router_scale_dtype = lw.router_scale_elem_dtype,
        .out_pre_ffw_1 = d_norm_bf16_,
        .out_pre_ffw_2 = d_pre_ffw2_bf16_,
        .out_router_bf16 = d_router_in_bf16_,
        .rows = rows,
        .hidden_dim = h,
        .eps = eps,
        .weight_offset = 0.0F,
    };
    if (const warp_status_t st = kernels::parallel_ffn_inputs_f32(in_p, stream); st != WARP_OK) {
        return st;
    }
    if (use_w4a8) {
        if (const warp_status_t st = kernels::act_q8_g32_bf16(
                d_norm_bf16_, d_ffn_q8_codes_, d_ffn_q8_scales_, nullptr, rows, h, stream);
            st != WARP_OK) {
            return st;
        }
    }
    const kernels::MoeRouterForwardParams rp{
        .x_bf16 = nullptr,
        .router_proj_bf16 = lw.router_proj_bf16,
        .router_scale_opt = nullptr,
        .router_scale_dtype = lw.router_scale_moe_dtype,
        .per_expert_scale_opt = lw.router_per_expert_scale,
        .per_expert_scale_dtype = lw.router_per_expert_scale_dtype,
        .topk_indices_out = d_topk_indices_,
        .topk_weights_out = d_topk_weights_,
        .m = rows,
        .geom = weights_->moe_geom(),
        .cublaslt_regime = router_regime,
        .logits_dtype = CublasLtOutputDtype::FP32,
        .scratch = d_router_scratch_,
        .scratch_bytes = d_router_scratch_bytes_,
        .x_f32 = nullptr,
        .precomputed_prenorm_bf16 = d_router_in_bf16_,
    };
    return kernels::moe_router_forward(weights_->cublaslt_executor(), weights_->cublaslt_pipeline(),
                                       rp, stream);
}

warp_status_t Gemma4_26bBackend::run_layer_dense_mlp(int layer_idx, int64_t rows, bool use_w4a8,
                                                     cudaStream_t stream) {
    const Gemma4_26bConfig& mc = weights_->config();
    const Gemma4_26bLayerWeights& lw = weights_->layers()[static_cast<size_t>(layer_idx)];
    const int sm_count = static_cast<int>(weights_->prober_result().sm_count);

    if (use_w4a8) {
        if (const warp_status_t st = kernels::w4a8_tma_gemm_bf16(
                d_ffn_q8_codes_, d_ffn_q8_scales_, lw.gate_up_proj.codes, lw.gate_up_proj.scales,
                d_gate_up_bf16_, rows, lw.gate_up_proj.n, lw.gate_up_proj.k, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                kernels::geglu_q8_g32_bf16(d_gate_up_bf16_, d_ffn_q8_codes_, d_ffn_q8_scales_, rows,
                                           mc.dims.intermediate_size, stream);
            st != WARP_OK) {
            return st;
        }
        return kernels::w4a8_tma_gemm_bf16(d_ffn_q8_codes_, d_ffn_q8_scales_, lw.down_proj.codes,
                                           lw.down_proj.scales, d_branch_bf16_, rows,
                                           lw.down_proj.n, lw.down_proj.k, stream);
    }

    if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
            d_norm_bf16_, lw.gate_up_proj.codes, lw.gate_up_proj.scales, d_gate_up_bf16_, rows,
            lw.gate_up_proj.n, lw.gate_up_proj.k, sm_count, d_ffn_w4a16_scratch_,
            d_ffn_w4a16_scratch_bytes_, stream);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = kernels::geglu_bf16(d_gate_up_bf16_, d_geglu_bf16_, rows,
                                                     mc.dims.intermediate_size, stream);
        st != WARP_OK) {
        return st;
    }
    return kernels::w4a16_decode_gemm_bf16(d_geglu_bf16_, lw.down_proj.codes, lw.down_proj.scales,
                                           d_branch_bf16_, rows, lw.down_proj.n, lw.down_proj.k,
                                           sm_count, d_ffn_w4a16_scratch_,
                                           d_ffn_w4a16_scratch_bytes_, stream);
}

warp_status_t Gemma4_26bBackend::run_layer_moe_prefill_streaming(int layer_idx, int64_t rows,
                                                                 cudaStream_t stream) {
    const Gemma4_26bConfig& mc = weights_->config();
    const MoeArena& arena = *weights_->moe_arena();
    const auto u_layer = static_cast<uint32_t>(layer_idx);
    const int32_t num_experts = mc.dims.num_experts;
    const int64_t h = mc.dims.hidden_size;
    const kernels::MoeLayerGeometry& geom = weights_->moe_geom();
    const kernels::MoeDispatchCalibration& cal = weights_->moe_cal();

    const std::vector<MoeStreamBatch> batches = prefill_stream_coord_.plan_layer(arena, u_layer);

    // Fast path: 100% resident layer (FULL_RESIDENT or all 128 experts hot in VA_MoE).
    if (batches.empty()) {
        const kernels::MoeInt4DispatchParams dp{
            .x_bf16 = d_pre_ffw2_bf16_,
            .topk_indices = d_topk_indices_,
            .topk_weights = d_topk_weights_,
            .weights = kernels::make_moe_int4_expert_weights(
                weights_->moe_blob_layout(), weights_->va_moe_base(),
                weights_->d_expert_slot_layer(layer_idx)),
            .d_tma_table = weights_->d_tma_slots(),
            .tma_indexed_by_expert = false,
            .m = rows,
            .geom = geom,
            .cal = cal,
            .scratch = d_moe_dispatch_scratch_,
            .scratch_bytes = d_moe_dispatch_scratch_bytes_,
            .d_online_counts = weights_->is_hybrid_elastic()
                                   ? weights_->d_online_counts_layer(layer_idx)
                                   : nullptr,
            .d_pinned_cold_worklist = nullptr,
            .ev_cold_worklist_ready = nullptr,
        };
        if (weights_->is_hybrid_elastic()) {
            online_counts_dirty_ = true;
        }
        return kernels::moe_int4_dispatch_layer_bf16(dp, d_moe_out_bf16_, stream);
    }

    // Double-buffered H2D prefill streaming of cold experts (0% CPU MoE).
    const cudaStream_t copy_stream = weights_->copy_stream();
    const auto copy_vmm = reinterpret_cast<VmmStreamHandle>(copy_stream);
    struct CopyStreamErrorGuard {
        cudaStream_t stream = nullptr;
        ~CopyStreamErrorGuard() noexcept {
            if (stream != nullptr) {
                (void)cudaStreamSynchronize(stream);
            }
        }
    } copy_err_guard{copy_stream};
    const kernels::MoeDispatchMode disp_mode = kernels::select_moe_dispatch_mode(rows, geom, cal);
    const bool need_tma = (disp_mode != kernels::MoeDispatchMode::TileOnly);
    const kernels::MoeInt4ExpertWeights int4_offsets =
        kernels::make_moe_int4_expert_weights(weights_->moe_blob_layout(), nullptr);

    auto enqueue_copy_bank = [&](const MoeStreamBatch& batch) -> warp_status_t {
        if (bank_used_[batch.bank]) {
            if (const cudaError_t err =
                    cudaStreamWaitEvent(copy_stream, ev_bank_done_[batch.bank], 0U);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }
        if (const warp_status_t st =
                prefill_stream_coord_.enqueue_batch_copies(arena, batch, copy_vmm);
            st != WARP_OK) {
            return st;
        }
        if (const cudaError_t err = cudaEventRecord(ev_bank_ready_[batch.bank], copy_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        return WARP_OK;
    };

    // Order copy_stream after compute stream's Stage 2A VA_Scratch uses before overwriting banks.
    if (const cudaError_t err = cudaEventRecord(ev_stage2b_ready_, stream); err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaStreamWaitEvent(copy_stream, ev_stage2b_ready_, 0U);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }

    if (const warp_status_t st = enqueue_copy_bank(batches[0]); st != WARP_OK) {
        return st;
    }

    std::vector<VmmDevicePtr> host_ptrs_u64(static_cast<size_t>(num_experts), 0ULL);
    __nv_bfloat16* d_slot_out_bf16 = nullptr;
    for (size_t bi = 0U; bi < batches.size(); ++bi) {
        const uint32_t cur_bank = batches[bi].bank;

        if (bi + 1U < batches.size()) {
            if (const warp_status_t st = enqueue_copy_bank(batches[bi + 1U]); st != WARP_OK) {
                return st;
            }
        }

        if (const warp_status_t st =
                prefill_stream_coord_.build_expert_ptrs(arena, u_layer, batches[bi], host_ptrs_u64);
            st != WARP_OK) {
            return st;
        }
        // Batch 0 runs [VA_MoE hot + bank 0 streamed]; bi > 0 runs strictly bank streamed slots.
        if (bi > 0U) {
            for (int32_t e = 0; e < num_experts; ++e) {
                if (arena.expert_slot(u_layer, static_cast<uint32_t>(e)) >= 0) {
                    host_ptrs_u64[static_cast<size_t>(e)] = 0ULL;
                }
            }
        }

        if (bank_used_[cur_bank]) {
            if (const cudaError_t err = cudaEventSynchronize(ev_bank_done_[cur_bank]);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }

        const void** const h_ptrs = h_stream_ptrs_pinned_[cur_bank];
        for (int32_t e = 0; e < num_experts; ++e) {
            const VmmDevicePtr va = host_ptrs_u64[static_cast<size_t>(e)];
            h_ptrs[e] =
                (va != 0ULL) ? reinterpret_cast<const void*>(static_cast<uintptr_t>(va)) : nullptr;
        }
        const void** const d_ptrs = weights_->d_stream_ptrs_bank(cur_bank);
        if (const cudaError_t err = cudaMemcpyAsync(
                d_ptrs, h_ptrs, static_cast<size_t>(num_experts) * sizeof(const void*),
                cudaMemcpyHostToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }

        kernels::MoeInt4SlotTmaDescs* const d_tma =
            need_tma ? weights_->d_tma_bank(cur_bank) : nullptr;
        if (need_tma) {
            if (const warp_status_t st = kernels::moe_int4_encode_tma_table_ptrs(
                    h_ptrs, num_experts, int4_offsets, h, mc.dims.moe_intermediate_size, d_tma,
                    stream);
                st != WARP_OK) {
                return st;
            }
        }

        if (const cudaError_t err = cudaStreamWaitEvent(stream, ev_bank_ready_[cur_bank], 0U);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }

        const kernels::MoeInt4DispatchParams dp{
            .x_bf16 = d_pre_ffw2_bf16_,
            .topk_indices = d_topk_indices_,
            .topk_weights = d_topk_weights_,
            .weights = kernels::make_moe_int4_expert_weights(weights_->moe_blob_layout(), nullptr,
                                                             nullptr, d_ptrs),
            .d_tma_table = d_tma,
            .tma_indexed_by_expert = true,
            .m = rows,
            .geom = geom,
            .cal = cal,
            .scratch = d_moe_dispatch_scratch_,
            .scratch_bytes = d_moe_dispatch_scratch_bytes_,
            .d_online_counts = (bi == 0U && weights_->is_hybrid_elastic())
                                   ? weights_->d_online_counts_layer(layer_idx)
                                   : nullptr,
            .d_pinned_cold_worklist = nullptr,
            .ev_cold_worklist_ready = nullptr,
        };
        if (bi == 0U && weights_->is_hybrid_elastic()) {
            online_counts_dirty_ = true;
        }

        if (batches.size() == 1U) {
            if (const warp_status_t st =
                    kernels::moe_int4_dispatch_layer_bf16(dp, d_moe_out_bf16_, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const warp_status_t st =
                    kernels::moe_int4_dispatch_slots_bf16(dp, &d_slot_out_bf16, stream);
                st != WARP_OK) {
                return st;
            }
        }

        if (const cudaError_t err = cudaEventRecord(ev_bank_done_[cur_bank], stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        bank_used_[cur_bank] = true;
    }

    if (batches.size() > 1U) {
        if (const warp_status_t st = kernels::moe_weighted_finalize_bf16(
                d_slot_out_bf16, d_topk_indices_, d_topk_weights_, nullptr, nullptr,
                d_moe_out_bf16_, rows, h, num_experts, mc.dims.top_k_experts, stream);
            st != WARP_OK) {
            return st;
        }
    }

    copy_err_guard.stream = nullptr;
    return WARP_OK;
}

warp_status_t Gemma4_26bBackend::run_layer_moe_hybrid_ovl_e2(int layer_idx, int64_t rows,
                                                             cudaStream_t stream) {
    if (rows <= 0LL || rows > static_cast<int64_t>(kernels::kMoeMaxColdTokens)) {
        return WARP_ERR_INVALID_ARG;
    }
    const Gemma4_26bConfig& mc = weights_->config();
    const int64_t h = mc.dims.hidden_size;
    const size_t x_bytes =
        static_cast<size_t>(rows) * static_cast<size_t>(h) * sizeof(__nv_bfloat16);

    if (const cudaError_t err = cudaMemcpyAsync(h_x_moe_bf16_host_, d_pre_ffw2_bf16_, x_bytes,
                                                cudaMemcpyDeviceToHost, stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }

    const kernels::MoeInt4DispatchScratchLayout lay =
        kernels::moe_int4_dispatch_scratch_layout(rows, weights_->moe_geom(), weights_->moe_cal());
    if (lay.total_bytes == 0U || lay.mode != kernels::MoeDispatchMode::TileOnly) {
        return WARP_ERR_INVALID_ARG;
    }

    auto* const sc_base = static_cast<uint8_t*>(d_moe_dispatch_scratch_);
    kernels::MoeAlignWorkspace ws{};
    if (const warp_status_t st = kernels::moe_align_and_split(
            d_topk_indices_, d_topk_weights_, weights_->d_expert_slot_layer(layer_idx), nullptr,
            weights_->d_online_counts_layer(layer_idx), rows, mc.dims.num_experts,
            mc.dims.top_k_experts, weights_->moe_cal().m_e_switch_int4, lay.block_m,
            sc_base + lay.align_offset, lay.align.total_bytes, h_worklist_dev_, &ws, stream);
        st != WARP_OK) {
        return st;
    }
    online_counts_dirty_ = true;

    if (const cudaError_t err = cudaEventRecord(ev_cold_worklist_ready_, stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }

    // Launch GPU moe_tile concurrently while host waits on ev_cold_worklist_ready_ & runs CPU pool.
    if (const cudaError_t err =
            cudaEventRecord(ev_moe_start_[static_cast<size_t>(layer_idx)], stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    const kernels::MoeInt4ExpertWeights hot_w =
        kernels::make_moe_int4_expert_weights(weights_->moe_blob_layout(), weights_->va_moe_base(),
                                              weights_->d_expert_slot_layer(layer_idx));
    if (const warp_status_t st = kernels::moe_int4_w4a16_tile_layer_f32(
            d_pre_ffw2_bf16_, d_topk_indices_, d_topk_weights_, hot_w, ws, d_moe_accum_f32_, rows,
            h, mc.dims.moe_intermediate_size, mc.dims.num_experts, mc.dims.top_k_experts,
            MoeActivation::GeGlu, weights_->moe_cal().sm_count,
            kernels::MoeExpertFilter::AllResident, sc_base + lay.compute_offset,
            lay.tile.total_bytes, stream);
        st != WARP_OK) {
        return st;
    }
    if (const cudaError_t err =
            cudaEventRecord(ev_moe_end_[static_cast<size_t>(layer_idx)], stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    pending_moe_timing_layers_ = std::max(pending_moe_timing_layers_, layer_idx + 1);

    // Ovl_E2 host overlap: wait for worklist + x D2H, execute cold experts on ExpertPool,
    // then merge GPU FP32 partial with pinned-host UVA h_y_cpu_f32_dev_ (zero H2D copy).
    if (const cudaError_t err = cudaEventSynchronize(ev_cold_worklist_ready_); err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    moe_cold_experts_total_ += static_cast<uint64_t>(h_worklist_host_->num_cold_experts);

    const auto cpu_t0 = std::chrono::steady_clock::now();
    const warp_status_t cpu_st =
        expert_pool_->execute_layer(*h_worklist_host_, h_x_moe_bf16_host_,
                                    weights_->cpu_layer_view(layer_idx), h_y_cpu_f32_host_);
    const auto cpu_t1 = std::chrono::steady_clock::now();
    moe_cpu_time_us_ += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(cpu_t1 - cpu_t0).count());
    if (cpu_st != WARP_OK) {
        return cpu_st;
    }

    return kernels::moe_merge_gpu_cpu_f32_to_bf16(d_moe_accum_f32_, h_y_cpu_f32_dev_,
                                                  d_moe_out_bf16_, rows, h, stream);
}

warp_status_t Gemma4_26bBackend::run_layer_ffn_exit(int layer_idx, int64_t rows,
                                                    bool fuse_next_norm, cudaStream_t stream) {
    const Gemma4_26bConfig& mc = weights_->config();
    const auto& layers = weights_->layers();
    const Gemma4_26bLayerWeights& lw = layers[static_cast<size_t>(layer_idx)];
    const int h = mc.dims.hidden_size;
    const float eps = mc.norm.rms_norm_eps;

    const bool has_next_layer = (layer_idx + 1) < mc.dims.num_hidden_layers;
    const void* next_norm_w = nullptr;
    kernels::WarpElemDType next_norm_dtype = kernels::WarpElemDType::BF16;
    __nv_bfloat16* next_out = nullptr;
    if (fuse_next_norm) {
        next_norm_w = has_next_layer ? layers[static_cast<size_t>(layer_idx + 1)].input_layernorm_w
                                     : weights_->final_norm_w();
        next_norm_dtype = has_next_layer
                              ? layers[static_cast<size_t>(layer_idx + 1)].input_layernorm_dtype
                              : weights_->final_norm_dtype();
        next_out = d_norm_bf16_;
    }

    const kernels::ParallelFfnMergeParams mp{
        .x_residual_f32 = d_residual_f32_,
        .h_branch_1 = d_branch_bf16_,
        .h_branch_2 = d_moe_out_bf16_,
        .w_post_1 = lw.post_ffw_1_norm_w,
        .w_post_2 = lw.post_ffw_2_norm_w,
        .w_post_ffw = lw.post_ffw_norm_w,
        .layer_scalar = lw.layer_scalar,
        .next_input_w = next_norm_w,
        .next_out = next_out,
        .rows = rows,
        .hidden_dim = h,
        .eps = eps,
        .w_post_1_dtype = lw.post_ffw_1_norm_dtype,
        .w_post_2_dtype = lw.post_ffw_2_norm_dtype,
        .w_post_ffw_dtype = lw.post_ffw_norm_dtype,
        .layer_scalar_dtype = lw.layer_scalar_dtype,
        .next_input_w_dtype = next_norm_dtype,
    };
    return kernels::parallel_ffn_merge_residual_scale_next_norm(mp, stream);
}

warp_status_t
Gemma4_26bBackend::forward_transformer_layers_prefill(const scheduler::PrefillRunArgs& args,
                                                      bool use_w4a8, cudaStream_t stream) {
    const Gemma4_26bConfig& mc = weights_->config();
    const int64_t m = static_cast<int64_t>(args.chunk_len);
    const int sm_count = static_cast<int>(weights_->prober_result().sm_count);
    const bool use_hybrid_small_prefill =
        weights_->is_hybrid_elastic() && m <= static_cast<int64_t>(kernels::kMoeMaxColdTokens);
    const CublasLtRegime router_regime = (m <= static_cast<int64_t>(kernels::kMoeMaxColdTokens))
                                             ? CublasLtRegime::Decode
                                             : CublasLtRegime::Prefill;

    if (use_hybrid_small_prefill) {
        drain_pending_moe_gpu_timing();
    }
    ScopedExpertPoolStep pool_step(use_hybrid_small_prefill ? expert_pool_.get() : nullptr);

    const auto& layers = weights_->layers();
    const PdlScope pdl_scope;
    for (int l = 0; l < mc.dims.num_hidden_layers; ++l) {
        const Gemma4_26bLayerWeights& lw = layers[static_cast<size_t>(l)];
        const attn::AttnLayerConfig& attn_cfg =
            lw.is_global ? weights_->global_attn_cfg() : weights_->swa_attn_cfg();
        const kernels::RopeTab& rope_tab =
            lw.is_global ? weights_->global_rope_tab() : weights_->swa_rope_tab();
        const attn::AttnKvTableDeviceView kv_view =
            make_layer_kv_view(lw, *weights_, args.d_swa_block_tables, args.d_global_block_tables,
                               args.max_swa_blocks_per_seq, args.max_global_blocks_per_seq,
                               args.swa_layer_stride_entries, args.global_layer_stride_entries);

        // Stage 1: Attention.
        if (use_w4a8) {
            if (const warp_status_t st = kernels::rmsnorm_q8_g32_f32(
                    d_residual_f32_, lw.input_layernorm_w, lw.input_layernorm_dtype,
                    d_attn_q8_codes_, d_attn_q8_scales_, m, mc.dims.hidden_size,
                    mc.norm.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::w4a8_tma_gemm_bf16(
                    d_attn_q8_codes_, d_attn_q8_scales_, lw.qkv_or_qk_proj.codes,
                    lw.qkv_or_qk_proj.scales, d_qkv_bf16_, m, lw.qkv_or_qk_proj.n,
                    lw.qkv_or_qk_proj.k, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
                    d_residual_f32_, lw.input_layernorm_w, lw.input_layernorm_dtype, d_norm_bf16_,
                    m, mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                    d_norm_bf16_, lw.qkv_or_qk_proj.codes, lw.qkv_or_qk_proj.scales, d_qkv_bf16_, m,
                    lw.qkv_or_qk_proj.n, lw.qkv_or_qk_proj.k, sm_count, d_attn_w4a16_scratch_,
                    d_attn_w4a16_scratch_bytes_, stream);
                st != WARP_OK) {
                return st;
            }
        }

        const attn::AttnPrepAppendParams prep_params{
            .qkv_src = d_qkv_bf16_,
            .qkv_row_stride = 0LL,
            .q_out = d_q_rot_bf16_,
            .q_norm_w = lw.q_norm_w,
            .k_norm_w = lw.k_norm_w,
            .eps = mc.norm.rms_norm_eps,
            .rope_tab = rope_tab,
            .total_rows = args.chunk_len,
            .d_row_to_seq = args.d_row_to_seq,
            .d_positions = args.d_positions,
            .kv_table = kv_view,
            .cfg = attn_cfg,
        };
        if (const warp_status_t st = attn::attn_prep_and_kv_append_bf16(prep_params, stream);
            st != WARP_OK) {
            return st;
        }

        const attn::AttnPrefillParams prefill_params{
            .q = d_q_rot_bf16_,
            .out = d_attn_out_bf16_,
            .q_len = args.chunk_len,
            .q_offset = args.q_offset,
            .kv_len = args.kv_len_after,
            .seq_id = args.seq_id,
            .k_norm_w = lw.is_global ? lw.k_norm_w : nullptr,
            .rope_tab = rope_tab,
            .kv_table = kv_view,
            .cfg = attn_cfg,
        };
        if (const warp_status_t st = attn::attn_prefill_paged_bf16(prefill_params, stream);
            st != WARP_OK) {
            return st;
        }

        if (use_w4a8) {
            if (const warp_status_t st =
                    kernels::act_q8_g32_bf16(d_attn_out_bf16_, d_attn_q8_codes_, d_attn_q8_scales_,
                                             nullptr, m, lw.o_proj.k, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::w4a8_tma_gemm_bf16(
                    d_attn_q8_codes_, d_attn_q8_scales_, lw.o_proj.codes, lw.o_proj.scales,
                    d_branch_bf16_, m, lw.o_proj.n, lw.o_proj.k, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                    d_attn_out_bf16_, lw.o_proj.codes, lw.o_proj.scales, d_branch_bf16_, m,
                    lw.o_proj.n, lw.o_proj.k, sm_count, d_attn_w4a16_scratch_,
                    d_attn_w4a16_scratch_bytes_, stream);
                st != WARP_OK) {
                return st;
            }
        }

        if (const warp_status_t st = kernels::residual_add_rmsnorm(
                d_residual_f32_, d_branch_bf16_, lw.post_attn_norm_w, lw.post_attn_norm_dtype, m,
                mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
            st != WARP_OK) {
            return st;
        }

        // Stage 2A: Parallel FFN entry + Router + Dense MLP -> d_branch_bf16_.
        if (const warp_status_t st = run_layer_ffn_entry(l, m, use_w4a8, router_regime, stream);
            st != WARP_OK) {
            return st;
        }
        if (moe_trace_hooks_ != nullptr && moe_trace_hooks_->on_router != nullptr) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            const kernels::MoeRouterScratchLayout rlay =
                kernels::moe_router_scratch_layout(m, weights_->moe_geom(), /*fp32_logits=*/true);
            const auto* d_rlogits = reinterpret_cast<const float*>(
                static_cast<const std::byte*>(d_router_scratch_) + rlay.logits_offset);
            moe_trace_hooks_->on_router(l, d_rlogits, d_topk_indices_, d_topk_weights_, m);
        }
        if (const warp_status_t st = run_layer_dense_mlp(l, m, use_w4a8, stream); st != WARP_OK) {
            return st;
        }

        // Stage 2B: MoE -> d_moe_out_bf16_.
        const warp_status_t moe_st = use_hybrid_small_prefill
                                         ? run_layer_moe_hybrid_ovl_e2(l, m, stream)
                                         : run_layer_moe_prefill_streaming(l, m, stream);
        if (moe_st != WARP_OK) {
            return moe_st;
        }

        // Stage 2 Exit: 3 post-FFN norms + residual add + layer_scalar.
        if (const warp_status_t st = run_layer_ffn_exit(l, m, /*fuse_next_norm=*/false, stream);
            st != WARP_OK) {
            return st;
        }

        if (args.trace_hooks != nullptr && args.trace_hooks->on_layer_out != nullptr) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            args.trace_hooks->on_layer_out(l, d_residual_f32_, m);
        }
    }
    return WARP_OK;
}

warp_status_t Gemma4_26bBackend::forward_prefill_chunk(const scheduler::PrefillRunArgs& args,
                                                       uint16_t* d_final_norm_bf16_out,
                                                       bool compute_all_norm_rows,
                                                       cudaStream_t stream) {
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    if (args.chunk_len <= 0 || args.chunk_len > max_chunk_tokens_ || args.q_offset < 0 ||
        args.kv_len_after <= 0 || args.kv_len_after > max_context_tokens_ ||
        args.d_token_ids == nullptr || args.d_positions == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    const Gemma4_26bConfig& mc = weights_->config();
    const int64_t m = static_cast<int64_t>(args.chunk_len);
    const bool use_w4a8 = (kernels::select_int4_gemm_regime(
                               weights_->int4_cal(), m, mc.dims.hidden_size, mc.dims.hidden_size) ==
                           kernels::Int4GemmRegime::PrefillW4A8);

    if (const warp_status_t st = embed_gather_tokens(args.d_token_ids, m, stream); st != WARP_OK) {
        return st;
    }
    if (args.trace_hooks != nullptr && args.trace_hooks->on_embed != nullptr) {
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        args.trace_hooks->on_embed(d_residual_f32_, m);
    }

    if (const warp_status_t st = forward_transformer_layers_prefill(args, use_w4a8, stream);
        st != WARP_OK) {
        return st;
    }

    if (args.d_residual_out_optional != nullptr) {
        const size_t bytes =
            static_cast<size_t>(m) * static_cast<size_t>(mc.dims.hidden_size) * sizeof(float);
        if (const cudaError_t err = cudaMemcpyAsync(args.d_residual_out_optional, d_residual_f32_,
                                                    bytes, cudaMemcpyDeviceToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    if (d_final_norm_bf16_out != nullptr) {
        auto* norm_dst = reinterpret_cast<__nv_bfloat16*>(d_final_norm_bf16_out);
        if (compute_all_norm_rows) {
            if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
                    d_residual_f32_, weights_->final_norm_w(), weights_->final_norm_dtype(),
                    norm_dst, m, mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            const float* last_row = d_residual_f32_ + (static_cast<size_t>(m - 1LL) *
                                                       static_cast<size_t>(mc.dims.hidden_size));
            if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
                    last_row, weights_->final_norm_w(), weights_->final_norm_dtype(), norm_dst, 1LL,
                    mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }
        }
        if (moe_trace_hooks_ != nullptr && moe_trace_hooks_->on_final_norm != nullptr) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            moe_trace_hooks_->on_final_norm(d_final_norm_bf16_out, compute_all_norm_rows ? m : 1LL);
        }
    }

    return WARP_OK;
}

warp_status_t
Gemma4_26bBackend::forward_transformer_layers_decode_eager(const scheduler::DecodeRunArgs& args,
                                                           cudaStream_t stream) {
    const Gemma4_26bConfig& mc = weights_->config();
    const auto& layers = weights_->layers();
    const int64_t m = static_cast<int64_t>(args.total_rows);
    const int sm_count = static_cast<int>(weights_->prober_result().sm_count);
    const bool hybrid = weights_->is_hybrid_elastic();
    const bool capturing = is_stream_capturing(stream);
    if (hybrid && capturing) {
        return WARP_ERR_UNSUPPORTED;
    }

    const PdlScope pdl_scope;
    if (const warp_status_t st = embed_gather_tokens(args.d_token_ids, m, stream); st != WARP_OK) {
        return st;
    }
    if (args.trace_hooks != nullptr && args.trace_hooks->on_embed != nullptr) {
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        args.trace_hooks->on_embed(d_residual_f32_, m);
    }
    if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
            d_residual_f32_, layers[0].input_layernorm_w, layers[0].input_layernorm_dtype,
            d_norm_bf16_, m, mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
        st != WARP_OK) {
        return st;
    }

    for (int l = 0; l < mc.dims.num_hidden_layers; ++l) {
        const Gemma4_26bLayerWeights& lw = layers[static_cast<size_t>(l)];
        const attn::AttnLayerConfig& attn_cfg =
            lw.is_global ? weights_->global_attn_cfg() : weights_->swa_attn_cfg();
        const kernels::RopeTab& rope_tab =
            lw.is_global ? weights_->global_rope_tab() : weights_->swa_rope_tab();
        const attn::AttnKvTableDeviceView kv_view =
            make_layer_kv_view(lw, *weights_, args.d_swa_block_tables, args.d_global_block_tables,
                               args.max_swa_blocks_per_seq, args.max_global_blocks_per_seq,
                               args.swa_layer_stride_entries, args.global_layer_stride_entries);

        // Stage 1: Attention (W4A16 decode GEMMs + libwarp_attn.a).
        if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                d_norm_bf16_, lw.qkv_or_qk_proj.codes, lw.qkv_or_qk_proj.scales, d_qkv_bf16_, m,
                lw.qkv_or_qk_proj.n, lw.qkv_or_qk_proj.k, sm_count, d_attn_w4a16_scratch_,
                d_attn_w4a16_scratch_bytes_, stream);
            st != WARP_OK) {
            return st;
        }

        const attn::AttnPrepAppendParams prep_params{
            .qkv_src = d_qkv_bf16_,
            .qkv_row_stride = 0LL,
            .q_out = d_q_rot_bf16_,
            .q_norm_w = lw.q_norm_w,
            .k_norm_w = lw.k_norm_w,
            .eps = mc.norm.rms_norm_eps,
            .rope_tab = rope_tab,
            .total_rows = args.total_rows,
            .d_row_to_seq = args.d_row_to_seq,
            .d_positions = args.d_positions,
            .kv_table = kv_view,
            .cfg = attn_cfg,
        };
        if (const warp_status_t st = attn::attn_prep_and_kv_append_bf16(prep_params, stream);
            st != WARP_OK) {
            return st;
        }

        const attn::AttnDecodeParams decode_params{
            .q = d_q_rot_bf16_,
            .out = d_attn_out_bf16_,
            .total_rows = args.total_rows,
            .d_row_to_seq = args.d_row_to_seq,
            .d_positions = args.d_positions,
            .d_kv_lens = args.d_kv_lens,
            .max_kv_len = args.max_kv_len,
            .k_norm_w = lw.is_global ? lw.k_norm_w : nullptr,
            .rope_tab = rope_tab,
            .kv_table = kv_view,
            .cfg = attn_cfg,
            .sm_count = sm_count,
            .min_kv_per_split = attn::kAttnMinKvPerSplit,
            .scratch = d_attn_split_scratch_,
            .scratch_bytes = d_attn_split_scratch_bytes_,
        };
        if (const warp_status_t st = attn::attn_decode_paged_bf16(decode_params, stream);
            st != WARP_OK) {
            return st;
        }

        if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                d_attn_out_bf16_, lw.o_proj.codes, lw.o_proj.scales, d_branch_bf16_, m, lw.o_proj.n,
                lw.o_proj.k, sm_count, d_attn_w4a16_scratch_, d_attn_w4a16_scratch_bytes_, stream);
            st != WARP_OK) {
            return st;
        }

        if (const warp_status_t st = kernels::residual_add_rmsnorm(
                d_residual_f32_, d_branch_bf16_, lw.post_attn_norm_w, lw.post_attn_norm_dtype, m,
                mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
            st != WARP_OK) {
            return st;
        }

        // Stage 2A: Parallel FFN entry + Router + Dense MLP -> d_branch_bf16_.
        if (const warp_status_t st =
                run_layer_ffn_entry(l, m, /*use_w4a8=*/false, CublasLtRegime::Decode, stream);
            st != WARP_OK) {
            return st;
        }
        if (moe_trace_hooks_ != nullptr && moe_trace_hooks_->on_router != nullptr) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            const kernels::MoeRouterScratchLayout rlay =
                kernels::moe_router_scratch_layout(m, weights_->moe_geom(), /*fp32_logits=*/true);
            const auto* d_rlogits = reinterpret_cast<const float*>(
                static_cast<const std::byte*>(d_router_scratch_) + rlay.logits_offset);
            moe_trace_hooks_->on_router(l, d_rlogits, d_topk_indices_, d_topk_weights_, m);
        }
        if (const warp_status_t st = run_layer_dense_mlp(l, m, /*use_w4a8=*/false, stream);
            st != WARP_OK) {
            return st;
        }

        // Stage 2B: MoE -> d_moe_out_bf16_.
        if (hybrid) {
            const warp_status_t st = (m <= static_cast<int64_t>(kernels::kMoeMaxColdTokens))
                                         ? run_layer_moe_hybrid_ovl_e2(l, m, stream)
                                         : run_layer_moe_prefill_streaming(l, m, stream);
            if (st != WARP_OK) {
                return st;
            }
        } else {
            // FULL_RESIDENT: 100% GPU W4A16 moe_tile (zero CPU MoE, zero events; Graph-safe).
            const kernels::MoeInt4DispatchParams dp{
                .x_bf16 = d_pre_ffw2_bf16_,
                .topk_indices = d_topk_indices_,
                .topk_weights = d_topk_weights_,
                .weights = kernels::make_moe_int4_expert_weights(weights_->moe_blob_layout(),
                                                                 weights_->va_moe_base(),
                                                                 weights_->d_expert_slot_layer(l)),
                .d_tma_table = weights_->d_tma_slots(),
                .tma_indexed_by_expert = false,
                .m = m,
                .geom = weights_->moe_geom(),
                .cal = weights_->moe_cal(),
                .scratch = d_moe_dispatch_scratch_,
                .scratch_bytes = d_moe_dispatch_scratch_bytes_,
                .d_online_counts = nullptr,
                .d_pinned_cold_worklist = nullptr,
                .ev_cold_worklist_ready = nullptr,
            };
            if (const warp_status_t st =
                    kernels::moe_int4_dispatch_layer_bf16(dp, d_moe_out_bf16_, stream);
                st != WARP_OK) {
                return st;
            }
        }

        if (const warp_status_t st = run_layer_ffn_exit(l, m, /*fuse_next_norm=*/true, stream);
            st != WARP_OK) {
            return st;
        }

        if (args.trace_hooks != nullptr && args.trace_hooks->on_layer_out != nullptr) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            args.trace_hooks->on_layer_out(l, d_residual_f32_, m);
        }
    }
    return WARP_OK;
}

warp_status_t Gemma4_26bBackend::forward_decode_batch(const scheduler::DecodeRunArgs& args,
                                                      float* d_logits_out, cudaStream_t stream) {
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    if (args.total_rows <= 0 || args.total_rows > max_decode_rows_ || args.max_kv_len <= 0 ||
        args.max_kv_len > max_context_tokens_ || args.d_token_ids == nullptr ||
        args.d_positions == nullptr || d_logits_out == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    const Gemma4_26bConfig& mc = weights_->config();
    const int64_t m = static_cast<int64_t>(args.total_rows);
    const bool hybrid = weights_->is_hybrid_elastic();
    const bool capturing = is_stream_capturing(stream);
    if (hybrid && capturing) {
        return WARP_ERR_UNSUPPORTED;
    }

    const bool use_hybrid_cpu_moe = hybrid && m <= static_cast<int64_t>(kernels::kMoeMaxColdTokens);
    if (use_hybrid_cpu_moe) {
        drain_pending_moe_gpu_timing();
    }

    {
        ScopedExpertPoolStep pool_step(use_hybrid_cpu_moe ? expert_pool_.get() : nullptr);
        if (const warp_status_t layers_st = forward_transformer_layers_decode_eager(args, stream);
            layers_st != WARP_OK) {
            return layers_st;
        }
    }

    if (args.d_final_norm_out_optional != nullptr &&
        args.d_final_norm_out_optional != reinterpret_cast<uint16_t*>(d_norm_bf16_)) {
        const size_t norm_bytes = static_cast<size_t>(m) *
                                  static_cast<size_t>(mc.dims.hidden_size) * sizeof(__nv_bfloat16);
        if (const cudaError_t err = cudaMemcpyAsync(args.d_final_norm_out_optional, d_norm_bf16_,
                                                    norm_bytes, cudaMemcpyDeviceToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    if (!capturing && moe_trace_hooks_ != nullptr && moe_trace_hooks_->on_final_norm != nullptr) {
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        moe_trace_hooks_->on_final_norm(reinterpret_cast<const uint16_t*>(d_norm_bf16_), m);
    }

    return forward_lm_head_rows(reinterpret_cast<const uint16_t*>(d_norm_bf16_), m, d_logits_out,
                                stream);
}

warp_status_t Gemma4_26bBackend::forward_lm_head_rows(const uint16_t* d_norm_bf16, int64_t rows,
                                                      float* d_logits_f32_out,
                                                      cudaStream_t stream) {
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    if (d_norm_bf16 == nullptr || d_logits_f32_out == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(max_logits_rows_)) {
        return WARP_ERR_INVALID_ARG;
    }

    const Gemma4_26bConfig& mc = weights_->config();
    if (weights_->uses_mxfp8_lm_head()) {
        if (const warp_status_t st = kernels::act_mxfp8_g32_bf16(
                reinterpret_cast<const __nv_bfloat16*>(d_norm_bf16), d_lm_mxfp8_codes_,
                d_lm_mxfp8_scales_, rows, mc.dims.hidden_size, stream);
            st != WARP_OK) {
            return st;
        }
        const Mxfp8WeightView& w = weights_->lm_head_mxfp8();
        const CublasLtOperands ops{
            .m = static_cast<uint64_t>(rows),
            .weight = w.codes,
            .activation = reinterpret_cast<const std::byte*>(d_lm_mxfp8_codes_),
            .output = reinterpret_cast<std::byte*>(d_logits_f32_out),
            .residual = nullptr,
            .weight_scales = w.scales,
            .activation_scales = reinterpret_cast<const std::byte*>(d_lm_mxfp8_scales_),
            .alpha = 1.0F,
            .beta = 0.0F,
        };
        return weights_->cublaslt_executor().execute(weights_->cublaslt_pipeline(),
                                                     weights_->lm_head_key(), ops, stream);
    }

    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(rows),
        .weight = weights_->lm_head_bf16(),
        .activation = reinterpret_cast<const std::byte*>(d_norm_bf16),
        .output = reinterpret_cast<std::byte*>(d_logits_f32_out),
        .residual = nullptr,
        .weight_scales = nullptr,
        .activation_scales = nullptr,
        .alpha = 1.0F,
        .beta = 0.0F,
    };
    return weights_->cublaslt_executor().execute(weights_->cublaslt_pipeline(),
                                                 weights_->lm_head_key(), ops, stream);
}

warp_status_t Gemma4_26bBackend::reconfigure(const scheduler::SchedulerConfig& new_cfg,
                                             size_t new_swa_max_pages,
                                             size_t new_global_max_pages) {
    if (new_cfg.max_batch <= 0 || new_cfg.max_context_tokens <= 0 ||
        new_cfg.max_chunk_tokens <= 0 || new_cfg.eval_lm_head_micro_batch <= 0) {
        return WARP_ERR_INVALID_ARG;
    }
    if (new_cfg.speculative == WARP_SPECULATIVE_ENABLED && drafter_ == nullptr) {
        return WARP_ERR_UNSUPPORTED;
    }

    invalidate_graphs();
    if (weights_->copy_stream() != nullptr) {
        if (const cudaError_t err = cudaStreamSynchronize(weights_->copy_stream());
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }
    bank_used_ = {false, false};

    const scheduler::SchedulerConfig old_cfg = current_cfg_;
    const size_t old_swa_max = weights_->swa_kv_arena().max_pages();
    const size_t old_global_max = weights_->global_kv_arena().max_pages();
    const size_t old_moe_cap =
        (weights_->moe_arena() != nullptr) ? weights_->moe_arena()->stats().max_pages : 0U;
    const bool moe_budget_requested =
        (new_cfg.moe_max_pages > 0U || new_cfg.moe_vram_budget_bytes > 0ULL);
    const int prev_max_context = max_context_tokens_;
    const bool prev_drafter_before_park = drafter_was_enabled_before_park_;

    const bool want_drafter =
        (drafter_ != nullptr) && (new_cfg.speculative == WARP_SPECULATIVE_AUTO ||
                                  new_cfg.speculative == WARP_SPECULATIVE_ENABLED);
    const bool had_drafter = (drafter_ != nullptr) && drafter_->is_ready();

    // Disable-first: release drafter VRAM before growing KV/MoE/scratch.
    if (!weights_parked_ && had_drafter && !want_drafter) {
        if (const warp_status_t dr_st = drafter_->set_enabled(false); dr_st != WARP_OK) {
            return dr_st;
        }
    }

    if (const warp_status_t st = weights_->reconfigure(
            new_cfg.max_context_tokens, new_swa_max_pages, new_global_max_pages,
            new_cfg.max_chunk_tokens, new_cfg.moe_max_pages, new_cfg.moe_vram_budget_bytes);
        st != WARP_OK) {
        if (!weights_parked_ && had_drafter && !want_drafter) {
            (void)drafter_->set_enabled(true);
        }
        return st;
    }

    auto rollback_reconfigure = [&]() noexcept {
        max_context_tokens_ = prev_max_context;
        const size_t rb_moe_pages = moe_budget_requested ? old_moe_cap : 0U;
        (void)weights_->reconfigure(old_cfg.max_context_tokens, old_swa_max, old_global_max,
                                    old_cfg.max_chunk_tokens, rb_moe_pages, 0ULL);
        if (drafter_ != nullptr) {
            (void)drafter_->update_target_context(target_frozen_kv_views(),
                                                  weights_->swa_attn_cfg(),
                                                  weights_->global_attn_cfg(), prev_max_context);
            if (!weights_parked_ && had_drafter && !want_drafter) {
                (void)drafter_->set_enabled(true);
            }
        }
        drafter_was_enabled_before_park_ = prev_drafter_before_park;
        (void)alloc_scratch_buffers(old_cfg);
    };

    if (drafter_ != nullptr) {
        if (const warp_status_t st = drafter_->update_target_context(
                target_frozen_kv_views(), weights_->swa_attn_cfg(), weights_->global_attn_cfg(),
                new_cfg.max_context_tokens);
            st != WARP_OK) {
            rollback_reconfigure();
            return st;
        }
    }

    const bool scratch_changed =
        (new_cfg.max_batch != old_cfg.max_batch ||
         new_cfg.max_context_tokens != old_cfg.max_context_tokens ||
         new_cfg.max_chunk_tokens != old_cfg.max_chunk_tokens ||
         new_cfg.eval_lm_head_micro_batch != old_cfg.eval_lm_head_micro_batch);

    if (scratch_changed) {
        if (const warp_status_t sc_st = alloc_scratch_buffers(new_cfg); sc_st != WARP_OK) {
            rollback_reconfigure();
            return sc_st;
        }
        if (new_cfg.max_chunk_tokens != old_cfg.max_chunk_tokens) {
            attn_prepared_ = false;
        }
        if (max_w4a16_m_ > prepared_w4a16_m_) {
            prepared_w4a16_m_ = 0;
        }
        max_context_tokens_ = new_cfg.max_context_tokens;
        if (const warp_status_t prep_st = prepare_for_capture(static_cast<int>(max_w4a16_m_),
                                                              new_cfg.max_context_tokens, nullptr);
            prep_st != WARP_OK) {
            rollback_reconfigure();
            return prep_st;
        }
    }

    // Enable-last: never map drafter VRAM while parked.
    if (weights_parked_) {
        drafter_was_enabled_before_park_ = want_drafter;
    } else if (want_drafter && !drafter_->is_ready()) {
        if (const warp_status_t dr_st = drafter_->set_enabled(true); dr_st != WARP_OK) {
            rollback_reconfigure();
            return dr_st;
        }
    }

    current_cfg_ = new_cfg;
    max_context_tokens_ = new_cfg.max_context_tokens;
    return WARP_OK;
}

std::vector<VirtualArena*> Gemma4_26bBackend::weight_arenas() {
    return weights_->weight_arenas();
}

void Gemma4_26bBackend::invalidate_graphs() noexcept {
    if (drafter_ != nullptr) {
        drafter_->invalidate_graphs();
    }
}

void Gemma4_26bBackend::on_weights_parked() noexcept {
    invalidate_graphs();
    if (expert_pool_ != nullptr) {
        expert_pool_->quiesce();
    }
    if (drafter_ != nullptr && drafter_->is_ready()) {
        drafter_was_enabled_before_park_ = true;
        (void)drafter_->set_enabled(false);
    }
    weights_->on_weights_parked();
    weights_parked_ = true;
}

warp_status_t Gemma4_26bBackend::on_weights_reactivated() noexcept {
    if (const warp_status_t st = weights_->on_weights_reactivated(); st != WARP_OK) {
        return st;
    }
    if (drafter_was_enabled_before_park_ && drafter_ != nullptr) {
        if (const warp_status_t dr_st = drafter_->set_enabled(true); dr_st != WARP_OK) {
            weights_->on_weights_parked();
            return dr_st;
        }
    }
    drafter_was_enabled_before_park_ = false;
    weights_parked_ = false;
    return WARP_OK;
}

scheduler::TargetFrozenKvViews Gemma4_26bBackend::target_frozen_kv_views() const noexcept {
    const Gemma4_26bConfig& mc = weights_->config();
    const Gemma4_26bLayerWeights& last_global =
        weights_->layers()[static_cast<size_t>(mc.last_global_layer_idx)];
    return scheduler::TargetFrozenKvViews{
        .d_embed_table = reinterpret_cast<const uint16_t*>(weights_->embed_table()),
        .embed_scale = mc.norm.embed_scale,
        .vocab_size = mc.dims.vocab_size,
        .hidden_size = mc.dims.hidden_size,
        .last_swa_group_idx = mc.num_swa_layers - 1,
        .last_global_group_idx = mc.num_global_layers - 1,
        .d_last_global_k_norm_w = reinterpret_cast<const uint16_t*>(last_global.k_norm_w),
        .swa_rope_tab = weights_->swa_rope_tab(),
        .global_rope_tab = weights_->global_rope_tab(),
    };
}

speculative::NeuralDrafter* Gemma4_26bBackend::neural_drafter() noexcept {
    return drafter_.get();
}

warp_status_t Gemma4_26bBackend::on_slots_committed(int /*committed_tokens_total*/,
                                                    cudaStream_t stream) noexcept {
    if (expert_pool_ != nullptr) {
        expert_pool_->quiesce();
    }
    drain_pending_moe_gpu_timing();

    if (!weights_->is_hybrid_elastic() || !online_counts_dirty_ ||
        weights_->moe_arena() == nullptr) {
        return WARP_OK;
    }

    const Gemma4_26bConfig& mc = weights_->config();
    const size_t total_experts =
        static_cast<size_t>(mc.dims.num_hidden_layers) * static_cast<size_t>(mc.dims.num_experts);
    const size_t counts_bytes = total_experts * sizeof(uint32_t);
    const cudaStream_t sync_stream =
        (stream != nullptr) ? stream : weights_->runtime().compute_stream();

    if (const cudaError_t err =
            cudaMemcpyAsync(h_online_counts_pinned_, weights_->d_online_counts_all(), counts_bytes,
                            cudaMemcpyDeviceToHost, sync_stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err =
            cudaMemsetAsync(weights_->d_online_counts_all(), 0, counts_bytes, sync_stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaStreamSynchronize(sync_stream); err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    online_counts_dirty_ = false;

    MoeArena& arena = *weights_->moe_arena();
    const std::span<const uint32_t> counts_span(h_online_counts_pinned_, total_experts);
    if (const warp_status_t st = arena.record_activations(counts_span); st != WARP_OK) {
        return st;
    }

    const auto compute_vmm = reinterpret_cast<VmmStreamHandle>(sync_stream);
    const auto copy_vmm = reinterpret_cast<VmmStreamHandle>(weights_->copy_stream());
    if (auto commit_out = arena.poll_and_commit_promotions(compute_vmm); !commit_out.ok()) {
        return commit_out.status;
    }
    if (auto sub_out = arena.submit_pending_promotions(copy_vmm, compute_vmm); !sub_out.ok()) {
        return sub_out.status;
    }
    return WARP_OK;
}

uint64_t Gemma4_26bBackend::vram_moe_bytes() const noexcept {
    if (const MoeArena* arena = weights_->moe_arena(); arena != nullptr) {
        return static_cast<uint64_t>(arena->stats().mapped_pages) * kVmmPageBytes;
    }
    return 0ULL;
}

uint32_t Gemma4_26bBackend::moe_hot_experts() const noexcept {
    if (const MoeArena* arena = weights_->moe_arena(); arena != nullptr) {
        return static_cast<uint32_t>(arena->stats().hot_expert_count);
    }
    return 0U;
}

uint32_t Gemma4_26bBackend::moe_total_experts() const noexcept {
    const Gemma4_26bConfig& mc = weights_->config();
    return static_cast<uint32_t>(mc.dims.num_hidden_layers) *
           static_cast<uint32_t>(mc.dims.num_experts);
}

uint64_t Gemma4_26bBackend::vram_drafter_bytes() const noexcept {
    return (drafter_ != nullptr) ? drafter_->vram_bytes() : 0ULL;
}

void Gemma4_26bBackend::drain_pending_moe_gpu_timing() const noexcept {
    if (pending_moe_timing_layers_ <= 0) {
        return;
    }
    const int last_idx = pending_moe_timing_layers_ - 1;
    if (cudaEventQuery(ev_moe_end_[static_cast<size_t>(last_idx)]) != cudaSuccess) {
        return;
    }
    double total_ms = 0.0;
    for (int l = 0; l < pending_moe_timing_layers_; ++l) {
        float ms = 0.0F;
        if (cudaEventElapsedTime(&ms, ev_moe_start_[static_cast<size_t>(l)],
                                 ev_moe_end_[static_cast<size_t>(l)]) == cudaSuccess &&
            ms > 0.0F) {
            total_ms += static_cast<double>(ms);
        }
    }
    moe_gpu_time_us_ += static_cast<uint64_t>(total_ms * 1000.0);
    pending_moe_timing_layers_ = 0;
}

void Gemma4_26bBackend::fill_moe_metrics(scheduler::EngineMetrics& out) const noexcept {
    drain_pending_moe_gpu_timing();
    out.moe_gpu_time_us = moe_gpu_time_us_;
    out.moe_cpu_time_us = moe_cpu_time_us_;
    out.moe_cold_experts_total = moe_cold_experts_total_;
}

Result<std::unique_ptr<scheduler::PipeAEngineFacade>>
create_gemma4_26b_engine(const Gemma4_26bOptions& options,
                         const scheduler::RunnerTraceHooks* trace_hooks) {
    auto backend_res = Gemma4_26bBackend::create(options);
    if (!backend_res.ok()) {
        return Result<std::unique_ptr<scheduler::PipeAEngineFacade>>::failure(
            std::move(backend_res.error));
    }
    return scheduler::SchedulerPipeA::create(std::move(*backend_res.value), options.scheduler,
                                             trace_hooks);
}

} // namespace warp::models::gemma4_26b
