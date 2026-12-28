#include "gemma4_26b_runner.hpp"

#include "gemma4_mtp_drafter.hpp"
#include "warp/attn/attn.hpp"
#include "warp/checked_math.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/moe_dispatch.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_int4_gemm.hpp"
#include "warp/kernels/pdl.cuh"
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

[[nodiscard]] const int32_t* d_expert_slot_layer(const Gemma4_26bWeights& w, int layer) noexcept {
    return w.moe().d_expert_slot +
           (static_cast<size_t>(layer) * static_cast<size_t>(w.meta().config.dims.num_experts));
}

[[nodiscard]] uint32_t* d_online_counts_layer(const Gemma4_26bWeights& w, int layer) noexcept {
    return w.moe().d_online_counts +
           (static_cast<size_t>(layer) * static_cast<size_t>(w.meta().config.dims.num_experts));
}

[[nodiscard]] const void** d_stream_ptrs_bank(const Gemma4_26bWeights& w, uint32_t bank) noexcept {
    return w.moe().d_stream_ptrs +
           (static_cast<size_t>(bank) * static_cast<size_t>(w.meta().config.dims.num_experts));
}

[[nodiscard]] kernels::MoeInt4SlotTmaDescs* d_tma_bank(const Gemma4_26bWeights& w,
                                                       uint32_t bank) noexcept {
    return w.moe().d_tma_bank +
           (static_cast<size_t>(bank) * static_cast<size_t>(w.meta().config.dims.num_experts));
}

[[nodiscard]] kernels::CpuMoeLayerView cpu_layer_view(const Gemma4_26bWeights& w,
                                                      int layer) noexcept {
    return kernels::CpuMoeLayerView{
        .layout = w.meta().moe_blob_layout,
        .host_experts_base =
            w.moe().moe_arena ? w.moe().moe_arena->host_expert_ptr(static_cast<uint32_t>(layer), 0U)
                              : nullptr,
        .host_experts_scales = nullptr,
    };
}

// Overwrites [residual_row_start, residual_row_start + num_rows) in d_residual_f32 with
// unscaled BF16->FP32 visual embeddings (never multiplying by text embed_scale = 53.0f).
__global__ void scatter_visual_embeds_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ d_visual_embeds, float* __restrict__ d_residual_f32,
    int32_t embed_row_start, int32_t residual_row_start, int32_t num_rows, int32_t hidden_size) {
    warp::kernels::pdl_wait();
    const int64_t total = static_cast<int64_t>(num_rows) * static_cast<int64_t>(hidden_size);
    const int64_t idx =
        (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x)) + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    const __nv_bfloat16* src = d_visual_embeds + (static_cast<int64_t>(embed_row_start) *
                                                  static_cast<int64_t>(hidden_size));
    float* dst = d_residual_f32 +
                 (static_cast<int64_t>(residual_row_start) * static_cast<int64_t>(hidden_size));
    for (int64_t i = idx; i < total; i += stride) {
        dst[i] = __bfloat162float(src[i]);
    }
    warp::kernels::pdl_launch_dependents();
}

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
    bool quiesce_on_success = true;
    bool completed = false;

    explicit ScopedExpertPoolStep(kernels::ExpertPool* p, bool start_step = true,
                                  bool end_step = true) noexcept
        : pool(p), quiesce_on_success(end_step) {
        if (pool != nullptr && start_step) {
            pool->begin_step();
        }
    }
    ~ScopedExpertPoolStep() noexcept {
        if (pool != nullptr && (!completed || quiesce_on_success)) {
            pool->quiesce();
        }
    }

    void mark_completed() noexcept { completed = true; }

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
        const KvArena& global_kv = weights.arenas().global_kv_arena;
        return attn::AttnKvTableDeviceView{
            .kv_base_va = reinterpret_cast<void*>(global_kv.base_va()),
            .d_block_tables = d_global_tables + offset,
            .max_logical_blocks_per_seq = max_global_blocks_per_seq,
            .guard_block_id = global_kv.guard_block_id(),
        };
    }
    const size_t offset =
        static_cast<size_t>(layer.group_idx) * static_cast<size_t>(swa_layer_stride_entries);
    const KvArena& swa_kv = weights.arenas().swa_kv_arena;
    return attn::AttnKvTableDeviceView{
        .kv_base_va = reinterpret_cast<void*>(swa_kv.base_va()),
        .d_block_tables = d_swa_tables + offset,
        .max_logical_blocks_per_seq = max_swa_blocks_per_seq,
        .guard_block_id = swa_kv.guard_block_id(),
    };
}

} // namespace

struct Gemma4_26bBackendOps {
    static void drain_pending_moe_gpu_timing(const Gemma4_26bBackend& self) noexcept {
        if (self.pending_moe_timing_layers_ <= 0) {
            return;
        }
        const int last_idx = self.pending_moe_timing_layers_ - 1;
        if (cudaEventQuery(self.events_.ev_moe_end[static_cast<size_t>(last_idx)]) != cudaSuccess) {
            return;
        }
        double total_ms = 0.0;
        for (int l = 0; l < self.pending_moe_timing_layers_; ++l) {
            float ms = 0.0F;
            if (cudaEventElapsedTime(&ms, self.events_.ev_moe_start[static_cast<size_t>(l)],
                                     self.events_.ev_moe_end[static_cast<size_t>(l)]) ==
                    cudaSuccess &&
                ms > 0.0F) {
                total_ms += static_cast<double>(ms);
            }
        }
        self.moe_gpu_time_us_ += static_cast<uint64_t>(total_ms * 1000.0);
        self.pending_moe_timing_layers_ = 0;
    }

    [[nodiscard]] static warp_status_t init_runtime_resources(Gemma4_26bBackend& self) {
        const Gemma4_26bConfig& mc = self.weights_->meta().config;
        const size_t h = static_cast<size_t>(mc.dims.hidden_size);
        const size_t num_experts = static_cast<size_t>(mc.dims.num_experts);
        const size_t num_layers = static_cast<size_t>(mc.dims.num_hidden_layers);
        const size_t cold_elems = static_cast<size_t>(kernels::kMoeMaxColdTokens) * h;

        // Single PortableMapped PinnedWarpArena backing all host<->GPU IPC structs (0 B in
        // VA_Scratch).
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
        size_t bidir_off = 0U;
        push_slice(cold_elems * sizeof(uint16_t), x_off);
        push_slice(cold_elems * sizeof(float), y_off);
        push_slice(sizeof(kernels::CpuColdWorklist), wl_off);
        push_slice(num_experts * sizeof(const void*), ptr0_off);
        push_slice(num_experts * sizeof(const void*), ptr1_off);
        push_slice(num_layers * num_experts * sizeof(uint32_t), cnt_off);
        push_slice(kMaxChunkBidirSpans * sizeof(attn::AttnBidirSpan), bidir_off);
        const size_t total_ipc_bytes = static_cast<size_t>(round_up_u64(cursor, kScratchAlign));

        auto ipc_res = PinnedWarpArena::allocate_unregistered(total_ipc_bytes);
        if (!ipc_res.ok()) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        self.host_ipc_pinned_ = std::move(*ipc_res.value);
        if (auto reg = self.host_ipc_pinned_.register_with_cuda(HostRegisterMode::PortableMapped);
            !reg.ok()) {
            return WARP_ERR_CUDA;
        }
        std::memset(self.host_ipc_pinned_.data(), 0, self.host_ipc_pinned_.size());

        std::byte* const h_base = self.host_ipc_pinned_.data();
        auto* const d_base = static_cast<std::byte*>(self.host_ipc_pinned_.device_ptr());
        self.host_ipc_.h_x_moe_bf16_host = reinterpret_cast<uint16_t*>(h_base + x_off);
        self.host_ipc_.h_y_cpu_f32_host = reinterpret_cast<float*>(h_base + y_off);
        self.host_ipc_.h_y_cpu_f32_dev = reinterpret_cast<float*>(d_base + y_off);
        self.host_ipc_.h_worklist_host =
            reinterpret_cast<kernels::CpuColdWorklist*>(h_base + wl_off);
        self.host_ipc_.h_worklist_dev =
            reinterpret_cast<kernels::CpuColdWorklist*>(d_base + wl_off);
        self.host_ipc_.h_stream_ptrs_pinned[0] = reinterpret_cast<const void**>(h_base + ptr0_off);
        self.host_ipc_.h_stream_ptrs_pinned[1] = reinterpret_cast<const void**>(h_base + ptr1_off);
        self.host_ipc_.h_online_counts_pinned = reinterpret_cast<uint32_t*>(h_base + cnt_off);
        self.host_ipc_.h_bidir_spans_pinned =
            reinterpret_cast<attn::AttnBidirSpan*>(h_base + bidir_off);

        if (cudaEventCreateWithFlags(&self.events_.ev_cold_worklist_ready,
                                     cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&self.events_.ev_stage2b_ready, cudaEventDisableTiming) !=
                cudaSuccess ||
            cudaEventCreateWithFlags(&self.events_.ev_rgb8_dma_done, cudaEventDisableTiming) !=
                cudaSuccess) {
            return WARP_ERR_CUDA;
        }
        for (size_t b = 0U; b < 2U; ++b) {
            if (cudaEventCreateWithFlags(&self.events_.ev_bank_ready[b], cudaEventDisableTiming) !=
                    cudaSuccess ||
                cudaEventCreateWithFlags(&self.events_.ev_bank_done[b], cudaEventDisableTiming) !=
                    cudaSuccess) {
                return WARP_ERR_CUDA;
            }
        }
        self.events_.ev_moe_start.resize(num_layers, nullptr);
        self.events_.ev_moe_end.resize(num_layers, nullptr);
        for (size_t l = 0U; l < num_layers; ++l) {
            if (cudaEventCreateWithFlags(&self.events_.ev_moe_start[l], cudaEventDefault) !=
                    cudaSuccess ||
                cudaEventCreateWithFlags(&self.events_.ev_moe_end[l], cudaEventDefault) !=
                    cudaSuccess) {
                return WARP_ERR_CUDA;
            }
        }

        // Spawn ExpertPool ONLY in HYBRID_ELASTIC (0 threads in FULL_RESIDENT).
        if (self.weights_->moe().is_hybrid_elastic) {
            const warp_prober_result_t& prober = self.weights_->runtime().prober_result();
            const size_t n_workers = std::min<size_t>(prober.cpu_worker_count,
                                                      static_cast<size_t>(WARP_PROBER_MAX_WORKERS));
            std::vector<uint32_t> cpu_ids(prober.worker_cpu_ids, prober.worker_cpu_ids + n_workers);
            self.expert_pool_ = std::make_unique<kernels::ExpertPool>(kernels::CpuMoeConfig{
                .worker_cpu_ids = std::move(cpu_ids),
                .isa_override = std::nullopt,
                .lazy_start = true,
                .spin_us = kExpertPoolSpinUs,
            });
        }

        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t
    alloc_scratch_buffers(Gemma4_26bBackend& self, const scheduler::SchedulerConfig& cfg) {
        const Gemma4_26bWeights::ModelMeta& meta = self.weights_->meta();
        const Gemma4_26bConfig& mc = meta.config;
        const int max_bucket = std::max(
            std::max(cfg.max_batch, scheduler::select_decode_bucket(cfg.max_batch, cfg.max_batch)),
            scheduler::kMaxFfDecodeRows);

        self.limits_.max_chunk_tokens = cfg.max_chunk_tokens;
        self.limits_.max_decode_rows = max_bucket;
        self.limits_.max_logits_rows = std::max(max_bucket, cfg.eval_lm_head_micro_batch);
        self.limits_.max_w4a16_m =
            std::max<int64_t>(std::max<int64_t>(1LL, meta.int4_cal.m_switch - 1LL), max_bucket);
        self.limits_.max_context_tokens = cfg.max_context_tokens;

        const int64_t max_rows =
            std::max(self.limits_.max_chunk_tokens, self.limits_.max_decode_rows);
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
        const int sm_count = static_cast<int>(self.weights_->runtime().prober_result().sm_count);

        ScratchArena& scratch = self.weights_->runtime().scratch_arena();
        scratch.reset_all();
        const uint64_t transient_cap = scratch.transient_bytes();

        auto& core = self.scratch_.core;
        auto& attn_sc = self.scratch_.attn;
        auto& ffn_moe = self.scratch_.ffn_moe;

        // ---- Slab 0: cross-stage fixed-VA buffers (~11 MiB at max_rows=512) ----
        if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, core.d_residual_f32);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, core.d_norm_bf16);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, core.d_branch_bf16);
            st != WARP_OK) {
            return st;
        }
        const ScratchMark stage1_base = scratch.mark();
        const uint64_t slab0_bytes = scratch.used_bytes();

        // ---- Stage 1 (Attention): aliased at stage_base ----
        if (const warp_status_t st =
                alloc_scratch_typed(scratch, rows_u * max_qkv_cols, attn_sc.d_qkv_bf16);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                alloc_scratch_typed(scratch, rows_u * max_q_cols, attn_sc.d_q_rot_bf16);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                alloc_scratch_typed(scratch, rows_u * max_q_cols, attn_sc.d_attn_out_bf16);
            st != WARP_OK) {
            return st;
        }
        const size_t max_attn_q8_k = std::max(h, max_q_cols);
        if (const warp_status_t st =
                alloc_scratch_typed(scratch, rows_u * max_attn_q8_k, attn_sc.d_attn_q8_codes);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = alloc_scratch_typed(
                scratch, rows_u * (max_attn_q8_k / static_cast<size_t>(kernels::kQuantGroupSize)),
                attn_sc.d_attn_q8_scales);
            st != WARP_OK) {
            return st;
        }

        attn_sc.d_attn_w4a16_scratch_bytes = std::max({
            kernels::w4a16_decode_scratch_bytes(self.limits_.max_w4a16_m,
                                                static_cast<int64_t>(swa_qkv), mc.dims.hidden_size,
                                                sm_count),
            kernels::w4a16_decode_scratch_bytes(self.limits_.max_w4a16_m,
                                                static_cast<int64_t>(global_qk),
                                                mc.dims.hidden_size, sm_count),
            kernels::w4a16_decode_scratch_bytes(self.limits_.max_w4a16_m, mc.dims.hidden_size,
                                                static_cast<int64_t>(max_q_cols), sm_count),
        });
        attn_sc.d_attn_w4a16_scratch = nullptr;
        if (attn_sc.d_attn_w4a16_scratch_bytes > 0U) {
            auto sl = scratch.alloc(attn_sc.d_attn_w4a16_scratch_bytes, kScratchAlign);
            if (!sl.ok()) {
                return sl.status;
            }
            attn_sc.d_attn_w4a16_scratch = reinterpret_cast<std::byte*>(sl.value->va);
        }

        const int swa_max_active = attn::compute_active_kv_len(self.limits_.max_context_tokens,
                                                               meta.swa_attn_cfg.window_size);
        const int global_max_active = attn::compute_active_kv_len(self.limits_.max_context_tokens,
                                                                  meta.global_attn_cfg.window_size);
        attn_sc.d_attn_split_scratch_bytes = std::max(
            attn::attn_decode_scratch_bytes(self.limits_.max_decode_rows,
                                            mc.dims.num_attention_heads, mc.head_dim,
                                            swa_max_active, mc.num_key_value_heads, sm_count),
            attn::attn_decode_scratch_bytes(
                self.limits_.max_decode_rows, mc.dims.num_attention_heads, mc.global_head_dim,
                global_max_active, mc.num_global_key_value_heads, sm_count));
        attn_sc.d_attn_split_scratch = nullptr;
        if (attn_sc.d_attn_split_scratch_bytes > 0U) {
            auto sl = scratch.alloc(attn_sc.d_attn_split_scratch_bytes, kScratchAlign);
            if (!sl.ok()) {
                return sl.status;
            }
            attn_sc.d_attn_split_scratch = reinterpret_cast<std::byte*>(sl.value->va);
        }
        const uint64_t stage1_end = scratch.used_bytes();
        if (const warp_status_t st = scratch.reset(stage1_base); st != WARP_OK) {
            return st;
        }

        // ---- Stage 2 (Parallel Dense MLP + MoE + Prefill Streaming): aliased at stage_base ----
        const ScratchMark stage2_base = scratch.mark();
        if (const warp_status_t st =
                alloc_scratch_typed(scratch, rows_u * h, ffn_moe.d_pre_ffw2_bf16);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                alloc_scratch_typed(scratch, rows_u * top_k, ffn_moe.d_topk_indices);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                alloc_scratch_typed(scratch, rows_u * top_k, ffn_moe.d_topk_weights);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                alloc_scratch_typed(scratch, rows_u * h, ffn_moe.d_moe_out_bf16);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                alloc_scratch_typed(scratch, rows_u * h, ffn_moe.d_moe_accum_f32);
            st != WARP_OK) {
            return st;
        }
        const ScratchMark stage2_sub_base = scratch.mark();

        // Sub-Stage 2A (Dense MLP + Router): mutually exclusive with Sub-Stage 2B.
        if (const warp_status_t st =
                alloc_scratch_typed(scratch, rows_u * h, ffn_moe.d_router_in_bf16);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                alloc_scratch_typed(scratch, rows_u * ffn * 2U, ffn_moe.d_gate_up_bf16);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = alloc_scratch_typed(
                scratch, static_cast<size_t>(self.limits_.max_w4a16_m) * ffn, ffn_moe.d_geglu_bf16);
            st != WARP_OK) {
            return st;
        }
        const size_t max_ffn_q8_k = std::max(h, ffn);
        if (const warp_status_t st =
                alloc_scratch_typed(scratch, rows_u * max_ffn_q8_k, ffn_moe.d_ffn_q8_codes);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = alloc_scratch_typed(
                scratch, rows_u * (max_ffn_q8_k / static_cast<size_t>(kernels::kQuantGroupSize)),
                ffn_moe.d_ffn_q8_scales);
            st != WARP_OK) {
            return st;
        }
        ffn_moe.d_ffn_w4a16_scratch_bytes = std::max(
            kernels::w4a16_decode_scratch_bytes(self.limits_.max_w4a16_m,
                                                static_cast<int64_t>(ffn * 2U), mc.dims.hidden_size,
                                                sm_count),
            kernels::w4a16_decode_scratch_bytes(self.limits_.max_w4a16_m, mc.dims.hidden_size,
                                                static_cast<int64_t>(ffn), sm_count));
        ffn_moe.d_ffn_w4a16_scratch = nullptr;
        if (ffn_moe.d_ffn_w4a16_scratch_bytes > 0U) {
            auto sl = scratch.alloc(ffn_moe.d_ffn_w4a16_scratch_bytes, kScratchAlign);
            if (!sl.ok()) {
                return sl.status;
            }
            ffn_moe.d_ffn_w4a16_scratch = reinterpret_cast<std::byte*>(sl.value->va);
        }
        const kernels::MoeRouterScratchLayout router_lay =
            kernels::moe_router_scratch_layout(max_rows, meta.moe_geom, /*fp32_logits=*/true);
        if (router_lay.total_bytes == 0U) {
            return WARP_ERR_INVALID_ARG;
        }
        ffn_moe.d_router_scratch_bytes = router_lay.total_bytes;
        {
            auto sl = scratch.alloc(ffn_moe.d_router_scratch_bytes, kScratchAlign);
            if (!sl.ok()) {
                return sl.status;
            }
            ffn_moe.d_router_scratch = reinterpret_cast<std::byte*>(sl.value->va);
        }
        const uint64_t stage2a_end = scratch.used_bytes();
        if (const warp_status_t st = scratch.reset(stage2_sub_base); st != WARP_OK) {
            return st;
        }

        // Sub-Stage 2B (MoE Dispatch + Double-Buffered MoePrefillStreamCoordinator Slab).
        size_t max_moe_disp_bytes = 0U;
        for (int64_t pm = 1LL; pm <= max_rows; ++pm) {
            const kernels::MoeInt4DispatchScratchLayout lay =
                kernels::moe_int4_dispatch_scratch_layout(pm, meta.moe_geom, meta.moe_cal);
            if (lay.total_bytes == 0U) {
                return WARP_ERR_INVALID_ARG;
            }
            max_moe_disp_bytes = std::max(max_moe_disp_bytes, lay.total_bytes);
        }
        ffn_moe.d_moe_dispatch_scratch_bytes = max_moe_disp_bytes;
        {
            auto sl = scratch.alloc(ffn_moe.d_moe_dispatch_scratch_bytes, kScratchAlign);
            if (!sl.ok()) {
                return sl.status;
            }
            ffn_moe.d_moe_dispatch_scratch = reinterpret_cast<std::byte*>(sl.value->va);
        }

        const uint64_t used_before_stream = scratch.used_bytes();
        if (used_before_stream + kMinStageMarginBytes > transient_cap) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        const uint64_t avail_stream_bytes =
            transient_cap - kMinStageMarginBytes - used_before_stream;
        const uint64_t blob_stride = meta.moe_blob_layout.blob_stride_bytes;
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
        ffn_moe.prefill_stream_coord = *coord_res.value;
        const uint64_t stage2b_end = scratch.used_bytes();
        if (const warp_status_t st = scratch.reset(stage2_base); st != WARP_OK) {
            return st;
        }

        // ---- Stage 3 (Post-L29 lm_head & Sampling): allocated last so cursor stays at ~75 MiB
        // ----
        if (const warp_status_t st =
                alloc_scratch_typed(scratch,
                                    static_cast<size_t>(self.limits_.max_logits_rows) *
                                        static_cast<size_t>(mc.dims.vocab_size),
                                    core.d_decode_logits);
            st != WARP_OK) {
            return st;
        }
        core.d_lm_mxfp8_codes = nullptr;
        core.d_lm_mxfp8_scales = nullptr;
        if (self.weights_->tensors().uses_mxfp8_lm_head) {
            if (const warp_status_t st = alloc_scratch_typed(
                    scratch, static_cast<size_t>(self.limits_.max_logits_rows) * h,
                    core.d_lm_mxfp8_codes);
                st != WARP_OK) {
                return st;
            }
            const size_t scale_bytes = kernels::mxfp8_scale_buffer_bytes(
                self.limits_.max_logits_rows, mc.dims.hidden_size);
            if (const warp_status_t st =
                    alloc_scratch_typed(scratch, scale_bytes, core.d_lm_mxfp8_scales);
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

        self.scratch_budget_ = Gemma4_26bScratchBudget{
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

    // Phase 17 multimodal seam: embed gather factored outside the 30-layer transformer loop.
    [[nodiscard]] static warp_status_t embed_gather_tokens(Gemma4_26bBackend& self,
                                                           const int32_t* d_token_ids, int64_t rows,
                                                           cudaStream_t stream) noexcept {
        const Gemma4_26bConfig& mc = self.weights_->meta().config;
        return kernels::embed_gather_bf16_to_f32(
            self.weights_->tensors().embed_table, d_token_ids, self.scratch_.core.d_residual_f32,
            rows, mc.dims.hidden_size, mc.dims.vocab_size, mc.norm.embed_scale, stream);
    }

    [[nodiscard]] static warp_status_t run_layer_ffn_entry(Gemma4_26bBackend& self, int layer_idx,
                                                           int64_t rows, bool use_w4a8,
                                                           CublasLtRegime router_regime,
                                                           cudaStream_t stream) {
        const Gemma4_26bWeights::ModelMeta& meta = self.weights_->meta();
        const Gemma4_26bConfig& mc = meta.config;
        const Gemma4_26bLayerWeights& lw =
            self.weights_->tensors().layers[static_cast<size_t>(layer_idx)];
        const int h = mc.dims.hidden_size;
        const float eps = mc.norm.rms_norm_eps;
        auto& core = self.scratch_.core;
        auto& ffn_moe = self.scratch_.ffn_moe;

        const kernels::ParallelFfnInputsF32Params in_p{
            .x_residual_f32 = core.d_residual_f32,
            .w_pre_ffw_1 = lw.pre_ffw_norm.ptr,
            .w_pre_ffw_1_dtype = lw.pre_ffw_norm.dtype,
            .w_pre_ffw_2 = lw.pre_ffw_2_norm.ptr,
            .w_pre_ffw_2_dtype = lw.pre_ffw_2_norm.dtype,
            .w_router_scale = lw.router.scale,
            .w_router_scale_dtype = lw.router.scale_elem_dtype,
            .out_pre_ffw_1 = core.d_norm_bf16,
            .out_pre_ffw_2 = ffn_moe.d_pre_ffw2_bf16,
            .out_router_bf16 = ffn_moe.d_router_in_bf16,
            .rows = rows,
            .hidden_dim = h,
            .eps = eps,
            .weight_offset = 0.0F,
        };
        if (const warp_status_t st = kernels::parallel_ffn_inputs_f32(in_p, stream);
            st != WARP_OK) {
            return st;
        }
        if (use_w4a8) {
            if (const warp_status_t st =
                    kernels::act_q8_g32_bf16(core.d_norm_bf16, ffn_moe.d_ffn_q8_codes,
                                             ffn_moe.d_ffn_q8_scales, nullptr, rows, h, stream);
                st != WARP_OK) {
                return st;
            }
        }
        const kernels::MoeRouterForwardParams rp{
            .x_bf16 = nullptr,
            .router_proj_bf16 = lw.router.proj_bf16,
            .router_scale_opt = nullptr,
            .router_scale_dtype = lw.router.scale_moe_dtype,
            .per_expert_scale_opt = lw.router.per_expert_scale,
            .per_expert_scale_dtype = lw.router.per_expert_scale_dtype,
            .topk_indices_out = ffn_moe.d_topk_indices,
            .topk_weights_out = ffn_moe.d_topk_weights,
            .m = rows,
            .geom = meta.moe_geom,
            .cublaslt_regime = router_regime,
            .logits_dtype = CublasLtOutputDtype::FP32,
            .scratch = ffn_moe.d_router_scratch,
            .scratch_bytes = ffn_moe.d_router_scratch_bytes,
            .x_f32 = nullptr,
            .precomputed_prenorm_bf16 = ffn_moe.d_router_in_bf16,
        };
        core::PipelineARuntime& rt = self.weights_->runtime();
        return kernels::moe_router_forward(rt.cublaslt_executor(), rt.cublaslt_pipeline(), rp,
                                           stream);
    }

    [[nodiscard]] static warp_status_t run_layer_dense_mlp(Gemma4_26bBackend& self, int layer_idx,
                                                           int64_t rows, bool use_w4a8,
                                                           cudaStream_t stream) {
        const Gemma4_26bConfig& mc = self.weights_->meta().config;
        const Gemma4_26bLayerWeights& lw =
            self.weights_->tensors().layers[static_cast<size_t>(layer_idx)];
        const int sm_count = static_cast<int>(self.weights_->runtime().prober_result().sm_count);
        auto& core = self.scratch_.core;
        auto& ffn_moe = self.scratch_.ffn_moe;

        if (use_w4a8) {
            if (const warp_status_t st = kernels::w4a8_tma_gemm_bf16(
                    ffn_moe.d_ffn_q8_codes, ffn_moe.d_ffn_q8_scales, lw.gate_up_proj.codes,
                    lw.gate_up_proj.scales, ffn_moe.d_gate_up_bf16, rows, lw.gate_up_proj.n,
                    lw.gate_up_proj.k, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::geglu_q8_g32_bf16(
                    ffn_moe.d_gate_up_bf16, ffn_moe.d_ffn_q8_codes, ffn_moe.d_ffn_q8_scales, rows,
                    mc.dims.intermediate_size, stream);
                st != WARP_OK) {
                return st;
            }
            return kernels::w4a8_tma_gemm_bf16(ffn_moe.d_ffn_q8_codes, ffn_moe.d_ffn_q8_scales,
                                               lw.down_proj.codes, lw.down_proj.scales,
                                               core.d_branch_bf16, rows, lw.down_proj.n,
                                               lw.down_proj.k, stream);
        }

        if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                core.d_norm_bf16, lw.gate_up_proj.codes, lw.gate_up_proj.scales,
                ffn_moe.d_gate_up_bf16, rows, lw.gate_up_proj.n, lw.gate_up_proj.k, sm_count,
                ffn_moe.d_ffn_w4a16_scratch, ffn_moe.d_ffn_w4a16_scratch_bytes, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                kernels::geglu_bf16(ffn_moe.d_gate_up_bf16, ffn_moe.d_geglu_bf16, rows,
                                    mc.dims.intermediate_size, stream);
            st != WARP_OK) {
            return st;
        }
        return kernels::w4a16_decode_gemm_bf16(
            ffn_moe.d_geglu_bf16, lw.down_proj.codes, lw.down_proj.scales, core.d_branch_bf16, rows,
            lw.down_proj.n, lw.down_proj.k, sm_count, ffn_moe.d_ffn_w4a16_scratch,
            ffn_moe.d_ffn_w4a16_scratch_bytes, stream);
    }

    [[nodiscard]] static warp_status_t run_layer_moe_prefill_streaming(Gemma4_26bBackend& self,
                                                                       int layer_idx, int64_t rows,
                                                                       cudaStream_t stream) {
        const Gemma4_26bWeights::ModelMeta& meta = self.weights_->meta();
        const Gemma4_26bWeights::MoeState& moe = self.weights_->moe();
        const Gemma4_26bConfig& mc = meta.config;
        const MoeArena& arena = *moe.moe_arena;
        const auto u_layer = static_cast<uint32_t>(layer_idx);
        const int32_t num_experts = mc.dims.num_experts;
        const int64_t h = mc.dims.hidden_size;
        const kernels::MoeLayerGeometry& geom = meta.moe_geom;
        const kernels::MoeDispatchCalibration& cal = meta.moe_cal;
        auto& ffn_moe = self.scratch_.ffn_moe;

        const std::vector<MoeStreamBatch> batches =
            ffn_moe.prefill_stream_coord.plan_layer(arena, u_layer);

        // Fast path: 100% resident layer (FULL_RESIDENT or all 128 experts hot in VA_MoE).
        if (batches.empty()) {
            const kernels::MoeInt4DispatchParams dp{
                .x_bf16 = ffn_moe.d_pre_ffw2_bf16,
                .topk_indices = ffn_moe.d_topk_indices,
                .topk_weights = ffn_moe.d_topk_weights,
                .weights = kernels::make_moe_int4_expert_weights(
                    meta.moe_blob_layout, self.weights_->va_moe_base(),
                    d_expert_slot_layer(*self.weights_, layer_idx)),
                .d_tma_table = moe.d_tma_slots,
                .tma_indexed_by_expert = false,
                .m = rows,
                .geom = geom,
                .cal = cal,
                .scratch = ffn_moe.d_moe_dispatch_scratch,
                .scratch_bytes = ffn_moe.d_moe_dispatch_scratch_bytes,
                .d_online_counts = moe.is_hybrid_elastic
                                       ? d_online_counts_layer(*self.weights_, layer_idx)
                                       : nullptr,
                .d_pinned_cold_worklist = nullptr,
                .ev_cold_worklist_ready = nullptr,
            };
            if (moe.is_hybrid_elastic) {
                self.telemetry_.online_counts_dirty = true;
            }
            return kernels::moe_int4_dispatch_layer_bf16(dp, ffn_moe.d_moe_out_bf16, stream);
        }

        // Double-buffered H2D prefill streaming of cold experts (0% CPU MoE).
        const cudaStream_t copy_stream = moe.copy_stream;
        const auto copy_vmm = reinterpret_cast<VmmStreamHandle>(copy_stream);
        struct CopyStreamErrorGuard {
            cudaStream_t stream = nullptr;
            ~CopyStreamErrorGuard() noexcept {
                if (stream != nullptr) {
                    (void)cudaStreamSynchronize(stream);
                }
            }
        } copy_err_guard{copy_stream};
        const kernels::MoeDispatchMode disp_mode =
            kernels::select_moe_dispatch_mode(rows, geom, cal);
        const bool need_tma = (disp_mode != kernels::MoeDispatchMode::TileOnly);
        const kernels::MoeInt4ExpertWeights int4_offsets =
            kernels::make_moe_int4_expert_weights(meta.moe_blob_layout, nullptr);

        auto enqueue_copy_bank = [&](const MoeStreamBatch& batch) -> warp_status_t {
            if (self.events_.bank_used[batch.bank]) {
                if (const cudaError_t err =
                        cudaStreamWaitEvent(copy_stream, self.events_.ev_bank_done[batch.bank], 0U);
                    err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
            }
            if (const warp_status_t st =
                    ffn_moe.prefill_stream_coord.enqueue_batch_copies(arena, batch, copy_vmm);
                st != WARP_OK) {
                return st;
            }
            if (const cudaError_t err =
                    cudaEventRecord(self.events_.ev_bank_ready[batch.bank], copy_stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            return WARP_OK;
        };

        // Order copy_stream after compute stream's Stage 2A VA_Scratch uses before overwriting
        // banks.
        if (const cudaError_t err = cudaEventRecord(self.events_.ev_stage2b_ready, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const cudaError_t err =
                cudaStreamWaitEvent(copy_stream, self.events_.ev_stage2b_ready, 0U);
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

            if (const warp_status_t st = ffn_moe.prefill_stream_coord.build_expert_ptrs(
                    arena, u_layer, batches[bi], host_ptrs_u64);
                st != WARP_OK) {
                return st;
            }
            // Batch 0 runs [VA_MoE hot + bank 0 streamed]; bi > 0 runs strictly bank streamed
            // slots.
            if (bi > 0U) {
                for (int32_t e = 0; e < num_experts; ++e) {
                    if (arena.expert_slot(u_layer, static_cast<uint32_t>(e)) >= 0) {
                        host_ptrs_u64[static_cast<size_t>(e)] = 0ULL;
                    }
                }
            }

            if (self.events_.bank_used[cur_bank]) {
                if (const cudaError_t err =
                        cudaEventSynchronize(self.events_.ev_bank_done[cur_bank]);
                    err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
            }

            const void** const h_ptrs = self.host_ipc_.h_stream_ptrs_pinned[cur_bank];
            for (int32_t e = 0; e < num_experts; ++e) {
                const VmmDevicePtr va = host_ptrs_u64[static_cast<size_t>(e)];
                h_ptrs[e] = (va != 0ULL) ? reinterpret_cast<const void*>(static_cast<uintptr_t>(va))
                                         : nullptr;
            }
            const void** const d_ptrs = d_stream_ptrs_bank(*self.weights_, cur_bank);
            if (const cudaError_t err = cudaMemcpyAsync(
                    d_ptrs, h_ptrs, static_cast<size_t>(num_experts) * sizeof(const void*),
                    cudaMemcpyHostToDevice, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }

            kernels::MoeInt4SlotTmaDescs* const d_tma =
                need_tma ? d_tma_bank(*self.weights_, cur_bank) : nullptr;
            if (need_tma) {
                if (const warp_status_t st = kernels::moe_int4_encode_tma_table_ptrs(
                        h_ptrs, num_experts, int4_offsets, h, mc.dims.moe_intermediate_size, d_tma,
                        stream);
                    st != WARP_OK) {
                    return st;
                }
            }

            if (const cudaError_t err =
                    cudaStreamWaitEvent(stream, self.events_.ev_bank_ready[cur_bank], 0U);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }

            const kernels::MoeInt4DispatchParams dp{
                .x_bf16 = ffn_moe.d_pre_ffw2_bf16,
                .topk_indices = ffn_moe.d_topk_indices,
                .topk_weights = ffn_moe.d_topk_weights,
                .weights = kernels::make_moe_int4_expert_weights(meta.moe_blob_layout, nullptr,
                                                                 nullptr, d_ptrs),
                .d_tma_table = d_tma,
                .tma_indexed_by_expert = true,
                .m = rows,
                .geom = geom,
                .cal = cal,
                .scratch = ffn_moe.d_moe_dispatch_scratch,
                .scratch_bytes = ffn_moe.d_moe_dispatch_scratch_bytes,
                .d_online_counts = (bi == 0U && moe.is_hybrid_elastic)
                                       ? d_online_counts_layer(*self.weights_, layer_idx)
                                       : nullptr,
                .d_pinned_cold_worklist = nullptr,
                .ev_cold_worklist_ready = nullptr,
            };
            if (bi == 0U && moe.is_hybrid_elastic) {
                self.telemetry_.online_counts_dirty = true;
            }

            if (batches.size() == 1U) {
                if (const warp_status_t st =
                        kernels::moe_int4_dispatch_layer_bf16(dp, ffn_moe.d_moe_out_bf16, stream);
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

            if (const cudaError_t err =
                    cudaEventRecord(self.events_.ev_bank_done[cur_bank], stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            self.events_.bank_used[cur_bank] = true;
        }

        if (batches.size() > 1U) {
            if (const warp_status_t st = kernels::moe_weighted_finalize_bf16(
                    d_slot_out_bf16, ffn_moe.d_topk_indices, ffn_moe.d_topk_weights, nullptr,
                    nullptr, ffn_moe.d_moe_out_bf16, rows, h, num_experts, mc.dims.top_k_experts,
                    stream);
                st != WARP_OK) {
                return st;
            }
        }

        copy_err_guard.stream = nullptr;
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t run_layer_moe_hybrid_ovl_e2(Gemma4_26bBackend& self,
                                                                   int layer_idx, int64_t rows,
                                                                   cudaStream_t stream) {
        if (rows <= 0LL || rows > static_cast<int64_t>(kernels::kMoeMaxColdTokens)) {
            return WARP_ERR_INVALID_ARG;
        }
        const Gemma4_26bWeights::ModelMeta& meta = self.weights_->meta();
        const Gemma4_26bConfig& mc = meta.config;
        const int64_t h = mc.dims.hidden_size;
        const size_t x_bytes =
            static_cast<size_t>(rows) * static_cast<size_t>(h) * sizeof(__nv_bfloat16);
        auto& ffn_moe = self.scratch_.ffn_moe;

        if (const cudaError_t err =
                cudaMemcpyAsync(self.host_ipc_.h_x_moe_bf16_host, ffn_moe.d_pre_ffw2_bf16, x_bytes,
                                cudaMemcpyDeviceToHost, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }

        const kernels::MoeInt4DispatchScratchLayout lay =
            kernels::moe_int4_dispatch_scratch_layout(rows, meta.moe_geom, meta.moe_cal);
        if (lay.total_bytes == 0U || lay.mode != kernels::MoeDispatchMode::TileOnly) {
            return WARP_ERR_INVALID_ARG;
        }

        std::byte* const sc_base = ffn_moe.d_moe_dispatch_scratch;
        kernels::MoeAlignWorkspace ws{};
        if (const warp_status_t st = kernels::moe_align_and_split(
                ffn_moe.d_topk_indices, ffn_moe.d_topk_weights,
                d_expert_slot_layer(*self.weights_, layer_idx), nullptr,
                d_online_counts_layer(*self.weights_, layer_idx), rows, mc.dims.num_experts,
                mc.dims.top_k_experts, meta.moe_cal.m_e_switch_int4, lay.block_m,
                sc_base + lay.align_offset, lay.align.total_bytes, self.host_ipc_.h_worklist_dev,
                &ws, stream);
            st != WARP_OK) {
            return st;
        }
        self.telemetry_.online_counts_dirty = true;

        if (const cudaError_t err = cudaEventRecord(self.events_.ev_cold_worklist_ready, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }

        // Launch GPU moe_tile concurrently while host waits on ev_cold_worklist_ready & runs CPU
        // pool.
        if (const cudaError_t err =
                cudaEventRecord(self.events_.ev_moe_start[static_cast<size_t>(layer_idx)], stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        const kernels::MoeInt4ExpertWeights hot_w = kernels::make_moe_int4_expert_weights(
            meta.moe_blob_layout, self.weights_->va_moe_base(),
            d_expert_slot_layer(*self.weights_, layer_idx));
        if (const warp_status_t st = kernels::moe_int4_w4a16_tile_layer_f32(
                ffn_moe.d_pre_ffw2_bf16, ffn_moe.d_topk_indices, ffn_moe.d_topk_weights, hot_w, ws,
                ffn_moe.d_moe_accum_f32, rows, h, mc.dims.moe_intermediate_size,
                mc.dims.num_experts, mc.dims.top_k_experts, MoeActivation::GeGlu,
                meta.moe_cal.sm_count, kernels::MoeExpertFilter::AllResident,
                sc_base + lay.compute_offset, lay.tile.total_bytes, stream);
            st != WARP_OK) {
            return st;
        }
        if (const cudaError_t err =
                cudaEventRecord(self.events_.ev_moe_end[static_cast<size_t>(layer_idx)], stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        self.pending_moe_timing_layers_ = std::max(self.pending_moe_timing_layers_, layer_idx + 1);

        // Ovl_E2 host overlap: wait for worklist + x D2H, execute cold experts on ExpertPool,
        // then merge GPU FP32 partial with pinned-host UVA h_y_cpu_f32_dev (zero H2D copy).
        if (const cudaError_t err = cudaEventSynchronize(self.events_.ev_cold_worklist_ready);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        self.telemetry_.moe_cold_experts_total +=
            static_cast<uint64_t>(self.host_ipc_.h_worklist_host->num_cold_experts);

        const auto cpu_t0 = std::chrono::steady_clock::now();
        const warp_status_t cpu_st = self.expert_pool_->execute_layer(
            *self.host_ipc_.h_worklist_host, self.host_ipc_.h_x_moe_bf16_host,
            cpu_layer_view(*self.weights_, layer_idx), self.host_ipc_.h_y_cpu_f32_host);
        const auto cpu_t1 = std::chrono::steady_clock::now();
        self.telemetry_.moe_cpu_time_us += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(cpu_t1 - cpu_t0).count());
        if (cpu_st != WARP_OK) {
            return cpu_st;
        }

        return kernels::moe_merge_gpu_cpu_f32_to_bf16(ffn_moe.d_moe_accum_f32,
                                                      self.host_ipc_.h_y_cpu_f32_dev,
                                                      ffn_moe.d_moe_out_bf16, rows, h, stream);
    }

    [[nodiscard]] static warp_status_t run_layer_ffn_exit(Gemma4_26bBackend& self, int layer_idx,
                                                          int64_t rows, bool fuse_next_norm,
                                                          cudaStream_t stream) {
        const Gemma4_26bConfig& mc = self.weights_->meta().config;
        const Gemma4_26bWeights::TensorViews& tensors = self.weights_->tensors();
        const Gemma4_26bLayerWeights& lw = tensors.layers[static_cast<size_t>(layer_idx)];
        const int h = mc.dims.hidden_size;
        const float eps = mc.norm.rms_norm_eps;
        auto& core = self.scratch_.core;

        const bool has_next_layer = (layer_idx + 1) < mc.dims.num_hidden_layers;
        const void* next_norm_w = nullptr;
        kernels::WarpElemDType next_norm_dtype = kernels::WarpElemDType::BF16;
        __nv_bfloat16* next_out = nullptr;
        if (fuse_next_norm) {
            next_norm_w =
                has_next_layer
                    ? tensors.layers[static_cast<size_t>(layer_idx + 1)].input_layernorm.ptr
                    : tensors.final_norm_w;
            next_norm_dtype =
                has_next_layer
                    ? tensors.layers[static_cast<size_t>(layer_idx + 1)].input_layernorm.dtype
                    : tensors.final_norm_dtype;
            next_out = core.d_norm_bf16;
        }

        const kernels::ParallelFfnMergeParams mp{
            .x_residual_f32 = core.d_residual_f32,
            .h_branch_1 = core.d_branch_bf16,
            .h_branch_2 = self.scratch_.ffn_moe.d_moe_out_bf16,
            .w_post_1 = lw.post_ffw_1_norm.ptr,
            .w_post_2 = lw.post_ffw_2_norm.ptr,
            .w_post_ffw = lw.post_ffw_norm.ptr,
            .layer_scalar = lw.layer_scalar.ptr,
            .next_input_w = next_norm_w,
            .next_out = next_out,
            .rows = rows,
            .hidden_dim = h,
            .eps = eps,
            .w_post_1_dtype = lw.post_ffw_1_norm.dtype,
            .w_post_2_dtype = lw.post_ffw_2_norm.dtype,
            .w_post_ffw_dtype = lw.post_ffw_norm.dtype,
            .layer_scalar_dtype = lw.layer_scalar.dtype,
            .next_input_w_dtype = next_norm_dtype,
        };
        return kernels::parallel_ffn_merge_residual_scale_next_norm(mp, stream);
    }

    [[nodiscard]] static warp_status_t forward_transformer_layers_prefill(
        Gemma4_26bBackend& self, const scheduler::PrefillRunArgs& args, bool use_w4a8,
        const attn::AttnBidirSpan* d_bidir_spans, int num_bidir_spans, int layer_begin,
        int layer_end, cudaStream_t stream) {
        const Gemma4_26bWeights::ModelMeta& meta = self.weights_->meta();
        const Gemma4_26bConfig& mc = meta.config;
        const int64_t m = static_cast<int64_t>(args.chunk_len);
        const int sm_count = static_cast<int>(self.weights_->runtime().prober_result().sm_count);
        const bool use_hybrid_small_prefill = self.weights_->moe().is_hybrid_elastic &&
                                              m <= static_cast<int64_t>(kernels::kMoeMaxColdTokens);
        const CublasLtRegime router_regime = (m <= static_cast<int64_t>(kernels::kMoeMaxColdTokens))
                                                 ? CublasLtRegime::Decode
                                                 : CublasLtRegime::Prefill;

        if (use_hybrid_small_prefill && layer_begin == 0) {
            drain_pending_moe_gpu_timing(self);
        }
        ScopedExpertPoolStep pool_step(use_hybrid_small_prefill ? self.expert_pool_.get() : nullptr,
                                       /*start_step=*/(layer_begin == 0),
                                       /*end_step=*/(layer_end == mc.dims.num_hidden_layers));

        auto& core = self.scratch_.core;
        auto& attn_sc = self.scratch_.attn;
        auto& ffn_moe = self.scratch_.ffn_moe;
        const auto& layers = self.weights_->tensors().layers;
        const PdlScope pdl_scope;
        for (int l = layer_begin; l < layer_end; ++l) {
            const Gemma4_26bLayerWeights& lw = layers[static_cast<size_t>(l)];
            const attn::AttnLayerConfig& attn_cfg =
                lw.is_global ? meta.global_attn_cfg : meta.swa_attn_cfg;
            const kernels::RopeTab& rope_tab =
                lw.is_global ? meta.global_rope_tab : meta.swa_rope_tab;
            const attn::AttnKvTableDeviceView kv_view = make_layer_kv_view(
                lw, *self.weights_, args.d_swa_block_tables, args.d_global_block_tables,
                args.max_swa_blocks_per_seq, args.max_global_blocks_per_seq,
                args.swa_layer_stride_entries, args.global_layer_stride_entries);

            // Stage 1: Attention.
            if (use_w4a8) {
                if (const warp_status_t st = kernels::rmsnorm_q8_g32_f32(
                        core.d_residual_f32, lw.input_layernorm.ptr, lw.input_layernorm.dtype,
                        attn_sc.d_attn_q8_codes, attn_sc.d_attn_q8_scales, m, mc.dims.hidden_size,
                        mc.norm.rms_norm_eps, stream);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = kernels::w4a8_tma_gemm_bf16(
                        attn_sc.d_attn_q8_codes, attn_sc.d_attn_q8_scales,
                        lw.attn.qkv_or_qk_proj.codes, lw.attn.qkv_or_qk_proj.scales,
                        attn_sc.d_qkv_bf16, m, lw.attn.qkv_or_qk_proj.n, lw.attn.qkv_or_qk_proj.k,
                        stream);
                    st != WARP_OK) {
                    return st;
                }
            } else {
                if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
                        core.d_residual_f32, lw.input_layernorm.ptr, lw.input_layernorm.dtype,
                        core.d_norm_bf16, m, mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                        core.d_norm_bf16, lw.attn.qkv_or_qk_proj.codes,
                        lw.attn.qkv_or_qk_proj.scales, attn_sc.d_qkv_bf16, m,
                        lw.attn.qkv_or_qk_proj.n, lw.attn.qkv_or_qk_proj.k, sm_count,
                        attn_sc.d_attn_w4a16_scratch, attn_sc.d_attn_w4a16_scratch_bytes, stream);
                    st != WARP_OK) {
                    return st;
                }
            }

            const attn::AttnPrepAppendParams prep_params{
                .qkv_src = attn_sc.d_qkv_bf16,
                .qkv_row_stride = 0LL,
                .q_out = attn_sc.d_q_rot_bf16,
                .q_norm_w = lw.attn.q_norm_w,
                .k_norm_w = lw.attn.k_norm_w,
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
                .q = attn_sc.d_q_rot_bf16,
                .out = attn_sc.d_attn_out_bf16,
                .q_len = args.chunk_len,
                .q_offset = args.q_offset,
                .kv_len = args.kv_len_after,
                .seq_id = args.seq_id,
                .k_norm_w = lw.is_global ? lw.attn.k_norm_w : nullptr,
                .rope_tab = rope_tab,
                .kv_table = kv_view,
                .cfg = attn_cfg,
                .d_bidir_spans = lw.is_global ? nullptr : d_bidir_spans,
                .num_bidir_spans = lw.is_global ? 0 : num_bidir_spans,
            };
            if (const warp_status_t st = attn::attn_prefill_paged_bf16(prefill_params, stream);
                st != WARP_OK) {
                return st;
            }

            if (use_w4a8) {
                if (const warp_status_t st = kernels::act_q8_g32_bf16(
                        attn_sc.d_attn_out_bf16, attn_sc.d_attn_q8_codes, attn_sc.d_attn_q8_scales,
                        nullptr, m, lw.attn.o_proj.k, stream);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = kernels::w4a8_tma_gemm_bf16(
                        attn_sc.d_attn_q8_codes, attn_sc.d_attn_q8_scales, lw.attn.o_proj.codes,
                        lw.attn.o_proj.scales, core.d_branch_bf16, m, lw.attn.o_proj.n,
                        lw.attn.o_proj.k, stream);
                    st != WARP_OK) {
                    return st;
                }
            } else {
                if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                        attn_sc.d_attn_out_bf16, lw.attn.o_proj.codes, lw.attn.o_proj.scales,
                        core.d_branch_bf16, m, lw.attn.o_proj.n, lw.attn.o_proj.k, sm_count,
                        attn_sc.d_attn_w4a16_scratch, attn_sc.d_attn_w4a16_scratch_bytes, stream);
                    st != WARP_OK) {
                    return st;
                }
            }

            if (const warp_status_t st = kernels::residual_add_rmsnorm(
                    core.d_residual_f32, core.d_branch_bf16, lw.post_attn_norm.ptr,
                    lw.post_attn_norm.dtype, m, mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }

            // Stage 2A: Parallel FFN entry + Router + Dense MLP -> core.d_branch_bf16.
            if (const warp_status_t st =
                    run_layer_ffn_entry(self, l, m, use_w4a8, router_regime, stream);
                st != WARP_OK) {
                return st;
            }
            if (self.moe_trace_hooks_ != nullptr && self.moe_trace_hooks_->on_router != nullptr) {
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                const kernels::MoeRouterScratchLayout rlay =
                    kernels::moe_router_scratch_layout(m, meta.moe_geom, /*fp32_logits=*/true);
                const auto* d_rlogits =
                    reinterpret_cast<const float*>(ffn_moe.d_router_scratch + rlay.logits_offset);
                self.moe_trace_hooks_->on_router(l, d_rlogits, ffn_moe.d_topk_indices,
                                                 ffn_moe.d_topk_weights, m);
            }
            if (const warp_status_t st = run_layer_dense_mlp(self, l, m, use_w4a8, stream);
                st != WARP_OK) {
                return st;
            }

            // Stage 2B: MoE -> ffn_moe.d_moe_out_bf16.
            const warp_status_t moe_st = use_hybrid_small_prefill
                                             ? run_layer_moe_hybrid_ovl_e2(self, l, m, stream)
                                             : run_layer_moe_prefill_streaming(self, l, m, stream);
            if (moe_st != WARP_OK) {
                return moe_st;
            }

            // Stage 2 Exit: 3 post-FFN norms + residual add + layer_scalar.
            if (const warp_status_t st =
                    run_layer_ffn_exit(self, l, m, /*fuse_next_norm=*/false, stream);
                st != WARP_OK) {
                return st;
            }

            if (args.trace_hooks != nullptr && args.trace_hooks->on_layer_out != nullptr) {
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                args.trace_hooks->on_layer_out(l, core.d_residual_f32, m);
            }
        }
        pool_step.mark_completed();
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t
    forward_transformer_layers_decode_eager(Gemma4_26bBackend& self,
                                            const scheduler::DecodeRunArgs& args, int layer_begin,
                                            int layer_end, bool run_embed, cudaStream_t stream) {
        const Gemma4_26bWeights::ModelMeta& meta = self.weights_->meta();
        const Gemma4_26bWeights::MoeState& moe = self.weights_->moe();
        const Gemma4_26bConfig& mc = meta.config;
        const auto& layers = self.weights_->tensors().layers;
        const int64_t m = static_cast<int64_t>(args.total_rows);
        const int sm_count = static_cast<int>(self.weights_->runtime().prober_result().sm_count);
        const bool hybrid = moe.is_hybrid_elastic;
        const bool capturing = is_stream_capturing(stream);
        if (hybrid && capturing) {
            return WARP_ERR_UNSUPPORTED;
        }

        auto& core = self.scratch_.core;
        auto& attn_sc = self.scratch_.attn;
        auto& ffn_moe = self.scratch_.ffn_moe;
        const PdlScope pdl_scope;
        if (run_embed) {
            if (const warp_status_t st = embed_gather_tokens(self, args.d_token_ids, m, stream);
                st != WARP_OK) {
                return st;
            }
            if (args.trace_hooks != nullptr && args.trace_hooks->on_embed != nullptr) {
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                args.trace_hooks->on_embed(core.d_residual_f32, m);
            }
            if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
                    core.d_residual_f32, layers[0].input_layernorm.ptr,
                    layers[0].input_layernorm.dtype, core.d_norm_bf16, m, mc.dims.hidden_size,
                    mc.norm.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }
        }

        for (int l = layer_begin; l < layer_end; ++l) {
            const Gemma4_26bLayerWeights& lw = layers[static_cast<size_t>(l)];
            const attn::AttnLayerConfig& attn_cfg =
                lw.is_global ? meta.global_attn_cfg : meta.swa_attn_cfg;
            const kernels::RopeTab& rope_tab =
                lw.is_global ? meta.global_rope_tab : meta.swa_rope_tab;
            const attn::AttnKvTableDeviceView kv_view = make_layer_kv_view(
                lw, *self.weights_, args.d_swa_block_tables, args.d_global_block_tables,
                args.max_swa_blocks_per_seq, args.max_global_blocks_per_seq,
                args.swa_layer_stride_entries, args.global_layer_stride_entries);

            // Stage 1: Attention (W4A16 decode GEMMs + libwarp_attn.a).
            if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                    core.d_norm_bf16, lw.attn.qkv_or_qk_proj.codes, lw.attn.qkv_or_qk_proj.scales,
                    attn_sc.d_qkv_bf16, m, lw.attn.qkv_or_qk_proj.n, lw.attn.qkv_or_qk_proj.k,
                    sm_count, attn_sc.d_attn_w4a16_scratch, attn_sc.d_attn_w4a16_scratch_bytes,
                    stream);
                st != WARP_OK) {
                return st;
            }

            const attn::AttnPrepAppendParams prep_params{
                .qkv_src = attn_sc.d_qkv_bf16,
                .qkv_row_stride = 0LL,
                .q_out = attn_sc.d_q_rot_bf16,
                .q_norm_w = lw.attn.q_norm_w,
                .k_norm_w = lw.attn.k_norm_w,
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
                .q = attn_sc.d_q_rot_bf16,
                .out = attn_sc.d_attn_out_bf16,
                .total_rows = args.total_rows,
                .d_row_to_seq = args.d_row_to_seq,
                .d_positions = args.d_positions,
                .d_kv_lens = args.d_kv_lens,
                .max_kv_len = args.max_kv_len,
                .k_norm_w = lw.is_global ? lw.attn.k_norm_w : nullptr,
                .rope_tab = rope_tab,
                .kv_table = kv_view,
                .cfg = attn_cfg,
                .sm_count = sm_count,
                .min_kv_per_split = attn::kAttnMinKvPerSplit,
                .scratch = attn_sc.d_attn_split_scratch,
                .scratch_bytes = attn_sc.d_attn_split_scratch_bytes,
            };
            if (const warp_status_t st = attn::attn_decode_paged_bf16(decode_params, stream);
                st != WARP_OK) {
                return st;
            }

            if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                    attn_sc.d_attn_out_bf16, lw.attn.o_proj.codes, lw.attn.o_proj.scales,
                    core.d_branch_bf16, m, lw.attn.o_proj.n, lw.attn.o_proj.k, sm_count,
                    attn_sc.d_attn_w4a16_scratch, attn_sc.d_attn_w4a16_scratch_bytes, stream);
                st != WARP_OK) {
                return st;
            }

            if (const warp_status_t st = kernels::residual_add_rmsnorm(
                    core.d_residual_f32, core.d_branch_bf16, lw.post_attn_norm.ptr,
                    lw.post_attn_norm.dtype, m, mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }

            // Stage 2A: Parallel FFN entry + Router + Dense MLP -> core.d_branch_bf16.
            if (const warp_status_t st = run_layer_ffn_entry(self, l, m, /*use_w4a8=*/false,
                                                             CublasLtRegime::Decode, stream);
                st != WARP_OK) {
                return st;
            }
            if (self.moe_trace_hooks_ != nullptr && self.moe_trace_hooks_->on_router != nullptr) {
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                const kernels::MoeRouterScratchLayout rlay =
                    kernels::moe_router_scratch_layout(m, meta.moe_geom, /*fp32_logits=*/true);
                const auto* d_rlogits =
                    reinterpret_cast<const float*>(ffn_moe.d_router_scratch + rlay.logits_offset);
                self.moe_trace_hooks_->on_router(l, d_rlogits, ffn_moe.d_topk_indices,
                                                 ffn_moe.d_topk_weights, m);
            }
            if (const warp_status_t st =
                    run_layer_dense_mlp(self, l, m, /*use_w4a8=*/false, stream);
                st != WARP_OK) {
                return st;
            }

            // Stage 2B: MoE -> ffn_moe.d_moe_out_bf16.
            if (hybrid) {
                const warp_status_t st = (m <= static_cast<int64_t>(kernels::kMoeMaxColdTokens))
                                             ? run_layer_moe_hybrid_ovl_e2(self, l, m, stream)
                                             : run_layer_moe_prefill_streaming(self, l, m, stream);
                if (st != WARP_OK) {
                    return st;
                }
            } else {
                // FULL_RESIDENT: 100% GPU W4A16 moe_tile (zero CPU MoE, zero events; Graph-safe).
                const kernels::MoeInt4DispatchParams dp{
                    .x_bf16 = ffn_moe.d_pre_ffw2_bf16,
                    .topk_indices = ffn_moe.d_topk_indices,
                    .topk_weights = ffn_moe.d_topk_weights,
                    .weights = kernels::make_moe_int4_expert_weights(
                        meta.moe_blob_layout, self.weights_->va_moe_base(),
                        d_expert_slot_layer(*self.weights_, l)),
                    .d_tma_table = moe.d_tma_slots,
                    .tma_indexed_by_expert = false,
                    .m = m,
                    .geom = meta.moe_geom,
                    .cal = meta.moe_cal,
                    .scratch = ffn_moe.d_moe_dispatch_scratch,
                    .scratch_bytes = ffn_moe.d_moe_dispatch_scratch_bytes,
                    .d_online_counts = nullptr,
                    .d_pinned_cold_worklist = nullptr,
                    .ev_cold_worklist_ready = nullptr,
                };
                if (const warp_status_t st =
                        kernels::moe_int4_dispatch_layer_bf16(dp, ffn_moe.d_moe_out_bf16, stream);
                    st != WARP_OK) {
                    return st;
                }
            }

            if (const warp_status_t st =
                    run_layer_ffn_exit(self, l, m, /*fuse_next_norm=*/true, stream);
                st != WARP_OK) {
                return st;
            }

            if (args.trace_hooks != nullptr && args.trace_hooks->on_layer_out != nullptr) {
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                args.trace_hooks->on_layer_out(l, core.d_residual_f32, m);
            }
        }
        return WARP_OK;
    }

    static void set_moe_trace_hooks(Gemma4_26bBackend& self,
                                    const Gemma4_26bMoeTraceHooks* hooks) noexcept {
        self.moe_trace_hooks_ = hooks;
    }

    [[nodiscard]] static const Gemma4_26bScratchBudget&
    scratch_budget(const Gemma4_26bBackend& self) noexcept {
        return self.scratch_budget_;
    }
};

Gemma4_26bBackend::Gemma4_26bBackend(PrivateTag,
                                     std::unique_ptr<Gemma4_26bWeights> weights) noexcept
    : weights_(std::move(weights)) {}

Gemma4_26bBackend::~Gemma4_26bBackend() noexcept {
    invalidate_graphs();
    drafter_.reset();

    if (weights_) {
        if (weights_->moe().copy_stream != nullptr) {
            (void)cudaStreamSynchronize(weights_->moe().copy_stream);
        }
        (void)cudaStreamSynchronize(weights_->runtime().compute_stream());
    }

    if (events_.ev_cold_worklist_ready != nullptr) {
        (void)cudaEventDestroy(events_.ev_cold_worklist_ready);
        events_.ev_cold_worklist_ready = nullptr;
    }
    if (events_.ev_stage2b_ready != nullptr) {
        (void)cudaEventDestroy(events_.ev_stage2b_ready);
        events_.ev_stage2b_ready = nullptr;
    }
    if (events_.ev_rgb8_dma_done != nullptr) {
        (void)cudaEventDestroy(events_.ev_rgb8_dma_done);
        events_.ev_rgb8_dma_done = nullptr;
    }
    for (cudaEvent_t& ev : events_.ev_bank_ready) {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    for (cudaEvent_t& ev : events_.ev_bank_done) {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    for (cudaEvent_t& ev : events_.ev_moe_start) {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    for (cudaEvent_t& ev : events_.ev_moe_end) {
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
    backend->current_cfg_.vision_mode = backend->weights_->vision().mode;
    backend->moe_trace_hooks_ = options.moe_trace_hooks;

    if (const warp_status_t st = Gemma4_26bBackendOps::init_runtime_resources(*backend);
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_26bBackend>>::failure(std::format(
            "failed to initialize Gemma 4 26B IPC/event/ExpertPool resources (status={})",
            static_cast<int>(st)));
    }
    if (const warp_status_t st =
            Gemma4_26bBackendOps::alloc_scratch_buffers(*backend, options.scheduler);
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_26bBackend>>::failure(
            std::format("failed to allocate Gemma 4 26B aliased VA_Scratch buffers (status={})",
                        static_cast<int>(st)));
    }
    if (const warp_status_t st =
            backend->prepare_for_capture(static_cast<int>(backend->limits_.max_w4a16_m),
                                         options.scheduler.max_context_tokens, nullptr);
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_26bBackend>>::failure(
            std::format("failed to prepare Gemma 4 26B attention/W4A16/MoE kernels (status={})",
                        static_cast<int>(st)));
    }

    // Construct official FROZEN_KV_MTP QAT drafter when 'drafter/mtp' is embedded in .warp.
    if (backend->weights_->warp_file().find_section(kSectionDrafterMtp) != nullptr) {
        const bool start_enabled = (options.scheduler.speculative == WARP_SPECULATIVE_ENABLED ||
                                    options.scheduler.speculative == WARP_SPECULATIVE_AUTO);
        core::PipelineARuntime& rt = backend->weights_->runtime();
        speculative::mtp::Gemma4MtpOptions mtp_opts{};
        mtp_opts.warp_file = &backend->weights_->warp_file();
        mtp_opts.reservoir = &rt.reservoir();
        mtp_opts.quiescer = &rt.quiescer();
        mtp_opts.cublaslt = &rt.cublaslt_executor();
        mtp_opts.swa_kv_arena = &backend->weights_->arenas().swa_kv_arena;
        mtp_opts.global_kv_arena = &backend->weights_->arenas().global_kv_arena;
        mtp_opts.swa_attn_cfg = backend->weights_->meta().swa_attn_cfg;
        mtp_opts.global_attn_cfg = backend->weights_->meta().global_attn_cfg;
        mtp_opts.target_views = backend->target_frozen_kv_views();
        mtp_opts.sm_count = static_cast<int>(rt.prober_result().sm_count);
        mtp_opts.max_context_tokens = options.scheduler.max_context_tokens;
        mtp_opts.start_enabled = start_enabled;
        mtp_opts.cublaslt_pipeline = &rt.cublaslt_pipeline();

        auto drafter_res = speculative::mtp::Gemma4MtpDrafter::create(mtp_opts);
        if (!drafter_res.ok()) {
            return Result<std::unique_ptr<Gemma4_26bBackend>>::failure(
                std::format("failed to create Gemma 4 26B MTP drafter: {}", drafter_res.error));
        }
        backend->drafter_ = std::move(*drafter_res.value);
    }

    return Result<std::unique_ptr<Gemma4_26bBackend>>::success(std::move(backend));
}

warp_status_t Gemma4_26bBackend::prepare_for_capture(int max_decode_rows, int max_kv_len,
                                                     cudaStream_t stream) {
    if (max_decode_rows <= 0 || max_kv_len <= 0 || max_kv_len > limits_.max_context_tokens) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!limits_.attn_prepared) {
        if (const warp_status_t st = attn::attn_prepare(weights_->meta().swa_attn_cfg);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = attn::attn_prepare(weights_->meta().global_attn_cfg);
            st != WARP_OK) {
            return st;
        }
        limits_.attn_prepared = true;
    }
    const int64_t target_m = std::max<int64_t>(max_decode_rows, limits_.max_w4a16_m);
    if (target_m > limits_.prepared_w4a16_m) {
        if (const warp_status_t st = kernels::w4a16_decode_prepare(target_m); st != WARP_OK) {
            return st;
        }
        limits_.prepared_w4a16_m = target_m;
    }
    const int64_t target_moe_m = std::max<int64_t>(64LL, target_m);
    if (target_moe_m > limits_.prepared_moe_m) {
        if (const warp_status_t st = kernels::moe_int4_dispatch_prepare(target_moe_m);
            st != WARP_OK) {
            return st;
        }
        limits_.prepared_moe_m = target_moe_m;
    }
    if (drafter_ != nullptr && drafter_->is_ready()) {
        if (const warp_status_t st = drafter_->prepare_for_capture(max_kv_len, stream);
            st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

warp_status_t Gemma4_26bBackend::forward_prefill_chunk(const scheduler::PrefillRunArgs& args,
                                                       uint16_t* d_final_norm_bf16_out,
                                                       bool compute_all_norm_rows,
                                                       cudaStream_t stream) {
    return forward_prefill_chunk_layers(args, 0, weights_->meta().config.dims.num_hidden_layers,
                                        true, true, d_final_norm_bf16_out, compute_all_norm_rows,
                                        stream);
}

warp_status_t Gemma4_26bBackend::forward_prefill_chunk_layers(const scheduler::PrefillRunArgs& args,
                                                              int layer_begin, int layer_end,
                                                              bool run_embed, bool run_final_norm,
                                                              uint16_t* d_final_norm_bf16_out,
                                                              bool compute_all_norm_rows,
                                                              cudaStream_t stream) {
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    const Gemma4_26bWeights::ModelMeta& meta = weights_->meta();
    const Gemma4_26bWeights::TensorViews& tensors = weights_->tensors();
    const Gemma4_26bConfig& mc = meta.config;
    if (args.chunk_len <= 0 || args.chunk_len > limits_.max_chunk_tokens || args.q_offset < 0 ||
        args.kv_len_after <= 0 || args.kv_len_after > limits_.max_context_tokens ||
        args.d_token_ids == nullptr || args.d_positions == nullptr || layer_begin < 0 ||
        layer_end < layer_begin || layer_end > mc.dims.num_hidden_layers) {
        return WARP_ERR_INVALID_ARG;
    }
    if (const warp_status_t st = weights_->verify_full_resident_moe(); st != WARP_OK) {
        return st;
    }

    const int64_t m = static_cast<int64_t>(args.chunk_len);
    const bool use_w4a8 = (kernels::select_int4_gemm_regime(meta.int4_cal, m, mc.dims.hidden_size,
                                                            mc.dims.hidden_size) ==
                           kernels::Int4GemmRegime::PrefillW4A8);

    if (run_embed) {
        {
            const PdlScope embed_pdl;
            if (const warp_status_t st =
                    Gemma4_26bBackendOps::embed_gather_tokens(*this, args.d_token_ids, m, stream);
                st != WARP_OK) {
                return st;
            }
            if (active_media_request_id_.has_value() &&
                *active_media_request_id_ == args.request_id && !encoded_media_scatters_.empty()) {
                const auto* d_vis = reinterpret_cast<const __nv_bfloat16*>(
                    weights_->arenas().vision_embed_arena.base_va());
                const int chunk_beg = args.q_offset;
                const int chunk_end = args.q_offset + args.chunk_len;
                for (const scheduler::EncodedMediaScatter& sc : encoded_media_scatters_) {
                    const int ov_start = std::max(chunk_beg, sc.token_offset);
                    const int ov_end = std::min(chunk_end, sc.token_offset + sc.token_count);
                    if (ov_start >= ov_end) {
                        continue;
                    }
                    const int32_t num_rows = ov_end - ov_start;
                    const int32_t embed_row =
                        static_cast<int32_t>(sc.embed_row_offset) + (ov_start - sc.token_offset);
                    const int32_t res_row = ov_start - chunk_beg;
                    const int64_t total_elems =
                        static_cast<int64_t>(num_rows) * static_cast<int64_t>(mc.dims.hidden_size);
                    constexpr uint32_t kThreads = 256U;
                    const auto blocks = static_cast<uint32_t>(
                        std::min<int64_t>(512LL, (total_elems + kThreads - 1LL) / kThreads));
                    if (const warp_status_t st = kernels::launch_pdl(
                            scatter_visual_embeds_bf16_to_f32_kernel, dim3(blocks), dim3(kThreads),
                            0U, stream, d_vis, scratch_.core.d_residual_f32, embed_row, res_row,
                            num_rows, mc.dims.hidden_size);
                        st != WARP_OK) {
                        return st;
                    }
                }
            }
        }
        if (args.trace_hooks != nullptr && args.trace_hooks->on_embed != nullptr) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            args.trace_hooks->on_embed(scratch_.core.d_residual_f32, m);
        }
    }

    const attn::AttnBidirSpan* d_bidir_spans = nullptr;
    int num_bidir_spans = 0;
    if (!args.bidir_spans.empty()) {
        if (args.bidir_spans.size() > kMaxChunkBidirSpans ||
            weights_->vision().d_bidir_spans == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
        if (run_embed) {
            const size_t bytes = args.bidir_spans.size() * sizeof(attn::AttnBidirSpan);
            std::memcpy(host_ipc_.h_bidir_spans_pinned, args.bidir_spans.data(), bytes);
            if (const cudaError_t err = cudaMemcpyAsync(weights_->vision().d_bidir_spans,
                                                        host_ipc_.h_bidir_spans_pinned, bytes,
                                                        cudaMemcpyHostToDevice, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }
        d_bidir_spans = weights_->vision().d_bidir_spans;
        num_bidir_spans = static_cast<int>(args.bidir_spans.size());
    }

    if (layer_begin < layer_end) {
        if (const warp_status_t st = Gemma4_26bBackendOps::forward_transformer_layers_prefill(
                *this, args, use_w4a8, d_bidir_spans, num_bidir_spans, layer_begin, layer_end,
                stream);
            st != WARP_OK) {
            return st;
        }
    }

    if (!run_final_norm) {
        return WARP_OK;
    }

    if (args.d_residual_out_optional != nullptr) {
        const size_t bytes =
            static_cast<size_t>(m) * static_cast<size_t>(mc.dims.hidden_size) * sizeof(float);
        if (const cudaError_t err =
                cudaMemcpyAsync(args.d_residual_out_optional, scratch_.core.d_residual_f32, bytes,
                                cudaMemcpyDeviceToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    if (d_final_norm_bf16_out != nullptr) {
        auto* norm_dst = static_cast<__nv_bfloat16*>(static_cast<void*>(d_final_norm_bf16_out));
        if (compute_all_norm_rows) {
            if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
                    scratch_.core.d_residual_f32, tensors.final_norm_w, tensors.final_norm_dtype,
                    norm_dst, m, mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            const float* last_row =
                scratch_.core.d_residual_f32 +
                (static_cast<size_t>(m - 1LL) * static_cast<size_t>(mc.dims.hidden_size));
            if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
                    last_row, tensors.final_norm_w, tensors.final_norm_dtype, norm_dst, 1LL,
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

warp_status_t Gemma4_26bBackend::forward_decode_batch(const scheduler::DecodeRunArgs& args,
                                                      float* d_logits_out, cudaStream_t stream) {
    return forward_decode_batch_layers(args, 0, weights_->meta().config.dims.num_hidden_layers,
                                       true, true, d_logits_out, stream);
}

warp_status_t Gemma4_26bBackend::forward_decode_batch_layers(const scheduler::DecodeRunArgs& args,
                                                             int layer_begin, int layer_end,
                                                             bool run_embed, bool run_final_norm,
                                                             float* d_logits_out,
                                                             cudaStream_t stream) {
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    const Gemma4_26bConfig& mc = weights_->meta().config;
    if (args.total_rows <= 0 || args.total_rows > limits_.max_decode_rows || args.max_kv_len <= 0 ||
        args.max_kv_len > limits_.max_context_tokens || args.d_token_ids == nullptr ||
        args.d_positions == nullptr || layer_begin < 0 || layer_end < layer_begin ||
        layer_end > mc.dims.num_hidden_layers) {
        return WARP_ERR_INVALID_ARG;
    }

    const int64_t m = static_cast<int64_t>(args.total_rows);
    const bool hybrid = weights_->moe().is_hybrid_elastic;
    const bool capturing = is_stream_capturing(stream);
    if (hybrid && capturing) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (const warp_status_t st = weights_->verify_full_resident_moe(); st != WARP_OK) {
        return st;
    }

    const bool use_hybrid_cpu_moe = hybrid && m <= static_cast<int64_t>(kernels::kMoeMaxColdTokens);
    if (use_hybrid_cpu_moe && layer_begin == 0) {
        Gemma4_26bBackendOps::drain_pending_moe_gpu_timing(*this);
    }

    if (run_embed || layer_begin < layer_end) {
        ScopedExpertPoolStep pool_step(use_hybrid_cpu_moe ? expert_pool_.get() : nullptr,
                                       /*start_step=*/(layer_begin == 0),
                                       /*end_step=*/(layer_end == mc.dims.num_hidden_layers));
        if (const warp_status_t layers_st =
                Gemma4_26bBackendOps::forward_transformer_layers_decode_eager(
                    *this, args, layer_begin, layer_end, run_embed, stream);
            layers_st != WARP_OK) {
            return layers_st;
        }
        pool_step.mark_completed();
    }

    if (!run_final_norm) {
        return WARP_OK;
    }

    auto* const d_norm_u16 = static_cast<uint16_t*>(static_cast<void*>(scratch_.core.d_norm_bf16));
    if (args.d_final_norm_out_optional != nullptr && args.d_final_norm_out_optional != d_norm_u16) {
        const size_t norm_bytes = static_cast<size_t>(m) *
                                  static_cast<size_t>(mc.dims.hidden_size) * sizeof(__nv_bfloat16);
        if (const cudaError_t err =
                cudaMemcpyAsync(args.d_final_norm_out_optional, scratch_.core.d_norm_bf16,
                                norm_bytes, cudaMemcpyDeviceToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    if (!capturing && moe_trace_hooks_ != nullptr && moe_trace_hooks_->on_final_norm != nullptr) {
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        moe_trace_hooks_->on_final_norm(d_norm_u16, m);
    }

    if (d_logits_out == nullptr) {
        return WARP_OK;
    }

    return forward_lm_head_rows(d_norm_u16, m, d_logits_out, stream);
}

warp_status_t Gemma4_26bBackend::forward_lm_head_rows_slice(const uint16_t* d_norm_bf16,
                                                            int64_t rows, int slice_idx,
                                                            float* d_logits_f32_out,
                                                            cudaStream_t stream) {
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    const uint16_t* const norm_ptr =
        (d_norm_bf16 != nullptr)
            ? d_norm_bf16
            : static_cast<const uint16_t*>(static_cast<const void*>(scratch_.core.d_norm_bf16));
    const Gemma4_26bWeights::ModelMeta& meta = weights_->meta();
    const int slices = meta.lm_head_vocab_slices;
    if (slices <= 1) {
        return (slice_idx == 0) ? forward_lm_head_rows(norm_ptr, rows, d_logits_f32_out, stream)
                                : WARP_ERR_INVALID_ARG;
    }
    if (norm_ptr == nullptr || d_logits_f32_out == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(limits_.max_logits_rows) || slice_idx < 0 ||
        slice_idx >= slices) {
        return WARP_ERR_INVALID_ARG;
    }

    const Gemma4_26bWeights::TensorViews& tensors = weights_->tensors();
    const Gemma4_26bConfig& mc = meta.config;
    core::PipelineARuntime& rt = weights_->runtime();
    const uint64_t hidden_u64 = static_cast<uint64_t>(mc.dims.hidden_size);
    const uint64_t vocab_u64 = static_cast<uint64_t>(mc.dims.vocab_size);
    const CublasLtAlgoKey& slice_key = meta.lm_head_slice_key;
    const uint64_t v_begin = static_cast<uint64_t>(slice_idx) * slice_key.n;

    if (tensors.uses_mxfp8_lm_head) {
        if (slice_idx == 0) {
            if (const warp_status_t st = kernels::act_mxfp8_g32_bf16(
                    static_cast<const __nv_bfloat16*>(static_cast<const void*>(norm_ptr)),
                    scratch_.core.d_lm_mxfp8_codes, scratch_.core.d_lm_mxfp8_scales, rows,
                    mc.dims.hidden_size, stream);
                st != WARP_OK) {
                return st;
            }
        }
        const Mxfp8WeightView& w = tensors.lm_head_mxfp8;
        const size_t code_off = static_cast<size_t>(v_begin * hidden_u64);
        const size_t scale_off = cublaslt_mxfp8_scale_bytes(v_begin, hidden_u64);
        const CublasLtOperands ops{
            .m = static_cast<uint64_t>(rows),
            .weight = w.codes + code_off,
            .activation = reinterpret_cast<const std::byte*>(scratch_.core.d_lm_mxfp8_codes),
            .output = reinterpret_cast<std::byte*>(d_logits_f32_out + v_begin),
            .residual = nullptr,
            .weight_scales = w.scales + scale_off,
            .activation_scales =
                reinterpret_cast<const std::byte*>(scratch_.core.d_lm_mxfp8_scales),
            .alpha = 1.0F,
            .beta = 0.0F,
            .output_ld = vocab_u64,
        };
        return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), slice_key, ops, stream);
    }

    const size_t w_off = static_cast<size_t>(v_begin * hidden_u64 * sizeof(uint16_t));
    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(rows),
        .weight = tensors.lm_head_bf16 + w_off,
        .activation = reinterpret_cast<const std::byte*>(norm_ptr),
        .output = reinterpret_cast<std::byte*>(d_logits_f32_out + v_begin),
        .residual = nullptr,
        .weight_scales = nullptr,
        .activation_scales = nullptr,
        .alpha = 1.0F,
        .beta = 0.0F,
        .output_ld = vocab_u64,
    };
    return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), slice_key, ops, stream);
}

warp_status_t Gemma4_26bBackend::forward_lm_head_rows(const uint16_t* d_norm_bf16, int64_t rows,
                                                      float* d_logits_f32_out,
                                                      cudaStream_t stream) {
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    if (d_norm_bf16 == nullptr || d_logits_f32_out == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(limits_.max_logits_rows)) {
        return WARP_ERR_INVALID_ARG;
    }

    const Gemma4_26bWeights::ModelMeta& meta = weights_->meta();
    const Gemma4_26bWeights::TensorViews& tensors = weights_->tensors();
    const Gemma4_26bConfig& mc = meta.config;
    core::PipelineARuntime& rt = weights_->runtime();
    if (tensors.uses_mxfp8_lm_head) {
        if (const warp_status_t st = kernels::act_mxfp8_g32_bf16(
                static_cast<const __nv_bfloat16*>(static_cast<const void*>(d_norm_bf16)),
                scratch_.core.d_lm_mxfp8_codes, scratch_.core.d_lm_mxfp8_scales, rows,
                mc.dims.hidden_size, stream);
            st != WARP_OK) {
            return st;
        }
        const Mxfp8WeightView& w = tensors.lm_head_mxfp8;
        const CublasLtOperands ops{
            .m = static_cast<uint64_t>(rows),
            .weight = w.codes,
            .activation = reinterpret_cast<const std::byte*>(scratch_.core.d_lm_mxfp8_codes),
            .output = reinterpret_cast<std::byte*>(d_logits_f32_out),
            .residual = nullptr,
            .weight_scales = w.scales,
            .activation_scales =
                reinterpret_cast<const std::byte*>(scratch_.core.d_lm_mxfp8_scales),
            .alpha = 1.0F,
            .beta = 0.0F,
        };
        return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), meta.lm_head_key, ops,
                                              stream);
    }

    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(rows),
        .weight = tensors.lm_head_bf16,
        .activation = reinterpret_cast<const std::byte*>(d_norm_bf16),
        .output = reinterpret_cast<std::byte*>(d_logits_f32_out),
        .residual = nullptr,
        .weight_scales = nullptr,
        .activation_scales = nullptr,
        .alpha = 1.0F,
        .beta = 0.0F,
    };
    return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), meta.lm_head_key, ops, stream);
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
    if (weights_->moe().copy_stream != nullptr) {
        if (const cudaError_t err = cudaStreamSynchronize(weights_->moe().copy_stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }
    events_.bank_used = {false, false};

    const scheduler::SchedulerConfig old_cfg = current_cfg_;
    const warp_vision_mode_t old_vision_mode = weights_->vision().mode;
    const size_t old_swa_max = weights_->arenas().swa_kv_arena.max_pages();
    const size_t old_global_max = weights_->arenas().global_kv_arena.max_pages();
    const size_t old_moe_cap =
        (weights_->moe().moe_arena != nullptr) ? weights_->moe().moe_arena->stats().max_pages : 0U;
    const bool moe_budget_requested =
        (new_cfg.moe_max_pages > 0U || new_cfg.moe_vram_budget_bytes > 0ULL);
    const int prev_max_context = limits_.max_context_tokens;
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
            new_cfg.max_chunk_tokens, new_cfg.moe_max_pages, new_cfg.moe_vram_budget_bytes,
            new_cfg.vision_mode, weights_parked_);
        st != WARP_OK) {
        if (!weights_parked_ && had_drafter && !want_drafter) {
            (void)drafter_->set_enabled(true);
        }
        return st;
    }

    auto rollback_reconfigure = [&]() noexcept {
        limits_.max_context_tokens = prev_max_context;
        const size_t rb_moe_pages = moe_budget_requested ? old_moe_cap : 0U;
        (void)weights_->reconfigure(old_cfg.max_context_tokens, old_swa_max, old_global_max,
                                    old_cfg.max_chunk_tokens, rb_moe_pages, 0ULL, old_vision_mode,
                                    weights_parked_);
        if (drafter_ != nullptr) {
            (void)drafter_->update_target_context(
                target_frozen_kv_views(), weights_->meta().swa_attn_cfg,
                weights_->meta().global_attn_cfg, prev_max_context);
            if (!weights_parked_ && had_drafter && !want_drafter) {
                (void)drafter_->set_enabled(true);
            }
        }
        drafter_was_enabled_before_park_ = prev_drafter_before_park;
        (void)Gemma4_26bBackendOps::alloc_scratch_buffers(*this, old_cfg);
    };

    if (drafter_ != nullptr) {
        if (const warp_status_t st = drafter_->update_target_context(
                target_frozen_kv_views(), weights_->meta().swa_attn_cfg,
                weights_->meta().global_attn_cfg, new_cfg.max_context_tokens);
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
        if (const warp_status_t sc_st = Gemma4_26bBackendOps::alloc_scratch_buffers(*this, new_cfg);
            sc_st != WARP_OK) {
            rollback_reconfigure();
            return sc_st;
        }
        if (new_cfg.max_chunk_tokens != old_cfg.max_chunk_tokens) {
            limits_.attn_prepared = false;
        }
        if (limits_.max_w4a16_m > limits_.prepared_w4a16_m) {
            limits_.prepared_w4a16_m = 0;
        }
        limits_.max_context_tokens = new_cfg.max_context_tokens;
        if (const warp_status_t prep_st = prepare_for_capture(static_cast<int>(limits_.max_w4a16_m),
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
    current_cfg_.vision_mode = weights_->vision().mode;
    limits_.max_context_tokens = new_cfg.max_context_tokens;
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
    const Gemma4_26bWeights::ModelMeta& meta = weights_->meta();
    const Gemma4_26bWeights::TensorViews& tensors = weights_->tensors();
    const Gemma4_26bConfig& mc = meta.config;
    const Gemma4_26bLayerWeights& last_global =
        tensors.layers[static_cast<size_t>(mc.last_global_layer_idx)];
    return scheduler::TargetFrozenKvViews{
        .d_embed_table =
            static_cast<const uint16_t*>(static_cast<const void*>(tensors.embed_table)),
        .embed_scale = mc.norm.embed_scale,
        .vocab_size = mc.dims.vocab_size,
        .hidden_size = mc.dims.hidden_size,
        .last_swa_group_idx = mc.num_swa_layers - 1,
        .last_global_group_idx = mc.num_global_layers - 1,
        .d_last_global_k_norm_w =
            static_cast<const uint16_t*>(static_cast<const void*>(last_global.attn.k_norm_w)),
        .swa_rope_tab = meta.swa_rope_tab,
        .global_rope_tab = meta.global_rope_tab,
    };
}

speculative::NeuralDrafter* Gemma4_26bBackend::neural_drafter() noexcept {
    return drafter_.get();
}

std::vector<std::pair<int32_t, int32_t>>
Gemma4_26bBackend::suffix_drafter_ignored_token_ranges() const {
    if (!weights_->vision_enabled()) {
        return {};
    }
    const int32_t img_tok = weights_->meta().config.vision.image_token_id;
    return {{img_tok, img_tok}};
}

warp_status_t Gemma4_26bBackend::encode_request_media(
    uint64_t request_id, std::span<const scheduler::MediaSpanDesc> media_spans,
    scheduler::VisionMetrics& metrics_out, cudaStream_t stream) {
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    if (!weights_->vision_enabled()) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (media_spans.empty()) {
        return WARP_ERR_INVALID_ARG;
    }
    if (active_media_request_id_.has_value() && *active_media_request_id_ != request_id) {
        return WARP_ERR_BUSY;
    }

    const Gemma4_26bVisionConfig& vcfg = weights_->meta().config.vision;
    const encoders::gemma4_vit::Gemma4ViTConfig& vit_cfg = vcfg.vit;
    std::vector<encoders::gemma4_vit::VisionImageInput> images;
    images.reserve(media_spans.size());
    for (const scheduler::MediaSpanDesc& span : media_spans) {
        if (span.kind != static_cast<uint32_t>(WARP_MEDIA_IMAGE_RGB8) || span.dim0 == 0U ||
            span.dim1 == 0U || span.dim2 != 3U || span.host_bytes == nullptr ||
            span.token_count <= 0) {
            return WARP_ERR_INVALID_ARG;
        }
        const uint64_t expected_bytes = static_cast<uint64_t>(span.dim0) *
                                        static_cast<uint64_t>(span.dim1) *
                                        static_cast<uint64_t>(span.dim2);
        if (span.byte_length != expected_bytes) {
            return WARP_ERR_INVALID_ARG;
        }
        images.push_back(encoders::gemma4_vit::VisionImageInput{
            .width = static_cast<int>(span.dim1),
            .height = static_cast<int>(span.dim0),
            .host_rgb8 = reinterpret_cast<const uint8_t*>(span.host_bytes),
            .rgb8_bytes = span.byte_length,
        });
    }

    int total_patches = 0;
    int total_soft_tokens = 0;
    if (const warp_status_t vst = encoders::gemma4_vit::Gemma4ViT26b::validate_images(
            vit_cfg, images, total_patches, total_soft_tokens);
        vst != WARP_OK) {
        return vst;
    }

    std::vector<scheduler::EncodedMediaScatter> scatters;
    scatters.reserve(media_spans.size());
    size_t embed_row_cursor = 0U;
    for (size_t i = 0U; i < media_spans.size(); ++i) {
        const int ph = images[i].height / vit_cfg.patch_size;
        const int pw = images[i].width / vit_cfg.patch_size;
        const int soft_i = (ph / vit_cfg.pooling_kernel_size) * (pw / vit_cfg.pooling_kernel_size);
        if (soft_i != media_spans[i].token_count) {
            return WARP_ERR_INVALID_ARG;
        }
        scatters.push_back(scheduler::EncodedMediaScatter{
            .token_offset = media_spans[i].token_offset,
            .token_count = media_spans[i].token_count,
            .embed_row_offset = embed_row_cursor,
        });
        embed_row_cursor += static_cast<size_t>(soft_i);
    }

    const size_t embed_bytes = static_cast<size_t>(total_soft_tokens) *
                               static_cast<size_t>(weights_->meta().config.dims.hidden_size) *
                               sizeof(__nv_bfloat16);
    const size_t needed_pages =
        static_cast<size_t>(round_up_u64(embed_bytes, kVmmPageBytes) / kVmmPageBytes);
    VirtualArena& emb_arena = weights_->arenas().vision_embed_arena;
    if (!emb_arena.valid() || needed_pages == 0U || needed_pages > emb_arena.usable_pages()) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    if (emb_arena.mapped_pages() > 0U) {
        if (const warp_status_t ust = emb_arena.unmap_range(0U, emb_arena.mapped_pages());
            ust != WARP_OK) {
            return ust;
        }
    }
    if (const warp_status_t mst = emb_arena.map_range(0U, needed_pages); mst != WARP_OK) {
        if (emb_arena.mapped_pages() > 0U) {
            (void)emb_arena.unmap_range(0U, emb_arena.mapped_pages());
        }
        return mst;
    }

    const cudaStream_t compute_s =
        (stream != nullptr) ? stream : weights_->runtime().compute_stream();
    const cudaStream_t copy_s = weights_->moe().copy_stream;
    const bool vram_mode = (weights_->vision().mode == WARP_VISION_MODE_VRAM);
    const cudaEvent_t rgb8_dma_done_event = vram_mode ? events_.ev_rgb8_dma_done : nullptr;

    auto* d_out_embeds = reinterpret_cast<__nv_bfloat16*>(emb_arena.base_va());
    encoders::gemma4_vit::Gemma4ViTRunStats stats{};
    core::PipelineARuntime& rt = weights_->runtime();
    const auto t0 = std::chrono::steady_clock::now();
    const warp_status_t enc_st = encoders::gemma4_vit::Gemma4ViT26b::encode(
        vit_cfg, weights_->vision().weight_source, images, d_out_embeds, rt.scratch_arena(),
        rt.cublaslt_executor(), rt.cublaslt_pipeline(), compute_s, copy_s, rgb8_dma_done_event,
        nullptr, &stats);
    const auto t1 = std::chrono::steady_clock::now();
    if (enc_st != WARP_OK) {
        (void)cudaStreamSynchronize(compute_s);
        if (emb_arena.mapped_pages() > 0U) {
            (void)emb_arena.unmap_range(0U, emb_arena.mapped_pages());
        }
        return enc_st;
    }

    // In VRAM-resident mode synchronize ONLY the tiny RGB8 DMA event so the scheduler can release
    // the caller's StagingLease immediately while the 27L ViT completes asynchronously on stream.
    // In EncoderRegion mode ScopedEncoderBorrow teardown already guarantees DMA completion.
    if (vram_mode && rgb8_dma_done_event != nullptr) {
        if (const cudaError_t err = cudaEventSynchronize(rgb8_dma_done_event); err != cudaSuccess) {
            (void)cudaStreamSynchronize(compute_s);
            if (emb_arena.mapped_pages() > 0U) {
                (void)emb_arena.unmap_range(0U, emb_arena.mapped_pages());
            }
            return cuda_to_warp(err);
        }
    }

    const uint64_t elapsed_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    metrics_out.vision_images_total += static_cast<uint64_t>(media_spans.size());
    metrics_out.vision_encode_time_us += elapsed_us;
    if (stats.encoder_borrowed_pages > 0U) {
        metrics_out.encoder_borrow_count += 1ULL;
        metrics_out.encoder_borrow_time_us += stats.encoder_borrow_time_us;
    }

    active_media_request_id_ = request_id;
    encoded_media_scatters_ = std::move(scatters);
    return WARP_OK;
}

void Gemma4_26bBackend::release_request_media(uint64_t request_id) noexcept {
    if (active_media_request_id_.has_value() && *active_media_request_id_ == request_id) {
        active_media_request_id_.reset();
        encoded_media_scatters_.clear();
        VirtualArena& emb_arena = weights_->arenas().vision_embed_arena;
        if (emb_arena.valid() && emb_arena.mapped_pages() > 0U) {
            (void)emb_arena.unmap_range(0U, emb_arena.mapped_pages());
        }
    }
}

warp_status_t Gemma4_26bBackend::on_slots_committed(int /*committed_tokens_total*/,
                                                    cudaStream_t stream) noexcept {
    if (expert_pool_ != nullptr) {
        expert_pool_->quiesce();
    }
    Gemma4_26bBackendOps::drain_pending_moe_gpu_timing(*this);

    if (const warp_status_t rst = weights_->verify_full_resident_moe(); rst != WARP_OK) {
        return rst;
    }

    Gemma4_26bWeights::MoeState& moe = weights_->moe();
    if (!moe.is_hybrid_elastic || !telemetry_.online_counts_dirty || moe.moe_arena == nullptr) {
        return WARP_OK;
    }

    const Gemma4_26bConfig& mc = weights_->meta().config;
    const size_t total_experts =
        static_cast<size_t>(mc.dims.num_hidden_layers) * static_cast<size_t>(mc.dims.num_experts);
    const size_t counts_bytes = total_experts * sizeof(uint32_t);
    const cudaStream_t sync_stream =
        (stream != nullptr) ? stream : weights_->runtime().compute_stream();

    if (const cudaError_t err =
            cudaMemcpyAsync(host_ipc_.h_online_counts_pinned, moe.d_online_counts, counts_bytes,
                            cudaMemcpyDeviceToHost, sync_stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaMemsetAsync(moe.d_online_counts, 0, counts_bytes, sync_stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaStreamSynchronize(sync_stream); err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    telemetry_.online_counts_dirty = false;

    MoeArena& arena = *moe.moe_arena;
    const std::span<const uint32_t> counts_span(host_ipc_.h_online_counts_pinned, total_experts);
    if (const warp_status_t st = arena.record_activations(counts_span); st != WARP_OK) {
        return st;
    }

    const auto compute_vmm = reinterpret_cast<VmmStreamHandle>(sync_stream);
    const auto copy_vmm = reinterpret_cast<VmmStreamHandle>(moe.copy_stream);
    if (auto commit_out = arena.poll_and_commit_promotions(compute_vmm); !commit_out.ok()) {
        return commit_out.status;
    }
    if (auto sub_out = arena.submit_pending_promotions(copy_vmm, compute_vmm); !sub_out.ok()) {
        return sub_out.status;
    }
    return WARP_OK;
}

scheduler::BackendAttnGeometry Gemma4_26bBackend::attn_geometry() const noexcept {
    const Gemma4_26bWeights::ModelMeta& meta = weights_->meta();
    return scheduler::BackendAttnGeometry{
        .swa_attn_config = &meta.swa_attn_cfg,
        .global_attn_config = &meta.global_attn_cfg,
        .num_swa_layers = meta.config.num_swa_layers,
        .num_global_layers = meta.config.num_global_layers,
        .final_logit_softcap = meta.config.final_logit_softcapping,
        .supports_full_resident_graphs = !weights_->moe().is_hybrid_elastic,
    };
}

scheduler::BackendRuntimeRefs Gemma4_26bBackend::runtime_refs() noexcept {
    auto& arenas = weights_->arenas();
    auto& rt = weights_->runtime();
    return scheduler::BackendRuntimeRefs{
        .swa_kv_arena = &arenas.swa_kv_arena,
        .global_kv_arena = &arenas.global_kv_arena,
        .scratch_arena = &rt.scratch_arena(),
        .reservoir = &rt.reservoir(),
        .quiescer = &rt.quiescer(),
        .graphs_budget = &rt.graphs_budget(),
        .prober_result = &rt.prober_result(),
        .green_ctx_partition = rt.green_ctx_partition(),
        .pipe_b_pending = rt.pipe_b_pending(),
        .pipe_a_preempt_yields = rt.pipe_a_preempt_yields(),
        .safe_point_pending = rt.safe_point_pending(),
        .yield_mu = rt.yield_mu(),
        .yield_cv = rt.yield_cv(),
        .pipe_b_active_models = rt.pipe_b_active_models(),
    };
}

scheduler::BackendOutputBuffers Gemma4_26bBackend::output_buffers() noexcept {
    return scheduler::BackendOutputBuffers{
        .d_decode_logits = scratch_.core.d_decode_logits,
        .d_prefill_norm = static_cast<uint16_t*>(static_cast<void*>(scratch_.core.d_norm_bf16)),
        .max_logits_rows = limits_.max_logits_rows,
    };
}

scheduler::BackendMemoryStats Gemma4_26bBackend::memory_stats() const noexcept {
    const Gemma4_26bConfig& mc = weights_->meta().config;
    const MoeArena* arena = weights_->moe().moe_arena.get();
    return scheduler::BackendMemoryStats{
        .persistent_scratch_bytes = weights_->persistent_scratch_bytes(),
        .vram_moe_bytes = (arena != nullptr)
                              ? (static_cast<uint64_t>(arena->stats().mapped_pages) * kVmmPageBytes)
                              : 0ULL,
        .vram_drafter_bytes = (drafter_ != nullptr) ? drafter_->vram_bytes() : 0ULL,
        .vram_vision_bytes = weights_->vram_vision_bytes(),
        .pinned_vision_bytes = weights_->pinned_vision_bytes(),
        .moe_hot_experts =
            (arena != nullptr) ? static_cast<uint32_t>(arena->stats().hot_expert_count) : 0U,
        .moe_total_experts = static_cast<uint32_t>(mc.dims.num_hidden_layers) *
                             static_cast<uint32_t>(mc.dims.num_experts),
    };
}

void Gemma4_26bBackend::fill_moe_metrics(scheduler::EngineMetrics& out) const noexcept {
    Gemma4_26bBackendOps::drain_pending_moe_gpu_timing(*this);
    out.moe.gpu_time_us = moe_gpu_time_us_;
    out.moe.cpu_time_us = telemetry_.moe_cpu_time_us;
    out.moe.cold_experts_total = telemetry_.moe_cold_experts_total;
}

void set_moe_trace_hooks(Gemma4_26bBackend& backend,
                         const Gemma4_26bMoeTraceHooks* hooks) noexcept {
    Gemma4_26bBackendOps::set_moe_trace_hooks(backend, hooks);
}

const Gemma4_26bScratchBudget& scratch_budget(const Gemma4_26bBackend& backend) noexcept {
    return Gemma4_26bBackendOps::scratch_budget(backend);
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
