#include "qwen4_35b_runner.hpp"

#include "dflash2_drafter.hpp"
#include "qwen4_35b_kernels.cuh"
#include "warp/checked_math.hpp"
#include "warp/gdn/gdn.hpp"
#include "warp/hc/hc.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/moe_dispatch.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_nvfp4_gemm.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"
#include "warp/ple/ple.hpp"
#include "warp/qsa/qsa.hpp"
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

namespace warp::models::qwen4_35b {
namespace {

inline constexpr uint64_t kScratchAlign = 256ULL;
inline constexpr uint64_t kMinStageMarginBytes = 12ULL * kMiB;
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

[[nodiscard]] const int32_t* d_expert_slot_layer(const Qwen4_35bWeights& w, int layer) noexcept {
    return w.moe().d_expert_slot +
           (static_cast<size_t>(layer) * static_cast<size_t>(w.meta().config.moe.num_experts));
}

[[nodiscard]] uint32_t* d_online_counts_layer(const Qwen4_35bWeights& w, int layer) noexcept {
    return w.moe().d_online_counts +
           (static_cast<size_t>(layer) * static_cast<size_t>(w.meta().config.moe.num_experts));
}

[[nodiscard]] const float* d_experts_scales_layer(const Qwen4_35bWeights& w, int layer) noexcept {
    return w.tensors().d_experts_scales +
           (static_cast<size_t>(layer) * static_cast<size_t>(w.meta().config.moe.num_experts) *
            kWarpMoeNvfp4GlobalScalesPerExpert);
}

[[nodiscard]] const uint8_t** d_stream_ptrs_bank(const Qwen4_35bWeights& w,
                                                 uint32_t bank) noexcept {
    return w.moe().d_stream_ptrs +
           (static_cast<size_t>(bank) * static_cast<size_t>(w.meta().config.moe.num_experts));
}

[[nodiscard]] kernels::CpuMoeLayerView cpu_layer_view(const Qwen4_35bWeights& w,
                                                      int layer) noexcept {
    const size_t scale_off = static_cast<size_t>(layer) *
                             static_cast<size_t>(w.meta().config.moe.num_experts) *
                             kWarpMoeNvfp4GlobalScalesPerExpert;
    return kernels::CpuMoeLayerView{
        .layout = w.meta().moe_blob_layout,
        .host_experts_base =
            w.moe().moe_arena ? w.moe().moe_arena->host_expert_ptr(static_cast<uint32_t>(layer), 0U)
                              : nullptr,
        .host_experts_scales = w.tensors().host_experts_scales.data() + scale_off,
    };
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

    ScopedExpertPoolStep(const ScopedExpertPoolStep&) = delete;
    ScopedExpertPoolStep& operator=(const ScopedExpertPoolStep&) = delete;
    ScopedExpertPoolStep(ScopedExpertPoolStep&&) = delete;
    ScopedExpertPoolStep& operator=(ScopedExpertPoolStep&&) = delete;

    void mark_completed() noexcept { completed = true; }
};

[[nodiscard]] warp_status_t
run_fp8_linear_bf16(core::PipelineARuntime& rt, const kernels::Fp8GemmCalibration& fp8_cal,
                    const __nv_bfloat16* x_bf16, const uint8_t* x_fp8_prequant,
                    const float* x_scale_prequant, const Fp8WeightView& w, __nv_bfloat16* out_bf16,
                    int64_t rows, uint8_t* d_act_fp8, float* d_act_scale, void* d_act_amax,
                    void* d_w8a16_scratch, size_t w8a16_scratch_bytes,
                    cudaStream_t stream) noexcept {
    const int sm_count = static_cast<int>(rt.prober_result().sm_count);
    const bool use_window = (x_bf16 != nullptr) && ((w.n % kernels::kFp8GemmRowAlign) == 0LL) &&
                            ((w.k % kernels::kFp8GemmKAlign) == 0LL) &&
                            (kernels::select_fp8_gemm_regime(fp8_cal, rows, w.n, w.k) ==
                             kernels::Fp8GemmRegime::DecodeW8A16);
    if (use_window) {
        return kernels::fp8_w8a16_window_gemm_bf16(x_bf16, w.codes, w.host_scale_inv, out_bf16,
                                                   rows, w.n, w.k, sm_count, d_w8a16_scratch,
                                                   w8a16_scratch_bytes, stream);
    }

    const uint8_t* act_codes = x_fp8_prequant;
    const float* act_scale = x_scale_prequant;
    if (act_codes == nullptr || act_scale == nullptr) {
        if (const warp_status_t q_st =
                kernels::act_fp8_bf16(x_bf16, d_act_fp8, d_act_scale, rows, w.k, d_act_amax,
                                      kernels::kActAmaxScratchBytes, stream);
            q_st != WARP_OK) {
            return q_st;
        }
        act_codes = d_act_fp8;
        act_scale = d_act_scale;
    }

    const CublasLtRegime regime = (rows <= 16LL) ? CublasLtRegime::Decode : CublasLtRegime::Prefill;
    const CublasLtAlgoKey key{
        .precision = CublasLtPrecision::FP8,
        .n = static_cast<uint64_t>(w.n),
        .k = static_cast<uint64_t>(w.k),
        .regime = regime,
        .output_dtype = CublasLtOutputDtype::BF16,
        .output_layout = CublasLtOutputLayout::RowMajor,
        .pointer_mode = CublasLtPointerMode::Host,
        .sm_count_target = rt.cublaslt_pipeline().sm_count_target(),
    };
    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(rows),
        .weight = reinterpret_cast<const std::byte*>(w.codes),
        .activation = reinterpret_cast<const std::byte*>(act_codes),
        .output = reinterpret_cast<std::byte*>(out_bf16),
        .residual = nullptr,
        .weight_scales = reinterpret_cast<const std::byte*>(w.d_scale_inv),
        .activation_scales = reinterpret_cast<const std::byte*>(act_scale),
        .alpha = 1.0F,
        .beta = 0.0F,
    };
    return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), key, ops, stream);
}

[[nodiscard]] bool should_prequant_fp8(const kernels::Fp8GemmCalibration& fp8_cal, int64_t rows,
                                       int64_t max_n, int64_t k) noexcept {
    return kernels::select_fp8_gemm_regime(fp8_cal, rows, max_n, k) ==
           kernels::Fp8GemmRegime::PrefillW8A8;
}

[[nodiscard]] size_t append_aligned(size_t& cursor, size_t bytes, size_t align = kScratchAlign) {
    const size_t aligned = static_cast<size_t>(round_up_u64(std::max<size_t>(1U, bytes), align));
    const size_t off = cursor;
    cursor += aligned;
    return off;
}

[[nodiscard]] speculative_dflash2::Dflash2TargetViews
make_dflash2_target_views(const Qwen4TargetViews& tv) noexcept {
    speculative_dflash2::Dflash2TargetViews out{};
    out.d_lm_head_fp8 = tv.d_lm_head_fp8;
    out.d_lm_head_scale_inv = tv.d_lm_head_scale_inv;
    out.d_embed_tokens_bf16 = tv.d_embed_tokens_bf16;
    out.embed_is_uva = tv.embed_is_uva;
    out.vocab_size = tv.vocab_size;
    out.hidden_size = tv.hidden_size;
    return out;
}

} // namespace

struct Qwen4_35bBackendOps {
    static void drain_pending_moe_gpu_timing(const Qwen4_35bBackend& self) noexcept {
        const int layers = self.pending_moe_timing_layers_;
        if (layers <= 0) {
            return;
        }
        const cudaEvent_t last_end = self.events_.ev_moe_end[static_cast<size_t>(layers - 1)];
        if (last_end != nullptr && cudaEventQuery(last_end) != cudaSuccess) {
            return;
        }
        for (int l = 0; l < layers; ++l) {
            const auto ul = static_cast<size_t>(l);
            if (self.events_.ev_moe_start[ul] == nullptr ||
                self.events_.ev_moe_end[ul] == nullptr) {
                continue;
            }
            float ms = 0.0F;
            if (cudaEventElapsedTime(&ms, self.events_.ev_moe_start[ul],
                                     self.events_.ev_moe_end[ul]) == cudaSuccess &&
                ms > 0.0F) {
                self.moe_gpu_time_us_ += static_cast<uint64_t>(ms * 1000.0F);
            }
        }
        self.pending_moe_timing_layers_ = 0;
    }

    static void destroy_events(Qwen4_35bBackend& self) noexcept {
        auto destroy_ev = [](cudaEvent_t& ev) noexcept {
            if (ev != nullptr) {
                (void)cudaEventDestroy(ev);
                ev = nullptr;
            }
        };
        destroy_ev(self.events_.ev_cold_worklist_ready);
        destroy_ev(self.events_.ev_stage2_ready);
        destroy_ev(self.events_.ev_rgb8_dma_done);
        for (cudaEvent_t& ev : self.events_.ev_bank_ready) {
            destroy_ev(ev);
        }
        for (cudaEvent_t& ev : self.events_.ev_bank_done) {
            destroy_ev(ev);
        }
        self.events_.bank_used = {false, false};
        for (cudaEvent_t& ev : self.events_.ev_moe_start) {
            destroy_ev(ev);
        }
        for (cudaEvent_t& ev : self.events_.ev_moe_end) {
            destroy_ev(ev);
        }
        self.events_.ev_moe_start.clear();
        self.events_.ev_moe_end.clear();
    }

    [[nodiscard]] static warp_status_t init_events(Qwen4_35bBackend& self) noexcept {
        const int num_layers = self.weights_->meta().config.text.num_hidden_layers;
        auto create_ev = [](cudaEvent_t& ev, unsigned int flags) noexcept -> warp_status_t {
            const cudaError_t err = cudaEventCreateWithFlags(&ev, flags);
            return (err == cudaSuccess) ? WARP_OK : cuda_to_warp(err);
        };
        if (const warp_status_t st =
                create_ev(self.events_.ev_cold_worklist_ready, cudaEventDisableTiming);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                create_ev(self.events_.ev_stage2_ready, cudaEventDisableTiming);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                create_ev(self.events_.ev_rgb8_dma_done, cudaEventDisableTiming);
            st != WARP_OK) {
            return st;
        }
        for (size_t b = 0U; b < 2U; ++b) {
            if (const warp_status_t st =
                    create_ev(self.events_.ev_bank_ready[b], cudaEventDisableTiming);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st =
                    create_ev(self.events_.ev_bank_done[b], cudaEventDisableTiming);
                st != WARP_OK) {
                return st;
            }
        }
        self.events_.ev_moe_start.assign(static_cast<size_t>(num_layers), nullptr);
        self.events_.ev_moe_end.assign(static_cast<size_t>(num_layers), nullptr);
        for (int l = 0; l < num_layers; ++l) {
            const auto ul = static_cast<size_t>(l);
            if (const warp_status_t st = create_ev(self.events_.ev_moe_start[ul], cudaEventDefault);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = create_ev(self.events_.ev_moe_end[ul], cudaEventDefault);
                st != WARP_OK) {
                return st;
            }
        }
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t init_snapshot_cache(Qwen4_35bBackend& self) {
        const Qwen4_35bConfig& cfg = self.weights_->meta().config;
        auto lay_res = compute_qwen4_snapshot_layout(cfg);
        if (!lay_res.ok()) {
            return WARP_ERR_INVALID_ARG;
        }
        uint32_t req_slots = 0U;
        uint64_t budget_bytes = 0ULL;
        if (self.limits_.enable_prefix_cache) {
            const int pool_slots = gdn::gdn_snapshot_pool_slots(self.limits_.max_batch);
            req_slots = static_cast<uint32_t>(pool_slots);
            budget_bytes = lay_res.value->total_payload_bytes * static_cast<uint64_t>(pool_slots);
        }
        const Qwen4SnapshotPoolConfig pool_cfg{
            .layout = *lay_res.value,
            .max_snapshot_slots = req_slots,
            .max_pinned_ram_budget_bytes = budget_bytes,
        };
        auto cache_res = Qwen4SnapshotCache::create(pool_cfg, &PinnedHostMemory::global());
        if (!cache_res.ok()) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        self.snapshot_cache_ = std::move(*cache_res.value);
        return WARP_OK;
    }

    [[nodiscard]] static size_t compute_step_meta_layout(Qwen4_35bBackend& self) noexcept {
        const auto num_gdn =
            static_cast<size_t>(self.weights_->meta().config.schedule.num_gdn_layers);
        const auto max_slices = static_cast<size_t>(std::max(1, self.limits_.max_decode_rows));
        const auto max_batch = static_cast<size_t>(std::max(1, self.limits_.max_batch));

        size_t cursor = 0U;
        self.step_plan_.max_slices = max_slices;
        self.step_plan_.off_gdn_state_ptrs =
            append_aligned(cursor, num_gdn * max_slices * sizeof(float*));
        self.step_plan_.off_gdn_conv_ptrs =
            append_aligned(cursor, num_gdn * max_slices * sizeof(float*));
        self.step_plan_.off_gdn_commit_ptrs =
            append_aligned(cursor, num_gdn * max_slices * sizeof(void*));
        self.step_plan_.off_ple_conv_ptrs =
            append_aligned(cursor, max_slices * sizeof(__nv_bfloat16*));
        self.step_plan_.off_ple_stage_ptrs =
            append_aligned(cursor, max_slices * sizeof(__nv_bfloat16*));
        self.step_plan_.off_cu_seqlens =
            append_aligned(cursor, (max_slices + 1U) * sizeof(int32_t));
        self.step_plan_.off_qsa_slot_ids = append_aligned(cursor, max_slices * sizeof(int32_t));
        // Commit replay staging: slot_ids[B] + accept_counts[B] + 3*num_gdn*B pointers.
        const size_t commit_bytes =
            (2U * max_batch * sizeof(int32_t)) + (3U * num_gdn * max_batch * sizeof(void*)) + 1024U;
        self.step_plan_.off_commit_meta = append_aligned(cursor, commit_bytes);
        return cursor;
    }

    [[nodiscard]] static warp_status_t init_host_ipc(Qwen4_35bBackend& self) {
        const Qwen4_35bConfig& cfg = self.weights_->meta().config;
        const auto max_rows = static_cast<size_t>(self.limits_.max_rows);
        const auto h = static_cast<size_t>(cfg.text.hidden_size);
        const auto num_experts = static_cast<size_t>(cfg.moe.num_experts);
        const size_t total_experts = static_cast<size_t>(cfg.text.num_hidden_layers) * num_experts;
        const size_t ple_heads =
            static_cast<size_t>(ple::ple_ngram_heads(self.weights_->meta().ple_cfg));
        const size_t step_meta_bytes = compute_step_meta_layout(self);
        self.scratch_.core.step_meta_bytes = step_meta_bytes;

        size_t cursor = 0U;
        const size_t off_worklist = append_aligned(cursor, sizeof(kernels::CpuColdWorklist));
        const size_t off_x_moe = append_aligned(
            cursor, static_cast<size_t>(kernels::kMoeMaxColdTokens) * h * sizeof(uint16_t));
        const size_t off_y_cpu = append_aligned(
            cursor, static_cast<size_t>(kernels::kMoeMaxColdTokens) * h * sizeof(float));
        const size_t off_counts = append_aligned(cursor, total_experts * sizeof(uint32_t));
        const size_t off_sptr0 = append_aligned(cursor, num_experts * sizeof(const uint8_t*));
        const size_t off_sptr1 = append_aligned(cursor, num_experts * sizeof(const uint8_t*));
        const size_t off_ple_sync = append_aligned(cursor, ple::kPlePinnedSyncFlagBytes, 4096U);
        const size_t off_ple_rows =
            append_aligned(cursor, max_rows * ple_heads * ple::kPleRowBytes, 4096U);
        const size_t off_toks = append_aligned(cursor, max_rows * sizeof(int32_t));
        const size_t off_r2s = append_aligned(cursor, max_rows * sizeof(int32_t));
        const size_t off_pos3d = append_aligned(cursor, 3U * max_rows * sizeof(int32_t));
        const size_t off_step_meta = append_aligned(cursor, step_meta_bytes);

        auto res = PinnedHostMemory::global().reserve_unregistered(cursor);
        if (!res.ok()) {
            return res.status;
        }
        if (auto pin = res.block->pin_with_cuda(HostRegisterMode::PortableMapped); !pin.ok()) {
            return WARP_ERR_CUDA;
        }
        std::memset(res.block->data(), 0, cursor);

        std::byte* const h_base = res.block->data();
        auto* const d_base = static_cast<std::byte*>(res.block->device_ptr());

        self.host_ipc_.pinned_buf = std::move(*res.block);
        self.host_ipc_.h_worklist_host =
            reinterpret_cast<kernels::CpuColdWorklist*>(h_base + off_worklist);
        self.host_ipc_.h_worklist_dev =
            reinterpret_cast<kernels::CpuColdWorklist*>(d_base + off_worklist);
        self.host_ipc_.h_x_moe_bf16_host = reinterpret_cast<uint16_t*>(h_base + off_x_moe);
        self.host_ipc_.h_y_cpu_f32_host = reinterpret_cast<float*>(h_base + off_y_cpu);
        self.host_ipc_.h_y_cpu_f32_dev = reinterpret_cast<float*>(d_base + off_y_cpu);
        self.host_ipc_.h_online_counts_pinned = reinterpret_cast<uint32_t*>(h_base + off_counts);
        self.host_ipc_.h_stream_ptrs_pinned[0] =
            reinterpret_cast<const uint8_t**>(h_base + off_sptr0);
        self.host_ipc_.h_stream_ptrs_pinned[1] =
            reinterpret_cast<const uint8_t**>(h_base + off_sptr1);
        self.host_ipc_.h_ple_sync_flag =
            reinterpret_cast<std::atomic<uint32_t>*>(h_base + off_ple_sync);
        self.host_ipc_.d_ple_sync_flag = reinterpret_cast<const uint32_t*>(d_base + off_ple_sync);
        self.host_ipc_.h_ple_packed_host = reinterpret_cast<uint8_t*>(h_base + off_ple_rows);
        self.host_ipc_.d_ple_packed_dev = reinterpret_cast<const uint8_t*>(d_base + off_ple_rows);
        self.host_ipc_.h_step_tokens = reinterpret_cast<int32_t*>(h_base + off_toks);
        self.host_ipc_.h_step_row_to_seq = reinterpret_cast<int32_t*>(h_base + off_r2s);
        self.host_ipc_.h_step_positions_3d = reinterpret_cast<int32_t*>(h_base + off_pos3d);
        self.host_ipc_.h_step_meta = h_base + off_step_meta;

        self.host_ipc_.h_ple_sync_flag->store(0U, std::memory_order_relaxed);
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t bind_transient_scratch(Qwen4_35bBackend& self) {
        const Qwen4_35bWeights::ModelMeta& meta = self.weights_->meta();
        const Qwen4_35bConfig& cfg = meta.config;
        ScratchArena& scratch = self.weights_->runtime().scratch_arena();
        const int sm_count = static_cast<int>(self.weights_->runtime().prober_result().sm_count);

        const auto max_rows = static_cast<size_t>(self.limits_.max_rows);
        const auto h = static_cast<size_t>(cfg.text.hidden_size);
        const auto hc_h = static_cast<size_t>(cfg.text.hc_count) * h;
        const auto gdn_qkv_dim =
            static_cast<size_t>(2 * cfg.gdn.linear_num_key_heads * cfg.gdn.linear_key_head_dim +
                                cfg.gdn.linear_num_value_heads * cfg.gdn.linear_value_head_dim);
        const auto gdn_v_dim =
            static_cast<size_t>(cfg.gdn.linear_num_value_heads * cfg.gdn.linear_value_head_dim);
        const auto qsa_q_dim =
            static_cast<size_t>(cfg.text.num_attention_heads * cfg.text.head_dim);
        const auto qsa_kv_dim =
            static_cast<size_t>(cfg.text.num_key_value_heads * cfg.text.head_dim);
        const auto idx_qk_dim = static_cast<size_t>(
            (cfg.qsa.indexer_n_heads + cfg.qsa.indexer_kv_heads) * cfg.qsa.indexer_head_dim);
        const auto shared_inter = static_cast<size_t>(cfg.moe.shared_expert_intermediate_size);

        const uint64_t transient_cap = scratch.transient_bytes();
        scratch.reset_all();

        auto& core = self.scratch_.core;
        auto& hc_ple = self.scratch_.hc_ple;
        auto& seq = self.scratch_.seq;
        auto& moe = self.scratch_.moe;

        // ---- Slab 0: Live across all 40 layers ----
        if (alloc_scratch_typed(scratch, max_rows * hc_h, core.d_streams) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * h, core.d_block_in) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * h, core.d_sublayer_out) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * static_cast<size_t>(cfg.text.hc_count),
                                core.d_inject_w) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * h, core.d_final_hidden) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * (cfg.text.rotary_dim / 2U), core.d_mrope_cos) !=
                WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * (cfg.text.rotary_dim / 2U), core.d_mrope_sin) !=
                WARP_OK ||
            alloc_scratch_typed(scratch, max_rows, core.d_logical_pos) != WARP_OK ||
            alloc_scratch_typed(scratch, 3U * max_rows, core.d_positions_3d) != WARP_OK ||
            alloc_scratch_typed(scratch, core.step_meta_bytes, core.d_step_meta) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        const uint64_t slab0_bytes = scratch.used_bytes();
        ScratchMark stage_base = scratch.mark();

        const int64_t win_m = std::min<int64_t>(
            static_cast<int64_t>(max_rows), std::max<int64_t>(1LL, meta.fp8_cal.m_switch - 1LL));

        // ---- Stage 1A: 4-HC & PLE ----
        hc::HcScratchPlan hc_plan{};
        ple::PleScratchPlan ple_plan{};
        if (hc::compute_hc_scratch_plan(meta.hc_cfg, static_cast<int64_t>(max_rows), false, hc_plan,
                                        /*with_quant_scratch=*/true) != WARP_OK ||
            ple::compute_ple_scratch_plan(meta.ple_cfg, static_cast<uint32_t>(max_rows),
                                          ple_plan) != WARP_OK) {
            return WARP_ERR_INVALID_ARG;
        }
        hc_ple.hc_scratch_bytes = hc_plan.total_bytes;
        hc_ple.ple_scratch_bytes = ple_plan.total_bytes;
        const auto ple_dim = static_cast<int64_t>(cfg.ple.ple_embed_dim);
        hc_ple.fp8_w8a16_scratch_bytes = std::max({
            kernels::fp8_w8a16_scratch_bytes(win_m, static_cast<int64_t>(hc_h), ple_dim, sm_count),
            kernels::fp8_w8a16_scratch_bytes(win_m, static_cast<int64_t>(h), ple_dim, sm_count),
            size_t{kScratchAlign},
        });
        const size_t hc_ple_union = std::max(hc_plan.total_bytes, ple_plan.total_bytes);
        std::byte* d_hc_ple_buf = nullptr;
        std::byte* d_hc_ple_w8a16 = nullptr;
        if (alloc_scratch_typed(scratch, hc_ple_union, d_hc_ple_buf) != WARP_OK ||
            alloc_scratch_typed(scratch, hc_ple.fp8_w8a16_scratch_bytes, d_hc_ple_w8a16) !=
                WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * hc_h, hc_ple.d_ple_delta) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        hc_ple.d_hc_scratch = d_hc_ple_buf;
        hc_ple.d_ple_scratch = d_hc_ple_buf;
        hc_ple.d_fp8_w8a16_scratch = d_hc_ple_w8a16;
        const uint64_t stage1_hc_ple_end = scratch.used_bytes();
        if (const warp_status_t st = scratch.reset(stage_base); st != WARP_OK) {
            return st;
        }
        stage_base = scratch.mark();

        // ---- Stage 1B: Sequence Mixer (Shared FP8 act quant + GDN / QSA union) ----
        seq.fp8_w8a16_scratch_bytes = std::max({
            kernels::fp8_w8a16_scratch_bytes(win_m, static_cast<int64_t>(gdn_qkv_dim),
                                             static_cast<int64_t>(h), sm_count),
            kernels::fp8_w8a16_scratch_bytes(win_m, static_cast<int64_t>(gdn_v_dim),
                                             static_cast<int64_t>(h), sm_count),
            kernels::fp8_w8a16_scratch_bytes(win_m, static_cast<int64_t>(h),
                                             static_cast<int64_t>(gdn_v_dim), sm_count),
            kernels::fp8_w8a16_scratch_bytes(win_m, static_cast<int64_t>(2U * qsa_q_dim),
                                             static_cast<int64_t>(h), sm_count),
            kernels::fp8_w8a16_scratch_bytes(win_m, static_cast<int64_t>(qsa_kv_dim),
                                             static_cast<int64_t>(h), sm_count),
            kernels::fp8_w8a16_scratch_bytes(win_m, static_cast<int64_t>(idx_qk_dim),
                                             static_cast<int64_t>(h), sm_count),
            kernels::fp8_w8a16_scratch_bytes(win_m, static_cast<int64_t>(h),
                                             static_cast<int64_t>(qsa_q_dim), sm_count),
            size_t{kScratchAlign},
        });
        std::byte* d_seq_w8a16 = nullptr;
        std::byte* d_seq_amax = nullptr;
        if (alloc_scratch_typed(scratch, max_rows * std::max(gdn_v_dim, qsa_q_dim),
                                seq.d_act_fp8) != WARP_OK ||
            alloc_scratch_typed(scratch, 64U, seq.d_act_scale) != WARP_OK ||
            alloc_scratch_typed(scratch, kernels::kActAmaxScratchBytes, d_seq_amax) != WARP_OK ||
            alloc_scratch_typed(scratch, seq.fp8_w8a16_scratch_bytes, d_seq_w8a16) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        seq.d_act_amax = d_seq_amax;
        seq.d_fp8_w8a16_scratch = d_seq_w8a16;
        const ScratchMark seq_sub_base = scratch.mark();

        // GDN sub-stage (cover both mutating and transient_mode=true non-mutating scratch).
        seq.gdn_scratch_bytes = std::max({
            size_t{kScratchAlign},
            gdn::gdn_prefill_scratch_bytes(meta.gdn_cfg, static_cast<int>(max_rows), 1, false),
            gdn::gdn_prefill_scratch_bytes(meta.gdn_cfg, static_cast<int>(max_rows), 1, true),
        });
        std::byte* d_gdn_sc = nullptr;
        if (alloc_scratch_typed(scratch, max_rows * gdn_qkv_dim, seq.d_gdn_qkv) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * gdn_v_dim, seq.d_gdn_z) != WARP_OK ||
            alloc_scratch_typed(scratch,
                                max_rows * static_cast<size_t>(cfg.gdn.linear_num_value_heads),
                                seq.d_gdn_a) != WARP_OK ||
            alloc_scratch_typed(scratch,
                                max_rows * static_cast<size_t>(cfg.gdn.linear_num_value_heads),
                                seq.d_gdn_b) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * gdn_v_dim, seq.d_gdn_out) != WARP_OK ||
            alloc_scratch_typed(scratch, seq.gdn_scratch_bytes, d_gdn_sc) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        seq.d_gdn_scratch = d_gdn_sc;
        const uint64_t stage1_gdn_end = scratch.used_bytes();
        if (const warp_status_t st = scratch.reset(seq_sub_base); st != WARP_OK) {
            return st;
        }

        // QSA sub-stage (overlays GDN; includes scratch tail buffer for !mutate_state runs).
        const uint32_t qsa_ctx =
            static_cast<uint32_t>(std::max(self.limits_.max_context_tokens, self.limits_.max_rows));
        seq.qsa_scratch_bytes = std::max<size_t>(
            kScratchAlign,
            qsa::compute_qsa_scratch_bytes(meta.qsa_cfg, static_cast<uint32_t>(max_rows), qsa_ctx,
                                           static_cast<uint32_t>(std::max(1, sm_count))));
        seq.qsa_tail_scratch_bytes =
            static_cast<size_t>(self.limits_.max_batch) * meta.qsa_tail_layout.bytes_per_slot_layer;
        std::byte* d_qsa_sc = nullptr;
        std::byte* d_qsa_tail_sc = nullptr;
        if (alloc_scratch_typed(scratch, max_rows * 2U * qsa_q_dim, seq.d_qsa_q_proj) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * qsa_kv_dim, seq.d_qsa_k_proj) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * qsa_kv_dim, seq.d_qsa_v_proj) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * idx_qk_dim, seq.d_qsa_idx_qk) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * qsa_q_dim, seq.d_qsa_q_rot) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * qsa_q_dim, seq.d_qsa_attn_out) != WARP_OK ||
            alloc_scratch_typed(scratch, seq.qsa_scratch_bytes, d_qsa_sc) != WARP_OK ||
            alloc_scratch_typed(scratch, seq.qsa_tail_scratch_bytes, d_qsa_tail_sc) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        seq.d_qsa_scratch = d_qsa_sc;
        seq.d_qsa_tail_scratch = d_qsa_tail_sc;
        const uint64_t stage1_qsa_end = scratch.used_bytes();
        if (const warp_status_t st = scratch.reset(stage_base); st != WARP_OK) {
            return st;
        }
        stage_base = scratch.mark();

        // ---- Stage 2: MoE + Gated Shared Expert ----
        // Dispatch scratch is non-monotonic in m when intermediate rows hit HybridSplit; take the
        // max over all 1..max_rows (matching gemma4_26b_runner.cu).
        size_t max_router_bytes = 0U;
        size_t max_dispatch_bytes = 0U;
        for (int64_t pm = 1LL; pm <= static_cast<int64_t>(max_rows); ++pm) {
            const kernels::MoeRouterScratchLayout rl =
                kernels::moe_router_scratch_layout(pm, meta.moe_geom, true);
            const kernels::MoeNvfp4DispatchScratchLayout dl =
                kernels::moe_nvfp4_dispatch_scratch_layout(pm, meta.moe_geom, meta.moe_cal);
            if (rl.total_bytes == 0U || dl.total_bytes == 0U) {
                return WARP_ERR_INVALID_ARG;
            }
            max_router_bytes = std::max(max_router_bytes, rl.total_bytes);
            max_dispatch_bytes = std::max(max_dispatch_bytes, dl.total_bytes);
        }
        moe.router_scratch_bytes = max_router_bytes;
        moe.moe_dispatch_scratch_bytes = max_dispatch_bytes;
        moe.fp8_w8a16_scratch_bytes = std::max({
            kernels::fp8_w8a16_scratch_bytes(win_m, static_cast<int64_t>(2U * shared_inter),
                                             static_cast<int64_t>(h), sm_count),
            kernels::fp8_w8a16_scratch_bytes(win_m, static_cast<int64_t>(h),
                                             static_cast<int64_t>(shared_inter), sm_count),
            size_t{kScratchAlign},
        });
        std::byte* d_moe_w8a16 = nullptr;
        std::byte* d_moe_amax = nullptr;
        if (alloc_scratch_typed(scratch,
                                max_rows * static_cast<size_t>(cfg.moe.num_experts_per_tok),
                                moe.d_topk_indices) != WARP_OK ||
            alloc_scratch_typed(scratch,
                                max_rows * static_cast<size_t>(cfg.moe.num_experts_per_tok),
                                moe.d_topk_weights) != WARP_OK ||
            alloc_scratch_typed(scratch, moe.router_scratch_bytes, moe.d_router_scratch) !=
                WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * 2U * shared_inter, moe.d_shared_gate_up) !=
                WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * shared_inter, moe.d_shared_mid) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * h, moe.d_shared_out) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * h, moe.d_moe_routed_bf16) != WARP_OK ||
            alloc_scratch_typed(scratch,
                                static_cast<size_t>(std::max(1, self.limits_.max_decode_rows)) * h,
                                moe.d_moe_accum_f32) != WARP_OK ||
            alloc_scratch_typed(scratch, max_rows * h, moe.d_act_fp8) != WARP_OK ||
            alloc_scratch_typed(scratch, 64U, moe.d_act_scale) != WARP_OK ||
            alloc_scratch_typed(scratch, kernels::kActAmaxScratchBytes, d_moe_amax) != WARP_OK ||
            alloc_scratch_typed(scratch, moe.fp8_w8a16_scratch_bytes, d_moe_w8a16) != WARP_OK ||
            alloc_scratch_typed(scratch, moe.moe_dispatch_scratch_bytes,
                                moe.d_moe_dispatch_scratch) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        moe.d_act_amax = d_moe_amax;
        moe.d_fp8_w8a16_scratch = d_moe_w8a16;

        uint32_t batch_slots = 0U;
        if (self.weights_->moe().is_hybrid_elastic) {
            const uint64_t blob_stride = meta.moe_blob_layout.blob_stride_bytes;
            const uint64_t used_now = scratch.used_bytes();
            const uint64_t avail_for_banks = (transient_cap > used_now + kMinStageMarginBytes)
                                                 ? (transient_cap - used_now - kMinStageMarginBytes)
                                                 : 0ULL;
            const uint64_t max_pairs = avail_for_banks / (2ULL * blob_stride);
            batch_slots = static_cast<uint32_t>(
                std::min<uint64_t>(max_pairs, static_cast<uint64_t>(cfg.moe.num_experts)));
            batch_slots = std::max<uint32_t>(1U, std::min<uint32_t>(batch_slots, 32U));
            const size_t bank_bytes = static_cast<size_t>(2ULL * batch_slots * blob_stride);
            auto stream_sl = scratch.alloc(bank_bytes, kScratchAlign);
            if (!stream_sl.ok()) {
                return stream_sl.status;
            }
            auto coord_res = MoePrefillStreamCoordinator::create(
                stream_sl.value->va, stream_sl.value->size_bytes, blob_stride, batch_slots);
            if (!coord_res.ok()) {
                return coord_res.status;
            }
            moe.prefill_stream_coord = *coord_res.value;
        } else {
            moe.prefill_stream_coord = MoePrefillStreamCoordinator{};
        }
        const uint64_t stage2_moe_end = scratch.used_bytes();
        if (const warp_status_t st = scratch.reset(stage_base); st != WARP_OK) {
            return st;
        }
        stage_base = scratch.mark();

        // ---- Stage 3: lm_head & Sampling ----
        std::byte* d_lm_amax = nullptr;
        if (alloc_scratch_typed(scratch,
                                static_cast<size_t>(self.limits_.max_logits_rows) *
                                    static_cast<size_t>(cfg.vocab.vocab_size),
                                core.d_decode_logits) != WARP_OK ||
            alloc_scratch_typed(scratch, static_cast<size_t>(self.limits_.max_logits_rows) * h,
                                core.d_lm_act_fp8) != WARP_OK ||
            alloc_scratch_typed(scratch, 64U, core.d_lm_act_scale) != WARP_OK ||
            alloc_scratch_typed(scratch, kernels::kActAmaxScratchBytes, d_lm_amax) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        core.d_lm_act_amax = d_lm_amax;
        const uint64_t stage3_lm_head_end = scratch.used_bytes();

        const uint64_t peak_bytes = std::max({stage1_hc_ple_end, stage1_gdn_end, stage1_qsa_end,
                                              stage2_moe_end, stage3_lm_head_end});
        if (peak_bytes > transient_cap) {
            return WARP_ERR_OUT_OF_MEMORY;
        }

        self.scratch_budget_ = Qwen4_35bScratchBudget{
            .transient_capacity_bytes = transient_cap,
            .slab0_bytes = slab0_bytes,
            .stage1_hc_ple_end_bytes = stage1_hc_ple_end,
            .stage1_gdn_end_bytes = stage1_gdn_end,
            .stage1_qsa_end_bytes = stage1_qsa_end,
            .stage2_moe_end_bytes = stage2_moe_end,
            .stage3_lm_head_end_bytes = stage3_lm_head_end,
            .peak_bytes = peak_bytes,
            .remaining_margin_bytes = transient_cap - peak_bytes,
            .prefill_stream_batch_slots = batch_slots,
        };
        return WARP_OK;
    }

    // ---- Step Plan & Async PLE Prefetch ----

    [[nodiscard]] static warp_status_t submit_ple_prefetch(Qwen4_35bBackend& self,
                                                           size_t num_row_ids) noexcept {
        auto& ple_back = self.weights_->ple_backing();
        if (ple_back.placement == ple::PlePlacement::HostRam) {
            self.step_plan_.ple_wait_sync = false;
            return ple_back.host_table.fetch_rows(self.step_plan_.ple_row_ids.data(), num_row_ids,
                                                  self.host_ipc_.h_ple_packed_host, nullptr, 0U);
        }

        self.ple_sync_seq_ = (self.ple_sync_seq_ % ple::kPleSyncSeqMask) + 1U;
        self.step_plan_.ple_wait_sync = true;
        self.step_plan_.ple_expected_seq = self.ple_sync_seq_;
        return ple_back.io_worker.submit_async(
            std::span<const uint64_t>(self.step_plan_.ple_row_ids.data(), num_row_ids),
            self.host_ipc_.h_ple_packed_host, self.host_ipc_.h_ple_sync_flag, self.ple_sync_seq_);
    }

    [[nodiscard]] static warp_status_t
    prepare_prefill_step_plan(Qwen4_35bBackend& self, const scheduler::PrefillRunArgs& args,
                              cudaStream_t stream) {
        const Qwen4_35bConfig& cfg = self.weights_->meta().config;
        const int slot = args.seq_id;
        if (slot < 0 || slot >= self.limits_.max_batch || args.chunk_len <= 0 ||
            args.chunk_len > self.limits_.max_rows) {
            return WARP_ERR_INVALID_ARG;
        }
        const auto rows = static_cast<size_t>(args.chunk_len);

        // Read chunk token_ids on host for PLE n-gram hashing.
        if (const cudaError_t err =
                cudaMemcpyAsync(self.host_ipc_.h_step_tokens, args.d_token_ids,
                                rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }

        self.step_plan_.is_prefill = true;
        self.step_plan_.active_rows = args.chunk_len;
        self.step_plan_.prefill_slot = slot;
        self.step_plan_.prefill_q_offset = args.q_offset;
        self.step_plan_.prefill_kv_len_after = args.kv_len_after;
        self.step_plan_.mrope_ready = false;
        self.step_plan_.mrope_is_3d = false;
        self.step_plan_.decode_slices.clear();

        // Hash raw prompt tokens (keeping <|image_pad|> = 248056 intact for PLE!).
        const size_t ple_heads =
            static_cast<size_t>(ple::ple_ngram_heads(self.weights_->meta().ple_cfg));
        self.step_plan_.token_ids_i64.resize(rows);
        for (size_t i = 0U; i < rows; ++i) {
            self.step_plan_.token_ids_i64[i] =
                static_cast<int64_t>(self.host_ipc_.h_step_tokens[i]);
        }
        self.step_plan_.ple_row_ids.resize(rows * ple_heads);

        auto& slot_st = self.slot_states_[static_cast<size_t>(slot)];
        ple::PleNGramSlotState next_state = slot_st.ple_ngram_state;
        if (const warp_status_t st = self.weights_->ple_backing().hasher.hash_tokens(
                self.step_plan_.token_ids_i64.data(), rows, slot_st.ple_ngram_state,
                self.step_plan_.ple_row_ids.data(), args.mutate_state ? &next_state : nullptr);
            st != WARP_OK) {
            return st;
        }
        if (args.mutate_state) {
            slot_st.ple_ngram_state = next_state;
            slot_st.kv_len = args.kv_len_after;
            slot_st.dirty = true;
            self.ple_trackers_[static_cast<size_t>(slot)].restore(next_state);
        }

        // Launch PLE NVMe/RAM prefetch BEFORE Layer 0!
        if (const warp_status_t st = submit_ple_prefetch(self, rows * ple_heads); st != WARP_OK) {
            return st;
        }

        // Stage PLE conv slot pointer + QSA slot ID into d_step_meta.
        std::byte* const hm = self.host_ipc_.h_step_meta;
        auto** ple_conv_ptrs =
            reinterpret_cast<__nv_bfloat16**>(hm + self.step_plan_.off_ple_conv_ptrs);
        auto* qsa_slot_ids = reinterpret_cast<int32_t*>(hm + self.step_plan_.off_qsa_slot_ids);
        ple_conv_ptrs[0] = self.weights_->ple_conv_slot_ptr(static_cast<size_t>(slot));
        qsa_slot_ids[0] = slot;

        if (const cudaError_t err =
                cudaMemcpyAsync(self.scratch_.core.d_step_meta, hm, self.step_plan_.off_commit_meta,
                                cudaMemcpyHostToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }

        // Prepare 3D M-RoPE positions if multimodal and caller did not pass d_positions_3d.
        if (args.mrope.d_positions_3d != nullptr) {
            self.step_plan_.mrope_is_3d = true;
        } else if (self.active_media_request_id_.has_value() &&
                   *self.active_media_request_id_ == args.request_id &&
                   !self.active_image_grids_.empty()) {
            int32_t max_end = args.q_offset + args.chunk_len;
            int32_t prior_grids_delta = 0;
            for (const Qwen4ImageGrid& g : self.active_image_grids_) {
                max_end = std::max(max_end, g.token_offset + g.token_count);
                if (g.token_offset + g.token_count <= args.q_offset) {
                    const int32_t llm_h = g.grid_h / g.spatial_merge_size;
                    const int32_t llm_w = g.grid_w / g.spatial_merge_size;
                    prior_grids_delta += std::max({g.grid_t, llm_h, llm_w}) - g.token_count;
                }
            }
            const int32_t cached_delta = args.mrope.position_delta - prior_grids_delta;
            std::span<int32_t> out_3d(self.host_ipc_.h_step_positions_3d, 3U * rows);
            if (const warp_status_t st = build_prefill_chunk_positions_3d(
                    max_end, self.active_image_grids_, args.q_offset, args.chunk_len, out_3d,
                    nullptr);
                st != WARP_OK) {
                return st;
            }
            if (cached_delta != 0) {
                for (int32_t& v : out_3d) {
                    v += cached_delta;
                }
            }
            if (const cudaError_t err =
                    cudaMemcpyAsync(self.scratch_.core.d_positions_3d, out_3d.data(),
                                    3U * rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            self.step_plan_.mrope_is_3d = true;
        }

        // Fill 1D logical KV positions [q_offset .. q_offset + chunk_len).
        if (const warp_status_t st = qwen4_fill_prefill_logical_pos(
                self.scratch_.core.d_logical_pos, args.q_offset, args.chunk_len, stream);
            st != WARP_OK) {
            return st;
        }

        // Gather embeddings (VRAM or pinned UVA).
        __nv_bfloat16* const d_embed = self.scratch_.core.d_block_in;
        if (const warp_status_t st = qwen4_embed_gather_bf16(
                self.weights_->tensors().embed_table_dev, args.d_token_ids, d_embed, args.chunk_len,
                cfg.text.hidden_size, cfg.vocab.vocab_size, stream);
            st != WARP_OK) {
            return st;
        }

        // Scatter multimodal vision embeddings into d_embed BEFORE hc_init_streams.
        if (self.active_media_request_id_.has_value() &&
            *self.active_media_request_id_ == args.request_id &&
            !self.encoded_media_scatters_.empty()) {
            const auto* d_vis = reinterpret_cast<const __nv_bfloat16*>(
                self.weights_->arenas().vision_embed_arena.base_va());
            for (const scheduler::EncodedMediaScatter& sc : self.encoded_media_scatters_) {
                if (const warp_status_t st = qwen4_scatter_vision_embeds_bf16(
                        d_vis, d_embed, sc.token_offset, sc.token_count, sc.embed_row_offset,
                        args.q_offset, args.chunk_len, cfg.text.hidden_size, stream);
                    st != WARP_OK) {
                    return st;
                }
            }
        }

        return hc::hc_init_streams(d_embed, self.scratch_.core.d_streams, args.chunk_len,
                                   self.weights_->meta().hc_cfg, stream);
    }

    [[nodiscard]] static warp_status_t
    prepare_decode_step_plan(Qwen4_35bBackend& self, const scheduler::DecodeRunArgs& args,
                             cudaStream_t stream) {
        const Qwen4_35bConfig& cfg = self.weights_->meta().config;
        if (args.total_rows <= 0 || args.total_rows > self.limits_.max_decode_rows) {
            return WARP_ERR_INVALID_ARG;
        }
        const auto rows = static_cast<size_t>(args.total_rows);
        if (const cudaError_t err =
                cudaMemcpyAsync(self.host_ipc_.h_step_tokens, args.d_token_ids,
                                rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (args.d_row_to_seq != nullptr) {
            if (const cudaError_t err =
                    cudaMemcpyAsync(self.host_ipc_.h_step_row_to_seq, args.d_row_to_seq,
                                    rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }

        self.step_plan_.is_prefill = false;
        self.step_plan_.mrope_ready = false;
        self.step_plan_.mrope_is_3d = false;
        self.step_plan_.decode_slices.clear();

        // Group contiguous active rows by slot_idx (skipping dummy padded rows with seq < 0).
        int active_rows = 0;
        for (int r = 0; r < args.total_rows; ++r) {
            const int seq =
                (args.d_row_to_seq != nullptr) ? self.host_ipc_.h_step_row_to_seq[r] : 0;
            const int32_t tok = self.host_ipc_.h_step_tokens[r];
            if (seq < 0 || tok < 0) {
                break;
            }
            if (seq >= self.limits_.max_batch) {
                return WARP_ERR_INVALID_ARG;
            }
            if (self.step_plan_.decode_slices.empty() ||
                self.step_plan_.decode_slices.back().slot_idx != seq) {
                self.step_plan_.decode_slices.push_back(Qwen4_35bBackend::ActiveDecodeSlice{
                    .slot_idx = seq,
                    .row_start = r,
                    .row_count = 1,
                });
            } else {
                ++self.step_plan_.decode_slices.back().row_count;
            }
            active_rows = r + 1;
        }
        self.step_plan_.active_rows = active_rows;
        if (active_rows <= 0) {
            return WARP_OK;
        }

        // Hash active tokens per slot & launch PLE prefetch BEFORE Layer 0.
        const size_t ple_heads =
            static_cast<size_t>(ple::ple_ngram_heads(self.weights_->meta().ple_cfg));
        self.step_plan_.ple_row_ids.resize(static_cast<size_t>(active_rows) * ple_heads);
        self.step_plan_.token_ids_i64.resize(static_cast<size_t>(active_rows));
        for (int r = 0; r < active_rows; ++r) {
            self.step_plan_.token_ids_i64[static_cast<size_t>(r)] =
                static_cast<int64_t>(self.host_ipc_.h_step_tokens[r]);
        }

        const auto& hasher = self.weights_->ple_backing().hasher;
        for (const auto& sl : self.step_plan_.decode_slices) {
            const auto u_slot = static_cast<size_t>(sl.slot_idx);
            const auto u_start = static_cast<size_t>(sl.row_start);
            const auto u_cnt = static_cast<size_t>(sl.row_count);
            uint64_t* const out_rows = self.step_plan_.ple_row_ids.data() + (u_start * ple_heads);
            const int64_t* const toks = self.step_plan_.token_ids_i64.data() + u_start;

            if (args.is_speculative_verify) {
                if (const warp_status_t st = self.ple_trackers_[u_slot].hash_verify_window(
                        hasher, std::span<const int64_t>(toks, u_cnt),
                        std::span<uint64_t>(out_rows, u_cnt * ple_heads));
                    st != WARP_OK) {
                    return st;
                }
            } else if (args.mutate_state) {
                ple::PleNGramSlotState next_st = self.slot_states_[u_slot].ple_ngram_state;
                if (const warp_status_t st = hasher.hash_tokens(
                        toks, u_cnt, self.slot_states_[u_slot].ple_ngram_state, out_rows, &next_st);
                    st != WARP_OK) {
                    return st;
                }
                self.slot_states_[u_slot].ple_ngram_state = next_st;
                self.slot_states_[u_slot].dirty = true;
                self.ple_trackers_[u_slot].restore(next_st);
            } else {
                if (const warp_status_t st = hasher.hash_tokens(
                        toks, u_cnt, self.slot_states_[u_slot].ple_ngram_state, out_rows, nullptr);
                    st != WARP_OK) {
                    return st;
                }
            }
        }

        if (const warp_status_t st =
                submit_ple_prefetch(self, static_cast<size_t>(active_rows) * ple_heads);
            st != WARP_OK) {
            return st;
        }

        // Populate per-slice device pointer tables (GDN state/conv/commit, PLE conv/stage, QSA).
        std::byte* const hm = self.host_ipc_.h_step_meta;
        const size_t num_slices = self.step_plan_.decode_slices.size();
        const size_t max_slices = self.step_plan_.max_slices;
        const int num_gdn = cfg.schedule.num_gdn_layers;
        const gdn::GdnStatePool& gdn_pool = self.weights_->recurrent().gdn_pool;

        auto** gdn_s = reinterpret_cast<float**>(hm + self.step_plan_.off_gdn_state_ptrs);
        auto** gdn_c = reinterpret_cast<float**>(hm + self.step_plan_.off_gdn_conv_ptrs);
        auto** gdn_cm = reinterpret_cast<void**>(hm + self.step_plan_.off_gdn_commit_ptrs);
        auto** ple_c = reinterpret_cast<__nv_bfloat16**>(hm + self.step_plan_.off_ple_conv_ptrs);
        auto** ple_st = reinterpret_cast<__nv_bfloat16**>(hm + self.step_plan_.off_ple_stage_ptrs);
        auto* cu_seq = reinterpret_cast<int32_t*>(hm + self.step_plan_.off_cu_seqlens);
        auto* qsa_slots = reinterpret_cast<int32_t*>(hm + self.step_plan_.off_qsa_slot_ids);

        cu_seq[0] = 0;
        for (size_t i = 0U; i < num_slices; ++i) {
            const int slot = self.step_plan_.decode_slices[i].slot_idx;
            ple_c[i] = self.weights_->ple_conv_slot_ptr(static_cast<size_t>(slot));
            ple_st[i] = self.weights_->ple_stage_slot_ptr(static_cast<size_t>(slot));
            cu_seq[i + 1U] = self.step_plan_.decode_slices[i].row_start +
                             self.step_plan_.decode_slices[i].row_count;
            qsa_slots[i] = slot;

            const bool has_spec = self.weights_->recurrent().max_spec_steps > 0U;
            for (int gl = 0; gl < num_gdn; ++gl) {
                const size_t idx = (static_cast<size_t>(gl) * max_slices) + i;
                auto sva = gdn_pool.slot_state_va(slot, gl);
                auto cva = gdn_pool.slot_conv_va(slot, gl);
                if (!sva.ok() || !cva.ok()) {
                    return WARP_ERR_INTERNAL;
                }
                gdn_s[idx] = reinterpret_cast<float*>(static_cast<uintptr_t>(*sva.value));
                gdn_c[idx] = reinterpret_cast<float*>(static_cast<uintptr_t>(*cva.value));
                if (has_spec) {
                    auto cmva = gdn_pool.commit_row_va(slot, 0, gl);
                    if (!cmva.ok()) {
                        return WARP_ERR_INTERNAL;
                    }
                    gdn_cm[idx] = reinterpret_cast<void*>(static_cast<uintptr_t>(*cmva.value));
                } else {
                    gdn_cm[idx] = nullptr;
                }
            }
        }

        if (const cudaError_t err =
                cudaMemcpyAsync(self.scratch_.core.d_step_meta, hm, self.step_plan_.off_commit_meta,
                                cudaMemcpyHostToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }

        // Compute 1D logical KV positions from args.d_kv_lens (distinct from 1D M-RoPE positions!).
        if (args.d_kv_lens != nullptr) {
            if (const warp_status_t st = qwen4_compute_decode_logical_pos(
                    args.d_kv_lens, self.scratch_.core.d_logical_pos, active_rows, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const cudaError_t err =
                    cudaMemcpyAsync(self.scratch_.core.d_logical_pos, args.d_positions,
                                    static_cast<size_t>(active_rows) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }

        // Gather embeddings (VRAM or pinned UVA) into d_block_in -> hc_init_streams into d_streams.
        __nv_bfloat16* const d_embed = self.scratch_.core.d_block_in;
        if (const warp_status_t st = qwen4_embed_gather_bf16(
                self.weights_->tensors().embed_table_dev, args.d_token_ids, d_embed, active_rows,
                cfg.text.hidden_size, cfg.vocab.vocab_size, stream);
            st != WARP_OK) {
            return st;
        }

        return hc::hc_init_streams(d_embed, self.scratch_.core.d_streams, active_rows,
                                   self.weights_->meta().hc_cfg, stream);
    }

    // ---- Sublayer Execution Helpers ----

    [[nodiscard]] static warp_status_t
    ensure_mrope_computed(Qwen4_35bBackend& self, const int32_t* d_positions,
                          const int32_t* d_positions_3d, int rows, cudaStream_t stream) noexcept {
        if (self.step_plan_.mrope_ready) {
            return WARP_OK;
        }
        const int32_t* pos_ptr = d_positions;
        bool is_3d = false;
        if (self.step_plan_.mrope_is_3d) {
            pos_ptr =
                (d_positions_3d != nullptr) ? d_positions_3d : self.scratch_.core.d_positions_3d;
            is_3d = true;
        }
        const qsa::QsaMropeParams mp{
            .d_positions = pos_ptr,
            .d_inv_freq = self.weights_->tensors().d_qsa_inv_freq,
            .cos_out = self.scratch_.core.d_mrope_cos,
            .sin_out = self.scratch_.core.d_mrope_sin,
            .total_tokens = rows,
            .positions_are_3d = is_3d,
            .cfg = self.weights_->meta().qsa_cfg,
        };
        const warp_status_t st = qsa::qsa_mrope_compute(mp, stream);
        if (st == WARP_OK) {
            self.step_plan_.mrope_ready = true;
        }
        return st;
    }

    [[nodiscard]] static warp_status_t run_ple_sublayer(Qwen4_35bBackend& self, int layer_idx,
                                                        int rows, bool mutate_state,
                                                        bool is_spec_verify, cudaStream_t stream) {
        const Qwen4_35bWeights::ModelMeta& meta = self.weights_->meta();
        const Qwen4LayerWeights& lw =
            self.weights_->tensors().layers[static_cast<size_t>(layer_idx)];
        auto& rt = self.weights_->runtime();

        if (self.step_plan_.ple_wait_sync) {
            const ple::PleSyncWaitParams wp{
                .d_pinned_sync_flag = self.host_ipc_.d_ple_sync_flag,
                .expected_seq = self.step_plan_.ple_expected_seq,
                .d_abort_observed = nullptr,
            };
            if (const warp_status_t st = ple::ple_wait_pinned_flag(wp, stream); st != WARP_OK) {
                return st;
            }
            self.step_plan_.ple_wait_sync = false;
        }

        const bool trace_ple =
            (self.qwen_trace_hooks_ != nullptr && self.qwen_trace_hooks_->on_ple_out != nullptr);
        std::byte* const dm = self.scratch_.core.d_step_meta;
        const auto* d_ple_conv_ptrs =
            reinterpret_cast<__nv_bfloat16* const*>(dm + self.step_plan_.off_ple_conv_ptrs);
        const auto* d_ple_stage_ptrs =
            reinterpret_cast<__nv_bfloat16* const*>(dm + self.step_plan_.off_ple_stage_ptrs);
        const auto* d_cu_seqlens =
            reinterpret_cast<const int32_t*>(dm + self.step_plan_.off_cu_seqlens);

        // For decode / spec-verify / small chunks (rows < fp8_cal.m_switch), pre-compute PLE
        // IQ4_NL dequant + W8A16 key_proj/value_proj so PLE has zero cross-token per-tensor FP8
        // activation coupling; larger prefill chunks use cuBLASLt W8A8 inside ple_layer_forward.
        const bool use_ple_w8a16 = (static_cast<int64_t>(rows) < meta.fp8_cal.m_switch);
        const __nv_bfloat16* d_key_proj_pre = nullptr;
        const __nv_bfloat16* d_val_proj_pre = nullptr;
        if (use_ple_w8a16) {
            ple::PleScratchPlan ple_plan{};
            if (const warp_status_t st = ple::compute_ple_scratch_plan(
                    meta.ple_cfg, static_cast<uint32_t>(rows), ple_plan);
                st != WARP_OK) {
                return st;
            }
            if (ple_plan.total_bytes > self.scratch_.hc_ple.ple_scratch_bytes) {
                return WARP_ERR_OUT_OF_MEMORY;
            }
            auto* const ple_sc_base = static_cast<std::byte*>(self.scratch_.hc_ple.d_ple_scratch);
            auto* const d_ple_emb =
                reinterpret_cast<__nv_bfloat16*>(ple_sc_base + ple_plan.ple_embeddings_offset);
            auto* const d_key_proj =
                reinterpret_cast<__nv_bfloat16*>(ple_sc_base + ple_plan.key_proj_offset);
            auto* const d_val_proj =
                reinterpret_cast<__nv_bfloat16*>(ple_sc_base + ple_plan.value_proj_offset);
            const uint32_t dequant_rows =
                static_cast<uint32_t>(rows) * ple::ple_ngram_heads(meta.ple_cfg);
            if (const warp_status_t st = ple::ple_dequant_iq4_nl_row(
                    ple::PleDequantParams{
                        .d_packed_rows = self.host_ipc_.d_ple_packed_dev,
                        .d_out_bf16 = d_ple_emb,
                        .num_rows = dequant_rows,
                    },
                    stream);
                st != WARP_OK) {
                return st;
            }
            const int sm_count = static_cast<int>(rt.prober_result().sm_count);
            if (const warp_status_t st = kernels::fp8_w8a16_window_gemm_bf16(
                    d_ple_emb, lw.ple.key_proj.codes, lw.ple.key_proj.host_scale_inv, d_key_proj,
                    static_cast<int64_t>(rows), lw.ple.key_proj.n, lw.ple.key_proj.k, sm_count,
                    self.scratch_.hc_ple.d_fp8_w8a16_scratch,
                    self.scratch_.hc_ple.fp8_w8a16_scratch_bytes, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::fp8_w8a16_window_gemm_bf16(
                    d_ple_emb, lw.ple.value_proj.codes, lw.ple.value_proj.host_scale_inv,
                    d_val_proj, static_cast<int64_t>(rows), lw.ple.value_proj.n,
                    lw.ple.value_proj.k, sm_count, self.scratch_.hc_ple.d_fp8_w8a16_scratch,
                    self.scratch_.hc_ple.fp8_w8a16_scratch_bytes, stream);
                st != WARP_OK) {
                return st;
            }
            d_key_proj_pre = d_key_proj;
            d_val_proj_pre = d_val_proj;
        }

        const int32_t batch_size = self.step_plan_.is_prefill
                                       ? 1
                                       : static_cast<int32_t>(self.step_plan_.decode_slices.size());
        const ple::PleLayerParams pp{
            .d_hidden_states = self.scratch_.core.d_streams,
            .d_hidden_out =
                trace_ple ? self.scratch_.hc_ple.d_ple_delta : self.scratch_.core.d_streams,
            .residual_add = !trace_ple,
            .d_packed_rows = use_ple_w8a16 ? nullptr : self.host_ipc_.d_ple_packed_dev,
            .d_ple_embeddings = nullptr,
            .d_key_proj_out = d_key_proj_pre,
            .d_value_proj_out = d_val_proj_pre,
            .d_conv_state_ptrs = d_ple_conv_ptrs,
            .d_conv_stage_ptrs =
                (!self.step_plan_.is_prefill && is_spec_verify) ? d_ple_stage_ptrs : nullptr,
            .d_cu_seqlens = self.step_plan_.is_prefill ? nullptr : d_cu_seqlens,
            .d_conv_mask = nullptr,
            .batch_size = batch_size,
            .seq_len = self.step_plan_.is_prefill ? rows : 1,
            .total_tokens = rows,
            .mutate_conv_state = mutate_state && !is_spec_verify,
            .d_scratch = self.scratch_.hc_ple.d_ple_scratch,
            .scratch_bytes = self.scratch_.hc_ple.ple_scratch_bytes,
            .cublas_executor = &rt.cublaslt_executor(),
            .cublas_pipeline = &rt.cublaslt_pipeline(),
            .weights = lw.ple.to_ple_weights(),
            .cfg = meta.ple_cfg,
        };
        if (const warp_status_t st = ple::ple_layer_forward(pp, stream); st != WARP_OK) {
            return st;
        }
        if (trace_ple) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            self.qwen_trace_hooks_->on_ple_out(
                layer_idx, reinterpret_cast<const uint16_t*>(self.scratch_.hc_ple.d_ple_delta),
                rows);
            return kernels::residual_add_bf16(
                self.scratch_.core.d_streams, self.scratch_.hc_ple.d_ple_delta, rows,
                static_cast<int>(meta.config.text.hc_count) * meta.config.text.hidden_size, stream);
        }
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t run_gdn_sublayer(Qwen4_35bBackend& self, int layer_idx,
                                                        int rows, bool mutate_state,
                                                        bool is_spec_verify, cudaStream_t stream) {
        const Qwen4_35bWeights::ModelMeta& meta = self.weights_->meta();
        const Qwen4_35bConfig& cfg = meta.config;
        const Qwen4LayerWeights& lw =
            self.weights_->tensors().layers[static_cast<size_t>(layer_idx)];
        auto& rt = self.weights_->runtime();
        auto& seq = self.scratch_.seq;
        const __nv_bfloat16* const d_in = self.scratch_.core.d_block_in;
        const int64_t m = static_cast<int64_t>(rows);

        // Quantize d_block_in once if in W8A8 regime, shared by in_proj_qkv + in_proj_z.
        const uint8_t* preq_codes = nullptr;
        const float* preq_scale = nullptr;
        if (should_prequant_fp8(meta.fp8_cal, m, lw.gdn.in_proj_qkv.n, lw.gdn.in_proj_qkv.k)) {
            if (const warp_status_t st = kernels::act_fp8_bf16(
                    d_in, seq.d_act_fp8, seq.d_act_scale, m, cfg.text.hidden_size, seq.d_act_amax,
                    kernels::kActAmaxScratchBytes, stream);
                st != WARP_OK) {
                return st;
            }
            preq_codes = seq.d_act_fp8;
            preq_scale = seq.d_act_scale;
        }

        if (const warp_status_t st = run_fp8_linear_bf16(
                rt, meta.fp8_cal, d_in, preq_codes, preq_scale, lw.gdn.in_proj_qkv, seq.d_gdn_qkv,
                m, seq.d_act_fp8, seq.d_act_scale, seq.d_act_amax, seq.d_fp8_w8a16_scratch,
                seq.fp8_w8a16_scratch_bytes, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = run_fp8_linear_bf16(
                rt, meta.fp8_cal, d_in, preq_codes, preq_scale, lw.gdn.in_proj_z, seq.d_gdn_z, m,
                seq.d_act_fp8, seq.d_act_scale, seq.d_act_amax, seq.d_fp8_w8a16_scratch,
                seq.fp8_w8a16_scratch_bytes, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = kernels::bf16_dual_proj_split_out(
                d_in, lw.gdn.in_proj_a_w, lw.gdn.in_proj_b_w, seq.d_gdn_a, seq.d_gdn_b, m,
                cfg.gdn.linear_num_value_heads, cfg.text.hidden_size, stream);
            st != WARP_OK) {
            return st;
        }

        const gdn::GdnStatePool& gdn_pool = self.weights_->recurrent().gdn_pool;
        if (self.step_plan_.is_prefill) {
            auto sva = gdn_pool.slot_state_va(self.step_plan_.prefill_slot, lw.gdn_idx);
            auto cva = gdn_pool.slot_conv_va(self.step_plan_.prefill_slot, lw.gdn_idx);
            if (!sva.ok() || !cva.ok()) {
                return WARP_ERR_INTERNAL;
            }
            auto* const s_ptr = reinterpret_cast<float*>(static_cast<uintptr_t>(*sva.value));
            auto* const c_ptr = reinterpret_cast<float*>(static_cast<uintptr_t>(*cva.value));
            const gdn::GdnRecurrenceChunkedParams gp{
                .mixed_qkv = seq.d_gdn_qkv,
                .z = seq.d_gdn_z,
                .a = seq.d_gdn_a,
                .b = seq.d_gdn_b,
                .a_log = lw.gdn.a_log_f32,
                .dt_bias = lw.gdn.dt_bias_f32,
                .norm_w = lw.gdn.norm_w,
                .out = seq.d_gdn_out,
                .initial_state = s_ptr,
                .final_state = mutate_state ? s_ptr : nullptr,
                .d_cu_seqlens = nullptr,
                .d_initial_state_idx = nullptr,
                .conv_w = lw.gdn.conv1d_w,
                .initial_conv_state = c_ptr,
                .final_conv_state = mutate_state ? c_ptr : nullptr,
                .d_prev_idx = nullptr,
                .total_tokens = rows,
                .num_seqs = 1,
                .transient_mode = !mutate_state,
                .scratch = seq.d_gdn_scratch,
                .scratch_bytes = seq.gdn_scratch_bytes,
                .cfg = meta.gdn_cfg,
            };
            if (const warp_status_t st = gdn::gdn_recurrence_chunked(gp, stream); st != WARP_OK) {
                return st;
            }
        } else {
            std::byte* const dm = self.scratch_.core.d_step_meta;
            const size_t layer_off = static_cast<size_t>(lw.gdn_idx) * self.step_plan_.max_slices;
            auto* const d_s_ptrs =
                reinterpret_cast<float* const*>(dm + self.step_plan_.off_gdn_state_ptrs) +
                layer_off;
            auto* const d_c_ptrs =
                reinterpret_cast<float* const*>(dm + self.step_plan_.off_gdn_conv_ptrs) + layer_off;
            auto* const d_cm_ptrs =
                reinterpret_cast<void* const*>(dm + self.step_plan_.off_gdn_commit_ptrs) +
                layer_off;

            const auto& slices = self.step_plan_.decode_slices;
            const size_t n_slices = slices.size();
            const int first_cnt = slices[0].row_count;
            const bool uniform_cnt = std::ranges::all_of(
                slices, [first_cnt](const auto& s) noexcept { return s.row_count == first_cnt; });
            const auto qkv_dim =
                static_cast<size_t>(2 * cfg.gdn.linear_num_key_heads * cfg.gdn.linear_key_head_dim +
                                    cfg.gdn.linear_num_value_heads * cfg.gdn.linear_value_head_dim);
            const auto v_dim =
                static_cast<size_t>(cfg.gdn.linear_num_value_heads * cfg.gdn.linear_value_head_dim);
            const auto vh = static_cast<size_t>(cfg.gdn.linear_num_value_heads);

            if (!is_spec_verify && mutate_state) {
                if (uniform_cnt && first_cnt == 1) {
                    const gdn::GdnStepDecodeParams dp{
                        .qkv_in = seq.d_gdn_qkv,
                        .z = seq.d_gdn_z,
                        .a = seq.d_gdn_a,
                        .b = seq.d_gdn_b,
                        .conv_w = lw.gdn.conv1d_w,
                        .a_log = lw.gdn.a_log_f32,
                        .dt_bias = lw.gdn.dt_bias_f32,
                        .norm_w = lw.gdn.norm_w,
                        .out = seq.d_gdn_out,
                        .d_state_ptrs = d_s_ptrs,
                        .d_conv_ptrs = d_c_ptrs,
                        .batch_size = static_cast<int>(n_slices),
                        .cfg = meta.gdn_cfg,
                    };
                    if (const warp_status_t st = gdn::gdn_step_decode(dp, stream); st != WARP_OK) {
                        return st;
                    }
                } else {
                    // Multi-row non-speculative decode (ff_tokens): exact sequential step per slot.
                    for (size_t i = 0U; i < n_slices; ++i) {
                        for (int k = 0; k < slices[i].row_count; ++k) {
                            const auto r = static_cast<size_t>(slices[i].row_start + k);
                            const gdn::GdnStepDecodeParams dp{
                                .qkv_in = seq.d_gdn_qkv + (r * qkv_dim),
                                .z = seq.d_gdn_z + (r * v_dim),
                                .a = seq.d_gdn_a + (r * vh),
                                .b = seq.d_gdn_b + (r * vh),
                                .conv_w = lw.gdn.conv1d_w,
                                .a_log = lw.gdn.a_log_f32,
                                .dt_bias = lw.gdn.dt_bias_f32,
                                .norm_w = lw.gdn.norm_w,
                                .out = seq.d_gdn_out + (r * v_dim),
                                .d_state_ptrs = d_s_ptrs + i,
                                .d_conv_ptrs = d_c_ptrs + i,
                                .batch_size = 1,
                                .cfg = meta.gdn_cfg,
                            };
                            if (const warp_status_t st = gdn::gdn_step_decode(dp, stream);
                                st != WARP_OK) {
                                return st;
                            }
                        }
                    }
                }
            } else if (!is_spec_verify) {
                // Non-mutating, non-speculative decode: run chunked recurrence in transient mode
                // per slice so arbitrary row counts (> 8) and max_spec_steps == 0 never mutate
                // live GDN state or require commit staging rows.
                for (size_t i = 0U; i < n_slices; ++i) {
                    const int slot = slices[i].slot_idx;
                    auto sva = gdn_pool.slot_state_va(slot, lw.gdn_idx);
                    auto cva = gdn_pool.slot_conv_va(slot, lw.gdn_idx);
                    if (!sva.ok() || !cva.ok()) {
                        return WARP_ERR_INTERNAL;
                    }
                    auto* const s_ptr =
                        reinterpret_cast<float*>(static_cast<uintptr_t>(*sva.value));
                    auto* const c_ptr =
                        reinterpret_cast<float*>(static_cast<uintptr_t>(*cva.value));
                    const auto r0 = static_cast<size_t>(slices[i].row_start);
                    const gdn::GdnRecurrenceChunkedParams gp{
                        .mixed_qkv = seq.d_gdn_qkv + (r0 * qkv_dim),
                        .z = seq.d_gdn_z + (r0 * v_dim),
                        .a = seq.d_gdn_a + (r0 * vh),
                        .b = seq.d_gdn_b + (r0 * vh),
                        .a_log = lw.gdn.a_log_f32,
                        .dt_bias = lw.gdn.dt_bias_f32,
                        .norm_w = lw.gdn.norm_w,
                        .out = seq.d_gdn_out + (r0 * v_dim),
                        .initial_state = s_ptr,
                        .final_state = nullptr,
                        .d_cu_seqlens = nullptr,
                        .d_initial_state_idx = nullptr,
                        .conv_w = lw.gdn.conv1d_w,
                        .initial_conv_state = c_ptr,
                        .final_conv_state = nullptr,
                        .d_prev_idx = nullptr,
                        .total_tokens = slices[i].row_count,
                        .num_seqs = 1,
                        .transient_mode = true,
                        .scratch = seq.d_gdn_scratch,
                        .scratch_bytes = seq.gdn_scratch_bytes,
                        .cfg = meta.gdn_cfg,
                    };
                    if (const warp_status_t st = gdn::gdn_recurrence_chunked(gp, stream);
                        st != WARP_OK) {
                        return st;
                    }
                }
            } else {
                if (self.weights_->recurrent().max_spec_steps == 0U) {
                    return WARP_ERR_INVALID_ARG;
                }
                if (uniform_cnt) {
                    const gdn::GdnVerifyWindowParams vp{
                        .qkv_in = seq.d_gdn_qkv,
                        .z = seq.d_gdn_z,
                        .a = seq.d_gdn_a,
                        .b = seq.d_gdn_b,
                        .conv_w = lw.gdn.conv1d_w,
                        .a_log = lw.gdn.a_log_f32,
                        .dt_bias = lw.gdn.dt_bias_f32,
                        .norm_w = lw.gdn.norm_w,
                        .out = seq.d_gdn_out,
                        .d_state_ptrs = reinterpret_cast<const float* const*>(d_s_ptrs),
                        .d_conv_ptrs = reinterpret_cast<const float* const*>(d_c_ptrs),
                        .d_commit_row_ptrs = d_cm_ptrs,
                        .batch_size = static_cast<int>(n_slices),
                        .num_steps = first_cnt,
                        .cfg = meta.gdn_cfg,
                    };
                    if (const warp_status_t st = gdn::gdn_verify_window(vp, stream);
                        st != WARP_OK) {
                        return st;
                    }
                } else {
                    for (size_t i = 0U; i < n_slices; ++i) {
                        const auto r0 = static_cast<size_t>(slices[i].row_start);
                        const gdn::GdnVerifyWindowParams vp{
                            .qkv_in = seq.d_gdn_qkv + (r0 * qkv_dim),
                            .z = seq.d_gdn_z + (r0 * v_dim),
                            .a = seq.d_gdn_a + (r0 * vh),
                            .b = seq.d_gdn_b + (r0 * vh),
                            .conv_w = lw.gdn.conv1d_w,
                            .a_log = lw.gdn.a_log_f32,
                            .dt_bias = lw.gdn.dt_bias_f32,
                            .norm_w = lw.gdn.norm_w,
                            .out = seq.d_gdn_out + (r0 * v_dim),
                            .d_state_ptrs = reinterpret_cast<const float* const*>(d_s_ptrs + i),
                            .d_conv_ptrs = reinterpret_cast<const float* const*>(d_c_ptrs + i),
                            .d_commit_row_ptrs = d_cm_ptrs + i,
                            .batch_size = 1,
                            .num_steps = slices[i].row_count,
                            .cfg = meta.gdn_cfg,
                        };
                        if (const warp_status_t st = gdn::gdn_verify_window(vp, stream);
                            st != WARP_OK) {
                            return st;
                        }
                    }
                }
            }
        }

        return run_fp8_linear_bf16(rt, meta.fp8_cal, seq.d_gdn_out, nullptr, nullptr,
                                   lw.gdn.out_proj, self.scratch_.core.d_sublayer_out, m,
                                   seq.d_act_fp8, seq.d_act_scale, seq.d_act_amax,
                                   seq.d_fp8_w8a16_scratch, seq.fp8_w8a16_scratch_bytes, stream);
    }

    [[nodiscard]] static warp_status_t
    run_qsa_sublayer(Qwen4_35bBackend& self, int layer_idx, int rows, int max_kv_len,
                     const int32_t* d_positions, const int32_t* d_positions_3d,
                     const int32_t* d_row_to_seq, const int32_t* d_kv_lens,
                     const uint32_t* d_global_block_tables, int max_global_blocks_per_seq,
                     int global_layer_stride_entries, bool mutate_state, bool is_spec_verify,
                     cudaStream_t stream) {
        const Qwen4_35bWeights::ModelMeta& meta = self.weights_->meta();
        const Qwen4_35bConfig& cfg = meta.config;
        const Qwen4LayerWeights& lw =
            self.weights_->tensors().layers[static_cast<size_t>(layer_idx)];
        auto& rt = self.weights_->runtime();
        auto& seq = self.scratch_.seq;
        const __nv_bfloat16* const d_in = self.scratch_.core.d_block_in;
        const int64_t m = static_cast<int64_t>(rows);
        const int sm_count = static_cast<int>(rt.prober_result().sm_count);

        if (const warp_status_t st =
                ensure_mrope_computed(self, d_positions, d_positions_3d, rows, stream);
            st != WARP_OK) {
            return st;
        }

        // Quantize d_block_in once if in W8A8 regime, shared by q_proj + k_proj + v_proj + idx_qk.
        const uint8_t* preq_codes = nullptr;
        const float* preq_scale = nullptr;
        if (should_prequant_fp8(meta.fp8_cal, m, lw.qsa.q_proj.n, lw.qsa.q_proj.k)) {
            if (const warp_status_t st = kernels::act_fp8_bf16(
                    d_in, seq.d_act_fp8, seq.d_act_scale, m, cfg.text.hidden_size, seq.d_act_amax,
                    kernels::kActAmaxScratchBytes, stream);
                st != WARP_OK) {
                return st;
            }
            preq_codes = seq.d_act_fp8;
            preq_scale = seq.d_act_scale;
        }

        if (const warp_status_t st = run_fp8_linear_bf16(
                rt, meta.fp8_cal, d_in, preq_codes, preq_scale, lw.qsa.q_proj, seq.d_qsa_q_proj, m,
                seq.d_act_fp8, seq.d_act_scale, seq.d_act_amax, seq.d_fp8_w8a16_scratch,
                seq.fp8_w8a16_scratch_bytes, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = run_fp8_linear_bf16(
                rt, meta.fp8_cal, d_in, preq_codes, preq_scale, lw.qsa.k_proj, seq.d_qsa_k_proj, m,
                seq.d_act_fp8, seq.d_act_scale, seq.d_act_amax, seq.d_fp8_w8a16_scratch,
                seq.fp8_w8a16_scratch_bytes, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = run_fp8_linear_bf16(
                rt, meta.fp8_cal, d_in, preq_codes, preq_scale, lw.qsa.v_proj, seq.d_qsa_v_proj, m,
                seq.d_act_fp8, seq.d_act_scale, seq.d_act_amax, seq.d_fp8_w8a16_scratch,
                seq.fp8_w8a16_scratch_bytes, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = run_fp8_linear_bf16(
                rt, meta.fp8_cal, d_in, preq_codes, preq_scale, lw.qsa.index_qk_proj,
                seq.d_qsa_idx_qk, m, seq.d_act_fp8, seq.d_act_scale, seq.d_act_amax,
                seq.d_fp8_w8a16_scratch, seq.fp8_w8a16_scratch_bytes, stream);
            st != WARP_OK) {
            return st;
        }

        qsa::QsaScratchPlan qsa_plan{};
        if (const warp_status_t st =
                qsa::plan_qsa_scratch(meta.qsa_cfg, static_cast<uint32_t>(rows),
                                      static_cast<uint32_t>(std::max(1, max_kv_len)),
                                      static_cast<uint32_t>(std::max(1, sm_count)), qsa_plan);
            st != WARP_OK) {
            return st;
        }
        if (qsa_plan.total_scratch_bytes > seq.qsa_scratch_bytes) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        auto* const qsa_sc_base = static_cast<std::byte*>(seq.d_qsa_scratch);
        auto* const d_sel_idx =
            reinterpret_cast<int32_t*>(qsa_sc_base + qsa_plan.selected_indices_offset);
        auto* const d_sel_cnt =
            reinterpret_cast<int32_t*>(qsa_sc_base + qsa_plan.selected_counts_offset);

        const KvArena& kv_arena = self.weights_->arenas().global_kv_arena;
        const qsa::QsaKvTableDeviceView kv_view{
            .kv_base_va = reinterpret_cast<void*>(static_cast<uintptr_t>(kv_arena.base_va())),
            .d_block_tables =
                d_global_block_tables + (static_cast<size_t>(lw.qsa_idx) *
                                         static_cast<size_t>(global_layer_stride_entries)),
            .max_logical_blocks_per_seq = max_global_blocks_per_seq,
            .guard_block_id = kv_arena.guard_block_id(),
        };

        std::byte* const dm = self.scratch_.core.d_step_meta;
        const auto* d_cu_seqlens =
            reinterpret_cast<const int32_t*>(dm + self.step_plan_.off_cu_seqlens);
        const auto* d_qsa_slot_ids =
            reinterpret_cast<const int32_t*>(dm + self.step_plan_.off_qsa_slot_ids);

        const int64_t idx_q_width =
            static_cast<int64_t>(cfg.qsa.indexer_n_heads * cfg.qsa.indexer_head_dim);
        const int64_t idx_row_stride = static_cast<int64_t>(
            (cfg.qsa.indexer_n_heads + cfg.qsa.indexer_kv_heads) * cfg.qsa.indexer_head_dim);

        void* qsa_tail_ptr = self.weights_->qsa_tail_layer_ptr(lw.qsa_idx);
        bool qsa_spec_verify = is_spec_verify;
        if (is_spec_verify && self.weights_->recurrent().max_spec_steps == 0U) {
            return WARP_ERR_INVALID_ARG;
        }
        if (!mutate_state && !is_spec_verify) {
            // Non-mutating run: operate on a VA_Scratch copy of live tail states so live slot
            // tails are never mutated regardless of rows or max_spec_steps.
            if (const cudaError_t err =
                    cudaMemcpyAsync(seq.d_qsa_tail_scratch, qsa_tail_ptr,
                                    seq.qsa_tail_scratch_bytes, cudaMemcpyDeviceToDevice, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            qsa_tail_ptr = seq.d_qsa_tail_scratch;
            qsa_spec_verify = false;
        }

        const qsa::QsaIndexerParams ip{
            .q_in = seq.d_qsa_idx_qk,
            .q_row_stride = idx_row_stride,
            .k_in = seq.d_qsa_idx_qk + idx_q_width,
            .k_row_stride = idx_row_stride,
            .q_norm_w = lw.qsa.index_q_norm_w,
            .k_norm_w = lw.qsa.index_k_norm_w,
            .cos = self.scratch_.core.d_mrope_cos,
            .sin = self.scratch_.core.d_mrope_sin,
            .total_rows = rows,
            .max_kv_len = max_kv_len,
            .num_seqs = self.step_plan_.is_prefill
                            ? 1U
                            : static_cast<uint32_t>(self.step_plan_.decode_slices.size()),
            .d_cu_seqlens = self.step_plan_.is_prefill ? nullptr : d_cu_seqlens,
            .d_row_to_seq = d_row_to_seq,
            .d_positions = self.scratch_.core.d_logical_pos,
            .d_kv_lens = self.step_plan_.is_prefill ? nullptr : d_kv_lens,
            .d_slot_ids = d_qsa_slot_ids,
            .d_tail_states = qsa_tail_ptr,
            .max_spec_steps = qsa::kQsaMaxSpecWindow,
            .speculative_verify = qsa_spec_verify,
            .kv_table = kv_view,
            .q_tile = qsa::kQsaDefaultIndexerQTile,
            .scratch = seq.d_qsa_scratch,
            .scratch_bytes = seq.qsa_scratch_bytes,
            .selected_indices_out = d_sel_idx,
            .selected_counts_out = d_sel_cnt,
            .cfg = meta.qsa_cfg,
        };
        if (const warp_status_t st = qsa::qsa_indexer_update_and_topk(ip, stream); st != WARP_OK) {
            return st;
        }
        if (self.qwen_trace_hooks_ != nullptr && self.qwen_trace_hooks_->on_qsa_topk != nullptr) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            self.qwen_trace_hooks_->on_qsa_topk(layer_idx, d_sel_idx, rows,
                                                static_cast<int>(qsa_plan.max_selected_tokens));
        }

        const qsa::QsaKvAppendParams ap{
            .q_proj = seq.d_qsa_q_proj,
            .q_proj_row_stride = 0LL,
            .k_src = seq.d_qsa_k_proj,
            .k_row_stride = 0LL,
            .v_src = seq.d_qsa_v_proj,
            .v_row_stride = 0LL,
            .q_norm_w = lw.qsa.q_norm_w,
            .k_norm_w = lw.qsa.k_norm_w,
            .cos = self.scratch_.core.d_mrope_cos,
            .sin = self.scratch_.core.d_mrope_sin,
            .q_out = seq.d_qsa_q_rot,
            .gate_out = nullptr,
            .total_rows = rows,
            .d_row_to_seq = d_row_to_seq,
            .d_positions = self.scratch_.core.d_logical_pos,
            .kv_table = kv_view,
            .cfg = meta.qsa_cfg,
        };
        if (const warp_status_t st = qsa::qsa_kv_append(ap, stream); st != WARP_OK) {
            return st;
        }

        const qsa::QsaAttnParams sp{
            .q = seq.d_qsa_q_rot,
            .gate = seq.d_qsa_q_proj,
            .gate_row_stride =
                static_cast<int64_t>(2 * cfg.text.num_attention_heads * cfg.text.head_dim),
            .gate_interleaved_q_proj = true,
            .selected_indices = d_sel_idx,
            .selected_counts = d_sel_cnt,
            .out = seq.d_qsa_attn_out,
            .total_rows = rows,
            .d_row_to_seq = d_row_to_seq,
            .max_kv_len = max_kv_len,
            .sm_count = sm_count,
            .min_kv_per_split = qsa::kQsaMinKvPerSplit,
            .kv_table = kv_view,
            .scratch = seq.d_qsa_scratch,
            .scratch_bytes = seq.qsa_scratch_bytes,
            .cfg = meta.qsa_cfg,
        };
        if (const warp_status_t st = qsa::qsa_sparse_attn(sp, stream); st != WARP_OK) {
            return st;
        }

        return run_fp8_linear_bf16(rt, meta.fp8_cal, seq.d_qsa_attn_out, nullptr, nullptr,
                                   lw.qsa.o_proj, self.scratch_.core.d_sublayer_out, m,
                                   seq.d_act_fp8, seq.d_act_scale, seq.d_act_amax,
                                   seq.d_fp8_w8a16_scratch, seq.fp8_w8a16_scratch_bytes, stream);
    }

    // ---- MoE + Gated Shared Expert Helpers ----

    [[nodiscard]] static warp_status_t run_moe_prefill_streaming(Qwen4_35bBackend& self,
                                                                 int layer_idx, int64_t rows,
                                                                 bool record_online_counts,
                                                                 cudaStream_t stream) {
        const Qwen4_35bWeights::ModelMeta& meta = self.weights_->meta();
        const Qwen4_35bWeights::MoeState& moe_st = self.weights_->moe();
        const Qwen4_35bConfig& cfg = meta.config;
        const MoeArena& arena = *moe_st.moe_arena;
        const auto u_layer = static_cast<uint32_t>(layer_idx);
        const int32_t num_experts = cfg.moe.num_experts;
        const int64_t h = cfg.text.hidden_size;
        auto& moe = self.scratch_.moe;
        const float* const d_scales = d_experts_scales_layer(*self.weights_, layer_idx);

        const std::vector<MoeStreamBatch> batches =
            moe.prefill_stream_coord.plan_layer(arena, u_layer);

        if (batches.empty()) {
            const bool track_counts = record_online_counts && moe_st.is_hybrid_elastic;
            const kernels::MoeNvfp4DispatchParams dp{
                .x_bf16 = self.scratch_.core.d_block_in,
                .topk_indices = moe.d_topk_indices,
                .topk_weights = moe.d_topk_weights,
                .experts = kernels::make_moe_nvfp4_expert_table(
                    meta.moe_blob_layout, self.weights_->va_moe_base(),
                    d_expert_slot_layer(*self.weights_, layer_idx), d_scales),
                .m = rows,
                .geom = meta.moe_geom,
                .cal = meta.moe_cal,
                .scratch = moe.d_moe_dispatch_scratch,
                .scratch_bytes = moe.moe_dispatch_scratch_bytes,
                .d_online_counts =
                    track_counts ? d_online_counts_layer(*self.weights_, layer_idx) : nullptr,
            };
            if (track_counts) {
                self.telemetry_.online_counts_dirty = true;
            }
            return kernels::moe_nvfp4_dispatch_layer_bf16(dp, moe.d_moe_routed_bf16, stream);
        }

        const cudaStream_t copy_stream = moe_st.copy_stream;
        const auto copy_vmm = reinterpret_cast<VmmStreamHandle>(copy_stream);
        struct CopyStreamErrorGuard {
            cudaStream_t s = nullptr;
            ~CopyStreamErrorGuard() noexcept {
                if (s != nullptr) {
                    (void)cudaStreamSynchronize(s);
                }
            }
        } copy_err_guard{copy_stream};

        auto enqueue_copy_bank = [&](const MoeStreamBatch& batch) -> warp_status_t {
            if (self.events_.bank_used[batch.bank]) {
                if (const cudaError_t err =
                        cudaStreamWaitEvent(copy_stream, self.events_.ev_bank_done[batch.bank], 0U);
                    err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
            }
            if (const warp_status_t st =
                    moe.prefill_stream_coord.enqueue_batch_copies(arena, batch, copy_vmm);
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

        if (const cudaError_t err = cudaEventRecord(self.events_.ev_stage2_ready, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        if (const cudaError_t err =
                cudaStreamWaitEvent(copy_stream, self.events_.ev_stage2_ready, 0U);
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
            if (const warp_status_t st = moe.prefill_stream_coord.build_expert_ptrs(
                    arena, u_layer, batches[bi], host_ptrs_u64);
                st != WARP_OK) {
                return st;
            }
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
            const uint8_t** const h_ptrs = self.host_ipc_.h_stream_ptrs_pinned[cur_bank];
            for (int32_t e = 0; e < num_experts; ++e) {
                const VmmDevicePtr va = host_ptrs_u64[static_cast<size_t>(e)];
                h_ptrs[e] = (va != 0ULL)
                                ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(va))
                                : nullptr;
            }
            const uint8_t** const d_ptrs = d_stream_ptrs_bank(*self.weights_, cur_bank);
            if (const cudaError_t err = cudaMemcpyAsync(
                    d_ptrs, h_ptrs, static_cast<size_t>(num_experts) * sizeof(const uint8_t*),
                    cudaMemcpyHostToDevice, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            if (const cudaError_t err =
                    cudaStreamWaitEvent(stream, self.events_.ev_bank_ready[cur_bank], 0U);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }

            const bool track_counts =
                (bi == 0U) && record_online_counts && moe_st.is_hybrid_elastic;
            const kernels::MoeNvfp4DispatchParams dp{
                .x_bf16 = self.scratch_.core.d_block_in,
                .topk_indices = moe.d_topk_indices,
                .topk_weights = moe.d_topk_weights,
                .experts = kernels::make_moe_nvfp4_expert_table(meta.moe_blob_layout, nullptr,
                                                                nullptr, d_scales, d_ptrs),
                .m = rows,
                .geom = meta.moe_geom,
                .cal = meta.moe_cal,
                .scratch = moe.d_moe_dispatch_scratch,
                .scratch_bytes = moe.moe_dispatch_scratch_bytes,
                .d_online_counts =
                    track_counts ? d_online_counts_layer(*self.weights_, layer_idx) : nullptr,
            };
            if (track_counts) {
                self.telemetry_.online_counts_dirty = true;
            }

            if (batches.size() == 1U) {
                if (const warp_status_t st =
                        kernels::moe_nvfp4_dispatch_layer_bf16(dp, moe.d_moe_routed_bf16, stream);
                    st != WARP_OK) {
                    return st;
                }
            } else {
                if (const warp_status_t st =
                        kernels::moe_nvfp4_dispatch_slots_bf16(dp, &d_slot_out_bf16, stream);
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
                    d_slot_out_bf16, moe.d_topk_indices, moe.d_topk_weights, nullptr, nullptr,
                    moe.d_moe_routed_bf16, rows, h, num_experts, cfg.moe.num_experts_per_tok,
                    stream);
                st != WARP_OK) {
                return st;
            }
        }
        copy_err_guard.s = nullptr;
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t run_shared_expert_eager(Qwen4_35bBackend& self,
                                                               int layer_idx, int64_t rows,
                                                               cudaStream_t stream) {
        const Qwen4_35bWeights::ModelMeta& meta = self.weights_->meta();
        const Qwen4_35bConfig& cfg = meta.config;
        const Qwen4LayerWeights& lw =
            self.weights_->tensors().layers[static_cast<size_t>(layer_idx)];
        auto& rt = self.weights_->runtime();
        auto& moe = self.scratch_.moe;
        const __nv_bfloat16* const d_in = self.scratch_.core.d_block_in;

        if (const warp_status_t st = run_fp8_linear_bf16(
                rt, meta.fp8_cal, d_in, nullptr, nullptr, lw.mlp.shared_gate_up_proj,
                moe.d_shared_gate_up, rows, moe.d_act_fp8, moe.d_act_scale, moe.d_act_amax,
                moe.d_fp8_w8a16_scratch, moe.fp8_w8a16_scratch_bytes, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                kernels::swiglu_bf16(moe.d_shared_gate_up, moe.d_shared_mid, rows,
                                     cfg.moe.shared_expert_intermediate_size, stream);
            st != WARP_OK) {
            return st;
        }
        return run_fp8_linear_bf16(rt, meta.fp8_cal, moe.d_shared_mid, nullptr, nullptr,
                                   lw.mlp.shared_down_proj, moe.d_shared_out, rows, moe.d_act_fp8,
                                   moe.d_act_scale, moe.d_act_amax, moe.d_fp8_w8a16_scratch,
                                   moe.fp8_w8a16_scratch_bytes, stream);
    }

    [[nodiscard]] static warp_status_t run_moe_hybrid_ovl_e2(Qwen4_35bBackend& self, int layer_idx,
                                                             int64_t rows,
                                                             bool record_online_counts,
                                                             cudaStream_t stream) {
        if (rows <= 0LL || rows > static_cast<int64_t>(kernels::kMoeMaxColdTokens)) {
            return WARP_ERR_INVALID_ARG;
        }
        const Qwen4_35bWeights::ModelMeta& meta = self.weights_->meta();
        const Qwen4_35bConfig& cfg = meta.config;
        const int64_t h = cfg.text.hidden_size;
        const size_t x_bytes =
            static_cast<size_t>(rows) * static_cast<size_t>(h) * sizeof(__nv_bfloat16);
        auto& moe = self.scratch_.moe;

        if (const cudaError_t err =
                cudaMemcpyAsync(self.host_ipc_.h_x_moe_bf16_host, self.scratch_.core.d_block_in,
                                x_bytes, cudaMemcpyDeviceToHost, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }

        if (const cudaError_t err =
                cudaEventRecord(self.events_.ev_moe_start[static_cast<size_t>(layer_idx)], stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        const kernels::MoeNvfp4DispatchParams dp{
            .x_bf16 = self.scratch_.core.d_block_in,
            .topk_indices = moe.d_topk_indices,
            .topk_weights = moe.d_topk_weights,
            .experts = kernels::make_moe_nvfp4_expert_table(
                meta.moe_blob_layout, self.weights_->va_moe_base(),
                d_expert_slot_layer(*self.weights_, layer_idx),
                d_experts_scales_layer(*self.weights_, layer_idx)),
            .m = rows,
            .geom = meta.moe_geom,
            .cal = meta.moe_cal,
            .scratch = moe.d_moe_dispatch_scratch,
            .scratch_bytes = moe.moe_dispatch_scratch_bytes,
            .d_online_counts =
                record_online_counts ? d_online_counts_layer(*self.weights_, layer_idx) : nullptr,
            .d_pinned_cold_worklist = self.host_ipc_.h_worklist_dev,
            .ev_cold_worklist_ready = self.events_.ev_cold_worklist_ready,
        };
        if (record_online_counts) {
            self.telemetry_.online_counts_dirty = true;
        }
        if (const warp_status_t st =
                kernels::moe_nvfp4_dispatch_layer_f32(dp, moe.d_moe_accum_f32, stream);
            st != WARP_OK) {
            return st;
        }
        if (const cudaError_t err =
                cudaEventRecord(self.events_.ev_moe_end[static_cast<size_t>(layer_idx)], stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        self.pending_moe_timing_layers_ = std::max(self.pending_moe_timing_layers_, layer_idx + 1);

        // Launch shared expert on GPU BEFORE waiting on ev_cold_worklist_ready so it executes
        // overlapped in parallel with CPU ExpertPool cold experts (zero conflict with routed MoE).
        if (const warp_status_t st = run_shared_expert_eager(self, layer_idx, rows, stream);
            st != WARP_OK) {
            return st;
        }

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
        return cpu_st;
    }

    [[nodiscard]] static warp_status_t run_moe_router(Qwen4_35bBackend& self, int layer_idx,
                                                      int64_t rows, cudaStream_t stream) {
        const Qwen4_35bWeights::ModelMeta& meta = self.weights_->meta();
        const Qwen4LayerWeights& lw =
            self.weights_->tensors().layers[static_cast<size_t>(layer_idx)];
        auto& rt = self.weights_->runtime();
        auto& moe = self.scratch_.moe;
        const kernels::MoeRouterForwardParams rp{
            .x_bf16 = self.scratch_.core.d_block_in,
            .router_proj_bf16 = lw.mlp.router_gate_w,
            .router_scale_opt = nullptr,
            .per_expert_scale_opt = nullptr,
            .topk_indices_out = moe.d_topk_indices,
            .topk_weights_out = moe.d_topk_weights,
            .m = rows,
            .geom = meta.moe_geom,
            .cublaslt_regime = (rows <= static_cast<int64_t>(kernels::kMoeMaxColdTokens))
                                   ? CublasLtRegime::Decode
                                   : CublasLtRegime::Prefill,
            .logits_dtype = CublasLtOutputDtype::FP32,
            .scratch = moe.d_router_scratch,
            .scratch_bytes = moe.router_scratch_bytes,
        };
        return kernels::moe_router_forward(rt.cublaslt_executor(), rt.cublaslt_pipeline(), rp,
                                           stream);
    }

    [[nodiscard]] static warp_status_t run_mlp_sublayer(Qwen4_35bBackend& self, int layer_idx,
                                                        int64_t rows, bool use_hybrid_ovl_e2,
                                                        bool record_online_counts,
                                                        cudaStream_t stream) {
        const Qwen4_35bWeights::ModelMeta& meta = self.weights_->meta();
        const Qwen4_35bConfig& cfg = meta.config;
        const Qwen4LayerWeights& lw =
            self.weights_->tensors().layers[static_cast<size_t>(layer_idx)];
        auto& moe = self.scratch_.moe;
        const __nv_bfloat16* const d_in = self.scratch_.core.d_block_in;

        // 1. Router (SoftmaxTopK + renormalize).
        if (const warp_status_t st = run_moe_router(self, layer_idx, rows, stream); st != WARP_OK) {
            return st;
        }

        // 2+3. Routed MoE + Shared Expert.
        if (self.weights_->moe().is_hybrid_elastic && use_hybrid_ovl_e2) {
            if (const warp_status_t st =
                    run_moe_hybrid_ovl_e2(self, layer_idx, rows, record_online_counts, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::moe_merge_gpu_cpu_f32_to_bf16(
                    moe.d_moe_accum_f32, self.host_ipc_.h_y_cpu_f32_dev, moe.d_moe_routed_bf16,
                    rows, cfg.text.hidden_size, stream);
                st != WARP_OK) {
                return st;
            }
            return qwen4_shared_gate_combine_bf16(
                moe.d_moe_routed_bf16, d_in, lw.mlp.shared_gate_w, moe.d_shared_out,
                self.scratch_.core.d_sublayer_out, rows, cfg.text.hidden_size, stream);
        }

        if (const warp_status_t st = run_shared_expert_eager(self, layer_idx, rows, stream);
            st != WARP_OK) {
            return st;
        }

        if (self.weights_->moe().is_hybrid_elastic) {
            if (const warp_status_t st =
                    run_moe_prefill_streaming(self, layer_idx, rows, record_online_counts, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            const kernels::MoeNvfp4DispatchParams dp{
                .x_bf16 = d_in,
                .topk_indices = moe.d_topk_indices,
                .topk_weights = moe.d_topk_weights,
                .experts = kernels::make_moe_nvfp4_expert_table(
                    meta.moe_blob_layout, self.weights_->va_moe_base(),
                    d_expert_slot_layer(*self.weights_, layer_idx),
                    d_experts_scales_layer(*self.weights_, layer_idx)),
                .m = rows,
                .geom = meta.moe_geom,
                .cal = meta.moe_cal,
                .scratch = moe.d_moe_dispatch_scratch,
                .scratch_bytes = moe.moe_dispatch_scratch_bytes,
            };
            if (const warp_status_t st =
                    kernels::moe_nvfp4_dispatch_layer_bf16(dp, moe.d_moe_routed_bf16, stream);
                st != WARP_OK) {
                return st;
            }
        }

        // 4. Fused FP32 gated shared-expert combine -> d_sublayer_out.
        return qwen4_shared_gate_combine_bf16(moe.d_moe_routed_bf16, d_in, lw.mlp.shared_gate_w,
                                              moe.d_shared_out, self.scratch_.core.d_sublayer_out,
                                              rows, cfg.text.hidden_size, stream);
    }

    // ---- Shared 40-Layer Transformer Loop ----

    [[nodiscard]] static warp_status_t
    run_transformer_layers(Qwen4_35bBackend& self, int layer_begin, int layer_end, int rows,
                           int max_kv_len, const int32_t* d_positions,
                           const int32_t* d_positions_3d, const int32_t* d_row_to_seq,
                           const int32_t* d_kv_lens, const uint32_t* d_global_block_tables,
                           int max_global_blocks_per_seq, int global_layer_stride_entries,
                           bool mutate_state, bool is_spec_verify, cudaStream_t stream) {
        const Qwen4_35bWeights::ModelMeta& meta = self.weights_->meta();
        const Qwen4_35bConfig& cfg = meta.config;
        auto& rt = self.weights_->runtime();
        auto& core = self.scratch_.core;
        auto& hc_ple = self.scratch_.hc_ple;
        const int64_t m = static_cast<int64_t>(rows);
        const bool use_hybrid_ovl_e2 = self.weights_->moe().is_hybrid_elastic &&
                                       (m <= static_cast<int64_t>(kernels::kMoeMaxColdTokens));

        if (use_hybrid_ovl_e2 && layer_begin == 0) {
            drain_pending_moe_gpu_timing(self);
        }
        ScopedExpertPoolStep pool_step(use_hybrid_ovl_e2 ? self.expert_pool_.get() : nullptr,
                                       /*start_step=*/(layer_begin == 0),
                                       /*end_step=*/(layer_end == cfg.text.num_hidden_layers));

        const PdlScope pdl_scope;
        for (int l = layer_begin; l < layer_end; ++l) {
            const Qwen4LayerWeights& lw = self.weights_->tensors().layers[static_cast<size_t>(l)];

            // 1. PLE sublayer at l == 1 (before attn_hyper_connection).
            if (lw.is_ple) {
                if (const warp_status_t st =
                        run_ple_sublayer(self, l, rows, mutate_state, is_spec_verify, stream);
                    st != WARP_OK) {
                    return st;
                }
            }

            // 2. attn_hyper_connection (+ zero-cost Phase 23 DFlash LayerTapBuffer write).
            __nv_bfloat16* tap_lane_base = nullptr;
            uint32_t tap_lane_cap = 0U;
            uint32_t tap_write_pos = 0U;
            const bool using_external_tap = (self.external_layer_tap_va_ != nullptr);
            const bool using_drafter_tap =
                !using_external_tap && (self.drafter_ != nullptr) && self.drafter_->is_ready();
            if (using_external_tap || using_drafter_tap) {
                std::byte* const tap_va = using_external_tap ? self.external_layer_tap_va_
                                                             : self.drafter_->layer_tap_va();
                const hc::LayerTapConfig tap_cfg =
                    using_external_tap ? meta.layer_tap_cfg : self.drafter_->layer_tap_config();
                const int32_t tap_slot = hc::find_tap_slot(tap_cfg, static_cast<uint32_t>(l));
                if (tap_va != nullptr && tap_slot >= 0) {
                    const hc::LayerTapLane lane = self.step_plan_.is_prefill
                                                      ? hc::LayerTapLane::Prefill
                                                      : hc::LayerTapLane::Decode;
                    const uint32_t lane_cap = self.step_plan_.is_prefill
                                                  ? tap_cfg.prefill_lane_capacity
                                                  : tap_cfg.decode_lane_capacity;
                    if (!using_drafter_tap || static_cast<uint32_t>(rows) <= lane_cap) {
                        const int64_t off = hc::layer_tap_slice_offset_bytes(
                            tap_cfg, lane, static_cast<uint32_t>(tap_slot), 0LL);
                        if (off >= 0LL) {
                            tap_lane_base = reinterpret_cast<__nv_bfloat16*>(tap_va + off);
                            tap_lane_cap = lane_cap;
                            tap_write_pos =
                                (self.step_plan_.is_prefill && using_external_tap)
                                    ? static_cast<uint32_t>(self.step_plan_.prefill_q_offset)
                                    : 0U;
                        }
                    }
                }
            }

            const hc::HcMixParams attn_mix_p{
                .hyper_in = core.d_streams,
                .block_input_out = core.d_block_in,
                .injection_weights_out = core.d_inject_w,
                .tap_lane_base = tap_lane_base,
                .tap_lane_capacity = tap_lane_cap,
                .tap_write_pos = tap_write_pos,
                .num_tokens = m,
                .weights = lw.attn_hc.to_hc_weights(),
                .cfg = meta.hc_cfg,
                .scratch = hc_ple.d_hc_scratch,
                .scratch_bytes = hc_ple.hc_scratch_bytes,
                .cublas_executor = &rt.cublaslt_executor(),
                .cublas_pipeline = &rt.cublaslt_pipeline(),
            };
            if (const warp_status_t st = hc::hc_mix(attn_mix_p, stream); st != WARP_OK) {
                return st;
            }
            if (self.qwen_trace_hooks_ != nullptr &&
                self.qwen_trace_hooks_->on_attn_block_input != nullptr) {
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                self.qwen_trace_hooks_->on_attn_block_input(
                    l, reinterpret_cast<const uint16_t*>(core.d_block_in), m);
            }

            // 3. Sequence mixer (GDN or QSA) -> core.d_sublayer_out.
            const warp_status_t seq_st =
                lw.is_qsa ? run_qsa_sublayer(self, l, rows, max_kv_len, d_positions, d_positions_3d,
                                             d_row_to_seq, d_kv_lens, d_global_block_tables,
                                             max_global_blocks_per_seq, global_layer_stride_entries,
                                             mutate_state, is_spec_verify, stream)
                          : run_gdn_sublayer(self, l, rows, mutate_state, is_spec_verify, stream);
            if (seq_st != WARP_OK) {
                return seq_st;
            }
            if (self.qwen_trace_hooks_ != nullptr &&
                self.qwen_trace_hooks_->on_seq_mixer_out != nullptr) {
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                self.qwen_trace_hooks_->on_seq_mixer_out(
                    l, reinterpret_cast<const uint16_t*>(core.d_sublayer_out), m);
            }

            // 4. Fused delayed combine of attn + mlp_hyper_connection mix.
            const hc::HcCombineAndMixParams mlp_cm_p{
                .hyper_in = core.d_streams,
                .prev_sublayer_out = core.d_sublayer_out,
                .prev_injection_weights = core.d_inject_w,
                .hyper_out = core.d_streams,
                .next_block_input_out = core.d_block_in,
                .next_injection_weights_out = core.d_inject_w,
                .num_tokens = m,
                .next_weights = lw.mlp_hc.to_hc_weights(),
                .cfg = meta.hc_cfg,
                .scratch = hc_ple.d_hc_scratch,
                .scratch_bytes = hc_ple.hc_scratch_bytes,
                .cublas_executor = &rt.cublaslt_executor(),
                .cublas_pipeline = &rt.cublaslt_pipeline(),
            };
            if (const warp_status_t st = hc::hc_combine_and_mix(mlp_cm_p, stream); st != WARP_OK) {
                return st;
            }

            // 5. MoE + Gated Shared Expert -> core.d_sublayer_out.
            // Record online counts on all mutating decode/speculative steps (matching
            // Gemma4_26bBackend) so VA_MoE promotes hot experts during DFlash 2 sessions,
            // while skipping non-mutating scoring passes (mutate_state == false).
            const bool record_online_counts = mutate_state;
            if (const warp_status_t st =
                    run_mlp_sublayer(self, l, m, use_hybrid_ovl_e2, record_online_counts, stream);
                st != WARP_OK) {
                return st;
            }

            // 6. Final layer combine -> core.d_streams.
            if (self.qwen_trace_hooks_ != nullptr &&
                self.qwen_trace_hooks_->on_mlp_out != nullptr) {
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                self.qwen_trace_hooks_->on_mlp_out(
                    l, reinterpret_cast<const uint16_t*>(core.d_sublayer_out), m);
            }
            const hc::HcCombineParams mlp_c_p{
                .hyper_in = core.d_streams,
                .sublayer_out = core.d_sublayer_out,
                .injection_weights = core.d_inject_w,
                .hyper_out = core.d_streams,
                .num_tokens = m,
                .cfg = meta.hc_cfg,
            };
            if (const warp_status_t st = hc::hc_combine(mlp_c_p, stream); st != WARP_OK) {
                return st;
            }
            if (self.qwen_trace_hooks_ != nullptr &&
                self.qwen_trace_hooks_->on_layer_out != nullptr) {
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                self.qwen_trace_hooks_->on_layer_out(
                    l, reinterpret_cast<const uint16_t*>(core.d_streams), m);
            }
        }

        pool_step.mark_completed();
        return WARP_OK;
    }

    [[nodiscard]] static warp_status_t run_final_hc_mixer(Qwen4_35bBackend& self, int64_t rows,
                                                          __nv_bfloat16* d_out_bf16,
                                                          cudaStream_t stream) {
        const Qwen4_35bWeights::ModelMeta& meta = self.weights_->meta();
        auto& rt = self.weights_->runtime();
        const hc::HcFinalMixerParams fp{
            .hyper_in = self.scratch_.core.d_streams,
            .hidden_out = d_out_bf16,
            .num_tokens = rows,
            .weights = self.weights_->tensors().final_hc.to_hc_weights(),
            .cfg = meta.hc_cfg,
            .scratch = self.scratch_.hc_ple.d_hc_scratch,
            .scratch_bytes = self.scratch_.hc_ple.hc_scratch_bytes,
            .cublas_executor = &rt.cublaslt_executor(),
            .cublas_pipeline = &rt.cublaslt_pipeline(),
        };
        if (const warp_status_t st = hc::hc_final_mixer(fp, stream); st != WARP_OK) {
            return st;
        }
        if (self.qwen_trace_hooks_ != nullptr &&
            self.qwen_trace_hooks_->on_final_hc_out != nullptr) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            self.qwen_trace_hooks_->on_final_hc_out(reinterpret_cast<const uint16_t*>(d_out_bf16),
                                                    rows);
        }
        return WARP_OK;
    }
};

// ============================================================================
// Qwen4_35bBackend Lifecycle & Methods
// ============================================================================

Qwen4_35bBackend::Qwen4_35bBackend(PrivateTag) noexcept {}

Qwen4_35bBackend::~Qwen4_35bBackend() noexcept {
    invalidate_graphs();
    if (weights_ != nullptr) {
        (void)cudaStreamSynchronize(weights_->runtime().compute_stream());
        if (weights_->moe().copy_stream != nullptr) {
            (void)cudaStreamSynchronize(weights_->moe().copy_stream);
        }
    }
    drafter_.reset();
    if (expert_pool_ != nullptr) {
        expert_pool_->quiesce();
    }
    snapshot_cache_.reset();
    Qwen4_35bBackendOps::destroy_events(*this);
}

Result<std::unique_ptr<Qwen4_35bBackend>>
Qwen4_35bBackend::create(const Qwen4_35bOptions& options) {
    auto weights_res = Qwen4_35bWeights::load(options);
    if (!weights_res.ok()) {
        return Result<std::unique_ptr<Qwen4_35bBackend>>::failure(std::move(weights_res.error));
    }

    auto backend = std::make_unique<Qwen4_35bBackend>(PrivateTag{});
    backend->weights_ = std::move(*weights_res.value);
    backend->qwen_trace_hooks_ = options.qwen_trace_hooks;
    backend->external_layer_tap_va_ = options.external_layer_tap_va;

    const int max_decode_rows =
        std::max(options.scheduler.max_batch * static_cast<int>(qsa::kQsaMaxSpecWindow),
                 std::max(options.scheduler.max_batch, scheduler::kMaxFfDecodeRows));
    backend->limits_ = Limits{
        .max_batch = options.scheduler.max_batch,
        .max_chunk_tokens = options.scheduler.max_chunk_tokens,
        .max_decode_rows = max_decode_rows,
        .max_rows = std::max(options.scheduler.max_chunk_tokens, max_decode_rows),
        .max_logits_rows = std::max(options.scheduler.eval_lm_head_micro_batch, max_decode_rows),
        .max_context_tokens = options.scheduler.max_context_tokens,
        .enable_prefix_cache = options.scheduler.enable_prefix_cache,
    };
    backend->last_cfg_ = options.scheduler;

    const int64_t ple_eos = backend->weights_->meta().config.ple.eos_token_id;
    backend->slot_states_.assign(static_cast<size_t>(backend->limits_.max_batch),
                                 Qwen4SlotRecurrentState{});
    backend->ple_trackers_.clear();
    backend->ple_trackers_.reserve(static_cast<size_t>(backend->limits_.max_batch));
    for (int s = 0; s < backend->limits_.max_batch; ++s) {
        backend->slot_states_[static_cast<size_t>(s)].reset(ple_eos);
        backend->ple_trackers_.emplace_back(ple_eos);
    }

    if (const warp_status_t st = Qwen4_35bBackendOps::init_events(*backend); st != WARP_OK) {
        return Result<std::unique_ptr<Qwen4_35bBackend>>::failure(
            std::format("failed to initialize CUDA events (status={})", static_cast<int>(st)));
    }
    if (const warp_status_t st = Qwen4_35bBackendOps::init_host_ipc(*backend); st != WARP_OK) {
        return Result<std::unique_ptr<Qwen4_35bBackend>>::failure(std::format(
            "failed to initialize pinned host IPC buffers (status={})", static_cast<int>(st)));
    }
    if (const warp_status_t st = Qwen4_35bBackendOps::bind_transient_scratch(*backend);
        st != WARP_OK) {
        return Result<std::unique_ptr<Qwen4_35bBackend>>::failure(std::format(
            "failed to bind VA_Scratch transient budget (status={})", static_cast<int>(st)));
    }
    if (const warp_status_t st = Qwen4_35bBackendOps::init_snapshot_cache(*backend);
        st != WARP_OK) {
        return Result<std::unique_ptr<Qwen4_35bBackend>>::failure(std::format(
            "failed to initialize Qwen4SnapshotCache (status={})", static_cast<int>(st)));
    }

    // Create lazy CPU ExpertPool for HYBRID_ELASTIC Ovl_E2 cold-expert overlap.
    if (backend->weights_->moe().is_hybrid_elastic) {
        const warp_prober_result_t& pr = backend->weights_->runtime().prober_result();
        kernels::CpuMoeConfig cpu_cfg{};
        const uint32_t wcount = std::min<uint32_t>(pr.cpu_worker_count, WARP_PROBER_MAX_WORKERS);
        cpu_cfg.worker_cpu_ids.assign(pr.worker_cpu_ids, pr.worker_cpu_ids + wcount);
        cpu_cfg.lazy_start = true;
        cpu_cfg.spin_us = kExpertPoolSpinUs;
        backend->expert_pool_ = std::make_unique<kernels::ExpertPool>(std::move(cpu_cfg));
    }

    // Construct Phase 23 DFlash 2 block drafter when 'drafter/dflash2' + 'drafter/vocab' exist.
    const WarpFile& wf = backend->weights_->warp_file();
    if (wf.find_section(kSectionDrafterDflash2) != nullptr &&
        wf.find_section(kSectionDrafterVocab) != nullptr) {
        const bool start_enabled = (options.scheduler.speculative == WARP_SPECULATIVE_AUTO ||
                                    options.scheduler.speculative == WARP_SPECULATIVE_ENABLED);
        core::PipelineARuntime& rt = backend->weights_->runtime();
        speculative_dflash2::Dflash2Options dflash_opts{};
        dflash_opts.warp_file = &wf;
        dflash_opts.reservoir = &rt.reservoir();
        dflash_opts.quiescer = &rt.quiescer();
        dflash_opts.graphs_budget = &rt.graphs_budget();
        dflash_opts.cublaslt = &rt.cublaslt_executor();
        dflash_opts.cublaslt_pipeline = &rt.cublaslt_pipeline();
        dflash_opts.compute_stream = rt.compute_stream();
        dflash_opts.target_views = make_dflash2_target_views(backend->target_views());
        dflash_opts.sm_count = rt.prober_result().sm_count;
        dflash_opts.max_batch = static_cast<size_t>(std::max(1, options.scheduler.max_batch));
        dflash_opts.start_enabled = start_enabled;

        auto drafter_res = speculative_dflash2::DFlash2Drafter::create(dflash_opts);
        if (!drafter_res.ok()) {
            return Result<std::unique_ptr<Qwen4_35bBackend>>::failure(
                std::format("failed to create DFlash 2 drafter: {}", drafter_res.error));
        }
        backend->drafter_ = std::move(*drafter_res.value);
        backend->drafter_was_enabled_before_park_ = start_enabled;
    }

    return Result<std::unique_ptr<Qwen4_35bBackend>>::success(std::move(backend));
}

scheduler::BackendAttnGeometry Qwen4_35bBackend::attn_geometry() const noexcept {
    const Qwen4_35bWeights::ModelMeta& meta = weights_->meta();
    return scheduler::BackendAttnGeometry{
        .swa_attn_config = nullptr,
        .global_attn_config = nullptr,
        .num_swa_layers = 0,
        .num_global_layers = meta.config.schedule.num_qsa_layers,
        .num_transformer_layers = meta.config.text.num_hidden_layers,
        .lm_head_vocab_slices = meta.lm_head_vocab_slices,
        .final_logit_softcap = 0.0F,
        .supports_full_resident_graphs = false,
        .global_block_tokens_override = static_cast<int>(meta.qsa_kv_geom.tokens_per_kv_block),
        .has_recurrent_state = true,
    };
}

scheduler::BackendRuntimeRefs Qwen4_35bBackend::runtime_refs() noexcept {
    auto& arenas = weights_->arenas();
    auto& rt = weights_->runtime();
    return scheduler::BackendRuntimeRefs{
        .swa_kv_arena = nullptr,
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

scheduler::BackendOutputBuffers Qwen4_35bBackend::output_buffers() noexcept {
    return scheduler::BackendOutputBuffers{
        .d_decode_logits = scratch_.core.d_decode_logits,
        .d_prefill_norm = static_cast<uint16_t*>(static_cast<void*>(scratch_.core.d_final_hidden)),
        .max_logits_rows = limits_.max_logits_rows,
    };
}

speculative::NeuralDrafter* Qwen4_35bBackend::neural_drafter() noexcept {
    return drafter_.get();
}

void Qwen4_35bBackend::invalidate_graphs() noexcept {
    if (drafter_ != nullptr) {
        drafter_->invalidate_graphs();
    }
}

warp_status_t Qwen4_35bBackend::prepare_for_capture(int /*max_decode_rows*/, int max_kv_len,
                                                    cudaStream_t stream) {
    if (drafter_ != nullptr && drafter_->is_ready()) {
        return drafter_->prepare_for_capture(max_kv_len, stream);
    }
    return WARP_OK;
}

warp_status_t Qwen4_35bBackend::forward_prefill_chunk(const scheduler::PrefillRunArgs& args,
                                                      uint16_t* d_final_norm_bf16_out,
                                                      bool compute_all_norm_rows,
                                                      cudaStream_t stream) {
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    const Qwen4_35bConfig& cfg = weights_->meta().config;
    const int layer_begin = args.layer_range.layer_begin;
    const int layer_end =
        (args.layer_range.layer_end < 0) ? cfg.text.num_hidden_layers : args.layer_range.layer_end;
    if (layer_begin < 0 || layer_end > cfg.text.num_hidden_layers || layer_begin > layer_end) {
        return WARP_ERR_INVALID_ARG;
    }

    if (args.layer_range.run_embed) {
        if (const warp_status_t st =
                Qwen4_35bBackendOps::prepare_prefill_step_plan(*this, args, stream);
            st != WARP_OK) {
            return st;
        }
    }

    if (layer_begin < layer_end) {
        if (const warp_status_t st = Qwen4_35bBackendOps::run_transformer_layers(
                *this, layer_begin, layer_end, args.chunk_len, args.kv_len_after, args.d_positions,
                args.mrope.d_positions_3d, args.d_row_to_seq, nullptr, args.d_global_block_tables,
                args.max_global_blocks_per_seq, args.global_layer_stride_entries, args.mutate_state,
                /*is_spec_verify=*/false, stream);
            st != WARP_OK) {
            return st;
        }
    }

    if (args.layer_range.run_final_norm) {
        const bool need_all =
            compute_all_norm_rows ||
            (qwen_trace_hooks_ != nullptr && qwen_trace_hooks_->on_final_hc_out != nullptr);
        if (d_final_norm_bf16_out != nullptr || need_all) {
            __nv_bfloat16* const dst = (compute_all_norm_rows && d_final_norm_bf16_out != nullptr)
                                           ? reinterpret_cast<__nv_bfloat16*>(d_final_norm_bf16_out)
                                           : scratch_.core.d_final_hidden;
            if (const warp_status_t st =
                    Qwen4_35bBackendOps::run_final_hc_mixer(*this, args.chunk_len, dst, stream);
                st != WARP_OK) {
                return st;
            }
            if (d_final_norm_bf16_out != nullptr && !compute_all_norm_rows) {
                const size_t row_bytes =
                    static_cast<size_t>(cfg.text.hidden_size) * sizeof(__nv_bfloat16);
                const __nv_bfloat16* const last_row =
                    dst + (static_cast<size_t>(args.chunk_len - 1) *
                           static_cast<size_t>(cfg.text.hidden_size));
                if (reinterpret_cast<void*>(d_final_norm_bf16_out) !=
                    reinterpret_cast<const void*>(last_row)) {
                    if (const cudaError_t err =
                            cudaMemcpyAsync(d_final_norm_bf16_out, last_row, row_bytes,
                                            cudaMemcpyDeviceToDevice, stream);
                        err != cudaSuccess) {
                        return cuda_to_warp(err);
                    }
                }
            }
        }
    }
    return WARP_OK;
}

warp_status_t Qwen4_35bBackend::forward_decode_batch(const scheduler::DecodeRunArgs& args,
                                                     float* d_logits_out, cudaStream_t stream) {
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    const Qwen4_35bConfig& cfg = weights_->meta().config;
    const int layer_begin = args.layer_range.layer_begin;
    const int layer_end =
        (args.layer_range.layer_end < 0) ? cfg.text.num_hidden_layers : args.layer_range.layer_end;
    if (layer_begin < 0 || layer_end > cfg.text.num_hidden_layers || layer_begin > layer_end) {
        return WARP_ERR_INVALID_ARG;
    }

    if (args.layer_range.run_embed) {
        if (const warp_status_t st =
                Qwen4_35bBackendOps::prepare_decode_step_plan(*this, args, stream);
            st != WARP_OK) {
            return st;
        }
    }

    const int active_rows = step_plan_.active_rows;
    if (active_rows <= 0) {
        return WARP_OK;
    }

    if (layer_begin < layer_end) {
        if (external_layer_tap_va_ == nullptr && drafter_ != nullptr && drafter_->is_ready()) {
            drafter_->note_decode_tap_valid(static_cast<uint32_t>(active_rows) <=
                                            drafter_->layer_tap_config().decode_lane_capacity);
        }
        if (const warp_status_t st = Qwen4_35bBackendOps::run_transformer_layers(
                *this, layer_begin, layer_end, active_rows, args.max_kv_len, args.d_positions,
                nullptr, args.d_row_to_seq, args.d_kv_lens, args.d_global_block_tables,
                args.max_global_blocks_per_seq, args.global_layer_stride_entries, args.mutate_state,
                args.is_speculative_verify, stream);
            st != WARP_OK) {
            return st;
        }
    }

    if (args.layer_range.run_final_norm) {
        __nv_bfloat16* const d_hidden = scratch_.core.d_final_hidden;
        if (const warp_status_t st =
                Qwen4_35bBackendOps::run_final_hc_mixer(*this, active_rows, d_hidden, stream);
            st != WARP_OK) {
            return st;
        }
        if (args.d_final_norm_out_optional != nullptr) {
            const size_t copy_bytes = static_cast<size_t>(active_rows) *
                                      static_cast<size_t>(cfg.text.hidden_size) * sizeof(uint16_t);
            if (const cudaError_t err =
                    cudaMemcpyAsync(args.d_final_norm_out_optional, d_hidden, copy_bytes,
                                    cudaMemcpyDeviceToDevice, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }
        if (d_logits_out != nullptr) {
            if (const warp_status_t st = forward_lm_head_rows(
                    reinterpret_cast<const uint16_t*>(d_hidden), active_rows, d_logits_out, stream);
                st != WARP_OK) {
                return st;
            }
            if (args.trace_hooks != nullptr && args.trace_hooks->on_lm_head_logits != nullptr) {
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
                args.trace_hooks->on_lm_head_logits(d_logits_out, active_rows);
            }
        }
    }
    return WARP_OK;
}

warp_status_t Qwen4_35bBackend::forward_lm_head_rows(const uint16_t* d_norm_bf16, int64_t rows,
                                                     float* d_logits_f32_out, cudaStream_t stream) {
    if (d_logits_f32_out == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(limits_.max_logits_rows)) {
        return WARP_ERR_INVALID_ARG;
    }
    const __nv_bfloat16* const d_in = (d_norm_bf16 != nullptr)
                                          ? reinterpret_cast<const __nv_bfloat16*>(d_norm_bf16)
                                          : scratch_.core.d_final_hidden;
    const Qwen4_35bWeights::ModelMeta& meta = weights_->meta();
    const Fp8WeightView& lm = weights_->tensors().lm_head;
    auto& rt = weights_->runtime();
    const bool use_per_row_fp8 = (rows > 1LL && rows <= 16LL);

    if (use_per_row_fp8) {
        auto* const d_row_scales = static_cast<float*>(scratch_.core.d_lm_act_amax);
        if (const warp_status_t q_st =
                qwen4_act_fp8_per_row_bf16(d_in, scratch_.core.d_lm_act_fp8, d_row_scales,
                                           scratch_.core.d_lm_act_scale, rows, lm.k, stream);
            q_st != WARP_OK) {
            return q_st;
        }
    } else {
        if (const warp_status_t q_st = kernels::act_fp8_bf16(
                d_in, scratch_.core.d_lm_act_fp8, scratch_.core.d_lm_act_scale, rows, lm.k,
                scratch_.core.d_lm_act_amax, kernels::kActAmaxScratchBytes, stream);
            q_st != WARP_OK) {
            return q_st;
        }
    }

    const CublasLtAlgoKey& key =
        (rows <= 16LL) ? meta.lm_head_decode_key : meta.lm_head_prefill_key;
    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(rows),
        .weight = reinterpret_cast<const std::byte*>(lm.codes),
        .activation = reinterpret_cast<const std::byte*>(scratch_.core.d_lm_act_fp8),
        .output = reinterpret_cast<std::byte*>(d_logits_f32_out),
        .residual = nullptr,
        .weight_scales = reinterpret_cast<const std::byte*>(lm.d_scale_inv),
        .activation_scales = reinterpret_cast<const std::byte*>(scratch_.core.d_lm_act_scale),
        .alpha = 1.0F,
        .beta = 0.0F,
        .output_ld = static_cast<uint64_t>(lm.n),
    };
    if (const warp_status_t st =
            rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), key, ops, stream);
        st != WARP_OK) {
        return st;
    }
    if (use_per_row_fp8) {
        const auto* const d_row_scales = static_cast<const float*>(scratch_.core.d_lm_act_amax);
        return qwen4_scale_logits_rows_f32(d_logits_f32_out, d_row_scales, rows, lm.n, lm.n,
                                           stream);
    }
    return WARP_OK;
}

warp_status_t Qwen4_35bBackend::forward_lm_head_rows_slice(const uint16_t* d_norm_bf16,
                                                           int64_t rows, int slice_idx,
                                                           float* d_logits_f32_out,
                                                           cudaStream_t stream) {
    const Qwen4_35bWeights::ModelMeta& meta = weights_->meta();
    if (meta.lm_head_vocab_slices <= 1) {
        if (slice_idx != 0) {
            return WARP_ERR_INVALID_ARG;
        }
        return forward_lm_head_rows(d_norm_bf16, rows, d_logits_f32_out, stream);
    }
    if (d_logits_f32_out == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(limits_.max_logits_rows) || slice_idx < 0 ||
        slice_idx >= meta.lm_head_vocab_slices) {
        return WARP_ERR_INVALID_ARG;
    }

    const Fp8WeightView& lm = weights_->tensors().lm_head;
    const CublasLtAlgoKey& key =
        (rows <= 16LL) ? meta.lm_head_slice_decode_key : meta.lm_head_slice_prefill_key;
    const uint64_t slice_rows = key.n;
    const uint64_t col_offset = static_cast<uint64_t>(slice_idx) * slice_rows;
    const bool use_per_row_fp8 = (rows > 1LL && rows <= 16LL);

    if (slice_idx == 0 || !lm_head_act_quantized_) {
        const __nv_bfloat16* const d_in = (d_norm_bf16 != nullptr)
                                              ? reinterpret_cast<const __nv_bfloat16*>(d_norm_bf16)
                                              : scratch_.core.d_final_hidden;
        if (use_per_row_fp8) {
            auto* const d_row_scales = static_cast<float*>(scratch_.core.d_lm_act_amax);
            if (const warp_status_t q_st =
                    qwen4_act_fp8_per_row_bf16(d_in, scratch_.core.d_lm_act_fp8, d_row_scales,
                                               scratch_.core.d_lm_act_scale, rows, lm.k, stream);
                q_st != WARP_OK) {
                return q_st;
            }
        } else {
            if (const warp_status_t q_st = kernels::act_fp8_bf16(
                    d_in, scratch_.core.d_lm_act_fp8, scratch_.core.d_lm_act_scale, rows, lm.k,
                    scratch_.core.d_lm_act_amax, kernels::kActAmaxScratchBytes, stream);
                q_st != WARP_OK) {
                return q_st;
            }
        }
        lm_head_act_quantized_ = true;
    }
    if (slice_idx + 1 == meta.lm_head_vocab_slices) {
        lm_head_act_quantized_ = false;
    }

    auto& rt = weights_->runtime();
    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(rows),
        .weight = reinterpret_cast<const std::byte*>(lm.codes +
                                                     (col_offset * static_cast<uint64_t>(lm.k))),
        .activation = reinterpret_cast<const std::byte*>(scratch_.core.d_lm_act_fp8),
        .output = reinterpret_cast<std::byte*>(d_logits_f32_out + col_offset),
        .residual = nullptr,
        .weight_scales = reinterpret_cast<const std::byte*>(lm.d_scale_inv),
        .activation_scales = reinterpret_cast<const std::byte*>(scratch_.core.d_lm_act_scale),
        .alpha = 1.0F,
        .beta = 0.0F,
        .output_ld = static_cast<uint64_t>(lm.n),
    };
    if (const warp_status_t st =
            rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), key, ops, stream);
        st != WARP_OK) {
        return st;
    }
    if (use_per_row_fp8) {
        const auto* const d_row_scales = static_cast<const float*>(scratch_.core.d_lm_act_amax);
        return qwen4_scale_logits_rows_f32(d_logits_f32_out + col_offset, d_row_scales, rows,
                                           static_cast<int64_t>(slice_rows), lm.n, stream);
    }
    return WARP_OK;
}

warp_status_t Qwen4_35bBackend::RecurrentHooks::on_slot_allocated(size_t slot_idx,
                                                                  uint64_t /*request_id*/,
                                                                  cudaStream_t stream) noexcept {
    if (slot_idx >= owner_.slot_states_.size()) {
        return WARP_ERR_INVALID_ARG;
    }
    const Qwen4_35bConfig& cfg = owner_.weights_->meta().config;
    owner_.slot_states_[slot_idx].reset(cfg.ple.eos_token_id);
    owner_.ple_trackers_[slot_idx].reset(cfg.ple.eos_token_id);

    const Qwen4GpuResetSlotParams rp{
        .gdn_pool = &owner_.weights_->recurrent().gdn_pool,
        .slot_id = static_cast<int>(slot_idx),
        .d_ple_conv_state = owner_.weights_->ple_conv_slot_ptr(slot_idx),
        .ple_cfg = owner_.weights_->meta().ple_cfg,
        .d_qsa_tail_states_base = owner_.weights_->recurrent().d_qsa_tail_states,
        .num_qsa_layers = static_cast<uint32_t>(cfg.schedule.num_qsa_layers),
        .qsa_tail_slot_bytes = owner_.weights_->meta().qsa_tail_layout.bytes_per_slot_layer,
        .qsa_tail_layer_stride_bytes = owner_.weights_->recurrent().qsa_tail_layer_stride_bytes,
        .stream = (stream != nullptr) ? stream : owner_.weights_->runtime().compute_stream(),
    };
    if (const warp_status_t st = reset_qwen4_slot_device_state(rp); st != WARP_OK) {
        return st;
    }
    if (owner_.drafter_ != nullptr && owner_.drafter_->is_ready()) {
        return owner_.drafter_->on_slot_reset(static_cast<int>(slot_idx), rp.stream);
    }
    return WARP_OK;
}

void Qwen4_35bBackend::RecurrentHooks::on_slot_released(size_t slot_idx,
                                                        uint64_t request_id) noexcept {
    owner_.release_request_media(request_id);
    if (slot_idx < owner_.slot_states_.size()) {
        const int64_t ple_eos = owner_.weights_->meta().config.ple.eos_token_id;
        owner_.slot_states_[slot_idx].reset(ple_eos);
        owner_.ple_trackers_[slot_idx].reset(ple_eos);
    }
    if (owner_.drafter_ != nullptr && owner_.drafter_->is_ready()) {
        (void)owner_.drafter_->on_slot_reset(static_cast<int>(slot_idx), nullptr);
    }
}

warp_status_t
Qwen4_35bBackend::RecurrentHooks::on_prefix_hit_restore(size_t slot_idx, scheduler::PrefixHash key,
                                                        int hit_tokens, int32_t& out_mrope_delta,
                                                        cudaStream_t stream) noexcept {
    out_mrope_delta = 0;
    if (slot_idx >= owner_.slot_states_.size() || owner_.snapshot_cache_ == nullptr) {
        return WARP_ERR_NOT_FOUND;
    }
    const cudaStream_t s =
        (stream != nullptr) ? stream : owner_.weights_->runtime().compute_stream();
    const Qwen4GpuRestoreParams rp{
        .key = key,
        .gdn_pool = &owner_.weights_->recurrent().gdn_pool,
        .dst_slot_id = static_cast<int>(slot_idx),
        .d_ple_conv_state = owner_.weights_->ple_conv_slot_ptr(slot_idx),
        .compute_stream = s,
        .copy_stream = owner_.weights_->moe().copy_stream,
    };
    Qwen4SnapshotMetadata meta{};
    const warp_status_t st = owner_.snapshot_cache_->restore_snapshot(rp, meta);
    if (st != WARP_OK) {
        return st;
    }
    // Snapshot cache is sub-block-snapped (0 B QSA tail storage); unconditionally zero QSA tail
    // state on the target slot so no stale 0..3 tail from an earlier request can ever leak.
    const uint32_t n_qsa =
        static_cast<uint32_t>(owner_.weights_->meta().config.schedule.num_qsa_layers);
    const size_t slot_bytes = owner_.weights_->meta().qsa_tail_layout.bytes_per_slot_layer;
    const size_t stride = owner_.weights_->recurrent().qsa_tail_layer_stride_bytes;
    auto* const base = static_cast<std::byte*>(owner_.weights_->recurrent().d_qsa_tail_states);
    for (uint32_t l = 0U; l < n_qsa; ++l) {
        std::byte* const dst = base + (l * stride) + (slot_idx * slot_bytes);
        if (const cudaError_t err = cudaMemsetAsync(dst, 0, slot_bytes, s); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }
    owner_.slot_states_[slot_idx].restore_from(meta);
    owner_.ple_trackers_[slot_idx].restore(meta.ple_ngram_state);
    out_mrope_delta = meta.mrope_position_delta;
    if (owner_.drafter_ != nullptr && owner_.drafter_->is_ready()) {
        if (const warp_status_t dst =
                owner_.drafter_->on_prefix_hit_restore(static_cast<int>(slot_idx), hit_tokens, s);
            dst != WARP_OK) {
            return dst;
        }
    }
    return WARP_OK;
}

warp_status_t Qwen4_35bBackend::RecurrentHooks::on_prefix_publish_snapshot(
    size_t slot_idx, scheduler::PrefixHash key, int published_tokens, int32_t mrope_delta,
    cudaStream_t stream) noexcept {
    if (slot_idx >= owner_.slot_states_.size()) {
        return WARP_ERR_INVALID_ARG;
    }
    if (owner_.snapshot_cache_ == nullptr || owner_.snapshot_cache_->capacity_slots() == 0U) {
        return WARP_OK;
    }
    owner_.slot_states_[slot_idx].mrope_position_delta = mrope_delta;
    const Qwen4SnapshotMetadata meta{
        .ple_ngram_state = owner_.slot_states_[slot_idx].ple_ngram_state,
        .mrope_position_delta = mrope_delta,
        .published_tokens = published_tokens,
    };
    const Qwen4GpuPublishParams pp{
        .key = key,
        .meta = meta,
        .gdn_pool = &owner_.weights_->recurrent().gdn_pool,
        .slot_id = static_cast<int>(slot_idx),
        .d_ple_conv_state = owner_.weights_->ple_conv_slot_ptr(slot_idx),
        .compute_stream =
            (stream != nullptr) ? stream : owner_.weights_->runtime().compute_stream(),
        .copy_stream = owner_.weights_->moe().copy_stream,
    };
    return owner_.snapshot_cache_->publish_snapshot(pp);
}

bool Qwen4_35bBackend::RecurrentHooks::has_prefix_snapshot(
    scheduler::PrefixHash key) const noexcept {
    return (owner_.snapshot_cache_ != nullptr) && owner_.snapshot_cache_->has_snapshot(key);
}

void Qwen4_35bBackend::RecurrentHooks::on_prefix_snapshot_evicted(
    scheduler::PrefixHash key) noexcept {
    if (owner_.snapshot_cache_ != nullptr) {
        (void)owner_.snapshot_cache_->evict_key(key);
    }
}

void Qwen4_35bBackend::RecurrentHooks::clear_cache() noexcept {
    if (owner_.snapshot_cache_ != nullptr) {
        owner_.snapshot_cache_->clear();
    }
}

warp_status_t
Qwen4_35bBackend::on_slots_committed(std::span<const scheduler::SlotCommitDesc> commits,
                                     cudaStream_t stream) noexcept {
    if (expert_pool_ != nullptr) {
        expert_pool_->quiesce();
    }
    Qwen4_35bBackendOps::drain_pending_moe_gpu_timing(*this);
    if (const warp_status_t rst = weights_->verify_full_resident_moe(); rst != WARP_OK) {
        return rst;
    }

    const cudaStream_t s = (stream != nullptr) ? stream : weights_->runtime().compute_stream();
    const Qwen4_35bWeights::ModelMeta& meta = weights_->meta();
    const Qwen4_35bConfig& cfg = meta.config;
    const int max_spec = static_cast<int>(weights_->recurrent().max_spec_steps);

    // 1. Atomic speculative commit/rollback across GDN + PLE + QSA.
    std::vector<int32_t> spec_slots;
    std::vector<int32_t> spec_accepts;
    spec_slots.reserve(commits.size());
    spec_accepts.reserve(commits.size());
    for (const scheduler::SlotCommitDesc& c : commits) {
        if (c.slot_idx >= slot_states_.size()) {
            continue;
        }
        slot_states_[c.slot_idx].kv_len = c.kv_len_after;
        if (c.is_speculative || ple_trackers_[c.slot_idx].pending_count() > 0U) {
            const int32_t acc = std::clamp(c.committed_tokens, 0, max_spec);
            if (ple_trackers_[c.slot_idx].pending_count() > 0U) {
                if (const warp_status_t pst =
                        ple_trackers_[c.slot_idx].commit_tokens(static_cast<size_t>(acc));
                    pst != WARP_OK) {
                    return pst;
                }
                slot_states_[c.slot_idx].ple_ngram_state = ple_trackers_[c.slot_idx].state();
            }
            spec_slots.push_back(static_cast<int32_t>(c.slot_idx));
            spec_accepts.push_back(acc);
        }
    }

    if (!spec_slots.empty()) {
        if (max_spec <= 0) {
            return WARP_ERR_INVALID_ARG;
        }
        const size_t b = spec_slots.size();
        const int num_gdn = cfg.schedule.num_gdn_layers;
        const gdn::GdnStatePool& gdn_pool = weights_->recurrent().gdn_pool;
        std::byte* const hm = host_ipc_.h_step_meta + step_plan_.off_commit_meta;
        std::byte* const dm = scratch_.core.d_step_meta + step_plan_.off_commit_meta;

        size_t off = 0U;
        const size_t off_sids = append_aligned(off, b * sizeof(int32_t), 16U);
        const size_t off_accs = append_aligned(off, b * sizeof(int32_t), 16U);
        const size_t off_gs =
            append_aligned(off, static_cast<size_t>(num_gdn) * b * sizeof(float*), 16U);
        const size_t off_gc =
            append_aligned(off, static_cast<size_t>(num_gdn) * b * sizeof(float*), 16U);
        const size_t off_gcm =
            append_aligned(off, static_cast<size_t>(num_gdn) * b * sizeof(void*), 16U);

        std::memcpy(hm + off_sids, spec_slots.data(), b * sizeof(int32_t));
        std::memcpy(hm + off_accs, spec_accepts.data(), b * sizeof(int32_t));
        auto** gs_h = reinterpret_cast<float**>(hm + off_gs);
        auto** gc_h = reinterpret_cast<float**>(hm + off_gc);
        auto** gcm_h = reinterpret_cast<const void**>(hm + off_gcm);
        for (int gl = 0; gl < num_gdn; ++gl) {
            for (size_t i = 0U; i < b; ++i) {
                const int slot = spec_slots[i];
                const size_t idx = (static_cast<size_t>(gl) * b) + i;
                auto sva = gdn_pool.slot_state_va(slot, gl);
                auto cva = gdn_pool.slot_conv_va(slot, gl);
                auto cmva = gdn_pool.commit_row_va(slot, 0, gl);
                if (!sva.ok() || !cva.ok() || !cmva.ok()) {
                    return WARP_ERR_INTERNAL;
                }
                gs_h[idx] = reinterpret_cast<float*>(static_cast<uintptr_t>(*sva.value));
                gc_h[idx] = reinterpret_cast<float*>(static_cast<uintptr_t>(*cva.value));
                gcm_h[idx] = reinterpret_cast<const void*>(static_cast<uintptr_t>(*cmva.value));
            }
        }
        if (const cudaError_t err = cudaMemcpyAsync(dm, hm, off, cudaMemcpyHostToDevice, s);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }

        const auto* d_sids = reinterpret_cast<const int32_t*>(dm + off_sids);
        const auto* d_accs = reinterpret_cast<const int32_t*>(dm + off_accs);
        auto* const d_gs = reinterpret_cast<float* const*>(dm + off_gs);
        auto* const d_gc = reinterpret_cast<float* const*>(dm + off_gc);
        auto* const d_gcm = reinterpret_cast<const void* const*>(dm + off_gcm);

        const PdlScope pdl_scope;
        for (int gl = 0; gl < num_gdn; ++gl) {
            const size_t base = static_cast<size_t>(gl) * b;
            const gdn::GdnCommitReplayParams cp{
                .d_state_ptrs = d_gs + base,
                .d_conv_ptrs = d_gc + base,
                .d_commit_row_ptrs = d_gcm + base,
                .d_accept_counts = d_accs,
                .batch_size = static_cast<int>(b),
                .max_spec_steps = max_spec,
                .cfg = meta.gdn_cfg,
            };
            if (const warp_status_t st = gdn::gdn_commit_replay(cp, s); st != WARP_OK) {
                return st;
            }
        }

        const ple::PleConvRollbackParams prp{
            .d_conv_state = weights_->recurrent().d_ple_conv_state,
            .d_staged_inputs = weights_->recurrent().d_ple_conv_stage,
            .d_slot_ids = d_sids,
            .d_accept_counts = d_accs,
            .batch_size = static_cast<int32_t>(b),
            .max_slots = limits_.max_batch,
            .max_spec_steps = max_spec,
            .cfg = meta.ple_cfg,
        };
        if (const warp_status_t st = ple::ple_conv_commit_or_rollback(prp, s); st != WARP_OK) {
            return st;
        }

        for (int ql = 0; ql < cfg.schedule.num_qsa_layers; ++ql) {
            const qsa::QsaRollbackParams qrp{
                .d_tail_states = weights_->qsa_tail_layer_ptr(ql),
                .d_slot_ids = d_sids,
                .d_accept_counts = d_accs,
                .batch_size = static_cast<int>(b),
                .max_spec_steps = qsa::kQsaMaxSpecWindow,
                .cfg = meta.qsa_cfg,
            };
            if (const warp_status_t st = qsa::qsa_rollback_slot(qrp, s); st != WARP_OK) {
                return st;
            }
        }
    }

    // 2. Flush MoE online counts & submit/commit asynchronous hot-expert promotions.
    Qwen4_35bWeights::MoeState& moe = weights_->moe();
    if (!moe.is_hybrid_elastic || !telemetry_.online_counts_dirty || moe.moe_arena == nullptr) {
        return WARP_OK;
    }
    const size_t total_experts =
        static_cast<size_t>(cfg.text.num_hidden_layers) * static_cast<size_t>(cfg.moe.num_experts);
    const size_t counts_bytes = total_experts * sizeof(uint32_t);
    if (const cudaError_t err =
            cudaMemcpyAsync(host_ipc_.h_online_counts_pinned, moe.d_online_counts, counts_bytes,
                            cudaMemcpyDeviceToHost, s);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaMemsetAsync(moe.d_online_counts, 0, counts_bytes, s);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaStreamSynchronize(s); err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    telemetry_.online_counts_dirty = false;

    MoeArena& arena = *moe.moe_arena;
    if (const warp_status_t st = arena.record_activations(
            std::span<const uint32_t>(host_ipc_.h_online_counts_pinned, total_experts));
        st != WARP_OK) {
        return st;
    }
    const auto compute_vmm = reinterpret_cast<VmmStreamHandle>(s);
    const auto copy_vmm = reinterpret_cast<VmmStreamHandle>(moe.copy_stream);
    if (auto commit_out = arena.poll_and_commit_promotions(compute_vmm); !commit_out.ok()) {
        return commit_out.status;
    }
    if (auto sub_out = arena.submit_pending_promotions(copy_vmm, compute_vmm); !sub_out.ok()) {
        return sub_out.status;
    }
    return WARP_OK;
}

warp_status_t Qwen4_35bBackend::reconfigure(const scheduler::SchedulerConfig& new_cfg,
                                            size_t /*new_swa_max_pages*/,
                                            size_t new_global_max_pages) {
    if (weights_ == nullptr) {
        return WARP_ERR_INTERNAL;
    }
    if (new_cfg.speculative == WARP_SPECULATIVE_ENABLED && drafter_ == nullptr) {
        return WARP_ERR_UNSUPPORTED;
    }
    invalidate_graphs();
    if (expert_pool_ != nullptr) {
        expert_pool_->quiesce();
    }
    (void)cudaStreamSynchronize(weights_->runtime().compute_stream());
    if (weights_->moe().copy_stream != nullptr) {
        (void)cudaStreamSynchronize(weights_->moe().copy_stream);
    }

    const qsa::QsaKvCodec old_codec = weights_->meta().qsa_cfg.kv_codec;
    const Limits old_limits = limits_;
    const bool prev_drafter_before_park = drafter_was_enabled_before_park_;
    const bool had_drafter = (drafter_ != nullptr) && drafter_->is_ready();
    const bool want_drafter =
        (drafter_ != nullptr) && (new_cfg.speculative == WARP_SPECULATIVE_AUTO ||
                                  new_cfg.speculative == WARP_SPECULATIVE_ENABLED);

    scheduler::SchedulerConfig old_cfg = last_cfg_;
    old_cfg.kv_codec =
        (old_codec == qsa::QsaKvCodec::Int8) ? WARP_KV_CODEC_INT8 : WARP_KV_CODEC_NVFP4_FWHT256;
    old_cfg.vision_mode = weights_->vision().mode;
    old_cfg.ple_placement = (weights_->ple_backing().placement == ple::PlePlacement::HostRam)
                                ? WARP_PLE_PLACEMENT_HOST_RAM
                                : WARP_PLE_PLACEMENT_NVME_IOURING;
    old_cfg.moe_max_pages = weights_->moe().active_moe_pages;
    if (had_drafter) {
        old_cfg.speculative = WARP_SPECULATIVE_ENABLED;
    } else if (weights_->recurrent().max_spec_steps == 0U) {
        old_cfg.speculative = WARP_SPECULATIVE_DISABLED;
    } else {
        old_cfg.speculative = WARP_SPECULATIVE_SUFFIX_ONLY;
    }
    const size_t old_global_max_pages = weights_->arenas().global_kv_arena.max_pages();

    // Disable-first: release drafter VRAM/pinned pages before growing KV/GDN/MoE/vision.
    const bool disable_drafter_first = !weights_parked_ && had_drafter &&
                                       (!want_drafter || new_cfg.max_batch != old_limits.max_batch);
    if (disable_drafter_first) {
        if (const warp_status_t dst = drafter_->set_enabled(false); dst != WARP_OK) {
            return dst;
        }
    }

    if (const warp_status_t st =
            weights_->reconfigure(new_cfg, new_global_max_pages, weights_parked_);
        st != WARP_OK) {
        if (disable_drafter_first) {
            (void)drafter_->set_enabled(true);
        }
        return st;
    }

    auto rollback_backend = [&]() noexcept {
        if (drafter_ != nullptr && drafter_->is_ready()) {
            drafter_->invalidate_graphs();
            (void)drafter_->set_enabled(false);
        }
        (void)weights_->reconfigure(old_cfg, old_global_max_pages, weights_parked_);
        limits_ = old_limits;
        last_cfg_ = old_cfg;
        (void)Qwen4_35bBackendOps::init_host_ipc(*this);
        (void)Qwen4_35bBackendOps::bind_transient_scratch(*this);
        const int64_t ple_eos = weights_->meta().config.ple.eos_token_id;
        slot_states_.assign(static_cast<size_t>(limits_.max_batch), Qwen4SlotRecurrentState{});
        ple_trackers_.clear();
        ple_trackers_.reserve(static_cast<size_t>(limits_.max_batch));
        for (int s = 0; s < limits_.max_batch; ++s) {
            slot_states_[static_cast<size_t>(s)].reset(ple_eos);
            ple_trackers_.emplace_back(ple_eos);
        }
        snapshot_cache_.reset();
        (void)Qwen4_35bBackendOps::init_snapshot_cache(*this);
        if (drafter_ != nullptr) {
            drafter_->update_target_views(make_dflash2_target_views(target_views()));
            (void)drafter_->resize_slots(static_cast<size_t>(std::max(1, old_limits.max_batch)));
            if (!weights_parked_ && had_drafter) {
                (void)drafter_->set_enabled(true);
            }
        }
        drafter_was_enabled_before_park_ = prev_drafter_before_park;
    };

    const int new_max_decode =
        std::max(new_cfg.max_batch * static_cast<int>(qsa::kQsaMaxSpecWindow),
                 std::max(new_cfg.max_batch, scheduler::kMaxFfDecodeRows));
    limits_ = Limits{
        .max_batch = new_cfg.max_batch,
        .max_chunk_tokens = new_cfg.max_chunk_tokens,
        .max_decode_rows = new_max_decode,
        .max_rows = std::max(new_cfg.max_chunk_tokens, new_max_decode),
        .max_logits_rows = std::max(new_cfg.eval_lm_head_micro_batch, new_max_decode),
        .max_context_tokens = new_cfg.max_context_tokens,
        .enable_prefix_cache = new_cfg.enable_prefix_cache,
    };

    const bool dims_changed = (limits_.max_batch != old_limits.max_batch) ||
                              (limits_.max_rows != old_limits.max_rows) ||
                              (limits_.max_logits_rows != old_limits.max_logits_rows) ||
                              (limits_.max_context_tokens != old_limits.max_context_tokens);
    if (dims_changed) {
        if (const warp_status_t st = Qwen4_35bBackendOps::init_host_ipc(*this); st != WARP_OK) {
            rollback_backend();
            return st;
        }
        if (const warp_status_t st = Qwen4_35bBackendOps::bind_transient_scratch(*this);
            st != WARP_OK) {
            rollback_backend();
            return st;
        }
        const int64_t ple_eos = weights_->meta().config.ple.eos_token_id;
        slot_states_.assign(static_cast<size_t>(limits_.max_batch), Qwen4SlotRecurrentState{});
        ple_trackers_.clear();
        ple_trackers_.reserve(static_cast<size_t>(limits_.max_batch));
        for (int s = 0; s < limits_.max_batch; ++s) {
            slot_states_[static_cast<size_t>(s)].reset(ple_eos);
            ple_trackers_.emplace_back(ple_eos);
        }
    }

    const bool snap_resize = (limits_.max_batch != old_limits.max_batch) ||
                             (limits_.enable_prefix_cache != old_limits.enable_prefix_cache);
    const bool codec_changed = (weights_->meta().qsa_cfg.kv_codec != old_codec);
    if (snap_resize) {
        snapshot_cache_.reset();
        if (const warp_status_t st = Qwen4_35bBackendOps::init_snapshot_cache(*this);
            st != WARP_OK) {
            rollback_backend();
            return st;
        }
    } else if (codec_changed && snapshot_cache_ != nullptr) {
        snapshot_cache_->clear();
    }

    // Enable-last: refresh target views, resize KV rings, and never map drafter VRAM while parked.
    if (drafter_ != nullptr) {
        drafter_->update_target_views(make_dflash2_target_views(target_views()));
        if (const warp_status_t rst =
                drafter_->resize_slots(static_cast<size_t>(std::max(1, new_cfg.max_batch)));
            rst != WARP_OK) {
            rollback_backend();
            return rst;
        }
        if (!weights_parked_ && want_drafter && !drafter_->is_ready()) {
            if (const warp_status_t dst = drafter_->set_enabled(true); dst != WARP_OK) {
                rollback_backend();
                return dst;
            }
        }
    }
    drafter_was_enabled_before_park_ = want_drafter;
    last_cfg_ = new_cfg;
    return WARP_OK;
}

void Qwen4_35bBackend::on_weights_parked() noexcept {
    invalidate_graphs();
    if (expert_pool_ != nullptr) {
        expert_pool_->quiesce();
    }
    if (!weights_parked_) {
        drafter_was_enabled_before_park_ = (drafter_ != nullptr && drafter_->is_ready());
    }
    if (drafter_ != nullptr && drafter_->is_ready()) {
        (void)drafter_->set_enabled(false);
    }
    recurrent_hooks_.clear_cache();
    weights_->on_weights_parked();
    weights_parked_ = true;
}

warp_status_t Qwen4_35bBackend::on_weights_reactivated() noexcept {
    if (const warp_status_t st = weights_->on_weights_reactivated(); st != WARP_OK) {
        return st;
    }
    if (drafter_ != nullptr) {
        drafter_->update_target_views(make_dflash2_target_views(target_views()));
        if (drafter_was_enabled_before_park_) {
            if (const warp_status_t dst = drafter_->set_enabled(true); dst != WARP_OK) {
                weights_->on_weights_parked();
                return dst;
            }
        }
    }
    drafter_was_enabled_before_park_ = false;
    weights_parked_ = false;
    return WARP_OK;
}

scheduler::BackendMemoryStats Qwen4_35bBackend::memory_stats() const noexcept {
    const Qwen4_35bConfig& cfg = weights_->meta().config;
    const MoeArena* arena = weights_->moe().moe_arena.get();
    const gdn::GdnStatePoolMetrics gdn_m = weights_->recurrent().gdn_pool.metrics();
    const uint64_t gdn_snap_pinned =
        (snapshot_cache_ != nullptr) ? snapshot_cache_->pinned_slab_reserved_bytes() : 0ULL;
    const bool drafter_ready = (drafter_ != nullptr && drafter_->is_ready());
    return scheduler::BackendMemoryStats{
        .persistent_scratch_bytes = weights_->persistent_scratch_bytes(),
        .vram_moe_bytes = (arena != nullptr)
                              ? (static_cast<uint64_t>(arena->stats().mapped_pages) * kVmmPageBytes)
                              : 0ULL,
        .vram_drafter_bytes = drafter_ready ? drafter_->vram_bytes() : 0ULL,
        .vram_vision_bytes = weights_->vram_vision_bytes(),
        .pinned_vision_bytes = weights_->pinned_vision_bytes(),
        .moe_hot_experts =
            (arena != nullptr) ? static_cast<uint32_t>(arena->stats().hot_expert_count) : 0U,
        .moe_total_experts = static_cast<uint32_t>(cfg.text.num_hidden_layers) *
                             static_cast<uint32_t>(cfg.moe.num_experts),
        .vram_gdn_bytes = gdn_m.vram_bytes,
        .pinned_gdn_snapshot_bytes = gdn_snap_pinned,
        .host_ple_bytes = weights_->ple_backing().host_ple_bytes,
        .pinned_drafter_bytes = drafter_ready ? drafter_->pinned_bytes() : 0ULL,
        .vram_drafter_slot_bytes = drafter_ready ? drafter_->vram_slot_ring_bytes() : 0ULL,
    };
}

void Qwen4_35bBackend::fill_backend_metrics(scheduler::EngineMetrics& out) const noexcept {
    Qwen4_35bBackendOps::drain_pending_moe_gpu_timing(*this);
    out.moe.gpu_time_us = moe_gpu_time_us_;
    out.moe.cpu_time_us = telemetry_.moe_cpu_time_us;
    out.moe.cold_experts_total = telemetry_.moe_cold_experts_total;
    if (snapshot_cache_ != nullptr) {
        snapshot_cache_->fill_gdn_cache_metrics(out);
    }
}

scheduler::BackendMediaInfo Qwen4_35bBackend::media_info() const noexcept {
    const warp_vision_mode_t active =
        weights_->has_vision_weights() ? weights_->vision().mode : WARP_VISION_MODE_DISABLED;
    return weights_->meta().config.make_backend_media_info<scheduler::BackendMediaInfo>(active);
}

warp_status_t
Qwen4_35bBackend::encode_request_media(uint64_t request_id,
                                       std::span<const scheduler::MediaSpanDesc> media_spans,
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

    const Qwen4VisionMetaConfig& vcfg = weights_->meta().config.vision;
    const encoders::qwen_vit::QwenViTConfig& vit_cfg = weights_->vision().vit_cfg;

    std::vector<encoders::qwen_vit::QwenVisionImageInput> images;
    std::vector<Qwen4ImageGrid> grids;
    std::vector<scheduler::EncodedMediaScatter> scatters;
    images.reserve(media_spans.size());
    grids.reserve(media_spans.size());
    scatters.reserve(media_spans.size());

    size_t embed_row_cursor = 0U;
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
        auto grid_res = make_qwen4_image_grid(span, static_cast<int32_t>(vcfg.patch_size),
                                              static_cast<int32_t>(vcfg.spatial_merge_size));
        if (!grid_res.ok()) {
            return WARP_ERR_INVALID_ARG;
        }
        images.push_back(encoders::qwen_vit::QwenVisionImageInput{
            .rgb8_host = reinterpret_cast<const uint8_t*>(span.host_bytes),
            .height = span.dim0,
            .width = span.dim1,
        });
        grids.push_back(*grid_res.value);
        scatters.push_back(scheduler::EncodedMediaScatter{
            .token_offset = span.token_offset,
            .token_count = span.token_count,
            .embed_row_offset = embed_row_cursor,
        });
        embed_row_cursor += static_cast<size_t>(span.token_count);
    }

    uint32_t total_patches = 0U;
    uint32_t total_merged = 0U;
    if (const warp_status_t vst = encoders::qwen_vit::QwenViT::validate_images(
            vit_cfg, images, total_patches, total_merged);
        vst != WARP_OK) {
        return vst;
    }
    if (static_cast<size_t>(total_merged) != embed_row_cursor) {
        return WARP_ERR_INVALID_ARG;
    }

    const size_t embed_bytes = static_cast<size_t>(total_merged) *
                               static_cast<size_t>(weights_->meta().config.text.hidden_size) *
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

    core::PipelineARuntime& rt = weights_->runtime();
    const cudaStream_t compute_s = (stream != nullptr) ? stream : rt.compute_stream();
    const cudaStream_t copy_s = weights_->moe().copy_stream;
    const bool vram_mode = (weights_->vision().mode == WARP_VISION_MODE_VRAM);
    const cudaEvent_t rgb8_done_ev = vram_mode ? events_.ev_rgb8_dma_done : nullptr;

    const encoders::qwen_vit::EncoderPreemptHooks preempt_hooks{
        .pipe_b_pending = rt.pipe_b_pending(),
        .pipe_a_preempt_yields = rt.pipe_a_preempt_yields(),
        .safe_point_pending = rt.safe_point_pending(),
        .yield_mu = rt.yield_mu(),
        .yield_cv = rt.yield_cv(),
        .pipe_b_active_models = rt.pipe_b_active_models(),
        .green_ctx_active = rt.green_ctx_active(),
        .sm_count = static_cast<int>(rt.prober_result().sm_count),
    };

    // Give QwenViT full VA_Scratch transient capacity before text prefill begins.
    rt.scratch_arena().reset_all();
    auto* d_out_embeds = reinterpret_cast<__nv_bfloat16*>(emb_arena.base_va());
    encoders::qwen_vit::QwenViTRunStats stats{};
    const auto t0 = std::chrono::steady_clock::now();
    const warp_status_t enc_st = encoders::qwen_vit::QwenViT::encode(
        vit_cfg, weights_->vision().weight_source, images, d_out_embeds, rt.scratch_arena(),
        rt.cublaslt_executor(), rt.cublaslt_pipeline(), compute_s, copy_s, &preempt_hooks,
        rgb8_done_ev, nullptr, &stats);
    const auto t1 = std::chrono::steady_clock::now();
    if (enc_st != WARP_OK) {
        (void)cudaStreamSynchronize(compute_s);
        (void)Qwen4_35bBackendOps::bind_transient_scratch(*this);
        if (emb_arena.mapped_pages() > 0U) {
            (void)emb_arena.unmap_range(0U, emb_arena.mapped_pages());
        }
        return enc_st;
    }

    if (vram_mode && rgb8_done_ev != nullptr) {
        if (const cudaError_t err = cudaEventSynchronize(rgb8_done_ev); err != cudaSuccess) {
            (void)cudaStreamSynchronize(compute_s);
            (void)Qwen4_35bBackendOps::bind_transient_scratch(*this);
            if (emb_arena.mapped_pages() > 0U) {
                (void)emb_arena.unmap_range(0U, emb_arena.mapped_pages());
            }
            return cuda_to_warp(err);
        }
    }

    // Re-bind transient VA_Scratch slices after QwenViT borrowed/reset scratch marks.
    if (const warp_status_t bst = Qwen4_35bBackendOps::bind_transient_scratch(*this);
        bst != WARP_OK) {
        if (emb_arena.mapped_pages() > 0U) {
            (void)emb_arena.unmap_range(0U, emb_arena.mapped_pages());
        }
        return bst;
    }

    const uint64_t elapsed_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    metrics_out.vision_images_total += static_cast<uint64_t>(media_spans.size());
    metrics_out.vision_encode_time_us += elapsed_us;
    if (stats.borrowed_pages > 0U) {
        metrics_out.encoder_borrow_count += 1ULL;
        metrics_out.encoder_borrow_time_us += stats.borrow_time_us;
    }

    active_media_request_id_ = request_id;
    encoded_media_scatters_ = std::move(scatters);
    active_image_grids_ = std::move(grids);
    return WARP_OK;
}

void Qwen4_35bBackend::release_request_media(uint64_t request_id) noexcept {
    if (active_media_request_id_.has_value() && *active_media_request_id_ == request_id) {
        active_media_request_id_.reset();
        encoded_media_scatters_.clear();
        active_image_grids_.clear();
        VirtualArena& emb_arena = weights_->arenas().vision_embed_arena;
        if (emb_arena.valid() && emb_arena.mapped_pages() > 0U) {
            (void)emb_arena.unmap_range(0U, emb_arena.mapped_pages());
        }
    }
}

Qwen4TargetViews Qwen4_35bBackend::target_views() const noexcept {
    const Qwen4_35bWeights::ModelMeta& meta = weights_->meta();
    const Qwen4_35bWeights::TensorViews& tv = weights_->tensors();
    const bool use_drafter_tap =
        (external_layer_tap_va_ == nullptr) && (drafter_ != nullptr) && drafter_->is_ready();
    return Qwen4TargetViews{
        .d_lm_head_fp8 = tv.lm_head.codes,
        .d_lm_head_scale_inv = tv.lm_head.d_scale_inv,
        .d_embed_tokens_bf16 = tv.embed_table_dev,
        .embed_is_uva = tv.embed_is_uva,
        .vocab_size = meta.config.vocab.vocab_size,
        .hidden_size = meta.config.text.hidden_size,
        .layer_tap_va = use_drafter_tap ? drafter_->layer_tap_va() : external_layer_tap_va_,
        .layer_tap_cfg = use_drafter_tap ? drafter_->layer_tap_config() : meta.layer_tap_cfg,
    };
}

Result<std::unique_ptr<scheduler::PipeAEngineFacade>>
create_qwen4_35b_engine(const Qwen4_35bOptions& options,
                        const scheduler::RunnerTraceHooks* trace_hooks) {
    auto backend_res = Qwen4_35bBackend::create(options);
    if (!backend_res.ok()) {
        return Result<std::unique_ptr<scheduler::PipeAEngineFacade>>::failure(
            std::move(backend_res.error));
    }
    return scheduler::SchedulerPipeA::create(std::move(*backend_res.value), options.scheduler,
                                             trace_hooks);
}

} // namespace warp::models::qwen4_35b
