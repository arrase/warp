#include "gemma4_12b_runner.hpp"

#include "warp/attn/attn.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/scheduler/scheduler_core.hpp"
#include "warp/scheduler/scheduler_pipe_a.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <string>
#include <utility>

namespace warp::models::gemma4_12b {
namespace {

inline constexpr uint64_t kScratchAlign = 256ULL;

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

[[nodiscard]] attn::AttnKvTableDeviceView
make_layer_kv_view(const Gemma4LayerWeights& layer, const Gemma4_12bWeights& weights,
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

Result<std::unique_ptr<Gemma4_12bBackend>>
Gemma4_12bBackend::create(const Gemma4_12bOptions& options) {
    auto weights_res = Gemma4_12bWeights::load(options);
    if (!weights_res.ok()) {
        return Result<std::unique_ptr<Gemma4_12bBackend>>::failure(std::move(weights_res.error));
    }

    auto backend = std::make_unique<Gemma4_12bBackend>(PrivateTag{}, std::move(*weights_res.value));
    backend->current_cfg_ = options.scheduler;
    if (const warp_status_t st = backend->alloc_scratch_buffers(options.scheduler); st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_12bBackend>>::failure(std::format(
            "failed to allocate Gemma 4 12B VA_Scratch buffers (status={})", static_cast<int>(st)));
    }

    if (const warp_status_t st = backend->prepare_for_capture(
            static_cast<int>(backend->max_w4a16_m_), options.scheduler.max_context_tokens, nullptr);
        st != WARP_OK) {
        return Result<std::unique_ptr<Gemma4_12bBackend>>::failure(
            std::format("failed to prepare Gemma 4 12B attention/W4A16 kernels (status={})",
                        static_cast<int>(st)));
    }

    return Result<std::unique_ptr<Gemma4_12bBackend>>::success(std::move(backend));
}

warp_status_t Gemma4_12bBackend::alloc_scratch_buffers(const scheduler::SchedulerConfig& cfg) {
    const Gemma4_12bConfig& mc = weights_->config();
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
    const auto h = static_cast<size_t>(mc.dims.hidden_size);
    const auto ffn = static_cast<size_t>(mc.dims.intermediate_size);
    const auto swa_qkv =
        static_cast<size_t>(mc.dims.num_attention_heads + (2 * mc.num_key_value_heads)) *
        static_cast<size_t>(mc.head_dim);
    const auto global_qk =
        static_cast<size_t>(mc.dims.num_attention_heads + mc.num_global_key_value_heads) *
        static_cast<size_t>(mc.global_head_dim);
    const size_t max_qkv_cols = std::max(swa_qkv, global_qk);
    const size_t max_q_cols = static_cast<size_t>(mc.dims.num_attention_heads) *
                              static_cast<size_t>(std::max(mc.head_dim, mc.global_head_dim));
    const auto rows_u = static_cast<size_t>(max_rows);

    ScratchArena& scratch = weights_->scratch_arena();
    scratch.reset_all();
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, d_residual_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, d_norm_bf16_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * max_qkv_cols, d_qkv_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * max_q_cols, d_q_rot_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * max_q_cols, d_attn_out_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * h, d_o_out_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * ffn * 2U, d_gate_up_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            alloc_scratch_typed(scratch, static_cast<size_t>(max_w4a16_m_) * ffn, d_geglu_bf16_);
        st != WARP_OK) {
        return st;
    }

    const size_t max_q8_k = std::max({h, max_q_cols, ffn});
    if (const warp_status_t st = alloc_scratch_typed(scratch, rows_u * max_q8_k, d_q8_codes_);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch_typed(
            scratch, rows_u * (max_q8_k / static_cast<size_t>(kernels::kQuantGroupSize)),
            d_q8_scales_);
        st != WARP_OK) {
        return st;
    }

    const int sm_count = static_cast<int>(weights_->prober_result().sm_count);
    d_w4a16_scratch_bytes_ = std::max({
        kernels::w4a16_decode_scratch_bytes(max_w4a16_m_, static_cast<int64_t>(swa_qkv),
                                            mc.dims.hidden_size, sm_count),
        kernels::w4a16_decode_scratch_bytes(max_w4a16_m_, static_cast<int64_t>(global_qk),
                                            mc.dims.hidden_size, sm_count),
        kernels::w4a16_decode_scratch_bytes(max_w4a16_m_, mc.dims.hidden_size,
                                            static_cast<int64_t>(max_q_cols), sm_count),
        kernels::w4a16_decode_scratch_bytes(max_w4a16_m_, static_cast<int64_t>(ffn * 2U),
                                            mc.dims.hidden_size, sm_count),
        kernels::w4a16_decode_scratch_bytes(max_w4a16_m_, mc.dims.hidden_size,
                                            static_cast<int64_t>(ffn), sm_count),
    });
    if (d_w4a16_scratch_bytes_ > 0U) {
        auto sl = scratch.alloc(d_w4a16_scratch_bytes_, kScratchAlign);
        if (!sl.ok()) {
            return sl.status;
        }
        d_w4a16_scratch_ = reinterpret_cast<void*>(sl.value->va);
    }

    const int swa_max_active =
        attn::compute_active_kv_len(max_context_tokens_, weights_->swa_attn_cfg().window_size);
    const int global_max_active =
        attn::compute_active_kv_len(max_context_tokens_, weights_->global_attn_cfg().window_size);
    const size_t swa_split_bytes =
        attn::attn_decode_scratch_bytes(max_decode_rows_, mc.dims.num_attention_heads, mc.head_dim,
                                        swa_max_active, mc.num_key_value_heads, sm_count);
    const size_t global_split_bytes = attn::attn_decode_scratch_bytes(
        max_decode_rows_, mc.dims.num_attention_heads, mc.global_head_dim, global_max_active,
        mc.num_global_key_value_heads, sm_count);
    d_attn_split_scratch_bytes_ = std::max(swa_split_bytes, global_split_bytes);
    if (d_attn_split_scratch_bytes_ > 0U) {
        auto sl = scratch.alloc(d_attn_split_scratch_bytes_, kScratchAlign);
        if (!sl.ok()) {
            return sl.status;
        }
        d_attn_split_scratch_ = reinterpret_cast<void*>(sl.value->va);
    }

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

    return alloc_scratch_typed(
        scratch, static_cast<size_t>(max_logits_rows_) * static_cast<size_t>(mc.dims.vocab_size),
        d_decode_logits_);
}

warp_status_t Gemma4_12bBackend::prepare_for_capture(int max_decode_rows, int max_kv_len,
                                                     cudaStream_t stream) {
    (void)stream;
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
    if (auto* d = weights_->drafter(); d != nullptr && d->is_ready()) {
        if (const warp_status_t st = d->prepare_for_capture(max_kv_len, stream); st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

warp_status_t Gemma4_12bBackend::forward_prefill_chunk(const scheduler::PrefillRunArgs& args,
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

    const Gemma4_12bConfig& mc = weights_->config();
    const int64_t m = static_cast<int64_t>(args.chunk_len);
    const int sm_count = static_cast<int>(weights_->prober_result().sm_count);
    const bool use_w4a8 = (kernels::select_int4_gemm_regime(
                               weights_->int4_cal(), m, mc.dims.hidden_size, mc.dims.hidden_size) ==
                           kernels::Int4GemmRegime::PrefillW4A8);

    if (const warp_status_t st = kernels::embed_gather_bf16_to_f32(
            weights_->embed_table(), args.d_token_ids, d_residual_, m, mc.dims.hidden_size,
            mc.dims.vocab_size, mc.norm.embed_scale, stream);
        st != WARP_OK) {
        return st;
    }
    if (args.trace_hooks != nullptr && args.trace_hooks->on_embed != nullptr) {
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        args.trace_hooks->on_embed(d_residual_, m);
    }

    const auto& layers = weights_->layers();
    for (int l = 0; l < mc.dims.num_hidden_layers; ++l) {
        const Gemma4LayerWeights& lw = layers[static_cast<size_t>(l)];
        const attn::AttnLayerConfig& attn_cfg =
            lw.is_global ? weights_->global_attn_cfg() : weights_->swa_attn_cfg();
        const kernels::RopeTab& rope_tab =
            lw.is_global ? weights_->global_rope_tab() : weights_->swa_rope_tab();
        const attn::AttnKvTableDeviceView kv_view =
            make_layer_kv_view(lw, *weights_, args.d_swa_block_tables, args.d_global_block_tables,
                               args.max_swa_blocks_per_seq, args.max_global_blocks_per_seq,
                               args.swa_layer_stride_entries, args.global_layer_stride_entries);

        if (use_w4a8) {
            if (const warp_status_t st = kernels::rmsnorm_q8_g32_f32(
                    d_residual_, lw.input_layernorm_w, lw.input_layernorm_dtype, d_q8_codes_,
                    d_q8_scales_, m, mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::w4a8_tma_gemm_bf16(
                    d_q8_codes_, d_q8_scales_, lw.qkv_or_qk_proj.codes, lw.qkv_or_qk_proj.scales,
                    d_qkv_, m, lw.qkv_or_qk_proj.n, lw.qkv_or_qk_proj.k, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
                    d_residual_, lw.input_layernorm_w, lw.input_layernorm_dtype, d_norm_bf16_, m,
                    mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                    d_norm_bf16_, lw.qkv_or_qk_proj.codes, lw.qkv_or_qk_proj.scales, d_qkv_, m,
                    lw.qkv_or_qk_proj.n, lw.qkv_or_qk_proj.k, sm_count, d_w4a16_scratch_,
                    d_w4a16_scratch_bytes_, stream);
                st != WARP_OK) {
                return st;
            }
        }

        const attn::AttnPrepAppendParams prep_params{
            .qkv_src = d_qkv_,
            .qkv_row_stride = 0LL,
            .q_out = d_q_rot_,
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
            .q = d_q_rot_,
            .out = d_attn_out_,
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
            if (const warp_status_t st = kernels::act_q8_g32_bf16(
                    d_attn_out_, d_q8_codes_, d_q8_scales_, nullptr, m, lw.o_proj.k, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::w4a8_tma_gemm_bf16(
                    d_q8_codes_, d_q8_scales_, lw.o_proj.codes, lw.o_proj.scales, d_o_out_, m,
                    lw.o_proj.n, lw.o_proj.k, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                    d_attn_out_, lw.o_proj.codes, lw.o_proj.scales, d_o_out_, m, lw.o_proj.n,
                    lw.o_proj.k, sm_count, d_w4a16_scratch_, d_w4a16_scratch_bytes_, stream);
                st != WARP_OK) {
                return st;
            }
        }

        if (const warp_status_t st = kernels::residual_add_rmsnorm(
                d_residual_, d_o_out_, lw.post_attn_norm_w, lw.post_attn_norm_dtype, m,
                mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
            st != WARP_OK) {
            return st;
        }

        if (use_w4a8) {
            if (const warp_status_t st = kernels::rmsnorm_q8_g32_f32(
                    d_residual_, lw.pre_ffw_norm_w, lw.pre_ffw_norm_dtype, d_q8_codes_,
                    d_q8_scales_, m, mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::w4a8_tma_gemm_bf16(
                    d_q8_codes_, d_q8_scales_, lw.gate_up_proj.codes, lw.gate_up_proj.scales,
                    d_gate_up_, m, lw.gate_up_proj.n, lw.gate_up_proj.k, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::geglu_q8_g32_bf16(
                    d_gate_up_, d_q8_codes_, d_q8_scales_, m, mc.dims.intermediate_size, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::w4a8_tma_gemm_bf16(
                    d_q8_codes_, d_q8_scales_, lw.down_proj.codes, lw.down_proj.scales, d_o_out_, m,
                    lw.down_proj.n, lw.down_proj.k, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
                    d_residual_, lw.pre_ffw_norm_w, lw.pre_ffw_norm_dtype, d_norm_bf16_, m,
                    mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                    d_norm_bf16_, lw.gate_up_proj.codes, lw.gate_up_proj.scales, d_gate_up_, m,
                    lw.gate_up_proj.n, lw.gate_up_proj.k, sm_count, d_w4a16_scratch_,
                    d_w4a16_scratch_bytes_, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::geglu_bf16(d_gate_up_, d_geglu_bf16_, m,
                                                             mc.dims.intermediate_size, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                    d_geglu_bf16_, lw.down_proj.codes, lw.down_proj.scales, d_o_out_, m,
                    lw.down_proj.n, lw.down_proj.k, sm_count, d_w4a16_scratch_,
                    d_w4a16_scratch_bytes_, stream);
                st != WARP_OK) {
                return st;
            }
        }

        if (const warp_status_t st = kernels::residual_add_rmsnorm_scale(
                d_residual_, d_o_out_, lw.post_ffw_norm_w, lw.post_ffw_norm_dtype, lw.layer_scalar,
                lw.layer_scalar_dtype, m, mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
            st != WARP_OK) {
            return st;
        }

        if (args.trace_hooks != nullptr && args.trace_hooks->on_layer_out != nullptr) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            args.trace_hooks->on_layer_out(l, d_residual_, m);
        }
    }

    if (args.d_residual_out_optional != nullptr) {
        const size_t bytes =
            static_cast<size_t>(m) * static_cast<size_t>(mc.dims.hidden_size) * sizeof(float);
        if (const cudaError_t err = cudaMemcpyAsync(args.d_residual_out_optional, d_residual_,
                                                    bytes, cudaMemcpyDeviceToDevice, stream);
            err != cudaSuccess) {
            return cuda_to_warp(err);
        }
    }

    if (d_final_norm_bf16_out != nullptr) {
        auto* norm_dst = reinterpret_cast<__nv_bfloat16*>(d_final_norm_bf16_out);
        if (compute_all_norm_rows) {
            return kernels::rmsnorm_f32_to_bf16(d_residual_, weights_->final_norm_w(),
                                                weights_->final_norm_dtype(), norm_dst, m,
                                                mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
        }
        const float* last_row =
            d_residual_ + (static_cast<size_t>(m - 1LL) * static_cast<size_t>(mc.dims.hidden_size));
        return kernels::rmsnorm_f32_to_bf16(last_row, weights_->final_norm_w(),
                                            weights_->final_norm_dtype(), norm_dst, 1LL,
                                            mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
    }

    return WARP_OK;
}

warp_status_t Gemma4_12bBackend::forward_decode_batch(const scheduler::DecodeRunArgs& args,
                                                      float* d_logits_out, cudaStream_t stream) {
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    if (args.total_rows <= 0 || args.total_rows > max_decode_rows_ || args.max_kv_len <= 0 ||
        args.max_kv_len > max_context_tokens_ || args.d_token_ids == nullptr ||
        args.d_positions == nullptr || d_logits_out == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    const Gemma4_12bConfig& mc = weights_->config();
    const int64_t m = static_cast<int64_t>(args.total_rows);
    const int sm_count = static_cast<int>(weights_->prober_result().sm_count);
    const auto& layers = weights_->layers();

    if (const warp_status_t st = kernels::embed_gather_bf16_to_f32(
            weights_->embed_table(), args.d_token_ids, d_residual_, m, mc.dims.hidden_size,
            mc.dims.vocab_size, mc.norm.embed_scale, stream);
        st != WARP_OK) {
        return st;
    }
    if (args.trace_hooks != nullptr && args.trace_hooks->on_embed != nullptr) {
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        args.trace_hooks->on_embed(d_residual_, m);
    }

    if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
            d_residual_, layers[0].input_layernorm_w, layers[0].input_layernorm_dtype, d_norm_bf16_,
            m, mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
        st != WARP_OK) {
        return st;
    }

    for (int l = 0; l < mc.dims.num_hidden_layers; ++l) {
        const Gemma4LayerWeights& lw = layers[static_cast<size_t>(l)];
        const attn::AttnLayerConfig& attn_cfg =
            lw.is_global ? weights_->global_attn_cfg() : weights_->swa_attn_cfg();
        const kernels::RopeTab& rope_tab =
            lw.is_global ? weights_->global_rope_tab() : weights_->swa_rope_tab();
        const attn::AttnKvTableDeviceView kv_view =
            make_layer_kv_view(lw, *weights_, args.d_swa_block_tables, args.d_global_block_tables,
                               args.max_swa_blocks_per_seq, args.max_global_blocks_per_seq,
                               args.swa_layer_stride_entries, args.global_layer_stride_entries);

        if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                d_norm_bf16_, lw.qkv_or_qk_proj.codes, lw.qkv_or_qk_proj.scales, d_qkv_, m,
                lw.qkv_or_qk_proj.n, lw.qkv_or_qk_proj.k, sm_count, d_w4a16_scratch_,
                d_w4a16_scratch_bytes_, stream);
            st != WARP_OK) {
            return st;
        }

        const attn::AttnPrepAppendParams prep_params{
            .qkv_src = d_qkv_,
            .qkv_row_stride = 0LL,
            .q_out = d_q_rot_,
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
            .q = d_q_rot_,
            .out = d_attn_out_,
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
                d_attn_out_, lw.o_proj.codes, lw.o_proj.scales, d_o_out_, m, lw.o_proj.n,
                lw.o_proj.k, sm_count, d_w4a16_scratch_, d_w4a16_scratch_bytes_, stream);
            st != WARP_OK) {
            return st;
        }

        if (const warp_status_t st = kernels::residual_add_rmsnorm(
                d_residual_, d_o_out_, lw.post_attn_norm_w, lw.post_attn_norm_dtype, m,
                mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
            st != WARP_OK) {
            return st;
        }

        if (const warp_status_t st = kernels::rmsnorm_f32_to_bf16(
                d_residual_, lw.pre_ffw_norm_w, lw.pre_ffw_norm_dtype, d_norm_bf16_, m,
                mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
            st != WARP_OK) {
            return st;
        }

        if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                d_norm_bf16_, lw.gate_up_proj.codes, lw.gate_up_proj.scales, d_gate_up_, m,
                lw.gate_up_proj.n, lw.gate_up_proj.k, sm_count, d_w4a16_scratch_,
                d_w4a16_scratch_bytes_, stream);
            st != WARP_OK) {
            return st;
        }

        if (const warp_status_t st = kernels::geglu_bf16(d_gate_up_, d_geglu_bf16_, m,
                                                         mc.dims.intermediate_size, stream);
            st != WARP_OK) {
            return st;
        }

        if (const warp_status_t st = kernels::w4a16_decode_gemm_bf16(
                d_geglu_bf16_, lw.down_proj.codes, lw.down_proj.scales, d_o_out_, m, lw.down_proj.n,
                lw.down_proj.k, sm_count, d_w4a16_scratch_, d_w4a16_scratch_bytes_, stream);
            st != WARP_OK) {
            return st;
        }

        const bool has_next_layer = (l + 1) < mc.dims.num_hidden_layers;
        const void* next_norm_w = has_next_layer
                                      ? layers[static_cast<size_t>(l + 1)].input_layernorm_w
                                      : weights_->final_norm_w();
        const kernels::WarpElemDType next_norm_dtype =
            has_next_layer ? layers[static_cast<size_t>(l + 1)].input_layernorm_dtype
                           : weights_->final_norm_dtype();
        const bool direct_final_norm_tap =
            !has_next_layer && (args.d_final_norm_out_optional != nullptr) &&
            ((reinterpret_cast<uintptr_t>(args.d_final_norm_out_optional) & 255U) == 0U);
        __nv_bfloat16* next_out =
            direct_final_norm_tap ? reinterpret_cast<__nv_bfloat16*>(args.d_final_norm_out_optional)
                                  : d_norm_bf16_;

        if (const warp_status_t st = kernels::residual_add_rmsnorm_scale_next_norm(
                d_residual_, d_o_out_, lw.post_ffw_norm_w, lw.post_ffw_norm_dtype, lw.layer_scalar,
                lw.layer_scalar_dtype, next_norm_w, next_norm_dtype, next_out, m,
                mc.dims.hidden_size, mc.norm.rms_norm_eps, stream);
            st != WARP_OK) {
            return st;
        }

        if (args.trace_hooks != nullptr && args.trace_hooks->on_layer_out != nullptr) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            args.trace_hooks->on_layer_out(l, d_residual_, m);
        }
    }

    const uint16_t* lm_head_in = reinterpret_cast<const uint16_t*>(d_norm_bf16_);
    if (args.d_final_norm_out_optional != nullptr) {
        if ((reinterpret_cast<uintptr_t>(args.d_final_norm_out_optional) & 255U) == 0U) {
            lm_head_in = args.d_final_norm_out_optional;
        } else {
            const size_t norm_bytes = static_cast<size_t>(m) *
                                      static_cast<size_t>(mc.dims.hidden_size) * sizeof(uint16_t);
            if (const cudaError_t err =
                    cudaMemcpyAsync(args.d_final_norm_out_optional, d_norm_bf16_, norm_bytes,
                                    cudaMemcpyDeviceToDevice, stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }
    }

    return forward_lm_head_rows(lm_head_in, m, d_logits_out, stream);
}

warp_status_t Gemma4_12bBackend::forward_lm_head_rows(const uint16_t* d_norm_bf16, int64_t rows,
                                                      float* d_logits_f32_out,
                                                      cudaStream_t stream) {
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    if (d_norm_bf16 == nullptr || d_logits_f32_out == nullptr || rows <= 0LL ||
        rows > static_cast<int64_t>(max_logits_rows_)) {
        return WARP_ERR_INVALID_ARG;
    }

    const Gemma4_12bConfig& mc = weights_->config();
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

warp_status_t Gemma4_12bBackend::reconfigure(const scheduler::SchedulerConfig& new_cfg,
                                             size_t new_swa_max_pages,
                                             size_t new_global_max_pages) {
    if (new_cfg.max_batch <= 0 || new_cfg.max_context_tokens <= 0 ||
        new_cfg.max_chunk_tokens <= 0 || new_cfg.eval_lm_head_micro_batch <= 0) {
        return WARP_ERR_INVALID_ARG;
    }

    const scheduler::SchedulerConfig old_cfg = current_cfg_;
    const size_t old_swa_max = weights_->swa_kv_arena().max_pages();
    const size_t old_global_max = weights_->global_kv_arena().max_pages();
    const int prev_max_context = max_context_tokens_;

    auto* drafter = weights_->drafter();
    if (new_cfg.speculative == WARP_SPECULATIVE_ENABLED && drafter == nullptr) {
        return WARP_ERR_UNSUPPORTED;
    }
    const bool want_drafter =
        (drafter != nullptr) && (new_cfg.speculative == WARP_SPECULATIVE_AUTO ||
                                 new_cfg.speculative == WARP_SPECULATIVE_ENABLED);
    const bool had_drafter = (drafter != nullptr) && drafter->is_ready();

    if (!weights_parked_ && had_drafter && !want_drafter) {
        if (const warp_status_t dr_st = drafter->set_enabled(false); dr_st != WARP_OK) {
            return dr_st;
        }
    }

    if (const warp_status_t st =
            weights_->reconfigure(new_cfg.max_context_tokens, new_swa_max_pages,
                                  new_global_max_pages, new_cfg.max_chunk_tokens);
        st != WARP_OK) {
        if (!weights_parked_ && had_drafter && !want_drafter) {
            (void)drafter->set_enabled(true);
        }
        return st;
    }

    const bool scratch_changed =
        (new_cfg.max_batch != old_cfg.max_batch ||
         new_cfg.max_context_tokens != old_cfg.max_context_tokens ||
         new_cfg.max_chunk_tokens != old_cfg.max_chunk_tokens ||
         new_cfg.eval_lm_head_micro_batch != old_cfg.eval_lm_head_micro_batch);

    if (scratch_changed) {
        if (const warp_status_t sc_st = alloc_scratch_buffers(new_cfg); sc_st != WARP_OK) {
            max_context_tokens_ = prev_max_context;
            (void)weights_->reconfigure(old_cfg.max_context_tokens, old_swa_max, old_global_max,
                                        old_cfg.max_chunk_tokens);
            (void)alloc_scratch_buffers(old_cfg);
            if (!weights_parked_ && had_drafter && !want_drafter) {
                (void)drafter->set_enabled(true);
            }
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
            max_context_tokens_ = prev_max_context;
            (void)weights_->reconfigure(old_cfg.max_context_tokens, old_swa_max, old_global_max,
                                        old_cfg.max_chunk_tokens);
            (void)alloc_scratch_buffers(old_cfg);
            if (!weights_parked_ && had_drafter && !want_drafter) {
                (void)drafter->set_enabled(true);
            }
            return prep_st;
        }
    }

    if (weights_parked_) {
        drafter_was_enabled_before_park_ = want_drafter;
    } else if (want_drafter && !drafter->is_ready()) {
        if (const warp_status_t dr_st = drafter->set_enabled(true); dr_st != WARP_OK) {
            max_context_tokens_ = prev_max_context;
            (void)weights_->reconfigure(old_cfg.max_context_tokens, old_swa_max, old_global_max,
                                        old_cfg.max_chunk_tokens);
            (void)alloc_scratch_buffers(old_cfg);
            return dr_st;
        }
    }

    current_cfg_ = new_cfg;
    max_context_tokens_ = new_cfg.max_context_tokens;
    return WARP_OK;
}

scheduler::BackendAttnGeometry Gemma4_12bBackend::attn_geometry() const noexcept {
    const Gemma4_12bConfig& mc = weights_->config();
    return scheduler::BackendAttnGeometry{
        .swa_attn_config = &weights_->swa_attn_cfg(),
        .global_attn_config = &weights_->global_attn_cfg(),
        .num_swa_layers = mc.num_swa_layers,
        .num_global_layers = mc.num_global_layers,
        .final_logit_softcap = mc.final_logit_softcapping,
        .supports_full_resident_graphs = true,
    };
}

scheduler::BackendRuntimeRefs Gemma4_12bBackend::runtime_refs() noexcept {
    return scheduler::BackendRuntimeRefs{
        .swa_kv_arena = &weights_->swa_kv_arena(),
        .global_kv_arena = &weights_->global_kv_arena(),
        .scratch_arena = &weights_->scratch_arena(),
        .reservoir = &weights_->reservoir(),
        .quiescer = &weights_->quiescer(),
        .graphs_budget = &weights_->graphs_budget(),
        .prober_result = &weights_->prober_result(),
    };
}

scheduler::BackendOutputBuffers Gemma4_12bBackend::output_buffers() noexcept {
    return scheduler::BackendOutputBuffers{
        .d_decode_logits = d_decode_logits_,
        .d_prefill_norm = static_cast<uint16_t*>(static_cast<void*>(d_norm_bf16_)),
        .max_logits_rows = max_logits_rows_,
    };
}

scheduler::BackendMemoryStats Gemma4_12bBackend::memory_stats() const noexcept {
    return scheduler::BackendMemoryStats{
        .persistent_scratch_bytes = weights_->persistent_scratch_bytes(),
        .vram_drafter_bytes =
            (weights_->drafter() != nullptr) ? weights_->drafter()->vram_bytes() : 0ULL,
    };
}

Result<std::unique_ptr<scheduler::PipeAEngineFacade>>
create_gemma4_12b_engine(const Gemma4_12bOptions& options,
                         const scheduler::RunnerTraceHooks* trace_hooks) {
    auto backend_res = Gemma4_12bBackend::create(options);
    if (!backend_res.ok()) {
        return Result<std::unique_ptr<scheduler::PipeAEngineFacade>>::failure(
            std::move(backend_res.error));
    }
    return scheduler::SchedulerPipeA::create(std::move(*backend_res.value), options.scheduler,
                                             trace_hooks);
}

} // namespace warp::models::gemma4_12b
