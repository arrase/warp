#include "pplx_decider_runner.hpp"

#include "warp/attn/attn.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/gdn/gdn.hpp"
#include "warp/gdn/gdn_types.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/nvfp4_epilogue.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/kernels/quantize.hpp"
#include "warp/pdl_state.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <utility>
#include <vector>

namespace warp::models::pplx_decider {
namespace {

inline constexpr uint64_t kScratchAlign = 256ULL;
inline constexpr int kMaxGraphBucketM = 256;
inline constexpr int kMaxGraphFullTiles = (kMaxGraphBucketM / attn::kAttnNonPagedHd256Br) + 1;
inline constexpr std::array<int, 7U> kShortGraphBuckets = {32, 64, 84, 96, 128, 192, 256};
inline constexpr int64_t kWindowGemmMaxRows = 16LL;
inline constexpr int kFastSingleShotMaxTokens = 1024;
inline constexpr int kAttnQChunkLarge = 512;
inline constexpr int kGdnChunkLarge = 512;
inline constexpr int kMlpChunkLarge = 512;
inline constexpr int kMaxIsoBatchSeqs = 64;
inline constexpr float kQwenNormWeightOffset = 1.0F;
// Gate A(c) winner: dynamic NVFP4 input + static SwiGLU->down_proj mid-scale 1/16
// (|dECE|=0.00348, 99.72% top-1 agreement on 360 questions; eliminates [M, 9216] BF16 + 31x quant).
inline constexpr float kNvfp4MlpStaticMidScale = 1.0F / 16.0F;

// Contiguous metadata packet uploaded in ONE pinned H2D cudaMemcpyAsync per short-bucket graph run.
struct alignas(256) ShortGraphMetaPacket {
    int32_t tokens[kMaxGraphBucketM];
    int32_t positions[kMaxGraphBucketM];
    int32_t cu_seqlens[4];
    int32_t marker;
    int32_t pos_sel;
    int32_t pad0[2];
    attn::AttnNonPagedQTileDesc full_tiles[kMaxGraphFullTiles];
    attn::AttnNonPagedQTileDesc prune_tile;
};

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

struct ScratchResetGuard {
    ScratchArena* scratch = nullptr;
    ~ScratchResetGuard() noexcept {
        if (scratch != nullptr) {
            scratch->reset_all();
        }
    }
};

struct StreamSyncGuard {
    cudaStream_t compute_stream = nullptr;
    cudaStream_t aux_stream = nullptr;

    StreamSyncGuard(cudaStream_t compute, cudaStream_t aux) noexcept
        : compute_stream(compute), aux_stream(aux) {}
    ~StreamSyncGuard() noexcept {
        if (compute_stream != nullptr) {
            (void)cudaStreamSynchronize(compute_stream);
        }
        if (aux_stream != nullptr) {
            (void)cudaStreamSynchronize(aux_stream);
        }
    }

    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
    StreamSyncGuard(StreamSyncGuard&&) = delete;
    StreamSyncGuard& operator=(StreamSyncGuard&&) = delete;

    void dismiss() noexcept {
        compute_stream = nullptr;
        aux_stream = nullptr;
    }
};

[[nodiscard]] size_t required_graph_io_bytes(int num_readout_classes) noexcept {
    return static_cast<size_t>(round_up_u64(sizeof(ShortGraphMetaPacket), kScratchAlign)) +
           (static_cast<size_t>(num_readout_classes) * sizeof(float));
}

struct ScratchMarkGuard {
    ScratchArena* scratch = nullptr;
    ScratchMark mark{};
    explicit ScratchMarkGuard(ScratchArena& s) : scratch(&s), mark(s.mark()) {}
    ~ScratchMarkGuard() noexcept {
        if (scratch != nullptr) {
            (void)scratch->reset(mark);
        }
    }
};

template <typename T>
[[nodiscard]] warp_status_t alloc_scratch(ScratchArena& scratch, size_t count,
                                          T*& out_ptr) noexcept {
    const size_t bytes = std::max<size_t>(1U, count) * sizeof(T);
    auto slice = scratch.alloc(bytes, kScratchAlign);
    if (!slice.ok()) {
        return slice.status;
    }
    out_ptr = reinterpret_cast<T*>(slice.value->va);
    return WARP_OK;
}

[[nodiscard]] int select_short_bucket(int t) noexcept {
    for (const int b : kShortGraphBuckets) {
        if (t <= b) {
            return b;
        }
    }
    return 0;
}

// Per-shape Decode vs Prefill cuBLASLt regime (calibrated via Gate A on sm_120).
[[nodiscard]] const CublasLtAlgoKey& select_main_proj_key(const PplxDecider4bWeights& w, int64_t n,
                                                          int64_t k, int64_t m) noexcept {
    const PplxCublasLtKeys& keys = w.cublaslt_keys();
    const auto n_u64 = static_cast<uint64_t>(n);
    const auto k_u64 = static_cast<uint64_t>(k);
    if (n_u64 == keys.proj_8192_2560_decode.n && k_u64 == keys.proj_8192_2560_decode.k) {
        const int64_t thr = w.is_quantized() ? 64LL : 32LL;
        return (m <= thr) ? keys.proj_8192_2560_decode : keys.proj_8192_2560_prefill;
    }
    if (n_u64 == keys.proj_4096_2560_decode.n && k_u64 == keys.proj_4096_2560_decode.k) {
        const int64_t thr = w.is_quantized() ? 96LL : 32LL;
        return (m <= thr) ? keys.proj_4096_2560_decode : keys.proj_4096_2560_prefill;
    }
    if (n_u64 == keys.proj_1024_2560_decode.n && k_u64 == keys.proj_1024_2560_decode.k) {
        const int64_t thr = w.is_quantized() ? 128LL : 32LL;
        return (m <= thr) ? keys.proj_1024_2560_decode : keys.proj_1024_2560_prefill;
    }
    const int64_t thr = w.is_quantized() ? 64LL : 32LL;
    return (m <= thr) ? keys.proj_2560_4096_decode : keys.proj_2560_4096_prefill;
}

[[nodiscard]] warp_status_t exec_fp8_linear_prequant(const PplxDecider4bWeights& w,
                                                     const Fp8OrBf16Weight& wt,
                                                     const uint8_t* act_fp8, const float* act_scale,
                                                     __nv_bfloat16* out_bf16, int64_t rows,
                                                     cudaStream_t stream) noexcept {
    auto& rt = const_cast<core::PipelineARuntime&>(w.runtime());
    const CublasLtAlgoKey& key = select_main_proj_key(w, wt.n, wt.k, rows);
    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(rows),
        .weight = wt.data,
        .activation = reinterpret_cast<const std::byte*>(act_fp8),
        .output = reinterpret_cast<std::byte*>(out_bf16),
        .weight_scales = wt.dev_scale,
        .activation_scales = reinterpret_cast<const std::byte*>(act_scale),
    };
    return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), key, ops, stream);
}

[[nodiscard]] warp_status_t
exec_main_linear_from_bf16(const PplxDecider4bWeights& w, const Fp8OrBf16Weight& wt,
                           const __nv_bfloat16* x_bf16, __nv_bfloat16* out_bf16, int64_t rows,
                           ScratchArena& scratch, cudaStream_t stream) noexcept {
    auto& rt = const_cast<core::PipelineARuntime&>(w.runtime());
    if (!w.is_quantized()) {
        const CublasLtAlgoKey& key = select_main_proj_key(w, wt.n, wt.k, rows);
        const CublasLtOperands ops{
            .m = static_cast<uint64_t>(rows),
            .weight = wt.data,
            .activation = reinterpret_cast<const std::byte*>(x_bf16),
            .output = reinterpret_cast<std::byte*>(out_bf16),
        };
        return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), key, ops, stream);
    }

    const int sm_count = static_cast<int>(rt.prober_result().sm_count);
    if (rows <= kWindowGemmMaxRows &&
        kernels::select_fp8_gemm_regime(w.fp8_cal(), rows, wt.n, wt.k) ==
            kernels::Fp8GemmRegime::DecodeW8A16) {
        const ScratchMarkGuard mg(scratch);
        const size_t sk_bytes = kernels::fp8_w8a16_scratch_bytes(rows, wt.n, wt.k, sm_count);
        std::byte* sk_ptr = nullptr;
        if (sk_bytes > 0U) {
            if (const warp_status_t st = alloc_scratch(scratch, sk_bytes, sk_ptr); st != WARP_OK) {
                return st;
            }
        }
        return kernels::fp8_w8a16_window_gemm_bf16(
            x_bf16, reinterpret_cast<const uint8_t*>(wt.data), wt.global_scale, out_bf16, rows,
            wt.n, wt.k, sm_count, sk_ptr, sk_bytes, stream);
    }

    const ScratchMarkGuard mg(scratch);
    uint8_t* d_act_fp8 = nullptr;
    float* d_act_scale = nullptr;
    std::byte* d_amax = nullptr;
    if (const warp_status_t st =
            alloc_scratch(scratch, static_cast<size_t>(rows * wt.k), d_act_fp8);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch(scratch, 1U, d_act_scale); st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch(scratch, kernels::kActAmaxScratchBytes, d_amax);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            kernels::act_fp8_bf16(x_bf16, d_act_fp8, d_act_scale, rows, wt.k, d_amax,
                                  kernels::kActAmaxScratchBytes, stream);
        st != WARP_OK) {
        return st;
    }
    return exec_fp8_linear_prequant(w, wt, d_act_fp8, d_act_scale, out_bf16, rows, stream);
}

// Executes MLP on [rows, hidden] writing output into d_mlp_out [rows, hidden].
// When branch_to_add != nullptr, fuses h += branch_to_add + post_attention_layernorm (+ NVFP4
// quant).
[[nodiscard]] warp_status_t exec_mlp_block(const PplxDecider4bWeights& w,
                                           const PplxLayerWeights& lw, __nv_bfloat16* h,
                                           const __nv_bfloat16* branch_to_add,
                                           __nv_bfloat16* d_mlp_out, int64_t rows,
                                           ScratchArena& scratch, cudaStream_t stream) noexcept {
    const PplxDecider4bConfig& cfg = w.config();
    auto& rt = const_cast<core::PipelineARuntime&>(w.runtime());
    const int sm_count = static_cast<int>(rt.prober_result().sm_count);
    const PplxCublasLtKeys& keys = w.cublaslt_keys();
    const ScratchMarkGuard mg(scratch);

    if (!w.is_quantized()) {
        __nv_bfloat16* d_norm = nullptr;
        __nv_bfloat16* d_gate = nullptr;
        __nv_bfloat16* d_up = nullptr;
        if (const warp_status_t st =
                alloc_scratch(scratch, static_cast<size_t>(rows * cfg.hidden_size), d_norm);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                alloc_scratch(scratch, static_cast<size_t>(rows * cfg.intermediate_size), d_gate);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                alloc_scratch(scratch, static_cast<size_t>(rows * cfg.intermediate_size), d_up);
            st != WARP_OK) {
            return st;
        }

        if (branch_to_add != nullptr) {
            if (const warp_status_t st = kernels::residual_add_prenorm_bf16(
                    h, branch_to_add, lw.post_attention_layernorm_w, kernels::WarpElemDType::BF16,
                    d_norm, rows, cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
                    h, lw.post_attention_layernorm_w, kernels::WarpElemDType::BF16, true, d_norm,
                    rows, cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
                st != WARP_OK) {
                return st;
            }
        }

        const CublasLtAlgoKey& up_key =
            (rows <= 32LL) ? keys.mlp_split_decode : keys.mlp_split_prefill;
        const CublasLtOperands g_ops{
            .m = static_cast<uint64_t>(rows),
            .weight = lw.gate_proj.codes,
            .activation = reinterpret_cast<const std::byte*>(d_norm),
            .output = reinterpret_cast<std::byte*>(d_gate),
        };
        if (const warp_status_t st =
                rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), up_key, g_ops, stream);
            st != WARP_OK) {
            return st;
        }
        const CublasLtOperands u_ops{
            .m = static_cast<uint64_t>(rows),
            .weight = lw.up_proj.codes,
            .activation = reinterpret_cast<const std::byte*>(d_norm),
            .output = reinterpret_cast<std::byte*>(d_up),
        };
        if (const warp_status_t st =
                rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), up_key, u_ops, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                kernels::swiglu_bf16(d_gate, d_up, d_gate, rows, cfg.intermediate_size, stream);
            st != WARP_OK) {
            return st;
        }
        const CublasLtAlgoKey& dn_key = (rows <= 32LL && keys.has_mlp_down_decode)
                                            ? keys.mlp_down_decode
                                            : keys.mlp_down_prefill;
        const CublasLtOperands dn_ops{
            .m = static_cast<uint64_t>(rows),
            .weight = lw.down_proj.codes,
            .activation = reinterpret_cast<const std::byte*>(d_gate),
            .output = reinterpret_cast<std::byte*>(d_mlp_out),
        };
        return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), dn_key, dn_ops, stream);
    }

    // Small-M W4A16 window GEMM path (Layer-31 prune_last num_q <= 16).
    if (rows <= kWindowGemmMaxRows &&
        kernels::select_nvfp4_gemm_regime(w.nvfp4_cal(), rows, cfg.intermediate_size * 2LL,
                                          cfg.hidden_size) ==
            kernels::Nvfp4GemmRegime::DecodeW4A16) {
        __nv_bfloat16* d_norm = nullptr;
        __nv_bfloat16* d_mid = nullptr;
        if (const warp_status_t st =
                alloc_scratch(scratch, static_cast<size_t>(rows * cfg.hidden_size), d_norm);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                alloc_scratch(scratch, static_cast<size_t>(rows * cfg.intermediate_size), d_mid);
            st != WARP_OK) {
            return st;
        }
        if (branch_to_add != nullptr) {
            if (const warp_status_t st = kernels::residual_add_prenorm_bf16(
                    h, branch_to_add, lw.post_attention_layernorm_w, kernels::WarpElemDType::BF16,
                    d_norm, rows, cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
                st != WARP_OK) {
                return st;
            }
        } else {
            if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
                    h, lw.post_attention_layernorm_w, kernels::WarpElemDType::BF16, true, d_norm,
                    rows, cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
                st != WARP_OK) {
                return st;
            }
        }

        const size_t sk_dn = kernels::nvfp4_w4a16_scratch_bytes(rows, cfg.hidden_size,
                                                                cfg.intermediate_size, sm_count);
        if (lw.has_fused_gate_up) {
            __nv_bfloat16* d_gu = nullptr;
            if (const warp_status_t st = alloc_scratch(
                    scratch, static_cast<size_t>(rows * cfg.intermediate_size * 2LL), d_gu);
                st != WARP_OK) {
                return st;
            }
            const size_t sk_gu = kernels::nvfp4_w4a16_scratch_bytes(
                rows, cfg.intermediate_size * 2LL, cfg.hidden_size, sm_count);
            const size_t sk_max = std::max(sk_gu, sk_dn);
            std::byte* sk_buf = nullptr;
            if (sk_max > 0U) {
                if (const warp_status_t st = alloc_scratch(scratch, sk_max, sk_buf);
                    st != WARP_OK) {
                    return st;
                }
            }
            if (const warp_status_t st = kernels::nvfp4_w4a16_window_gemm_bf16(
                    d_norm, reinterpret_cast<const uint8_t*>(lw.gate_up_proj.codes),
                    reinterpret_cast<const uint8_t*>(lw.gate_up_proj.scales),
                    lw.gate_up_proj.global_scale, d_gu, rows, cfg.intermediate_size * 2LL,
                    cfg.hidden_size, sm_count, (sk_gu > 0U) ? sk_buf : nullptr, sk_gu, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st =
                    kernels::swiglu_bf16(d_gu, d_mid, rows, cfg.intermediate_size, stream);
                st != WARP_OK) {
                return st;
            }
            return kernels::nvfp4_w4a16_window_gemm_bf16(
                d_mid, reinterpret_cast<const uint8_t*>(lw.down_proj.codes),
                reinterpret_cast<const uint8_t*>(lw.down_proj.scales), lw.down_proj.global_scale,
                d_mlp_out, rows, cfg.hidden_size, cfg.intermediate_size, sm_count,
                (sk_dn > 0U) ? sk_buf : nullptr, sk_dn, stream);
        }

        __nv_bfloat16* d_gate = nullptr;
        __nv_bfloat16* d_up = nullptr;
        if (const warp_status_t st =
                alloc_scratch(scratch, static_cast<size_t>(rows * cfg.intermediate_size), d_gate);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                alloc_scratch(scratch, static_cast<size_t>(rows * cfg.intermediate_size), d_up);
            st != WARP_OK) {
            return st;
        }
        const size_t sk_g = kernels::nvfp4_w4a16_scratch_bytes(rows, cfg.intermediate_size,
                                                               cfg.hidden_size, sm_count);
        const size_t sk_max = std::max(sk_g, sk_dn);
        std::byte* sk_buf = nullptr;
        if (sk_max > 0U) {
            if (const warp_status_t st = alloc_scratch(scratch, sk_max, sk_buf); st != WARP_OK) {
                return st;
            }
        }
        if (const warp_status_t st = kernels::nvfp4_w4a16_window_gemm_bf16(
                d_norm, reinterpret_cast<const uint8_t*>(lw.gate_proj.codes),
                reinterpret_cast<const uint8_t*>(lw.gate_proj.scales), lw.gate_proj.global_scale,
                d_gate, rows, cfg.intermediate_size, cfg.hidden_size, sm_count,
                (sk_g > 0U) ? sk_buf : nullptr, sk_g, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = kernels::nvfp4_w4a16_window_gemm_bf16(
                d_norm, reinterpret_cast<const uint8_t*>(lw.up_proj.codes),
                reinterpret_cast<const uint8_t*>(lw.up_proj.scales), lw.up_proj.global_scale, d_up,
                rows, cfg.intermediate_size, cfg.hidden_size, sm_count,
                (sk_g > 0U) ? sk_buf : nullptr, sk_g, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                kernels::swiglu_bf16(d_gate, d_up, d_mid, rows, cfg.intermediate_size, stream);
            st != WARP_OK) {
            return st;
        }
        return kernels::nvfp4_w4a16_window_gemm_bf16(
            d_mid, reinterpret_cast<const uint8_t*>(lw.down_proj.codes),
            reinterpret_cast<const uint8_t*>(lw.down_proj.scales), lw.down_proj.global_scale,
            d_mlp_out, rows, cfg.hidden_size, cfg.intermediate_size, sm_count,
            (sk_dn > 0U) ? sk_buf : nullptr, sk_dn, stream);
    }

    // W4A4 NVFP4 path: dynamic input quant -> fused nvfp4_gate_up_swiglu_nvfp4 (static mid 1/16) ->
    // cuBLASLt Prefill down_proj (or unfused split gate_proj/up_proj compatibility path).
    const kernels::Nvfp4ActScratchLayout act1 =
        kernels::nvfp4_act_scratch_layout(rows, cfg.hidden_size);
    const kernels::Nvfp4ActScratchLayout act2 =
        kernels::nvfp4_act_scratch_layout(rows, cfg.intermediate_size);
    std::byte* d_act1_buf = nullptr;
    std::byte* d_act2_buf = nullptr;
    if (const warp_status_t st = alloc_scratch(scratch, act1.total_bytes, d_act1_buf);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = alloc_scratch(scratch, act2.total_bytes, d_act2_buf);
        st != WARP_OK) {
        return st;
    }
    auto* a1_codes = reinterpret_cast<uint8_t*>(d_act1_buf + act1.codes_offset);
    auto* a1_scales = reinterpret_cast<uint8_t*>(d_act1_buf + act1.scales_offset);
    auto* a1_amax = static_cast<void*>(d_act1_buf + act1.amax_scratch_offset);
    auto* a1_alpha = reinterpret_cast<float*>(d_act1_buf + act1.alpha_offset);

    auto* a2_codes = reinterpret_cast<uint8_t*>(d_act2_buf + act2.codes_offset);
    auto* a2_scales = reinterpret_cast<uint8_t*>(d_act2_buf + act2.scales_offset);
    auto* a2_amax = static_cast<void*>(d_act2_buf + act2.amax_scratch_offset);
    auto* a2_alpha = reinterpret_cast<float*>(d_act2_buf + act2.alpha_offset);

    const float w_gu_gs =
        lw.has_fused_gate_up ? lw.gate_up_proj.global_scale : lw.gate_proj.global_scale;
    if (branch_to_add != nullptr) {
        if (const warp_status_t st = kernels::residual_add_rmsnorm_act_nvfp4_g16_bf16(
                h, branch_to_add, lw.post_attention_layernorm_w, kernels::WarpElemDType::BF16,
                a1_codes, a1_scales, nullptr, a1_alpha, w_gu_gs, rows, cfg.hidden_size,
                cfg.rms_norm_eps, a1_amax, kernels::kActAmaxScratchBytes, stream,
                kQwenNormWeightOffset, 0.0F);
            st != WARP_OK) {
            return st;
        }
    } else {
        if (const warp_status_t st = kernels::rmsnorm_act_nvfp4_g16_bf16(
                h, lw.post_attention_layernorm_w, kernels::WarpElemDType::BF16, a1_codes, a1_scales,
                nullptr, a1_alpha, w_gu_gs, rows, cfg.hidden_size, cfg.rms_norm_eps, a1_amax,
                kernels::kActAmaxScratchBytes, stream, kQwenNormWeightOffset, 0.0F);
            st != WARP_OK) {
            return st;
        }
    }

    if (lw.has_fused_gate_up) {
        if (const warp_status_t st = kernels::nvfp4_gate_up_swiglu_nvfp4(
                a1_codes, a1_scales, reinterpret_cast<const uint8_t*>(lw.gate_up_proj.codes),
                reinterpret_cast<const uint8_t*>(lw.gate_up_proj.scales), a1_alpha, a2_codes,
                a2_scales, nullptr, a2_alpha, lw.down_proj.global_scale, kNvfp4MlpStaticMidScale,
                rows, cfg.intermediate_size, cfg.hidden_size, stream);
            st != WARP_OK) {
            return st;
        }
    } else {
        __nv_bfloat16* d_gate = nullptr;
        __nv_bfloat16* d_up = nullptr;
        __nv_bfloat16* d_mid = nullptr;
        float* d_up_alpha = nullptr;
        if (alloc_scratch(scratch, static_cast<size_t>(rows * cfg.intermediate_size), d_gate) !=
                WARP_OK ||
            alloc_scratch(scratch, static_cast<size_t>(rows * cfg.intermediate_size), d_up) !=
                WARP_OK ||
            alloc_scratch(scratch, static_cast<size_t>(rows * cfg.intermediate_size), d_mid) !=
                WARP_OK ||
            alloc_scratch(scratch, 1U, d_up_alpha) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        const CublasLtAlgoKey& split_key =
            (rows <= 64LL) ? keys.mlp_split_decode : keys.mlp_split_prefill;
        const CublasLtOperands g_ops{
            .m = static_cast<uint64_t>(rows),
            .weight = lw.gate_proj.codes,
            .activation = reinterpret_cast<const std::byte*>(a1_codes),
            .output = reinterpret_cast<std::byte*>(d_gate),
            .weight_scales = lw.gate_proj.scales,
            .activation_scales = reinterpret_cast<const std::byte*>(a1_scales),
            .alpha_dev = a1_alpha,
            .beta_dev = w.d_beta_zero(),
        };
        if (const warp_status_t st =
                rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), split_key, g_ops, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = kernels::rmsnorm_act_nvfp4_g16_bf16(
                h, lw.post_attention_layernorm_w, kernels::WarpElemDType::BF16, a1_codes, a1_scales,
                nullptr, d_up_alpha, lw.up_proj.global_scale, rows, cfg.hidden_size,
                cfg.rms_norm_eps, a1_amax, kernels::kActAmaxScratchBytes, stream,
                kQwenNormWeightOffset, 0.0F);
            st != WARP_OK) {
            return st;
        }
        const CublasLtOperands u_ops{
            .m = static_cast<uint64_t>(rows),
            .weight = lw.up_proj.codes,
            .activation = reinterpret_cast<const std::byte*>(a1_codes),
            .output = reinterpret_cast<std::byte*>(d_up),
            .weight_scales = lw.up_proj.scales,
            .activation_scales = reinterpret_cast<const std::byte*>(a1_scales),
            .alpha_dev = d_up_alpha,
            .beta_dev = w.d_beta_zero(),
        };
        if (const warp_status_t st =
                rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), split_key, u_ops, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                kernels::swiglu_bf16(d_gate, d_up, d_mid, rows, cfg.intermediate_size, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = kernels::act_nvfp4_g16_bf16(
                d_mid, a2_codes, a2_scales, nullptr, a2_alpha, lw.down_proj.global_scale, rows,
                cfg.intermediate_size, a2_amax, kernels::kActAmaxScratchBytes, stream);
            st != WARP_OK) {
            return st;
        }
    }

    const CublasLtOperands dn_ops{
        .m = static_cast<uint64_t>(rows),
        .weight = lw.down_proj.codes,
        .activation = reinterpret_cast<const std::byte*>(a2_codes),
        .output = reinterpret_cast<std::byte*>(d_mlp_out),
        .weight_scales = lw.down_proj.scales,
        .activation_scales = reinterpret_cast<const std::byte*>(a2_scales),
        .alpha_dev = a2_alpha,
        .beta_dev = w.d_beta_zero(),
    };
    return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), keys.mlp_down_prefill, dn_ops,
                                          stream);
}

[[nodiscard]] warp_status_t exec_readout_f32(const PplxDecider4bWeights& w,
                                             const __nv_bfloat16* d_norm_bf16, float* d_logits_f32,
                                             int64_t num_q, cudaStream_t stream) noexcept {
    auto& rt = const_cast<core::PipelineARuntime&>(w.runtime());
    const PplxCublasLtKeys& keys = w.cublaslt_keys();
    const CublasLtAlgoKey& key =
        (num_q > 32LL && keys.has_readout_prefill) ? keys.readout_prefill : keys.readout_decode;
    const CublasLtOperands ops{
        .m = static_cast<uint64_t>(num_q),
        .weight = w.readout_w(),
        .activation = reinterpret_cast<const std::byte*>(d_norm_bf16),
        .output = reinterpret_cast<std::byte*>(d_logits_f32),
    };
    return rt.cublaslt_executor().execute(rt.cublaslt_pipeline(), key, ops, stream);
}

[[nodiscard]] warp_status_t validate_classify_input(const core::ClassifyRunInput& input,
                                                    const PplxDecider4bConfig& cfg,
                                                    uint32_t max_context_tokens) noexcept {
    if (input.tokens.empty() || input.tokens.size() > static_cast<size_t>(max_context_tokens) ||
        input.tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }
    const auto total_t = static_cast<int32_t>(input.tokens.size());
    for (const int32_t tok : input.tokens) {
        if (tok < 0 || tok >= cfg.vocab_size) {
            return WARP_ERR_INVALID_ARG;
        }
    }
    if (input.markers.empty() ||
        input.markers.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return WARP_ERR_INVALID_ARG;
    }
    for (const int32_t m : input.markers) {
        if (m < 0 || m >= total_t) {
            return WARP_ERR_INVALID_ARG;
        }
    }

    if (input.mode == WARP_CLASSIFY_MODE_SEPARATE) {
        if (!input.seg_lengths.empty()) {
            return WARP_ERR_INVALID_ARG;
        }
        return attn::validate_nonpaged_cu_seqlens(input.seq_offsets, input.seq_offsets, total_t,
                                                  total_t);
    }
    if (input.mode == WARP_CLASSIFY_MODE_ISOLATED) {
        if (input.seq_offsets.size() < 2U || input.seq_offsets.front() != 0 ||
            input.seq_offsets.back() < 0 ||
            static_cast<size_t>(input.seq_offsets.back()) != input.seg_lengths.size()) {
            return WARP_ERR_INVALID_ARG;
        }
        int64_t sum = 0LL;
        for (size_t u = 0U; u + 1U < input.seq_offsets.size(); ++u) {
            const int32_t sb = input.seq_offsets[u];
            const int32_t se = input.seq_offsets[u + 1U];
            if (sb < 0 || se <= sb || (se - sb) < 2 ||
                static_cast<size_t>(se) > input.seg_lengths.size()) {
                return WARP_ERR_INVALID_ARG;
            }
            for (int32_t s = sb; s < se; ++s) {
                const int32_t len = input.seg_lengths[static_cast<size_t>(s)];
                if (len <= 0) {
                    return WARP_ERR_INVALID_ARG;
                }
                sum += static_cast<int64_t>(len);
                if (sum > static_cast<int64_t>(total_t)) {
                    return WARP_ERR_INVALID_ARG;
                }
            }
        }
        return (sum == static_cast<int64_t>(total_t)) ? WARP_OK : WARP_ERR_INVALID_ARG;
    }
    return WARP_ERR_INVALID_ARG;
}

[[nodiscard]] std::vector<int32_t> build_positions_host(const core::ClassifyRunInput& input) {
    const size_t total_t = input.tokens.size();
    std::vector<int32_t> pos(total_t, 0);
    if (input.mode == WARP_CLASSIFY_MODE_SEPARATE) {
        for (size_t s = 0U; s + 1U < input.seq_offsets.size(); ++s) {
            const int32_t beg = input.seq_offsets[s];
            const int32_t end = input.seq_offsets[s + 1U];
            for (int32_t t = beg; t < end; ++t) {
                pos[static_cast<size_t>(t)] = t - beg;
            }
        }
        return pos;
    }

    int32_t cursor = 0;
    for (size_t u = 0U; u + 1U < input.seq_offsets.size(); ++u) {
        const int32_t sb = input.seq_offsets[u];
        const int32_t se = input.seq_offsets[u + 1U];
        const int32_t state_len = input.seg_lengths[static_cast<size_t>(sb)];
        for (int32_t i = 0; i < state_len; ++i) {
            pos[static_cast<size_t>(cursor + i)] = i;
        }
        cursor += state_len;
        for (int32_t s = sb + 1; s < se; ++s) {
            const int32_t q_len = input.seg_lengths[static_cast<size_t>(s)];
            for (int32_t i = 0; i < q_len; ++i) {
                pos[static_cast<size_t>(cursor + i)] = state_len + i;
            }
            cursor += q_len;
        }
    }
    return pos;
}

[[nodiscard]] std::vector<int32_t> build_unit_isolated_prev_idx(std::span<const int32_t> segs,
                                                                int32_t unit_len) {
    constexpr int kTaps = 3;
    std::vector<int32_t> prev(static_cast<size_t>(kTaps) * static_cast<size_t>(unit_len), -1);
    const auto u_stride = static_cast<size_t>(unit_len);
    const int32_t state_len = segs[0];

    for (int32_t t = 0; t < state_len; ++t) {
        for (int shift = 1; shift <= kTaps; ++shift) {
            if (t - shift >= 0) {
                prev[(static_cast<size_t>(shift - 1) * u_stride) + static_cast<size_t>(t)] =
                    t - shift;
            }
        }
    }
    int32_t b_beg = state_len;
    for (size_t s = 1U; s < segs.size(); ++s) {
        const int32_t q_len = segs[s];
        for (int32_t i = 0; i < q_len; ++i) {
            const int32_t t = b_beg + i;
            for (int shift = 1; shift <= kTaps; ++shift) {
                int32_t src = -1;
                if (i - shift >= 0) {
                    src = b_beg + i - shift;
                } else {
                    const int32_t tail = state_len + (i - shift);
                    if (tail >= 0) {
                        src = tail;
                    }
                }
                prev[(static_cast<size_t>(shift - 1) * u_stride) + static_cast<size_t>(t)] = src;
            }
        }
        b_beg += q_len;
    }
    return prev;
}

[[nodiscard]] std::vector<attn::AttnNonPagedQTileDesc>
build_separate_prune_tiles(std::span<const int32_t> cu_seqlens, std::span<const int32_t> markers,
                           int tile_br = attn::kAttnNonPagedHd256Br) {
    std::vector<attn::AttnNonPagedQTileDesc> tiles;
    tiles.reserve(markers.size());
    for (size_t qi = 0U; qi < markers.size(); ++qi) {
        const int32_t tok = markers[qi];
        const auto it = std::upper_bound(cu_seqlens.begin() + 1, cu_seqlens.end(), tok);
        const size_t s = static_cast<size_t>(it - cu_seqlens.begin()) - 1U;
        const int32_t k_beg = cu_seqlens[s];
        const int32_t k_end = cu_seqlens[s + 1U];
        const auto q_i32 = static_cast<int32_t>(qi);
        if (!tiles.empty() && tiles.back().q_row_count < tile_br &&
            (tiles.back().q_row_start + tiles.back().q_row_count) == q_i32 &&
            tiles.back().span0_k_beg == k_beg && tiles.back().span0_k_end == k_end) {
            tiles.back().q_row_count += 1;
        } else {
            tiles.push_back(attn::AttnNonPagedQTileDesc{
                .q_row_start = q_i32,
                .q_row_count = 1,
                .span0_k_beg = k_beg,
                .span0_k_end = k_end,
                .span1_k_beg = 0,
                .span1_k_end = 0,
            });
        }
    }
    return tiles;
}

[[nodiscard]] std::vector<attn::AttnNonPagedQTileDesc>
slice_tiles_for_q_chunk(std::span<const attn::AttnNonPagedQTileDesc> full_tiles, int32_t q_beg,
                        int32_t q_end) {
    std::vector<attn::AttnNonPagedQTileDesc> out;
    for (const attn::AttnNonPagedQTileDesc& t : full_tiles) {
        const int32_t t_beg = t.q_row_start;
        const int32_t t_end = t.q_row_start + t.q_row_count;
        const int32_t ov_beg = std::max(t_beg, q_beg);
        const int32_t ov_end = std::min(t_end, q_end);
        if (ov_beg < ov_end) {
            attn::AttnNonPagedQTileDesc c = t;
            c.q_row_start = ov_beg - q_beg;
            c.q_row_count = ov_end - ov_beg;
            out.push_back(c);
        }
    }
    return out;
}

struct FastSingleShotState {
    const PplxDecider4bWeights& w;
    kernels::RopeTab rope_tab{};
    ScratchArena& scratch;
    cudaStream_t stream = nullptr;
    cudaStream_t aux_stream = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;

    int total_tokens = 0;
    int num_q = 0;
    bool is_isolated = false;
    bool padded_tail_zeroed = false;
    bool prune_last_layer = true;

    const int32_t* d_tokens = nullptr;
    const int32_t* d_positions = nullptr;
    const int32_t* d_cu_seqlens = nullptr;
    int gdn_num_seqs = 1;
    int32_t iso_state_len = 0;
    int iso_num_q_segs = 0;
    const int32_t* d_iso_cu_q_global = nullptr;
    const int32_t* d_iso_init_idx = nullptr;
    const int32_t* d_iso_prev_idx = nullptr;

    const int32_t* d_markers = nullptr;
    const int32_t* d_pos_sel = nullptr;
    const attn::AttnNonPagedQTileDesc* d_full_tiles = nullptr;
    int num_full_tiles = 0;
    const attn::AttnNonPagedQTileDesc* d_prune_tiles = nullptr;
    int num_prune_tiles = 0;

    float* d_logits_f32 = nullptr;
    const PplxTraceHooks* trace = nullptr;
};

[[nodiscard]] warp_status_t run_single_shot_body(const FastSingleShotState& ctx) noexcept {
    const PplxDecider4bWeights& w = ctx.w;
    const PplxDecider4bConfig& cfg = w.config();
    ScratchArena& scratch = ctx.scratch;
    const cudaStream_t stream = ctx.stream;
    const int64_t rows = static_cast<int64_t>(ctx.total_tokens);
    const int64_t num_q = static_cast<int64_t>(ctx.num_q);
    const gdn::GdnLayerGeometry& geom = w.gdn_geom();
    const attn::AttnNonPagedConfig& attn_cfg =
        ctx.is_isolated ? w.attn_cfg_isolated() : w.attn_cfg_varlen();

    __nv_bfloat16* h = nullptr;
    __nv_bfloat16* d_branch = nullptr;
    __nv_bfloat16* d_norm_bf16 = nullptr;
    if (alloc_scratch(scratch, static_cast<size_t>(rows * cfg.hidden_size), h) != WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(rows * cfg.hidden_size), d_branch) != WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(rows * cfg.hidden_size), d_norm_bf16) !=
            WARP_OK) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    // Shared [T, 4096] GDN/Attn output buffer. For padded short-bucket CUDA Graphs with
    // gdn_num_seqs == 1, a single zero-init at request entry keeps padded rows [total_t, bucket_m)
    // exact 0.0 across all 31 layers so GDN and FA2 skip padded tokens completely.
    const int64_t attn_val_cols =
        std::max<int64_t>(geom.value_dim, static_cast<int64_t>(cfg.num_attention_heads) *
                                              static_cast<int64_t>(cfg.head_dim));
    __nv_bfloat16* d_seq_out = nullptr;
    if (const warp_status_t st =
            alloc_scratch(scratch, static_cast<size_t>(rows * attn_val_cols), d_seq_out);
        st != WARP_OK) {
        return st;
    }

    uint8_t* d_fp8_codes = nullptr;
    float* d_fp8_scale = nullptr;
    if (w.is_quantized()) {
        if (alloc_scratch(scratch, static_cast<size_t>(rows * cfg.hidden_size), d_fp8_codes) !=
                WARP_OK ||
            alloc_scratch(scratch, 1U, d_fp8_scale) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
    }

    const bool can_overlap_aux =
        ctx.aux_stream != nullptr && ctx.ev_fork != nullptr && ctx.ev_join != nullptr;
    bool zero_init_pending = false;
    if (ctx.padded_tail_zeroed) {
        const size_t seq_out_bytes =
            static_cast<size_t>(rows * attn_val_cols) * sizeof(__nv_bfloat16);
        if (can_overlap_aux) {
            if (cudaEventRecord(ctx.ev_fork, stream) != cudaSuccess ||
                cudaStreamWaitEvent(ctx.aux_stream, ctx.ev_fork, 0U) != cudaSuccess ||
                cudaMemsetAsync(d_seq_out, 0, seq_out_bytes, ctx.aux_stream) != cudaSuccess ||
                cudaEventRecord(ctx.ev_join, ctx.aux_stream) != cudaSuccess) {
                return WARP_ERR_CUDA;
            }
            zero_init_pending = true;
        } else if (cudaMemsetAsync(d_seq_out, 0, seq_out_bytes, stream) != cudaSuccess) {
            return WARP_ERR_CUDA;
        }
    }

    // 1. Unscaled embedding gather.
    if (const warp_status_t st = kernels::gather_rows_bf16(w.embed_table(), ctx.d_tokens, h, rows,
                                                           cfg.hidden_size, cfg.vocab_size, stream);
        st != WARP_OK) {
        return st;
    }
    if (ctx.trace != nullptr && ctx.trace->on_embed) {
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        ctx.trace->on_embed(h, rows);
    }

    const auto& layers = w.layers();
    const int last_layer = cfg.num_hidden_layers - 1;
    const bool use_fp8_quant_path = w.is_quantized() && rows > kWindowGemmMaxRows;
    bool has_pending_mlp_out = false;

    // 2. Layers 0 .. last_layer - 1 (or through last_layer when unpruned).
    const int loop_end = ctx.prune_last_layer ? last_layer : cfg.num_hidden_layers;
    for (int l = 0; l < loop_end; ++l) {
        const PplxLayerWeights& lw = layers[static_cast<size_t>(l)];
        const ScratchMarkGuard layer_mg(scratch);

        if (!lw.is_full_attention) {
            __nv_bfloat16* d_qkv = nullptr;
            __nv_bfloat16* d_z = nullptr;
            __nv_bfloat16* d_a = nullptr;
            __nv_bfloat16* d_b = nullptr;
            if (alloc_scratch(scratch, static_cast<size_t>(rows * geom.conv_dim), d_qkv) !=
                    WARP_OK ||
                alloc_scratch(scratch, static_cast<size_t>(rows * geom.value_dim), d_z) !=
                    WARP_OK ||
                alloc_scratch(scratch, static_cast<size_t>(rows * cfg.linear_num_value_heads),
                              d_a) != WARP_OK ||
                alloc_scratch(scratch, static_cast<size_t>(rows * cfg.linear_num_value_heads),
                              d_b) != WARP_OK) {
                return WARP_ERR_OUT_OF_MEMORY;
            }

            if (has_pending_mlp_out) {
                if (const warp_status_t st = kernels::residual_add_prenorm_bf16(
                        h, d_branch, lw.input_layernorm_w, kernels::WarpElemDType::BF16,
                        d_norm_bf16, rows, cfg.hidden_size, cfg.rms_norm_eps, stream,
                        kQwenNormWeightOffset);
                    st != WARP_OK) {
                    return st;
                }
                has_pending_mlp_out = false;
            } else {
                if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
                        h, lw.input_layernorm_w, kernels::WarpElemDType::BF16, true, d_norm_bf16,
                        rows, cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
                    st != WARP_OK) {
                    return st;
                }
            }

            // Overlap custom bf16_dual_proj_split_out on aux_stream with act_fp8 + qkv + z.
            const bool overlap_ab = can_overlap_aux && use_fp8_quant_path;
            if (overlap_ab) {
                if (cudaEventRecord(ctx.ev_fork, stream) != cudaSuccess ||
                    cudaStreamWaitEvent(ctx.aux_stream, ctx.ev_fork, 0U) != cudaSuccess) {
                    return WARP_ERR_CUDA;
                }
                if (const warp_status_t st = kernels::bf16_dual_proj_split_out(
                        d_norm_bf16, lw.in_proj_a_w, lw.in_proj_b_w, d_a, d_b, rows,
                        cfg.linear_num_value_heads, cfg.hidden_size, ctx.aux_stream);
                    st != WARP_OK) {
                    return st;
                }
                if (cudaEventRecord(ctx.ev_join, ctx.aux_stream) != cudaSuccess) {
                    return WARP_ERR_CUDA;
                }
            } else {
                if (const warp_status_t st = kernels::bf16_dual_proj_split_out(
                        d_norm_bf16, lw.in_proj_a_w, lw.in_proj_b_w, d_a, d_b, rows,
                        cfg.linear_num_value_heads, cfg.hidden_size, stream);
                    st != WARP_OK) {
                    return st;
                }
            }

            if (use_fp8_quant_path) {
                std::byte* d_amax = nullptr;
                if (const warp_status_t st =
                        alloc_scratch(scratch, kernels::kActAmaxScratchBytes, d_amax);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = kernels::act_fp8_bf16(
                        d_norm_bf16, d_fp8_codes, d_fp8_scale, rows, cfg.hidden_size, d_amax,
                        kernels::kActAmaxScratchBytes, stream);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = exec_fp8_linear_prequant(
                        w, lw.in_proj_qkv, d_fp8_codes, d_fp8_scale, d_qkv, rows, stream);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = exec_fp8_linear_prequant(
                        w, lw.in_proj_z, d_fp8_codes, d_fp8_scale, d_z, rows, stream);
                    st != WARP_OK) {
                    return st;
                }
            } else {
                if (const warp_status_t st = exec_main_linear_from_bf16(
                        w, lw.in_proj_qkv, d_norm_bf16, d_qkv, rows, scratch, stream);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = exec_main_linear_from_bf16(
                        w, lw.in_proj_z, d_norm_bf16, d_z, rows, scratch, stream);
                    st != WARP_OK) {
                    return st;
                }
            }

            if (overlap_ab || zero_init_pending) {
                if (cudaStreamWaitEvent(stream, ctx.ev_join, 0U) != cudaSuccess) {
                    return WARP_ERR_CUDA;
                }
                zero_init_pending = false;
            }

            if (!ctx.is_isolated) {
                const size_t gdn_sc_bytes = gdn::gdn_prefill_scratch_bytes(
                    w.gdn_cfg(), ctx.total_tokens, ctx.gdn_num_seqs, true);
                std::byte* d_gdn_sc = nullptr;
                if (const warp_status_t st = alloc_scratch(scratch, gdn_sc_bytes, d_gdn_sc);
                    st != WARP_OK) {
                    return st;
                }
                gdn::GdnRecurrenceChunkedParams rp{};
                rp.mixed_qkv = d_qkv;
                rp.z = d_z;
                rp.a = d_a;
                rp.b = d_b;
                rp.a_log = lw.a_log_f32;
                rp.dt_bias = lw.dt_bias_f32;
                rp.norm_w = lw.gdn_norm_w;
                rp.out = d_seq_out;
                rp.d_cu_seqlens = ctx.d_cu_seqlens;
                rp.conv_w = lw.conv1d_w;
                rp.total_tokens = ctx.total_tokens;
                rp.num_seqs = ctx.gdn_num_seqs;
                rp.transient_mode = true;
                rp.scratch = d_gdn_sc;
                rp.scratch_bytes = gdn_sc_bytes;
                rp.cfg = w.gdn_cfg();
                if (const warp_status_t st = gdn::gdn_recurrence_chunked(rp, stream);
                    st != WARP_OK) {
                    return st;
                }
            } else {
                const size_t sc_state =
                    gdn::gdn_prefill_scratch_bytes(w.gdn_cfg(), ctx.iso_state_len, 1, false);
                const size_t sc_q =
                    (ctx.iso_num_q_segs > 0)
                        ? gdn::gdn_prefill_scratch_bytes(w.gdn_cfg(), ctx.total_tokens,
                                                         ctx.iso_num_q_segs, true)
                        : 0U;
                const size_t sc_max = std::max(sc_state, sc_q);
                std::byte* d_gdn_sc = nullptr;
                float* d_state_buf = nullptr;
                if (alloc_scratch(scratch, sc_max, d_gdn_sc) != WARP_OK ||
                    alloc_scratch(scratch, geom.state_elems_per_layer, d_state_buf) != WARP_OK) {
                    return WARP_ERR_OUT_OF_MEMORY;
                }

                gdn::GdnRecurrenceChunkedParams fs{};
                fs.mixed_qkv = d_qkv;
                fs.z = d_z;
                fs.a = d_a;
                fs.b = d_b;
                fs.a_log = lw.a_log_f32;
                fs.dt_bias = lw.dt_bias_f32;
                fs.norm_w = lw.gdn_norm_w;
                fs.out = d_seq_out;
                fs.final_state = d_state_buf;
                fs.conv_w = lw.conv1d_w;
                fs.total_tokens = ctx.iso_state_len;
                fs.num_seqs = 1;
                fs.transient_mode = false;
                fs.scratch = d_gdn_sc;
                fs.scratch_bytes = sc_max;
                fs.cfg = w.gdn_cfg();
                if (const warp_status_t st = gdn::gdn_recurrence_chunked(fs, stream);
                    st != WARP_OK) {
                    return st;
                }

                if (ctx.iso_num_q_segs > 0) {
                    gdn::GdnRecurrenceChunkedParams fq{};
                    fq.mixed_qkv = d_qkv;
                    fq.z = d_z;
                    fq.a = d_a;
                    fq.b = d_b;
                    fq.a_log = lw.a_log_f32;
                    fq.dt_bias = lw.dt_bias_f32;
                    fq.norm_w = lw.gdn_norm_w;
                    fq.out = d_seq_out;
                    fq.initial_state = d_state_buf;
                    fq.d_cu_seqlens = ctx.d_iso_cu_q_global;
                    fq.d_initial_state_idx = ctx.d_iso_init_idx;
                    fq.conv_w = lw.conv1d_w;
                    fq.d_prev_idx = ctx.d_iso_prev_idx;
                    fq.total_tokens = ctx.total_tokens;
                    fq.num_seqs = ctx.iso_num_q_segs;
                    fq.transient_mode = true;
                    fq.scratch = d_gdn_sc;
                    fq.scratch_bytes = sc_max;
                    fq.cfg = w.gdn_cfg();
                    if (const warp_status_t st = gdn::gdn_recurrence_chunked(fq, stream);
                        st != WARP_OK) {
                        return st;
                    }
                }
            }

            if (const warp_status_t st = exec_main_linear_from_bf16(
                    w, lw.gdn_out_proj, d_seq_out, d_branch, rows, scratch, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            const int64_t q_proj_cols = static_cast<int64_t>(cfg.num_attention_heads) *
                                        static_cast<int64_t>(cfg.head_dim) * 2LL;
            const int64_t q_cols =
                static_cast<int64_t>(cfg.num_attention_heads) * static_cast<int64_t>(cfg.head_dim);
            const int64_t kv_cols =
                static_cast<int64_t>(cfg.num_key_value_heads) * static_cast<int64_t>(cfg.head_dim);

            __nv_bfloat16* d_q_proj = nullptr;
            __nv_bfloat16* d_k = nullptr;
            __nv_bfloat16* d_v = nullptr;
            __nv_bfloat16* d_q_rot = nullptr;
            if (alloc_scratch(scratch, static_cast<size_t>(rows * q_proj_cols), d_q_proj) !=
                    WARP_OK ||
                alloc_scratch(scratch, static_cast<size_t>(rows * kv_cols), d_k) != WARP_OK ||
                alloc_scratch(scratch, static_cast<size_t>(rows * kv_cols), d_v) != WARP_OK ||
                alloc_scratch(scratch, static_cast<size_t>(rows * q_cols), d_q_rot) != WARP_OK) {
                return WARP_ERR_OUT_OF_MEMORY;
            }
            if (zero_init_pending) {
                if (cudaStreamWaitEvent(stream, ctx.ev_join, 0U) != cudaSuccess) {
                    return WARP_ERR_CUDA;
                }
                zero_init_pending = false;
            }

            if (use_fp8_quant_path) {
                std::byte* d_amax = nullptr;
                if (const warp_status_t st =
                        alloc_scratch(scratch, kernels::kActAmaxScratchBytes, d_amax);
                    st != WARP_OK) {
                    return st;
                }
                if (has_pending_mlp_out) {
                    if (const warp_status_t st = kernels::residual_add_rmsnorm_act_fp8_bf16(
                            h, d_branch, lw.input_layernorm_w, kernels::WarpElemDType::BF16,
                            d_fp8_codes, d_fp8_scale, rows, cfg.hidden_size, cfg.rms_norm_eps,
                            d_amax, kernels::kActAmaxScratchBytes, stream, kQwenNormWeightOffset,
                            0.0F);
                        st != WARP_OK) {
                        return st;
                    }
                    has_pending_mlp_out = false;
                } else {
                    if (const warp_status_t st = kernels::rmsnorm_act_fp8_bf16(
                            h, lw.input_layernorm_w, kernels::WarpElemDType::BF16, d_fp8_codes,
                            d_fp8_scale, rows, cfg.hidden_size, cfg.rms_norm_eps, d_amax,
                            kernels::kActAmaxScratchBytes, stream, kQwenNormWeightOffset, 0.0F);
                        st != WARP_OK) {
                        return st;
                    }
                }
                if (const warp_status_t st = exec_fp8_linear_prequant(
                        w, lw.q_proj, d_fp8_codes, d_fp8_scale, d_q_proj, rows, stream);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = exec_fp8_linear_prequant(
                        w, lw.k_proj, d_fp8_codes, d_fp8_scale, d_k, rows, stream);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = exec_fp8_linear_prequant(
                        w, lw.v_proj, d_fp8_codes, d_fp8_scale, d_v, rows, stream);
                    st != WARP_OK) {
                    return st;
                }
            } else {
                if (has_pending_mlp_out) {
                    if (const warp_status_t st = kernels::residual_add_prenorm_bf16(
                            h, d_branch, lw.input_layernorm_w, kernels::WarpElemDType::BF16,
                            d_norm_bf16, rows, cfg.hidden_size, cfg.rms_norm_eps, stream,
                            kQwenNormWeightOffset);
                        st != WARP_OK) {
                        return st;
                    }
                    has_pending_mlp_out = false;
                } else {
                    if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
                            h, lw.input_layernorm_w, kernels::WarpElemDType::BF16, true,
                            d_norm_bf16, rows, cfg.hidden_size, cfg.rms_norm_eps, stream,
                            kQwenNormWeightOffset);
                        st != WARP_OK) {
                        return st;
                    }
                }
                if (const warp_status_t st = exec_main_linear_from_bf16(
                        w, lw.q_proj, d_norm_bf16, d_q_proj, rows, scratch, stream);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = exec_main_linear_from_bf16(w, lw.k_proj, d_norm_bf16,
                                                                        d_k, rows, scratch, stream);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = exec_main_linear_from_bf16(w, lw.v_proj, d_norm_bf16,
                                                                        d_v, rows, scratch, stream);
                    st != WARP_OK) {
                    return st;
                }
            }

            const attn::AttnNonPagedQkvPrepParams prep{
                .q_proj = d_q_proj,
                .q_out = d_q_rot,
                .q_norm_w = lw.q_norm_w,
                .d_q_positions = ctx.d_positions,
                .q_rows = ctx.total_tokens,
                .q_in_head_stride = 2 * cfg.head_dim,
                .k_in = d_k,
                .k_out = d_k,
                .k_norm_w = lw.k_norm_w,
                .d_k_positions = ctx.d_positions,
                .k_rows = ctx.total_tokens,
                .n_head = cfg.num_attention_heads,
                .n_kv = cfg.num_key_value_heads,
                .head_dim = cfg.head_dim,
                .eps = cfg.rms_norm_eps,
                .weight_offset = kQwenNormWeightOffset,
                .rope_tab = ctx.rope_tab,
            };
            if (const warp_status_t st = attn::attn_qkv_prep_gated_bf16(prep, stream);
                st != WARP_OK) {
                return st;
            }

            const attn::AttnNonPagedParams ap{
                .q = d_q_rot,
                .k = d_k,
                .v = d_v,
                .out = d_seq_out,
                .gate = d_q_proj + cfg.head_dim,
                .gate_head_stride = 2 * cfg.head_dim,
                .total_q = ctx.total_tokens,
                .total_k = ctx.total_tokens,
                .d_tiles = ctx.d_full_tiles,
                .num_q_tiles = ctx.num_full_tiles,
                .cfg = attn_cfg,
            };
            if (const warp_status_t st = attn::attn_nonpaged_bf16(ap, stream); st != WARP_OK) {
                return st;
            }

            if (const warp_status_t st = exec_main_linear_from_bf16(
                    w, lw.o_proj, d_seq_out, d_branch, rows, scratch, stream);
                st != WARP_OK) {
                return st;
            }
        }

        // Release GDN/Attn temporaries before running MLP.
        (void)scratch.reset(layer_mg.mark);

        if (const warp_status_t st =
                exec_mlp_block(w, lw, h, d_branch, d_branch, rows, scratch, stream);
            st != WARP_OK) {
            return st;
        }
        has_pending_mlp_out = true;

        if (ctx.trace != nullptr && ctx.trace->on_layer_out) {
            if (const warp_status_t st =
                    kernels::residual_add_bf16(h, d_branch, rows, cfg.hidden_size, stream);
                st != WARP_OK) {
                return st;
            }
            has_pending_mlp_out = false;
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            ctx.trace->on_layer_out(l, h, rows);
        }
    }

    // 3. Layer 31 (full prune_last or unpruned) + final norm + FP32 readout.
    if (ctx.prune_last_layer) {
        const PplxLayerWeights& lw = layers[static_cast<size_t>(last_layer)];
        const int64_t q_proj_cols = static_cast<int64_t>(cfg.num_attention_heads) *
                                    static_cast<int64_t>(cfg.head_dim) * 2LL;
        const int64_t q_cols =
            static_cast<int64_t>(cfg.num_attention_heads) * static_cast<int64_t>(cfg.head_dim);
        const int64_t kv_cols =
            static_cast<int64_t>(cfg.num_key_value_heads) * static_cast<int64_t>(cfg.head_dim);

        const ScratchMarkGuard l31_mg(scratch);
        __nv_bfloat16* d_k = nullptr;
        __nv_bfloat16* d_v = nullptr;
        __nv_bfloat16* h_sel = nullptr;
        __nv_bfloat16* d_norm_sel = nullptr;
        __nv_bfloat16* d_q_proj_sel = nullptr;
        __nv_bfloat16* d_q_rot_sel = nullptr;
        __nv_bfloat16* d_attn_out_sel = nullptr;
        __nv_bfloat16* d_branch_sel = nullptr;
        if (alloc_scratch(scratch, static_cast<size_t>(rows * kv_cols), d_k) != WARP_OK ||
            alloc_scratch(scratch, static_cast<size_t>(rows * kv_cols), d_v) != WARP_OK ||
            alloc_scratch(scratch, static_cast<size_t>(num_q * cfg.hidden_size), h_sel) !=
                WARP_OK ||
            alloc_scratch(scratch, static_cast<size_t>(num_q * cfg.hidden_size), d_norm_sel) !=
                WARP_OK ||
            alloc_scratch(scratch, static_cast<size_t>(num_q * q_proj_cols), d_q_proj_sel) !=
                WARP_OK ||
            alloc_scratch(scratch, static_cast<size_t>(num_q * q_cols), d_q_rot_sel) != WARP_OK ||
            alloc_scratch(scratch, static_cast<size_t>(num_q * q_cols), d_attn_out_sel) !=
                WARP_OK ||
            alloc_scratch(scratch, static_cast<size_t>(num_q * cfg.hidden_size), d_branch_sel) !=
                WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }

        const int sm_count = static_cast<int>(w.runtime().prober_result().sm_count);
        const bool overlap_l31_q =
            can_overlap_aux && use_fp8_quant_path && num_q <= kWindowGemmMaxRows &&
            kernels::select_fp8_gemm_regime(w.fp8_cal(), num_q, lw.q_proj.n, lw.q_proj.k) ==
                kernels::Fp8GemmRegime::DecodeW8A16;

        if (use_fp8_quant_path) {
            std::byte* d_amax = nullptr;
            if (const warp_status_t st =
                    alloc_scratch(scratch, kernels::kActAmaxScratchBytes, d_amax);
                st != WARP_OK) {
                return st;
            }
            if (has_pending_mlp_out) {
                if (const warp_status_t st = kernels::residual_add_rmsnorm_act_fp8_bf16(
                        h, d_branch, lw.input_layernorm_w, kernels::WarpElemDType::BF16,
                        d_fp8_codes, d_fp8_scale, rows, cfg.hidden_size, cfg.rms_norm_eps, d_amax,
                        kernels::kActAmaxScratchBytes, stream, kQwenNormWeightOffset, 0.0F);
                    st != WARP_OK) {
                    return st;
                }
                has_pending_mlp_out = false;
            } else {
                if (const warp_status_t st = kernels::rmsnorm_act_fp8_bf16(
                        h, lw.input_layernorm_w, kernels::WarpElemDType::BF16, d_fp8_codes,
                        d_fp8_scale, rows, cfg.hidden_size, cfg.rms_norm_eps, d_amax,
                        kernels::kActAmaxScratchBytes, stream, kQwenNormWeightOffset, 0.0F);
                    st != WARP_OK) {
                    return st;
                }
            }
            if (overlap_l31_q) {
                const size_t q_sk_bytes =
                    kernels::fp8_w8a16_scratch_bytes(num_q, lw.q_proj.n, lw.q_proj.k, sm_count);
                std::byte* q_sk_ptr = nullptr;
                if (q_sk_bytes > 0U) {
                    if (const warp_status_t st = alloc_scratch(scratch, q_sk_bytes, q_sk_ptr);
                        st != WARP_OK) {
                        return st;
                    }
                }
                if (cudaEventRecord(ctx.ev_fork, stream) != cudaSuccess ||
                    cudaStreamWaitEvent(ctx.aux_stream, ctx.ev_fork, 0U) != cudaSuccess) {
                    return WARP_ERR_CUDA;
                }
                if (const warp_status_t st = kernels::gather_rows_bf16(
                        h, ctx.d_markers, h_sel, num_q, cfg.hidden_size, rows, ctx.aux_stream);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
                        h_sel, lw.input_layernorm_w, kernels::WarpElemDType::BF16, true, d_norm_sel,
                        num_q, cfg.hidden_size, cfg.rms_norm_eps, ctx.aux_stream,
                        kQwenNormWeightOffset);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = kernels::fp8_w8a16_window_gemm_bf16(
                        d_norm_sel, reinterpret_cast<const uint8_t*>(lw.q_proj.data),
                        lw.q_proj.global_scale, d_q_proj_sel, num_q, lw.q_proj.n, lw.q_proj.k,
                        sm_count, q_sk_ptr, q_sk_bytes, ctx.aux_stream);
                    st != WARP_OK) {
                    return st;
                }
                if (cudaEventRecord(ctx.ev_join, ctx.aux_stream) != cudaSuccess) {
                    return WARP_ERR_CUDA;
                }
            }
            if (const warp_status_t st = exec_fp8_linear_prequant(w, lw.k_proj, d_fp8_codes,
                                                                  d_fp8_scale, d_k, rows, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = exec_fp8_linear_prequant(w, lw.v_proj, d_fp8_codes,
                                                                  d_fp8_scale, d_v, rows, stream);
                st != WARP_OK) {
                return st;
            }
            if (overlap_l31_q) {
                if (cudaStreamWaitEvent(stream, ctx.ev_join, 0U) != cudaSuccess) {
                    return WARP_ERR_CUDA;
                }
            }
        } else {
            if (has_pending_mlp_out) {
                if (const warp_status_t st = kernels::residual_add_prenorm_bf16(
                        h, d_branch, lw.input_layernorm_w, kernels::WarpElemDType::BF16,
                        d_norm_bf16, rows, cfg.hidden_size, cfg.rms_norm_eps, stream,
                        kQwenNormWeightOffset);
                    st != WARP_OK) {
                    return st;
                }
                has_pending_mlp_out = false;
            } else {
                if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
                        h, lw.input_layernorm_w, kernels::WarpElemDType::BF16, true, d_norm_bf16,
                        rows, cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
                    st != WARP_OK) {
                    return st;
                }
            }
            if (const warp_status_t st = exec_main_linear_from_bf16(w, lw.k_proj, d_norm_bf16, d_k,
                                                                    rows, scratch, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = exec_main_linear_from_bf16(w, lw.v_proj, d_norm_bf16, d_v,
                                                                    rows, scratch, stream);
                st != WARP_OK) {
                return st;
            }
        }

        if (!overlap_l31_q) {
            if (const warp_status_t st = kernels::gather_rows_bf16(h, ctx.d_markers, h_sel, num_q,
                                                                   cfg.hidden_size, rows, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
                    h_sel, lw.input_layernorm_w, kernels::WarpElemDType::BF16, true, d_norm_sel,
                    num_q, cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = exec_main_linear_from_bf16(
                    w, lw.q_proj, d_norm_sel, d_q_proj_sel, num_q, scratch, stream);
                st != WARP_OK) {
                return st;
            }
        }

        // Fuse Q-prep (num_q rows) + K-prep (T rows) in one launch.
        const attn::AttnNonPagedQkvPrepParams prep{
            .q_proj = d_q_proj_sel,
            .q_out = d_q_rot_sel,
            .q_norm_w = lw.q_norm_w,
            .d_q_positions = ctx.d_pos_sel,
            .q_rows = ctx.num_q,
            .q_in_head_stride = 2 * cfg.head_dim,
            .k_in = d_k,
            .k_out = d_k,
            .k_norm_w = lw.k_norm_w,
            .d_k_positions = ctx.d_positions,
            .k_rows = ctx.total_tokens,
            .n_head = cfg.num_attention_heads,
            .n_kv = cfg.num_key_value_heads,
            .head_dim = cfg.head_dim,
            .eps = cfg.rms_norm_eps,
            .weight_offset = kQwenNormWeightOffset,
            .rope_tab = ctx.rope_tab,
        };
        if (const warp_status_t st = attn::attn_qkv_prep_gated_bf16(prep, stream); st != WARP_OK) {
            return st;
        }

        const attn::AttnNonPagedParams ap{
            .q = d_q_rot_sel,
            .k = d_k,
            .v = d_v,
            .out = d_attn_out_sel,
            .gate = d_q_proj_sel + cfg.head_dim,
            .gate_head_stride = 2 * cfg.head_dim,
            .total_q = ctx.num_q,
            .total_k = ctx.total_tokens,
            .d_tiles = ctx.d_prune_tiles,
            .num_q_tiles = ctx.num_prune_tiles,
            .cfg = attn_cfg,
        };
        if (const warp_status_t st = attn::attn_nonpaged_bf16(ap, stream); st != WARP_OK) {
            return st;
        }

        if (const warp_status_t st = exec_main_linear_from_bf16(
                w, lw.o_proj, d_attn_out_sel, d_branch_sel, num_q, scratch, stream);
            st != WARP_OK) {
            return st;
        }

        // Layer-31 MLP strictly on num_q rows.
        if (const warp_status_t st =
                exec_mlp_block(w, lw, h_sel, d_branch_sel, d_branch_sel, num_q, scratch, stream);
            st != WARP_OK) {
            return st;
        }

        if (const warp_status_t st = kernels::residual_add_prenorm_bf16(
                h_sel, d_branch_sel, w.final_norm_w(), kernels::WarpElemDType::BF16, d_norm_sel,
                num_q, cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
            st != WARP_OK) {
            return st;
        }
        if (ctx.trace != nullptr && ctx.trace->on_final_norm) {
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return cuda_to_warp(err);
            }
            ctx.trace->on_final_norm(d_norm_sel, num_q);
        }
        return exec_readout_f32(w, d_norm_sel, ctx.d_logits_f32, num_q, stream);
    }

    // Unpruned Layer 31 finish (diagnostic equivalence path).
    if (has_pending_mlp_out) {
        if (const warp_status_t st =
                kernels::residual_add_bf16(h, d_branch, rows, cfg.hidden_size, stream);
            st != WARP_OK) {
            return st;
        }
    }
    __nv_bfloat16* h_sel = nullptr;
    __nv_bfloat16* d_norm_sel = nullptr;
    if (alloc_scratch(scratch, static_cast<size_t>(num_q * cfg.hidden_size), h_sel) != WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(num_q * cfg.hidden_size), d_norm_sel) !=
            WARP_OK) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    if (const warp_status_t st = kernels::gather_rows_bf16(h, ctx.d_markers, h_sel, num_q,
                                                           cfg.hidden_size, rows, stream);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
            h_sel, w.final_norm_w(), kernels::WarpElemDType::BF16, true, d_norm_sel, num_q,
            cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
        st != WARP_OK) {
        return st;
    }
    if (ctx.trace != nullptr && ctx.trace->on_final_norm) {
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        ctx.trace->on_final_norm(d_norm_sel, num_q);
    }
    return exec_readout_f32(w, d_norm_sel, ctx.d_logits_f32, num_q, stream);
}

[[nodiscard]] warp_status_t
run_gdn_chunk_step(const PplxDecider4bWeights& w, const PplxLayerWeights& lw,
                   __nv_bfloat16* h_chunk, int chunk_rows, int num_seqs, const int32_t* d_cu_local,
                   const float* initial_state, float* final_state, const int32_t* d_init_state_idx,
                   const float* initial_conv_state, float* final_conv_state,
                   const int32_t* d_prev_idx, bool transient_mode, ScratchArena& scratch,
                   cudaStream_t stream) noexcept {
    const PplxDecider4bConfig& cfg = w.config();
    const gdn::GdnLayerGeometry& geom = w.gdn_geom();
    const int64_t rows = static_cast<int64_t>(chunk_rows);
    const ScratchMarkGuard mg(scratch);

    __nv_bfloat16* d_norm = nullptr;
    __nv_bfloat16* d_qkv = nullptr;
    __nv_bfloat16* d_z = nullptr;
    __nv_bfloat16* d_a = nullptr;
    __nv_bfloat16* d_b = nullptr;
    __nv_bfloat16* d_gdn_out = nullptr;
    if (alloc_scratch(scratch, static_cast<size_t>(rows * cfg.hidden_size), d_norm) != WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(rows * geom.conv_dim), d_qkv) != WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(rows * geom.value_dim), d_z) != WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(rows * cfg.linear_num_value_heads), d_a) !=
            WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(rows * cfg.linear_num_value_heads), d_b) !=
            WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(rows * geom.value_dim), d_gdn_out) != WARP_OK) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
            h_chunk, lw.input_layernorm_w, kernels::WarpElemDType::BF16, true, d_norm, rows,
            cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = kernels::bf16_dual_proj_split_out(
            d_norm, lw.in_proj_a_w, lw.in_proj_b_w, d_a, d_b, rows, cfg.linear_num_value_heads,
            cfg.hidden_size, stream);
        st != WARP_OK) {
        return st;
    }

    if (w.is_quantized() && rows > kWindowGemmMaxRows) {
        const ScratchMarkGuard qmg(scratch);
        uint8_t* d_fp8 = nullptr;
        float* d_sc = nullptr;
        std::byte* d_amax = nullptr;
        if (alloc_scratch(scratch, static_cast<size_t>(rows * cfg.hidden_size), d_fp8) != WARP_OK ||
            alloc_scratch(scratch, 1U, d_sc) != WARP_OK ||
            alloc_scratch(scratch, kernels::kActAmaxScratchBytes, d_amax) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }
        if (const warp_status_t st =
                kernels::act_fp8_bf16(d_norm, d_fp8, d_sc, rows, cfg.hidden_size, d_amax,
                                      kernels::kActAmaxScratchBytes, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                exec_fp8_linear_prequant(w, lw.in_proj_qkv, d_fp8, d_sc, d_qkv, rows, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                exec_fp8_linear_prequant(w, lw.in_proj_z, d_fp8, d_sc, d_z, rows, stream);
            st != WARP_OK) {
            return st;
        }
    } else {
        if (const warp_status_t st =
                exec_main_linear_from_bf16(w, lw.in_proj_qkv, d_norm, d_qkv, rows, scratch, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                exec_main_linear_from_bf16(w, lw.in_proj_z, d_norm, d_z, rows, scratch, stream);
            st != WARP_OK) {
            return st;
        }
    }

    {
        const ScratchMarkGuard rmg(scratch);
        const size_t gdn_sc_bytes =
            gdn::gdn_prefill_scratch_bytes(w.gdn_cfg(), chunk_rows, num_seqs, transient_mode);
        std::byte* d_gdn_sc = nullptr;
        if (const warp_status_t st = alloc_scratch(scratch, gdn_sc_bytes, d_gdn_sc);
            st != WARP_OK) {
            return st;
        }
        gdn::GdnRecurrenceChunkedParams rp{};
        rp.mixed_qkv = d_qkv;
        rp.z = d_z;
        rp.a = d_a;
        rp.b = d_b;
        rp.a_log = lw.a_log_f32;
        rp.dt_bias = lw.dt_bias_f32;
        rp.norm_w = lw.gdn_norm_w;
        rp.out = d_gdn_out;
        rp.initial_state = initial_state;
        rp.final_state = final_state;
        rp.d_cu_seqlens = d_cu_local;
        rp.d_initial_state_idx = d_init_state_idx;
        rp.conv_w = lw.conv1d_w;
        rp.initial_conv_state = initial_conv_state;
        rp.final_conv_state = final_conv_state;
        rp.d_prev_idx = d_prev_idx;
        rp.total_tokens = chunk_rows;
        rp.num_seqs = num_seqs;
        rp.transient_mode = transient_mode;
        rp.scratch = d_gdn_sc;
        rp.scratch_bytes = gdn_sc_bytes;
        rp.cfg = w.gdn_cfg();
        if (const warp_status_t st = gdn::gdn_recurrence_chunked(rp, stream); st != WARP_OK) {
            return st;
        }
    }

    if (const warp_status_t st = exec_main_linear_from_bf16(w, lw.gdn_out_proj, d_gdn_out, d_norm,
                                                            rows, scratch, stream);
        st != WARP_OK) {
        return st;
    }
    return kernels::residual_add_bf16(h_chunk, d_norm, rows, cfg.hidden_size, stream);
}

[[nodiscard]] warp_status_t
stream_single_seq_gdn(const PplxDecider4bWeights& w, const PplxLayerWeights& lw, __nv_bfloat16* h,
                      int32_t seq_beg, int32_t seq_len, int c_max, const float* init_state,
                      const float* init_conv, float* out_state, float* out_conv,
                      ScratchArena& scratch, cudaStream_t stream) noexcept {
    const size_t hidden = static_cast<size_t>(w.config().hidden_size);
    if (seq_len <= c_max) {
        const bool transient = (out_state == nullptr && out_conv == nullptr);
        return run_gdn_chunk_step(w, lw, h + (static_cast<size_t>(seq_beg) * hidden), seq_len, 1,
                                  nullptr, init_state, out_state, nullptr, init_conv, out_conv,
                                  nullptr, transient, scratch, stream);
    }

    const gdn::GdnLayerGeometry& geom = w.gdn_geom();
    const ScratchMarkGuard mg(scratch);
    float* d_st_ping = nullptr;
    float* d_st_pong = nullptr;
    float* d_cv_ping = nullptr;
    float* d_cv_pong = nullptr;
    if (alloc_scratch(scratch, geom.state_elems_per_layer, d_st_ping) != WARP_OK ||
        alloc_scratch(scratch, geom.state_elems_per_layer, d_st_pong) != WARP_OK ||
        alloc_scratch(scratch, geom.conv_history_elems_per_layer, d_cv_ping) != WARP_OK ||
        alloc_scratch(scratch, geom.conv_history_elems_per_layer, d_cv_pong) != WARP_OK) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    int chunk_idx = 0;
    for (int32_t off = 0; off < seq_len; off += c_max, ++chunk_idx) {
        const int32_t len = std::min<int32_t>(c_max, seq_len - off);
        const bool is_first = (off == 0);
        const bool is_last = ((off + len) >= seq_len);

        const float* in_st = is_first ? init_state : ((chunk_idx & 1) != 0 ? d_st_ping : d_st_pong);
        const float* in_cv = is_first ? init_conv : ((chunk_idx & 1) != 0 ? d_cv_ping : d_cv_pong);
        float* dst_st = is_last ? out_state : ((chunk_idx & 1) == 0 ? d_st_ping : d_st_pong);
        float* dst_cv = is_last ? out_conv : ((chunk_idx & 1) == 0 ? d_cv_ping : d_cv_pong);
        const bool transient = is_last && (out_state == nullptr && out_conv == nullptr);

        if (const warp_status_t st = run_gdn_chunk_step(
                w, lw, h + (static_cast<size_t>(seq_beg + off) * hidden), len, 1, nullptr, in_st,
                dst_st, nullptr, in_cv, dst_cv, nullptr, transient, scratch, stream);
            st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t run_chunked_gdn_layer(const PplxDecider4bWeights& w,
                                                  const PplxLayerWeights& lw, __nv_bfloat16* h,
                                                  const core::ClassifyRunInput& input,
                                                  ScratchArena& scratch,
                                                  cudaStream_t stream) noexcept {
    const size_t hidden = static_cast<size_t>(w.config().hidden_size);
    if (input.mode == WARP_CLASSIFY_MODE_SEPARATE) {
        const size_t num_seqs = input.seq_offsets.size() - 1U;
        size_t s = 0U;
        while (s < num_seqs) {
            const int32_t first_beg = input.seq_offsets[s];
            const int32_t first_len = input.seq_offsets[s + 1U] - first_beg;
            if (first_len > kGdnChunkLarge) {
                if (const warp_status_t st =
                        stream_single_seq_gdn(w, lw, h, first_beg, first_len, kGdnChunkLarge,
                                              nullptr, nullptr, nullptr, nullptr, scratch, stream);
                    st != WARP_OK) {
                    return st;
                }
                ++s;
                continue;
            }
            std::vector<int32_t> cu_local;
            cu_local.push_back(0);
            int32_t batch_toks = 0;
            while (s < num_seqs) {
                const int32_t len = input.seq_offsets[s + 1U] - input.seq_offsets[s];
                if (batch_toks > 0 && (batch_toks + len) > kGdnChunkLarge) {
                    break;
                }
                batch_toks += len;
                cu_local.push_back(batch_toks);
                ++s;
            }
            const ScratchMarkGuard bmg(scratch);
            int32_t* d_cu_local = nullptr;
            const int n_batch_seqs = static_cast<int>(cu_local.size()) - 1;
            if (n_batch_seqs > 1) {
                if (const warp_status_t st = alloc_scratch(scratch, cu_local.size(), d_cu_local);
                    st != WARP_OK) {
                    return st;
                }
                if (const cudaError_t err = cudaMemcpyAsync(d_cu_local, cu_local.data(),
                                                            cu_local.size() * sizeof(int32_t),
                                                            cudaMemcpyHostToDevice, stream);
                    err != cudaSuccess) {
                    return cuda_to_warp(err);
                }
            }
            if (const warp_status_t st =
                    run_gdn_chunk_step(w, lw, h + (static_cast<size_t>(first_beg) * hidden),
                                       batch_toks, n_batch_seqs, d_cu_local, nullptr, nullptr,
                                       nullptr, nullptr, nullptr, nullptr, true, scratch, stream);
                st != WARP_OK) {
                return st;
            }
        }
        return WARP_OK;
    }

    const gdn::GdnLayerGeometry& geom = w.gdn_geom();
    int32_t unit_beg = 0;
    for (size_t u = 0U; u + 1U < input.seq_offsets.size(); ++u) {
        const int32_t sb = input.seq_offsets[u];
        const int32_t se = input.seq_offsets[u + 1U];
        const int32_t state_len = input.seg_lengths[static_cast<size_t>(sb)];
        int32_t unit_len = 0;
        for (int32_t s = sb; s < se; ++s) {
            unit_len += input.seg_lengths[static_cast<size_t>(s)];
        }

        const ScratchMarkGuard umg(scratch);
        float* d_unit_state = nullptr;
        float* d_unit_conv = nullptr;
        if (alloc_scratch(scratch, geom.state_elems_per_layer, d_unit_state) != WARP_OK ||
            alloc_scratch(scratch, geom.conv_history_elems_per_layer, d_unit_conv) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }

        if (const warp_status_t st =
                stream_single_seq_gdn(w, lw, h, unit_beg, state_len, kGdnChunkLarge, nullptr,
                                      nullptr, d_unit_state, d_unit_conv, scratch, stream);
            st != WARP_OK) {
            return st;
        }

        int32_t q_cursor = unit_beg + state_len;
        int32_t s = sb + 1;
        while (s < se) {
            const int32_t first_len = input.seg_lengths[static_cast<size_t>(s)];
            if (first_len > kGdnChunkLarge) {
                if (const warp_status_t st = stream_single_seq_gdn(
                        w, lw, h, q_cursor, first_len, kGdnChunkLarge, d_unit_state, d_unit_conv,
                        nullptr, nullptr, scratch, stream);
                    st != WARP_OK) {
                    return st;
                }
                q_cursor += first_len;
                ++s;
                continue;
            }

            const int32_t batch_beg = q_cursor;
            std::vector<int32_t> cu_local;
            cu_local.push_back(0);
            int32_t batch_toks = 0;
            int n_batch = 0;
            while (s < se && n_batch < kMaxIsoBatchSeqs) {
                const int32_t len = input.seg_lengths[static_cast<size_t>(s)];
                if (batch_toks > 0 && (batch_toks + len) > kGdnChunkLarge) {
                    break;
                }
                batch_toks += len;
                cu_local.push_back(batch_toks);
                q_cursor += len;
                ++n_batch;
                ++s;
            }

            if (n_batch == 1) {
                if (const warp_status_t st =
                        run_gdn_chunk_step(w, lw, h + (static_cast<size_t>(batch_beg) * hidden),
                                           batch_toks, 1, nullptr, d_unit_state, nullptr, nullptr,
                                           d_unit_conv, nullptr, nullptr, true, scratch, stream);
                    st != WARP_OK) {
                    return st;
                }
            } else {
                const ScratchMarkGuard bmg(scratch);
                int32_t* d_cu_local = nullptr;
                int32_t* d_init_idx = nullptr;
                float* d_rep_conv = nullptr;
                if (alloc_scratch(scratch, cu_local.size(), d_cu_local) != WARP_OK ||
                    alloc_scratch(scratch, static_cast<size_t>(n_batch), d_init_idx) != WARP_OK ||
                    alloc_scratch(scratch,
                                  static_cast<size_t>(n_batch) * geom.conv_history_elems_per_layer,
                                  d_rep_conv) != WARP_OK) {
                    return WARP_ERR_OUT_OF_MEMORY;
                }
                const std::vector<int32_t> zeros(static_cast<size_t>(n_batch), 0);
                if (cudaMemcpyAsync(d_cu_local, cu_local.data(), cu_local.size() * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(d_init_idx, zeros.data(), zeros.size() * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    return WARP_ERR_CUDA;
                }
                for (int bi = 0; bi < n_batch; ++bi) {
                    if (cudaMemcpyAsync(d_rep_conv + (static_cast<size_t>(bi) *
                                                      geom.conv_history_elems_per_layer),
                                        d_unit_conv, geom.conv_history_bytes_per_layer,
                                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                        return WARP_ERR_CUDA;
                    }
                }
                if (const warp_status_t st = run_gdn_chunk_step(
                        w, lw, h + (static_cast<size_t>(batch_beg) * hidden), batch_toks, n_batch,
                        d_cu_local, d_unit_state, nullptr, d_init_idx, d_rep_conv, nullptr, nullptr,
                        true, scratch, stream);
                    st != WARP_OK) {
                    return st;
                }
            }
        }
        unit_beg += unit_len;
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t run_chunked_mlp_layer(const PplxDecider4bWeights& w,
                                                  const PplxLayerWeights& lw, __nv_bfloat16* h,
                                                  int total_tokens, ScratchArena& scratch,
                                                  cudaStream_t stream) noexcept {
    const int hidden = w.config().hidden_size;
    for (int32_t off = 0; off < total_tokens; off += kMlpChunkLarge) {
        const int64_t len = std::min<int64_t>(kMlpChunkLarge, total_tokens - off);
        const ScratchMarkGuard mg(scratch);
        __nv_bfloat16* d_out = nullptr;
        if (const warp_status_t st =
                alloc_scratch(scratch, static_cast<size_t>(len * hidden), d_out);
            st != WARP_OK) {
            return st;
        }
        __nv_bfloat16* h_slice = h + (static_cast<size_t>(off) * static_cast<size_t>(hidden));
        if (const warp_status_t st =
                exec_mlp_block(w, lw, h_slice, nullptr, d_out, len, scratch, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                kernels::residual_add_bf16(h_slice, d_out, len, hidden, stream);
            st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

struct ChunkedTileSlice {
    int32_t q_beg = 0;
    int32_t q_len = 0;
    int32_t tile_offset = 0;
    int32_t tile_count = 0;
};

[[nodiscard]] warp_status_t
run_chunked_kv_prep(const PplxDecider4bWeights& w, const PplxLayerWeights& lw,
                    const __nv_bfloat16* h, int total_tokens, const int32_t* d_positions,
                    const kernels::RopeTab& rope_tab, __nv_bfloat16* d_k, __nv_bfloat16* d_v,
                    ScratchArena& scratch, cudaStream_t stream) noexcept {
    const PplxDecider4bConfig& cfg = w.config();
    const int64_t kv_cols =
        static_cast<int64_t>(cfg.num_key_value_heads) * static_cast<int64_t>(cfg.head_dim);
    const size_t hidden = static_cast<size_t>(cfg.hidden_size);

    for (int32_t c0 = 0; c0 < total_tokens; c0 += kAttnQChunkLarge) {
        const int32_t len = std::min<int32_t>(kAttnQChunkLarge, total_tokens - c0);
        const int64_t len64 = static_cast<int64_t>(len);
        const ScratchMarkGuard cmg(scratch);

        const __nv_bfloat16* h_src = h + (static_cast<size_t>(c0) * hidden);
        __nv_bfloat16* k_dst = d_k + (static_cast<size_t>(c0) * static_cast<size_t>(kv_cols));
        __nv_bfloat16* v_dst = d_v + (static_cast<size_t>(c0) * static_cast<size_t>(kv_cols));

        if (w.is_quantized() && len64 > kWindowGemmMaxRows) {
            uint8_t* d_fp8 = nullptr;
            float* d_sc = nullptr;
            std::byte* d_amax = nullptr;
            if (alloc_scratch(scratch, static_cast<size_t>(len64 * cfg.hidden_size), d_fp8) !=
                    WARP_OK ||
                alloc_scratch(scratch, 1U, d_sc) != WARP_OK ||
                alloc_scratch(scratch, kernels::kActAmaxScratchBytes, d_amax) != WARP_OK) {
                return WARP_ERR_OUT_OF_MEMORY;
            }
            if (const warp_status_t st = kernels::rmsnorm_act_fp8_bf16(
                    h_src, lw.input_layernorm_w, kernels::WarpElemDType::BF16, d_fp8, d_sc, len64,
                    cfg.hidden_size, cfg.rms_norm_eps, d_amax, kernels::kActAmaxScratchBytes,
                    stream, kQwenNormWeightOffset, 0.0F);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st =
                    exec_fp8_linear_prequant(w, lw.k_proj, d_fp8, d_sc, k_dst, len64, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st =
                    exec_fp8_linear_prequant(w, lw.v_proj, d_fp8, d_sc, v_dst, len64, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            __nv_bfloat16* d_norm = nullptr;
            if (const warp_status_t st =
                    alloc_scratch(scratch, static_cast<size_t>(len64 * cfg.hidden_size), d_norm);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
                    h_src, lw.input_layernorm_w, kernels::WarpElemDType::BF16, true, d_norm, len64,
                    cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st =
                    exec_main_linear_from_bf16(w, lw.k_proj, d_norm, k_dst, len64, scratch, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st =
                    exec_main_linear_from_bf16(w, lw.v_proj, d_norm, v_dst, len64, scratch, stream);
                st != WARP_OK) {
                return st;
            }
        }

        const attn::AttnNonPagedQkvPrepParams kprep{
            .k_in = k_dst,
            .k_out = k_dst,
            .k_norm_w = lw.k_norm_w,
            .d_k_positions = d_positions + c0,
            .k_rows = len,
            .n_head = cfg.num_attention_heads,
            .n_kv = cfg.num_key_value_heads,
            .head_dim = cfg.head_dim,
            .eps = cfg.rms_norm_eps,
            .weight_offset = kQwenNormWeightOffset,
            .rope_tab = rope_tab,
        };
        if (const warp_status_t st = attn::attn_qkv_prep_gated_bf16(kprep, stream); st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t run_chunked_full_attn_layer(
    const PplxDecider4bWeights& w, const PplxLayerWeights& lw, __nv_bfloat16* h, int total_tokens,
    const int32_t* d_positions, const kernels::RopeTab& rope_tab,
    const attn::AttnNonPagedQTileDesc* d_chunk_tiles, std::span<const ChunkedTileSlice> q_chunks,
    const attn::AttnNonPagedConfig& attn_cfg, ScratchArena& scratch, cudaStream_t stream) noexcept {
    const PplxDecider4bConfig& cfg = w.config();
    const int64_t q_proj_cols =
        static_cast<int64_t>(cfg.num_attention_heads) * static_cast<int64_t>(cfg.head_dim) * 2LL;
    const int64_t q_cols =
        static_cast<int64_t>(cfg.num_attention_heads) * static_cast<int64_t>(cfg.head_dim);
    const int64_t kv_cols =
        static_cast<int64_t>(cfg.num_key_value_heads) * static_cast<int64_t>(cfg.head_dim);
    const size_t hidden = static_cast<size_t>(cfg.hidden_size);

    const ScratchMarkGuard lmg(scratch);
    __nv_bfloat16* d_k = nullptr;
    __nv_bfloat16* d_v = nullptr;
    if (alloc_scratch(scratch, static_cast<size_t>(total_tokens) * kv_cols, d_k) != WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(total_tokens) * kv_cols, d_v) != WARP_OK) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    if (const warp_status_t st = run_chunked_kv_prep(w, lw, h, total_tokens, d_positions, rope_tab,
                                                     d_k, d_v, scratch, stream);
        st != WARP_OK) {
        return st;
    }

    for (const ChunkedTileSlice& qc : q_chunks) {
        const int64_t q_len64 = static_cast<int64_t>(qc.q_len);
        const ScratchMarkGuard qmg(scratch);
        __nv_bfloat16* h_dst = h + (static_cast<size_t>(qc.q_beg) * hidden);

        __nv_bfloat16* d_q_proj = nullptr;
        __nv_bfloat16* d_q_rot = nullptr;
        __nv_bfloat16* d_attn_out = nullptr;
        if (alloc_scratch(scratch, static_cast<size_t>(q_len64 * q_proj_cols), d_q_proj) !=
                WARP_OK ||
            alloc_scratch(scratch, static_cast<size_t>(q_len64 * q_cols), d_q_rot) != WARP_OK ||
            alloc_scratch(scratch, static_cast<size_t>(q_len64 * q_cols), d_attn_out) != WARP_OK) {
            return WARP_ERR_OUT_OF_MEMORY;
        }

        {
            const ScratchMarkGuard nmg(scratch);
            if (w.is_quantized() && q_len64 > kWindowGemmMaxRows) {
                uint8_t* d_fp8 = nullptr;
                float* d_sc = nullptr;
                std::byte* d_amax = nullptr;
                if (alloc_scratch(scratch, static_cast<size_t>(q_len64 * cfg.hidden_size), d_fp8) !=
                        WARP_OK ||
                    alloc_scratch(scratch, 1U, d_sc) != WARP_OK ||
                    alloc_scratch(scratch, kernels::kActAmaxScratchBytes, d_amax) != WARP_OK) {
                    return WARP_ERR_OUT_OF_MEMORY;
                }
                if (const warp_status_t st = kernels::rmsnorm_act_fp8_bf16(
                        h_dst, lw.input_layernorm_w, kernels::WarpElemDType::BF16, d_fp8, d_sc,
                        q_len64, cfg.hidden_size, cfg.rms_norm_eps, d_amax,
                        kernels::kActAmaxScratchBytes, stream, kQwenNormWeightOffset, 0.0F);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = exec_fp8_linear_prequant(w, lw.q_proj, d_fp8, d_sc,
                                                                      d_q_proj, q_len64, stream);
                    st != WARP_OK) {
                    return st;
                }
            } else {
                __nv_bfloat16* d_norm = nullptr;
                if (const warp_status_t st = alloc_scratch(
                        scratch, static_cast<size_t>(q_len64 * cfg.hidden_size), d_norm);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
                        h_dst, lw.input_layernorm_w, kernels::WarpElemDType::BF16, true, d_norm,
                        q_len64, cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
                    st != WARP_OK) {
                    return st;
                }
                if (const warp_status_t st = exec_main_linear_from_bf16(
                        w, lw.q_proj, d_norm, d_q_proj, q_len64, scratch, stream);
                    st != WARP_OK) {
                    return st;
                }
            }
        }

        const attn::AttnNonPagedQkvPrepParams qprep{
            .q_proj = d_q_proj,
            .q_out = d_q_rot,
            .q_norm_w = lw.q_norm_w,
            .d_q_positions = d_positions + qc.q_beg,
            .q_rows = qc.q_len,
            .q_in_head_stride = 2 * cfg.head_dim,
            .n_head = cfg.num_attention_heads,
            .n_kv = cfg.num_key_value_heads,
            .head_dim = cfg.head_dim,
            .eps = cfg.rms_norm_eps,
            .weight_offset = kQwenNormWeightOffset,
            .rope_tab = rope_tab,
        };
        if (const warp_status_t st = attn::attn_qkv_prep_gated_bf16(qprep, stream); st != WARP_OK) {
            return st;
        }

        const attn::AttnNonPagedParams ap{
            .q = d_q_rot,
            .k = d_k,
            .v = d_v,
            .out = d_attn_out,
            .gate = d_q_proj + cfg.head_dim,
            .gate_head_stride = 2 * cfg.head_dim,
            .total_q = qc.q_len,
            .total_k = total_tokens,
            .d_tiles = d_chunk_tiles + qc.tile_offset,
            .num_q_tiles = qc.tile_count,
            .cfg = attn_cfg,
        };
        if (const warp_status_t st = attn::attn_nonpaged_bf16(ap, stream); st != WARP_OK) {
            return st;
        }

        if (const warp_status_t st = exec_main_linear_from_bf16(w, lw.o_proj, d_attn_out, d_q_proj,
                                                                q_len64, scratch, stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st =
                kernels::residual_add_bf16(h_dst, d_q_proj, q_len64, cfg.hidden_size, stream);
            st != WARP_OK) {
            return st;
        }
    }
    return WARP_OK;
}

[[nodiscard]] warp_status_t run_chunked_layer31_prune_last(
    const PplxDecider4bWeights& w, const __nv_bfloat16* h, int total_tokens, int num_q,
    const int32_t* d_positions, const kernels::RopeTab& rope_tab, const int32_t* d_markers,
    const int32_t* d_pos_sel, const attn::AttnNonPagedQTileDesc* d_prune_tiles, int num_prune_tiles,
    const attn::AttnNonPagedConfig& attn_cfg, float* d_logits_f32, const PplxTraceHooks* trace,
    ScratchArena& scratch, cudaStream_t stream) noexcept {
    const PplxDecider4bConfig& cfg = w.config();
    const PplxLayerWeights& lw = w.layers().back();
    const int64_t q_proj_cols =
        static_cast<int64_t>(cfg.num_attention_heads) * static_cast<int64_t>(cfg.head_dim) * 2LL;
    const int64_t q_cols =
        static_cast<int64_t>(cfg.num_attention_heads) * static_cast<int64_t>(cfg.head_dim);
    const int64_t kv_cols =
        static_cast<int64_t>(cfg.num_key_value_heads) * static_cast<int64_t>(cfg.head_dim);
    const int64_t num_q64 = static_cast<int64_t>(num_q);

    const ScratchMarkGuard lmg(scratch);
    __nv_bfloat16* d_k = nullptr;
    __nv_bfloat16* d_v = nullptr;
    if (alloc_scratch(scratch, static_cast<size_t>(total_tokens) * kv_cols, d_k) != WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(total_tokens) * kv_cols, d_v) != WARP_OK) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    if (const warp_status_t st = run_chunked_kv_prep(w, lw, h, total_tokens, d_positions, rope_tab,
                                                     d_k, d_v, scratch, stream);
        st != WARP_OK) {
        return st;
    }

    __nv_bfloat16* h_sel = nullptr;
    __nv_bfloat16* d_norm_sel = nullptr;
    __nv_bfloat16* d_q_proj_sel = nullptr;
    __nv_bfloat16* d_q_rot_sel = nullptr;
    __nv_bfloat16* d_attn_out_sel = nullptr;
    __nv_bfloat16* d_branch_sel = nullptr;
    if (alloc_scratch(scratch, static_cast<size_t>(num_q64 * cfg.hidden_size), h_sel) != WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(num_q64 * cfg.hidden_size), d_norm_sel) !=
            WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(num_q64 * q_proj_cols), d_q_proj_sel) !=
            WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(num_q64 * q_cols), d_q_rot_sel) != WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(num_q64 * q_cols), d_attn_out_sel) != WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(num_q64 * cfg.hidden_size), d_branch_sel) !=
            WARP_OK) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    if (const warp_status_t st = kernels::gather_rows_bf16(h, d_markers, h_sel, num_q64,
                                                           cfg.hidden_size, total_tokens, stream);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
            h_sel, lw.input_layernorm_w, kernels::WarpElemDType::BF16, true, d_norm_sel, num_q64,
            cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = exec_main_linear_from_bf16(w, lw.q_proj, d_norm_sel, d_q_proj_sel,
                                                            num_q64, scratch, stream);
        st != WARP_OK) {
        return st;
    }
    const attn::AttnNonPagedQkvPrepParams qprep{
        .q_proj = d_q_proj_sel,
        .q_out = d_q_rot_sel,
        .q_norm_w = lw.q_norm_w,
        .d_q_positions = d_pos_sel,
        .q_rows = num_q,
        .q_in_head_stride = 2 * cfg.head_dim,
        .n_head = cfg.num_attention_heads,
        .n_kv = cfg.num_key_value_heads,
        .head_dim = cfg.head_dim,
        .eps = cfg.rms_norm_eps,
        .weight_offset = kQwenNormWeightOffset,
        .rope_tab = rope_tab,
    };
    if (const warp_status_t st = attn::attn_qkv_prep_gated_bf16(qprep, stream); st != WARP_OK) {
        return st;
    }
    const attn::AttnNonPagedParams ap{
        .q = d_q_rot_sel,
        .k = d_k,
        .v = d_v,
        .out = d_attn_out_sel,
        .gate = d_q_proj_sel + cfg.head_dim,
        .gate_head_stride = 2 * cfg.head_dim,
        .total_q = num_q,
        .total_k = total_tokens,
        .d_tiles = d_prune_tiles,
        .num_q_tiles = num_prune_tiles,
        .cfg = attn_cfg,
    };
    if (const warp_status_t st = attn::attn_nonpaged_bf16(ap, stream); st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = exec_main_linear_from_bf16(w, lw.o_proj, d_attn_out_sel,
                                                            d_branch_sel, num_q64, scratch, stream);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st =
            exec_mlp_block(w, lw, h_sel, d_branch_sel, d_branch_sel, num_q64, scratch, stream);
        st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = kernels::residual_add_prenorm_bf16(
            h_sel, d_branch_sel, w.final_norm_w(), kernels::WarpElemDType::BF16, d_norm_sel,
            num_q64, cfg.hidden_size, cfg.rms_norm_eps, stream, kQwenNormWeightOffset);
        st != WARP_OK) {
        return st;
    }
    if (trace != nullptr && trace->on_final_norm) {
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        trace->on_final_norm(d_norm_sel, num_q64);
    }
    return exec_readout_f32(w, d_norm_sel, d_logits_f32, num_q64, stream);
}

} // namespace

PplxDecider4bRunner::PplxDecider4bRunner(PrivateTag, std::unique_ptr<PplxDecider4bWeights> weights,
                                         bool disable_cuda_graphs) noexcept
    : weights_(std::move(weights)), enable_cuda_graphs_(!disable_cuda_graphs) {}

PplxDecider4bRunner::~PplxDecider4bRunner() noexcept {
    if (weights_) {
        if (const cudaStream_t compute = weights_->runtime().compute_stream(); compute != nullptr) {
            (void)cudaStreamSynchronize(compute);
        }
    }
    if (aux_stream_ != nullptr) {
        (void)cudaStreamSynchronize(aux_stream_);
    }
    clear_graph_cache();
    if (aux_stream_registered_ && weights_ && aux_stream_ != nullptr) {
        (void)weights_->runtime().quiescer().unregister_stream(
            reinterpret_cast<VmmStreamHandle>(aux_stream_));
        aux_stream_registered_ = false;
    }
    if (ev_join_ != nullptr) {
        (void)cudaEventDestroy(ev_join_);
        ev_join_ = nullptr;
    }
    if (ev_fork_ != nullptr) {
        (void)cudaEventDestroy(ev_fork_);
        ev_fork_ = nullptr;
    }
    if (aux_stream_ != nullptr) {
        if (weights_) {
            weights_->runtime().destroy_aux_stream(aux_stream_);
        } else {
            (void)cudaStreamDestroy(aux_stream_);
        }
        aux_stream_ = nullptr;
    }
}

void PplxDecider4bRunner::clear_graph_cache() noexcept {
    if (!weights_) {
        graph_cache_.clear();
        return;
    }
    core::PipelineARuntime& rt = weights_->runtime();
    if (rt.compute_stream() != nullptr) {
        (void)cudaStreamSynchronize(rt.compute_stream());
    }
    if (aux_stream_ != nullptr) {
        (void)cudaStreamSynchronize(aux_stream_);
    }
    for (auto& [bucket, entry] : graph_cache_) {
        (void)bucket;
        if (entry.exec != nullptr) {
            (void)cudaGraphExecDestroy(entry.exec);
            entry.exec = nullptr;
        }
        if (entry.graph != nullptr) {
            (void)cudaGraphDestroy(entry.graph);
            entry.graph = nullptr;
        }
        if (entry.budget_reserved) {
            (void)rt.graphs_budget().release(kEstimatedBytesPerGraph);
            entry.budget_reserved = false;
        }
    }
    graph_cache_.clear();
}

Result<std::unique_ptr<PplxDecider4bRunner>>
PplxDecider4bRunner::create(const PplxDecider4bOptions& options) {
    auto weights_res = PplxDecider4bWeights::load(options);
    if (!weights_res.ok()) {
        return Result<std::unique_ptr<PplxDecider4bRunner>>::failure(std::move(weights_res.error));
    }
    auto runner = std::make_unique<PplxDecider4bRunner>(PrivateTag{}, std::move(*weights_res.value),
                                                        options.disable_cuda_graphs);
    core::PipelineARuntime& rt = runner->weights_->runtime();

    if (const cudaError_t err = cudaSetDevice(rt.device_index()); err != cudaSuccess) {
        return Result<std::unique_ptr<PplxDecider4bRunner>>::failure(
            std::format("cudaSetDevice({}) failed in PplxDecider4bRunner::create: {}",
                        rt.device_index(), cudaGetErrorString(err)));
    }
    if (auto aux_res = rt.create_aux_stream(); !aux_res.ok()) {
        return Result<std::unique_ptr<PplxDecider4bRunner>>::failure(
            std::format("failed to create pplx aux stream: {}", aux_res.error));
    } else {
        runner->aux_stream_ = *aux_res.value;
    }
    if (const warp_status_t reg_st =
            rt.quiescer().register_stream(reinterpret_cast<VmmStreamHandle>(runner->aux_stream_));
        reg_st != WARP_OK) {
        return Result<std::unique_ptr<PplxDecider4bRunner>>::failure(
            std::format("StreamQuiescer::register_stream failed for pplx aux stream (status={})",
                        static_cast<int>(reg_st)));
    }
    runner->aux_stream_registered_ = true;

    if (const cudaError_t err = cudaEventCreateWithFlags(&runner->ev_fork_, cudaEventDisableTiming);
        err != cudaSuccess) {
        return Result<std::unique_ptr<PplxDecider4bRunner>>::failure(
            std::format("failed to create pplx fork event: {}", cudaGetErrorString(err)));
    }
    if (const cudaError_t err = cudaEventCreateWithFlags(&runner->ev_join_, cudaEventDisableTiming);
        err != cudaSuccess) {
        return Result<std::unique_ptr<PplxDecider4bRunner>>::failure(
            std::format("failed to create pplx join event: {}", cudaGetErrorString(err)));
    }

    const size_t required_bytes =
        required_graph_io_bytes(runner->weights_->config().num_readout_classes);
    auto pin_res = PinnedWarpArena::allocate_unregistered(required_bytes);
    if (!pin_res.ok()) {
        return Result<std::unique_ptr<PplxDecider4bRunner>>::failure(
            std::format("failed to allocate pinned graph I/O buffer ({} B): {}", required_bytes,
                        pin_res.error));
    }
    if (auto reg_res = pin_res.value->register_with_cuda(HostRegisterMode::Portable);
        !reg_res.ok()) {
        return Result<std::unique_ptr<PplxDecider4bRunner>>::failure(
            std::format("failed to register pinned graph I/O buffer with CUDA: {}", reg_res.error));
    }
    runner->graph_io_pinned_ = std::move(*pin_res.value);
    assert(runner->graph_io_pinned_.size() >= required_bytes);

    return Result<std::unique_ptr<PplxDecider4bRunner>>::success(std::move(runner));
}

core::ClassifyModelSpec PplxDecider4bRunner::spec() const noexcept {
    core::ClassifyModelSpec s = weights_->spec();
    s.pinned_ram_bytes += static_cast<uint64_t>(graph_io_pinned_.mapped_size());
    return s;
}

VirtualArena* PplxDecider4bRunner::weight_arena() noexcept {
    return &weights_->weight_arena();
}

std::vector<VirtualArena*> PplxDecider4bRunner::weight_arenas() {
    if (VirtualArena* arena = weight_arena(); arena != nullptr && arena->valid()) {
        return {arena};
    }
    return {};
}

warp_status_t PplxDecider4bRunner::on_before_park() {
    clear_graph_cache();
    return WARP_OK;
}

void PplxDecider4bRunner::on_weights_parked() noexcept {
    weights_parked_ = true;
}

warp_status_t PplxDecider4bRunner::on_weights_reactivated() noexcept {
    weights_parked_ = false;
    return WARP_OK;
}

uint64_t PplxDecider4bRunner::graphs_reserved_bytes() const noexcept {
    uint64_t total = 0ULL;
    for (const auto& [bucket, entry] : graph_cache_) {
        (void)bucket;
        if (entry.budget_reserved) {
            total += kEstimatedBytesPerGraph;
        }
    }
    return total;
}

uint64_t PplxDecider4bRunner::persistent_scratch_bytes() const noexcept {
    return weights_ ? weights_->persistent_scratch_bytes() : 0ULL;
}

warp_status_t PplxDecider4bRunner::reconfigure(uint32_t max_context_tokens,
                                               bool enable_cuda_graphs) {
    if (!weights_) {
        return WARP_ERR_INTERNAL;
    }
    const PplxDecider4bConfig& cfg = weights_->config();
    if (max_context_tokens == 0U ||
        max_context_tokens > static_cast<uint32_t>(cfg.max_position_embeddings)) {
        return WARP_ERR_INVALID_ARG;
    }

    core::PipelineARuntime& rt = weights_->runtime();
    if (const cudaError_t err = cudaSetDevice(rt.device_index()); err != cudaSuccess) {
        return cuda_to_warp(err);
    }

    if (max_context_tokens != weights_->spec().max_context_tokens ||
        weights_->rope_tab().hi == nullptr) {
        clear_graph_cache();
        if (const warp_status_t st = weights_->reconfigure_rope(
                static_cast<int>(max_context_tokens), rt.compute_stream());
            st != WARP_OK) {
            return st;
        }
    }

    if (!enable_cuda_graphs) {
        clear_graph_cache();
    }
    enable_cuda_graphs_ = enable_cuda_graphs;
    return WARP_OK;
}

warp_status_t PplxDecider4bRunner::run_classify(const core::ClassifyRunInput& input,
                                                std::vector<float>& out_logits) noexcept {
    return run_classify_ext(input, out_logits, nullptr, true);
}

warp_status_t PplxDecider4bRunner::run_classify_ext(const core::ClassifyRunInput& input,
                                                    std::vector<float>& out_logits,
                                                    const PplxTraceHooks* trace,
                                                    bool prune_last_layer) noexcept {
    if (!weights_) {
        return WARP_ERR_INTERNAL;
    }
    if (weights_parked_) {
        return WARP_ERR_BUSY;
    }
    if (weights_->rope_tab().hi == nullptr) {
        return WARP_ERR_CUDA;
    }
    if (const warp_status_t val_st =
            validate_classify_input(input, weights_->config(), weights_->spec().max_context_tokens);
        val_st != WARP_OK) {
        return val_st;
    }

    try {
        const auto total_t = static_cast<int>(input.tokens.size());
        const bool can_graph = enable_cuda_graphs_ && trace == nullptr && prune_last_layer &&
                               input.mode == WARP_CLASSIFY_MODE_SEPARATE &&
                               input.seq_offsets.size() == 2U && input.markers.size() == 1U &&
                               total_t <= kMaxGraphBucketM;
        if (can_graph) {
            const int bucket_m = select_short_bucket(total_t);
            if (bucket_m > 0) {
                const warp_status_t st = run_short_bucket_graph(input, bucket_m, out_logits);
                if (st == WARP_OK) {
                    return WARP_OK;
                }
                if (st != WARP_REFUSED_CAPACITY) {
                    return st;
                }
            }
        }
        return run_eager(input, out_logits, trace, prune_last_layer);
    } catch (const std::bad_alloc&) {
        weights_->runtime().scratch_arena().reset_all();
        return WARP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        weights_->runtime().scratch_arena().reset_all();
        return WARP_ERR_INTERNAL;
    }
}

warp_status_t
PplxDecider4bRunner::capture_short_bucket_graph(int bucket_m,
                                                CapturedBucketGraph& out_graph) noexcept {
    core::PipelineARuntime& rt = weights_->runtime();
    ScratchArena& scratch = rt.scratch_arena();
    const cudaStream_t stream = rt.compute_stream();
    const PplxDecider4bConfig& cfg = weights_->config();

    if (const warp_status_t res_st = rt.graphs_budget().try_reserve(kEstimatedBytesPerGraph);
        res_st != WARP_OK) {
        return WARP_REFUSED_CAPACITY;
    }
    out_graph.budget_reserved = true;
    out_graph.bucket_m = bucket_m;
    out_graph.num_full_tiles =
        (bucket_m + attn::kAttnNonPagedHd256Br - 1) / attn::kAttnNonPagedHd256Br;

    const ScratchResetGuard rg{&scratch};
    StreamSyncGuard sync_guard(stream, aux_stream_);
    scratch.reset_all();

    if (alloc_scratch(scratch, sizeof(ShortGraphMetaPacket), out_graph.d_meta_block) != WARP_OK ||
        alloc_scratch(scratch, static_cast<size_t>(cfg.num_readout_classes), out_graph.d_logits) !=
            WARP_OK) {
        (void)rt.graphs_budget().release(kEstimatedBytesPerGraph);
        out_graph.budget_reserved = false;
        return WARP_ERR_OUT_OF_MEMORY;
    }

    auto* d_meta = reinterpret_cast<ShortGraphMetaPacket*>(out_graph.d_meta_block);
    ShortGraphMetaPacket init_meta{};
    for (int i = 0; i < bucket_m; ++i) {
        init_meta.tokens[i] = 0;
        init_meta.positions[i] = i;
    }
    init_meta.cu_seqlens[0] = 0;
    init_meta.cu_seqlens[1] = bucket_m;
    init_meta.cu_seqlens[2] = bucket_m;
    init_meta.marker = bucket_m - 1;
    init_meta.pos_sel = bucket_m - 1;
    int ti = 0;
    for (int q = 0; q < bucket_m; q += attn::kAttnNonPagedHd256Br) {
        init_meta.full_tiles[ti++] = attn::AttnNonPagedQTileDesc{
            .q_row_start = q,
            .q_row_count = std::min(attn::kAttnNonPagedHd256Br, bucket_m - q),
            .span0_k_beg = 0,
            .span0_k_end = bucket_m,
        };
    }
    init_meta.prune_tile = attn::AttnNonPagedQTileDesc{
        .q_row_start = 0,
        .q_row_count = 1,
        .span0_k_beg = 0,
        .span0_k_end = bucket_m,
    };

    if (cudaMemcpyAsync(d_meta, &init_meta, sizeof(ShortGraphMetaPacket), cudaMemcpyHostToDevice,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        (void)rt.graphs_budget().release(kEstimatedBytesPerGraph);
        out_graph.budget_reserved = false;
        return WARP_ERR_CUDA;
    }

    const FastSingleShotState ss{
        .w = *weights_,
        .rope_tab = weights_->rope_tab(),
        .scratch = scratch,
        .stream = stream,
        .aux_stream = aux_stream_,
        .ev_fork = ev_fork_,
        .ev_join = ev_join_,
        .total_tokens = bucket_m,
        .num_q = 1,
        .is_isolated = false,
        .padded_tail_zeroed = true,
        .prune_last_layer = true,
        .d_tokens = d_meta->tokens,
        .d_positions = d_meta->positions,
        .d_cu_seqlens = d_meta->cu_seqlens,
        .gdn_num_seqs = 1,
        .d_markers = &d_meta->marker,
        .d_pos_sel = &d_meta->pos_sel,
        .d_full_tiles = d_meta->full_tiles,
        .num_full_tiles = out_graph.num_full_tiles,
        .d_prune_tiles = &d_meta->prune_tile,
        .num_prune_tiles = 1,
        .d_logits_f32 = out_graph.d_logits,
        .trace = nullptr,
    };

    if (const cudaError_t beg_err =
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        beg_err != cudaSuccess) {
        (void)rt.graphs_budget().release(kEstimatedBytesPerGraph);
        out_graph.budget_reserved = false;
        return cuda_to_warp(beg_err);
    }

    warp_status_t cap_body_st = WARP_OK;
    {
        const PdlScope pdl;
        cap_body_st = run_single_shot_body(ss);
    }
    const cudaError_t end_err = cudaStreamEndCapture(stream, &out_graph.graph);
    if (cap_body_st != WARP_OK || end_err != cudaSuccess || out_graph.graph == nullptr) {
        if (out_graph.graph != nullptr) {
            (void)cudaGraphDestroy(out_graph.graph);
            out_graph.graph = nullptr;
        }
        (void)rt.graphs_budget().release(kEstimatedBytesPerGraph);
        out_graph.budget_reserved = false;
        return (cap_body_st != WARP_OK) ? cap_body_st : cuda_to_warp(end_err);
    }

    if (const cudaError_t inst_err = cudaGraphInstantiate(&out_graph.exec, out_graph.graph, 0ULL);
        inst_err != cudaSuccess) {
        (void)cudaGraphDestroy(out_graph.graph);
        out_graph.graph = nullptr;
        (void)rt.graphs_budget().release(kEstimatedBytesPerGraph);
        out_graph.budget_reserved = false;
        return cuda_to_warp(inst_err);
    }
    return WARP_OK;
}

warp_status_t PplxDecider4bRunner::run_short_bucket_graph(const core::ClassifyRunInput& input,
                                                          int bucket_m,
                                                          std::vector<float>& out_logits) noexcept {
    core::PipelineARuntime& rt = weights_->runtime();
    const auto exec_guard = rt.quiescer().acquire_execution_guard();

    auto it = graph_cache_.find(bucket_m);
    if (it == graph_cache_.end()) {
        CapturedBucketGraph fresh{};
        const warp_status_t st = capture_short_bucket_graph(bucket_m, fresh);
        if (st != WARP_OK) {
            return st;
        }
        it = graph_cache_.emplace(bucket_m, fresh).first;
    }
    const CapturedBucketGraph& cg = it->second;

    ScratchArena& scratch = rt.scratch_arena();
    const cudaStream_t stream = rt.compute_stream();
    const int total_t = static_cast<int>(input.tokens.size());
    const int32_t marker = input.markers[0];

    const size_t required_bytes = required_graph_io_bytes(weights_->config().num_readout_classes);
    assert(graph_io_pinned_.data() != nullptr && graph_io_pinned_.size() >= required_bytes);

    auto* h_meta = reinterpret_cast<ShortGraphMetaPacket*>(graph_io_pinned_.data());
    for (int i = 0; i < total_t; ++i) {
        h_meta->tokens[i] = input.tokens[static_cast<size_t>(i)];
        h_meta->positions[i] = i;
    }
    for (int i = total_t; i < bucket_m; ++i) {
        h_meta->tokens[i] = -1;
        h_meta->positions[i] = 0;
    }
    h_meta->cu_seqlens[0] = 0;
    h_meta->cu_seqlens[1] = total_t;
    h_meta->cu_seqlens[2] = total_t;
    h_meta->marker = marker;
    h_meta->pos_sel = marker;

    int ti = 0;
    for (int q = 0; q < total_t; q += attn::kAttnNonPagedHd256Br) {
        h_meta->full_tiles[ti++] = attn::AttnNonPagedQTileDesc{
            .q_row_start = q,
            .q_row_count = std::min(attn::kAttnNonPagedHd256Br, total_t - q),
            .span0_k_beg = 0,
            .span0_k_end = total_t,
        };
    }
    while (ti < cg.num_full_tiles) {
        h_meta->full_tiles[ti++] = attn::AttnNonPagedQTileDesc{
            .q_row_start = -1,
            .q_row_count = 0,
            .span0_k_beg = 0,
            .span0_k_end = 0,
        };
    }
    h_meta->prune_tile = attn::AttnNonPagedQTileDesc{
        .q_row_start = 0,
        .q_row_count = 1,
        .span0_k_beg = 0,
        .span0_k_end = total_t,
    };

    const ScratchResetGuard rg{&scratch};
    StreamSyncGuard sync_guard(stream, aux_stream_);
    if (cudaMemcpyAsync(cg.d_meta_block, h_meta, sizeof(ShortGraphMetaPacket),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }
    if (const cudaError_t launch_err = cudaGraphLaunch(cg.exec, stream);
        launch_err != cudaSuccess) {
        return cuda_to_warp(launch_err);
    }

    const size_t n_logits = static_cast<size_t>(weights_->config().num_readout_classes);
    out_logits.resize(n_logits);
    auto* h_logits_pin = reinterpret_cast<float*>(
        graph_io_pinned_.data() + round_up_u64(sizeof(ShortGraphMetaPacket), kScratchAlign));
    if (const cudaError_t cp_err = cudaMemcpyAsync(
            h_logits_pin, cg.d_logits, n_logits * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cp_err != cudaSuccess) {
        return cuda_to_warp(cp_err);
    }
    if (const cudaError_t sync_err = cudaStreamSynchronize(stream); sync_err != cudaSuccess) {
        return cuda_to_warp(sync_err);
    }
    sync_guard.dismiss();
    std::memcpy(out_logits.data(), h_logits_pin, n_logits * sizeof(float));
    return WARP_OK;
}

warp_status_t PplxDecider4bRunner::run_eager(const core::ClassifyRunInput& input,
                                             std::vector<float>& out_logits,
                                             const PplxTraceHooks* trace,
                                             bool prune_last_layer) noexcept {
    core::PipelineARuntime& rt = weights_->runtime();
    ScratchArena& scratch = rt.scratch_arena();
    const cudaStream_t stream = rt.compute_stream();
    const PplxDecider4bConfig& cfg = weights_->config();

    const int total_t = static_cast<int>(input.tokens.size());
    const int num_q = static_cast<int>(input.markers.size());
    const bool is_isolated = (input.mode == WARP_CLASSIFY_MODE_ISOLATED);
    const attn::AttnNonPagedConfig& attn_cfg =
        is_isolated ? weights_->attn_cfg_isolated() : weights_->attn_cfg_varlen();

    const std::vector<int32_t> h_positions = build_positions_host(input);
    std::vector<int32_t> h_pos_sel(static_cast<size_t>(num_q));
    for (int i = 0; i < num_q; ++i) {
        h_pos_sel[static_cast<size_t>(i)] =
            h_positions[static_cast<size_t>(input.markers[static_cast<size_t>(i)])];
    }

    std::vector<attn::AttnNonPagedQTileDesc> h_full_tiles;
    if (!is_isolated) {
        if (const warp_status_t st = attn::build_nonpaged_varlen_q_tiles(
                input.seq_offsets, input.seq_offsets, total_t, total_t, h_full_tiles);
            st != WARP_OK) {
            return st;
        }
    } else {
        if (const warp_status_t st = attn::build_isolated_questions_q_tiles(
                input.seq_offsets, input.seg_lengths, total_t, {}, h_full_tiles);
            st != WARP_OK) {
            return st;
        }
    }

    std::vector<attn::AttnNonPagedQTileDesc> h_prune_tiles;
    if (!is_isolated) {
        h_prune_tiles = build_separate_prune_tiles(input.seq_offsets, input.markers);
    } else {
        if (const warp_status_t st = attn::build_isolated_questions_q_tiles(
                input.seq_offsets, input.seg_lengths, total_t, input.markers, h_prune_tiles);
            st != WARP_OK) {
            return st;
        }
    }

    const ScratchResetGuard rg{&scratch};
    ScopedEncoderBorrow encoder_borrow;
    scratch.reset_all();

    int32_t* d_tokens = nullptr;
    int32_t* d_positions = nullptr;
    int32_t* d_markers = nullptr;
    int32_t* d_pos_sel = nullptr;
    attn::AttnNonPagedQTileDesc* d_prune_tiles = nullptr;
    float* d_logits = nullptr;
    if (alloc_scratch(scratch, input.tokens.size(), d_tokens) != WARP_OK ||
        alloc_scratch(scratch, h_positions.size(), d_positions) != WARP_OK ||
        alloc_scratch(scratch, input.markers.size(), d_markers) != WARP_OK ||
        alloc_scratch(scratch, h_pos_sel.size(), d_pos_sel) != WARP_OK ||
        alloc_scratch(scratch, h_prune_tiles.size(), d_prune_tiles) != WARP_OK ||
        alloc_scratch(scratch,
                      static_cast<size_t>(num_q) * static_cast<size_t>(cfg.num_readout_classes),
                      d_logits) != WARP_OK) {
        return WARP_ERR_OUT_OF_MEMORY;
    }

    const bool single_iso_unit = is_isolated && (input.seq_offsets.size() == 2U);
    const bool use_fast_single_shot =
        (total_t <= kFastSingleShotMaxTokens) && (!is_isolated || single_iso_unit);

    // Prepare chunked tile layout and optional EncoderRegion borrow BEFORE acquiring
    // ExecutionGuard so ScopedEncoderBorrow::acquire_auto / ~ScopedEncoderBorrow can take
    // StreamQuiescer's exclusive gate lock without self-deadlocking.
    std::vector<attn::AttnNonPagedQTileDesc> all_chunk_tiles;
    std::vector<ChunkedTileSlice> q_chunks;
    attn::AttnNonPagedQTileDesc* d_chunk_tiles = nullptr;
    __nv_bfloat16* h_chunked = nullptr;
    if (!use_fast_single_shot) {
        for (int32_t q0 = 0; q0 < total_t; q0 += kAttnQChunkLarge) {
            const int32_t q_len = std::min<int32_t>(kAttnQChunkLarge, total_t - q0);
            const auto sliced = slice_tiles_for_q_chunk(h_full_tiles, q0, q0 + q_len);
            q_chunks.push_back(ChunkedTileSlice{
                .q_beg = q0,
                .q_len = q_len,
                .tile_offset = static_cast<int32_t>(all_chunk_tiles.size()),
                .tile_count = static_cast<int32_t>(sliced.size()),
            });
            all_chunk_tiles.insert(all_chunk_tiles.end(), sliced.begin(), sliced.end());
        }
        if (const warp_status_t st = alloc_scratch(scratch, all_chunk_tiles.size(), d_chunk_tiles);
            st != WARP_OK) {
            return st;
        }

        const uint64_t h_bytes =
            static_cast<uint64_t>(total_t) * static_cast<uint64_t>(cfg.hidden_size) * 2ULL;
        const uint64_t kv_bytes = static_cast<uint64_t>(total_t) *
                                  static_cast<uint64_t>(cfg.num_key_value_heads) *
                                  static_cast<uint64_t>(cfg.head_dim) * 4ULL;
        const uint64_t working_margin = 36ULL * 1024ULL * 1024ULL;
        const bool needs_encoder_borrow =
            (h_bytes + kv_bytes + working_margin) > scratch.remaining_bytes();

        if (needs_encoder_borrow) {
            const size_t pages =
                static_cast<size_t>(round_up_u64(h_bytes, kVmmPageBytes) / kVmmPageBytes);
            auto borrow_res = ScopedEncoderBorrow::acquire_auto(scratch, pages);
            if (!borrow_res.ok()) {
                return (borrow_res.status == WARP_ERR_OUT_OF_MEMORY ||
                        borrow_res.status == WARP_REFUSED_CAPACITY)
                           ? WARP_ERR_OUT_OF_MEMORY
                           : borrow_res.status;
            }
            encoder_borrow = std::move(*borrow_res.value);
            h_chunked = reinterpret_cast<__nv_bfloat16*>(encoder_borrow.base_va());
        } else if (const warp_status_t st = alloc_scratch(
                       scratch, static_cast<size_t>(total_t) * static_cast<size_t>(cfg.hidden_size),
                       h_chunked);
                   st != WARP_OK) {
            return st;
        }
    }

    const auto exec_guard = rt.quiescer().acquire_execution_guard();
    StreamSyncGuard sync_guard(stream, aux_stream_);

    if (cudaMemcpyAsync(d_tokens, input.tokens.data(), input.tokens.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_positions, h_positions.data(), h_positions.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_markers, input.markers.data(), input.markers.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_pos_sel, h_pos_sel.data(), h_pos_sel.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_prune_tiles, h_prune_tiles.data(),
                        h_prune_tiles.size() * sizeof(attn::AttnNonPagedQTileDesc),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return WARP_ERR_CUDA;
    }

    if (use_fast_single_shot) {
        attn::AttnNonPagedQTileDesc* d_full_tiles = nullptr;
        if (const warp_status_t st = alloc_scratch(scratch, h_full_tiles.size(), d_full_tiles);
            st != WARP_OK) {
            return st;
        }
        if (cudaMemcpyAsync(d_full_tiles, h_full_tiles.data(),
                            h_full_tiles.size() * sizeof(attn::AttnNonPagedQTileDesc),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return WARP_ERR_CUDA;
        }

        int32_t* d_cu_seqlens = nullptr;
        int gdn_num_seqs = 1;
        int32_t iso_state_len = 0;
        int iso_num_q_segs = 0;
        int32_t* d_iso_cu_q = nullptr;
        int32_t* d_iso_init_idx = nullptr;
        int32_t* d_iso_prev_idx = nullptr;

        if (!is_isolated) {
            gdn_num_seqs = static_cast<int>(input.seq_offsets.size()) - 1;
            if (gdn_num_seqs > 1) {
                if (const warp_status_t st =
                        alloc_scratch(scratch, input.seq_offsets.size(), d_cu_seqlens);
                    st != WARP_OK) {
                    return st;
                }
                if (cudaMemcpyAsync(d_cu_seqlens, input.seq_offsets.data(),
                                    input.seq_offsets.size() * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    return WARP_ERR_CUDA;
                }
            }
        } else {
            iso_state_len = input.seg_lengths[0];
            iso_num_q_segs = static_cast<int>(input.seg_lengths.size()) - 1;
            if (iso_num_q_segs > 0) {
                std::vector<int32_t> cu_q(static_cast<size_t>(iso_num_q_segs) + 1U, iso_state_len);
                for (int i = 0; i < iso_num_q_segs; ++i) {
                    cu_q[static_cast<size_t>(i) + 1U] =
                        cu_q[static_cast<size_t>(i)] +
                        input.seg_lengths[static_cast<size_t>(i) + 1U];
                }
                const std::vector<int32_t> init_idx(static_cast<size_t>(iso_num_q_segs), 0);
                const std::vector<int32_t> prev_idx =
                    build_unit_isolated_prev_idx(input.seg_lengths, total_t);
                if (alloc_scratch(scratch, cu_q.size(), d_iso_cu_q) != WARP_OK ||
                    alloc_scratch(scratch, init_idx.size(), d_iso_init_idx) != WARP_OK ||
                    alloc_scratch(scratch, prev_idx.size(), d_iso_prev_idx) != WARP_OK) {
                    return WARP_ERR_OUT_OF_MEMORY;
                }
                if (cudaMemcpyAsync(d_iso_cu_q, cu_q.data(), cu_q.size() * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaMemcpyAsync(d_iso_init_idx, init_idx.data(),
                                    init_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                    stream) != cudaSuccess ||
                    cudaMemcpyAsync(d_iso_prev_idx, prev_idx.data(),
                                    prev_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                    stream) != cudaSuccess) {
                    return WARP_ERR_CUDA;
                }
            }
        }

        const FastSingleShotState ss{
            .w = *weights_,
            .rope_tab = weights_->rope_tab(),
            .scratch = scratch,
            .stream = stream,
            .aux_stream = aux_stream_,
            .ev_fork = ev_fork_,
            .ev_join = ev_join_,
            .total_tokens = total_t,
            .num_q = num_q,
            .is_isolated = is_isolated,
            .padded_tail_zeroed = false,
            .prune_last_layer = prune_last_layer,
            .d_tokens = d_tokens,
            .d_positions = d_positions,
            .d_cu_seqlens = d_cu_seqlens,
            .gdn_num_seqs = gdn_num_seqs,
            .iso_state_len = iso_state_len,
            .iso_num_q_segs = iso_num_q_segs,
            .d_iso_cu_q_global = d_iso_cu_q,
            .d_iso_init_idx = d_iso_init_idx,
            .d_iso_prev_idx = d_iso_prev_idx,
            .d_markers = d_markers,
            .d_pos_sel = d_pos_sel,
            .d_full_tiles = d_full_tiles,
            .num_full_tiles = static_cast<int>(h_full_tiles.size()),
            .d_prune_tiles = d_prune_tiles,
            .num_prune_tiles = static_cast<int>(h_prune_tiles.size()),
            .d_logits_f32 = d_logits,
            .trace = trace,
        };
        {
            const PdlScope pdl;
            if (const warp_status_t st = run_single_shot_body(ss); st != WARP_OK) {
                return st;
            }
        }
    } else {
        // Chunked path (multi-unit isolated or long context up to 32K, Gate B(b) winner:
        // ScopedEncoderBorrow when h + full KV + working set exceeds transient slab).
        if (cudaMemcpyAsync(d_chunk_tiles, all_chunk_tiles.data(),
                            all_chunk_tiles.size() * sizeof(attn::AttnNonPagedQTileDesc),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return WARP_ERR_CUDA;
        }
        __nv_bfloat16* const h = h_chunked;

        const PdlScope pdl;
        if (const warp_status_t st = kernels::gather_rows_bf16(
                weights_->embed_table(), d_tokens, h, static_cast<int64_t>(total_t),
                cfg.hidden_size, cfg.vocab_size, stream);
            st != WARP_OK) {
            return st;
        }
        if (trace != nullptr && trace->on_embed) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                return WARP_ERR_CUDA;
            }
            trace->on_embed(h, total_t);
        }

        const auto& layers = weights_->layers();
        const int last_layer = cfg.num_hidden_layers - 1;
        const int loop_end = prune_last_layer ? last_layer : cfg.num_hidden_layers;

        for (int l = 0; l < loop_end; ++l) {
            const PplxLayerWeights& lw = layers[static_cast<size_t>(l)];
            if (!lw.is_full_attention) {
                if (const warp_status_t st =
                        run_chunked_gdn_layer(*weights_, lw, h, input, scratch, stream);
                    st != WARP_OK) {
                    return st;
                }
            } else {
                if (const warp_status_t st = run_chunked_full_attn_layer(
                        *weights_, lw, h, total_t, d_positions, weights_->rope_tab(), d_chunk_tiles,
                        q_chunks, attn_cfg, scratch, stream);
                    st != WARP_OK) {
                    return st;
                }
            }
            if (const warp_status_t st =
                    run_chunked_mlp_layer(*weights_, lw, h, total_t, scratch, stream);
                st != WARP_OK) {
                return st;
            }
            if (trace != nullptr && trace->on_layer_out) {
                if (cudaStreamSynchronize(stream) != cudaSuccess) {
                    return WARP_ERR_CUDA;
                }
                trace->on_layer_out(l, h, total_t);
            }
        }

        if (prune_last_layer) {
            if (const warp_status_t st = run_chunked_layer31_prune_last(
                    *weights_, h, total_t, num_q, d_positions, weights_->rope_tab(), d_markers,
                    d_pos_sel, d_prune_tiles, static_cast<int>(h_prune_tiles.size()), attn_cfg,
                    d_logits, trace, scratch, stream);
                st != WARP_OK) {
                return st;
            }
        } else {
            __nv_bfloat16* h_sel = nullptr;
            __nv_bfloat16* d_norm_sel = nullptr;
            if (alloc_scratch(scratch, static_cast<size_t>(num_q) * cfg.hidden_size, h_sel) !=
                    WARP_OK ||
                alloc_scratch(scratch, static_cast<size_t>(num_q) * cfg.hidden_size, d_norm_sel) !=
                    WARP_OK) {
                return WARP_ERR_OUT_OF_MEMORY;
            }
            if (const warp_status_t st =
                    kernels::gather_rows_bf16(h, d_markers, h_sel, static_cast<int64_t>(num_q),
                                              cfg.hidden_size, total_t, stream);
                st != WARP_OK) {
                return st;
            }
            if (const warp_status_t st = kernels::rmsnorm_bf16_to_bf16(
                    h_sel, weights_->final_norm_w(), kernels::WarpElemDType::BF16, true, d_norm_sel,
                    static_cast<int64_t>(num_q), cfg.hidden_size, cfg.rms_norm_eps, stream,
                    kQwenNormWeightOffset);
                st != WARP_OK) {
                return st;
            }
            if (trace != nullptr && trace->on_final_norm) {
                if (cudaStreamSynchronize(stream) != cudaSuccess) {
                    return WARP_ERR_CUDA;
                }
                trace->on_final_norm(d_norm_sel, num_q);
            }
            if (const warp_status_t st = exec_readout_f32(*weights_, d_norm_sel, d_logits,
                                                          static_cast<int64_t>(num_q), stream);
                st != WARP_OK) {
                return st;
            }
        }
    }

    const size_t total_logits =
        static_cast<size_t>(num_q) * static_cast<size_t>(cfg.num_readout_classes);
    out_logits.resize(total_logits);
    if (const cudaError_t err =
            cudaMemcpyAsync(out_logits.data(), d_logits, total_logits * sizeof(float),
                            cudaMemcpyDeviceToHost, stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t sync_err = cudaStreamSynchronize(stream); sync_err != cudaSuccess) {
        return cuda_to_warp(sync_err);
    }
    sync_guard.dismiss();
    return WARP_OK;
}

Result<std::unique_ptr<core::ClassifyModelFacade>>
create_pplx_decider_4b_engine(const PplxDecider4bOptions& options) {
    auto runner_res = PplxDecider4bRunner::create(options);
    if (!runner_res.ok()) {
        return Result<std::unique_ptr<core::ClassifyModelFacade>>::failure(
            std::move(runner_res.error));
    }
    std::unique_ptr<core::ClassifyModelFacade> facade = std::move(*runner_res.value);
    return Result<std::unique_ptr<core::ClassifyModelFacade>>::success(std::move(facade));
}

} // namespace warp::models::pplx_decider
