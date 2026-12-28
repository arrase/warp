#include "warp/cublaslt_executor.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace warp {
namespace {

inline constexpr int kMaxHeuristicCandidates = 16;
inline constexpr uint64_t kDecodeInvarianceM = 8ULL;
inline constexpr uint64_t kPrefillChunkM = 256ULL;
inline constexpr uint64_t kPrefillFullM = 512ULL;
inline constexpr uint64_t kPrefillWarmupM = 64ULL;
inline constexpr size_t kMaxWeightPatternBytes = 4ULL * 1024ULL * 1024ULL;
inline constexpr int kBenchWarmupIters = 2;
inline constexpr int kBenchTimedIters = 5;
// For tiny-N Decode GEMMs (e.g. MoE routers, N <= 512) where splitK=1 launches only a few CTAs
// and starves Blackwell SMs, deterministically prefer the first valid COMPUTE_TYPE split-K entry.
inline constexpr uint64_t kDecodePreferSplitKMaxN = 512ULL;

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

struct DeviceBuffer {
    std::byte* ptr = nullptr;
    size_t bytes = 0U;

    ~DeviceBuffer() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }
    DeviceBuffer() noexcept = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    [[nodiscard]] warp_status_t allocate(size_t n_bytes) noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
            bytes = 0U;
        }
        if (n_bytes == 0U) {
            return WARP_OK;
        }
        void* raw = nullptr;
        if (const cudaError_t err = cudaMalloc(&raw, n_bytes); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        ptr = static_cast<std::byte*>(raw);
        bytes = n_bytes;
        return WARP_OK;
    }

    [[nodiscard]] warp_status_t alloc_copy(const void* src, size_t n_bytes,
                                           cudaStream_t stream) noexcept {
        const warp_status_t st = allocate(n_bytes);
        return (st != WARP_OK) ? st
                               : cuda_to_warp(cudaMemcpyAsync(ptr, src, n_bytes,
                                                              cudaMemcpyHostToDevice, stream));
    }

    [[nodiscard]] warp_status_t alloc_memset(int value, size_t n_bytes,
                                             cudaStream_t stream) noexcept {
        const warp_status_t st = allocate(n_bytes);
        return (st != WARP_OK) ? st : cuda_to_warp(cudaMemsetAsync(ptr, value, n_bytes, stream));
    }
};

struct ScopedPreference {
    const CublasLtSession* session = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    explicit ScopedPreference(const CublasLtSession& s) noexcept : session(&s) {}
    ~ScopedPreference() noexcept {
        if (pref != nullptr) {
            (void)session->matmul_preference_destroy(pref);
        }
    }
    ScopedPreference(const ScopedPreference&) = delete;
    ScopedPreference& operator=(const ScopedPreference&) = delete;

    [[nodiscard]] warp_status_t init(size_t max_ws) noexcept {
        cublasStatus_t st = session->matmul_preference_create(&pref);
        if (st == CUBLAS_STATUS_SUCCESS) {
            st = session->matmul_preference_set_attribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, static_cast<uint64_t>(max_ws));
        }
        constexpr std::array<cublasLtMatmulPreferenceAttributes_t, 4U> kAlignAttrs = {
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
        };
        const auto align = static_cast<uint32_t>(kCublasLtMinAlignmentBytes);
        for (const auto attr : kAlignAttrs) {
            if (st != CUBLAS_STATUS_SUCCESS) {
                break;
            }
            st = session->matmul_preference_set_attribute(pref, attr, align);
        }
        return cublas_status_to_warp_status(st);
    }
};

struct ScopedEventPair {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;

    ScopedEventPair() noexcept = default;
    ~ScopedEventPair() noexcept {
        if (stop != nullptr) {
            (void)cudaEventDestroy(stop);
        }
        if (start != nullptr) {
            (void)cudaEventDestroy(start);
        }
    }
    ScopedEventPair(const ScopedEventPair&) = delete;
    ScopedEventPair& operator=(const ScopedEventPair&) = delete;

    [[nodiscard]] warp_status_t init() noexcept {
        cudaError_t err = cudaEventCreate(&start);
        if (err == cudaSuccess) {
            err = cudaEventCreate(&stop);
        }
        return cuda_to_warp(err);
    }
};

struct DispatchCtx {
    const CublasLtSession* session = nullptr;
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    std::byte* workspace = nullptr;
    size_t workspace_bytes = 0U;
};

[[nodiscard]] constexpr size_t out_elem_bytes(CublasLtOutputDtype d) noexcept {
    return (d == CublasLtOutputDtype::BF16) ? 2U : 4U;
}

[[nodiscard]] constexpr bool is_block_scaled(CublasLtPrecision precision) noexcept {
    return precision == CublasLtPrecision::MXFP8 || precision == CublasLtPrecision::NVFP4;
}

[[nodiscard]] size_t block_scale_bytes(CublasLtPrecision precision, uint64_t rows,
                                       uint64_t k) noexcept {
    return (precision == CublasLtPrecision::NVFP4) ? cublaslt_nvfp4_scale_bytes(rows, k)
                                                   : cublaslt_mxfp8_scale_bytes(rows, k);
}

[[nodiscard]] size_t block_scale_index(CublasLtPrecision precision, uint64_t row, uint64_t k_group,
                                       uint64_t k) noexcept {
    return (precision == CublasLtPrecision::NVFP4) ? cublaslt_nvfp4_scale_index(row, k_group, k)
                                                   : cublaslt_mxfp8_scale_index(row, k_group, k);
}

[[nodiscard]] constexpr uint64_t block_scale_group_size(CublasLtPrecision precision) noexcept {
    return (precision == CublasLtPrecision::NVFP4) ? kCublasLtNvfp4GroupSize
                                                   : kCublasLtMxfp8GroupSize;
}

[[nodiscard]] constexpr std::byte block_scale_pad_byte(CublasLtPrecision precision) noexcept {
    return (precision == CublasLtPrecision::NVFP4) ? std::byte{0x00U} : std::byte{0x7FU};
}

[[nodiscard]] uint32_t next_xorshift32(uint32_t& state) noexcept {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

void fill_random_elements(CublasLtPrecision precision, std::vector<std::byte>& dst, uint32_t& rng) {
    if (precision == CublasLtPrecision::NVFP4) {
        for (std::byte& b : dst) {
            const uint32_t r = next_xorshift32(rng);
            const auto lo = static_cast<uint8_t>(r & 0x0FU);
            const auto hi = static_cast<uint8_t>((r >> 4U) & 0x0FU);
            b = static_cast<std::byte>(lo | static_cast<uint8_t>(hi << 4U));
        }
        return;
    }
    const auto unit = [&]() noexcept {
        return (static_cast<float>(next_xorshift32(rng) & 0xFFFFU) / 32768.0F) - 1.0F;
    };
    if (precision == CublasLtPrecision::BF16) {
        auto* out = reinterpret_cast<__nv_bfloat16*>(dst.data());
        for (size_t i = 0U; i < dst.size() / sizeof(__nv_bfloat16); ++i) {
            out[i] = __float2bfloat16(unit() * 0.25F);
        }
        return;
    }
    for (std::byte& b : dst) {
        b = static_cast<std::byte>(__nv_fp8_e4m3(unit() * 1.25F).__x);
    }
}

void fill_block_scales(CublasLtPrecision precision, uint64_t rows, uint64_t k,
                       std::vector<uint8_t>& raw_scales, std::vector<std::byte>& swizzled,
                       uint32_t& rng) {
    const uint64_t group_size = block_scale_group_size(precision);
    const uint64_t k_groups = k / group_size;
    raw_scales.resize(static_cast<size_t>(rows * k_groups));
    swizzled.assign(block_scale_bytes(precision, rows, k), block_scale_pad_byte(precision));
    for (uint64_t r = 0ULL; r < rows; ++r) {
        for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
            const uint8_t code = (precision == CublasLtPrecision::NVFP4)
                                     ? static_cast<uint8_t>(0x30U + (next_xorshift32(rng) % 15U))
                                     : static_cast<uint8_t>(0x7DU + (next_xorshift32(rng) % 5U));
            raw_scales[static_cast<size_t>(r * k_groups + kg)] = code;
            swizzled[block_scale_index(precision, r, kg, k)] = static_cast<std::byte>(code);
        }
    }
}

[[nodiscard]] warp_status_t upload_tiled_weight(DeviceBuffer& d_weight, CublasLtPrecision precision,
                                                size_t total_bytes, uint32_t& rng,
                                                cudaStream_t stream) {
    if (const warp_status_t st = d_weight.allocate(total_bytes); st != WARP_OK) {
        return st;
    }
    const size_t pat_bytes = std::min(total_bytes, kMaxWeightPatternBytes);
    std::vector<std::byte> host_pat(pat_bytes);
    fill_random_elements(precision, host_pat, rng);

    for (size_t written = 0U, slice = 0U; written < total_bytes; ++slice) {
        const size_t chunk = std::min(pat_bytes, total_bytes - written);
        const size_t shift =
            (pat_bytes > kCublasLtMinAlignmentBytes)
                ? ((slice * kCublasLtMinAlignmentBytes) % (pat_bytes - kCublasLtMinAlignmentBytes))
                : 0U;
        const size_t first = std::min(chunk, pat_bytes - shift);
        cudaError_t err = cudaMemcpyAsync(d_weight.ptr + written, host_pat.data() + shift, first,
                                          cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess && first < chunk) {
            err = cudaMemcpyAsync(d_weight.ptr + written + first, host_pat.data(), chunk - first,
                                  cudaMemcpyHostToDevice, stream);
        }
        if (err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        written += chunk;
    }
    return cuda_to_warp(cudaStreamSynchronize(stream));
}

struct PrepareScratch {
    DeviceBuffer owned_weight;
    DeviceBuffer owned_weight_scales;
    DeviceBuffer activation;
    DeviceBuffer activation_single;
    DeviceBuffer activation_half;
    DeviceBuffer activation_scales;
    DeviceBuffer activation_scales_single;
    DeviceBuffer output;
    DeviceBuffer alpha_dev;
    DeviceBuffer beta_dev;
    const std::byte* weight_ptr = nullptr;
    const std::byte* weight_scales_ptr = nullptr;
    CublasLtPointerMode pointer_mode = CublasLtPointerMode::Host;
    std::vector<uint8_t> raw_act_scales;

    [[nodiscard]] CublasLtOperands make_ops(uint64_t m, const std::byte* act = nullptr,
                                            std::byte* out = nullptr,
                                            const std::byte* act_scales = nullptr) const noexcept {
        const bool dev_mode = (pointer_mode == CublasLtPointerMode::Device);
        return {
            .m = m,
            .weight = weight_ptr,
            .activation = (act != nullptr) ? act : activation.ptr,
            .output = (out != nullptr) ? out : output.ptr,
            .residual = nullptr,
            .weight_scales = weight_scales_ptr,
            .activation_scales = (act_scales != nullptr) ? act_scales : activation_scales.ptr,
            .alpha = 1.0F,
            .beta = 0.0F,
            .alpha_dev = dev_mode ? reinterpret_cast<const float*>(alpha_dev.ptr) : nullptr,
            .beta_dev = dev_mode ? reinterpret_cast<const float*>(beta_dev.ptr) : nullptr,
        };
    }

    [[nodiscard]] warp_status_t init(const CublasLtPrepareSpec& spec, cudaStream_t stream) {
        const CublasLtAlgoKey& key = spec.key;
        const size_t out_sz = out_elem_bytes(key.output_dtype);
        const uint64_t max_m =
            (key.regime == CublasLtRegime::Decode) ? kDecodeInvarianceM : kPrefillFullM;
        uint32_t rng = 0x51A7BEEFU;
        pointer_mode = key.pointer_mode;

        if (pointer_mode == CublasLtPointerMode::Device) {
            const float one = 1.0F;
            const float zero = 0.0F;
            if (const warp_status_t a_st = alpha_dev.alloc_copy(&one, sizeof(one), stream);
                a_st != WARP_OK) {
                return a_st;
            }
            if (const warp_status_t b_st = beta_dev.alloc_copy(&zero, sizeof(zero), stream);
                b_st != WARP_OK) {
                return b_st;
            }
        }

        if (spec.weight_sample != nullptr) {
            if (!is_cublaslt_aligned(spec.weight_sample)) {
                return WARP_ERR_INVALID_ARG;
            }
            weight_ptr = spec.weight_sample;
        } else {
            const size_t w_bytes = cublaslt_ab_matrix_bytes(key.precision, key.n, key.k);
            if (const warp_status_t st =
                    upload_tiled_weight(owned_weight, key.precision, w_bytes, rng, stream);
                st != WARP_OK) {
                return st;
            }
            weight_ptr = owned_weight.ptr;
        }

        std::vector<std::byte> host_act(cublaslt_ab_matrix_bytes(key.precision, max_m, key.k));
        fill_random_elements(key.precision, host_act, rng);
        warp_status_t st = activation.alloc_copy(host_act.data(), host_act.size(), stream);
        if (st == WARP_OK && key.regime == CublasLtRegime::Decode) {
            st = activation_single.allocate(cublaslt_ab_matrix_bytes(key.precision, 1ULL, key.k));
        }
        if (st == WARP_OK && key.regime == CublasLtRegime::Prefill) {
            st = activation_half.allocate(
                cublaslt_ab_matrix_bytes(key.precision, kPrefillChunkM, key.k));
        }
        if (st == WARP_OK) {
            st = output.allocate(static_cast<size_t>(max_m * key.n) * out_sz);
        }
        if (st != WARP_OK) {
            return st;
        }

        if (key.precision != CublasLtPrecision::BF16) {
            const bool block_scaled = is_block_scaled(key.precision);
            const float one = 1.0F;
            if (spec.weight_scale_sample != nullptr) {
                if (!is_cublaslt_aligned(spec.weight_scale_sample)) {
                    return WARP_ERR_INVALID_ARG;
                }
                weight_scales_ptr = spec.weight_scale_sample;
            } else {
                const int unit_scale = (key.precision == CublasLtPrecision::NVFP4) ? 0x38 : 0x7F;
                st = block_scaled
                         ? owned_weight_scales.alloc_memset(
                               unit_scale, block_scale_bytes(key.precision, key.n, key.k), stream)
                         : owned_weight_scales.alloc_copy(&one, sizeof(one), stream);
                if (st != WARP_OK) {
                    return st;
                }
                weight_scales_ptr = owned_weight_scales.ptr;
            }

            if (block_scaled) {
                std::vector<std::byte> host_sx;
                fill_block_scales(key.precision, max_m, key.k, raw_act_scales, host_sx, rng);
                st = activation_scales.alloc_copy(host_sx.data(), host_sx.size(), stream);
                if (st == WARP_OK && key.regime == CublasLtRegime::Decode) {
                    st = activation_scales_single.allocate(
                        block_scale_bytes(key.precision, 1ULL, key.k));
                }
            } else {
                st = activation_scales.alloc_copy(&one, sizeof(one), stream);
            }
            if (st != WARP_OK) {
                return st;
            }
        }
        return cuda_to_warp(cudaStreamSynchronize(stream));
    }
};

[[nodiscard]] cublasStatus_t update_layout_dims(const CublasLtSession& session,
                                                cublasLtMatrixLayout_t layout, uint64_t rows,
                                                uint64_t cols, int64_t ld) noexcept {
    cublasStatus_t st = session.set_matrix_layout_attr(layout, CUBLASLT_MATRIX_LAYOUT_ROWS, rows);
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = session.set_matrix_layout_attr(layout, CUBLASLT_MATRIX_LAYOUT_COLS, cols);
    }
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = session.set_matrix_layout_attr(layout, CUBLASLT_MATRIX_LAYOUT_LD, ld);
    }
    return st;
}

[[nodiscard]] cublasStatus_t bind_descriptors(const DispatchCtx& ctx, const CublasLtAlgoKey& key,
                                              uint64_t m, const std::byte* weight_scales,
                                              const std::byte* activation_scales,
                                              uint64_t output_ld = 0ULL) noexcept {
    const bool row_major = (key.output_layout == CublasLtOutputLayout::RowMajor);
    const auto k_ld = static_cast<int64_t>(key.k);
    const uint64_t d_rows = row_major ? key.n : m;
    const uint64_t d_cols = row_major ? m : key.n;
    const int64_t d_ld = static_cast<int64_t>((output_ld != 0ULL) ? output_ld : d_rows);

    cublasStatus_t st = update_layout_dims(*ctx.session, ctx.a_desc, key.k, d_rows, k_ld);
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = update_layout_dims(*ctx.session, ctx.b_desc, key.k, d_cols, k_ld);
    }
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = update_layout_dims(*ctx.session, ctx.d_desc, d_rows, d_cols, d_ld);
    }
    if (st != CUBLAS_STATUS_SUCCESS || key.precision == CublasLtPrecision::BF16) {
        return st;
    }

    const void* a_scale = static_cast<const void*>(row_major ? weight_scales : activation_scales);
    const void* b_scale = static_cast<const void*>(row_major ? activation_scales : weight_scales);
    st = ctx.session->matmul_desc_set_attribute(ctx.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                a_scale);
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = ctx.session->matmul_desc_set_attribute(ctx.op_desc,
                                                    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, b_scale);
    }
    return st;
}

[[nodiscard]] warp_status_t dispatch_matmul(const DispatchCtx& ctx, const CublasLtAlgoKey& key,
                                            const cublasLtMatmulAlgo_t& algo,
                                            const CublasLtOperands& operands,
                                            cudaStream_t stream) noexcept {
    const cublasStatus_t bind_st = bind_descriptors(ctx, key, operands.m, operands.weight_scales,
                                                    operands.activation_scales, operands.output_ld);
    if (bind_st != CUBLAS_STATUS_SUCCESS) {
        return cublas_status_to_warp_status(bind_st);
    }
    const bool row_major = (key.output_layout == CublasLtOutputLayout::RowMajor);
    const bool dev_ptr_mode = (key.pointer_mode == CublasLtPointerMode::Device);
    const float* const alpha_ptr = dev_ptr_mode ? operands.alpha_dev : &operands.alpha;
    const float* const beta_ptr = dev_ptr_mode ? operands.beta_dev : &operands.beta;
    const CublasLtMatmulArgs args{ctx.handle,
                                  ctx.op_desc,
                                  reinterpret_cast<const std::byte*>(alpha_ptr),
                                  row_major ? operands.weight : operands.activation,
                                  ctx.a_desc,
                                  row_major ? operands.activation : operands.weight,
                                  ctx.b_desc,
                                  reinterpret_cast<const std::byte*>(beta_ptr),
                                  (operands.residual != nullptr) ? operands.residual
                                                                 : operands.output,
                                  ctx.d_desc,
                                  operands.output,
                                  ctx.d_desc,
                                  &algo,
                                  ctx.workspace,
                                  ctx.workspace_bytes,
                                  stream};
    return cublas_status_to_warp_status(ctx.session->matmul(args));
}

[[nodiscard]] bool run_and_download(const DispatchCtx& ctx, const CublasLtAlgoKey& key,
                                    const cublasLtMatmulAlgo_t& algo, const CublasLtOperands& ops,
                                    int sentinel, size_t out_bytes, cudaStream_t stream,
                                    std::vector<std::byte>& host_out) {
    if (cudaMemsetAsync(ops.output, sentinel, out_bytes, stream) != cudaSuccess ||
        dispatch_matmul(ctx, key, algo, ops, stream) != WARP_OK ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }
    host_out.resize(out_bytes);
    return cudaMemcpy(host_out.data(), ops.output, out_bytes, cudaMemcpyDeviceToHost) ==
           cudaSuccess;
}

void collect_candidates(const DispatchCtx& ctx, cublasLtMatmulPreference_t pref,
                        const CublasLtAlgoKey& key, const PrepareScratch& scratch,
                        std::vector<cublasLtMatmulHeuristicResult_t>& out_candidates) {
    const auto query_one = [&](uint32_t mask, uint64_t query_m) {
        if (ctx.session->matmul_preference_set_attribute(
                pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, mask) != CUBLAS_STATUS_SUCCESS ||
            bind_descriptors(ctx, key, query_m, scratch.weight_scales_ptr,
                             scratch.activation_scales.ptr) != CUBLAS_STATUS_SUCCESS) {
            return;
        }
        std::array<cublasLtMatmulHeuristicResult_t, kMaxHeuristicCandidates> results{};
        int found = 0;
        const CublasLtHeuristicRequest req{ctx.handle, ctx.op_desc, ctx.a_desc, ctx.b_desc,
                                           ctx.d_desc, ctx.d_desc,  pref};
        if (ctx.session->matmul_algo_get_heuristic(req, results, found) != CUBLAS_STATUS_SUCCESS) {
            return;
        }
        for (int i = 0; i < std::min(found, kMaxHeuristicCandidates); ++i) {
            const auto& cand = results[static_cast<size_t>(i)];
            if (cand.state != CUBLAS_STATUS_SUCCESS || cand.workspaceSize > ctx.workspace_bytes) {
                continue;
            }
            const bool dup =
                std::any_of(out_candidates.begin(), out_candidates.end(), [&](const auto& ex) {
                    return std::memcmp(&ex.algo, &cand.algo, sizeof(cand.algo)) == 0;
                });
            if (!dup) {
                out_candidates.push_back(cand);
            }
        }
    };

    if (key.regime == CublasLtRegime::Decode) {
        // For tiny-N Decode GEMMs (N <= kDecodePreferSplitKMaxN), query COMPUTE_TYPE split-K first
        // to avoid SM starvation. For large-N Decode GEMMs (e.g. vocab-sliced lm_head), prefer
        // single-kernel NONE reduction first so split-K workspace traffic doesn't slow down wide
        // grids that already saturate all SMs.
        const uint32_t det_mask = cublaslt_reduction_scheme_mask_for_regime(CublasLtRegime::Decode);
        const auto none_mask = static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE);
        if (key.n > kDecodePreferSplitKMaxN) {
            query_one(none_mask, 1ULL);
            query_one(none_mask, kDecodeInvarianceM);
            query_one(det_mask, 1ULL);
            query_one(det_mask, kDecodeInvarianceM);
        } else {
            query_one(det_mask, 1ULL);
            query_one(det_mask, kDecodeInvarianceM);
            query_one(none_mask, 1ULL);
            query_one(none_mask, kDecodeInvarianceM);
        }
        return;
    }
    query_one(cublaslt_reduction_scheme_mask_for_regime(CublasLtRegime::Prefill), kPrefillFullM);
}

[[nodiscard]] bool inspect_and_check_candidate(const DispatchCtx& ctx, const CublasLtAlgoKey& key,
                                               const PrepareScratch& scratch,
                                               const cublasLtMatmulAlgo_t& algo,
                                               CublasLtAlgoEntry& out_entry) noexcept {
    uint32_t reduction_scheme = 0U;
    int32_t splitk_num = 1;
    int32_t algo_id = 0;
    uint32_t tile_id = 0U;
    uint32_t stages_id = 0U;
    if (ctx.session->get_matmul_algo_config_attr(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                 reduction_scheme) != CUBLAS_STATUS_SUCCESS ||
        ctx.session->get_matmul_algo_config_attr(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                 splitk_num) != CUBLAS_STATUS_SUCCESS ||
        !is_deterministic_cublaslt_config(key.regime, reduction_scheme, splitk_num)) {
        return false;
    }
    (void)ctx.session->get_matmul_algo_config_attr(&algo, CUBLASLT_ALGO_CONFIG_ID, algo_id);
    (void)ctx.session->get_matmul_algo_config_attr(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, tile_id);
    (void)ctx.session->get_matmul_algo_config_attr(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                                   stages_id);

    constexpr std::array<uint64_t, 4U> kDecodeRowM = {1ULL, 2ULL, 4ULL, 8ULL};
    constexpr std::array<uint64_t, 2U> kDecodeColM = {1ULL, 8ULL};
    constexpr std::array<uint64_t, 4U> kPrefillM = {64ULL, 128ULL, 256ULL, 512ULL};
    const std::span<const uint64_t> check_ms =
        (key.regime == CublasLtRegime::Prefill)
            ? std::span<const uint64_t>(kPrefillM)
            : ((key.output_layout == CublasLtOutputLayout::RowMajor)
                   ? std::span<const uint64_t>(kDecodeRowM)
                   : std::span<const uint64_t>(kDecodeColM));

    size_t required_ws = 0U;
    const CublasLtAlgoCheckRequest req{ctx.handle, ctx.op_desc, ctx.a_desc,
                                       ctx.b_desc, ctx.d_desc,  ctx.d_desc};
    for (const uint64_t m : check_ms) {
        cublasLtMatmulHeuristicResult_t chk{};
        if (bind_descriptors(ctx, key, m, scratch.weight_scales_ptr,
                             scratch.activation_scales.ptr) != CUBLAS_STATUS_SUCCESS ||
            ctx.session->matmul_algo_check(req, &algo, &chk) != CUBLAS_STATUS_SUCCESS ||
            chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > ctx.workspace_bytes) {
            return false;
        }
        required_ws = std::max(required_ws, chk.workspaceSize);
    }

    out_entry = {algo, required_ws, reduction_scheme, splitk_num, algo_id, tile_id, stages_id};
    return true;
}

[[nodiscard]] bool verify_decode_invariance(const DispatchCtx& ctx, const CublasLtAlgoKey& key,
                                            const cublasLtMatmulAlgo_t& algo,
                                            const PrepareScratch& scratch, cudaStream_t stream) {
    const size_t out_sz = out_elem_bytes(key.output_dtype);
    const size_t row_out_bytes = static_cast<size_t>(key.n) * out_sz;
    const size_t full_out_bytes = static_cast<size_t>(kDecodeInvarianceM) * row_out_bytes;

    const CublasLtOperands ops8 = scratch.make_ops(kDecodeInvarianceM);
    std::vector<std::byte> out8;
    std::vector<std::byte> out8_repeat;
    if (!run_and_download(ctx, key, algo, ops8, 0xA5, full_out_bytes, stream, out8) ||
        !run_and_download(ctx, key, algo, ops8, 0x5A, full_out_bytes, stream, out8_repeat) ||
        std::memcmp(out8.data(), out8_repeat.data(), full_out_bytes) != 0) {
        return false;
    }

    const size_t row_act_bytes = cublaslt_ab_matrix_bytes(key.precision, 1ULL, key.k);
    const bool block_scaled = is_block_scaled(key.precision);
    const uint64_t k_groups = block_scaled ? (key.k / block_scale_group_size(key.precision)) : 0ULL;
    std::vector<std::byte> out1;
    std::vector<std::byte> single_sx_host;

    for (uint64_t r = 0ULL; r < kDecodeInvarianceM; ++r) {
        if (cudaMemcpyAsync(scratch.activation_single.ptr,
                            scratch.activation.ptr + static_cast<size_t>(r) * row_act_bytes,
                            row_act_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return false;
        }
        const std::byte* act_scale_ptr = scratch.activation_scales.ptr;
        if (block_scaled) {
            single_sx_host.assign(scratch.activation_scales_single.bytes,
                                  block_scale_pad_byte(key.precision));
            for (uint64_t kg = 0ULL; kg < k_groups; ++kg) {
                const uint8_t code = scratch.raw_act_scales[static_cast<size_t>(r * k_groups + kg)];
                single_sx_host[block_scale_index(key.precision, 0ULL, kg, key.k)] =
                    static_cast<std::byte>(code);
            }
            if (cudaMemcpyAsync(scratch.activation_scales_single.ptr, single_sx_host.data(),
                                single_sx_host.size(), cudaMemcpyHostToDevice,
                                stream) != cudaSuccess) {
                return false;
            }
            act_scale_ptr = scratch.activation_scales_single.ptr;
        }
        const CublasLtOperands ops1 =
            scratch.make_ops(1ULL, scratch.activation_single.ptr, nullptr, act_scale_ptr);
        if (!run_and_download(ctx, key, algo, ops1, 0x5A, row_out_bytes, stream, out1)) {
            return false;
        }
        if (key.output_layout == CublasLtOutputLayout::RowMajor) {
            if (std::memcmp(out1.data(), out8.data() + static_cast<size_t>(r) * row_out_bytes,
                            row_out_bytes) != 0) {
                return false;
            }
            continue;
        }
        for (uint64_t n_idx = 0ULL; n_idx < key.n; ++n_idx) {
            const size_t off8 = static_cast<size_t>(n_idx * kDecodeInvarianceM + r) * out_sz;
            if (std::memcmp(out1.data() + static_cast<size_t>(n_idx) * out_sz, out8.data() + off8,
                            out_sz) != 0) {
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] bool verify_prefill_split(const DispatchCtx& ctx, const CublasLtAlgoKey& key,
                                        const cublasLtMatmulAlgo_t& algo,
                                        const PrepareScratch& scratch, uint64_t full_m,
                                        uint64_t half_m, cudaStream_t stream) {
    const size_t out_sz = out_elem_bytes(key.output_dtype);
    const size_t full_out_bytes = static_cast<size_t>(full_m * key.n) * out_sz;
    const size_t half_out_bytes = static_cast<size_t>(half_m * key.n) * out_sz;
    const size_t half_act_bytes = cublaslt_ab_matrix_bytes(key.precision, half_m, key.k);

    std::vector<std::byte> full_out;
    std::vector<std::byte> full_repeat;
    const CublasLtOperands full_ops = scratch.make_ops(full_m);
    if (!run_and_download(ctx, key, algo, full_ops, 0xA5, full_out_bytes, stream, full_out) ||
        !run_and_download(ctx, key, algo, full_ops, 0x5A, full_out_bytes, stream, full_repeat) ||
        std::memcmp(full_out.data(), full_repeat.data(), full_out_bytes) != 0) {
        return false;
    }

    const std::byte* c1_sx =
        is_block_scaled(key.precision)
            ? (scratch.activation_scales.ptr + block_scale_bytes(key.precision, half_m, key.k))
            : scratch.activation_scales.ptr;
    const CublasLtOperands c0_ops = scratch.make_ops(half_m);
    std::vector<std::byte> out_c0;
    if (!run_and_download(ctx, key, algo, c0_ops, 0x5A, half_out_bytes, stream, out_c0)) {
        return false;
    }

    if (cudaMemcpyAsync(scratch.activation_half.ptr, scratch.activation.ptr + half_act_bytes,
                        half_act_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return false;
    }
    const CublasLtOperands c1_ops =
        scratch.make_ops(half_m, scratch.activation_half.ptr, scratch.output.ptr, c1_sx);
    std::vector<std::byte> out_c1;
    if (!run_and_download(ctx, key, algo, c1_ops, 0x5A, half_out_bytes, stream, out_c1)) {
        return false;
    }

    if (key.output_layout == CublasLtOutputLayout::RowMajor) {
        return std::memcmp(full_out.data(), out_c0.data(), half_out_bytes) == 0 &&
               std::memcmp(full_out.data() + half_out_bytes, out_c1.data(), half_out_bytes) == 0;
    }
    const size_t col_half = static_cast<size_t>(half_m) * out_sz;
    const size_t col_full = static_cast<size_t>(full_m) * out_sz;
    for (uint64_t n_idx = 0ULL; n_idx < key.n; ++n_idx) {
        const std::byte* fcol = full_out.data() + static_cast<size_t>(n_idx) * col_full;
        const std::byte* c0 = out_c0.data() + static_cast<size_t>(n_idx) * col_half;
        const std::byte* c1 = out_c1.data() + static_cast<size_t>(n_idx) * col_half;
        if (std::memcmp(fcol, c0, col_half) != 0 ||
            std::memcmp(fcol + col_half, c1, col_half) != 0) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] warp_status_t
filter_bit_equivalent_entries(const DispatchCtx& ctx, const CublasLtAlgoKey& key,
                              const PrepareScratch& scratch, cudaStream_t stream,
                              std::vector<CublasLtAlgoEntry>& equiv_entries) {
    const uint64_t eq_m =
        (key.regime == CublasLtRegime::Decode) ? kDecodeInvarianceM : kPrefillFullM;
    const size_t eq_out_bytes =
        static_cast<size_t>(eq_m * key.n) * out_elem_bytes(key.output_dtype);
    const CublasLtOperands eq_ops = scratch.make_ops(eq_m);

    std::vector<std::byte> anchor_out;
    if (!run_and_download(ctx, key, equiv_entries[0].algo, eq_ops, 0xA5, eq_out_bytes, stream,
                          anchor_out)) {
        return WARP_ERR_CUDA;
    }

    std::vector<CublasLtAlgoEntry> bit_equiv;
    bit_equiv.reserve(equiv_entries.size());
    bit_equiv.push_back(equiv_entries[0]);
    std::vector<std::byte> cand_out;
    for (size_t i = 1U; i < equiv_entries.size(); ++i) {
        if (run_and_download(ctx, key, equiv_entries[i].algo, eq_ops, 0x5A, eq_out_bytes, stream,
                             cand_out) &&
            std::memcmp(anchor_out.data(), cand_out.data(), eq_out_bytes) == 0) {
            bit_equiv.push_back(equiv_entries[i]);
        }
    }
    equiv_entries = std::move(bit_equiv);
    return WARP_OK;
}

[[nodiscard]] float benchmark_candidate_ms(const DispatchCtx& ctx, const CublasLtAlgoKey& key,
                                           const cublasLtMatmulAlgo_t& algo,
                                           const PrepareScratch& scratch, cudaEvent_t start_ev,
                                           cudaEvent_t stop_ev, cudaStream_t stream) {
    const CublasLtOperands ops =
        scratch.make_ops((key.regime == CublasLtRegime::Decode) ? 1ULL : kPrefillFullM);
    for (int i = 0; i < kBenchWarmupIters; ++i) {
        if (dispatch_matmul(ctx, key, algo, ops, stream) != WARP_OK) {
            return std::numeric_limits<float>::infinity();
        }
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return std::numeric_limits<float>::infinity();
    }
    std::array<float, kBenchTimedIters> samples{};
    for (float& sample : samples) {
        if (cudaEventRecord(start_ev, stream) != cudaSuccess ||
            dispatch_matmul(ctx, key, algo, ops, stream) != WARP_OK ||
            cudaEventRecord(stop_ev, stream) != cudaSuccess ||
            cudaEventSynchronize(stop_ev) != cudaSuccess ||
            cudaEventElapsedTime(&sample, start_ev, stop_ev) != cudaSuccess) {
            return std::numeric_limits<float>::infinity();
        }
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2U];
}

struct StreamSyncGuard {
    cudaStream_t stream = nullptr;
    bool armed = true;

    explicit StreamSyncGuard(cudaStream_t s) noexcept : stream(s) {}
    ~StreamSyncGuard() noexcept {
        if (armed) {
            (void)cudaStreamSynchronize(stream);
        }
    }
    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
    StreamSyncGuard(StreamSyncGuard&&) = delete;
    StreamSyncGuard& operator=(StreamSyncGuard&&) = delete;
};

[[nodiscard]] warp_status_t resolve_pipeline_key(const CublasLtPipelineState& pipeline,
                                                 const CublasLtAlgoKey& key,
                                                 CublasLtAlgoKey& out_key) noexcept {
    if (key.sm_count_target != 0U && key.sm_count_target != pipeline.sm_count_target()) {
        return WARP_ERR_INVALID_ARG;
    }
    out_key = key;
    out_key.sm_count_target = pipeline.sm_count_target();
    return WARP_OK;
}

} // namespace

CublasLtExecutor::CublasLtExecutor(const CublasLtSession& session) noexcept : session_(&session) {}

warp_status_t CublasLtExecutor::prepare(CublasLtPipelineState& pipeline,
                                        std::span<const CublasLtPrepareSpec> specs,
                                        cudaStream_t stream, bool run_graph_warmup) {
    for (const CublasLtPrepareSpec& spec : specs) {
        if (const warp_status_t st = prepare_one(pipeline, spec, stream); st != WARP_OK) {
            return st;
        }
    }
    if (run_graph_warmup) {
        return warmup_for_graph_capture(pipeline, specs, stream);
    }
    return WARP_OK;
}

warp_status_t CublasLtExecutor::prepare_one(CublasLtPipelineState& pipeline,
                                            const CublasLtPrepareSpec& spec, cudaStream_t stream) {
    if (session_ == nullptr || !session_->available()) {
        return WARP_ERR_CUDA;
    }
    if (!pipeline.valid() || pipeline.session_ != session_) {
        return WARP_ERR_INVALID_ARG;
    }
    CublasLtAlgoKey effective_key{};
    if (const warp_status_t key_st = resolve_pipeline_key(pipeline, spec.key, effective_key);
        key_st != WARP_OK) {
        return key_st;
    }
    if (const warp_status_t key_st = validate_cublaslt_key(effective_key); key_st != WARP_OK) {
        return key_st;
    }

    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (const cudaError_t cap_err = cudaStreamIsCapturing(stream, &capture_status);
        cap_err != cudaSuccess) {
        return cuda_to_warp(cap_err);
    }
    if (capture_status != cudaStreamCaptureStatusNone) {
        return WARP_ERR_INVALID_ARG;
    }
    if (cache_.contains(effective_key)) {
        return WARP_OK;
    }

    const CublasLtPrepareSpec effective_spec{
        .key = effective_key,
        .weight_sample = spec.weight_sample,
        .weight_scale_sample = spec.weight_scale_sample,
    };

    PrepareScratch scratch;
    if (const warp_status_t sc_st = scratch.init(effective_spec, stream); sc_st != WARP_OK) {
        return sc_st;
    }
    ScopedPreference pref(*session_);
    if (const warp_status_t pref_st = pref.init(pipeline.workspace_bytes_); pref_st != WARP_OK) {
        return pref_st;
    }

    const size_t ab_idx = CublasLtPipelineState::ab_layout_index(effective_key.precision);
    const size_t out_idx = (effective_key.output_dtype == CublasLtOutputDtype::BF16) ? 0U : 1U;
    const DispatchCtx ctx{session_,
                          pipeline.handle_,
                          pipeline.op_descs_[CublasLtPipelineState::op_desc_index(
                              effective_key.precision, effective_key.pointer_mode)],
                          pipeline.a_layouts_[ab_idx],
                          pipeline.b_layouts_[ab_idx],
                          pipeline.d_layouts_[out_idx],
                          pipeline.workspace_,
                          pipeline.workspace_bytes_};

    const size_t reserve_count = (effective_key.regime == CublasLtRegime::Decode)
                                     ? static_cast<size_t>(4 * kMaxHeuristicCandidates)
                                     : static_cast<size_t>(kMaxHeuristicCandidates);
    std::vector<cublasLtMatmulHeuristicResult_t> candidates;
    candidates.reserve(reserve_count);
    collect_candidates(ctx, pref.pref, effective_key, scratch, candidates);

    std::vector<CublasLtAlgoEntry> valid_entries;
    for (const auto& cand : candidates) {
        CublasLtAlgoEntry entry{};
        if (!inspect_and_check_candidate(ctx, effective_key, scratch, cand.algo, entry)) {
            continue;
        }
        const bool invariant =
            (effective_key.regime == CublasLtRegime::Decode)
                ? verify_decode_invariance(ctx, effective_key, entry.algo, scratch, stream)
                : (verify_prefill_split(ctx, effective_key, entry.algo, scratch, kPrefillFullM,
                                        kPrefillChunkM, stream) &&
                   (is_block_scaled(effective_key.precision) ||
                    verify_prefill_split(ctx, effective_key, entry.algo, scratch, 128ULL, 64ULL,
                                         stream)));
        if (invariant) {
            valid_entries.push_back(entry);
        }
    }
    if (valid_entries.empty()) {
        return WARP_ERR_UNSUPPORTED_GPU;
    }

    // Pin the reduction tree (algo_id, reduction_scheme, splitk_num) purely from deterministic
    // heuristic order so runtime timing jitter never flips numerical outputs across processes.
    size_t anchor_idx = 0U;
    if (effective_key.regime == CublasLtRegime::Decode &&
        effective_key.n <= kDecodePreferSplitKMaxN) {
        for (size_t i = 0U; i < valid_entries.size(); ++i) {
            if (valid_entries[i].reduction_scheme ==
                static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) {
                anchor_idx = i;
                break;
            }
        }
    }
    const CublasLtAlgoEntry anchor = valid_entries[anchor_idx];
    std::vector<CublasLtAlgoEntry> equiv_entries;
    equiv_entries.reserve(valid_entries.size());
    equiv_entries.push_back(anchor);
    for (size_t i = anchor_idx + 1U; i < valid_entries.size(); ++i) {
        const CublasLtAlgoEntry& entry = valid_entries[i];
        if (entry.algo_id == anchor.algo_id && entry.reduction_scheme == anchor.reduction_scheme &&
            entry.splitk_num == anchor.splitk_num) {
            equiv_entries.push_back(entry);
        }
    }

    if (equiv_entries.size() > 1U) {
        if (const warp_status_t st =
                filter_bit_equivalent_entries(ctx, effective_key, scratch, stream, equiv_entries);
            st != WARP_OK) {
            return st;
        }
    }

    size_t best_idx = 0U;
    if (equiv_entries.size() > 1U) {
        ScopedEventPair events;
        if (const warp_status_t st = events.init(); st != WARP_OK) {
            return st;
        }
        float best_ms = std::numeric_limits<float>::infinity();
        for (size_t i = 0U; i < equiv_entries.size(); ++i) {
            const float ms = benchmark_candidate_ms(ctx, effective_key, equiv_entries[i].algo,
                                                    scratch, events.start, events.stop, stream);
            if (ms < best_ms) {
                best_ms = ms;
                best_idx = i;
            }
        }
        if (!std::isfinite(best_ms)) {
            return WARP_ERR_CUDA;
        }
    }

    cache_.insert(effective_key, equiv_entries[best_idx]);
    return WARP_OK;
}

warp_status_t CublasLtExecutor::warmup_for_graph_capture(CublasLtPipelineState& pipeline,
                                                         std::span<const CublasLtPrepareSpec> specs,
                                                         cudaStream_t stream) {
    if (session_ == nullptr || !session_->available()) {
        return WARP_ERR_CUDA;
    }
    if (!pipeline.valid() || pipeline.session_ != session_) {
        return WARP_ERR_INVALID_ARG;
    }
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (const cudaError_t cap_err = cudaStreamIsCapturing(stream, &capture_status);
        cap_err != cudaSuccess) {
        return cuda_to_warp(cap_err);
    }
    if (capture_status != cudaStreamCaptureStatusNone) {
        return WARP_ERR_INVALID_ARG;
    }
    if (specs.empty()) {
        return WARP_OK;
    }

    struct WarmupItem {
        CublasLtAlgoKey key{};
        CublasLtAlgoEntry entry{};
        uint64_t m = 1ULL;
        const std::byte* weight_sample = nullptr;
        const std::byte* weight_scale_sample = nullptr;
    };

    std::vector<WarmupItem> items;
    items.reserve(specs.size());

    size_t max_w_bytes = 0U;
    size_t max_act_bytes = 0U;
    size_t max_out_bytes = 0U;
    size_t max_mxfp8_ws_bytes = 0U;
    size_t max_mxfp8_as_bytes = 0U;
    size_t max_nvfp4_ws_bytes = 0U;
    size_t max_nvfp4_as_bytes = 0U;
    bool need_dev_scalars = false;
    bool need_fp8_scalar = false;

    for (const CublasLtPrepareSpec& spec : specs) {
        CublasLtAlgoKey eff_key{};
        if (const warp_status_t st = resolve_pipeline_key(pipeline, spec.key, eff_key);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = validate_cublaslt_key(eff_key); st != WARP_OK) {
            return st;
        }
        if ((spec.weight_sample != nullptr && !is_cublaslt_aligned(spec.weight_sample)) ||
            (spec.weight_scale_sample != nullptr &&
             !is_cublaslt_aligned(spec.weight_scale_sample))) {
            return WARP_ERR_INVALID_ARG;
        }
        const std::optional<CublasLtAlgoEntry> entry = cache_.find(eff_key);
        if (!entry.has_value() || pipeline.workspace_bytes_ < entry->required_workspace_bytes) {
            return WARP_ERR_INVALID_ARG;
        }

        const uint64_t warmup_m =
            (eff_key.regime == CublasLtRegime::Decode) ? 1ULL : kPrefillWarmupM;
        if (spec.weight_sample == nullptr) {
            max_w_bytes = std::max(
                max_w_bytes, cublaslt_ab_matrix_bytes(eff_key.precision, eff_key.n, eff_key.k));
        }
        max_act_bytes = std::max(max_act_bytes,
                                 cublaslt_ab_matrix_bytes(eff_key.precision, warmup_m, eff_key.k));
        max_out_bytes = std::max(max_out_bytes, static_cast<size_t>(warmup_m * eff_key.n) *
                                                    out_elem_bytes(eff_key.output_dtype));

        if (eff_key.pointer_mode == CublasLtPointerMode::Device) {
            need_dev_scalars = true;
        }
        if (eff_key.precision == CublasLtPrecision::FP8) {
            need_fp8_scalar = true;
        } else if (eff_key.precision == CublasLtPrecision::MXFP8) {
            if (spec.weight_scale_sample == nullptr) {
                max_mxfp8_ws_bytes =
                    std::max(max_mxfp8_ws_bytes, cublaslt_mxfp8_scale_bytes(eff_key.n, eff_key.k));
            }
            max_mxfp8_as_bytes =
                std::max(max_mxfp8_as_bytes, cublaslt_mxfp8_scale_bytes(warmup_m, eff_key.k));
        } else if (eff_key.precision == CublasLtPrecision::NVFP4) {
            if (spec.weight_scale_sample == nullptr) {
                max_nvfp4_ws_bytes =
                    std::max(max_nvfp4_ws_bytes, cublaslt_nvfp4_scale_bytes(eff_key.n, eff_key.k));
            }
            max_nvfp4_as_bytes =
                std::max(max_nvfp4_as_bytes, cublaslt_nvfp4_scale_bytes(warmup_m, eff_key.k));
        }

        items.push_back(WarmupItem{
            .key = eff_key,
            .entry = *entry,
            .m = warmup_m,
            .weight_sample = spec.weight_sample,
            .weight_scale_sample = spec.weight_scale_sample,
        });
    }

    DeviceBuffer d_weight;
    DeviceBuffer d_act;
    DeviceBuffer d_out;
    DeviceBuffer d_alpha_dev;
    DeviceBuffer d_beta_dev;
    DeviceBuffer d_fp8_one;
    DeviceBuffer d_mxfp8_ws;
    DeviceBuffer d_mxfp8_as;
    DeviceBuffer d_nvfp4_ws;
    DeviceBuffer d_nvfp4_as;
    // Declared after all DeviceBuffers so early returns synchronize stream before cudaFree.
    StreamSyncGuard sync_guard(stream);

    if (max_w_bytes > 0U) {
        if (const warp_status_t st = d_weight.alloc_memset(0, max_w_bytes, stream); st != WARP_OK) {
            return st;
        }
    }
    if (const warp_status_t st = d_act.alloc_memset(0, max_act_bytes, stream); st != WARP_OK) {
        return st;
    }
    if (const warp_status_t st = d_out.alloc_memset(0, max_out_bytes, stream); st != WARP_OK) {
        return st;
    }
    if (need_dev_scalars) {
        const float one = 1.0F;
        const float zero = 0.0F;
        if (const warp_status_t st = d_alpha_dev.alloc_copy(&one, sizeof(one), stream);
            st != WARP_OK) {
            return st;
        }
        if (const warp_status_t st = d_beta_dev.alloc_copy(&zero, sizeof(zero), stream);
            st != WARP_OK) {
            return st;
        }
    }
    if (need_fp8_scalar) {
        const float one = 1.0F;
        if (const warp_status_t st = d_fp8_one.alloc_copy(&one, sizeof(one), stream);
            st != WARP_OK) {
            return st;
        }
    }
    if (max_mxfp8_ws_bytes > 0U) {
        if (const warp_status_t st = d_mxfp8_ws.alloc_memset(0x7F, max_mxfp8_ws_bytes, stream);
            st != WARP_OK) {
            return st;
        }
    }
    if (max_mxfp8_as_bytes > 0U) {
        if (const warp_status_t st = d_mxfp8_as.alloc_memset(0x7F, max_mxfp8_as_bytes, stream);
            st != WARP_OK) {
            return st;
        }
    }
    if (max_nvfp4_ws_bytes > 0U) {
        if (const warp_status_t st = d_nvfp4_ws.alloc_memset(0x38, max_nvfp4_ws_bytes, stream);
            st != WARP_OK) {
            return st;
        }
    }
    if (max_nvfp4_as_bytes > 0U) {
        if (const warp_status_t st = d_nvfp4_as.alloc_memset(0x38, max_nvfp4_as_bytes, stream);
            st != WARP_OK) {
            return st;
        }
    }

    for (const WarmupItem& item : items) {
        const std::byte* w_scales = item.weight_scale_sample;
        const std::byte* a_scales = nullptr;
        if (item.key.precision == CublasLtPrecision::FP8) {
            if (w_scales == nullptr) {
                w_scales = d_fp8_one.ptr;
            }
            a_scales = d_fp8_one.ptr;
        } else if (item.key.precision == CublasLtPrecision::MXFP8) {
            if (w_scales == nullptr) {
                w_scales = d_mxfp8_ws.ptr;
            }
            a_scales = d_mxfp8_as.ptr;
        } else if (item.key.precision == CublasLtPrecision::NVFP4) {
            if (w_scales == nullptr) {
                w_scales = d_nvfp4_ws.ptr;
            }
            a_scales = d_nvfp4_as.ptr;
        }

        const bool dev_mode = (item.key.pointer_mode == CublasLtPointerMode::Device);
        const CublasLtOperands ops{
            .m = item.m,
            .weight = (item.weight_sample != nullptr) ? item.weight_sample : d_weight.ptr,
            .activation = d_act.ptr,
            .output = d_out.ptr,
            .residual = nullptr,
            .weight_scales = w_scales,
            .activation_scales = a_scales,
            .alpha = 1.0F,
            .beta = 0.0F,
            .alpha_dev = dev_mode ? reinterpret_cast<const float*>(d_alpha_dev.ptr) : nullptr,
            .beta_dev = dev_mode ? reinterpret_cast<const float*>(d_beta_dev.ptr) : nullptr,
        };

        const size_t ab_idx = CublasLtPipelineState::ab_layout_index(item.key.precision);
        const size_t out_idx = (item.key.output_dtype == CublasLtOutputDtype::BF16) ? 0U : 1U;
        const DispatchCtx ctx{
            session_,
            pipeline.handle_,
            pipeline.op_descs_[CublasLtPipelineState::op_desc_index(item.key.precision,
                                                                    item.key.pointer_mode)],
            pipeline.a_layouts_[ab_idx],
            pipeline.b_layouts_[ab_idx],
            pipeline.d_layouts_[out_idx],
            pipeline.workspace_,
            pipeline.workspace_bytes_,
        };
        if (const warp_status_t st = dispatch_matmul(ctx, item.key, item.entry.algo, ops, stream);
            st != WARP_OK) {
            return st;
        }
    }

    const cudaError_t sync_err = cudaStreamSynchronize(stream);
    sync_guard.armed = false;
    return cuda_to_warp(sync_err);
}

warp_status_t CublasLtExecutor::execute(CublasLtPipelineState& pipeline, const CublasLtAlgoKey& key,
                                        const CublasLtOperands& operands,
                                        cudaStream_t stream) const noexcept {
    if (session_ == nullptr || !session_->available()) {
        return WARP_ERR_CUDA;
    }
    if (!pipeline.valid() || pipeline.session_ != session_) {
        return WARP_ERR_INVALID_ARG;
    }
    CublasLtAlgoKey effective_key{};
    if (const warp_status_t key_st = resolve_pipeline_key(pipeline, key, effective_key);
        key_st != WARP_OK) {
        return key_st;
    }
    const std::optional<CublasLtAlgoEntry> entry = cache_.find(effective_key);
    if (!entry.has_value()) {
        return WARP_ERR_INVALID_ARG;
    }
    if (const warp_status_t val_st =
            validate_cublaslt_operands(effective_key, operands, pipeline.workspace_,
                                       pipeline.workspace_bytes_, entry->required_workspace_bytes);
        val_st != WARP_OK) {
        return val_st;
    }
    const size_t ab_idx = CublasLtPipelineState::ab_layout_index(effective_key.precision);
    const size_t out_idx = (effective_key.output_dtype == CublasLtOutputDtype::BF16) ? 0U : 1U;
    const DispatchCtx ctx{session_,
                          pipeline.handle_,
                          pipeline.op_descs_[CublasLtPipelineState::op_desc_index(
                              effective_key.precision, effective_key.pointer_mode)],
                          pipeline.a_layouts_[ab_idx],
                          pipeline.b_layouts_[ab_idx],
                          pipeline.d_layouts_[out_idx],
                          pipeline.workspace_,
                          pipeline.workspace_bytes_};
    return dispatch_matmul(ctx, effective_key, entry->algo, operands, stream);
}

} // namespace warp
