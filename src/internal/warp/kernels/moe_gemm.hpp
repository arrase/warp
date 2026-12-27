#pragma once

#include "warp.h"
#include "warp/moe_layout.hpp"
#include "warp/warp_format.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#endif

namespace warp::kernels {

inline constexpr size_t kMoeScratchAlignBytes = 256U;
inline constexpr int32_t kMoeMaxExperts = 256;
inline constexpr int32_t kMoeMaxTopK = 16;
inline constexpr int32_t kMoeMaxColdTokens = 16;
inline constexpr int32_t kMoeMaxColdTopK = 8;
inline constexpr int32_t kMoeMaxColdWorklistEntries = kMoeMaxColdTokens * kMoeMaxColdTopK;
inline constexpr int32_t kMoeFusedRouterMaxM = 16;
inline constexpr int32_t kMoeDefaultPrefillBlockM = 64;
// Gate D calibrated thresholds on sm_120 (RTX 5060 Ti):
//   - avg M_e = (M * top_k) / E < 4  -> TileOnly (W4A16 moe_tile wins 100% Uniform & Zipf)
//   - 4 <= avg M_e < 16              -> HybridSplit (SmallOnly W4A16 + LargeOnly Grouped BM=64, M_e >= 17)
//   - avg M_e >= 16                  -> GroupedOnly (W4A8 / W4A4 BM=64 wins Uniform & Zipf)
inline constexpr int64_t kMoeDefaultMSwitchInt4 = 17LL;
inline constexpr int64_t kMoeDefaultMSwitchNvfp4 = 17LL;
inline constexpr int64_t kMoeDefaultHybridMinAvgMe = 4LL;
inline constexpr int64_t kMoeDefaultGroupedMinAvgMe = 16LL;
inline constexpr int32_t kMoeColdSlot = -1;

enum class MoeScaleDtype : uint8_t {
    BF16 = 0U,
    F32 = 1U,
};

enum class MoeExpertRegime : uint8_t {
    DecodeTile = 0U,
    PrefillGrouped = 1U,
};

enum class MoeDispatchMode : uint8_t {
    TileOnly = 0U,
    HybridSplit = 1U,
    GroupedOnly = 2U,
};

struct MoeLayerGeometry {
    int64_t hidden_size = 0LL;
    int64_t intermediate_size = 0LL;
    int32_t num_experts = 0;
    int32_t top_k = 0;
    WarpCodec codec = WarpCodec::INT4_SYM_G32;
    MoeActivation activation = MoeActivation::GeGlu;
    MoeRouterPolicy router_policy = MoeRouterPolicy::PreNormScaledSoftmax;
    bool norm_topk_prob = true;
    float router_rms_eps = 1.0e-6F;
};

struct MoeDispatchCalibration {
    int sm_count = 0;
    int64_t m_e_switch_int4 = kMoeDefaultMSwitchInt4;
    int64_t m_e_switch_nvfp4 = kMoeDefaultMSwitchNvfp4;
    int64_t hybrid_min_avg_me = kMoeDefaultHybridMinAvgMe;
    int64_t grouped_min_avg_me = kMoeDefaultGroupedMinAvgMe;
    int32_t prefill_block_m = kMoeDefaultPrefillBlockM;
};

// 256 B-aligned offsets inside a single device scratch buffer backing MoeAlignWorkspace.
struct MoeAlignScratchLayout {
    int64_t max_m_blocks = 0LL;
    int64_t max_padded_tokens = 0LL;
    size_t sorted_token_ids_offset = 0U;
    size_t expert_ids_offset = 0U;
    size_t expert_offsets_offset = 0U;
    size_t expert_counts_offset = 0U;
    size_t num_tokens_post_padded_offset = 0U;
    size_t num_m_blocks_offset = 0U;
    size_t tile_expert_ids_offset = 0U;
    size_t tile_m_offsets_offset = 0U;
    size_t tile_m_counts_offset = 0U;
    size_t small_expert_ids_offset = 0U;
    size_t large_expert_ids_offset = 0U;
    size_t num_small_experts_offset = 0U;
    size_t num_large_experts_offset = 0U;
    size_t total_bytes = 0U;
};

// Bound device-pointer view of the single 256 B-aligned moe_align scratch allocation.
// Contract:
//   - expert_counts[e]               : exact resident token count for expert e (0 if cold/empty)
//   - expert_offsets[e]              : block-padded start offset in sorted_token_ids (multiple of
//                                      block_m); expert_offsets[E] == *d_num_tokens_post_padded
//   - sorted_token_ids[0..padded)    : flat pair_idx = token * top_k + slot in strictly ascending
//                                      order per expert, with unused block tails padded to
//                                      sentinel (m * top_k)
//   - expert_ids[b], d_tile_*[b]     : per-block tile metadata for b in [0, *d_num_m_blocks):
//                                      expert_id, local M-row offset within expert (multiple of
//                                      block_m), and valid row count in [1, block_m]
//   - d_small_expert_ids[0..n_small) : ascending resident experts with 0 < count < m_e_switch
//   - d_large_expert_ids[0..n_large) : ascending resident experts with count >= m_e_switch
struct MoeAlignWorkspace {
    int32_t* sorted_token_ids = nullptr;
    int32_t* expert_ids = nullptr;
    int32_t* expert_offsets = nullptr;
    int32_t* expert_counts = nullptr;
    int32_t* d_num_tokens_post_padded = nullptr;
    int32_t* d_num_m_blocks = nullptr;
    int32_t* d_tile_expert_ids = nullptr;
    int32_t* d_tile_m_offsets = nullptr;
    int32_t* d_tile_m_counts = nullptr;
    int32_t* d_small_expert_ids = nullptr;
    int32_t* d_large_expert_ids = nullptr;
    int32_t* d_num_small_experts = nullptr;
    int32_t* d_num_large_experts = nullptr;
    int64_t max_m_blocks = 0LL;
    int64_t max_padded_tokens = 0LL;
};

// 256 B-aligned scratch offsets for the multi-step router path (pre-norm buffer + logits buffer).
struct MoeRouterScratchLayout {
    size_t normed_offset = 0U;
    size_t logits_offset = 0U;
    size_t total_bytes = 0U;
};

// Host-visible pinned POD describing one cold expert active during a decode window (M = 1..16).
struct alignas(16) CpuColdExpertEntry {
    int32_t expert_id = 0;
    uint8_t token_count = 0U;
    uint8_t reserved[3] = {0U, 0U, 0U};
    uint8_t token_ids[kMoeMaxColdTokens] = {};
    float weights[kMoeMaxColdTokens] = {};
    uint32_t pad[2] = {0U, 0U};
};

static_assert(std::is_trivially_copyable_v<CpuColdExpertEntry>);
static_assert(std::is_standard_layout_v<CpuColdExpertEntry>);
static_assert(alignof(CpuColdExpertEntry) == 16U);
static_assert(sizeof(CpuColdExpertEntry) == 96U);
static_assert(offsetof(CpuColdExpertEntry, expert_id) == 0U);
static_assert(offsetof(CpuColdExpertEntry, token_count) == 4U);
static_assert(offsetof(CpuColdExpertEntry, reserved) == 5U);
static_assert(offsetof(CpuColdExpertEntry, token_ids) == 8U);
static_assert(offsetof(CpuColdExpertEntry, weights) == 24U);
static_assert(offsetof(CpuColdExpertEntry, pad) == 88U);

// Host-visible pinned POD written directly by moe_align_and_split for hybrid GPU<->CPU decode
// windows (M = 1..16, top_k <= 8 -> at most 128 distinct cold experts per layer step).
struct alignas(16) CpuColdWorklist {
    uint32_t num_cold_experts = 0U;
    uint32_t num_tokens = 0U;
    uint32_t reserved[2] = {0U, 0U};
    CpuColdExpertEntry entries[kMoeMaxColdWorklistEntries] = {};
};

static_assert(std::is_trivially_copyable_v<CpuColdWorklist>);
static_assert(std::is_standard_layout_v<CpuColdWorklist>);
static_assert(alignof(CpuColdWorklist) == 16U);
static_assert(offsetof(CpuColdWorklist, num_cold_experts) == 0U);
static_assert(offsetof(CpuColdWorklist, num_tokens) == 4U);
static_assert(offsetof(CpuColdWorklist, reserved) == 8U);
static_assert(offsetof(CpuColdWorklist, entries) == 16U);
static_assert(sizeof(CpuColdWorklist) ==
              16U + (static_cast<size_t>(kMoeMaxColdWorklistEntries) * sizeof(CpuColdExpertEntry)));

// Pure-CPU MoE geometry, calibration, split-K, and scratch-planning APIs (libwarp_kernels_host.a).
[[nodiscard]] bool is_valid_moe_geometry(const MoeLayerGeometry& geom) noexcept;

[[nodiscard]] MoeDispatchCalibration default_moe_dispatch_calibration(int sm_count) noexcept;

[[nodiscard]] MoeDispatchCalibration
calibrate_moe_dispatch_from_roofline(int sm_count, double bf16_tflops, double int8_tops) noexcept;

[[nodiscard]] int64_t moe_m_e_switch(const MoeDispatchCalibration& cal, WarpCodec codec) noexcept;

[[nodiscard]] MoeExpertRegime select_moe_expert_regime(const MoeDispatchCalibration& cal,
                                                       WarpCodec codec,
                                                       int64_t expert_tokens) noexcept;

// Gate D calibrated batch-level MoE dispatch mode selector keyed by (M, top_k, E, codec, cal).
[[nodiscard]] MoeDispatchMode select_moe_dispatch_mode(int64_t m, const MoeLayerGeometry& geom,
                                                       const MoeDispatchCalibration& cal) noexcept;

// Deterministic split-K factor for moe_tile keyed strictly by (codec, n, k, sm_count) — never m.
[[nodiscard]] int choose_moe_tile_split_k(WarpCodec codec, int64_t n, int64_t k,
                                          int sm_count) noexcept;

// 256 B-aligned FP32 partial scratch bytes for moe_tile split-K (0 when split-K == 1).
[[nodiscard]] size_t moe_tile_split_k_scratch_bytes(WarpCodec codec, int64_t total_pairs, int64_t n,
                                                    int64_t k, int sm_count) noexcept;

[[nodiscard]] int64_t moe_max_m_blocks(int64_t m, int32_t num_experts, int32_t top_k,
                                       int32_t block_m) noexcept;

[[nodiscard]] int64_t moe_max_padded_tokens(int64_t m, int32_t num_experts, int32_t top_k,
                                            int32_t block_m) noexcept;

[[nodiscard]] MoeAlignScratchLayout
moe_align_scratch_layout(int64_t m, int32_t num_experts, int32_t top_k, int32_t block_m) noexcept;

[[nodiscard]] MoeAlignWorkspace
bind_moe_align_workspace(void* scratch_base, size_t scratch_bytes,
                         const MoeAlignScratchLayout& layout) noexcept;

[[nodiscard]] MoeRouterScratchLayout moe_router_scratch_layout(int64_t m,
                                                               const MoeLayerGeometry& geom,
                                                               bool fp32_logits = false) noexcept;

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

// Pre-norm + router_scale + rsqrt(hidden_size) scaling for MoeRouterPolicy::PreNormScaledSoftmax:
//   out[r, h] = bf16(rmsnorm_unweighted(residual[r, :], eps)[h] * router_scale[h] * rsqrt(H)).
[[nodiscard]] warp_status_t moe_router_prenorm_scale_bf16(const __nv_bfloat16* residual_bf16,
                                                          const void* router_scale,
                                                          MoeScaleDtype router_scale_dtype,
                                                          __nv_bfloat16* out_normed_bf16, int64_t m,
                                                          int64_t hidden_size, float eps,
                                                          cudaStream_t stream) noexcept;

// FP32-residual overload preserving full FP32 residual precision prior to router projection.
[[nodiscard]] warp_status_t
moe_router_prenorm_scale_f32(const float* x_f32, const void* router_scale,
                             MoeScaleDtype scale_dtype, __nv_bfloat16* out_bf16, int64_t m,
                             int32_t hidden_size, float eps, cudaStream_t stream) noexcept;

// FP32 full-expert softmax -> deterministic top-K (lowest expert_id tie-break) -> optional renorm
// (always applied for PreNormScaledSoftmax; controlled by norm_topk_prob for SoftmaxTopK) ->
// optional post-renorm multiplication by per_expert_scale[topk_idx].
[[nodiscard]] warp_status_t
moe_router_topk_softmax_f32(const __nv_bfloat16* logits_bf16, const void* per_expert_scale_opt,
                            MoeScaleDtype per_expert_scale_dtype, int32_t* topk_indices_out,
                            float* topk_weights_out, int64_t m, int32_t num_experts, int32_t top_k,
                            MoeRouterPolicy policy, bool norm_topk_prob,
                            cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t moe_router_topk_softmax_f32(
    const float* logits_f32, const void* per_expert_scale_opt, MoeScaleDtype per_expert_scale_dtype,
    int32_t* topk_indices_out, float* topk_weights_out, int64_t m, int32_t num_experts,
    int32_t top_k, MoeRouterPolicy policy, bool norm_topk_prob, cudaStream_t stream) noexcept;

// CUDA Graph-safe, zero-D2H histogram, deterministic block-aligned permutation, small/large M_e
// expert split, online activation counter update (hot + cold), and optional pinned CpuColdWorklist
// builder (for hybrid decode windows M = 1..16, top_k <= 8).
// Expert e is resident iff (d_expert_ptrs != nullptr) ? (d_expert_ptrs[e] != nullptr)
// : (d_expert_slot == nullptr || d_expert_slot[e] >= 0).
[[nodiscard]] warp_status_t
moe_align_and_split(const int32_t* topk_indices, const float* topk_weights,
                    const int32_t* d_expert_slot, const void* const* d_expert_ptrs,
                    uint32_t* d_online_counts, int64_t m, int32_t num_experts, int32_t top_k,
                    int64_t m_e_switch, int32_t block_m, void* scratch, size_t scratch_bytes,
                    CpuColdWorklist* d_pinned_cold_worklist, MoeAlignWorkspace* workspace_out,
                    cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
moe_align_and_split(const int32_t* topk_indices, const float* topk_weights,
                    const int32_t* d_expert_slot, uint32_t* d_online_counts, int64_t m,
                    int32_t num_experts, int32_t top_k, int64_t m_e_switch, int32_t block_m,
                    void* scratch, size_t scratch_bytes, CpuColdWorklist* d_pinned_cold_worklist,
                    MoeAlignWorkspace* workspace_out, cudaStream_t stream) noexcept;

// ---- Shared race-free deterministic MoE finalize & hybrid merge (moe_finalize.cu, sm_120) ----

// Deterministic ascending-slot FP32 weighted sum across top_k slots (zero float atomicAdd).
// Expert e is resident iff (d_expert_ptrs != nullptr) ? (d_expert_ptrs[e] != nullptr)
// : (d_expert_slot == nullptr || d_expert_slot[e] >= 0). Skips cold experts without reading
// their slot_outputs rows, and deterministically writes +0.0f when 0/top_k experts are resident.
[[nodiscard]] warp_status_t moe_weighted_finalize_f32(
    const __nv_bfloat16* slot_outputs_bf16, const int32_t* topk_indices, const float* topk_weights,
    const int32_t* d_expert_slot, const void* const* d_expert_ptrs, float* out_f32, int64_t m,
    int64_t hidden_size, int32_t num_experts, int32_t top_k, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t moe_weighted_finalize_f32(
    const float* slot_outputs_f32, const int32_t* topk_indices, const float* topk_weights,
    const int32_t* d_expert_slot, const void* const* d_expert_ptrs, float* out_f32, int64_t m,
    int64_t hidden_size, int32_t num_experts, int32_t top_k, cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
moe_weighted_finalize_bf16(const __nv_bfloat16* slot_outputs_bf16, const int32_t* topk_indices,
                           const float* topk_weights, const int32_t* d_expert_slot,
                           const void* const* d_expert_ptrs, __nv_bfloat16* out_bf16, int64_t m,
                           int64_t hidden_size, int32_t num_experts, int32_t top_k,
                           cudaStream_t stream) noexcept;

[[nodiscard]] warp_status_t
moe_weighted_finalize_bf16(const float* slot_outputs_f32, const int32_t* topk_indices,
                           const float* topk_weights, const int32_t* d_expert_slot,
                           const void* const* d_expert_ptrs, __nv_bfloat16* out_bf16, int64_t m,
                           int64_t hidden_size, int32_t num_experts, int32_t top_k,
                           cudaStream_t stream) noexcept;

// Hybrid GPU+CPU merge: out_bf16[i] = bf16(y_gpu_f32[i] + y_cpu_f32[i]).
[[nodiscard]] warp_status_t moe_merge_gpu_cpu_f32_to_bf16(const float* y_gpu_f32,
                                                          const float* y_cpu_f32,
                                                          __nv_bfloat16* out_bf16, int64_t m,
                                                          int64_t hidden_size,
                                                          cudaStream_t stream) noexcept;

#endif

} // namespace warp::kernels
