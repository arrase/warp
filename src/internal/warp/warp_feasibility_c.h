#ifndef WARP_INTERNAL_WARP_FEASIBILITY_C_H
#define WARP_INTERNAL_WARP_FEASIBILITY_C_H

#include "warp.h"

#include <stdint.h>

#ifdef __cplusplus
#define WARP_FEAS_NOEXCEPT noexcept
extern "C" {
#else
#define WARP_FEAS_NOEXCEPT
#endif

#define WARP_KV_CODEC_MASK_BF16 (1U << 0U)
#define WARP_KV_CODEC_MASK_INT8 (1U << 1U)
#define WARP_KV_CODEC_MASK_NVFP4_FWHT256 (1U << 2U)

#define WARP_SPEC_MASK_NONE 0U
#define WARP_SPEC_MASK_ENABLED (1U << 0U)
#define WARP_SPEC_MASK_SUFFIX_ONLY (1U << 1U)

#define WARP_MEDIA_SPEC_NONE 0U
#define WARP_MEDIA_SPEC_ALWAYS_RESIDENT (1U << 0U)
#define WARP_MEDIA_SPEC_HAS_AUDIO (1U << 1U)

typedef struct warp_feasibility_model_spec_t {
    uint32_t struct_size;
    uint32_t arch_id;                    /* WarpArchId discriminator; 0 if synthetic/custom */
    uint32_t pipeline_kind;              /* warp_pipeline_t */
    uint32_t kv_codec_mask;              /* Bitmask of WARP_KV_CODEC_MASK_* */
    uint32_t supported_speculative_mask; /* Bitmask of WARP_SPEC_MASK_* */
    uint32_t default_priority;           /* warp_model_priority_t */
    uint32_t native_context_tokens;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t swa_layers;
    uint32_t global_layers;
    uint32_t swa_kv_heads;
    uint32_t swa_head_dim;
    uint32_t swa_window_size;
    uint32_t swa_rotary_pairs; /* 0 = swa_head_dim / 2 */
    uint32_t global_kv_heads;
    uint32_t global_head_dim;
    uint32_t global_k_eq_v;
    uint32_t global_rotary_pairs; /* 0 = global_head_dim / 2 */
    uint32_t gdn_layers;
    uint32_t gdn_v_heads;
    uint32_t gdn_k_heads;
    uint32_t gdn_head_dim;
    uint32_t gdn_conv_kernel;
    uint32_t stateless_readout;
    uint32_t default_max_batch;
    uint64_t vram_weights_bytes;
    uint64_t vram_weights_tied_bf16_bytes;
    uint64_t pinned_embed_bytes;
    uint64_t host_ram_bytes;
    uint64_t vram_experts_bytes;
    uint32_t moe_layers;
    uint32_t moe_num_experts;
    uint64_t moe_blob_stride_bytes;
    uint64_t vram_drafter_bytes;
    uint64_t vision_bytes;
    uint32_t vision_encoder_borrow_pages;
    uint32_t media_flags; /* Bitmask of WARP_MEDIA_SPEC_* */
    uint64_t audio_bytes;
    uint32_t audio_encoder_borrow_pages;
    uint32_t embedding_dim;
    uint64_t ple_bytes;
    uint64_t ple_iouring_ram_bytes;
    uint32_t qsa_indexer_head_dim;
    uint32_t qsa_indexer_compress_ratio;
    uint64_t pinned_drafter_bytes;
    uint64_t vram_drafter_slot_bytes;
} warp_feasibility_model_spec_t;

typedef struct warp_feasibility_budget_t {
    uint32_t struct_size;
    uint32_t gpu_tier; /* warp_gpu_tier_t */
    uint32_t sm_count;
    uint32_t cpu_moe_capable;
    uint64_t vram_total_bytes;
    uint64_t vram_usable_bytes;
    uint64_t desktop_reserve_bytes;
    uint64_t va_scratch_bytes;
    uint64_t cuda_graphs_pool_bytes;
    uint64_t cublaslt_reserved_bytes;
    uint64_t cublaslt_allocated_bytes;
    uint64_t base_runtime_overhead_bytes;
    uint64_t vram_budget_for_arenas_bytes;
    uint64_t vram_occupied_by_other_models_bytes;
    uint64_t vram_reclaimable_by_parking_bytes;
    uint64_t host_pinned_budget_bytes;
    uint64_t host_pinned_used_bytes;
    uint64_t host_ram_available_bytes;
    uint64_t host_ram_used_by_models_bytes;
    uint64_t rlimit_memlock_remaining_bytes;
    uint64_t persistent_scratch_capacity_bytes;
    uint64_t persistent_scratch_used_bytes;
    uint64_t effective_host_total_bytes;
} warp_feasibility_budget_t;

/* Pure-CPU (< 1 ms, zero GPU wake-up) metadata inspection from a .warp file or model directory. */
warp_status_t
warp_feasibility_inspect_path(const char* model_path,
                              warp_feasibility_model_spec_t* out_spec) WARP_FEAS_NOEXCEPT;

/* Pure-CPU translation from warp_prober_result_t into an empty-engine feasibility budget. */
warp_status_t
warp_feasibility_budget_from_prober(const warp_prober_result_t* prober,
                                    warp_feasibility_budget_t* out_budget) WARP_FEAS_NOEXCEPT;

/* Pure-CPU no-alloc feasibility & footprint evaluation (req_cfg may be NULL for defaults). */
warp_status_t warp_feasibility_evaluate(const warp_feasibility_model_spec_t* spec,
                                        const warp_feasibility_budget_t* budget,
                                        const warp_model_config_t* req_cfg,
                                        warp_feasibility_t* out_result) WARP_FEAS_NOEXCEPT;

#undef WARP_FEAS_NOEXCEPT

#ifdef __cplusplus
}
#endif

#endif /* WARP_INTERNAL_WARP_FEASIBILITY_C_H */
