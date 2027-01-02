#ifndef WARP_H
#define WARP_H

#include <stdint.h>

#ifdef __cplusplus
#define WARP_INTERNAL_NOEXCEPT noexcept
extern "C" {
#else
#define WARP_INTERNAL_NOEXCEPT
#endif

#define WARP_PROBER_FLAG_NONE 0U
#define WARP_PROBER_FLAG_SKIP_BENCHMARKS (1U << 0U)

#define WARP_PROBER_MAX_WORKERS 256U
#define WARP_PROBER_NAME_BUF_SIZE 128U
#define WARP_PROBER_PCI_BUS_ID_SIZE 32U
#define WARP_PROBER_VERSION_BUF_SIZE 64U

#define WARP_MODEL_ID_MAX_LEN 128U
#define WARP_MAX_TOP_LOGPROBS 20U
#define WARP_EVENT_SIZE_BYTES 64U
#define WARP_CLASSIFY_PAYLOAD_MAGIC 0x57434C53U
#define WARP_MEDIA_PAYLOAD_MAGIC 0x574D4544U
#define WARP_EMBED_PAYLOAD_MAGIC 0x57454D42U

#define WARP_ENGINE_FLAG_NONE 0U
#define WARP_ENGINE_FLAG_ENABLE_GREEN_CTX (1U << 0U)

#define WARP_MODEL_FLAG_NONE 0U
#define WARP_MODEL_FLAG_DRY_RUN (1U << 0U)
#define WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE (1U << 1U)
#define WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS (1U << 2U)
#define WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD (1U << 3U)

#define WARP_REQ_FLAG_NONE 0U
#define WARP_REQ_FLAG_ENABLE_THINKING (1U << 0U)
#define WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT (1U << 1U)
#define WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT (1U << 2U)
#define WARP_REQ_FLAG_USE_PREFIX_CACHE (1U << 3U)
#define WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER (1U << 4U)
#define WARP_REQ_FLAG_MULTIMODAL_PAYLOAD (1U << 5U)

#define WARP_EVENT_FLAG_NONE 0U
#define WARP_EVENT_FLAG_FINISHED (1U << 0U)
#define WARP_EVENT_FLAG_FORCED (1U << 1U)
#define WARP_EVENT_FLAG_GRAMMAR_MUTATED (1U << 2U)

typedef enum warp_status_t {
    WARP_OK = 0,
    WARP_ERR_INVALID_ARG = 1,
    WARP_ERR_STRUCT_SIZE = 2,
    WARP_ERR_CUDA = 3,
    WARP_ERR_UNSUPPORTED_GPU = 4,
    WARP_ERR_OUT_OF_MEMORY = 5,
    WARP_REFUSED_CAPACITY = 6,
    WARP_ERR_INTERNAL = 7,
    WARP_ERR_NOT_FOUND = 8,
    WARP_ERR_UNSUPPORTED = 9,
    WARP_ERR_CANCELLED = 10,
    WARP_ERR_GRAMMAR = 11,
    WARP_ERR_BUSY = 12,
    WARP_ERR_IO = 13,
    WARP_ERR_FORMAT = 14,
    WARP_ERR_INVALID_HANDLE = 15
} warp_status_t;

typedef enum warp_gpu_tier_t {
    WARP_TIER_UNKNOWN = 0,
    WARP_TIER_16G = 1,
    WARP_TIER_24G = 2,
    WARP_TIER_32G = 3,
    WARP_TIER_48G = 4,
    WARP_TIER_96G = 5
} warp_gpu_tier_t;

typedef enum warp_profile_t {
    WARP_PROFILE_HYBRID_ELASTIC = 0,
    WARP_PROFILE_FULL_RESIDENT = 1
} warp_profile_t;

typedef enum warp_cpu_isa_t {
    WARP_CPU_ISA_SSE2 = 0,
    WARP_CPU_ISA_AVX2 = 1,
    WARP_CPU_ISA_AVX2_VNNI = 2
} warp_cpu_isa_t;

typedef enum warp_pipeline_t { WARP_PIPELINE_A = 0, WARP_PIPELINE_B = 1 } warp_pipeline_t;

typedef enum warp_residency_t {
    WARP_RESIDENCY_UNLOADED = 0,
    WARP_RESIDENCY_VRAM_ACTIVE = 1,
    WARP_RESIDENCY_RAM_PARKED = 2
} warp_residency_t;

typedef enum warp_kv_codec_t {
    WARP_KV_CODEC_AUTO = 0,
    WARP_KV_CODEC_BF16 = 1,
    WARP_KV_CODEC_INT8 = 2,
    WARP_KV_CODEC_NVFP4_FWHT256 = 3
} warp_kv_codec_t;

typedef enum warp_speculative_mode_t {
    WARP_SPECULATIVE_AUTO = 0,
    WARP_SPECULATIVE_ENABLED = 1,
    WARP_SPECULATIVE_SUFFIX_ONLY = 2,
    WARP_SPECULATIVE_DISABLED = 3
} warp_speculative_mode_t;

typedef enum warp_vision_mode_t {
    WARP_VISION_MODE_AUTO = 0,
    WARP_VISION_MODE_VRAM = 1,
    WARP_VISION_MODE_ENCODER_REGION = 2,
    WARP_VISION_MODE_DISABLED = 3
} warp_vision_mode_t;

typedef enum warp_audio_mode_t {
    WARP_AUDIO_MODE_AUTO = 0,
    WARP_AUDIO_MODE_VRAM = 1,
    WARP_AUDIO_MODE_ENCODER_REGION = 2,
    WARP_AUDIO_MODE_DISABLED = 3
} warp_audio_mode_t;

typedef enum warp_ple_placement_t {
    WARP_PLE_PLACEMENT_AUTO = 0,
    WARP_PLE_PLACEMENT_NVME_IOURING,
    WARP_PLE_PLACEMENT_HOST_RAM
} warp_ple_placement_t;

typedef enum warp_media_kind_t {
    WARP_MEDIA_IMAGE_RGB8 = 1,
    WARP_MEDIA_AUDIO_PCM16K = 2,
    WARP_MEDIA_AUDIO_MEL128 = 3
} warp_media_kind_t;

typedef enum warp_model_priority_t {
    WARP_MODEL_PRIORITY_AUTO = 0,
    WARP_MODEL_PRIORITY_P0_ULTRA = 1,
    WARP_MODEL_PRIORITY_P0_SYSTEM1 = 2,
    WARP_MODEL_PRIORITY_P1 = 3,
    WARP_MODEL_PRIORITY_P2 = 4
} warp_model_priority_t;

typedef enum warp_target_residency_t {
    WARP_TARGET_RESIDENCY_AUTO = 0,
    WARP_TARGET_RESIDENCY_VRAM_ACTIVE = 1,
    WARP_TARGET_RESIDENCY_RAM_PARKED = 2,
    WARP_TARGET_RESIDENCY_UNLOADED = 3
} warp_target_residency_t;

typedef enum warp_infeasible_reason_t {
    WARP_INFEASIBLE_NONE = 0,
    WARP_INFEASIBLE_VRAM_BUDGET = 1,
    WARP_INFEASIBLE_HOST_PINNED_BUDGET = 2,
    WARP_INFEASIBLE_HOST_RAM_BUDGET = 3,
    WARP_INFEASIBLE_PERSISTENT_SCRATCH = 4,
    WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC = 5,
    WARP_INFEASIBLE_UNSUPPORTED_SPECULATIVE = 6,
    WARP_INFEASIBLE_CONTEXT_EXCEEDS_NATIVE = 7,
    WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE = 8,
    WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE = 9,
    WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT = 10
} warp_infeasible_reason_t;

typedef enum warp_task_kind_t {
    WARP_TASK_GENERATE = 0,
    WARP_TASK_SCORE_FORCED = 1,
    WARP_TASK_CLASSIFY = 2,
    WARP_TASK_EMBED = 3
} warp_task_kind_t;

typedef enum warp_classify_mode_t {
    WARP_CLASSIFY_MODE_SEPARATE = 0,
    WARP_CLASSIFY_MODE_ISOLATED = 1
} warp_classify_mode_t;

typedef enum warp_priority_t {
    WARP_PRIORITY_P0_ULTRA = 0,
    WARP_PRIORITY_P0_SYSTEM1 = 1,
    WARP_PRIORITY_P1 = 2,
    WARP_PRIORITY_P2 = 3
} warp_priority_t;

typedef enum warp_reasoning_effort_t {
    WARP_REASONING_EFFORT_NONE = 0,
    WARP_REASONING_EFFORT_LOW = 1,
    WARP_REASONING_EFFORT_MEDIUM = 2,
    WARP_REASONING_EFFORT_HIGH = 3,
    WARP_REASONING_EFFORT_XHIGH = 4
} warp_reasoning_effort_t;

typedef enum warp_reasoning_phase_t {
    WARP_PHASE_IDLE = 0,
    WARP_PHASE_THOUGHT = 1,
    WARP_PHASE_WAITING_UTF8 = 2,
    WARP_PHASE_SOFT_STOP = 3,
    WARP_PHASE_FORCING = 4,
    WARP_PHASE_ANSWER = 5
} warp_reasoning_phase_t;

typedef enum warp_event_kind_t {
    WARP_EVENT_TOKEN = 0,
    WARP_EVENT_SCORE_CHUNK = 1,
    WARP_EVENT_COMPLETE = 2,
    WARP_EVENT_ERROR = 3,
    WARP_EVENT_CLASSIFY = 4,
    WARP_EVENT_EMBED = 5
} warp_event_kind_t;

typedef enum warp_finish_reason_t {
    WARP_FINISH_NONE = 0,
    WARP_FINISH_STOP = 1,
    WARP_FINISH_LENGTH = 2,
    WARP_FINISH_CANCELLED = 3,
    WARP_FINISH_GRAMMAR_STOP = 4,
    WARP_FINISH_ERROR = 5
} warp_finish_reason_t;

typedef enum warp_slab_kind_t {
    WARP_SLAB_NONE = 0,
    WARP_SLAB_TOP_LOGPROBS = 1,
    WARP_SLAB_SCORE_CHUNK = 2,
    WARP_SLAB_CLASSIFY = 3,
    WARP_SLAB_EMBED = 4
} warp_slab_kind_t;

typedef struct warp_engine_t warp_engine_t;

typedef struct warp_prober_options_t {
    uint32_t struct_size;
    int32_t device_index;
    uint64_t desktop_reserve_bytes;
    uint32_t flags;
    uint32_t reserved;
} warp_prober_options_t;

typedef struct warp_prober_result_t {
    uint32_t struct_size;
    int32_t device_index;
    char gpu_name[WARP_PROBER_NAME_BUF_SIZE];
    char gpu_slug[WARP_PROBER_NAME_BUF_SIZE];
    char pci_bus_id[WARP_PROBER_PCI_BUS_ID_SIZE];
    char cuda_version[WARP_PROBER_VERSION_BUF_SIZE];
    char driver_version[WARP_PROBER_VERSION_BUF_SIZE];
    char cpu_model[WARP_PROBER_NAME_BUF_SIZE];
    uint32_t compute_major;
    uint32_t compute_minor;
    uint32_t sm_count;
    uint32_t is_geforce;
    uint32_t is_desktop;
    uint32_t nvml_available;
    int32_t gpu_numa_node;
    uint32_t numa_node_count;
    uint32_t sm_clock_rated_mhz; /* cudaDevAttrClockRate / 1000 (telemetry only) */
    uint32_t sm_clock_mhz;       /* sustained SM clock under tensor-core load (0 if skipped) */
    uint32_t nvml_max_sm_clock_mhz;
    uint32_t nvml_active_sm_clock_mhz;
    uint32_t pcie_curr_gen;
    uint32_t pcie_curr_width;
    uint32_t pcie_max_gen;
    uint32_t pcie_max_width;
    uint32_t tier;
    uint32_t tier_default_profile;
    uint32_t cpu_moe_capable;
    uint32_t green_ctx_enabled;
    uint32_t green_ctx_p0_sms;
    uint32_t green_ctx_backfill_sms;
    uint32_t p2_quantum_us;
    uint32_t benchmarks_skipped;
    uint32_t cpu_isa;
    uint32_t cpu_physical_cores;
    uint32_t cpu_p_cores;
    uint32_t cpu_e_cores;
    uint32_t cpu_worker_count;
    uint32_t cpu_is_hybrid;
    uint32_t cma_nohugepage_required;
    uint32_t cgroup_limited;
    uint64_t l2_cache_bytes;
    uint64_t vram_total_bytes;
    uint64_t vram_free_bytes;
    uint64_t vram_usable_bytes;
    uint64_t desktop_reserve_bytes;
    uint64_t va_scratch_bytes;
    uint64_t cuda_graphs_pool_bytes;
    uint64_t cublaslt_workspaces_bytes;
    uint64_t base_runtime_overhead_bytes;
    uint64_t vram_budget_for_arenas_bytes;
    uint64_t cpu_llc_bytes;
    uint64_t host_mem_total_bytes;
    uint64_t host_mem_available_bytes;
    uint64_t cma_total_bytes;
    uint64_t cma_free_bytes;
    uint64_t cgroup_limit_bytes;
    uint64_t cgroup_current_bytes;
    uint64_t cgroup_inactive_file_bytes;
    uint64_t cgroup_available_bytes;
    uint64_t effective_host_total_bytes;
    uint64_t effective_host_avail_bytes;
    uint64_t os_ram_reserve_bytes;
    uint64_t max_pinned_ram_budget_bytes;
    uint64_t rlimit_memlock_bytes;
    uint64_t vm_lck_bytes;
    uint64_t rlimit_memlock_remaining_bytes;
    uint64_t max_mlock_budget_bytes;
    double gddr7_bw_gbs;
    double ddr_bw_gbs;
    double pcie_h2d_gbs;
    double pcie_d2h_gbs;
    double bf16_tflops;
    double fp8_tflops;
    double int8_tops;
    double nvfp4_tflops;
    double probe_duration_ms;
    uint32_t worker_cpu_ids[WARP_PROBER_MAX_WORKERS];
} warp_prober_result_t;

typedef struct warp_engine_options_t {
    uint32_t struct_size;
    int32_t device_index;
    uint32_t flags;
    uint32_t spsc_ring_capacity;
    uint64_t staging_pool_bytes;
    uint64_t desktop_reserve_bytes;
    const warp_prober_result_t* preprobed_result;
    uint32_t reserved0;
    uint32_t reserved1;
} warp_engine_options_t;

typedef struct warp_feasibility_t {
    uint32_t feasible;
    uint32_t infeasible_reason; /* warp_infeasible_reason_t */
    uint32_t max_achievable_context_tokens;
    uint32_t recommended_context_tokens;
    uint32_t recommended_max_batch;
    uint32_t recommended_kv_codec;  /* warp_kv_codec_t */
    uint32_t recommended_profile;   /* warp_profile_t */
    uint32_t recommended_residency; /* warp_residency_t */
    uint32_t models_to_park_count;
    uint32_t reserved;
    uint64_t vram_weights_bytes;
    uint64_t vram_kv_budget_bytes;
    uint64_t vram_gdn_bytes;
    uint64_t vram_runtime_overhead_bytes;
    uint64_t vram_mmu_overhead_bytes;
    uint64_t vram_total_required_bytes;
    uint64_t vram_available_bytes;
    uint64_t vram_deficit_bytes;
    uint64_t pinned_ram_bytes;
    uint64_t pinned_driver_ram_overhead_bytes;
    uint64_t host_mlocked_bytes;
    uint64_t host_ram_bytes;
    uint64_t ram_deficit_bytes;
    uint64_t vram_moe_budget_bytes;
    uint64_t vram_vision_bytes;
    uint64_t pinned_vision_bytes;
    uint32_t recommended_vision_mode; /* warp_vision_mode_t */
    uint32_t recommended_audio_mode;  /* warp_audio_mode_t */
    uint64_t vram_audio_bytes;
    uint64_t pinned_audio_bytes;
    uint32_t recommended_ple_placement; /* warp_ple_placement_t */
    uint32_t reserved_ple;
    uint64_t host_ple_bytes;
    uint64_t vram_gdn_slot_bytes;
    uint64_t pinned_drafter_bytes;
    uint64_t vram_drafter_slot_bytes;
} warp_feasibility_t;

typedef struct warp_model_config_t {
    uint32_t struct_size;
    uint32_t flags;
    const char* model_id;
    const char* model_path; /* Nullable when reconfiguring an already-loaded model_id. */
    uint32_t max_batch;
    uint32_t max_context_tokens;
    uint32_t max_chunk_tokens;
    uint32_t eval_lm_head_micro_batch;
    uint32_t target_residency;      /* warp_target_residency_t; 0 = AUTO */
    uint32_t kv_codec;              /* warp_kv_codec_t; 0 = AUTO */
    uint32_t speculative;           /* warp_speculative_mode_t; 0 = AUTO */
    uint32_t priority;              /* warp_model_priority_t; 0 = AUTO */
    uint64_t moe_vram_budget_bytes; /* 0 = AUTO */
    uint32_t vision_mode;           /* warp_vision_mode_t; 0 = AUTO */
    uint32_t audio_mode;            /* warp_audio_mode_t; 0 = AUTO */
    uint32_t ple_placement;         /* warp_ple_placement_t; 0 = AUTO */
    uint32_t reserved_ple;
} warp_model_config_t;

typedef struct warp_model_load_result_t {
    uint32_t struct_size;
    uint32_t residency;   /* warp_residency_t */
    uint32_t profile;     /* warp_profile_t */
    uint32_t kv_codec;    /* warp_kv_codec_t */
    uint32_t speculative; /* warp_speculative_mode_t */
    uint32_t priority;    /* warp_model_priority_t */
    uint32_t max_context_tokens;
    uint32_t max_batch;
    uint32_t feasible;
    uint32_t reserved;
    uint64_t vram_weights_bytes;
    uint64_t vram_kv_budget_bytes;
    uint64_t pinned_ram_bytes;
    warp_feasibility_t feasibility;
    uint32_t vision_mode; /* warp_vision_mode_t */
    uint32_t audio_mode;  /* warp_audio_mode_t */
    uint64_t vram_vision_bytes;
    uint64_t pinned_vision_bytes;
    uint64_t vram_audio_bytes;
    uint64_t pinned_audio_bytes;
    uint32_t ple_placement; /* warp_ple_placement_t */
    uint32_t reserved_ple;
    uint64_t host_ple_bytes;
} warp_model_load_result_t;

typedef struct warp_model_info_t {
    uint32_t struct_size;
    uint32_t residency;
    char model_id[WARP_MODEL_ID_MAX_LEN];
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t max_context_tokens;
    uint32_t max_batch;
    uint32_t max_chunk_tokens;
    uint32_t uses_mxfp8_lm_head;
    uint32_t in_flight_requests;
    uint32_t active_flags;
    uint32_t kv_codec;    /* warp_kv_codec_t */
    uint32_t speculative; /* warp_speculative_mode_t */
    uint32_t priority;    /* warp_model_priority_t */
    uint32_t profile;     /* warp_profile_t */
    uint32_t prefix_cache_enabled;
    uint32_t cuda_graphs_enabled;
    uint32_t is_mlocked;
    uint64_t vram_weights_bytes;
    uint64_t vram_kv_bytes;
    uint64_t vram_kv_budget_bytes;
    uint64_t vram_gdn_bytes;
    uint64_t vram_graphs_bytes;
    uint64_t vram_mmu_overhead_bytes;
    uint64_t pinned_ram_bytes;
    uint64_t pinned_driver_ram_overhead_bytes;
    uint64_t active_weight_bytes_per_token;
    uint64_t kv_bytes_per_token_per_seq;
    uint64_t swa_active_kv_bytes_per_seq;
    uint64_t host_mlocked_bytes;
    uint64_t host_parked_bytes;
    uint64_t vram_moe_bytes;
    uint32_t moe_hot_experts;
    uint32_t moe_total_experts;
    uint32_t vision_mode; /* warp_vision_mode_t */
    uint32_t has_vision;
    uint64_t vram_vision_bytes;
    uint64_t pinned_vision_bytes;
    uint32_t has_audio;
    uint32_t audio_mode; /* warp_audio_mode_t */
    uint64_t vram_audio_bytes;
    uint64_t pinned_audio_bytes;
    uint32_t pipeline; /* warp_pipeline_t */
    uint32_t embedding_dim;
    uint32_t ple_placement; /* warp_ple_placement_t */
    uint32_t has_ple;
    uint64_t host_ple_bytes;
} warp_model_info_t;

typedef struct warp_staging_lease_t {
    uint32_t struct_size;
    uint32_t reserved;
    uint64_t handle;
    void* data;
    uint64_t capacity_bytes;
} warp_staging_lease_t;

typedef struct warp_logit_bias_t {
    int32_t token_id;
    float bias;
} warp_logit_bias_t;

typedef struct warp_top_logprob_t {
    int32_t token_id;
    float logprob;
} warp_top_logprob_t;

typedef struct warp_score_entry_t {
    float target_logprob;
    int32_t argmax_id;
} warp_score_entry_t;

typedef struct warp_classify_payload_header_t {
    uint32_t struct_size;
    uint32_t magic;
    uint32_t mode; /* Classification mode enum value. */
    uint32_t total_tokens;
    uint32_t num_questions;
    uint32_t num_seqs_or_units;       /* Sequence count (separate) or unit count (isolated). */
    uint32_t num_segments;            /* Total segments (isolated) or zero (separate). */
    uint32_t tokens_byte_offset;      /* Byte offset to packed 32-bit token IDs. */
    uint32_t seq_offsets_byte_offset; /* Byte offset to cumulative sequence or unit offsets. */
    uint32_t seg_lengths_byte_offset; /* Byte offset to segment lengths (isolated) or zero. */
    uint32_t markers_byte_offset;     /* Byte offset to 32-bit question marker positions. */
    uint32_t reserved;
} warp_classify_payload_header_t;

typedef struct warp_media_payload_header_t {
    uint32_t struct_size;
    uint32_t magic; /* WARP_MEDIA_PAYLOAD_MAGIC */
    uint32_t token_count;
    uint32_t item_count;
    uint32_t tokens_byte_offset; /* 4-byte aligned int32_t[token_count] */
    uint32_t items_byte_offset;  /* 8-byte aligned warp_media_item_desc_t[item_count] */
    uint64_t total_payload_bytes;
} warp_media_payload_header_t;

typedef struct warp_media_item_desc_t {
    uint32_t kind;         /* warp_media_kind_t */
    uint32_t token_offset; /* First media placeholder index in prompt_tokens. */
    uint32_t token_count;  /* Soft token count (excluding causal begin/end markers). */
    uint32_t dim0;         /* IMAGE_RGB8: height; AUDIO_PCM16K: samples; AUDIO_MEL128: frames. */
    uint32_t dim1;         /* IMAGE_RGB8: width; AUDIO_PCM16K: 1; AUDIO_MEL128: 128. */
    uint32_t dim2;         /* IMAGE_RGB8: 3; AUDIO_PCM16K / AUDIO_MEL128: 4 (sizeof(float)). */
    uint64_t byte_offset;  /* 64-byte aligned offset into staging lease. */
    uint64_t byte_length;  /* dim0 * dim1 * dim2 bytes. */
    uint64_t content_hash_lo;
    uint64_t content_hash_hi;
} warp_media_item_desc_t;

typedef struct warp_embed_payload_header_t {
    uint32_t struct_size;
    uint32_t magic; /* WARP_EMBED_PAYLOAD_MAGIC */
    uint32_t batch_size;
    uint32_t total_tokens;
    uint32_t item_count;
    uint32_t tokens_byte_offset;           /* 4 B aligned int32_t[total_tokens] */
    uint32_t seq_offsets_byte_offset;      /* 4 B aligned uint32_t[batch_size + 1] */
    uint32_t items_byte_offset;            /* 8 B aligned warp_media_item_desc_t[item_count] */
    uint32_t item_seq_indices_byte_offset; /* 4 B aligned uint32_t[item_count] (0 if none) */
    uint32_t reserved;
    uint64_t total_payload_bytes;
} warp_embed_payload_header_t;

typedef struct warp_request_t {
    uint32_t struct_size;
    uint32_t task_kind;
    uint64_t request_id;
    const char* model_id;
    const int32_t* prompt_tokens;
    const warp_logit_bias_t* logit_biases;
    void* grammar_matcher;
    uint64_t staging_lease_handle;
    uint64_t seed;
    uint32_t prompt_token_count;
    uint32_t logit_bias_count;
    uint32_t max_new_tokens;
    uint32_t priority;
    uint32_t flags;
    uint32_t top_logprobs;
    float temperature;
    int32_t top_k;
    float top_p;
    float min_p;
    uint32_t reasoning_effort;
    int32_t reasoning_budget_tokens;
    int32_t answer_room;
    int32_t soft_stop_tokens;
    int32_t thinking_loop_tokens;
    uint32_t score_chunk_size;
    uint32_t score_lm_head_micro_batch;
    uint32_t
        embed_dimensions; /* 0 uses model default (768); supported MRL dims: 128, 256, 512, or 768. */
} warp_request_t;

typedef struct __attribute__((aligned(64))) warp_event_t {
    uint64_t request_id;
    uint64_t output_slab_handle;
    const void* output_slab_data;
    uint64_t timestamp_ns;
    int32_t token_id;
    float logprob;
    uint32_t step_index;
    uint32_t output_slab_bytes;
    uint32_t status;
    uint32_t aux_u32;
    uint16_t flags;
    uint16_t top_logprobs_count;
    uint8_t event_kind;
    uint8_t output_slab_kind;
    uint8_t reasoning_phase;
    uint8_t finish_reason;
} warp_event_t;

typedef struct warp_engine_metrics_t {
    uint32_t struct_size;
    uint32_t reserved;
    uint64_t decode_steps;
    uint64_t graph_launches;
    uint64_t eager_decode_launches;
    uint64_t captured_graph_count;
    uint64_t prefix_cache_hits;
    uint64_t prefix_cache_hit_tokens;
    uint64_t prefix_cache_misses;
    uint64_t kv_swa_live_blocks;
    uint64_t kv_global_live_blocks;
    uint64_t vram_weights_bytes;
    uint64_t vram_kv_bytes;
    uint64_t pinned_ram_current_bytes;
    uint64_t pinned_ram_peak_bytes;
    uint64_t staging_leases_live;
    uint64_t output_slabs_live;
    uint64_t spsc_occupancy;
    uint64_t spsc_backpressure_stalls;
    uint64_t eventfd_writes_total;
    uint64_t llg_validate_count;
    uint64_t llg_validate_p50_ns;
    uint64_t llg_mask_count;
    uint64_t llg_reject_count;
    uint64_t llg_ff_tokens_total;
    uint64_t host_mlocked_current_bytes;
    uint64_t host_mlocked_peak_bytes;
    uint64_t vram_scratch_bytes;
    uint64_t vram_cuda_graphs_reserved_bytes;
    uint64_t vram_cublaslt_workspace_bytes;
    uint64_t vram_cublaslt_reserved_bytes;
    uint64_t vram_mmu_overhead_bytes;
    uint64_t pinned_driver_ram_overhead_bytes;
    uint64_t vram_reservoir_used_bytes;
    uint64_t vram_reservoir_free_bytes;
    uint64_t host_parked_current_bytes;
    uint64_t host_parked_peak_bytes;
    uint64_t refused_capacity_total;
    uint64_t vram_moe_bytes;
    uint64_t spec_draft_tokens_total;
    uint64_t spec_accepted_tokens_total;
    uint64_t spec_verify_steps_total;
    uint64_t spec_suffix_hits_total;
    uint64_t spec_drafter_time_us;
    uint64_t moe_gpu_time_us;
    uint64_t moe_cpu_time_us;
    uint64_t moe_cold_experts_total;
    uint64_t vision_images_total;
    uint64_t vision_encode_time_us;
    uint64_t encoder_borrow_count;
    uint64_t encoder_borrow_time_us;
    uint64_t audio_clips_total;
    uint64_t audio_encode_time_us;
    uint64_t embed_requests_total;
    uint64_t embed_items_total;
    uint64_t embed_graph_launches;
    uint64_t embed_eager_launches;
    uint64_t pipe_a_preempt_yields_total;
    uint64_t green_ctx_active;
    uint64_t green_ctx_p0_sms;
    uint64_t green_ctx_backfill_sms;
    uint64_t gdn_snapshots_evacuated_total;
    uint64_t gdn_snapshots_restored_total;
    uint64_t gdn_snapshots_live;
    uint64_t gdn_snapshots_evicted_total;
    uint64_t gdn_snapshots_pinned_bytes;
} warp_engine_metrics_t;

warp_status_t warp_prober_run(const warp_prober_options_t* opts,
                              warp_prober_result_t* out) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_engine_create(const warp_engine_options_t* opts,
                                 warp_engine_t** out_engine) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_engine_destroy(warp_engine_t* engine) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_engine_event_fd(warp_engine_t* engine, warp_pipeline_t pipeline,
                                   int* out_fd) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_model_load(warp_engine_t* engine, const warp_model_config_t* cfg,
                              warp_model_load_result_t* out_result) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_model_set_residency(warp_engine_t* engine, const char* model_id,
                                       warp_residency_t target_residency) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_models_query(warp_engine_t* engine, warp_model_info_t* out_models,
                                uint32_t capacity, uint32_t* out_count) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_staging_acquire(warp_engine_t* engine, uint64_t size_bytes,
                                   warp_staging_lease_t* out_lease) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_staging_release(warp_engine_t* engine,
                                   uint64_t lease_handle) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_submit(warp_engine_t* engine, const warp_request_t* req) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_drain_events(warp_engine_t* engine, warp_pipeline_t pipeline,
                                warp_event_t* out_events, uint32_t capacity,
                                uint32_t* out_count) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_output_release(warp_engine_t* engine,
                                  uint64_t slab_handle) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_cancel(warp_engine_t* engine, uint64_t request_id) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_answer_now(warp_engine_t* engine, uint64_t request_id) WARP_INTERNAL_NOEXCEPT;

const char* warp_status_message(warp_status_t status) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_engine_metrics(warp_engine_t* engine,
                                  warp_engine_metrics_t* out_metrics) WARP_INTERNAL_NOEXCEPT;

warp_status_t warp_cache_clear(warp_engine_t* engine, const char* model_id) WARP_INTERNAL_NOEXCEPT;

#undef WARP_INTERNAL_NOEXCEPT

#ifdef __cplusplus
}
#endif

#endif /* WARP_H */
