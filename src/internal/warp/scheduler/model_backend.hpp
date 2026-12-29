#pragma once

#include "warp.h"
#include "warp/attn/attn_types.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/sampling/sampling_types.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/speculative/neural_drafter.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/vmm_green_ctx.hpp"
#include "warp/warp_vocab.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_runtime_api.h>
#endif

namespace warp::gdn {
class GdnStatePool;
} // namespace warp::gdn

namespace warp::scheduler {

// Optional debug trace hooks for stage-by-stage numerical verification (nullptr in production).
struct RunnerTraceHooks {
    std::function<void(const float* d_res, int64_t rows)> on_embed;
    std::function<void(int layer_idx, const float* d_res, int64_t rows)> on_layer_out;
    std::function<void(const float* d_logits, int64_t rows)> on_lm_head_logits;
};

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

struct EncodedMediaScatter {
    int32_t token_offset = 0;     // absolute prompt token offset
    int32_t token_count = 0;      // N_i encoded tokens
    size_t embed_row_offset = 0U; // row offset inside backend's encoded media buffer
};

struct LayerRangeSpec {
    int layer_begin = 0;
    int layer_end = -1; // -1 = all transformer layers
    bool run_embed = true;
    bool run_final_norm = true;
};

struct PrefillRunArgs {
    const int32_t* d_token_ids = nullptr;
    const int32_t* d_positions = nullptr;
    const int32_t* d_row_to_seq = nullptr;
    const uint32_t* d_swa_block_tables = nullptr;
    const uint32_t* d_global_block_tables = nullptr;
    int max_swa_blocks_per_seq = 0;
    int max_global_blocks_per_seq = 0;
    int swa_layer_stride_entries = 0;
    int global_layer_stride_entries = 0;
    int seq_id = 0;
    int q_offset = 0;
    int chunk_len = 0;
    int kv_len_after = 0;
    float* d_residual_out_optional = nullptr;
    const RunnerTraceHooks* trace_hooks = nullptr;
    uint64_t request_id = 0ULL;
    std::span<const attn::AttnBidirSpan> bidir_spans;
    LayerRangeSpec layer_range{};
    const int32_t* d_positions_3d = nullptr;
    int32_t mrope_position_delta = 0;
    bool mutate_state = true;
};

struct DecodeRunArgs {
    const int32_t* d_token_ids = nullptr;
    const int32_t* d_positions = nullptr;
    const int32_t* d_kv_lens = nullptr;
    const int32_t* d_row_to_seq = nullptr;
    const uint32_t* d_swa_block_tables = nullptr;
    const uint32_t* d_global_block_tables = nullptr;
    int max_swa_blocks_per_seq = 0;
    int max_global_blocks_per_seq = 0;
    int swa_layer_stride_entries = 0;
    int global_layer_stride_entries = 0;
    int total_rows = 0;
    int max_kv_len = 0;
    uint16_t* d_final_norm_out_optional = nullptr;
    const RunnerTraceHooks* trace_hooks = nullptr;
    LayerRangeSpec layer_range{};
    bool mutate_state = true;
    bool is_speculative_verify = false;
};

struct SlotCommitDesc {
    size_t slot_idx = 0U;
    uint64_t request_id = 0ULL;
    int committed_tokens = 0;
    int kv_len_after = 0;
    bool is_speculative = false;
    bool slot_released = false;
};

struct TargetFrozenKvViews {
    const uint16_t* d_embed_table = nullptr;
    float embed_scale = 1.0F;
    int vocab_size = 0;
    int hidden_size = 0;
    int last_swa_group_idx = -1;
    int last_global_group_idx = -1;
    const uint16_t* d_last_global_k_norm_w = nullptr;
    warp::kernels::RopeTab swa_rope_tab{};
    warp::kernels::RopeTab global_rope_tab{};
};

struct BackendMemoryStats {
    uint64_t persistent_scratch_bytes = 0ULL;
    uint64_t vram_moe_bytes = 0ULL;
    uint64_t vram_drafter_bytes = 0ULL;
    uint64_t vram_vision_bytes = 0ULL;
    uint64_t pinned_vision_bytes = 0ULL;
    uint32_t moe_hot_experts = 0U;
    uint32_t moe_total_experts = 0U;
    uint64_t vram_gdn_bytes = 0ULL;
    uint64_t pinned_gdn_snapshot_bytes = 0ULL;
    uint64_t host_ple_bytes = 0ULL;
};

struct BackendAttnGeometry {
    const attn::AttnLayerConfig* swa_attn_config = nullptr;
    const attn::AttnLayerConfig* global_attn_config = nullptr;
    int num_swa_layers = 0;
    int num_global_layers = 0;
    int num_transformer_layers = 0;
    int lm_head_vocab_slices = 1;
    float final_logit_softcap = 0.0F;
    bool supports_full_resident_graphs = false;
    int global_block_tokens_override = 0;
    bool has_recurrent_state = false;
};

struct BackendMediaInfo {
    MediaCapabilities capabilities{};
    std::array<std::pair<int32_t, int32_t>, 2U> ignored_token_ranges{};
    size_t ignored_token_range_count = 0U;
};

struct BackendRuntimeRefs {
    KvArena* swa_kv_arena = nullptr;
    KvArena* global_kv_arena = nullptr;
    ScratchArena* scratch_arena = nullptr;
    PhysicalPageReservoir* reservoir = nullptr;
    StreamQuiescer* quiescer = nullptr;
    CudaGraphsPoolBudget* graphs_budget = nullptr;
    const warp_prober_result_t* prober_result = nullptr;
    GreenCtxPartition* green_ctx_partition = nullptr;
    std::atomic<uint32_t>* pipe_b_pending = nullptr;
    std::atomic<uint64_t>* pipe_a_preempt_yields = nullptr;
    std::atomic<bool>* safe_point_pending = nullptr;
    std::mutex* yield_mu = nullptr;
    std::condition_variable* yield_cv = nullptr;
    std::atomic<uint32_t>* pipe_b_active_models = nullptr;
};

struct BackendOutputBuffers {
    float* d_decode_logits = nullptr;
    uint16_t* d_prefill_norm = nullptr;
    int max_logits_rows = 0;
};

// Model-agnostic Pipe A execution backend consumed by SchedulerPipeA.
class PipeAModelBackend {
  public:
    virtual ~PipeAModelBackend() = default;

    PipeAModelBackend(const PipeAModelBackend&) = delete;
    PipeAModelBackend& operator=(const PipeAModelBackend&) = delete;
    PipeAModelBackend(PipeAModelBackend&&) = delete;
    PipeAModelBackend& operator=(PipeAModelBackend&&) = delete;

    [[nodiscard]] virtual const EngineModelInfo& model_info() const noexcept = 0;
    [[nodiscard]] virtual const sampling::ReasoningDialect& dialect() const noexcept = 0;
    [[nodiscard]] virtual const WarpVocabTable& vocab_table() const noexcept = 0;
    [[nodiscard]] virtual BackendAttnGeometry attn_geometry() const noexcept = 0;
    [[nodiscard]] virtual BackendRuntimeRefs runtime_refs() noexcept = 0;
    [[nodiscard]] virtual BackendOutputBuffers output_buffers() noexcept = 0;

    [[nodiscard]] virtual warp_status_t prepare_for_capture(int max_decode_rows, int max_kv_len,
                                                            cudaStream_t stream) = 0;

    [[nodiscard]] virtual warp_status_t forward_prefill_chunk(const PrefillRunArgs& args,
                                                              uint16_t* d_final_norm_bf16_out,
                                                              bool compute_all_norm_rows,
                                                              cudaStream_t stream) = 0;

    [[nodiscard]] virtual warp_status_t
    forward_decode_batch(const DecodeRunArgs& args, float* d_logits_out, cudaStream_t stream) = 0;

    [[nodiscard]] virtual warp_status_t forward_lm_head_rows(const uint16_t* d_norm_bf16,
                                                             int64_t rows, float* d_logits_f32_out,
                                                             cudaStream_t stream) = 0;

    // Optional vocab-sliced lm_head for sub-millisecond cooperative preemption on < 64 SM GPUs.
    // When forward_decode_batch is called with layer_range.run_final_norm=true and
    // d_logits_out=nullptr, backends supporting slicing run only final RMSNorm and accept
    // d_norm_bf16=nullptr here.
    [[nodiscard]] virtual warp_status_t forward_lm_head_rows_slice(const uint16_t* d_norm_bf16,
                                                                   int64_t rows, int slice_idx,
                                                                   float* d_logits_f32_out,
                                                                   cudaStream_t stream) {
        if (slice_idx != 0) {
            return WARP_ERR_INVALID_ARG;
        }
        return forward_lm_head_rows(d_norm_bf16, rows, d_logits_f32_out, stream);
    }

    [[nodiscard]] virtual warp_status_t reconfigure(const SchedulerConfig& new_cfg,
                                                    size_t new_swa_max_pages,
                                                    size_t new_global_max_pages) {
        (void)new_cfg;
        (void)new_swa_max_pages;
        (void)new_global_max_pages;
        return WARP_ERR_UNSUPPORTED;
    }

    [[nodiscard]] virtual std::vector<VirtualArena*> weight_arenas() { return {}; }
    [[nodiscard]] virtual BackendMemoryStats memory_stats() const noexcept { return {}; }
    virtual void invalidate_graphs() noexcept {
        // Default no-op for backends without captured CUDA graphs.
    }
    virtual void on_weights_parked() noexcept {
        // Default no-op hook for non-parkable backends.
    }
    [[nodiscard]] virtual warp_status_t on_weights_reactivated() noexcept { return WARP_OK; }
    [[nodiscard]] virtual TargetFrozenKvViews target_frozen_kv_views() const noexcept { return {}; }
    [[nodiscard]] virtual speculative::NeuralDrafter* neural_drafter() noexcept { return nullptr; }
    [[nodiscard]] virtual warp_status_t on_slots_committed(std::span<const SlotCommitDesc> commits,
                                                           cudaStream_t stream) noexcept {
        (void)commits;
        (void)stream;
        return WARP_OK;
    }
    [[nodiscard]] virtual warp_status_t on_slot_allocated(size_t slot_idx, uint64_t request_id,
                                                          cudaStream_t stream) noexcept {
        (void)slot_idx;
        (void)request_id;
        (void)stream;
        return WARP_OK;
    }
    virtual void on_slot_released(size_t slot_idx, uint64_t request_id) noexcept {
        (void)slot_idx;
        (void)request_id;
    }
    [[nodiscard]] virtual warp_status_t on_prefix_hit_restore(size_t slot_idx, PrefixHash key,
                                                              int hit_tokens,
                                                              int32_t& out_mrope_delta,
                                                              cudaStream_t stream) noexcept {
        (void)slot_idx;
        (void)key;
        (void)hit_tokens;
        out_mrope_delta = 0;
        (void)stream;
        return WARP_OK;
    }
    [[nodiscard]] virtual warp_status_t on_prefix_publish_snapshot(size_t slot_idx, PrefixHash key,
                                                                   int published_tokens,
                                                                   int32_t mrope_delta,
                                                                   cudaStream_t stream) noexcept {
        (void)slot_idx;
        (void)key;
        (void)published_tokens;
        (void)mrope_delta;
        (void)stream;
        return WARP_OK;
    }
    [[nodiscard]] virtual bool has_prefix_snapshot(PrefixHash key) const noexcept {
        (void)key;
        return true;
    }
    virtual void on_prefix_snapshot_evicted(PrefixHash key) noexcept { (void)key; }
    virtual void clear_cache() noexcept {
        // Default no-op for backends without recurrent prefix snapshots.
    }
    virtual void fill_gdn_cache_metrics(EngineMetrics& out) const noexcept { (void)out; }
    [[nodiscard]] virtual warp::gdn::GdnStatePool* gdn_state_pool() noexcept { return nullptr; }
    [[nodiscard]] virtual warp::MoeArena* moe_arena() noexcept { return nullptr; }
    [[nodiscard]] virtual size_t restore_borrowed_moe_pages(size_t max_pages) {
        (void)max_pages;
        return 0U;
    }
    virtual void fill_moe_metrics(EngineMetrics& out) const noexcept { (void)out; }
    [[nodiscard]] virtual BackendMediaInfo media_info() const noexcept { return {}; }
    // Encodes all uncached media spans for `request_id` before text prefill begins and accumulates
    // vision telemetry into `metrics_out`. Implementations must finish reading every span's
    // `host_bytes` before returning WARP_OK so the scheduler can immediately invoke
    // `on_media_consumed()` and release host staging memory.
    [[nodiscard]] virtual warp_status_t
    encode_request_media(uint64_t request_id, std::span<const MediaSpanDesc> media_spans,
                         VisionMetrics& metrics_out, cudaStream_t stream) {
        (void)request_id;
        (void)media_spans;
        (void)metrics_out;
        (void)stream;
        return WARP_ERR_UNSUPPORTED;
    }
    virtual void release_request_media(uint64_t request_id) noexcept { (void)request_id; }

  protected:
    PipeAModelBackend() = default;
};

#endif

} // namespace warp::scheduler
