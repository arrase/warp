#pragma once

#include "warp.h"
#include "warp/attn/attn_types.hpp"
#include "warp/sampling/sampling_types.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_vocab.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)
#include <cuda_runtime_api.h>
#endif

namespace warp::scheduler {

// Optional debug trace hooks for stage-by-stage numerical verification (nullptr in production).
struct RunnerTraceHooks {
    std::function<void(const float* d_res, int64_t rows)> on_embed;
    std::function<void(int layer_idx, const float* d_res, int64_t rows)> on_layer_out;
    std::function<void(const float* d_logits, int64_t rows)> on_lm_head_logits;
};

#if defined(__CUDACC__) || defined(WARP_KERNELS_CUDA_API)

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
    const RunnerTraceHooks* trace_hooks = nullptr;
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
    [[nodiscard]] virtual int num_swa_layers() const noexcept = 0;
    [[nodiscard]] virtual int num_global_layers() const noexcept = 0;
    [[nodiscard]] virtual const attn::AttnLayerConfig& swa_attn_config() const noexcept = 0;
    [[nodiscard]] virtual const attn::AttnLayerConfig& global_attn_config() const noexcept = 0;
    [[nodiscard]] virtual KvArena& swa_kv_arena() noexcept = 0;
    [[nodiscard]] virtual const KvArena& swa_kv_arena() const noexcept = 0;
    [[nodiscard]] virtual KvArena& global_kv_arena() noexcept = 0;
    [[nodiscard]] virtual const KvArena& global_kv_arena() const noexcept = 0;
    [[nodiscard]] virtual ScratchArena& scratch_arena() noexcept = 0;
    [[nodiscard]] virtual PhysicalPageReservoir& reservoir() noexcept = 0;
    [[nodiscard]] virtual StreamQuiescer& quiescer() noexcept = 0;
    [[nodiscard]] virtual CudaGraphsPoolBudget& graphs_budget() noexcept = 0;
    [[nodiscard]] virtual const warp_prober_result_t& prober_result() const noexcept = 0;
    [[nodiscard]] virtual float final_logit_softcap() const noexcept = 0;
    [[nodiscard]] virtual bool supports_full_resident_graphs() const noexcept = 0;
    [[nodiscard]] virtual float* d_decode_logits_buffer() noexcept = 0;
    [[nodiscard]] virtual int max_logits_rows() const noexcept = 0;
    [[nodiscard]] virtual uint16_t* d_prefill_norm_buffer() noexcept = 0;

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

    [[nodiscard]] virtual warp_status_t reconfigure(const SchedulerConfig& new_cfg,
                                                    size_t new_swa_max_pages,
                                                    size_t new_global_max_pages) {
        (void)new_cfg;
        (void)new_swa_max_pages;
        (void)new_global_max_pages;
        return WARP_ERR_UNSUPPORTED;
    }

    [[nodiscard]] virtual std::vector<VirtualArena*> weight_arenas() { return {}; }
    [[nodiscard]] virtual uint64_t persistent_scratch_bytes() const noexcept { return 0ULL; }
    virtual void on_weights_parked() noexcept {}
    [[nodiscard]] virtual warp_status_t on_weights_reactivated() noexcept { return WARP_OK; }

  protected:
    PipeAModelBackend() = default;
};

#endif

} // namespace warp::scheduler
