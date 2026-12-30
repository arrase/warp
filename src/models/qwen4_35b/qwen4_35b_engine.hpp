#pragma once

#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/result.hpp"
#include "warp/scheduler/scheduler_types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>

namespace warp::scheduler {
class PipeAEngineFacade;
struct RunnerTraceHooks;
} // namespace warp::scheduler

namespace warp::models::qwen4_35b {

// Optional debug & golden trace hooks (nullptr in production; zero hot-path overhead).
struct Qwen4_35bTraceHooks {
    std::function<void(int layer_idx, const uint16_t* d_ple_out_bf16, int64_t rows)> on_ple_out;
    std::function<void(int layer_idx, const uint16_t* d_attn_in_bf16, int64_t rows)>
        on_attn_block_input;
    std::function<void(int layer_idx, const uint16_t* d_seq_mixer_out_bf16, int64_t rows)>
        on_seq_mixer_out;
    std::function<void(int layer_idx, const int32_t* d_topk_indices, int64_t rows, int max_sel)>
        on_qsa_topk;
    std::function<void(int layer_idx, const uint16_t* d_mlp_out_bf16, int64_t rows)> on_mlp_out;
    std::function<void(int layer_idx, const uint16_t* d_streams_bf16, int64_t rows)> on_layer_out;
    std::function<void(const uint16_t* d_final_hidden_bf16, int64_t rows)> on_final_hc_out;
};

struct Qwen4_35bOptions {
    std::filesystem::path warp_path;
    warp::scheduler::SchedulerConfig scheduler{};
    warp::core::PipelineARuntime* runtime = nullptr;
    const Qwen4_35bTraceHooks* qwen_trace_hooks = nullptr;
    // Optional Phase 23 DFlash tap buffer override (nullptr in Phase 22 production -> 0 B VRAM).
    std::byte* external_layer_tap_va = nullptr;
};

[[nodiscard]] Result<std::unique_ptr<scheduler::PipeAEngineFacade>>
create_qwen4_35b_engine(const Qwen4_35bOptions& options,
                        const scheduler::RunnerTraceHooks* trace_hooks = nullptr);

} // namespace warp::models::qwen4_35b
