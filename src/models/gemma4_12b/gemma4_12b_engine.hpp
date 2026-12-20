#pragma once

#include "warp.h"
#include "warp/result.hpp"
#include "warp/scheduler/model_backend.hpp"
#include "warp/scheduler/scheduler_types.hpp"

#include <filesystem>
#include <memory>

namespace warp::models::gemma4_12b {

struct Gemma4_12bOptions {
    std::filesystem::path warp_path;
    int device_index = 0;
    bool force_tied_bf16_lm_head = false;
    warp::scheduler::SchedulerConfig scheduler{};
    const warp_prober_result_t* preprobed_result = nullptr;
};

[[nodiscard]] Result<std::unique_ptr<warp::scheduler::PipeAEngineFacade>>
create_gemma4_12b_engine(const Gemma4_12bOptions& options,
                         const warp::scheduler::RunnerTraceHooks* trace_hooks = nullptr);

} // namespace warp::models::gemma4_12b
