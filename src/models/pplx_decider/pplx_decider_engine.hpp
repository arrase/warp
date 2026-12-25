#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "warp/core/classify_facade.hpp"
#include "warp/result.hpp"

namespace warp::core {
class PipelineARuntime;
} // namespace warp::core

namespace warp::models::pplx_decider {

struct PplxDecider4bOptions {
    std::string model_path; // .warp file OR HF Safetensors directory
    warp::core::PipelineARuntime* runtime = nullptr;
    uint32_t max_context_tokens = 32768U;
    bool disable_cuda_graphs = false;
};

[[nodiscard]] warp::Result<std::unique_ptr<warp::core::ClassifyModelFacade>>
create_pplx_decider_4b_engine(const PplxDecider4bOptions& options);

} // namespace warp::models::pplx_decider
