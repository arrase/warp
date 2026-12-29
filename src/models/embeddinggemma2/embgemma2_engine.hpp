#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "warp.h"
#include "warp/core/embed_facade.hpp"
#include "warp/result.hpp"

namespace warp::core {
class PipelineBRuntime;
} // namespace warp::core

namespace warp::models::embeddinggemma2 {

struct EmbeddingGemma2Options {
    std::string model_path; // .warp v1 file
    warp::core::PipelineBRuntime* runtime = nullptr;
    uint32_t max_context_tokens = 2048U;
    uint32_t max_batch = 64U;
    warp_vision_mode_t vision_mode = WARP_VISION_MODE_AUTO;
    warp_audio_mode_t audio_mode = WARP_AUDIO_MODE_AUTO;
    bool disable_cuda_graphs = false;
};

[[nodiscard]] warp::Result<std::unique_ptr<warp::core::EmbedModelFacade>>
create_embedding_gemma2_engine(const EmbeddingGemma2Options& options);

} // namespace warp::models::embeddinggemma2
