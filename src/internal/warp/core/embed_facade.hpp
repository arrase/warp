#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "warp.h"

namespace warp {
class VirtualArena;
} // namespace warp

namespace warp::core {

// Single multimodal attachment inside a batched embedding request.
// `token_offset` is 0-based relative to the start of sequence `seq_index` (global token index is
// `seq_offsets[seq_index] + token_offset`).
struct EmbedMediaSpan {
    warp_media_kind_t kind = WARP_MEDIA_IMAGE_RGB8;
    uint32_t seq_index = 0U;
    uint32_t token_offset = 0U;
    uint32_t token_count = 0U;
    uint32_t dim0 = 0U;
    uint32_t dim1 = 0U;
    uint32_t dim2 = 0U;
    std::span<const std::byte> host_bytes;
};

struct EmbedRunInput {
    std::span<const int32_t> tokens;
    std::span<const uint32_t> seq_offsets;
    std::span<const EmbedMediaSpan> media_spans;
    uint32_t dimensions = 0U; // 0 = full embedding_dim, else {128, 256, 512, 768}
};

struct EmbedRunTelemetry {
    uint64_t graph_launches = 0ULL;
    uint64_t eager_launches = 0ULL;
    uint64_t vision_images = 0ULL;
    uint64_t vision_encode_time_us = 0ULL;
    uint64_t audio_clips = 0ULL;
    uint64_t audio_encode_time_us = 0ULL;
    uint64_t encoder_borrow_count = 0ULL;
    uint64_t encoder_borrow_time_us = 0ULL;
};

struct EmbedModelSpec {
    uint32_t vocab_size = 0U;
    uint32_t hidden_size = 0U;
    uint32_t embedding_dim = 0U;
    uint32_t num_layers = 0U;
    uint32_t max_context_tokens = 0U;
    uint32_t max_batch = 64U;
    uint64_t vram_weights_bytes = 0ULL;
    uint64_t vram_vision_bytes = 0ULL;
    uint64_t pinned_vision_bytes = 0ULL;
    uint64_t vram_audio_bytes = 0ULL;
    uint64_t pinned_audio_bytes = 0ULL;
    uint64_t pinned_ram_bytes = 0ULL;
    warp_vision_mode_t vision_mode = WARP_VISION_MODE_DISABLED;
    warp_audio_mode_t audio_mode = WARP_AUDIO_MODE_DISABLED;
    bool supports_vision = false;
    bool supports_audio = false;
};

class EmbedModelFacade {
  public:
    virtual ~EmbedModelFacade() = default;

    EmbedModelFacade(const EmbedModelFacade&) = delete;
    EmbedModelFacade& operator=(const EmbedModelFacade&) = delete;
    EmbedModelFacade(EmbedModelFacade&&) = delete;
    EmbedModelFacade& operator=(EmbedModelFacade&&) = delete;

    [[nodiscard]] virtual EmbedModelSpec spec() const noexcept = 0;

    [[nodiscard]] virtual std::vector<VirtualArena*> weight_arenas() { return {}; }

    [[nodiscard]] virtual warp_status_t on_before_park() { return WARP_OK; }
    virtual void on_weights_parked() noexcept {
        // Default no-op for facades that hold no cached device pointers or CUDA graphs.
    }
    [[nodiscard]] virtual warp_status_t on_weights_reactivated() noexcept { return WARP_OK; }

    virtual void clear_graph_cache() noexcept {
        // Default no-op for facades without a CUDA graph cache.
    }
    [[nodiscard]] virtual uint64_t graphs_reserved_bytes() const noexcept { return 0ULL; }
    [[nodiscard]] virtual uint64_t persistent_scratch_bytes() const noexcept { return 0ULL; }
    [[nodiscard]] virtual bool cuda_graphs_enabled() const noexcept { return true; }
    [[nodiscard]] virtual warp_status_t reconfigure(uint32_t max_context_tokens, uint32_t max_batch,
                                                    bool enable_cuda_graphs) {
        (void)max_context_tokens;
        (void)max_batch;
        (void)enable_cuda_graphs;
        return WARP_OK;
    }

    // Runs a stateless batched (optionally multimodal) embedding forward pass writing
    // `batch_size * resolved_dim` L2-normalized FP32 floats row-major into `out_embeddings`.
    // Must finish reading all host staging spans in `input` before returning `WARP_OK`.
    [[nodiscard]] virtual warp_status_t
    run_embed(const EmbedRunInput& input, std::vector<float>& out_embeddings,
              EmbedRunTelemetry* out_telemetry = nullptr) noexcept = 0;

  protected:
    EmbedModelFacade() = default;
};

} // namespace warp::core
