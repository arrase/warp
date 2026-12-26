#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "warp.h"

namespace warp {
class VirtualArena;
} // namespace warp

namespace warp::core {

struct ClassifyRunInput {
    warp_classify_mode_t mode = WARP_CLASSIFY_MODE_SEPARATE;
    std::span<const int32_t> tokens;
    std::span<const int32_t> seq_offsets;
    std::span<const int32_t> seg_lengths;
    std::span<const int32_t> markers;
};

struct ClassifyModelSpec {
    uint32_t vocab_size = 0U;
    uint32_t hidden_size = 0U;
    uint32_t num_layers = 0U;
    uint32_t max_context_tokens = 0U;
    uint32_t num_readout_classes = 0U;
    uint64_t vram_weights_bytes = 0ULL;
    uint64_t pinned_ram_bytes = 0ULL;
    uint64_t active_weight_bytes_per_token = 0ULL;
    double readout_temperature = 1.0;
};

class ClassifyModelFacade {
  public:
    virtual ~ClassifyModelFacade() = default;

    ClassifyModelFacade(const ClassifyModelFacade&) = delete;
    ClassifyModelFacade& operator=(const ClassifyModelFacade&) = delete;
    ClassifyModelFacade(ClassifyModelFacade&&) = delete;
    ClassifyModelFacade& operator=(ClassifyModelFacade&&) = delete;

    [[nodiscard]] virtual ClassifyModelSpec spec() const noexcept = 0;

    // Non-owning pointer to the single VirtualArena backing all parkable VRAM weights.
    // Returns nullptr for CPU-only test doubles without a GPU arena.
    [[nodiscard]] virtual VirtualArena* weight_arena() noexcept = 0;

    [[nodiscard]] virtual std::vector<VirtualArena*> weight_arenas() {
        if (VirtualArena* arena = weight_arena(); arena != nullptr) {
            return {arena};
        }
        return {};
    }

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
    [[nodiscard]] virtual warp_status_t reconfigure(uint32_t max_context_tokens,
                                                    bool enable_cuda_graphs) {
        (void)max_context_tokens;
        (void)enable_cuda_graphs;
        return WARP_OK;
    }

    // Runs a single stateless forward pass writing num_questions * num_readout_classes FP32
    // raw logits into out_logits (row-major: question q at [q * C, (q + 1) * C)).
    [[nodiscard]] virtual warp_status_t run_classify(const ClassifyRunInput& input,
                                                     std::vector<float>& out_logits) noexcept = 0;

  protected:
    ClassifyModelFacade() = default;
};

} // namespace warp::core
