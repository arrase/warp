#pragma once

#include "gemma4_vit/gemma4_vit.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/kernels/cpu_moe.hpp"
#include "warp/kernels/elementwise.hpp"
#include "warp/kernels/int4_gemm.hpp"
#include "warp/kernels/moe_dispatch.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/moe_int4_gemm.hpp"
#include "warp/moe_layout.hpp"
#include "warp/result.hpp"
#include "warp/sampling/sampling_types.hpp"
#include "warp/scheduler/scheduler_types.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/vmm_moe_arena.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"
#include "warp/warp_vocab.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace warp::models::gemma4_26b {

// Optional MoE & final-norm debug trace hooks (nullptr in production; zero hot-path overhead).
struct Gemma4_26bMoeTraceHooks {
    std::function<void(int layer_idx, const float* d_logits_f32, const int32_t* d_topk_indices,
                       const float* d_topk_weights, int64_t rows)>
        on_router;
    std::function<void(const uint16_t* d_final_norm_bf16, int64_t rows)> on_final_norm;
};

struct Gemma4_26bOptions {
    std::filesystem::path warp_path;
    bool force_tied_bf16_lm_head = false;
    warp::scheduler::SchedulerConfig scheduler{};
    warp::core::PipelineARuntime* runtime = nullptr;
    const Gemma4_26bMoeTraceHooks* moe_trace_hooks = nullptr;
};

struct ModelDims {
    int32_t vocab_size = 262144;
    int32_t hidden_size = 2816;
    int32_t intermediate_size = 2112;
    int32_t moe_intermediate_size = 704;
    int32_t num_experts = 128;
    int32_t top_k_experts = 8;
    int32_t num_hidden_layers = 30;
    int32_t num_attention_heads = 16;
    int32_t max_position_embeddings = 262144;
};

struct RotaryConfig {
    double sliding_theta = 10000.0;
    double sliding_partial_factor = 1.0;
    double full_theta = 1000000.0;
    double full_partial_factor = 0.25;
};

struct NormEmbedConfig {
    float rms_norm_eps = 1.0e-6F;
    float embed_scale = 53.0F;
    bool tie_word_embeddings = true;
};

struct LayerSchedule {
    std::vector<bool> is_global;
    std::vector<int> group_index;
};

inline constexpr size_t kMaxChunkBidirSpans = 64U;
inline constexpr uint64_t kVisionEmbedArenaVaBytes = 32ULL * kMiB;

struct Gemma4_26bVisionConfig {
    bool present = false;
    encoders::gemma4_vit::Gemma4ViTConfig vit{};
    int32_t hidden_size = 1152;
    int32_t num_heads = 16;
    int32_t num_kv_heads = 16;
    int32_t head_dim = 72;
    int32_t position_embedding_size = 10240;
    bool standardize = true;
    bool use_clipped_linears = false;
    int32_t boi_token_id = 255999;
    int32_t image_token_id = 258880;
    int32_t eoi_token_id = 258882;
    uint64_t non_layer_bytes = 0ULL;
    uint64_t max_layer_bytes = 0ULL;
    std::vector<uint64_t> layer_offsets;
    std::vector<uint64_t> layer_sizes;
};

struct Gemma4_26bConfig {
    std::string model_id;
    ModelDims dims{};
    int32_t num_key_value_heads = 8;
    int32_t num_global_key_value_heads = 2;
    int32_t head_dim = 256;
    int32_t global_head_dim = 512;
    int32_t sliding_window = 1024;
    float final_logit_softcapping = 30.0F;
    bool attention_k_eq_v = true;
    int num_swa_layers = 25;
    int num_global_layers = 5;
    int last_global_layer_idx = 29;
    RotaryConfig rope{};
    NormEmbedConfig norm{};
    LayerSchedule layers{};
    sampling::ReasoningDialect dialect{};
    Gemma4_26bVisionConfig vision{};
};

[[nodiscard]] Result<Gemma4_26bConfig> parse_gemma4_26b_config(std::string_view meta_json_text,
                                                               const WarpVocabTable& vocab);

struct Int4WeightView {
    const uint8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
    int64_t n = 0;
    int64_t k = 0;
};

struct Mxfp8WeightView {
    const std::byte* codes = nullptr;
    const std::byte* scales = nullptr;
    uint64_t n = 0;
    uint64_t k = 0;
};

struct NormWeightRef {
    const void* ptr = nullptr;
    kernels::WarpElemDType dtype = kernels::WarpElemDType::BF16;
};

struct AttnWeights {
    Int4WeightView qkv_or_qk_proj{};
    Int4WeightView o_proj{};
    const __nv_bfloat16* q_norm_w = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
};

struct RouterWeights {
    const __nv_bfloat16* proj_bf16 = nullptr;
    const void* scale = nullptr;
    const void* per_expert_scale = nullptr;
    kernels::WarpElemDType scale_elem_dtype = kernels::WarpElemDType::BF16;
    kernels::MoeScaleDtype scale_moe_dtype = kernels::MoeScaleDtype::BF16;
    kernels::MoeScaleDtype per_expert_scale_dtype = kernels::MoeScaleDtype::BF16;
};

struct Gemma4_26bLayerWeights {
    NormWeightRef input_layernorm{};
    NormWeightRef post_attn_norm{};
    NormWeightRef pre_ffw_norm{};
    NormWeightRef post_ffw_1_norm{};
    NormWeightRef pre_ffw_2_norm{};
    NormWeightRef post_ffw_2_norm{};
    NormWeightRef post_ffw_norm{};
    NormWeightRef layer_scalar{};
    AttnWeights attn{};
    RouterWeights router{};
    Int4WeightView gate_up_proj{};
    Int4WeightView down_proj{};
    int group_idx = 0;
    bool is_global = false;
};

struct DirectExpertsLoaderCtx;

class Gemma4_26bWeights {
  public:
    // Declaration order preserves CUDA teardown order (persistent scratches -> KV -> pinned ->
    // dense) after MoeArena and copy_stream are torn down.
    struct Arenas {
        VirtualArena dense_arena;
        VirtualArena embed_vram_arena;
        VirtualArena vision_vram_arena;
        VirtualArena vision_embed_arena;
        PinnedWarpArena embed_pinned_arena;
        PinnedWarpArena experts_pinned_arena;
        PinnedWarpArena vision_pinned_arena;
        KvArena swa_kv_arena;
        KvArena global_kv_arena;

        ScopedPersistentScratch swa_rope_lo_scratch;
        ScopedPersistentScratch swa_rope_hi_scratch;
        ScopedPersistentScratch global_rope_lo_scratch;
        ScopedPersistentScratch global_rope_hi_scratch;
        ScopedPersistentScratch d_expert_slot_scratch;
        ScopedPersistentScratch d_online_counts_scratch;
        ScopedPersistentScratch d_stream_ptrs_scratch;
        ScopedPersistentScratch d_tma_bank_scratch;
        ScopedPersistentScratch d_tma_slots_scratch;
        ScopedPersistentScratch d_bidir_spans_scratch;
    };

    struct ModelMeta {
        WarpVocabTable vocab;
        Gemma4_26bConfig config{};
        scheduler::EngineModelInfo model_info{};
        kernels::Int4GemmCalibration int4_cal{};
        kernels::MoeDispatchCalibration moe_cal{};
        kernels::MoeLayerGeometry moe_geom{};
        MoeExpertBlobLayout moe_blob_layout{};
        kernels::RopeTab swa_rope_tab{};
        kernels::RopeTab global_rope_tab{};
        CublasLtAlgoKey lm_head_key{};
        CublasLtAlgoKey router_decode_key{};
        CublasLtAlgoKey router_prefill_key{};
        attn::AttnLayerConfig swa_attn_cfg{};
        attn::AttnLayerConfig global_attn_cfg{};
    };

    struct TensorViews {
        const __nv_bfloat16* embed_table = nullptr;
        const void* final_norm_w = nullptr;
        Mxfp8WeightView lm_head_mxfp8{};
        const std::byte* lm_head_bf16 = nullptr;
        std::vector<Gemma4_26bLayerWeights> layers;
        std::vector<float> seed_frequencies;
        kernels::WarpElemDType final_norm_dtype = kernels::WarpElemDType::BF16;
        bool uses_mxfp8_lm_head = false;
    };

    struct MoeState {
        cudaStream_t copy_stream = nullptr;
        std::unique_ptr<MoeArena> moe_arena;
        int32_t* d_expert_slot = nullptr;
        uint32_t* d_online_counts = nullptr;
        const void** d_stream_ptrs = nullptr;
        kernels::MoeInt4SlotTmaDescs* d_tma_bank = nullptr;
        kernels::MoeInt4SlotTmaDescs* d_tma_slots = nullptr;
        size_t full_moe_pages = 0U;
        size_t active_moe_pages = 0U;
        int max_context_tokens = 0;
        bool copy_stream_registered = false;
        bool is_hybrid_elastic = true;
    };

    struct VisionState {
        warp_vision_mode_t mode = WARP_VISION_MODE_DISABLED;
        encoders::gemma4_vit::VisionWeightSource weight_source{};
        attn::AttnBidirSpan* d_bidir_spans = nullptr;
        uint64_t section_offset = 0ULL;
        uint64_t section_size = 0ULL;
        bool vit_prepared = false;
        bool moe_restore_failed = false;
    };

    [[nodiscard]] static Result<std::unique_ptr<Gemma4_26bWeights>>
    load(const Gemma4_26bOptions& options);

    ~Gemma4_26bWeights() noexcept;

    Gemma4_26bWeights(const Gemma4_26bWeights&) = delete;
    Gemma4_26bWeights& operator=(const Gemma4_26bWeights&) = delete;
    Gemma4_26bWeights(Gemma4_26bWeights&&) = delete;
    Gemma4_26bWeights& operator=(Gemma4_26bWeights&&) = delete;

    [[nodiscard]] core::PipelineARuntime& runtime() noexcept { return *runtime_; }
    [[nodiscard]] const WarpFile& warp_file() const noexcept { return warp_file_; }
    [[nodiscard]] const ModelMeta& meta() const noexcept { return meta_; }
    [[nodiscard]] const TensorViews& tensors() const noexcept { return tensors_; }
    [[nodiscard]] Arenas& arenas() noexcept { return arenas_; }
    [[nodiscard]] const Arenas& arenas() const noexcept { return arenas_; }
    [[nodiscard]] MoeState& moe() noexcept { return moe_; }
    [[nodiscard]] const MoeState& moe() const noexcept { return moe_; }
    [[nodiscard]] VisionState& vision() noexcept { return vision_; }
    [[nodiscard]] const VisionState& vision() const noexcept { return vision_; }

    [[nodiscard]] bool has_vision_weights() const noexcept { return meta_.config.vision.present; }
    [[nodiscard]] bool vision_enabled() const noexcept {
        return meta_.config.vision.present && vision_.mode != WARP_VISION_MODE_DISABLED;
    }
    [[nodiscard]] uint64_t vram_vision_bytes() const noexcept;
    [[nodiscard]] uint64_t pinned_vision_bytes() const noexcept;
    [[nodiscard]] size_t restore_borrowed_moe_pages(size_t max_pages);
    [[nodiscard]] warp_status_t verify_full_resident_moe() const noexcept;
    [[nodiscard]] warp_status_t ensure_vit_prepared(cudaStream_t stream);
    [[nodiscard]] warp_status_t set_vision_mode(warp_vision_mode_t target_mode,
                                                bool is_parked = false);

    // MoE residency, streams, and persistent metadata views.
    [[nodiscard]] const void* va_moe_base() const noexcept {
        if (!moe_.moe_arena) {
            return nullptr;
        }
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        return reinterpret_cast<const void*>(
            static_cast<uintptr_t>(moe_.moe_arena->virtual_arena().base_va()));
    }
    [[nodiscard]] const int32_t* d_expert_slot_layer(int layer) const noexcept {
        return moe_.d_expert_slot +
               (static_cast<size_t>(layer) * static_cast<size_t>(meta_.config.dims.num_experts));
    }
    [[nodiscard]] uint32_t* d_online_counts_layer(int layer) const noexcept {
        return moe_.d_online_counts +
               (static_cast<size_t>(layer) * static_cast<size_t>(meta_.config.dims.num_experts));
    }
    [[nodiscard]] const void** d_stream_ptrs_bank(uint32_t bank) const noexcept {
        return moe_.d_stream_ptrs +
               (static_cast<size_t>(bank) * static_cast<size_t>(meta_.config.dims.num_experts));
    }
    [[nodiscard]] kernels::MoeInt4SlotTmaDescs* d_tma_bank(uint32_t bank) const noexcept {
        return moe_.d_tma_bank +
               (static_cast<size_t>(bank) * static_cast<size_t>(meta_.config.dims.num_experts));
    }
    [[nodiscard]] kernels::CpuMoeLayerView cpu_layer_view(int layer) const noexcept {
        return kernels::CpuMoeLayerView{
            .layout = meta_.moe_blob_layout,
            .host_experts_base =
                moe_.moe_arena ? moe_.moe_arena->host_expert_ptr(static_cast<uint32_t>(layer), 0U)
                               : nullptr,
            .host_experts_scales = nullptr,
        };
    }

    // Returns fixed VRAM arenas only (dense + optional VRAM embed); NEVER VA_MoE (avoids double
    // parking Phase 14 Gate A CudaPinned host experts).
    [[nodiscard]] std::vector<VirtualArena*> weight_arenas();
    [[nodiscard]] uint64_t persistent_scratch_bytes() const noexcept;
    [[nodiscard]] warp_status_t
    reconfigure(int new_max_context_tokens, size_t new_swa_max_pages, size_t new_global_max_pages,
                int new_max_chunk_tokens = 0, size_t new_moe_max_pages = 0U,
                uint64_t new_moe_vram_budget_bytes = 0ULL,
                warp_vision_mode_t new_vision_mode = WARP_VISION_MODE_AUTO, bool is_parked = false);
    void on_weights_parked() noexcept;
    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept;

  private:
    struct PrivateTag {};

  public:
    explicit Gemma4_26bWeights(PrivateTag) noexcept;

  private:
    // Teardown order (reverse of declaration, after ~Gemma4_26bWeights resets moe_.moe_arena and
    // copy_stream): vision_ -> moe_ -> tensors_ -> meta_ -> arenas_ -> direct_loader_ctx_ ->
    // warp_file_.
    core::PipelineARuntime* runtime_ = nullptr;
    WarpFile warp_file_;
    std::unique_ptr<DirectExpertsLoaderCtx> direct_loader_ctx_;
    Arenas arenas_;
    ModelMeta meta_;
    TensorViews tensors_;
    MoeState moe_;
    VisionState vision_;
};

} // namespace warp::models::gemma4_26b
