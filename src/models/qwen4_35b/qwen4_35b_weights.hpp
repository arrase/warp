#pragma once

#include "qwen4_35b_config.hpp"
#include "qwen4_35b_engine.hpp"
#include "qwen_vit/qwen_vit.hpp"
#include "warp/core/pipeline_a_runtime.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/gdn/gdn_state_pool.hpp"
#include "warp/hc/hc.hpp"
#include "warp/kernels/moe_dispatch.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/kernels/nvfp4_gemm.hpp"
#include "warp/moe_layout.hpp"
#include "warp/pinned_host_memory.hpp"
#include "warp/ple/ple.hpp"
#include "warp/ple/ple_host.hpp"
#include "warp/qsa/qsa.hpp"
#include "warp/result.hpp"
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
#include <memory>
#include <vector>

namespace warp::models::qwen4_35b {

struct Fp8WeightView {
    const uint8_t* codes = nullptr;
    const float* d_scale_inv = nullptr; // 256 B-aligned device FP32 scale for cuBLASLt / HC / PLE
    float host_scale_inv = 1.0F;        // scalar for fp8_w8a16_window_gemm_bf16
    int64_t n = 0LL;
    int64_t k = 0LL;
};

struct HcWeightViews {
    const __nv_bfloat16* hc_norm_w = nullptr;      // [8192] BF16
    Fp8WeightView mix_down{};                      // [256, 8192] FP8
    Fp8WeightView mix_up{};                        // [8192, 256] FP8
    const __nv_bfloat16* block_inject_w = nullptr; // [4, 8192] BF16 (nullptr for final mixer)

    [[nodiscard]] hc::HcWeights to_hc_weights() const noexcept {
        return hc::HcWeights{
            .norm_weight = hc_norm_w,
            .input_mix_weight_down = mix_down.codes,
            .input_mix_weight_down_scales = mix_down.d_scale_inv,
            .input_mix_weight_up = mix_up.codes,
            .input_mix_weight_up_scales = mix_up.d_scale_inv,
            .block_inject_weight = block_inject_w,
            .mix_proj_precision = CublasLtPrecision::FP8,
        };
    }
};

struct GdnLayerWeights {
    Fp8WeightView in_proj_qkv{}; // [8192, 2048]
    Fp8WeightView in_proj_z{};   // [4096, 2048]
    const __nv_bfloat16* in_proj_a_w = nullptr;
    const __nv_bfloat16* in_proj_b_w = nullptr;
    const __nv_bfloat16* conv1d_w = nullptr; // [8192, 4]
    const float* a_log_f32 = nullptr;        // [32] FP32 (upcast from BF16 on load)
    const float* dt_bias_f32 = nullptr;      // [32] FP32 (upcast from BF16 on load)
    const __nv_bfloat16* norm_w = nullptr;   // [128]
    Fp8WeightView out_proj{};                // [2048, 4096]
};

struct QsaLayerWeights {
    Fp8WeightView q_proj{}; // [8192, 2048] interleaved [Q_h | gate_h]
    Fp8WeightView k_proj{}; // [512, 2048]
    Fp8WeightView v_proj{}; // [512, 2048]
    const __nv_bfloat16* q_norm_w = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
    Fp8WeightView o_proj{};        // [2048, 4096]
    Fp8WeightView index_qk_proj{}; // [640, 2048] = [512 Q | 128 K]
    const __nv_bfloat16* index_q_norm_w = nullptr;
    const __nv_bfloat16* index_k_norm_w = nullptr;
};

struct PleLayerWeightViews {
    bool present = false;
    Fp8WeightView key_proj{};   // [8192, 2048]
    Fp8WeightView value_proj{}; // [2048, 2048]
    const __nv_bfloat16* norm_key_w = nullptr;
    const __nv_bfloat16* norm_query_w = nullptr;
    const __nv_bfloat16* norm_conv_w = nullptr;
    const __nv_bfloat16* conv1d_w = nullptr;

    [[nodiscard]] ple::PleLayerWeights to_ple_weights() const noexcept {
        return ple::PleLayerWeights{
            .key_proj_bf16 = nullptr,
            .value_proj_bf16 = nullptr,
            .key_proj_q = key_proj.codes,
            .key_proj_scale = key_proj.d_scale_inv,
            .value_proj_q = value_proj.codes,
            .value_proj_scale = value_proj.d_scale_inv,
            .proj_precision = CublasLtPrecision::FP8,
            .norm_key_w = norm_key_w,
            .norm_query_w = norm_query_w,
            .norm_conv_w = norm_conv_w,
            .conv1d_w = conv1d_w,
        };
    }
};

struct SharedAndRouterWeights {
    const __nv_bfloat16* router_gate_w = nullptr; // [256, 2048] BF16
    const __nv_bfloat16* shared_gate_w = nullptr; // [1, 2048] BF16
    Fp8WeightView shared_gate_up_proj{};          // [1024, 2048] FP8
    Fp8WeightView shared_down_proj{};             // [2048, 512] FP8
};

struct Qwen4LayerWeights {
    bool is_qsa = false;
    int32_t gdn_idx = -1;
    int32_t qsa_idx = -1;
    bool is_ple = false;
    HcWeightViews attn_hc{};
    HcWeightViews mlp_hc{};
    GdnLayerWeights gdn{};
    QsaLayerWeights qsa{};
    PleLayerWeightViews ple{};
    SharedAndRouterWeights mlp{};
};

struct DirectExpertsLoaderCtx;

class Qwen4_35bWeights {
  public:
    struct Arenas {
        VirtualArena dense_arena;
        VirtualArena embed_vram_arena;
        VirtualArena vision_vram_arena;
        VirtualArena vision_embed_arena;
        PinnedWarpArena embed_pinned_arena;
        PinnedWarpArena experts_pinned_arena;
        PinnedWarpArena vision_pinned_arena;
        KvArena global_kv_arena;

        ScopedPersistentScratch fp8_scales_scratch;
        ScopedPersistentScratch gdn_params_f32_scratch;
        ScopedPersistentScratch qsa_inv_freq_scratch;
        ScopedPersistentScratch experts_scales_scratch;
        ScopedPersistentScratch d_expert_slot_scratch;
        ScopedPersistentScratch d_online_counts_scratch;
        ScopedPersistentScratch d_stream_ptrs_scratch;
        ScopedPersistentScratch ple_conv_state_scratch;
        ScopedPersistentScratch ple_conv_stage_scratch;
        ScopedPersistentScratch qsa_tail_states_scratch;
        ScopedPersistentScratch folded_patch_embed_vram_scratch;
    };

    struct ModelMeta {
        WarpVocabTable vocab;
        Qwen4_35bConfig config{};
        scheduler::EngineModelInfo model_info{};
        gdn::GdnConfig gdn_cfg{};
        qsa::QsaConfig qsa_cfg{};
        qsa::QsaKvBlockGeometry qsa_kv_geom{};
        qsa::QsaTailStateLayout qsa_tail_layout{};
        hc::HcConfig hc_cfg{};
        hc::LayerTapConfig layer_tap_cfg{};
        ple::PleConfig ple_cfg{};
        kernels::Fp8GemmCalibration fp8_cal{};
        kernels::MoeDispatchCalibration moe_cal{};
        kernels::MoeLayerGeometry moe_geom{};
        MoeExpertBlobLayout moe_blob_layout{};
        CublasLtAlgoKey lm_head_decode_key{};
        CublasLtAlgoKey lm_head_prefill_key{};
        CublasLtAlgoKey lm_head_slice_decode_key{};
        CublasLtAlgoKey lm_head_slice_prefill_key{};
        int lm_head_vocab_slices = 1;
        CublasLtAlgoKey router_decode_key{};
        CublasLtAlgoKey router_prefill_key{};
    };

    struct TensorViews {
        const __nv_bfloat16* embed_table_dev =
            nullptr; // non-null in both VRAM and pinned UVA modes
        bool embed_is_uva = false;
        HcWeightViews final_hc{};
        Fp8WeightView lm_head{};
        const float* d_qsa_inv_freq = nullptr;
        const float* d_experts_scales = nullptr; // [40, 256, 3] FP32
        std::vector<float> host_experts_scales;  // [40, 256, 3] FP32 for CPU MoE
        std::vector<float> seed_frequencies;
        std::vector<Qwen4LayerWeights> layers;
    };

    struct MoeState {
        cudaStream_t copy_stream = nullptr;
        std::unique_ptr<MoeArena> moe_arena;
        int32_t* d_expert_slot = nullptr;
        uint32_t* d_online_counts = nullptr;
        const uint8_t** d_stream_ptrs = nullptr;
        size_t full_moe_pages = 0U;
        size_t active_moe_pages = 0U;
        int max_context_tokens = 0;
        int max_batch = 0;
        bool copy_stream_registered = false;
        bool is_hybrid_elastic = true;
    };

    struct RecurrentState {
        gdn::GdnStatePool gdn_pool;
        __nv_bfloat16* d_ple_conv_state = nullptr; // [max_batch, 8192, 9] BF16
        __nv_bfloat16* d_ple_conv_stage = nullptr; // [max_batch, 8, 8192] BF16
        size_t ple_conv_slot_elems = 0U;
        size_t ple_stage_slot_elems = 0U;
        void* d_qsa_tail_states = nullptr; // [10, qsa_tail_layer_stride_bytes]
        size_t qsa_tail_layer_stride_bytes = 0U;
        uint32_t max_spec_steps = qsa::kQsaMaxSpecWindow;
    };

    struct PleBackingState {
        ple::PleNGramHasher hasher;
        ple::PlePlacement placement = ple::PlePlacement::NvmeIoUring;
        ple::PleRowCache row_cache;
        ple::PleIoWorker io_worker;
        ple::PleHostRamTable host_table;
        uint64_t section_offset = 0ULL;
        uint64_t section_size = 0ULL;
        uint64_t host_ple_bytes = 0ULL;
    };

    struct VisionState {
        warp_vision_mode_t mode = WARP_VISION_MODE_DISABLED;
        encoders::qwen_vit::QwenViTConfig vit_cfg{};
        encoders::qwen_vit::QwenViTWeightSource weight_source{};
        PinnedHostMemory::CudaPinned folded_patch_embed_pinned{};
        uint64_t section_offset = 0ULL;
        uint64_t section_size = 0ULL;
        bool vit_prepared = false;
        bool moe_restore_failed = false;
    };

    [[nodiscard]] static Result<std::unique_ptr<Qwen4_35bWeights>>
    load(const Qwen4_35bOptions& options);

    ~Qwen4_35bWeights() noexcept;

    Qwen4_35bWeights(const Qwen4_35bWeights&) = delete;
    Qwen4_35bWeights& operator=(const Qwen4_35bWeights&) = delete;
    Qwen4_35bWeights(Qwen4_35bWeights&&) = delete;
    Qwen4_35bWeights& operator=(Qwen4_35bWeights&&) = delete;

    [[nodiscard]] core::PipelineARuntime& runtime() noexcept { return *runtime_; }
    [[nodiscard]] const WarpFile& warp_file() const noexcept { return warp_file_; }
    [[nodiscard]] const ModelMeta& meta() const noexcept { return meta_; }
    [[nodiscard]] const TensorViews& tensors() const noexcept { return tensors_; }
    [[nodiscard]] Arenas& arenas() noexcept { return arenas_; }
    [[nodiscard]] const Arenas& arenas() const noexcept { return arenas_; }
    [[nodiscard]] MoeState& moe() noexcept { return moe_; }
    [[nodiscard]] const MoeState& moe() const noexcept { return moe_; }
    [[nodiscard]] RecurrentState& recurrent() noexcept { return recurrent_; }
    [[nodiscard]] const RecurrentState& recurrent() const noexcept { return recurrent_; }
    [[nodiscard]] PleBackingState& ple_backing() noexcept { return ple_; }
    [[nodiscard]] const PleBackingState& ple_backing() const noexcept { return ple_; }
    [[nodiscard]] VisionState& vision() noexcept { return vision_; }
    [[nodiscard]] const VisionState& vision() const noexcept { return vision_; }

    [[nodiscard]] bool has_vision_weights() const noexcept { return meta_.config.vision.present; }
    [[nodiscard]] bool vision_enabled() const noexcept {
        return meta_.config.vision.present && vision_.mode != WARP_VISION_MODE_DISABLED;
    }
    [[nodiscard]] uint64_t vram_vision_bytes() const noexcept;
    [[nodiscard]] uint64_t pinned_vision_bytes() const noexcept;
    [[nodiscard]] uint64_t persistent_scratch_bytes() const noexcept;
    [[nodiscard]] std::vector<VirtualArena*> weight_arenas();

    [[nodiscard]] const uint8_t* va_moe_base() const noexcept {
        if (!moe_.moe_arena) {
            return nullptr;
        }
        return reinterpret_cast<const uint8_t*>(
            static_cast<uintptr_t>(moe_.moe_arena->virtual_arena().base_va()));
    }

    [[nodiscard]] __nv_bfloat16* ple_conv_slot_ptr(size_t slot_idx) noexcept {
        return recurrent_.d_ple_conv_state + (slot_idx * recurrent_.ple_conv_slot_elems);
    }

    [[nodiscard]] __nv_bfloat16* ple_stage_slot_ptr(size_t slot_idx) noexcept {
        return (recurrent_.d_ple_conv_stage != nullptr)
                   ? (recurrent_.d_ple_conv_stage + (slot_idx * recurrent_.ple_stage_slot_elems))
                   : nullptr;
    }

    [[nodiscard]] void* qsa_tail_layer_ptr(int qsa_layer_idx) noexcept {
        return static_cast<std::byte*>(recurrent_.d_qsa_tail_states) +
               (static_cast<size_t>(qsa_layer_idx) * recurrent_.qsa_tail_layer_stride_bytes);
    }

    [[nodiscard]] size_t restore_borrowed_moe_pages(size_t max_pages);
    [[nodiscard]] warp_status_t verify_full_resident_moe() const noexcept;
    [[nodiscard]] warp_status_t ensure_vit_prepared(cudaStream_t stream);
    [[nodiscard]] warp_status_t set_vision_mode(warp_vision_mode_t target_mode,
                                                bool is_parked = false);
    [[nodiscard]] warp_status_t set_ple_placement(warp_ple_placement_t requested);

    [[nodiscard]] warp_status_t reconfigure(const scheduler::SchedulerConfig& new_cfg,
                                            size_t new_global_max_pages, bool is_parked);

    void on_weights_parked() noexcept;
    [[nodiscard]] warp_status_t on_weights_reactivated() noexcept;

  private:
    struct PrivateTag {};

  public:
    explicit Qwen4_35bWeights(PrivateTag) noexcept;

  private:
    [[nodiscard]] warp_status_t allocate_slot_state_buffers(int max_batch);

    core::PipelineARuntime* runtime_ = nullptr;
    WarpFile warp_file_;
    std::unique_ptr<DirectExpertsLoaderCtx> direct_loader_ctx_;
    ModelMeta meta_{};
    TensorViews tensors_{};
    Arenas arenas_{};
    MoeState moe_{};
    RecurrentState recurrent_{};
    PleBackingState ple_{};
    VisionState vision_{};
};

} // namespace warp::models::qwen4_35b
