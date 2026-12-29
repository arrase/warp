#pragma once

#include "warp.h"
#include "warp/cublaslt.hpp"
#include "warp/prober_core.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <shared_mutex>
#include <span>
#include <unordered_map>

namespace warp {

inline constexpr size_t kCublasLtMinAlignmentBytes = 256U;
inline constexpr uint64_t kCublasLtMxfp8GroupSize = 32ULL;
inline constexpr uint64_t kCublasLtNvfp4GroupSize = 16ULL;
inline constexpr uint64_t kCublasLtNvfp4KAlign = 32ULL;

enum class CublasLtPrecision : uint8_t {
    BF16 = 0U,
    FP8 = 1U,
    MXFP8 = 2U,
    NVFP4 = 3U,
};

enum class CublasLtPointerMode : uint8_t {
    Host = 0U,
    Device = 1U,
};

enum class CublasLtRegime : uint8_t {
    Decode = 0U,
    Prefill = 1U,
};

enum class CublasLtOutputDtype : uint8_t {
    BF16 = 0U,
    FP32 = 1U,
};

enum class CublasLtOutputLayout : uint8_t {
    RowMajor = 0U,
    ColMajor = 1U,
};

struct CublasLtWorkspaceLayout {
    uint32_t workspace_count = 1U;
    uint64_t per_workspace_bytes = 0ULL;
    uint64_t total_workspace_bytes = 0ULL;
};

[[nodiscard]] CublasLtWorkspaceLayout
derive_cublaslt_workspace_layout(const TierBudget& budget) noexcept;

struct CublasLtAlgoKey {
    CublasLtPrecision precision = CublasLtPrecision::BF16;
    uint64_t n = 0ULL;
    uint64_t k = 0ULL;
    CublasLtRegime regime = CublasLtRegime::Decode;
    CublasLtOutputDtype output_dtype = CublasLtOutputDtype::BF16;
    CublasLtOutputLayout output_layout = CublasLtOutputLayout::RowMajor;
    CublasLtPointerMode pointer_mode = CublasLtPointerMode::Host;
    uint32_t sm_count_target = 0U;

    [[nodiscard]] bool operator==(const CublasLtAlgoKey& other) const noexcept = default;
};

struct CublasLtAlgoKeyHash {
    [[nodiscard]] size_t operator()(const CublasLtAlgoKey& key) const noexcept;
};

struct CublasLtAlgoEntry {
    cublasLtMatmulAlgo_t algo{};
    size_t required_workspace_bytes = 0U;
    uint32_t reduction_scheme = 0U;
    int32_t splitk_num = 1;
    int32_t algo_id = 0;
    uint32_t tile_id = 0U;
    uint32_t stages_id = 0U;
};

class CublasLtAlgoCache {
  public:
    CublasLtAlgoCache() = default;
    ~CublasLtAlgoCache() = default;

    CublasLtAlgoCache(const CublasLtAlgoCache&) = delete;
    CublasLtAlgoCache& operator=(const CublasLtAlgoCache&) = delete;
    CublasLtAlgoCache(CublasLtAlgoCache&&) = delete;
    CublasLtAlgoCache& operator=(CublasLtAlgoCache&&) = delete;

    void insert(const CublasLtAlgoKey& key, const CublasLtAlgoEntry& entry);
    [[nodiscard]] std::optional<CublasLtAlgoEntry> find(const CublasLtAlgoKey& key) const;
    [[nodiscard]] bool contains(const CublasLtAlgoKey& key) const;
    [[nodiscard]] size_t size() const;
    void clear();

  private:
    mutable std::shared_mutex mutex_;
    std::unordered_map<CublasLtAlgoKey, CublasLtAlgoEntry, CublasLtAlgoKeyHash> entries_;
};

struct CublasLtOperands {
    uint64_t m = 0ULL;
    const std::byte* weight = nullptr;
    const std::byte* activation = nullptr;
    std::byte* output = nullptr;
    const std::byte* residual = nullptr;
    const std::byte* weight_scales = nullptr;
    const std::byte* activation_scales = nullptr;
    float alpha = 1.0F;
    float beta = 0.0F;
    const float* alpha_dev = nullptr;
    const float* beta_dev = nullptr;
    uint64_t output_ld = 0ULL;
};

[[nodiscard]] bool is_cublaslt_aligned(const std::byte* ptr) noexcept;

[[nodiscard]] warp_status_t validate_cublaslt_key(const CublasLtAlgoKey& key) noexcept;

[[nodiscard]] warp_status_t
validate_cublaslt_operands(const CublasLtAlgoKey& key, const CublasLtOperands& operands,
                           const std::byte* workspace, size_t workspace_bytes,
                           size_t required_workspace_bytes = 0U) noexcept;

[[nodiscard]] bool is_deterministic_cublaslt_config(CublasLtRegime regime,
                                                    uint32_t reduction_scheme,
                                                    int32_t splitk_num) noexcept;

[[nodiscard]] uint32_t cublaslt_reduction_scheme_mask_for_regime(CublasLtRegime regime) noexcept;

[[nodiscard]] size_t cublaslt_mxfp8_scale_bytes(uint64_t rows, uint64_t k) noexcept;

[[nodiscard]] size_t cublaslt_mxfp8_scale_index(uint64_t row, uint64_t k_group,
                                                uint64_t k) noexcept;

[[nodiscard]] size_t cublaslt_nvfp4_scale_bytes(uint64_t rows, uint64_t k) noexcept;

[[nodiscard]] size_t cublaslt_nvfp4_scale_index(uint64_t row, uint64_t k_group,
                                                uint64_t k) noexcept;

[[nodiscard]] size_t cublaslt_ab_matrix_bytes(CublasLtPrecision precision, uint64_t rows,
                                              uint64_t k) noexcept;

struct CublasLtPrepareSpec {
    CublasLtAlgoKey key;
    const std::byte* weight_sample = nullptr;
    const std::byte* weight_scale_sample = nullptr;
};

class CublasLtExecutor;

class CublasLtPipelineState {
  public:
    CublasLtPipelineState() noexcept = default;
    ~CublasLtPipelineState() noexcept;

    CublasLtPipelineState(const CublasLtPipelineState&) = delete;
    CublasLtPipelineState& operator=(const CublasLtPipelineState&) = delete;
    CublasLtPipelineState(CublasLtPipelineState&& other) noexcept;
    CublasLtPipelineState& operator=(CublasLtPipelineState&& other) noexcept;

    [[nodiscard]] warp_status_t init(const CublasLtSession& session, std::byte* workspace,
                                     size_t workspace_bytes,
                                     uint32_t sm_count_target = 0U) noexcept;
    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] cublasLtHandle_t handle() const noexcept { return handle_; }
    [[nodiscard]] std::byte* workspace() const noexcept { return workspace_; }
    [[nodiscard]] size_t workspace_bytes() const noexcept { return workspace_bytes_; }
    [[nodiscard]] uint32_t sm_count_target() const noexcept { return sm_count_target_; }

  private:
    friend class CublasLtExecutor;

    static constexpr size_t kPrecisionCount = 4U;
    static constexpr size_t kPointerModeCount = 2U;
    static constexpr size_t kAbTypeCount = 3U;
    static constexpr size_t kOutTypeCount = 2U;

    [[nodiscard]] static constexpr size_t op_desc_index(CublasLtPrecision precision,
                                                        CublasLtPointerMode pointer_mode) noexcept {
        return (static_cast<size_t>(precision) * kPointerModeCount) +
               static_cast<size_t>(pointer_mode);
    }

    [[nodiscard]] static constexpr size_t ab_layout_index(CublasLtPrecision precision) noexcept {
        if (precision == CublasLtPrecision::BF16) {
            return 0U;
        }
        return (precision == CublasLtPrecision::NVFP4) ? 2U : 1U;
    }

    const CublasLtSession* session_ = nullptr;
    cublasLtHandle_t handle_ = nullptr;
    std::byte* workspace_ = nullptr;
    size_t workspace_bytes_ = 0U;
    uint32_t sm_count_target_ = 0U;
    std::array<cublasLtMatmulDesc_t, kPrecisionCount * kPointerModeCount> op_descs_{};
    std::array<cublasLtMatrixLayout_t, kAbTypeCount> a_layouts_{};
    std::array<cublasLtMatrixLayout_t, kAbTypeCount> b_layouts_{};
    std::array<cublasLtMatrixLayout_t, kOutTypeCount> d_layouts_{};
};

class CublasLtExecutor {
  public:
    explicit CublasLtExecutor(const CublasLtSession& session = CublasLtSession::shared()) noexcept;

    [[nodiscard]] warp_status_t prepare(CublasLtPipelineState& pipeline,
                                        std::span<const CublasLtPrepareSpec> specs,
                                        cudaStream_t stream, bool run_graph_warmup = false);

    [[nodiscard]] warp_status_t prepare_one(CublasLtPipelineState& pipeline,
                                            const CublasLtPrepareSpec& spec, cudaStream_t stream);

    // Executes a minimal valid cublasLtMatmul on stream followed by cudaStreamSynchronize
    // after heuristic selection and before cudaStreamBeginCapture so Green Context streams
    // initialize internal cuBLASLt context metadata outside graph capture.
    [[nodiscard]] warp_status_t warmup_for_graph_capture(CublasLtPipelineState& pipeline,
                                                         std::span<const CublasLtPrepareSpec> specs,
                                                         cudaStream_t stream);

    [[nodiscard]] warp_status_t execute(CublasLtPipelineState& pipeline, const CublasLtAlgoKey& key,
                                        const CublasLtOperands& operands,
                                        cudaStream_t stream) const noexcept;

    [[nodiscard]] const CublasLtAlgoCache& cache() const noexcept { return cache_; }
    [[nodiscard]] CublasLtAlgoCache& cache() noexcept { return cache_; }

  private:
    const CublasLtSession* session_ = nullptr;
    CublasLtAlgoCache cache_;
};

} // namespace warp
