#include "warp/cublaslt_executor.hpp"

#include <cstdint>
#include <limits>
#include <mutex>

namespace warp {

namespace {

inline constexpr uint64_t kMaxCublasDim =
    static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
inline constexpr uint64_t kMxfp8ScaleTileRows = 128ULL;
inline constexpr uint64_t kMxfp8ScaleTileCols = 4ULL;
inline constexpr uint64_t kMxfp8ScaleTileBytes = kMxfp8ScaleTileRows * kMxfp8ScaleTileCols;
inline constexpr uint64_t kMxfp8ScaleSubRows = 32ULL;
inline constexpr uint64_t kMxfp8ScaleRowStride = 16ULL;

[[nodiscard]] constexpr bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > (std::numeric_limits<uint64_t>::max() - a)) {
        return false;
    }
    out = a + b;
    return true;
}

[[nodiscard]] constexpr bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ULL && b > (std::numeric_limits<uint64_t>::max() / a)) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] constexpr bool round_up_u64(uint64_t value, uint64_t align, uint64_t& out) noexcept {
    if (align == 0ULL) {
        return false;
    }
    uint64_t padded = 0ULL;
    if (!checked_add_u64(value, align - 1ULL, padded)) {
        return false;
    }
    out = (padded / align) * align;
    return true;
}

[[nodiscard]] constexpr bool is_valid_precision(CublasLtPrecision precision) noexcept {
    return precision == CublasLtPrecision::BF16 || precision == CublasLtPrecision::FP8 ||
           precision == CublasLtPrecision::MXFP8;
}

[[nodiscard]] constexpr bool is_valid_regime(CublasLtRegime regime) noexcept {
    return regime == CublasLtRegime::Decode || regime == CublasLtRegime::Prefill;
}

[[nodiscard]] constexpr bool is_valid_output_dtype(CublasLtOutputDtype dtype) noexcept {
    return dtype == CublasLtOutputDtype::BF16 || dtype == CublasLtOutputDtype::FP32;
}

[[nodiscard]] constexpr bool is_valid_output_layout(CublasLtOutputLayout layout) noexcept {
    return layout == CublasLtOutputLayout::RowMajor || layout == CublasLtOutputLayout::ColMajor;
}

[[nodiscard]] cublasStatus_t create_configured_desc(const CublasLtSession& session,
                                                    CublasLtPrecision precision,
                                                    cublasLtMatmulDesc_t& out_desc) noexcept {
    cublasStatus_t st = session.matmul_desc_create(&out_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return st;
    }
    const auto trans_a = static_cast<int32_t>(CUBLAS_OP_T);
    const auto trans_b = static_cast<int32_t>(CUBLAS_OP_N);
    st = session.matmul_desc_set_attribute(out_desc, CUBLASLT_MATMUL_DESC_TRANSA, trans_a);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return st;
    }
    st = session.matmul_desc_set_attribute(out_desc, CUBLASLT_MATMUL_DESC_TRANSB, trans_b);
    if (st != CUBLAS_STATUS_SUCCESS) {
        return st;
    }
    if (precision == CublasLtPrecision::MXFP8) {
        const auto scale_mode = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        st = session.matmul_desc_set_attribute(out_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                               scale_mode);
        if (st != CUBLAS_STATUS_SUCCESS) {
            return st;
        }
        st = session.matmul_desc_set_attribute(out_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                               scale_mode);
        if (st != CUBLAS_STATUS_SUCCESS) {
            return st;
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

[[nodiscard]] uint64_t hash_mix(uint64_t seed, uint64_t value) noexcept {
    constexpr uint64_t kGoldenRatio = 0x9E3779B97F4A7C15ULL;
    return seed ^ (value + kGoldenRatio + (seed << 6U) + (seed >> 2U));
}

} // namespace

CublasLtWorkspaceLayout derive_cublaslt_workspace_layout(const TierBudget& budget) noexcept {
    const uint32_t count = budget.green_ctx_enabled ? 2U : 1U;
    const uint64_t per_slot = budget.cublaslt_workspaces_bytes / static_cast<uint64_t>(count);
    return CublasLtWorkspaceLayout{
        .workspace_count = count,
        .per_workspace_bytes = per_slot,
        .total_workspace_bytes = per_slot * static_cast<uint64_t>(count),
    };
}

size_t CublasLtAlgoKeyHash::operator()(const CublasLtAlgoKey& key) const noexcept {
    uint64_t h = hash_mix(0ULL, static_cast<uint64_t>(key.precision));
    h = hash_mix(h, key.n);
    h = hash_mix(h, key.k);
    h = hash_mix(h, static_cast<uint64_t>(key.regime));
    h = hash_mix(h, static_cast<uint64_t>(key.output_dtype));
    h = hash_mix(h, static_cast<uint64_t>(key.output_layout));
    return static_cast<size_t>(h);
}

void CublasLtAlgoCache::insert(const CublasLtAlgoKey& key, const CublasLtAlgoEntry& entry) {
    const std::unique_lock<std::shared_mutex> lock(mutex_);
    entries_.insert_or_assign(key, entry);
}

std::optional<CublasLtAlgoEntry> CublasLtAlgoCache::find(const CublasLtAlgoKey& key) const {
    const std::shared_lock<std::shared_mutex> lock(mutex_);
    const auto it = entries_.find(key);
    if (it == entries_.end()) {
        return std::nullopt;
    }
    return it->second;
}

bool CublasLtAlgoCache::contains(const CublasLtAlgoKey& key) const {
    const std::shared_lock<std::shared_mutex> lock(mutex_);
    return entries_.contains(key);
}

size_t CublasLtAlgoCache::size() const {
    const std::shared_lock<std::shared_mutex> lock(mutex_);
    return entries_.size();
}

void CublasLtAlgoCache::clear() {
    const std::unique_lock<std::shared_mutex> lock(mutex_);
    entries_.clear();
}

bool is_cublaslt_aligned(const void* ptr) noexcept {
    if (ptr == nullptr) {
        return false;
    }
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    return (addr & (static_cast<uintptr_t>(kCublasLtMinAlignmentBytes) - 1U)) == 0U;
}

warp_status_t validate_cublaslt_key(const CublasLtAlgoKey& key) noexcept {
    if (!is_valid_precision(key.precision) || !is_valid_regime(key.regime) ||
        !is_valid_output_dtype(key.output_dtype) || !is_valid_output_layout(key.output_layout)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (key.n == 0ULL || key.k == 0ULL || key.n > kMaxCublasDim || key.k > kMaxCublasDim) {
        return WARP_ERR_INVALID_ARG;
    }
    if (key.precision == CublasLtPrecision::MXFP8 && (key.k % kCublasLtMxfp8GroupSize) != 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

warp_status_t validate_cublaslt_operands(const CublasLtAlgoKey& key,
                                         const CublasLtOperands& operands,
                                         const std::byte* workspace, size_t workspace_bytes,
                                         size_t required_workspace_bytes) noexcept {
    if (const warp_status_t key_st = validate_cublaslt_key(key); key_st != WARP_OK) {
        return key_st;
    }
    if (operands.m == 0ULL || operands.m > kMaxCublasDim) {
        return WARP_ERR_INVALID_ARG;
    }
    if (!is_cublaslt_aligned(operands.weight) || !is_cublaslt_aligned(operands.activation) ||
        !is_cublaslt_aligned(operands.output) || !is_cublaslt_aligned(workspace)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (workspace_bytes < required_workspace_bytes) {
        return WARP_ERR_INVALID_ARG;
    }
    if (operands.residual != nullptr) {
        if (!is_cublaslt_aligned(operands.residual)) {
            return WARP_ERR_INVALID_ARG;
        }
    } else if (operands.beta != 0.0F) {
        return WARP_ERR_INVALID_ARG;
    }

    if (key.precision == CublasLtPrecision::BF16) {
        if (operands.weight_scales != nullptr || operands.activation_scales != nullptr) {
            return WARP_ERR_INVALID_ARG;
        }
    } else if (key.precision == CublasLtPrecision::FP8) {
        if (operands.weight_scales != nullptr && !is_cublaslt_aligned(operands.weight_scales)) {
            return WARP_ERR_INVALID_ARG;
        }
        if (operands.activation_scales != nullptr &&
            !is_cublaslt_aligned(operands.activation_scales)) {
            return WARP_ERR_INVALID_ARG;
        }
    } else if (key.precision == CublasLtPrecision::MXFP8 &&
               (!is_cublaslt_aligned(operands.weight_scales) ||
                !is_cublaslt_aligned(operands.activation_scales))) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

bool is_deterministic_cublaslt_config(CublasLtRegime regime, uint32_t reduction_scheme,
                                      int32_t splitk_num) noexcept {
    if (!is_valid_regime(regime) || splitk_num < 0) {
        return false;
    }
    if (reduction_scheme == CUBLASLT_REDUCTION_SCHEME_NONE) {
        return splitk_num <= 1;
    }
    if (regime == CublasLtRegime::Prefill) {
        return false;
    }
    // Gate A.1 (sm_120): decode allows fixed deterministic FP32-workspace split-K
    // (COMPUTE_TYPE) alongside NONE while forbidding INPLACE atomics and OUTPUT_TYPE
    // (which reduces partials in 7-bit BF16 and violates FP32 accumulation accuracy).
    if (reduction_scheme == CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) {
        return splitk_num > 1;
    }
    return false;
}

uint32_t cublaslt_reduction_scheme_mask_for_regime(CublasLtRegime regime) noexcept {
    if (regime == CublasLtRegime::Decode) {
        return static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE);
    }
    return static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE);
}

size_t cublaslt_mxfp8_scale_bytes(uint64_t rows, uint64_t k) noexcept {
    if (rows == 0ULL || k == 0ULL || (k % kCublasLtMxfp8GroupSize) != 0ULL) {
        return 0U;
    }
    uint64_t padded_rows = 0ULL;
    uint64_t padded_k_groups = 0ULL;
    uint64_t total = 0ULL;
    if (!round_up_u64(rows, kMxfp8ScaleTileRows, padded_rows) ||
        !round_up_u64(k / kCublasLtMxfp8GroupSize, kMxfp8ScaleTileCols, padded_k_groups) ||
        !checked_mul_u64(padded_rows, padded_k_groups, total)) {
        return 0U;
    }
    return static_cast<size_t>(total);
}

size_t cublaslt_mxfp8_scale_index(uint64_t row, uint64_t k_group, uint64_t k) noexcept {
    if (k < kCublasLtMxfp8GroupSize || (k % kCublasLtMxfp8GroupSize) != 0ULL) {
        return 0U;
    }
    uint64_t padded_k_groups = 0ULL;
    if (!round_up_u64(k / kCublasLtMxfp8GroupSize, kMxfp8ScaleTileCols, padded_k_groups)) {
        return 0U;
    }
    const uint64_t k_tiles = padded_k_groups / kMxfp8ScaleTileCols;
    uint64_t row_tile_base = 0ULL;
    uint64_t tile_idx = 0ULL;
    uint64_t tile_byte_base = 0ULL;
    uint64_t total = 0ULL;
    const uint64_t in_tile_row = row % kMxfp8ScaleTileRows;
    const uint64_t in_tile_offset = (in_tile_row % kMxfp8ScaleSubRows) * kMxfp8ScaleRowStride +
                                    (in_tile_row / kMxfp8ScaleSubRows) * kMxfp8ScaleTileCols +
                                    (k_group % kMxfp8ScaleTileCols);
    if (!checked_mul_u64(row / kMxfp8ScaleTileRows, k_tiles, row_tile_base) ||
        !checked_add_u64(row_tile_base, k_group / kMxfp8ScaleTileCols, tile_idx) ||
        !checked_mul_u64(tile_idx, kMxfp8ScaleTileBytes, tile_byte_base) ||
        !checked_add_u64(tile_byte_base, in_tile_offset, total)) {
        return 0U;
    }
    return static_cast<size_t>(total);
}

CublasLtPipelineState::~CublasLtPipelineState() noexcept {
    reset();
}

CublasLtPipelineState::CublasLtPipelineState(CublasLtPipelineState&& other) noexcept
    : session_(other.session_), handle_(other.handle_), workspace_(other.workspace_),
      workspace_bytes_(other.workspace_bytes_), op_descs_(other.op_descs_),
      a_layouts_(other.a_layouts_), b_layouts_(other.b_layouts_), d_layouts_(other.d_layouts_) {
    other.session_ = nullptr;
    other.handle_ = nullptr;
    other.workspace_ = nullptr;
    other.workspace_bytes_ = 0U;
    other.op_descs_.fill(nullptr);
    other.a_layouts_.fill(nullptr);
    other.b_layouts_.fill(nullptr);
    other.d_layouts_.fill(nullptr);
}

CublasLtPipelineState& CublasLtPipelineState::operator=(CublasLtPipelineState&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    reset();
    session_ = other.session_;
    handle_ = other.handle_;
    workspace_ = other.workspace_;
    workspace_bytes_ = other.workspace_bytes_;
    op_descs_ = other.op_descs_;
    a_layouts_ = other.a_layouts_;
    b_layouts_ = other.b_layouts_;
    d_layouts_ = other.d_layouts_;
    other.session_ = nullptr;
    other.handle_ = nullptr;
    other.workspace_ = nullptr;
    other.workspace_bytes_ = 0U;
    other.op_descs_.fill(nullptr);
    other.a_layouts_.fill(nullptr);
    other.b_layouts_.fill(nullptr);
    other.d_layouts_.fill(nullptr);
    return *this;
}

warp_status_t CublasLtPipelineState::init(const CublasLtSession& session, std::byte* workspace,
                                          size_t workspace_bytes) noexcept {
    reset();
    if (!session.available()) {
        return WARP_ERR_CUDA;
    }
    if (!is_cublaslt_aligned(workspace) || workspace_bytes == 0U) {
        return WARP_ERR_INVALID_ARG;
    }

    session_ = &session;
    workspace_ = workspace;
    workspace_bytes_ = workspace_bytes;

    cublasStatus_t st = session.create(&handle_);
    if (st != CUBLAS_STATUS_SUCCESS) {
        reset();
        return cublas_status_to_warp_status(st);
    }

    constexpr std::array<CublasLtPrecision, kPrecisionCount> kPrecisions = {
        CublasLtPrecision::BF16,
        CublasLtPrecision::FP8,
        CublasLtPrecision::MXFP8,
    };
    for (size_t i = 0U; i < kPrecisionCount; ++i) {
        st = create_configured_desc(session, kPrecisions[i], op_descs_[i]);
        if (st != CUBLAS_STATUS_SUCCESS) {
            reset();
            return cublas_status_to_warp_status(st);
        }
    }

    constexpr std::array<cudaDataType_t, kAbTypeCount> kAbTypes = {CUDA_R_16BF, CUDA_R_8F_E4M3};
    for (size_t i = 0U; i < kAbTypeCount; ++i) {
        st = session.matrix_layout_create(&a_layouts_[i], kAbTypes[i], 1ULL, 1ULL, 1);
        if (st != CUBLAS_STATUS_SUCCESS) {
            reset();
            return cublas_status_to_warp_status(st);
        }
        st = session.matrix_layout_create(&b_layouts_[i], kAbTypes[i], 1ULL, 1ULL, 1);
        if (st != CUBLAS_STATUS_SUCCESS) {
            reset();
            return cublas_status_to_warp_status(st);
        }
    }

    constexpr std::array<cudaDataType_t, kOutTypeCount> kOutTypes = {CUDA_R_16BF, CUDA_R_32F};
    for (size_t i = 0U; i < kOutTypeCount; ++i) {
        st = session.matrix_layout_create(&d_layouts_[i], kOutTypes[i], 1ULL, 1ULL, 1);
        if (st != CUBLAS_STATUS_SUCCESS) {
            reset();
            return cublas_status_to_warp_status(st);
        }
    }
    return WARP_OK;
}

void CublasLtPipelineState::reset() noexcept {
    if (session_ != nullptr) {
        for (cublasLtMatrixLayout_t& layout : d_layouts_) {
            if (layout != nullptr) {
                (void)session_->matrix_layout_destroy(layout);
                layout = nullptr;
            }
        }
        for (cublasLtMatrixLayout_t& layout : b_layouts_) {
            if (layout != nullptr) {
                (void)session_->matrix_layout_destroy(layout);
                layout = nullptr;
            }
        }
        for (cublasLtMatrixLayout_t& layout : a_layouts_) {
            if (layout != nullptr) {
                (void)session_->matrix_layout_destroy(layout);
                layout = nullptr;
            }
        }
        for (cublasLtMatmulDesc_t& desc : op_descs_) {
            if (desc != nullptr) {
                (void)session_->matmul_desc_destroy(desc);
                desc = nullptr;
            }
        }
        if (handle_ != nullptr) {
            (void)session_->destroy(handle_);
            handle_ = nullptr;
        }
    }
    session_ = nullptr;
    workspace_ = nullptr;
    workspace_bytes_ = 0U;
}

bool CublasLtPipelineState::valid() const noexcept {
    return session_ != nullptr && handle_ != nullptr && workspace_ != nullptr &&
           workspace_bytes_ > 0U;
}

} // namespace warp
