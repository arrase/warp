#pragma once

#include <cublasLt.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace warpinfer {

struct CublasLtHeuristicRequest {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
};

struct CublasLtMatmulArgs {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t compute_desc = nullptr;
    const std::byte* alpha = nullptr;
    const std::byte* a = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    const std::byte* b = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    const std::byte* beta = nullptr;
    const std::byte* c = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    std::byte* d = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    const cublasLtMatmulAlgo_t* algo = nullptr;
    std::byte* workspace = nullptr;
    size_t workspace_size_in_bytes = 0U;
    cudaStream_t stream = nullptr;
};

class CublasLtSession {
  public:
    explicit CublasLtSession(const char* library_path = "libcublasLt.so.13") noexcept;
    ~CublasLtSession() noexcept;

    CublasLtSession(const CublasLtSession&) = delete;
    CublasLtSession& operator=(const CublasLtSession&) = delete;
    CublasLtSession(CublasLtSession&&) = delete;
    CublasLtSession& operator=(CublasLtSession&&) = delete;

    [[nodiscard]] static const CublasLtSession& shared() noexcept;

    [[nodiscard]] bool available() const noexcept;

    [[nodiscard]] cublasStatus_t create(cublasLtHandle_t* handle) const noexcept;
    [[nodiscard]] cublasStatus_t destroy(cublasLtHandle_t handle) const noexcept;

    [[nodiscard]] cublasStatus_t matmul_desc_create(cublasLtMatmulDesc_t* desc,
                                                    cublasComputeType_t compute_type,
                                                    cudaDataType_t scale_type) const noexcept;
    [[nodiscard]] cublasStatus_t matmul_desc_destroy(cublasLtMatmulDesc_t desc) const noexcept;

    template <typename T>
    [[nodiscard]] cublasStatus_t matmul_desc_set_attribute(cublasLtMatmulDesc_t desc,
                                                           cublasLtMatmulDescAttributes_t attr,
                                                           const T& value) const noexcept {
        return set_matmul_desc_attr_bytes(desc, attr,
                                          std::as_bytes(std::span<const T, 1>(&value, 1U)));
    }

    [[nodiscard]] cublasStatus_t matrix_layout_create(cublasLtMatrixLayout_t* layout,
                                                      cudaDataType_t type, uint64_t rows,
                                                      uint64_t cols, int64_t ld) const noexcept;
    [[nodiscard]] cublasStatus_t
    matrix_layout_destroy(cublasLtMatrixLayout_t layout) const noexcept;

    [[nodiscard]] cublasStatus_t
    matmul_preference_create(cublasLtMatmulPreference_t* pref) const noexcept;
    [[nodiscard]] cublasStatus_t
    matmul_preference_destroy(cublasLtMatmulPreference_t pref) const noexcept;

    template <typename T>
    [[nodiscard]] cublasStatus_t
    matmul_preference_set_attribute(cublasLtMatmulPreference_t pref,
                                    cublasLtMatmulPreferenceAttributes_t attr,
                                    const T& value) const noexcept {
        return set_matmul_preference_attr_bytes(pref, attr,
                                                std::as_bytes(std::span<const T, 1>(&value, 1U)));
    }

    [[nodiscard]] cublasStatus_t
    matmul_algo_get_heuristic(const CublasLtHeuristicRequest& req,
                              std::span<cublasLtMatmulHeuristicResult_t> results,
                              int& return_algo_count) const noexcept;

    [[nodiscard]] cublasStatus_t matmul(const CublasLtMatmulArgs& args) const noexcept;

  private:
    class Backend;

    [[nodiscard]] cublasStatus_t
    set_matmul_desc_attr_bytes(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attr,
                               std::span<const std::byte> data) const noexcept;
    [[nodiscard]] cublasStatus_t
    set_matmul_preference_attr_bytes(cublasLtMatmulPreference_t pref,
                                     cublasLtMatmulPreferenceAttributes_t attr,
                                     std::span<const std::byte> data) const noexcept;

    std::shared_ptr<const Backend> backend_;
};

} // namespace warpinfer
