#pragma once

#include <cublasLt.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace warpinfer {

class CublasLtSession {
  public:
    CublasLtSession() noexcept = default;
    ~CublasLtSession() noexcept;

    CublasLtSession(const CublasLtSession&) = delete;
    CublasLtSession& operator=(const CublasLtSession&) = delete;
    CublasLtSession(CublasLtSession&&) noexcept;
    CublasLtSession& operator=(CublasLtSession&&) noexcept;

    [[nodiscard]] static CublasLtSession
    open(const char* library_path = "libcublasLt.so.13") noexcept;
    [[nodiscard]] static const CublasLtSession& shared() noexcept;

    [[nodiscard]] bool available() const noexcept;

    [[nodiscard]] cublasStatus_t create(cublasLtHandle_t* handle) const noexcept;
    [[nodiscard]] cublasStatus_t destroy(cublasLtHandle_t handle) const noexcept;

    [[nodiscard]] cublasStatus_t matmul_desc_create(cublasLtMatmulDesc_t* desc,
                                                    cublasComputeType_t compute_type,
                                                    cudaDataType_t scale_type) const noexcept;
    [[nodiscard]] cublasStatus_t matmul_desc_destroy(cublasLtMatmulDesc_t desc) const noexcept;
    [[nodiscard]] cublasStatus_t matmul_desc_set_attribute(cublasLtMatmulDesc_t desc,
                                                           cublasLtMatmulDescAttributes_t attr,
                                                           const void* buf,
                                                           size_t size_in_bytes) const noexcept;

    [[nodiscard]] cublasStatus_t matrix_layout_create(cublasLtMatrixLayout_t* layout,
                                                      cudaDataType_t type, uint64_t rows,
                                                      uint64_t cols, int64_t ld) const noexcept;
    [[nodiscard]] cublasStatus_t
    matrix_layout_destroy(cublasLtMatrixLayout_t layout) const noexcept;

    [[nodiscard]] cublasStatus_t
    matmul_preference_create(cublasLtMatmulPreference_t* pref) const noexcept;
    [[nodiscard]] cublasStatus_t
    matmul_preference_destroy(cublasLtMatmulPreference_t pref) const noexcept;
    [[nodiscard]] cublasStatus_t
    matmul_preference_set_attribute(cublasLtMatmulPreference_t pref,
                                    cublasLtMatmulPreferenceAttributes_t attr, const void* buf,
                                    size_t size_in_bytes) const noexcept;

    [[nodiscard]] cublasStatus_t matmul_algo_get_heuristic(
        cublasLtHandle_t handle, cublasLtMatmulDesc_t op_desc, cublasLtMatrixLayout_t a_desc,
        cublasLtMatrixLayout_t b_desc, cublasLtMatrixLayout_t c_desc, cublasLtMatrixLayout_t d_desc,
        cublasLtMatmulPreference_t pref, int requested_algo_count,
        cublasLtMatmulHeuristicResult_t* results, int* return_algo_count) const noexcept;

    [[nodiscard]] cublasStatus_t
    matmul(cublasLtHandle_t handle, cublasLtMatmulDesc_t compute_desc, const void* alpha,
           const void* a, cublasLtMatrixLayout_t a_desc, const void* b,
           cublasLtMatrixLayout_t b_desc, const void* beta, const void* c,
           cublasLtMatrixLayout_t c_desc, void* d, cublasLtMatrixLayout_t d_desc,
           const cublasLtMatmulAlgo_t* algo, void* workspace, size_t workspace_size_in_bytes,
           cudaStream_t stream) const noexcept;

  private:
    class Backend;
    explicit CublasLtSession(std::shared_ptr<const Backend> backend) noexcept;

    std::shared_ptr<const Backend> backend_;
};

} // namespace warpinfer
