#pragma once

#include "warp.h"

#include <cublasLt.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

namespace warp {

[[nodiscard]] warp_status_t cublas_status_to_warp_status(cublasStatus_t status) noexcept;

[[nodiscard]] std::string resolve_cublaslt_origin_lib_path(std::string_view library_name,
                                                           std::string_view exe_path);

struct CublasLtHeuristicRequest {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
};

struct CublasLtAlgoCheckRequest {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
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
    set_matrix_layout_attr_bytes(cublasLtMatrixLayout_t layout,
                                 cublasLtMatrixLayoutAttribute_t attr,
                                 std::span<const std::byte> data) const noexcept;

    template <typename T>
    [[nodiscard]] cublasStatus_t set_matrix_layout_attr(cublasLtMatrixLayout_t layout,
                                                        cublasLtMatrixLayoutAttribute_t attr,
                                                        const T& value) const noexcept {
        return set_matrix_layout_attr_bytes(layout, attr,
                                            std::as_bytes(std::span<const T, 1>(&value, 1U)));
    }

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

    [[nodiscard]] cublasStatus_t
    matmul_algo_check(const CublasLtAlgoCheckRequest& req, const cublasLtMatmulAlgo_t* algo,
                      cublasLtMatmulHeuristicResult_t* result) const noexcept;

    [[nodiscard]] cublasStatus_t get_matmul_algo_config_attr_bytes(
        const cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoConfigAttributes_t attr,
        std::span<std::byte> data, size_t* size_written) const noexcept;

    template <typename T>
    [[nodiscard]] cublasStatus_t
    get_matmul_algo_config_attr(const cublasLtMatmulAlgo_t* algo,
                                cublasLtMatmulAlgoConfigAttributes_t attr,
                                T& value) const noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        size_t written = 0U;
        if (const cublasStatus_t status = get_matmul_algo_config_attr_bytes(
                algo, attr, std::as_writable_bytes(std::span<T, 1>(&value, 1U)), &written);
            status != CUBLAS_STATUS_SUCCESS) {
            return status;
        }
        return (written == sizeof(T)) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
    }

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

} // namespace warp
