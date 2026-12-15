#include <cublasLt.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct FakeCublasLtState {
    unsigned int create_calls;
    unsigned int destroy_calls;
    unsigned int desc_create_calls;
    unsigned int desc_destroy_calls;
    unsigned int desc_set_attr_calls;
    unsigned int layout_create_calls;
    unsigned int layout_destroy_calls;
    unsigned int pref_create_calls;
    unsigned int pref_destroy_calls;
    unsigned int pref_set_attr_calls;
    unsigned int heuristic_calls;
    unsigned int matmul_calls;
    int fail_create;
} FakeCublasLtState;

static FakeCublasLtState g_state;
static int g_fake_handle_obj = 1;
static int g_fake_desc_obj = 2;
static int g_fake_layout_obj = 3;
static int g_fake_pref_obj = 4;

void fake_cublaslt_reset(void) {
    memset(&g_state, 0, sizeof(g_state));
}

void fake_cublaslt_set_fail_create(int fail) {
    g_state.fail_create = fail;
}

unsigned int fake_cublaslt_get_total_calls(void) {
    return g_state.create_calls + g_state.destroy_calls + g_state.desc_create_calls +
           g_state.desc_destroy_calls + g_state.desc_set_attr_calls + g_state.layout_create_calls +
           g_state.layout_destroy_calls + g_state.pref_create_calls + g_state.pref_destroy_calls +
           g_state.pref_set_attr_calls + g_state.heuristic_calls + g_state.matmul_calls;
}

unsigned int fake_cublaslt_get_matmul_calls(void) {
    return g_state.matmul_calls;
}

cublasStatus_t cublasLtCreate(cublasLtHandle_t* lightHandle) {
    g_state.create_calls += 1U;
    if (lightHandle == NULL) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (g_state.fail_create != 0) {
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    *lightHandle = (cublasLtHandle_t)&g_fake_handle_obj;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle) {
    g_state.destroy_calls += 1U;
    if (lightHandle != (cublasLtHandle_t)&g_fake_handle_obj) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t* matmulDesc,
                                        cublasComputeType_t computeType, cudaDataType_t scaleType) {
    (void)computeType;
    (void)scaleType;
    g_state.desc_create_calls += 1U;
    if (matmulDesc == NULL) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    *matmulDesc = (cublasLtMatmulDesc_t)&g_fake_desc_obj;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc) {
    g_state.desc_destroy_calls += 1U;
    if (matmulDesc != (cublasLtMatmulDesc_t)&g_fake_desc_obj) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t matmulDesc,
                                              cublasLtMatmulDescAttributes_t attr, const void* buf,
                                              size_t sizeInBytes) {
    (void)attr;
    g_state.desc_set_attr_calls += 1U;
    if (matmulDesc != (cublasLtMatmulDesc_t)&g_fake_desc_obj || buf == NULL || sizeInBytes == 0U) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* matLayout, cudaDataType type,
                                          uint64_t rows, uint64_t cols, int64_t ld) {
    (void)type;
    g_state.layout_create_calls += 1U;
    if (matLayout == NULL || rows == 0U || cols == 0U || ld <= 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    *matLayout = (cublasLtMatrixLayout_t)&g_fake_layout_obj;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout) {
    g_state.layout_destroy_calls += 1U;
    if (matLayout != (cublasLtMatrixLayout_t)&g_fake_layout_obj) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t* pref) {
    g_state.pref_create_calls += 1U;
    if (pref == NULL) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    *pref = (cublasLtMatmulPreference_t)&g_fake_pref_obj;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref) {
    g_state.pref_destroy_calls += 1U;
    if (pref != (cublasLtMatmulPreference_t)&g_fake_pref_obj) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t pref,
                                                    cublasLtMatmulPreferenceAttributes_t attr,
                                                    const void* buf, size_t sizeInBytes) {
    (void)attr;
    g_state.pref_set_attr_calls += 1U;
    if (pref != (cublasLtMatmulPreference_t)&g_fake_pref_obj || buf == NULL || sizeInBytes == 0U) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc, cublasLtMatrixLayout_t Adesc,
    cublasLtMatrixLayout_t Bdesc, cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
    cublasLtMatmulPreference_t preference, int requestedAlgoCount,
    cublasLtMatmulHeuristicResult_t heuristicResultsArray[], int* returnAlgoCount) {
    g_state.heuristic_calls += 1U;
    if (lightHandle != (cublasLtHandle_t)&g_fake_handle_obj ||
        operationDesc != (cublasLtMatmulDesc_t)&g_fake_desc_obj ||
        Adesc != (cublasLtMatrixLayout_t)&g_fake_layout_obj ||
        Bdesc != (cublasLtMatrixLayout_t)&g_fake_layout_obj ||
        Cdesc != (cublasLtMatrixLayout_t)&g_fake_layout_obj ||
        Ddesc != (cublasLtMatrixLayout_t)&g_fake_layout_obj ||
        preference != (cublasLtMatmulPreference_t)&g_fake_pref_obj || requestedAlgoCount <= 0 ||
        heuristicResultsArray == NULL || returnAlgoCount == NULL) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    memset(&heuristicResultsArray[0], 0, sizeof(heuristicResultsArray[0]));
    heuristicResultsArray[0].algo.data[0] = 42ULL;
    heuristicResultsArray[0].workspaceSize = 1024U;
    heuristicResultsArray[0].state = CUBLAS_STATUS_SUCCESS;
    heuristicResultsArray[0].wavesCount = 1.0f;
    *returnAlgoCount = 1;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmul(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t computeDesc,
                              const void* alpha, const void* A, cublasLtMatrixLayout_t Adesc,
                              const void* B, cublasLtMatrixLayout_t Bdesc, const void* beta,
                              const void* C, cublasLtMatrixLayout_t Cdesc, void* D,
                              cublasLtMatrixLayout_t Ddesc, const cublasLtMatmulAlgo_t* algo,
                              void* workspace, size_t workspaceSizeInBytes, cudaStream_t stream) {
    (void)A;
    (void)B;
    (void)C;
    (void)D;
    (void)workspace;
    (void)workspaceSizeInBytes;
    (void)stream;
    g_state.matmul_calls += 1U;
    if (lightHandle != (cublasLtHandle_t)&g_fake_handle_obj ||
        computeDesc != (cublasLtMatmulDesc_t)&g_fake_desc_obj || alpha == NULL || beta == NULL ||
        Adesc != (cublasLtMatrixLayout_t)&g_fake_layout_obj ||
        Bdesc != (cublasLtMatrixLayout_t)&g_fake_layout_obj ||
        Cdesc != (cublasLtMatrixLayout_t)&g_fake_layout_obj ||
        Ddesc != (cublasLtMatrixLayout_t)&g_fake_layout_obj || algo == NULL) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}
