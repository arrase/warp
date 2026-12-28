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
    unsigned int layout_set_attr_calls;
    unsigned int pref_create_calls;
    unsigned int pref_destroy_calls;
    unsigned int pref_set_attr_calls;
    unsigned int heuristic_calls;
    unsigned int algo_check_calls;
    unsigned int algo_config_get_attr_calls;
    unsigned int matmul_calls;
    int fail_create;
    cublasStatus_t desc_set_attr_status;
    unsigned int desc_set_attr_fail_after;
    cublasStatus_t layout_set_attr_status;
    cublasStatus_t algo_check_status;
    cublasStatus_t algo_config_get_attr_status;
    size_t algo_check_workspace_bytes;
    int32_t algo_config_splitk_num;
    uint32_t algo_config_reduction_scheme;
    int last_layout_attr;
    uint64_t last_layout_attr_value;
    unsigned int pointer_mode_device_calls;
    unsigned int sm_count_target_calls;
    int32_t last_sm_count_target;
    uint32_t seen_scale_modes_mask;
    uint64_t seen_layout_types_mask;
    const void* last_matmul_alpha;
    const void* last_matmul_beta;
} FakeCublasLtState;

static FakeCublasLtState g_state = {
    .algo_check_workspace_bytes = 1024U,
    .algo_config_splitk_num = 1,
};
static int g_fake_handle_obj = 1;
static int g_fake_desc_obj = 2;
static int g_fake_layout_obj = 3;
static int g_fake_pref_obj = 4;

void fake_cublaslt_reset(void) {
    memset(&g_state, 0, sizeof(g_state));
    g_state.algo_check_workspace_bytes = 1024U;
    g_state.algo_config_splitk_num = 1;
}

void fake_cublaslt_set_fail_create(int fail) {
    g_state.fail_create = fail;
}

void fake_cublaslt_set_desc_set_attr_status(cublasStatus_t status) {
    g_state.desc_set_attr_status = status;
    g_state.desc_set_attr_fail_after = 0U;
}

void fake_cublaslt_set_desc_set_attr_fail_after(unsigned int succeed_calls, cublasStatus_t status) {
    g_state.desc_set_attr_fail_after = succeed_calls;
    g_state.desc_set_attr_status = status;
}

void fake_cublaslt_set_layout_set_attr_status(cublasStatus_t status) {
    g_state.layout_set_attr_status = status;
}

void fake_cublaslt_set_algo_check_status(cublasStatus_t status) {
    g_state.algo_check_status = status;
}

void fake_cublaslt_set_algo_check_workspace(size_t workspace_bytes) {
    g_state.algo_check_workspace_bytes = workspace_bytes;
}

void fake_cublaslt_set_algo_config_status(cublasStatus_t status) {
    g_state.algo_config_get_attr_status = status;
}

void fake_cublaslt_set_algo_config_values(int32_t splitk_num, uint32_t reduction_scheme) {
    g_state.algo_config_splitk_num = splitk_num;
    g_state.algo_config_reduction_scheme = reduction_scheme;
}

unsigned int fake_cublaslt_get_total_calls(void) {
    return g_state.create_calls + g_state.destroy_calls + g_state.desc_create_calls +
           g_state.desc_destroy_calls + g_state.desc_set_attr_calls + g_state.layout_create_calls +
           g_state.layout_destroy_calls + g_state.layout_set_attr_calls +
           g_state.pref_create_calls + g_state.pref_destroy_calls + g_state.pref_set_attr_calls +
           g_state.heuristic_calls + g_state.algo_check_calls + g_state.algo_config_get_attr_calls +
           g_state.matmul_calls;
}

unsigned int fake_cublaslt_get_matmul_calls(void) {
    return g_state.matmul_calls;
}

unsigned int fake_cublaslt_get_layout_set_attr_calls(void) {
    return g_state.layout_set_attr_calls;
}

unsigned int fake_cublaslt_get_algo_check_calls(void) {
    return g_state.algo_check_calls;
}

unsigned int fake_cublaslt_get_algo_config_get_attr_calls(void) {
    return g_state.algo_config_get_attr_calls;
}

int fake_cublaslt_get_last_layout_attr(void) {
    return g_state.last_layout_attr;
}

uint64_t fake_cublaslt_get_last_layout_attr_value(void) {
    return g_state.last_layout_attr_value;
}

unsigned int fake_cublaslt_get_create_calls(void) {
    return g_state.create_calls;
}

unsigned int fake_cublaslt_get_destroy_calls(void) {
    return g_state.destroy_calls;
}

unsigned int fake_cublaslt_get_desc_create_calls(void) {
    return g_state.desc_create_calls;
}

unsigned int fake_cublaslt_get_desc_destroy_calls(void) {
    return g_state.desc_destroy_calls;
}

unsigned int fake_cublaslt_get_layout_create_calls(void) {
    return g_state.layout_create_calls;
}

unsigned int fake_cublaslt_get_layout_destroy_calls(void) {
    return g_state.layout_destroy_calls;
}

unsigned int fake_cublaslt_get_pointer_mode_device_calls(void) {
    return g_state.pointer_mode_device_calls;
}

unsigned int fake_cublaslt_get_sm_count_target_calls(void) {
    return g_state.sm_count_target_calls;
}

int32_t fake_cublaslt_get_last_sm_count_target(void) {
    return g_state.last_sm_count_target;
}

uint32_t fake_cublaslt_get_seen_scale_modes_mask(void) {
    return g_state.seen_scale_modes_mask;
}

uint64_t fake_cublaslt_get_seen_layout_types_mask(void) {
    return g_state.seen_layout_types_mask;
}

const void* fake_cublaslt_get_last_matmul_alpha(void) {
    return g_state.last_matmul_alpha;
}

const void* fake_cublaslt_get_last_matmul_beta(void) {
    return g_state.last_matmul_beta;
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
    g_state.desc_set_attr_calls += 1U;
    if (matmulDesc != (cublasLtMatmulDesc_t)&g_fake_desc_obj || buf == NULL || sizeInBytes == 0U) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (g_state.desc_set_attr_status != CUBLAS_STATUS_SUCCESS) {
        if (g_state.desc_set_attr_fail_after == 0U) {
            return g_state.desc_set_attr_status;
        }
        g_state.desc_set_attr_fail_after -= 1U;
    }
    if (attr == CUBLASLT_MATMUL_DESC_POINTER_MODE && sizeInBytes == sizeof(int32_t)) {
        int32_t mode = 0;
        memcpy(&mode, buf, sizeof(mode));
        if (mode == (int32_t)CUBLASLT_POINTER_MODE_DEVICE) {
            g_state.pointer_mode_device_calls += 1U;
        }
    } else if (attr == CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET && sizeInBytes == sizeof(int32_t)) {
        int32_t sm_target = 0;
        memcpy(&sm_target, buf, sizeof(sm_target));
        g_state.sm_count_target_calls += 1U;
        g_state.last_sm_count_target = sm_target;
    } else if ((attr == CUBLASLT_MATMUL_DESC_A_SCALE_MODE ||
                attr == CUBLASLT_MATMUL_DESC_B_SCALE_MODE) &&
               sizeInBytes == sizeof(int32_t)) {
        int32_t scale_mode = 0;
        memcpy(&scale_mode, buf, sizeof(scale_mode));
        if (scale_mode >= 0 && scale_mode < 32) {
            g_state.seen_scale_modes_mask |= (1U << (unsigned int)scale_mode);
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t* matLayout, cudaDataType type,
                                          uint64_t rows, uint64_t cols, int64_t ld) {
    g_state.layout_create_calls += 1U;
    if (matLayout == NULL || rows == 0U || cols == 0U || ld <= 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if ((int)type >= 0 && (int)type < 64) {
        g_state.seen_layout_types_mask |= (UINT64_C(1) << (unsigned int)type);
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

cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t matLayout,
                                                cublasLtMatrixLayoutAttribute_t attr,
                                                const void* buf, size_t sizeInBytes) {
    g_state.layout_set_attr_calls += 1U;
    g_state.last_layout_attr = (int)attr;
    if (matLayout != (cublasLtMatrixLayout_t)&g_fake_layout_obj || buf == NULL ||
        sizeInBytes == 0U) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (g_state.layout_set_attr_status != CUBLAS_STATUS_SUCCESS) {
        return g_state.layout_set_attr_status;
    }
    if (sizeInBytes <= sizeof(g_state.last_layout_attr_value)) {
        g_state.last_layout_attr_value = 0ULL;
        memcpy(&g_state.last_layout_attr_value, buf, sizeInBytes);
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

cublasStatus_t cublasLtMatmulAlgoCheck(cublasLtHandle_t lightHandle,
                                       cublasLtMatmulDesc_t operationDesc,
                                       cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
                                       cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
                                       const cublasLtMatmulAlgo_t* algo,
                                       cublasLtMatmulHeuristicResult_t* result) {
    g_state.algo_check_calls += 1U;
    if (lightHandle != (cublasLtHandle_t)&g_fake_handle_obj ||
        operationDesc != (cublasLtMatmulDesc_t)&g_fake_desc_obj ||
        Adesc != (cublasLtMatrixLayout_t)&g_fake_layout_obj ||
        Bdesc != (cublasLtMatrixLayout_t)&g_fake_layout_obj ||
        Cdesc != (cublasLtMatrixLayout_t)&g_fake_layout_obj ||
        Ddesc != (cublasLtMatrixLayout_t)&g_fake_layout_obj || algo == NULL || result == NULL) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (g_state.algo_check_status != CUBLAS_STATUS_SUCCESS) {
        result->state = g_state.algo_check_status;
        result->workspaceSize = 0U;
        result->wavesCount = 0.0F;
        return g_state.algo_check_status;
    }
    result->workspaceSize = g_state.algo_check_workspace_bytes;
    result->state = CUBLAS_STATUS_SUCCESS;
    result->wavesCount = 1.0F;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t* algo,
                                                    cublasLtMatmulAlgoConfigAttributes_t attr,
                                                    void* buf, size_t sizeInBytes,
                                                    size_t* sizeWritten) {
    g_state.algo_config_get_attr_calls += 1U;
    if (algo == NULL) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (g_state.algo_config_get_attr_status != CUBLAS_STATUS_SUCCESS) {
        return g_state.algo_config_get_attr_status;
    }

    int32_t splitk = g_state.algo_config_splitk_num;
    uint32_t red = g_state.algo_config_reduction_scheme;
    uint32_t zero_u32 = 0U;
    const void* src = &zero_u32;
    size_t needed = sizeof(zero_u32);

    if (attr == CUBLASLT_ALGO_CONFIG_SPLITK_NUM) {
        src = &splitk;
        needed = sizeof(splitk);
    } else if (attr == CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME) {
        src = &red;
        needed = sizeof(red);
    }

    if (sizeInBytes == 0U) {
        if (sizeWritten == NULL) {
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        *sizeWritten = needed;
        return CUBLAS_STATUS_SUCCESS;
    }
    if (buf == NULL || sizeInBytes != needed) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    memcpy(buf, src, needed);
    if (sizeWritten != NULL) {
        *sizeWritten = needed;
    }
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
    g_state.last_matmul_alpha = alpha;
    g_state.last_matmul_beta = beta;
    return CUBLAS_STATUS_SUCCESS;
}
