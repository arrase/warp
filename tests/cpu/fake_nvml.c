#define _POSIX_C_SOURCE 200809L

#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

enum {
    NVML_SUCCESS = 0,
    NVML_ERROR_INVALID_ARGUMENT = 2,
    NVML_ERROR_NOT_SUPPORTED = 3,
    NVML_ERROR_NOT_FOUND = 6,
    NVML_ERROR_INSUFFICIENT_SIZE = 7,
    NVML_ERROR_UNKNOWN = 999
};

enum { NVML_CLOCK_SM = 1, NVML_CLOCK_MEM = 2, NVML_TEMPERATURE_GPU = 0 };

typedef struct nvmlMemory_st {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

typedef struct nvmlMemory_v2_st {
    unsigned int version;
    unsigned long long total;
    unsigned long long reserved;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_v2_t;

typedef struct nvmlProcessInfo_v2_st {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
} nvmlProcessInfo_v2_t;

typedef struct FakeNvmlState {
    int fail_init;
    int mem_v2_fail;
    int reasons_fail;
    int compute_mode;
    unsigned int graphics_count;
    unsigned int display_active;
    unsigned int brand;
    unsigned long long clocks_event_reasons;
    unsigned int shutdown_count;
    unsigned int driver_version_calls;
    unsigned int pci_lookup_calls;
    unsigned int max_clock_calls;
    unsigned int brand_calls;
    unsigned int max_pcie_gen_calls;
    unsigned int max_pcie_width_calls;
} FakeNvmlState;

#define FAKE_NVML_DEFAULT_STATE {0, 0, 0, 0, 0U, 0U, 5U, 0ULL, 0U, 0U, 0U, 0U, 0U, 0U, 0U}

static const FakeNvmlState kDefaultState = FAKE_NVML_DEFAULT_STATE;
static FakeNvmlState g_state = FAKE_NVML_DEFAULT_STATE;
static int g_fake_device = 1;

void fake_nvml_reset(void) {
    g_state = kDefaultState;
}

void fake_nvml_set_fail_init(int fail) {
    g_state.fail_init = fail;
}

void fake_nvml_set_mem_v2_fail(int fail) {
    g_state.mem_v2_fail = fail;
}

void fake_nvml_set_reasons_fail(int fail) {
    g_state.reasons_fail = fail;
}

void fake_nvml_set_clocks_event_reasons(unsigned long long reasons) {
    g_state.clocks_event_reasons = reasons;
}

void fake_nvml_set_compute_mode(int mode) {
    g_state.compute_mode = mode;
}

void fake_nvml_set_graphics_count(unsigned int count) {
    g_state.graphics_count = count;
}

void fake_nvml_set_display_active(unsigned int enabled) {
    g_state.display_active = enabled;
}

void fake_nvml_set_brand(unsigned int brand) {
    g_state.brand = brand;
}

unsigned int fake_nvml_get_shutdown_count(void) {
    return g_state.shutdown_count;
}

unsigned int fake_nvml_get_brand_calls(void) {
    return g_state.brand_calls;
}

unsigned int fake_nvml_get_driver_version_calls(void) {
    return g_state.driver_version_calls;
}

unsigned int fake_nvml_get_pci_lookup_calls(void) {
    return g_state.pci_lookup_calls;
}

unsigned int fake_nvml_get_max_clock_calls(void) {
    return g_state.max_clock_calls;
}

unsigned int fake_nvml_get_max_pcie_gen_calls(void) {
    return g_state.max_pcie_gen_calls;
}

unsigned int fake_nvml_get_max_pcie_width_calls(void) {
    return g_state.max_pcie_width_calls;
}

int nvmlInit_v2(void) {
    if (g_state.fail_init != 0) {
        return NVML_ERROR_UNKNOWN;
    }
    return NVML_SUCCESS;
}

int nvmlShutdown(void) {
    g_state.shutdown_count += 1U;
    return NVML_SUCCESS;
}

int nvmlSystemGetDriverVersion(char* version, unsigned int length) {
    g_state.driver_version_calls += 1U;
    if (version == NULL || length == 0U) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    (void)snprintf(version, (size_t)length, "%s", "595.112.07");
    return NVML_SUCCESS;
}

int nvmlDeviceGetHandleByPciBusId_v2(const char* pciBusId, void** device) {
    g_state.pci_lookup_calls += 1U;
    if (pciBusId == NULL || device == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    if (strcmp(pciBusId, "0000:01:00.0") == 0) {
        *device = &g_fake_device;
        return NVML_SUCCESS;
    }
    return NVML_ERROR_NOT_FOUND;
}

int nvmlDeviceGetClockInfo(void* device, int clockType, unsigned int* clock) {
    if (device != &g_fake_device || clock == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    if (clockType == NVML_CLOCK_SM) {
        *clock = 2640U;
        return NVML_SUCCESS;
    }
    if (clockType == NVML_CLOCK_MEM) {
        *clock = 14001U;
        return NVML_SUCCESS;
    }
    return NVML_ERROR_INVALID_ARGUMENT;
}

int nvmlDeviceGetMaxClockInfo(void* device, int clockType, unsigned int* clock) {
    if (device != &g_fake_device || clock == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    g_state.max_clock_calls += 1U;
    if (clockType == NVML_CLOCK_SM) {
        *clock = 3090U;
        return NVML_SUCCESS;
    }
    if (clockType == NVML_CLOCK_MEM) {
        *clock = 14001U;
        return NVML_SUCCESS;
    }
    return NVML_ERROR_INVALID_ARGUMENT;
}

int nvmlDeviceGetPowerUsage(void* device, unsigned int* power) {
    if (device != &g_fake_device || power == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    *power = 285500U;
    return NVML_SUCCESS;
}

int nvmlDeviceGetTemperature(void* device, int sensorType, unsigned int* temp) {
    if (device != &g_fake_device || temp == NULL || sensorType != NVML_TEMPERATURE_GPU) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    *temp = 62U;
    return NVML_SUCCESS;
}

int nvmlDeviceGetCurrentClocksEventReasons(void* device, unsigned long long* reasons) {
    if (device != &g_fake_device || reasons == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    if (g_state.reasons_fail != 0) {
        return NVML_ERROR_NOT_SUPPORTED;
    }
    *reasons = g_state.clocks_event_reasons;
    return NVML_SUCCESS;
}

int nvmlDeviceGetMemoryInfo_v2(void* device, nvmlMemory_v2_t* memory) {
    const unsigned int expected_version = (unsigned int)(sizeof(nvmlMemory_v2_t) | (2U << 24U));
    if (device != &g_fake_device || memory == NULL || memory->version != expected_version) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    if (g_state.mem_v2_fail != 0) {
        return NVML_ERROR_NOT_SUPPORTED;
    }
    memory->total = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    memory->reserved = 512ULL * 1024ULL * 1024ULL;
    memory->free = 30ULL * 1024ULL * 1024ULL * 1024ULL;
    memory->used = 1536ULL * 1024ULL * 1024ULL;
    return NVML_SUCCESS;
}

int nvmlDeviceGetMemoryInfo(void* device, nvmlMemory_t* memory) {
    if (device != &g_fake_device || memory == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    memory->total = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    memory->free = 30ULL * 1024ULL * 1024ULL * 1024ULL;
    memory->used = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    return NVML_SUCCESS;
}

int nvmlDeviceGetComputeRunningProcesses_v3(void* device, unsigned int* infoCount,
                                            nvmlProcessInfo_v2_t* infos) {
    if (device != &g_fake_device || infoCount == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    const unsigned int self_pid = (unsigned int)getpid();
    const unsigned int capacity = *infoCount;
    unsigned int total = 1U;
    if (g_state.compute_mode == 1) {
        total = 20U;
    } else if (g_state.compute_mode == 3) {
        total = 2U;
    }

    *infoCount = total;
    if (capacity < total) {
        return NVML_ERROR_INSUFFICIENT_SIZE;
    }
    if (infos == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    for (unsigned int i = 0; i < total; ++i) {
        infos[i].pid = self_pid + 100U + i;
        infos[i].usedGpuMemory = 16ULL * 1024ULL * 1024ULL;
        infos[i].gpuInstanceId = 0U;
        infos[i].computeInstanceId = 0U;
    }

    if (g_state.compute_mode == 0) {
        infos[0].pid = self_pid;
        infos[0].usedGpuMemory = 512ULL * 1024ULL * 1024ULL;
    } else if (g_state.compute_mode == 1) {
        infos[18].pid = self_pid;
        infos[18].usedGpuMemory = 768ULL * 1024ULL * 1024ULL;
    } else if (g_state.compute_mode == 2) {
        infos[0].pid = self_pid;
        infos[0].usedGpuMemory = ~0ULL;
    }
    return NVML_SUCCESS;
}

int nvmlDeviceGetGraphicsRunningProcesses_v3(void* device, unsigned int* infoCount,
                                             nvmlProcessInfo_v2_t* infos) {
    if (device != &g_fake_device || infoCount == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }

    const unsigned int capacity = *infoCount;
    const unsigned int total = g_state.graphics_count;
    *infoCount = total;
    if (total > capacity) {
        return NVML_ERROR_INSUFFICIENT_SIZE;
    }
    if (total > 0U && infos == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    for (unsigned int i = 0; i < total; ++i) {
        infos[i].pid = 4242U + i;
        infos[i].usedGpuMemory = 64ULL * 1024ULL * 1024ULL;
        infos[i].gpuInstanceId = 0U;
        infos[i].computeInstanceId = 0U;
    }
    return NVML_SUCCESS;
}

int nvmlDeviceGetBrand(void* device, unsigned int* type) {
    if (device != &g_fake_device || type == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    g_state.brand_calls += 1U;
    *type = g_state.brand;
    return NVML_SUCCESS;
}

int nvmlDeviceGetDisplayActive(void* device, unsigned int* isActive) {
    if (device != &g_fake_device || isActive == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    *isActive = g_state.display_active;
    return NVML_SUCCESS;
}

int nvmlDeviceGetCurrPcieLinkGeneration(void* device, unsigned int* currLinkGen) {
    if (device != &g_fake_device || currLinkGen == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    *currLinkGen = 5U;
    return NVML_SUCCESS;
}

int nvmlDeviceGetCurrPcieLinkWidth(void* device, unsigned int* currLinkWidth) {
    if (device != &g_fake_device || currLinkWidth == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    *currLinkWidth = 16U;
    return NVML_SUCCESS;
}

int nvmlDeviceGetMaxPcieLinkGeneration(void* device, unsigned int* maxLinkGen) {
    if (device != &g_fake_device || maxLinkGen == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    g_state.max_pcie_gen_calls += 1U;
    *maxLinkGen = 5U;
    return NVML_SUCCESS;
}

int nvmlDeviceGetMaxPcieLinkWidth(void* device, unsigned int* maxLinkWidth) {
    if (device != &g_fake_device || maxLinkWidth == NULL) {
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    g_state.max_pcie_width_calls += 1U;
    *maxLinkWidth = 16U;
    return NVML_SUCCESS;
}
