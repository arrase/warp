#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace warpinfer {

// HwSlowdown (0x08) | SwThermalSlowdown (0x20) | HwThermalSlowdown (0x40) | HwPowerBrakeSlowdown (0x80).
// Explicitly excludes GpuIdle (0x01), ApplicationsClocksSetting (0x02), SwPowerCap (0x04),
// SyncBoost (0x10), and DisplayClockSetting (0x100).
inline constexpr uint64_t kNvmlThrottleMask = 0xE8ULL;

inline constexpr uint32_t kNvmlBrandUnknown = 0U;
inline constexpr uint32_t kNvmlBrandGeForce = 5U;
inline constexpr uint32_t kNvmlFeatureDisabled = 0U;
inline constexpr uint32_t kNvmlFeatureEnabled = 1U;

struct NvmlSample {
    uint32_t sm_clock_mhz = 0;
    uint32_t mem_clock_mhz = 0;
    double power_w = 0.0;
    uint32_t temp_c = 0;
    uint64_t clocks_event_reasons = 0;
};

struct NvmlTelemetry {
    uint32_t sm_clock_mhz_before = 0;
    uint32_t sm_clock_mhz_after = 0;
    uint32_t mem_clock_mhz_before = 0;
    uint32_t mem_clock_mhz_after = 0;
    double power_w_before = 0.0;
    double power_w_after = 0.0;
    uint32_t temp_c_before = 0;
    uint32_t temp_c_after = 0;
    uint64_t clocks_event_reasons = 0;
};

struct DlHandle;
struct NvmlDevice;

// Exact ABI layout of nvmlMemory_t from CUDA 13.1 nvml.h.
struct NvmlMemory {
    unsigned long long total = 0;
    unsigned long long free = 0;
    unsigned long long used = 0;
};

// Exact ABI layout of nvmlMemory_v2_t from CUDA 13.1 nvml.h.
struct NvmlMemoryV2 {
    unsigned int version = 0;
    unsigned long long total = 0;
    unsigned long long reserved = 0;
    unsigned long long free = 0;
    unsigned long long used = 0;
};

// Exact ABI layout of nvmlProcessInfo_v2_t from CUDA 13.1 nvml.h.
struct NvmlProcessInfoV2 {
    unsigned int pid = 0;
    unsigned long long usedGpuMemory = 0;
    unsigned int gpuInstanceId = 0;
    unsigned int computeInstanceId = 0;
};

struct NvmlMemoryBytes {
    uint64_t total_bytes = 0;
    uint64_t reserved_bytes = 0;
    uint64_t free_bytes = 0;
    uint64_t used_bytes = 0;
    bool has_reserved = false;
};

struct NvmlPcieLinkInfo {
    uint32_t curr_gen = 0;
    uint32_t curr_width = 0;
    uint32_t max_gen = 0;
    uint32_t max_width = 0;
};

class NvmlSession {
  public:
    explicit NvmlSession(const char* library_path = "libnvidia-ml.so.1") noexcept;
    ~NvmlSession() noexcept;

    NvmlSession(const NvmlSession&) = delete;
    NvmlSession& operator=(const NvmlSession&) = delete;
    NvmlSession(NvmlSession&&) = delete;
    NvmlSession& operator=(NvmlSession&&) = delete;

    [[nodiscard]] static const NvmlSession& shared() noexcept;

    [[nodiscard]] bool available() const noexcept;
    [[nodiscard]] std::string driver_version() const;
    [[nodiscard]] NvmlDevice* device_by_pci_bus_id(const char* pci_bus_id) const noexcept;
    [[nodiscard]] std::optional<NvmlSample> sample_device(NvmlDevice* device) const noexcept;
    [[nodiscard]] std::optional<NvmlMemoryBytes>
    query_memory_bytes(NvmlDevice* device) const noexcept;
    [[nodiscard]] std::optional<double> query_total_vram_mib(NvmlDevice* device) const noexcept;
    [[nodiscard]] std::optional<double> current_process_vram_mib(NvmlDevice* device) const;
    [[nodiscard]] std::optional<uint32_t> query_brand(NvmlDevice* device) const noexcept;
    [[nodiscard]] std::optional<bool> query_display_active(NvmlDevice* device) const noexcept;
    [[nodiscard]] std::optional<uint32_t>
    query_graphics_process_count(NvmlDevice* device) const noexcept;
    [[nodiscard]] std::optional<uint32_t> query_max_sm_clock_mhz(NvmlDevice* device) const noexcept;
    [[nodiscard]] std::optional<uint32_t>
    query_active_sm_clock_mhz(NvmlDevice* device) const noexcept;
    [[nodiscard]] NvmlPcieLinkInfo query_pcie_link(NvmlDevice* device) const noexcept;

  private:
    struct Backend;
    std::shared_ptr<const Backend> backend_;
};

[[nodiscard]] constexpr bool is_throttled(uint64_t clocks_event_reasons) noexcept {
    return (clocks_event_reasons & kNvmlThrottleMask) != 0;
}

[[nodiscard]] inline NvmlTelemetry make_telemetry(const NvmlSample& before,
                                                  const NvmlSample& after) noexcept {
    NvmlTelemetry t;
    t.sm_clock_mhz_before = before.sm_clock_mhz;
    t.sm_clock_mhz_after = after.sm_clock_mhz;
    t.mem_clock_mhz_before = before.mem_clock_mhz;
    t.mem_clock_mhz_after = after.mem_clock_mhz;
    t.power_w_before = before.power_w;
    t.power_w_after = after.power_w;
    t.temp_c_before = before.temp_c;
    t.temp_c_after = after.temp_c;
    t.clocks_event_reasons = before.clocks_event_reasons | after.clocks_event_reasons;
    return t;
}

} // namespace warpinfer
