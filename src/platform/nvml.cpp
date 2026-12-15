#include "warpinfer/nvml.hpp"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace warpinfer {
namespace {

constexpr const char* kDefaultNvmlLibrary = "libnvidia-ml.so.1";
constexpr int kNvmlSuccess = 0;
constexpr int kNvmlErrorInsufficientSize = 7;
constexpr int kNvmlClockSm = 1;
constexpr int kNvmlClockMem = 2;
constexpr int kNvmlTemperatureGpu = 0;
constexpr unsigned int kNvmlDriverVersionBufSize = 80;
constexpr unsigned int kNvmlMemoryV2Version =
    static_cast<unsigned int>(sizeof(NvmlMemoryV2) | (2U << 24U));
constexpr double kBytesPerMib = 1024.0 * 1024.0;
constexpr size_t kInitialProcessBufSize = 16;
constexpr unsigned int kProcessBufSlack = 8U;

struct CachedDeviceStaticInfo {
    std::optional<uint32_t> brand;
    std::optional<uint32_t> max_sm_clock_mhz;
    std::optional<uint32_t> max_pcie_gen;
    std::optional<uint32_t> max_pcie_width;
};

struct TransparentStringHash {
    using is_transparent = void;

    [[nodiscard]] size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
};

template <typename Fn> bool load_symbol(DlHandle* handle, const char* name, Fn& out) noexcept {
    const auto* sym = ::dlsym(handle, name);
    if (sym == nullptr) {
        out = nullptr;
        return false;
    }
    static_assert(sizeof(out) == sizeof(sym));
    // ISO C++20/POSIX dlsym object-to-function pointer transfer without -Wpedantic UB.
    // NOLINTNEXTLINE(bugprone-bitwise-pointer-cast)
    std::memcpy(static_cast<void*>(&out), static_cast<const void*>(&sym), sizeof(out));
    return true;
}

template <typename QueryFn>
std::optional<uint32_t> query_device_uint(QueryFn fn, NvmlDevice* device) noexcept {
    if (fn == nullptr) {
        return std::nullopt;
    }
    unsigned int value = 0;
    if (fn(device, &value) != kNvmlSuccess) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(value);
}

template <typename IndexedQueryFn>
std::optional<uint32_t> query_indexed_uint(IndexedQueryFn fn, NvmlDevice* device,
                                           int index) noexcept {
    if (fn == nullptr) {
        return std::nullopt;
    }
    unsigned int value = 0;
    if (fn(device, index, &value) != kNvmlSuccess) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(value);
}

std::optional<double> find_self_vram_mib(std::span<const NvmlProcessInfoV2> infos) noexcept {
    const auto self_pid = static_cast<unsigned int>(::getpid());
    for (const auto& info : infos) {
        if (info.pid == self_pid && info.usedGpuMemory != ~0ULL) {
            return static_cast<double>(info.usedGpuMemory) / kBytesPerMib;
        }
    }
    return std::nullopt;
}

} // namespace

class NvmlSession::Backend {
  public:
    using InitFn = int (*)();
    using ShutdownFn = int (*)();
    using DriverVersionFn = int (*)(char*, unsigned int);
    using DeviceByPciBusIdFn = int (*)(const char*, NvmlDevice**);
    using ClockInfoFn = int (*)(NvmlDevice*, int, unsigned int*);
    using DeviceUintFn = int (*)(NvmlDevice*, unsigned int*);
    using TemperatureFn = int (*)(NvmlDevice*, int, unsigned int*);
    using ClocksEventReasonsFn = int (*)(NvmlDevice*, unsigned long long*);
    using MemoryInfoFn = int (*)(NvmlDevice*, NvmlMemory*);
    using MemoryInfoV2Fn = int (*)(NvmlDevice*, NvmlMemoryV2*);
    using ProcessesFn = int (*)(NvmlDevice*, unsigned int*, NvmlProcessInfoV2*);

    struct Symbols {
        InitFn fn_init = nullptr;
        ShutdownFn fn_shutdown = nullptr;
        DriverVersionFn fn_driver_version = nullptr;
        DeviceByPciBusIdFn fn_device_by_pci = nullptr;
        ClockInfoFn fn_clock_info = nullptr;
        ClockInfoFn fn_max_clock_info = nullptr;
        DeviceUintFn fn_power_usage = nullptr;
        TemperatureFn fn_temperature = nullptr;
        ClocksEventReasonsFn fn_clocks_event_reasons = nullptr;
        MemoryInfoFn fn_memory_info = nullptr;
        MemoryInfoV2Fn fn_memory_info_v2 = nullptr;
        ProcessesFn fn_compute_processes = nullptr;
        ProcessesFn fn_graphics_processes = nullptr;
        DeviceUintFn fn_brand = nullptr;
        DeviceUintFn fn_display_active = nullptr;
        DeviceUintFn fn_curr_pcie_gen = nullptr;
        DeviceUintFn fn_curr_pcie_width = nullptr;
        DeviceUintFn fn_max_pcie_gen = nullptr;
        DeviceUintFn fn_max_pcie_width = nullptr;
    };

    Backend(DlHandle* dl_handle, bool is_immortal) noexcept
        : handle_(dl_handle), immortal_(is_immortal) {
        load_symbol(handle_, "nvmlInit_v2", syms_.fn_init);
        load_symbol(handle_, "nvmlShutdown", syms_.fn_shutdown);
        load_symbol(handle_, "nvmlSystemGetDriverVersion", syms_.fn_driver_version);
        load_symbol(handle_, "nvmlDeviceGetHandleByPciBusId_v2", syms_.fn_device_by_pci);
        load_symbol(handle_, "nvmlDeviceGetClockInfo", syms_.fn_clock_info);
        load_symbol(handle_, "nvmlDeviceGetMaxClockInfo", syms_.fn_max_clock_info);
        load_symbol(handle_, "nvmlDeviceGetPowerUsage", syms_.fn_power_usage);
        load_symbol(handle_, "nvmlDeviceGetTemperature", syms_.fn_temperature);
        load_symbol(handle_, "nvmlDeviceGetCurrentClocksEventReasons",
                    syms_.fn_clocks_event_reasons);
        load_symbol(handle_, "nvmlDeviceGetMemoryInfo", syms_.fn_memory_info);
        load_symbol(handle_, "nvmlDeviceGetMemoryInfo_v2", syms_.fn_memory_info_v2);
        load_symbol(handle_, "nvmlDeviceGetComputeRunningProcesses_v3", syms_.fn_compute_processes);
        load_symbol(handle_, "nvmlDeviceGetGraphicsRunningProcesses_v3",
                    syms_.fn_graphics_processes);
        load_symbol(handle_, "nvmlDeviceGetBrand", syms_.fn_brand);
        load_symbol(handle_, "nvmlDeviceGetDisplayActive", syms_.fn_display_active);
        load_symbol(handle_, "nvmlDeviceGetCurrPcieLinkGeneration", syms_.fn_curr_pcie_gen);
        load_symbol(handle_, "nvmlDeviceGetCurrPcieLinkWidth", syms_.fn_curr_pcie_width);
        load_symbol(handle_, "nvmlDeviceGetMaxPcieLinkGeneration", syms_.fn_max_pcie_gen);
        load_symbol(handle_, "nvmlDeviceGetMaxPcieLinkWidth", syms_.fn_max_pcie_width);

        if (syms_.fn_init != nullptr && syms_.fn_shutdown != nullptr &&
            syms_.fn_init() == kNvmlSuccess) {
            initialized_ = true;
        }
    }

    ~Backend() noexcept {
        if (immortal_) {
            return;
        }
        if (initialized_ && syms_.fn_shutdown != nullptr) {
            syms_.fn_shutdown();
        }
        if (handle_ != nullptr) {
            ::dlclose(handle_);
        }
    }

    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;
    Backend(Backend&&) = delete;
    Backend& operator=(Backend&&) = delete;

    [[nodiscard]] bool initialized() const noexcept { return initialized_; }
    [[nodiscard]] const Symbols& syms() const noexcept { return syms_; }
    [[nodiscard]] const std::string& cached_driver_version() const noexcept {
        return cached_driver_version_;
    }

    [[nodiscard]] NvmlDevice* find_cached_pci_device(std::string_view key) const {
        const std::scoped_lock lock(cache_mu_);
        if (const auto it = pci_device_cache_.find(key); it != pci_device_cache_.end()) {
            return it->second;
        }
        return nullptr;
    }

    void cache_pci_device(std::string_view key, NvmlDevice* device) const {
        const std::scoped_lock lock(cache_mu_);
        pci_device_cache_.try_emplace(std::string(key), device);
    }

    template <typename QueryFn>
    [[nodiscard]] std::optional<uint32_t>
    query_cached_static_u32(NvmlDevice* device,
                            std::optional<uint32_t> CachedDeviceStaticInfo::* field,
                            QueryFn query_fn) const noexcept {
        std::optional<uint32_t> value;
        try {
            {
                const std::scoped_lock lock(cache_mu_);
                if (const auto it = static_device_cache_.find(device);
                    it != static_device_cache_.end() && (it->second.*field).has_value()) {
                    return it->second.*field;
                }
            }
            value = query_fn();
            if (!value.has_value()) {
                return std::nullopt;
            }
            const std::scoped_lock lock(cache_mu_);
            static_device_cache_[device].*field = value;
            return value;
        } catch (...) {
            return value.has_value() ? value : query_fn();
        }
    }

    template <typename Getter>
    [[nodiscard]] std::optional<uint32_t>
    query_cached_device_uint(NvmlDevice* device,
                             std::optional<uint32_t> CachedDeviceStaticInfo::* field,
                             Getter fn) const noexcept {
        if (fn == nullptr) {
            return std::nullopt;
        }
        return query_cached_static_u32(
            device, field, [fn, device]() noexcept { return query_device_uint(fn, device); });
    }

    [[nodiscard]] static std::shared_ptr<const Backend> create(const char* library_path,
                                                               bool is_immortal) noexcept {
        if (library_path == nullptr) {
            return {};
        }
        const int dl_flags =
            is_immortal ? (RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE) : (RTLD_LAZY | RTLD_LOCAL);
        auto* dl_handle = static_cast<DlHandle*>(::dlopen(library_path, dl_flags));
        if (dl_handle == nullptr) {
            return {};
        }
        std::shared_ptr<Backend> backend;
        try {
            backend = std::make_shared<Backend>(dl_handle, is_immortal);
        } catch (...) {
            if (!is_immortal) {
                ::dlclose(dl_handle);
            }
            return {};
        }
        if (!backend->initialized_) {
            return {};
        }
        try {
            backend->init_cached_driver_version();
        } catch (...) {
            backend->cached_driver_version_.clear();
        }
        return backend;
    }

    [[nodiscard]] static std::shared_ptr<const Backend> shared() noexcept {
        // Immortal heap root avoids static destruction order issues while staying LSan-reachable.
        static const auto* const kShared =
            new (std::nothrow) std::shared_ptr<const Backend>(create(kDefaultNvmlLibrary, true));
        return kShared != nullptr ? *kShared : std::shared_ptr<const Backend>{};
    }

  private:
    void init_cached_driver_version() {
        if (syms_.fn_driver_version == nullptr) {
            return;
        }
        std::array<char, kNvmlDriverVersionBufSize> buf{};
        if (syms_.fn_driver_version(buf.data(), kNvmlDriverVersionBufSize) != kNvmlSuccess) {
            return;
        }
        buf.back() = '\0';
        cached_driver_version_ = buf.data();
    }

    DlHandle* handle_ = nullptr;
    bool immortal_ = false;
    bool initialized_ = false;
    Symbols syms_{};
    std::string cached_driver_version_;
    mutable std::mutex cache_mu_;
    mutable std::unordered_map<std::string, NvmlDevice*, TransparentStringHash, std::equal_to<>>
        pci_device_cache_;
    mutable std::unordered_map<NvmlDevice*, CachedDeviceStaticInfo> static_device_cache_;
};

NvmlSession::NvmlSession(const char* library_path) noexcept {
    if (library_path == nullptr) {
        return;
    }
    if (std::strcmp(library_path, kDefaultNvmlLibrary) == 0) {
        backend_ = Backend::shared();
        return;
    }
    backend_ = Backend::create(library_path, false);
}

NvmlSession::~NvmlSession() noexcept = default;

const NvmlSession& NvmlSession::shared() noexcept {
    // Immortal heap root avoids static destruction order issues while staying LSan-reachable.
    static const auto* const kInstance = new (std::nothrow) NvmlSession();
    if (kInstance == nullptr) {
        std::abort();
    }
    return *kInstance;
}

bool NvmlSession::available() const noexcept {
    return backend_ != nullptr && backend_->initialized();
}

std::string NvmlSession::driver_version() const {
    if (!available()) {
        return {};
    }
    return backend_->cached_driver_version();
}

NvmlDevice* NvmlSession::device_by_pci_bus_id(const char* pci_bus_id) const noexcept {
    if (!available() || pci_bus_id == nullptr || backend_->syms().fn_device_by_pci == nullptr) {
        return nullptr;
    }
    const std::string_view key(pci_bus_id);
    NvmlDevice* device = nullptr;
    try {
        if (NvmlDevice* cached = backend_->find_cached_pci_device(key); cached != nullptr) {
            return cached;
        }
        if (backend_->syms().fn_device_by_pci(pci_bus_id, &device) != kNvmlSuccess ||
            device == nullptr) {
            return nullptr;
        }
        backend_->cache_pci_device(key, device);
        return device;
    } catch (...) {
        if (device != nullptr) {
            return device;
        }
        if (backend_->syms().fn_device_by_pci(pci_bus_id, &device) != kNvmlSuccess) {
            return nullptr;
        }
        return device;
    }
}

std::optional<NvmlSample> NvmlSession::sample_device(NvmlDevice* device) const noexcept {
    if (!available() || device == nullptr || backend_->syms().fn_clocks_event_reasons == nullptr) {
        return std::nullopt;
    }

    unsigned long long reasons = 0;
    if (backend_->syms().fn_clocks_event_reasons(device, &reasons) != kNvmlSuccess) {
        return std::nullopt;
    }

    NvmlSample sample;
    sample.clocks_event_reasons = static_cast<uint64_t>(reasons);
    sample.sm_clock_mhz =
        query_indexed_uint(backend_->syms().fn_clock_info, device, kNvmlClockSm).value_or(0U);
    sample.mem_clock_mhz =
        query_indexed_uint(backend_->syms().fn_clock_info, device, kNvmlClockMem).value_or(0U);
    if (const auto power_mw = query_device_uint(backend_->syms().fn_power_usage, device);
        power_mw.has_value()) {
        sample.power_w = static_cast<double>(*power_mw) / 1000.0;
    }
    sample.temp_c = query_indexed_uint(backend_->syms().fn_temperature, device, kNvmlTemperatureGpu)
                        .value_or(0U);
    return sample;
}

std::optional<NvmlMemoryBytes> NvmlSession::query_memory_bytes(NvmlDevice* device) const noexcept {
    if (!available() || device == nullptr) {
        return std::nullopt;
    }
    if (backend_->syms().fn_memory_info_v2 != nullptr) {
        NvmlMemoryV2 mem{};
        mem.version = kNvmlMemoryV2Version;
        if (backend_->syms().fn_memory_info_v2(device, &mem) == kNvmlSuccess) {
            return NvmlMemoryBytes{
                .total_bytes = static_cast<uint64_t>(mem.total),
                .reserved_bytes = static_cast<uint64_t>(mem.reserved),
                .free_bytes = static_cast<uint64_t>(mem.free),
                .used_bytes = static_cast<uint64_t>(mem.used),
                .has_reserved = true,
            };
        }
    }
    if (backend_->syms().fn_memory_info != nullptr) {
        NvmlMemory mem{};
        if (backend_->syms().fn_memory_info(device, &mem) == kNvmlSuccess) {
            return NvmlMemoryBytes{
                .total_bytes = static_cast<uint64_t>(mem.total),
                .reserved_bytes = 0,
                .free_bytes = static_cast<uint64_t>(mem.free),
                .used_bytes = static_cast<uint64_t>(mem.used),
                .has_reserved = false,
            };
        }
    }
    return std::nullopt;
}

std::optional<double> NvmlSession::query_total_vram_mib(NvmlDevice* device) const noexcept {
    const auto mem = query_memory_bytes(device);
    if (!mem.has_value()) {
        return std::nullopt;
    }
    return static_cast<double>(mem->total_bytes) / kBytesPerMib;
}

std::optional<double> NvmlSession::current_process_vram_mib(NvmlDevice* device) const {
    if (!available() || device == nullptr || backend_->syms().fn_compute_processes == nullptr) {
        return std::nullopt;
    }

    std::array<NvmlProcessInfoV2, kInitialProcessBufSize> stack_buf{};
    auto count = static_cast<unsigned int>(stack_buf.size());
    int status = backend_->syms().fn_compute_processes(device, &count, stack_buf.data());
    if (status == kNvmlSuccess) {
        return find_self_vram_mib(
            std::span(stack_buf).first(std::min<size_t>(count, stack_buf.size())));
    }
    if (status != kNvmlErrorInsufficientSize) {
        return std::nullopt;
    }

    std::vector<NvmlProcessInfoV2> heap_buf;
    // NVML updates count to the required length when returning NVML_ERROR_INSUFFICIENT_SIZE (7).
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (count > std::numeric_limits<unsigned int>::max() - kProcessBufSlack) {
            return std::nullopt;
        }
        heap_buf.resize(static_cast<size_t>(count) + kProcessBufSlack);
        count = static_cast<unsigned int>(heap_buf.size());
        status = backend_->syms().fn_compute_processes(device, &count, heap_buf.data());
        if (status != kNvmlErrorInsufficientSize) {
            break;
        }
    }

    if (status != kNvmlSuccess) {
        return std::nullopt;
    }
    return find_self_vram_mib(std::span(heap_buf).first(std::min<size_t>(count, heap_buf.size())));
}

std::optional<uint32_t> NvmlSession::query_brand(NvmlDevice* device) const noexcept {
    if (!available() || device == nullptr) {
        return std::nullopt;
    }
    return backend_->query_cached_device_uint(device, &CachedDeviceStaticInfo::brand,
                                              backend_->syms().fn_brand);
}

std::optional<bool> NvmlSession::query_display_active(NvmlDevice* device) const noexcept {
    if (!available() || device == nullptr) {
        return std::nullopt;
    }
    const auto state = query_device_uint(backend_->syms().fn_display_active, device);
    if (!state.has_value()) {
        return std::nullopt;
    }
    return *state == kNvmlFeatureEnabled;
}

std::optional<uint32_t>
NvmlSession::query_graphics_process_count(NvmlDevice* device) const noexcept {
    if (!available() || device == nullptr || backend_->syms().fn_graphics_processes == nullptr) {
        return std::nullopt;
    }
    unsigned int count = 1;
    NvmlProcessInfoV2 dummy{};
    if (const int status = backend_->syms().fn_graphics_processes(device, &count, &dummy);
        status == kNvmlSuccess || status == kNvmlErrorInsufficientSize) {
        return static_cast<uint32_t>(count);
    }
    return std::nullopt;
}

std::optional<uint32_t> NvmlSession::query_max_sm_clock_mhz(NvmlDevice* device) const noexcept {
    if (!available() || device == nullptr || backend_->syms().fn_max_clock_info == nullptr) {
        return std::nullopt;
    }
    return backend_->query_cached_static_u32(
        device, &CachedDeviceStaticInfo::max_sm_clock_mhz, [this, device]() noexcept {
            return query_indexed_uint(backend_->syms().fn_max_clock_info, device, kNvmlClockSm);
        });
}

std::optional<uint32_t> NvmlSession::query_active_sm_clock_mhz(NvmlDevice* device) const noexcept {
    if (!available() || device == nullptr) {
        return std::nullopt;
    }
    return query_indexed_uint(backend_->syms().fn_clock_info, device, kNvmlClockSm);
}

NvmlPcieLinkInfo NvmlSession::query_pcie_link(NvmlDevice* device) const noexcept {
    NvmlPcieLinkInfo info{};
    if (!available() || device == nullptr) {
        return info;
    }
    if (const auto curr_gen = query_device_uint(backend_->syms().fn_curr_pcie_gen, device);
        curr_gen.has_value()) {
        info.curr_gen = *curr_gen;
    }
    if (const auto curr_width = query_device_uint(backend_->syms().fn_curr_pcie_width, device);
        curr_width.has_value()) {
        info.curr_width = *curr_width;
    }
    if (const auto max_gen = backend_->query_cached_device_uint(
            device, &CachedDeviceStaticInfo::max_pcie_gen, backend_->syms().fn_max_pcie_gen);
        max_gen.has_value()) {
        info.max_gen = *max_gen;
    }
    if (const auto max_width = backend_->query_cached_device_uint(
            device, &CachedDeviceStaticInfo::max_pcie_width, backend_->syms().fn_max_pcie_width);
        max_width.has_value()) {
        info.max_width = *max_width;
    }
    return info;
}

} // namespace warpinfer
