#pragma once

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>

namespace warpinfer::prober_test {

class ScopedTempDir {
  public:
    ScopedTempDir() {
        static std::atomic<uint64_t> counter{0};
        const uint64_t id = counter.fetch_add(1U, std::memory_order_relaxed);
        path_ = std::filesystem::temp_directory_path() /
                ("warpinfer_test_prober_" + std::to_string(::getpid()) + "_" + std::to_string(id));
        std::filesystem::create_directories(path_);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
    ScopedTempDir(ScopedTempDir&&) = delete;
    ScopedTempDir& operator=(ScopedTempDir&&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

  private:
    std::filesystem::path path_;
};

inline void write_text_file(const std::filesystem::path& file_path, std::string_view content) {
    if (file_path.has_parent_path()) {
        std::filesystem::create_directories(file_path.parent_path());
    }
    std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open()) << "failed to open " << file_path;
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    ASSERT_TRUE(out.good()) << "failed to write " << file_path;
}

class FakeNvmlControl {
  public:
    explicit FakeNvmlControl(const char* library_path)
        : handle_(::dlopen(library_path, RTLD_LAZY | RTLD_LOCAL)) {
        if (handle_ == nullptr) {
            const char* const dl_err = ::dlerror();
            throw std::runtime_error(std::string("dlopen(fake_nvml) failed: ") +
                                     (dl_err != nullptr ? dl_err : "unknown error"));
        }
        try {
            reset = load_fn<void (*)()>("fake_nvml_reset");
            set_fail_init = load_fn<void (*)(int)>("fake_nvml_set_fail_init");
            set_mem_v2_fail = load_fn<void (*)(int)>("fake_nvml_set_mem_v2_fail");
            set_reasons_fail = load_fn<void (*)(int)>("fake_nvml_set_reasons_fail");
            set_clocks_event_reasons =
                load_fn<void (*)(unsigned long long)>("fake_nvml_set_clocks_event_reasons");
            set_compute_mode = load_fn<void (*)(int)>("fake_nvml_set_compute_mode");
            set_graphics_count = load_fn<void (*)(unsigned int)>("fake_nvml_set_graphics_count");
            set_display_active = load_fn<void (*)(unsigned int)>("fake_nvml_set_display_active");
            set_brand = load_fn<void (*)(unsigned int)>("fake_nvml_set_brand");
            get_shutdown_count = load_fn<unsigned int (*)()>("fake_nvml_get_shutdown_count");
            get_brand_calls = load_fn<unsigned int (*)()>("fake_nvml_get_brand_calls");
            get_driver_version_calls =
                load_fn<unsigned int (*)()>("fake_nvml_get_driver_version_calls");
            get_pci_lookup_calls = load_fn<unsigned int (*)()>("fake_nvml_get_pci_lookup_calls");
            get_max_clock_calls = load_fn<unsigned int (*)()>("fake_nvml_get_max_clock_calls");
            get_max_pcie_gen_calls =
                load_fn<unsigned int (*)()>("fake_nvml_get_max_pcie_gen_calls");
            get_max_pcie_width_calls =
                load_fn<unsigned int (*)()>("fake_nvml_get_max_pcie_width_calls");
        } catch (...) {
            (void)::dlclose(handle_);
            handle_ = nullptr;
            throw;
        }
        reset();
    }

#ifdef WARPINFER_FAKE_NVML_PATH
    FakeNvmlControl() : FakeNvmlControl(WARPINFER_FAKE_NVML_PATH) {}
#endif

    ~FakeNvmlControl() noexcept {
        if (reset != nullptr) {
            reset();
        }
        if (handle_ != nullptr) {
            (void)::dlclose(handle_);
        }
    }

    FakeNvmlControl(const FakeNvmlControl&) = delete;
    FakeNvmlControl& operator=(const FakeNvmlControl&) = delete;
    FakeNvmlControl(FakeNvmlControl&&) = delete;
    FakeNvmlControl& operator=(FakeNvmlControl&&) = delete;

    void (*reset)() = nullptr;
    void (*set_fail_init)(int) = nullptr;
    void (*set_mem_v2_fail)(int) = nullptr;
    void (*set_reasons_fail)(int) = nullptr;
    void (*set_clocks_event_reasons)(unsigned long long) = nullptr;
    void (*set_compute_mode)(int) = nullptr;
    void (*set_graphics_count)(unsigned int) = nullptr;
    void (*set_display_active)(unsigned int) = nullptr;
    void (*set_brand)(unsigned int) = nullptr;
    unsigned int (*get_shutdown_count)() = nullptr;
    unsigned int (*get_brand_calls)() = nullptr;
    unsigned int (*get_driver_version_calls)() = nullptr;
    unsigned int (*get_pci_lookup_calls)() = nullptr;
    unsigned int (*get_max_clock_calls)() = nullptr;
    unsigned int (*get_max_pcie_gen_calls)() = nullptr;
    unsigned int (*get_max_pcie_width_calls)() = nullptr;

  private:
    template <typename Fn> [[nodiscard]] Fn load_fn(const char* name) const {
        void* const sym = ::dlsym(handle_, name);
        if (sym == nullptr) {
            throw std::runtime_error(std::string("missing fake_nvml symbol: ") + name);
        }
        Fn fn = nullptr;
        static_assert(sizeof(fn) == sizeof(sym));
        // NOLINTNEXTLINE(bugprone-bitwise-pointer-cast)
        std::memcpy(static_cast<void*>(&fn), static_cast<const void*>(&sym), sizeof(fn));
        return fn;
    }

    void* handle_ = nullptr;
};

} // namespace warpinfer::prober_test
