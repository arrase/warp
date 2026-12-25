#pragma once

#include "warp.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace warp {

inline constexpr uint64_t kKiB = 1024ULL;
inline constexpr uint64_t kMiB = 1024ULL * kKiB;
inline constexpr uint64_t kGiB = 1024ULL * kMiB;
inline constexpr uint64_t kPageAlign4K = 4ULL * kKiB;
inline constexpr uint64_t kHugePageAlign2M = 2ULL * kMiB;

[[nodiscard]] constexpr uint64_t sat_sub_u64(uint64_t a, uint64_t b) noexcept {
    return a > b ? (a - b) : 0ULL;
}

[[nodiscard]] constexpr uint64_t ceil_div_u64(uint64_t n, uint64_t d) noexcept {
    if (n == 0ULL || d == 0ULL) {
        return 0ULL;
    }
    return ((n - 1ULL) / d) + 1ULL;
}

[[nodiscard]] constexpr uint64_t align_up_u64(uint64_t n, uint64_t align) noexcept {
    if (align <= 1ULL) {
        return n;
    }
    const uint64_t rem = n % align;
    if (rem == 0ULL) {
        return n;
    }
    const uint64_t add = align - rem;
    if (n > std::numeric_limits<uint64_t>::max() - add) {
        return std::numeric_limits<uint64_t>::max();
    }
    return n + add;
}

[[nodiscard]] constexpr uint64_t align_down_u64(uint64_t n, uint64_t align) noexcept {
    if (align <= 1ULL) {
        return n;
    }
    return n - (n % align);
}

[[nodiscard]] constexpr uint64_t pinned_driver_ram_overhead_bytes(uint64_t mapped_bytes) noexcept {
    return ceil_div_u64(mapped_bytes, 36ULL);
}

[[nodiscard]] constexpr uint64_t pinned_mmu_vram_overhead_bytes(uint64_t mapped_bytes) noexcept {
    return ceil_div_u64(mapped_bytes, 512ULL);
}

[[nodiscard]] constexpr bool cma_requires_nohugepage(uint64_t cma_free_bytes) noexcept {
    return cma_free_bytes > 0ULL;
}

[[nodiscard]] std::optional<std::string>
read_small_regular_file(const std::filesystem::path& path,
                        size_t max_bytes = static_cast<size_t>(256ULL * kKiB));

struct ProcMemInfo {
    uint64_t mem_total_bytes = 0;
    uint64_t mem_available_bytes = 0;
    uint64_t cma_total_bytes = 0;
    uint64_t cma_free_bytes = 0;
    bool valid = false;
};

[[nodiscard]] ProcMemInfo parse_proc_meminfo(std::string_view text) noexcept;
[[nodiscard]] ProcMemInfo read_proc_meminfo(const std::filesystem::path& path = "/proc/meminfo");

[[nodiscard]] uint64_t parse_proc_status_vmlck(std::string_view text) noexcept;
[[nodiscard]] uint64_t
read_proc_status_vmlck(const std::filesystem::path& path = "/proc/self/status");

[[nodiscard]] uint64_t query_rlimit_memlock_bytes() noexcept;

struct CgroupMemoryInfo {
    bool cgroup_limited = false;
    uint64_t limit_bytes = 0;
    uint64_t current_bytes = 0;
    uint64_t inactive_file_bytes = 0;
    uint64_t available_bytes = 0;
};

[[nodiscard]] std::optional<std::string>
parse_cgroup_v2_relpath(std::string_view proc_self_cgroup_text);
[[nodiscard]] std::optional<uint64_t> parse_cgroup_memory_limit(std::string_view text) noexcept;
[[nodiscard]] uint64_t parse_cgroup_inactive_file(std::string_view memory_stat_text) noexcept;

[[nodiscard]] CgroupMemoryInfo
probe_cgroup_v2_memory(const std::filesystem::path& proc_cgroup_path = "/proc/self/cgroup",
                       const std::filesystem::path& cgroup_root = "/sys/fs/cgroup");

struct HostMemorySnapshot {
    ProcMemInfo meminfo;
    CgroupMemoryInfo cgroup;
    uint64_t effective_host_total_bytes = 0;
    uint64_t effective_host_avail_bytes = 0;
    uint64_t os_ram_reserve_bytes = 0;
    uint64_t max_pinned_ram_budget_bytes = 0;
    uint64_t rlimit_memlock_bytes = 0;
    uint64_t vm_lck_bytes = 0;
    uint64_t rlimit_memlock_remaining_bytes = 0;
    uint64_t max_mlock_budget_bytes = 0;
    bool cma_nohugepage_required = false;
};

[[nodiscard]] HostMemorySnapshot compute_host_memory_budget(const ProcMemInfo& meminfo,
                                                            const CgroupMemoryInfo& cgroup,
                                                            uint64_t rlimit_memlock_bytes,
                                                            uint64_t vm_lck_bytes) noexcept;

[[nodiscard]] HostMemorySnapshot
probe_host_memory(const std::filesystem::path& meminfo_path = "/proc/meminfo",
                  const std::filesystem::path& status_path = "/proc/self/status",
                  const std::filesystem::path& proc_cgroup_path = "/proc/self/cgroup",
                  const std::filesystem::path& cgroup_root = "/sys/fs/cgroup");

using CmaFreeProvider = std::function<uint64_t()>;

namespace detail {
struct AccountingState;
} // namespace detail

class HostPinnedBudgetTracker;

class HostPinnedBlock {
  public:
    HostPinnedBlock() = default;
    ~HostPinnedBlock();

    HostPinnedBlock(const HostPinnedBlock&) = delete;
    HostPinnedBlock& operator=(const HostPinnedBlock&) = delete;

    HostPinnedBlock(HostPinnedBlock&& other) noexcept;
    HostPinnedBlock& operator=(HostPinnedBlock&& other) noexcept;

    [[nodiscard]] std::byte* data() noexcept { return ptr_; }
    [[nodiscard]] const std::byte* data() const noexcept { return ptr_; }
    [[nodiscard]] size_t logical_size() const noexcept { return logical_size_; }
    [[nodiscard]] size_t mapped_size() const noexcept { return mapped_size_; }
    [[nodiscard]] uint64_t driver_ram_overhead_bytes() const noexcept {
        return driver_ram_overhead_;
    }
    [[nodiscard]] uint64_t mmu_vram_overhead_bytes() const noexcept { return mmu_vram_overhead_; }
    [[nodiscard]] bool nohugepage_applied() const noexcept { return nohugepage_applied_; }
    [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

    void reset() noexcept;

  private:
    friend class HostPinnedBudgetTracker;

    HostPinnedBlock(std::byte* ptr, size_t logical_size, size_t mapped_size,
                    uint64_t driver_ram_overhead, uint64_t mmu_vram_overhead,
                    bool nohugepage_applied,
                    std::shared_ptr<detail::AccountingState> state) noexcept;

    std::byte* ptr_ = nullptr;
    size_t logical_size_ = 0;
    size_t mapped_size_ = 0;
    uint64_t driver_ram_overhead_ = 0;
    uint64_t mmu_vram_overhead_ = 0;
    bool nohugepage_applied_ = false;
    std::shared_ptr<detail::AccountingState> state_;
};

struct HostReserveOutcome {
    std::optional<HostPinnedBlock> block;
    warp_status_t status = WARP_OK;
    std::string error;

    [[nodiscard]] bool ok() const noexcept { return status == WARP_OK && block.has_value(); }
};

struct HostMlockContext;

struct HostMlockOps {
    HostMlockContext* ctx = nullptr;
    int (*mlock_fn)(HostMlockContext* ctx, const std::byte* addr, size_t len) noexcept = nullptr;
    int (*munlock_fn)(HostMlockContext* ctx, const std::byte* addr, size_t len) noexcept = nullptr;
    int (*munmap_fn)(HostMlockContext* ctx, std::byte* addr, size_t len) noexcept = nullptr;
    uint64_t (*query_rlimit_memlock)(HostMlockContext* ctx) noexcept = nullptr;
    uint64_t (*query_vm_lck)(HostMlockContext* ctx) = nullptr;
};

class HostMlockedBlock {
  public:
    HostMlockedBlock() = default;
    ~HostMlockedBlock();

    HostMlockedBlock(const HostMlockedBlock&) = delete;
    HostMlockedBlock& operator=(const HostMlockedBlock&) = delete;

    HostMlockedBlock(HostMlockedBlock&& other) noexcept;
    HostMlockedBlock& operator=(HostMlockedBlock&& other) noexcept;

    [[nodiscard]] std::byte* data() noexcept { return ptr_; }
    [[nodiscard]] const std::byte* data() const noexcept { return ptr_; }
    [[nodiscard]] size_t logical_size() const noexcept { return logical_size_; }
    [[nodiscard]] size_t mapped_size() const noexcept { return mapped_size_; }
    [[nodiscard]] bool is_mlocked() const noexcept { return is_mlocked_; }
    [[nodiscard]] bool nohugepage_applied() const noexcept { return nohugepage_applied_; }
    [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

    void reset() noexcept;

  private:
    friend class HostPinnedBudgetTracker;

    struct InitParams {
        std::byte* ptr = nullptr;
        size_t logical_size = 0;
        size_t mapped_size = 0;
        bool is_mlocked = false;
        bool nohugepage_applied = false;
        HostMlockOps ops{};
    };

    using MunlockFn = int (*)(HostMlockContext*, const std::byte*, size_t) noexcept;
    using MunmapFn = int (*)(HostMlockContext*, std::byte*, size_t) noexcept;

    HostMlockedBlock(const InitParams& params,
                     std::shared_ptr<detail::AccountingState> state) noexcept;

    std::byte* ptr_ = nullptr;
    size_t logical_size_ = 0;
    size_t mapped_size_ = 0;
    bool is_mlocked_ = false;
    bool nohugepage_applied_ = false;
    HostMlockContext* ops_ctx_ = nullptr;
    MunlockFn munlock_fn_ = nullptr;
    MunmapFn munmap_fn_ = nullptr;
    std::shared_ptr<detail::AccountingState> state_;
};

struct HostMlockedOutcome {
    std::optional<HostMlockedBlock> block;
    warp_status_t status = WARP_OK;
    std::string error;
    std::string warning;

    [[nodiscard]] bool ok() const noexcept { return status == WARP_OK && block.has_value(); }
};

class HostPinnedBudgetTracker {
  public:
    explicit HostPinnedBudgetTracker(uint64_t host_pinned_budget_bytes,
                                     uint64_t vram_mmu_budget_bytes = 0ULL,
                                     CmaFreeProvider cma_free_provider = {});
    ~HostPinnedBudgetTracker();

    HostPinnedBudgetTracker(const HostPinnedBudgetTracker&) = delete;
    HostPinnedBudgetTracker& operator=(const HostPinnedBudgetTracker&) = delete;
    HostPinnedBudgetTracker(HostPinnedBudgetTracker&&) = delete;
    HostPinnedBudgetTracker& operator=(HostPinnedBudgetTracker&&) = delete;

    [[nodiscard]] HostReserveOutcome reserve(size_t logical_size);
    [[nodiscard]] HostMlockedOutcome reserve_mlocked(size_t logical_size,
                                                     const HostMlockOps* ops = nullptr) const;

    [[nodiscard]] uint64_t active_pinned_bytes() const noexcept;
    [[nodiscard]] uint64_t peak_pinned_bytes() const noexcept;
    [[nodiscard]] uint64_t active_mlocked_bytes() const noexcept;
    [[nodiscard]] uint64_t peak_mlocked_bytes() const noexcept;
    [[nodiscard]] uint64_t active_parked_bytes() const noexcept;
    [[nodiscard]] uint64_t peak_parked_bytes() const noexcept;
    [[nodiscard]] uint64_t active_driver_ram_overhead_bytes() const noexcept;
    [[nodiscard]] uint64_t active_mmu_vram_overhead_bytes() const noexcept;
    [[nodiscard]] uint64_t host_pinned_budget_bytes() const noexcept;
    [[nodiscard]] uint64_t vram_mmu_budget_bytes() const noexcept;

    void reset_peak() noexcept;
    void set_budgets(uint64_t host_pinned_budget_bytes,
                     uint64_t vram_mmu_budget_bytes = 0ULL) noexcept;

  private:
    std::shared_ptr<detail::AccountingState> state_;
    CmaFreeProvider cma_free_provider_;
};

} // namespace warp
