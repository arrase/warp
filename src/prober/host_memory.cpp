#include "warp/host_memory.hpp"

#include "warp/noexcept_mutex_lock.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace warp {

namespace {

static_assert(sizeof(size_t) == sizeof(uint64_t), "Warp targets Linux x86-64 exclusively");

[[nodiscard]] constexpr bool is_ascii_space(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

[[nodiscard]] constexpr std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() && is_ascii_space(sv.front())) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && is_ascii_space(sv.back())) {
        sv.remove_suffix(1);
    }
    return sv;
}

[[nodiscard]] constexpr std::string_view slice_sv(std::string_view sv, size_t pos,
                                                  size_t count = std::string_view::npos) noexcept {
    if (pos >= sv.size()) {
        return {};
    }
    const size_t avail = sv.size() - pos;
    const size_t len = (count < avail) ? count : avail;
    return std::string_view(sv.data() + pos, len);
}

[[nodiscard]] constexpr std::string_view next_line(std::string_view text, size_t& pos) noexcept {
    const size_t nl = text.find('\n', pos);
    if (nl == std::string_view::npos) {
        const std::string_view line = slice_sv(text, pos);
        pos = text.size();
        return line;
    }
    const std::string_view line = slice_sv(text, pos, nl - pos);
    pos = nl + 1U;
    return line;
}

class ScopedFd {
  public:
    explicit ScopedFd(int fd) noexcept : fd_(fd) {}
    ~ScopedFd() noexcept {
        if (fd_ >= 0) {
            (void)::close(fd_);
        }
    }

    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ScopedFd(ScopedFd&&) = delete;
    ScopedFd& operator=(ScopedFd&&) = delete;

    [[nodiscard]] int get() const noexcept { return fd_; }
    [[nodiscard]] bool valid() const noexcept { return fd_ >= 0; }

  private:
    int fd_ = -1;
};

[[nodiscard]] ssize_t read_retry(int fd, std::span<char> buf) noexcept {
    ssize_t rc = 0;
    do {
        rc = ::read(fd, buf.data(), buf.size());
    } while (rc < 0 && errno == EINTR);
    return rc;
}

[[nodiscard]] std::optional<uint64_t> parse_u64_token(std::string_view token) noexcept {
    if (token.empty()) {
        return std::nullopt;
    }
    uint64_t value = 0;
    const char* const begin = token.data();
    const char* const end = begin + token.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) {
        return std::nullopt;
    }
    return value;
}

[[nodiscard]] constexpr uint64_t saturating_mul_u64(uint64_t value, uint64_t factor) noexcept {
    if (value == 0ULL || factor == 0ULL) {
        return 0ULL;
    }
    if (value > std::numeric_limits<uint64_t>::max() / factor) {
        return std::numeric_limits<uint64_t>::max();
    }
    return value * factor;
}

[[nodiscard]] constexpr std::optional<uint64_t> checked_add_u64(uint64_t a, uint64_t b) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return std::nullopt;
    }
    return a + b;
}

[[nodiscard]] constexpr std::optional<uint64_t> checked_add3_u64(uint64_t a, uint64_t b,
                                                                 uint64_t c) noexcept {
    const auto ab = checked_add_u64(a, b);
    if (!ab.has_value()) {
        return std::nullopt;
    }
    return checked_add_u64(*ab, c);
}

// Parses a /proc memory value (e.g. "32707748 kB", "1024 B", "16 mB", or unitless kB).
[[nodiscard]] std::optional<uint64_t> parse_proc_size_bytes(std::string_view raw) noexcept {
    const std::string_view trimmed = trim_ascii(raw);
    if (trimmed.empty()) {
        return std::nullopt;
    }

    size_t sep = 0;
    while (sep < trimmed.size() && !is_ascii_space(trimmed[sep])) {
        ++sep;
    }

    const auto numeric = parse_u64_token(slice_sv(trimmed, 0, sep));
    if (!numeric.has_value()) {
        return std::nullopt;
    }

    const std::string_view unit = trim_ascii(slice_sv(trimmed, sep));
    uint64_t factor = kKiB;
    if (unit == "B") {
        factor = 1ULL;
    } else if (unit == "mB" || unit == "MB" || unit == "MiB") {
        factor = kMiB;
    } else if (unit == "gB" || unit == "GB" || unit == "GiB") {
        factor = kGiB;
    } else if (!unit.empty() && unit != "kB" && unit != "KB" && unit != "KiB") {
        return std::nullopt;
    }

    return saturating_mul_u64(*numeric, factor);
}

void apply_meminfo_field(std::string_view key, std::string_view value_part,
                         ProcMemInfo& info) noexcept {
    uint64_t* target = nullptr;
    if (key == "MemTotal") {
        target = &info.mem_total_bytes;
    } else if (key == "MemAvailable") {
        target = &info.mem_available_bytes;
    } else if (key == "CmaTotal") {
        target = &info.cma_total_bytes;
    } else if (key == "CmaFree") {
        target = &info.cma_free_bytes;
    } else {
        return;
    }

    if (const auto bytes = parse_proc_size_bytes(value_part); bytes.has_value()) {
        *target = *bytes;
    }
}

[[nodiscard]] bool path_is_within_root(const std::filesystem::path& candidate,
                                       const std::filesystem::path& root) {
    auto root_it = root.begin();
    auto cand_it = candidate.begin();
    for (; root_it != root.end(); ++root_it, ++cand_it) {
        if (cand_it == candidate.end() || *cand_it != *root_it) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool has_invalid_relpath_component(const std::filesystem::path& rel_path) {
    return std::ranges::any_of(
        rel_path, [](const std::filesystem::path& part) { return part.empty() || part == ".."; });
}

[[nodiscard]] std::optional<std::filesystem::path>
resolve_cgroup_start_dir(const std::filesystem::path& canon_root, std::string_view relpath) {
    while (!relpath.empty() && relpath.front() == '/') {
        relpath.remove_prefix(1);
    }
    while (!relpath.empty() && relpath.back() == '/') {
        relpath.remove_suffix(1);
    }
    if (relpath.empty()) {
        return canon_root;
    }

    const std::filesystem::path rel_fs(relpath);
    if (has_invalid_relpath_component(rel_fs)) {
        return std::nullopt;
    }

    const std::filesystem::path candidate = canon_root / rel_fs;
    std::error_code ec;
    std::filesystem::path canon_candidate = std::filesystem::canonical(candidate, ec);
    if (ec) {
        // cgroupns=host mismatch: clean relpath absent under cgroup_root falls back to root.
        return canon_root;
    }
    if (!path_is_within_root(canon_candidate, canon_root)) {
        return std::nullopt;
    }
    if (!std::filesystem::is_directory(canon_candidate, ec) || ec) {
        return canon_root;
    }
    return canon_candidate;
}

[[nodiscard]] std::optional<uint64_t> read_u64_file(const std::filesystem::path& path) {
    const auto text = read_small_regular_file(path);
    if (!text.has_value()) {
        return std::nullopt;
    }
    return parse_u64_token(trim_ascii(*text));
}

void accumulate_cgroup_ancestor(const std::filesystem::path& dir, CgroupMemoryInfo& info) {
    const auto max_text = read_small_regular_file(dir / "memory.max");
    if (!max_text.has_value()) {
        return;
    }
    const auto limit_opt = parse_cgroup_memory_limit(*max_text);
    if (!limit_opt.has_value()) {
        return;
    }
    const uint64_t limit = *limit_opt;

    // Fail closed: if memory.max is finite but memory.current fails to read or parse,
    // assume usage equals limit (0 available) rather than 0 used.
    uint64_t current = limit;
    uint64_t inactive_file = 0;
    if (const auto parsed_cur = read_u64_file(dir / "memory.current"); parsed_cur.has_value()) {
        current = *parsed_cur;
        if (const auto stat_text = read_small_regular_file(dir / "memory.stat");
            stat_text.has_value()) {
            inactive_file = parse_cgroup_inactive_file(*stat_text);
        }
    }

    const uint64_t effective_used = sat_sub_u64(current, inactive_file);
    const uint64_t ancestor_avail = sat_sub_u64(limit, effective_used);

    if (!info.cgroup_limited) {
        info.cgroup_limited = true;
        info.limit_bytes = limit;
        info.available_bytes = ancestor_avail;
        info.current_bytes = current;
        info.inactive_file_bytes = inactive_file;
        return;
    }

    info.limit_bytes = std::min(info.limit_bytes, limit);
    if (ancestor_avail < info.available_bytes) {
        info.available_bytes = ancestor_avail;
        info.current_bytes = current;
        info.inactive_file_bytes = inactive_file;
    }
}

[[nodiscard]] std::string errno_message(int err) {
    return std::error_code(err, std::generic_category()).message();
}

[[nodiscard]] HostReserveOutcome make_reserve_failure(warp_status_t status, std::string msg) {
    return HostReserveOutcome{
        .block = std::nullopt,
        .status = status,
        .error = std::move(msg),
    };
}

[[nodiscard]] HostMlockedOutcome make_mlocked_failure(warp_status_t status, std::string msg) {
    return HostMlockedOutcome{
        .block = std::nullopt,
        .status = status,
        .error = std::move(msg),
        .warning = {},
    };
}

[[nodiscard]] int default_mlock_fn(HostMlockContext* /*ctx*/, const std::byte* addr,
                                   size_t len) noexcept {
    return ::mlock(addr, len);
}

[[nodiscard]] int default_munlock_fn(HostMlockContext* /*ctx*/, const std::byte* addr,
                                     size_t len) noexcept {
    return ::munlock(addr, len);
}

[[nodiscard]] int default_munmap_fn(HostMlockContext* /*ctx*/, std::byte* addr,
                                    size_t len) noexcept {
    return ::munmap(addr, len);
}

[[nodiscard]] uint64_t default_query_rlimit_memlock(HostMlockContext* /*ctx*/) noexcept {
    return query_rlimit_memlock_bytes();
}

[[nodiscard]] uint64_t default_query_vm_lck(HostMlockContext* /*ctx*/) {
    return read_proc_status_vmlck();
}

[[nodiscard]] HostMlockOps resolve_mlock_ops(const HostMlockOps* ops) noexcept {
    HostMlockOps resolved;
    if (ops != nullptr) {
        resolved = *ops;
    }
    if (resolved.mlock_fn == nullptr) {
        resolved.mlock_fn = &default_mlock_fn;
    }
    if (resolved.munlock_fn == nullptr) {
        resolved.munlock_fn = &default_munlock_fn;
    }
    if (resolved.munmap_fn == nullptr) {
        resolved.munmap_fn = &default_munmap_fn;
    }
    if (resolved.query_rlimit_memlock == nullptr) {
        resolved.query_rlimit_memlock = &default_query_rlimit_memlock;
    }
    if (resolved.query_vm_lck == nullptr) {
        resolved.query_vm_lck = &default_query_vm_lck;
    }
    return resolved;
}

[[nodiscard]] bool needs_nohugepage_advice(const CmaFreeProvider& provider) {
    if (provider) {
        return cma_requires_nohugepage(provider());
    }
    const ProcMemInfo mem = read_proc_meminfo();
    return !mem.valid || cma_requires_nohugepage(mem.cma_free_bytes);
}

struct MmapResult {
    std::byte* ptr = nullptr;
    int err = 0;
};

[[nodiscard]] MmapResult mmap_aligned_2m(size_t mapped_size) noexcept {
    const size_t reserve_size = mapped_size + static_cast<size_t>(kHugePageAlign2M);
    void* const raw =
        ::mmap(nullptr, reserve_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        return {.ptr = nullptr, .err = errno};
    }

    const auto base_addr = std::bit_cast<uintptr_t>(raw);
    const auto aligned_addr = static_cast<uintptr_t>(align_up_u64(base_addr, kHugePageAlign2M));
    const auto prefix = static_cast<size_t>(aligned_addr - base_addr);
    const size_t suffix = reserve_size - prefix - mapped_size;

    auto* const base_bytes = static_cast<std::byte*>(raw);
    std::byte* const aligned_ptr = base_bytes + prefix;

    if (prefix > 0U) {
        (void)::munmap(base_bytes, prefix);
    }
    if (suffix > 0U) {
        (void)::munmap(aligned_ptr + mapped_size, suffix);
    }
    return {.ptr = aligned_ptr, .err = 0};
}

struct DefaultMunmap {
    void operator()(std::byte* ptr, size_t size) const noexcept { (void)::munmap(ptr, size); }
};

template <typename MunmapFn = DefaultMunmap> class MmapGuard {
  public:
    MmapGuard(std::byte* ptr, size_t size) noexcept : ptr_(ptr), size_(size), munmap_fn_{} {}
    MmapGuard(std::byte* ptr, size_t size, MunmapFn munmap_fn) noexcept
        : ptr_(ptr), size_(size), munmap_fn_(std::move(munmap_fn)) {}
    ~MmapGuard() noexcept {
        if (ptr_ != nullptr) {
            munmap_fn_(ptr_, size_);
        }
    }

    MmapGuard(const MmapGuard&) = delete;
    MmapGuard& operator=(const MmapGuard&) = delete;
    MmapGuard(MmapGuard&&) = delete;
    MmapGuard& operator=(MmapGuard&&) = delete;

    [[nodiscard]] std::byte* get() const noexcept { return ptr_; }

    [[nodiscard]] std::byte* release() noexcept {
        std::byte* const out = ptr_;
        ptr_ = nullptr;
        size_ = 0U;
        return out;
    }

  private:
    std::byte* ptr_ = nullptr;
    size_t size_ = 0U;
    [[no_unique_address]] MunmapFn munmap_fn_;
};

} // namespace

namespace detail {

struct AccountingState {
    std::mutex mu;
    std::atomic<uint64_t> host_pinned_budget_bytes{0};
    std::atomic<uint64_t> vram_mmu_budget_bytes{0};
    std::atomic<uint64_t> active_pinned_bytes{0};
    std::atomic<uint64_t> peak_pinned_bytes{0};
    std::atomic<uint64_t> active_mlocked_bytes{0};
    std::atomic<uint64_t> peak_mlocked_bytes{0};
    std::atomic<uint64_t> active_parked_bytes{0};
    std::atomic<uint64_t> peak_parked_bytes{0};
    std::atomic<uint64_t> active_driver_ram_overhead_bytes{0};
    std::atomic<uint64_t> active_mmu_vram_overhead_bytes{0};
    uint64_t pending_pinned_bytes = 0;
    uint64_t pending_driver_ram_overhead_bytes = 0;
    uint64_t pending_mmu_vram_overhead_bytes = 0;
    uint64_t pending_parked_bytes = 0;
    uint64_t pending_mlocked_bytes = 0;

    AccountingState(uint64_t host_budget, uint64_t mmu_budget) noexcept
        : host_pinned_budget_bytes(host_budget), vram_mmu_budget_bytes(mmu_budget) {}

    void release_pending(uint64_t mapped_size, uint64_t driver_ram, uint64_t mmu_vram) noexcept {
        const NoexceptMutexLock lock(mu);
        pending_pinned_bytes = sat_sub_u64(pending_pinned_bytes, mapped_size);
        pending_driver_ram_overhead_bytes =
            sat_sub_u64(pending_driver_ram_overhead_bytes, driver_ram);
        pending_mmu_vram_overhead_bytes = sat_sub_u64(pending_mmu_vram_overhead_bytes, mmu_vram);
    }

    void commit_pending(uint64_t mapped_size, uint64_t driver_ram, uint64_t mmu_vram) noexcept {
        const NoexceptMutexLock lock(mu);
        pending_pinned_bytes = sat_sub_u64(pending_pinned_bytes, mapped_size);
        pending_driver_ram_overhead_bytes =
            sat_sub_u64(pending_driver_ram_overhead_bytes, driver_ram);
        pending_mmu_vram_overhead_bytes = sat_sub_u64(pending_mmu_vram_overhead_bytes, mmu_vram);

        const uint64_t next_active = active_pinned_bytes.load() + mapped_size;
        const uint64_t next_driver = active_driver_ram_overhead_bytes.load() + driver_ram;
        const uint64_t next_mmu = active_mmu_vram_overhead_bytes.load() + mmu_vram;

        active_pinned_bytes.store(next_active);
        active_driver_ram_overhead_bytes.store(next_driver);
        active_mmu_vram_overhead_bytes.store(next_mmu);

        const uint64_t cur_peak = peak_pinned_bytes.load();
        if (next_active > cur_peak) {
            peak_pinned_bytes.store(next_active);
        }
    }

    void release_active(uint64_t mapped_size, uint64_t driver_ram, uint64_t mmu_vram) noexcept {
        const NoexceptMutexLock lock(mu);
        active_pinned_bytes.store(sat_sub_u64(active_pinned_bytes.load(), mapped_size));
        active_driver_ram_overhead_bytes.store(
            sat_sub_u64(active_driver_ram_overhead_bytes.load(), driver_ram));
        active_mmu_vram_overhead_bytes.store(
            sat_sub_u64(active_mmu_vram_overhead_bytes.load(), mmu_vram));
    }

    void release_pending_parked(uint64_t mapped_size) noexcept {
        const NoexceptMutexLock lock(mu);
        pending_parked_bytes = sat_sub_u64(pending_parked_bytes, mapped_size);
    }

    void release_pending_mlock(uint64_t mlock_bytes) noexcept {
        const NoexceptMutexLock lock(mu);
        pending_mlocked_bytes = sat_sub_u64(pending_mlocked_bytes, mlock_bytes);
    }

    void commit_pending_parked(uint64_t mapped_size, uint64_t pending_mlock_bytes,
                               bool is_mlocked) noexcept {
        const NoexceptMutexLock lock(mu);
        pending_parked_bytes = sat_sub_u64(pending_parked_bytes, mapped_size);
        pending_mlocked_bytes = sat_sub_u64(pending_mlocked_bytes, pending_mlock_bytes);

        const uint64_t next_parked = active_parked_bytes.load() + mapped_size;
        active_parked_bytes.store(next_parked);
        if (next_parked > peak_parked_bytes.load()) {
            peak_parked_bytes.store(next_parked);
        }

        if (is_mlocked) {
            const uint64_t next_mlocked = active_mlocked_bytes.load() + mapped_size;
            active_mlocked_bytes.store(next_mlocked);
            if (next_mlocked > peak_mlocked_bytes.load()) {
                peak_mlocked_bytes.store(next_mlocked);
            }
        }
    }

    void release_active_parked(uint64_t mapped_size, bool is_mlocked) noexcept {
        const NoexceptMutexLock lock(mu);
        active_parked_bytes.store(sat_sub_u64(active_parked_bytes.load(), mapped_size));
        if (is_mlocked) {
            active_mlocked_bytes.store(sat_sub_u64(active_mlocked_bytes.load(), mapped_size));
        }
    }
};

} // namespace detail

namespace {

[[nodiscard]] std::optional<std::string> admit_pending_reservation(detail::AccountingState& state,
                                                                   uint64_t mapped_size,
                                                                   uint64_t driver_ram,
                                                                   uint64_t mmu_vram) {
    const std::scoped_lock lock(state.mu);
    const uint64_t cur_pinned = state.active_pinned_bytes.load();
    const uint64_t cur_driver = state.active_driver_ram_overhead_bytes.load();
    const uint64_t cur_parked = state.active_parked_bytes.load();
    const uint64_t cur_mmu = state.active_mmu_vram_overhead_bytes.load();
    const uint64_t host_budget = state.host_pinned_budget_bytes.load();
    const uint64_t mmu_budget = state.vram_mmu_budget_bytes.load();

    const auto total_pinned = checked_add3_u64(cur_pinned, state.pending_pinned_bytes, mapped_size);
    const auto total_driver =
        checked_add3_u64(cur_driver, state.pending_driver_ram_overhead_bytes, driver_ram);
    const auto total_parked = checked_add_u64(cur_parked, state.pending_parked_bytes);
    if (!total_pinned.has_value() || !total_driver.has_value() || !total_parked.has_value()) {
        return std::string("host pinned RAM accounting overflow");
    }
    if (const auto total_host = checked_add3_u64(*total_pinned, *total_driver, *total_parked);
        !total_host.has_value() || *total_host > host_budget) {
        return std::string("host pinned RAM budget exceeded");
    }

    const auto total_mmu =
        checked_add3_u64(cur_mmu, state.pending_mmu_vram_overhead_bytes, mmu_vram);
    if (!total_mmu.has_value()) {
        return std::string("VRAM MMU accounting overflow");
    }
    if (mmu_budget > 0ULL && *total_mmu > mmu_budget) {
        return std::string("VRAM MMU page-table budget exceeded");
    }

    state.pending_pinned_bytes += mapped_size;
    state.pending_driver_ram_overhead_bytes += driver_ram;
    state.pending_mmu_vram_overhead_bytes += mmu_vram;
    return std::nullopt;
}

[[nodiscard]] std::optional<std::string> admit_pending_parked(detail::AccountingState& state,
                                                              uint64_t mapped_size) {
    const std::scoped_lock lock(state.mu);
    const uint64_t cur_pinned = state.active_pinned_bytes.load();
    const uint64_t cur_driver = state.active_driver_ram_overhead_bytes.load();
    const uint64_t cur_parked = state.active_parked_bytes.load();
    const uint64_t host_budget = state.host_pinned_budget_bytes.load();

    const auto total_pinned = checked_add_u64(cur_pinned, state.pending_pinned_bytes);
    const auto total_driver = checked_add_u64(cur_driver, state.pending_driver_ram_overhead_bytes);
    const auto total_parked = checked_add3_u64(cur_parked, state.pending_parked_bytes, mapped_size);
    if (!total_pinned.has_value() || !total_driver.has_value() || !total_parked.has_value()) {
        return std::string("host RAM accounting overflow");
    }
    if (const auto total_host = checked_add3_u64(*total_pinned, *total_driver, *total_parked);
        !total_host.has_value() || *total_host > host_budget) {
        return std::string("host RAM budget exceeded");
    }

    state.pending_parked_bytes += mapped_size;
    return std::nullopt;
}

class PendingParkedGuard {
  public:
    PendingParkedGuard(detail::AccountingState& state, uint64_t mapped_size) noexcept
        : state_(&state), mapped_size_(mapped_size) {}

    ~PendingParkedGuard() noexcept {
        if (state_ != nullptr) {
            state_->release_pending_parked(mapped_size_);
        }
    }

    PendingParkedGuard(const PendingParkedGuard&) = delete;
    PendingParkedGuard& operator=(const PendingParkedGuard&) = delete;
    PendingParkedGuard(PendingParkedGuard&&) = delete;
    PendingParkedGuard& operator=(PendingParkedGuard&&) = delete;

    void dismiss() noexcept { state_ = nullptr; }

  private:
    detail::AccountingState* state_ = nullptr;
    uint64_t mapped_size_ = 0;
};

class PendingMlockGuard {
  public:
    PendingMlockGuard(detail::AccountingState& state, uint64_t mlock_bytes) noexcept
        : state_((mlock_bytes > 0ULL) ? &state : nullptr), mlock_bytes_(mlock_bytes) {}

    ~PendingMlockGuard() noexcept {
        if (state_ != nullptr) {
            state_->release_pending_mlock(mlock_bytes_);
        }
    }

    PendingMlockGuard(const PendingMlockGuard&) = delete;
    PendingMlockGuard& operator=(const PendingMlockGuard&) = delete;
    PendingMlockGuard(PendingMlockGuard&&) = delete;
    PendingMlockGuard& operator=(PendingMlockGuard&&) = delete;

    void dismiss() noexcept { state_ = nullptr; }

  private:
    detail::AccountingState* state_ = nullptr;
    uint64_t mlock_bytes_ = 0;
};

class PendingReleaseGuard {
  public:
    PendingReleaseGuard(detail::AccountingState& state, uint64_t mapped_size, uint64_t driver_ram,
                        uint64_t mmu_vram) noexcept
        : state_(&state), mapped_size_(mapped_size), driver_ram_(driver_ram), mmu_vram_(mmu_vram) {}

    ~PendingReleaseGuard() noexcept {
        if (state_ != nullptr) {
            state_->release_pending(mapped_size_, driver_ram_, mmu_vram_);
        }
    }

    PendingReleaseGuard(const PendingReleaseGuard&) = delete;
    PendingReleaseGuard& operator=(const PendingReleaseGuard&) = delete;
    PendingReleaseGuard(PendingReleaseGuard&&) = delete;
    PendingReleaseGuard& operator=(PendingReleaseGuard&&) = delete;

    void dismiss() noexcept { state_ = nullptr; }

  private:
    detail::AccountingState* state_ = nullptr;
    uint64_t mapped_size_ = 0;
    uint64_t driver_ram_ = 0;
    uint64_t mmu_vram_ = 0;
};

} // namespace

std::optional<std::string> read_small_regular_file(const std::filesystem::path& path,
                                                   size_t max_bytes) {
    // O_NOFOLLOW blocks symlinked target files while allowing intermediate symlinks (/proc/self).
    const ScopedFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    if (!fd.valid()) {
        return std::nullopt;
    }

    if (struct stat st{}; ::fstat(fd.get(), &st) != 0 || !S_ISREG(st.st_mode)) {
        return std::nullopt;
    }

    std::string content;
    std::array<char, 4096> buf{};
    while (true) {
        const ssize_t rc = read_retry(fd.get(), buf);
        if (rc < 0) {
            return std::nullopt;
        }
        if (rc == 0) {
            return content;
        }
        const auto n = static_cast<size_t>(rc);
        if (n > max_bytes - content.size()) {
            return std::nullopt;
        }
        content.append(buf.data(), n);
    }
}

ProcMemInfo parse_proc_meminfo(std::string_view text) noexcept {
    ProcMemInfo info;
    size_t pos = 0;
    while (pos < text.size()) {
        const std::string_view line = next_line(text, pos);
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) {
            continue;
        }
        apply_meminfo_field(trim_ascii(slice_sv(line, 0, colon)), slice_sv(line, colon + 1U), info);
    }

    info.valid = (info.mem_total_bytes > 0ULL);
    return info;
}

ProcMemInfo read_proc_meminfo(const std::filesystem::path& path) {
    const auto text = read_small_regular_file(path);
    if (!text.has_value()) {
        return ProcMemInfo{};
    }
    return parse_proc_meminfo(*text);
}

uint64_t parse_proc_status_vmlck(std::string_view text) noexcept {
    size_t pos = 0;
    while (pos < text.size()) {
        const std::string_view line = next_line(text, pos);
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) {
            continue;
        }
        if (trim_ascii(slice_sv(line, 0, colon)) != "VmLck") {
            continue;
        }
        return parse_proc_size_bytes(slice_sv(line, colon + 1U)).value_or(0ULL);
    }
    return 0ULL;
}

uint64_t read_proc_status_vmlck(const std::filesystem::path& path) {
    const auto text = read_small_regular_file(path);
    if (!text.has_value()) {
        return 0ULL;
    }
    return parse_proc_status_vmlck(*text);
}

uint64_t query_rlimit_memlock_bytes() noexcept {
    struct rlimit rl{};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
        return 0ULL;
    }
    if (rl.rlim_cur == RLIM_INFINITY) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(rl.rlim_cur);
}

std::optional<std::string> parse_cgroup_v2_relpath(std::string_view proc_self_cgroup_text) {
    size_t pos = 0;
    while (pos < proc_self_cgroup_text.size()) {
        const std::string_view trimmed = trim_ascii(next_line(proc_self_cgroup_text, pos));
        if (!trimmed.starts_with("0::")) {
            continue;
        }
        const std::string_view rel = trim_ascii(slice_sv(trimmed, 3U));
        if (rel.empty()) {
            return std::string("/");
        }
        return std::string(rel);
    }
    return std::nullopt;
}

std::optional<uint64_t> parse_cgroup_memory_limit(std::string_view text) noexcept {
    const std::string_view trimmed = trim_ascii(text);
    if (trimmed.empty() || trimmed == "max") {
        return std::nullopt;
    }
    return parse_u64_token(trimmed);
}

uint64_t parse_cgroup_inactive_file(std::string_view memory_stat_text) noexcept {
    size_t pos = 0;
    while (pos < memory_stat_text.size()) {
        const std::string_view trimmed = trim_ascii(next_line(memory_stat_text, pos));
        size_t sep = 0;
        while (sep < trimmed.size() && !is_ascii_space(trimmed[sep])) {
            ++sep;
        }
        if (slice_sv(trimmed, 0, sep) != "inactive_file") {
            continue;
        }
        return parse_u64_token(trim_ascii(slice_sv(trimmed, sep))).value_or(0ULL);
    }
    return 0ULL;
}

CgroupMemoryInfo probe_cgroup_v2_memory(const std::filesystem::path& proc_cgroup_path,
                                        const std::filesystem::path& cgroup_root) {
    CgroupMemoryInfo info;
    std::error_code ec;
    const std::filesystem::path canon_root = std::filesystem::canonical(cgroup_root, ec);
    if (ec) {
        return info;
    }
    if (!std::filesystem::is_directory(canon_root, ec) || ec) {
        return info;
    }

    const auto proc_text = read_small_regular_file(proc_cgroup_path);
    if (!proc_text.has_value()) {
        return info;
    }

    const auto relpath = parse_cgroup_v2_relpath(*proc_text);
    if (!relpath.has_value()) {
        return info;
    }

    const auto start_dir = resolve_cgroup_start_dir(canon_root, *relpath);
    if (!start_dir.has_value()) {
        return info;
    }

    std::filesystem::path dir = *start_dir;
    while (true) {
        accumulate_cgroup_ancestor(dir, info);
        std::filesystem::path parent = dir.parent_path();
        if (dir == canon_root || parent == dir || parent.empty()) {
            break;
        }
        dir = std::move(parent);
    }

    return info;
}

HostMemorySnapshot compute_host_memory_budget(const ProcMemInfo& meminfo,
                                              const CgroupMemoryInfo& cgroup,
                                              uint64_t rlimit_memlock_bytes,
                                              uint64_t vm_lck_bytes) noexcept {
    HostMemorySnapshot snap;
    snap.meminfo = meminfo;
    snap.cgroup = cgroup;
    snap.effective_host_total_bytes = cgroup.cgroup_limited
                                          ? std::min(meminfo.mem_total_bytes, cgroup.limit_bytes)
                                          : meminfo.mem_total_bytes;
    snap.effective_host_avail_bytes =
        cgroup.cgroup_limited ? std::min(meminfo.mem_available_bytes, cgroup.available_bytes)
                              : meminfo.mem_available_bytes;
    snap.os_ram_reserve_bytes =
        std::clamp(snap.effective_host_total_bytes / 10ULL, 2ULL * kGiB, 8ULL * kGiB);
    snap.max_pinned_ram_budget_bytes =
        sat_sub_u64(snap.effective_host_avail_bytes, snap.os_ram_reserve_bytes);
    snap.rlimit_memlock_bytes = rlimit_memlock_bytes;
    snap.vm_lck_bytes = vm_lck_bytes;
    snap.rlimit_memlock_remaining_bytes =
        (rlimit_memlock_bytes == std::numeric_limits<uint64_t>::max())
            ? std::numeric_limits<uint64_t>::max()
            : sat_sub_u64(rlimit_memlock_bytes, vm_lck_bytes);
    snap.max_mlock_budget_bytes =
        std::min(snap.max_pinned_ram_budget_bytes, snap.rlimit_memlock_remaining_bytes);
    snap.cma_nohugepage_required = cma_requires_nohugepage(meminfo.cma_free_bytes);
    return snap;
}

HostMemorySnapshot probe_host_memory(const std::filesystem::path& meminfo_path,
                                     const std::filesystem::path& status_path,
                                     const std::filesystem::path& proc_cgroup_path,
                                     const std::filesystem::path& cgroup_root) {
    const ProcMemInfo meminfo = read_proc_meminfo(meminfo_path);
    const CgroupMemoryInfo cgroup = probe_cgroup_v2_memory(proc_cgroup_path, cgroup_root);
    const uint64_t rlimit_memlock = query_rlimit_memlock_bytes();
    const uint64_t vm_lck = read_proc_status_vmlck(status_path);
    return compute_host_memory_budget(meminfo, cgroup, rlimit_memlock, vm_lck);
}

// ---- HostPinnedBlock ----

HostPinnedBlock::HostPinnedBlock(std::byte* ptr, size_t logical_size, size_t mapped_size,
                                 uint64_t driver_ram_overhead, uint64_t mmu_vram_overhead,
                                 bool nohugepage_applied,
                                 std::shared_ptr<detail::AccountingState> state) noexcept
    : ptr_(ptr), logical_size_(logical_size), mapped_size_(mapped_size),
      driver_ram_overhead_(driver_ram_overhead), mmu_vram_overhead_(mmu_vram_overhead),
      nohugepage_applied_(nohugepage_applied), state_(std::move(state)) {}

HostPinnedBlock::~HostPinnedBlock() {
    reset();
}

HostPinnedBlock::HostPinnedBlock(HostPinnedBlock&& other) noexcept
    : ptr_(other.ptr_), logical_size_(other.logical_size_), mapped_size_(other.mapped_size_),
      driver_ram_overhead_(other.driver_ram_overhead_),
      mmu_vram_overhead_(other.mmu_vram_overhead_), nohugepage_applied_(other.nohugepage_applied_),
      state_(std::move(other.state_)) {
    other.ptr_ = nullptr;
    other.logical_size_ = 0;
    other.mapped_size_ = 0;
    other.driver_ram_overhead_ = 0;
    other.mmu_vram_overhead_ = 0;
    other.nohugepage_applied_ = false;
}

HostPinnedBlock& HostPinnedBlock::operator=(HostPinnedBlock&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = other.ptr_;
        logical_size_ = other.logical_size_;
        mapped_size_ = other.mapped_size_;
        driver_ram_overhead_ = other.driver_ram_overhead_;
        mmu_vram_overhead_ = other.mmu_vram_overhead_;
        nohugepage_applied_ = other.nohugepage_applied_;
        state_ = std::move(other.state_);
        other.ptr_ = nullptr;
        other.logical_size_ = 0;
        other.mapped_size_ = 0;
        other.driver_ram_overhead_ = 0;
        other.mmu_vram_overhead_ = 0;
        other.nohugepage_applied_ = false;
    }
    return *this;
}

void HostPinnedBlock::reset() noexcept {
    if (ptr_ != nullptr) {
        (void)::munmap(ptr_, mapped_size_);
    }
    if (state_ != nullptr) {
        state_->release_active(static_cast<uint64_t>(mapped_size_), driver_ram_overhead_,
                               mmu_vram_overhead_);
        state_.reset();
    }
    ptr_ = nullptr;
    logical_size_ = 0;
    mapped_size_ = 0;
    driver_ram_overhead_ = 0;
    mmu_vram_overhead_ = 0;
    nohugepage_applied_ = false;
}

// ---- HostMlockedBlock ----

HostMlockedBlock::HostMlockedBlock(const InitParams& params,
                                   std::shared_ptr<detail::AccountingState> state) noexcept
    : ptr_(params.ptr), logical_size_(params.logical_size), mapped_size_(params.mapped_size),
      is_mlocked_(params.is_mlocked), nohugepage_applied_(params.nohugepage_applied),
      ops_ctx_(params.ops.ctx), munlock_fn_(params.ops.munlock_fn),
      munmap_fn_(params.ops.munmap_fn), state_(std::move(state)) {}

HostMlockedBlock::~HostMlockedBlock() {
    reset();
}

HostMlockedBlock::HostMlockedBlock(HostMlockedBlock&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr)),
      logical_size_(std::exchange(other.logical_size_, 0)),
      mapped_size_(std::exchange(other.mapped_size_, 0)),
      is_mlocked_(std::exchange(other.is_mlocked_, false)),
      nohugepage_applied_(std::exchange(other.nohugepage_applied_, false)),
      ops_ctx_(std::exchange(other.ops_ctx_, nullptr)),
      munlock_fn_(std::exchange(other.munlock_fn_, nullptr)),
      munmap_fn_(std::exchange(other.munmap_fn_, nullptr)), state_(std::move(other.state_)) {}

HostMlockedBlock& HostMlockedBlock::operator=(HostMlockedBlock&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = std::exchange(other.ptr_, nullptr);
        logical_size_ = std::exchange(other.logical_size_, 0);
        mapped_size_ = std::exchange(other.mapped_size_, 0);
        is_mlocked_ = std::exchange(other.is_mlocked_, false);
        nohugepage_applied_ = std::exchange(other.nohugepage_applied_, false);
        ops_ctx_ = std::exchange(other.ops_ctx_, nullptr);
        munlock_fn_ = std::exchange(other.munlock_fn_, nullptr);
        munmap_fn_ = std::exchange(other.munmap_fn_, nullptr);
        state_ = std::move(other.state_);
    }
    return *this;
}

void HostMlockedBlock::reset() noexcept {
    if (ptr_ != nullptr) {
        if (is_mlocked_) {
            (void)munlock_fn_(ops_ctx_, ptr_, mapped_size_);
        }
        (void)munmap_fn_(ops_ctx_, ptr_, mapped_size_);
    }
    if (state_ != nullptr) {
        state_->release_active_parked(static_cast<uint64_t>(mapped_size_), is_mlocked_);
        state_.reset();
    }
    ptr_ = nullptr;
    logical_size_ = 0;
    mapped_size_ = 0;
    is_mlocked_ = false;
    nohugepage_applied_ = false;
    ops_ctx_ = nullptr;
    munlock_fn_ = nullptr;
    munmap_fn_ = nullptr;
}

// ---- HostPinnedBudgetTracker ----

HostPinnedBudgetTracker::HostPinnedBudgetTracker(uint64_t host_pinned_budget_bytes,
                                                 uint64_t vram_mmu_budget_bytes,
                                                 CmaFreeProvider cma_free_provider)
    : state_(std::make_shared<detail::AccountingState>(host_pinned_budget_bytes,
                                                       vram_mmu_budget_bytes)),
      cma_free_provider_(std::move(cma_free_provider)) {}

HostPinnedBudgetTracker::~HostPinnedBudgetTracker() = default;

HostReserveOutcome HostPinnedBudgetTracker::reserve(size_t logical_size) {
    if (logical_size == 0U) {
        return make_reserve_failure(WARP_ERR_INVALID_ARG,
                                    "HostPinnedBudgetTracker logical_size must be > 0");
    }

    if (constexpr uint64_t kMaxLogicalSize =
            std::numeric_limits<uint64_t>::max() - kHugePageAlign2M - (kPageAlign4K - 1ULL);
        static_cast<uint64_t>(logical_size) > kMaxLogicalSize) {
        return make_reserve_failure(WARP_ERR_INVALID_ARG,
                                    "HostPinnedBudgetTracker logical_size overflow");
    }

    const uint64_t mapped_size_u64 =
        align_up_u64(static_cast<uint64_t>(logical_size), kPageAlign4K);
    const uint64_t driver_ram = pinned_driver_ram_overhead_bytes(mapped_size_u64);
    const uint64_t mmu_vram = pinned_mmu_vram_overhead_bytes(mapped_size_u64);

    if (auto err = admit_pending_reservation(*state_, mapped_size_u64, driver_ram, mmu_vram);
        err.has_value()) {
        return make_reserve_failure(WARP_REFUSED_CAPACITY, std::move(*err));
    }
    PendingReleaseGuard pending_guard(*state_, mapped_size_u64, driver_ram, mmu_vram);

    const auto mapped_size = static_cast<size_t>(mapped_size_u64);
    const MmapResult mapped = mmap_aligned_2m(mapped_size);
    if (mapped.ptr == nullptr) {
        const warp_status_t status =
            (mapped.err == ENOMEM) ? WARP_ERR_OUT_OF_MEMORY : WARP_ERR_INTERNAL;
        return make_reserve_failure(status, "mmap failed for HostPinnedBlock: " +
                                                errno_message(mapped.err));
    }
    MmapGuard<> mmap_guard(mapped.ptr, mapped_size);

    // Apply MADV_NOHUGEPAGE immediately after mmap and strictly before any page touch whenever
    // CmaFree > 0 (or /proc/meminfo is unreadable), preventing THP fallback into MIGRATE_CMA.
    bool nohugepage_applied = false;
    if (needs_nohugepage_advice(cma_free_provider_)) {
        if (::madvise(mmap_guard.get(), mapped_size, MADV_NOHUGEPAGE) != 0) {
            return make_reserve_failure(WARP_ERR_INTERNAL,
                                        "madvise(MADV_NOHUGEPAGE) failed: " + errno_message(errno));
        }
        nohugepage_applied = true;
    }

    state_->commit_pending(mapped_size_u64, driver_ram, mmu_vram);
    pending_guard.dismiss();

    HostPinnedBlock block(mmap_guard.release(), logical_size, mapped_size, driver_ram, mmu_vram,
                          nohugepage_applied, state_);
    return HostReserveOutcome{
        .block = std::move(block),
        .status = WARP_OK,
        .error = {},
    };
}

HostMlockedOutcome HostPinnedBudgetTracker::reserve_mlocked(size_t logical_size,
                                                            const HostMlockOps* ops) const {
    if (logical_size == 0U) {
        return make_mlocked_failure(WARP_ERR_INVALID_ARG, "HostMlocked logical_size must be > 0");
    }

    if (constexpr uint64_t kMaxLogicalSize =
            std::numeric_limits<uint64_t>::max() - kHugePageAlign2M - (kPageAlign4K - 1ULL);
        static_cast<uint64_t>(logical_size) > kMaxLogicalSize) {
        return make_mlocked_failure(WARP_ERR_INVALID_ARG, "HostMlocked logical_size overflow");
    }

    const HostMlockOps resolved_ops = resolve_mlock_ops(ops);
    const uint64_t mapped_size_u64 =
        align_up_u64(static_cast<uint64_t>(logical_size), kPageAlign4K);

    if (auto err = admit_pending_parked(*state_, mapped_size_u64); err.has_value()) {
        return make_mlocked_failure(WARP_REFUSED_CAPACITY, std::move(*err));
    }
    PendingParkedGuard pending_parked_guard(*state_, mapped_size_u64);

    const auto mapped_size = static_cast<size_t>(mapped_size_u64);
    const MmapResult mapped = mmap_aligned_2m(mapped_size);
    if (mapped.ptr == nullptr) {
        const warp_status_t status =
            (mapped.err == ENOMEM) ? WARP_ERR_OUT_OF_MEMORY : WARP_ERR_INTERNAL;
        return make_mlocked_failure(status, "mmap failed for HostMlockedBlock: " +
                                                errno_message(mapped.err));
    }
    MmapGuard mmap_guard(mapped.ptr, mapped_size,
                         [&resolved_ops](std::byte* ptr, size_t size) noexcept {
                             (void)resolved_ops.munmap_fn(resolved_ops.ctx, ptr, size);
                         });

    // Unconditionally disable THP on parked host blocks to avoid VmLck amplification and
    // compaction stalls.
    if (::madvise(mmap_guard.get(), mapped_size, MADV_NOHUGEPAGE) != 0) {
        return make_mlocked_failure(WARP_ERR_INTERNAL,
                                    "madvise(MADV_NOHUGEPAGE) failed: " + errno_message(errno));
    }

    const uint64_t rlimit = resolved_ops.query_rlimit_memlock(resolved_ops.ctx);
    const uint64_t vm_lck = resolved_ops.query_vm_lck(resolved_ops.ctx);
    const uint64_t live_rem = (rlimit == std::numeric_limits<uint64_t>::max())
                                  ? std::numeric_limits<uint64_t>::max()
                                  : sat_sub_u64(rlimit, vm_lck);

    uint64_t reserved_pending_mlock = 0ULL;
    uint64_t effective_rem = 0ULL;
    {
        const std::scoped_lock lock(state_->mu);
        effective_rem = (live_rem == std::numeric_limits<uint64_t>::max())
                            ? std::numeric_limits<uint64_t>::max()
                            : sat_sub_u64(live_rem, state_->pending_mlocked_bytes);
        if (mapped_size_u64 <= effective_rem) {
            state_->pending_mlocked_bytes += mapped_size_u64;
            reserved_pending_mlock = mapped_size_u64;
        }
    }
    PendingMlockGuard pending_mlock_guard(*state_, reserved_pending_mlock);

    bool is_mlocked = false;
    std::string warning;
    if (reserved_pending_mlock > 0ULL) {
        errno = 0;
        if (resolved_ops.mlock_fn(resolved_ops.ctx, mmap_guard.get(), mapped_size) == 0) {
            is_mlocked = true;
        } else {
            const int err = errno;
            warning = std::format("mlock failed ({}); proceeding with unlocked HostMlockedBlock",
                                  errno_message(err));
        }
    } else {
        warning = std::format("RLIMIT_MEMLOCK remaining ({} B) is below requested {} B; "
                              "proceeding with unlocked HostMlockedBlock",
                              effective_rem, mapped_size_u64);
    }

    state_->commit_pending_parked(mapped_size_u64, reserved_pending_mlock, is_mlocked);
    pending_mlock_guard.dismiss();
    pending_parked_guard.dismiss();

    HostMlockedBlock block(
        HostMlockedBlock::InitParams{
            .ptr = mmap_guard.release(),
            .logical_size = logical_size,
            .mapped_size = mapped_size,
            .is_mlocked = is_mlocked,
            .nohugepage_applied = true,
            .ops = resolved_ops,
        },
        state_);
    return HostMlockedOutcome{
        .block = std::move(block),
        .status = WARP_OK,
        .error = {},
        .warning = std::move(warning),
    };
}

uint64_t HostPinnedBudgetTracker::active_pinned_bytes() const noexcept {
    return state_->active_pinned_bytes.load();
}

uint64_t HostPinnedBudgetTracker::peak_pinned_bytes() const noexcept {
    return state_->peak_pinned_bytes.load();
}

uint64_t HostPinnedBudgetTracker::active_mlocked_bytes() const noexcept {
    return state_->active_mlocked_bytes.load();
}

uint64_t HostPinnedBudgetTracker::peak_mlocked_bytes() const noexcept {
    return state_->peak_mlocked_bytes.load();
}

uint64_t HostPinnedBudgetTracker::active_parked_bytes() const noexcept {
    return state_->active_parked_bytes.load();
}

uint64_t HostPinnedBudgetTracker::peak_parked_bytes() const noexcept {
    return state_->peak_parked_bytes.load();
}

uint64_t HostPinnedBudgetTracker::active_driver_ram_overhead_bytes() const noexcept {
    return state_->active_driver_ram_overhead_bytes.load();
}

uint64_t HostPinnedBudgetTracker::active_mmu_vram_overhead_bytes() const noexcept {
    return state_->active_mmu_vram_overhead_bytes.load();
}

uint64_t HostPinnedBudgetTracker::host_pinned_budget_bytes() const noexcept {
    return state_->host_pinned_budget_bytes.load();
}

uint64_t HostPinnedBudgetTracker::vram_mmu_budget_bytes() const noexcept {
    return state_->vram_mmu_budget_bytes.load();
}

void HostPinnedBudgetTracker::reset_peak() noexcept {
    const NoexceptMutexLock lock(state_->mu);
    state_->peak_pinned_bytes.store(state_->active_pinned_bytes.load());
    state_->peak_mlocked_bytes.store(state_->active_mlocked_bytes.load());
    state_->peak_parked_bytes.store(state_->active_parked_bytes.load());
}

void HostPinnedBudgetTracker::set_budgets(uint64_t host_pinned_budget_bytes,
                                          uint64_t vram_mmu_budget_bytes) noexcept {
    const NoexceptMutexLock lock(state_->mu);
    state_->host_pinned_budget_bytes.store(host_pinned_budget_bytes);
    state_->vram_mmu_budget_bytes.store(vram_mmu_budget_bytes);
}

} // namespace warp
