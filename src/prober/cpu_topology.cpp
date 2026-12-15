#include "warpinfer/cpu_topology.hpp"

#include "warpinfer/host_memory.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <compare>
#include <cpuid.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <sched.h>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace warpinfer {
namespace {

constexpr uint32_t kMaxCpuRangeSpan = 65536U;
constexpr size_t kMaxDynamicCpuCount = 65536U;
constexpr unsigned int kCpuidHybridLeaf = 0x1AU;
constexpr unsigned int kLeaf7EdxHybridBit = 1U << 15U;

constexpr bool is_ascii_space(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' || ch == '\f';
}

std::string_view trim_ascii(std::string_view sv) noexcept {
    size_t start = 0;
    while (start < sv.size() && is_ascii_space(sv[start])) {
        ++start;
    }
    size_t end = sv.size();
    while (end > start && is_ascii_space(sv[end - 1])) {
        --end;
    }
    return sv.substr(start, end - start);
}

template <typename IntT> std::optional<IntT> parse_int(std::string_view sv) noexcept {
    if (sv.empty()) {
        return std::nullopt;
    }
    IntT value = 0;
    const char* begin = sv.data();
    const char* end = begin + sv.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) {
        return std::nullopt;
    }
    return value;
}

void sort_unique(std::vector<uint32_t>& values) {
    std::ranges::sort(values);
    const auto dup = std::ranges::unique(values);
    values.erase(dup.begin(), dup.end());
}

std::vector<uint32_t> intersect_sorted(const std::vector<uint32_t>& lhs,
                                       const std::vector<uint32_t>& rhs) {
    std::vector<uint32_t> out;
    out.reserve(std::min(lhs.size(), rhs.size()));
    std::ranges::set_intersection(lhs, rhs, std::back_inserter(out));
    return out;
}

bool contains_sorted(const std::vector<uint32_t>& sorted, uint32_t value) noexcept {
    return std::ranges::binary_search(sorted, value);
}

void parse_cpu_range_token(std::string_view token, std::vector<uint32_t>& cpus) {
    if (token.empty()) {
        return;
    }
    const size_t dash = token.find('-');
    if (dash == std::string_view::npos) {
        if (const auto cpu = parse_int<uint32_t>(token); cpu.has_value()) {
            cpus.push_back(*cpu);
        }
        return;
    }
    const auto start = parse_int<uint32_t>(trim_ascii(token.substr(0, dash)));
    const auto end = parse_int<uint32_t>(trim_ascii(token.substr(dash + 1U)));
    if (!start.has_value() || !end.has_value() || *start > *end) {
        return;
    }
    const uint32_t span = *end - *start;
    if (span > kMaxCpuRangeSpan) {
        return;
    }
    for (uint32_t offset = 0; offset <= span; ++offset) {
        cpus.push_back(*start + offset);
    }
}

class ScopedCpuSet {
  public:
    ScopedCpuSet() noexcept = default;

    explicit ScopedCpuSet(size_t num_cpus) noexcept
        : set_(CPU_ALLOC(num_cpus)), bytes_(set_ != nullptr ? CPU_ALLOC_SIZE(num_cpus) : 0U) {
        if (set_ != nullptr) {
            CPU_ZERO_S(bytes_, set_);
        }
    }

    ~ScopedCpuSet() noexcept { reset(); }

    ScopedCpuSet(const ScopedCpuSet&) = delete;
    ScopedCpuSet& operator=(const ScopedCpuSet&) = delete;

    ScopedCpuSet(ScopedCpuSet&& other) noexcept
        : set_(std::exchange(other.set_, nullptr)), bytes_(std::exchange(other.bytes_, 0U)) {}

    ScopedCpuSet& operator=(ScopedCpuSet&& other) noexcept {
        if (this != &other) {
            reset();
            set_ = std::exchange(other.set_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0U);
        }
        return *this;
    }

    [[nodiscard]] bool valid() const noexcept { return set_ != nullptr; }
    [[nodiscard]] cpu_set_t* get() const noexcept { return set_; }
    [[nodiscard]] size_t bytes() const noexcept { return bytes_; }

  private:
    void reset() noexcept {
        if (set_ != nullptr) {
            CPU_FREE(set_);
            set_ = nullptr;
            bytes_ = 0U;
        }
    }

    cpu_set_t* set_ = nullptr;
    size_t bytes_ = 0U;
};

void collect_set_cpus(const cpu_set_t* set, size_t set_bytes, size_t num_cpus,
                      std::vector<uint32_t>& cpus) {
    for (size_t cpu = 0; cpu < num_cpus; ++cpu) {
        if (CPU_ISSET_S(cpu, set_bytes, set)) {
            cpus.push_back(static_cast<uint32_t>(cpu));
        }
    }
}

std::vector<uint32_t> query_process_affinity_cpus() {
    std::vector<uint32_t> cpus;
    cpu_set_t stack_set;
    CPU_ZERO(&stack_set);
    if (::sched_getaffinity(0, sizeof(stack_set), &stack_set) == 0) {
        collect_set_cpus(&stack_set, sizeof(stack_set), static_cast<size_t>(CPU_SETSIZE), cpus);
        return cpus;
    }
    if (errno != EINVAL) {
        return cpus;
    }

    for (auto num_cpus = static_cast<size_t>(CPU_SETSIZE) * 2U; num_cpus <= kMaxDynamicCpuCount;
         num_cpus *= 2U) {
        const ScopedCpuSet set(num_cpus);
        if (!set.valid()) {
            return cpus;
        }
        if (::sched_getaffinity(0, set.bytes(), set.get()) == 0) {
            collect_set_cpus(set.get(), set.bytes(), num_cpus, cpus);
            return cpus;
        }
        if (errno != EINVAL) {
            return cpus;
        }
    }
    return cpus;
}

class ScopedAffinityRestore {
  public:
    ScopedAffinityRestore() noexcept {
        for (auto num_cpus = static_cast<size_t>(CPU_SETSIZE); num_cpus <= kMaxDynamicCpuCount;
             num_cpus *= 2U) {
            ScopedCpuSet set(num_cpus);
            if (!set.valid()) {
                return;
            }
            if (::sched_getaffinity(0, set.bytes(), set.get()) == 0) {
                saved_ = std::move(set);
                return;
            }
            if (errno != EINVAL) {
                return;
            }
        }
    }

    ~ScopedAffinityRestore() noexcept {
        if (saved_.valid()) {
            (void)::sched_setaffinity(0, saved_.bytes(), saved_.get());
        }
    }

    ScopedAffinityRestore(const ScopedAffinityRestore&) = delete;
    ScopedAffinityRestore& operator=(const ScopedAffinityRestore&) = delete;
    ScopedAffinityRestore(ScopedAffinityRestore&&) = delete;
    ScopedAffinityRestore& operator=(ScopedAffinityRestore&&) = delete;

    [[nodiscard]] bool valid() const noexcept { return saved_.valid(); }

  private:
    ScopedCpuSet saved_;
};

bool pin_current_thread_to_cpu(uint32_t cpu_id) noexcept {
    if (cpu_id < static_cast<uint32_t>(CPU_SETSIZE)) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_id, &set);
        return ::sched_setaffinity(0, sizeof(set), &set) == 0;
    }
    const ScopedCpuSet target(static_cast<size_t>(cpu_id) + 1U);
    if (!target.valid()) {
        return false;
    }
    CPU_SET_S(cpu_id, target.bytes(), target.get());
    return ::sched_setaffinity(0, target.bytes(), target.get()) == 0;
}

bool query_cpuid_has_hybrid() noexcept {
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    __cpuid_count(0U, 0U, eax, ebx, ecx, edx);
    if (eax < kCpuidHybridLeaf) {
        return false;
    }
    __cpuid_count(7U, 0U, eax, ebx, ecx, edx);
    return (edx & kLeaf7EdxHybridBit) != 0U;
}

HybridCoreType query_cpuid_core_type_on_cpu(uint32_t cpu_id) noexcept {
    if (!pin_current_thread_to_cpu(cpu_id)) {
        return HybridCoreType::Unknown;
    }

    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    __cpuid_count(0U, 0U, eax, ebx, ecx, edx);
    if (eax < kCpuidHybridLeaf) {
        return HybridCoreType::Unknown;
    }
    __cpuid_count(kCpuidHybridLeaf, 0U, eax, ebx, ecx, edx);
    const uint32_t core_type = (eax >> 24U) & 0xFFU;
    if (core_type == static_cast<uint32_t>(HybridCoreType::Core)) {
        return HybridCoreType::Core;
    }
    if (core_type == static_cast<uint32_t>(HybridCoreType::Atom)) {
        return HybridCoreType::Atom;
    }
    return HybridCoreType::Unknown;
}

std::vector<uint32_t> read_core_siblings(const std::filesystem::path& sys_root, uint32_t cpu_id) {
    const auto topo_dir =
        sys_root / "devices/system/cpu" / ("cpu" + std::to_string(cpu_id)) / "topology";
    if (const auto text = read_small_regular_file(topo_dir / "core_cpus_list"); text.has_value()) {
        auto parsed = parse_cpu_list(*text);
        if (!parsed.empty()) {
            return parsed;
        }
    }
    if (const auto text = read_small_regular_file(topo_dir / "thread_siblings_list");
        text.has_value()) {
        auto parsed = parse_cpu_list(*text);
        if (!parsed.empty()) {
            return parsed;
        }
    }
    return {};
}

std::vector<uint32_t> read_optional_cpu_list(const std::filesystem::path& path) {
    if (const auto text = read_small_regular_file(path); text.has_value()) {
        return parse_cpu_list(*text);
    }
    return {};
}

std::vector<uint32_t> deduplicate_physical_cores(const std::filesystem::path& sys_root,
                                                 const std::vector<uint32_t>& runnable_cpus) {
    std::vector<uint32_t> physical_core_reps;
    physical_core_reps.reserve(runnable_cpus.size());
    std::vector<uint8_t> visited(runnable_cpus.size(), 0U);

    for (size_t i = 0; i < runnable_cpus.size(); ++i) {
        if (visited[i] != 0U) {
            continue;
        }
        visited[i] = 1U;
        const uint32_t cpu_id = runnable_cpus[i];
        const auto siblings = read_core_siblings(sys_root, cpu_id);

        std::optional<uint32_t> min_runnable;
        for (const uint32_t sib : siblings) {
            const auto it = std::ranges::lower_bound(runnable_cpus, sib);
            if (it == runnable_cpus.end() || *it != sib) {
                continue;
            }
            visited[static_cast<size_t>(it - runnable_cpus.begin())] = 1U;
            if (!min_runnable.has_value()) {
                min_runnable = sib;
            }
        }
        physical_core_reps.push_back(min_runnable.value_or(cpu_id));
    }

    sort_unique(physical_core_reps);
    return physical_core_reps;
}

struct HybridSplit {
    std::vector<uint32_t> p_core_ids;
    std::vector<uint32_t> e_core_ids;
    bool is_hybrid = false;
};

HybridSplit classify_by_cpuid(const std::vector<uint32_t>& physical_core_reps,
                              const CpuTopologyHooks& hooks) {
    HybridSplit split;
    const bool cpuid_hybrid =
        hooks.cpuid_has_hybrid.has_value() ? *hooks.cpuid_has_hybrid : query_cpuid_has_hybrid();
    if (!cpuid_hybrid) {
        split.p_core_ids = physical_core_reps;
        return split;
    }

    std::optional<ScopedAffinityRestore> restore_guard;
    if (!hooks.cpuid_core_type_fn) {
        restore_guard.emplace();
        if (!restore_guard->valid()) {
            split.p_core_ids = physical_core_reps;
            return split;
        }
    }

    for (const uint32_t cpu_id : physical_core_reps) {
        const HybridCoreType core_type = hooks.cpuid_core_type_fn
                                             ? hooks.cpuid_core_type_fn(cpu_id)
                                             : query_cpuid_core_type_on_cpu(cpu_id);
        if (core_type == HybridCoreType::Atom) {
            split.e_core_ids.push_back(cpu_id);
        } else {
            split.p_core_ids.push_back(cpu_id);
        }
    }
    split.is_hybrid = !split.e_core_ids.empty();
    return split;
}

HybridSplit classify_hybrid_cores(const std::vector<uint32_t>& physical_core_reps,
                                  const CpuTopologyHooks& hooks) {
    const auto pmu_core_cpus = read_optional_cpu_list(hooks.sys_root / "devices/cpu_core/cpus");
    const auto pmu_atom_cpus = read_optional_cpu_list(hooks.sys_root / "devices/cpu_atom/cpus");
    const auto pmu_lowpower_cpus =
        read_optional_cpu_list(hooks.sys_root / "devices/cpu_lowpower/cpus");
    const bool has_pmu_hybrid_sysfs =
        !pmu_core_cpus.empty() || !pmu_atom_cpus.empty() || !pmu_lowpower_cpus.empty();
    if (!has_pmu_hybrid_sysfs) {
        return classify_by_cpuid(physical_core_reps, hooks);
    }

    HybridSplit split;
    for (const uint32_t cpu_id : physical_core_reps) {
        const bool is_e_core =
            !contains_sorted(pmu_core_cpus, cpu_id) &&
            (contains_sorted(pmu_atom_cpus, cpu_id) || contains_sorted(pmu_lowpower_cpus, cpu_id));
        if (is_e_core) {
            split.e_core_ids.push_back(cpu_id);
        } else {
            split.p_core_ids.push_back(cpu_id);
        }
    }
    split.is_hybrid = !split.e_core_ids.empty();
    return split;
}

std::vector<uint32_t> build_worker_cpu_ids(const std::vector<uint32_t>& p_core_ids,
                                           const std::vector<uint32_t>& e_core_ids) {
    std::vector<uint32_t> workers;
    if (!p_core_ids.empty() && (p_core_ids.size() > 1U || !e_core_ids.empty())) {
        workers.reserve((p_core_ids.size() - 1U) + e_core_ids.size());
        workers.insert(workers.end(), p_core_ids.begin() + 1, p_core_ids.end());
        workers.insert(workers.end(), e_core_ids.begin(), e_core_ids.end());
        return workers;
    }
    if (p_core_ids.size() == 1U) {
        workers.push_back(p_core_ids.front());
        return workers;
    }
    if (e_core_ids.size() > 1U) {
        workers.insert(workers.end(), e_core_ids.begin() + 1, e_core_ids.end());
        return workers;
    }
    if (e_core_ids.size() == 1U) {
        workers.push_back(e_core_ids.front());
    }
    return workers;
}

class ScopedDir {
  public:
    explicit ScopedDir(const char* path) noexcept : dir_(::opendir(path)) {}
    ~ScopedDir() noexcept {
        if (dir_ != nullptr) {
            (void)::closedir(dir_);
        }
    }

    ScopedDir(const ScopedDir&) = delete;
    ScopedDir& operator=(const ScopedDir&) = delete;
    ScopedDir(ScopedDir&&) = delete;
    ScopedDir& operator=(ScopedDir&&) = delete;

    [[nodiscard]] DIR* get() const noexcept { return dir_; }
    [[nodiscard]] bool valid() const noexcept { return dir_ != nullptr; }

  private:
    DIR* dir_ = nullptr;
};

struct BestCacheEntry {
    uint32_t level = 0;
    uint64_t size_bytes = 0;
    std::string entry_path;
};

struct CpuLlcEntry {
    uint32_t level = 0;
    uint64_t size_bytes = 0;
    std::vector<uint32_t> shared_cpus;
};

struct CacheInstanceKey {
    uint32_t level = 0;
    std::vector<uint32_t> shared_cpus;

    auto operator<=>(const CacheInstanceKey&) const = default;
};

void read_cache_index_entry(std::string& entry_path, BestCacheEntry& best) {
    const size_t entry_len = entry_path.size();

    entry_path.append("/type");
    const auto type_text = read_small_regular_file(entry_path);
    entry_path.resize(entry_len);
    if (!type_text.has_value()) {
        return;
    }
    const std::string_view type = trim_ascii(*type_text);
    if (type != "Unified" && type != "Data") {
        return;
    }

    entry_path.append("/level");
    const auto level_text = read_small_regular_file(entry_path);
    entry_path.resize(entry_len);
    if (!level_text.has_value()) {
        return;
    }
    const auto level = parse_int<uint32_t>(trim_ascii(*level_text));
    if (!level.has_value() || *level == 0U || *level < best.level) {
        return;
    }

    entry_path.append("/size");
    const auto size_text = read_small_regular_file(entry_path);
    entry_path.resize(entry_len);
    if (!size_text.has_value()) {
        return;
    }
    const uint64_t size_bytes = parse_sysfs_cache_size(*size_text);
    if (size_bytes == 0ULL) {
        return;
    }

    if (*level > best.level || size_bytes > best.size_bytes) {
        best.level = *level;
        best.size_bytes = size_bytes;
        best.entry_path = entry_path;
    }
}

std::optional<CpuLlcEntry> find_cpu_llc_entry(const std::filesystem::path& sys_root,
                                              uint32_t cpu_id) {
    std::string path_buf = (sys_root / "devices/system/cpu").string();
    path_buf += "/cpu";
    path_buf += std::to_string(cpu_id);
    path_buf += "/cache";

    const ScopedDir dir(path_buf.c_str());
    if (!dir.valid()) {
        return std::nullopt;
    }

    const size_t cache_dir_len = path_buf.size();
    BestCacheEntry best;
    while (const dirent* const ent = ::readdir(dir.get())) {
        if (std::strncmp(ent->d_name, "index", 5U) != 0) {
            continue;
        }
        path_buf.resize(cache_dir_len);
        path_buf.push_back('/');
        path_buf.append(ent->d_name);
        read_cache_index_entry(path_buf, best);
    }

    if (best.level == 0U || best.size_bytes == 0ULL) {
        return std::nullopt;
    }

    best.entry_path.append("/shared_cpu_list");
    std::vector<uint32_t> shared_cpus = read_optional_cpu_list(best.entry_path);
    if (shared_cpus.empty()) {
        shared_cpus.push_back(cpu_id);
    }
    return CpuLlcEntry{
        .level = best.level,
        .size_bytes = best.size_bytes,
        .shared_cpus = std::move(shared_cpus),
    };
}

uint64_t compute_pool_llc_bytes(const std::filesystem::path& sys_root,
                                const std::vector<uint32_t>& cpus) {
    std::unordered_set<uint32_t> covered_cpus;
    std::map<CacheInstanceKey, uint64_t> unique_llc;

    for (const uint32_t cpu_id : cpus) {
        if (covered_cpus.contains(cpu_id)) {
            continue;
        }
        auto llc = find_cpu_llc_entry(sys_root, cpu_id);
        if (!llc.has_value()) {
            covered_cpus.insert(cpu_id);
            continue;
        }
        covered_cpus.insert(cpu_id);
        covered_cpus.insert(llc->shared_cpus.begin(), llc->shared_cpus.end());
        unique_llc.try_emplace(
            CacheInstanceKey{.level = llc->level, .shared_cpus = std::move(llc->shared_cpus)},
            llc->size_bytes);
    }

    uint64_t total_llc = 0ULL;
    for (const auto& [key, size_bytes] : unique_llc) {
        (void)key;
        total_llc += size_bytes;
    }
    return total_llc;
}

} // namespace

std::vector<uint32_t> parse_cpu_list(std::string_view text) {
    std::vector<uint32_t> cpus;
    const std::string_view trimmed = trim_ascii(text);
    if (trimmed.empty()) {
        return cpus;
    }

    size_t pos = 0;
    while (pos < trimmed.size()) {
        const size_t comma = trimmed.find(',', pos);
        const std::string_view raw_token = (comma == std::string_view::npos)
                                               ? trimmed.substr(pos)
                                               : trimmed.substr(pos, comma - pos);
        parse_cpu_range_token(trim_ascii(raw_token), cpus);
        if (comma == std::string_view::npos) {
            break;
        }
        pos = comma + 1U;
    }

    sort_unique(cpus);
    return cpus;
}

uint64_t parse_sysfs_cache_size(std::string_view text) noexcept {
    const std::string_view trimmed = trim_ascii(text);
    if (trimmed.empty()) {
        return 0ULL;
    }

    uint64_t multiplier = 1ULL;
    std::string_view digits = trimmed;
    const char suffix = trimmed.back();
    switch (suffix) {
    case 'K':
    case 'k':
        multiplier = kKiB;
        digits.remove_suffix(1);
        break;
    case 'M':
    case 'm':
        multiplier = kMiB;
        digits.remove_suffix(1);
        break;
    case 'G':
    case 'g':
        multiplier = kGiB;
        digits.remove_suffix(1);
        break;
    case 'B':
    case 'b':
        multiplier = 1ULL;
        digits.remove_suffix(1);
        break;
    default:
        break;
    }

    const auto base = parse_int<uint64_t>(trim_ascii(digits));
    if (!base.has_value()) {
        return 0ULL;
    }
    if (*base > std::numeric_limits<uint64_t>::max() / multiplier) {
        return 0ULL;
    }
    return *base * multiplier;
}

CpuTopologyInfo probe_cpu_topology(const CpuTopologyHooks& hooks) {
    CpuTopologyInfo info{};

    // Step A: Online ∩ Affinity
    std::vector<uint32_t> affinity_cpus;
    if (hooks.affinity_cpus.has_value()) {
        affinity_cpus = *hooks.affinity_cpus;
        sort_unique(affinity_cpus);
    } else {
        affinity_cpus = query_process_affinity_cpus();
    }

    std::vector<uint32_t> runnable_cpus;
    if (const auto online_text =
            read_small_regular_file(hooks.sys_root / "devices/system/cpu/online");
        online_text.has_value()) {
        const auto online_cpus = parse_cpu_list(*online_text);
        runnable_cpus = intersect_sorted(online_cpus, affinity_cpus);
    } else {
        runnable_cpus = std::move(affinity_cpus);
    }

    // Step B: SMT Deduplication (lowest runnable logical CPU ID per physical core)
    const std::vector<uint32_t> physical_core_reps =
        deduplicate_physical_cores(hooks.sys_root, runnable_cpus);

    // Step C: Hybrid P-core vs E-core Classification
    HybridSplit split = classify_hybrid_cores(physical_core_reps, hooks);
    std::ranges::sort(split.p_core_ids);
    std::ranges::sort(split.e_core_ids);
    info.is_hybrid = split.is_hybrid;

    // Step D: worker_cpu_ids[] implementing (P_cores - 1) + E_cores with underflow guards
    info.p_cores = static_cast<uint32_t>(split.p_core_ids.size());
    info.e_cores = static_cast<uint32_t>(split.e_core_ids.size());
    info.physical_cores = info.p_cores + info.e_cores;
    info.worker_cpu_ids = build_worker_cpu_ids(split.p_core_ids, split.e_core_ids);

    // Step E: Multi-CCD LLC cpu_llc_bytes
    const auto& llc_cpus = info.worker_cpu_ids.empty() ? physical_core_reps : info.worker_cpu_ids;
    info.cpu_llc_bytes = compute_pool_llc_bytes(hooks.sys_root, llc_cpus);

    // Step F: NUMA node count
    info.numa_node_count = 1U;
    if (const auto node_text =
            read_small_regular_file(hooks.sys_root / "devices/system/node/online");
        node_text.has_value()) {
        const auto nodes = parse_cpu_list(*node_text);
        if (!nodes.empty()) {
            info.numa_node_count = static_cast<uint32_t>(nodes.size());
        }
    }

    return info;
}

int32_t read_pci_numa_node(std::string_view pci_bus_id, const std::filesystem::path& sys_root) {
    const std::string_view trimmed = trim_ascii(pci_bus_id);
    if (trimmed.empty() || trimmed == "." || trimmed.find("..") != std::string_view::npos) {
        return -1;
    }

    std::string lower_pci;
    lower_pci.reserve(trimmed.size());
    for (const char ch : trimmed) {
        if (ch == '/' || ch == '\\' || ch == '\0') {
            return -1;
        }
        if (ch >= 'A' && ch <= 'Z') {
            lower_pci.push_back(static_cast<char>(ch - 'A' + 'a'));
        } else {
            lower_pci.push_back(ch);
        }
    }

    const auto numa_path = sys_root / "bus/pci/devices" / lower_pci / "numa_node";
    const auto text = read_small_regular_file(numa_path);
    if (!text.has_value()) {
        return -1;
    }
    const auto node = parse_int<int32_t>(trim_ascii(*text));
    if (!node.has_value() || *node < 0) {
        return -1;
    }
    return *node;
}

} // namespace warpinfer
