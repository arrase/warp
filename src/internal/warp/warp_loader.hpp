#pragma once

#include "warp/pinned_host_memory.hpp"
#include "warp/safetensors.hpp"
#include "warp/warp_format.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace warp {

enum class RegisterOrder : uint8_t {
    PostRead, // Optimal default: O_DIRECT/pread first, then cudaHostRegister
    PreRead,  // Benchmark comparison: cudaHostRegister first, then O_DIRECT/pread
};

struct PinnedLoadOptions {
    size_t num_threads = 0; // 0 = auto
    HostRegisterMode register_mode = HostRegisterMode::Portable;
    RegisterOrder register_order = RegisterOrder::PostRead;
    WarpReadMode read_mode = WarpReadMode::DirectWithFallback;
};

// Move-only RAII 2 MiB-aligned anonymous mmap arena registered with CUDA.
class PinnedWarpArena {
  public:
    [[nodiscard]] static Result<PinnedWarpArena> allocate_unregistered(size_t logical_size);
    [[nodiscard]] static Result<PinnedWarpArena> allocate_unregistered(size_t logical_size,
                                                                       PinnedHostMemory& manager);
    [[nodiscard]] Result<bool> pin_range(size_t offset, size_t bytes, HostRegisterMode mode);
    [[nodiscard]] Result<bool> register_with_cuda(HostRegisterMode mode);

    [[nodiscard]] std::byte* data() noexcept { return pinned_.data(); }
    [[nodiscard]] const std::byte* data() const noexcept { return pinned_.data(); }
    [[nodiscard]] size_t size() const noexcept { return pinned_.logical_size(); }
    [[nodiscard]] size_t mapped_size() const noexcept { return pinned_.mapped_size(); }
    [[nodiscard]] void* device_ptr() const noexcept { return pinned_.device_ptr(); }
    [[nodiscard]] std::span<const std::span<std::byte>> registered_ranges() const noexcept {
        return pinned_.registered_ranges();
    }
    [[nodiscard]] bool is_registered() const noexcept { return pinned_.is_registered(); }
    [[nodiscard]] bool nohugepage_applied() const noexcept { return pinned_.nohugepage_applied(); }
    [[nodiscard]] const WarpReadStats& read_stats() const noexcept { return read_stats_; }

    void set_read_stats(const WarpReadStats& stats) noexcept { read_stats_ = stats; }

  private:
    PinnedHostMemory::CudaPinned pinned_;
    WarpReadStats read_stats_{};
};

// Loads .warp ranges/sections into 2 MiB-aligned Pinned Host RAM (read-first + cudaHostRegister).
class PinnedWarpLoader {
  public:
    static constexpr size_t kRegisterSliceBytes = 32ULL * 1024ULL * 1024ULL;

    [[nodiscard]] static Result<PinnedWarpArena> load_range(const WarpFile& file,
                                                            uint64_t file_offset,
                                                            uint64_t logical_bytes,
                                                            const PinnedLoadOptions& opts = {});

    [[nodiscard]] static Result<PinnedWarpArena> load_section(const WarpFile& file,
                                                              std::string_view section_name,
                                                              const PinnedLoadOptions& opts = {});
};

struct VramStreamOptions {
    size_t num_threads = 0;                       // 0 = auto (bounded 1..8, explicit capped at 16)
    size_t slot_bytes = 4ULL * 1024ULL * 1024ULL; // Per-slot staging size (4 MiB default)
    WarpReadMode read_mode = WarpReadMode::DirectWithFallback;
};

// Move-only RAII streamer that reads .warp ranges/sections via O_DIRECT/pread into GPU VRAM
// using a reusable contiguous double-buffered pinned host slab and a shared CUDA stream.
class WarpVramStreamer {
  public:
    [[nodiscard]] static Result<WarpVramStreamer> create(const VramStreamOptions& opts = {});

    [[nodiscard]] Result<WarpReadStats> stream_range_into(const WarpFile& file,
                                                          uint64_t file_offset, uint64_t copy_bytes,
                                                          uint64_t aligned_read_bytes,
                                                          void* dst_vram, size_t dst_capacity);

    [[nodiscard]] Result<WarpReadStats> stream_section_into(const WarpFile& file,
                                                            std::string_view section_name,
                                                            void* dst_vram, size_t dst_capacity);

    [[nodiscard]] static Result<WarpReadStats>
    stream_range(const WarpFile& file, uint64_t file_offset, uint64_t copy_bytes,
                 uint64_t aligned_read_bytes, void* dst_vram, size_t dst_capacity,
                 const VramStreamOptions& opts = {});

    [[nodiscard]] static Result<WarpReadStats> stream_section(const WarpFile& file,
                                                              std::string_view section_name,
                                                              void* dst_vram, size_t dst_capacity,
                                                              const VramStreamOptions& opts = {});

  private:
    struct Impl;
    struct ImplDeleter {
        void operator()(Impl* ptr) const noexcept;
    };

    [[nodiscard]] static Result<WarpVramStreamer> create_pool(size_t num_workers,
                                                              size_t slots_per_worker,
                                                              size_t slot_bytes,
                                                              WarpReadMode read_mode);

    std::unique_ptr<Impl, ImplDeleter> impl_;
};

// Move-only RAII contiguous GPU VRAM arena (cudaMalloc / cudaFree).
class CudaDeviceArena {
  public:
    CudaDeviceArena() = default;
    ~CudaDeviceArena();

    CudaDeviceArena(const CudaDeviceArena&) = delete;
    CudaDeviceArena& operator=(const CudaDeviceArena&) = delete;
    CudaDeviceArena(CudaDeviceArena&& other) noexcept;
    CudaDeviceArena& operator=(CudaDeviceArena&& other) noexcept;

    [[nodiscard]] static Result<CudaDeviceArena> allocate(size_t bytes);

    [[nodiscard]] void* data() noexcept { return ptr_; }
    [[nodiscard]] const void* data() const noexcept { return ptr_; }
    [[nodiscard]] size_t size() const noexcept { return size_; }

  private:
    void reset() noexcept;

    void* ptr_ = nullptr;
    size_t size_ = 0;
};

enum class TensorPlacement : uint8_t {
    Skip,
    Vram,
    PinnedHostPortable,
    PinnedHostMapped,
};

using TensorPlacementFn = std::function<TensorPlacement(const TensorInfo&)>;
using ExternalVramAllocFn = std::function<Result<void*>(size_t vram_bytes)>;

struct SafetensorsStagingOptions {
    size_t staging_slot_bytes = 16ULL * 1024ULL * 1024ULL;
    bool advise_dontneed = true;
};

struct StagedTensorView {
    std::string name;
    DType dtype = DType::BF16;
    std::vector<uint64_t> shape;
    uint64_t nbytes = 0;
    TensorPlacement placement = TensorPlacement::Skip;
    uint64_t arena_offset = 0;
    std::byte* host_ptr = nullptr;
    void* device_ptr = nullptr;
};

struct StagedSafetensorsStats {
    size_t vram_tensors = 0;
    uint64_t vram_bytes = 0;
    size_t pinned_portable_tensors = 0;
    uint64_t pinned_portable_bytes = 0;
    size_t pinned_mapped_tensors = 0;
    uint64_t pinned_mapped_bytes = 0;
    size_t skipped_tensors = 0;
    uint64_t skipped_bytes = 0;
    size_t madvise_calls = 0;
};

struct StagedSafetensorsResult {
    CudaDeviceArena vram_arena;
    void* vram_base = nullptr;
    PinnedWarpArena pinned_portable_arena;
    PinnedWarpArena pinned_mapped_arena;
    StringMap<StagedTensorView> tensors;
    StagedSafetensorsStats stats;

    [[nodiscard]] const StagedTensorView* find(std::string_view name) const noexcept;
};

// Streams selected Safetensors tensors from mmap with per-tensor placement routing
// (VRAM via double-buffered pinned staging + cudaMemcpyAsync, Pinned Host RAM [mapped or
// DMA-only], or Skip) and calls madvise(..., MADV_DONTNEED) after streaming ranges.
class SafetensorsCudaStaging {
  public:
    [[nodiscard]] static Result<StagedSafetensorsResult>
    load(const SafetensorsCheckpoint& checkpoint, const TensorPlacementFn& route,
         const SafetensorsStagingOptions& opts = {});

    // Streams VRAM-routed tensors into caller-managed VRAM allocated by alloc_vram(vram_bytes)
    // instead of allocating StagedSafetensorsResult::vram_arena.
    // Contract:
    //  - alloc_vram must return a non-null device pointer aligned to kWarpPlaneAlign (256 B) with
    //    at least vram_bytes writable capacity.
    //  - StagedSafetensorsResult::vram_base (and all Vram StagedTensorView::device_ptr views)
    //    are non-owning; the caller must keep the backing VRAM alive while those pointers are used.
    [[nodiscard]] static Result<StagedSafetensorsResult>
    load_into_external_vram(const SafetensorsCheckpoint& checkpoint, const TensorPlacementFn& route,
                            const ExternalVramAllocFn& alloc_vram,
                            const SafetensorsStagingOptions& opts = {});
};

} // namespace warp
