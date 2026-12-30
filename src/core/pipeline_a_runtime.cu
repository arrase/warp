#include "warp/core/pipeline_a_runtime.hpp"

#include "warp/pinned_host_memory.hpp"
#include "warp/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <utility>

namespace warp::core {

PipelineARuntime::~PipelineARuntime() noexcept {
    if (stream_.compute != nullptr) {
        (void)cudaStreamSynchronize(stream_.compute);
    }
    cublaslt_.executor.cache().clear();
    cublaslt_.pipeline.reset();
    cublaslt_.workspace = CudaDeviceArena{};
    if (stream_.registered && quiescer_) {
        (void)quiescer_->unregister_stream(reinterpret_cast<VmmStreamHandle>(stream_.compute));
        stream_.registered = false;
    }
    if (stream_.compute != nullptr) {
        if (stream_.from_green_ctx && green_ctx_.partition != nullptr) {
            (void)green_ctx_.partition->destroy_stream(
                reinterpret_cast<VmmStreamHandle>(stream_.compute));
        } else {
            (void)cudaStreamDestroy(stream_.compute);
        }
        stream_.compute = nullptr;
    }
}

Result<cudaStream_t> PipelineARuntime::create_aux_stream() const {
    if (green_ctx_.partition != nullptr) {
        auto s = green_ctx_.partition->create_backfill_stream();
        if (!s.ok()) {
            return Result<cudaStream_t>::failure(
                std::format("failed to create Pipeline A Green Context aux stream: {}", s.error));
        }
        return Result<cudaStream_t>::success(reinterpret_cast<cudaStream_t>(*s.value));
    }
    cudaStream_t stream = nullptr;
    if (const cudaError_t err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        err != cudaSuccess) {
        return Result<cudaStream_t>::failure(
            std::format("failed to create Pipeline A aux stream: {}", cudaGetErrorString(err)));
    }
    return Result<cudaStream_t>::success(stream);
}

void PipelineARuntime::destroy_aux_stream(cudaStream_t stream) const noexcept {
    if (stream == nullptr) {
        return;
    }
    if (green_ctx_.partition != nullptr) {
        (void)green_ctx_.partition->destroy_stream(reinterpret_cast<VmmStreamHandle>(stream));
    } else {
        (void)cudaStreamDestroy(stream);
    }
}

Result<std::unique_ptr<PipelineARuntime>>
PipelineARuntime::create(const warp_prober_result_t& prober, int device_index,
                         GreenCtxPartition* green_ctx_partition) {
    if (device_index < 0) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            "PipelineARuntime::create requires device_index >= 0");
    }
    if (prober.struct_size != sizeof(warp_prober_result_t) || prober.device_index != device_index ||
        prober.sm_count == 0U || prober.vram_total_bytes == 0ULL) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            "PipelineARuntime::create received invalid or mismatched warp_prober_result_t");
    }
    if (green_ctx_partition != nullptr && green_ctx_partition->device_index() != device_index) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            "PipelineARuntime::create received GreenCtxPartition for mismatched device_index");
    }

    if (const cudaError_t err = cudaSetDevice(device_index); err != cudaSuccess) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            std::format("cudaSetDevice({}) failed: {}", device_index, cudaGetErrorString(err)));
    }

    const TierBudgetOutcome tb_out = compute_tier_budget(TierBudgetInput{
        .vram_total_bytes = prober.vram_total_bytes,
        .vram_free_bytes = prober.vram_free_bytes,
        .desktop_reserve_bytes = prober.desktop_reserve_bytes,
        .sm_count = prober.sm_count,
    });
    if (!tb_out.ok()) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            "compute_tier_budget failed for detected GPU");
    }

    (void)PinnedHostMemory::global(prober.max_pinned_ram_budget_bytes);

    auto vmm_ops_res = make_cuda_vmm_driver_ops(device_index);
    if (!vmm_ops_res.ok()) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            std::format("make_cuda_vmm_driver_ops failed: {}", vmm_ops_res.error));
    }

    auto out = std::make_unique<PipelineARuntime>(PrivateTag{});
    out->prober_result_ = prober;
    out->tier_budget_ = *tb_out.budget;
    out->device_index_ = device_index;
    out->vmm_ops_ = *vmm_ops_res.value;
    out->green_ctx_.partition = green_ctx_partition;

    if (green_ctx_partition != nullptr) {
        out->green_ctx_.active = true;
        out->green_ctx_.backfill_sms = green_ctx_partition->backfill_sms();
        out->stream_.from_green_ctx = true;
        auto s = green_ctx_partition->create_backfill_stream();
        if (!s.ok()) {
            return Result<std::unique_ptr<PipelineARuntime>>::failure(std::format(
                "failed to create Pipeline A Green Context compute stream: {}", s.error));
        }
        out->stream_.compute = reinterpret_cast<cudaStream_t>(*s.value);
    } else if (const cudaError_t err =
                   cudaStreamCreateWithFlags(&out->stream_.compute, cudaStreamNonBlocking);
               err != cudaSuccess) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            std::format("failed to create Pipeline A compute stream: {}", cudaGetErrorString(err)));
    }

    PhysicalPageReservoirConfig res_cfg =
        make_cuda_reservoir_config(out->tier_budget_, prober.desktop_reserve_bytes,
                                   reinterpret_cast<VmmStreamHandle>(out->stream_.compute));
    auto res_out = PhysicalPageReservoir::create(out->vmm_ops_, std::move(res_cfg));
    if (!res_out.ok()) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            std::format("PhysicalPageReservoir::create failed: {}", res_out.error));
    }
    out->reservoir_ = std::move(*res_out.value);
    out->quiescer_ = std::make_unique<StreamQuiescer>(out->vmm_ops_);
    if (const warp_status_t st = out->quiescer_->register_stream(
            reinterpret_cast<VmmStreamHandle>(out->stream_.compute));
        st != WARP_OK) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            std::format("StreamQuiescer::register_stream failed for compute stream (status={})",
                        static_cast<int>(st)));
    }
    out->stream_.registered = true;

    out->graphs_budget_ =
        std::make_unique<CudaGraphsPoolBudget>(out->tier_budget_.cuda_graphs_pool_bytes);

    const uint64_t usable_vram_bytes = (prober.vram_usable_bytes > 0ULL)
                                           ? prober.vram_usable_bytes
                                           : out->tier_budget_.vram_usable_bytes;
    auto scratch_res = ScratchArena::create(
        *out->reservoir_, *out->quiescer_,
        ScratchArenaConfig{.slab_bytes = out->tier_budget_.va_scratch_bytes,
                           .encoder_region_bytes = kVmmDefaultEncoderRegionBytes,
                           .persistent_bytes =
                               default_persistent_scratch_bytes_for_vram(usable_vram_bytes)});
    if (!scratch_res.ok()) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            std::format("failed to create ScratchArena: {}", scratch_res.error));
    }
    out->scratch_arena_ = std::move(*scratch_res.value);

    const CublasLtWorkspaceLayout ws_layout = derive_cublaslt_workspace_layout(out->tier_budget_);
    auto ws_res = CudaDeviceArena::allocate(ws_layout.per_workspace_bytes);
    if (!ws_res.ok()) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            std::format("failed to allocate cuBLASLt workspace: {}", ws_res.error));
    }
    out->cublaslt_.workspace = std::move(*ws_res.value);
    if (const warp_status_t st = out->cublaslt_.pipeline.init(
            CublasLtSession::shared(), static_cast<std::byte*>(out->cublaslt_.workspace.data()),
            out->cublaslt_.workspace.size(), out->sm_count_target());
        st != WARP_OK) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            std::format("CublasLtPipelineState::init failed (status={})", static_cast<int>(st)));
    }

    // Measure live VRAM headroom once after allocating Zero-Page, VA_Scratch slab, and Pipeline A's
    // first cuBLASLt workspace. Reserve only still-unallocated runtime slices (desktop_reserve,
    // cuda_graphs_pool, and any unallocated 2nd cuBLASLt workspace on >= 64 SMs) without baking
    // dynamic pinned_mmu into the base arena budget; MemoryGovernor dynamically reconciles live
    // pinned_mmu and updates reservoir_->set_max_pages(...) on every transition.
    size_t free_now = 0U;
    size_t total_now = 0U;
    if (cudaMemGetInfo(&free_now, &total_now) != cudaSuccess) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            "cudaMemGetInfo failed after PipelineARuntime initialization");
    }
    const uint64_t unallocated_cublaslt =
        sat_sub_u64(out->tier_budget_.cublaslt_workspaces_bytes, out->cublaslt_.workspace.size());
    const uint64_t live_reserved = prober.desktop_reserve_bytes +
                                   out->tier_budget_.cuda_graphs_pool_bytes + unallocated_cublaslt;
    const uint64_t live_avail_for_arenas =
        sat_sub_u64(static_cast<uint64_t>(free_now), live_reserved);
    out->live_vram_arena_budget_bytes_ =
        std::min(out->tier_budget_.vram_budget_for_arenas_bytes, live_avail_for_arenas);
    const uint64_t startup_cap =
        1ULL + static_cast<uint64_t>(out->reservoir_->created_pages()) +
        (align_down_u64(out->live_vram_arena_budget_bytes_, kVmmPageBytes) / kVmmPageBytes);
    out->reservoir_->set_max_pages(startup_cap);

    return Result<std::unique_ptr<PipelineARuntime>>::success(std::move(out));
}

} // namespace warp::core
