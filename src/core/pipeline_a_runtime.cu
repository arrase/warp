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
    if (compute_stream_ != nullptr) {
        (void)cudaStreamSynchronize(compute_stream_);
    }
    cublaslt_executor_.cache().clear();
    cublaslt_pipeline_.reset();
    cublaslt_workspace_ = CudaDeviceArena{};
    if (compute_stream_registered_ && quiescer_) {
        (void)quiescer_->unregister_stream(reinterpret_cast<VmmStreamHandle>(compute_stream_));
        compute_stream_registered_ = false;
    }
    if (compute_stream_ != nullptr) {
        (void)cudaStreamDestroy(compute_stream_);
        compute_stream_ = nullptr;
    }
}

Result<std::unique_ptr<PipelineARuntime>>
PipelineARuntime::create(const warp_prober_result_t& prober, int device_index) {
    if (device_index < 0) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            "PipelineARuntime::create requires device_index >= 0");
    }
    if (prober.struct_size != sizeof(warp_prober_result_t) || prober.device_index != device_index ||
        prober.sm_count == 0U || prober.vram_total_bytes == 0ULL) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            "PipelineARuntime::create received invalid or mismatched warp_prober_result_t");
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

    if (const cudaError_t err =
            cudaStreamCreateWithFlags(&out->compute_stream_, cudaStreamNonBlocking);
        err != cudaSuccess) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            std::format("failed to create Pipeline A compute stream: {}", cudaGetErrorString(err)));
    }

    PhysicalPageReservoirConfig res_cfg =
        make_cuda_reservoir_config(out->tier_budget_, prober.desktop_reserve_bytes,
                                   reinterpret_cast<VmmStreamHandle>(out->compute_stream_));
    auto res_out = PhysicalPageReservoir::create(out->vmm_ops_, std::move(res_cfg));
    if (!res_out.ok()) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            std::format("PhysicalPageReservoir::create failed: {}", res_out.error));
    }
    out->reservoir_ = std::move(*res_out.value);
    out->quiescer_ = std::make_unique<StreamQuiescer>(out->vmm_ops_);
    if (const warp_status_t st = out->quiescer_->register_stream(
            reinterpret_cast<VmmStreamHandle>(out->compute_stream_));
        st != WARP_OK) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            std::format("StreamQuiescer::register_stream failed for compute stream (status={})",
                        static_cast<int>(st)));
    }
    out->compute_stream_registered_ = true;

    out->graphs_budget_ =
        std::make_unique<CudaGraphsPoolBudget>(out->tier_budget_.cuda_graphs_pool_bytes);

    auto scratch_res = ScratchArena::create(
        *out->reservoir_, *out->quiescer_,
        ScratchArenaConfig{.slab_bytes = out->tier_budget_.va_scratch_bytes,
                           .encoder_region_bytes = kVmmDefaultEncoderRegionBytes,
                           .persistent_bytes = kDefaultPersistentScratchBytes});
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
    out->cublaslt_workspace_ = std::move(*ws_res.value);
    if (const warp_status_t st = out->cublaslt_pipeline_.init(
            CublasLtSession::shared(), static_cast<std::byte*>(out->cublaslt_workspace_.data()),
            out->cublaslt_workspace_.size());
        st != WARP_OK) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            std::format("CublasLtPipelineState::init failed (status={})", static_cast<int>(st)));
    }

    // Calibrate live reservoir cap once after allocating Zero-Page, VA_Scratch slab, and cuBLASLt
    // workspace/context so subsequent multi-model loads share a single ground-truth VRAM budget.
    size_t free_now = 0U;
    size_t total_now = 0U;
    if (cudaMemGetInfo(&free_now, &total_now) != cudaSuccess) {
        return Result<std::unique_ptr<PipelineARuntime>>::failure(
            "cudaMemGetInfo failed after PipelineARuntime initialization");
    }
    const uint64_t pinned_mmu = PinnedHostMemory::global().active_mmu_vram_overhead_bytes();
    const uint64_t reserved =
        prober.desktop_reserve_bytes + pinned_mmu + out->tier_budget_.cuda_graphs_pool_bytes;
    const uint64_t avail_vram = sat_sub_u64(static_cast<uint64_t>(free_now), reserved);
    const uint64_t live_cap = 1ULL + static_cast<uint64_t>(out->reservoir_->created_pages()) +
                              (avail_vram / kVmmPageBytes);
    out->reservoir_->set_max_pages(std::min(out->reservoir_->max_pages(), live_cap));

    return Result<std::unique_ptr<PipelineARuntime>>::success(std::move(out));
}

} // namespace warp::core
