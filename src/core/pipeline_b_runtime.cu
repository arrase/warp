#include "warp/core/pipeline_b_runtime.hpp"

#include "warp/vmm.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <utility>

namespace warp::core {

namespace {

void destroy_pipe_b_stream(cudaStream_t& stream, bool from_green_ctx,
                           GreenCtxPartition* partition) noexcept {
    if (stream == nullptr) {
        return;
    }
    if (from_green_ctx && partition != nullptr) {
        (void)partition->destroy_stream(reinterpret_cast<VmmStreamHandle>(stream));
    } else {
        (void)cudaStreamDestroy(stream);
    }
    stream = nullptr;
}

} // namespace

PipelineBRuntime::~PipelineBRuntime() noexcept {
    if (compute_stream_ != nullptr) {
        (void)cudaStreamSynchronize(compute_stream_);
    }
    if (copy_stream_ != nullptr) {
        (void)cudaStreamSynchronize(copy_stream_);
    }
    cublaslt_executor_.cache().clear();
    cublaslt_pipeline_.reset();
    cublaslt_workspace_ = CudaDeviceArena{};
    if (copy_stream_registered_ && quiescer_ != nullptr) {
        (void)quiescer_->unregister_stream(reinterpret_cast<VmmStreamHandle>(copy_stream_));
        copy_stream_registered_ = false;
    }
    if (compute_stream_registered_ && quiescer_ != nullptr) {
        (void)quiescer_->unregister_stream(reinterpret_cast<VmmStreamHandle>(compute_stream_));
        compute_stream_registered_ = false;
    }
    destroy_pipe_b_stream(copy_stream_, streams_from_green_ctx_, green_ctx_partition_);
    destroy_pipe_b_stream(compute_stream_, streams_from_green_ctx_, green_ctx_partition_);
}

Result<std::unique_ptr<PipelineBRuntime>>
PipelineBRuntime::create(const warp_prober_result_t& prober, const PipelineBRuntimeConfig& cfg) {
    if (cfg.device_index < 0 || cfg.reservoir == nullptr || cfg.quiescer == nullptr ||
        cfg.graphs_budget == nullptr || cfg.encoder_region_scratch == nullptr) {
        return Result<std::unique_ptr<PipelineBRuntime>>::failure(
            "PipelineBRuntime::create requires valid device_index and non-null runtime refs");
    }
    if (prober.struct_size != sizeof(warp_prober_result_t) ||
        prober.device_index != cfg.device_index || prober.sm_count == 0U ||
        prober.vram_total_bytes == 0ULL) {
        return Result<std::unique_ptr<PipelineBRuntime>>::failure(
            "PipelineBRuntime::create received invalid or mismatched warp_prober_result_t");
    }
    if (cfg.green_ctx_partition != nullptr &&
        cfg.green_ctx_partition->device_index() != cfg.device_index) {
        return Result<std::unique_ptr<PipelineBRuntime>>::failure(
            "PipelineBRuntime::create received GreenCtxPartition for mismatched device_index");
    }
    if (const cudaError_t err = cudaSetDevice(cfg.device_index); err != cudaSuccess) {
        return Result<std::unique_ptr<PipelineBRuntime>>::failure(
            std::format("cudaSetDevice({}) failed: {}", cfg.device_index, cudaGetErrorString(err)));
    }

    int least_priority = 0;
    int greatest_priority = 0;
    if (const cudaError_t err =
            cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority);
        err != cudaSuccess) {
        return Result<std::unique_ptr<PipelineBRuntime>>::failure(
            std::format("cudaDeviceGetStreamPriorityRange failed: {}", cudaGetErrorString(err)));
    }

    auto out = std::make_unique<PipelineBRuntime>(PrivateTag{});
    out->prober_result_ = prober;
    out->device_index_ = cfg.device_index;
    out->reservoir_ = cfg.reservoir;
    out->quiescer_ = cfg.quiescer;
    out->graphs_budget_ = cfg.graphs_budget;
    out->encoder_region_scratch_ = cfg.encoder_region_scratch;
    out->green_ctx_partition_ = cfg.green_ctx_partition;

    if (cfg.green_ctx_partition != nullptr) {
        out->green_ctx_active_ = true;
        out->green_ctx_p0_sms_ = cfg.green_ctx_partition->p0_sms();
        out->streams_from_green_ctx_ = true;

        auto cs = cfg.green_ctx_partition->create_p0_stream(greatest_priority);
        if (!cs.ok()) {
            return Result<std::unique_ptr<PipelineBRuntime>>::failure(std::format(
                "failed to create Pipeline B Green Context compute stream: {}", cs.error));
        }
        out->compute_stream_ = reinterpret_cast<cudaStream_t>(*cs.value);

        auto cps = cfg.green_ctx_partition->create_p0_stream(greatest_priority);
        if (!cps.ok()) {
            return Result<std::unique_ptr<PipelineBRuntime>>::failure(std::format(
                "failed to create Pipeline B Green Context copy stream: {}", cps.error));
        }
        out->copy_stream_ = reinterpret_cast<cudaStream_t>(*cps.value);
    } else {
        if (const cudaError_t err = cudaStreamCreateWithPriority(
                &out->compute_stream_, cudaStreamNonBlocking, greatest_priority);
            err != cudaSuccess) {
            return Result<std::unique_ptr<PipelineBRuntime>>::failure(std::format(
                "failed to create Pipeline B compute stream: {}", cudaGetErrorString(err)));
        }
        if (const cudaError_t err = cudaStreamCreateWithPriority(
                &out->copy_stream_, cudaStreamNonBlocking, greatest_priority);
            err != cudaSuccess) {
            return Result<std::unique_ptr<PipelineBRuntime>>::failure(std::format(
                "failed to create Pipeline B copy stream: {}", cudaGetErrorString(err)));
        }
    }

    if (const warp_status_t st = out->quiescer_->register_stream(
            reinterpret_cast<VmmStreamHandle>(out->compute_stream_));
        st != WARP_OK) {
        return Result<std::unique_ptr<PipelineBRuntime>>::failure(std::format(
            "StreamQuiescer::register_stream failed for Pipeline B compute stream (status={})",
            static_cast<int>(st)));
    }
    out->compute_stream_registered_ = true;

    if (const warp_status_t st =
            out->quiescer_->register_stream(reinterpret_cast<VmmStreamHandle>(out->copy_stream_));
        st != WARP_OK) {
        return Result<std::unique_ptr<PipelineBRuntime>>::failure(std::format(
            "StreamQuiescer::register_stream failed for Pipeline B copy stream (status={})",
            static_cast<int>(st)));
    }
    out->copy_stream_registered_ = true;

    // Reserve a minimal 1-page VA EncoderRegion stub (0 physical VRAM mapped at rest, backed by
    // Zero-Page RO) because ScratchArena::create requires a page-aligned non-zero EncoderRegion VA
    // span; actual multimodal encoder borrows use the shared encoder_region_scratch_.
    auto scratch_res = ScratchArena::create(
        *out->reservoir_, *out->quiescer_,
        ScratchArenaConfig{.slab_bytes = cfg.local_scratch_slab_bytes,
                           .encoder_region_bytes = kVmmPageBytes,
                           .persistent_bytes = cfg.local_scratch_persistent_bytes});
    if (!scratch_res.ok()) {
        return Result<std::unique_ptr<PipelineBRuntime>>::failure(
            std::format("failed to create Pipeline B local ScratchArena: {}", scratch_res.error));
    }
    out->local_act_scratch_ = std::move(*scratch_res.value);

    uint64_t ws_bytes = cfg.cublaslt_workspace_bytes;
    if (ws_bytes == 0ULL) {
        if (prober.sm_count >= kGreenCtxMinSmCount) {
            const TierBudgetOutcome tb_out = compute_tier_budget(TierBudgetInput{
                .vram_total_bytes = prober.vram_total_bytes,
                .vram_free_bytes = prober.vram_free_bytes,
                .desktop_reserve_bytes = prober.desktop_reserve_bytes,
                .sm_count = prober.sm_count,
            });
            if (!tb_out.ok()) {
                return Result<std::unique_ptr<PipelineBRuntime>>::failure(
                    "compute_tier_budget failed while deriving Pipeline B cuBLASLt workspace");
            }
            ws_bytes = derive_cublaslt_workspace_layout(*tb_out.budget).per_workspace_bytes;
        } else {
            ws_bytes = kDefaultSmallSmPipeBCublasLtWorkspaceBytes;
        }
    }

    auto ws_res = CudaDeviceArena::allocate(ws_bytes);
    if (!ws_res.ok()) {
        return Result<std::unique_ptr<PipelineBRuntime>>::failure(
            std::format("failed to allocate Pipeline B cuBLASLt workspace ({} bytes): {}", ws_bytes,
                        ws_res.error));
    }
    out->cublaslt_workspace_ = std::move(*ws_res.value);

    if (const warp_status_t st = out->cublaslt_pipeline_.init(
            CublasLtSession::shared(), static_cast<std::byte*>(out->cublaslt_workspace_.data()),
            out->cublaslt_workspace_.size(), out->sm_count_target());
        st != WARP_OK) {
        return Result<std::unique_ptr<PipelineBRuntime>>::failure(std::format(
            "Pipeline B CublasLtPipelineState::init failed (status={})", static_cast<int>(st)));
    }

    return Result<std::unique_ptr<PipelineBRuntime>>::success(std::move(out));
}

} // namespace warp::core
