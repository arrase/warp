#include "qwen4_35b_snapshot_cache.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <string>
#include <utility>

namespace warp::models::qwen4_35b {
namespace {

[[nodiscard]] warp_status_t cuda_to_warp(cudaError_t err) noexcept {
    if (err == cudaSuccess) {
        return WARP_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
    return (err == cudaErrorInvalidValue) ? WARP_ERR_INVALID_ARG : WARP_ERR_CUDA;
}

[[nodiscard]] warp_status_t validate_qsa_tail_span(const void* base_ptr, size_t layer_stride_bytes,
                                                   int slot_id, uint64_t slot_bytes) noexcept {
    if (base_ptr == nullptr || slot_id < 0 || slot_bytes == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }
    const size_t required = (static_cast<size_t>(slot_id) + 1U) * static_cast<size_t>(slot_bytes);
    if (layer_stride_bytes < required) {
        return WARP_ERR_INVALID_ARG;
    }
    return WARP_OK;
}

} // namespace

warp_status_t reset_qwen4_slot_device_state(const Qwen4GpuResetSlotParams& params) noexcept {
    if (params.gdn_pool == nullptr || !params.gdn_pool->valid() || params.slot_id < 0 ||
        params.slot_id >= params.gdn_pool->active_slots() || params.d_ple_conv_state == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.gdn_pool->is_poisoned()) {
        const warp_status_t st = params.gdn_pool->poison_status();
        return (st != WARP_OK) ? st : WARP_ERR_CUDA;
    }
    if (params.gdn_pool->is_parked()) {
        return WARP_ERR_BUSY;
    }

    const VmmDevicePtr gdn_va = params.gdn_pool->slot_base_va(params.slot_id);
    const uint64_t gdn_bytes = params.gdn_pool->slot_bytes();
    const uint64_t ple_bytes = ple::compute_ple_conv_state_bytes(params.ple_cfg, 1U);
    if (gdn_va == 0ULL || gdn_bytes == 0ULL || ple_bytes == 0ULL) {
        return WARP_ERR_INVALID_ARG;
    }

    auto* const gdn_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(gdn_va));
    if (const cudaError_t err =
            cudaMemsetAsync(gdn_ptr, 0, static_cast<size_t>(gdn_bytes), params.stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }
    if (const cudaError_t err = cudaMemsetAsync(params.d_ple_conv_state, 0,
                                                static_cast<size_t>(ple_bytes), params.stream);
        err != cudaSuccess) {
        return cuda_to_warp(err);
    }

    if (params.d_qsa_tail_states_base != nullptr && params.num_qsa_layers > 0U &&
        params.qsa_tail_slot_bytes > 0U) {
        if (const warp_status_t st = validate_qsa_tail_span(
                params.d_qsa_tail_states_base, params.qsa_tail_layer_stride_bytes, params.slot_id,
                params.qsa_tail_slot_bytes);
            st != WARP_OK) {
            return st;
        }
        auto* const base = static_cast<std::byte*>(params.d_qsa_tail_states_base);
        const size_t slot_off = static_cast<size_t>(params.slot_id) * params.qsa_tail_slot_bytes;
        for (uint32_t l = 0U; l < params.num_qsa_layers; ++l) {
            std::byte* const dst =
                base + (static_cast<size_t>(l) * params.qsa_tail_layer_stride_bytes) + slot_off;
            if (const cudaError_t err =
                    cudaMemsetAsync(dst, 0, params.qsa_tail_slot_bytes, params.stream);
                err != cudaSuccess) {
                return cuda_to_warp(err);
            }
        }
    }
    return WARP_OK;
}

Qwen4SnapshotCache::Qwen4SnapshotCache(PrivateTag, const Qwen4SnapshotLayout& layout,
                                       uint32_t capacity_slots)
    : index_(layout, capacity_slots) {}

Qwen4SnapshotCache::~Qwen4SnapshotCache() noexcept {
    index_.clear_with([this]() noexcept { drain_all_slab_events_locked(); });
    destroy_cuda_events();
}

Result<std::unique_ptr<Qwen4SnapshotCache>>
Qwen4SnapshotCache::create(const Qwen4SnapshotPoolConfig& cfg, PinnedHostMemory* pinned_mem) {
    if (cfg.layout.gdn_bytes == 0ULL || cfg.layout.ple_conv_bytes == 0ULL ||
        cfg.layout.num_gdn_layers == 0U ||
        ple::validate_ple_config(cfg.layout.ple_cfg) != WARP_OK ||
        gdn::validate_gdn_config(cfg.layout.gdn_cfg) != WARP_OK) {
        return Result<std::unique_ptr<Qwen4SnapshotCache>>::failure(
            "invalid Qwen4SnapshotLayout passed to Qwen4SnapshotCache::create");
    }

    const uint32_t eff_slots = compute_effective_snapshot_slots(cfg.layout, cfg.max_snapshot_slots,
                                                                cfg.max_pinned_ram_budget_bytes);
    auto cache = std::make_unique<Qwen4SnapshotCache>(PrivateTag{}, cfg.layout, eff_slots);
    if (eff_slots == 0U) {
        return Result<std::unique_ptr<Qwen4SnapshotCache>>::success(std::move(cache));
    }

    uint64_t gdn_slab_bytes = 0ULL;
    uint64_t ple_slab_bytes = 0ULL;
    if (!checked_mul(static_cast<uint64_t>(eff_slots), cfg.layout.gdn_bytes, gdn_slab_bytes) ||
        !checked_mul(static_cast<uint64_t>(eff_slots), cfg.layout.ple_conv_bytes, ple_slab_bytes)) {
        return Result<std::unique_ptr<Qwen4SnapshotCache>>::failure(
            "snapshot slab byte size overflow");
    }

    PinnedHostMemory& mem = (pinned_mem != nullptr) ? *pinned_mem : PinnedHostMemory::global();
    PinnedHostMemory::ReserveOutcome pin_res =
        mem.reserve_unregistered(static_cast<size_t>(gdn_slab_bytes));
    if (!pin_res.ok()) {
        return Result<std::unique_ptr<Qwen4SnapshotCache>>::failure(
            std::format("failed to reserve {} B pinned host slab for Qwen4 GDN snapshots: {}",
                        gdn_slab_bytes, pin_res.error));
    }
    if (auto reg = pin_res.block->pin_with_cuda(HostRegisterMode::Portable); !reg.ok()) {
        return Result<std::unique_ptr<Qwen4SnapshotCache>>::failure(
            std::format("failed to register Qwen4 GDN snapshot slab with CUDA: {}", reg.error));
    }
    cache->gdn_pinned_slab_ = std::move(*pin_res.block);

    PinnedHostMemory::ReserveOutcome aux_res =
        mem.reserve_unregistered(static_cast<size_t>(ple_slab_bytes));
    if (!aux_res.ok()) {
        return Result<std::unique_ptr<Qwen4SnapshotCache>>::failure(
            std::format("failed to reserve {} B pinned host slab for Qwen4 PLE snapshots: {}",
                        ple_slab_bytes, aux_res.error));
    }
    if (auto reg = aux_res.block->pin_with_cuda(HostRegisterMode::Portable); !reg.ok()) {
        return Result<std::unique_ptr<Qwen4SnapshotCache>>::failure(
            std::format("failed to register Qwen4 PLE snapshot slab with CUDA: {}", reg.error));
    }
    cache->aux_pinned_slab_ = std::move(*aux_res.block);

    if (const cudaError_t err =
            cudaEventCreateWithFlags(&cache->deferral_ready_event_, cudaEventDisableTiming);
        err != cudaSuccess) {
        return Result<std::unique_ptr<Qwen4SnapshotCache>>::failure(
            std::string("cudaEventCreateWithFlags(deferral_ready) failed: ") +
            cudaGetErrorString(err));
    }
    if (const cudaError_t err =
            cudaEventCreateWithFlags(&cache->restore_ready_event_, cudaEventDisableTiming);
        err != cudaSuccess) {
        return Result<std::unique_ptr<Qwen4SnapshotCache>>::failure(
            std::string("cudaEventCreateWithFlags(restore_ready) failed: ") +
            cudaGetErrorString(err));
    }

    cache->slab_events_.resize(eff_slots);
    for (SlabCudaEvents& ev : cache->slab_events_) {
        if (const cudaError_t err = cudaEventCreateWithFlags(&ev.d2h_done, cudaEventDisableTiming);
            err != cudaSuccess) {
            return Result<std::unique_ptr<Qwen4SnapshotCache>>::failure(
                std::string("cudaEventCreateWithFlags(d2h_done) failed: ") +
                cudaGetErrorString(err));
        }
        if (const cudaError_t err = cudaEventCreateWithFlags(&ev.h2d_done, cudaEventDisableTiming);
            err != cudaSuccess) {
            return Result<std::unique_ptr<Qwen4SnapshotCache>>::failure(
                std::string("cudaEventCreateWithFlags(h2d_done) failed: ") +
                cudaGetErrorString(err));
        }
    }

    return Result<std::unique_ptr<Qwen4SnapshotCache>>::success(std::move(cache));
}

warp_status_t Qwen4SnapshotCache::wait_slab_idle_locked(uint32_t slab_idx) noexcept {
    SlabCudaEvents& ev = slab_events_[slab_idx];
    if (ev.d2h_pending) {
        if (const cudaError_t err = cudaEventSynchronize(ev.d2h_done); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        ev.d2h_pending = false;
        if (last_deferral_d2h_event_ == ev.d2h_done) {
            last_deferral_d2h_event_ = nullptr;
        }
    }
    if (ev.h2d_pending) {
        if (const cudaError_t err = cudaEventSynchronize(ev.h2d_done); err != cudaSuccess) {
            return cuda_to_warp(err);
        }
        ev.h2d_pending = false;
    }
    return WARP_OK;
}

void Qwen4SnapshotCache::drain_all_slab_events_locked() noexcept {
    for (SlabCudaEvents& ev : slab_events_) {
        if (ev.d2h_pending && ev.d2h_done != nullptr) {
            (void)cudaEventSynchronize(ev.d2h_done);
            ev.d2h_pending = false;
        }
        if (ev.h2d_pending && ev.h2d_done != nullptr) {
            (void)cudaEventSynchronize(ev.h2d_done);
            ev.h2d_pending = false;
        }
    }
    last_deferral_d2h_event_ = nullptr;
}

void Qwen4SnapshotCache::destroy_cuda_events() noexcept {
    for (SlabCudaEvents& ev : slab_events_) {
        if (ev.d2h_done != nullptr) {
            (void)cudaEventDestroy(ev.d2h_done);
            ev.d2h_done = nullptr;
        }
        if (ev.h2d_done != nullptr) {
            (void)cudaEventDestroy(ev.h2d_done);
            ev.h2d_done = nullptr;
        }
    }
    slab_events_.clear();
    if (deferral_ready_event_ != nullptr) {
        (void)cudaEventDestroy(deferral_ready_event_);
        deferral_ready_event_ = nullptr;
    }
    if (restore_ready_event_ != nullptr) {
        (void)cudaEventDestroy(restore_ready_event_);
        restore_ready_event_ = nullptr;
    }
    last_deferral_d2h_event_ = nullptr;
}

bool Qwen4SnapshotCache::has_snapshot(scheduler::PrefixHash key) const noexcept {
    return index_.has_snapshot(key);
}

warp_status_t Qwen4SnapshotCache::publish_snapshot(const Qwen4GpuPublishParams& params) noexcept {
    if (index_.capacity_slots() == 0U) {
        return WARP_OK;
    }
    const Qwen4SnapshotLayout& lay = index_.layout();
    if (params.gdn_pool == nullptr || !params.gdn_pool->valid() || params.slot_id < 0 ||
        params.slot_id >= params.gdn_pool->active_slots() ||
        params.gdn_pool->slot_bytes() != lay.gdn_bytes || params.d_ple_conv_state == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (params.gdn_pool->is_poisoned()) {
        const warp_status_t st = params.gdn_pool->poison_status();
        return (st != WARP_OK) ? st : WARP_ERR_CUDA;
    }
    if (params.gdn_pool->is_parked()) {
        return WARP_ERR_BUSY;
    }
    if (params.copy_stream == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }

    return index_.publish_with(params.key, params.meta, [&](uint32_t slab_idx) noexcept {
        if (const warp_status_t st = wait_slab_idle_locked(slab_idx); st != WARP_OK) {
            return st;
        }

        SlabCudaEvents& ev = slab_events_[slab_idx];
        const auto idx = static_cast<size_t>(slab_idx);
        std::byte* const gdn_dst =
            gdn_pinned_slab_.data() + (idx * static_cast<size_t>(lay.gdn_bytes));
        auto* const ple_dst = reinterpret_cast<__nv_bfloat16*>(
            aux_pinned_slab_.data() + (idx * static_cast<size_t>(lay.ple_conv_bytes)));

        // Issue Plane 2 (PLE) async D2H into pinned host RAM on compute_stream BEFORE Plane 1
        // (GDN) so ev.d2h_done transitively covers all planes.
        if (const warp_status_t st = ple::ple_conv_snapshot(params.d_ple_conv_state, ple_dst,
                                                            lay.ple_cfg, params.compute_stream);
            st != WARP_OK) {
            return st;
        }

        // Plane 1: GDN async D2H via deferral slot + copy_stream.
        const gdn::GdnSnapshotEvacuateParams gdn_ev{
            .pool = params.gdn_pool,
            .slot_id = params.slot_id,
            .dst_pinned_host = gdn_dst,
            .dst_capacity_bytes = static_cast<size_t>(lay.gdn_bytes),
            .compute_stream = params.compute_stream,
            .copy_stream = params.copy_stream,
            .prev_d2h_done_event = last_deferral_d2h_event_,
            .deferral_ready_event = deferral_ready_event_,
            .d2h_done_event = ev.d2h_done,
        };
        if (const warp_status_t st = gdn::gdn_snapshot_evacuate_d2h_async(gdn_ev); st != WARP_OK) {
            return st;
        }
        ev.d2h_pending = true;
        last_deferral_d2h_event_ = ev.d2h_done;
        return WARP_OK;
    });
}

warp_status_t Qwen4SnapshotCache::restore_snapshot(const Qwen4GpuRestoreParams& params,
                                                   Qwen4SnapshotMetadata& out_meta) noexcept {
    const Qwen4SnapshotLayout& lay = index_.layout();
    if (params.gdn_pool == nullptr || !params.gdn_pool->valid() || params.dst_slot_id < 0 ||
        params.dst_slot_id >= params.gdn_pool->active_slots() ||
        params.gdn_pool->slot_bytes() != lay.gdn_bytes || params.d_ple_conv_state == nullptr) {
        out_meta = Qwen4SnapshotMetadata::initial(lay.ple_cfg.eos_token_id);
        return WARP_ERR_INVALID_ARG;
    }
    if (params.gdn_pool->is_poisoned()) {
        out_meta = Qwen4SnapshotMetadata::initial(lay.ple_cfg.eos_token_id);
        const warp_status_t st = params.gdn_pool->poison_status();
        return (st != WARP_OK) ? st : WARP_ERR_CUDA;
    }
    if (params.gdn_pool->is_parked()) {
        out_meta = Qwen4SnapshotMetadata::initial(lay.ple_cfg.eos_token_id);
        return WARP_ERR_BUSY;
    }

    return index_.restore_with(params.key, out_meta, [&](uint32_t slab_idx) noexcept {
        SlabCudaEvents& ev = slab_events_[slab_idx];
        const cudaStream_t copy_stream =
            (params.copy_stream != nullptr) ? params.copy_stream : params.compute_stream;

        // Order copy_stream after any preceding compute_stream work (e.g. on_slot_allocated
        // cudaMemsetAsync) to prevent cross-stream WAW races on GDN and PLE device slots.
        if (const cudaError_t rerr = cudaEventRecord(restore_ready_event_, params.compute_stream);
            rerr != cudaSuccess) {
            return cuda_to_warp(rerr);
        }
        if (const cudaError_t werr = cudaStreamWaitEvent(copy_stream, restore_ready_event_, 0U);
            werr != cudaSuccess) {
            return cuda_to_warp(werr);
        }

        // If this entry's async D2H is still in flight, order copy_stream on d2h_done GPU-side
        // without blocking the host thread.
        if (ev.d2h_pending) {
            const cudaError_t qerr = cudaEventQuery(ev.d2h_done);
            if (qerr == cudaSuccess) {
                ev.d2h_pending = false;
                if (last_deferral_d2h_event_ == ev.d2h_done) {
                    last_deferral_d2h_event_ = nullptr;
                }
            } else if (qerr == cudaErrorNotReady) {
                if (const cudaError_t werr = cudaStreamWaitEvent(copy_stream, ev.d2h_done, 0U);
                    werr != cudaSuccess) {
                    return cuda_to_warp(werr);
                }
            } else {
                return cuda_to_warp(qerr);
            }
        }

        const auto idx = static_cast<size_t>(slab_idx);
        const std::byte* const gdn_src =
            gdn_pinned_slab_.data() + (idx * static_cast<size_t>(lay.gdn_bytes));
        const auto* const ple_src = reinterpret_cast<const __nv_bfloat16*>(
            aux_pinned_slab_.data() + (idx * static_cast<size_t>(lay.ple_conv_bytes)));

        // Plane 2: PLE dilated short_conv[9] H2D restore on copy_stream BEFORE Plane 1 (GDN) so
        // ev.h2d_done transitively covers both PLE and GDN H2D transfers before compute_stream
        // executes or wait_slab_idle_locked/drain_all_slab_events_locked reuses aux_pinned_slab_.
        if (const warp_status_t st =
                ple::ple_conv_restore(ple_src, params.d_ple_conv_state, lay.ple_cfg, copy_stream);
            st != WARP_OK) {
            return st;
        }

        // Plane 1: GDN H2D restore on copy_stream -> records ev.h2d_done and makes compute_stream
        // wait on ev.h2d_done.
        const gdn::GdnSnapshotRestoreParams gdn_rs{
            .pool = params.gdn_pool,
            .dst_slot_id = params.dst_slot_id,
            .src_pinned_host = gdn_src,
            .src_bytes = static_cast<size_t>(lay.gdn_bytes),
            .copy_stream = copy_stream,
            .compute_stream = params.compute_stream,
            .h2d_done_event = ev.h2d_done,
        };
        if (const warp_status_t st = gdn::gdn_snapshot_restore_h2d_async(gdn_rs); st != WARP_OK) {
            if (cudaEventRecord(ev.h2d_done, copy_stream) == cudaSuccess) {
                ev.h2d_pending = true;
            }
            return st;
        }
        ev.h2d_pending = true;
        return WARP_OK;
    });
}

bool Qwen4SnapshotCache::evict_key(scheduler::PrefixHash key) noexcept {
    return index_.evict_key(key);
}

void Qwen4SnapshotCache::clear() noexcept {
    index_.clear_with([this]() noexcept { drain_all_slab_events_locked(); });
}

Qwen4SnapshotStats Qwen4SnapshotCache::stats() const noexcept {
    return index_.stats();
}

void Qwen4SnapshotCache::fill_gdn_cache_metrics(scheduler::EngineMetrics& out) const noexcept {
    index_.fill_gdn_cache_metrics(out);
}

uint64_t Qwen4SnapshotCache::pinned_bytes_used() const noexcept {
    return index_.stats().pinned_bytes_used;
}

uint64_t Qwen4SnapshotCache::pinned_slab_reserved_bytes() const noexcept {
    return static_cast<uint64_t>(gdn_pinned_slab_.mapped_size()) +
           static_cast<uint64_t>(aux_pinned_slab_.mapped_size());
}

uint32_t Qwen4SnapshotCache::capacity_slots() const noexcept {
    return index_.capacity_slots();
}

} // namespace warp::models::qwen4_35b
