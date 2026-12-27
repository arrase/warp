#include "attn_internal.cuh"
#include "attn_kv_access.cuh"
#include "attn_mma_primitives.cuh"
#include "attn_softmax.cuh"
#include "fa2_prefill_core.cuh"
#include "warp/attn/attn.hpp"
#include "warp/kernels/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace warp::attn {

[[nodiscard]] warp_status_t prepare_fa2_decode_kernels(const AttnLayerConfig& cfg) noexcept;

namespace {

inline constexpr int kMaxGridY = 65535;

template <int kHeadDim> struct PagedKvLoader {
    const KvDeviceView& kv;
    int seq_id = 0;
    int kv_head = 0;

    __device__ __forceinline__ void load_kv_pair_cp_async(__nv_bfloat16* s_k, __nv_bfloat16* s_v,
                                                          int tile_k_start, int k_end,
                                                          int tid) const noexcept {
        using L = Fa2PrefillLayout<kHeadDim>;
        constexpr int kVecsPerRow = kHeadDim / 8;
        constexpr int kRowsPerStep = L::kThreads / kVecsPerRow;
        static_assert((L::kThreads % kVecsPerRow) == 0);

        const int r_tid = tid / kVecsPerRow;
        const int c_vec = tid - (r_tid * kVecsPerRow);
        const int ring_cap = kv.ring_capacity_tokens;

        // Fast path: power-of-2 block_tokens and (no ring OR ring_cap >= Bc so at most 1 wrap).
        // Keeps the unrolled inner loop free of software div/mod and extra reconvergence branches.
        if (seq_id >= 0 && kv.block_tokens_shift >= 0 &&
            (ring_cap == 0 || ring_cap >= kPrefillBc)) {
            const int shift = kv.block_tokens_shift;
            const int mask = kv.block_tokens_mask;
            const size_t seq_off =
                static_cast<size_t>(seq_id) * static_cast<size_t>(kv.max_logical_blocks_per_seq);
            const bool is_unified = (kv.kv_layout == KvStorageLayout::UnifiedKV);
            const int ring_base = (ring_cap > 0) ? (tile_k_start % ring_cap) : tile_k_start;

#pragma unroll
            for (int r = r_tid; r < kPrefillBc; r += kRowsPerStep) {
                const int k_pos = tile_k_start + r;
                const int dst_off = (r * L::kStride) + (c_vec * 8);
                const void* k_src = kv.base_va;
                const void* v_src = kv.base_va;
                int k_bytes = 0;
                int v_bytes = 0;
                if (k_pos < k_end) {
                    int32_t ring_pos = ring_base + r;
                    if (ring_cap > 0 && ring_pos >= ring_cap) {
                        ring_pos -= ring_cap;
                    }
                    const int32_t logical_blk = ring_pos >> shift;
                    const int tok_in_blk = ring_pos & mask;
                    if (logical_blk >= 0 && logical_blk < kv.max_logical_blocks_per_seq) {
                        const size_t entry = seq_off + static_cast<size_t>(logical_blk);
                        uint32_t k_blk = kv.guard_block_id;
                        uint32_t v_blk = kv.guard_block_id;
                        if (is_unified) {
                            const uint32_t raw = kv.d_block_tables[entry];
                            k_blk = raw;
                            v_blk = raw;
                        } else {
                            k_blk = kv.d_block_tables[entry * 2U];
                            v_blk = kv.d_block_tables[(entry * 2U) + 1U];
                        }
                        if (k_blk < kv.guard_block_id) {
                            k_src = kv_k_head_ptr(kv, k_blk, tok_in_blk, kv_head) + (c_vec * 8);
                            k_bytes = 16;
                        }
                        if (v_blk < kv.guard_block_id) {
                            v_src = kv_v_head_ptr(kv, v_blk, tok_in_blk, kv_head) + (c_vec * 8);
                            v_bytes = 16;
                        }
                    }
                }
                cp_async_cg_16(s_k + dst_off, k_src, k_bytes);
                cp_async_cg_16(s_v + dst_off, v_src, v_bytes);
            }
            return;
        }

        // Generic fallback (non-power-of-2 block_tokens or tiny synthetic ring_cap < Bc).
#pragma unroll 1
        for (int r = r_tid; r < kPrefillBc; r += kRowsPerStep) {
            const int k_pos = tile_k_start + r;
            const int dst_off = (r * L::kStride) + (c_vec * 8);
            const void* k_src = kv.base_va;
            const void* v_src = kv.base_va;
            int k_bytes = 0;
            int v_bytes = 0;
            if (k_pos < k_end) {
                uint32_t k_blk = kv.guard_block_id;
                uint32_t v_blk = kv.guard_block_id;
                int tok_in_blk = 0;
                kv_block_ids_for_pos(kv, seq_id, k_pos, k_blk, v_blk, tok_in_blk);
                if (k_blk < kv.guard_block_id) {
                    k_src = kv_k_head_ptr(kv, k_blk, tok_in_blk, kv_head) + (c_vec * 8);
                    k_bytes = 16;
                }
                if (v_blk < kv.guard_block_id) {
                    v_src = kv_v_head_ptr(kv, v_blk, tok_in_blk, kv_head) + (c_vec * 8);
                    v_bytes = 16;
                }
            }
            cp_async_cg_16(s_k + dst_off, k_src, k_bytes);
            cp_async_cg_16(s_v + dst_off, v_src, v_bytes);
        }
    }
};

template <int kHeadDim, typename MaskPolicy>
__global__ void __launch_bounds__(Fa2PrefillLayout<kHeadDim>::kThreads, kPrefillMinCtas<kHeadDim>)
    fa2_prefill_kernel(const __nv_bfloat16* q, __nv_bfloat16* out, int q_len, int q_offset,
                       int kv_len, int seq_id, int n_head, int group_size, int window_size,
                       float attn_scale, KvDeviceView kv) {
    using L = Fa2PrefillLayout<kHeadDim>;

    warp::kernels::pdl_wait();

    // Reverse q_block so long causal blocks launch first, reducing wave-tail imbalance.
    const int q_block = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int q_tile_start = q_block * L::kBr;
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / group_size;

    const int q_tile_rows = ((q_len - q_tile_start) < L::kBr) ? (q_len - q_tile_start) : L::kBr;
    const int q_min = q_offset + q_tile_start;
    const int q_max = q_min + q_tile_rows - 1;

    int k_start = 0;
    int k_end = 0;
    MaskPolicy::compute_kv_tile_bounds(q_min, q_max, kv_len, window_size, k_start, k_end);

    extern __shared__ __align__(16) uint8_t smem_raw[];
    const size_t row_stride = static_cast<size_t>(n_head) * static_cast<size_t>(kHeadDim);
    const PagedKvLoader<kHeadDim> kv_loader{.kv = kv, .seq_id = seq_id, .kv_head = kv_head};
    const PlainStoreEpilogue<kHeadDim> epilogue{.out = out, .out_row_stride = row_stride};

    fa2_prefill_execute_tile<kHeadDim, 1, MaskPolicy>(
        smem_raw, q, row_stride, q_tile_start, q_len, q_min, q_min, q_max, q_head, window_size,
        attn_scale, k_start, k_end, 0, 0, kv_loader, epilogue);

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(Fa2PrefillLayout<256>::kThreads, kPrefillMinCtas<256>)
    fa2_prefill_swa_hybrid_span_hd256_kernel(const __nv_bfloat16* q, __nv_bfloat16* out, int q_len,
                                             int q_offset, int kv_len, int seq_id, int n_head,
                                             int group_size, int window_size, float attn_scale,
                                             KvDeviceView kv, const AttnBidirSpan* d_bidir_spans,
                                             int num_bidir_spans) {
    using L = Fa2PrefillLayout<256>;

    warp::kernels::pdl_wait();

    // Reverse q_block so long blocks launch first, reducing wave-tail imbalance.
    const int q_block = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int q_tile_start = q_block * L::kBr;
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / group_size;

    const int q_tile_rows = ((q_len - q_tile_start) < L::kBr) ? (q_len - q_tile_start) : L::kBr;
    const int q_min = q_offset + q_tile_start;
    const int q_max = q_min + q_tile_rows - 1;

    int k_start = 0;
    int k_end = 0;
    SwaHybridSpanMask::compute_kv_tile_bounds(q_min, q_max, kv_len, window_size, d_bidir_spans,
                                              num_bidir_spans, k_start, k_end);

    extern __shared__ __align__(16) uint8_t smem_raw[];
    const size_t row_stride = static_cast<size_t>(n_head) * static_cast<size_t>(256);
    const PagedKvLoader<256> kv_loader{.kv = kv, .seq_id = seq_id, .kv_head = kv_head};
    const PlainStoreEpilogue<256> epilogue{.out = out, .out_row_stride = row_stride};
    const SwaHybridSpanMask mask{.spans = d_bidir_spans, .num_spans = num_bidir_spans};

    fa2_prefill_execute_tile<256, 1, SwaHybridSpanMask>(
        smem_raw, q, row_stride, q_tile_start, q_len, q_min, q_min, q_max, q_head, window_size,
        attn_scale, k_start, k_end, 0, 0, kv_loader, epilogue, mask);

    warp::kernels::pdl_launch_dependents();
}

template <int kHeadDim>
[[nodiscard]] warp_status_t prepare_fa2_prefill_hd(bool sliding_window) noexcept {
    constexpr size_t kSmem = Fa2PrefillLayout<kHeadDim>::kTotalBytes;
    if (sliding_window) {
        if (const warp_status_t st = warp::kernels::prepare_dynamic_smem(
                fa2_prefill_kernel<kHeadDim, SlidingWindowMask>, kSmem);
            st != WARP_OK) {
            return st;
        }
        if constexpr (kHeadDim == 256) {
            return warp::kernels::prepare_dynamic_smem(fa2_prefill_swa_hybrid_span_hd256_kernel,
                                                       kSmem);
        }
        return WARP_OK;
    }
    return warp::kernels::prepare_dynamic_smem(fa2_prefill_kernel<kHeadDim, CausalMask>, kSmem);
}

template <int kHeadDim>
[[nodiscard]] warp_status_t dispatch_fa2_prefill_hd(const AttnPrefillParams& params,
                                                    const KvDeviceView& kv,
                                                    cudaStream_t stream) noexcept {
    using L = Fa2PrefillLayout<kHeadDim>;
    const int q_tiles = (params.q_len + L::kBr - 1) / L::kBr;
    const dim3 grid(static_cast<uint32_t>(q_tiles), static_cast<uint32_t>(params.cfg.n_head));
    const dim3 block(static_cast<uint32_t>(L::kThreads));
    const int group_size = params.cfg.n_head / params.cfg.n_kv;

    if (params.cfg.window_size > 0) {
        if constexpr (kHeadDim == 256) {
            if (params.num_bidir_spans > 0) {
                return warp::kernels::launch_pdl(
                    fa2_prefill_swa_hybrid_span_hd256_kernel, grid, block, L::kTotalBytes, stream,
                    params.q, params.out, params.q_len, params.q_offset, params.kv_len,
                    params.seq_id, params.cfg.n_head, group_size, params.cfg.window_size,
                    params.cfg.attn_scale, kv, params.d_bidir_spans, params.num_bidir_spans);
            }
        }
        return warp::kernels::launch_pdl(
            fa2_prefill_kernel<kHeadDim, SlidingWindowMask>, grid, block, L::kTotalBytes, stream,
            params.q, params.out, params.q_len, params.q_offset, params.kv_len, params.seq_id,
            params.cfg.n_head, group_size, params.cfg.window_size, params.cfg.attn_scale, kv);
    }
    return warp::kernels::launch_pdl(
        fa2_prefill_kernel<kHeadDim, CausalMask>, grid, block, L::kTotalBytes, stream, params.q,
        params.out, params.q_len, params.q_offset, params.kv_len, params.seq_id, params.cfg.n_head,
        group_size, params.cfg.window_size, params.cfg.attn_scale, kv);
}

} // namespace

warp_status_t prepare_fa2_kernels(const AttnLayerConfig& cfg) noexcept {
    if (cfg.k_eq_v || cfg.kv_layout == KvStorageLayout::VOnly) {
        return WARP_ERR_INVALID_ARG;
    }

    const bool swa = cfg.window_size > 0;
    warp_status_t st = WARP_ERR_INVALID_ARG;
    switch (cfg.head_dim) {
    case 64:
        st = prepare_fa2_prefill_hd<64>(swa);
        break;
    case 128:
        st = prepare_fa2_prefill_hd<128>(swa);
        break;
    case 256:
        st = prepare_fa2_prefill_hd<256>(swa);
        break;
    default:
        return WARP_ERR_INVALID_ARG;
    }
    if (st != WARP_OK) {
        return st;
    }
    return prepare_fa2_decode_kernels(cfg);
}

warp_status_t launch_fa2_prefill(const AttnPrefillParams& params, const KvBlockGeometry& geom,
                                 cudaStream_t stream) noexcept {
    if (params.cfg.k_eq_v || params.cfg.kv_layout == KvStorageLayout::VOnly ||
        params.cfg.n_head > kMaxGridY) {
        return WARP_ERR_INVALID_ARG;
    }

    const KvDeviceView kv = make_kv_device_view(params.kv_table, params.cfg, geom);
    switch (params.cfg.head_dim) {
    case 64:
        return dispatch_fa2_prefill_hd<64>(params, kv, stream);
    case 128:
        return dispatch_fa2_prefill_hd<128>(params, kv, stream);
    case 256:
        return dispatch_fa2_prefill_hd<256>(params, kv, stream);
    default:
        return WARP_ERR_INVALID_ARG;
    }
}

} // namespace warp::attn
