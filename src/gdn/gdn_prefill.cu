#include "gdn_internal.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace warp::gdn {
namespace {

inline constexpr int kPrepThreads = 256;
inline constexpr int kChunkConsumerWarps = kGdnDv / 8;               // 4 consumer warps
inline constexpr int kChunkThreads = (kChunkConsumerWarps + 1) * 32; // 160 threads
inline constexpr int kNormWarps = 16;
inline constexpr int kNormThreads = kNormWarps * 32;
inline constexpr int kPrepGroupBatch = 2;

struct PrepareDblShared {
    QkChunkDbl qk;
    ControlExact control[kPrepGroupBatch];
    float gram[2][kGdnChunkSize * kGdnChunkSize];
    float prefix[kPrepGroupBatch][kGdnChunkSize];
    float beta[kPrepGroupBatch][kGdnChunkSize];
    float lower[kPrepGroupBatch][kGdnChunkSize * kGdnChunkSize];
    float inv[kPrepGroupBatch][kGdnChunkSize * kGdnChunkSize];
    float sumsq[8][kGdnChunkSize];
};
static_assert(sizeof(PrepareDblShared) <= 32768U);

struct alignas(256) ChunkStageDbl {
    QkChunkDbl qk;
    ControlExactTile control;
    __nv_bfloat16 value[kGdnChunkSize * kGdnDv];
};

struct ChunkDbl32Shared {
    ChunkStageDbl stage[kGdnChunkStages];
    uint64_t full[kGdnChunkStages];
    uint64_t empty[kGdnChunkStages];
};
static_assert(sizeof(ChunkDbl32Shared) <= warp::kernels::kMaxDynamicSmemBytes);

// Single-CTA metadata builder (zero host D2H sync, CUDA Graph-safe, handles arbitrary num_seqs).
__global__ void __launch_bounds__(256)
    gdn_build_chunk_meta_kernel(const int32_t* d_cu_seqlens, ChunkMeta* chunk_meta,
                                SeqMeta* seq_meta, int total_tokens, int num_seqs, int max_chunks) {
    warp::kernels::pdl_wait();

    __shared__ int32_t s_total_chunks;
    const int tid = static_cast<int>(threadIdx.x);

    if (tid == 0) {
        int32_t cursor = 0;
        for (int s = 0; s < num_seqs; ++s) {
            const int32_t beg = (d_cu_seqlens != nullptr) ? d_cu_seqlens[s] : 0;
            const int32_t end = (d_cu_seqlens != nullptr) ? d_cu_seqlens[s + 1] : total_tokens;
            const int32_t len = (end > beg) ? (end - beg) : 0;
            const int32_t n_chunks = (len + kGdnChunkSize - 1) / kGdnChunkSize;
            seq_meta[s] = SeqMeta{
                .tok_start = beg,
                .tok_end = end,
                .chunk_start = cursor,
                .chunk_count = n_chunks,
            };
            cursor += n_chunks;
        }
        s_total_chunks = cursor;
    }
    __syncthreads();

    for (int s = 0; s < num_seqs; ++s) {
        const SeqMeta sm = seq_meta[s];
        for (int lc = tid; lc < sm.chunk_count; lc += 256) {
            const int32_t t0 = sm.tok_start + (lc * kGdnChunkSize);
            const int32_t tlen = min(kGdnChunkSize, sm.tok_end - t0);
            chunk_meta[sm.chunk_start + lc] = ChunkMeta{
                .seq_id = s,
                .tok_start = t0,
                .tok_len = tlen,
                .seq_tok_start = sm.tok_start,
            };
        }
    }
    const int32_t used = s_total_chunks;
    for (int c = used + tid; c < max_chunks; c += 256) {
        chunk_meta[c] = ChunkMeta{.seq_id = -1, .tok_start = 0, .tok_len = 0, .seq_tok_start = 0};
    }

    warp::kernels::pdl_launch_dependents();
}

template <bool kFuseConv>
__global__ void __launch_bounds__(kPrepThreads, 2)
    gdn_prepare_dbl_kernel(const __nv_bfloat16* qkv, const __nv_bfloat16* conv_w,
                           const float* initial_conv_state, const int32_t* d_prev_idx,
                           const __nv_bfloat16* a_in, const __nv_bfloat16* b_in, const float* a_log,
                           const float* dt_bias, const ChunkMeta* chunk_meta, QkChunkDbl* qk_out,
                           ControlExact* ctl_out, int total_tokens, int chunk_base,
                           int chunks_in_macro, int n_k_heads, int n_v_heads, int key_dim,
                           int conv_dim, float eps) {
    warp::kernels::pdl_wait();

    __shared__ PrepareDblShared sm;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kh = static_cast<int>(blockIdx.x) % n_k_heads;
    const int local_chunk = static_cast<int>(blockIdx.x) / n_k_heads;
    const int global_chunk = chunk_base + local_chunk;
    const ChunkMeta cm = chunk_meta[global_chunk];

    if (cm.tok_len <= 0) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    const int start = cm.tok_start;
    const int length = cm.tok_len;
    const int col = tid & (kGdnHeadDim - 1);
    const int ch = ((tid < kGdnHeadDim) ? 0 : key_dim) + (kh * kGdnHeadDim) + col;

    float v[kGdnChunkSize];
    if constexpr (kFuseConv) {
        const auto w01 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(conv_w + (static_cast<size_t>(ch) * 4U)));
        const auto w23 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(conv_w + (static_cast<size_t>(ch) * 4U) + 2U));
        if (d_prev_idx != nullptr) {
            const auto tok_stride = static_cast<size_t>(total_tokens);
#pragma unroll
            for (int r = 0; r < kGdnChunkSize; ++r) {
                if (r < length) {
                    const int t = start + r;
                    const int32_t p1 = d_prev_idx[static_cast<size_t>(t)];
                    const int32_t p2 = d_prev_idx[tok_stride + static_cast<size_t>(t)];
                    const int32_t p3 = d_prev_idx[(2U * tok_stride) + static_cast<size_t>(t)];
                    const float x0 =
                        (p3 >= 0) ? __bfloat162float(qkv[(static_cast<size_t>(p3) * conv_dim) + ch])
                                  : 0.0F;
                    const float x1 =
                        (p2 >= 0) ? __bfloat162float(qkv[(static_cast<size_t>(p2) * conv_dim) + ch])
                                  : 0.0F;
                    const float x2 =
                        (p1 >= 0) ? __bfloat162float(qkv[(static_cast<size_t>(p1) * conv_dim) + ch])
                                  : 0.0F;
                    const float x3 =
                        __bfloat162float(qkv[(static_cast<size_t>(t) * conv_dim) + ch]);
                    v[r] = conv4_silu_f32(x0, x1, x2, x3, w01.x, w01.y, w23.x, w23.y);
                } else {
                    v[r] = 0.0F;
                }
            }
        } else {
            const int local_start = start - cm.seq_tok_start;
            auto load_hist = [&](int shift) -> float {
                const int src = local_start - shift;
                if (src >= 0) {
                    return __bfloat162float(
                        qkv[(static_cast<size_t>(cm.seq_tok_start + src) * conv_dim) + ch]);
                }
                if (initial_conv_state != nullptr) {
                    const size_t base =
                        ((static_cast<size_t>(cm.seq_id) * static_cast<size_t>(conv_dim)) + ch) *
                        3U;
                    return initial_conv_state[base + static_cast<size_t>(src + 3)];
                }
                return 0.0F;
            };
            float x0 = load_hist(3);
            float x1 = load_hist(2);
            float x2 = load_hist(1);
#pragma unroll
            for (int r = 0; r < kGdnChunkSize; ++r) {
                const float x3 =
                    (r < length)
                        ? __bfloat162float(qkv[(static_cast<size_t>(start + r) * conv_dim) + ch])
                        : 0.0F;
                v[r] = (r < length) ? conv4_silu_f32(x0, x1, x2, x3, w01.x, w01.y, w23.x, w23.y)
                                    : 0.0F;
                x0 = x1;
                x1 = x2;
                x2 = x3;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < kGdnChunkSize; ++r) {
            v[r] = (r < length)
                       ? __bfloat162float(qkv[(static_cast<size_t>(start + r) * conv_dim) + ch])
                       : 0.0F;
        }
    }

#pragma unroll
    for (int r = 0; r < kGdnChunkSize; ++r) {
        const float sq = warp_sum_32(v[r] * v[r]);
        if (lane == 0) {
            sm.sumsq[warp][r] = sq;
        }
    }
    __syncthreads();

    {
        const int w0 = (tid < kGdnHeadDim) ? 0 : 4;
        __nv_bfloat16* const dst_hi = (tid < kGdnHeadDim) ? sm.qk.q_hi : sm.qk.k_hi;
        __nv_bfloat16* const dst_lo = (tid < kGdnHeadDim) ? sm.qk.q_lo : sm.qk.k_lo;
#pragma unroll
        for (int r = 0; r < kGdnChunkSize; ++r) {
            const float inv = rsqrtf(sm.sumsq[w0][r] + sm.sumsq[w0 + 1][r] + sm.sumsq[w0 + 2][r] +
                                     sm.sumsq[w0 + 3][r] + eps);
            const float val = v[r] * inv;
            const __nv_bfloat16 hi = __float2bfloat16_rn(val);
            const int idx = vec_idx_bf16(r, col);
            dst_hi[idx] = hi;
            dst_lo[idx] = __float2bfloat16_rn(val - __bfloat162float(hi));
        }
    }
    __syncthreads();

    // 3-MMA double-BF16 Gram products K K^T (warp 0) and Q K^T (warp 1) once per key head.
    if (tid < 64) {
        const __nv_bfloat16* const a_hi = (tid < 32) ? sm.qk.k_hi : sm.qk.q_hi;
        const __nv_bfloat16* const a_lo = (tid < 32) ? sm.qk.k_lo : sm.qk.q_lo;
        float acc[2][4] = {};
#pragma unroll
        for (int off = 0; off < kGdnHeadDim; off += 16) {
            uint32_t ah[4];
            uint32_t al[4];
            load_bf16_a(a_hi, off, lane, ah);
            load_bf16_a(a_lo, off, lane, al);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                uint32_t bh[2];
                uint32_t bl[2];
                const int b_idx = vec_idx_bf16((n * 8) + (lane & 7), off + (((lane >> 3) & 1) * 8));
                ldsm_x2(bh[0], bh[1], smem_u32_addr(sm.qk.k_hi + b_idx));
                ldsm_x2(bl[0], bl[1], smem_u32_addr(sm.qk.k_lo + b_idx));
                mma_bf16(acc[n], al[0], al[1], al[2], al[3], bh[0], bh[1]);
                mma_bf16(acc[n], ah[0], ah[1], ah[2], ah[3], bl[0], bl[1]);
                mma_bf16(acc[n], ah[0], ah[1], ah[2], ah[3], bh[0], bh[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = (lane / 4) + ((i / 2) * 8);
                const int c = (n * 8) + ((lane & 3) * 2) + (i & 1);
                sm.gram[warp][(r * kGdnChunkSize) + c] = acc[n][i];
            }
        }
    }
    __syncthreads();

    // Write QkChunkDbl packet once per key head.
    auto* const qd = reinterpret_cast<uint4*>(
        qk_out + (static_cast<size_t>(kh) * static_cast<size_t>(chunks_in_macro)) + local_chunk);
    const auto* const qs4 = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
    for (int i = tid; i < static_cast<int>(sizeof(QkChunkDbl) / 16U); i += kPrepThreads) {
        qd[i] = qs4[i];
    }

    // Build ControlExact packets for every value head belonging to key head kh (canonical HF:
    // vh = kh * group_size + j), batched 2 value heads at a time for arbitrary group_size.
    const int group_size = n_v_heads / n_k_heads;
    constexpr int kCW = static_cast<int>(sizeof(ControlExact) / 16U);
    for (int j0 = 0; j0 < group_size; j0 += kPrepGroupBatch) {
        const int batch_g = min(kPrepGroupBatch, group_size - j0);
        if (tid < 32) {
            for (int b = 0; b < batch_g; ++b) {
                sm.control[b].pad[tid] = 0U;
            }
        }
        if (tid < kGdnChunkSize * batch_g) {
            const int b = tid / kGdnChunkSize;
            const int i = tid % kGdnChunkSize;
            const int vh = (kh * group_size) + j0 + b;
            const size_t off = (static_cast<size_t>(start + i) * n_v_heads) + vh;
            float g = 0.0F;
            float bv = 0.0F;
            if (i < length) {
                g = compute_g_f32(__bfloat162float(a_in[off]), a_log[vh], dt_bias[vh]);
                bv = sigmoid_f32(__bfloat162float(b_in[off]));
            }
            sm.beta[b][i] = bv;
            const unsigned mask = (batch_g == 2) ? 0xFFFFFFFFU : 0x0000FFFFU;
#pragma unroll
            for (int o = 1; o < kGdnChunkSize; o <<= 1) {
                const float prev = __shfl_up_sync(mask, g, o, kGdnChunkSize);
                if (i >= o) {
                    g += prev;
                }
            }
            sm.prefix[b][i] = g;
            sm.control[b].prefix[i] = expf(g);
            const float last = __shfl_sync(mask, g, kGdnChunkSize - 1, kGdnChunkSize);
            sm.control[b].suffix[i] = expf(last - g);
        }
        __syncthreads();

        for (int e = tid; e < batch_g * kGdnChunkSize * kGdnChunkSize; e += kPrepThreads) {
            const int b = e / (kGdnChunkSize * kGdnChunkSize);
            const int rem = e % (kGdnChunkSize * kGdnChunkSize);
            const int r = rem / kGdnChunkSize;
            const int c = rem % kGdnChunkSize;
            // NaN-safe causal mask strictly BEFORE expf (never evaluate expf on positive diff).
            const float decay = (r >= c) ? expf(sm.prefix[b][r] - sm.prefix[b][c]) : 0.0F;
            sm.lower[b][rem] = (r > c) ? (sm.beta[b][r] * sm.gram[0][rem] * decay) : 0.0F;
            sm.control[b].mqk[rem] = (r >= c) ? (sm.gram[1][rem] * decay) : 0.0F;
        }
        __syncthreads();

        if (warp < batch_g) {
            const int c = lane & 15;
            const float* const lower = sm.lower[warp];
            float* const inv_m = sm.inv[warp];
#pragma unroll
            for (int r = 0; r < kGdnChunkSize; ++r) {
                float val = (r == c) ? 1.0F : 0.0F;
#pragma unroll
                for (int j = 0; j < r; ++j) {
                    val = fmaf(-lower[(r * kGdnChunkSize) + j], inv_m[sq_idx(j, c)], val);
                }
                if (lane < kGdnChunkSize) {
                    inv_m[sq_idx(r, c)] = val;
                }
                __syncwarp();
            }
        }
        __syncthreads();

        for (int e = tid; e < batch_g * kGdnChunkSize * kGdnChunkSize; e += kPrepThreads) {
            const int b = e / (kGdnChunkSize * kGdnChunkSize);
            const int rem = e % (kGdnChunkSize * kGdnChunkSize);
            const int r = rem / kGdnChunkSize;
            const int c = rem % kGdnChunkSize;
            sm.control[b].solve[rem] = sm.inv[b][sq_idx(r, c)] * sm.beta[b][c];
        }
        __syncthreads();

        for (int e = tid; e < batch_g * kCW; e += kPrepThreads) {
            const int b = e / kCW;
            const int vh = (kh * group_size) + j0 + b;
            reinterpret_cast<uint4*>(
                ctl_out + (static_cast<size_t>(vh) * static_cast<size_t>(chunks_in_macro)) +
                local_chunk)[e % kCW] = reinterpret_cast<const uint4*>(&sm.control[b])[e % kCW];
        }
        if (j0 + kPrepGroupBatch < group_size) {
            __syncthreads();
        }
    }

    warp::kernels::pdl_launch_dependents();
}

template <bool kFuseConv>
__global__ void __launch_bounds__(kChunkThreads, 2)
    gdn_chunk_dbl_kernel(const float* initial_state, float* final_state, const float* carry_in,
                         float* carry_out, const int32_t* d_initial_state_idx,
                         const __nv_bfloat16* qkv, const __nv_bfloat16* conv_w,
                         const float* initial_conv_state, const int32_t* d_prev_idx,
                         const QkChunkDbl* qk, const ControlExact* ctl, const ChunkMeta* chunk_meta,
                         const SeqMeta* seq_meta, float* y_pre_f32, int total_tokens,
                         int chunk_base, int chunks_in_macro, int n_k_heads, int n_v_heads,
                         int key_dim, int value_dim, int conv_dim, bool write_final_state) {
    warp::kernels::pdl_wait();

    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm = *reinterpret_cast<ChunkDbl32Shared*>(backing);

    const int seq_id = static_cast<int>(blockIdx.y);
    const SeqMeta seq = seq_meta[seq_id];
    const int seq_c_beg = seq.chunk_start;
    const int seq_c_end = seq.chunk_start + seq.chunk_count;
    const int lo = max(seq_c_beg, chunk_base);
    const int hi = min(seq_c_end, chunk_base + chunks_in_macro);

    const int vh = static_cast<int>(blockIdx.x) / (kGdnHeadDim / kGdnDv);
    const int vstart = (static_cast<int>(blockIdx.x) % (kGdnHeadDim / kGdnDv)) * kGdnDv;
    const int group_size = n_v_heads / n_k_heads;
    const int kh = vh / group_size;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const size_t state_elems_per_layer = static_cast<size_t>(n_v_heads) * kGdnHeadDim * kGdnHeadDim;

    // Handle empty sequences once in the first macro-chunk (copy initial_state or zeros to final).
    if (seq.chunk_count == 0) {
        if (chunk_base == 0 && write_final_state && final_state != nullptr &&
            warp < kChunkConsumerWarps) {
            const int g = lane >> 2;
            const int t_lane = lane & 3;
            const int col = (warp * 8) + (t_lane * 2);
            int init_idx = seq_id;
            if (d_initial_state_idx != nullptr) {
                init_idx = d_initial_state_idx[seq_id];
            }
            const float* const src_base =
                (initial_state != nullptr && init_idx >= 0)
                    ? (initial_state + (static_cast<size_t>(init_idx) * state_elems_per_layer) +
                       (static_cast<size_t>(vh) * kGdnHeadDim * kGdnHeadDim))
                    : nullptr;
            float* const dst_base = final_state +
                                    (static_cast<size_t>(seq_id) * state_elems_per_layer) +
                                    (static_cast<size_t>(vh) * kGdnHeadDim * kGdnHeadDim);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int key = (m * 16) + g;
                const int vcol = vstart + col;
                dst_base[(static_cast<size_t>(vcol) * kGdnHeadDim) + key] =
                    (src_base != nullptr)
                        ? src_base[(static_cast<size_t>(vcol) * kGdnHeadDim) + key]
                        : 0.0F;
                dst_base[(static_cast<size_t>(vcol + 1) * kGdnHeadDim) + key] =
                    (src_base != nullptr)
                        ? src_base[(static_cast<size_t>(vcol + 1) * kGdnHeadDim) + key]
                        : 0.0F;
                dst_base[(static_cast<size_t>(vcol) * kGdnHeadDim) + key + 8] =
                    (src_base != nullptr)
                        ? src_base[(static_cast<size_t>(vcol) * kGdnHeadDim) + key + 8]
                        : 0.0F;
                dst_base[(static_cast<size_t>(vcol + 1) * kGdnHeadDim) + key + 8] =
                    (src_base != nullptr)
                        ? src_base[(static_cast<size_t>(vcol + 1) * kGdnHeadDim) + key + 8]
                        : 0.0F;
            }
        }
        warp::kernels::pdl_launch_dependents();
        return;
    }

    if (lo >= hi) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    if (threadIdx.x == 0U) {
#pragma unroll
        for (int i = 0; i < kGdnChunkStages; ++i) {
            mbar_init(&sm.full[i], 32U);
            mbar_init(&sm.empty[i], static_cast<uint32_t>(kChunkConsumerWarps * 32));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const int n_iter = hi - lo;

    if (warp == kChunkConsumerWarps) {
        const QkChunkDbl* const qsrc =
            qk + (static_cast<size_t>(kh) * static_cast<size_t>(chunks_in_macro));
        const ControlExact* const csrc =
            ctl + (static_cast<size_t>(vh) * static_cast<size_t>(chunks_in_macro));
        const __nv_bfloat16* const vsrc = qkv + (2 * key_dim) + (vh * kGdnHeadDim) + vstart;
        for (int iter = 0; iter < n_iter; ++iter) {
            const int global_c = lo + iter;
            const int local_c = global_c - chunk_base;
            const int slot = iter & (kGdnChunkStages - 1);
            if (iter >= kGdnChunkStages) {
                mbar_wait(&sm.empty[slot], static_cast<uint32_t>(((iter >> 1) - 1) & 1));
            }
            const ChunkMeta cm = chunk_meta[global_c];
            auto& st = sm.stage[slot];
            const auto* const qs = reinterpret_cast<const uint4*>(qsrc + local_c);
            auto* const qd = reinterpret_cast<uint4*>(&st.qk);
#pragma unroll
            for (int i = lane; i < static_cast<int>(sizeof(QkChunkDbl) / 16U); i += 32) {
                cp_async_cg_16(qd + i, qs + i, 16);
            }
            const auto* const cs = reinterpret_cast<const uint4*>(csrc + local_c);
            auto* const cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
            for (int i = lane; i < static_cast<int>(sizeof(ControlExactTile) / 16U); i += 32) {
                cp_async_cg_16(cd + i, cs + i, 16);
            }
#pragma unroll
            for (int i = lane; i < kGdnChunkSize * 4; i += 32) {
                const int row = i >> 2;
                const int col = (i & 3) * 8;
                const bool live = row < cm.tok_len;
                const int tok = live ? (cm.tok_start + row) : 0;
                cp_async_cg_16(st.value + val_idx_dv32(row, col),
                               vsrc + (static_cast<size_t>(tok) * conv_dim) + col, live ? 16 : 0);
            }
            cp_async_commit_wait_all();
            mbar_arrive(&sm.full[slot]);
        }
        warp::kernels::pdl_launch_dependents();
        return;
    }

    constexpr int kMT = kGdnHeadDim / 16;
    const int g = lane >> 2;
    const int t_lane = lane & 3;
    const int col = (warp * 8) + (t_lane * 2);
    const float scale = rsqrtf(static_cast<float>(kGdnHeadDim));

    // Load starting FP32 state [HV, V, K] from initial_state (first macro) or carry_in.
    const float* st_src_base = nullptr;
    if (lo > seq_c_beg) {
        st_src_base = carry_in + (static_cast<size_t>(vh) * kGdnHeadDim * kGdnHeadDim);
    } else if (initial_state != nullptr) {
        int init_idx = seq_id;
        if (d_initial_state_idx != nullptr) {
            init_idx = d_initial_state_idx[seq_id];
        }
        if (init_idx >= 0) {
            st_src_base = initial_state + (static_cast<size_t>(init_idx) * state_elems_per_layer) +
                          (static_cast<size_t>(vh) * kGdnHeadDim * kGdnHeadDim);
        }
    }

    float st[kMT][4];
    if (st_src_base != nullptr) {
#pragma unroll
        for (int m = 0; m < kMT; ++m) {
            const int key = (m * 16) + g;
            const int vcol = vstart + col;
            st[m][0] = st_src_base[(static_cast<size_t>(vcol) * kGdnHeadDim) + key];
            st[m][1] = st_src_base[(static_cast<size_t>(vcol + 1) * kGdnHeadDim) + key];
            st[m][2] = st_src_base[(static_cast<size_t>(vcol) * kGdnHeadDim) + key + 8];
            st[m][3] = st_src_base[(static_cast<size_t>(vcol + 1) * kGdnHeadDim) + key + 8];
        }
    } else {
#pragma unroll
        for (int m = 0; m < kMT; ++m) {
            st[m][0] = 0.0F;
            st[m][1] = 0.0F;
            st[m][2] = 0.0F;
            st[m][3] = 0.0F;
        }
    }

    float w0[4];
    float w1[4];
    float2 last = make_float2(0.0F, 0.0F);
    const int ch_v = (2 * key_dim) + (vh * kGdnHeadDim) + vstart + col;
    if constexpr (kFuseConv) {
        const auto a01 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(conv_w + (static_cast<size_t>(ch_v) * 4U)));
        const auto a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
            conv_w + (static_cast<size_t>(ch_v) * 4U) + 2U));
        const auto b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
            conv_w + (static_cast<size_t>(ch_v + 1) * 4U)));
        const auto b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
            conv_w + (static_cast<size_t>(ch_v + 1) * 4U) + 2U));
        w0[0] = a01.x;
        w0[1] = a01.y;
        w0[2] = a23.x;
        w0[3] = a23.y;
        w1[0] = b01.x;
        w1[1] = b01.y;
        w1[2] = b23.x;
        w1[3] = b23.y;

        if (d_prev_idx == nullptr && g >= 5) {
            if (lo > seq_c_beg) {
                const int pt = chunk_meta[lo].tok_start - (8 - g);
                last = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                    qkv + (static_cast<size_t>(pt) * conv_dim) + ch_v));
            } else if (initial_conv_state != nullptr) {
                const size_t base0 =
                    ((static_cast<size_t>(seq_id) * static_cast<size_t>(conv_dim)) + ch_v) * 3U;
                const size_t base1 = base0 + 3U;
                last = make_float2(initial_conv_state[base0 + static_cast<size_t>(g - 5)],
                                   initial_conv_state[base1 + static_cast<size_t>(g - 5)]);
            }
        }
    }

    for (int iter = 0; iter < n_iter; ++iter) {
        const int global_c = lo + iter;
        const int local_c = global_c - chunk_base;
        const int slot = iter & (kGdnChunkStages - 1);
        const ChunkMeta cm = chunk_meta[global_c];

        float2 prev[3];
        if constexpr (kFuseConv) {
            if (d_prev_idx == nullptr) {
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    prev[i] = make_float2(__shfl_sync(0xFFFFFFFFU, last.x, ((5 + i) * 4) + t_lane),
                                          __shfl_sync(0xFFFFFFFFU, last.y, ((5 + i) * 4) + t_lane));
                }
            }
        }

        mbar_wait(&sm.full[slot], static_cast<uint32_t>((iter >> 1) & 1));
        const auto& sg = sm.stage[slot];
        const auto& p = sg.control;
        float hist_acc[4] = {};
        float pred[4] = {};

#pragma unroll
        for (int m = 0; m < kMT; ++m) {
            uint32_t kah[4];
            uint32_t kal[4];
            uint32_t qah[4];
            uint32_t qal[4];
            load_bf16_a(sg.qk.k_hi, m * 16, lane, kah);
            load_bf16_a(sg.qk.k_lo, m * 16, lane, kal);
            load_bf16_a(sg.qk.q_hi, m * 16, lane, qah);
            load_bf16_a(sg.qk.q_lo, m * 16, lane, qal);
            uint32_t ph0 = 0U;
            uint32_t pl0 = 0U;
            uint32_t ph1 = 0U;
            uint32_t pl1 = 0U;
            split_bf16x2(st[m][0], st[m][1], ph0, pl0);
            split_bf16x2(st[m][2], st[m][3], ph1, pl1);
            const uint32_t bh0 = movmatrix_t(ph0);
            const uint32_t bh1 = movmatrix_t(ph1);
            const uint32_t bl0 = movmatrix_t(pl0);
            const uint32_t bl1 = movmatrix_t(pl1);
            mma_bf16(pred, kal[0], kal[1], kal[2], kal[3], bh0, bh1);
            mma_bf16(pred, kah[0], kah[1], kah[2], kah[3], bl0, bl1);
            mma_bf16(pred, kah[0], kah[1], kah[2], kah[3], bh0, bh1);
            mma_bf16(hist_acc, qal[0], qal[1], qal[2], qal[3], bh0, bh1);
            mma_bf16(hist_acc, qah[0], qah[1], qah[2], qah[3], bl0, bl1);
            mma_bf16(hist_acc, qah[0], qah[1], qah[2], qah[3], bh0, bh1);
        }

        const bool live0 = g < cm.tok_len;
        const bool live1 = (g + 8) < cm.tok_len;
        float v00 = 0.0F;
        float v01 = 0.0F;
        float v10 = 0.0F;
        float v11 = 0.0F;

        if constexpr (kFuseConv) {
            if (d_prev_idx != nullptr) {
                const auto tok_stride = static_cast<size_t>(total_tokens);
                auto load_pair = [&](int32_t idx) -> float2 {
                    if (idx < 0) {
                        return make_float2(0.0F, 0.0F);
                    }
                    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                        qkv + (static_cast<size_t>(idx) * conv_dim) + ch_v));
                };
                if (live0) {
                    const int t0 = cm.tok_start + g;
                    const float2 p3 = load_pair(d_prev_idx[(2U * tok_stride) + t0]);
                    const float2 p2 = load_pair(d_prev_idx[tok_stride + t0]);
                    const float2 p1 = load_pair(d_prev_idx[t0]);
                    const float2 cur = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(sg.value + val_idx_dv32(g, col)));
                    v00 = conv4_silu_f32(p3.x, p2.x, p1.x, cur.x, w0[0], w0[1], w0[2], w0[3]);
                    v01 = conv4_silu_f32(p3.y, p2.y, p1.y, cur.y, w1[0], w1[1], w1[2], w1[3]);
                }
                if (live1) {
                    const int t1 = cm.tok_start + g + 8;
                    const float2 p3 = load_pair(d_prev_idx[(2U * tok_stride) + t1]);
                    const float2 p2 = load_pair(d_prev_idx[tok_stride + t1]);
                    const float2 p1 = load_pair(d_prev_idx[t1]);
                    const float2 cur = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                        sg.value + val_idx_dv32(g + 8, col)));
                    v10 = conv4_silu_f32(p3.x, p2.x, p1.x, cur.x, w0[0], w0[1], w0[2], w0[3]);
                    v11 = conv4_silu_f32(p3.y, p2.y, p1.y, cur.y, w1[0], w1[1], w1[2], w1[3]);
                }
            } else {
                float2 x[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = g - 3 + i;
                    if (row >= 0) {
                        x[i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                            sg.value + val_idx_dv32(row, col)));
                    } else if (row == -3) {
                        x[i] = prev[0];
                    } else if (row == -2) {
                        x[i] = prev[1];
                    } else {
                        x[i] = prev[2];
                    }
                    x[4 + i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                        sg.value + val_idx_dv32(g + 5 + i, col)));
                }
                last = x[7];
                if (live0) {
                    v00 =
                        conv4_silu_f32(x[0].x, x[1].x, x[2].x, x[3].x, w0[0], w0[1], w0[2], w0[3]);
                    v01 =
                        conv4_silu_f32(x[0].y, x[1].y, x[2].y, x[3].y, w1[0], w1[1], w1[2], w1[3]);
                }
                if (live1) {
                    v10 =
                        conv4_silu_f32(x[4].x, x[5].x, x[6].x, x[7].x, w0[0], w0[1], w0[2], w0[3]);
                    v11 =
                        conv4_silu_f32(x[4].y, x[5].y, x[6].y, x[7].y, w1[0], w1[1], w1[2], w1[3]);
                }
            }
        } else {
            const float2 va = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(sg.value + val_idx_dv32(g, col)));
            const float2 vb = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(sg.value + val_idx_dv32(g + 8, col)));
            if (live0) {
                v00 = va.x;
                v01 = va.y;
            }
            if (live1) {
                v10 = vb.x;
                v11 = vb.y;
            }
        }

        const float r[4] = {
            v00 - (p.prefix[g] * pred[0]),
            v01 - (p.prefix[g] * pred[1]),
            v10 - (p.prefix[g + 8] * pred[2]),
            v11 - (p.prefix[g + 8] * pred[3]),
        };
        float d[4] = {};
        matrix_x_f32_exact(d, p.solve, r, lane);
        hist_acc[0] *= p.prefix[g];
        hist_acc[1] *= p.prefix[g];
        hist_acc[2] *= p.prefix[g + 8];
        hist_acc[3] *= p.prefix[g + 8];
        matrix_x_f32_exact(hist_acc, p.mqk, d, lane);

        const int local_row0 = (local_c * kGdnChunkSize) + g;
        float* const o = y_pre_f32 +
                         ((static_cast<size_t>(local_row0) * n_v_heads) + vh) * kGdnHeadDim +
                         vstart + col;
        if (live0) {
            *reinterpret_cast<float2*>(o) = make_float2(hist_acc[0] * scale, hist_acc[1] * scale);
        }
        if (live1) {
            *reinterpret_cast<float2*>(o + (static_cast<size_t>(8) * value_dim)) =
                make_float2(hist_acc[2] * scale, hist_acc[3] * scale);
        }

        uint32_t dph0 = 0U;
        uint32_t dpl0 = 0U;
        uint32_t dph1 = 0U;
        uint32_t dpl1 = 0U;
        split_bf16x2(d[0] * p.suffix[g], d[1] * p.suffix[g], dph0, dpl0);
        split_bf16x2(d[2] * p.suffix[g + 8], d[3] * p.suffix[g + 8], dph1, dpl1);
        const uint32_t dbh0 = movmatrix_t(dph0);
        const uint32_t dbh1 = movmatrix_t(dph1);
        const uint32_t dbl0 = movmatrix_t(dpl0);
        const uint32_t dbl1 = movmatrix_t(dpl1);
        const float decay = p.prefix[kGdnChunkSize - 1];
#pragma unroll
        for (int m = 0; m < kMT; ++m) {
            st[m][0] *= decay;
            st[m][1] *= decay;
            st[m][2] *= decay;
            st[m][3] *= decay;
            uint32_t afh[4];
            uint32_t afl[4];
            load_bf16_at(sg.qk.k_hi, m * 16, lane, afh);
            load_bf16_at(sg.qk.k_lo, m * 16, lane, afl);
            mma_bf16(st[m], afl[0], afl[1], afl[2], afl[3], dbh0, dbh1);
            mma_bf16(st[m], afh[0], afh[1], afh[2], afh[3], dbl0, dbl1);
            mma_bf16(st[m], afh[0], afh[1], afh[2], afh[3], dbh0, dbh1);
        }
        mbar_arrive(&sm.empty[slot]);
    }

    // Write state to carry_out if straddling macro-chunk boundary, else final_state if requested.
    float* st_dst_base = nullptr;
    if (hi < seq_c_end) {
        st_dst_base = carry_out + (static_cast<size_t>(vh) * kGdnHeadDim * kGdnHeadDim);
    } else if (write_final_state && final_state != nullptr) {
        st_dst_base = final_state + (static_cast<size_t>(seq_id) * state_elems_per_layer) +
                      (static_cast<size_t>(vh) * kGdnHeadDim * kGdnHeadDim);
    }
    if (st_dst_base != nullptr) {
#pragma unroll
        for (int m = 0; m < kMT; ++m) {
            const int key = (m * 16) + g;
            const int vcol = vstart + col;
            st_dst_base[(static_cast<size_t>(vcol) * kGdnHeadDim) + key] = st[m][0];
            st_dst_base[(static_cast<size_t>(vcol + 1) * kGdnHeadDim) + key] = st[m][1];
            st_dst_base[(static_cast<size_t>(vcol) * kGdnHeadDim) + key + 8] = st[m][2];
            st_dst_base[(static_cast<size_t>(vcol + 1) * kGdnHeadDim) + key + 8] = st[m][3];
        }
    }

    warp::kernels::pdl_launch_dependents();
}

template <GdnGate kGate>
__global__ void __launch_bounds__(kNormThreads)
    gdn_out_norm_f32_kernel(const float* y_pre_f32, const __nv_bfloat16* z,
                            const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                            const ChunkMeta* chunk_meta, int chunk_base, int n_v_heads,
                            int value_dim, float eps) {
    warp::kernels::pdl_wait();

    const int local_row = static_cast<int>(blockIdx.x);
    const int local_c = local_row / kGdnChunkSize;
    const int r = local_row % kGdnChunkSize;
    const ChunkMeta cm = chunk_meta[chunk_base + local_c];
    if (r >= cm.tok_len) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    const int global_t = cm.tok_start + r;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    for (int vh = warp; vh < n_v_heads; vh += kNormWarps) {
        const size_t lbase =
            (static_cast<size_t>(local_row) * static_cast<size_t>(value_dim)) + (vh * kGdnHeadDim);
        const size_t gbase =
            (static_cast<size_t>(global_t) * static_cast<size_t>(value_dim)) + (vh * kGdnHeadDim);
        float oc[4];
        float sq = 0.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            oc[i] = y_pre_f32[lbase + lane + (32 * i)];
            sq = fmaf(oc[i], oc[i], sq);
        }
        const float inv = rsqrtf((warp_sum_32(sq) / static_cast<float>(kGdnHeadDim)) + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = lane + (32 * i);
            const float gam = __bfloat162float(norm_w[col]);
            const float zv = __bfloat162float(z[gbase + col]);
            out[gbase + col] = __float2bfloat16_rn(oc[i] * inv * gam * apply_gdn_gate<kGate>(zv));
        }
    }

    warp::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(128)
    gdn_fused_conv_finalize_kernel(const __nv_bfloat16* qkv_in, const float* initial_conv_state,
                                   float* final_conv_state, const SeqMeta* seq_meta,
                                   const int32_t* d_prev_idx, int total_tokens, int num_seqs,
                                   int conv_dim) {
    warp::kernels::pdl_wait();

    const int ch = (static_cast<int>(blockIdx.x) * 128) + static_cast<int>(threadIdx.x);
    const int seq_id = static_cast<int>(blockIdx.y);
    if (ch >= conv_dim || seq_id >= num_seqs) {
        warp::kernels::pdl_launch_dependents();
        return;
    }

    const SeqMeta seq = seq_meta[seq_id];
    const int seg_len = seq.tok_end - seq.tok_start;
    const size_t dst_base =
        ((static_cast<size_t>(seq_id) * static_cast<size_t>(conv_dim)) + ch) * 3U;

    if (d_prev_idx != nullptr) {
        float h0 = 0.0F;
        float h1 = 0.0F;
        float h2 = 0.0F;
        if (seg_len > 0) {
            const int last = seq.tok_end - 1;
            const auto tok_stride = static_cast<size_t>(total_tokens);
            const int32_t p1 = d_prev_idx[static_cast<size_t>(last)];
            const int32_t p2 = d_prev_idx[tok_stride + static_cast<size_t>(last)];
            h2 = __bfloat162float(qkv_in[(static_cast<size_t>(last) * conv_dim) + ch]);
            if (p1 >= 0) {
                h1 = __bfloat162float(qkv_in[(static_cast<size_t>(p1) * conv_dim) + ch]);
            }
            if (p2 >= 0) {
                h0 = __bfloat162float(qkv_in[(static_cast<size_t>(p2) * conv_dim) + ch]);
            }
        }
        final_conv_state[dst_base + 0U] = h0;
        final_conv_state[dst_base + 1U] = h1;
        final_conv_state[dst_base + 2U] = h2;
        warp::kernels::pdl_launch_dependents();
        return;
    }

    float out_taps[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int src = seg_len - 3 + k;
        if (src >= 0) {
            out_taps[k] = __bfloat162float(
                qkv_in[(static_cast<size_t>(seq.tok_start + src) * conv_dim) + ch]);
        } else if (initial_conv_state != nullptr) {
            out_taps[k] = initial_conv_state[dst_base + static_cast<size_t>(src + 3)];
        } else {
            out_taps[k] = 0.0F;
        }
    }
    final_conv_state[dst_base + 0U] = out_taps[0];
    final_conv_state[dst_base + 1U] = out_taps[1];
    final_conv_state[dst_base + 2U] = out_taps[2];

    warp::kernels::pdl_launch_dependents();
}

} // namespace

warp_status_t prepare_gdn_prefill_kernels() noexcept {
    constexpr size_t kChunkSmem = sizeof(ChunkDbl32Shared);
    if (const warp_status_t st =
            warp::kernels::prepare_dynamic_smem(gdn_chunk_dbl_kernel<false>, kChunkSmem);
        st != WARP_OK) {
        return st;
    }
    return warp::kernels::prepare_dynamic_smem(gdn_chunk_dbl_kernel<true>, kChunkSmem);
}

warp_status_t launch_gdn_recurrence_chunked(const GdnRecurrenceChunkedParams& params,
                                            const GdnLayerGeometry& geom,
                                            cudaStream_t stream) noexcept {
    const GdnPrefillScratchView sv = make_prefill_scratch_view(
        params.scratch, params.cfg, geom, params.total_tokens, params.num_seqs);

    if (const warp_status_t st = warp::kernels::launch_pdl(
            gdn_build_chunk_meta_kernel, dim3(1U), dim3(256U), 0U, stream, params.d_cu_seqlens,
            sv.chunk_meta, sv.seq_meta, params.total_tokens, params.num_seqs, sv.max_chunks);
        st != WARP_OK) {
        return st;
    }

    const bool fuse_conv = (params.conv_w != nullptr);
    const bool write_final = (!params.transient_mode && params.final_state != nullptr);
    const auto chunk_grid_x = static_cast<uint32_t>(params.cfg.n_v_heads * (kGdnHeadDim / kGdnDv));
    const auto chunk_grid_y = static_cast<uint32_t>(params.num_seqs);
    constexpr size_t kChunkSmem = sizeof(ChunkDbl32Shared);

    int macro_idx = 0;
    for (int c0 = 0; c0 < sv.max_chunks; c0 += sv.macro_chunks, ++macro_idx) {
        const int mc = std::min(sv.macro_chunks, sv.max_chunks - c0);
        const auto prep_blocks = static_cast<uint32_t>(params.cfg.n_k_heads * mc);
        const float* const carry_in = sv.carry_state[macro_idx & 1];
        float* const carry_out = sv.carry_state[(macro_idx & 1) ^ 1];

        warp_status_t st = WARP_OK;
        if (fuse_conv) {
            st = warp::kernels::launch_pdl(
                gdn_prepare_dbl_kernel<true>, dim3(prep_blocks),
                dim3(static_cast<uint32_t>(kPrepThreads)), 0U, stream, params.mixed_qkv,
                params.conv_w, params.initial_conv_state, params.d_prev_idx, params.a, params.b,
                params.a_log, params.dt_bias, sv.chunk_meta, sv.qk, sv.ctl, params.total_tokens, c0,
                mc, params.cfg.n_k_heads, params.cfg.n_v_heads, geom.key_dim, geom.conv_dim,
                params.cfg.eps);
        } else {
            st = warp::kernels::launch_pdl(
                gdn_prepare_dbl_kernel<false>, dim3(prep_blocks),
                dim3(static_cast<uint32_t>(kPrepThreads)), 0U, stream, params.mixed_qkv,
                params.conv_w, params.initial_conv_state, params.d_prev_idx, params.a, params.b,
                params.a_log, params.dt_bias, sv.chunk_meta, sv.qk, sv.ctl, params.total_tokens, c0,
                mc, params.cfg.n_k_heads, params.cfg.n_v_heads, geom.key_dim, geom.conv_dim,
                params.cfg.eps);
        }
        if (st != WARP_OK) {
            return st;
        }

        if (fuse_conv) {
            st = warp::kernels::launch_pdl(
                gdn_chunk_dbl_kernel<true>, dim3(chunk_grid_x, chunk_grid_y),
                dim3(static_cast<uint32_t>(kChunkThreads)), kChunkSmem, stream,
                params.initial_state, params.final_state, carry_in, carry_out,
                params.d_initial_state_idx, params.mixed_qkv, params.conv_w,
                params.initial_conv_state, params.d_prev_idx, sv.qk, sv.ctl, sv.chunk_meta,
                sv.seq_meta, sv.y_pre_f32, params.total_tokens, c0, mc, params.cfg.n_k_heads,
                params.cfg.n_v_heads, geom.key_dim, geom.value_dim, geom.conv_dim, write_final);
        } else {
            st = warp::kernels::launch_pdl(
                gdn_chunk_dbl_kernel<false>, dim3(chunk_grid_x, chunk_grid_y),
                dim3(static_cast<uint32_t>(kChunkThreads)), kChunkSmem, stream,
                params.initial_state, params.final_state, carry_in, carry_out,
                params.d_initial_state_idx, params.mixed_qkv, params.conv_w,
                params.initial_conv_state, params.d_prev_idx, sv.qk, sv.ctl, sv.chunk_meta,
                sv.seq_meta, sv.y_pre_f32, params.total_tokens, c0, mc, params.cfg.n_k_heads,
                params.cfg.n_v_heads, geom.key_dim, geom.value_dim, geom.conv_dim, write_final);
        }
        if (st != WARP_OK) {
            return st;
        }

        const auto norm_rows = static_cast<uint32_t>(mc * kGdnChunkSize);
        if (params.cfg.gate == GdnGate::Silu) {
            st = warp::kernels::launch_pdl(gdn_out_norm_f32_kernel<GdnGate::Silu>, dim3(norm_rows),
                                           dim3(static_cast<uint32_t>(kNormThreads)), 0U, stream,
                                           sv.y_pre_f32, params.z, params.norm_w, params.out,
                                           sv.chunk_meta, c0, params.cfg.n_v_heads, geom.value_dim,
                                           params.cfg.eps);
        } else {
            st = warp::kernels::launch_pdl(
                gdn_out_norm_f32_kernel<GdnGate::Sigmoid>, dim3(norm_rows),
                dim3(static_cast<uint32_t>(kNormThreads)), 0U, stream, sv.y_pre_f32, params.z,
                params.norm_w, params.out, sv.chunk_meta, c0, params.cfg.n_v_heads, geom.value_dim,
                params.cfg.eps);
        }
        if (st != WARP_OK) {
            return st;
        }
    }

    if (fuse_conv && !params.transient_mode && params.final_conv_state != nullptr) {
        const auto ch_blocks = static_cast<uint32_t>((geom.conv_dim + 127) / 128);
        return warp::kernels::launch_pdl(
            gdn_fused_conv_finalize_kernel, dim3(ch_blocks, static_cast<uint32_t>(params.num_seqs)),
            dim3(128U), 0U, stream, params.mixed_qkv, params.initial_conv_state,
            params.final_conv_state, sv.seq_meta, params.d_prev_idx, params.total_tokens,
            params.num_seqs, geom.conv_dim);
    }
    return WARP_OK;
}

} // namespace warp::gdn