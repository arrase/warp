#include "warp/kernels/cpu_moe.hpp"

#include "cpu_moe_microkernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <emmintrin.h>
#include <memory>
#include <new>
#include <pthread.h>
#include <sched.h>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace warp::kernels {
namespace {

constexpr size_t kCacheLinePad = 128U;
constexpr uint32_t kMaxPinCpuId = 4096U;
constexpr uint32_t kSpinCheckInterval = 64U;
constexpr uint32_t kStepScopedSafetyCapUs = 5000U;
constexpr uint32_t kHostJoinYieldSpinLimit = 4096U;
constexpr uint32_t kMaxTileRows = 128U;
constexpr size_t kMaxTileBufElems =
    static_cast<size_t>(kMoeMaxColdTokens) * static_cast<size_t>(kMaxTileRows);

static_assert(static_cast<uint8_t>(MoeActivation::GeGlu) == cpu_detail::kCpuActGeGlu);
static_assert(static_cast<uint8_t>(MoeActivation::SwiGlu) == cpu_detail::kCpuActSwiGlu);

[[nodiscard]] cpu_detail::CpuMoeIsaOps select_ops(CpuIsa isa) noexcept {
    switch (isa) {
    case CpuIsa::SSE2:
        return cpu_detail::CpuMoeIsaOps{
            .int4_gemm_tile = cpu_detail::cpu_moe_int4_gemm_tile_scalar,
            .int4_raw_dot = cpu_detail::cpu_moe_int4_raw_dot_scalar,
            .nvfp4_gemm_tile = cpu_detail::cpu_moe_nvfp4_gemm_tile_scalar,
            .nvfp4_raw_dot = cpu_detail::cpu_moe_nvfp4_raw_dot_scalar,
            .simd_activation = nullptr,
        };
    case CpuIsa::AVX2:
        return cpu_detail::CpuMoeIsaOps{
            .int4_gemm_tile = cpu_detail::cpu_moe_int4_gemm_tile_avx2,
            .int4_raw_dot = cpu_detail::cpu_moe_int4_raw_dot_avx2,
            .nvfp4_gemm_tile = cpu_detail::cpu_moe_nvfp4_gemm_tile_avx2,
            .nvfp4_raw_dot = cpu_detail::cpu_moe_nvfp4_raw_dot_avx2,
            .simd_activation = cpu_detail::cpu_moe_activation_avx2,
        };
    case CpuIsa::AVX2_VNNI:
        return cpu_detail::CpuMoeIsaOps{
            .int4_gemm_tile = cpu_detail::cpu_moe_int4_gemm_tile_avx2_vnni,
            .int4_raw_dot = cpu_detail::cpu_moe_int4_raw_dot_avx2_vnni,
            .nvfp4_gemm_tile = cpu_detail::cpu_moe_nvfp4_gemm_tile_avx2_vnni,
            .nvfp4_raw_dot = cpu_detail::cpu_moe_nvfp4_raw_dot_avx2_vnni,
            .simd_activation = cpu_detail::cpu_moe_activation_avx2,
        };
    }
    return cpu_detail::CpuMoeIsaOps{
        .int4_gemm_tile = cpu_detail::cpu_moe_int4_gemm_tile_scalar,
        .int4_raw_dot = cpu_detail::cpu_moe_int4_raw_dot_scalar,
        .nvfp4_gemm_tile = cpu_detail::cpu_moe_nvfp4_gemm_tile_scalar,
        .nvfp4_raw_dot = cpu_detail::cpu_moe_nvfp4_raw_dot_scalar,
        .simd_activation = nullptr,
    };
}

[[nodiscard]] bool is_valid_positive_finite(float value) noexcept {
    return std::isfinite(value) && value > 0.0F;
}

[[nodiscard]] bool is_valid_activation(MoeActivation activation) noexcept {
    return activation == MoeActivation::GeGlu || activation == MoeActivation::SwiGlu;
}

[[nodiscard]] bool checked_plane_in_bounds(uint64_t offset, uint64_t bytes,
                                           uint64_t stride) noexcept {
    return bytes > 0ULL && offset <= stride && bytes <= (stride - offset);
}

[[nodiscard]] bool is_valid_layout(const MoeExpertBlobLayout& layout) noexcept {
    if (layout.num_experts == 0U || layout.hidden_size == 0U || layout.intermediate_size == 0U ||
        !is_valid_activation(layout.activation) || layout.blob_stride_bytes == 0ULL) {
        return false;
    }

    const uint64_t h = layout.hidden_size;
    const uint64_t inter = layout.intermediate_size;
    const MoeExpertPlanes& p = layout.planes;

    uint64_t exp_gate_codes = 0ULL;
    uint64_t exp_gate_scales = 0ULL;
    uint64_t exp_down_codes = 0ULL;
    uint64_t exp_down_scales = 0ULL;

    if (layout.codec == WarpCodec::INT4_SYM_G32) {
        if ((h % kWarpInt4ScaleTileN) != 0ULL || (inter % kWarpInt4ScaleTileN) != 0ULL) {
            return false;
        }
        if ((p.gate_scales_offset % alignof(uint16_t)) != 0ULL ||
            (p.up_scales_offset % alignof(uint16_t)) != 0ULL ||
            (p.down_scales_offset % alignof(uint16_t)) != 0ULL) {
            return false;
        }
        exp_gate_codes = int4_sym_g32_codes_bytes(inter, h);
        exp_gate_scales = int4_sym_g32_scales_bytes(inter, h);
        exp_down_codes = int4_sym_g32_codes_bytes(h, inter);
        exp_down_scales = int4_sym_g32_scales_bytes(h, inter);
    } else if (layout.codec == WarpCodec::NVFP4_PLANES) {
        if ((h % kWarpNvfp4MinN) != 0ULL || (inter % kWarpNvfp4MinN) != 0ULL) {
            return false;
        }
        exp_gate_codes = warp_nvfp4_codes_bytes(inter, h);
        exp_gate_scales = warp_nvfp4_scale_bytes(inter, h);
        exp_down_codes = warp_nvfp4_codes_bytes(h, inter);
        exp_down_scales = warp_nvfp4_scale_bytes(h, inter);
    } else {
        return false;
    }

    if (p.gate_codes_bytes != exp_gate_codes || p.up_codes_bytes != exp_gate_codes ||
        p.gate_scales_bytes != exp_gate_scales || p.up_scales_bytes != exp_gate_scales ||
        p.down_codes_bytes != exp_down_codes || p.down_scales_bytes != exp_down_scales) {
        return false;
    }

    const uint64_t stride = layout.blob_stride_bytes;
    return checked_plane_in_bounds(p.gate_codes_offset, p.gate_codes_bytes, stride) &&
           checked_plane_in_bounds(p.up_codes_offset, p.up_codes_bytes, stride) &&
           checked_plane_in_bounds(p.gate_scales_offset, p.gate_scales_bytes, stride) &&
           checked_plane_in_bounds(p.up_scales_offset, p.up_scales_bytes, stride) &&
           checked_plane_in_bounds(p.down_codes_offset, p.down_codes_bytes, stride) &&
           checked_plane_in_bounds(p.down_scales_offset, p.down_scales_bytes, stride);
}

[[nodiscard]] bool is_valid_expert_scales_3(const float* scales_3) noexcept {
    return scales_3 != nullptr && is_valid_positive_finite(scales_3[0]) &&
           is_valid_positive_finite(scales_3[1]) && is_valid_positive_finite(scales_3[2]);
}

[[nodiscard]] bool is_valid_worklist(const CpuColdWorklist& worklist,
                                     uint32_t num_experts) noexcept {
    static_assert(kMoeMaxColdTokens <= 16);
    if (worklist.num_tokens == 0U ||
        worklist.num_tokens > static_cast<uint32_t>(kMoeMaxColdTokens) ||
        worklist.num_cold_experts > static_cast<uint32_t>(kMoeMaxColdWorklistEntries)) {
        return false;
    }
    for (uint32_t ce = 0U; ce < worklist.num_cold_experts; ++ce) {
        const CpuColdExpertEntry& entry = worklist.entries[ce];
        if (entry.expert_id < 0 || std::cmp_greater_equal(entry.expert_id, num_experts)) {
            return false;
        }
        if (entry.token_count == 0U || entry.token_count > worklist.num_tokens) {
            return false;
        }
        uint16_t seen_tokens = 0U;
        for (uint32_t ti = 0U; ti < entry.token_count; ++ti) {
            const uint8_t tok_id = entry.token_ids[ti];
            if (tok_id >= worklist.num_tokens) {
                return false;
            }
            const auto bit = static_cast<uint16_t>(1U << tok_id);
            if ((seen_tokens & bit) != 0U) {
                return false;
            }
            seen_tokens = static_cast<uint16_t>(seen_tokens | bit);
        }
    }
    return true;
}

void apply_activation_unchecked(const cpu_detail::CpuMoeIsaOps& ops, MoeActivation activation,
                                const float* gate, const float* up, float* out,
                                uint32_t count) noexcept {
    const auto kind = static_cast<uint8_t>(activation);
    if (ops.simd_activation != nullptr) {
        ops.simd_activation(gate, up, out, count, kind);
        return;
    }
    cpu_detail::cpu_moe_activation_scalar(gate, up, out, count, kind);
}

void pin_current_thread(uint32_t cpu_id) noexcept {
    if (cpu_id >= kMaxPinCpuId) {
        return;
    }
    if (cpu_id < static_cast<uint32_t>(CPU_SETSIZE)) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_id, &set);
        (void)::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
        return;
    }

    const size_t num_cpus = static_cast<size_t>(cpu_id) + 1U;
    cpu_set_t* set = CPU_ALLOC(num_cpus);
    if (set == nullptr) {
        return;
    }
    const size_t set_bytes = CPU_ALLOC_SIZE(num_cpus);
    CPU_ZERO_S(set_bytes, set);
    CPU_SET_S(cpu_id, set_bytes, set);
    (void)::pthread_setaffinity_np(::pthread_self(), set_bytes, set);
    CPU_FREE(set);
}

[[nodiscard]] uint32_t codec_tile_rows(WarpCodec codec) noexcept {
    return (codec == WarpCodec::INT4_SYM_G32) ? kWarpInt4ScaleTileN
                                              : static_cast<uint32_t>(kWarpNvfp4MinN);
}

[[nodiscard]] uint32_t codec_group_size(WarpCodec codec) noexcept {
    return (codec == WarpCodec::INT4_SYM_G32) ? kWarpInt4GroupSize : kWarpNvfp4GroupSize;
}

void quantize_input_token(WarpCodec codec, const uint16_t* x_bf16_row, uint32_t h, int8_t* dst_q8,
                          float* dst_scales, int32_t* dst_sums) noexcept {
    if (codec == WarpCodec::INT4_SYM_G32) {
        cpu_detail::cpu_moe_quantize_bf16_g32(x_bf16_row, h, dst_q8, dst_scales, dst_sums);
        return;
    }
    cpu_detail::cpu_moe_quantize_bf16_nvfp4(x_bf16_row, h, dst_q8, dst_scales, dst_sums);
}

struct Pass1TileContext {
    const cpu_detail::CpuMoeIsaOps* ops = nullptr;
    const MoeExpertBlobLayout* layout = nullptr;
    const std::byte* expert_blob = nullptr;
    const float* expert_scales_3 = nullptr;
    const int8_t* x_q8 = nullptr;
    const float* x_scales = nullptr;
    const int32_t* x_sums = nullptr;
    const uint8_t* src_token_ids = nullptr;
    int8_t* mid_q8_base = nullptr;
    float* mid_scales_base = nullptr;
    int32_t* mid_sums_base = nullptr;
    uint32_t mid_group_stride = 0U;
    uint32_t nt = 0U;
    uint32_t row_start = 0U;
    uint32_t tile_rows = 0U;
};

[[nodiscard]] bool run_pass1_tile(const Pass1TileContext& ctx) noexcept {
    alignas(64) std::array<float, kMaxTileBufElems> gate_tmp;
    alignas(64) std::array<float, kMaxTileBufElems> up_tmp;
    alignas(64) std::array<float, kMaxTileBufElems> act_tmp;

    const MoeExpertBlobLayout& layout = *ctx.layout;
    const MoeExpertPlanes& planes = layout.planes;

    if (layout.codec == WarpCodec::INT4_SYM_G32) {
        cpu_detail::CpuInt4TileArgs args{
            .codes = reinterpret_cast<const uint8_t*>(ctx.expert_blob + planes.gate_codes_offset),
            .scales_f16 =
                reinterpret_cast<const uint16_t*>(ctx.expert_blob + planes.gate_scales_offset),
            .act_q8 = ctx.x_q8,
            .act_scales = ctx.x_scales,
            .act_sums = ctx.x_sums,
            .out_f32 = gate_tmp.data(),
            .src_token_ids = ctx.src_token_ids,
            .dst_token_ids = nullptr,
            .accumulate_weights = nullptr,
            .row_start = ctx.row_start,
            .row_count = ctx.tile_rows,
            .k = layout.hidden_size,
            .nt = ctx.nt,
            .out_stride = ctx.tile_rows,
        };
        ctx.ops->int4_gemm_tile(&args);

        args.codes = reinterpret_cast<const uint8_t*>(ctx.expert_blob + planes.up_codes_offset);
        args.scales_f16 =
            reinterpret_cast<const uint16_t*>(ctx.expert_blob + planes.up_scales_offset);
        args.out_f32 = up_tmp.data();
        ctx.ops->int4_gemm_tile(&args);
    } else {
        cpu_detail::CpuNvfp4TileArgs args{
            .codes = reinterpret_cast<const uint8_t*>(ctx.expert_blob + planes.gate_codes_offset),
            .scales_ue4m3 =
                reinterpret_cast<const uint8_t*>(ctx.expert_blob + planes.gate_scales_offset),
            .act_q8 = ctx.x_q8,
            .act_scales_g16 = ctx.x_scales,
            .act_sums_g16 = ctx.x_sums,
            .out_f32 = gate_tmp.data(),
            .src_token_ids = ctx.src_token_ids,
            .dst_token_ids = nullptr,
            .accumulate_weights = nullptr,
            .global_scale = ctx.expert_scales_3[0],
            .row_start = ctx.row_start,
            .row_count = ctx.tile_rows,
            .k = layout.hidden_size,
            .nt = ctx.nt,
            .out_stride = ctx.tile_rows,
        };
        if (!ctx.ops->nvfp4_gemm_tile(&args)) {
            return false;
        }

        args.codes = reinterpret_cast<const uint8_t*>(ctx.expert_blob + planes.up_codes_offset);
        args.scales_ue4m3 =
            reinterpret_cast<const uint8_t*>(ctx.expert_blob + planes.up_scales_offset);
        args.out_f32 = up_tmp.data();
        args.global_scale = ctx.expert_scales_3[1];
        if (!ctx.ops->nvfp4_gemm_tile(&args)) {
            return false;
        }
    }

    apply_activation_unchecked(*ctx.ops, layout.activation, gate_tmp.data(), up_tmp.data(),
                               act_tmp.data(), ctx.nt * ctx.tile_rows);

    const uint32_t group_size = codec_group_size(layout.codec);
    const auto group_col_off = static_cast<size_t>(ctx.row_start / group_size);

    for (uint32_t t = 0U; t < ctx.nt; ++t) {
        const float* src_f32 = act_tmp.data() + (static_cast<size_t>(t) * ctx.tile_rows);
        int8_t* dst_q8 = ctx.mid_q8_base +
                         (static_cast<size_t>(t) * static_cast<size_t>(layout.intermediate_size)) +
                         ctx.row_start;
        const size_t group_row_off =
            (static_cast<size_t>(t) * static_cast<size_t>(ctx.mid_group_stride)) + group_col_off;
        float* dst_scales = ctx.mid_scales_base + group_row_off;
        int32_t* dst_sums = ctx.mid_sums_base + group_row_off;
        if (layout.codec == WarpCodec::INT4_SYM_G32) {
            cpu_detail::cpu_moe_quantize_f32_g32(src_f32, ctx.tile_rows, dst_q8, dst_scales,
                                                 dst_sums);
        } else {
            cpu_detail::cpu_moe_quantize_f32_nvfp4(src_f32, ctx.tile_rows, dst_q8, dst_scales,
                                                   dst_sums);
        }
    }
    return true;
}

struct Pass2TileContext {
    const cpu_detail::CpuMoeIsaOps* ops = nullptr;
    const MoeExpertBlobLayout* layout = nullptr;
    const std::byte* expert_blob = nullptr;
    const float* expert_scales_3 = nullptr;
    const int8_t* mid_q8_base = nullptr;
    const float* mid_scales_base = nullptr;
    const int32_t* mid_sums_base = nullptr;
    const uint8_t* dst_token_ids = nullptr;
    const float* accumulate_weights = nullptr;
    float* out_f32_row_base = nullptr;
    uint32_t nt = 0U;
    uint32_t row_start = 0U;
    uint32_t tile_rows = 0U;
};

[[nodiscard]] bool run_pass2_expert_tile(const Pass2TileContext& ctx) noexcept {
    const MoeExpertBlobLayout& layout = *ctx.layout;
    const MoeExpertPlanes& planes = layout.planes;

    if (layout.codec == WarpCodec::INT4_SYM_G32) {
        const cpu_detail::CpuInt4TileArgs args{
            .codes = reinterpret_cast<const uint8_t*>(ctx.expert_blob + planes.down_codes_offset),
            .scales_f16 =
                reinterpret_cast<const uint16_t*>(ctx.expert_blob + planes.down_scales_offset),
            .act_q8 = ctx.mid_q8_base,
            .act_scales = ctx.mid_scales_base,
            .act_sums = ctx.mid_sums_base,
            .out_f32 = ctx.out_f32_row_base,
            .src_token_ids = nullptr,
            .dst_token_ids = ctx.dst_token_ids,
            .accumulate_weights = ctx.accumulate_weights,
            .row_start = ctx.row_start,
            .row_count = ctx.tile_rows,
            .k = layout.intermediate_size,
            .nt = ctx.nt,
            .out_stride = layout.hidden_size,
        };
        ctx.ops->int4_gemm_tile(&args);
        return true;
    }

    const cpu_detail::CpuNvfp4TileArgs args{
        .codes = reinterpret_cast<const uint8_t*>(ctx.expert_blob + planes.down_codes_offset),
        .scales_ue4m3 =
            reinterpret_cast<const uint8_t*>(ctx.expert_blob + planes.down_scales_offset),
        .act_q8 = ctx.mid_q8_base,
        .act_scales_g16 = ctx.mid_scales_base,
        .act_sums_g16 = ctx.mid_sums_base,
        .out_f32 = ctx.out_f32_row_base,
        .src_token_ids = nullptr,
        .dst_token_ids = ctx.dst_token_ids,
        .accumulate_weights = ctx.accumulate_weights,
        .global_scale = ctx.expert_scales_3[2],
        .row_start = ctx.row_start,
        .row_count = ctx.tile_rows,
        .k = layout.intermediate_size,
        .nt = ctx.nt,
        .out_stride = layout.hidden_size,
    };
    return ctx.ops->nvfp4_gemm_tile(&args);
}

enum class PhaseKind : uint8_t {
    Pass1GateUp = 0U,
    Pass2Down = 1U,
};

enum class WaitHint : uint8_t {
    BoundedSpin = 0U,
    StepSpin = 1U,
    Quiesced = 2U,
};

struct ActivePhase {
    PhaseKind kind = PhaseKind::Pass1GateUp;
    const CpuColdWorklist* worklist = nullptr;
    const CpuMoeLayerView* layer = nullptr;
    float* h_y_cpu_f32 = nullptr;
    uint32_t num_n_tiles = 0U;
    uint32_t total_tasks = 0U;
    uint32_t tile_rows = 0U;
    uint32_t mid_group_stride = 0U;
};

struct alignas(kCacheLinePad) CacheLineAtomicU32 {
    std::atomic<uint32_t> value{0U};
};

} // namespace

struct ExpertPool::Impl {
    CacheLineAtomicU32 phase_epoch{};
    CacheLineAtomicU32 next_task{};
    CacheLineAtomicU32 completed_workers{};

    CpuMoeConfig config;
    cpu_detail::CpuMoeIsaOps ops{};
    ActivePhase phase{};
    std::vector<int8_t> x_q8;
    std::vector<float> x_scales;
    std::vector<int32_t> x_sums;
    std::vector<int8_t> mid_q8;
    std::vector<float> mid_scales;
    std::vector<int32_t> mid_sums;
    std::vector<std::jthread> workers;
    std::array<uint32_t, kMoeMaxColdWorklistEntries> mid_expert_token_base{};
    warp_status_t config_status = WARP_OK;
    CpuIsa active_isa = CpuIsa::SSE2;
    bool is_started = false;
    std::atomic<bool> had_invalid_scale{false};
    std::atomic<WaitHint> wait_hint{WaitHint::Quiesced};
    std::atomic<bool> stop_requested{false};

    explicit Impl(CpuMoeConfig cfg) : config(std::move(cfg)) {
        const CpuIsa requested = config.isa_override.value_or(detect_cpu_isa());
        if (!cpu_moe_isa_supported(requested)) {
            config_status = WARP_ERR_UNSUPPORTED;
            active_isa = CpuIsa::SSE2;
            ops = select_ops(CpuIsa::SSE2);
            return;
        }
        active_isa = requested;
        ops = select_ops(requested);
        if (!config.lazy_start) {
            (void)ensure_started();
        }
    }

    ~Impl() noexcept { stop_workers(); }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    void stop_workers() noexcept {
        if (workers.empty()) {
            return;
        }
        stop_requested.store(true, std::memory_order_release);
        wait_hint.store(WaitHint::Quiesced, std::memory_order_release);
        phase_epoch.value.fetch_add(1U, std::memory_order_acq_rel);
        phase_epoch.value.notify_all();
        workers.clear();
        stop_requested.store(false, std::memory_order_relaxed);
        phase_epoch.value.store(0U, std::memory_order_relaxed);
    }

    [[nodiscard]] warp_status_t ensure_started() noexcept {
        if (config_status != WARP_OK) {
            return config_status;
        }
        if (is_started) {
            return WARP_OK;
        }
        if (config.worker_cpu_ids.empty()) {
            is_started = true;
            return WARP_OK;
        }

        try {
            workers.reserve(config.worker_cpu_ids.size());
            for (const uint32_t cpu_id : config.worker_cpu_ids) {
                workers.emplace_back([this, cpu_id]() noexcept { worker_loop(cpu_id); });
            }
            is_started = true;
            return WARP_OK;
        } catch (const std::bad_alloc&) {
            stop_workers();
            return WARP_ERR_OUT_OF_MEMORY;
        } catch (const std::system_error&) {
            stop_workers();
            return WARP_ERR_INTERNAL;
        }
    }

    [[nodiscard]] uint32_t wait_for_epoch(uint32_t seen_epoch) noexcept {
        uint32_t cur = phase_epoch.value.load(std::memory_order_acquire);
        if (cur != seen_epoch) {
            return cur;
        }

        const WaitHint hint = wait_hint.load(std::memory_order_acquire);
        uint32_t budget_us = 0U;
        if (hint == WaitHint::StepSpin) {
            budget_us = std::max<uint32_t>(config.spin_us, kStepScopedSafetyCapUs);
        } else if (hint == WaitHint::BoundedSpin) {
            budget_us = config.spin_us;
        }
        if (budget_us > 0U) {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::microseconds(budget_us);
            for (;;) {
                for (uint32_t i = 0U; i < kSpinCheckInterval; ++i) {
                    _mm_pause();
                    cur = phase_epoch.value.load(std::memory_order_acquire);
                    if (cur != seen_epoch) {
                        return cur;
                    }
                }
                if (wait_hint.load(std::memory_order_acquire) == WaitHint::Quiesced ||
                    std::chrono::steady_clock::now() >= deadline) {
                    break;
                }
            }
        }

        while (cur == seen_epoch) {
            phase_epoch.value.wait(seen_epoch, std::memory_order_acquire);
            cur = phase_epoch.value.load(std::memory_order_acquire);
        }
        return cur;
    }

    void worker_loop(uint32_t cpu_id) noexcept {
        pin_current_thread(cpu_id);
        uint32_t seen_epoch = 0U;
        for (;;) {
            const uint32_t next_epoch = wait_for_epoch(seen_epoch);
            if (stop_requested.load(std::memory_order_acquire)) {
                return;
            }
            seen_epoch = next_epoch;
            run_phase_tasks();
            completed_workers.value.fetch_add(1U, std::memory_order_acq_rel);
        }
    }

    void execute_pass1_task(uint32_t task) noexcept {
        if (had_invalid_scale.load(std::memory_order_relaxed)) {
            return;
        }
        const uint32_t ce = task / phase.num_n_tiles;
        const uint32_t n_tile = task % phase.num_n_tiles;
        const CpuColdExpertEntry& entry = phase.worklist->entries[ce];
        const auto expert_id = static_cast<uint32_t>(entry.expert_id);
        const MoeExpertBlobLayout& layout = phase.layer->layout;
        const std::byte* blob = phase.layer->host_experts_base +
                                (static_cast<uint64_t>(expert_id) * layout.blob_stride_bytes);
        const float* exp_scales =
            (layout.codec == WarpCodec::NVFP4_PLANES)
                ? (phase.layer->host_experts_scales +
                   (static_cast<size_t>(expert_id) * kWarpMoeNvfp4GlobalScalesPerExpert))
                : nullptr;

        const auto slot_base = static_cast<size_t>(mid_expert_token_base[ce]);
        const size_t group_off = slot_base * static_cast<size_t>(phase.mid_group_stride);
        const Pass1TileContext ctx{
            .ops = &ops,
            .layout = &layout,
            .expert_blob = blob,
            .expert_scales_3 = exp_scales,
            .x_q8 = x_q8.data(),
            .x_scales = x_scales.data(),
            .x_sums = x_sums.data(),
            .src_token_ids = entry.token_ids,
            .mid_q8_base =
                mid_q8.data() + (slot_base * static_cast<size_t>(layout.intermediate_size)),
            .mid_scales_base = mid_scales.data() + group_off,
            .mid_sums_base = mid_sums.data() + group_off,
            .mid_group_stride = phase.mid_group_stride,
            .nt = entry.token_count,
            .row_start = n_tile * phase.tile_rows,
            .tile_rows = phase.tile_rows,
        };
        if (!run_pass1_tile(ctx)) {
            had_invalid_scale.store(true, std::memory_order_relaxed);
        }
    }

    void execute_pass2_task(uint32_t h_tile) noexcept {
        if (had_invalid_scale.load(std::memory_order_relaxed)) {
            return;
        }
        const MoeExpertBlobLayout& layout = phase.layer->layout;
        const uint32_t row_start = h_tile * phase.tile_rows;
        const uint32_t m = phase.worklist->num_tokens;
        const auto h = static_cast<size_t>(layout.hidden_size);

        for (uint32_t tok = 0U; tok < m; ++tok) {
            float* dst = phase.h_y_cpu_f32 + (static_cast<size_t>(tok) * h) + row_start;
            std::fill_n(dst, phase.tile_rows, 0.0F);
        }

        for (uint32_t ce = 0U; ce < phase.worklist->num_cold_experts; ++ce) {
            if (had_invalid_scale.load(std::memory_order_relaxed)) {
                return;
            }
            const CpuColdExpertEntry& entry = phase.worklist->entries[ce];
            const auto expert_id = static_cast<uint32_t>(entry.expert_id);
            const std::byte* blob = phase.layer->host_experts_base +
                                    (static_cast<uint64_t>(expert_id) * layout.blob_stride_bytes);
            const float* exp_scales =
                (layout.codec == WarpCodec::NVFP4_PLANES)
                    ? (phase.layer->host_experts_scales +
                       (static_cast<size_t>(expert_id) * kWarpMoeNvfp4GlobalScalesPerExpert))
                    : nullptr;

            const auto slot_base_sz = static_cast<size_t>(mid_expert_token_base[ce]);
            const auto inter_sz = static_cast<size_t>(layout.intermediate_size);
            const size_t group_off = slot_base_sz * static_cast<size_t>(phase.mid_group_stride);
            const Pass2TileContext ctx{
                .ops = &ops,
                .layout = &layout,
                .expert_blob = blob,
                .expert_scales_3 = exp_scales,
                .mid_q8_base = mid_q8.data() + (slot_base_sz * inter_sz),
                .mid_scales_base = mid_scales.data() + group_off,
                .mid_sums_base = mid_sums.data() + group_off,
                .dst_token_ids = entry.token_ids,
                .accumulate_weights = entry.weights,
                .out_f32_row_base = phase.h_y_cpu_f32 + row_start,
                .nt = entry.token_count,
                .row_start = row_start,
                .tile_rows = phase.tile_rows,
            };
            if (!run_pass2_expert_tile(ctx)) {
                had_invalid_scale.store(true, std::memory_order_relaxed);
                return;
            }
        }
    }

    void execute_task(uint32_t task) noexcept {
        if (phase.kind == PhaseKind::Pass1GateUp) {
            execute_pass1_task(task);
            return;
        }
        execute_pass2_task(task);
    }

    void run_phase_tasks() noexcept {
        const uint32_t total = phase.total_tasks;
        for (;;) {
            const uint32_t task = next_task.value.fetch_add(1U, std::memory_order_relaxed);
            if (task >= total) {
                break;
            }
            execute_task(task);
        }
    }

    [[nodiscard]] bool dispatch_phase(const ActivePhase& next_phase) noexcept {
        phase = next_phase;
        had_invalid_scale.store(false, std::memory_order_relaxed);

        const size_t num_workers = workers.size();
        if (num_workers == 0U) {
            for (uint32_t task = 0U; task < phase.total_tasks; ++task) {
                execute_task(task);
            }
            return !had_invalid_scale.load(std::memory_order_relaxed);
        }

        next_task.value.store(0U, std::memory_order_relaxed);
        completed_workers.value.store(0U, std::memory_order_relaxed);

        const uint32_t target_epoch = phase_epoch.value.load(std::memory_order_relaxed) + 1U;
        phase_epoch.value.store(target_epoch, std::memory_order_release);
        phase_epoch.value.notify_all();

        run_phase_tasks();

        const auto expected = static_cast<uint32_t>(num_workers);
        uint32_t spin_count = 0U;
        while (completed_workers.value.load(std::memory_order_acquire) < expected) {
            if (spin_count < kHostJoinYieldSpinLimit) {
                _mm_pause();
                ++spin_count;
            } else {
                std::this_thread::yield();
            }
        }
        return !had_invalid_scale.load(std::memory_order_acquire);
    }

    void ensure_scratch_capacity(uint32_t m, uint32_t total_mid_slots, uint32_t h, uint32_t inter,
                                 uint32_t x_group_stride, uint32_t mid_group_stride) {
        const size_t need_x_q8 = static_cast<size_t>(m) * static_cast<size_t>(h);
        const size_t need_x_groups = static_cast<size_t>(m) * static_cast<size_t>(x_group_stride);
        const size_t need_mid_q8 =
            static_cast<size_t>(total_mid_slots) * static_cast<size_t>(inter);
        const size_t need_mid_groups =
            static_cast<size_t>(total_mid_slots) * static_cast<size_t>(mid_group_stride);

        if (x_q8.size() < need_x_q8) {
            x_q8.resize(need_x_q8);
        }
        if (x_scales.size() < need_x_groups) {
            x_scales.resize(need_x_groups);
        }
        if (x_sums.size() < need_x_groups) {
            x_sums.resize(need_x_groups);
        }
        if (mid_q8.size() < need_mid_q8) {
            mid_q8.resize(need_mid_q8);
        }
        if (mid_scales.size() < need_mid_groups) {
            mid_scales.resize(need_mid_groups);
        }
        if (mid_sums.size() < need_mid_groups) {
            mid_sums.resize(need_mid_groups);
        }
    }

    [[nodiscard]] bool prepare_worklist_and_active_mask(const CpuColdWorklist& worklist,
                                                        const CpuMoeLayerView& layer,
                                                        uint16_t* active_token_mask,
                                                        uint32_t* total_mid_slots) noexcept {
        uint16_t mask = 0U;
        uint32_t mid_slots = 0U;
        for (uint32_t ce = 0U; ce < worklist.num_cold_experts; ++ce) {
            const CpuColdExpertEntry& entry = worklist.entries[ce];
            if (layer.layout.codec == WarpCodec::NVFP4_PLANES) {
                const float* exp_scales =
                    layer.host_experts_scales +
                    (static_cast<size_t>(entry.expert_id) * kWarpMoeNvfp4GlobalScalesPerExpert);
                if (!is_valid_expert_scales_3(exp_scales)) {
                    return false;
                }
            }
            mid_expert_token_base[ce] = mid_slots;
            mid_slots += entry.token_count;
            for (uint32_t ti = 0U; ti < entry.token_count; ++ti) {
                mask |= static_cast<uint16_t>(1U << entry.token_ids[ti]);
            }
        }
        *active_token_mask = mask;
        *total_mid_slots = mid_slots;
        return true;
    }

    void quantize_active_tokens(const CpuColdWorklist& worklist, const uint16_t* h_x_bf16,
                                const MoeExpertBlobLayout& layout, uint16_t active_token_mask,
                                uint32_t x_group_stride) noexcept {
        const uint32_t h = layout.hidden_size;
        for (uint32_t tok = 0U; tok < worklist.num_tokens; ++tok) {
            if ((active_token_mask & static_cast<uint16_t>(1U << tok)) == 0U) {
                continue;
            }
            const size_t x_group_off = static_cast<size_t>(tok) * x_group_stride;
            quantize_input_token(layout.codec, h_x_bf16 + (static_cast<size_t>(tok) * h), h,
                                 x_q8.data() + (static_cast<size_t>(tok) * h),
                                 x_scales.data() + x_group_off, x_sums.data() + x_group_off);
        }
    }

    [[nodiscard]] warp_status_t execute_layer(const CpuColdWorklist& worklist,
                                              const uint16_t* h_x_bf16,
                                              const CpuMoeLayerView& layer,
                                              float* h_y_cpu_f32) noexcept {
        if (config_status != WARP_OK) {
            return config_status;
        }
        if (h_x_bf16 == nullptr || h_y_cpu_f32 == nullptr || !is_valid_layout(layer.layout) ||
            !is_valid_worklist(worklist, layer.layout.num_experts)) {
            return WARP_ERR_INVALID_ARG;
        }

        const MoeExpertBlobLayout& layout = layer.layout;
        if (layout.codec == WarpCodec::NVFP4_PLANES && layer.host_experts_scales == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }

        // Zero-cold fast path: zero output without starting worker threads.
        if (worklist.num_cold_experts == 0U) {
            const size_t total_elems =
                static_cast<size_t>(worklist.num_tokens) * static_cast<size_t>(layout.hidden_size);
            std::fill_n(h_y_cpu_f32, total_elems, 0.0F);
            return WARP_OK;
        }

        if (layer.host_experts_base == nullptr) {
            return WARP_ERR_INVALID_ARG;
        }

        uint16_t active_token_mask = 0U;
        uint32_t total_mid_slots = 0U;
        if (!prepare_worklist_and_active_mask(worklist, layer, &active_token_mask,
                                              &total_mid_slots)) {
            return WARP_ERR_INVALID_ARG;
        }

        if (const warp_status_t start_rc = ensure_started(); start_rc != WARP_OK) {
            return start_rc;
        }

        // Transition Quiesced -> BoundedSpin while preserving an active begin_step() StepSpin hint.
        WaitHint expected_hint = WaitHint::Quiesced;
        (void)wait_hint.compare_exchange_strong(expected_hint, WaitHint::BoundedSpin,
                                                std::memory_order_acq_rel,
                                                std::memory_order_relaxed);

        const uint32_t h = layout.hidden_size;
        const uint32_t inter = layout.intermediate_size;
        const uint32_t group_size = codec_group_size(layout.codec);
        const uint32_t x_group_stride = h / group_size;
        const uint32_t mid_group_stride = inter / group_size;

        try {
            ensure_scratch_capacity(worklist.num_tokens, total_mid_slots, h, inter, x_group_stride,
                                    mid_group_stride);
        } catch (const std::bad_alloc&) {
            return WARP_ERR_OUT_OF_MEMORY;
        }

        quantize_active_tokens(worklist, h_x_bf16, layout, active_token_mask, x_group_stride);

        const uint32_t tile_rows = codec_tile_rows(layout.codec);
        const uint32_t num_n_tiles = inter / tile_rows;
        const uint32_t num_h_tiles = h / tile_rows;

        // Pass 1 computes gate/up + fused activation + mid Q8; Pass 2 accumulates weighted down.
        const ActivePhase pass1{
            .kind = PhaseKind::Pass1GateUp,
            .worklist = &worklist,
            .layer = &layer,
            .h_y_cpu_f32 = h_y_cpu_f32,
            .num_n_tiles = num_n_tiles,
            .total_tasks = worklist.num_cold_experts * num_n_tiles,
            .tile_rows = tile_rows,
            .mid_group_stride = mid_group_stride,
        };
        if (!dispatch_phase(pass1)) {
            return WARP_ERR_INVALID_ARG;
        }

        const ActivePhase pass2{
            .kind = PhaseKind::Pass2Down,
            .worklist = &worklist,
            .layer = &layer,
            .h_y_cpu_f32 = h_y_cpu_f32,
            .num_n_tiles = num_n_tiles,
            .total_tasks = num_h_tiles,
            .tile_rows = tile_rows,
            .mid_group_stride = mid_group_stride,
        };
        if (!dispatch_phase(pass2)) {
            return WARP_ERR_INVALID_ARG;
        }

        return WARP_OK;
    }
};

ExpertPool::ExpertPool(CpuMoeConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}

ExpertPool::~ExpertPool() noexcept = default;
ExpertPool::ExpertPool(ExpertPool&&) noexcept = default;
ExpertPool& ExpertPool::operator=(ExpertPool&&) noexcept = default;

warp_status_t ExpertPool::ensure_started() noexcept {
    if (!impl_) {
        return WARP_ERR_INVALID_HANDLE;
    }
    return impl_->ensure_started();
}

void ExpertPool::begin_step() noexcept {
    if (impl_) {
        impl_->wait_hint.store(WaitHint::StepSpin, std::memory_order_release);
    }
}

void ExpertPool::quiesce() noexcept {
    if (impl_) {
        impl_->wait_hint.store(WaitHint::Quiesced, std::memory_order_release);
    }
}

size_t ExpertPool::worker_count() const noexcept {
    return impl_ ? impl_->workers.size() : 0U;
}

bool ExpertPool::started() const noexcept {
    return impl_ && impl_->is_started;
}

CpuIsa ExpertPool::active_isa() const noexcept {
    return impl_ ? impl_->active_isa : CpuIsa::SSE2;
}

warp_status_t ExpertPool::execute_layer(const CpuColdWorklist& worklist, const uint16_t* h_x_bf16,
                                        const CpuMoeLayerView& layer, float* h_y_cpu_f32) noexcept {
    if (!impl_) {
        return WARP_ERR_INVALID_HANDLE;
    }
    return impl_->execute_layer(worklist, h_x_bf16, layer, h_y_cpu_f32);
}

bool cpu_moe_isa_supported(CpuIsa requested) noexcept {
    const CpuIsa detected = detect_cpu_isa();
    switch (requested) {
    case CpuIsa::SSE2:
        return true;
    case CpuIsa::AVX2:
        return detected == CpuIsa::AVX2 || detected == CpuIsa::AVX2_VNNI;
    case CpuIsa::AVX2_VNNI:
        return detected == CpuIsa::AVX2_VNNI;
    }
    return false;
}

warp_status_t cpu_moe_int4_raw_dot_i32(CpuIsa isa, const uint8_t* codes, const int8_t* act_q8,
                                       int32_t* dot_out, uint32_t row_count, uint32_t k) noexcept {
    if (!cpu_moe_isa_supported(isa)) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (codes == nullptr || act_q8 == nullptr || dot_out == nullptr || row_count == 0U || k == 0U ||
        (k % kWarpInt4GroupSize) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    select_ops(isa).int4_raw_dot(codes, act_q8, dot_out, row_count, k);
    return WARP_OK;
}

warp_status_t cpu_moe_nvfp4_raw_dot_i32(CpuIsa isa, const uint8_t* codes, const int8_t* act_q8,
                                        int32_t* dot_out, uint32_t row_count, uint32_t k) noexcept {
    if (!cpu_moe_isa_supported(isa)) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (codes == nullptr || act_q8 == nullptr || dot_out == nullptr || row_count == 0U || k == 0U ||
        (k % static_cast<uint32_t>(kWarpNvfp4MinK)) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    select_ops(isa).nvfp4_raw_dot(codes, act_q8, dot_out, row_count, k);
    return WARP_OK;
}

warp_status_t cpu_moe_quantize_bf16_g32_row(const uint16_t* x_bf16, uint32_t k, int8_t* act_q8_out,
                                            float* act_scales_out, int32_t* act_sums_out) noexcept {
    if (x_bf16 == nullptr || act_q8_out == nullptr || act_scales_out == nullptr ||
        act_sums_out == nullptr || k == 0U || (k % kWarpInt4GroupSize) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    cpu_detail::cpu_moe_quantize_bf16_g32(x_bf16, k, act_q8_out, act_scales_out, act_sums_out);
    return WARP_OK;
}

warp_status_t cpu_moe_quantize_bf16_nvfp4_row(const uint16_t* x_bf16, uint32_t k,
                                              int8_t* act_q8_out, float* act_scales_g16_out,
                                              int32_t* act_sums_g16_out) noexcept {
    if (x_bf16 == nullptr || act_q8_out == nullptr || act_scales_g16_out == nullptr ||
        act_sums_g16_out == nullptr || k == 0U ||
        (k % static_cast<uint32_t>(kWarpNvfp4MinK)) != 0U) {
        return WARP_ERR_INVALID_ARG;
    }
    cpu_detail::cpu_moe_quantize_bf16_nvfp4(x_bf16, k, act_q8_out, act_scales_g16_out,
                                            act_sums_g16_out);
    return WARP_OK;
}

warp_status_t cpu_moe_apply_activation(CpuIsa isa, MoeActivation activation, const float* gate,
                                       const float* up, float* out, uint32_t count) noexcept {
    if (!cpu_moe_isa_supported(isa)) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (!is_valid_activation(activation) || gate == nullptr || up == nullptr || out == nullptr) {
        return WARP_ERR_INVALID_ARG;
    }
    if (count == 0U) {
        return WARP_OK;
    }
    apply_activation_unchecked(select_ops(isa), activation, gate, up, out, count);
    return WARP_OK;
}

warp_status_t cpu_moe_eval_single_expert(CpuIsa isa, const MoeExpertBlobLayout& layout,
                                         const std::byte* expert_blob,
                                         const float* expert_global_scales_3,
                                         const uint16_t* x_bf16, uint32_t nt,
                                         float* out_f32) noexcept {
    if (!cpu_moe_isa_supported(isa)) {
        return WARP_ERR_UNSUPPORTED;
    }
    if (!is_valid_layout(layout) || expert_blob == nullptr || x_bf16 == nullptr ||
        out_f32 == nullptr || nt == 0U || nt > static_cast<uint32_t>(kMoeMaxColdTokens)) {
        return WARP_ERR_INVALID_ARG;
    }
    if (layout.codec == WarpCodec::NVFP4_PLANES &&
        !is_valid_expert_scales_3(expert_global_scales_3)) {
        return WARP_ERR_INVALID_ARG;
    }

    const cpu_detail::CpuMoeIsaOps ops = select_ops(isa);
    const uint32_t h = layout.hidden_size;
    const uint32_t inter = layout.intermediate_size;
    const uint32_t group_size = codec_group_size(layout.codec);
    const uint32_t x_group_stride = h / group_size;
    const uint32_t mid_group_stride = inter / group_size;
    const uint32_t tile_rows = codec_tile_rows(layout.codec);

    try {
        std::vector<int8_t> x_q8(static_cast<size_t>(nt) * h);
        std::vector<float> x_scales(static_cast<size_t>(nt) * x_group_stride);
        std::vector<int32_t> x_sums(static_cast<size_t>(nt) * x_group_stride);
        std::vector<int8_t> mid_q8(static_cast<size_t>(nt) * inter);
        std::vector<float> mid_scales(static_cast<size_t>(nt) * mid_group_stride);
        std::vector<int32_t> mid_sums(static_cast<size_t>(nt) * mid_group_stride);

        for (uint32_t t = 0U; t < nt; ++t) {
            const size_t x_group_off = static_cast<size_t>(t) * x_group_stride;
            quantize_input_token(layout.codec, x_bf16 + (static_cast<size_t>(t) * h), h,
                                 x_q8.data() + (static_cast<size_t>(t) * h),
                                 x_scales.data() + x_group_off, x_sums.data() + x_group_off);
        }

        const uint32_t num_n_tiles = inter / tile_rows;
        for (uint32_t n_tile = 0U; n_tile < num_n_tiles; ++n_tile) {
            const Pass1TileContext p1_ctx{
                .ops = &ops,
                .layout = &layout,
                .expert_blob = expert_blob,
                .expert_scales_3 = expert_global_scales_3,
                .x_q8 = x_q8.data(),
                .x_scales = x_scales.data(),
                .x_sums = x_sums.data(),
                .src_token_ids = nullptr,
                .mid_q8_base = mid_q8.data(),
                .mid_scales_base = mid_scales.data(),
                .mid_sums_base = mid_sums.data(),
                .mid_group_stride = mid_group_stride,
                .nt = nt,
                .row_start = n_tile * tile_rows,
                .tile_rows = tile_rows,
            };
            if (!run_pass1_tile(p1_ctx)) {
                return WARP_ERR_INVALID_ARG;
            }
        }

        const uint32_t num_h_tiles = h / tile_rows;
        for (uint32_t h_tile = 0U; h_tile < num_h_tiles; ++h_tile) {
            const uint32_t row_start = h_tile * tile_rows;
            const Pass2TileContext p2_ctx{
                .ops = &ops,
                .layout = &layout,
                .expert_blob = expert_blob,
                .expert_scales_3 = expert_global_scales_3,
                .mid_q8_base = mid_q8.data(),
                .mid_scales_base = mid_scales.data(),
                .mid_sums_base = mid_sums.data(),
                .dst_token_ids = nullptr,
                .accumulate_weights = nullptr,
                .out_f32_row_base = out_f32 + row_start,
                .nt = nt,
                .row_start = row_start,
                .tile_rows = tile_rows,
            };
            if (!run_pass2_expert_tile(p2_ctx)) {
                return WARP_ERR_INVALID_ARG;
            }
        }
        return WARP_OK;
    } catch (const std::bad_alloc&) {
        return WARP_ERR_OUT_OF_MEMORY;
    }
}

} // namespace warp::kernels
