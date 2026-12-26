#pragma once

#include "warp.h"
#include "warp/cpu_isa.hpp"
#include "warp/kernels/moe_gemm.hpp"
#include "warp/moe_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace warp::kernels {

struct CpuMoeConfig {
    std::vector<uint32_t> worker_cpu_ids;
    std::optional<CpuIsa> isa_override;
    bool lazy_start = true;
    uint32_t spin_us = 200U;
};

// Pure-CPU descriptor for one layer's host-resident SoA experts (CudaPinned backing).
struct CpuMoeLayerView {
    MoeExpertBlobLayout layout{};
    const std::byte* host_experts_base = nullptr;
    const float* host_experts_scales =
        nullptr; // [num_experts, 3] for NVFP4_PLANES; nullptr for INT4
};

// Pure-CPU Multi-ISA hybrid MoE ExpertPool ((P_cores - 1) + E_cores pinned workers + caller drain).
// Lazy thread creation (0 threads when unused / CPU MoE OFF) and RAII teardown.
class ExpertPool {
  public:
    explicit ExpertPool(CpuMoeConfig config);
    ~ExpertPool() noexcept;

    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;
    ExpertPool(ExpertPool&&) noexcept;
    ExpertPool& operator=(ExpertPool&&) noexcept;

    [[nodiscard]] warp_status_t ensure_started() noexcept;
    void begin_step() noexcept;
    void quiesce() noexcept;

    [[nodiscard]] size_t worker_count() const noexcept;
    [[nodiscard]] bool started() const noexcept;
    [[nodiscard]] CpuIsa active_isa() const noexcept;

    // Executes all cold experts listed in worklist over h_x_bf16 [M, H] (raw IEEE BF16 bits)
    // and writes deterministic ascending-expert-order weighted FP32 partials to h_y_cpu_f32 [M, H].
    // Guarantees zeroed h_y_cpu_f32 rows for tokens with 0 cold experts (incl. num_cold_experts == 0).
    [[nodiscard]] warp_status_t execute_layer(const CpuColdWorklist& worklist,
                                              const uint16_t* h_x_bf16,
                                              const CpuMoeLayerView& layer,
                                              float* h_y_cpu_f32) noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Direct pure-CPU test & benchmark entrypoints (explicit ISA selection, runtime-checked against
// detect_cpu_isa() so requesting AVX2_VNNI on a non-VNNI CPU returns WARP_ERR_UNSUPPORTED).
[[nodiscard]] bool cpu_moe_isa_supported(CpuIsa requested) noexcept;

// Single-token raw INT4 dot product over planar even/odd `act_q8[k]` (`k % 32 == 0`).
// Writes row-major `dot_out[row_count * (k / 32)]`: raw unsigned u8 * s8 dot `sum_{g32} nib * a`
// (direct `vpdpbusd` output before offset subtraction), guaranteed bit-exact (`==`) across
// `CpuIsa::SSE2` (scalar), `CpuIsa::AVX2`, and `CpuIsa::AVX2_VNNI`.
[[nodiscard]] warp_status_t cpu_moe_int4_raw_dot_i32(CpuIsa isa, const uint8_t* codes,
                                                     const int8_t* act_q8, int32_t* dot_out,
                                                     uint32_t row_count, uint32_t k) noexcept;

// Single-token raw NVFP4 dot product over planar even/odd `act_q8[k]` (`k % 64 == 0`).
// Writes row-major `dot_out[row_count * (k / 16)]`: raw unsigned u8 * s8 dot
// `sum_{g16} (2*E2M1 + 12) * a` (direct `vpdpbusd` output before offset subtraction), guaranteed
// bit-exact (`==`) across `CpuIsa::SSE2` (scalar), `CpuIsa::AVX2`, and `CpuIsa::AVX2_VNNI`.
[[nodiscard]] warp_status_t cpu_moe_nvfp4_raw_dot_i32(CpuIsa isa, const uint8_t* codes,
                                                      const int8_t* act_q8, int32_t* dot_out,
                                                      uint32_t row_count, uint32_t k) noexcept;

[[nodiscard]] warp_status_t cpu_moe_quantize_bf16_g32_row(const uint16_t* x_bf16, uint32_t k,
                                                          int8_t* act_q8_out, float* act_scales_out,
                                                          int32_t* act_sums_out) noexcept;

[[nodiscard]] warp_status_t cpu_moe_quantize_bf16_nvfp4_row(const uint16_t* x_bf16, uint32_t k,
                                                            int8_t* act_q8_out,
                                                            float* act_scales_g16_out,
                                                            int32_t* act_sums_g16_out) noexcept;

[[nodiscard]] warp_status_t cpu_moe_apply_activation(CpuIsa isa, MoeActivation activation,
                                                     const float* gate, const float* up, float* out,
                                                     uint32_t count) noexcept;

// Single-threaded evaluation of one expert blob across nt tokens (for unit/oracle tests).
[[nodiscard]] warp_status_t
cpu_moe_eval_single_expert(CpuIsa isa, const MoeExpertBlobLayout& layout,
                           const std::byte* expert_blob, const float* expert_global_scales_3,
                           const uint16_t* x_bf16, uint32_t nt, float* out_f32) noexcept;

} // namespace warp::kernels
