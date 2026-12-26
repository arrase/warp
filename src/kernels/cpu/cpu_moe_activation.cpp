#include "cpu_moe_microkernels.hpp"

#include <cmath>
#include <cstdint>

namespace warp::kernels::cpu_detail {

namespace {

float gelu_pytorch_tanh_f32(float g) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654F;
    constexpr float kCubicCoeff = 0.044715F;
    const float inner = kSqrt2OverPi * (((kCubicCoeff * (g * g)) * g) + g);
    if (inner < 0.0F) {
        return g / (1.0F + std::exp(-2.0F * inner));
    }
    return 0.5F * g * (1.0F + std::tanh(inner));
}

float silu_f32(float g) noexcept {
    if (g >= 0.0F) {
        return g / (1.0F + std::exp(-g));
    }
    const float e = std::exp(g);
    return (g * e) / (1.0F + e);
}

} // namespace

void cpu_moe_activation_scalar(const float* gate, const float* up, float* out, uint32_t count,
                               uint8_t activation_kind) noexcept {
    if (activation_kind == kCpuActGeGlu) {
        for (uint32_t i = 0U; i < count; ++i) {
            out[i] = gelu_pytorch_tanh_f32(gate[i]) * up[i];
        }
    } else {
        for (uint32_t i = 0U; i < count; ++i) {
            out[i] = silu_f32(gate[i]) * up[i];
        }
    }
}

} // namespace warp::kernels::cpu_detail
