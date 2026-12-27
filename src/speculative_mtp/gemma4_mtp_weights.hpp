#pragma once

#include "warp.h"
#include "warp/kernels/elementwise.hpp"
#include "warp/result.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_format.hpp"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace warp::speculative::mtp {

struct MtpConfig {
    std::string model_type;
    int hidden_size = 1024;
    int intermediate_size = 8192;
    int num_layers = 4;
    int backbone_hidden_size = 0;
    int vocab_size = 262144;
    int head_dim = 256;
    int global_head_dim = 512;
    int num_attention_heads = 16;
    int num_key_value_heads = 8;
    int num_global_key_value_heads = 1;
    int sliding_window = 1024;
    int target_swa_layer = 0;
    int target_global_layer = 0;
    float rms_norm_eps = 1.0e-6F;
    float final_logit_softcapping = 0.0F;
    std::vector<bool> layer_is_global;
};

struct MtpLinearWeight {
    const uint8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
    int64_t n = 0LL;
    int64_t k = 0LL;
};

struct MtpMxfp8Weight {
    const std::byte* codes = nullptr;
    const std::byte* scales = nullptr;
    uint64_t n = 0ULL;
    uint64_t k = 0ULL;
};

struct MtpLayerWeights {
    bool is_global = false;
    int head_dim = 256;
    const void* input_layernorm_w = nullptr;
    kernels::WarpElemDType input_layernorm_dtype = kernels::WarpElemDType::BF16;
    MtpLinearWeight q_proj{};
    const __nv_bfloat16* q_norm_w = nullptr;
    MtpLinearWeight o_proj{};
    const void* post_attn_norm_w = nullptr;
    kernels::WarpElemDType post_attn_norm_dtype = kernels::WarpElemDType::BF16;
    const void* pre_ffw_norm_w = nullptr;
    kernels::WarpElemDType pre_ffw_norm_dtype = kernels::WarpElemDType::BF16;
    MtpLinearWeight gate_up_proj{};
    MtpLinearWeight down_proj{};
    const void* post_ffw_norm_w = nullptr;
    kernels::WarpElemDType post_ffw_norm_dtype = kernels::WarpElemDType::BF16;
    const void* layer_scalar = nullptr;
    kernels::WarpElemDType layer_scalar_dtype = kernels::WarpElemDType::BF16;
};

// Dedicated VMM VirtualArena owner for the .warp "drafter/mtp" section.
// Keeps the VA reservation fixed while supporting 0 B VRAM unmap/reload via set_mapped().
class Gemma4MtpWeights {
  public:
    [[nodiscard]] static Result<std::unique_ptr<Gemma4MtpWeights>>
    create(const WarpFile& warp_file, PhysicalPageReservoir& reservoir, StreamQuiescer& quiescer,
           int expected_backbone_hidden, int expected_vocab_size, bool start_mapped);

    ~Gemma4MtpWeights() noexcept = default;

    Gemma4MtpWeights(const Gemma4MtpWeights&) = delete;
    Gemma4MtpWeights& operator=(const Gemma4MtpWeights&) = delete;
    Gemma4MtpWeights(Gemma4MtpWeights&&) = delete;
    Gemma4MtpWeights& operator=(Gemma4MtpWeights&&) = delete;

    [[nodiscard]] warp_status_t set_mapped(bool mapped) noexcept;

    [[nodiscard]] const MtpConfig& config() const noexcept { return config_; }
    [[nodiscard]] bool is_mapped() const noexcept { return mapped_; }
    [[nodiscard]] uint64_t vram_bytes() const noexcept {
        return drafter_arena_.mapped_pages() * kVmmPageBytes;
    }
    [[nodiscard]] VirtualArena* arena() noexcept {
        return drafter_arena_.valid() ? &drafter_arena_ : nullptr;
    }
    [[nodiscard]] const MtpLinearWeight& pre_projection() const noexcept { return pre_projection_; }
    [[nodiscard]] const MtpLinearWeight& post_projection() const noexcept {
        return post_projection_;
    }
    [[nodiscard]] const MtpMxfp8Weight& lm_head() const noexcept { return lm_head_; }
    [[nodiscard]] const void* final_norm_w() const noexcept { return final_norm_w_; }
    [[nodiscard]] kernels::WarpElemDType final_norm_dtype() const noexcept {
        return final_norm_dtype_;
    }
    [[nodiscard]] const std::vector<MtpLayerWeights>& layers() const noexcept { return layers_; }

  private:
    struct PrivateTag {};

  public:
    explicit Gemma4MtpWeights(PrivateTag) noexcept {}

  private:
    std::filesystem::path warp_path_;
    uint64_t section_offset_ = 0ULL;
    uint64_t section_size_ = 0ULL;

    VirtualArena drafter_arena_;
    bool mapped_ = false;

    MtpConfig config_{};
    MtpLinearWeight pre_projection_{};
    MtpLinearWeight post_projection_{};
    MtpMxfp8Weight lm_head_{};
    const void* final_norm_w_ = nullptr;
    kernels::WarpElemDType final_norm_dtype_ = kernels::WarpElemDType::BF16;
    std::vector<MtpLayerWeights> layers_;
};

} // namespace warp::speculative::mtp
