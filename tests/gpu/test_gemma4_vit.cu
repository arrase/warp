#include "gemma4_vit/gemma4_vit.hpp"
#include "golden.hpp"
#include "warp/checked_math.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/safetensors.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace warp::encoders::gemma4_vit {
namespace {

constexpr uint16_t kSentinelBf16Bits = 0x7F7FU;
constexpr size_t kCublasWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
constexpr int kEmbedDim = 1152;
constexpr int kHeadDim = 72;
constexpr int kFfnDim = 4304;
constexpr int kOutDim = 2816;
constexpr int kNumLayers = 27;
constexpr int kPatchSize = 16;
constexpr size_t kPosEmbSize = 10240U;

__global__ void fill_u16_sentinel_kernel(uint16_t* dst, size_t n, uint16_t val) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)) + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = val;
    }
}

void fill_bf16_sentinel(__nv_bfloat16* ptr, size_t count, cudaStream_t stream) {
    constexpr uint32_t kThreads = 256U;
    const auto blocks =
        static_cast<uint32_t>(std::min<size_t>(65535U, (count + kThreads - 1U) / kThreads));
    fill_u16_sentinel_kernel<<<blocks, kThreads, 0U, stream>>>(reinterpret_cast<uint16_t*>(ptr),
                                                               count, kSentinelBf16Bits);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
}

[[nodiscard]] uint16_t bf16_to_u16(__nv_bfloat16 v) noexcept {
    uint16_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

[[nodiscard]] size_t align256(size_t bytes) noexcept {
    size_t out = 0U;
    (void)checked_align_up_pow2(bytes, kVisionAlignBytes, out);
    return out;
}

[[nodiscard]] std::filesystem::path vision_golden_dir() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "vision_vit";
}

[[nodiscard]] std::filesystem::path resolve_hf_snapshot(std::string_view preferred_rev) {
    const char* home = std::getenv("HOME");
    if (home == nullptr) {
        return {};
    }
    const std::filesystem::path snapshots =
        std::filesystem::path(home) / ".cache" / "huggingface" / "hub" /
        "models--google--gemma-4-26B-A4B-it-qat-q4_0-unquantized" / "snapshots";
    if (!std::filesystem::is_directory(snapshots)) {
        return {};
    }
    if (!preferred_rev.empty()) {
        const std::filesystem::path exact = snapshots / std::string(preferred_rev);
        if (std::filesystem::is_directory(exact)) {
            return exact;
        }
    }
    std::vector<std::filesystem::path> candidates;
    for (const auto& entry : std::filesystem::directory_iterator(snapshots)) {
        if (entry.is_directory()) {
            candidates.push_back(entry.path());
        }
    }
    std::sort(candidates.begin(), candidates.end());
    return candidates.empty() ? std::filesystem::path{} : candidates.back();
}

void copy_tensor_into(const SafetensorsCheckpoint& ckpt, std::string_view name, std::byte* dst,
                      size_t expected_bytes) {
    auto bytes_res = ckpt.tensor_bytes(name);
    ASSERT_TRUE(bytes_res.ok()) << "missing HF tensor " << name << ": " << bytes_res.error;
    ASSERT_EQ(bytes_res.value->size(), expected_bytes) << "size mismatch for " << name;
    std::memcpy(dst, bytes_res.value->data(), expected_bytes);
    ckpt.advise_dontneed(name);
}

void pack_vision_weights(const SafetensorsCheckpoint& ckpt, PinnedWarpArena& out_pinned,
                         VisionWeightSource& out_src) {
    const size_t bf16 = sizeof(__nv_bfloat16);
    const size_t input_proj_bytes =
        static_cast<size_t>(kEmbedDim) * 3U * kPatchSize * kPatchSize * bf16;
    const size_t pos_emb_bytes = 2U * kPosEmbSize * static_cast<size_t>(kEmbedDim) * bf16;
    const size_t norm_e_bytes = static_cast<size_t>(kEmbedDim) * bf16;
    const size_t norm_hd_bytes = static_cast<size_t>(kHeadDim) * bf16;
    const size_t ee_bytes = static_cast<size_t>(kEmbedDim) * static_cast<size_t>(kEmbedDim) * bf16;
    const size_t ffn_e_bytes = static_cast<size_t>(kFfnDim) * static_cast<size_t>(kEmbedDim) * bf16;
    const size_t embed_proj_bytes =
        static_cast<size_t>(kOutDim) * static_cast<size_t>(kEmbedDim) * bf16;

    // Plan per-layer relative offsets (every tensor 256 B-aligned, fused QKV + gate_up).
    VisionLayerOffsets lo{};
    size_t lcur = 0U;
    auto push_l = [&](size_t bytes) noexcept -> size_t {
        const size_t off = lcur;
        lcur += align256(bytes);
        return off;
    };
    lo.input_layernorm = push_l(norm_e_bytes);
    lo.q_norm = push_l(norm_hd_bytes);
    lo.k_norm = push_l(norm_hd_bytes);
    lo.qkv_proj = push_l(3U * ee_bytes);
    lo.gate_up_proj = push_l(2U * ffn_e_bytes);
    lo.o_proj = push_l(ee_bytes);
    lo.post_attention_layernorm = push_l(norm_e_bytes);
    lo.pre_feedforward_layernorm = push_l(norm_e_bytes);
    lo.down_proj = push_l(ffn_e_bytes);
    lo.post_feedforward_layernorm = push_l(norm_e_bytes);
    const size_t layer_blob_bytes = align256(lcur);

    // Plan global layout: non-layer tensors followed by 27 contiguous layer blobs.
    VisionNonLayerOffsets nlo{};
    size_t cur = 0U;
    auto push_g = [&](size_t bytes) noexcept -> size_t {
        const size_t off = cur;
        cur += align256(bytes);
        return off;
    };
    nlo.input_proj = push_g(input_proj_bytes);
    nlo.input_proj_bytes = input_proj_bytes;
    nlo.position_embedding_table = push_g(pos_emb_bytes);
    nlo.position_embedding_size = kPosEmbSize;
    nlo.std_bias = push_g(norm_e_bytes);
    nlo.std_scale = push_g(norm_e_bytes);
    nlo.embed_vision_proj = push_g(embed_proj_bytes);
    nlo.embed_vision_proj_bytes = embed_proj_bytes;

    std::vector<EncoderLayerBlob> blobs;
    blobs.reserve(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) {
        blobs.push_back({.byte_offset = push_g(layer_blob_bytes), .byte_size = layer_blob_bytes});
    }
    const size_t total_bytes = cur;

    auto pinned_res = PinnedWarpArena::allocate_unregistered(total_bytes);
    ASSERT_TRUE(pinned_res.ok()) << pinned_res.error;
    out_pinned = std::move(*pinned_res.value);
    std::memset(out_pinned.data(), 0, out_pinned.size());

    std::byte* const base = out_pinned.data();
    ASSERT_NO_FATAL_FAILURE(copy_tensor_into(ckpt,
                                             "model.vision_tower.patch_embedder.input_proj.weight",
                                             base + nlo.input_proj, input_proj_bytes));
    ASSERT_NO_FATAL_FAILURE(
        copy_tensor_into(ckpt, "model.vision_tower.patch_embedder.position_embedding_table",
                         base + nlo.position_embedding_table, pos_emb_bytes));
    ASSERT_NO_FATAL_FAILURE(
        copy_tensor_into(ckpt, "model.vision_tower.std_bias", base + nlo.std_bias, norm_e_bytes));
    ASSERT_NO_FATAL_FAILURE(
        copy_tensor_into(ckpt, "model.vision_tower.std_scale", base + nlo.std_scale, norm_e_bytes));
    ASSERT_NO_FATAL_FAILURE(copy_tensor_into(ckpt, "model.embed_vision.embedding_projection.weight",
                                             base + nlo.embed_vision_proj, embed_proj_bytes));

    for (int l = 0; l < kNumLayers; ++l) {
        std::byte* const lb = base + blobs[static_cast<size_t>(l)].byte_offset;
        const std::string p = std::format("model.vision_tower.encoder.layers.{}.", l);
        ASSERT_NO_FATAL_FAILURE(copy_tensor_into(ckpt, p + "input_layernorm.weight",
                                                 lb + lo.input_layernorm, norm_e_bytes));
        ASSERT_NO_FATAL_FAILURE(
            copy_tensor_into(ckpt, p + "self_attn.q_norm.weight", lb + lo.q_norm, norm_hd_bytes));
        ASSERT_NO_FATAL_FAILURE(
            copy_tensor_into(ckpt, p + "self_attn.k_norm.weight", lb + lo.k_norm, norm_hd_bytes));
        ASSERT_NO_FATAL_FAILURE(copy_tensor_into(ckpt, p + "self_attn.q_proj.linear.weight",
                                                 lb + lo.qkv_proj, ee_bytes));
        ASSERT_NO_FATAL_FAILURE(copy_tensor_into(ckpt, p + "self_attn.k_proj.linear.weight",
                                                 lb + lo.qkv_proj + ee_bytes, ee_bytes));
        ASSERT_NO_FATAL_FAILURE(copy_tensor_into(ckpt, p + "self_attn.v_proj.linear.weight",
                                                 lb + lo.qkv_proj + (2U * ee_bytes), ee_bytes));
        ASSERT_NO_FATAL_FAILURE(copy_tensor_into(ckpt, p + "mlp.gate_proj.linear.weight",
                                                 lb + lo.gate_up_proj, ffn_e_bytes));
        ASSERT_NO_FATAL_FAILURE(copy_tensor_into(ckpt, p + "mlp.up_proj.linear.weight",
                                                 lb + lo.gate_up_proj + ffn_e_bytes, ffn_e_bytes));
        ASSERT_NO_FATAL_FAILURE(
            copy_tensor_into(ckpt, p + "self_attn.o_proj.linear.weight", lb + lo.o_proj, ee_bytes));
        ASSERT_NO_FATAL_FAILURE(copy_tensor_into(ckpt, p + "post_attention_layernorm.weight",
                                                 lb + lo.post_attention_layernorm, norm_e_bytes));
        ASSERT_NO_FATAL_FAILURE(copy_tensor_into(ckpt, p + "pre_feedforward_layernorm.weight",
                                                 lb + lo.pre_feedforward_layernorm, norm_e_bytes));
        ASSERT_NO_FATAL_FAILURE(copy_tensor_into(ckpt, p + "mlp.down_proj.linear.weight",
                                                 lb + lo.down_proj, ffn_e_bytes));
        ASSERT_NO_FATAL_FAILURE(copy_tensor_into(ckpt, p + "post_feedforward_layernorm.weight",
                                                 lb + lo.post_feedforward_layernorm, norm_e_bytes));
    }

    // Register in exact 32 MiB cudaHostRegister slices so every 38.51 MiB layer crosses a slice
    // boundary, exercising slice-aware vision_copy_h2d_async on real hardware.
    constexpr size_t kSliceBytes = PinnedWarpLoader::kRegisterSliceBytes;
    const size_t mapped = out_pinned.mapped_size();
    for (size_t off = 0U; off < mapped; off += kSliceBytes) {
        const size_t len = std::min(kSliceBytes, mapped - off);
        auto pin_res = out_pinned.pin_range(off, len, HostRegisterMode::Portable);
        ASSERT_TRUE(pin_res.ok()) << pin_res.error;
    }

    out_src = VisionWeightSource{};
    out_src.is_vram_resident = false;
    out_src.host_base = out_pinned.data();
    out_src.host_total_bytes = out_pinned.size();
    const auto reg_ranges = out_pinned.registered_ranges();
    out_src.pinned_ranges.reserve(reg_ranges.size());
    for (const auto r : reg_ranges) {
        out_src.pinned_ranges.push_back({.base = r.data(), .size = r.size()});
    }
    out_src.non_layer = nlo;
    out_src.layer_offsets = lo;
    out_src.layers = std::move(blobs);
}

[[nodiscard]] std::vector<double> download_to_f64(const void* d_ptr, int rows, int cols,
                                                  bool is_f32, cudaStream_t stream) {
    const size_t count = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<double> out(count);
    if (is_f32) {
        std::vector<float> tmp(count);
        EXPECT_EQ(cudaMemcpyAsync(tmp.data(), d_ptr, count * sizeof(float), cudaMemcpyDeviceToHost,
                                  stream),
                  cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        for (size_t i = 0U; i < count; ++i) {
            out[i] = static_cast<double>(tmp[i]);
        }
        return out;
    }

    std::vector<__nv_bfloat16> tmp(count);
    EXPECT_EQ(cudaMemcpyAsync(tmp.data(), d_ptr, count * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (size_t i = 0U; i < count; ++i) {
        out[i] = static_cast<double>(__bfloat162float(tmp[i]));
    }
    return out;
}

void assert_no_sentinel_and_finite(const __nv_bfloat16* d_ptr, size_t count, cudaStream_t stream,
                                   std::string_view label, std::vector<double>& out_f64) {
    std::vector<__nv_bfloat16> host(count);
    ASSERT_EQ(cudaMemcpyAsync(host.data(), d_ptr, count * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    out_f64.resize(count);
    for (size_t i = 0U; i < count; ++i) {
        ASSERT_NE(bf16_to_u16(host[i]), kSentinelBf16Bits) << label << ": sentinel at idx " << i;
        const float v = __bfloat162float(host[i]);
        ASSERT_TRUE(std::isfinite(v)) << label << ": non-finite at idx " << i;
        out_f64[i] = static_cast<double>(v);
    }
}

void check_golden_stage(const GoldenPackage& pkg, std::string_view golden_name,
                        std::span<const double> got, double min_cosine, std::string_view tag) {
    const GoldenTensorEntry* entry = pkg.find_tensor(golden_name);
    ASSERT_NE(entry, nullptr) << "missing golden tensor " << golden_name;
    auto ref_res = pkg.read_f64(golden_name);
    ASSERT_TRUE(ref_res.ok()) << ref_res.error;
    const Tolerances tol{
        .max_abs_err = 1.0e9,
        .max_rel_l2_err = 1.0e9,
        .min_cosine_similarity = min_cosine,
    };
    const CompareReport rep = compare_tensors(*ref_res.value, got, entry->shape, tol);
    std::cout << std::format("[{}] {:30s} cosine={:.7f} max_abs_err={:.6e} rel_l2={:.6e}\n", tag,
                             golden_name, rep.metrics.cosine_similarity, rep.metrics.max_abs_err,
                             rep.metrics.rel_l2_err);
    EXPECT_TRUE(rep.passed) << tag << " " << golden_name << ": " << rep.error;
}

class Gemma4ViTGpuTest : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        auto pkg_res = GoldenPackage::open(vision_golden_dir());
        ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
        golden_ = std::make_unique<GoldenPackage>(std::move(*pkg_res.value));

        const std::filesystem::path snap = resolve_hf_snapshot(golden_->revision());
        ASSERT_FALSE(snap.empty()) << "HF snapshot not found in ~/.cache/huggingface/hub";
        auto ckpt_res = SafetensorsCheckpoint::open(snap);
        ASSERT_TRUE(ckpt_res.ok()) << ckpt_res.error;
        ckpt_ = std::make_unique<SafetensorsCheckpoint>(std::move(*ckpt_res.value));

        ASSERT_EQ(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), cudaSuccess);

        auto ops_res = make_cuda_vmm_driver_ops(0);
        ASSERT_TRUE(ops_res.ok()) << ops_res.error;
        quiescer_ = std::make_unique<StreamQuiescer>(*ops_res.value);
        ASSERT_EQ(quiescer_->register_stream(reinterpret_cast<VmmStreamHandle>(compute_stream_)),
                  WARP_OK);
        ASSERT_EQ(quiescer_->register_stream(reinterpret_cast<VmmStreamHandle>(copy_stream_)),
                  WARP_OK);

        // 256 pages = 512 MiB physical reservoir: 112 pages VA_Scratch + up to 143 EncoderRegion.
        PhysicalPageReservoirConfig res_cfg{};
        res_cfg.max_pages = 320ULL;
        res_cfg.desktop_reserve_bytes = 0ULL;
        res_cfg.init_stream = reinterpret_cast<VmmStreamHandle>(compute_stream_);
        auto res_out = PhysicalPageReservoir::create(*ops_res.value, res_cfg);
        ASSERT_TRUE(res_out.ok()) << res_out.error;
        reservoir_ = std::move(*res_out.value);

        ScratchArenaConfig sc_cfg{};
        sc_cfg.slab_bytes = 96ULL * 1024ULL * 1024ULL;
        sc_cfg.encoder_region_bytes = 512ULL * 1024ULL * 1024ULL;
        auto sc_out = ScratchArena::create(*reservoir_, *quiescer_, sc_cfg);
        ASSERT_TRUE(sc_out.ok()) << sc_out.error;
        scratch_ = std::make_unique<ScratchArena>(std::move(*sc_out.value));
        scratch_->set_encoder_borrow_release_callback([](size_t released) {
            last_released_pages_.store(released, std::memory_order_release);
            total_release_calls_.fetch_add(1U, std::memory_order_acq_rel);
        });

        ASSERT_TRUE(CublasLtSession::shared().available());
        auto ws_res = CudaDeviceArena::allocate(kCublasWorkspaceBytes);
        ASSERT_TRUE(ws_res.ok()) << ws_res.error;
        cublas_ws_ = std::move(*ws_res.value);
        cublas_state_ = std::make_unique<CublasLtPipelineState>();
        ASSERT_EQ(cublas_state_->init(CublasLtSession::shared(),
                                      static_cast<std::byte*>(cublas_ws_.data()),
                                      cublas_ws_.size()),
                  WARP_OK);
        cublas_ = std::make_unique<CublasLtExecutor>(CublasLtSession::shared());

        const Gemma4ViTConfig cfg{};
        ASSERT_EQ(Gemma4ViT26b::prepare(cfg, *cublas_, *cublas_state_, compute_stream_), WARP_OK);

        ASSERT_NO_FATAL_FAILURE(pack_vision_weights(*ckpt_, pinned_fused_, host_src_fused_));
        auto vram_res = CudaDeviceArena::allocate(pinned_fused_.size());
        ASSERT_TRUE(vram_res.ok()) << vram_res.error;
        vram_fused_ = std::move(*vram_res.value);
        ASSERT_EQ(vision_copy_h2d_async(
                      static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(vram_fused_.data())),
                      host_src_fused_.host_base, host_src_fused_.host_total_bytes,
                      host_src_fused_.pinned_ranges, copy_stream_),
                  WARP_OK);
        ASSERT_EQ(cudaStreamSynchronize(copy_stream_), cudaSuccess);

        vram_src_fused_ = host_src_fused_;
        vram_src_fused_.is_vram_resident = true;
        vram_src_fused_.vram_base =
            static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(vram_fused_.data()));
        vram_src_fused_.vram_total_bytes = vram_fused_.size();
        vram_src_fused_.host_base = nullptr;
        vram_src_fused_.host_total_bytes = 0U;
        vram_src_fused_.pinned_ranges.clear();
    }

    static void TearDownTestSuite() {
        vram_fused_ = CudaDeviceArena{};
        pinned_fused_ = PinnedWarpArena{};
        cublas_.reset();
        if (cublas_state_) {
            cublas_state_->reset();
            cublas_state_.reset();
        }
        cublas_ws_ = CudaDeviceArena{};
        scratch_.reset();
        reservoir_.reset();
        if (quiescer_) {
            if (copy_stream_ != nullptr) {
                (void)quiescer_->unregister_stream(reinterpret_cast<VmmStreamHandle>(copy_stream_));
            }
            if (compute_stream_ != nullptr) {
                (void)quiescer_->unregister_stream(
                    reinterpret_cast<VmmStreamHandle>(compute_stream_));
            }
            quiescer_.reset();
        }
        if (copy_stream_ != nullptr) {
            (void)cudaStreamDestroy(copy_stream_);
            copy_stream_ = nullptr;
        }
        if (compute_stream_ != nullptr) {
            (void)cudaStreamDestroy(compute_stream_);
            compute_stream_ = nullptr;
        }
        ckpt_.reset();
        golden_.reset();
    }

    static std::unique_ptr<GoldenPackage> golden_;
    static std::unique_ptr<SafetensorsCheckpoint> ckpt_;
    static cudaStream_t compute_stream_;
    static cudaStream_t copy_stream_;
    static std::unique_ptr<StreamQuiescer> quiescer_;
    static std::unique_ptr<PhysicalPageReservoir> reservoir_;
    static std::unique_ptr<ScratchArena> scratch_;
    static CudaDeviceArena cublas_ws_;
    static std::unique_ptr<CublasLtPipelineState> cublas_state_;
    static std::unique_ptr<CublasLtExecutor> cublas_;
    static PinnedWarpArena pinned_fused_;
    static VisionWeightSource host_src_fused_;
    static CudaDeviceArena vram_fused_;
    static VisionWeightSource vram_src_fused_;
    static std::atomic<size_t> last_released_pages_;
    static std::atomic<size_t> total_release_calls_;
};

std::unique_ptr<GoldenPackage> Gemma4ViTGpuTest::golden_;
std::unique_ptr<SafetensorsCheckpoint> Gemma4ViTGpuTest::ckpt_;
cudaStream_t Gemma4ViTGpuTest::compute_stream_ = nullptr;
cudaStream_t Gemma4ViTGpuTest::copy_stream_ = nullptr;
std::unique_ptr<StreamQuiescer> Gemma4ViTGpuTest::quiescer_;
std::unique_ptr<PhysicalPageReservoir> Gemma4ViTGpuTest::reservoir_;
std::unique_ptr<ScratchArena> Gemma4ViTGpuTest::scratch_;
CudaDeviceArena Gemma4ViTGpuTest::cublas_ws_;
std::unique_ptr<CublasLtPipelineState> Gemma4ViTGpuTest::cublas_state_;
std::unique_ptr<CublasLtExecutor> Gemma4ViTGpuTest::cublas_;
PinnedWarpArena Gemma4ViTGpuTest::pinned_fused_;
VisionWeightSource Gemma4ViTGpuTest::host_src_fused_;
CudaDeviceArena Gemma4ViTGpuTest::vram_fused_;
VisionWeightSource Gemma4ViTGpuTest::vram_src_fused_;
std::atomic<size_t> Gemma4ViTGpuTest::last_released_pages_{0U};
std::atomic<size_t> Gemma4ViTGpuTest::total_release_calls_{0U};

TEST_F(Gemma4ViTGpuTest, SingleImageBisectableGoldenVramAndEncoderRegion) {
    const GoldenTensorEntry* rgb_entry = golden_->find_tensor("single.rgb8");
    ASSERT_NE(rgb_entry, nullptr);
    ASSERT_EQ(rgb_entry->shape.size(), 3U);
    auto rgb_res = golden_->read_u8("single.rgb8");
    ASSERT_TRUE(rgb_res.ok()) << rgb_res.error;

    const VisionImageInput img{
        .width = static_cast<int>(rgb_entry->shape[1]),
        .height = static_cast<int>(rgb_entry->shape[0]),
        .host_rgb8 = rgb_res.value->data(),
        .rgb8_bytes = rgb_res.value->size(),
    };
    const std::array<VisionImageInput, 1U> imgs{img};

    const Gemma4ViTConfig cfg{};
    int total_patches = 0;
    int total_soft = 0;
    ASSERT_EQ(Gemma4ViT26b::validate_images(cfg, imgs, total_patches, total_soft), WARP_OK);
    ASSERT_EQ(total_patches, 2394);
    ASSERT_EQ(total_soft, 266);

    const size_t out_elems = static_cast<size_t>(total_soft) * kOutDim;
    auto out_buf_res = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
    ASSERT_TRUE(out_buf_res.ok()) << out_buf_res.error;
    auto* const d_out = static_cast<__nv_bfloat16*>(out_buf_res.value->data());

    auto run_traced = [&](const VisionWeightSource& src, std::string_view tag, double min_l26_cos,
                          double min_pool_cos, double min_vis_cos, double min_emb_cos,
                          std::vector<double>& out_embed_f64, Gemma4ViTRunStats& stats) {
        std::unordered_map<std::string, std::vector<double>> traces;
        Gemma4ViTTraceHooks hooks{};
        hooks.on_patch_embed = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            traces["single.patch_embed"] = download_to_f64(p, r, c, f32, s);
        };
        hooks.on_layer_out = [&](int l, const void* p, int r, int c, bool f32, cudaStream_t s) {
            if (l == 0 || l == 13 || l == 26) {
                traces[std::format("single.encoder.layers.{}.out", l)] =
                    download_to_f64(p, r, c, f32, s);
            }
        };
        hooks.on_pooler_out = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            traces["single.pooler_out"] = download_to_f64(p, r, c, f32, s);
        };
        hooks.on_vision_out = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            traces["single.vision_out"] = download_to_f64(p, r, c, f32, s);
        };

        fill_bf16_sentinel(d_out, out_elems, compute_stream_);
        ASSERT_EQ(Gemma4ViT26b::encode(cfg, src, imgs, d_out, *scratch_, *cublas_, *cublas_state_,
                                       compute_stream_, copy_stream_, nullptr, &hooks, &stats),
                  WARP_OK);
        ASSERT_NO_FATAL_FAILURE(
            assert_no_sentinel_and_finite(d_out, out_elems, compute_stream_, tag, out_embed_f64));

        // Note: .warp_golden/vision_vit uses HF padded eager BF16 (BF16 Q@K^T before softmax).
        // Across layers 20-26 (residual magnitude ~2460), HF's own SDPA BF16 vs eager BF16 yields
        // L26=0.99872 / emb=0.99904 and HF exact FP32 vs eager BF16 yields L26=0.99818 / emb=0.99849.
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "single.patch_embed",
                                                   traces["single.patch_embed"], 0.99999, tag));
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "single.encoder.layers.0.out",
                                                   traces["single.encoder.layers.0.out"], 0.99999,
                                                   tag));
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "single.encoder.layers.13.out",
                                                   traces["single.encoder.layers.13.out"], 0.99995,
                                                   tag));
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "single.encoder.layers.26.out",
                                                   traces["single.encoder.layers.26.out"],
                                                   min_l26_cos, tag));
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "single.pooler_out",
                                                   traces["single.pooler_out"], min_pool_cos, tag));
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "single.vision_out",
                                                   traces["single.vision_out"], min_vis_cos, tag));
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "single.embed_vision_out",
                                                   out_embed_f64, min_emb_cos, tag));
    };

    // 1. VRAM-resident baseline (BF16 residual).
    std::vector<double> vram_bf16_out;
    Gemma4ViTRunStats vram_stats{};
    ASSERT_NO_FATAL_FAILURE(run_traced(vram_src_fused_, "single_vram_bf16", 0.9980, 0.9995, 0.9985,
                                       0.9985, vram_bf16_out, vram_stats));
    EXPECT_EQ(vram_stats.encoder_borrowed_pages, 0U);
    EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U);

    // 2. EncoderRegion double-slot streaming + active-row sliced pos_emb_table.
    const size_t releases_before = total_release_calls_.load(std::memory_order_acquire);
    std::vector<double> enc_bf16_out;
    Gemma4ViTRunStats enc_stats{};
    ASSERT_NO_FATAL_FAILURE(run_traced(host_src_fused_, "single_enc_2slot", 0.9980, 0.9995, 0.9985,
                                       0.9985, enc_bf16_out, enc_stats));
    EXPECT_GT(enc_stats.encoder_borrowed_pages, 0U);
    EXPECT_LE(enc_stats.encoder_borrowed_pages, 180U);
    EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U);
    EXPECT_EQ(total_release_calls_.load(std::memory_order_acquire), releases_before + 1U);
    EXPECT_EQ(last_released_pages_.load(std::memory_order_acquire),
              enc_stats.encoder_borrowed_pages);

    // Exact parity between VRAM-resident and EncoderRegion double-slot streaming.
    const std::array<uint64_t, 2U> out_shape{static_cast<uint64_t>(total_soft),
                                             static_cast<uint64_t>(kOutDim)};
    const CompareReport parity = compare_tensors(vram_bf16_out, enc_bf16_out, out_shape);
    EXPECT_GT(parity.metrics.cosine_similarity, 0.999999);
    EXPECT_LT(parity.metrics.max_abs_err, 1.0e-5);
}

TEST_F(Gemma4ViTGpuTest, MultiImageVarlenGoldenAndEncoderRegionParity) {
    const GoldenTensorEntry* e0 = golden_->find_tensor("multi.img0.rgb8");
    const GoldenTensorEntry* e1 = golden_->find_tensor("multi.img1.rgb8");
    ASSERT_NE(e0, nullptr);
    ASSERT_NE(e1, nullptr);
    auto rgb0 = golden_->read_u8("multi.img0.rgb8");
    auto rgb1 = golden_->read_u8("multi.img1.rgb8");
    ASSERT_TRUE(rgb0.ok()) << rgb0.error;
    ASSERT_TRUE(rgb1.ok()) << rgb1.error;

    const std::array<VisionImageInput, 2U> imgs{{
        {.width = static_cast<int>(e0->shape[1]),
         .height = static_cast<int>(e0->shape[0]),
         .host_rgb8 = rgb0.value->data(),
         .rgb8_bytes = rgb0.value->size()},
        {.width = static_cast<int>(e1->shape[1]),
         .height = static_cast<int>(e1->shape[0]),
         .host_rgb8 = rgb1.value->data(),
         .rgb8_bytes = rgb1.value->size()},
    }};

    const Gemma4ViTConfig cfg{};
    int total_patches = 0;
    int total_soft = 0;
    ASSERT_EQ(Gemma4ViT26b::validate_images(cfg, imgs, total_patches, total_soft), WARP_OK);
    ASSERT_EQ(total_patches, 4662);
    ASSERT_EQ(total_soft, 518);

    const size_t out_elems = static_cast<size_t>(total_soft) * kOutDim;
    auto out_buf_res = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
    ASSERT_TRUE(out_buf_res.ok()) << out_buf_res.error;
    auto* const d_out = static_cast<__nv_bfloat16*>(out_buf_res.value->data());

    auto run_multi = [&](const VisionWeightSource& src, std::string_view tag,
                         std::vector<double>& out_f64, Gemma4ViTRunStats& stats) {
        std::unordered_map<std::string, std::vector<double>> traces;
        Gemma4ViTTraceHooks hooks{};
        hooks.on_patch_embed = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            traces["multi.patch_embed"] = download_to_f64(p, r, c, f32, s);
        };
        hooks.on_layer_out = [&](int l, const void* p, int r, int c, bool f32, cudaStream_t s) {
            if (l == 0 || l == 13 || l == 26) {
                traces[std::format("multi.encoder.layers.{}.out", l)] =
                    download_to_f64(p, r, c, f32, s);
            }
        };
        hooks.on_pooler_out = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            traces["multi.pooler_out"] = download_to_f64(p, r, c, f32, s);
        };
        hooks.on_vision_out = [&](const void* p, int r, int c, bool f32, cudaStream_t s) {
            traces["multi.vision_out"] = download_to_f64(p, r, c, f32, s);
        };

        fill_bf16_sentinel(d_out, out_elems, compute_stream_);
        ASSERT_EQ(Gemma4ViT26b::encode(cfg, src, imgs, d_out, *scratch_, *cublas_, *cublas_state_,
                                       compute_stream_, copy_stream_, nullptr, &hooks, &stats),
                  WARP_OK);
        ASSERT_NO_FATAL_FAILURE(
            assert_no_sentinel_and_finite(d_out, out_elems, compute_stream_, tag, out_f64));

        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "multi.patch_embed",
                                                   traces["multi.patch_embed"], 0.99999, tag));
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "multi.encoder.layers.0.out",
                                                   traces["multi.encoder.layers.0.out"], 0.99999,
                                                   tag));
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "multi.encoder.layers.13.out",
                                                   traces["multi.encoder.layers.13.out"], 0.99995,
                                                   tag));
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "multi.encoder.layers.26.out",
                                                   traces["multi.encoder.layers.26.out"], 0.9985,
                                                   tag));
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "multi.pooler_out",
                                                   traces["multi.pooler_out"], 0.9995, tag));
        ASSERT_NO_FATAL_FAILURE(check_golden_stage(*golden_, "multi.vision_out",
                                                   traces["multi.vision_out"], 0.9988, tag));
        ASSERT_NO_FATAL_FAILURE(
            check_golden_stage(*golden_, "multi.embed_vision_out", out_f64, 0.9988, tag));
    };

    std::vector<double> vram_out;
    Gemma4ViTRunStats vram_stats{};
    ASSERT_NO_FATAL_FAILURE(run_multi(vram_src_fused_, "multi_vram", vram_out, vram_stats));
    EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U);

    std::vector<double> enc_out;
    Gemma4ViTRunStats enc_stats{};
    ASSERT_NO_FATAL_FAILURE(run_multi(host_src_fused_, "multi_enc_2slot", enc_out, enc_stats));
    EXPECT_GT(enc_stats.encoder_borrowed_pages, 0U);
    EXPECT_LE(enc_stats.encoder_borrowed_pages, 180U);
    EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U);

    const std::array<uint64_t, 2U> out_shape{static_cast<uint64_t>(total_soft),
                                             static_cast<uint64_t>(kOutDim)};
    const CompareReport parity = compare_tensors(vram_out, enc_out, out_shape);
    EXPECT_GT(parity.metrics.cosine_similarity, 0.999999);
    EXPECT_LT(parity.metrics.max_abs_err, 1.0e-5);
}

TEST_F(Gemma4ViTGpuTest, FastPathVramEncoderParityAndFallback) {
    const GoldenTensorEntry* rgb_entry = golden_->find_tensor("single.rgb8");
    ASSERT_NE(rgb_entry, nullptr);
    auto rgb_res = golden_->read_u8("single.rgb8");
    ASSERT_TRUE(rgb_res.ok()) << rgb_res.error;

    const std::array<VisionImageInput, 1U> imgs{{
        {.width = static_cast<int>(rgb_entry->shape[1]),
         .height = static_cast<int>(rgb_entry->shape[0]),
         .host_rgb8 = rgb_res.value->data(),
         .rgb8_bytes = rgb_res.value->size()},
    }};
    const Gemma4ViTConfig cfg{};
    constexpr int kSoft = 266;
    const size_t out_elems = static_cast<size_t>(kSoft) * kOutDim;
    const std::array<uint64_t, 2U> out_shape{static_cast<uint64_t>(kSoft),
                                             static_cast<uint64_t>(kOutDim)};

    auto out_buf_res = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
    ASSERT_TRUE(out_buf_res.ok()) << out_buf_res.error;
    auto* const d_out = static_cast<__nv_bfloat16*>(out_buf_res.value->data());

    // Reference: VRAM-resident fused fast path (no trace hooks -> exercises fused pool+std+norm!).
    cudaEvent_t dma_ev = nullptr;
    ASSERT_EQ(cudaEventCreateWithFlags(&dma_ev, cudaEventDisableTiming), cudaSuccess);
    std::vector<double> ref_out;
    fill_bf16_sentinel(d_out, out_elems, compute_stream_);
    ASSERT_EQ(Gemma4ViT26b::encode(cfg, vram_src_fused_, imgs, d_out, *scratch_, *cublas_,
                                   *cublas_state_, compute_stream_, copy_stream_, dma_ev),
              WARP_OK);
    ASSERT_EQ(cudaEventSynchronize(dma_ev), cudaSuccess);
    ASSERT_EQ(cudaEventDestroy(dma_ev), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_finite(d_out, out_elems, compute_stream_,
                                                          "ref_vram_fused", ref_out));
    ASSERT_NO_FATAL_FAILURE(
        check_golden_stage(*golden_, "single.embed_vision_out", ref_out, 0.9985, "ref_vram_fused"));

    auto verify_variant = [&](const VisionWeightSource& src, std::string_view tag,
                              double min_parity_cos, Gemma4ViTRunStats& stats) {
        std::vector<double> got;
        fill_bf16_sentinel(d_out, out_elems, compute_stream_);
        ASSERT_EQ(Gemma4ViT26b::encode(cfg, src, imgs, d_out, *scratch_, *cublas_, *cublas_state_,
                                       compute_stream_, copy_stream_, nullptr, nullptr, &stats),
                  WARP_OK);
        ASSERT_NO_FATAL_FAILURE(
            assert_no_sentinel_and_finite(d_out, out_elems, compute_stream_, tag, got));
        EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U) << tag;
        const CompareReport rep = compare_tensors(ref_out, got, out_shape);
        EXPECT_GT(rep.metrics.cosine_similarity, min_parity_cos) << tag;
    };

    // EncoderRegion 2-slot streaming + active-row sliced pos_emb_table fast path.
    Gemma4ViTRunStats s_enc{};
    ASSERT_NO_FATAL_FAILURE(verify_variant(host_src_fused_, "enc_2slot_sliced", 0.999999, s_enc));
    EXPECT_GT(s_enc.encoder_borrowed_pages, 0U);
    EXPECT_LE(s_enc.encoder_borrowed_pages, 180U);

    // VRAM-mode activation-only EncoderRegion fallback when VA_Scratch transient slab is occupied.
    {
        const ScratchMark mark = scratch_->mark();
        const uint64_t fill_bytes = scratch_->remaining_bytes() - (4ULL * 1024ULL * 1024ULL);
        ASSERT_TRUE(scratch_->alloc(fill_bytes, kVisionAlignBytes).ok());
        Gemma4ViTRunStats s_vram_borrow{};
        ASSERT_NO_FATAL_FAILURE(
            verify_variant(vram_src_fused_, "vram_act_encoder_fallback", 0.999999, s_vram_borrow));
        EXPECT_GT(s_vram_borrow.encoder_borrowed_pages, 0U);
        EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U);
        ASSERT_EQ(scratch_->reset(mark), WARP_OK);
    }
}

TEST_F(Gemma4ViTGpuTest, NegativeRedControlsAndZeroPageLeak) {
    const GoldenTensorEntry* rgb_entry = golden_->find_tensor("single.rgb8");
    ASSERT_NE(rgb_entry, nullptr);
    auto rgb_res = golden_->read_u8("single.rgb8");
    ASSERT_TRUE(rgb_res.ok()) << rgb_res.error;

    const Gemma4ViTConfig cfg{};
    constexpr int kSoft = 266;
    const size_t out_elems = static_cast<size_t>(kSoft) * kOutDim;
    auto out_buf_res = CudaDeviceArena::allocate((out_elems * sizeof(__nv_bfloat16)) + 256U);
    ASSERT_TRUE(out_buf_res.ok()) << out_buf_res.error;
    auto* const d_out = static_cast<__nv_bfloat16*>(out_buf_res.value->data());

    fill_bf16_sentinel(d_out, out_elems, compute_stream_);
    ASSERT_EQ(cudaStreamSynchronize(compute_stream_), cudaSuccess);

    const size_t releases_before = total_release_calls_.load(std::memory_order_acquire);

    // 1. Empty images.
    EXPECT_EQ(Gemma4ViT26b::encode(cfg, host_src_fused_, {}, d_out, *scratch_, *cublas_,
                                   *cublas_state_, compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    // 2. Width not a multiple of 48.
    std::vector<uint8_t> dummy_rgb(910U * 672U * 3U, 128U);
    const std::array<VisionImageInput, 1U> bad_mult{{
        {.width = 910,
         .height = 672,
         .host_rgb8 = dummy_rgb.data(),
         .rgb8_bytes = dummy_rgb.size()},
    }};
    EXPECT_EQ(Gemma4ViT26b::encode(cfg, host_src_fused_, bad_mult, d_out, *scratch_, *cublas_,
                                   *cublas_state_, compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    // 3. Soft tokens > max_soft_tokens (960x720 -> 20*15 = 300 > 280).
    std::vector<uint8_t> big_rgb(960U * 720U * 3U, 128U);
    const std::array<VisionImageInput, 1U> bad_cap{{
        {.width = 960, .height = 720, .host_rgb8 = big_rgb.data(), .rgb8_bytes = big_rgb.size()},
    }};
    EXPECT_EQ(Gemma4ViT26b::encode(cfg, host_src_fused_, bad_cap, d_out, *scratch_, *cublas_,
                                   *cublas_state_, compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    // 4. Byte count mismatch and null host_rgb8.
    const std::array<VisionImageInput, 1U> bad_len{{
        {.width = 912,
         .height = 672,
         .host_rgb8 = rgb_res.value->data(),
         .rgb8_bytes = rgb_res.value->size() - 3U},
    }};
    EXPECT_EQ(Gemma4ViT26b::encode(cfg, host_src_fused_, bad_len, d_out, *scratch_, *cublas_,
                                   *cublas_state_, compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    const std::array<VisionImageInput, 1U> bad_null{{
        {.width = 912, .height = 672, .host_rgb8 = nullptr, .rgb8_bytes = rgb_res.value->size()},
    }};
    EXPECT_EQ(Gemma4ViT26b::encode(cfg, host_src_fused_, bad_null, d_out, *scratch_, *cublas_,
                                   *cublas_state_, compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    // 5. Misaligned d_out_embeds (not 256 B-aligned).
    const std::array<VisionImageInput, 1U> valid_imgs{{
        {.width = static_cast<int>(rgb_entry->shape[1]),
         .height = static_cast<int>(rgb_entry->shape[0]),
         .host_rgb8 = rgb_res.value->data(),
         .rgb8_bytes = rgb_res.value->size()},
    }};
    EXPECT_EQ(Gemma4ViT26b::encode(cfg, host_src_fused_, valid_imgs, d_out + 1, *scratch_, *cublas_,
                                   *cublas_state_, compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    // Zero EncoderRegion pages borrowed/leaked and sentinel output completely untouched.
    EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U);
    EXPECT_EQ(total_release_calls_.load(std::memory_order_acquire), releases_before);
    std::vector<__nv_bfloat16> check_sentinel(out_elems);
    ASSERT_EQ(cudaMemcpy(check_sentinel.data(), d_out, out_elems * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (const __nv_bfloat16 v : check_sentinel) {
        ASSERT_EQ(bf16_to_u16(v), kSentinelBf16Bits);
    }

    // 6. Positive numerical red-control: bit-inverted image must fail golden similarity decisively.
    std::vector<uint8_t> inverted_rgb = *rgb_res.value;
    for (uint8_t& b : inverted_rgb) {
        b = static_cast<uint8_t>(255U - b);
    }
    const std::array<VisionImageInput, 1U> inv_imgs{{
        {.width = static_cast<int>(rgb_entry->shape[1]),
         .height = static_cast<int>(rgb_entry->shape[0]),
         .host_rgb8 = inverted_rgb.data(),
         .rgb8_bytes = inverted_rgb.size()},
    }};
    ASSERT_EQ(Gemma4ViT26b::encode(cfg, vram_src_fused_, inv_imgs, d_out, *scratch_, *cublas_,
                                   *cublas_state_, compute_stream_, copy_stream_),
              WARP_OK);
    std::vector<double> inv_out;
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_finite(d_out, out_elems, compute_stream_,
                                                          "red_control_inv", inv_out));
    auto ref_res = golden_->read_f64("single.embed_vision_out");
    ASSERT_TRUE(ref_res.ok()) << ref_res.error;
    const std::array<uint64_t, 2U> out_shape{static_cast<uint64_t>(kSoft),
                                             static_cast<uint64_t>(kOutDim)};
    const CompareReport bad_rep = compare_tensors(*ref_res.value, inv_out, out_shape);
    EXPECT_LT(bad_rep.metrics.cosine_similarity, 0.95)
        << "Red-control failed: inverted image still matched golden reference";
}

} // namespace
} // namespace warp::encoders::gemma4_vit
