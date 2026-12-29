#include "golden.hpp"
#include "qwen_vit/qwen_vit.hpp"
#include "warp/attn/attn_nonpaged.hpp"
#include "warp/attn/attn_types.hpp"
#include "warp/checked_math.hpp"
#include "warp/cublaslt_executor.hpp"
#include "warp/safetensors.hpp"
#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_format.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace warp::encoders::qwen_vit {
namespace {

constexpr uint16_t kSentinelBf16Bits = 0x7F7FU;
constexpr size_t kCublasWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;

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
    (void)checked_align_up_pow2(bytes, kQwenVisionAlignBytes, out);
    return out;
}

[[nodiscard]] std::filesystem::path qwen_vit_golden_dir() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "phase22" / "qwen4_vit";
}

[[nodiscard]] std::filesystem::path qwen4_warp_path() {
    return std::filesystem::path(WARP_SOURCE_DIR) / ".warp_golden" / "qwen4:35b-a3b.warp";
}

[[nodiscard]] std::filesystem::path resolve_qwen4_hf_snapshot() {
    const char* home = std::getenv("HOME");
    if (home == nullptr) {
        return {};
    }
    const std::filesystem::path snapshots = std::filesystem::path(home) / ".cache" / "huggingface" /
                                            "hub" / "models--Qwen--Qwen4-35B-A3B" / "snapshots";
    if (!std::filesystem::is_directory(snapshots)) {
        return {};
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

void assert_no_sentinel_and_download(const __nv_bfloat16* d_ptr, size_t count, cudaStream_t stream,
                                     std::string_view label, std::vector<double>& out_f64,
                                     std::vector<uint16_t>* out_bits = nullptr) {
    std::vector<__nv_bfloat16> host(count);
    ASSERT_EQ(cudaMemcpyAsync(host.data(), d_ptr, count * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    out_f64.resize(count);
    if (out_bits != nullptr) {
        out_bits->resize(count);
    }
    for (size_t i = 0U; i < count; ++i) {
        const uint16_t bits = bf16_to_u16(host[i]);
        ASSERT_NE(bits, kSentinelBf16Bits) << label << ": untouched sentinel at idx " << i;
        const float v = __bfloat162float(host[i]);
        ASSERT_TRUE(std::isfinite(v)) << label << ": non-finite value at idx " << i;
        out_f64[i] = static_cast<double>(v);
        if (out_bits != nullptr) {
            (*out_bits)[i] = bits;
        }
    }
}

void check_golden(const GoldenPackage& pkg, std::string_view name, std::span<const double> got,
                  double min_cosine, double max_abs, std::string_view tag) {
    const GoldenTensorEntry* entry = pkg.find_tensor(name);
    ASSERT_NE(entry, nullptr) << "missing golden tensor " << name;
    auto ref_res = pkg.read_f64(name);
    ASSERT_TRUE(ref_res.ok()) << ref_res.error;
    const Tolerances tol{
        .max_abs_err = max_abs,
        .max_rel_l2_err = 1.0e9,
        .min_cosine_similarity = min_cosine,
    };
    const CompareReport rep = compare_tensors(*ref_res.value, got, entry->shape, tol);
    std::cout << std::format("[{}] {:34s} cosine={:.7f} max_abs={:.6e} rel_l2={:.6e}\n", tag, name,
                             rep.metrics.cosine_similarity, rep.metrics.max_abs_err,
                             rep.metrics.rel_l2_err);
    EXPECT_TRUE(rep.passed) << tag << " " << name << ": " << rep.error;
}

template <typename Reader>
void copy_bf16_tensor(const Reader& reader, std::string_view name, std::byte* dst,
                      size_t expected_bytes) {
    auto bytes_res = reader.tensor_bytes(name);
    ASSERT_TRUE(bytes_res.ok()) << "missing tensor " << name << ": " << bytes_res.error;
    ASSERT_EQ(bytes_res.value->size(), expected_bytes) << "size mismatch for " << name;
    std::memcpy(dst, bytes_res.value->data(), expected_bytes);
}

struct PackedQwenWeights {
    QwenViTConfig cfg{};
    PinnedWarpArena pinned;
    PinnedWarpArena pinned_folded;
    CudaDeviceArena vram;
    CudaDeviceArena vram_folded;
    QwenViTWeightSource host_src{};
    QwenViTWeightSource vram_src{};
};

void finalize_packed_weights(PackedQwenWeights& out, cudaStream_t copy_stream) {
    // Pin in multiple 2 MiB-aligned slices so slice-aware qwen_copy_h2d_async is exercised across
    // slice edges while satisfying CudaPinned::pin_range's kHugePageAlign2M alignment contract.
    constexpr size_t kAlign2M = static_cast<size_t>(kHugePageAlign2M);
    const size_t mapped = out.pinned.mapped_size();
    const size_t slice_bytes =
        (mapped > PinnedWarpLoader::kRegisterSliceBytes) ? PinnedWarpLoader::kRegisterSliceBytes
                                                         : std::max<size_t>(kAlign2M, mapped / 2U);
    const size_t step = ((slice_bytes + kAlign2M - 1U) / kAlign2M) * kAlign2M;
    for (size_t off = 0U; off < mapped; off += step) {
        const size_t len = std::min(step, mapped - off);
        auto pin_res = out.pinned.pin_range(off, len, HostRegisterMode::Portable);
        ASSERT_TRUE(pin_res.ok()) << pin_res.error;
    }

    out.host_src.is_vram_resident = false;
    out.host_src.host_base = out.pinned.data();
    out.host_src.host_total_bytes = out.pinned.size();
    out.host_src.pinned_ranges.clear();
    for (const auto r : out.pinned.registered_ranges()) {
        out.host_src.pinned_ranges.push_back({.base = r.data(), .size = r.size()});
    }

    // Pre-fold Conv3d -> HWC [hidden, 3 * P * P] on host into pinned_folded.
    const size_t folded_bytes = static_cast<size_t>(out.cfg.hidden_size) * 3U *
                                static_cast<size_t>(out.cfg.patch_size) *
                                static_cast<size_t>(out.cfg.patch_size) * sizeof(__nv_bfloat16);
    auto pf_res = PinnedWarpArena::allocate_unregistered(folded_bytes);
    ASSERT_TRUE(pf_res.ok()) << pf_res.error;
    out.pinned_folded = std::move(*pf_res.value);
    ASSERT_EQ(fold_qwen_patch_embed_weight_host(
                  out.cfg.hidden_size, out.cfg.temporal_patch_size, out.cfg.patch_size,
                  reinterpret_cast<const __nv_bfloat16*>(
                      out.host_src.host_base + out.host_src.non_layer.patch_embed_proj_w),
                  reinterpret_cast<__nv_bfloat16*>(out.pinned_folded.data())),
              WARP_OK);
    ASSERT_TRUE(out.pinned_folded.register_with_cuda(HostRegisterMode::Portable).ok());
    out.host_src.folded_patch_embed_host =
        reinterpret_cast<const __nv_bfloat16*>(out.pinned_folded.data());
    out.host_src.folded_patch_embed_host_ranges.clear();
    for (const auto r : out.pinned_folded.registered_ranges()) {
        out.host_src.folded_patch_embed_host_ranges.push_back({.base = r.data(), .size = r.size()});
    }

    // Upload full VRAM copy + folded VRAM copy.
    auto vram_res = CudaDeviceArena::allocate(out.pinned.size());
    ASSERT_TRUE(vram_res.ok()) << vram_res.error;
    out.vram = std::move(*vram_res.value);
    ASSERT_EQ(
        qwen_copy_h2d_async(static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(out.vram.data())),
                            out.host_src.host_base, out.host_src.host_total_bytes,
                            out.host_src.pinned_ranges, copy_stream),
        WARP_OK);

    auto vf_res = CudaDeviceArena::allocate(folded_bytes);
    ASSERT_TRUE(vf_res.ok()) << vf_res.error;
    out.vram_folded = std::move(*vf_res.value);
    ASSERT_EQ(qwen_copy_h2d_async(
                  static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(out.vram_folded.data())),
                  out.pinned_folded.data(), folded_bytes,
                  out.host_src.folded_patch_embed_host_ranges, copy_stream),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(copy_stream), cudaSuccess);

    out.vram_src = out.host_src;
    out.vram_src.is_vram_resident = true;
    out.vram_src.vram_base = static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(out.vram.data()));
    out.vram_src.vram_total_bytes = out.vram.size();
    out.vram_src.host_base = nullptr;
    out.vram_src.host_total_bytes = 0U;
    out.vram_src.pinned_ranges.clear();
    out.vram_src.folded_patch_embed_host = nullptr;
    out.vram_src.folded_patch_embed_host_ranges.clear();
    out.vram_src.folded_patch_embed_vram =
        reinterpret_cast<const __nv_bfloat16*>(out.vram_folded.data());
}

template <typename Reader>
void pack_qwen_weights_from_reader(const Reader& reader, std::string_view prefix,
                                   const QwenViTConfig& cfg, PackedQwenWeights& out,
                                   cudaStream_t copy_stream) {
    out.cfg = cfg;
    const size_t e = cfg.hidden_size;
    const size_t ffn = cfg.intermediate_size;
    const size_t out_d = cfg.out_hidden_size;
    const size_t ps = cfg.patch_size;
    const size_t merge = cfg.spatial_merge_size;
    const size_t t_dim = cfg.temporal_patch_size;
    const size_t pos_n = cfg.num_position_embeddings;
    const size_t bf16 = sizeof(__nv_bfloat16);
    const size_t merged_dim = e * merge * merge;

    const size_t patch_w_bytes = e * 3U * t_dim * ps * ps * bf16;
    const size_t pos_w_bytes = pos_n * e * bf16;
    const size_t e_bytes = e * bf16;
    const size_t ffn_bytes = ffn * bf16;
    const size_t ee_bytes = e * e * bf16;
    const size_t ffn_e_bytes = ffn * e * bf16;
    const size_t m_fc1_w_bytes = merged_dim * merged_dim * bf16;
    const size_t m_fc1_b_bytes = merged_dim * bf16;
    const size_t m_fc2_w_bytes = out_d * merged_dim * bf16;
    const size_t m_fc2_b_bytes = out_d * bf16;

    QwenViTBlockOffsets bo{};
    size_t lcur = 0U;
    auto push_l = [&](size_t bytes) noexcept -> size_t {
        const size_t off = lcur;
        lcur += align256(bytes);
        return off;
    };
    bo.norm1_w = push_l(e_bytes);
    bo.norm1_b = push_l(e_bytes);
    bo.qkv_w = push_l(3U * ee_bytes);
    bo.qkv_b = push_l(3U * e_bytes);
    bo.proj_w = push_l(ee_bytes);
    bo.proj_b = push_l(e_bytes);
    bo.norm2_w = push_l(e_bytes);
    bo.norm2_b = push_l(e_bytes);
    bo.mlp_fc1_w = push_l(ffn_e_bytes);
    bo.mlp_fc1_b = push_l(ffn_bytes);
    bo.mlp_fc2_w = push_l(ffn_e_bytes);
    bo.mlp_fc2_b = push_l(e_bytes);
    const size_t layer_blob_bytes = align256(lcur);

    QwenViTMergerOffsets mo{};
    size_t mcur = 0U;
    auto push_m = [&](size_t bytes) noexcept -> size_t {
        const size_t off = mcur;
        mcur += align256(bytes);
        return off;
    };
    mo.norm_w = push_m(e_bytes);
    mo.norm_b = push_m(e_bytes);
    mo.fc1_w = push_m(m_fc1_w_bytes);
    mo.fc1_b = push_m(m_fc1_b_bytes);
    mo.fc2_w = push_m(m_fc2_w_bytes);
    mo.fc2_b = push_m(m_fc2_b_bytes);
    const size_t merger_blob_bytes = align256(mcur);

    QwenViTNonLayerOffsets nlo{};
    size_t gcur = 0U;
    auto push_g = [&](size_t bytes) noexcept -> size_t {
        const size_t off = gcur;
        gcur += align256(bytes);
        return off;
    };
    nlo.patch_embed_proj_w = push_g(patch_w_bytes);
    nlo.patch_embed_proj_w_bytes = patch_w_bytes;
    nlo.patch_embed_proj_b = push_g(e_bytes);
    nlo.pos_embed_w = push_g(pos_w_bytes);
    nlo.pos_embed_w_bytes = pos_w_bytes;

    std::vector<QwenEncoderLayerBlob> blobs;
    blobs.reserve(cfg.num_layers);
    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        blobs.push_back({.byte_offset = push_g(layer_blob_bytes), .byte_size = layer_blob_bytes});
    }
    const size_t merger_off = push_g(merger_blob_bytes);
    const size_t total_bytes = gcur;

    auto pinned_res = PinnedWarpArena::allocate_unregistered(total_bytes);
    ASSERT_TRUE(pinned_res.ok()) << pinned_res.error;
    out.pinned = std::move(*pinned_res.value);
    std::memset(out.pinned.data(), 0, out.pinned.size());

    std::byte* const base = out.pinned.data();
    const std::string pfx(prefix);
    ASSERT_NO_FATAL_FAILURE(
        copy_bf16_tensor(reader, pfx + "patch_embed.proj.weight",
                         base + nlo.patch_embed_proj_w, patch_w_bytes));
    ASSERT_NO_FATAL_FAILURE(copy_bf16_tensor(reader, pfx + "patch_embed.proj.bias",
                                             base + nlo.patch_embed_proj_b, e_bytes));
    ASSERT_NO_FATAL_FAILURE(
        copy_bf16_tensor(reader, pfx + "pos_embed.weight", base + nlo.pos_embed_w, pos_w_bytes));

    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        std::byte* const lb = base + blobs[static_cast<size_t>(l)].byte_offset;
        const std::string lp = std::format("{}blocks.{}.", pfx, l);
        ASSERT_NO_FATAL_FAILURE(copy_bf16_tensor(reader, lp + "norm1.weight", lb + bo.norm1_w, e_bytes));
        ASSERT_NO_FATAL_FAILURE(copy_bf16_tensor(reader, lp + "norm1.bias", lb + bo.norm1_b, e_bytes));
        ASSERT_NO_FATAL_FAILURE(
            copy_bf16_tensor(reader, lp + "attn.qkv.weight", lb + bo.qkv_w, 3U * ee_bytes));
        ASSERT_NO_FATAL_FAILURE(
            copy_bf16_tensor(reader, lp + "attn.qkv.bias", lb + bo.qkv_b, 3U * e_bytes));
        ASSERT_NO_FATAL_FAILURE(
            copy_bf16_tensor(reader, lp + "attn.proj.weight", lb + bo.proj_w, ee_bytes));
        ASSERT_NO_FATAL_FAILURE(
            copy_bf16_tensor(reader, lp + "attn.proj.bias", lb + bo.proj_b, e_bytes));
        ASSERT_NO_FATAL_FAILURE(copy_bf16_tensor(reader, lp + "norm2.weight", lb + bo.norm2_w, e_bytes));
        ASSERT_NO_FATAL_FAILURE(copy_bf16_tensor(reader, lp + "norm2.bias", lb + bo.norm2_b, e_bytes));
        ASSERT_NO_FATAL_FAILURE(
            copy_bf16_tensor(reader, lp + "mlp.linear_fc1.weight", lb + bo.mlp_fc1_w, ffn_e_bytes));
        ASSERT_NO_FATAL_FAILURE(
            copy_bf16_tensor(reader, lp + "mlp.linear_fc1.bias", lb + bo.mlp_fc1_b, ffn_bytes));
        ASSERT_NO_FATAL_FAILURE(
            copy_bf16_tensor(reader, lp + "mlp.linear_fc2.weight", lb + bo.mlp_fc2_w, ffn_e_bytes));
        ASSERT_NO_FATAL_FAILURE(
            copy_bf16_tensor(reader, lp + "mlp.linear_fc2.bias", lb + bo.mlp_fc2_b, e_bytes));
    }

    std::byte* const mb = base + merger_off;
    const std::string mp = pfx + "merger.";
    ASSERT_NO_FATAL_FAILURE(copy_bf16_tensor(reader, mp + "norm.weight", mb + mo.norm_w, e_bytes));
    ASSERT_NO_FATAL_FAILURE(copy_bf16_tensor(reader, mp + "norm.bias", mb + mo.norm_b, e_bytes));
    ASSERT_NO_FATAL_FAILURE(
        copy_bf16_tensor(reader, mp + "linear_fc1.weight", mb + mo.fc1_w, m_fc1_w_bytes));
    ASSERT_NO_FATAL_FAILURE(
        copy_bf16_tensor(reader, mp + "linear_fc1.bias", mb + mo.fc1_b, m_fc1_b_bytes));
    ASSERT_NO_FATAL_FAILURE(
        copy_bf16_tensor(reader, mp + "linear_fc2.weight", mb + mo.fc2_w, m_fc2_w_bytes));
    ASSERT_NO_FATAL_FAILURE(
        copy_bf16_tensor(reader, mp + "linear_fc2.bias", mb + mo.fc2_b, m_fc2_b_bytes));

    out.host_src = QwenViTWeightSource{};
    out.host_src.non_layer = nlo;
    out.host_src.block_offsets = bo;
    out.host_src.layers = std::move(blobs);
    out.host_src.merger_offset = merger_off;
    out.host_src.merger_bytes = merger_blob_bytes;
    out.host_src.merger_offsets = mo;

    ASSERT_NO_FATAL_FAILURE(finalize_packed_weights(out, copy_stream));
}

void load_real_qwen_weights_from_warp(const std::filesystem::path& warp_path,
                                      PackedQwenWeights& out, cudaStream_t copy_stream) {
    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;
    const WarpFile& wf = *wf_res.value;

    const SectionEntry* vis_sec = wf.find_section(kSectionVision);
    ASSERT_NE(vis_sec, nullptr) << "qwen4 .warp missing vision section";

    auto meta_res = wf.read_section_text("meta");
    ASSERT_TRUE(meta_res.ok()) << meta_res.error;
    const nlohmann::json meta = nlohmann::json::parse(*meta_res.value, nullptr, false);
    ASSERT_FALSE(meta.is_discarded());
    ASSERT_TRUE(meta.contains("vision_config"));
    const nlohmann::json& vc = meta["vision_config"];
    ASSERT_EQ(vc.at("vision_arch").get<std::string>(), "qwen_vit");

    QwenViTConfig cfg{};
    cfg.num_layers = vc.at("num_layers").get<uint32_t>();
    cfg.hidden_size = vc.at("hidden_size").get<uint32_t>();
    cfg.num_heads = vc.at("num_heads").get<uint32_t>();
    cfg.head_dim = vc.at("head_dim").get<uint32_t>();
    cfg.padded_head_dim = static_cast<uint32_t>(round_up_u64(cfg.head_dim, 16ULL));
    cfg.intermediate_size = vc.at("intermediate_size").get<uint32_t>();
    cfg.out_hidden_size = vc.at("out_hidden_size").get<uint32_t>();
    cfg.patch_size = vc.at("patch_size").get<uint32_t>();
    cfg.spatial_merge_size = vc.at("spatial_merge_size").get<uint32_t>();
    cfg.temporal_patch_size = vc.at("temporal_patch_size").get<uint32_t>();
    cfg.num_position_embeddings = vc.at("num_position_embeddings").get<uint32_t>();
    cfg.rope_theta = static_cast<float>(vc.at("rope_theta").get<double>());
    cfg.non_layer_bytes = vc.at("non_layer_bytes").get<uint64_t>();
    cfg.max_layer_bytes = vc.at("max_layer_bytes").get<uint64_t>();
    cfg.merger_offset = vc.at("merger_offset").get<uint64_t>();
    cfg.merger_bytes = vc.at("merger_bytes").get<uint64_t>();
    cfg.layer_offsets = vc.at("layer_offsets").get<std::vector<uint64_t>>();
    cfg.layer_sizes = vc.at("layer_sizes").get<std::vector<uint64_t>>();
    cfg.encoder_borrow_pages = vc.at("encoder_borrow_pages").get<uint32_t>();
    out.cfg = cfg;

    auto idx_res = wf.load_tensor_index();
    ASSERT_TRUE(idx_res.ok()) << idx_res.error;
    const WarpTensorIndex& idx = *idx_res.value;

    PinnedLoadOptions pin_opts{};
    pin_opts.register_mode = HostRegisterMode::Portable;
    auto pinned_res = PinnedWarpLoader::load_section(wf, kSectionVision, pin_opts);
    ASSERT_TRUE(pinned_res.ok()) << pinned_res.error;
    out.pinned = std::move(*pinned_res.value);

    auto req = [&](std::string_view name) -> const WarpTensorDesc* {
        const WarpTensorDesc* d = idx.find(name);
        EXPECT_NE(d, nullptr) << "missing vision tensor " << name;
        return d;
    };

    const WarpTensorDesc* pe_w = req("model.visual.patch_embed.proj.weight");
    const WarpTensorDesc* pe_b = req("model.visual.patch_embed.proj.bias");
    const WarpTensorDesc* pos_w = req("model.visual.pos_embed.weight");
    ASSERT_NE(pe_w, nullptr);
    ASSERT_NE(pe_b, nullptr);
    ASSERT_NE(pos_w, nullptr);

    QwenViTWeightSource src{};
    src.is_vram_resident = false;
    src.host_base = out.pinned.data();
    src.host_total_bytes = out.pinned.size();
    for (const auto r : out.pinned.registered_ranges()) {
        src.pinned_ranges.push_back({.base = r.data(), .size = r.size()});
    }
    src.non_layer = QwenViTNonLayerOffsets{
        .patch_embed_proj_w = static_cast<size_t>(pe_w->data_offset),
        .patch_embed_proj_w_bytes = static_cast<size_t>(pe_w->data_size),
        .patch_embed_proj_b = static_cast<size_t>(pe_b->data_offset),
        .pos_embed_w = static_cast<size_t>(pos_w->data_offset),
        .pos_embed_w_bytes = static_cast<size_t>(pos_w->data_size),
    };

    src.layers.reserve(cfg.num_layers);
    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        const uint64_t lo = cfg.layer_offsets[static_cast<size_t>(l)];
        const uint64_t ls = cfg.layer_sizes[static_cast<size_t>(l)];
        src.layers.push_back({.byte_offset = static_cast<size_t>(lo),
                              .byte_size = static_cast<size_t>(ls)});
        const std::string p = std::format("model.visual.blocks.{}.", l);
        auto rel = [&](std::string_view suffix, size_t& field) {
            const WarpTensorDesc* d = req(p + std::string(suffix));
            ASSERT_NE(d, nullptr);
            const auto r = static_cast<size_t>(d->data_offset - lo);
            if (l == 0U) {
                field = r;
            } else {
                ASSERT_EQ(field, r);
            }
        };
        auto& bo = src.block_offsets;
        ASSERT_NO_FATAL_FAILURE(rel("norm1.weight", bo.norm1_w));
        ASSERT_NO_FATAL_FAILURE(rel("norm1.bias", bo.norm1_b));
        ASSERT_NO_FATAL_FAILURE(rel("attn.qkv.weight", bo.qkv_w));
        ASSERT_NO_FATAL_FAILURE(rel("attn.qkv.bias", bo.qkv_b));
        ASSERT_NO_FATAL_FAILURE(rel("attn.proj.weight", bo.proj_w));
        ASSERT_NO_FATAL_FAILURE(rel("attn.proj.bias", bo.proj_b));
        ASSERT_NO_FATAL_FAILURE(rel("norm2.weight", bo.norm2_w));
        ASSERT_NO_FATAL_FAILURE(rel("norm2.bias", bo.norm2_b));
        ASSERT_NO_FATAL_FAILURE(rel("mlp.linear_fc1.weight", bo.mlp_fc1_w));
        ASSERT_NO_FATAL_FAILURE(rel("mlp.linear_fc1.bias", bo.mlp_fc1_b));
        ASSERT_NO_FATAL_FAILURE(rel("mlp.linear_fc2.weight", bo.mlp_fc2_w));
        ASSERT_NO_FATAL_FAILURE(rel("mlp.linear_fc2.bias", bo.mlp_fc2_b));
    }

    src.merger_offset = static_cast<size_t>(cfg.merger_offset);
    src.merger_bytes = static_cast<size_t>(cfg.merger_bytes);
    auto mrel = [&](std::string_view suffix, size_t& field) {
        const WarpTensorDesc* d = req("model.visual.merger." + std::string(suffix));
        ASSERT_NE(d, nullptr);
        field = static_cast<size_t>(d->data_offset - cfg.merger_offset);
    };
    ASSERT_NO_FATAL_FAILURE(mrel("norm.weight", src.merger_offsets.norm_w));
    ASSERT_NO_FATAL_FAILURE(mrel("norm.bias", src.merger_offsets.norm_b));
    ASSERT_NO_FATAL_FAILURE(mrel("linear_fc1.weight", src.merger_offsets.fc1_w));
    ASSERT_NO_FATAL_FAILURE(mrel("linear_fc1.bias", src.merger_offsets.fc1_b));
    ASSERT_NO_FATAL_FAILURE(mrel("linear_fc2.weight", src.merger_offsets.fc2_w));
    ASSERT_NO_FATAL_FAILURE(mrel("linear_fc2.bias", src.merger_offsets.fc2_b));

    const size_t folded_bytes = static_cast<size_t>(cfg.hidden_size) * 3U *
                                static_cast<size_t>(cfg.patch_size) *
                                static_cast<size_t>(cfg.patch_size) * sizeof(__nv_bfloat16);
    auto pf_res = PinnedWarpArena::allocate_unregistered(folded_bytes);
    ASSERT_TRUE(pf_res.ok()) << pf_res.error;
    out.pinned_folded = std::move(*pf_res.value);
    ASSERT_EQ(fold_qwen_patch_embed_weight_host(
                  cfg.hidden_size, cfg.temporal_patch_size, cfg.patch_size,
                  reinterpret_cast<const __nv_bfloat16*>(
                      src.host_base + src.non_layer.patch_embed_proj_w),
                  reinterpret_cast<__nv_bfloat16*>(out.pinned_folded.data())),
              WARP_OK);
    ASSERT_TRUE(out.pinned_folded.register_with_cuda(HostRegisterMode::Portable).ok());
    src.folded_patch_embed_host = reinterpret_cast<const __nv_bfloat16*>(out.pinned_folded.data());
    for (const auto r : out.pinned_folded.registered_ranges()) {
        src.folded_patch_embed_host_ranges.push_back({.base = r.data(), .size = r.size()});
    }

    auto vram_res = CudaDeviceArena::allocate(out.pinned.size());
    ASSERT_TRUE(vram_res.ok()) << vram_res.error;
    out.vram = std::move(*vram_res.value);
    ASSERT_EQ(qwen_copy_h2d_async(
                  static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(out.vram.data())),
                  src.host_base, src.host_total_bytes, src.pinned_ranges, copy_stream),
              WARP_OK);

    auto vf_res = CudaDeviceArena::allocate(folded_bytes);
    ASSERT_TRUE(vf_res.ok()) << vf_res.error;
    out.vram_folded = std::move(*vf_res.value);
    ASSERT_EQ(qwen_copy_h2d_async(
                  static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(out.vram_folded.data())),
                  out.pinned_folded.data(), folded_bytes, src.folded_patch_embed_host_ranges,
                  copy_stream),
              WARP_OK);
    ASSERT_EQ(cudaStreamSynchronize(copy_stream), cudaSuccess);

    out.host_src = std::move(src);
    out.vram_src = out.host_src;
    out.vram_src.is_vram_resident = true;
    out.vram_src.vram_base = static_cast<VmmDevicePtr>(reinterpret_cast<uintptr_t>(out.vram.data()));
    out.vram_src.vram_total_bytes = out.vram.size();
    out.vram_src.host_base = nullptr;
    out.vram_src.host_total_bytes = 0U;
    out.vram_src.pinned_ranges.clear();
    out.vram_src.folded_patch_embed_host = nullptr;
    out.vram_src.folded_patch_embed_host_ranges.clear();
    out.vram_src.folded_patch_embed_vram =
        reinterpret_cast<const __nv_bfloat16*>(out.vram_folded.data());
}

class QwenViTGpuTest : public ::testing::Test {
  protected:
    static void SetUpTestSuite() {
        auto pkg_res = GoldenPackage::open(qwen_vit_golden_dir());
        ASSERT_TRUE(pkg_res.ok()) << pkg_res.error;
        golden_ = std::make_unique<GoldenPackage>(std::move(*pkg_res.value));

        ASSERT_EQ(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), cudaSuccess);

        auto ops_res = make_cuda_vmm_driver_ops(0);
        ASSERT_TRUE(ops_res.ok()) << ops_res.error;
        quiescer_ = std::make_unique<StreamQuiescer>(*ops_res.value);
        ASSERT_EQ(quiescer_->register_stream(reinterpret_cast<VmmStreamHandle>(compute_stream_)),
                  WARP_OK);
        ASSERT_EQ(quiescer_->register_stream(reinterpret_cast<VmmStreamHandle>(copy_stream_)),
                  WARP_OK);

        // 512 pages = 1024 MiB physical reservoir: 32 pages (64 MiB) VA_Scratch + up to 479
        // EncoderRegion pages (covers 65,536-patch ~836 MiB EncoderRegion borrow cleanly).
        PhysicalPageReservoirConfig res_cfg{};
        res_cfg.max_pages = 512ULL;
        res_cfg.desktop_reserve_bytes = 0ULL;
        res_cfg.init_stream = reinterpret_cast<VmmStreamHandle>(compute_stream_);
        auto res_out = PhysicalPageReservoir::create(*ops_res.value, res_cfg);
        ASSERT_TRUE(res_out.ok()) << res_out.error;
        reservoir_ = std::move(*res_out.value);

        ScratchArenaConfig sc_cfg{};
        sc_cfg.slab_bytes = 64ULL * 1024ULL * 1024ULL;
        sc_cfg.encoder_region_bytes = 1024ULL * 1024ULL * 1024ULL;
        sc_cfg.persistent_bytes = 0ULL;
        auto sc_out = ScratchArena::create(*reservoir_, *quiescer_, sc_cfg);
        ASSERT_TRUE(sc_out.ok()) << sc_out.error;
        scratch_ = std::make_unique<ScratchArena>(std::move(*sc_out.value));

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
    }

    static void TearDownTestSuite() {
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
        golden_.reset();
    }

    static std::unique_ptr<GoldenPackage> golden_;
    static cudaStream_t compute_stream_;
    static cudaStream_t copy_stream_;
    static std::unique_ptr<StreamQuiescer> quiescer_;
    static std::unique_ptr<PhysicalPageReservoir> reservoir_;
    static std::unique_ptr<ScratchArena> scratch_;
    static CudaDeviceArena cublas_ws_;
    static std::unique_ptr<CublasLtPipelineState> cublas_state_;
    static std::unique_ptr<CublasLtExecutor> cublas_;
};

std::unique_ptr<GoldenPackage> QwenViTGpuTest::golden_;
cudaStream_t QwenViTGpuTest::compute_stream_ = nullptr;
cudaStream_t QwenViTGpuTest::copy_stream_ = nullptr;
std::unique_ptr<StreamQuiescer> QwenViTGpuTest::quiescer_;
std::unique_ptr<PhysicalPageReservoir> QwenViTGpuTest::reservoir_;
std::unique_ptr<ScratchArena> QwenViTGpuTest::scratch_;
CudaDeviceArena QwenViTGpuTest::cublas_ws_;
std::unique_ptr<CublasLtPipelineState> QwenViTGpuTest::cublas_state_;
std::unique_ptr<CublasLtExecutor> QwenViTGpuTest::cublas_;

TEST_F(QwenViTGpuTest, SyntheticStageByStageAndModeParity) {
    auto sf_res = SafetensorsFile::open(qwen_vit_golden_dir() / "synthetic_vit.safetensors");
    ASSERT_TRUE(sf_res.ok()) << sf_res.error;
    const SafetensorsFile& sf = *sf_res.value;

    QwenViTConfig cfg{};
    cfg.num_layers = 2U;
    cfg.hidden_size = 144U;
    cfg.num_heads = 2U;
    cfg.head_dim = 72U;
    cfg.padded_head_dim = 80U;
    cfg.intermediate_size = 288U;
    cfg.out_hidden_size = 128U;
    cfg.patch_size = 16U;
    cfg.spatial_merge_size = 2U;
    cfg.temporal_patch_size = 2U;
    cfg.num_position_embeddings = 2304U;
    cfg.rope_theta = 10000.0F;
    cfg.ln_eps = 1.0e-6F;

    ASSERT_EQ(QwenViT::prepare(cfg, *cublas_, *cublas_state_, compute_stream_), WARP_OK);

    PackedQwenWeights packed{};
    ASSERT_NO_FATAL_FAILURE(pack_qwen_weights_from_reader(sf, "synth.", cfg, packed, copy_stream_));

    // 1. Direct kernel test: GPU Conv3d -> Conv2d fold matches golden weight_folded.
    {
        const size_t folded_elems = static_cast<size_t>(cfg.hidden_size) * 768U;
        auto d_fold_res = CudaDeviceArena::allocate(folded_elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(d_fold_res.ok());
        auto* const d_fold = static_cast<__nv_bfloat16*>(d_fold_res.value->data());
        fill_bf16_sentinel(d_fold, folded_elems, compute_stream_);
        const auto* const d_raw_w = reinterpret_cast<const __nv_bfloat16*>(
            static_cast<uintptr_t>(packed.vram_src.vram_base +
                                   packed.vram_src.non_layer.patch_embed_proj_w));
        ASSERT_EQ(fold_qwen_patch_embed_weight_gpu(cfg.hidden_size, cfg.temporal_patch_size,
                                                   cfg.patch_size, d_raw_w, d_fold,
                                                   compute_stream_),
                  WARP_OK);
        std::vector<double> got_fold;
        ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
            d_fold, folded_elems, compute_stream_, "gpu_fold_w", got_fold));
        ASSERT_NO_FATAL_FAILURE(check_golden(*golden_, "synth.patch_embed.proj.weight_folded",
                                             got_fold, 0.999999, 1.0e-3, "gpu_fold_w"));
    }

    // 1b. Direct kernel test: qwen_patch_rows_k (folded 768-ch HWC) vs oracle.
    {
        auto rgb0_u = golden_->read_u8("synth.rgb8_img0");
        auto rgb1_u = golden_->read_u8("synth.rgb8_img1");
        ASSERT_TRUE(rgb0_u.ok() && rgb1_u.ok());

        std::vector<uint8_t> rgb_all;
        rgb_all.reserve(rgb0_u.value->size() + rgb1_u.value->size());
        rgb_all.insert(rgb_all.end(), rgb0_u.value->begin(), rgb0_u.value->end());
        rgb_all.insert(rgb_all.end(), rgb1_u.value->begin(), rgb1_u.value->end());

        const std::array<detail::QwenImagePatchDesc, 2U> descs{{
            {.rgb8_byte_offset = 0ULL,
             .width = 96,
             .height = 64,
             .patch_offset = 0,
             .grid_w = 6,
             .grid_h = 4},
            {.rgb8_byte_offset = rgb0_u.value->size(),
             .width = 64,
             .height = 32,
             .patch_offset = 24,
             .grid_w = 4,
             .grid_h = 2},
        }};
        auto d_rgb = CudaDeviceArena::allocate(rgb_all.size());
        auto d_descs = CudaDeviceArena::allocate(descs.size() * sizeof(detail::QwenImagePatchDesc));
        auto d_p_fold = CudaDeviceArena::allocate(32U * 768U * sizeof(__nv_bfloat16));
        ASSERT_TRUE(d_rgb.ok() && d_descs.ok() && d_p_fold.ok());

        ASSERT_EQ(cudaMemcpyAsync(d_rgb.value->data(), rgb_all.data(), rgb_all.size(),
                                  cudaMemcpyHostToDevice, compute_stream_),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_descs.value->data(), descs.data(), d_descs.value->size(),
                                  cudaMemcpyHostToDevice, compute_stream_),
                  cudaSuccess);

        auto* const pf_ptr = static_cast<__nv_bfloat16*>(d_p_fold.value->data());
        fill_bf16_sentinel(pf_ptr, 32U * 768U, compute_stream_);

        ASSERT_EQ(detail::launch_qwen_patch_rows_bf16(
                      static_cast<const uint8_t*>(d_rgb.value->data()),
                      static_cast<const detail::QwenImagePatchDesc*>(d_descs.value->data()), 2, 16,
                      2, 0, 32, pf_ptr, compute_stream_),
                  WARP_OK);

        std::vector<double> got_pf;
        ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
            pf_ptr, 32U * 768U, compute_stream_, "patch_rows_folded", got_pf));
        ASSERT_NO_FATAL_FAILURE(check_golden(*golden_, "synth.patch_rows_folded_f32", got_pf,
                                             0.99999, 5.0e-3, "patch_rows_folded"));
    }

    // 2. Direct kernel test: 2D-RoPE full-head NeoX + DP=80 zero-padding on synth.rope_{q,k}_in.
    {
        constexpr int64_t kRows = 24LL;
        constexpr int kHeads = 2;
        constexpr int kHd = 72;
        constexpr int kDp = 80;
        constexpr size_t kEmbed = static_cast<size_t>(kHeads) * kHd;

        auto q_bytes = sf.tensor_bytes("synth.rope_q_in_bf16");
        auto k_bytes = sf.tensor_bytes("synth.rope_k_in_bf16");
        ASSERT_TRUE(q_bytes.ok() && k_bytes.ok());

        std::vector<__nv_bfloat16> h_qkv(static_cast<size_t>(kRows) * 3U * kEmbed,
                                         __float2bfloat16_rn(0.0F));
        for (int64_t r = 0; r < kRows; ++r) {
            std::memcpy(h_qkv.data() + (static_cast<size_t>(r) * 3U * kEmbed),
                        q_bytes.value->data() + (static_cast<size_t>(r) * kEmbed * 2U),
                        kEmbed * 2U);
            std::memcpy(h_qkv.data() + (static_cast<size_t>(r) * 3U * kEmbed) + kEmbed,
                        k_bytes.value->data() + (static_cast<size_t>(r) * kEmbed * 2U),
                        kEmbed * 2U);
        }

        // 4x6 grid in 2x2 merge-block order.
        std::vector<int32_t> h_rc;
        for (int br = 0; br < 2; ++br) {
            for (int bc = 0; bc < 3; ++bc) {
                for (int ir = 0; ir < 2; ++ir) {
                    for (int ic = 0; ic < 2; ++ic) {
                        h_rc.push_back((br * 2) + ir);
                        h_rc.push_back((bc * 2) + ic);
                    }
                }
            }
        }

        std::vector<float2> h_cs(6U * 18U);
        for (int i = 0; i < 18; ++i) {
            const double inv_f = 1.0 / std::pow(10000.0, static_cast<double>(2 * i) / 36.0);
            for (int p = 0; p < 6; ++p) {
                const double ang = static_cast<double>(p) * inv_f;
                h_cs[(static_cast<size_t>(p) * 18U) + static_cast<size_t>(i)] =
                    make_float2(static_cast<float>(std::cos(ang)),
                                static_cast<float>(std::sin(ang)));
            }
        }

        const size_t pad_elems = static_cast<size_t>(kRows) * kHeads * kDp;
        auto d_qkv = CudaDeviceArena::allocate(h_qkv.size() * sizeof(__nv_bfloat16));
        auto d_zero_bias = CudaDeviceArena::allocate(3U * kEmbed * sizeof(__nv_bfloat16));
        auto d_rc = CudaDeviceArena::allocate(h_rc.size() * sizeof(int32_t));
        auto d_cs = CudaDeviceArena::allocate(h_cs.size() * sizeof(float2));
        auto d_q = CudaDeviceArena::allocate(pad_elems * sizeof(__nv_bfloat16));
        auto d_k = CudaDeviceArena::allocate(pad_elems * sizeof(__nv_bfloat16));
        auto d_v = CudaDeviceArena::allocate(pad_elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(d_qkv.ok() && d_zero_bias.ok() && d_rc.ok() && d_cs.ok() && d_q.ok() &&
                    d_k.ok() && d_v.ok());

        ASSERT_EQ(cudaMemcpyAsync(d_qkv.value->data(), h_qkv.data(), d_qkv.value->size(),
                                  cudaMemcpyHostToDevice, compute_stream_),
                  cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(d_zero_bias.value->data(), 0, d_zero_bias.value->size(),
                                  compute_stream_),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_rc.value->data(), h_rc.data(), d_rc.value->size(),
                                  cudaMemcpyHostToDevice, compute_stream_),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_cs.value->data(), h_cs.data(), d_cs.value->size(),
                                  cudaMemcpyHostToDevice, compute_stream_),
                  cudaSuccess);

        auto* const q_ptr = static_cast<__nv_bfloat16*>(d_q.value->data());
        auto* const k_ptr = static_cast<__nv_bfloat16*>(d_k.value->data());
        auto* const v_ptr = static_cast<__nv_bfloat16*>(d_v.value->data());
        fill_bf16_sentinel(q_ptr, pad_elems, compute_stream_);
        fill_bf16_sentinel(k_ptr, pad_elems, compute_stream_);
        fill_bf16_sentinel(v_ptr, pad_elems, compute_stream_);

        ASSERT_EQ(detail::launch_qwen_qkv_bias_rope2d_pad_bf16(
                      static_cast<const __nv_bfloat16*>(d_qkv.value->data()),
                      static_cast<const __nv_bfloat16*>(d_zero_bias.value->data()),
                      static_cast<const int32_t*>(d_rc.value->data()),
                      static_cast<const float2*>(d_cs.value->data()), q_ptr, k_ptr, v_ptr, kRows,
                      kHeads, kHd, kDp, compute_stream_),
                  WARP_OK);

        std::vector<double> q_pad_f64;
        std::vector<double> k_pad_f64;
        ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
            q_ptr, pad_elems, compute_stream_, "rope_q_pad", q_pad_f64));
        ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
            k_ptr, pad_elems, compute_stream_, "rope_k_pad", k_pad_f64));

        std::vector<double> q_unpad;
        std::vector<double> k_unpad;
        q_unpad.reserve(static_cast<size_t>(kRows) * kHeads * kHd);
        k_unpad.reserve(static_cast<size_t>(kRows) * kHeads * kHd);
        for (size_t rh = 0U; rh < static_cast<size_t>(kRows) * kHeads; ++rh) {
            for (int d = 0; d < kDp; ++d) {
                const double qv = q_pad_f64[(rh * kDp) + static_cast<size_t>(d)];
                const double kv = k_pad_f64[(rh * kDp) + static_cast<size_t>(d)];
                if (d < kHd) {
                    q_unpad.push_back(qv);
                    k_unpad.push_back(kv);
                } else {
                    ASSERT_EQ(qv, 0.0) << "non-zero Q pad lane " << d;
                    ASSERT_EQ(kv, 0.0) << "non-zero K pad lane " << d;
                }
            }
        }
        ASSERT_NO_FATAL_FAILURE(check_golden(*golden_, "synth.rope_q_out_bf16", q_unpad, 0.99999,
                                             2.0e-2, "rope_q"));
        ASSERT_NO_FATAL_FAILURE(check_golden(*golden_, "synth.rope_k_out_bf16", k_unpad, 0.99999,
                                             2.0e-2, "rope_k"));
    }

    // 3. Full 2-image synthetic pipeline with stage-by-stage trace hooks & mode parity.
    auto rgb0 = golden_->read_u8("synth.rgb8_img0");
    auto rgb1 = golden_->read_u8("synth.rgb8_img1");
    ASSERT_TRUE(rgb0.ok() && rgb1.ok());

    const std::array<QwenVisionImageInput, 2U> imgs{{
        {.rgb8_host = rgb0.value->data(), .height = 64U, .width = 96U},
        {.rgb8_host = rgb1.value->data(), .height = 32U, .width = 64U},
    }};
    uint32_t total_patches = 0U;
    uint32_t total_merged = 0U;
    ASSERT_EQ(QwenViT::validate_images(cfg, imgs, total_patches, total_merged), WARP_OK);
    ASSERT_EQ(total_patches, 32U);
    ASSERT_EQ(total_merged, 8U);

    const size_t patch_elems = static_cast<size_t>(total_patches) * cfg.hidden_size;
    const size_t out_elems = static_cast<size_t>(total_merged) * cfg.out_hidden_size;
    auto d_out_res = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
    auto d_pe_res = CudaDeviceArena::allocate(patch_elems * sizeof(__nv_bfloat16));
    auto d_pos_res = CudaDeviceArena::allocate(patch_elems * sizeof(__nv_bfloat16));
    auto d_b0_res = CudaDeviceArena::allocate(patch_elems * sizeof(__nv_bfloat16));
    auto d_b1_res = CudaDeviceArena::allocate(patch_elems * sizeof(__nv_bfloat16));
    auto d_mg_res = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
    ASSERT_TRUE(d_out_res.ok() && d_pe_res.ok() && d_pos_res.ok() && d_b0_res.ok() &&
                d_b1_res.ok() && d_mg_res.ok());

    auto* const d_out = static_cast<__nv_bfloat16*>(d_out_res.value->data());
    auto* const d_pe = static_cast<__nv_bfloat16*>(d_pe_res.value->data());
    auto* const d_pos = static_cast<__nv_bfloat16*>(d_pos_res.value->data());
    auto* const d_b0 = static_cast<__nv_bfloat16*>(d_b0_res.value->data());
    auto* const d_b1 = static_cast<__nv_bfloat16*>(d_b1_res.value->data());
    auto* const d_mg = static_cast<__nv_bfloat16*>(d_mg_res.value->data());

    QwenViTTraceHooks trace{
        .after_patch_embed = d_pe,
        .after_pos_embed = d_pos,
        .after_block0 = d_b0,
        .after_last_block = d_b1,
        .after_merger = d_mg,
        .on_block_out = nullptr,
    };

    fill_bf16_sentinel(d_out, out_elems, compute_stream_);
    fill_bf16_sentinel(d_pe, patch_elems, compute_stream_);
    fill_bf16_sentinel(d_pos, patch_elems, compute_stream_);
    fill_bf16_sentinel(d_b0, patch_elems, compute_stream_);
    fill_bf16_sentinel(d_b1, patch_elems, compute_stream_);
    fill_bf16_sentinel(d_mg, out_elems, compute_stream_);

    QwenViTRunStats stats{};
    ASSERT_EQ(QwenViT::encode(cfg, packed.vram_src, imgs, d_out, *scratch_, *cublas_,
                              *cublas_state_, compute_stream_, copy_stream_, nullptr, nullptr,
                              &trace, &stats),
              WARP_OK);
    EXPECT_EQ(stats.total_patches, 32U);
    EXPECT_EQ(stats.total_merged_tokens, 8U);
    EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U);

    std::vector<double> got_pe;
    std::vector<double> got_pos;
    std::vector<double> got_b0;
    std::vector<double> got_b1;
    std::vector<double> got_out;
    std::vector<double> got_mg;
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_pe, patch_elems, compute_stream_,
                                                            "synth_pe", got_pe));
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_pos, patch_elems, compute_stream_,
                                                            "synth_pos", got_pos));
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_b0, patch_elems, compute_stream_,
                                                            "synth_b0", got_b0));
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_b1, patch_elems, compute_stream_,
                                                            "synth_b1", got_b1));
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_out, out_elems, compute_stream_,
                                                            "synth_out", got_out));
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_mg, out_elems, compute_stream_,
                                                            "synth_mg", got_mg));

    ASSERT_NO_FATAL_FAILURE(
        check_golden(*golden_, "synth.patch_embed_out_f32", got_pe, 0.9999, 5.0e-2, "synth_vram"));
    ASSERT_NO_FATAL_FAILURE(
        check_golden(*golden_, "synth.post_pos_embed_f32", got_pos, 0.9999, 5.0e-2, "synth_vram"));
    ASSERT_NO_FATAL_FAILURE(
        check_golden(*golden_, "synth.blocks.0.out_f32", got_b0, 0.9999, 1.0e-1, "synth_vram"));
    ASSERT_NO_FATAL_FAILURE(
        check_golden(*golden_, "synth.blocks.1.out_f32", got_b1, 0.9999, 1.5e-1, "synth_vram"));
    ASSERT_NO_FATAL_FAILURE(
        check_golden(*golden_, "synth.merger.out_f32", got_out, 0.9999, 1.5e-1, "synth_vram"));
    EXPECT_EQ(got_out, got_mg);

    // Verify fused production paths (untraced fused pos_embed+bias, VRAM/EncoderRegion GPU Conv3d
    // fold fallback, and EncoderRegion 2-chunk N-split merger) match traced VRAM output.
    const std::array<uint64_t, 2U> out_shape{total_merged, cfg.out_hidden_size};
    QwenViTWeightSource vram_no_prefold = packed.vram_src;
    vram_no_prefold.folded_patch_embed_vram = nullptr;
    QwenViTWeightSource enc_no_prefold = packed.host_src;
    enc_no_prefold.folded_patch_embed_host = nullptr;
    enc_no_prefold.folded_patch_embed_host_ranges.clear();

    const std::array<std::pair<const char*, const QwenViTWeightSource*>, 4U> modes{{
        {"vram_fused_untraced", &packed.vram_src},
        {"vram_gpufold", &vram_no_prefold},
        {"enc_2chunk_prefold", &packed.host_src},
        {"enc_2chunk_gpufold", &enc_no_prefold},
    }};
    for (const auto& [tag, src] : modes) {
        fill_bf16_sentinel(d_out, out_elems, compute_stream_);
        QwenViTRunStats vst{};
        ASSERT_EQ(QwenViT::encode(cfg, *src, imgs, d_out, *scratch_, *cublas_, *cublas_state_,
                                  compute_stream_, copy_stream_, nullptr, nullptr, nullptr, &vst),
                  WARP_OK)
            << tag;
        if (!src->is_vram_resident) {
            EXPECT_GT(vst.borrowed_pages, 0U) << tag;
        }
        EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U) << tag;
        std::vector<double> got_v;
        ASSERT_NO_FATAL_FAILURE(
            assert_no_sentinel_and_download(d_out, out_elems, compute_stream_, tag, got_v));
        const CompareReport rep = compare_tensors(got_out, got_v, out_shape);
        EXPECT_GT(rep.metrics.cosine_similarity, 0.99999) << tag;
    }
}

TEST_F(QwenViTGpuTest, RealHf27LayerGoldenAndMultiImageBitExactIsolation) {
    PackedQwenWeights real_w{};
    if (std::filesystem::is_regular_file(qwen4_warp_path())) {
        ASSERT_NO_FATAL_FAILURE(
            load_real_qwen_weights_from_warp(qwen4_warp_path(), real_w, copy_stream_));
    } else {
        const std::filesystem::path snap = resolve_qwen4_hf_snapshot();
        ASSERT_FALSE(snap.empty())
            << "Neither .warp_golden/qwen4:35b-a3b.warp nor HF snapshot found";
        auto ckpt_res = SafetensorsCheckpoint::open(snap);
        ASSERT_TRUE(ckpt_res.ok()) << ckpt_res.error;
        const std::string_view pfx =
            ckpt_res.value->contains("model.visual.patch_embed.proj.weight") ? "model.visual."
                                                                             : "visual.";
        ASSERT_NO_FATAL_FAILURE(
            pack_qwen_weights_from_reader(*ckpt_res.value, pfx, QwenViTConfig{}, real_w,
                                          copy_stream_));
    }

    const QwenViTConfig& cfg = real_w.cfg;
    ASSERT_EQ(QwenViT::prepare(cfg, *cublas_, *cublas_state_, compute_stream_), WARP_OK);

    auto rgb0 = golden_->read_u8("hf_vit.rgb8_img0");
    auto rgb1 = golden_->read_u8("hf_vit.rgb8_img1");
    ASSERT_TRUE(rgb0.ok() && rgb1.ok());

    const std::array<QwenVisionImageInput, 2U> imgs{{
        {.rgb8_host = rgb0.value->data(), .height = 128U, .width = 160U},
        {.rgb8_host = rgb1.value->data(), .height = 64U, .width = 96U},
    }};
    uint32_t total_patches = 0U;
    uint32_t total_merged = 0U;
    ASSERT_EQ(QwenViT::validate_images(cfg, imgs, total_patches, total_merged), WARP_OK);
    ASSERT_EQ(total_patches, 104U);
    ASSERT_EQ(total_merged, 26U);

    const size_t patch_elems = static_cast<size_t>(total_patches) * cfg.hidden_size;
    const size_t out_elems = static_cast<size_t>(total_merged) * cfg.out_hidden_size;
    auto d_out_res = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
    auto d_pe_res = CudaDeviceArena::allocate(patch_elems * sizeof(__nv_bfloat16));
    auto d_b0_res = CudaDeviceArena::allocate(patch_elems * sizeof(__nv_bfloat16));
    auto d_b13_res = CudaDeviceArena::allocate(patch_elems * sizeof(__nv_bfloat16));
    auto d_b26_res = CudaDeviceArena::allocate(patch_elems * sizeof(__nv_bfloat16));
    ASSERT_TRUE(d_out_res.ok() && d_pe_res.ok() && d_b0_res.ok() && d_b13_res.ok() &&
                d_b26_res.ok());

    auto* const d_out = static_cast<__nv_bfloat16*>(d_out_res.value->data());
    auto* const d_pe = static_cast<__nv_bfloat16*>(d_pe_res.value->data());
    auto* const d_b0 = static_cast<__nv_bfloat16*>(d_b0_res.value->data());
    auto* const d_b13 = static_cast<__nv_bfloat16*>(d_b13_res.value->data());
    auto* const d_b26 = static_cast<__nv_bfloat16*>(d_b26_res.value->data());

    QwenViTTraceHooks trace{};
    trace.after_patch_embed = d_pe;
    trace.after_block0 = d_b0;
    trace.after_last_block = d_b26;
    trace.on_block_out = [&](uint32_t l, const __nv_bfloat16* d_h, uint32_t rows, uint32_t cols,
                             cudaStream_t stream) {
        if (l == 13U) {
            ASSERT_EQ(cudaMemcpyAsync(d_b13, d_h,
                                      static_cast<size_t>(rows) * cols * sizeof(__nv_bfloat16),
                                      cudaMemcpyDeviceToDevice, stream),
                      cudaSuccess);
        }
    };

    // 1. Real 27L VRAM-resident golden parity.
    fill_bf16_sentinel(d_out, out_elems, compute_stream_);
    fill_bf16_sentinel(d_pe, patch_elems, compute_stream_);
    fill_bf16_sentinel(d_b0, patch_elems, compute_stream_);
    fill_bf16_sentinel(d_b13, patch_elems, compute_stream_);
    fill_bf16_sentinel(d_b26, patch_elems, compute_stream_);

    QwenViTRunStats vram_stats{};
    ASSERT_EQ(QwenViT::encode(cfg, real_w.vram_src, imgs, d_out, *scratch_, *cublas_,
                              *cublas_state_, compute_stream_, copy_stream_, nullptr, nullptr,
                              &trace, &vram_stats),
              WARP_OK);
    EXPECT_EQ(vram_stats.borrowed_pages, 0U);
    EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U);

    std::vector<double> got_pe;
    std::vector<double> got_b0;
    std::vector<double> got_b13;
    std::vector<double> got_b26;
    std::vector<double> got_vram_out;
    std::vector<uint16_t> batched_bits;
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_pe, patch_elems, compute_stream_,
                                                            "hf_pe", got_pe));
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_b0, patch_elems, compute_stream_,
                                                            "hf_b0", got_b0));
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_b13, patch_elems, compute_stream_,
                                                            "hf_b13", got_b13));
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_b26, patch_elems, compute_stream_,
                                                            "hf_b26", got_b26));
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
        d_out, out_elems, compute_stream_, "hf_vram_out", got_vram_out, &batched_bits));

    // Tolerances grounded in the empirically measured HF SDPA BF16 / FP32 vs hf_vit.safetensors
    // (eager BF16) floor: outlier channel 514 reaches max|x| = 8256 at blocks.26, where HF SDPA
    // BF16 gets (cos=0.99965, max_abs=512) and HF FP32 gets (cos=0.99955, max_abs=614.5), while
    // post-LN merger_out gets (cos=0.99971, max_abs=0.027).
    ASSERT_NO_FATAL_FAILURE(
        check_golden(*golden_, "hf_vit.patch_embed_out_f32", got_pe, 0.99995, 0.1, "hf_vram"));
    ASSERT_NO_FATAL_FAILURE(
        check_golden(*golden_, "hf_vit.blocks.0.out_f32", got_b0, 0.9999, 0.2, "hf_vram"));
    ASSERT_NO_FATAL_FAILURE(
        check_golden(*golden_, "hf_vit.blocks.13.out_f32", got_b13, 0.9995, 5.0, "hf_vram"));
    ASSERT_NO_FATAL_FAILURE(
        check_golden(*golden_, "hf_vit.blocks.26.out_f32", got_b26, 0.9992, 1024.0, "hf_vram"));
    ASSERT_NO_FATAL_FAILURE(check_golden(*golden_, "hf_vit.last_hidden_state_f32", got_b26, 0.9992,
                                         1024.0, "hf_vram"));
    ASSERT_NO_FATAL_FAILURE(
        check_golden(*golden_, "hf_vit.merger_out_f32", got_vram_out, 0.9995, 0.1, "hf_vram"));

    // 2. EncoderRegion (2-chunk <= 32 MiB N-split merger) parity vs VRAM.
    const std::array<uint64_t, 2U> out_shape{total_merged, cfg.out_hidden_size};
    {
        fill_bf16_sentinel(d_out, out_elems, compute_stream_);
        QwenViTRunStats enc_stats{};
        ASSERT_EQ(QwenViT::encode(cfg, real_w.host_src, imgs, d_out, *scratch_, *cublas_,
                                  *cublas_state_, compute_stream_, copy_stream_, nullptr, nullptr,
                                  nullptr, &enc_stats),
                  WARP_OK);
        EXPECT_GT(enc_stats.borrowed_pages, 0U);
        EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U);
        std::vector<double> enc_out;
        ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
            d_out, out_elems, compute_stream_, "hf_enc_2chunk", enc_out));
        const CompareReport rep = compare_tensors(got_vram_out, enc_out, out_shape);
        EXPECT_GT(rep.metrics.cosine_similarity, 0.999999);
    }

    // 3. Multi-image varlen batching isolation: batched [img0, img1] == single [img0] + [img1].
    const std::array<QwenVisionImageInput, 1U> single0{imgs[0]};
    const std::array<QwenVisionImageInput, 1U> single1{imgs[1]};
    const size_t img0_elems = 20U * cfg.out_hidden_size;
    const size_t img1_elems = 6U * cfg.out_hidden_size;

    fill_bf16_sentinel(d_out, out_elems, compute_stream_);
    ASSERT_EQ(QwenViT::encode(cfg, real_w.vram_src, single0, d_out, *scratch_, *cublas_,
                              *cublas_state_, compute_stream_, copy_stream_),
              WARP_OK);
    std::vector<double> s0_f64;
    std::vector<uint16_t> s0_bits;
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_out, img0_elems, compute_stream_,
                                                            "single0", s0_f64, &s0_bits));

    fill_bf16_sentinel(d_out, out_elems, compute_stream_);
    ASSERT_EQ(QwenViT::encode(cfg, real_w.vram_src, single1, d_out, *scratch_, *cublas_,
                              *cublas_state_, compute_stream_, copy_stream_),
              WARP_OK);
    std::vector<double> s1_f64;
    std::vector<uint16_t> s1_bits;
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_out, img1_elems, compute_stream_,
                                                            "single1", s1_f64, &s1_bits));

    size_t img0_bit_diffs = 0U;
    for (size_t i = 0U; i < img0_elems; ++i) {
        if (batched_bits[i] != s0_bits[i]) {
            ++img0_bit_diffs;
        }
    }
    size_t img1_bit_diffs = 0U;
    for (size_t i = 0U; i < img1_elems; ++i) {
        if (batched_bits[img0_elems + i] != s1_bits[i]) {
            ++img1_bit_diffs;
        }
    }
    EXPECT_EQ(img0_bit_diffs, 0U) << "batched img0 diverged from independent single-image run";
    EXPECT_EQ(img1_bit_diffs, 0U) << "batched img1 diverged from independent single-image run";

    // 4. Positive numerical red-control: inverted RGB8 must decisively fail golden similarity.
    std::vector<uint8_t> inv0 = *rgb0.value;
    std::vector<uint8_t> inv1 = *rgb1.value;
    for (uint8_t& b : inv0) {
        b = static_cast<uint8_t>(255U - b);
    }
    for (uint8_t& b : inv1) {
        b = static_cast<uint8_t>(255U - b);
    }
    const std::array<QwenVisionImageInput, 2U> inv_imgs{{
        {.rgb8_host = inv0.data(), .height = 128U, .width = 160U},
        {.rgb8_host = inv1.data(), .height = 64U, .width = 96U},
    }};
    fill_bf16_sentinel(d_out, out_elems, compute_stream_);
    ASSERT_EQ(QwenViT::encode(cfg, real_w.vram_src, inv_imgs, d_out, *scratch_, *cublas_,
                              *cublas_state_, compute_stream_, copy_stream_),
              WARP_OK);
    std::vector<double> inv_out;
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(d_out, out_elems, compute_stream_,
                                                            "hf_red_inv", inv_out));
    auto ref_res = golden_->read_f64("hf_vit.merger_out_f32");
    ASSERT_TRUE(ref_res.ok());
    const CompareReport bad_rep = compare_tensors(*ref_res.value, inv_out, out_shape);
    EXPECT_LT(bad_rep.metrics.cosine_similarity, 0.95)
        << "Red-control failed: inverted image still matched golden reference";
}

TEST_F(QwenViTGpuTest, UltraHighRes65536EncoderRegionVramBorrowAndPreemptYield) {
    // Exercise full 4096x4096 (48 MiB RGB8, 65,536 patches, 16,384 merged tokens, ~769 MiB
    // activations, 1024 FA2 Q-tiles, 58.52 MiB merger) with 2 real-geometry layers (1152H, 16H,
    // 72->80, 4304 FFN, 2048 out) so ctest completes in ~2 seconds while exercising 100% of
    // high-res int64 indexing, VRAM activation-borrow fallback, and cooperative yield paths.
    PackedQwenWeights full_w{};
    if (std::filesystem::is_regular_file(qwen4_warp_path())) {
        ASSERT_NO_FATAL_FAILURE(
            load_real_qwen_weights_from_warp(qwen4_warp_path(), full_w, copy_stream_));
    } else {
        const std::filesystem::path snap = resolve_qwen4_hf_snapshot();
        ASSERT_FALSE(snap.empty());
        auto ckpt_res = SafetensorsCheckpoint::open(snap);
        ASSERT_TRUE(ckpt_res.ok()) << ckpt_res.error;
        const std::string_view pfx =
            ckpt_res.value->contains("model.visual.patch_embed.proj.weight") ? "model.visual."
                                                                             : "visual.";
        QwenViTConfig cfg2{};
        cfg2.num_layers = 2U;
        ASSERT_NO_FATAL_FAILURE(
            pack_qwen_weights_from_reader(*ckpt_res.value, pfx, cfg2, full_w, copy_stream_));
    }

    QwenViTConfig cfg = full_w.cfg;
    cfg.num_layers = 2U;
    QwenViTWeightSource host_2l = full_w.host_src;
    host_2l.layers.resize(2U);
    QwenViTWeightSource vram_2l = full_w.vram_src;
    vram_2l.layers.resize(2U);

    ASSERT_EQ(QwenViT::prepare(cfg, *cublas_, *cublas_state_, compute_stream_), WARP_OK);

    constexpr uint32_t kDim = 4096U;
    constexpr size_t kRgbBytes = static_cast<size_t>(kDim) * kDim * 3U; // 48 MiB
    std::vector<uint8_t> h_rgb(kRgbBytes);
    for (size_t i = 0U; i < kRgbBytes; ++i) {
        h_rgb[i] = static_cast<uint8_t>((i * 131U + 17U) & 0xFFU);
    }
    const std::array<QwenVisionImageInput, 1U> imgs{{
        {.rgb8_host = h_rgb.data(), .height = kDim, .width = kDim},
    }};

    uint32_t total_patches = 0U;
    uint32_t total_merged = 0U;
    ASSERT_EQ(QwenViT::validate_images(cfg, imgs, total_patches, total_merged), WARP_OK);
    ASSERT_EQ(total_patches, 65536U);
    ASSERT_EQ(total_merged, 16384U);

    const size_t out_elems = static_cast<size_t>(total_merged) * cfg.out_hidden_size; // 32M bf16
    auto d_out_res = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
    ASSERT_TRUE(d_out_res.ok()) << d_out_res.error;
    auto* const d_out = static_cast<__nv_bfloat16*>(d_out_res.value->data());

    // 1. EncoderRegion mode at 65,536 patches (~769 MiB activations + <= 32 MiB/slot merger).
    fill_bf16_sentinel(d_out, out_elems, compute_stream_);
    QwenViTRunStats enc_stats{};
    ASSERT_EQ(QwenViT::encode(cfg, host_2l, imgs, d_out, *scratch_, *cublas_, *cublas_state_,
                              compute_stream_, copy_stream_, nullptr, nullptr, nullptr, &enc_stats),
              WARP_OK);
    EXPECT_EQ(enc_stats.total_patches, 65536U);
    EXPECT_EQ(enc_stats.total_merged_tokens, 16384U);
    EXPECT_GT(enc_stats.peak_activation_bytes, 760ULL * 1024ULL * 1024ULL);
    EXPECT_LT(enc_stats.peak_activation_bytes, 780ULL * 1024ULL * 1024ULL);
    EXPECT_GT(enc_stats.borrowed_pages, 400U);
    EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U);

    // Spot-check first & last merged tokens for sentinel overwrite and finiteness.
    std::vector<double> enc_head;
    std::vector<double> enc_tail;
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
        d_out, cfg.out_hidden_size, compute_stream_, "hi_res_enc_head", enc_head));
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
        d_out + (out_elems - cfg.out_hidden_size), cfg.out_hidden_size, compute_stream_,
        "hi_res_enc_tail", enc_tail));

    // 2. VRAM-resident mode with 64 MiB VA_Scratch -> automatic activation-only ScopedEncoderBorrow
    //    + simulated Pipeline B cooperative yield counter firing.
    std::atomic<uint32_t> pipe_b_pending{0U};
    std::atomic<uint64_t> pipe_a_yields{0ULL};
    std::atomic<uint32_t> pipe_b_models{1U};
    std::mutex yield_mu;
    std::condition_variable yield_cv;
    EncoderPreemptHooks preempt_hooks{
        .pipe_b_pending = &pipe_b_pending,
        .pipe_a_preempt_yields = &pipe_a_yields,
        .safe_point_pending = nullptr,
        .yield_mu = &yield_mu,
        .yield_cv = &yield_cv,
        .pipe_b_active_models = &pipe_b_models,
        .green_ctx_active = false,
        .sm_count = 36,
    };

    std::atomic<bool> stop_poker{false};
    std::thread poker([&]() {
        while (!stop_poker.load(std::memory_order_acquire)) {
            pipe_b_pending.store(1U, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            {
                const std::scoped_lock lk(yield_mu);
                pipe_b_pending.store(0U, std::memory_order_release);
            }
            yield_cv.notify_all();
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
    });

    fill_bf16_sentinel(d_out, out_elems, compute_stream_);
    QwenViTRunStats vram_stats{};
    const warp_status_t vram_st =
        QwenViT::encode(cfg, vram_2l, imgs, d_out, *scratch_, *cublas_, *cublas_state_,
                        compute_stream_, copy_stream_, &preempt_hooks, nullptr, nullptr,
                        &vram_stats);
    stop_poker.store(true, std::memory_order_release);
    poker.join();

    ASSERT_EQ(vram_st, WARP_OK);
    EXPECT_GT(vram_stats.borrowed_pages, 380U)
        << "VRAM mode must fall back to activation-only ScopedEncoderBorrow when > VA_Scratch";
    EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U);
    EXPECT_GT(vram_stats.yield_count, 0ULL) << "cooperative yield must fire when pipe_b_pending > 0";
    EXPECT_EQ(pipe_a_yields.load(std::memory_order_acquire), vram_stats.yield_count);

    std::vector<double> vram_head;
    std::vector<double> vram_tail;
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
        d_out, cfg.out_hidden_size, compute_stream_, "hi_res_vram_head", vram_head));
    ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
        d_out + (out_elems - cfg.out_hidden_size), cfg.out_hidden_size, compute_stream_,
        "hi_res_vram_tail", vram_tail));
    const std::array<uint64_t, 1U> tok_shape{cfg.out_hidden_size};
    EXPECT_GT(compare_tensors(enc_head, vram_head, tok_shape).metrics.cosine_similarity, 0.999999);
    EXPECT_GT(compare_tensors(enc_tail, vram_tail, tok_shape).metrics.cosine_similarity, 0.999999);

    // 3. Zero yield overhead when green_ctx_active == true, sm_count >= 64, or no Pipe B models.
    pipe_b_pending.store(1U, std::memory_order_release);
    EncoderPreemptHooks no_yield_hooks = preempt_hooks;
    no_yield_hooks.green_ctx_active = true;
    const std::array<QwenVisionImageInput, 1U> small_img{{
        {.rgb8_host = h_rgb.data(), .height = 64U, .width = 64U},
    }};
    QwenViTRunStats ny_stats{};
    ASSERT_EQ(QwenViT::encode(cfg, vram_2l, small_img, d_out, *scratch_, *cublas_, *cublas_state_,
                              compute_stream_, copy_stream_, &no_yield_hooks, nullptr, nullptr,
                              &ny_stats),
              WARP_OK);
    EXPECT_EQ(ny_stats.yield_count, 0ULL);

    no_yield_hooks.green_ctx_active = false;
    no_yield_hooks.sm_count = 170;
    ASSERT_EQ(QwenViT::encode(cfg, vram_2l, small_img, d_out, *scratch_, *cublas_, *cublas_state_,
                              compute_stream_, copy_stream_, &no_yield_hooks, nullptr, nullptr,
                              &ny_stats),
              WARP_OK);
    EXPECT_EQ(ny_stats.yield_count, 0ULL);

    std::atomic<uint32_t> zero_models{0U};
    no_yield_hooks.sm_count = 36;
    no_yield_hooks.pipe_b_active_models = &zero_models;
    ASSERT_EQ(QwenViT::encode(cfg, vram_2l, small_img, d_out, *scratch_, *cublas_, *cublas_state_,
                              compute_stream_, copy_stream_, &no_yield_hooks, nullptr, nullptr,
                              &ny_stats),
              WARP_OK);
    EXPECT_EQ(ny_stats.yield_count, 0ULL);
}

TEST_F(QwenViTGpuTest, Fa2KChunkBitExactnessAndPreemptEncodeParity) {
    // 1. Direct attn_nonpaged_bf16 K-chunk bit-exactness on an asymmetric varlen multi-image
    //    batch (256 + 1024 = 1280 patches, 16 heads, HD=80 -> unpadded 72) with k_chunk_len = 64:
    //    simultaneously exercises initial, middle, shorter-image early-skip (!has_work), and final
    //    chunks against single-launch k_chunk_len = 0.
    {
        constexpr int kImg0Patches = 256;
        constexpr int kImg1Patches = 1024;
        constexpr int kTotalTokens = kImg0Patches + kImg1Patches;
        constexpr int kHeads = 16;
        constexpr int kHeadDim = 72;
        constexpr int kPaddedHeadDim = 80;
        constexpr int kKChunkLen = 64;

        const attn::AttnNonPagedConfig attn_cfg{
            .n_head = kHeads,
            .n_kv = kHeads,
            .head_dim = kPaddedHeadDim,
            .attn_scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim)),
            .mask = attn::AttnNonPagedMask::BidirectionalVarlen,
            .window_size = 0,
        };
        ASSERT_EQ(attn::attn_nonpaged_prepare(attn_cfg), WARP_OK);

        const std::array<int32_t, 3U> cu_seqlens{0, kImg0Patches, kTotalTokens};
        std::vector<attn::AttnNonPagedQTileDesc> h_tiles;
        ASSERT_EQ(attn::build_nonpaged_varlen_q_tiles(cu_seqlens, cu_seqlens, kTotalTokens,
                                                      kTotalTokens, h_tiles,
                                                      attn::kAttnNonPagedHd256Br),
                  WARP_OK);
        const int num_tiles = static_cast<int>(h_tiles.size());
        ASSERT_EQ(num_tiles, 20);

        const size_t qkv_elems = static_cast<size_t>(kTotalTokens) * kHeads * kPaddedHeadDim;
        const size_t out_elems = static_cast<size_t>(kTotalTokens) * kHeads * kHeadDim;
        std::vector<__nv_bfloat16> h_q(qkv_elems, __float2bfloat16_rn(0.0F));
        std::vector<__nv_bfloat16> h_k(qkv_elems, __float2bfloat16_rn(0.0F));
        std::vector<__nv_bfloat16> h_v(qkv_elems, __float2bfloat16_rn(0.0F));
        for (int t = 0; t < kTotalTokens; ++t) {
            const float ramp = 0.5F + (1.5F * static_cast<float>(t % 311) / 311.0F);
            for (int h = 0; h < kHeads; ++h) {
                const size_t base = ((static_cast<size_t>(t) * kHeads) + static_cast<size_t>(h)) *
                                    kPaddedHeadDim;
                for (int d = 0; d < kHeadDim; ++d) {
                    const double phase = (0.073 * static_cast<double>(t + 1)) +
                                         (0.31 * static_cast<double>(h + 1)) +
                                         (0.19 * static_cast<double>(d + 1));
                    h_q[base + static_cast<size_t>(d)] =
                        __float2bfloat16_rn(static_cast<float>(std::sin(phase)) * 0.9F);
                    h_k[base + static_cast<size_t>(d)] =
                        __float2bfloat16_rn(static_cast<float>(std::cos(phase * 1.3)) * ramp);
                    h_v[base + static_cast<size_t>(d)] = __float2bfloat16_rn(
                        static_cast<float>(std::sin((phase * 0.7) + 0.4)) * 1.1F);
                }
            }
        }

        auto d_q = CudaDeviceArena::allocate(qkv_elems * sizeof(__nv_bfloat16));
        auto d_k = CudaDeviceArena::allocate(qkv_elems * sizeof(__nv_bfloat16));
        auto d_v = CudaDeviceArena::allocate(qkv_elems * sizeof(__nv_bfloat16));
        auto d_tiles = CudaDeviceArena::allocate(h_tiles.size() * sizeof(attn::AttnNonPagedQTileDesc));
        auto d_out_ref = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
        auto d_out_kc = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
        auto d_state_o =
            CudaDeviceArena::allocate(attn::attn_nonpaged_kchunk_state_o_bytes(num_tiles, kHeads));
        auto d_state_ml =
            CudaDeviceArena::allocate(attn::attn_nonpaged_kchunk_state_ml_bytes(num_tiles, kHeads));
        ASSERT_TRUE(d_q.ok() && d_k.ok() && d_v.ok() && d_tiles.ok() && d_out_ref.ok() &&
                    d_out_kc.ok() && d_state_o.ok() && d_state_ml.ok());

        ASSERT_EQ(cudaMemcpyAsync(d_q.value->data(), h_q.data(), d_q.value->size(),
                                  cudaMemcpyHostToDevice, compute_stream_),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_k.value->data(), h_k.data(), d_k.value->size(),
                                  cudaMemcpyHostToDevice, compute_stream_),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_v.value->data(), h_v.data(), d_v.value->size(),
                                  cudaMemcpyHostToDevice, compute_stream_),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(d_tiles.value->data(), h_tiles.data(), d_tiles.value->size(),
                                  cudaMemcpyHostToDevice, compute_stream_),
                  cudaSuccess);

        auto* const ref_ptr = static_cast<__nv_bfloat16*>(d_out_ref.value->data());
        auto* const kc_ptr = static_cast<__nv_bfloat16*>(d_out_kc.value->data());
        auto* const state_o_ptr = static_cast<float*>(d_state_o.value->data());
        auto* const state_ml_ptr = static_cast<float*>(d_state_ml.value->data());
        const auto* const tiles_ptr =
            static_cast<const attn::AttnNonPagedQTileDesc*>(d_tiles.value->data());
        const auto* const q_ptr = static_cast<const __nv_bfloat16*>(d_q.value->data());
        const auto* const k_ptr = static_cast<const __nv_bfloat16*>(d_k.value->data());
        const auto* const v_ptr = static_cast<const __nv_bfloat16*>(d_v.value->data());

        fill_bf16_sentinel(ref_ptr, out_elems, compute_stream_);
        fill_bf16_sentinel(kc_ptr, out_elems, compute_stream_);
        ASSERT_EQ(cudaMemsetAsync(state_o_ptr, 0xA5, d_state_o.value->size(), compute_stream_),
                  cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(state_ml_ptr, 0xA5, d_state_ml.value->size(), compute_stream_),
                  cudaSuccess);

        const attn::AttnNonPagedParams ref_params{
            .q = q_ptr,
            .k = k_ptr,
            .v = v_ptr,
            .out = ref_ptr,
            .total_q = kTotalTokens,
            .total_k = kTotalTokens,
            .d_tiles = tiles_ptr,
            .num_q_tiles = num_tiles,
            .cfg = attn_cfg,
            .unpadded_head_dim = kHeadDim,
        };
        ASSERT_EQ(attn::attn_nonpaged_bf16(ref_params, compute_stream_), WARP_OK);

        for (int k_off = 0; k_off < kImg1Patches; k_off += kKChunkLen) {
            const bool is_last = (k_off + kKChunkLen) >= kImg1Patches;
            const attn::AttnNonPagedParams kc_params{
                .q = q_ptr,
                .k = k_ptr,
                .v = v_ptr,
                .out = kc_ptr,
                .total_q = kTotalTokens,
                .total_k = kTotalTokens,
                .d_tiles = tiles_ptr,
                .num_q_tiles = num_tiles,
                .cfg = attn_cfg,
                .unpadded_head_dim = kHeadDim,
                .tile_offset = 0,
                .k_chunk_offset = k_off,
                .k_chunk_len = kKChunkLen,
                .k_chunk_finalize = is_last,
                .d_kchunk_state_o = state_o_ptr,
                .d_kchunk_state_ml = state_ml_ptr,
            };
            ASSERT_EQ(attn::attn_nonpaged_bf16(kc_params, compute_stream_), WARP_OK)
                << "k_off=" << k_off;
        }

        std::vector<double> ref_f64;
        std::vector<double> kc_f64;
        std::vector<uint16_t> ref_bits;
        std::vector<uint16_t> kc_bits;
        ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
            ref_ptr, out_elems, compute_stream_, "fa2_kchunk_ref", ref_f64, &ref_bits));
        ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
            kc_ptr, out_elems, compute_stream_, "fa2_kchunk_got", kc_f64, &kc_bits));

        size_t diff_bits = 0U;
        for (size_t i = 0U; i < out_elems; ++i) {
            if (ref_bits[i] != kc_bits[i]) {
                ++diff_bits;
            }
        }
        EXPECT_EQ(diff_bits, 0U)
            << "K-chunk FA2 output must be bit-identical to single-launch full-span FA2";

        // 2. Negative red-controls for invalid K-chunk arguments (sentinel output untouched).
        fill_bf16_sentinel(kc_ptr, out_elems, compute_stream_);
        ASSERT_EQ(cudaStreamSynchronize(compute_stream_), cudaSuccess);

        attn::AttnNonPagedParams bad_params = ref_params;
        bad_params.out = kc_ptr;
        bad_params.d_kchunk_state_o = state_o_ptr;
        bad_params.d_kchunk_state_ml = state_ml_ptr;

        // 2a. k_chunk_len not a multiple of 32.
        bad_params.k_chunk_len = 48;
        bad_params.k_chunk_offset = 0;
        EXPECT_EQ(attn::attn_nonpaged_bf16(bad_params, compute_stream_), WARP_ERR_INVALID_ARG);

        // 2b. Null d_kchunk_state_o with k_chunk_len > 0.
        bad_params.k_chunk_len = kKChunkLen;
        bad_params.d_kchunk_state_o = nullptr;
        EXPECT_EQ(attn::attn_nonpaged_bf16(bad_params, compute_stream_), WARP_ERR_INVALID_ARG);

        // 2c. Null d_kchunk_state_ml with k_chunk_len > 0.
        bad_params.d_kchunk_state_o = state_o_ptr;
        bad_params.d_kchunk_state_ml = nullptr;
        EXPECT_EQ(attn::attn_nonpaged_bf16(bad_params, compute_stream_), WARP_ERR_INVALID_ARG);

        // 2d. k_chunk_offset > 0 with k_chunk_len == 0.
        bad_params.d_kchunk_state_ml = state_ml_ptr;
        bad_params.k_chunk_len = 0;
        bad_params.k_chunk_offset = kKChunkLen;
        EXPECT_EQ(attn::attn_nonpaged_bf16(bad_params, compute_stream_), WARP_ERR_INVALID_ARG);

        // 2e. k_chunk_offset not a multiple of 32 with k_chunk_len > 0.
        bad_params.k_chunk_len = kKChunkLen;
        bad_params.k_chunk_offset = 16;
        EXPECT_EQ(attn::attn_nonpaged_bf16(bad_params, compute_stream_), WARP_ERR_INVALID_ARG);

        std::vector<__nv_bfloat16> check(out_elems);
        ASSERT_EQ(cudaMemcpy(check.data(), kc_ptr, out_elems * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (const __nv_bfloat16 v : check) {
            ASSERT_EQ(bf16_to_u16(v), kSentinelBf16Bits);
        }
    }

    // 3. End-to-end QwenViT::encode parity with preempt_hooks active (sm_count=36,
    //    pipe_b_active_models=1, pipe_b_pending=0 -> M_chunk=1024, 1 MiB H2D slicing, FA2
    //    K_chunk=2048) on > 4096-patch multi-image input (5184 + 1024 = 6208 patches) vs solo
    //    unchunked encode.
    {
        auto sf_res = SafetensorsFile::open(qwen_vit_golden_dir() / "synthetic_vit.safetensors");
        ASSERT_TRUE(sf_res.ok()) << sf_res.error;

        QwenViTConfig cfg{};
        cfg.num_layers = 2U;
        cfg.hidden_size = 144U;
        cfg.num_heads = 2U;
        cfg.head_dim = 72U;
        cfg.padded_head_dim = 80U;
        cfg.intermediate_size = 288U;
        cfg.out_hidden_size = 128U;
        ASSERT_EQ(QwenViT::prepare(cfg, *cublas_, *cublas_state_, compute_stream_), WARP_OK);

        PackedQwenWeights packed{};
        ASSERT_NO_FATAL_FAILURE(
            pack_qwen_weights_from_reader(*sf_res.value, "synth.", cfg, packed, copy_stream_));

        constexpr uint32_t kDim0 = 1152U; // 72x72 = 5184 patches (> 4096 -> FA2 K-chunk=2048)
        constexpr uint32_t kDim1 = 512U;  // 32x32 = 1024 patches (exercises shorter-img skip)
        std::vector<uint8_t> rgb0(static_cast<size_t>(kDim0) * kDim0 * 3U);
        std::vector<uint8_t> rgb1(static_cast<size_t>(kDim1) * kDim1 * 3U);
        for (size_t i = 0U; i < rgb0.size(); ++i) {
            rgb0[i] = static_cast<uint8_t>((i * 131U + 19U) & 0xFFU);
        }
        for (size_t i = 0U; i < rgb1.size(); ++i) {
            rgb1[i] = static_cast<uint8_t>((i * 97U + 53U) & 0xFFU);
        }
        const std::array<QwenVisionImageInput, 2U> imgs{{
            {.rgb8_host = rgb0.data(), .height = kDim0, .width = kDim0},
            {.rgb8_host = rgb1.data(), .height = kDim1, .width = kDim1},
        }};

        uint32_t total_patches = 0U;
        uint32_t total_merged = 0U;
        ASSERT_EQ(QwenViT::validate_images(cfg, imgs, total_patches, total_merged), WARP_OK);
        ASSERT_EQ(total_patches, 6208U);
        ASSERT_EQ(total_merged, 1552U);

        const size_t out_elems = static_cast<size_t>(total_merged) * cfg.out_hidden_size;
        const std::array<uint64_t, 2U> out_shape{total_merged, cfg.out_hidden_size};
        auto d_out_res = CudaDeviceArena::allocate(out_elems * sizeof(__nv_bfloat16));
        ASSERT_TRUE(d_out_res.ok()) << d_out_res.error;
        auto* const d_out = static_cast<__nv_bfloat16*>(d_out_res.value->data());

        // Solo unchunked reference.
        fill_bf16_sentinel(d_out, out_elems, compute_stream_);
        ASSERT_EQ(QwenViT::encode(cfg, packed.vram_src, imgs, d_out, *scratch_, *cublas_,
                                  *cublas_state_, compute_stream_, copy_stream_),
                  WARP_OK);
        std::vector<double> solo_out;
        ASSERT_NO_FATAL_FAILURE(assert_no_sentinel_and_download(
            d_out, out_elems, compute_stream_, "kchunk_solo_ref", solo_out));

        // Preempt-active (K_chunk=2048 + M_chunk=1024 + 1 MiB H2D slice) in VRAM and EncoderRegion.
        std::atomic<uint32_t> pipe_b_pending{0U};
        std::atomic<uint32_t> pipe_b_models{1U};
        const EncoderPreemptHooks preempt_hooks{
            .pipe_b_pending = &pipe_b_pending,
            .pipe_a_preempt_yields = nullptr,
            .safe_point_pending = nullptr,
            .yield_mu = nullptr,
            .yield_cv = nullptr,
            .pipe_b_active_models = &pipe_b_models,
            .green_ctx_active = false,
            .sm_count = 36,
        };

        const std::array<std::pair<const char*, const QwenViTWeightSource*>, 2U> modes{{
            {"preempt_kchunk_vram", &packed.vram_src},
            {"preempt_kchunk_enc", &packed.host_src},
        }};
        for (const auto& [tag, src] : modes) {
            fill_bf16_sentinel(d_out, out_elems, compute_stream_);
            QwenViTRunStats st{};
            ASSERT_EQ(QwenViT::encode(cfg, *src, imgs, d_out, *scratch_, *cublas_, *cublas_state_,
                                      compute_stream_, copy_stream_, &preempt_hooks, nullptr,
                                      nullptr, &st),
                      WARP_OK)
                << tag;
            EXPECT_EQ(st.yield_count, 0ULL) << tag;
            EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U) << tag;
            std::vector<double> got_out;
            ASSERT_NO_FATAL_FAILURE(
                assert_no_sentinel_and_download(d_out, out_elems, compute_stream_, tag, got_out));
            const CompareReport rep = compare_tensors(solo_out, got_out, out_shape);
            EXPECT_GE(rep.metrics.cosine_similarity, 0.999999) << tag;
        }
    }
}

TEST_F(QwenViTGpuTest, NegativeRedControlsAndZeroDeviceSyncAudit) {
    auto sf_res = SafetensorsFile::open(qwen_vit_golden_dir() / "synthetic_vit.safetensors");
    ASSERT_TRUE(sf_res.ok()) << sf_res.error;

    QwenViTConfig cfg{};
    cfg.num_layers = 2U;
    cfg.hidden_size = 144U;
    cfg.num_heads = 2U;
    cfg.head_dim = 72U;
    cfg.padded_head_dim = 80U;
    cfg.intermediate_size = 288U;
    cfg.out_hidden_size = 128U;

    PackedQwenWeights packed{};
    ASSERT_NO_FATAL_FAILURE(
        pack_qwen_weights_from_reader(*sf_res.value, "synth.", cfg, packed, copy_stream_));

    constexpr size_t kOutElems = 8U * 128U;
    auto d_out_res = CudaDeviceArena::allocate((kOutElems * sizeof(__nv_bfloat16)) + 256U);
    ASSERT_TRUE(d_out_res.ok());
    auto* const d_out = static_cast<__nv_bfloat16*>(d_out_res.value->data());
    fill_bf16_sentinel(d_out, kOutElems, compute_stream_);
    ASSERT_EQ(cudaStreamSynchronize(compute_stream_), cudaSuccess);

    std::vector<uint8_t> dummy(64U * 64U * 3U, 128U);
    uint32_t patches = 0U;
    uint32_t merged = 0U;

    // 1. Empty images.
    EXPECT_EQ(QwenViT::validate_images(cfg, {}, patches, merged), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(QwenViT::encode(cfg, packed.host_src, {}, d_out, *scratch_, *cublas_, *cublas_state_,
                              compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);

    // 2. Non-32-multiple height or width.
    const std::array<QwenVisionImageInput, 1U> bad_w{
        {{.rgb8_host = dummy.data(), .height = 64U, .width = 48U}}};
    const std::array<QwenVisionImageInput, 1U> bad_h{
        {{.rgb8_host = dummy.data(), .height = 48U, .width = 64U}}};
    EXPECT_EQ(QwenViT::validate_images(cfg, bad_w, patches, merged), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(QwenViT::validate_images(cfg, bad_h, patches, merged), WARP_ERR_INVALID_ARG);

    // 3. Oversized > 65,536 patches (single image 4128x4096 = 66,048 patches, and 2x 4096x4096).
    const std::array<QwenVisionImageInput, 1U> too_big{
        {{.rgb8_host = dummy.data(), .height = 4128U, .width = 4096U}}};
    const std::array<QwenVisionImageInput, 2U> too_big_sum{{
        {.rgb8_host = dummy.data(), .height = 4096U, .width = 4096U},
        {.rgb8_host = dummy.data(), .height = 32U, .width = 32U},
    }};
    EXPECT_EQ(QwenViT::validate_images(cfg, too_big, patches, merged), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(QwenViT::validate_images(cfg, too_big_sum, patches, merged), WARP_ERR_INVALID_ARG);

    // 4. Null rgb8_host, null d_out_embeds, misaligned d_out_embeds, null streams.
    const std::array<QwenVisionImageInput, 1U> null_img{
        {{.rgb8_host = nullptr, .height = 64U, .width = 64U}}};
    const std::array<QwenVisionImageInput, 1U> ok_img{
        {{.rgb8_host = dummy.data(), .height = 64U, .width = 64U}}};
    EXPECT_EQ(QwenViT::validate_images(cfg, null_img, patches, merged), WARP_ERR_INVALID_ARG);
    EXPECT_EQ(QwenViT::encode(cfg, packed.host_src, ok_img, nullptr, *scratch_, *cublas_,
                              *cublas_state_, compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(QwenViT::encode(cfg, packed.host_src, ok_img, d_out + 1, *scratch_, *cublas_,
                              *cublas_state_, compute_stream_, copy_stream_),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(QwenViT::encode(cfg, packed.host_src, ok_img, d_out, *scratch_, *cublas_,
                              *cublas_state_, nullptr, copy_stream_),
              WARP_ERR_INVALID_ARG);
    EXPECT_EQ(QwenViT::encode(cfg, packed.host_src, ok_img, d_out, *scratch_, *cublas_,
                              *cublas_state_, compute_stream_, nullptr),
              WARP_ERR_INVALID_ARG);

    // Verify sentinel output untouched and 0 leaked pages.
    EXPECT_EQ(scratch_->encoder_mapped_pages(), 0U);
    std::vector<__nv_bfloat16> check(kOutElems);
    ASSERT_EQ(cudaMemcpy(check.data(), d_out, kOutElems * sizeof(__nv_bfloat16),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (const __nv_bfloat16 v : check) {
        ASSERT_EQ(bf16_to_u16(v), kSentinelBf16Bits);
    }

    // 5. Static source audit: zero cudaDeviceSynchronize, PipelineARuntime, or WarpFile in
    //    src/encoders/qwen_vit/.
    const std::filesystem::path enc_dir =
        std::filesystem::path(WARP_SOURCE_DIR) / "src" / "encoders" / "qwen_vit";
    ASSERT_TRUE(std::filesystem::is_directory(enc_dir));
    int scanned = 0;
    for (const auto& entry : std::filesystem::directory_iterator(enc_dir)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string ext = entry.path().extension().string();
        if (ext != ".hpp" && ext != ".cu" && ext != ".cuh" && ext != ".cpp") {
            continue;
        }
        ++scanned;
        std::ifstream in(entry.path());
        ASSERT_TRUE(in.good()) << entry.path();
        const std::string content((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
        EXPECT_EQ(content.find("cudaDeviceSynchronize"), std::string::npos)
            << "forbidden cudaDeviceSynchronize found in " << entry.path();
        EXPECT_EQ(content.find("pipeline_a_runtime"), std::string::npos)
            << "forbidden PipelineARuntime coupling in " << entry.path();
        EXPECT_EQ(content.find("warp_format"), std::string::npos)
            << "forbidden WarpFile coupling in " << entry.path();
    }
    EXPECT_GE(scanned, 5);
}

} // namespace
} // namespace warp::encoders::qwen_vit
