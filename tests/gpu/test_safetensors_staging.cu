#include "vmm_test_helpers.cuh"
#include "warp_loader_test_helpers.cuh"

#include "warp/vmm.hpp"
#include "warp/vmm_arenas.hpp"
#include "warp/warp_loader.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace warp {
namespace {

using loader_test::launch_copy_bytes;
using loader_test::make_tensor_spec;
using loader_test::ScopedTempDir;
using loader_test::SyntheticTensorSpec;
using loader_test::write_safetensors_shard;

TEST(WarpLoaderGpuTest, SafetensorsCudaStagingMultiDtypeShardedRouting) {
    ScopedTempDir nvme_tmp(std::filesystem::current_path());

    // Two shards covering BF16, F32, I32, U8, F8_E4M3 and all 4 placement routes.
    std::vector<SyntheticTensorSpec> shard0;
    shard0.push_back(make_tensor_spec("model.embed_tokens.weight", DType::BF16, {128U, 64U},
                                      TensorPlacement::PinnedHostMapped, 11U));
    shard0.push_back(make_tensor_spec("model.layers.0.weight_fp8", DType::F8_E4M3, {96U, 128U},
                                      TensorPlacement::Vram, 23U));
    shard0.push_back(make_tensor_spec("visual.encoder.weight", DType::BF16, {64U, 32U},
                                      TensorPlacement::Skip, 37U));
    shard0.push_back(
        make_tensor_spec("model.layers.0.norm", DType::F32, {37U}, TensorPlacement::Vram, 43U));

    std::vector<SyntheticTensorSpec> shard1;
    shard1.push_back(make_tensor_spec("model.layers.1.indices", DType::I32, {33U},
                                      TensorPlacement::PinnedHostPortable, 53U));
    shard1.push_back(make_tensor_spec("model.layers.1.packed_u8", DType::U8, {517U},
                                      TensorPlacement::PinnedHostPortable, 61U));
    shard1.push_back(make_tensor_spec("model.layers.1.embed_aux", DType::F32, {17U},
                                      TensorPlacement::PinnedHostMapped, 71U));
    shard1.push_back(make_tensor_spec("model.layers.1.dense_f32", DType::F32, {64U, 32U},
                                      TensorPlacement::Vram, 83U));
    shard1.push_back(
        make_tensor_spec("visual.projector.bias", DType::F32, {16U}, TensorPlacement::Skip, 89U));

    const std::string shard0_name = "model-00001-of-00002.safetensors";
    const std::string shard1_name = "model-00002-of-00002.safetensors";
    write_safetensors_shard(nvme_tmp.path / shard0_name, shard0);
    write_safetensors_shard(nvme_tmp.path / shard1_name, shard1);

    std::string index_json = "{\"weight_map\":{";
    bool first = true;
    auto append_entries = [&](const std::vector<SyntheticTensorSpec>& specs,
                              const std::string& shard_file) {
        for (const SyntheticTensorSpec& spec : specs) {
            if (!first) {
                index_json += ",";
            }
            first = false;
            index_json += "\"";
            index_json += spec.name;
            index_json += "\":\"";
            index_json += shard_file;
            index_json += "\"";
        }
    };
    append_entries(shard0, shard0_name);
    append_entries(shard1, shard1_name);
    index_json += "}}";

    {
        std::ofstream idx_out(nvme_tmp.path / "model.safetensors.index.json", std::ios::trunc);
        ASSERT_TRUE(idx_out.is_open());
        idx_out << index_json;
        ASSERT_TRUE(idx_out.good());
    }

    auto ckpt_res = SafetensorsCheckpoint::open(nvme_tmp.path);
    ASSERT_TRUE(ckpt_res.ok()) << ckpt_res.error;
    ASSERT_EQ(ckpt_res.value->shard_count(), 2U);

    StringMap<const SyntheticTensorSpec*> expected_by_name;
    uint64_t expected_vram_bytes = 0;
    uint64_t expected_portable_bytes = 0;
    uint64_t expected_mapped_bytes = 0;
    uint64_t expected_skipped_bytes = 0;

    auto register_expected = [&](const std::vector<SyntheticTensorSpec>& specs) {
        for (const SyntheticTensorSpec& spec : specs) {
            expected_by_name.emplace(spec.name, &spec);
            switch (spec.placement) {
            case TensorPlacement::Vram:
                expected_vram_bytes += spec.bytes.size();
                break;
            case TensorPlacement::PinnedHostPortable:
                expected_portable_bytes += spec.bytes.size();
                break;
            case TensorPlacement::PinnedHostMapped:
                expected_mapped_bytes += spec.bytes.size();
                break;
            case TensorPlacement::Skip:
                expected_skipped_bytes += spec.bytes.size();
                break;
            }
        }
    };
    register_expected(shard0);
    register_expected(shard1);

    const TensorPlacementFn route = [](const TensorInfo& info) -> TensorPlacement {
        if (info.name.starts_with("visual.")) {
            return TensorPlacement::Skip;
        }
        if (info.name.find("embed") != std::string::npos) {
            return TensorPlacement::PinnedHostMapped;
        }
        if (info.dtype == DType::I32 || info.dtype == DType::U8) {
            return TensorPlacement::PinnedHostPortable;
        }
        return TensorPlacement::Vram;
    };

    // Use 4 KiB staging slots to exercise multi-chunk double-buffered H2D streaming.
    SafetensorsStagingOptions opts;
    opts.staging_slot_bytes = kWarpAlign4K;
    opts.advise_dontneed = true;

    auto staged_res = SafetensorsCudaStaging::load(*ckpt_res.value, route, opts);
    ASSERT_TRUE(staged_res.ok()) << staged_res.error;
    const StagedSafetensorsResult& staged = *staged_res.value;

    EXPECT_EQ(staged.stats.vram_tensors, 3U);
    EXPECT_EQ(staged.stats.vram_bytes, expected_vram_bytes);
    EXPECT_EQ(staged.stats.pinned_portable_tensors, 2U);
    EXPECT_EQ(staged.stats.pinned_portable_bytes, expected_portable_bytes);
    EXPECT_EQ(staged.stats.pinned_mapped_tensors, 2U);
    EXPECT_EQ(staged.stats.pinned_mapped_bytes, expected_mapped_bytes);
    EXPECT_EQ(staged.stats.skipped_tensors, 2U);
    EXPECT_EQ(staged.stats.skipped_bytes, expected_skipped_bytes);
    // Coalesced range flushes: 3 VRAM ranges (2 non-contiguous in shard 0 + 1 in shard 1)
    // + 2 post-join host ranges (1 in shard 0 + 3 contiguous tensors merged into 1 in shard 1).
    EXPECT_EQ(staged.stats.madvise_calls, 5U);
    EXPECT_GE(staged.stats.madvise_calls, 1U);

    EXPECT_EQ(staged.find("visual.encoder.weight"), nullptr);
    EXPECT_EQ(staged.find("visual.projector.bias"), nullptr);
    EXPECT_EQ(staged.tensors.size(), 7U);

    EXPECT_TRUE(staged.pinned_portable_arena.is_registered());
    EXPECT_EQ(staged.pinned_portable_arena.device_ptr(), nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(staged.pinned_portable_arena.data()) % kWarpAlign2M, 0U);

    EXPECT_TRUE(staged.pinned_mapped_arena.is_registered());
    ASSERT_NE(staged.pinned_mapped_arena.device_ptr(), nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(staged.pinned_mapped_arena.data()) % kWarpAlign2M, 0U);

    for (const auto& [name, spec_ptr] : expected_by_name) {
        const SyntheticTensorSpec& spec = *spec_ptr;
        const StagedTensorView* view = staged.find(name);
        if (spec.placement == TensorPlacement::Skip) {
            EXPECT_EQ(view, nullptr) << "skipped tensor should be absent: " << name;
            continue;
        }

        ASSERT_NE(view, nullptr) << "missing staged tensor: " << name;
        EXPECT_EQ(view->dtype, spec.dtype);
        EXPECT_EQ(view->shape, spec.shape);
        EXPECT_EQ(view->nbytes, spec.bytes.size());
        EXPECT_EQ(view->placement, spec.placement);
        EXPECT_EQ(view->arena_offset % kWarpPlaneAlign, 0ULL) << "misaligned offset for " << name;

        if (spec.placement == TensorPlacement::Vram) {
            EXPECT_EQ(view->host_ptr, nullptr);
            ASSERT_NE(view->device_ptr, nullptr);
            std::vector<std::byte> host_copy(spec.bytes.size());
            ASSERT_EQ(cudaMemcpy(host_copy.data(), view->device_ptr, spec.bytes.size(),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(std::memcmp(host_copy.data(), spec.bytes.data(), spec.bytes.size()), 0)
                << "VRAM mismatch for " << name;
        } else if (spec.placement == TensorPlacement::PinnedHostPortable) {
            ASSERT_NE(view->host_ptr, nullptr);
            EXPECT_EQ(view->device_ptr, nullptr);
            EXPECT_EQ(std::memcmp(view->host_ptr, spec.bytes.data(), spec.bytes.size()), 0)
                << "PinnedHostPortable mismatch for " << name;
        } else if (spec.placement == TensorPlacement::PinnedHostMapped) {
            ASSERT_NE(view->host_ptr, nullptr);
            ASSERT_NE(view->device_ptr, nullptr);
            EXPECT_EQ(std::memcmp(view->host_ptr, spec.bytes.data(), spec.bytes.size()), 0)
                << "PinnedHostMapped host mismatch for " << name;

            auto dev_check = CudaDeviceArena::allocate(spec.bytes.size());
            ASSERT_TRUE(dev_check.ok()) << dev_check.error;
            launch_copy_bytes(view->device_ptr, dev_check.value->data(), spec.bytes.size());

            std::vector<std::byte> gpu_readback(spec.bytes.size());
            ASSERT_EQ(cudaMemcpy(gpu_readback.data(), dev_check.value->data(), spec.bytes.size(),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(std::memcmp(gpu_readback.data(), spec.bytes.data(), spec.bytes.size()), 0)
                << "PinnedHostMapped GPU zero-copy mismatch for " << name;
        }
    }
}

TEST(WarpLoaderGpuTest, SafetensorsCudaStagingLargeParallelHostCopy) {
    ScopedTempDir nvme_tmp(std::filesystem::current_path());

    std::vector<SyntheticTensorSpec> specs;
    // > 8 MiB host tensors exercise multi-chunk parallel copy tasks across std::jthread workers.
    specs.push_back(make_tensor_spec("model.embed_tokens.weight", DType::BF16, {9216U, 1024U},
                                     TensorPlacement::PinnedHostMapped, 31U));
    specs.push_back(make_tensor_spec("model.experts.packed", DType::U8,
                                     {(10ULL * 1024ULL * 1024ULL) + 123ULL},
                                     TensorPlacement::PinnedHostPortable, 59U));
    specs.push_back(make_tensor_spec("model.layers.0.proj", DType::BF16, {512U, 512U},
                                     TensorPlacement::Vram, 79U));

    const auto shard_path = nvme_tmp.path / "model.safetensors";
    write_safetensors_shard(shard_path, specs);

    auto ckpt_res = SafetensorsCheckpoint::open(shard_path);
    ASSERT_TRUE(ckpt_res.ok()) << ckpt_res.error;

    const TensorPlacementFn route = [](const TensorInfo& info) -> TensorPlacement {
        if (info.name.find("embed") != std::string::npos) {
            return TensorPlacement::PinnedHostMapped;
        }
        if (info.name.find("experts") != std::string::npos) {
            return TensorPlacement::PinnedHostPortable;
        }
        return TensorPlacement::Vram;
    };

    auto staged_res = SafetensorsCudaStaging::load(*ckpt_res.value, route);
    ASSERT_TRUE(staged_res.ok()) << staged_res.error;
    const StagedSafetensorsResult& staged = *staged_res.value;

    EXPECT_EQ(staged.stats.vram_tensors, 1U);
    EXPECT_EQ(staged.stats.pinned_portable_tensors, 1U);
    EXPECT_EQ(staged.stats.pinned_mapped_tensors, 1U);
    // 1 VRAM range flush + 1 post-join host range flush (2 contiguous host tensors merged).
    EXPECT_EQ(staged.stats.madvise_calls, 2U);

    const StagedTensorView* embed_view = staged.find("model.embed_tokens.weight");
    ASSERT_NE(embed_view, nullptr);
    ASSERT_NE(embed_view->host_ptr, nullptr);
    ASSERT_NE(embed_view->device_ptr, nullptr);
    EXPECT_EQ(std::memcmp(embed_view->host_ptr, specs[0].bytes.data(), specs[0].bytes.size()), 0);

    auto dev_check = CudaDeviceArena::allocate(specs[0].bytes.size());
    ASSERT_TRUE(dev_check.ok()) << dev_check.error;
    launch_copy_bytes(embed_view->device_ptr, dev_check.value->data(), specs[0].bytes.size());
    std::vector<std::byte> gpu_readback(specs[0].bytes.size());
    ASSERT_EQ(cudaMemcpy(gpu_readback.data(), dev_check.value->data(), specs[0].bytes.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(gpu_readback.data(), specs[0].bytes.data(), specs[0].bytes.size()), 0);

    const StagedTensorView* experts_view = staged.find("model.experts.packed");
    ASSERT_NE(experts_view, nullptr);
    ASSERT_NE(experts_view->host_ptr, nullptr);
    EXPECT_EQ(experts_view->device_ptr, nullptr);
    EXPECT_EQ(std::memcmp(experts_view->host_ptr, specs[1].bytes.data(), specs[1].bytes.size()), 0);

    const StagedTensorView* vram_view = staged.find("model.layers.0.proj");
    ASSERT_NE(vram_view, nullptr);
    ASSERT_NE(vram_view->device_ptr, nullptr);
    std::vector<std::byte> vram_readback(specs[2].bytes.size());
    ASSERT_EQ(cudaMemcpy(vram_readback.data(), vram_view->device_ptr, specs[2].bytes.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(vram_readback.data(), specs[2].bytes.data(), specs[2].bytes.size()), 0);
}

TEST(WarpLoaderGpuTest, SafetensorsCudaStagingCoalesces500SmallVramTensors) {
    ScopedTempDir nvme_tmp(std::filesystem::current_path());

    constexpr size_t kTensorCount = 500U;
    std::vector<SyntheticTensorSpec> specs;
    specs.reserve(kTensorCount);
    uint64_t expected_vram_bytes = 0;

    for (size_t i = 0; i < kTensorCount; ++i) {
        const uint64_t nbytes = 4ULL + ((static_cast<uint64_t>(i) * 17ULL) % 253ULL);
        const auto seed = static_cast<uint8_t>((i * 29U + 7U) & 0xFFU);
        specs.push_back(make_tensor_spec("model.small." + std::to_string(i), DType::U8, {nbytes},
                                         TensorPlacement::Vram, seed));
        expected_vram_bytes += nbytes;
    }

    const auto shard_path = nvme_tmp.path / "small_tensors.safetensors";
    write_safetensors_shard(shard_path, specs);

    auto ckpt_res = SafetensorsCheckpoint::open(shard_path);
    ASSERT_TRUE(ckpt_res.ok()) << ckpt_res.error;

    const TensorPlacementFn route = [](const TensorInfo&) -> TensorPlacement {
        return TensorPlacement::Vram;
    };

    // 500 tensors * 256 B alignment (~125 KiB) with 64 KiB slot exercises both small-tensor
    // coalescing and multi-batch double-buffered H2D transfers.
    SafetensorsStagingOptions opts;
    opts.staging_slot_bytes = 64ULL * 1024ULL;
    opts.advise_dontneed = true;

    auto staged_res = SafetensorsCudaStaging::load(*ckpt_res.value, route, opts);
    ASSERT_TRUE(staged_res.ok()) << staged_res.error;
    const StagedSafetensorsResult& staged = *staged_res.value;

    EXPECT_EQ(staged.stats.vram_tensors, kTensorCount);
    EXPECT_EQ(staged.stats.vram_bytes, expected_vram_bytes);
    EXPECT_EQ(staged.stats.madvise_calls, 1U);
    ASSERT_NE(staged.vram_arena.data(), nullptr);
    ASSERT_GT(staged.vram_arena.size(), 0U);

    const auto* const vram_base = static_cast<const std::byte*>(staged.vram_arena.data());
    std::vector<std::byte> readback;
    for (const SyntheticTensorSpec& spec : specs) {
        const StagedTensorView* view = staged.find(spec.name);
        ASSERT_NE(view, nullptr) << "missing staged tensor: " << spec.name;
        EXPECT_EQ(view->nbytes, spec.bytes.size());
        EXPECT_EQ(view->arena_offset % kWarpPlaneAlign, 0ULL);
        EXPECT_EQ(view->device_ptr, vram_base + view->arena_offset);
        readback.assign(spec.bytes.size(), std::byte{0xA5});
        ASSERT_EQ(cudaMemcpy(readback.data(), view->device_ptr, spec.bytes.size(),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(std::memcmp(readback.data(), spec.bytes.data(), spec.bytes.size()), 0)
            << "VRAM mismatch for " << spec.name;
    }
}

TEST(WarpLoaderGpuTest, SafetensorsCudaStagingExternalVramVirtualArenaAndNegativeControls) {
    ScopedTempDir nvme_tmp(std::filesystem::current_path());

    // Total VRAM payload (~2.25 MiB) spans across a 2 MiB VMM page boundary alongside a mapped
    // host tensor and a skipped tensor.
    std::vector<SyntheticTensorSpec> specs;
    specs.push_back(make_tensor_spec("model.layers.0.large_weight", DType::BF16, {1024U, 1024U},
                                     TensorPlacement::Vram, 17U));
    specs.push_back(make_tensor_spec("model.layers.1.tail_weight", DType::F32, {65536U},
                                     TensorPlacement::Vram, 41U));
    specs.push_back(make_tensor_spec("model.embed_tokens.weight", DType::BF16, {64U, 64U},
                                     TensorPlacement::PinnedHostMapped, 73U));
    specs.push_back(
        make_tensor_spec("visual.skip.weight", DType::F32, {32U}, TensorPlacement::Skip, 97U));

    const auto shard_path = nvme_tmp.path / "external_vram.safetensors";
    write_safetensors_shard(shard_path, specs);

    auto ckpt_res = SafetensorsCheckpoint::open(shard_path);
    ASSERT_TRUE(ckpt_res.ok()) << ckpt_res.error;

    const TensorPlacementFn route = [](const TensorInfo& info) -> TensorPlacement {
        if (info.name.starts_with("visual.")) {
            return TensorPlacement::Skip;
        }
        if (info.name.find("embed") != std::string::npos) {
            return TensorPlacement::PinnedHostMapped;
        }
        return TensorPlacement::Vram;
    };

    // 1. Negative controls: null callback, allocator error, null pointer, and misaligned pointer.
    {
        const auto null_cb =
            SafetensorsCudaStaging::load_into_external_vram(*ckpt_res.value, route, {});
        EXPECT_FALSE(null_cb.ok());
        EXPECT_NE(null_cb.error.find("alloc_vram"), std::string::npos) << null_cb.error;

        const auto alloc_err = SafetensorsCudaStaging::load_into_external_vram(
            *ckpt_res.value, route,
            [](size_t) -> Result<void*> { return Result<void*>::failure("injected vram oom"); });
        EXPECT_FALSE(alloc_err.ok());
        EXPECT_NE(alloc_err.error.find("injected vram oom"), std::string::npos) << alloc_err.error;

        const auto null_ptr = SafetensorsCudaStaging::load_into_external_vram(
            *ckpt_res.value, route,
            [](size_t) -> Result<void*> { return Result<void*>::success(nullptr); });
        EXPECT_FALSE(null_ptr.ok());
        EXPECT_NE(null_ptr.error.find("null pointer"), std::string::npos) << null_ptr.error;

        const auto misaligned = SafetensorsCudaStaging::load_into_external_vram(
            *ckpt_res.value, route, [](size_t) -> Result<void*> {
                return Result<void*>::success(
                    reinterpret_cast<void*>(static_cast<uintptr_t>(0x100000ULL + 64ULL)));
            });
        EXPECT_FALSE(misaligned.ok());
        EXPECT_NE(misaligned.error.find("256-byte aligned"), std::string::npos) << misaligned.error;
    }

    // 2. Real VirtualArena external-VRAM staging (0 cudaMalloc, sentinel pre-fill, bit-exact D2H).
    const auto ops_out = make_cuda_vmm_driver_ops(0);
    ASSERT_TRUE(ops_out.ok()) << ops_out.error;
    vmm_test::ScopedCudaStream stream;
    ASSERT_EQ(stream.create_non_blocking(), cudaSuccess);

    PhysicalPageReservoirConfig res_cfg{};
    res_cfg.max_pages = 4ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(*ops_out.value, res_cfg);
    ASSERT_TRUE(res_out.ok()) << res_out.error;
    std::unique_ptr<PhysicalPageReservoir> reservoir = std::move(*res_out.value);

    StreamQuiescer quiescer(*ops_out.value);
    vmm_test::ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    ASSERT_EQ(stream_reg.register_now(), WARP_OK);

    VirtualArena arena;
    size_t allocated_vram_bytes = 0U;
    auto alloc_from_vmm = [&](size_t vram_bytes) -> Result<void*> {
        allocated_vram_bytes = vram_bytes;
        const auto va_bytes_res = round_up_vmm_size(vram_bytes, kVmmPageBytes);
        if (!va_bytes_res.ok()) {
            return Result<void*>::failure(va_bytes_res.error);
        }
        VirtualArenaConfig arena_cfg{};
        arena_cfg.virtual_bytes = *va_bytes_res.value;
        arena_cfg.trailing_guard_pages = 1U;
        auto arena_out = VirtualArena::create(*reservoir, quiescer, arena_cfg);
        if (!arena_out.ok()) {
            return Result<void*>::failure(arena_out.error);
        }
        arena = std::move(*arena_out.value);
        if (const warp_status_t st = arena.map_range(0U, arena.usable_pages()); st != WARP_OK) {
            return Result<void*>::failure("VirtualArena::map_range failed");
        }
        void* const base = vmm_test::device_ptr_cast<void>(arena.base_va());
        if (const cudaError_t err = cudaMemset(base, 0xA5, arena.usable_bytes());
            err != cudaSuccess) {
            return Result<void*>::failure("cudaMemset sentinel pre-fill failed");
        }
        return Result<void*>::success(base);
    };

    std::array<uint64_t, 2> vram_offsets{};
    {
        SafetensorsStagingOptions opts;
        opts.staging_slot_bytes = 256ULL * 1024ULL;
        opts.advise_dontneed = true;

        auto staged_res = SafetensorsCudaStaging::load_into_external_vram(*ckpt_res.value, route,
                                                                          alloc_from_vmm, opts);
        ASSERT_TRUE(staged_res.ok()) << staged_res.error;
        const StagedSafetensorsResult& staged = *staged_res.value;

        // Zero cudaMalloc via CudaDeviceArena; vram_base points directly to VirtualArena base_va.
        EXPECT_EQ(staged.vram_arena.data(), nullptr);
        EXPECT_EQ(staged.vram_arena.size(), 0U);
        void* const expected_base = vmm_test::device_ptr_cast<void>(arena.base_va());
        EXPECT_EQ(staged.vram_base, expected_base);
        EXPECT_GT(allocated_vram_bytes, kVmmPageBytes);
        EXPECT_EQ(arena.mapped_pages(), 2U);

        EXPECT_EQ(staged.stats.vram_tensors, 2U);
        EXPECT_EQ(staged.stats.pinned_mapped_tensors, 1U);
        EXPECT_EQ(staged.stats.skipped_tensors, 1U);

        for (size_t i = 0U; i < 2U; ++i) {
            const StagedTensorView* view = staged.find(specs[i].name);
            ASSERT_NE(view, nullptr);
            EXPECT_EQ(view->arena_offset % kWarpPlaneAlign, 0ULL);
            EXPECT_EQ(view->device_ptr,
                      static_cast<std::byte*>(expected_base) + view->arena_offset);
            vram_offsets[i] = view->arena_offset;

            std::vector<std::byte> readback(specs[i].bytes.size(), std::byte{0x5A});
            ASSERT_EQ(cudaMemcpy(readback.data(), view->device_ptr, specs[i].bytes.size(),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(std::memcmp(readback.data(), specs[i].bytes.data(), specs[i].bytes.size()), 0)
                << "External VirtualArena VRAM mismatch for " << specs[i].name;
        }

        const StagedTensorView* embed_view = staged.find(specs[2].name);
        ASSERT_NE(embed_view, nullptr);
        ASSERT_NE(embed_view->host_ptr, nullptr);
        EXPECT_EQ(std::memcmp(embed_view->host_ptr, specs[2].bytes.data(), specs[2].bytes.size()),
                  0);
    }

    // Non-owning lifetime verification: VirtualArena bytes remain intact after staged is destroyed.
    const auto* const arena_bytes = vmm_test::device_ptr_cast<const std::byte>(arena.base_va());
    for (size_t i = 0U; i < 2U; ++i) {
        std::vector<std::byte> readback(specs[i].bytes.size(), std::byte{0x5A});
        ASSERT_EQ(cudaMemcpy(readback.data(), arena_bytes + vram_offsets[i], specs[i].bytes.size(),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(std::memcmp(readback.data(), specs[i].bytes.data(), specs[i].bytes.size()), 0)
            << "VirtualArena data altered after StagedSafetensorsResult destruction for "
            << specs[i].name;
    }
}

} // namespace
} // namespace warp
