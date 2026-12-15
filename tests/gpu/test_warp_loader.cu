#include "warpinfer/warp_loader.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace warpinfer {
namespace {

struct ScopedTempDir {
    std::filesystem::path path;

    explicit ScopedTempDir(const std::filesystem::path& base_dir) {
        static std::atomic<uint64_t> counter{0};
        const uint64_t id = counter.fetch_add(1U, std::memory_order_relaxed);
        path = base_dir / ("warpinfer_gpu_loader_test_" + std::to_string(::getpid()) + "_" +
                           std::to_string(id));
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

struct ScopedCudaStream {
    cudaStream_t stream = nullptr;

    ScopedCudaStream() = default;
    ~ScopedCudaStream() {
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
        }
    }

    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
};

__global__ void copy_bytes_kernel(const uint8_t* src, uint8_t* dst, size_t count) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < count; i += stride) {
        dst[i] = src[i];
    }
}

void launch_copy_bytes(const void* dev_src, void* dev_dst, size_t count) {
    constexpr unsigned int kBlock = 256U;
    const unsigned int grid =
        static_cast<unsigned int>(std::min<size_t>((count + kBlock - 1U) / kBlock, 4096U));
    ASSERT_GT(grid, 0U);
    copy_bytes_kernel<<<grid, kBlock>>>(static_cast<const uint8_t*>(dev_src),
                                        static_cast<uint8_t*>(dev_dst), count);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

std::vector<std::byte> make_pattern_bytes(size_t count, uint8_t seed) {
    std::vector<std::byte> data(count);
    for (size_t i = 0; i < count; ++i) {
        data[i] = static_cast<std::byte>(((i * 131ULL) + seed) & 0xFFULL);
    }
    return data;
}

void write_test_warp(const std::filesystem::path& path, std::span<const std::byte> dense_payload) {
    auto writer_res = WarpWriter::create(path, WarpArchId::GEMMA4_UNIFIED);
    ASSERT_TRUE(writer_res.ok()) << writer_res.error;
    WarpWriter& writer = *writer_res.value;

    const std::string meta_json = R"({"schema_version":1,"model_id":"gpu-loader-test"})";
    auto meta_sec =
        writer.write_section("meta", kWarpAlign4K, std::as_bytes(std::span<const char>(meta_json)));
    ASSERT_TRUE(meta_sec.ok()) << meta_sec.error;

    auto dense_sec = writer.write_section("dense", kWarpAlign2M, dense_payload);
    ASSERT_TRUE(dense_sec.ok()) << dense_sec.error;

    auto summary = writer.finalize();
    ASSERT_TRUE(summary.ok()) << summary.error;
}

bool probe_direct_io_supported(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    alignas(kWarpAlign4K) std::array<std::byte, kWarpAlign4K> probe_buf{};
    const ssize_t got = ::pread(fd, probe_buf.data(), probe_buf.size(), 0);
    ::close(fd);
    return got == static_cast<ssize_t>(probe_buf.size());
}

void expect_direct_io_stats(const WarpReadStats& stats, bool direct_supported) {
    if (direct_supported) {
        EXPECT_TRUE(stats.used_direct_io);
        EXPECT_FALSE(stats.fell_back_to_buffered);
    } else {
        EXPECT_FALSE(stats.used_direct_io);
        EXPECT_TRUE(stats.fell_back_to_buffered);
    }
}

struct SyntheticTensorSpec {
    std::string name;
    DType dtype = DType::BF16;
    std::vector<uint64_t> shape;
    TensorPlacement placement = TensorPlacement::Skip;
    std::vector<std::byte> bytes;
};

SyntheticTensorSpec make_tensor_spec(std::string name, DType dtype, std::vector<uint64_t> shape,
                                     TensorPlacement placement, uint8_t seed) {
    uint64_t elems = 1ULL;
    for (uint64_t dim : shape) {
        elems *= dim;
    }
    const auto nbytes = static_cast<size_t>(elems * dtype_size(dtype));
    SyntheticTensorSpec spec;
    spec.name = std::move(name);
    spec.dtype = dtype;
    spec.shape = std::move(shape);
    spec.placement = placement;
    spec.bytes = make_pattern_bytes(nbytes, seed);
    return spec;
}

void write_safetensors_shard(const std::filesystem::path& path,
                             const std::vector<SyntheticTensorSpec>& specs) {
    std::string header = "{";
    std::vector<std::byte> payload;
    uint64_t offset = 0;

    for (size_t i = 0; i < specs.size(); ++i) {
        const SyntheticTensorSpec& spec = specs[i];
        if (i > 0U) {
            header += ",";
        }
        header += "\"";
        header += spec.name;
        header += "\":{\"dtype\":\"";
        header += dtype_name(spec.dtype);
        header += "\",\"shape\":[";
        for (size_t d = 0; d < spec.shape.size(); ++d) {
            if (d > 0U) {
                header += ",";
            }
            header += std::to_string(spec.shape[d]);
        }
        const uint64_t end = offset + spec.bytes.size();
        header += "],\"data_offsets\":[";
        header += std::to_string(offset);
        header += ",";
        header += std::to_string(end);
        header += "]}";
        payload.insert(payload.end(), spec.bytes.begin(), spec.bytes.end());
        offset = end;
    }
    header += "}";

    const uint64_t header_len = header.size();
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open()) << "failed to create shard " << path;
    out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (!payload.empty()) {
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
    ASSERT_TRUE(out.good()) << "failed to write shard " << path;
}

TEST(WarpLoaderGpuTest, PinnedLoaderPostReadPortableDirectOnNvme) {
    ScopedTempDir nvme_tmp(std::filesystem::current_path());
    const auto warp_path = nvme_tmp.path / "pinned_post_portable.warp";

    const std::vector<std::byte> payload =
        make_pattern_bytes((3ULL * 1024ULL * 1024ULL) + 137ULL, 19U);
    write_test_warp(warp_path, payload);
    const bool direct_supported = probe_direct_io_supported(warp_path);

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;

    PinnedLoadOptions opts;
    opts.num_threads = 2U;
    opts.register_mode = HostRegisterMode::Portable;
    opts.register_order = RegisterOrder::PostRead;
    opts.read_mode = WarpReadMode::DirectWithFallback;

    auto arena_res = PinnedWarpLoader::load_section(*wf_res.value, "dense", opts);
    ASSERT_TRUE(arena_res.ok()) << arena_res.error;
    const PinnedWarpArena& arena = *arena_res.value;

    EXPECT_TRUE(arena.is_registered());
    EXPECT_EQ(arena.device_ptr(), nullptr);
    EXPECT_EQ(arena.size(), payload.size());
    EXPECT_EQ(arena.mapped_size(), round_up_u64(payload.size(), kWarpAlign4K));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(arena.data()) % kWarpAlign2M, 0U);
    expect_direct_io_stats(arena.read_stats(), direct_supported);
    EXPECT_EQ(arena.read_stats().bytes_read, arena.mapped_size());
    EXPECT_EQ(std::memcmp(arena.data(), payload.data(), payload.size()), 0);

    // Verify async H2D DMA from the registered host arena.
    auto vram_res = CudaDeviceArena::allocate(payload.size());
    ASSERT_TRUE(vram_res.ok()) << vram_res.error;

    ScopedCudaStream scoped_stream;
    ASSERT_EQ(cudaStreamCreateWithFlags(&scoped_stream.stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(vram_res.value->data(), arena.data(), payload.size(),
                              cudaMemcpyHostToDevice, scoped_stream.stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(scoped_stream.stream), cudaSuccess);

    std::vector<std::byte> roundtrip(payload.size());
    ASSERT_EQ(cudaMemcpy(roundtrip.data(), vram_res.value->data(), payload.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(roundtrip.data(), payload.data(), payload.size()), 0);
}

TEST(WarpLoaderGpuTest, PinnedLoaderPostReadPortableMappedZeroCopyKernelOnNvme) {
    ScopedTempDir nvme_tmp(std::filesystem::current_path());
    const auto warp_path = nvme_tmp.path / "pinned_post_mapped.warp";

    const std::vector<std::byte> payload =
        make_pattern_bytes((2ULL * 1024ULL * 1024ULL) + 257ULL, 41U);
    write_test_warp(warp_path, payload);
    const bool direct_supported = probe_direct_io_supported(warp_path);

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;

    PinnedLoadOptions opts;
    opts.num_threads = 2U;
    opts.register_mode = HostRegisterMode::PortableMapped;
    opts.register_order = RegisterOrder::PostRead;
    opts.read_mode = WarpReadMode::DirectWithFallback;

    auto arena_res = PinnedWarpLoader::load_section(*wf_res.value, "dense", opts);
    ASSERT_TRUE(arena_res.ok()) << arena_res.error;
    const PinnedWarpArena& arena = *arena_res.value;

    EXPECT_TRUE(arena.is_registered());
    ASSERT_NE(arena.device_ptr(), nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(arena.data()) % kWarpAlign2M, 0U);
    expect_direct_io_stats(arena.read_stats(), direct_supported);
    EXPECT_EQ(std::memcmp(arena.data(), payload.data(), payload.size()), 0);

    // Launch GPU kernel reading directly from mapped host device_ptr into VRAM.
    auto vram_out = CudaDeviceArena::allocate(payload.size());
    ASSERT_TRUE(vram_out.ok()) << vram_out.error;

    launch_copy_bytes(arena.device_ptr(), vram_out.value->data(), payload.size());

    std::vector<std::byte> host_out(payload.size());
    ASSERT_EQ(
        cudaMemcpy(host_out.data(), vram_out.value->data(), payload.size(), cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(std::memcmp(host_out.data(), payload.data(), payload.size()), 0);
}

TEST(WarpLoaderGpuTest, PinnedLoaderPreReadPortableOnNvme) {
    ScopedTempDir nvme_tmp(std::filesystem::current_path());
    const auto warp_path = nvme_tmp.path / "pinned_pre_portable.warp";

    const std::vector<std::byte> payload =
        make_pattern_bytes((2ULL * 1024ULL * 1024ULL) + 73ULL, 73U);
    write_test_warp(warp_path, payload);
    const bool direct_supported = probe_direct_io_supported(warp_path);

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;

    PinnedLoadOptions opts;
    opts.num_threads = 2U;
    opts.register_mode = HostRegisterMode::Portable;
    opts.register_order = RegisterOrder::PreRead;
    opts.read_mode = WarpReadMode::DirectWithFallback;

    auto arena_res = PinnedWarpLoader::load_section(*wf_res.value, "dense", opts);
    ASSERT_TRUE(arena_res.ok()) << arena_res.error;
    const PinnedWarpArena& arena = *arena_res.value;

    EXPECT_TRUE(arena.is_registered());
    EXPECT_EQ(arena.device_ptr(), nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(arena.data()) % kWarpAlign2M, 0U);
    expect_direct_io_stats(arena.read_stats(), direct_supported);
    EXPECT_EQ(std::memcmp(arena.data(), payload.data(), payload.size()), 0);
}

TEST(WarpLoaderGpuTest, PinnedLoaderTmpfsBehaviorOnDevShm) {
    ASSERT_TRUE(std::filesystem::is_directory("/dev/shm"));
    ScopedTempDir shm_tmp("/dev/shm");
    const auto shm_path = shm_tmp.path / "pinned_tmpfs.warp";

    const std::vector<std::byte> payload =
        make_pattern_bytes((2ULL * 1024ULL * 1024ULL) + 513ULL, 97U);
    write_test_warp(shm_path, payload);

    const bool direct_supported_on_tmpfs = probe_direct_io_supported(shm_path);

    auto wf_res = WarpFile::open(shm_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;

    PinnedLoadOptions opts;
    opts.num_threads = 2U;
    opts.register_mode = HostRegisterMode::Portable;
    opts.register_order = RegisterOrder::PostRead;
    opts.read_mode = WarpReadMode::DirectWithFallback;

    auto arena_res = PinnedWarpLoader::load_section(*wf_res.value, "dense", opts);
    ASSERT_TRUE(arena_res.ok()) << arena_res.error;
    const PinnedWarpArena& arena = *arena_res.value;

    EXPECT_TRUE(arena.is_registered());
    EXPECT_EQ(reinterpret_cast<uintptr_t>(arena.data()) % kWarpAlign2M, 0U);
    EXPECT_EQ(arena.read_stats().bytes_read, arena.mapped_size());
    if (!direct_supported_on_tmpfs) {
        EXPECT_TRUE(arena.read_stats().fell_back_to_buffered);
        EXPECT_FALSE(arena.read_stats().used_direct_io);
    } else {
        EXPECT_TRUE(arena.read_stats().used_direct_io || arena.read_stats().fell_back_to_buffered);
    }
    EXPECT_EQ(std::memcmp(arena.data(), payload.data(), payload.size()), 0);
}

TEST(WarpLoaderGpuTest, WarpVramStreamerDirectOnNvmeAndTmpfsOnDevShm) {
    ScopedTempDir nvme_tmp(std::filesystem::current_path());
    const auto warp_path = nvme_tmp.path / "vram_stream.warp";

    // 6 MiB + 311 B -> 4 chunks with 2 MiB slot_bytes (exercises double-buffering + partial tail).
    const std::vector<std::byte> payload =
        make_pattern_bytes((6ULL * 1024ULL * 1024ULL) + 311ULL, 127U);
    write_test_warp(warp_path, payload);
    const bool direct_supported = probe_direct_io_supported(warp_path);

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;

    auto vram_res = CudaDeviceArena::allocate(payload.size());
    ASSERT_TRUE(vram_res.ok()) << vram_res.error;

    VramStreamOptions opts;
    opts.num_threads = 2U;
    opts.slot_bytes = 2ULL * 1024ULL * 1024ULL;
    opts.read_mode = WarpReadMode::DirectWithFallback;

    auto stream_res = WarpVramStreamer::stream_section(
        *wf_res.value, "dense", vram_res.value->data(), vram_res.value->size(), opts);
    ASSERT_TRUE(stream_res.ok()) << stream_res.error;
    expect_direct_io_stats(*stream_res.value, direct_supported);
    EXPECT_EQ(stream_res.value->bytes_read, round_up_u64(payload.size(), kWarpAlign4K));

    std::vector<std::byte> host_back(payload.size());
    ASSERT_EQ(cudaMemcpy(host_back.data(), vram_res.value->data(), payload.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(host_back.data(), payload.data(), payload.size()), 0);

    // Stream identical file from /dev/shm (tmpfs).
    ASSERT_TRUE(std::filesystem::is_directory("/dev/shm"));
    ScopedTempDir shm_tmp("/dev/shm");
    const auto shm_path = shm_tmp.path / "vram_stream_tmpfs.warp";
    std::filesystem::copy_file(warp_path, shm_path);

    const bool direct_supported_on_tmpfs = probe_direct_io_supported(shm_path);

    auto shm_wf = WarpFile::open(shm_path);
    ASSERT_TRUE(shm_wf.ok()) << shm_wf.error;

    ASSERT_EQ(cudaMemset(vram_res.value->data(), 0, vram_res.value->size()), cudaSuccess);

    auto shm_stream = WarpVramStreamer::stream_section(
        *shm_wf.value, "dense", vram_res.value->data(), vram_res.value->size(), opts);
    ASSERT_TRUE(shm_stream.ok()) << shm_stream.error;
    EXPECT_EQ(shm_stream.value->bytes_read, round_up_u64(payload.size(), kWarpAlign4K));
    if (!direct_supported_on_tmpfs) {
        EXPECT_TRUE(shm_stream.value->fell_back_to_buffered);
        EXPECT_FALSE(shm_stream.value->used_direct_io);
    } else {
        EXPECT_TRUE(shm_stream.value->used_direct_io || shm_stream.value->fell_back_to_buffered);
    }

    std::ranges::fill(host_back, std::byte{0});
    ASSERT_EQ(cudaMemcpy(host_back.data(), vram_res.value->data(), payload.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(host_back.data(), payload.data(), payload.size()), 0);
}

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

TEST(WarpLoaderGpuTest, ValidationAndMoveOwnership) {
    EXPECT_FALSE(PinnedWarpArena::allocate_unregistered(0U).ok());
    EXPECT_FALSE(CudaDeviceArena::allocate(0U).ok());

    auto arena_a = PinnedWarpArena::allocate_unregistered(8192U);
    ASSERT_TRUE(arena_a.ok()) << arena_a.error;
    ASSERT_TRUE(arena_a.value->register_with_cuda(HostRegisterMode::Portable).ok());
    EXPECT_FALSE(arena_a.value->register_with_cuda(HostRegisterMode::Portable).ok());

    PinnedWarpArena arena_b;
    arena_b = std::move(*arena_a.value);
    EXPECT_TRUE(arena_b.is_registered());
    EXPECT_EQ(arena_b.size(), 8192U);

    auto dev_a = CudaDeviceArena::allocate(8192U);
    ASSERT_TRUE(dev_a.ok()) << dev_a.error;
    CudaDeviceArena dev_b;
    dev_b = std::move(*dev_a.value);
    EXPECT_NE(dev_b.data(), nullptr);
    EXPECT_EQ(dev_b.size(), 8192U);

    ScopedTempDir nvme_tmp(std::filesystem::current_path());
    const auto warp_path = nvme_tmp.path / "validate.warp";
    const std::vector<std::byte> payload = make_pattern_bytes(8192U, 5U);
    write_test_warp(warp_path, payload);

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;

    EXPECT_FALSE(PinnedWarpLoader::load_section(*wf_res.value, "missing").ok());
    EXPECT_FALSE(PinnedWarpLoader::load_range(*wf_res.value, 128U, 4096U).ok());
    EXPECT_FALSE(
        WarpVramStreamer::stream_section(*wf_res.value, "dense", dev_b.data(), 1024U).ok());

    VramStreamOptions bad_slot_opts;
    bad_slot_opts.slot_bytes = 2048U;
    EXPECT_FALSE(WarpVramStreamer::create(bad_slot_opts).ok());
    EXPECT_FALSE(WarpVramStreamer::stream_section(*wf_res.value, "dense", dev_b.data(),
                                                  dev_b.size(), bad_slot_opts)
                     .ok());

    WarpVramStreamer uninit_streamer;
    EXPECT_FALSE(
        uninit_streamer.stream_section_into(*wf_res.value, "dense", dev_b.data(), dev_b.size())
            .ok());
}

TEST(WarpLoaderGpuTest, WarpVramStreamerSingleChunkAndWorkerCapping) {
    ScopedTempDir nvme_tmp(std::filesystem::current_path());
    const auto warp_path = nvme_tmp.path / "vram_small_chunks.warp";

    const std::vector<std::byte> payload = make_pattern_bytes((512ULL * 1024ULL) + 77ULL, 151U);
    write_test_warp(warp_path, payload);
    const bool direct_supported = probe_direct_io_supported(warp_path);

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;

    auto vram_res = CudaDeviceArena::allocate(payload.size());
    ASSERT_TRUE(vram_res.ok()) << vram_res.error;

    // 1 chunk -> 1 worker with 1 staging slot.
    VramStreamOptions single_chunk_opts;
    single_chunk_opts.num_threads = 4U;
    single_chunk_opts.slot_bytes = 2ULL * 1024ULL * 1024ULL;
    single_chunk_opts.read_mode = WarpReadMode::DirectWithFallback;

    auto res1 = WarpVramStreamer::stream_section(*wf_res.value, "dense", vram_res.value->data(),
                                                 vram_res.value->size(), single_chunk_opts);
    ASSERT_TRUE(res1.ok()) << res1.error;
    expect_direct_io_stats(*res1.value, direct_supported);
    EXPECT_EQ(res1.value->bytes_read, round_up_u64(payload.size(), kWarpAlign4K));

    std::vector<std::byte> host_back(payload.size());
    ASSERT_EQ(cudaMemcpy(host_back.data(), vram_res.value->data(), payload.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(host_back.data(), payload.data(), payload.size()), 0);

    // 3 chunks with 4 requested threads -> capped to 1 worker with 2 staging slots.
    ASSERT_EQ(cudaMemset(vram_res.value->data(), 0, vram_res.value->size()), cudaSuccess);
    VramStreamOptions three_chunk_opts;
    three_chunk_opts.num_threads = 4U;
    three_chunk_opts.slot_bytes = 256ULL * 1024ULL;
    three_chunk_opts.read_mode = WarpReadMode::DirectWithFallback;

    auto res3 = WarpVramStreamer::stream_section(*wf_res.value, "dense", vram_res.value->data(),
                                                 vram_res.value->size(), three_chunk_opts);
    ASSERT_TRUE(res3.ok()) << res3.error;
    expect_direct_io_stats(*res3.value, direct_supported);
    EXPECT_EQ(res3.value->bytes_read, round_up_u64(payload.size(), kWarpAlign4K));

    std::ranges::fill(host_back, std::byte{0});
    ASSERT_EQ(cudaMemcpy(host_back.data(), vram_res.value->data(), payload.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(host_back.data(), payload.data(), payload.size()), 0);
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

TEST(WarpLoaderGpuTest, WarpVramStreamerCapsExcessiveThreadCount) {
    ScopedTempDir nvme_tmp(std::filesystem::current_path());
    const auto warp_path = nvme_tmp.path / "vram_thread_cap.warp";

    const std::vector<std::byte> payload = make_pattern_bytes(512ULL * 1024ULL, 181U);
    write_test_warp(warp_path, payload);
    const bool direct_supported = probe_direct_io_supported(warp_path);

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;

    auto vram_res = CudaDeviceArena::allocate(payload.size());
    ASSERT_TRUE(vram_res.ok()) << vram_res.error;

    VramStreamOptions opts;
    opts.num_threads = 1000U;
    opts.slot_bytes = kWarpAlign4K;
    opts.read_mode = WarpReadMode::DirectWithFallback;

    auto stream_res = WarpVramStreamer::stream_section(
        *wf_res.value, "dense", vram_res.value->data(), vram_res.value->size(), opts);
    ASSERT_TRUE(stream_res.ok()) << stream_res.error;
    expect_direct_io_stats(*stream_res.value, direct_supported);
    EXPECT_EQ(stream_res.value->bytes_read, payload.size());

    std::vector<std::byte> host_back(payload.size());
    ASSERT_EQ(cudaMemcpy(host_back.data(), vram_res.value->data(), payload.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(host_back.data(), payload.data(), payload.size()), 0);
}

TEST(WarpLoaderGpuTest, WarpVramStreamerReusablePoolStreamsTwoSections) {
    EXPECT_EQ(VramStreamOptions{}.slot_bytes, 4ULL * 1024ULL * 1024ULL);

    ScopedTempDir nvme_tmp(std::filesystem::current_path());
    const auto warp_path = nvme_tmp.path / "vram_reusable_pool.warp";

    const std::vector<std::byte> emb_payload =
        make_pattern_bytes((2ULL * 1024ULL * 1024ULL) + 173ULL, 29U);
    const std::vector<std::byte> dense_payload =
        make_pattern_bytes((5ULL * 1024ULL * 1024ULL) + 319ULL, 83U);

    {
        auto writer_res = WarpWriter::create(warp_path, WarpArchId::GEMMA4_UNIFIED);
        ASSERT_TRUE(writer_res.ok()) << writer_res.error;
        WarpWriter& writer = *writer_res.value;

        const std::string meta_json = R"({"schema_version":1,"model_id":"reusable-streamer"})";
        ASSERT_TRUE(writer
                        .write_section("meta", kWarpAlign4K,
                                       std::as_bytes(std::span<const char>(meta_json)))
                        .ok());
        ASSERT_TRUE(writer.write_section("embeddings", kWarpAlign2M, emb_payload).ok());
        ASSERT_TRUE(writer.write_section("dense", kWarpAlign2M, dense_payload).ok());
        ASSERT_TRUE(writer.finalize().ok());
    }

    const bool direct_supported = probe_direct_io_supported(warp_path);

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;

    VramStreamOptions opts;
    opts.num_threads = 2U;
    opts.slot_bytes = 2ULL * 1024ULL * 1024ULL;
    opts.read_mode = WarpReadMode::DirectWithFallback;

    auto streamer_res = WarpVramStreamer::create(opts);
    ASSERT_TRUE(streamer_res.ok()) << streamer_res.error;
    WarpVramStreamer streamer;
    streamer = std::move(*streamer_res.value);

    auto vram_emb = CudaDeviceArena::allocate(emb_payload.size());
    ASSERT_TRUE(vram_emb.ok()) << vram_emb.error;
    auto res1 = streamer.stream_section_into(*wf_res.value, "embeddings", vram_emb.value->data(),
                                             vram_emb.value->size());
    ASSERT_TRUE(res1.ok()) << res1.error;
    expect_direct_io_stats(*res1.value, direct_supported);
    EXPECT_EQ(res1.value->bytes_read, round_up_u64(emb_payload.size(), kWarpAlign4K));

    std::vector<std::byte> emb_back(emb_payload.size());
    ASSERT_EQ(cudaMemcpy(emb_back.data(), vram_emb.value->data(), emb_payload.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(emb_back.data(), emb_payload.data(), emb_payload.size()), 0);

    auto vram_dense = CudaDeviceArena::allocate(dense_payload.size());
    ASSERT_TRUE(vram_dense.ok()) << vram_dense.error;
    auto res2 = streamer.stream_section_into(*wf_res.value, "dense", vram_dense.value->data(),
                                             vram_dense.value->size());
    ASSERT_TRUE(res2.ok()) << res2.error;
    expect_direct_io_stats(*res2.value, direct_supported);
    EXPECT_EQ(res2.value->bytes_read, round_up_u64(dense_payload.size(), kWarpAlign4K));

    std::vector<std::byte> dense_back(dense_payload.size());
    ASSERT_EQ(cudaMemcpy(dense_back.data(), vram_dense.value->data(), dense_payload.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(dense_back.data(), dense_payload.data(), dense_payload.size()), 0);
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

    std::vector<std::byte> arena_readback(staged.vram_arena.size());
    ASSERT_EQ(cudaMemcpy(arena_readback.data(), staged.vram_arena.data(), staged.vram_arena.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    const auto* const vram_base = static_cast<const std::byte*>(staged.vram_arena.data());
    for (const SyntheticTensorSpec& spec : specs) {
        const StagedTensorView* view = staged.find(spec.name);
        ASSERT_NE(view, nullptr) << "missing staged tensor: " << spec.name;
        EXPECT_EQ(view->nbytes, spec.bytes.size());
        EXPECT_EQ(view->arena_offset % kWarpPlaneAlign, 0ULL);
        EXPECT_EQ(view->device_ptr, vram_base + view->arena_offset);
        EXPECT_EQ(std::memcmp(arena_readback.data() + view->arena_offset, spec.bytes.data(),
                              spec.bytes.size()),
                  0)
            << "VRAM mismatch for " << spec.name;
    }
}

TEST(WarpLoaderGpuTest, PinnedWarpArenaPinRangeForwardsToCudaPinned) {
    constexpr size_t kSlice2M = kWarpAlign2M;
    constexpr size_t kTail = kWarpAlign4K;
    auto arena_res = PinnedWarpArena::allocate_unregistered(kSlice2M + kTail);
    ASSERT_TRUE(arena_res.ok()) << arena_res.error;
    PinnedWarpArena& arena = *arena_res.value;

    arena.data()[0] = std::byte{0x12U};
    arena.data()[kSlice2M] = std::byte{0x34U};

    EXPECT_FALSE(arena.is_registered());
    ASSERT_TRUE(arena.pin_range(0U, kSlice2M, HostRegisterMode::Portable).ok());
    EXPECT_FALSE(arena.is_registered());
    ASSERT_TRUE(arena.pin_range(kSlice2M, kTail, HostRegisterMode::Portable).ok());
    EXPECT_TRUE(arena.is_registered());
}

TEST(WarpLoaderGpuTest, PinnedLoaderMultiSlicePostReadPortableAndMappedOnNvme) {
    ScopedTempDir nvme_tmp(std::filesystem::current_path());
    const auto warp_path = nvme_tmp.path / "pinned_multislice_nvme.warp";

    // 2 full registration slices + 2 MiB + 137 B exercises 3-slice pipelined overlap and a
    // non-2MiB-multiple tail ending at mapped_size.
    constexpr size_t kSliceBytes = PinnedWarpLoader::kRegisterSliceBytes;
    const size_t payload_bytes = (2ULL * kSliceBytes) + (2ULL * kWarpAlign2M) + 137ULL;
    const std::vector<std::byte> payload = make_pattern_bytes(payload_bytes, 67U);
    write_test_warp(warp_path, payload);
    const bool direct_supported = probe_direct_io_supported(warp_path);

    auto wf_res = WarpFile::open(warp_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;

    // Portable (DMA-only) multi-slice PostRead load.
    {
        PinnedLoadOptions opts;
        opts.num_threads = 4U;
        opts.register_mode = HostRegisterMode::Portable;
        opts.register_order = RegisterOrder::PostRead;
        opts.read_mode = WarpReadMode::DirectWithFallback;

        auto arena_res = PinnedWarpLoader::load_section(*wf_res.value, "dense", opts);
        ASSERT_TRUE(arena_res.ok()) << arena_res.error;
        const PinnedWarpArena& arena = *arena_res.value;

        EXPECT_TRUE(arena.is_registered());
        EXPECT_EQ(arena.registered_ranges().size(), 3U);
        EXPECT_EQ(arena.device_ptr(), nullptr);
        EXPECT_EQ(arena.size(), payload.size());
        EXPECT_EQ(arena.mapped_size(), round_up_u64(payload.size(), kWarpAlign4K));
        EXPECT_EQ(reinterpret_cast<uintptr_t>(arena.data()) % kWarpAlign2M, 0U);
        expect_direct_io_stats(arena.read_stats(), direct_supported);
        EXPECT_EQ(arena.read_stats().bytes_read, arena.mapped_size());
        EXPECT_EQ(std::memcmp(arena.data(), payload.data(), payload.size()), 0);

        auto vram_res = CudaDeviceArena::allocate(payload.size());
        ASSERT_TRUE(vram_res.ok()) << vram_res.error;

        // CUDA forbids a single cudaMemcpyAsync from spanning separate cudaHostRegister ranges,
        // so enqueue one async H2D DMA per registered slice on the same stream.
        ScopedCudaStream scoped_stream;
        ASSERT_EQ(cudaStreamCreateWithFlags(&scoped_stream.stream, cudaStreamNonBlocking),
                  cudaSuccess);
        auto* const vram_bytes = static_cast<std::byte*>(vram_res.value->data());
        for (const std::span<std::byte> range : arena.registered_ranges()) {
            const auto off = static_cast<size_t>(range.data() - arena.data());
            const size_t copy_len = std::min<size_t>(range.size(), payload.size() - off);
            ASSERT_EQ(cudaMemcpyAsync(vram_bytes + off, range.data(), copy_len,
                                      cudaMemcpyHostToDevice, scoped_stream.stream),
                      cudaSuccess);
        }
        ASSERT_EQ(cudaStreamSynchronize(scoped_stream.stream), cudaSuccess);

        std::vector<std::byte> roundtrip(payload.size());
        ASSERT_EQ(cudaMemcpy(roundtrip.data(), vram_res.value->data(), payload.size(),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(std::memcmp(roundtrip.data(), payload.data(), payload.size()), 0);
    }

    // PortableMapped multi-slice PostRead load: verify contiguous device_ptr and GPU reads
    // across slice boundaries and the final tail.
    {
        PinnedLoadOptions opts;
        opts.num_threads = 4U;
        opts.register_mode = HostRegisterMode::PortableMapped;
        opts.register_order = RegisterOrder::PostRead;
        opts.read_mode = WarpReadMode::DirectWithFallback;

        auto arena_res = PinnedWarpLoader::load_section(*wf_res.value, "dense", opts);
        ASSERT_TRUE(arena_res.ok()) << arena_res.error;
        const PinnedWarpArena& arena = *arena_res.value;

        EXPECT_TRUE(arena.is_registered());
        ASSERT_EQ(arena.device_ptr(), arena.data());
        EXPECT_EQ(reinterpret_cast<uintptr_t>(arena.data()) % kWarpAlign2M, 0U);
        expect_direct_io_stats(arena.read_stats(), direct_supported);
        EXPECT_EQ(arena.read_stats().bytes_read, arena.mapped_size());
        EXPECT_EQ(std::memcmp(arena.data(), payload.data(), payload.size()), 0);

        constexpr size_t kWindowBytes = 64ULL * 1024ULL;
        const std::array<size_t, 4> window_offsets{{
            0U,
            kSliceBytes - (kWindowBytes / 2U),
            (2U * kSliceBytes) - (kWindowBytes / 2U),
            payload.size() - kWindowBytes,
        }};

        auto vram_win = CudaDeviceArena::allocate(kWindowBytes);
        ASSERT_TRUE(vram_win.ok()) << vram_win.error;
        std::vector<std::byte> host_win(kWindowBytes);

        const auto* const dev_base = static_cast<const std::byte*>(arena.device_ptr());
        for (const size_t off : window_offsets) {
            launch_copy_bytes(dev_base + off, vram_win.value->data(), kWindowBytes);
            ASSERT_EQ(cudaMemcpy(host_win.data(), vram_win.value->data(), kWindowBytes,
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(std::memcmp(host_win.data(), payload.data() + off, kWindowBytes), 0)
                << "zero-copy GPU mismatch at offset " << off;
        }
    }

    // BufferedOnly multi-slice PostRead load: exercises per-worker buffered fd + sequential
    // readahead across multiple 32 MiB registration slices.
    {
        PinnedLoadOptions opts;
        opts.num_threads = 4U;
        opts.register_mode = HostRegisterMode::Portable;
        opts.register_order = RegisterOrder::PostRead;
        opts.read_mode = WarpReadMode::BufferedOnly;

        auto arena_res = PinnedWarpLoader::load_section(*wf_res.value, "dense", opts);
        ASSERT_TRUE(arena_res.ok()) << arena_res.error;
        const PinnedWarpArena& arena = *arena_res.value;

        EXPECT_TRUE(arena.is_registered());
        EXPECT_EQ(arena.registered_ranges().size(), 3U);
        EXPECT_FALSE(arena.read_stats().used_direct_io);
        EXPECT_FALSE(arena.read_stats().fell_back_to_buffered);
        EXPECT_EQ(arena.read_stats().bytes_read, arena.mapped_size());
        EXPECT_EQ(std::memcmp(arena.data(), payload.data(), payload.size()), 0);
    }
}

TEST(WarpLoaderGpuTest, PinnedLoaderMultiSliceTmpfsFallbackOnDevShm) {
    ASSERT_TRUE(std::filesystem::is_directory("/dev/shm"));
    ScopedTempDir shm_tmp("/dev/shm");
    const auto shm_path = shm_tmp.path / "pinned_multislice_tmpfs.warp";

    constexpr size_t kSliceBytes = PinnedWarpLoader::kRegisterSliceBytes;
    const size_t payload_bytes = kSliceBytes + (2ULL * kWarpAlign2M) + 513ULL;
    const std::vector<std::byte> payload = make_pattern_bytes(payload_bytes, 109U);
    write_test_warp(shm_path, payload);

    const bool direct_supported_on_tmpfs = probe_direct_io_supported(shm_path);

    auto wf_res = WarpFile::open(shm_path);
    ASSERT_TRUE(wf_res.ok()) << wf_res.error;

    PinnedLoadOptions opts;
    opts.num_threads = 4U;
    opts.register_mode = HostRegisterMode::Portable;
    opts.register_order = RegisterOrder::PostRead;
    opts.read_mode = WarpReadMode::DirectWithFallback;

    auto arena_res = PinnedWarpLoader::load_section(*wf_res.value, "dense", opts);
    ASSERT_TRUE(arena_res.ok()) << arena_res.error;
    const PinnedWarpArena& arena = *arena_res.value;

    EXPECT_TRUE(arena.is_registered());
    EXPECT_EQ(reinterpret_cast<uintptr_t>(arena.data()) % kWarpAlign2M, 0U);
    EXPECT_EQ(arena.read_stats().bytes_read, arena.mapped_size());
    if (!direct_supported_on_tmpfs) {
        EXPECT_TRUE(arena.read_stats().fell_back_to_buffered);
        EXPECT_FALSE(arena.read_stats().used_direct_io);
    } else {
        EXPECT_TRUE(arena.read_stats().used_direct_io || arena.read_stats().fell_back_to_buffered);
    }
    EXPECT_EQ(std::memcmp(arena.data(), payload.data(), payload.size()), 0);
}

} // namespace
} // namespace warpinfer
