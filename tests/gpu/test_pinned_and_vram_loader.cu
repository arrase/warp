#include "warp_loader_test_helpers.cuh"

#include "warpinfer/warp_loader.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace warpinfer {
namespace {

using loader_test::launch_copy_bytes;
using loader_test::make_pattern_bytes;
using loader_test::ScopedCudaStream;
using loader_test::ScopedTempDir;
using loader_test::write_test_warp;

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
