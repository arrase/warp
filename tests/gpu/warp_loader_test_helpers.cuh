#pragma once

#include "warpinfer/warp_loader.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace warpinfer::loader_test {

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
    ScopedTempDir(ScopedTempDir&&) = delete;
    ScopedTempDir& operator=(ScopedTempDir&&) = delete;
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
    ScopedCudaStream(ScopedCudaStream&&) = delete;
    ScopedCudaStream& operator=(ScopedCudaStream&&) = delete;
};

template <typename ByteT = uint8_t>
__global__ void copy_bytes_kernel(const ByteT* src, ByteT* dst, size_t count) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < count; i += stride) {
        dst[i] = src[i];
    }
}

inline void launch_copy_bytes(const void* dev_src, void* dev_dst, size_t count) {
    constexpr unsigned int kBlock = 256U;
    const unsigned int grid =
        static_cast<unsigned int>(std::min<size_t>((count + kBlock - 1U) / kBlock, 4096U));
    ASSERT_GT(grid, 0U);
    copy_bytes_kernel<<<grid, kBlock>>>(static_cast<const uint8_t*>(dev_src),
                                        static_cast<uint8_t*>(dev_dst), count);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

inline std::vector<std::byte> make_pattern_bytes(size_t count, uint8_t seed) {
    std::vector<std::byte> data(count);
    for (size_t i = 0; i < count; ++i) {
        data[i] = static_cast<std::byte>(((i * 131ULL) + seed) & 0xFFULL);
    }
    return data;
}

inline void write_test_warp(const std::filesystem::path& path,
                            std::span<const std::byte> dense_payload) {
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

struct SyntheticTensorSpec {
    std::string name;
    DType dtype = DType::BF16;
    std::vector<uint64_t> shape;
    TensorPlacement placement = TensorPlacement::Skip;
    std::vector<std::byte> bytes;
};

inline SyntheticTensorSpec make_tensor_spec(std::string name, DType dtype,
                                            std::vector<uint64_t> shape, TensorPlacement placement,
                                            uint8_t seed) {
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

inline void write_safetensors_shard(const std::filesystem::path& path,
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

} // namespace warpinfer::loader_test
