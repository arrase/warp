#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

struct DeviceBuffer {
    uint8_t* ptr = nullptr;

    DeviceBuffer() = default;
    ~DeviceBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    bool alloc(std::size_t bytes) { return cudaMalloc(&ptr, bytes) == cudaSuccess; }
};

__global__ void read_byte_kernel(const uint8_t* src, std::size_t offset, uint8_t* sink) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *sink = src[offset];
    }
}

int run_clean() {
    constexpr std::size_t kSize = 64;
    DeviceBuffer buf;
    DeviceBuffer sink;
    if (!buf.alloc(kSize) || !sink.alloc(1)) {
        return 1;
    }
    if (cudaMemset(buf.ptr, 0x2A, kSize) != cudaSuccess) {
        return 1;
    }

    read_byte_kernel<<<1, 1>>>(buf.ptr, 16, sink.ptr);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return 1;
    }

    uint8_t host_val = 0;
    if (cudaMemcpy(&host_val, sink.ptr, 1, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return 1;
    }
    return host_val == 0x2A ? 0 : 1;
}

int run_red_control() {
    constexpr std::size_t kSize = 17;
    DeviceBuffer buf;
    DeviceBuffer sink;
    if (!buf.alloc(kSize) || !sink.alloc(1)) {
        return 1;
    }
    if (cudaMemset(buf.ptr, 0x11, kSize) != cudaSuccess) {
        return 1;
    }

    // Intentional 1-byte over-read immediately past the 17-byte allocation.
    read_byte_kernel<<<1, 1>>>(buf.ptr, kSize, sink.ptr);
    const cudaError_t launch_err = cudaGetLastError();
    const cudaError_t err = (launch_err != cudaSuccess) ? launch_err : cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : 1;
}

int run_band_control() {
    constexpr std::size_t kTwoMiB = 2U * 1024U * 1024U;
    DeviceBuffer buf_a;
    DeviceBuffer buf_b;
    DeviceBuffer sink;

    // Allocate both 2 MiB buffers back-to-back so CUDA's 2 MiB allocator places
    // them contiguously when --padding is disabled, and separated by the guard
    // band when --padding 65536 is active.
    if (!buf_a.alloc(kTwoMiB) || !buf_b.alloc(kTwoMiB) || !sink.alloc(1)) {
        return 1;
    }
    if (cudaMemset(buf_a.ptr, 0x33, kTwoMiB) != cudaSuccess ||
        cudaMemset(buf_b.ptr, 0x44, kTwoMiB) != cudaSuccess) {
        return 1;
    }

    const auto addr_a = reinterpret_cast<std::uintptr_t>(buf_a.ptr);
    const auto addr_b = reinterpret_cast<std::uintptr_t>(buf_b.ptr);
    const uint8_t* lower = (addr_a < addr_b) ? buf_a.ptr : buf_b.ptr;
    const uint8_t* upper = (lower == buf_a.ptr) ? buf_b.ptr : buf_a.ptr;
    const uint8_t expected_byte = (upper == buf_b.ptr) ? 0x44U : 0x33U;

    // Intentional 1-byte over-read into the boundary between adjacent 2 MiB allocations.
    read_byte_kernel<<<1, 1>>>(lower, kTwoMiB, sink.ptr);
    const cudaError_t launch_err = cudaGetLastError();
    const cudaError_t err = (launch_err != cudaSuccess) ? launch_err : cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        return 1;
    }

    const std::uintptr_t stride =
        reinterpret_cast<std::uintptr_t>(upper) - reinterpret_cast<std::uintptr_t>(lower);
    if (stride != kTwoMiB) {
        std::fprintf(stderr,
                     "band_control: expected contiguous 2 MiB allocations (stride %zu, got %zu)\n",
                     kTwoMiB, static_cast<std::size_t>(stride));
        return 1;
    }

    uint8_t host_val = 0;
    if (cudaMemcpy(&host_val, sink.ptr, 1, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "band_control: cudaMemcpy of sink failed\n");
        return 1;
    }
    if (host_val != expected_byte) {
        std::fprintf(stderr, "band_control: expected masked read 0x%02x, got 0x%02x\n",
                     static_cast<unsigned>(expected_byte), static_cast<unsigned>(host_val));
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        return run_clean();
    }
    if (argc == 2 && std::strcmp(argv[1], "--red-control") == 0) {
        return run_red_control();
    }
    if (argc == 2 && std::strcmp(argv[1], "--band-control") == 0) {
        return run_band_control();
    }

    std::fprintf(stderr, "Usage: %s [--red-control | --band-control]\n", argv[0]);
    return 2;
}
