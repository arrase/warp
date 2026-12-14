#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

__global__ void read_byte_kernel(const uint8_t* src, std::size_t offset, uint8_t* sink) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *sink = src[offset];
    }
}

int run_clean() {
    constexpr std::size_t kSize = 64;
    uint8_t* buf = nullptr;
    uint8_t* sink = nullptr;
    if (cudaMalloc(&buf, kSize) != cudaSuccess || cudaMalloc(&sink, 1) != cudaSuccess) {
        return 1;
    }
    if (cudaMemset(buf, 0x2A, kSize) != cudaSuccess) {
        return 1;
    }

    read_byte_kernel<<<1, 1>>>(buf, 16, sink);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return 1;
    }

    uint8_t host_val = 0;
    if (cudaMemcpy(&host_val, sink, 1, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return 1;
    }

    cudaFree(sink);
    cudaFree(buf);
    return host_val == 0x2A ? 0 : 1;
}

int run_red_control() {
    constexpr std::size_t kSize = 17;
    uint8_t* buf = nullptr;
    uint8_t* sink = nullptr;
    if (cudaMalloc(&buf, kSize) != cudaSuccess || cudaMalloc(&sink, 1) != cudaSuccess) {
        return 1;
    }
    if (cudaMemset(buf, 0x11, kSize) != cudaSuccess) {
        return 1;
    }

    // Intentional 1-byte over-read immediately past the 17-byte allocation.
    read_byte_kernel<<<1, 1>>>(buf, kSize, sink);
    const cudaError_t err = cudaDeviceSynchronize();

    cudaFree(sink);
    cudaFree(buf);
    return err == cudaSuccess ? 0 : 1;
}

int run_band_control() {
    constexpr std::size_t kTwoMiB = 2u * 1024u * 1024u;
    uint8_t* buf_a = nullptr;
    uint8_t* buf_b = nullptr;
    uint8_t* sink = nullptr;

    // Allocate both 2 MiB buffers back-to-back so CUDA's 2 MiB allocator places
    // them contiguously when --padding is disabled, and separated by the guard
    // band when --padding 65536 is active.
    if (cudaMalloc(&buf_a, kTwoMiB) != cudaSuccess || cudaMalloc(&buf_b, kTwoMiB) != cudaSuccess ||
        cudaMalloc(&sink, 1) != cudaSuccess) {
        return 1;
    }
    if (cudaMemset(buf_a, 0x33, kTwoMiB) != cudaSuccess ||
        cudaMemset(buf_b, 0x44, kTwoMiB) != cudaSuccess) {
        return 1;
    }

    const uint8_t* lower =
        (reinterpret_cast<std::uintptr_t>(buf_a) < reinterpret_cast<std::uintptr_t>(buf_b)) ? buf_a
                                                                                            : buf_b;

    // Intentional 1-byte over-read into the boundary between adjacent 2 MiB allocations.
    read_byte_kernel<<<1, 1>>>(lower, kTwoMiB, sink);
    const cudaError_t err = cudaDeviceSynchronize();

    cudaFree(sink);
    cudaFree(buf_b);
    cudaFree(buf_a);
    return err == cudaSuccess ? 0 : 1;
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
