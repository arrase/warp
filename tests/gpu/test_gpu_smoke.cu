#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <vector>

namespace {

__global__ void scale_add_kernel(const float* in, float* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = in[idx] * 2.0f + 1.0f;
    }
}

} // namespace

TEST(GpuSmokeTest, RunsKernelOnBlackwell) {
    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    ASSERT_GT(device_count, 0);

    cudaDeviceProp prop{};
    ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);
    EXPECT_GE(prop.major, 12);

    constexpr int kCount = 256;
    std::vector<float> h_in(kCount);
    for (int i = 0; i < kCount; ++i) {
        h_in[i] = static_cast<float>(i);
    }

    float* d_in = nullptr;
    float* d_out = nullptr;
    ASSERT_EQ(cudaMalloc(&d_in, kCount * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_out, kCount * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_in, h_in.data(), kCount * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);

    scale_add_kernel<<<1, kCount>>>(d_in, d_out, kCount);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_out(kCount, 0.0f);
    ASSERT_EQ(cudaMemcpy(h_out.data(), d_out, kCount * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);

    ASSERT_EQ(cudaFree(d_out), cudaSuccess);
    ASSERT_EQ(cudaFree(d_in), cudaSuccess);

    for (int i = 0; i < kCount; ++i) {
        EXPECT_FLOAT_EQ(h_out[i], h_in[i] * 2.0f + 1.0f);
    }
}
