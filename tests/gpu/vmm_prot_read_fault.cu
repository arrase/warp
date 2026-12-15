#include "vmm_test_helpers.cuh"
#include "warpinfer/vmm.hpp"
#include "warpinfer/vmm_arenas.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <utility>

namespace {

using warpinfer::PhysicalPageReservoir;
using warpinfer::PhysicalPageReservoirConfig;
using warpinfer::StreamQuiescer;
using warpinfer::VirtualArena;
using warpinfer::VirtualArenaConfig;
using warpinfer::VmmAccessProt;
using warpinfer::VmmDevicePtr;
using warpinfer::VmmDriverOps;
using warpinfer::vmm_test::device_ptr_cast;
using warpinfer::vmm_test::ScopedCudaStream;
using warpinfer::vmm_test::ScopedDeviceBuffer;
using warpinfer::vmm_test::ScopedStreamRegistration;

__global__ void read_zero_page_byte_kernel(const uint8_t* src, uint8_t* dst) {
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *dst = *src;
    }
}

__global__ void write_zero_page_byte_kernel(uint8_t* dst) {
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        *dst = 0x42U;
    }
}

} // namespace

int main() {
    const auto ops_out = warpinfer::make_cuda_vmm_driver_ops(0);
    if (!ops_out.ok()) {
        std::fprintf(stderr, "vmm_prot_read_fault: make_cuda_vmm_driver_ops failed: %s\n",
                     ops_out.error.c_str());
        return 1;
    }
    const VmmDriverOps ops = *ops_out.value;

    ScopedCudaStream stream;
    if (const cudaError_t err = stream.create_non_blocking(); err != cudaSuccess) {
        std::fprintf(stderr, "vmm_prot_read_fault: cudaStreamCreateWithFlags failed: %s\n",
                     cudaGetErrorName(err));
        return 1;
    }

    PhysicalPageReservoirConfig res_cfg{};
    res_cfg.max_pages = 2ULL;
    res_cfg.init_stream = stream.handle();
    auto res_out = PhysicalPageReservoir::create(ops, res_cfg);
    if (!res_out.ok()) {
        std::fprintf(stderr, "vmm_prot_read_fault: PhysicalPageReservoir::create failed: %s\n",
                     res_out.error.c_str());
        return 1;
    }
    std::unique_ptr<PhysicalPageReservoir> reservoir = std::move(*res_out.value);

    StreamQuiescer quiescer(ops);
    ScopedStreamRegistration stream_reg(quiescer, stream.handle());
    if (const wi_status_t st = stream_reg.register_now(); st != WI_OK) {
        std::fprintf(stderr, "vmm_prot_read_fault: register_stream failed (%d)\n",
                     static_cast<int>(st));
        return 1;
    }

    VirtualArenaConfig arena_cfg{};
    arena_cfg.virtual_bytes = warpinfer::kVmmPageBytes;
    arena_cfg.trailing_guard_pages = 1U;
    auto arena_out = VirtualArena::create(*reservoir, quiescer, arena_cfg);
    if (!arena_out.ok()) {
        std::fprintf(stderr, "vmm_prot_read_fault: VirtualArena::create failed: %s\n",
                     arena_out.error.c_str());
        return 1;
    }
    VirtualArena arena = std::move(*arena_out.value);

    const VmmDevicePtr guard_va = arena.page_va(1U);
    VmmAccessProt guard_prot = VmmAccessProt::None;
    if (const wi_status_t st = ops.mem_get_access(ops.ctx, ops.device_index, guard_va, &guard_prot);
        st != WI_OK || guard_prot != VmmAccessProt::Read) {
        std::fprintf(stderr,
                     "vmm_prot_read_fault: expected PROT_READ on guard page (status=%d prot=%u)\n",
                     static_cast<int>(st), static_cast<unsigned>(guard_prot));
        return 1;
    }

    // Step 1: Verify the PROT_READ Zero-Page guard VA is mapped and reads exact 0x00 over 0xAA.
    ScopedDeviceBuffer sink;
    if (const cudaError_t err = sink.allocate(1U); err != cudaSuccess) {
        std::fprintf(stderr, "vmm_prot_read_fault: cudaMalloc sink failed: %s\n",
                     cudaGetErrorName(err));
        return 1;
    }
    if (const cudaError_t err = cudaMemsetAsync(sink.ptr(), 0xAA, 1U, stream.get());
        err != cudaSuccess) {
        std::fprintf(stderr, "vmm_prot_read_fault: sentinel cudaMemsetAsync failed: %s\n",
                     cudaGetErrorName(err));
        return 1;
    }

    read_zero_page_byte_kernel<<<1, 1, 0, stream.get()>>>(device_ptr_cast<const uint8_t>(guard_va),
                                                          sink.ptr());
    const cudaError_t read_launch_err = cudaGetLastError();
    const cudaError_t read_err =
        (read_launch_err != cudaSuccess) ? read_launch_err : cudaStreamSynchronize(stream.get());
    if (read_err != cudaSuccess) {
        std::fprintf(stderr, "vmm_prot_read_fault: PROT_READ verification read failed: %s\n",
                     cudaGetErrorName(read_err));
        return 1;
    }

    uint8_t host_val = 0xFFU;
    if (const cudaError_t err =
            cudaMemcpyAsync(&host_val, sink.ptr(), 1U, cudaMemcpyDeviceToHost, stream.get());
        err != cudaSuccess) {
        std::fprintf(stderr, "vmm_prot_read_fault: cudaMemcpyAsync D2H failed: %s\n",
                     cudaGetErrorName(err));
        return 1;
    }
    if (const cudaError_t err = cudaStreamSynchronize(stream.get()); err != cudaSuccess) {
        std::fprintf(stderr, "vmm_prot_read_fault: readback stream sync failed: %s\n",
                     cudaGetErrorName(err));
        return 1;
    }
    if (host_val != 0x00U) {
        std::fprintf(stderr,
                     "vmm_prot_read_fault: expected 0x00 from Zero-Page guard, got 0x%02x\n",
                     static_cast<unsigned>(host_val));
        return 1;
    }

    // Step 2: Deliberate GPU store directly to the PROT_READ Zero-Page VA must hardware-fault.
    write_zero_page_byte_kernel<<<1, 1, 0, stream.get()>>>(device_ptr_cast<uint8_t>(guard_va));
    const cudaError_t launch_err = cudaGetLastError();
    const cudaError_t sync_err = cudaStreamSynchronize(stream.get());
    const cudaError_t err = (launch_err != cudaSuccess) ? launch_err : sync_err;

    if (err != cudaErrorIllegalAddress) {
        std::fprintf(stderr,
                     "vmm_prot_read_fault: expected cudaErrorIllegalAddress (%d), got %s (%d)\n",
                     static_cast<int>(cudaErrorIllegalAddress), cudaGetErrorName(err),
                     static_cast<int>(err));
        return 1;
    }

    std::printf("[vmm_prot_read_fault] OK: PROT_READ Zero-Page write faulted with %s (%d)\n",
                cudaGetErrorName(err), static_cast<int>(err));
    return 0;
}
