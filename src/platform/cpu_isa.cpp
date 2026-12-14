#include "warpinfer/cpu_isa.hpp"

#include <cpuid.h>

namespace warpinfer {
namespace {

constexpr uint32_t kLeaf1EcxFma = 1U << 12U;
constexpr uint32_t kLeaf1EcxOsxsave = 1U << 27U;
constexpr uint32_t kLeaf1EcxAvx = 1U << 28U;
constexpr uint32_t kLeaf1EcxF16c = 1U << 29U;
constexpr uint32_t kLeaf1EcxAvx2Prereqs =
    kLeaf1EcxFma | kLeaf1EcxOsxsave | kLeaf1EcxAvx | kLeaf1EcxF16c;

constexpr uint64_t kXcr0SseAvxMask = 0x06U;
constexpr uint32_t kLeaf7EbxAvx2 = 1U << 5U;
constexpr uint32_t kLeaf7Sub1EaxAvxVnni = 1U << 4U;

} // namespace

CpuIsa detect_cpu_isa(const CpuIdSnapshot& snapshot) noexcept {
    if (snapshot.max_basic_leaf < 7U) {
        return CpuIsa::SSE2;
    }
    if ((snapshot.leaf1_ecx & kLeaf1EcxAvx2Prereqs) != kLeaf1EcxAvx2Prereqs) {
        return CpuIsa::SSE2;
    }
    if ((snapshot.xcr0 & kXcr0SseAvxMask) != kXcr0SseAvxMask) {
        return CpuIsa::SSE2;
    }
    if ((snapshot.leaf7_0_ebx & kLeaf7EbxAvx2) == 0U) {
        return CpuIsa::SSE2;
    }
    if (snapshot.leaf7_0_eax >= 1U && (snapshot.leaf7_1_eax & kLeaf7Sub1EaxAvxVnni) != 0U) {
        return CpuIsa::AVX2_VNNI;
    }
    return CpuIsa::AVX2;
}

CpuIsa detect_cpu_isa() noexcept {
    CpuIdSnapshot snapshot{};
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;

    __cpuid_count(0U, 0U, eax, ebx, ecx, edx);
    snapshot.max_basic_leaf = eax;

    if (snapshot.max_basic_leaf >= 1U) {
        __cpuid_count(1U, 0U, eax, ebx, ecx, edx);
        snapshot.leaf1_ecx = ecx;
    }

    if ((snapshot.leaf1_ecx & kLeaf1EcxOsxsave) != 0U) {
        uint32_t lo = 0;
        uint32_t hi = 0;
        // Inline xgetbv avoids -mxsave so this TU stays strictly baseline x86-64 SSE2.
        __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0U));
        snapshot.xcr0 = (static_cast<uint64_t>(hi) << 32U) | lo;
    }

    if (snapshot.max_basic_leaf >= 7U) {
        __cpuid_count(7U, 0U, eax, ebx, ecx, edx);
        snapshot.leaf7_0_eax = eax;
        snapshot.leaf7_0_ebx = ebx;

        if (snapshot.leaf7_0_eax >= 1U) {
            __cpuid_count(7U, 1U, eax, ebx, ecx, edx);
            snapshot.leaf7_1_eax = eax;
        }
    }

    return detect_cpu_isa(snapshot);
}

std::string_view cpu_isa_name(CpuIsa isa) noexcept {
    switch (isa) {
    case CpuIsa::SSE2:
        return "SSE2";
    case CpuIsa::AVX2:
        return "AVX2";
    case CpuIsa::AVX2_VNNI:
        return "AVX2+VNNI";
    }
    return "SSE2";
}

} // namespace warpinfer
