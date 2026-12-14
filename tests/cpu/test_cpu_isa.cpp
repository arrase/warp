#include "warpinfer/cpu_isa.hpp"

#include <gtest/gtest.h>

namespace warpinfer {
namespace {

constexpr uint32_t kFma = 1u << 12;
constexpr uint32_t kOsxsave = 1u << 27;
constexpr uint32_t kAvx = 1u << 28;
constexpr uint32_t kF16c = 1u << 29;
constexpr uint32_t kAvx2 = 1u << 5;
constexpr uint32_t kAvxVnni = 1u << 4;

CpuIdSnapshot make_avx2_snapshot() {
    CpuIdSnapshot s{};
    s.max_basic_leaf = 7u;
    s.leaf1_ecx = kFma | kOsxsave | kAvx | kF16c;
    s.xcr0 = 0x06u;
    s.leaf7_0_eax = 0u;
    s.leaf7_0_ebx = kAvx2;
    s.leaf7_1_eax = 0u;
    return s;
}

TEST(CpuIsaTest, EmptySnapshotReturnsSse2) {
    EXPECT_EQ(detect_cpu_isa(CpuIdSnapshot{}), CpuIsa::SSE2);
}

TEST(CpuIsaTest, MissingMaxBasicLeaf7ReturnsSse2) {
    auto s = make_avx2_snapshot();
    s.max_basic_leaf = 6u;
    EXPECT_EQ(detect_cpu_isa(s), CpuIsa::SSE2);
}

TEST(CpuIsaTest, MissingEachLeaf1PrerequisiteReturnsSse2) {
    for (uint32_t bit : {kOsxsave, kAvx, kFma, kF16c}) {
        auto s = make_avx2_snapshot();
        s.leaf1_ecx &= ~bit;
        EXPECT_EQ(detect_cpu_isa(s), CpuIsa::SSE2);
    }
}

TEST(CpuIsaTest, MissingXcr0BitsReturnsSse2) {
    for (uint64_t xcr0 : {0x00u, 0x02u, 0x04u, 0x01u}) {
        auto s = make_avx2_snapshot();
        s.xcr0 = xcr0;
        EXPECT_EQ(detect_cpu_isa(s), CpuIsa::SSE2);
    }
}

TEST(CpuIsaTest, MissingAvx2BitReturnsSse2) {
    auto s = make_avx2_snapshot();
    s.leaf7_0_ebx = 0u;
    EXPECT_EQ(detect_cpu_isa(s), CpuIsa::SSE2);
}

TEST(CpuIsaTest, Avx2WithSubleaf0OnlyIgnoresLeaf7Sub1) {
    auto s = make_avx2_snapshot();
    s.leaf7_0_eax = 0u;
    s.leaf7_1_eax = kAvxVnni;
    EXPECT_EQ(detect_cpu_isa(s), CpuIsa::AVX2);
}

TEST(CpuIsaTest, Avx2WithSubleaf1WithoutVnniBitReturnsAvx2) {
    auto s = make_avx2_snapshot();
    s.leaf7_0_eax = 1u;
    s.leaf7_1_eax = ~kAvxVnni;
    EXPECT_EQ(detect_cpu_isa(s), CpuIsa::AVX2);
}

TEST(CpuIsaTest, Avx2VnniDetectedWhenAllBitsPresent) {
    auto s = make_avx2_snapshot();
    s.max_basic_leaf = 0x20u;
    s.xcr0 = 0xE7u;
    s.leaf7_0_eax = 1u;
    s.leaf7_1_eax = kAvxVnni;
    EXPECT_EQ(detect_cpu_isa(s), CpuIsa::AVX2_VNNI);
}

TEST(CpuIsaTest, AvxVnniWithoutAvx2PrerequisitesReturnsSse2) {
    auto s = make_avx2_snapshot();
    s.leaf7_0_eax = 1u;
    s.leaf7_1_eax = kAvxVnni;

    {
        auto missing_avx2 = s;
        missing_avx2.leaf7_0_ebx = 0u;
        EXPECT_EQ(detect_cpu_isa(missing_avx2), CpuIsa::SSE2);
    }
    {
        auto missing_f16c = s;
        missing_f16c.leaf1_ecx &= ~kF16c;
        EXPECT_EQ(detect_cpu_isa(missing_f16c), CpuIsa::SSE2);
    }
    {
        auto missing_xcr0 = s;
        missing_xcr0.xcr0 = 0x02u;
        EXPECT_EQ(detect_cpu_isa(missing_xcr0), CpuIsa::SSE2);
    }
}

TEST(CpuIsaTest, IsaNamesMatchCanonicalStrings) {
    EXPECT_EQ(cpu_isa_name(CpuIsa::SSE2), "SSE2");
    EXPECT_EQ(cpu_isa_name(CpuIsa::AVX2), "AVX2");
    EXPECT_EQ(cpu_isa_name(CpuIsa::AVX2_VNNI), "AVX2+VNNI");
}

TEST(CpuIsaTest, LiveHostDetectionIsValidAndDeterministic) {
    const CpuIsa first = detect_cpu_isa();
    const CpuIsa second = detect_cpu_isa();
    EXPECT_EQ(first, second);

    const std::string_view name = cpu_isa_name(first);
    EXPECT_TRUE(name == "SSE2" || name == "AVX2" || name == "AVX2+VNNI");
}

} // namespace
} // namespace warpinfer
