"""Unit and real-ELF CLI tests for tools/check_isa_isolation.py."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_isa_isolation  # noqa: E402
from check_isa_isolation import (  # noqa: E402
    InsnKind,
    TuKind,
    classify_instruction_bytes,
    classify_tu,
    is_binary_insn_allowed,
    load_allow,
    load_allow_text,
    parse_objdump_output,
    parse_weak_symbols,
)

SCRIPT_PATH = TOOLS_DIR / "check_isa_isolation.py"
DEFAULT_ALLOW_PATH = TOOLS_DIR / "isa_isolation.allow"


def _compile_object(src_path: Path, obj_path: Path, flags: list[str]) -> Path:
    gxx = shutil.which("g++")
    assert gxx is not None, "g++ is required for synthetic ELF tests"
    proc = subprocess.run(
        [gxx, "-std=c++20", "-O2", *flags, "-c", str(src_path), "-o", str(obj_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"g++ compile failed: {proc.stderr}"
    return obj_path


def _link_binary(obj_paths: list[Path], out_path: Path) -> Path:
    gxx = shutil.which("g++")
    assert gxx is not None, "g++ is required for synthetic ELF tests"
    proc = subprocess.run(
        [gxx, *(str(p) for p in obj_paths), "-o", str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"g++ link failed: {proc.stderr}"
    return out_path


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("moe_kernels_avx2_vnni.cpp.o", TuKind.AVX2_VNNI),
        ("moe_kernels_avx2_vnni.o", TuKind.AVX2_VNNI),
        ("moe_kernels_avx2.cpp.o", TuKind.AVX2),
        ("moe_kernels_avx2.o", TuKind.AVX2),
        ("moe_kernels_avx512.cpp.o", TuKind.AVX512),
        ("moe_kernels_avx512f.o", TuKind.AVX512),
        ("moe_kernels_avx512_vnni.cpp.o", TuKind.AVX512_VNNI),
        ("moe_kernels_avx512vnni.o", TuKind.AVX512_VNNI),
        ("moe_kernels_scalar.cpp.o", TuKind.BASELINE),
        ("cpu_isa.cpp.o", TuKind.BASELINE),
        ("foo_avx2_helper.cpp.o", TuKind.BASELINE),
        ("kernel.cu.o", TuKind.BASELINE),
    ],
)
def test_classify_tu_filename_precedence(filename: str, expected: TuKind) -> None:
    assert classify_tu(Path(filename)) == expected


@pytest.mark.parametrize(
    ("raw_bytes", "expected"),
    [
        # Empty / legacy-only / plain SSE2 / x86-64 scalar.
        ([], None),
        ([0x64, 0x67], None),
        ([0xF3, 0x0F, 0x1E, 0xFA], None),  # endbr64
        ([0x66, 0x0F, 0xEF, 0xC9], None),  # pxor %xmm1,%xmm1
        # Non-prefix 0x62 / 0xC4 / 0xC5 inside immediates or displacements must NOT trigger.
        ([0xB8, 0x00, 0xC5, 0xC4, 0x62], None),  # mov $0x62c4c500, %eax
        ([0x48, 0x8B, 0x87, 0x62, 0xC4, 0xC5, 0x00], None),  # mov 0xc5c462(%rdi), %rax
        ([0x66, 0x62, 0xF1, 0x7C, 0x48, 0x28, 0x00], None),  # 0x66 is NOT a legal pre-EVEX prefix
        ([0x48, 0xC4, 0xE2, 0x75, 0x50, 0x06], None),  # REX 0x48 is NOT a legal pre-VEX prefix
        # VEX2 and VEX3 (non-VNNI).
        ([0xC5, 0xFE, 0x6F, 0x0F], InsnKind.VEX),  # vmovdqu (%rdi),%ymm1
        ([0xC5, 0xF8, 0x77], InsnKind.VEX),  # vzeroupper
        ([0x67, 0xC5, 0xFE, 0x6F, 0x07], InsnKind.VEX),  # addr32 + VEX2
        ([0xC4, 0xE2, 0x7D, 0x58, 0x07], InsnKind.VEX),  # vpbroadcastd (map 0F38, opcode 0x58)
        ([0xC4, 0xE2, 0xFD, 0x50, 0x06], InsnKind.VEX),  # map 0F38, W=1 (not VEX_VNNI)
        ([0xC4, 0xE3, 0x75, 0x50, 0x06], InsnKind.VEX),  # map 0F3A (mmmmm=3), not map 0F38
        ([0xC4, 0xE2, 0x75], InsnKind.VEX),  # truncated 3-byte VEX3 stays safe
        # {vex} vpdp* (VEX_VNNI: 0xC4, mmmmm=0x02, W=0, opcode in 0x50..0x53).
        ([0xC4, 0xE2, 0x75, 0x50, 0x06], InsnKind.VEX_VNNI),  # {vex} vpdpbusd
        ([0xC4, 0xE2, 0x75, 0x51, 0x06], InsnKind.VEX_VNNI),  # {vex} vpdpbusds
        ([0xC4, 0xE2, 0x75, 0x52, 0x06], InsnKind.VEX_VNNI),  # {vex} vpdpwssd
        ([0xC4, 0xE2, 0x75, 0x53, 0x06], InsnKind.VEX_VNNI),  # {vex} vpdpwssds
        ([0x67, 0xC4, 0xE2, 0x75, 0x50, 0x06], InsnKind.VEX_VNNI),  # addr32 + {vex} vpdpbusd
        # EVEX bare and after every legal 64-bit legacy prefix (including 0x64, 0x65, 0x67).
        ([0x62, 0xF1, 0x7C, 0x48, 0x28, 0x00], InsnKind.EVEX),  # vmovaps (%rax),%zmm0
        ([0x62, 0xF2, 0x7D, 0x28, 0x50, 0xC2], InsnKind.EVEX),  # EVEX vpdpbusd (NOT VEX_VNNI)
        ([0x26, 0x62, 0xF1, 0x7C, 0x48, 0x28, 0x00], InsnKind.EVEX),
        ([0x2E, 0x62, 0xF1, 0x7C, 0x48, 0x28, 0x00], InsnKind.EVEX),
        ([0x36, 0x62, 0xF1, 0x7C, 0x48, 0x28, 0x00], InsnKind.EVEX),
        ([0x3E, 0x62, 0xF1, 0x7C, 0x48, 0x28, 0x00], InsnKind.EVEX),
        ([0x64, 0x62, 0xF1, 0x7C, 0x48, 0x28, 0x00], InsnKind.EVEX),  # FS + EVEX
        ([0x65, 0x62, 0xF1, 0x7C, 0x48, 0x28, 0x00], InsnKind.EVEX),  # GS + EVEX
        ([0x67, 0x62, 0xF1, 0x7C, 0x48, 0x28, 0x00], InsnKind.EVEX),  # addr32 + EVEX
        ([0x64, 0x67, 0x62, 0xF1, 0x7C, 0x48, 0x28, 0x00], InsnKind.EVEX),  # chained legal prefixes
    ],
)
def test_byte_decoder_classifications(raw_bytes: list[int], expected: InsnKind | None) -> None:
    assert classify_instruction_bytes(raw_bytes) == expected


def test_parse_objdump_ignores_continuation_and_data_lines() -> None:
    sample = """\
Disassembly of section .text:

0000000000000000 <baseline_imm_test()>:
   0:\t48 b8 01 02 03 04 05 \tmovabs $0x62c4c50706050403,%rax
   7:\t06 07 c5 c4 62
   c:\tc3                   \tret

0000000000000010 <warp::kernels::cpu_detail::cpu_moe_test_avx2_vnni()>:
  10:\tc5 fe 6f 0f          \tvmovdqu (%rdi),%ymm1
  14:\tc4 e2 75 50 06       \t{vex} vpdpbusd (%rsi),%ymm1,%ymm0
  19:\t64 62 f1 7c 48 28 00 \tvmovaps %fs:(%rax),%zmm0
  20:\t62 f2 7d 28 50 c2    \tvpdpbusd %ymm2,%ymm0,%ymm0
"""
    insns = parse_objdump_output(sample)
    assert [(i.symbol, i.address, i.kind) for i in insns] == [
        ("warp::kernels::cpu_detail::cpu_moe_test_avx2_vnni()", "10", InsnKind.VEX),
        ("warp::kernels::cpu_detail::cpu_moe_test_avx2_vnni()", "14", InsnKind.VEX_VNNI),
        ("warp::kernels::cpu_detail::cpu_moe_test_avx2_vnni()", "19", InsnKind.EVEX),
        ("warp::kernels::cpu_detail::cpu_moe_test_avx2_vnni()", "20", InsnKind.EVEX),
    ]


def test_allowlist_parsing_validation_and_binary_matching() -> None:
    rules = load_allow_text(
        """\
# Comment line
vex memchr::arch::x86_64::  # inline comment
vex_vnni third_party::vnni::
"""
    )
    assert is_binary_insn_allowed(InsnKind.VEX, "<memchr::arch::x86_64::avx2::memchr::One>::find_raw_avx2", rules)
    assert is_binary_insn_allowed(InsnKind.VEX, "memchr::arch::x86_64::memchr::memchr_raw::find_avx2", rules)
    # A `vex` allowlist entry must NEVER permit VEX_VNNI or EVEX.
    assert not is_binary_insn_allowed(
        InsnKind.VEX_VNNI, "<memchr::arch::x86_64::avx2::memchr::One>::find_raw_avx2", rules
    )
    assert not is_binary_insn_allowed(InsnKind.EVEX, "<memchr::arch::x86_64::avx2::memchr::One>::find_raw_avx2", rules)
    assert is_binary_insn_allowed(InsnKind.VEX_VNNI, "third_party::vnni::dot", rules)

    # Warp runtime-dispatched symbols are permitted without allowlist entries, strictly by tier.
    avx2_sym = (
        "warp::kernels::cpu_detail::cpu_moe_int4_gemm_tile_avx2(warp::kernels::cpu_detail::CpuInt4TileArgs const*)"
    )
    vnni_sym = (
        "warp::kernels::cpu_detail::cpu_moe_int4_gemm_tile_avx2_vnni(warp::kernels::cpu_detail::CpuInt4TileArgs const*)"
    )
    scalar_sym = (
        "warp::kernels::cpu_detail::cpu_moe_int4_gemm_tile_scalar(warp::kernels::cpu_detail::CpuInt4TileArgs const*)"
    )
    avx2_impl_sym = (
        "warp::kernels::cpu_detail::avx2_impl::int4_gemm_mr8_block("
        "warp::kernels::cpu_detail::CpuInt4TileArgs const*, unsigned int, unsigned int, unsigned int)"
    )
    vnni_impl_sym = (
        "warp::kernels::cpu_detail::avx2_vnni_impl::int4_gemm_mr8_block("
        "warp::kernels::cpu_detail::CpuInt4TileArgs const*, unsigned int, unsigned int, unsigned int)"
    )
    avx2_anon_sym = (
        "warp::kernels::cpu_detail::avx2_impl::(anonymous namespace)::int4_gemm_mr8_block("
        "warp::kernels::cpu_detail::CpuInt4TileArgs const*, unsigned int, unsigned int, unsigned int)"
    )
    vnni_anon_sym = (
        "warp::kernels::cpu_detail::avx2_vnni_impl::(anonymous namespace)::int4_gemm_mr8_block("
        "warp::kernels::cpu_detail::CpuInt4TileArgs const*, unsigned int, unsigned int, unsigned int)"
    )

    assert is_binary_insn_allowed(InsnKind.VEX, avx2_sym, ())
    assert not is_binary_insn_allowed(InsnKind.VEX_VNNI, avx2_sym, ())
    assert not is_binary_insn_allowed(InsnKind.EVEX, avx2_sym, ())
    assert is_binary_insn_allowed(InsnKind.VEX, vnni_sym, ())
    assert is_binary_insn_allowed(InsnKind.VEX_VNNI, vnni_sym, ())
    assert not is_binary_insn_allowed(InsnKind.EVEX, vnni_sym, ())
    assert not is_binary_insn_allowed(InsnKind.VEX, scalar_sym, ())

    # ISA-scoped sub-namespaces (`avx2_impl::*`, `avx2_vnni_impl::*`), anonymous namespaces inside them,
    # and compiler clone suffixes.
    for sym in (avx2_impl_sym, avx2_anon_sym):
        assert is_binary_insn_allowed(InsnKind.VEX, sym, ())
        assert not is_binary_insn_allowed(InsnKind.VEX_VNNI, sym, ())
        assert not is_binary_insn_allowed(InsnKind.EVEX, sym, ())
    for sym in (vnni_impl_sym, vnni_anon_sym):
        assert is_binary_insn_allowed(InsnKind.VEX, sym, ())
        assert is_binary_insn_allowed(InsnKind.VEX_VNNI, sym, ())
        assert not is_binary_insn_allowed(InsnKind.EVEX, sym, ())

    for clone_suffix in (".constprop.0", ".cold", ".isra.0", ".part.0", " [clone .constprop.0]"):
        assert is_binary_insn_allowed(
            InsnKind.VEX,
            f"warp::kernels::cpu_detail::cpu_moe_int4_gemm_tile_avx2{clone_suffix}",
            (),
        )
        assert not is_binary_insn_allowed(
            InsnKind.VEX_VNNI,
            f"warp::kernels::cpu_detail::cpu_moe_int4_gemm_tile_avx2{clone_suffix}",
            (),
        )
        assert is_binary_insn_allowed(
            InsnKind.VEX_VNNI,
            f"warp::kernels::cpu_detail::cpu_moe_int4_gemm_tile_avx2_vnni{clone_suffix}",
            (),
        )
        assert is_binary_insn_allowed(
            InsnKind.VEX,
            f"warp::kernels::cpu_detail::avx2_impl::int4_gemm_mr8_block{clone_suffix}",
            (),
        )
        assert is_binary_insn_allowed(
            InsnKind.VEX,
            f"warp::kernels::cpu_detail::avx2_impl::(anonymous namespace)::int4_gemm_mr8_block{clone_suffix}",
            (),
        )
        assert not is_binary_insn_allowed(
            InsnKind.VEX_VNNI,
            f"warp::kernels::cpu_detail::avx2_impl::int4_gemm_mr8_block{clone_suffix}",
            (),
        )
        assert not is_binary_insn_allowed(
            InsnKind.VEX_VNNI,
            f"warp::kernels::cpu_detail::avx2_impl::(anonymous namespace)::int4_gemm_mr8_block{clone_suffix}",
            (),
        )
        assert is_binary_insn_allowed(
            InsnKind.VEX_VNNI,
            f"warp::kernels::cpu_detail::avx2_vnni_impl::int4_gemm_mr8_block{clone_suffix}",
            (),
        )
        assert is_binary_insn_allowed(
            InsnKind.VEX_VNNI,
            f"warp::kernels::cpu_detail::avx2_vnni_impl::(anonymous namespace)::int4_gemm_mr8_block{clone_suffix}",
            (),
        )

    # Loose Warp symbol names outside `warp::kernels::cpu_detail::` or without exact ISA scope are REJECTED.
    for rejected_sym in (
        "warp::foo_avx2_helper()",
        "warp::detect_avx2_vnni()",
        "warp::kernels::cpu_detail::foo_avx2_helper()",
        "warp::kernels::cpu_detail::detect_avx2_vnni_impl()",
        "warp::kernels::cpu_detail::other_ns::foo_avx2()",
        "warp::kernels::cpu_detail::other_ns::foo_avx2_vnni()",
        "warp::kernels::cpu_detail::_avx2()",
        "warp::kernels::cpu_detail::_avx2_vnni()",
        "(anonymous namespace)::bad_fn()",
        "(anonymous namespace)::bad_fn_avx2()",
        "warp::kernels::cpu_detail::(anonymous namespace)::bad_fn()",
        "warp::kernels::cpu_detail::(anonymous namespace)::bad_fn_avx2()",
        "warp::kernels::cpu_detail::(anonymous namespace)::bad_fn_avx2_vnni()",
    ):
        assert not is_binary_insn_allowed(InsnKind.VEX, rejected_sym, ()), rejected_sym
        assert not is_binary_insn_allowed(InsnKind.VEX_VNNI, rejected_sym, ()), rejected_sym

    # Non-Warp symbol with `avx2` in name is NOT auto-allowed without explicit allowlist entry.
    assert not is_binary_insn_allowed(InsnKind.VEX, "httparse::simd::avx2::match_uri_vectored", ())

    for bad_text in (
        "missing_prefix\n",
        "bogus_kind foo::bar::\n",
        "vex has space::\n",
    ):
        with pytest.raises(ValueError):
            load_allow_text(bad_text, source="bad.allow")


def test_parse_weak_symbols_rejects_weak_and_gnu_unique() -> None:
    sample = """\
Symbol table '.symtab' contains 6 entries:
   Num:    Value          Size Type    Bind   Vis      Ndx Name
     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND
     1: 0000000000000000    16 FUNC    GLOBAL DEFAULT    1 normal_fn
     2: 0000000000000000     0 NOTYPE  WEAK   DEFAULT  UND undef_weak_sym
     3: 0000000000000010    24 FUNC    WEAK   DEFAULT    1 defined_weak_sym
     4: 0000000000000000     8 OBJECT  UNIQUE DEFAULT    4 defined_unique_sym
     5: 0000000000000000     0 OBJECT  UNIQUE DEFAULT  UND undef_unique_sym
"""
    assert parse_weak_symbols(sample) == ["defined_weak_sym", "defined_unique_sym"]


def test_default_repo_allowlist_is_valid_and_has_zero_evex_or_vnni() -> None:
    rules = load_allow(DEFAULT_ALLOW_PATH)
    assert rules
    assert all(rule.kind == InsnKind.VEX for rule in rules)
    prefixes = {rule.prefix for rule in rules}
    assert {
        "memchr::arch::x86_64::",
        "aho_corasick::packed::teddy::builder::x86_64::",
        "rand_chacha::guts::",
        "httparse::simd::avx2::",
        "core::core_arch::x86::avx::",
    } <= prefixes


def test_clean_baseline_avx2_and_avx2_vnni_objects_pass(tmp_path: Path) -> None:
    base_src = tmp_path / "scalar_kern.cpp"
    base_src.write_text(
        """\
#include <cstdint>
extern "C" uint64_t scalar_add_const(uint64_t x) noexcept {
    // Immediate bytes include 0x62, 0xC4, 0xC5 to prove zero false positives.
    return x + 0x62c4c562c4c5ULL;
}
""",
        encoding="utf-8",
    )
    avx2_src = tmp_path / "moe_kernels_avx2.cpp"
    avx2_src.write_text(
        """\
#include <cstdint>
#include <immintrin.h>
namespace warp::kernels::cpu_detail {
void cpu_moe_test_avx2(const int8_t* a, const int8_t* b, int32_t* out) noexcept {
    __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    __m256i prod = _mm256_maddubs_epi16(va, vb);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), prod);
}
}
""",
        encoding="utf-8",
    )
    vnni_src = tmp_path / "moe_kernels_avx2_vnni.cpp"
    vnni_src.write_text(
        """\
#include <cstdint>
#include <immintrin.h>
namespace warp::kernels::cpu_detail {
void cpu_moe_test_avx2_vnni(const int8_t* a, const int8_t* b, int32_t* out) noexcept {
    __m256i acc = _mm256_setzero_si256();
    __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    acc = _mm256_dpbusd_avx_epi32(acc, va, vb);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), acc);
}
}
""",
        encoding="utf-8",
    )

    base_o = _compile_object(base_src, tmp_path / "scalar_kern.cpp.o", ["-march=x86-64", "-mno-avx", "-fno-lto"])
    avx2_o = _compile_object(
        avx2_src,
        tmp_path / "moe_kernels_avx2.cpp.o",
        ["-mavx2", "-mfma", "-mf16c", "-mno-avxvnni", "-mno-avx512f", "-fno-lto", "-fno-exceptions"],
    )
    vnni_o = _compile_object(
        vnni_src,
        tmp_path / "moe_kernels_avx2_vnni.cpp.o",
        ["-mavx2", "-mfma", "-mf16c", "-mavxvnni", "-mno-avx512f", "-fno-lto", "-fno-exceptions"],
    )

    res = _run_cli("--object", str(base_o), "--object", str(avx2_o), "--object", str(vnni_o))
    assert res.returncode == 0, res.stderr
    assert "check_isa_isolation: OK (3 objects, 0 binaries audited)" in res.stdout


def test_simd_tu_rejects_weak_inline_and_comdat(tmp_path: Path) -> None:
    src = tmp_path / "bad_weak_avx2.cpp"
    src.write_text(
        """\
#include <cstdint>
#include <immintrin.h>
inline __attribute__((noinline)) int32_t leaked_weak_helper(int32_t x) noexcept {
    return x + 1;
}
using FnPtr = int32_t (*)(int32_t) noexcept;
FnPtr expose_weak() noexcept { return &leaked_weak_helper; }
""",
        encoding="utf-8",
    )
    obj = _compile_object(
        src,
        tmp_path / "bad_weak_avx2.cpp.o",
        ["-mavx2", "-mfma", "-mf16c", "-mno-avxvnni", "-mno-avx512f", "-fno-lto", "-fno-exceptions"],
    )

    res = _run_cli("--object", str(obj))
    assert res.returncode == 1
    assert "[STB_WEAK]" in res.stderr
    assert "[GRP_COMDAT]" in res.stderr
    assert "leaked_weak_helper" in res.stderr


def test_simd_tu_rejects_static_constructor_init_array(tmp_path: Path) -> None:
    src = tmp_path / "bad_ctor_avx2.cpp"
    src.write_text(
        """\
extern int external_seed();
static int g_bad_init = external_seed();
int read_bad_init() noexcept { return g_bad_init; }
""",
        encoding="utf-8",
    )
    obj = _compile_object(
        src,
        tmp_path / "bad_ctor_avx2.cpp.o",
        ["-mavx2", "-mfma", "-mf16c", "-mno-avxvnni", "-mno-avx512f", "-fno-lto", "-fno-exceptions"],
    )

    res = _run_cli("--object", str(obj))
    assert res.returncode == 1
    assert "[INIT_ARRAY]" in res.stderr
    assert ".init_array" in res.stderr


def test_baseline_tu_rejects_leaked_vex(tmp_path: Path) -> None:
    src = tmp_path / "leaked_baseline.cpp"
    src.write_text(
        """\
#include <cstdint>
#include <immintrin.h>
void oops_vex(const int8_t* p, int8_t* q) noexcept {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), v);
}
""",
        encoding="utf-8",
    )
    # Compiled with -mavx2 into a baseline-named `.cpp.o` to simulate CMake flag leakage.
    obj = _compile_object(src, tmp_path / "leaked_baseline.cpp.o", ["-mavx2", "-mno-avx512f", "-fno-lto"])

    res = _run_cli("--object", str(obj))
    assert res.returncode == 1
    assert "[VEX]" in res.stderr
    assert "oops_vex" in res.stderr


def test_avx2_tu_rejects_vex_vnni_vpdpbusd(tmp_path: Path) -> None:
    src = tmp_path / "leaked_vnni_avx2.cpp"
    src.write_text(
        """\
#include <cstdint>
#include <immintrin.h>
void leaked_vnni(const int8_t* a, const int8_t* b, int32_t* out) noexcept {
    __m256i acc = _mm256_setzero_si256();
    __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    acc = _mm256_dpbusd_avx_epi32(acc, va, vb);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), acc);
}
""",
        encoding="utf-8",
    )
    obj = _compile_object(
        src,
        tmp_path / "leaked_vnni_avx2.cpp.o",
        ["-mavx2", "-mfma", "-mf16c", "-mavxvnni", "-mno-avx512f", "-fno-lto", "-fno-exceptions"],
    )

    res = _run_cli("--object", str(obj))
    assert res.returncode == 1
    assert "[VEX_VNNI]" in res.stderr
    assert "leaked_vnni" in res.stderr


@pytest.mark.parametrize(
    ("tu_suffix", "flags"),
    [
        ("_avx2.cpp.o", ["-mavx2", "-mfma", "-mf16c", "-mno-avxvnni", "-mno-avx512f", "-fno-lto", "-fno-exceptions"]),
        (
            "_avx2_vnni.cpp.o",
            ["-mavx2", "-mfma", "-mf16c", "-mavxvnni", "-mno-avx512f", "-fno-lto", "-fno-exceptions"],
        ),
    ],
)
def test_avx2_and_avx2_vnni_reject_bare_and_prefixed_evex(
    tmp_path: Path,
    tu_suffix: str,
    flags: list[str],
) -> None:
    src = tmp_path / f"leaked_evex{tu_suffix}.cpp"
    src.write_text(
        """\
extern "C" void evex_bare() noexcept {
    asm volatile(".byte 0x62, 0xf1, 0x7c, 0x48, 0x28, 0x00" ::: "memory");
}
extern "C" void evex_fs_64() noexcept {
    asm volatile(".byte 0x64, 0x62, 0xf1, 0x7c, 0x48, 0x28, 0x00" ::: "memory");
}
extern "C" void evex_gs_65() noexcept {
    asm volatile(".byte 0x65, 0x62, 0xf1, 0x7c, 0x48, 0x28, 0x00" ::: "memory");
}
extern "C" void evex_addr32_67() noexcept {
    asm volatile(".byte 0x67, 0x62, 0xf1, 0x7c, 0x48, 0x28, 0x00" ::: "memory");
}
""",
        encoding="utf-8",
    )
    obj = _compile_object(src, tmp_path / f"leaked_evex{tu_suffix}", flags)

    res = _run_cli("--object", str(obj))
    assert res.returncode == 1
    for fn_name in ("evex_bare", "evex_fs_64", "evex_gs_65", "evex_addr32_67"):
        assert fn_name in res.stderr
    assert res.stderr.count("[EVEX]") == 4


def test_linked_binary_unallowlisted_vs_allowlisted_and_warp_symbols(tmp_path: Path) -> None:
    main_src = tmp_path / "main.cpp"
    main_src.write_text(
        """\
#include <cstdint>
namespace third_party_dep { void simd_copy(const int8_t*, int8_t*) noexcept; }
namespace warp::kernels::cpu_detail {
void cpu_moe_test_avx2(const int8_t*, int8_t*) noexcept;
void cpu_moe_test_avx2_vnni(const int8_t*, const int8_t*, int32_t*) noexcept;
}
int main() {
    alignas(32) int8_t a[32]{};
    alignas(32) int8_t b[32]{};
    alignas(32) int32_t out[8]{};
    if (a[0] == 1) {
        third_party_dep::simd_copy(a, b);
        warp::kernels::cpu_detail::cpu_moe_test_avx2(a, b);
        warp::kernels::cpu_detail::cpu_moe_test_avx2_vnni(a, b, out);
    }
    return out[0];
}
""",
        encoding="utf-8",
    )
    avx2_src = tmp_path / "dep_avx2.cpp"
    avx2_src.write_text(
        """\
#include <cstdint>
#include <immintrin.h>
namespace third_party_dep {
void simd_copy(const int8_t* p, int8_t* q) noexcept {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), v);
}
}
namespace warp::kernels::cpu_detail {
void cpu_moe_test_avx2(const int8_t* p, int8_t* q) noexcept {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), v);
}
}
""",
        encoding="utf-8",
    )
    vnni_src = tmp_path / "dep_avx2_vnni.cpp"
    vnni_src.write_text(
        """\
#include <cstdint>
#include <immintrin.h>
namespace warp::kernels::cpu_detail {
void cpu_moe_test_avx2_vnni(const int8_t* a, const int8_t* b, int32_t* out) noexcept {
    __m256i acc = _mm256_setzero_si256();
    __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    acc = _mm256_dpbusd_avx_epi32(acc, va, vb);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), acc);
}
}
""",
        encoding="utf-8",
    )

    main_o = _compile_object(main_src, tmp_path / "main.cpp.o", ["-march=x86-64", "-mno-avx", "-fno-lto"])
    avx2_o = _compile_object(
        avx2_src,
        tmp_path / "dep_avx2.cpp.o",
        ["-mavx2", "-mfma", "-mf16c", "-mno-avxvnni", "-mno-avx512f", "-fno-lto", "-fno-exceptions"],
    )
    vnni_o = _compile_object(
        vnni_src,
        tmp_path / "dep_avx2_vnni.cpp.o",
        ["-mavx2", "-mfma", "-mf16c", "-mavxvnni", "-mno-avx512f", "-fno-lto", "-fno-exceptions"],
    )
    binary = _link_binary([main_o, avx2_o, vnni_o], tmp_path / "synthetic_app")

    empty_allow = tmp_path / "empty.allow"
    empty_allow.write_text("# empty\n", encoding="utf-8")

    # Without allowing third_party_dep::, fails ONLY on third_party_dep::simd_copy (Warp symbols pass).
    res_fail = _run_cli("--binary", str(binary), "--allow", str(empty_allow))
    assert res_fail.returncode == 1
    assert "third_party_dep::simd_copy" in res_fail.stderr
    assert "cpu_moe_test_avx2" not in res_fail.stderr

    # With third_party_dep:: allowlisted, passes with exit 0.
    good_allow = tmp_path / "good.allow"
    good_allow.write_text("vex third_party_dep::\n", encoding="utf-8")
    res_ok = _run_cli("--binary", str(binary), "--allow", str(good_allow))
    assert res_ok.returncode == 0, res_ok.stderr
    assert "check_isa_isolation: OK (0 objects, 1 binaries audited)" in res_ok.stdout


def test_build_dir_skips_compiler_id_deps_and_sanitizer_subdirs(tmp_path: Path) -> None:
    build_dir = tmp_path / "build"
    good_dir = build_dir / "src" / "kernels"
    good_dir.mkdir(parents=True)

    clean_src = tmp_path / "clean.cpp"
    clean_src.write_text("int ok_fn(int x) noexcept { return x + 7; }\n", encoding="utf-8")
    _compile_object(clean_src, good_dir / "clean.cpp.o", ["-march=x86-64", "-mno-avx", "-fno-lto"])

    # Plant VEX-contaminated objects inside every skipped subtree; none may trigger failure.
    bad_src = tmp_path / "bad.cpp"
    bad_src.write_text(
        """\
#include <cstdint>
#include <immintrin.h>
void bad_fn(const int8_t* p, int8_t* q) noexcept {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
}
""",
        encoding="utf-8",
    )
    bad_obj = _compile_object(bad_src, tmp_path / "bad.cpp.o", ["-mavx2", "-fno-lto"])
    for rel_skip in (
        "src/CMakeFiles/3.28.3/CompilerIdCXX/CMakeCXXCompilerId.o",
        "src/_deps/ext/ext.cpp.o",
        "src/build-asan/asan.cpp.o",
        "src/build-tsan/tsan.cpp.o",
        "src/build-coverage/cov.cpp.o",
    ):
        dst = build_dir / rel_skip
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bad_obj, dst)

    res = _run_cli("--build-dir", str(build_dir))
    assert res.returncode == 0, res.stderr
    assert "check_isa_isolation: OK (1 objects, 0 binaries audited)" in res.stdout


def test_cli_error_paths(tmp_path: Path) -> None:
    assert check_isa_isolation.main([]) == 1
    assert check_isa_isolation.main(["--object", str(tmp_path / "missing.o")]) == 1
    assert check_isa_isolation.main(["--build-dir", str(tmp_path / "no_build")]) == 1
    bad_allow = tmp_path / "bad.allow"
    bad_allow.write_text("invalid_kind foo::\n", encoding="utf-8")
    assert check_isa_isolation.main(["--object", str(tmp_path / "missing.o"), "--allow", str(bad_allow)]) == 1
