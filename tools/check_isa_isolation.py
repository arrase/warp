#!/usr/bin/env python3
"""Audit x86-64 ELF objects and linked binaries for strict multi-ISA isolation.

Enforces Warp's physical multi-ISA TU invariants:
  1. SIMD translation units (`*_avx2.cpp.o`, `*_avx2_vnni.cpp.o`, `*_avx512*.cpp.o`)
     must contain zero defined `STB_WEAK` / `STB_GNU_UNIQUE` symbols (`readelf -sW`),
     zero `GRP_COMDAT` section groups (`readelf -gW`), and zero non-empty
     `.init_array*` / `.ctors*` sections (`readelf -SW`).
  2. Byte-level x86-64 instruction classification over `objdump -d -C --insn-width=16`:
     - `BASELINE` TUs forbid `VEX`, `VEX_VNNI`, and `EVEX`.
     - `AVX2` TUs permit `VEX` and forbid `VEX_VNNI` and `EVEX`.
     - `AVX2_VNNI` TUs permit `VEX` and `VEX_VNNI` and forbid `EVEX`.
     - `AVX512` TUs permit `VEX` and `EVEX` (and `VEX_VNNI` only if filename also
       includes `vnni`).
  3. Linked ELF binaries (`--binary`) permit `EVEX` only via explicit `evex` allowlist
     rules, `VEX_VNNI` only in `warp::kernels::cpu_detail::avx2_vnni_impl::*`,
     direct `warp::kernels::cpu_detail::*_avx2_vnni` functions, or `vex_vnni` allowlist
     rules, and `VEX` only in `warp::kernels::cpu_detail::avx2_impl::*`,
     `warp::kernels::cpu_detail::avx2_vnni_impl::*`, direct
     `warp::kernels::cpu_detail::*_avx2` / `*_avx2_vnni` functions, or `vex` allowlist
     rules.
"""

from __future__ import annotations

import argparse
import enum
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

LEGACY_PREFIXES: frozenset[int] = frozenset({0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x67})
VEX_VNNI_OPCODES: frozenset[int] = frozenset({0x50, 0x51, 0x52, 0x53})
EVEX_PREFIX = 0x62
VEX3_PREFIX = 0xC4
VEX2_PREFIX = 0xC5
VEX_MAP_0F38 = 0x02
VEX_VNNI_MIN_LEN = 4
ALLOW_RULE_PARTS = 2

SKIP_DIR_NAMES: frozenset[str] = frozenset({"_deps", "build-asan", "build-tsan", "build-coverage"})
SOURCE_SUFFIXES: tuple[str, ...] = (".cpp", ".cc", ".cxx", ".c", ".cu", ".s", ".S")

FUNC_HDR_RE = re.compile(r"^[0-9a-fA-F]+ <(.+)>:$")
INSN_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\t([0-9a-fA-F]{2}(?: [0-9a-fA-F]{2})*)\s*\t(\S.*)$")
SYMTAB_ROW_RE = re.compile(
    r"^\s*\d+:\s+[0-9a-fA-F]+\s+(?:0x[0-9a-fA-F]+|\d+)\s+\S+\s+(\S+)\s+\S+(?:\s+\[[^\]]+\])?\s+(\S+)(?:\s+(.*))?$"
)
COMDAT_GROUP_RE = re.compile(r"^COMDAT\s+group\s+section\s+\[\s*\d+\]\s+`[^']+'\s+\[([^\]]+)\]")
SECTION_HDR_RE = re.compile(r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\s+")
FORBIDDEN_SIMD_BINDINGS: frozenset[str] = frozenset({"WEAK", "UNIQUE"})
WARP_CPU_DETAIL_PREFIX = "warp::kernels::cpu_detail::"
WARP_AVX2_IMPL_PREFIX = f"{WARP_CPU_DETAIL_PREFIX}avx2_impl::"
WARP_AVX2_VNNI_IMPL_PREFIX = f"{WARP_CPU_DETAIL_PREFIX}avx2_vnni_impl::"
DOT_CLONE_SUFFIX_RE = re.compile(r"\.(?:constprop|isra|part|cold|hot|unlikely|lto_priv)(?:\.\d+)?$")
DIRECT_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class InsnKind(enum.StrEnum):
    VEX = "VEX"
    VEX_VNNI = "VEX_VNNI"
    EVEX = "EVEX"


class TuKind(enum.StrEnum):
    BASELINE = "BASELINE"
    AVX2 = "AVX2"
    AVX2_VNNI = "AVX2_VNNI"
    AVX512 = "AVX512"
    AVX512_VNNI = "AVX512_VNNI"


PERMITTED_BY_TU: dict[TuKind, frozenset[InsnKind]] = {
    TuKind.BASELINE: frozenset(),
    TuKind.AVX2: frozenset({InsnKind.VEX}),
    TuKind.AVX2_VNNI: frozenset({InsnKind.VEX, InsnKind.VEX_VNNI}),
    TuKind.AVX512: frozenset({InsnKind.VEX, InsnKind.EVEX}),
    TuKind.AVX512_VNNI: frozenset({InsnKind.VEX, InsnKind.VEX_VNNI, InsnKind.EVEX}),
}

ALLOW_KIND_MAP: dict[str, InsnKind] = {
    "vex": InsnKind.VEX,
    "vex_vnni": InsnKind.VEX_VNNI,
    "evex": InsnKind.EVEX,
}


@dataclass(frozen=True)
class AllowRule:
    line_no: int
    kind: InsnKind
    prefix: str

    def matches(self, kind: InsnKind, symbol: str) -> bool:
        if kind != self.kind:
            return False
        return symbol.startswith(self.prefix) or symbol.lstrip("<").startswith(self.prefix)


@dataclass(frozen=True)
class DecodedInsn:
    symbol: str
    address: str
    kind: InsnKind
    disasm: str


@dataclass(frozen=True)
class Violation:
    file: str
    symbol: str
    address: str
    kind: str
    disasm: str

    def format(self) -> str:
        return f"{self.file}: {self.symbol} @ {self.address} [{self.kind}]: {self.disasm}"


@dataclass(frozen=True)
class AuditReport:
    objects_audited: int
    binaries_audited: int
    violations: tuple[Violation, ...]

    @property
    def ok(self) -> bool:
        return (self.objects_audited + self.binaries_audited) > 0 and not self.violations


def classify_tu(path: Path) -> TuKind:
    """Classify an ELF object file's ISA tier from its filename."""
    stem = path.name.removesuffix(".o")
    for suffix in SOURCE_SUFFIXES:
        if stem.endswith(suffix):
            stem = stem.removesuffix(suffix)
            break
    if "_avx512" in stem:
        return TuKind.AVX512_VNNI if "vnni" in stem else TuKind.AVX512
    if stem.endswith("_avx2_vnni"):
        return TuKind.AVX2_VNNI
    if stem.endswith("_avx2"):
        return TuKind.AVX2
    return TuKind.BASELINE


def classify_instruction_bytes(raw_bytes: Sequence[int]) -> InsnKind | None:
    """Decode x86-64 prefix bytes from byte 0 into EVEX, VEX_VNNI, VEX, or None."""
    idx = 0
    length = len(raw_bytes)
    while idx < length and raw_bytes[idx] in LEGACY_PREFIXES:
        idx += 1
    if idx >= length:
        return None
    b0 = raw_bytes[idx]
    if b0 == EVEX_PREFIX:
        return InsnKind.EVEX
    if b0 == VEX3_PREFIX:
        if (
            idx + VEX_VNNI_MIN_LEN <= length
            and (raw_bytes[idx + 1] & 0x1F) == VEX_MAP_0F38
            and ((raw_bytes[idx + 2] >> 7) & 1) == 0
            and raw_bytes[idx + 3] in VEX_VNNI_OPCODES
        ):
            return InsnKind.VEX_VNNI
        return InsnKind.VEX
    if b0 == VEX2_PREFIX:
        return InsnKind.VEX
    return None


def parse_objdump_output(objdump_text: str) -> list[DecodedInsn]:
    """Extract VEX / VEX_VNNI / EVEX instructions from `objdump -d -C --insn-width=16` output."""
    current_symbol = "<unknown>"
    decoded: list[DecodedInsn] = []
    for line in objdump_text.splitlines():
        hdr_match = FUNC_HDR_RE.match(line)
        if hdr_match:
            current_symbol = hdr_match.group(1)
            continue
        insn_match = INSN_LINE_RE.match(line)
        if not insn_match:
            continue
        raw_bytes = [int(tok, 16) for tok in insn_match.group(2).split()]
        kind = classify_instruction_bytes(raw_bytes)
        if kind is not None:
            decoded.append(
                DecodedInsn(
                    symbol=current_symbol,
                    address=insn_match.group(1),
                    kind=kind,
                    disasm=insn_match.group(3).strip(),
                )
            )
    return decoded


def load_allow_text(text: str, source: str = "<allow>") -> tuple[AllowRule, ...]:
    """Parse and validate symbol-scoped linked-binary allowlist rules."""
    rules: list[AllowRule] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != ALLOW_RULE_PARTS:
            raise ValueError(f"{source}:{line_no}: expected '<kind> <symbol_prefix>', got {line!r}")
        kind_raw, prefix = parts[0], parts[1].strip()
        kind = ALLOW_KIND_MAP.get(kind_raw)
        if kind is None:
            allowed = ", ".join(sorted(ALLOW_KIND_MAP))
            raise ValueError(f"{source}:{line_no}: invalid kind {kind_raw!r} (expected one of: {allowed})")
        if not prefix or any(ch.isspace() for ch in prefix):
            raise ValueError(f"{source}:{line_no}: invalid symbol prefix {prefix!r}")
        rules.append(AllowRule(line_no=line_no, kind=kind, prefix=prefix))
    return tuple(rules)


def load_allow(path: Path) -> tuple[AllowRule, ...]:
    return load_allow_text(path.read_text(encoding="utf-8"), source=str(path))


def _resolve_tool(name: str) -> str:
    resolved = shutil.which(name)
    if resolved is None:
        raise RuntimeError(f"{name} executable not found in PATH")
    return resolved


def _run_tool(cmd: Sequence[str], target: Path) -> str:
    if not target.is_file():
        raise FileNotFoundError(f"ELF target not found: {target}")
    # Invoking system binutils (readelf/objdump) with fixed non-shell argument list.
    proc = subprocess.run(  # noqa: S603
        list(cmd),
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"{' '.join(cmd)} failed: {detail}")
    return proc.stdout


def parse_weak_symbols(readelf_sym_text: str) -> list[str]:
    """Return defined symbols with STB_WEAK or STB_GNU_UNIQUE binding from `readelf -sW` output."""
    weak: list[str] = []
    for line in readelf_sym_text.splitlines():
        match = SYMTAB_ROW_RE.match(line)
        if not match:
            continue
        bind, ndx, raw_name = match.group(1), match.group(2), match.group(3)
        if bind in FORBIDDEN_SIMD_BINDINGS and ndx != "UND":
            weak.append((raw_name or "").strip() or "<unnamed>")
    return weak


def parse_comdat_groups(readelf_group_text: str) -> list[str]:
    """Return COMDAT group signature symbols from `readelf -gW` output."""
    groups: list[str] = []
    for line in readelf_group_text.splitlines():
        match = COMDAT_GROUP_RE.match(line)
        if match:
            groups.append(match.group(1))
    return groups


def parse_init_sections(readelf_sec_text: str) -> list[tuple[str, int]]:
    """Return non-empty `.init_array*` / `.ctors*` sections from `readelf -SW` output."""
    sections: list[tuple[str, int]] = []
    for line in readelf_sec_text.splitlines():
        match = SECTION_HDR_RE.match(line)
        if not match:
            continue
        name = match.group(1)
        size = int(match.group(2), 16)
        if size > 0 and name.startswith((".init_array", ".ctors")):
            sections.append((name, size))
    return sections


def audit_simd_tu_elf(path: Path, tu_kind: TuKind, readelf_bin: str) -> list[Violation]:
    """Verify zero STB_WEAK, zero GRP_COMDAT, and zero non-empty .init_array/.ctors."""
    file_label = str(path)
    violations: list[Violation] = []

    sym_out = _run_tool([readelf_bin, "-sW", str(path)], path)
    violations.extend(
        Violation(
            file=file_label,
            symbol=sym,
            address="-",
            kind="STB_WEAK",
            disasm=f"defined WEAK/UNIQUE symbol forbidden in {tu_kind} TU",
        )
        for sym in parse_weak_symbols(sym_out)
    )

    grp_out = _run_tool([readelf_bin, "-gW", str(path)], path)
    violations.extend(
        Violation(
            file=file_label,
            symbol=group_sig,
            address="-",
            kind="GRP_COMDAT",
            disasm=f"COMDAT section group forbidden in {tu_kind} TU",
        )
        for group_sig in parse_comdat_groups(grp_out)
    )

    sec_out = _run_tool([readelf_bin, "-SW", str(path)], path)
    violations.extend(
        Violation(
            file=file_label,
            symbol=sec_name,
            address="-",
            kind="INIT_ARRAY",
            disasm=f"non-empty static constructor section (size=0x{sec_size:x}) forbidden in {tu_kind} TU",
        )
        for sec_name, sec_size in parse_init_sections(sec_out)
    )
    return violations


def audit_object(path: Path, objdump_bin: str, readelf_bin: str) -> list[Violation]:
    """Audit a single relocatable `.o` object file."""
    tu_kind = classify_tu(path)
    violations: list[Violation] = []
    if tu_kind != TuKind.BASELINE:
        violations.extend(audit_simd_tu_elf(path, tu_kind, readelf_bin))

    permitted = PERMITTED_BY_TU[tu_kind]
    disasm_out = _run_tool([objdump_bin, "-d", "-C", "--insn-width=16", str(path)], path)
    file_label = str(path)
    violations.extend(
        Violation(
            file=file_label,
            symbol=insn.symbol,
            address=insn.address,
            kind=str(insn.kind),
            disasm=f"{insn.disasm} (forbidden in {tu_kind} TU)",
        )
        for insn in parse_objdump_output(disasm_out)
        if insn.kind not in permitted
    )
    return violations


def _strip_clone_suffixes(name: str) -> str:
    cur = name.strip()
    while True:
        if cur.endswith("]"):
            idx = cur.rfind(" [clone ")
            if idx != -1 and "[" not in cur[idx + 8 : -1] and "]" not in cur[idx + 8 : -1]:
                cur = cur[:idx].rstrip()
                continue
        match = DOT_CLONE_SUFFIX_RE.search(cur)
        if match is not None:
            cur = cur[: match.start()].rstrip()
            continue
        return cur


def _symbol_qualified_name(symbol: str) -> str:
    normalized = symbol.replace("(anonymous namespace)::", "__anon__::")
    head = normalized.split("(", 1)[0].strip()
    return _strip_clone_suffixes(head)


def _is_warp_direct_fn(qname: str, suffix: str) -> bool:
    if not qname.startswith(WARP_CPU_DETAIL_PREFIX):
        return False
    tail = qname.removeprefix(WARP_CPU_DETAIL_PREFIX)
    return bool(DIRECT_IDENT_RE.match(tail)) and tail.endswith(suffix) and len(tail) > len(suffix)


def _is_in_warp_namespace(qname: str, prefix: str) -> bool:
    if not qname.startswith(prefix):
        return False
    tail = qname.removeprefix(prefix)
    return bool(tail) and all(DIRECT_IDENT_RE.match(part) for part in tail.split("::"))


def is_binary_insn_allowed(kind: InsnKind, symbol: str, rules: Sequence[AllowRule]) -> bool:
    """Return True if an instruction kind inside a linked binary symbol is allowed."""
    if any(rule.matches(kind, symbol) for rule in rules):
        return True
    qname = _symbol_qualified_name(symbol)
    if kind == InsnKind.VEX_VNNI:
        return _is_in_warp_namespace(qname, WARP_AVX2_VNNI_IMPL_PREFIX) or _is_warp_direct_fn(qname, "_avx2_vnni")
    if kind == InsnKind.VEX:
        return (
            _is_in_warp_namespace(qname, WARP_AVX2_IMPL_PREFIX)
            or _is_in_warp_namespace(qname, WARP_AVX2_VNNI_IMPL_PREFIX)
            or _is_warp_direct_fn(qname, "_avx2")
            or _is_warp_direct_fn(qname, "_avx2_vnni")
        )
    return False


def audit_binary(path: Path, rules: Sequence[AllowRule], objdump_bin: str) -> list[Violation]:
    """Audit a linked ELF executable or shared object."""
    disasm_out = _run_tool([objdump_bin, "-d", "-C", "--insn-width=16", str(path)], path)
    file_label = str(path)
    return [
        Violation(
            file=file_label,
            symbol=insn.symbol,
            address=insn.address,
            kind=str(insn.kind),
            disasm=insn.disasm,
        )
        for insn in parse_objdump_output(disasm_out)
        if not is_binary_insn_allowed(insn.kind, insn.symbol, rules)
    ]


def _should_skip_object(rel_path: Path) -> bool:
    return any(part in SKIP_DIR_NAMES or "CompilerId" in part for part in rel_path.parts)


def collect_build_objects(build_dir: Path) -> list[Path]:
    """Collect auditable `.o` files under `<build_dir>/src`."""
    src_dir = build_dir / "src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"build src directory does not exist: {src_dir}")
    objects = [
        path
        for path in sorted(src_dir.rglob("*.o"))
        if path.is_file() and not _should_skip_object(path.relative_to(build_dir))
    ]
    if not objects:
        raise RuntimeError(f"no object files found under {src_dir}")
    return objects


def run_audit(
    *,
    build_dirs: Sequence[Path] = (),
    objects: Sequence[Path] = (),
    binaries: Sequence[Path] = (),
    rules: Sequence[AllowRule] = (),
) -> AuditReport:
    """Audit all requested build directories, objects, and linked binaries."""
    all_objects: list[Path] = []
    seen_objects: set[Path] = set()
    for build_dir in build_dirs:
        for obj_path in collect_build_objects(build_dir):
            resolved = obj_path.resolve()
            if resolved not in seen_objects:
                seen_objects.add(resolved)
                all_objects.append(obj_path)
    for obj_path in objects:
        resolved = obj_path.resolve()
        if resolved not in seen_objects:
            seen_objects.add(resolved)
            all_objects.append(obj_path)

    all_binaries: list[Path] = []
    seen_binaries: set[Path] = set()
    for bin_path in binaries:
        resolved = bin_path.resolve()
        if resolved not in seen_binaries:
            seen_binaries.add(resolved)
            all_binaries.append(bin_path)

    objdump_bin = _resolve_tool("objdump")
    readelf_bin = _resolve_tool("readelf")

    violations: list[Violation] = []
    for obj_path in all_objects:
        violations.extend(audit_object(obj_path, objdump_bin, readelf_bin))
    for bin_path in all_binaries:
        violations.extend(audit_binary(bin_path, rules, objdump_bin))

    return AuditReport(
        objects_audited=len(all_objects),
        binaries_audited=len(all_binaries),
        violations=tuple(violations),
    )


def build_parser() -> argparse.ArgumentParser:
    default_allow = Path(__file__).resolve().with_name("isa_isolation.allow")
    parser = argparse.ArgumentParser(
        description="Audit x86-64 ELF objects and linked binaries for strict multi-ISA isolation."
    )
    parser.add_argument(
        "--build-dir",
        action="append",
        type=Path,
        default=[],
        dest="build_dirs",
        help="CMake build directory whose src/ objects will be audited (repeatable).",
    )
    parser.add_argument(
        "--object",
        action="append",
        type=Path,
        default=[],
        dest="objects",
        help="Specific ELF .o object file to audit (repeatable).",
    )
    parser.add_argument(
        "--binary",
        action="append",
        type=Path,
        default=[],
        dest="binaries",
        help="Linked ELF executable or shared object to audit (repeatable).",
    )
    parser.add_argument(
        "--allow",
        type=Path,
        default=default_allow,
        help=f"Path to symbol-scoped linked-binary allowlist (default: {default_allow}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.build_dirs and not args.objects and not args.binaries:
        print(
            "check_isa_isolation: specify at least one --build-dir, --object, or --binary",
            file=sys.stderr,
        )
        return 1

    try:
        rules = load_allow(args.allow)
        report = run_audit(
            build_dirs=args.build_dirs,
            objects=args.objects,
            binaries=args.binaries,
            rules=rules,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"check_isa_isolation: error: {exc}", file=sys.stderr)
        return 1

    if report.violations:
        for violation in report.violations:
            print(violation.format(), file=sys.stderr)
        print(
            f"check_isa_isolation: {len(report.violations)} violation(s) across "
            f"{report.objects_audited} objects, {report.binaries_audited} binaries",
            file=sys.stderr,
        )
        return 1

    print(f"check_isa_isolation: OK ({report.objects_audited} objects, {report.binaries_audited} binaries audited)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
