#!/usr/bin/env python3
"""Audit sm_120 SASS for Programmatic Dependent Launch (PDL) ordering invariants.

Verifies two invariants across every CUDA kernel in the target SASS dump:
  1. Every PDL consumer kernel emits ACQBULK (griddepcontrol.wait), unless
     explicitly exempted with ``no-acqbulk`` in ``tools/pdl_order.allow``.
  2. Zero global memory loads (LDG* / LDGSTS* / LD* / UTMALDG*) reachable before an unpredicated
     ACQBULK read un-audited inputs. Each pre-wait load address is traced back
     to Blackwell parameter constant bank ``c[0x0][0x380 + offset]`` (``p+N``)
     or non-zero constant bank tables (``sym``) and validated against the
     allowlist.
"""

from __future__ import annotations

import argparse
import bisect
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

PARAM_BASE = 0x380
MAX_TRACE_DEPTH = 64
PAIR_WIDTH = 2
QUAD_WIDTH = 4
IMAD_WIDE_ACC_INDEX = 2
NO_ACQBULK_TOKEN = "no-acqbulk"  # noqa: S105

INS_RE = re.compile(r"/\*([0-9a-fA-F]{4,})\*/\s+(.*?)\s*;")
PRED_RE = re.compile(r"^@!?U?P\w+\s+")
CBANK_RE = re.compile(r"c\[(0x[0-9a-fA-F]+)\]\[(0x[0-9a-fA-F]+)\]")
REG_RE = re.compile(r"\b(U?R)(\d+)\b")
ADDR_REG_RE = re.compile(r"\b(U?R)(\d+)(\.64)?\b")
DESC_RE = re.compile(r"desc\[[^\]]*\]")
BRACKET_RE = re.compile(r"\[([^\]]+)\]")
BRANCH_TARGET_RE = re.compile(r"\b(0x[0-9a-fA-F]+)\s*$")
TOKEN_RE = re.compile(r"^(?:no-acqbulk|sym|\?|p\+[0-9]+)$")

NO_DEST_PREFIXES = (
    "ST",
    "RED",
    "BRA",
    "EXIT",
    "PREEXIT",
    "BAR",
    "CCTL",
    "ISETP",
    "FSETP",
    "DSETP",
    "HSETP",
    "BSSY",
    "BSYNC",
    "DEPBAR",
    "LDGDEPBAR",
    "WARPSYNC",
    "RET",
    "CALL",
    "NOP",
    "PLOP3",
    "UISETP",
    "ACQBULK",
    "MEMBAR",
    "ERRBAR",
    "SYNCS",
    "BREAK",
    "YIELD",
    "UTMA",
)
BRANCH_TARGET_PREFIXES = ("BRA", "CALL", "BREAK", "WARPSYNC")
UNCOND_TERM_PREFIXES = ("BRA", "EXIT", "RET", "BRX", "JMX", "KILL")

RegKey = tuple[str, int]
Instruction = tuple[int, str]


@dataclass(frozen=True)
class PreWaitLoad:
    address: int
    opcode: str
    roots: frozenset[str]


@dataclass(frozen=True)
class KernelScan:
    mangled_name: str
    family: str
    has_acqbulk: bool
    pre_wait_loads: tuple[PreWaitLoad, ...]


@dataclass(frozen=True)
class AllowRule:
    line_no: int
    pattern_text: str
    regex: re.Pattern[str]
    tokens: frozenset[str]


@dataclass(frozen=True)
class Violation:
    kernel_family: str
    mangled_name: str
    message: str


@dataclass(frozen=True)
class CheckReport:
    kernels: tuple[KernelScan, ...]
    violations: tuple[Violation, ...]
    unused_rules: tuple[AllowRule, ...]

    @property
    def ok(self) -> bool:
        return bool(self.kernels) and not self.violations


def family_name(demangled: str) -> str:
    """Return qualified kernel name without template args, parameters, or anonymous namespaces."""
    cleaned = demangled.replace("(anonymous namespace)::", "")
    out: list[str] = []
    depth = 0
    for ch in cleaned:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif depth == 0:
            out.append(ch)
    base = "".join(out).split("(", 1)[0].strip()
    return base.removeprefix("void ").strip()


def _strip_pred(instruction: str) -> str:
    return PRED_RE.sub("", instruction)


def _split_instruction(instruction: str) -> tuple[str, str | None, list[str]]:
    body = _strip_pred(instruction)
    op, _, args = body.partition(" ")
    parts = [part.strip() for part in args.split(",")] if args else []
    if op.startswith(NO_DEST_PREFIXES) or op.startswith("LDGSTS"):
        return op, None, parts
    return op, (parts[0] if parts else None), parts[1:]


def _op_width(op: str) -> int:
    if ".128" in op:
        return QUAD_WIDTH
    if ".64" in op or "WIDE" in op:
        return PAIR_WIDTH
    return 1


def _is_global_load_op(op: str) -> bool:
    return op in {"LDG", "LD", "UTMALDG"} or op.startswith(("LDG.", "LDGSTS", "LD.", "UTMALDG."))


def _extract_addr_regs(operand_text: str) -> list[tuple[str, int, bool]]:
    stripped = DESC_RE.sub("", operand_text)
    brackets = BRACKET_RE.findall(stripped)
    if not brackets:
        return []
    addr_expr = brackets[-1]
    return [(kind, int(num), bool(is64)) for kind, num, is64 in ADDR_REG_RE.findall(addr_expr)]


def _extract_cbank_roots(src_text: str) -> set[str]:
    roots: set[str] = set()
    for bank, off in CBANK_RE.findall(src_text):
        offset = int(off, 16)
        if bank.lower() != "0x0":
            roots.add("sym")
        elif offset >= PARAM_BASE:
            roots.add(f"p+{offset - PARAM_BASE}")
    return roots


class RegisterTracer:
    """Trace register operands back to Blackwell c[0x0][0x380 + N] parameter offsets."""

    def __init__(self, instructions: Sequence[Instruction]) -> None:
        self._ops: list[str] = []
        self._srcs: list[list[str]] = []
        self._defs: dict[RegKey, list[int]] = {}
        self._memo: dict[tuple[int, RegKey], frozenset[str]] = {}

        for idx, (_, inst) in enumerate(instructions):
            op, dest, srcs = _split_instruction(inst)
            self._ops.append(op)
            self._srcs.append(srcs)
            dest_match = REG_RE.match(dest.lstrip("-|")) if dest else None
            if dest_match:
                reg_kind = dest_match.group(1)
                reg_num = int(dest_match.group(2))
                for r in range(reg_num, reg_num + _op_width(op)):
                    self._defs.setdefault((reg_kind, r), []).append(idx)

    def _before(
        self,
        inst_idx: int,
        reg: RegKey,
        depth: int,
        visiting: set[tuple[int, RegKey]],
    ) -> tuple[frozenset[str], bool]:
        if depth > MAX_TRACE_DEPTH:
            return frozenset(), False
        def_sites = self._defs.get(reg)
        pos = bisect.bisect_left(def_sites, inst_idx) - 1 if def_sites else -1
        if not def_sites or pos < 0:
            return frozenset(), True
        key = (def_sites[pos], reg)
        if key in self._memo:
            return self._memo[key], True
        if key in visiting:
            return frozenset(), False

        visiting.add(key)
        try:
            roots, complete = self._trace_def(key[0], depth, visiting)
        finally:
            visiting.remove(key)
        if complete:
            self._memo[key] = roots
        return roots, complete

    def before(self, inst_idx: int, reg: RegKey, depth: int = 0) -> frozenset[str]:
        roots, _ = self._before(inst_idx, reg, depth, set())
        return roots

    def trace_addr_operand(self, inst_idx: int, operand_text: str) -> frozenset[str]:
        out: set[str] = _extract_cbank_roots(operand_text)
        for kind, num, is64 in _extract_addr_regs(operand_text):
            out |= self.before(inst_idx, (kind, num))
            if is64:
                out |= self.before(inst_idx, (kind, num + 1))
        return frozenset(out)

    def _trace_def(
        self,
        def_idx: int,
        depth: int,
        visiting: set[tuple[int, RegKey]],
    ) -> tuple[frozenset[str], bool]:
        op = self._ops[def_idx]
        srcs = self._srcs[def_idx]
        src_joined = ", ".join(srcs)
        out = _extract_cbank_roots(src_joined)
        complete = True

        if op == "LD" or op.startswith(("LDG", "LD.", "LDS", "LDL")):
            if not op.startswith(("LDS", "LDL")):
                for kind, num, is64 in _extract_addr_regs(src_joined):
                    child_roots, child_ok = self._before(def_idx, (kind, num), depth + 1, visiting)
                    out |= child_roots
                    complete = complete and child_ok
                    if is64:
                        hi_roots, hi_ok = self._before(def_idx, (kind, num + 1), depth + 1, visiting)
                        out |= hi_roots
                        complete = complete and hi_ok
            return frozenset(out), complete

        op_is_pair = _op_width(op) == PAIR_WIDTH
        is_imad_wide = op.startswith(("IMAD.WIDE", "UIMAD.WIDE"))
        for operand_idx, operand in enumerate(srcs):
            pair = op_is_pair and (not is_imad_wide or operand_idx == IMAD_WIDE_ACC_INDEX)
            for kind, num_text in REG_RE.findall(operand):
                num = int(num_text)
                child_roots, child_ok = self._before(def_idx, (kind, num), depth + 1, visiting)
                out |= child_roots
                complete = complete and child_ok
                if pair:
                    hi_roots, hi_ok = self._before(def_idx, (kind, num + 1), depth + 1, visiting)
                    out |= hi_roots
                    complete = complete and hi_ok
        return frozenset(out), complete


def _build_cfg(instructions: Sequence[Instruction]) -> tuple[list[list[int]], bool, list[bool], list[bool]]:
    n = len(instructions)
    addr_to_idx = {addr: idx for idx, (addr, _) in enumerate(instructions)}
    succ: list[list[int]] = [[] for _ in range(n)]
    has_acqbulk = False
    is_unpred_acqbulk = [False] * n
    is_global_load = [False] * n

    for idx, (_, inst) in enumerate(instructions):
        predicated = inst.startswith("@")
        body = _strip_pred(inst)
        op = body.split(" ", 1)[0]
        if op == "ACQBULK" or op.startswith("ACQBULK."):
            has_acqbulk = True
            is_unpred_acqbulk[idx] = not predicated
        if _is_global_load_op(op):
            is_global_load[idx] = True

        target_match = BRANCH_TARGET_RE.search(body)
        if op.startswith(BRANCH_TARGET_PREFIXES) and target_match:
            target_idx = addr_to_idx.get(int(target_match.group(1), 16))
            if target_idx is not None:
                succ[idx].append(target_idx)
        if not (op.startswith(UNCOND_TERM_PREFIXES) and not predicated) and idx + 1 < n:
            succ[idx].append(idx + 1)

    return succ, has_acqbulk, is_unpred_acqbulk, is_global_load


def _find_pre_wait_loads(instructions: Sequence[Instruction]) -> tuple[bool, list[int]]:
    n = len(instructions)
    if n == 0:
        return False, []

    succ, has_acqbulk, is_unpred_acqbulk, is_global_load = _build_cfg(instructions)
    reachable = [False] * n
    stack = [0]
    while stack:
        idx = stack.pop()
        if reachable[idx]:
            continue
        reachable[idx] = True
        if not is_unpred_acqbulk[idx]:
            stack.extend(succ[idx])

    pre_wait = [idx for idx in range(n) if reachable[idx] and is_global_load[idx]]
    return has_acqbulk, pre_wait


def parse_sass_functions(sass_text: str) -> list[tuple[str, list[Instruction]]]:
    """Parse ``Function : <name>`` blocks and SASS instructions from cuobjdump output."""
    functions: list[tuple[str, list[Instruction]]] = []
    current_name: str | None = None
    current_ins: list[Instruction] = []

    for line in sass_text.splitlines():
        if "Function : " in line:
            if current_name is not None:
                functions.append((current_name, current_ins))
            current_name = line.split("Function : ", 1)[1].strip()
            current_ins = []
            continue
        if current_name is not None:
            match = INS_RE.search(line)
            if match:
                current_ins.append((int(match.group(1), 16), match.group(2)))

    if current_name is not None:
        functions.append((current_name, current_ins))
    return functions


def load_allow_text(text: str, source: str = "<allow>") -> tuple[AllowRule, ...]:
    """Parse and validate allowlist rules from text."""
    rules: list[AllowRule] = []
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != PAIR_WIDTH:
            raise ValueError(f"{source}:{line_no}: expected '<family_regex> <tokens>', got {line!r}")
        pattern_text, tokens_raw = parts
        try:
            compiled = re.compile(pattern_text)
        except re.error as exc:
            raise ValueError(f"{source}:{line_no}: invalid regex {pattern_text!r}: {exc}") from exc

        tokens: set[str] = set()
        for raw_token in tokens_raw.split(","):
            token = raw_token.strip()
            if not token or not TOKEN_RE.fullmatch(token):
                raise ValueError(f"{source}:{line_no}: invalid allowlist token {raw_token.strip()!r}")
            tokens.add(token)
        rules.append(AllowRule(line_no=line_no, pattern_text=pattern_text, regex=compiled, tokens=frozenset(tokens)))
    return tuple(rules)


def load_allow(path: Path) -> tuple[AllowRule, ...]:
    return load_allow_text(path.read_text(encoding="utf-8"), source=str(path))


def demangle_names(names: Sequence[str]) -> list[str]:
    if not names:
        return []
    cppfilt = shutil.which("c++filt")
    if cppfilt is None:
        raise RuntimeError("c++filt not found in PATH")
    # Invoking system c++filt with fixed argument list (no shell).
    proc = subprocess.run(  # noqa: S603
        [cppfilt],
        input="\n".join(names) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"c++filt failed: {detail}")
    return proc.stdout.splitlines()


def _scan_kernel(mangled_name: str, family: str, instructions: Sequence[Instruction]) -> KernelScan:
    has_acqbulk, pre_wait_indices = _find_pre_wait_loads(instructions)
    if not has_acqbulk or not pre_wait_indices:
        return KernelScan(
            mangled_name=mangled_name,
            family=family,
            has_acqbulk=has_acqbulk,
            pre_wait_loads=(),
        )

    tracer = RegisterTracer(instructions)
    loads: list[PreWaitLoad] = []
    for idx in pre_wait_indices:
        addr, inst = instructions[idx]
        op, _, srcs = _split_instruction(inst)
        roots = tracer.trace_addr_operand(idx, ", ".join(srcs))
        loads.append(PreWaitLoad(address=addr, opcode=op, roots=roots or frozenset({"?"})))

    return KernelScan(
        mangled_name=mangled_name,
        family=family,
        has_acqbulk=True,
        pre_wait_loads=tuple(loads),
    )


def check_sass_text(sass_text: str, rules: Sequence[AllowRule] = ()) -> CheckReport:
    """Audit all kernels in a SASS dump text against PDL ordering invariants."""
    parsed = parse_sass_functions(sass_text)
    if not parsed:
        return CheckReport(kernels=(), violations=(), unused_rules=tuple(rules))

    demangled = demangle_names([name for name, _ in parsed])
    kernels = tuple(
        _scan_kernel(mangled, family_name(dem), ins) for (mangled, ins), dem in zip(parsed, demangled, strict=True)
    )

    matched_rule_indices: set[int] = set()
    violations: list[Violation] = []

    for kernel in kernels:
        allowed_tokens: set[str] = set()
        for rule_idx, rule in enumerate(rules):
            if rule.regex.fullmatch(kernel.family):
                matched_rule_indices.add(rule_idx)
                allowed_tokens |= rule.tokens

        if not kernel.has_acqbulk:
            if NO_ACQBULK_TOKEN not in allowed_tokens:
                violations.append(
                    Violation(
                        kernel_family=kernel.family,
                        mangled_name=kernel.mangled_name,
                        message=(
                            f"{kernel.family}: missing ACQBULK (griddepcontrol.wait) in PDL consumer kernel "
                            f"(call cudaGridDependencySynchronize() or list '{NO_ACQBULK_TOKEN}' in allowlist)"
                        ),
                    )
                )
            continue

        allowed_roots = allowed_tokens - {NO_ACQBULK_TOKEN}
        allowed_desc = ",".join(sorted(allowed_roots)) or "nothing"
        for load in kernel.pre_wait_loads:
            if not load.roots <= allowed_roots:
                roots_desc = ",".join(sorted(load.roots))
                violations.append(
                    Violation(
                        kernel_family=kernel.family,
                        mangled_name=kernel.mangled_name,
                        message=(
                            f"{kernel.family}: {load.opcode} at /*{load.address:04x}*/ before ACQBULK "
                            f"reads {roots_desc} (allowed: {allowed_desc})"
                        ),
                    )
                )

    unused = tuple(rule for idx, rule in enumerate(rules) if idx not in matched_rule_indices)
    return CheckReport(kernels=kernels, violations=tuple(violations), unused_rules=unused)


def _resolve_cuobjdump(cuobjdump: str) -> str:
    candidate = Path(cuobjdump)
    if candidate.is_file():
        return str(candidate)
    resolved = shutil.which(cuobjdump)
    if resolved is None:
        raise RuntimeError(f"cuobjdump executable not found: {cuobjdump}")
    return resolved


def _dump_sass(target: Path, cuobjdump_bin: str) -> str:
    if not target.exists():
        raise FileNotFoundError(f"target file not found: {target}")
    # Invoking cuobjdump with explicit argument list (no shell).
    proc = subprocess.run(  # noqa: S603
        [cuobjdump_bin, "--dump-sass", str(target)],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"cuobjdump --dump-sass failed for {target}: {detail}")
    return proc.stdout


def _expand_targets(paths: Sequence[Path]) -> list[Path]:
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(sorted(path.rglob("*.cu.o")))
        else:
            expanded.append(path)
    return expanded


def _collect_sass(sass_file: Path | None, targets: Sequence[Path], cuobjdump: str) -> str:
    chunks: list[str] = []
    if sass_file is not None:
        chunks.append(sass_file.read_text(encoding="utf-8", errors="replace"))
    if targets:
        expanded = _expand_targets(targets)
        if not expanded:
            raise RuntimeError("no CUDA objects found under target path(s)")
        cuobjdump_bin = _resolve_cuobjdump(cuobjdump)
        chunks.extend(_dump_sass(target, cuobjdump_bin) for target in expanded)
    return "\n".join(chunks)


def build_parser() -> argparse.ArgumentParser:
    default_allow = Path(__file__).resolve().with_name("pdl_order.allow")
    parser = argparse.ArgumentParser(
        description="Audit sm_120 SASS for mandatory ACQBULK and zero pre-wait activation loads."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        type=Path,
        help="Target ELF binary, static archive (.a), object (.cu.o), or build directory.",
    )
    parser.add_argument(
        "--allow",
        type=Path,
        default=default_allow,
        help=f"Path to PDL allowlist file (default: {default_allow}).",
    )
    parser.add_argument(
        "--cuobjdump",
        default="cuobjdump",
        help="Path or name of cuobjdump binary (default: cuobjdump).",
    )
    parser.add_argument(
        "--sass-file",
        type=Path,
        default=None,
        help="Read pre-dumped SASS text from FILE instead of (or in addition to) invoking cuobjdump.",
    )
    parser.add_argument(
        "--require-kernels",
        action="store_true",
        help="Fail if zero kernels are found in the SASS dump (always enforced).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sass_file is None and not args.targets:
        print("check_pdl_order: specify --sass-file or at least one target binary/archive", file=sys.stderr)
        return 1

    try:
        rules = load_allow(args.allow)
        sass_text = _collect_sass(args.sass_file, args.targets, args.cuobjdump)
        report = check_sass_text(sass_text, rules)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"check_pdl_order: error: {exc}", file=sys.stderr)
        return 1

    if not report.kernels:
        print("check_pdl_order: error: zero kernels found in SASS dump", file=sys.stderr)
        return 1

    if report.unused_rules:
        unused_names = ", ".join(f"{rule.pattern_text} (line {rule.line_no})" for rule in report.unused_rules)
        print(f"check_pdl_order: warning: unused allowlist rule(s) in {args.allow}: {unused_names}", file=sys.stderr)

    if report.violations:
        for violation in report.violations:
            print(violation.message, file=sys.stderr)
            print(f"    {violation.mangled_name}", file=sys.stderr)
        print(
            f"check_pdl_order: {len(report.violations)} violation(s) across {len(report.kernels)} kernel(s)",
            file=sys.stderr,
        )
        return 1

    acqbulk_count = sum(1 for kernel in report.kernels if kernel.has_acqbulk)
    print(f"check_pdl_order: OK ({len(report.kernels)} kernel(s) audited, {acqbulk_count} with ACQBULK)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
