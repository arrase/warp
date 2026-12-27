#!/usr/bin/env python3
"""Audit shared runtime directories for v1 model-isolation layering invariants.

Enforces three rules across ``include/`` and shared runtime libraries:
  1. ``no-model-include``: zero ``#include`` directives referencing ``models/`` or ``src/models/``.
  2. ``no-cmake-model-dep``: zero shared-runtime CMake references to ``warp_model_*``
     or ``warp_speculative_mtp`` targets.
  3. ``no-model-token``: zero model-specific names, identifiers, or reasoning dialect tags
     (with a narrow allowlist for the ``.warp`` container discriminator headers
     ``src/internal/warp/warp_format.hpp`` and ``src/internal/warp/warp_convert.hpp``).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

AUDITED_DIRS: tuple[str, ...] = (
    "include",
    "src/scheduler",
    "src/sampling",
    "src/speculative",
    "src/vmm",
    "src/cublaslt",
    "src/prober",
    "src/loader",
    "src/platform",
    "src/kernels",
    "src/attn",
    "src/gdn",
    "src/eval",
    "src/golden",
    "src/internal",
)

SOURCE_SUFFIXES: frozenset[str] = frozenset({".h", ".hh", ".hpp", ".hxx", ".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh"})

MODEL_TOKEN_ALLOWLIST: frozenset[str] = frozenset(
    {
        "src/internal/warp/warp_format.hpp",
        "src/internal/warp/warp_convert.hpp",
    }
)

MODEL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"](?:[^>"]*/)?models/[^>"]*[>"]')
CMAKE_MODEL_DEP_RE = re.compile(
    r"\bwarp_model_[A-Za-z0-9_-]*|\bwarp_speculative_mtp[A-Za-z0-9_-]*|(?<![A-Za-z0-9_])(?:src/)?models/",
    re.IGNORECASE,
)
MODEL_TOKEN_RE = re.compile(
    r"gemma(?:[_ -]?4)"
    r"|qwen[_ -]?4"
    r"|qwen3[._ -]?5"
    r"|pplx"
    r"|embedding[_ -]?gemma"
    r"|<\|channel>"
    r"|<channel\|>"
    r"|<\|tool_call>"
    r"|<tool_call\|>"
    r"|<\|tool_response>"
    r"|<tool_response\|>"
    r"|<\|turn>"
    r"|<turn\|>"
    r"|<\|think\|>"
    r"|<think>"
    r"|</think>",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Violation:
    rel_path: str
    line_no: int
    rule: str
    message: str

    def format(self) -> str:
        return f"{self.rel_path}:{self.line_no}: {self.rule}: {self.message}"


@dataclass(frozen=True)
class LayeringReport:
    files_scanned: int
    violations: tuple[Violation, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


def _is_cmake_file(path: Path) -> bool:
    return path.name == "CMakeLists.txt" or path.suffix == ".cmake"


def _is_audited_file(path: Path) -> bool:
    return path.suffix in SOURCE_SUFFIXES or _is_cmake_file(path)


def collect_audited_files(repo_root: Path) -> list[Path]:
    """Return sorted source, header, and CMake files across existing audited directories."""
    files: list[Path] = []
    for rel_dir in AUDITED_DIRS:
        target_dir = repo_root / rel_dir
        if not target_dir.is_dir():
            continue
        files.extend(path for path in target_dir.rglob("*") if path.is_file() and _is_audited_file(path))
    return sorted(set(files))


def scan_file(path: Path, repo_root: Path) -> list[Violation]:
    """Audit a single file against all applicable layering rules."""
    rel_path = path.relative_to(repo_root).as_posix()
    is_cmake = _is_cmake_file(path)
    is_source = path.suffix in SOURCE_SUFFIXES
    allow_model_tokens = rel_path in MODEL_TOKEN_ALLOWLIST
    violations: list[Violation] = []

    text = path.read_text(encoding="utf-8")
    for line_no, line in enumerate(text.splitlines(), start=1):
        if is_source and MODEL_INCLUDE_RE.search(line):
            violations.append(
                Violation(
                    rel_path=rel_path,
                    line_no=line_no,
                    rule="no-model-include",
                    message=f"forbidden include of models/ in shared runtime: {line.strip()}",
                )
            )
        if is_cmake:
            cmake_match = CMAKE_MODEL_DEP_RE.search(line)
            if cmake_match:
                violations.append(
                    Violation(
                        rel_path=rel_path,
                        line_no=line_no,
                        rule="no-cmake-model-dep",
                        message=f"forbidden CMake reference to model target '{cmake_match.group(0)}'",
                    )
                )
        if not allow_model_tokens:
            token_match = MODEL_TOKEN_RE.search(line)
            if token_match:
                violations.append(
                    Violation(
                        rel_path=rel_path,
                        line_no=line_no,
                        rule="no-model-token",
                        message=f"forbidden model-specific token '{token_match.group(0)}' in shared runtime",
                    )
                )

    return violations


def check_repo(repo_root: Path) -> LayeringReport:
    """Audit all shared runtime files under repo_root."""
    resolved_root = repo_root.resolve()
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"repository root does not exist: {repo_root}")

    files = collect_audited_files(resolved_root)
    violations: list[Violation] = []
    for path in files:
        violations.extend(scan_file(path, resolved_root))
    return LayeringReport(files_scanned=len(files), violations=tuple(violations))


def build_parser() -> argparse.ArgumentParser:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Audit shared runtime sources, headers, and CMake files for model-isolation violations."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help=f"Repository root directory to audit (default: {default_root}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = check_repo(args.root)
    except (OSError, ValueError) as exc:
        print(f"check_model_layering: error: {exc}", file=sys.stderr)
        return 1

    if report.violations:
        for violation in report.violations:
            print(violation.format(), file=sys.stderr)
        print(
            f"check_model_layering: {len(report.violations)} violation(s) across {report.files_scanned} file(s)",
            file=sys.stderr,
        )
        return 1

    print(f"check_model_layering: OK ({report.files_scanned} file(s) audited)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
