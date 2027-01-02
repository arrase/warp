#!/usr/bin/env python3
"""Audit runtime, cross-pipeline, and Rust crate layering invariants.

Enforces three isolation layers across the repository:
  1. Shared C++/CUDA runtime (`include/` and shared libraries under `src/`):
     - `no-model-include`: zero `#include` directives referencing `models/`, `speculative_dflash2/`,
       `speculative_mtp/`, or `dflash2_` headers.
     - `no-cmake-model-dep`: zero CMake references to `warp_model_*`, `warp_pipe_b_*`,
       `warp_speculative_mtp*`, or `warp_speculative_dflash2*` targets.
     - `no-model-token`: zero model-specific names, identifiers, or reasoning dialect tags
       (narrow allowlist for `.warp` container discriminator headers).
  2. Pipeline A <-> Pipeline B isolation (`src/models/`):
     - `no-pipe-b-to-pipe-a-cmake-dep` / `no-pipe-b-to-pipe-a-include`: Pipeline B models
       (`src/models/embeddinggemma2/`) must not include or link Pipeline A runtime, paged
       `warp_attn`, `warp_scheduler*`, `warp_sampling*`, `warp_speculative*`, `warp_gdn*`,
       `warp_qsa*`, `warp_4hc*`, `warp_ple*`, `warp_kernels_*`, or `warp_model_*` targets.
     - `no-pipe-a-to-pipe-b-cmake-dep` / `no-pipe-a-to-pipe-b-include`: Pipeline A models
       (`src/models/{gemma4_12b,gemma4_26b,pplx_decider,qwen4_35b}/`,
       `src/encoders/qwen_vit/`, and `src/speculative_dflash2/`) must not include or link
       `warp_pipe_b_*` or `pipeline_b_runtime`.
  3. Rust crate boundaries (`crates/`):
     - `no-rust-model-token`: zero model-specific names/tags in shared low-level crates
       (`warp-ffi`, `warp-security`, `warp-media-*`), with a narrow allowlist for media DSP
       profile presets.
     - `no-rust-reverse-dep`: enforces acyclic crate dependency boundaries in `Cargo.toml`.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Sequence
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
    "src/qsa",
    "src/hc",
    "src/ple",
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

PIPE_A_MODEL_DIRS: tuple[str, ...] = (
    "src/models/gemma4_12b",
    "src/models/gemma4_26b",
    "src/models/pplx_decider",
    "src/models/qwen4_35b",
    "src/encoders/qwen_vit",
    "src/speculative_dflash2",
)

PIPE_B_MODEL_DIRS: tuple[str, ...] = ("src/models/embeddinggemma2",)

RUST_MODEL_TOKEN_DIRS: tuple[str, ...] = (
    "crates/warp-ffi/src",
    "crates/warp-security/src",
    "crates/warp-media-image/src",
    "crates/warp-media-audio/src",
    "crates/warp-media-pool/src",
)

RUST_MODEL_TOKEN_ALLOWLIST: frozenset[str] = frozenset(
    {
        "crates/warp-media-image/src/lib.rs",
        "crates/warp-media-image/src/profile.rs",
        "crates/warp-media-image/src/bin/bench_image_dsp.rs",
        "crates/warp-media-audio/src/profile.rs",
        "crates/warp-media-audio/src/mel.rs",
        "crates/warp-media-audio/src/bin/bench_audio_dsp.rs",
    }
)

RUST_FORBIDDEN_DEPS: dict[str, frozenset[str]] = {
    "warp-ffi": frozenset(
        {
            "warp-tokenizer",
            "warp-server",
            "warp-parsers",
            "warp-security",
            "warp-media-image",
            "warp-media-audio",
            "warp-media-pool",
            "warp",
        }
    ),
    "warp-security": frozenset(
        {
            "warp-ffi",
            "warp-tokenizer",
            "warp-server",
            "warp-parsers",
            "warp-media-image",
            "warp-media-audio",
            "warp-media-pool",
            "warp",
        }
    ),
    "warp-media-pool": frozenset(
        {
            "warp-ffi",
            "warp-security",
            "warp-tokenizer",
            "warp-server",
            "warp-parsers",
            "warp-media-image",
            "warp-media-audio",
            "warp",
        }
    ),
    "warp-media-image": frozenset(
        {
            "warp-ffi",
            "warp-security",
            "warp-tokenizer",
            "warp-server",
            "warp-parsers",
            "warp-media-audio",
            "warp",
        }
    ),
    "warp-media-audio": frozenset(
        {
            "warp-ffi",
            "warp-security",
            "warp-tokenizer",
            "warp-server",
            "warp-parsers",
            "warp-media-image",
            "warp",
        }
    ),
    "warp-tokenizer": frozenset({"warp-server", "warp"}),
    "warp-parsers": frozenset({"warp-server", "warp-tokenizer", "warp"}),
}

MODEL_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"](?:(?:[^>"]*/)?(?:models|speculative_dflash2|speculative_mtp)/[^>"]*|(?:[^>"]*/)?dflash2_[^>"]*)[>"]'
)
CMAKE_MODEL_DEP_RE = re.compile(
    r"\bwarp_model_[A-Za-z0-9_-]*"
    r"|\bwarp_pipe_b_[A-Za-z0-9_-]*"
    r"|\bwarp_speculative_mtp[A-Za-z0-9_-]*"
    r"|\bwarp_speculative_dflash2[A-Za-z0-9_-]*"
    r"|(?<![A-Za-z0-9_])(?:src/)?models/",
    re.IGNORECASE,
)
PIPE_B_FORBIDDEN_CMAKE_DEP_RE = re.compile(
    r"\bwarp_pipeline_a_runtime\b"
    r"|\bwarp_attn\b"
    r"|\bwarp_scheduler[A-Za-z0-9_-]*"
    r"|\bwarp_sampling[A-Za-z0-9_-]*"
    r"|\bwarp_speculative[A-Za-z0-9_-]*"
    r"|\bwarp_gdn[A-Za-z0-9_-]*"
    r"|\bwarp_qsa[A-Za-z0-9_-]*"
    r"|\bwarp_4hc[A-Za-z0-9_-]*"
    r"|\bwarp_ple[A-Za-z0-9_-]*"
    r"|\bwarp_qwen_vit\b"
    r"|\bwarp_kernels_[A-Za-z0-9_-]*"
    r"|\bwarp_model_[A-Za-z0-9_-]*"
)
PIPE_B_FORBIDDEN_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"](?:'
    r"warp/core/pipeline_a_runtime\.hpp"
    r"|warp/attn/attn\.hpp"
    r"|warp/(?:scheduler|sampling|speculative|gdn|qsa|hc|ple)/[^>\"]+"
    r"|warp/kernels/(?!pdl\.cuh[>\"])[^>\"]+"
    r"|(?:[^>\"]*/)?(?:(?:models|encoders)/)?(?:gemma4_12b|gemma4_26b|pplx_decider|qwen4_35b|qwen_vit|speculative_dflash2)/[^>\"]+"
    r"|(?:[^>\"]*/)?dflash2_[^>\"]+"
    r')[>"]'
)
PIPE_A_FORBIDDEN_CMAKE_DEP_RE = re.compile(
    r"\bwarp_pipe_b_[A-Za-z0-9_-]*|\bwarp_pipeline_b_runtime\b",
    re.IGNORECASE,
)
PIPE_A_FORBIDDEN_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"](?:[^>"]*(?:pipeline_b_runtime|embeddinggemma2|embgemma2)[^>"]*)[>"]'
)
CARGO_SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
CARGO_DEP_KEY_RE = re.compile(r"^\s*([A-Za-z0-9_-]+)\s*=")
RUST_CFG_TEST_RE = re.compile(r"^\s*#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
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


def collect_dir_files(repo_root: Path, dirs: Sequence[str], predicate: Callable[[Path], bool]) -> list[Path]:
    files: list[Path] = []
    for rel_dir in dirs:
        target_dir = repo_root / rel_dir
        if not target_dir.is_dir():
            continue
        files.extend(path for path in target_dir.rglob("*") if path.is_file() and predicate(path))
    return sorted(set(files))


def collect_audited_files(repo_root: Path) -> list[Path]:
    """Return sorted source, header, and CMake files across existing audited directories."""
    return collect_dir_files(repo_root, AUDITED_DIRS, _is_audited_file)


def scan_pipe_b_file(path: Path, repo_root: Path) -> list[Violation]:
    """Verify a Pipeline B model file never includes or links Pipeline A targets."""
    rel_path = path.relative_to(repo_root).as_posix()
    is_cmake = _is_cmake_file(path)
    is_source = path.suffix in SOURCE_SUFFIXES
    violations: list[Violation] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if is_cmake:
            match = PIPE_B_FORBIDDEN_CMAKE_DEP_RE.search(line)
            if match:
                violations.append(
                    Violation(
                        rel_path=rel_path,
                        line_no=line_no,
                        rule="no-pipe-b-to-pipe-a-cmake-dep",
                        message=f"forbidden Pipeline A CMake target '{match.group(0)}' in Pipeline B model",
                    )
                )
        if is_source and PIPE_B_FORBIDDEN_INCLUDE_RE.search(line):
            violations.append(
                Violation(
                    rel_path=rel_path,
                    line_no=line_no,
                    rule="no-pipe-b-to-pipe-a-include",
                    message=f"forbidden Pipeline A include in Pipeline B model: {line.strip()}",
                )
            )
    return violations


def scan_pipe_a_file(path: Path, repo_root: Path) -> list[Violation]:
    """Verify a Pipeline A model file never includes or links Pipeline B targets."""
    rel_path = path.relative_to(repo_root).as_posix()
    is_cmake = _is_cmake_file(path)
    is_source = path.suffix in SOURCE_SUFFIXES
    violations: list[Violation] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if is_cmake:
            match = PIPE_A_FORBIDDEN_CMAKE_DEP_RE.search(line)
            if match:
                violations.append(
                    Violation(
                        rel_path=rel_path,
                        line_no=line_no,
                        rule="no-pipe-a-to-pipe-b-cmake-dep",
                        message=f"forbidden Pipeline B CMake target '{match.group(0)}' in Pipeline A model",
                    )
                )
        if is_source and PIPE_A_FORBIDDEN_INCLUDE_RE.search(line):
            violations.append(
                Violation(
                    rel_path=rel_path,
                    line_no=line_no,
                    rule="no-pipe-a-to-pipe-b-include",
                    message=f"forbidden Pipeline B include in Pipeline A model: {line.strip()}",
                )
            )
    return violations


def scan_rust_source_file(path: Path, repo_root: Path) -> list[Violation]:
    """Verify low-level Rust crates stay free of model-specific tokens outside unit tests."""
    rel_path = path.relative_to(repo_root).as_posix()
    if rel_path in RUST_MODEL_TOKEN_ALLOWLIST:
        return []
    violations: list[Violation] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if RUST_CFG_TEST_RE.match(line):
            break
        match = MODEL_TOKEN_RE.search(line)
        if match:
            violations.append(
                Violation(
                    rel_path=rel_path,
                    line_no=line_no,
                    rule="no-rust-model-token",
                    message=f"forbidden model-specific token '{match.group(0)}' in shared Rust crate",
                )
            )
    return violations


def scan_cargo_toml(path: Path, repo_root: Path) -> list[Violation]:
    """Verify crate Cargo.toml dependencies obey the workspace layering DAG."""
    crate_name = path.parent.name
    forbidden = RUST_FORBIDDEN_DEPS.get(crate_name)
    if not forbidden:
        return []
    rel_path = path.relative_to(repo_root).as_posix()
    violations: list[Violation] = []
    in_dep_section = False
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.split("#", 1)[0]
        sec_match = CARGO_SECTION_RE.match(line)
        if sec_match:
            section = sec_match.group(1).strip()
            in_dep_section = section in {"dependencies", "dev-dependencies", "build-dependencies"} or section.endswith(
                ".dependencies"
            )
            continue
        if not in_dep_section:
            continue
        key_match = CARGO_DEP_KEY_RE.match(line)
        if key_match and key_match.group(1) in forbidden:
            dep = key_match.group(1)
            violations.append(
                Violation(
                    rel_path=rel_path,
                    line_no=line_no,
                    rule="no-rust-reverse-dep",
                    message=f"crate '{crate_name}' must not depend on '{dep}'",
                )
            )
    return violations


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
    """Audit shared runtime, cross-pipeline, and Rust crate boundaries under repo_root."""
    resolved_root = repo_root.resolve()
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"repository root does not exist: {repo_root}")

    shared_files = collect_audited_files(resolved_root)
    pipe_b_files = collect_dir_files(resolved_root, PIPE_B_MODEL_DIRS, _is_audited_file)
    pipe_a_files = collect_dir_files(resolved_root, PIPE_A_MODEL_DIRS, _is_audited_file)
    rust_src_files = collect_dir_files(resolved_root, RUST_MODEL_TOKEN_DIRS, lambda p: p.suffix == ".rs")
    crates_dir = resolved_root / "crates"
    cargo_files = sorted(crates_dir.glob("*/Cargo.toml")) if crates_dir.is_dir() else []

    violations: list[Violation] = []
    for path in shared_files:
        violations.extend(scan_file(path, resolved_root))
    for path in pipe_b_files:
        violations.extend(scan_pipe_b_file(path, resolved_root))
    for path in pipe_a_files:
        violations.extend(scan_pipe_a_file(path, resolved_root))
    for path in rust_src_files:
        violations.extend(scan_rust_source_file(path, resolved_root))
    for path in cargo_files:
        violations.extend(scan_cargo_toml(path, resolved_root))

    total_scanned = len(shared_files) + len(pipe_b_files) + len(pipe_a_files) + len(rust_src_files) + len(cargo_files)
    return LayeringReport(files_scanned=total_scanned, violations=tuple(violations))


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
