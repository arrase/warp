#!/usr/bin/env python3
"""Smart WarpInfer benchmark suite runner (check / update)."""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from bench_diff import load_json

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIFF_SCRIPT = Path(__file__).resolve().with_name("bench_diff.py")
GEMM_REF_FILENAME = "l1_gemm_ref.json"

WARP_MAGIC = b"WARPINFR"
WARP_VERSION = 1
WARP_MAX_SECTIONS = 511
WARP_FILE_HEADER_STRUCT = struct.Struct("<8sIIQIIQ32s56s")
WARP_SECTION_ENTRY_STRUCT = struct.Struct("<48sQQQII32s16s")


@dataclass(frozen=True)
class ProbeEnvironment:
    gpu_slug: str
    cuda_version: str
    driver_version: str


def _find_meta_section_range(table_bytes: bytes) -> tuple[int, int] | None:
    for raw_name, offset, size, _, _, _, _, _ in WARP_SECTION_ENTRY_STRUCT.iter_unpack(table_bytes):
        name = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        if name == "meta":
            return offset, size
    return None


def _read_meta_model_id(handle: BinaryIO, offset: int, size: int, warp_path: Path) -> str | None:
    handle.seek(offset)
    meta_bytes = handle.read(size)
    if len(meta_bytes) != size:
        raise ValueError(f"{warp_path}: truncated meta section")
    meta_obj = json.loads(meta_bytes.decode("utf-8"))
    if not isinstance(meta_obj, dict):
        return None
    model_id = meta_obj.get("model_id")
    return model_id if isinstance(model_id, str) and model_id else None


def read_warp_model_id(warp_path: Path) -> str | None:
    with warp_path.open("rb") as handle:
        header_bytes = handle.read(WARP_FILE_HEADER_STRUCT.size)
        if len(header_bytes) != WARP_FILE_HEADER_STRUCT.size:
            raise ValueError(f"{warp_path}: truncated .warp header")

        magic, version, _, _, section_count, _, _, _, _ = WARP_FILE_HEADER_STRUCT.unpack(header_bytes)
        if magic != WARP_MAGIC or version != WARP_VERSION or section_count > WARP_MAX_SECTIONS:
            raise ValueError(f"{warp_path}: invalid .warp v1 header")

        table_size = section_count * WARP_SECTION_ENTRY_STRUCT.size
        table_bytes = handle.read(table_size)
        if len(table_bytes) != table_size:
            raise ValueError(f"{warp_path}: truncated .warp section table")

        meta_range = _find_meta_section_range(table_bytes)
        if meta_range is None:
            return None
        return _read_meta_model_id(handle, meta_range[0], meta_range[1], warp_path)


def probe_environment(build_dir: Path) -> ProbeEnvironment:
    probe_bin = build_dir / "warp-probe"
    # Invoking the local warp-probe binary with fixed non-shell arguments.
    proc = subprocess.run(  # noqa: S603
        [str(probe_bin), "--skip-benchmarks", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"warp-probe failed: {detail}")

    data = json.loads(proc.stdout)
    if not isinstance(data, dict):
        raise ValueError("warp-probe JSON output must be an object")

    values: dict[str, str] = {}
    for key in ("gpu_slug", "cuda_version", "driver_version"):
        val = data.get(key)
        if not isinstance(val, str) or not val:
            raise ValueError(f"warp-probe JSON missing non-empty '{key}'")
        values[key] = val

    return ProbeEnvironment(
        gpu_slug=values["gpu_slug"],
        cuda_version=values["cuda_version"],
        driver_version=values["driver_version"],
    )


def reference_matches(reference_path: Path, env: ProbeEnvironment, model_id: str | None) -> bool:
    if model_id is None or not reference_path.is_file():
        return False
    try:
        doc = load_json(reference_path)
    except (OSError, ValueError):
        return False
    return (
        doc.get("gpu_slug") == env.gpu_slug
        and doc.get("cuda_version") == env.cuda_version
        and doc.get("driver_version") == env.driver_version
        and doc.get("model_id") == model_id
    )


def run_warp_bench(
    build_dir: Path,
    suite: str,
    output_path: Path,
    warp_file: Path | None = None,
) -> dict[str, Any]:
    cmd = [
        str(build_dir / "warp-bench"),
        "--level",
        "l1",
        "--suite",
        suite,
        "--output",
        str(output_path),
    ]
    if warp_file is not None:
        cmd.extend(["--file", str(warp_file)])

    # Invoking the local warp-bench binary with explicit argument list (no shell).
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"warp-bench ({suite}) failed: {detail}")
    return load_json(output_path)


def run_bench_diff(baseline_path: Path, current_path: Path) -> bool:
    # Invoking bench_diff.py with the active Python interpreter and explicit paths.
    proc = subprocess.run(  # noqa: S603
        [sys.executable, str(BENCH_DIFF_SCRIPT), "--strict", str(baseline_path), str(current_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.stdout:
        print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")
    if proc.stderr:
        print(proc.stderr, end="" if proc.stderr.endswith("\n") else "\n", file=sys.stderr)
    return proc.returncode == 0


def _check_baseline_suite(
    build_dir: Path,
    baselines_dir: Path,
    tmp_dir: Path,
    suite: str,
    warp_file: Path | None,
) -> bool:
    filename = f"l1_{suite}.json"
    baseline_path = baselines_dir / filename
    if not baseline_path.is_file():
        print(
            f"error: missing baseline {baseline_path}; run 'uv run bench_suite.py update' first",
            file=sys.stderr,
        )
        return False

    current_path = tmp_dir / filename
    print(f"[bench_suite] RUN l1_{suite}")
    run_warp_bench(build_dir, suite, current_path, warp_file)
    return run_bench_diff(baseline_path, current_path)


def run_check(build_dir: Path, benchmarks_dir: Path, warp_file: Path | None) -> int:
    env = probe_environment(build_dir)
    baselines_dir = benchmarks_dir / "baselines" / env.gpu_slug
    reference_path = benchmarks_dir / "reference" / env.gpu_slug / GEMM_REF_FILENAME

    with tempfile.TemporaryDirectory(prefix="warp_bench_suite_") as tmp_name:
        tmp_dir = Path(tmp_name)
        all_passed = _check_baseline_suite(build_dir, baselines_dir, tmp_dir, "prober", None)

        if warp_file is not None:
            io_ok = _check_baseline_suite(build_dir, baselines_dir, tmp_dir, "io", warp_file)
            all_passed = all_passed and io_ok

            model_id = read_warp_model_id(warp_file)
            if reference_matches(reference_path, env, model_id):
                print(
                    f"[bench_suite] SKIP l1_gemm_ref: {reference_path} matches "
                    f"(gpu={env.gpu_slug}, cuda={env.cuda_version}, driver={env.driver_version}, model={model_id})"
                )
            else:
                print(
                    f"[bench_suite] RUN l1_gemm_ref: reference missing or environment/model changed "
                    f"(gpu={env.gpu_slug}, cuda={env.cuda_version}, driver={env.driver_version}, model={model_id})"
                )
                tmp_ref = tmp_dir / GEMM_REF_FILENAME
                ref_doc = run_warp_bench(build_dir, "gemm_ref", tmp_ref, warp_file)
                if ref_doc.get("throttled"):
                    print(
                        "[bench_suite] WARNING: l1_gemm_ref run was throttled; cool GPU before updating reference",
                        file=sys.stderr,
                    )
                print(
                    f"[bench_suite] NOTE: run 'uv run bench_suite.py update --warp-file {warp_file}' "
                    f"and commit the updated {reference_path}"
                )

    return 0 if all_passed else 1


def _run_for_update(
    build_dir: Path,
    tmp_dir: Path,
    suite: str,
    target_path: Path,
    warp_file: Path | None,
) -> Path | None:
    tmp_out = tmp_dir / target_path.name
    print(f"[bench_suite] RUN l1_{suite}")
    doc = run_warp_bench(build_dir, suite, tmp_out, warp_file)
    if doc.get("throttled") is not False:
        print(
            f"error: refusing to update benchmarks because l1_{suite} reported throttled={doc.get('throttled')!r} "
            "(Spec §8.3 requires throttled=false)",
            file=sys.stderr,
        )
        return None
    return tmp_out


def run_update(build_dir: Path, benchmarks_dir: Path, warp_file: Path | None) -> int:
    env = probe_environment(build_dir)
    baselines_dir = benchmarks_dir / "baselines" / env.gpu_slug
    reference_path = benchmarks_dir / "reference" / env.gpu_slug / GEMM_REF_FILENAME

    with tempfile.TemporaryDirectory(prefix="warp_bench_suite_") as tmp_name:
        tmp_dir = Path(tmp_name)
        staged: list[tuple[Path, Path]] = []

        prober_dst = baselines_dir / "l1_prober.json"
        prober_tmp = _run_for_update(build_dir, tmp_dir, "prober", prober_dst, None)
        if prober_tmp is None:
            return 1
        staged.append((prober_tmp, prober_dst))

        if warp_file is not None:
            io_dst = baselines_dir / "l1_io.json"
            io_tmp = _run_for_update(build_dir, tmp_dir, "io", io_dst, warp_file)
            if io_tmp is None:
                return 1
            staged.append((io_tmp, io_dst))

            model_id = read_warp_model_id(warp_file)
            if reference_matches(reference_path, env, model_id):
                print(
                    f"[bench_suite] SKIP l1_gemm_ref: {reference_path} already matches "
                    f"(gpu={env.gpu_slug}, cuda={env.cuda_version}, driver={env.driver_version}, model={model_id})"
                )
            else:
                ref_tmp = _run_for_update(build_dir, tmp_dir, "gemm_ref", reference_path, warp_file)
                if ref_tmp is None:
                    return 1
                staged.append((ref_tmp, reference_path))

        for src, dst in staged:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            print(f"[bench_suite] WROTE {dst}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run WarpInfer L1 benchmark suites with automatic reference caching.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("check", "Run code-dependent suites against baselines and verify reference freshness."),
        ("update", "Regenerate baselines and (when environment/model changed) reference JSONs."),
    ):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument(
            "--warp-file",
            type=Path,
            default=None,
            help="Path to .warp model file (enables l1_io and l1_gemm_ref suites).",
        )
        sub.add_argument(
            "--build",
            type=Path,
            default=REPO_ROOT / "build",
            help="Path to CMake build directory containing warp-probe and warp-bench.",
        )
        sub.add_argument(
            "--benchmarks-dir",
            type=Path,
            default=REPO_ROOT / "benchmarks",
            help="Path to benchmarks/ directory.",
        )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "check":
            return run_check(args.build, args.benchmarks_dir, args.warp_file)
        return run_update(args.build, args.benchmarks_dir, args.warp_file)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
