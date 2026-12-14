"""Command-line interface for warp-golden."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from warp_golden.package import (
    DEFAULT_EMBED_ROWS,
    DEFAULT_QAT_REPO_ID,
    GoldenError,
    extract_qat_package,
    generate_synthetic_package,
    verify_package,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="warp-golden",
        description="Generate and verify WarpInfer golden reference packages.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen = subparsers.add_parser("generate", help="Generate a synthetic golden package.")
    gen.add_argument(
        "--output",
        default="",
        help="Output package directory (falls back to WARPINFER_GOLDEN_DIR).",
    )
    gen.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    gen.add_argument(
        "--repo-id",
        default="warpinfer/synthetic-layer",
        help="Repository identifier recorded in manifest.json.",
    )
    gen.add_argument(
        "--revision",
        default="v0.0-s1",
        help="Revision identifier recorded in manifest.json.",
    )

    ext = subparsers.add_parser(
        "extract-qat",
        help="Extract a representative golden package from a local HF QAT checkpoint.",
    )
    ext.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Local Hugging Face safetensors checkpoint directory.",
    )
    ext.add_argument(
        "--output",
        default="",
        help="Output package directory (falls back to WARPINFER_GOLDEN_DIR).",
    )
    ext.add_argument(
        "--repo-id",
        default=DEFAULT_QAT_REPO_ID,
        help="Repository identifier recorded in manifest.json.",
    )
    ext.add_argument(
        "--revision",
        default="",
        help="Revision identifier recorded in manifest.json (defaults to snapshots/<sha> or 'local').",
    )
    ext.add_argument(
        "--layers",
        default=None,
        help="Comma-separated layer indices to extract (e.g. '0,5,47').",
    )
    ext.add_argument(
        "--embed-rows",
        type=int,
        default=DEFAULT_EMBED_ROWS,
        help="Number of leading rows to slice from embed_tokens.weight.",
    )

    ver = subparsers.add_parser("verify", help="Verify an existing golden package.")
    ver.add_argument("package_dir", type=Path, help="Path to the golden package directory.")

    return parser


def _resolve_output_dir(output_arg: str) -> Path:
    output_raw = output_arg or os.environ.get("WARPINFER_GOLDEN_DIR", "")
    if not output_raw:
        raise GoldenError("--output is required when WARPINFER_GOLDEN_DIR is not set")
    return Path(output_raw)


def _parse_layers(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    parts = [part.strip() for part in raw.split(",")]
    if not raw.strip() or any(not part for part in parts):
        raise GoldenError(f"invalid --layers value '{raw}': expected comma-separated integers")
    try:
        return [int(part) for part in parts]
    except ValueError as exc:
        raise GoldenError(f"invalid --layers value '{raw}': expected comma-separated integers") from exc


def _run_generate(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = generate_synthetic_package(
        output_dir=output_dir,
        seed=args.seed,
        repo_id=args.repo_id,
        revision=args.revision,
    )
    print(f"generated golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_extract_qat(args: argparse.Namespace) -> None:
    output_dir = _resolve_output_dir(args.output)
    manifest = extract_qat_package(
        input_dir=args.input,
        output_dir=output_dir,
        repo_id=args.repo_id,
        revision=args.revision,
        layers=_parse_layers(args.layers),
        embed_rows=args.embed_rows,
    )
    print(f"extracted QAT golden package at {output_dir} ({len(manifest['tensors'])} tensors)")


def _run_verify(args: argparse.Namespace) -> None:
    manifest = verify_package(args.package_dir)
    print(f"verified golden package at {args.package_dir} ({len(manifest['tensors'])} tensors)")


def run_cli(argv: list[str]) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "generate": _run_generate,
        "extract-qat": _run_extract_qat,
        "verify": _run_verify,
    }
    try:
        handlers[args.command](args)
    except GoldenError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    raise SystemExit(run_cli(sys.argv[1:]))
