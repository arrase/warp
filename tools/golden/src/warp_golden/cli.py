"""Command-line interface for warp-golden."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from warp_golden.package import GoldenError, generate_synthetic_package, verify_package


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

    ver = subparsers.add_parser("verify", help="Verify an existing golden package.")
    ver.add_argument("package_dir", type=Path, help="Path to the golden package directory.")

    return parser


def run_cli(argv: list[str]) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate":
        output_raw = args.output or os.environ.get("WARPINFER_GOLDEN_DIR", "")
        if not output_raw:
            print(
                "error: --output is required when WARPINFER_GOLDEN_DIR is not set",
                file=sys.stderr,
            )
            return 1
        output_dir = Path(output_raw)
        try:
            manifest = generate_synthetic_package(
                output_dir=output_dir,
                seed=args.seed,
                repo_id=args.repo_id,
                revision=args.revision,
            )
        except GoldenError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"generated golden package at {output_dir} ({len(manifest['tensors'])} tensors)")
        return 0

    if args.command == "verify":
        try:
            manifest = verify_package(args.package_dir)
        except GoldenError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"verified golden package at {args.package_dir} ({len(manifest['tensors'])} tensors)")
        return 0

    return 1


def main() -> None:
    raise SystemExit(run_cli(sys.argv[1:]))
