"""Safetensors + manifest.json golden package generation and verification."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import ml_dtypes  # Registers NumPy's bfloat16 dtype needed by safetensors.numpy.
import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file

SCHEMA_VERSION = 1
ALLOWED_DTYPES = frozenset({"F32", "BF16", "F16"})
DTYPE_TO_NAME: dict[np.dtype[Any], str] = {
    np.dtype(np.float32): "F32",
    np.dtype(ml_dtypes.bfloat16): "BF16",
    np.dtype(np.float16): "F16",
}
TENSORS_FILENAME = "tensors.safetensors"
MANIFEST_FILENAME = "manifest.json"
HEX_DIGITS = frozenset("0123456789abcdef")
SHA256_HEX_LENGTH = 64


class GoldenError(ValueError):
    """Raised when a golden package violates schema, integrity, or numeric invariants."""


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def build_synthetic_tensors(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    norm_weight = rng.uniform(0.5, 1.5, size=(16,))
    hidden = rng.normal(0.0, 0.5, size=(4, 16))
    proj = rng.normal(0.0, 0.25, size=(8, 16))
    logits = rng.normal(0.0, 2.0, size=(4, 12))

    return {
        "layer0.hidden_bf16": hidden.astype(ml_dtypes.bfloat16),
        "layer0.logits_bf16": logits.astype(ml_dtypes.bfloat16),
        "layer0.logits_f16": logits.astype(np.float16),
        "layer0.logits_f32": logits.astype(np.float32),
        "layer0.norm_weight": norm_weight.astype(np.float32),
        "layer0.proj_f16": proj.astype(np.float16),
    }


def write_package(
    output_dir: Path,
    tensors: dict[str, np.ndarray],
    repo_id: str,
    revision: str,
) -> dict[str, Any]:
    if not repo_id:
        raise GoldenError("repo_id must be non-empty")
    if not revision:
        raise GoldenError("revision must be non-empty")
    if not tensors:
        raise GoldenError("tensors must be non-empty")

    contiguous: dict[str, np.ndarray] = {}
    tensor_entries: list[dict[str, Any]] = []
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype not in DTYPE_TO_NAME:
            raise GoldenError(f"unsupported dtype '{arr.dtype}' for tensor '{name}'")
        if not bool(np.isfinite(arr.astype(np.float64)).all()):
            raise GoldenError(f"tensor '{name}' contains non-finite values (NaN or Inf)")
        contiguous[name] = arr
        tensor_entries.append(
            {
                "name": name,
                "file": TENSORS_FILENAME,
                "dtype": DTYPE_TO_NAME[arr.dtype],
                "shape": [int(dim) for dim in arr.shape],
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    tensors_path = output_dir / TENSORS_FILENAME
    save_file(contiguous, str(tensors_path))

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "repo_id": repo_id,
        "revision": revision,
        "files_sha256": {
            TENSORS_FILENAME: sha256_file(tensors_path),
        },
        "tensors": tensor_entries,
    }
    manifest_path = output_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def generate_synthetic_package(
    output_dir: Path,
    seed: int = 42,
    repo_id: str = "warpinfer/synthetic-layer",
    revision: str = "v0.0-s1",
) -> dict[str, Any]:
    tensors = build_synthetic_tensors(seed)
    return write_package(output_dir, tensors, repo_id=repo_id, revision=revision)


def _resolve_package_file(package_root: Path, rel_name: str) -> Path:
    if not rel_name or Path(rel_name).is_absolute():
        raise GoldenError(f"invalid relative file path '{rel_name}' in manifest")
    resolved = (package_root / rel_name).resolve()
    if not resolved.is_relative_to(package_root):
        raise GoldenError(f"file path '{rel_name}' escapes package directory")
    return resolved


def _is_valid_sha256_hex(value: object) -> bool:
    return isinstance(value, str) and len(value) == SHA256_HEX_LENGTH and all(c in HEX_DIGITS for c in value)


def _load_manifest_dict(package_root: Path) -> dict[str, Any]:
    manifest_path = package_root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise GoldenError(f"missing manifest file: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GoldenError(f"failed to parse {MANIFEST_FILENAME}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise GoldenError("manifest root must be a JSON object")
    return manifest


def _validate_manifest_header(manifest: dict[str, Any]) -> None:
    schema_version = manifest.get("schema_version")
    if type(schema_version) is not int or schema_version != SCHEMA_VERSION:
        raise GoldenError(f"unsupported schema_version: {schema_version!r} (expected {SCHEMA_VERSION})")
    repo_id = manifest.get("repo_id")
    if not isinstance(repo_id, str) or not repo_id:
        raise GoldenError("manifest 'repo_id' must be a non-empty string")
    revision = manifest.get("revision")
    if not isinstance(revision, str) or not revision:
        raise GoldenError("manifest 'revision' must be a non-empty string")


def _verify_manifest_files(package_root: Path, files_sha256: object) -> dict[str, Path]:
    if not isinstance(files_sha256, dict) or not files_sha256:
        raise GoldenError("manifest 'files_sha256' must be a non-empty object")

    resolved_files: dict[str, Path] = {}
    for rel_name, expected_hash in files_sha256.items():
        if not isinstance(rel_name, str):
            raise GoldenError("file name in 'files_sha256' must be a string")
        if not _is_valid_sha256_hex(expected_hash):
            raise GoldenError(f"invalid SHA-256 hex digest for '{rel_name}'")
        file_path = _resolve_package_file(package_root, rel_name)
        if not file_path.is_file():
            raise GoldenError(f"missing referenced file: {rel_name}")
        actual_hash = sha256_file(file_path)
        if actual_hash != expected_hash:
            raise GoldenError(f"SHA-256 mismatch for '{rel_name}': expected {expected_hash}, got {actual_hash}")
        resolved_files[rel_name] = file_path
    return resolved_files


def _validate_tensor_entry(
    idx: int, entry: object, seen_names: set[str], resolved_files: dict[str, Path]
) -> tuple[str, dict[str, Any]]:
    if not isinstance(entry, dict):
        raise GoldenError(f"tensors[{idx}] must be a JSON object")
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        raise GoldenError(f"tensors[{idx}].name must be a non-empty string")
    if name in seen_names:
        raise GoldenError(f"duplicate tensor declaration: '{name}'")
    seen_names.add(name)

    rel_file = entry.get("file")
    if not isinstance(rel_file, str) or rel_file not in resolved_files:
        raise GoldenError(f"tensor '{name}' references undeclared file '{rel_file}'")
    dtype = entry.get("dtype")
    if not isinstance(dtype, str) or dtype not in ALLOWED_DTYPES:
        raise GoldenError(f"tensor '{name}' has unsupported dtype '{dtype}'")
    shape = entry.get("shape")
    if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
        raise GoldenError(f"tensor '{name}' has invalid shape {shape!r}")
    return rel_file, entry


def _group_manifest_tensors(tensors_meta: object, resolved_files: dict[str, Path]) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(tensors_meta, list) or not tensors_meta:
        raise GoldenError("manifest 'tensors' must be a non-empty list")

    seen_names: set[str] = set()
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, entry in enumerate(tensors_meta):
        rel_file, validated = _validate_tensor_entry(idx, entry, seen_names, resolved_files)
        by_file[rel_file].append(validated)
    return by_file


def _verify_safetensors_file(rel_file: str, file_path: Path, entries: list[dict[str, Any]]) -> None:
    try:
        with safe_open(str(file_path), framework="numpy") as reader:
            available = set(reader.keys())
            for entry in entries:
                name = entry["name"]
                if name not in available:
                    raise GoldenError(f"tensor '{name}' missing from '{rel_file}'")
                tensor_slice = reader.get_slice(name)
                actual_dtype = tensor_slice.get_dtype()
                if actual_dtype not in ALLOWED_DTYPES or actual_dtype != entry["dtype"]:
                    raise GoldenError(
                        f"dtype mismatch for tensor '{name}': manifest={entry['dtype']}, file={actual_dtype}"
                    )
                actual_shape = list(tensor_slice.get_shape())
                if actual_shape != entry["shape"]:
                    raise GoldenError(
                        f"shape mismatch for tensor '{name}': manifest={entry['shape']}, file={actual_shape}"
                    )
                values = reader.get_tensor(name)
                if not bool(np.isfinite(values.astype(np.float64)).all()):
                    raise GoldenError(f"tensor '{name}' contains non-finite values (NaN or Inf)")
    except SafetensorError as exc:
        raise GoldenError(f"invalid safetensors file '{rel_file}': {exc}") from exc


def verify_package(package_dir: Path) -> dict[str, Any]:
    package_root = package_dir.resolve()
    manifest = _load_manifest_dict(package_root)
    _validate_manifest_header(manifest)
    resolved_files = _verify_manifest_files(package_root, manifest.get("files_sha256"))
    by_file = _group_manifest_tensors(manifest.get("tensors"), resolved_files)
    for rel_file, entries in by_file.items():
        _verify_safetensors_file(rel_file, resolved_files[rel_file], entries)
    return manifest
