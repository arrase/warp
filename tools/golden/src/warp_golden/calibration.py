"""Pure-NumPy streaming Hessian and activation calibration package builder."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

from warp_golden.package import (
    DTYPE_TO_NAME,
    MANIFEST_FILENAME,
    SCHEMA_VERSION,
    GoldenError,
    sha256_file,
)

LAYER_CALIBRATION_PROJECTIONS: tuple[str, ...] = ("mlp_in", "down_in", "attn_in", "o_in")
MIN_ACTIVATION_NDIM = 2
MAX_I32_VALUE = (1 << 31) - 1


@dataclass(frozen=True, slots=True)
class CalibrationShardRecord:
    """Metadata for a single written per-layer calibration safetensors shard."""

    filename: str
    sha256: str
    tensors: tuple[dict[str, Any], ...]


def layer_shard_filename(layer_idx: int) -> str:
    """Return canonical per-layer calibration shard filename (e.g. 'layer_00.safetensors')."""
    if type(layer_idx) is not int or layer_idx < 0:
        raise GoldenError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    return f"layer_{layer_idx:02d}.safetensors"


class HessianAccumulator:
    """Streaming FP64 accumulator for GPTQ Hessians H += 2.0 * X^T @ X and channel stats."""

    def __init__(self, dim: int) -> None:
        if type(dim) is not int or dim <= 0:
            raise GoldenError(f"HessianAccumulator dim must be a positive integer, got {dim!r}")
        self._dim = dim
        self._hessian = np.zeros((dim, dim), dtype=np.float64)
        self._abs_sum = np.zeros((dim,), dtype=np.float64)
        self._abs_max = np.zeros((dim,), dtype=np.float64)
        self._num_tokens = 0

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def num_tokens(self) -> int:
        return self._num_tokens

    @property
    def hessian_f64(self) -> np.ndarray:
        return self._hessian

    @property
    def act_absmean_f64(self) -> np.ndarray:
        if self._num_tokens == 0:
            raise GoldenError("cannot compute act_absmean before accumulating any tokens")
        return self._abs_sum / float(self._num_tokens)

    @property
    def act_absmax_f64(self) -> np.ndarray:
        return self._abs_max

    def update(self, x: np.ndarray) -> None:
        """Accumulate a batch of activation rows [..., dim] into FP64 Hessian and stats."""
        arr = np.asarray(x)
        if arr.ndim < MIN_ACTIVATION_NDIM or arr.shape[-1] != self._dim:
            raise GoldenError(
                f"expected activation tensor with ndim >= {MIN_ACTIVATION_NDIM} and last dim {self._dim}, "
                f"got shape {list(arr.shape)}"
            )
        rows = arr.reshape(-1, self._dim).astype(np.float64, copy=False)
        if rows.shape[0] == 0:
            raise GoldenError("cannot update HessianAccumulator with zero rows")
        if not bool(np.isfinite(rows).all()):
            raise GoldenError("calibration activation batch contains non-finite values (NaN or Inf)")

        next_tokens = self._num_tokens + int(rows.shape[0])
        if next_tokens > MAX_I32_VALUE:
            raise GoldenError(f"num_tokens overflowed int32 range: {next_tokens}")

        self._hessian += 2.0 * np.matmul(rows.T, rows)
        abs_rows = np.abs(rows)
        self._abs_sum += np.sum(abs_rows, axis=0)
        np.maximum(self._abs_max, np.max(abs_rows, axis=0), out=self._abs_max)
        self._num_tokens = next_tokens

    def export(self, prefix: str = "") -> dict[str, np.ndarray]:
        """Export symmetrized H (F32), act_absmean (F32), act_absmax (F32), and num_tokens (I32)."""
        if self._num_tokens == 0:
            raise GoldenError("cannot export empty HessianAccumulator (num_tokens == 0)")
        sym_h = 0.5 * (self._hessian + self._hessian.T)
        h_f32 = np.ascontiguousarray(sym_h, dtype=np.float32)
        absmean_f32 = np.ascontiguousarray(self._abs_sum / float(self._num_tokens), dtype=np.float32)
        absmax_f32 = np.ascontiguousarray(self._abs_max, dtype=np.float32)
        if not (
            bool(np.isfinite(h_f32).all())
            and bool(np.isfinite(absmean_f32).all())
            and bool(np.isfinite(absmax_f32).all())
        ):
            raise GoldenError("exported FP32 calibration statistics overflowed to non-finite values")
        key_prefix = f"{prefix}." if prefix else ""
        return {
            f"{key_prefix}H": h_f32,
            f"{key_prefix}act_absmean": absmean_f32,
            f"{key_prefix}act_absmax": absmax_f32,
            f"{key_prefix}num_tokens": np.array([self._num_tokens], dtype=np.int32),
        }


def write_layer_calibration_shard(
    output_dir: Path,
    layer_idx: int,
    accumulators: Mapping[str, HessianAccumulator],
) -> CalibrationShardRecord:
    """Write one transformer layer's calibration accumulators to layer_{i:02d}.safetensors."""
    filename = layer_shard_filename(layer_idx)
    if not accumulators:
        raise GoldenError(f"layer {layer_idx} accumulators must be non-empty")

    tensors: dict[str, np.ndarray] = {}
    for proj_name in sorted(accumulators):
        if not proj_name:
            raise GoldenError(f"empty projection name for layer {layer_idx}")
        tensors.update(accumulators[proj_name].export(f"layers.{layer_idx}.{proj_name}"))

    output_dir.mkdir(parents=True, exist_ok=True)
    shard_path = output_dir / filename
    ordered = {name: np.ascontiguousarray(tensors[name]) for name in sorted(tensors)}
    save_file(ordered, str(shard_path))

    entries = tuple(
        {
            "name": name,
            "file": filename,
            "dtype": DTYPE_TO_NAME[arr.dtype],
            "shape": [int(dim) for dim in arr.shape],
        }
        for name, arr in ordered.items()
    )
    return CalibrationShardRecord(
        filename=filename,
        sha256=sha256_file(shard_path),
        tensors=entries,
    )


def finalize_calibration_package(
    output_dir: Path,
    shards: Sequence[CalibrationShardRecord],
    repo_id: str,
    revision: str,
    metadata: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Write verify_package-compatible manifest.json covering all per-layer calibration shards."""
    if not repo_id:
        raise GoldenError("repo_id must be non-empty")
    if not revision:
        raise GoldenError("revision must be non-empty")
    if not shards:
        raise GoldenError("shards must be non-empty")
    if metadata is not None and any(not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()):
        raise GoldenError("metadata keys and values must be strings")

    files_sha256: dict[str, str] = {}
    tensor_entries: list[dict[str, Any]] = []
    seen_tensors: set[str] = set()
    for shard in sorted(shards, key=lambda rec: rec.filename):
        if shard.filename in files_sha256:
            raise GoldenError(f"duplicate calibration shard filename '{shard.filename}'")
        files_sha256[shard.filename] = shard.sha256
        for entry in shard.tensors:
            name = str(entry["name"])
            if name in seen_tensors:
                raise GoldenError(f"duplicate calibration tensor '{name}'")
            seen_tensors.add(name)
            tensor_entries.append(dict(entry))

    tensor_entries.sort(key=lambda item: item["name"])
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "repo_id": repo_id,
        "revision": revision,
        "files_sha256": files_sha256,
        "tensors": tensor_entries,
    }
    if metadata is not None:
        manifest["metadata"] = dict(metadata)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
