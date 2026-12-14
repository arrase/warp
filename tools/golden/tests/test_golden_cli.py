"""Tests for the warp-golden CLI and package verification."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from warp_golden.cli import run_cli
from warp_golden.package import MANIFEST_FILENAME, TENSORS_FILENAME, sha256_file


def _load_manifest(pkg_dir: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((pkg_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    return data


def _save_manifest(pkg_dir: Path, manifest: dict[str, Any]) -> None:
    (pkg_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header: dict[str, Any] = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    return header


def test_generate_and_verify_roundtrip(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "pkg"
    rc = run_cli(
        [
            "generate",
            "--output",
            str(pkg_dir),
            "--seed",
            "123",
            "--repo-id",
            "warpinfer/test-layer",
            "--revision",
            "rev-1",
        ]
    )
    assert rc == 0
    assert run_cli(["verify", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    assert manifest["schema_version"] == 1
    assert manifest["repo_id"] == "warpinfer/test-layer"
    assert manifest["revision"] == "rev-1"
    assert TENSORS_FILENAME in manifest["files_sha256"]
    assert len(manifest["files_sha256"][TENSORS_FILENAME]) == 64

    dtypes_seen = {entry["dtype"] for entry in manifest["tensors"]}
    assert dtypes_seen == {"F32", "BF16", "F16"}

    shapes_by_name = {entry["name"]: entry["shape"] for entry in manifest["tensors"]}
    assert len(shapes_by_name["layer0.norm_weight"]) == 1
    assert len(shapes_by_name["layer0.logits_f32"]) == 2
    assert len(shapes_by_name["layer0.logits_bf16"]) == 2
    assert len(shapes_by_name["layer0.logits_f16"]) == 2

    safetensors_path = pkg_dir / TENSORS_FILENAME
    header = _read_safetensors_header(safetensors_path)
    assert header["layer0.hidden_bf16"]["dtype"] == "BF16"
    assert header["layer0.logits_f16"]["dtype"] == "F16"
    assert header["layer0.logits_f32"]["dtype"] == "F32"

    with safe_open(str(safetensors_path), framework="numpy") as reader:
        bf16_arr = reader.get_tensor("layer0.hidden_bf16")
        assert bf16_arr.dtype == np.dtype(ml_dtypes.bfloat16)
        assert np.isfinite(bf16_arr.astype(np.float64)).all()


def test_generate_uses_env_var_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg_dir = tmp_path / "env_pkg"
    monkeypatch.setenv("WARPINFER_GOLDEN_DIR", str(pkg_dir))
    assert run_cli(["generate"]) == 0
    assert run_cli(["verify", str(pkg_dir)]) == 0


def test_generate_without_output_or_env_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WARPINFER_GOLDEN_DIR", raising=False)
    assert run_cli(["generate"]) == 1


def test_bf16_exact_ieee_bytes(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "bf16_exact"
    pkg_dir.mkdir()
    arr = np.array([1.0, -2.5, 0.0, 0.5], dtype=ml_dtypes.bfloat16)
    tensors_path = pkg_dir / TENSORS_FILENAME
    save_file({"w": arr}, str(tensors_path))

    header = _read_safetensors_header(tensors_path)
    assert header["w"]["dtype"] == "BF16"
    raw = tensors_path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    start, end = header["w"]["data_offsets"]
    payload = raw[8 + header_len + start : 8 + header_len + end]
    assert payload == struct.pack("<HHHH", 0x3F80, 0xC020, 0x0000, 0x3F00)

    manifest = {
        "schema_version": 1,
        "repo_id": "warpinfer/bf16-exact",
        "revision": "v0",
        "files_sha256": {TENSORS_FILENAME: sha256_file(tensors_path)},
        "tensors": [{"name": "w", "file": TENSORS_FILENAME, "dtype": "BF16", "shape": [4]}],
    }
    _save_manifest(pkg_dir, manifest)
    assert run_cli(["verify", str(pkg_dir)]) == 0


def test_verify_rejects_sha256_manifest_tamper(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "pkg"
    assert run_cli(["generate", "--output", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    manifest["files_sha256"][TENSORS_FILENAME] = "0" * 64
    _save_manifest(pkg_dir, manifest)

    assert run_cli(["verify", str(pkg_dir)]) == 1


def test_verify_rejects_safetensors_byte_tamper(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "pkg"
    assert run_cli(["generate", "--output", str(pkg_dir)]) == 0

    tensors_path = pkg_dir / TENSORS_FILENAME
    data = bytearray(tensors_path.read_bytes())
    data[-1] ^= 0x01
    tensors_path.write_bytes(bytes(data))

    assert run_cli(["verify", str(pkg_dir)]) == 1


def test_verify_rejects_shape_tamper(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "pkg"
    assert run_cli(["generate", "--output", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    manifest["tensors"][0]["shape"] = [999]
    _save_manifest(pkg_dir, manifest)

    assert run_cli(["verify", str(pkg_dir)]) == 1


def test_verify_rejects_dtype_tamper(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "pkg"
    assert run_cli(["generate", "--output", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    target = next(t for t in manifest["tensors"] if t["dtype"] == "F32")
    target["dtype"] = "F16"
    _save_manifest(pkg_dir, manifest)

    assert run_cli(["verify", str(pkg_dir)]) == 1


def test_verify_rejects_missing_tensor(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "pkg"
    assert run_cli(["generate", "--output", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    manifest["tensors"].append(
        {
            "name": "layer0.does_not_exist",
            "file": TENSORS_FILENAME,
            "dtype": "F32",
            "shape": [4],
        }
    )
    _save_manifest(pkg_dir, manifest)

    assert run_cli(["verify", str(pkg_dir)]) == 1


def test_verify_rejects_invalid_schema_version(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "pkg"
    assert run_cli(["generate", "--output", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    manifest["schema_version"] = 2
    _save_manifest(pkg_dir, manifest)

    assert run_cli(["verify", str(pkg_dir)]) == 1


@pytest.mark.parametrize(
    ("dtype_name", "np_dtype", "bad_value"),
    [
        ("F32", np.float32, float("nan")),
        ("F32", np.float32, float("inf")),
        ("F32", np.float32, float("-inf")),
        ("BF16", ml_dtypes.bfloat16, float("nan")),
        ("BF16", ml_dtypes.bfloat16, float("inf")),
        ("F16", np.float16, float("nan")),
        ("F16", np.float16, float("-inf")),
    ],
)
def test_verify_rejects_non_finite_values(tmp_path: Path, dtype_name: str, np_dtype: Any, bad_value: float) -> None:
    pkg_dir = tmp_path / f"bad_{dtype_name}"
    pkg_dir.mkdir()
    arr = np.array([1.0, bad_value, -0.5, 2.0], dtype=np_dtype)
    tensors_path = pkg_dir / TENSORS_FILENAME
    save_file({"bad": arr}, str(tensors_path))

    manifest = {
        "schema_version": 1,
        "repo_id": "warpinfer/non-finite",
        "revision": "v0",
        "files_sha256": {TENSORS_FILENAME: sha256_file(tensors_path)},
        "tensors": [{"name": "bad", "file": TENSORS_FILENAME, "dtype": dtype_name, "shape": [4]}],
    }
    _save_manifest(pkg_dir, manifest)

    assert run_cli(["verify", str(pkg_dir)]) == 1
