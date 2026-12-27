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

import warp_golden.vision_oracle as vision_oracle_mod
from warp_golden import extract_qat_package, verify_package, write_package
from warp_golden.cli import run_cli
from warp_golden.package import (
    CONFIG_FILENAME,
    DEFAULT_QAT_REPO_ID,
    EMBED_TOKENS_TENSOR,
    FINAL_NORM_TENSOR,
    INDEX_SAFETENSORS_FILENAME,
    MANIFEST_FILENAME,
    MODEL_PREFIX,
    REQUIRED_LAYER_SUFFIXES,
    SINGLE_SAFETENSORS_FILENAME,
    TENSORS_FILENAME,
    V_PROJ_SUFFIX,
    GoldenError,
    sha256_file,
    write_sharded_package,
)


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
            "warp/test-layer",
            "--revision",
            "rev-1",
        ]
    )
    assert rc == 0
    assert run_cli(["verify", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    assert manifest["schema_version"] == 1
    assert manifest["repo_id"] == "warp/test-layer"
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
        assert np.isfinite(bf16_arr).all()


def test_generate_uses_env_var_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg_dir = tmp_path / "env_pkg"
    monkeypatch.setenv("WARP_GOLDEN_DIR", str(pkg_dir))
    assert run_cli(["generate"]) == 0
    assert run_cli(["verify", str(pkg_dir)]) == 0


def test_generate_without_output_or_env_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WARP_GOLDEN_DIR", raising=False)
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
        "repo_id": "warp/bf16-exact",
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
        "repo_id": "warp/non-finite",
        "revision": "v0",
        "files_sha256": {TENSORS_FILENAME: sha256_file(tensors_path)},
        "tensors": [{"name": "bad", "file": TENSORS_FILENAME, "dtype": dtype_name, "shape": [4]}],
    }
    _save_manifest(pkg_dir, manifest)

    assert run_cli(["verify", str(pkg_dir)]) == 1


def _build_qat_layer_tensors(
    layer_idx: int,
    *,
    include_v_proj: bool,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    prefix = f"{MODEL_PREFIX}.layers.{layer_idx}."
    tensors: dict[str, np.ndarray] = {
        f"{prefix}input_layernorm.weight": rng.uniform(0.5, 1.5, size=(16,)).astype(ml_dtypes.bfloat16),
        f"{prefix}self_attn.q_proj.weight": rng.normal(0.0, 0.25, size=(16, 16)).astype(ml_dtypes.bfloat16),
        f"{prefix}self_attn.k_proj.weight": rng.normal(0.0, 0.25, size=(8, 16)).astype(ml_dtypes.bfloat16),
        f"{prefix}self_attn.q_norm.weight": rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32),
        f"{prefix}self_attn.k_norm.weight": rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32),
        f"{prefix}self_attn.o_proj.weight": rng.normal(0.0, 0.25, size=(16, 16)).astype(ml_dtypes.bfloat16),
        f"{prefix}post_attention_layernorm.weight": rng.uniform(0.5, 1.5, size=(16,)).astype(ml_dtypes.bfloat16),
        f"{prefix}pre_feedforward_layernorm.weight": rng.uniform(0.5, 1.5, size=(16,)).astype(ml_dtypes.bfloat16),
        f"{prefix}mlp.gate_proj.weight": rng.normal(0.0, 0.25, size=(32, 16)).astype(ml_dtypes.bfloat16),
        f"{prefix}mlp.up_proj.weight": rng.normal(0.0, 0.25, size=(32, 16)).astype(ml_dtypes.bfloat16),
        f"{prefix}mlp.down_proj.weight": rng.normal(0.0, 0.25, size=(16, 32)).astype(ml_dtypes.bfloat16),
        f"{prefix}post_feedforward_layernorm.weight": rng.uniform(0.5, 1.5, size=(16,)).astype(ml_dtypes.bfloat16),
        f"{prefix}layer_scalar": np.array([1.0], dtype=np.float32),
    }
    if include_v_proj:
        tensors[f"{prefix}{V_PROJ_SUFFIX}"] = rng.normal(0.0, 0.25, size=(8, 16)).astype(ml_dtypes.bfloat16)
    return tensors


def _create_synthetic_qat_checkpoint(
    ckpt_dir: Path,
    *,
    layer_types: list[str],
    attention_k_eq_v: bool = True,
    vocab_size: int = 80,
    sharded: bool = False,
    nested_text_config: bool = True,
    materialized_layers: list[int] | None = None,
    extra_tensors: dict[str, np.ndarray] | None = None,
    seed: int = 7,
) -> dict[str, np.ndarray]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    text_cfg: dict[str, Any] = {
        "num_hidden_layers": len(layer_types),
        "vocab_size": vocab_size,
        "attention_k_eq_v": attention_k_eq_v,
        "layer_types": layer_types,
    }
    root_cfg: dict[str, Any] = {"model_type": "gemma4", "text_config": text_cfg} if nested_text_config else text_cfg
    (ckpt_dir / CONFIG_FILENAME).write_text(json.dumps(root_cfg, indent=2) + "\n", encoding="utf-8")

    layers_to_build = list(range(len(layer_types))) if materialized_layers is None else materialized_layers
    tensors: dict[str, np.ndarray] = {
        EMBED_TOKENS_TENSOR: rng.normal(0.0, 0.5, size=(vocab_size, 16)).astype(ml_dtypes.bfloat16),
        FINAL_NORM_TENSOR: rng.uniform(0.5, 1.5, size=(16,)).astype(np.float32),
    }
    for idx in layers_to_build:
        include_v = layer_types[idx] == "sliding_attention" or not attention_k_eq_v
        tensors.update(_build_qat_layer_tensors(idx, include_v_proj=include_v, rng=rng))
    if extra_tensors:
        tensors.update(extra_tensors)

    if not sharded:
        save_file(tensors, str(ckpt_dir / SINGLE_SAFETENSORS_FILENAME))
        return tensors

    sorted_names = sorted(tensors)
    midpoint = max(1, len(sorted_names) // 2)
    shard1_name = "model-00001-of-00002.safetensors"
    shard2_name = "model-00002-of-00002.safetensors"
    shard1 = {name: tensors[name] for name in sorted_names[:midpoint]}
    shard2 = {name: tensors[name] for name in sorted_names[midpoint:]}
    save_file(shard1, str(ckpt_dir / shard1_name))
    save_file(shard2, str(ckpt_dir / shard2_name))

    weight_map = dict.fromkeys(shard1, shard1_name) | dict.fromkeys(shard2, shard2_name)
    index_doc = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (ckpt_dir / INDEX_SAFETENSORS_FILENAME).write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")
    return tensors


def test_extract_qat_single_file_gemma4_unified_roundtrip(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_single"
    pkg_dir = tmp_path / "golden_single"
    layer_types = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"]
    source_tensors = _create_synthetic_qat_checkpoint(
        ckpt_dir,
        layer_types=layer_types,
        attention_k_eq_v=True,
        vocab_size=80,
        sharded=False,
        nested_text_config=True,
        extra_tensors={"model.vision_tower.dummy_idx": np.array([1, 2, 3], dtype=np.int32)},
    )

    rc = run_cli(
        [
            "extract-qat",
            "--input",
            str(ckpt_dir),
            "--output",
            str(pkg_dir),
            "--embed-rows",
            "16",
        ]
    )
    assert rc == 0
    assert run_cli(["verify", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    assert manifest["schema_version"] == 1
    assert manifest["repo_id"] == DEFAULT_QAT_REPO_ID
    assert manifest["revision"] == "local"

    exported_names = {entry["name"] for entry in manifest["tensors"]}
    assert "model.vision_tower.dummy_idx" not in exported_names
    assert not any(name.startswith(f"{MODEL_PREFIX}.layers.1.") for name in exported_names)

    for layer_idx in (0, 2, 3):
        prefix = f"{MODEL_PREFIX}.layers.{layer_idx}."
        for suffix in REQUIRED_LAYER_SUFFIXES:
            assert f"{prefix}{suffix}" in exported_names

    assert f"{MODEL_PREFIX}.layers.0.{V_PROJ_SUFFIX}" in exported_names
    assert f"{MODEL_PREFIX}.layers.2.{V_PROJ_SUFFIX}" not in exported_names
    assert f"{MODEL_PREFIX}.layers.3.{V_PROJ_SUFFIX}" in exported_names
    assert FINAL_NORM_TENSOR in exported_names
    assert EMBED_TOKENS_TENSOR in exported_names

    shapes_by_name = {entry["name"]: entry["shape"] for entry in manifest["tensors"]}
    assert shapes_by_name[EMBED_TOKENS_TENSOR] == [16, 16]

    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        extracted_embed = reader.get_tensor(EMBED_TOKENS_TENSOR)
        assert extracted_embed.dtype == np.dtype(ml_dtypes.bfloat16)
        assert np.array_equal(extracted_embed, source_tensors[EMBED_TOKENS_TENSOR][:16, :])
        assert np.array_equal(reader.get_tensor(FINAL_NORM_TENSOR), source_tensors[FINAL_NORM_TENSOR])


def test_extract_qat_sharded_checkpoint_roundtrip(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_sharded"
    pkg_dir = tmp_path / "golden_sharded"
    layer_types = ["sliding_attention", "full_attention", "sliding_attention"]
    source_tensors = _create_synthetic_qat_checkpoint(
        ckpt_dir,
        layer_types=layer_types,
        attention_k_eq_v=False,
        vocab_size=24,
        sharded=True,
        nested_text_config=False,
    )

    rc = run_cli(
        [
            "extract-qat",
            "--input",
            str(ckpt_dir),
            "--output",
            str(pkg_dir),
            "--repo-id",
            "warp/sharded-test",
            "--revision",
            "rev-sharded",
        ]
    )
    assert rc == 0
    assert run_cli(["verify", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    assert manifest["repo_id"] == "warp/sharded-test"
    assert manifest["revision"] == "rev-sharded"

    exported_names = {entry["name"] for entry in manifest["tensors"]}
    assert f"{MODEL_PREFIX}.layers.1.{V_PROJ_SUFFIX}" in exported_names
    shapes_by_name = {entry["name"]: entry["shape"] for entry in manifest["tensors"]}
    assert shapes_by_name[EMBED_TOKENS_TENSOR] == [24, 16]

    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        assert np.array_equal(reader.get_tensor(EMBED_TOKENS_TENSOR), source_tensors[EMBED_TOKENS_TENSOR])


def test_extract_qat_48_layer_gemma4_12b_default_selection(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_48l"
    pkg_dir = tmp_path / "golden_48l"
    layer_types = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(48)]
    _create_synthetic_qat_checkpoint(
        ckpt_dir,
        layer_types=layer_types,
        attention_k_eq_v=True,
        vocab_size=32,
        sharded=True,
        materialized_layers=[0, 5, 47],
    )

    manifest = extract_qat_package(ckpt_dir, pkg_dir, embed_rows=8)
    assert run_cli(["verify", str(pkg_dir)]) == 0

    exported_names = {entry["name"] for entry in manifest["tensors"]}
    assert f"{MODEL_PREFIX}.layers.0.{V_PROJ_SUFFIX}" in exported_names
    assert f"{MODEL_PREFIX}.layers.5.{V_PROJ_SUFFIX}" not in exported_names
    assert f"{MODEL_PREFIX}.layers.47.{V_PROJ_SUFFIX}" not in exported_names
    assert f"{MODEL_PREFIX}.layers.47.layer_scalar" in exported_names


def test_extract_qat_env_fallback_and_snapshot_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_dir = tmp_path / "hub" / "snapshots" / "a1b2c3d4e5f6"
    pkg_dir = tmp_path / "env_qat_pkg"
    _create_synthetic_qat_checkpoint(
        ckpt_dir,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        vocab_size=32,
    )

    monkeypatch.setenv("WARP_GOLDEN_DIR", str(pkg_dir))
    assert run_cli(["extract-qat", "--input", str(ckpt_dir)]) == 0
    assert run_cli(["verify", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    assert manifest["revision"] == "a1b2c3d4e5f6"


def test_extract_qat_explicit_layers_deduplicates(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_layers"
    pkg_dir = tmp_path / "golden_layers"
    _create_synthetic_qat_checkpoint(
        ckpt_dir,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        vocab_size=32,
    )

    rc = run_cli(
        [
            "extract-qat",
            "--input",
            str(ckpt_dir),
            "--output",
            str(pkg_dir),
            "--layers",
            "3,0,3",
        ]
    )
    assert rc == 0
    assert run_cli(["verify", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    exported_names = {entry["name"] for entry in manifest["tensors"]}
    assert any(name.startswith(f"{MODEL_PREFIX}.layers.0.") for name in exported_names)
    assert any(name.startswith(f"{MODEL_PREFIX}.layers.3.") for name in exported_names)
    assert not any(name.startswith(f"{MODEL_PREFIX}.layers.1.") for name in exported_names)
    assert not any(name.startswith(f"{MODEL_PREFIX}.layers.2.") for name in exported_names)


def test_extract_qat_without_output_or_env_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_dir = tmp_path / "hf_no_out"
    _create_synthetic_qat_checkpoint(ckpt_dir, layer_types=["sliding_attention"], vocab_size=16)
    monkeypatch.delenv("WARP_GOLDEN_DIR", raising=False)
    assert run_cli(["extract-qat", "--input", str(ckpt_dir)]) == 1


def test_extract_qat_missing_config_fails(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_no_cfg"
    _create_synthetic_qat_checkpoint(ckpt_dir, layer_types=["sliding_attention"], vocab_size=16)
    (ckpt_dir / CONFIG_FILENAME).unlink()
    assert run_cli(["extract-qat", "--input", str(ckpt_dir), "--output", str(tmp_path / "out")]) == 1


def test_extract_qat_missing_required_tensor_fails(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_missing_tensor"
    tensors = _create_synthetic_qat_checkpoint(
        ckpt_dir,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        vocab_size=16,
    )
    del tensors[f"{MODEL_PREFIX}.layers.0.layer_scalar"]
    save_file(tensors, str(ckpt_dir / SINGLE_SAFETENSORS_FILENAME))
    assert run_cli(["extract-qat", "--input", str(ckpt_dir), "--output", str(tmp_path / "out")]) == 1


def test_extract_qat_missing_required_v_proj_fails(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_missing_vproj"
    tensors = _create_synthetic_qat_checkpoint(
        ckpt_dir,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        vocab_size=16,
    )
    del tensors[f"{MODEL_PREFIX}.layers.0.{V_PROJ_SUFFIX}"]
    save_file(tensors, str(ckpt_dir / SINGLE_SAFETENSORS_FILENAME))
    assert run_cli(["extract-qat", "--input", str(ckpt_dir), "--output", str(tmp_path / "out")]) == 1


@pytest.mark.parametrize("bad_layers", ["2", "-1", "abc", "", "0,,1"])
def test_extract_qat_invalid_layers_fails(tmp_path: Path, bad_layers: str) -> None:
    ckpt_dir = tmp_path / "hf_bad_layers"
    _create_synthetic_qat_checkpoint(
        ckpt_dir,
        layer_types=["sliding_attention", "full_attention"],
        vocab_size=16,
    )
    assert (
        run_cli(
            [
                "extract-qat",
                "--input",
                str(ckpt_dir),
                "--output",
                str(tmp_path / "out"),
                f"--layers={bad_layers}",
            ]
        )
        == 1
    )


def test_extract_qat_empty_layers_sequence_fails(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_empty_layers"
    _create_synthetic_qat_checkpoint(ckpt_dir, layer_types=["sliding_attention"], vocab_size=16)
    with pytest.raises(GoldenError, match="layers must not be empty"):
        extract_qat_package(ckpt_dir, tmp_path / "out", layers=[])


@pytest.mark.parametrize("bad_rows", ["0", "-4"])
def test_extract_qat_invalid_embed_rows_fails(tmp_path: Path, bad_rows: str) -> None:
    ckpt_dir = tmp_path / "hf_bad_rows"
    _create_synthetic_qat_checkpoint(ckpt_dir, layer_types=["sliding_attention"], vocab_size=16)
    assert (
        run_cli(
            [
                "extract-qat",
                "--input",
                str(ckpt_dir),
                "--output",
                str(tmp_path / "out"),
                "--embed-rows",
                bad_rows,
            ]
        )
        == 1
    )


@pytest.mark.parametrize(
    "bad_shard",
    [
        "../outside.safetensors",
        "/etc/passwd",
        "subdir/../../outside.safetensors",
    ],
)
def test_extract_qat_weight_map_path_traversal_fails(tmp_path: Path, bad_shard: str) -> None:
    ckpt_dir = tmp_path / "hf_traversal"
    _create_synthetic_qat_checkpoint(
        ckpt_dir,
        layer_types=["sliding_attention"],
        vocab_size=16,
        sharded=True,
    )
    index_path = ckpt_dir / INDEX_SAFETENSORS_FILENAME
    index_doc = json.loads(index_path.read_text(encoding="utf-8"))
    index_doc["weight_map"][FINAL_NORM_TENSOR] = bad_shard
    index_path.write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")

    assert run_cli(["extract-qat", "--input", str(ckpt_dir), "--output", str(tmp_path / "out")]) == 1


def test_extract_qat_weight_map_symlink_escape_fails(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_symlink"
    _create_synthetic_qat_checkpoint(
        ckpt_dir,
        layer_types=["sliding_attention"],
        vocab_size=16,
        sharded=True,
    )
    outside = tmp_path / "outside.safetensors"
    save_file({FINAL_NORM_TENSOR: np.ones((16,), dtype=np.float32)}, str(outside))
    (ckpt_dir / "link.safetensors").symlink_to(outside)

    index_path = ckpt_dir / INDEX_SAFETENSORS_FILENAME
    index_doc = json.loads(index_path.read_text(encoding="utf-8"))
    index_doc["weight_map"][FINAL_NORM_TENSOR] = "link.safetensors"
    index_path.write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")

    assert run_cli(["extract-qat", "--input", str(ckpt_dir), "--output", str(tmp_path / "out")]) == 1


def test_extract_qat_missing_checkpoint_files_and_bad_config_fail(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    assert run_cli(["extract-qat", "--input", str(missing_dir), "--output", str(tmp_path / "out")]) == 1

    no_weights_dir = tmp_path / "no_weights"
    no_weights_dir.mkdir()
    (no_weights_dir / CONFIG_FILENAME).write_text(
        json.dumps({"num_hidden_layers": 1, "layer_types": ["sliding_attention"]}),
        encoding="utf-8",
    )
    assert run_cli(["extract-qat", "--input", str(no_weights_dir), "--output", str(tmp_path / "out")]) == 1

    bad_cfg_dir = tmp_path / "bad_cfg"
    _create_synthetic_qat_checkpoint(bad_cfg_dir, layer_types=["sliding_attention"], vocab_size=16)
    (bad_cfg_dir / CONFIG_FILENAME).write_text(json.dumps({"num_hidden_layers": 0}), encoding="utf-8")
    assert run_cli(["extract-qat", "--input", str(bad_cfg_dir), "--output", str(tmp_path / "out")]) == 1

    bad_types_dir = tmp_path / "bad_types"
    _create_synthetic_qat_checkpoint(bad_types_dir, layer_types=["sliding_attention"], vocab_size=16)
    (bad_types_dir / CONFIG_FILENAME).write_text(
        json.dumps({"num_hidden_layers": 2, "layer_types": ["sliding_attention"]}),
        encoding="utf-8",
    )
    assert run_cli(["extract-qat", "--input", str(bad_types_dir), "--output", str(tmp_path / "out")]) == 1

    bad_k_eq_v_dir = tmp_path / "bad_keqv"
    _create_synthetic_qat_checkpoint(bad_k_eq_v_dir, layer_types=["sliding_attention"], vocab_size=16)
    (bad_k_eq_v_dir / CONFIG_FILENAME).write_text(
        json.dumps({"num_hidden_layers": 1, "attention_k_eq_v": "yes"}),
        encoding="utf-8",
    )
    assert run_cli(["extract-qat", "--input", str(bad_k_eq_v_dir), "--output", str(tmp_path / "out")]) == 1


def test_extract_qat_missing_shard_or_unsupported_dtype_fails(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_missing_shard"
    _create_synthetic_qat_checkpoint(ckpt_dir, layer_types=["sliding_attention"], vocab_size=16, sharded=True)
    (ckpt_dir / "model-00001-of-00002.safetensors").unlink()
    assert run_cli(["extract-qat", "--input", str(ckpt_dir), "--output", str(tmp_path / "out")]) == 1

    bad_dtype_dir = tmp_path / "hf_bad_dtype"
    tensors = _create_synthetic_qat_checkpoint(bad_dtype_dir, layer_types=["sliding_attention"], vocab_size=16)
    tensors[FINAL_NORM_TENSOR] = np.ones((16,), dtype=np.int32)
    save_file(tensors, str(bad_dtype_dir / SINGLE_SAFETENSORS_FILENAME))
    assert run_cli(["extract-qat", "--input", str(bad_dtype_dir), "--output", str(tmp_path / "out")]) == 1

    bad_embed_dir = tmp_path / "hf_bad_embed_shape"
    tensors_1d = _create_synthetic_qat_checkpoint(bad_embed_dir, layer_types=["sliding_attention"], vocab_size=16)
    tensors_1d[EMBED_TOKENS_TENSOR] = np.ones((16,), dtype=ml_dtypes.bfloat16)
    save_file(tensors_1d, str(bad_embed_dir / SINGLE_SAFETENSORS_FILENAME))
    assert run_cli(["extract-qat", "--input", str(bad_embed_dir), "--output", str(tmp_path / "out")]) == 1

    missing_norm_dir = tmp_path / "hf_missing_norm"
    tensors_no_norm = _create_synthetic_qat_checkpoint(
        missing_norm_dir,
        layer_types=["sliding_attention"],
        vocab_size=16,
    )
    del tensors_no_norm[FINAL_NORM_TENSOR]
    save_file(tensors_no_norm, str(missing_norm_dir / SINGLE_SAFETENSORS_FILENAME))
    assert run_cli(["extract-qat", "--input", str(missing_norm_dir), "--output", str(tmp_path / "out")]) == 1


def test_extract_qat_optional_v_proj_and_missing_layer_types(tmp_path: Path) -> None:
    # Full attention with attention_k_eq_v=True still includes v_proj when present in checkpoint.
    ckpt_with_v = tmp_path / "hf_full_with_v"
    pkg_with_v = tmp_path / "pkg_full_with_v"
    tensors = _create_synthetic_qat_checkpoint(
        ckpt_with_v,
        layer_types=["full_attention"],
        attention_k_eq_v=True,
        vocab_size=16,
    )
    rng = np.random.default_rng(99)
    v_name = f"{MODEL_PREFIX}.layers.0.{V_PROJ_SUFFIX}"
    tensors[v_name] = rng.normal(0.0, 0.25, size=(8, 16)).astype(ml_dtypes.bfloat16)
    save_file(tensors, str(ckpt_with_v / SINGLE_SAFETENSORS_FILENAME))
    assert run_cli(["extract-qat", "--input", str(ckpt_with_v), "--output", str(pkg_with_v)]) == 0
    manifest = _load_manifest(pkg_with_v)
    assert v_name in {entry["name"] for entry in manifest["tensors"]}

    # Full attention with attention_k_eq_v=False requires v_proj.
    ckpt_no_v = tmp_path / "hf_full_no_v"
    tensors_no_v = _create_synthetic_qat_checkpoint(
        ckpt_no_v,
        layer_types=["full_attention"],
        attention_k_eq_v=False,
        vocab_size=16,
    )
    del tensors_no_v[v_name]
    save_file(tensors_no_v, str(ckpt_no_v / SINGLE_SAFETENSORS_FILENAME))
    assert run_cli(["extract-qat", "--input", str(ckpt_no_v), "--output", str(tmp_path / "out_no_v")]) == 1

    # Config omitting layer_types selects [0, num_hidden_layers - 1].
    ckpt_no_lt = tmp_path / "hf_no_lt"
    pkg_no_lt = tmp_path / "pkg_no_lt"
    _create_synthetic_qat_checkpoint(
        ckpt_no_lt,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention"],
        attention_k_eq_v=False,
        vocab_size=16,
    )
    (ckpt_no_lt / CONFIG_FILENAME).write_text(json.dumps({"num_hidden_layers": 3}), encoding="utf-8")
    assert run_cli(["extract-qat", "--input", str(ckpt_no_lt), "--output", str(pkg_no_lt)]) == 0
    exported_names = {entry["name"] for entry in _load_manifest(pkg_no_lt)["tensors"]}
    assert any(name.startswith(f"{MODEL_PREFIX}.layers.0.") for name in exported_names)
    assert not any(name.startswith(f"{MODEL_PREFIX}.layers.1.") for name in exported_names)
    assert any(name.startswith(f"{MODEL_PREFIX}.layers.2.") for name in exported_names)


def test_extract_qat_corrupt_shard_and_invalid_index_fail(tmp_path: Path) -> None:
    # Shard missing a tensor declared in weight_map.
    ckpt_mismatch = tmp_path / "hf_shard_mismatch"
    _create_synthetic_qat_checkpoint(ckpt_mismatch, layer_types=["sliding_attention"], vocab_size=16, sharded=True)
    save_file({"unrelated": np.ones((4,), dtype=np.float32)}, str(ckpt_mismatch / "model-00001-of-00002.safetensors"))
    assert run_cli(["extract-qat", "--input", str(ckpt_mismatch), "--output", str(tmp_path / "out1")]) == 1

    # Corrupt safetensors shard bytes.
    ckpt_corrupt = tmp_path / "hf_corrupt_shard"
    _create_synthetic_qat_checkpoint(ckpt_corrupt, layer_types=["sliding_attention"], vocab_size=16, sharded=True)
    (ckpt_corrupt / "model-00001-of-00002.safetensors").write_bytes(b"not a safetensors file")
    assert run_cli(["extract-qat", "--input", str(ckpt_corrupt), "--output", str(tmp_path / "out2")]) == 1

    # Corrupt single safetensors file.
    ckpt_bad_single = tmp_path / "hf_bad_single"
    _create_synthetic_qat_checkpoint(ckpt_bad_single, layer_types=["sliding_attention"], vocab_size=16)
    (ckpt_bad_single / SINGLE_SAFETENSORS_FILENAME).write_bytes(b"corrupt")
    assert run_cli(["extract-qat", "--input", str(ckpt_bad_single), "--output", str(tmp_path / "out3")]) == 1

    # Invalid weight_map structure in index.json.
    ckpt_bad_idx = tmp_path / "hf_bad_idx"
    _create_synthetic_qat_checkpoint(ckpt_bad_idx, layer_types=["sliding_attention"], vocab_size=16, sharded=True)
    (ckpt_bad_idx / INDEX_SAFETENSORS_FILENAME).write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
    assert run_cli(["extract-qat", "--input", str(ckpt_bad_idx), "--output", str(tmp_path / "out4")]) == 1


def test_extract_qat_hf_cache_snapshot_symlinks_roundtrip(tmp_path: Path) -> None:
    repo_cache = tmp_path / "models--google--gemma-4-test"
    blobs_dir = repo_cache / "blobs"
    snapshot_sha = "0123456789abcdef0123456789abcdef01234567"
    snapshot_dir = repo_cache / "snapshots" / snapshot_sha
    staging_dir = tmp_path / "staging"
    blobs_dir.mkdir(parents=True)
    snapshot_dir.mkdir(parents=True)

    source_tensors = _create_synthetic_qat_checkpoint(
        staging_dir,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
        attention_k_eq_v=True,
        vocab_size=32,
        sharded=True,
    )

    blob_digests: dict[str, str] = {}
    for staged_file in sorted(staging_dir.iterdir()):
        digest = sha256_file(staged_file)
        blob_path = blobs_dir / digest
        staged_file.rename(blob_path)
        (snapshot_dir / staged_file.name).symlink_to(Path("../..") / "blobs" / digest)
        blob_digests[staged_file.name] = digest

    pkg_dir = tmp_path / "golden_hf_cache"
    assert (
        run_cli(
            [
                "extract-qat",
                "--input",
                str(snapshot_dir),
                "--output",
                str(pkg_dir),
                "--embed-rows",
                "16",
            ]
        )
        == 0
    )
    assert run_cli(["verify", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    assert manifest["revision"] == snapshot_sha
    exported_names = {entry["name"] for entry in manifest["tensors"]}
    assert f"{MODEL_PREFIX}.layers.0.{V_PROJ_SUFFIX}" in exported_names
    assert f"{MODEL_PREFIX}.layers.1.{V_PROJ_SUFFIX}" not in exported_names
    assert f"{MODEL_PREFIX}.layers.2.{V_PROJ_SUFFIX}" in exported_names

    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        assert np.array_equal(reader.get_tensor(EMBED_TOKENS_TENSOR), source_tensors[EMBED_TOKENS_TENSOR][:16, :])
        assert np.array_equal(reader.get_tensor(FINAL_NORM_TENSOR), source_tensors[FINAL_NORM_TENSOR])

    # Direct lexical traversal into blobs in weight_map is still rejected.
    index_blob = blobs_dir / blob_digests[INDEX_SAFETENSORS_FILENAME]
    index_doc = json.loads(index_blob.read_text(encoding="utf-8"))
    shard_digest = blob_digests["model-00001-of-00002.safetensors"]
    index_doc["weight_map"][FINAL_NORM_TENSOR] = f"../../blobs/{shard_digest}"
    index_blob.write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")
    assert run_cli(["extract-qat", "--input", str(snapshot_dir), "--output", str(tmp_path / "out_rel")]) == 1

    # Symlink from snapshots/<sha> escaping outside blobs/ is still rejected.
    outside = tmp_path / "outside.safetensors"
    save_file({FINAL_NORM_TENSOR: np.ones((16,), dtype=np.float32)}, str(outside))
    (snapshot_dir / "escape.safetensors").symlink_to(outside)
    index_doc["weight_map"][FINAL_NORM_TENSOR] = "escape.safetensors"
    index_blob.write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")
    assert run_cli(["extract-qat", "--input", str(snapshot_dir), "--output", str(tmp_path / "out_esc")]) == 1


def test_nul_bytes_and_symlink_errors_raise_golden_error(tmp_path: Path) -> None:
    # NUL byte in manifest files_sha256 raises GoldenError cleanly (CLI returns 1).
    pkg_nul = tmp_path / "pkg_nul"
    assert run_cli(["generate", "--output", str(pkg_nul)]) == 0
    manifest = _load_manifest(pkg_nul)
    digest = manifest["files_sha256"][TENSORS_FILENAME]
    manifest["files_sha256"] = {"tensors\x00.safetensors": digest}
    _save_manifest(pkg_nul, manifest)
    assert run_cli(["verify", str(pkg_nul)]) == 1

    # Symlink escape in manifest files_sha256 is strictly rejected.
    pkg_escape = tmp_path / "pkg_escape"
    assert run_cli(["generate", "--output", str(pkg_escape)]) == 0
    outside = tmp_path / "outside_manifest.safetensors"
    (pkg_escape / TENSORS_FILENAME).rename(outside)
    (pkg_escape / TENSORS_FILENAME).symlink_to(outside)
    assert run_cli(["verify", str(pkg_escape)]) == 1

    # Symlink loop in manifest files_sha256 raises GoldenError cleanly.
    pkg_loop = tmp_path / "pkg_loop"
    assert run_cli(["generate", "--output", str(pkg_loop)]) == 0
    (pkg_loop / TENSORS_FILENAME).unlink()
    (pkg_loop / TENSORS_FILENAME).symlink_to(pkg_loop / "loop_other.safetensors")
    (pkg_loop / "loop_other.safetensors").symlink_to(pkg_loop / TENSORS_FILENAME)
    assert run_cli(["verify", str(pkg_loop)]) == 1

    # NUL byte in sharded weight_map raises GoldenError cleanly.
    ckpt_nul = tmp_path / "hf_nul"
    _create_synthetic_qat_checkpoint(ckpt_nul, layer_types=["sliding_attention"], vocab_size=16, sharded=True)
    index_path = ckpt_nul / INDEX_SAFETENSORS_FILENAME
    index_doc = json.loads(index_path.read_text(encoding="utf-8"))
    index_doc["weight_map"][FINAL_NORM_TENSOR] = "shard\x00.safetensors"
    index_path.write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")
    assert run_cli(["extract-qat", "--input", str(ckpt_nul), "--output", str(tmp_path / "out_nul")]) == 1

    # Symlink loop in sharded weight_map raises GoldenError cleanly.
    ckpt_loop = tmp_path / "hf_loop"
    _create_synthetic_qat_checkpoint(ckpt_loop, layer_types=["sliding_attention"], vocab_size=16, sharded=True)
    (ckpt_loop / "loop_a.safetensors").symlink_to(ckpt_loop / "loop_b.safetensors")
    (ckpt_loop / "loop_b.safetensors").symlink_to(ckpt_loop / "loop_a.safetensors")
    loop_index_path = ckpt_loop / INDEX_SAFETENSORS_FILENAME
    loop_index_doc = json.loads(loop_index_path.read_text(encoding="utf-8"))
    loop_index_doc["weight_map"][FINAL_NORM_TENSOR] = "loop_a.safetensors"
    loop_index_path.write_text(json.dumps(loop_index_doc, indent=2) + "\n", encoding="utf-8")
    assert run_cli(["extract-qat", "--input", str(ckpt_loop), "--output", str(tmp_path / "out_loop")]) == 1


def test_extract_qat_missing_v_proj_with_empty_layer_types_fails(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "hf_empty_lt_no_v"
    _create_synthetic_qat_checkpoint(
        ckpt_dir,
        layer_types=["full_attention"],
        attention_k_eq_v=True,
        vocab_size=16,
    )
    (ckpt_dir / CONFIG_FILENAME).write_text(
        json.dumps({"num_hidden_layers": 1, "attention_k_eq_v": True}),
        encoding="utf-8",
    )
    assert run_cli(["extract-qat", "--input", str(ckpt_dir), "--output", str(tmp_path / "out_empty_lt")]) == 1
    with pytest.raises(GoldenError, match="v_proj"):
        extract_qat_package(ckpt_dir, tmp_path / "out_empty_lt_api")

    # Non-full_attention layer type with attention_k_eq_v=True also requires v_proj.
    (ckpt_dir / CONFIG_FILENAME).write_text(
        json.dumps({"num_hidden_layers": 1, "attention_k_eq_v": True, "layer_types": ["other_attention"]}),
        encoding="utf-8",
    )
    assert run_cli(["extract-qat", "--input", str(ckpt_dir), "--output", str(tmp_path / "out_other_lt")]) == 1


def test_i32_tensor_package_write_and_verify_roundtrip(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "i32_pkg"
    non_contig = np.array([2, 105, -7, 0, 262143, 2147483647, -2147483648], dtype=np.int32)[::2]
    assert not non_contig.flags["C_CONTIGUOUS"]
    tensors = {
        "prompt_token_ids": non_contig,
        "ref_target_logprobs": np.array([-0.5, -1.25, -2.0], dtype=np.float32),
    }

    manifest = write_package(pkg_dir, tensors, repo_id="warp/i32-test", revision="v0")
    assert verify_package(pkg_dir) == manifest
    assert run_cli(["verify", str(pkg_dir)]) == 0

    dtypes = {entry["name"]: entry["dtype"] for entry in manifest["tensors"]}
    assert dtypes == {"prompt_token_ids": "I32", "ref_target_logprobs": "F32"}

    header = _read_safetensors_header(pkg_dir / TENSORS_FILENAME)
    assert header["prompt_token_ids"]["dtype"] == "I32"

    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        loaded = reader.get_tensor("prompt_token_ids")
        assert loaded.dtype == np.dtype(np.int32)
        assert loaded.flags["C_CONTIGUOUS"]
        assert np.array_equal(loaded, np.ascontiguousarray(non_contig))

    # Unsupported integer dtype (int64) is still rejected.
    with pytest.raises(GoldenError, match="unsupported dtype"):
        write_package(
            tmp_path / "i64_pkg",
            {"bad_ids": np.array([1, 2, 3], dtype=np.int64)},
            repo_id="warp/i64-bad",
            revision="v0",
        )

    # Tampering I32 dtype declaration in manifest must fail verification.
    tampered = _load_manifest(pkg_dir)
    for entry in tampered["tensors"]:
        if entry["name"] == "prompt_token_ids":
            entry["dtype"] = "F32"
    _save_manifest(pkg_dir, tampered)
    assert run_cli(["verify", str(pkg_dir)]) == 1


def test_u8_f64_and_sharded_package_roundtrip(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "sharded_pkg"
    non_contig_u8 = np.array([0x00, 0x01, 0x38, 0x7E, 0x7F, 0xFF], dtype=np.uint8)[::2]
    assert not non_contig_u8.flags["C_CONTIGUOUS"]
    f64_vals = np.array([1.0 + 1e-12, -3.141592653589793, 2.0**-9], dtype=np.float64)

    manifest = write_sharded_package(
        pkg_dir,
        {
            "shard_00.safetensors": {
                "codes_u8": non_contig_u8,
                "oracle_f64": f64_vals,
            },
            "shard_01.safetensors": {
                "scale_f32": np.array([448.0], dtype=np.float32),
            },
        },
        repo_id="warp/sharded-u8-f64",
        revision="v0.2-s1",
        metadata={"kind": "unit-test", "shards": "2"},
    )
    assert verify_package(pkg_dir) == manifest
    assert run_cli(["verify", str(pkg_dir)]) == 0
    assert manifest["metadata"] == {"kind": "unit-test", "shards": "2"}
    assert set(manifest["files_sha256"]) == {"shard_00.safetensors", "shard_01.safetensors"}

    dtypes = {entry["name"]: entry["dtype"] for entry in manifest["tensors"]}
    assert dtypes == {"codes_u8": "U8", "oracle_f64": "F64", "scale_f32": "F32"}

    with safe_open(str(pkg_dir / "shard_00.safetensors"), framework="numpy") as reader:
        got_u8 = reader.get_tensor("codes_u8")
        got_f64 = reader.get_tensor("oracle_f64")
        assert got_u8.dtype == np.dtype(np.uint8)
        assert np.array_equal(got_u8, np.ascontiguousarray(non_contig_u8))
        assert got_f64.dtype == np.dtype(np.float64)
        assert np.array_equal(got_f64, f64_vals)

    # Non-finite F64 is strictly rejected.
    with pytest.raises(GoldenError, match="non-finite"):
        write_package(
            tmp_path / "bad_f64",
            {"bad": np.array([1.0, float("nan")], dtype=np.float64)},
            repo_id="warp/bad-f64",
            revision="v0",
        )

    # Duplicate tensor across shards and path traversal shard filenames are rejected.
    with pytest.raises(GoldenError, match="duplicate tensor"):
        write_sharded_package(
            tmp_path / "dup_shards",
            {
                "a.safetensors": {"t": np.array([1], dtype=np.uint8)},
                "b.safetensors": {"t": np.array([2], dtype=np.uint8)},
            },
            repo_id="warp/dup",
            revision="v0",
        )
    with pytest.raises(GoldenError, match="invalid relative file path"):
        write_sharded_package(
            tmp_path / "escape_shard",
            {"../escape.safetensors": {"t": np.array([1], dtype=np.uint8)}},
            repo_id="warp/escape",
            revision="v0",
        )


def test_cli_generate_quant_ref_roundtrip(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "quant_ref_pkg"
    rc = run_cli(
        [
            "generate-quant-ref",
            "--output",
            str(pkg_dir),
            "--seed",
            "20260410",
            "--repo-id",
            "warp/test-quant-oracle",
            "--revision",
            "v0.2-test",
        ]
    )
    assert rc == 0
    assert run_cli(["verify", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    assert manifest["repo_id"] == "warp/test-quant-oracle"
    assert manifest["revision"] == "v0.2-test"
    names = {entry["name"] for entry in manifest["tensors"]}
    assert "narrow_bf16.e2m1_all16_bf16_u16" in names
    assert "narrow_bf16.e4m3_all256_bf16_u16" in names
    assert "act_nvfp4.boundary_scales_u8" in names
    assert "gemm_nvfp4.out_dequant_f64" in names
    assert "student_t_nu3.hidden_2560_bf16" in names
    assert "student_t_nu3.intermediate_9216_bf16" in names


def test_cli_generate_gdn_ref_roundtrip(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "gdn_ref_pkg"
    rc = run_cli(
        [
            "generate-gdn-ref",
            "--output",
            str(pkg_dir),
            "--seed",
            "20260411",
            "--repo-id",
            "warp/test-gdn-oracle",
            "--revision",
            "v0.2-s2-test",
        ]
    )
    assert rc == 0
    assert run_cli(["verify", str(pkg_dir)]) == 0

    manifest = _load_manifest(pkg_dir)
    assert manifest["repo_id"] == "warp/test-gdn-oracle"
    assert manifest["revision"] == "v0.2-s2-test"
    names = {entry["name"] for entry in manifest["tensors"]}
    assert "gdn_silu_seq.out_ref_f32" in names
    assert "gdn_sigmoid_seq.out_ref_f32" in names
    assert "gdn_varlen_sep.final_state_ref" in names
    assert "gdn_isolated_fork.prev_idx" in names
    assert "gdn_decode_replay.accept5_state_ref" in names
    assert "attn_bidir_varlen.o_prune_last_ref" in names
    assert "attn_isolated.o_prune_last_ref" in names


def test_vision_oracle_missing_hf_extra_raises_golden_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vision_oracle_mod, "_PIL", None)
    monkeypatch.setattr(vision_oracle_mod, "_TORCH", None)
    monkeypatch.setattr(vision_oracle_mod, "_TORCHVISION", None)
    monkeypatch.setattr(vision_oracle_mod, "_TRANSFORMERS", None)

    with pytest.raises(GoldenError, match="requires the optional 'hf' extra"):
        vision_oracle_mod.generate_vision_dsp_package(tmp_path / "vdsp")

    with pytest.raises(GoldenError, match="requires the optional 'hf' extra"):
        vision_oracle_mod.capture_vision_vit_package(tmp_path / "vvit", input_dir=tmp_path)

    assert run_cli(["generate-vision-dsp", "--output", str(tmp_path / "vdsp_cli")]) == 1
