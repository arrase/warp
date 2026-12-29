"""Safetensors + manifest.json golden package generation and verification."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import ml_dtypes  # Registers NumPy's bfloat16 dtype needed by safetensors.numpy.
import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file

SCHEMA_VERSION = 1
ALLOWED_FLOAT_DTYPES = frozenset({"F32", "F64", "BF16", "F16"})
ALLOWED_DTYPES = frozenset({"F32", "F64", "BF16", "F16", "I32", "U8"})
DTYPE_TO_NAME: dict[np.dtype[Any], str] = {
    np.dtype(np.float32): "F32",
    np.dtype(np.float64): "F64",
    np.dtype(ml_dtypes.bfloat16): "BF16",
    np.dtype(np.float16): "F16",
    np.dtype(np.int32): "I32",
    np.dtype(np.uint8): "U8",
}
TENSORS_FILENAME = "tensors.safetensors"
MANIFEST_FILENAME = "manifest.json"
CONFIG_FILENAME = "config.json"
SINGLE_SAFETENSORS_FILENAME = "model.safetensors"
INDEX_SAFETENSORS_FILENAME = "model.safetensors.index.json"
DEFAULT_QAT_REPO_ID = "google/gemma-4-12B-it-qat-q4_0-unquantized"
DEFAULT_EMBED_ROWS = 64
GEMMA4_12B_NUM_LAYERS = 48
GEMMA4_12B_REPRESENTATIVE_LAYERS = (0, 5, 47)
EMBED_TOKENS_NDIM = 2
HEX_DIGITS = frozenset("0123456789abcdef")
SHA256_HEX_LENGTH = 64

MODEL_PREFIX = "model.language_model"
EMBED_TOKENS_TENSOR = f"{MODEL_PREFIX}.embed_tokens.weight"
FINAL_NORM_TENSOR = f"{MODEL_PREFIX}.norm.weight"
V_PROJ_SUFFIX = "self_attn.v_proj.weight"
REQUIRED_LAYER_SUFFIXES = (
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "self_attn.o_proj.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "post_feedforward_layernorm.weight",
    "layer_scalar",
)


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


def _validate_tensor_array(name: str, dtype_name: str, arr: np.ndarray) -> None:
    if dtype_name in ALLOWED_FLOAT_DTYPES:
        if not bool(np.isfinite(arr).all()):
            raise GoldenError(f"tensor '{name}' contains non-finite values (NaN or Inf)")
        return
    if dtype_name == "I32":
        if arr.dtype != np.dtype(np.int32) or not arr.flags["C_CONTIGUOUS"]:
            raise GoldenError(f"tensor '{name}' must be a contiguous int32 array")
        return
    if dtype_name == "U8":
        if arr.dtype != np.dtype(np.uint8) or not arr.flags["C_CONTIGUOUS"]:
            raise GoldenError(f"tensor '{name}' must be a contiguous uint8 array")
        return
    raise GoldenError(f"unsupported dtype '{dtype_name}' for tensor '{name}'")


def _prepare_shard_tensors(
    rel_file: str,
    tensors: dict[str, np.ndarray],
    seen_names: set[str],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    if not tensors:
        raise GoldenError(f"shard '{rel_file}' tensors must be non-empty")
    contiguous: dict[str, np.ndarray] = {}
    entries: list[dict[str, Any]] = []
    for name in sorted(tensors):
        if not name:
            raise GoldenError(f"empty tensor name in shard '{rel_file}'")
        if name in seen_names:
            raise GoldenError(f"duplicate tensor '{name}' across shards")
        seen_names.add(name)
        arr = np.ascontiguousarray(tensors[name])
        dtype_name = DTYPE_TO_NAME.get(arr.dtype)
        if dtype_name is None:
            raise GoldenError(f"unsupported dtype '{arr.dtype}' for tensor '{name}'")
        _validate_tensor_array(name, dtype_name, arr)
        contiguous[name] = arr
        entries.append(
            {
                "name": name,
                "file": rel_file,
                "dtype": dtype_name,
                "shape": [int(dim) for dim in arr.shape],
            }
        )
    return contiguous, entries


def write_sharded_package(
    output_dir: Path,
    shards: dict[str, dict[str, np.ndarray]],
    repo_id: str,
    revision: str,
    metadata: dict[str, str] | None = None,
) -> dict[str, Any]:
    if not repo_id:
        raise GoldenError("repo_id must be non-empty")
    if not revision:
        raise GoldenError("revision must be non-empty")
    if not shards:
        raise GoldenError("shards must be non-empty")
    if metadata is not None and any(not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()):
        raise GoldenError("metadata keys and values must be strings")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_root = output_dir.resolve()
    seen_names: set[str] = set()
    files_sha256: dict[str, str] = {}
    tensor_entries: list[dict[str, Any]] = []

    for rel_file in sorted(shards):
        if rel_file == MANIFEST_FILENAME:
            raise GoldenError(f"shard filename cannot be '{MANIFEST_FILENAME}'")
        shard_path = _resolve_relative_file(output_root, rel_file, "shards")
        contiguous, entries = _prepare_shard_tensors(rel_file, shards[rel_file], seen_names)
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(contiguous, str(shard_path))
        files_sha256[rel_file] = sha256_file(shard_path)
        tensor_entries.extend(entries)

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
    manifest_path = output_root / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def write_package(
    output_dir: Path,
    tensors: dict[str, np.ndarray],
    repo_id: str,
    revision: str,
) -> dict[str, Any]:
    if not tensors:
        raise GoldenError("tensors must be non-empty")
    return write_sharded_package(
        output_dir,
        {TENSORS_FILENAME: tensors},
        repo_id=repo_id,
        revision=revision,
    )


def generate_synthetic_package(
    output_dir: Path,
    seed: int = 42,
    repo_id: str = "warp/synthetic-layer",
    revision: str = "v0.0-s1",
) -> dict[str, Any]:
    tensors = build_synthetic_tensors(seed)
    return write_package(output_dir, tensors, repo_id=repo_id, revision=revision)


def _resolve_candidate_path(root: Path, rel_name: str, source: str) -> Path:
    if not rel_name or "\x00" in rel_name:
        raise GoldenError(f"invalid relative file path {rel_name!r} in {source}")
    rel_path = Path(rel_name)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise GoldenError(f"invalid relative file path {rel_name!r} in {source}")
    try:
        return (root / rel_path).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise GoldenError(f"failed to resolve file path {rel_name!r} in {source}: {exc}") from exc


def _resolve_relative_file(root: Path, rel_name: str, source: str) -> Path:
    resolved = _resolve_candidate_path(root, rel_name, source)
    if not resolved.is_relative_to(root):
        raise GoldenError(f"file path {rel_name!r} escapes {source} directory")
    return resolved


def _resolve_shard_file(input_root: Path, rel_name: str) -> Path:
    resolved = _resolve_candidate_path(input_root, rel_name, "weight_map")
    if resolved.is_relative_to(input_root):
        return resolved
    if input_root.parent.name == "snapshots":
        for blobs_dir in (input_root.parent.parent / "blobs", input_root.parent.parent.parent / "blobs"):
            if blobs_dir.is_dir() and resolved.is_relative_to(blobs_dir.resolve()):
                return resolved
    raise GoldenError(f"file path {rel_name!r} escapes weight_map directory")


def _is_valid_sha256_hex(value: object) -> bool:
    return isinstance(value, str) and len(value) == SHA256_HEX_LENGTH and all(c in HEX_DIGITS for c in value)


def load_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise GoldenError(f"missing {label} file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GoldenError(f"failed to parse {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise GoldenError(f"{label} root must be a JSON object")
    return data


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
        file_path = _resolve_relative_file(package_root, rel_name, "manifest")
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
                _validate_tensor_array(name, actual_dtype, values)
    except SafetensorError as exc:
        raise GoldenError(f"invalid safetensors file '{rel_file}': {exc}") from exc


def verify_package(package_dir: Path) -> dict[str, Any]:
    package_root = package_dir.resolve()
    manifest = load_json_object(package_root / MANIFEST_FILENAME, "manifest")
    _validate_manifest_header(manifest)
    resolved_files = _verify_manifest_files(package_root, manifest.get("files_sha256"))
    by_file = _group_manifest_tensors(manifest.get("tensors"), resolved_files)
    for rel_file, entries in by_file.items():
        _verify_safetensors_file(rel_file, resolved_files[rel_file], entries)
    return manifest


def _default_revision(input_dir: Path) -> str:
    resolved = input_dir.resolve()
    if resolved.parent.name == "snapshots":
        return resolved.name
    return "local"


def _parse_layer_types(text_config: dict[str, Any], num_hidden_layers: int) -> list[str]:
    raw_layer_types = text_config.get("layer_types")
    if raw_layer_types is None:
        return []
    if (
        not isinstance(raw_layer_types, list)
        or len(raw_layer_types) != num_hidden_layers
        or any(not isinstance(item, str) for item in raw_layer_types)
    ):
        raise GoldenError(f"{CONFIG_FILENAME} 'layer_types' must be a list of {num_hidden_layers} strings")
    return raw_layer_types


def _parse_qat_text_config(input_root: Path) -> tuple[int, list[str], bool]:
    raw_config = load_json_object(input_root / CONFIG_FILENAME, "config")
    nested = raw_config.get("text_config")
    text_config: dict[str, Any] = nested if isinstance(nested, dict) else raw_config

    num_hidden_layers = text_config.get("num_hidden_layers")
    if type(num_hidden_layers) is not int or num_hidden_layers <= 0:
        raise GoldenError(f"{CONFIG_FILENAME} 'num_hidden_layers' must be a positive integer")

    layer_types = _parse_layer_types(text_config, num_hidden_layers)

    attention_k_eq_v = text_config.get("attention_k_eq_v", False)
    if not isinstance(attention_k_eq_v, bool):
        raise GoldenError(f"{CONFIG_FILENAME} 'attention_k_eq_v' must be a boolean")

    return num_hidden_layers, layer_types, attention_k_eq_v


def _select_qat_layers(
    num_hidden_layers: int,
    layer_types: list[str],
    layers: Sequence[int] | None,
) -> list[int]:
    if layers is not None:
        if not layers:
            raise GoldenError("layers must not be empty")
        for idx in layers:
            if type(idx) is not int or not (0 <= idx < num_hidden_layers):
                raise GoldenError(f"layer index {idx!r} out of range [0, {num_hidden_layers})")
        return list(dict.fromkeys(layers))

    if num_hidden_layers == GEMMA4_12B_NUM_LAYERS:
        return list(GEMMA4_12B_REPRESENTATIVE_LAYERS)

    first_sliding = next((i for i, kind in enumerate(layer_types) if kind == "sliding_attention"), 0)
    first_full = next((i for i, kind in enumerate(layer_types) if kind == "full_attention"), None)
    selected = {first_sliding, num_hidden_layers - 1}
    if first_full is not None:
        selected.add(first_full)
    return sorted(selected)


def _load_sharded_weight_map(input_root: Path, index_path: Path) -> dict[str, Path]:
    index_doc = load_json_object(index_path, "safetensors index")
    raw_map = index_doc.get("weight_map")
    if not isinstance(raw_map, dict) or not raw_map:
        raise GoldenError(f"{index_path.name} 'weight_map' must be a non-empty object")

    resolved_shards: dict[str, Path] = {}
    weight_map: dict[str, Path] = {}
    for tensor_name, rel_shard in raw_map.items():
        if not isinstance(tensor_name, str) or not tensor_name:
            raise GoldenError(f"{index_path.name} 'weight_map' keys must be non-empty strings")
        if not isinstance(rel_shard, str):
            raise GoldenError(f"{index_path.name} shard path for '{tensor_name}' must be a string")
        shard_path = resolved_shards.get(rel_shard)
        if shard_path is None:
            shard_path = _resolve_shard_file(input_root, rel_shard)
            resolved_shards[rel_shard] = shard_path
        weight_map[tensor_name] = shard_path
    return weight_map


def load_checkpoint_weight_map(input_root: Path) -> dict[str, Path]:
    index_path = input_root / INDEX_SAFETENSORS_FILENAME
    if index_path.is_file():
        return _load_sharded_weight_map(input_root, index_path)
    single_path = input_root / SINGLE_SAFETENSORS_FILENAME
    if single_path.is_file():
        try:
            with safe_open(str(single_path), framework="numpy") as reader:
                return dict.fromkeys(reader.keys(), single_path)
        except SafetensorError as exc:
            raise GoldenError(f"invalid safetensors file '{single_path.name}': {exc}") from exc
    raise GoldenError(f"missing {SINGLE_SAFETENSORS_FILENAME} or {INDEX_SAFETENSORS_FILENAME} in {input_root}")


def _collect_qat_tensor_names(
    selected_layers: list[int],
    layer_types: list[str],
    weight_map: dict[str, Path],
    *,
    attention_k_eq_v: bool,
) -> list[str]:
    names: list[str] = []
    for layer_idx in selected_layers:
        prefix = f"{MODEL_PREFIX}.layers.{layer_idx}."
        for suffix in REQUIRED_LAYER_SUFFIXES:
            name = f"{prefix}{suffix}"
            if name not in weight_map:
                raise GoldenError(f"missing required tensor: '{name}'")
            names.append(name)

        v_proj_name = f"{prefix}{V_PROJ_SUFFIX}"
        is_full_attention = layer_idx < len(layer_types) and layer_types[layer_idx] == "full_attention"
        if v_proj_name in weight_map:
            names.append(v_proj_name)
        elif not (attention_k_eq_v and is_full_attention):
            raise GoldenError(f"missing required tensor: '{v_proj_name}'")

    for global_name in (FINAL_NORM_TENSOR, EMBED_TOKENS_TENSOR):
        if global_name not in weight_map:
            raise GoldenError(f"missing required tensor: '{global_name}'")
        names.append(global_name)

    return names


def _validated_embed_rows(shape: Sequence[int], embed_rows: int) -> int:
    if len(shape) != EMBED_TOKENS_NDIM or shape[0] <= 0 or shape[1] <= 0:
        raise GoldenError(f"tensor '{EMBED_TOKENS_TENSOR}' must be a non-empty 2D tensor, got shape {list(shape)}")
    return min(embed_rows, int(shape[0]))


def _read_shard_tensors(shard_path: Path, names: list[str], embed_rows: int) -> dict[str, np.ndarray]:
    if not shard_path.is_file():
        raise GoldenError(f"missing safetensors shard: {shard_path}")

    loaded: dict[str, np.ndarray] = {}
    try:
        with safe_open(str(shard_path), framework="numpy") as reader:
            available = set(reader.keys())
            for name in names:
                if name not in available:
                    raise GoldenError(f"tensor '{name}' missing from '{shard_path.name}'")
                tensor_slice = reader.get_slice(name)
                dtype_name = tensor_slice.get_dtype()
                if dtype_name not in ALLOWED_FLOAT_DTYPES:
                    raise GoldenError(f"unsupported dtype '{dtype_name}' for tensor '{name}'")
                if name == EMBED_TOKENS_TENSOR:
                    rows = _validated_embed_rows(tensor_slice.get_shape(), embed_rows)
                    loaded[name] = tensor_slice[:rows, :]
                else:
                    loaded[name] = reader.get_tensor(name)
    except SafetensorError as exc:
        raise GoldenError(f"invalid safetensors file '{shard_path.name}': {exc}") from exc
    return loaded


def extract_qat_package(  # noqa: PLR0913
    input_dir: Path,
    output_dir: Path,
    *,
    repo_id: str = DEFAULT_QAT_REPO_ID,
    revision: str = "",
    layers: Sequence[int] | None = None,
    embed_rows: int = DEFAULT_EMBED_ROWS,
) -> dict[str, Any]:
    if type(embed_rows) is not int or embed_rows <= 0:
        raise GoldenError("embed_rows must be a positive integer")

    input_root = input_dir.resolve()
    if not input_root.is_dir():
        raise GoldenError(f"input directory does not exist: {input_root}")

    num_hidden_layers, layer_types, attention_k_eq_v = _parse_qat_text_config(input_root)
    selected_layers = _select_qat_layers(num_hidden_layers, layer_types, layers)
    weight_map = load_checkpoint_weight_map(input_root)
    tensor_names = _collect_qat_tensor_names(
        selected_layers,
        layer_types,
        weight_map,
        attention_k_eq_v=attention_k_eq_v,
    )

    by_shard: dict[Path, list[str]] = defaultdict(list)
    for name in tensor_names:
        by_shard[weight_map[name]].append(name)

    tensors: dict[str, np.ndarray] = {}
    for shard_path, names in by_shard.items():
        tensors.update(_read_shard_tensors(shard_path, names, embed_rows))

    resolved_revision = revision or _default_revision(input_root)
    return write_package(output_dir, tensors, repo_id=repo_id, revision=resolved_revision)


def to_f64_finite(arr: np.ndarray, name: str) -> np.ndarray:
    """Return a contiguous float64 view/copy and reject NaN/Inf inputs."""
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not bool(np.isfinite(out).all()):
        raise GoldenError(f"{name} contains non-finite values")
    return out


def to_bf16(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous ml_dtypes.bfloat16 copy of arr."""
    return np.ascontiguousarray(arr, dtype=ml_dtypes.bfloat16)


def sigmoid_f64(x: np.ndarray) -> np.ndarray:
    """Numerically stable FP64 logistic sigmoid."""
    pos = x >= 0.0
    exp_neg = np.exp(np.where(pos, -x, 0.0))
    exp_pos = np.exp(np.where(pos, 0.0, x))
    return np.asarray(np.where(pos, 1.0 / (1.0 + exp_neg), exp_pos / (1.0 + exp_pos)), dtype=np.float64)


def silu_f64(x: np.ndarray) -> np.ndarray:
    """FP64 SiLU activation x * sigmoid(x)."""
    return np.asarray(x * sigmoid_f64(x), dtype=np.float64)
