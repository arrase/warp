"""Pure-NumPy Gemma 4 activation capture and clean-room FP64 reference generation."""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import ml_dtypes  # Registers NumPy's bfloat16 dtype needed by safetensors.numpy.
import numpy as np
from safetensors import SafetensorError, safe_open

from warp_golden.package import (
    ALLOWED_DTYPES,
    CONFIG_FILENAME,
    DEFAULT_QAT_REPO_ID,
    EMBED_TOKENS_TENSOR,
    FINAL_NORM_TENSOR,
    GEMMA4_12B_NUM_LAYERS,
    GEMMA4_12B_REPRESENTATIVE_LAYERS,
    INDEX_SAFETENSORS_FILENAME,
    MODEL_PREFIX,
    REQUIRED_LAYER_SUFFIXES,
    SINGLE_SAFETENSORS_FILENAME,
    V_PROJ_SUFFIX,
    GoldenError,
    write_package,
)

# Pinned 64-token Gemma 4 chat prompt encoded verbatim with the checkpoint's tokenizer.json:
# "<bos><|turn>user\nExplain how symmetric 4-bit group quantization with group size 32 preserves
# accuracy on heavy-tailed transformer activations, and write a short formula for the scale.<turn|>\n
# <|turn>model\n<|channel>thought\n<channel|>Group quantization maps each block of 32 weights using
# a shared scale factor from max."
DEFAULT_GEMMA4_PROMPT_TOKENS: tuple[int, ...] = (
    2,
    105,
    2364,
    107,
    155122,
    1217,
    22506,
    236743,
    236812,
    236772,
    3896,
    2299,
    99161,
    607,
    2299,
    2425,
    236743,
    236800,
    236778,
    56945,
    10634,
    580,
    7274,
    236772,
    59856,
    29193,
    203927,
    236764,
    532,
    4903,
    496,
    2822,
    6581,
    573,
    506,
    5559,
    236761,
    106,
    107,
    105,
    4368,
    107,
    100,
    45518,
    107,
    101,
    3883,
    99161,
    13571,
    1546,
    3355,
    529,
    236743,
    236800,
    236778,
    18710,
    1699,
    496,
    7659,
    5559,
    5415,
    699,
    2631,
    236761,
)

STUDENT_T_DF = 3.0
STUDENT_T_SEED = 20260405
STUDENT_T_CLAMP = 65000.0
DEFAULT_SLIDING_ROPE_THETA = 10000.0
DEFAULT_FULL_ROPE_THETA = 1000000.0
MATMUL_ROW_CHUNK = 2048
MATRIX_NDIM = 2
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
GELU_CUBIC_COEFF = 0.044715


@dataclass(frozen=True, slots=True)
class Gemma4TextConfig:
    """Validated Gemma 4 text model geometry parsed from config.json."""

    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_global_key_value_heads: int
    head_dim: int
    global_head_dim: int
    rms_norm_eps: float
    sliding_window: int
    layer_types: tuple[str, ...]
    attention_k_eq_v: bool
    sliding_rope_theta: float
    sliding_partial_rotary_factor: float
    full_rope_theta: float
    full_partial_rotary_factor: float


@dataclass(frozen=True, slots=True)
class _LayerGeometry:
    is_full: bool
    head_dim: int
    num_kv_heads: int
    rope_theta: float
    partial_rotary_factor: float
    sliding_window: int | None
    k_eq_v: bool


class _TensorSlice(Protocol):
    def get_dtype(self) -> str:
        """Return safetensors dtype name."""

    def get_shape(self) -> list[int]:
        """Return tensor shape."""

    def __getitem__(self, key: tuple[int | slice, slice]) -> np.ndarray:
        """Read a sliced tensor view."""


class _ShardReader(Protocol):
    def get_slice(self, name: str) -> _TensorSlice:
        """Return lazy tensor slice handle."""

    def get_tensor(self, name: str) -> np.ndarray:
        """Load full tensor into a NumPy array."""


@dataclass(frozen=True, slots=True)
class _LayerContext:
    cfg: Gemma4TextConfig
    layer_idx: int
    geom: _LayerGeometry
    readers: dict[Path, _ShardReader]
    weight_map: dict[str, Path]
    capture: bool
    captured: dict[str, np.ndarray]


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise GoldenError(f"missing {label} file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GoldenError(f"failed to parse {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise GoldenError(f"{label} root must be a JSON object")
    return data


def _require_positive_int(obj: dict[str, Any], key: str) -> int:
    value = obj.get(key)
    if type(value) is not int or value <= 0:
        raise GoldenError(f"{CONFIG_FILENAME} '{key}' must be a positive integer")
    return value


def _optional_positive_int(obj: dict[str, Any], key: str, default: int) -> int:
    if key not in obj or obj[key] is None:
        return default
    return _require_positive_int(obj, key)


def _require_positive_float(obj: dict[str, Any], key: str) -> float:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise GoldenError(f"{CONFIG_FILENAME} '{key}' must be a positive finite number")
    return float(value)


def _parse_rope_entry(rope_params: object, key: str, default_theta: float) -> tuple[float, float]:
    if not isinstance(rope_params, dict):
        return default_theta, 1.0
    entry = rope_params.get(key)
    if not isinstance(entry, dict):
        return default_theta, 1.0
    theta = _require_positive_float(entry, "rope_theta") if "rope_theta" in entry else default_theta
    raw_factor = entry.get("partial_rotary_factor", 1.0)
    if (
        isinstance(raw_factor, bool)
        or not isinstance(raw_factor, (int, float))
        or not math.isfinite(raw_factor)
        or not (0.0 < float(raw_factor) <= 1.0)
    ):
        raise GoldenError(f"{CONFIG_FILENAME} rope_parameters.{key}.partial_rotary_factor must be in (0, 1]")
    return theta, float(raw_factor)


def _parse_layer_types(text_config: dict[str, Any], num_hidden_layers: int) -> tuple[str, ...]:
    raw_layer_types = text_config.get("layer_types")
    if raw_layer_types is None:
        return ()
    if (
        not isinstance(raw_layer_types, list)
        or len(raw_layer_types) != num_hidden_layers
        or any(not isinstance(item, str) for item in raw_layer_types)
    ):
        raise GoldenError(f"{CONFIG_FILENAME} 'layer_types' must be a list of {num_hidden_layers} strings")
    return tuple(raw_layer_types)


def _validate_head_geometry(
    num_attention_heads: int,
    num_kv_heads: int,
    head_dim: int,
    label: str,
) -> None:
    if num_attention_heads % num_kv_heads != 0:
        raise GoldenError(
            f"{CONFIG_FILENAME} num_attention_heads ({num_attention_heads}) "
            f"must be divisible by {label} ({num_kv_heads})"
        )
    if head_dim % 2 != 0:
        raise GoldenError(f"{CONFIG_FILENAME} {label} head_dim ({head_dim}) must be even")


def parse_gemma4_text_config(input_root: Path) -> Gemma4TextConfig:
    """Parse and validate Gemma 4 text_config fields required for forward execution."""
    raw_config = _load_json_object(input_root / CONFIG_FILENAME, "config")
    nested = raw_config.get("text_config")
    text_config: dict[str, Any] = nested if isinstance(nested, dict) else raw_config

    num_hidden_layers = _require_positive_int(text_config, "num_hidden_layers")
    hidden_size = _require_positive_int(text_config, "hidden_size")
    intermediate_size = _require_positive_int(text_config, "intermediate_size")
    vocab_size = _require_positive_int(text_config, "vocab_size")
    num_attention_heads = _require_positive_int(text_config, "num_attention_heads")
    num_key_value_heads = _require_positive_int(text_config, "num_key_value_heads")
    num_global_key_value_heads = _optional_positive_int(text_config, "num_global_key_value_heads", num_key_value_heads)
    head_dim = _require_positive_int(text_config, "head_dim")
    global_head_dim = _optional_positive_int(text_config, "global_head_dim", head_dim)
    rms_norm_eps = _require_positive_float(text_config, "rms_norm_eps")
    sliding_window = _optional_positive_int(text_config, "sliding_window", 1024)
    layer_types = _parse_layer_types(text_config, num_hidden_layers)

    attention_k_eq_v = text_config.get("attention_k_eq_v", False)
    if not isinstance(attention_k_eq_v, bool):
        raise GoldenError(f"{CONFIG_FILENAME} 'attention_k_eq_v' must be a boolean")

    _validate_head_geometry(num_attention_heads, num_key_value_heads, head_dim, "num_key_value_heads")
    _validate_head_geometry(
        num_attention_heads, num_global_key_value_heads, global_head_dim, "num_global_key_value_heads"
    )

    rope_params = text_config.get("rope_parameters")
    sliding_theta, sliding_partial = _parse_rope_entry(rope_params, "sliding_attention", DEFAULT_SLIDING_ROPE_THETA)
    full_theta, full_partial = _parse_rope_entry(rope_params, "full_attention", DEFAULT_FULL_ROPE_THETA)

    return Gemma4TextConfig(
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        num_global_key_value_heads=num_global_key_value_heads,
        head_dim=head_dim,
        global_head_dim=global_head_dim,
        rms_norm_eps=rms_norm_eps,
        sliding_window=sliding_window,
        layer_types=layer_types,
        attention_k_eq_v=attention_k_eq_v,
        sliding_rope_theta=sliding_theta,
        sliding_partial_rotary_factor=sliding_partial,
        full_rope_theta=full_theta,
        full_partial_rotary_factor=full_partial,
    )


def _resolve_shard_file(input_root: Path, rel_name: str) -> Path:
    if not rel_name or "\x00" in rel_name:
        raise GoldenError(f"invalid relative file path {rel_name!r} in weight_map")
    rel_path = Path(rel_name)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise GoldenError(f"invalid relative file path {rel_name!r} in weight_map")
    try:
        resolved = (input_root / rel_path).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise GoldenError(f"failed to resolve file path {rel_name!r} in weight_map: {exc}") from exc
    if resolved.is_relative_to(input_root):
        return resolved
    blobs_dir = input_root.parent.parent / "blobs"
    if input_root.parent.name == "snapshots" and blobs_dir.is_dir() and resolved.is_relative_to(blobs_dir.resolve()):
        return resolved
    raise GoldenError(f"file path {rel_name!r} escapes weight_map directory")


def _load_sharded_weight_map(input_root: Path, index_path: Path) -> dict[str, Path]:
    index_doc = _load_json_object(index_path, "safetensors index")
    raw_map = index_doc.get("weight_map")
    if not isinstance(raw_map, dict) or not raw_map:
        raise GoldenError(f"{index_path.name} 'weight_map' must be a non-empty object")
    resolved_shards: dict[str, Path] = {}
    weight_map: dict[str, Path] = {}
    for tensor_name, rel_shard in raw_map.items():
        if not isinstance(tensor_name, str) or not tensor_name or not isinstance(rel_shard, str):
            raise GoldenError(f"{index_path.name} 'weight_map' entries must map strings to shard paths")
        shard_path = resolved_shards.get(rel_shard)
        if shard_path is None:
            shard_path = _resolve_shard_file(input_root, rel_shard)
            resolved_shards[rel_shard] = shard_path
        weight_map[tensor_name] = shard_path
    return weight_map


def _load_weight_map(input_root: Path) -> dict[str, Path]:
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


def _default_revision(input_root: Path) -> str:
    if input_root.parent.name == "snapshots":
        return input_root.name
    return "local"


def _select_capture_layers(cfg: Gemma4TextConfig, layers: Sequence[int] | None) -> list[int]:
    if layers is not None:
        if not layers:
            raise GoldenError("layers must not be empty")
        for idx in layers:
            if type(idx) is not int or not (0 <= idx < cfg.num_hidden_layers):
                raise GoldenError(f"layer index {idx!r} out of range [0, {cfg.num_hidden_layers})")
        return list(dict.fromkeys(layers))

    if cfg.num_hidden_layers == GEMMA4_12B_NUM_LAYERS:
        return list(GEMMA4_12B_REPRESENTATIVE_LAYERS)

    first_sliding = next((i for i, kind in enumerate(cfg.layer_types) if kind == "sliding_attention"), 0)
    first_full = next((i for i, kind in enumerate(cfg.layer_types) if kind == "full_attention"), None)
    selected = {first_sliding, cfg.num_hidden_layers - 1}
    if first_full is not None:
        selected.add(first_full)
    return sorted(selected)


def _resolve_token_ids(vocab_size: int, token_ids: Sequence[int] | None) -> tuple[int, ...]:
    raw_ids = DEFAULT_GEMMA4_PROMPT_TOKENS if token_ids is None else tuple(token_ids)
    if not raw_ids:
        raise GoldenError("token_ids must not be empty")
    for tid in raw_ids:
        if type(tid) is not int or not (0 <= tid < vocab_size):
            raise GoldenError(f"token id {tid!r} out of range [0, {vocab_size})")
    return raw_ids


def _layer_geometry(cfg: Gemma4TextConfig, layer_idx: int, weight_map: dict[str, Path]) -> _LayerGeometry:
    is_full = layer_idx < len(cfg.layer_types) and cfg.layer_types[layer_idx] == "full_attention"
    v_name = f"{MODEL_PREFIX}.layers.{layer_idx}.{V_PROJ_SUFFIX}"
    has_v = v_name in weight_map
    if not has_v and not (cfg.attention_k_eq_v and is_full):
        raise GoldenError(f"missing required tensor: '{v_name}'")

    if is_full:
        return _LayerGeometry(
            is_full=True,
            head_dim=cfg.global_head_dim,
            num_kv_heads=cfg.num_global_key_value_heads,
            rope_theta=cfg.full_rope_theta,
            partial_rotary_factor=cfg.full_partial_rotary_factor,
            sliding_window=None,
            k_eq_v=not has_v,
        )
    return _LayerGeometry(
        is_full=False,
        head_dim=cfg.head_dim,
        num_kv_heads=cfg.num_key_value_heads,
        rope_theta=cfg.sliding_rope_theta,
        partial_rotary_factor=cfg.sliding_partial_rotary_factor,
        sliding_window=cfg.sliding_window,
        k_eq_v=False,
    )


def _validate_checkpoint_tensors(cfg: Gemma4TextConfig, weight_map: dict[str, Path]) -> list[_LayerGeometry]:
    for global_name in (EMBED_TOKENS_TENSOR, FINAL_NORM_TENSOR):
        if global_name not in weight_map:
            raise GoldenError(f"missing required tensor: '{global_name}'")

    geometries: list[_LayerGeometry] = []
    for layer_idx in range(cfg.num_hidden_layers):
        prefix = f"{MODEL_PREFIX}.layers.{layer_idx}."
        for suffix in REQUIRED_LAYER_SUFFIXES:
            name = f"{prefix}{suffix}"
            if name not in weight_map:
                raise GoldenError(f"missing required tensor: '{name}'")
        geometries.append(_layer_geometry(cfg, layer_idx, weight_map))
    return geometries


def _open_shard(stack: contextlib.ExitStack, shard_path: Path) -> _ShardReader:
    if not shard_path.is_file():
        raise GoldenError(f"missing safetensors shard: {shard_path}")
    try:
        reader: _ShardReader = stack.enter_context(safe_open(str(shard_path), framework="numpy"))
    except SafetensorError as exc:
        raise GoldenError(f"invalid safetensors file '{shard_path.name}': {exc}") from exc
    return reader


def _read_embed_rows(weight_map: dict[str, Path], token_ids: tuple[int, ...], hidden_size: int) -> np.ndarray:
    shard_path = weight_map[EMBED_TOKENS_TENSOR]
    with contextlib.ExitStack() as stack:
        reader = _open_shard(stack, shard_path)
        tensor_slice = reader.get_slice(EMBED_TOKENS_TENSOR)
        dtype_name = tensor_slice.get_dtype()
        if dtype_name not in ALLOWED_DTYPES:
            raise GoldenError(f"unsupported dtype '{dtype_name}' for tensor '{EMBED_TOKENS_TENSOR}'")
        shape = list(tensor_slice.get_shape())
        if len(shape) != MATRIX_NDIM or shape[1] != hidden_size or max(token_ids) >= shape[0]:
            raise GoldenError(
                f"tensor '{EMBED_TOKENS_TENSOR}' shape {shape} incompatible with hidden_size={hidden_size} "
                f"and max token id {max(token_ids)}"
            )
        rows = [tensor_slice[tid, :] for tid in token_ids]
        return np.stack(rows, axis=0)


def _read_small_tensor(readers: dict[Path, _ShardReader], weight_map: dict[str, Path], name: str) -> np.ndarray:
    reader = readers[weight_map[name]]
    tensor_slice = reader.get_slice(name)
    dtype_name = tensor_slice.get_dtype()
    if dtype_name not in ALLOWED_DTYPES:
        raise GoldenError(f"unsupported dtype '{dtype_name}' for tensor '{name}'")
    return reader.get_tensor(name)


def _linear_chunked(
    readers: dict[Path, _ShardReader],
    weight_map: dict[str, Path],
    name: str,
    x_bf16: np.ndarray,
    *,
    high_precision: bool,
) -> np.ndarray:
    reader = readers[weight_map[name]]
    tensor_slice = reader.get_slice(name)
    dtype_name = tensor_slice.get_dtype()
    if dtype_name not in ALLOWED_DTYPES:
        raise GoldenError(f"unsupported dtype '{dtype_name}' for tensor '{name}'")
    shape = list(tensor_slice.get_shape())
    if len(shape) != MATRIX_NDIM or shape[1] != x_bf16.shape[1]:
        raise GoldenError(f"linear tensor '{name}' shape {shape} incompatible with activation width {x_bf16.shape[1]}")

    out_dim = int(shape[0])
    x_mat = x_bf16.astype(np.float64 if high_precision else np.float32)
    out = np.empty((x_mat.shape[0], out_dim), dtype=np.float32)
    for start in range(0, out_dim, MATMUL_ROW_CHUNK):
        end = min(start + MATMUL_ROW_CHUNK, out_dim)
        w_chunk = tensor_slice[start:end, :].astype(x_mat.dtype)
        prod = np.matmul(x_mat, w_chunk.T)
        out[:, start:end] = prod.astype(np.float32, copy=False)
    return out


def _rms_norm(x: np.ndarray, weight: np.ndarray | None, eps: float) -> np.ndarray:
    x_f32 = x.astype(np.float32, copy=False)
    mean_sq = np.mean(x_f32 * x_f32, axis=-1, keepdims=True)
    inv_rms = np.float32(1.0) / np.sqrt(mean_sq + np.float32(eps))
    normed = x_f32 * inv_rms
    if weight is not None:
        normed = normed * weight.astype(np.float32, copy=False)
    return np.asarray(normed, dtype=np.float32)


def _apply_rope(x: np.ndarray, *, rope_theta: float, partial_rotary_factor: float) -> np.ndarray:
    seq_len, _, head_dim = x.shape
    half_dim = head_dim // 2
    rot_pairs = round(half_dim * partial_rotary_factor)
    if rot_pairs <= 0:
        return x

    positions = np.arange(seq_len, dtype=np.float64)
    freq_idx = np.arange(rot_pairs, dtype=np.float64)
    inv_freq = rope_theta ** (-2.0 * freq_idx / float(head_dim))
    angles = np.outer(positions, inv_freq)
    cos = np.cos(angles).astype(np.float32)[:, None, :]
    sin = np.sin(angles).astype(np.float32)[:, None, :]

    out = x.astype(np.float32, copy=True)
    x1 = out[:, :, :rot_pairs].copy()
    x2 = out[:, :, half_dim : half_dim + rot_pairs].copy()
    out[:, :, :rot_pairs] = x1 * cos - x2 * sin
    out[:, :, half_dim : half_dim + rot_pairs] = x2 * cos + x1 * sin
    return out


def _gelu_pytorch_tanh(x: np.ndarray) -> np.ndarray:
    x_f32 = x.astype(np.float32, copy=False)
    inner = np.float32(SQRT_2_OVER_PI) * (x_f32 + np.float32(GELU_CUBIC_COEFF) * x_f32 * x_f32 * x_f32)
    return np.asarray(np.float32(0.5) * x_f32 * (np.float32(1.0) + np.tanh(inner)), dtype=np.float32)


def _attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    sliding_window: int | None,
) -> np.ndarray:
    seq_len, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_heads // num_kv_heads

    q_h = np.transpose(q, (1, 0, 2))
    k_h = np.repeat(np.transpose(k, (1, 0, 2)), group_size, axis=0)
    v_h = np.repeat(np.transpose(v, (1, 0, 2)), group_size, axis=0)

    # Gemma 4 uses QK-norm with attn_scale = 1.0 and no attention logit softcapping.
    scores = np.matmul(q_h, np.swapaxes(k_h, -1, -2))
    row_idx = np.arange(seq_len)[:, None]
    col_idx = np.arange(seq_len)[None, :]
    mask = col_idx <= row_idx
    if sliding_window is not None:
        mask &= (row_idx - col_idx) < sliding_window
    masked = np.where(mask[None, :, :], scores, np.float32(-np.inf))

    max_scores = np.max(masked, axis=-1, keepdims=True)
    exp_scores = np.exp(masked - max_scores)
    probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    ctx = np.matmul(probs, v_h)
    return np.asarray(np.transpose(ctx, (1, 0, 2)).reshape(seq_len, num_heads * head_dim), dtype=np.float32)


def build_student_t_activation(
    seq_len: int,
    width: int,
    *,
    rng: np.random.Generator,
    df: float = STUDENT_T_DF,
) -> np.ndarray:
    """Build a deterministic heavy-tailed Student-t activation matrix in finite BF16."""
    samples = rng.standard_t(df, size=(seq_len, width))
    clamped = np.clip(samples, -STUDENT_T_CLAMP, STUDENT_T_CLAMP)
    return np.asarray(clamped, dtype=ml_dtypes.bfloat16)


def _layer_tensor_names(layer_idx: int, geom: _LayerGeometry) -> list[str]:
    prefix = f"{MODEL_PREFIX}.layers.{layer_idx}."
    names = [f"{prefix}{suffix}" for suffix in REQUIRED_LAYER_SUFFIXES]
    if not geom.k_eq_v:
        names.append(f"{prefix}{V_PROJ_SUFFIX}")
    return names


def _reshape_heads(proj: np.ndarray, name: str, num_heads: int, head_dim: int) -> np.ndarray:
    expected_dim = num_heads * head_dim
    if proj.shape[1] != expected_dim:
        raise GoldenError(
            f"tensor '{name}' output width {proj.shape[1]} incompatible with "
            f"expected {num_heads} * {head_dim} = {expected_dim}"
        )
    return proj.reshape(proj.shape[0], num_heads, head_dim)


def _run_attention_block(x: np.ndarray, ctx: _LayerContext) -> np.ndarray:
    prefix = f"{MODEL_PREFIX}.layers.{ctx.layer_idx}."
    in_norm_w = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}input_layernorm.weight")
    qkv_in_bf16 = _rms_norm(x, in_norm_w, ctx.cfg.rms_norm_eps).astype(ml_dtypes.bfloat16)

    q_name = f"{prefix}self_attn.q_proj.weight"
    k_name = f"{prefix}self_attn.k_proj.weight"
    v_name = f"{prefix}self_attn.v_proj.weight"

    q_proj = _linear_chunked(ctx.readers, ctx.weight_map, q_name, qkv_in_bf16, high_precision=ctx.capture)
    k_proj = _linear_chunked(ctx.readers, ctx.weight_map, k_name, qkv_in_bf16, high_precision=ctx.capture)
    v_proj = (
        k_proj
        if ctx.geom.k_eq_v
        else _linear_chunked(ctx.readers, ctx.weight_map, v_name, qkv_in_bf16, high_precision=ctx.capture)
    )

    if ctx.capture:
        ctx.captured[f"layers.{ctx.layer_idx}.qkv_in"] = qkv_in_bf16
        if ctx.geom.k_eq_v:
            ctx.captured[f"layers.{ctx.layer_idx}.qk_ref"] = np.concatenate((q_proj, k_proj), axis=1)
        else:
            ctx.captured[f"layers.{ctx.layer_idx}.qkv_ref"] = np.concatenate((q_proj, k_proj, v_proj), axis=1)

    q_norm_w = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}self_attn.q_norm.weight")
    k_norm_w = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}self_attn.k_norm.weight")

    q = _rms_norm(
        _reshape_heads(q_proj, q_name, ctx.cfg.num_attention_heads, ctx.geom.head_dim),
        q_norm_w,
        ctx.cfg.rms_norm_eps,
    )
    k = _rms_norm(
        _reshape_heads(k_proj, k_name, ctx.geom.num_kv_heads, ctx.geom.head_dim),
        k_norm_w,
        ctx.cfg.rms_norm_eps,
    )
    v = _rms_norm(
        _reshape_heads(v_proj, k_name if ctx.geom.k_eq_v else v_name, ctx.geom.num_kv_heads, ctx.geom.head_dim),
        None,
        ctx.cfg.rms_norm_eps,
    )

    q = _apply_rope(q, rope_theta=ctx.geom.rope_theta, partial_rotary_factor=ctx.geom.partial_rotary_factor)
    k = _apply_rope(k, rope_theta=ctx.geom.rope_theta, partial_rotary_factor=ctx.geom.partial_rotary_factor)

    attn_out = _attention(q, k, v, sliding_window=ctx.geom.sliding_window)
    o_in_bf16 = attn_out.astype(ml_dtypes.bfloat16)
    o_out = _linear_chunked(
        ctx.readers, ctx.weight_map, f"{prefix}self_attn.o_proj.weight", o_in_bf16, high_precision=ctx.capture
    )
    if ctx.capture:
        ctx.captured[f"layers.{ctx.layer_idx}.o_in"] = o_in_bf16
        ctx.captured[f"layers.{ctx.layer_idx}.o_ref"] = o_out

    post_attn_w = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}post_attention_layernorm.weight")
    return np.asarray(x + _rms_norm(o_out, post_attn_w, ctx.cfg.rms_norm_eps), dtype=np.float32)


def _run_mlp_block(
    x: np.ndarray,
    ctx: _LayerContext,
    *,
    student_t_inputs: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    prefix = f"{MODEL_PREFIX}.layers.{ctx.layer_idx}."
    pre_ffw_w = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}pre_feedforward_layernorm.weight")
    gate_up_in_bf16 = _rms_norm(x, pre_ffw_w, ctx.cfg.rms_norm_eps).astype(ml_dtypes.bfloat16)

    gate_name = f"{prefix}mlp.gate_proj.weight"
    up_name = f"{prefix}mlp.up_proj.weight"
    down_name = f"{prefix}mlp.down_proj.weight"

    gate = _linear_chunked(ctx.readers, ctx.weight_map, gate_name, gate_up_in_bf16, high_precision=ctx.capture)
    up = _linear_chunked(ctx.readers, ctx.weight_map, up_name, gate_up_in_bf16, high_precision=ctx.capture)
    down_in_bf16 = (_gelu_pytorch_tanh(gate) * up).astype(ml_dtypes.bfloat16)
    down_out = _linear_chunked(ctx.readers, ctx.weight_map, down_name, down_in_bf16, high_precision=ctx.capture)

    if ctx.capture:
        ctx.captured[f"layers.{ctx.layer_idx}.gate_up_in"] = gate_up_in_bf16
        ctx.captured[f"layers.{ctx.layer_idx}.gate_up_ref"] = np.concatenate((gate, up), axis=1)
        ctx.captured[f"layers.{ctx.layer_idx}.down_in"] = down_in_bf16
        ctx.captured[f"layers.{ctx.layer_idx}.down_ref"] = down_out

    if student_t_inputs is not None:
        st_gate_up_in, st_down_in = student_t_inputs
        st_gate_ref = _linear_chunked(ctx.readers, ctx.weight_map, gate_name, st_gate_up_in, high_precision=True)
        st_up_ref = _linear_chunked(ctx.readers, ctx.weight_map, up_name, st_gate_up_in, high_precision=True)
        st_down_ref = _linear_chunked(ctx.readers, ctx.weight_map, down_name, st_down_in, high_precision=True)
        ctx.captured["student_t_nu3.gate_up_in"] = st_gate_up_in
        ctx.captured["student_t_nu3.gate_up_ref"] = np.concatenate((st_gate_ref, st_up_ref), axis=1)
        ctx.captured["student_t_nu3.down_in"] = st_down_in
        ctx.captured["student_t_nu3.down_ref"] = st_down_ref

    post_ffw_w = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}post_feedforward_layernorm.weight")
    scalar_arr = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}layer_scalar").astype(np.float32)
    if scalar_arr.size != 1:
        raise GoldenError(f"tensor '{prefix}layer_scalar' must have 1 element, got shape {list(scalar_arr.shape)}")
    layer_scalar = np.float32(scalar_arr.reshape(()).item())
    return np.asarray((x + _rms_norm(down_out, post_ffw_w, ctx.cfg.rms_norm_eps)) * layer_scalar, dtype=np.float32)


def _run_layer(  # noqa: PLR0913
    x: np.ndarray,
    cfg: Gemma4TextConfig,
    layer_idx: int,
    geom: _LayerGeometry,
    weight_map: dict[str, Path],
    *,
    capture: bool,
    captured: dict[str, np.ndarray],
    student_t_inputs: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    layer_shards = dict.fromkeys(weight_map[name] for name in _layer_tensor_names(layer_idx, geom))
    with contextlib.ExitStack() as stack:
        readers = {shard: _open_shard(stack, shard) for shard in layer_shards}
        ctx = _LayerContext(
            cfg=cfg,
            layer_idx=layer_idx,
            geom=geom,
            readers=readers,
            weight_map=weight_map,
            capture=capture,
            captured=captured,
        )
        x = _run_attention_block(x, ctx)
        return _run_mlp_block(x, ctx, student_t_inputs=student_t_inputs)


def capture_activations_package(  # noqa: PLR0913
    input_dir: Path,
    output_dir: Path,
    *,
    repo_id: str = DEFAULT_QAT_REPO_ID,
    revision: str = "",
    layers: Sequence[int] | None = None,
    token_ids: Sequence[int] | None = None,
    student_t_seed: int = STUDENT_T_SEED,
) -> dict[str, Any]:
    """Run a streaming CPU Gemma 4 forward pass and package activations + FP64 references."""
    input_root = input_dir.resolve()
    if not input_root.is_dir():
        raise GoldenError(f"input directory does not exist: {input_root}")

    cfg = parse_gemma4_text_config(input_root)
    selected_layers = _select_capture_layers(cfg, layers)
    selected_set = set(selected_layers)
    student_t_layer = max(selected_layers)
    resolved_tokens = _resolve_token_ids(cfg.vocab_size, token_ids)
    weight_map = _load_weight_map(input_root)
    geometries = _validate_checkpoint_tensors(cfg, weight_map)

    embed_scale = float(ml_dtypes.bfloat16(math.sqrt(cfg.hidden_size)))
    embed_rows = _read_embed_rows(weight_map, resolved_tokens, cfg.hidden_size)
    x = np.asarray(embed_rows.astype(np.float32) * np.float32(embed_scale), dtype=np.float32)

    rng = np.random.default_rng(student_t_seed)
    student_t_pair = (
        build_student_t_activation(len(resolved_tokens), cfg.hidden_size, rng=rng),
        build_student_t_activation(len(resolved_tokens), cfg.intermediate_size, rng=rng),
    )

    captured: dict[str, np.ndarray] = {}
    for layer_idx in range(cfg.num_hidden_layers):
        x = _run_layer(
            x,
            cfg,
            layer_idx,
            geometries[layer_idx],
            weight_map,
            capture=layer_idx in selected_set,
            captured=captured,
            student_t_inputs=student_t_pair if layer_idx == student_t_layer else None,
        )

    final_norm_shard = weight_map[FINAL_NORM_TENSOR]
    with contextlib.ExitStack() as stack:
        final_readers = {final_norm_shard: _open_shard(stack, final_norm_shard)}
        final_norm_w = _read_small_tensor(final_readers, weight_map, FINAL_NORM_TENSOR)
    captured["lm_head_in"] = _rms_norm(x, final_norm_w, cfg.rms_norm_eps).astype(ml_dtypes.bfloat16)

    resolved_revision = revision or _default_revision(input_root)
    return write_package(output_dir, captured, repo_id=repo_id, revision=resolved_revision)
