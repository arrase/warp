"""Pure-NumPy Gemma 4 activation capture and clean-room FP64 reference generation."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import ml_dtypes  # Registers NumPy's bfloat16 dtype needed by safetensors.numpy.
import numpy as np
from safetensors import SafetensorError, safe_open

from warp_golden.package import (
    ALLOWED_FLOAT_DTYPES,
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
    load_json_object,
    write_package,
)

if TYPE_CHECKING:
    import torch

_TORCH: Any
try:
    import torch as _torch_mod

    _TORCH = _torch_mod
except ModuleNotFoundError:
    _TORCH = None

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
DEFAULT_FINAL_LOGIT_SOFTCAPPING = 30.0
DEFAULT_MAX_LOGIT_ROWS = 8
MATMUL_ROW_CHUNK = 2048
CUDA_LM_HEAD_VOCAB_CHUNK = 32768
LM_HEAD_TOKEN_CHUNK = 32
ATTN_QUERY_CHUNK = 256
MIN_EVAL_TOKENS = 2
VECTOR_NDIM = 1
MATRIX_NDIM = 2
EXPERT_3D_NDIM = 3
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
GELU_CUBIC_COEFF = 0.044715
SUPPORTED_DEVICES = frozenset({"cpu", "cuda"})

MOE_LAYER_SUFFIXES = (
    "post_feedforward_layernorm_1.weight",
    "pre_feedforward_layernorm_2.weight",
    "post_feedforward_layernorm_2.weight",
    "router.proj.weight",
    "router.scale",
    "router.per_expert_scale",
    "experts.gate_up_proj",
    "experts.down_proj",
)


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
    final_logit_softcapping: float
    enable_moe_block: bool = False
    num_experts: int = 0
    top_k_experts: int = 0
    moe_intermediate_size: int = 0


@dataclass(frozen=True, slots=True)
class SharedKvState:
    """Target last-SWA and last-Global KV tensors in BF16 [n_kv, S, head_dim]."""

    swa_k: np.ndarray
    swa_v: np.ndarray
    full_k: np.ndarray
    full_v: np.ndarray


@dataclass(frozen=True, slots=True)
class TargetForwardResult:
    """Outputs captured from a streaming Gemma 4 target forward pass."""

    embed_out: np.ndarray
    lm_head_in_bf16: np.ndarray
    stage_tensors: dict[str, np.ndarray]
    shared_kv: SharedKvState | None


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

    def __getitem__(self, key: tuple[int | slice, ...]) -> np.ndarray:
        """Read a sliced tensor view."""


class _ShardReader(Protocol):
    def get_slice(self, name: str) -> _TensorSlice:
        """Return lazy tensor slice handle."""

    def get_tensor(self, name: str) -> np.ndarray:
        """Load full tensor into a NumPy array."""


class _PtTensorSlice(Protocol):
    def get_dtype(self) -> str:
        """Return safetensors dtype name."""

    def get_shape(self) -> list[int]:
        """Return tensor shape."""

    def __getitem__(self, key: tuple[int | slice, ...]) -> torch.Tensor:
        """Read a sliced PyTorch tensor view."""


class _PtShardReader(Protocol):
    def get_slice(self, name: str) -> _PtTensorSlice:
        """Return lazy PyTorch tensor slice handle."""

    def get_tensor(self, name: str) -> torch.Tensor:
        """Load full tensor into a PyTorch tensor."""


@dataclass(frozen=True, slots=True)
class _CudaLayerContext:
    cfg: Gemma4TextConfig
    layer_idx: int
    geom: _LayerGeometry
    readers: dict[Path, _PtShardReader]
    weight_map: dict[str, Path]
    rope_cache: tuple[torch.Tensor, torch.Tensor, int]
    capture_router: bool
    captured: dict[str, np.ndarray]
    capture_kv_slot: dict[str, tuple[np.ndarray, np.ndarray]] | None


@dataclass(frozen=True, slots=True)
class _LayerContext:
    cfg: Gemma4TextConfig
    layer_idx: int
    geom: _LayerGeometry
    readers: dict[Path, _ShardReader]
    weight_map: dict[str, Path]
    capture: bool
    captured: dict[str, np.ndarray]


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


def _parse_final_logit_softcapping(text_config: dict[str, Any]) -> float:
    if "final_logit_softcapping" not in text_config:
        return DEFAULT_FINAL_LOGIT_SOFTCAPPING
    raw = text_config["final_logit_softcapping"]
    if raw is None:
        return 0.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw < 0.0:
        raise GoldenError(f"{CONFIG_FILENAME} 'final_logit_softcapping' must be a non-negative finite number or null")
    return float(raw)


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
    raw_config = load_json_object(input_root / CONFIG_FILENAME, "config")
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
    final_logit_softcapping = _parse_final_logit_softcapping(text_config)

    enable_moe_block = text_config.get("enable_moe_block", False)
    if not isinstance(enable_moe_block, bool):
        raise GoldenError(f"{CONFIG_FILENAME} 'enable_moe_block' must be a boolean")
    num_experts = 0
    top_k_experts = 0
    moe_intermediate_size = 0
    if enable_moe_block:
        num_experts = _require_positive_int(text_config, "num_experts")
        top_k_experts = _require_positive_int(text_config, "top_k_experts")
        if top_k_experts > num_experts:
            raise GoldenError(f"{CONFIG_FILENAME} top_k_experts ({top_k_experts}) > num_experts ({num_experts})")
        moe_intermediate_size = _require_positive_int(text_config, "moe_intermediate_size")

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
        final_logit_softcapping=final_logit_softcapping,
        enable_moe_block=enable_moe_block,
        num_experts=num_experts,
        top_k_experts=top_k_experts,
        moe_intermediate_size=moe_intermediate_size,
    )


def _default_revision(input_root: Path) -> str:
    if input_root.parent.name == "snapshots":
        return input_root.name
    return "local"


def _select_capture_layers(cfg: Gemma4TextConfig, layers: Sequence[int] | str | None) -> list[int]:
    if layers == "all":
        return list(range(cfg.num_hidden_layers))
    if isinstance(layers, str):
        raise GoldenError(f"invalid layers selector {layers!r}: expected 'all' or sequence of layer indices")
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
    suffixes = REQUIRED_LAYER_SUFFIXES + (MOE_LAYER_SUFFIXES if cfg.enable_moe_block else ())
    for layer_idx in range(cfg.num_hidden_layers):
        prefix = f"{MODEL_PREFIX}.layers.{layer_idx}."
        for suffix in suffixes:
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
        if dtype_name not in ALLOWED_FLOAT_DTYPES:
            raise GoldenError(f"unsupported dtype '{dtype_name}' for tensor '{EMBED_TOKENS_TENSOR}'")
        shape = list(tensor_slice.get_shape())
        if len(shape) != MATRIX_NDIM or shape[1] != hidden_size or max(token_ids) >= shape[0]:
            raise GoldenError(
                f"tensor '{EMBED_TOKENS_TENSOR}' shape {shape} incompatible with hidden_size={hidden_size} "
                f"and max token id {max(token_ids)}"
            )
        unique_rows = {tid: tensor_slice[tid, :] for tid in dict.fromkeys(token_ids)}
        return np.stack([unique_rows[tid] for tid in token_ids], axis=0)


def _read_small_tensor(readers: dict[Path, _ShardReader], weight_map: dict[str, Path], name: str) -> np.ndarray:
    reader = readers[weight_map[name]]
    tensor_slice = reader.get_slice(name)
    dtype_name = tensor_slice.get_dtype()
    if dtype_name not in ALLOWED_FLOAT_DTYPES:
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
    if dtype_name not in ALLOWED_FLOAT_DTYPES:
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

    q_g = np.transpose(q, (1, 0, 2)).reshape(num_kv_heads, group_size, seq_len, head_dim)
    k_g = np.transpose(k, (1, 0, 2))[:, None, :, :]
    v_g = np.transpose(v, (1, 0, 2))[:, None, :, :]

    ctx_g = np.empty_like(q_g, dtype=np.float32)
    for q_start in range(0, seq_len, ATTN_QUERY_CHUNK):
        q_end = min(q_start + ATTN_QUERY_CHUNK, seq_len)
        k_start = 0 if sliding_window is None else max(0, q_start - sliding_window + 1)

        # Gemma 4 uses QK-norm with attn_scale = 1.0 and no attention logit softcapping.
        scores = np.matmul(
            q_g[:, :, q_start:q_end, :],
            np.swapaxes(k_g[:, :, k_start:q_end, :], -1, -2),
        )
        row_idx = np.arange(q_start, q_end)[:, None]
        col_idx = np.arange(k_start, q_end)[None, :]
        mask = col_idx <= row_idx
        if sliding_window is not None:
            mask &= (row_idx - col_idx) < sliding_window
        scores = np.where(mask[None, None, :, :], scores, np.float32(-np.inf))

        max_scores = np.max(scores, axis=-1, keepdims=True)
        scores -= max_scores
        np.exp(scores, out=scores)
        scores /= np.sum(scores, axis=-1, keepdims=True)
        ctx_g[:, :, q_start:q_end, :] = np.matmul(scores, v_g[:, :, k_start:q_end, :])

    ctx = ctx_g.reshape(num_heads, seq_len, head_dim)
    return np.asarray(np.transpose(ctx, (1, 0, 2)).reshape(seq_len, num_heads * head_dim), dtype=np.float32)


def apply_logit_softcap_f32(logits: np.ndarray, cap: float) -> np.ndarray:
    """Apply Gemma 4 final logit softcapping cap * tanh(logits / cap) returning FP32."""
    if isinstance(cap, bool) or not math.isfinite(cap) or cap < 0.0:
        raise GoldenError(f"logit softcap must be a non-negative finite number, got {cap!r}")
    logits_f32 = np.asarray(logits, dtype=np.float32)
    if not bool(np.isfinite(logits_f32).all()):
        raise GoldenError("apply_logit_softcap_f32 input contains non-finite values (NaN or Inf)")
    if cap <= 0.0:
        return np.array(logits_f32, dtype=np.float32, copy=True)
    scaled = logits_f32.astype(np.float64) / float(cap)
    return np.asarray(float(cap) * np.tanh(scaled), dtype=np.float32)


def compute_ref_logprobs_and_top1(
    logits_f32: np.ndarray,
    target_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact stable FP64 target log-probs, greedy top-1 IDs, and PPL."""
    logits = np.asarray(logits_f32, dtype=np.float32)
    if logits.ndim != MATRIX_NDIM or logits.shape[0] == 0 or logits.shape[1] == 0:
        raise GoldenError(f"logits_f32 must be a non-empty 2D array [N, V], got shape {list(logits.shape)}")
    if not bool(np.isfinite(logits).all()):
        raise GoldenError("logits_f32 contains non-finite values (NaN or Inf)")

    targets = np.asarray(target_ids)
    if targets.ndim != VECTOR_NDIM or not np.issubdtype(targets.dtype, np.integer):
        raise GoldenError(
            f"target_ids must be a 1D integer array, got shape {list(targets.shape)} dtype {targets.dtype}"
        )
    if targets.shape[0] != logits.shape[0]:
        raise GoldenError(f"target_ids length {targets.shape[0]} does not match logits row count {logits.shape[0]}")

    vocab_size = int(logits.shape[1])
    if int(np.min(targets)) < 0 or int(np.max(targets)) >= vocab_size:
        raise GoldenError(f"target_ids contains values outside [0, {vocab_size})")

    logits_f64 = logits.astype(np.float64)
    row_max = np.max(logits_f64, axis=-1, keepdims=True)
    log_z = np.log(np.sum(np.exp(logits_f64 - row_max), axis=-1))
    row_idx = np.arange(logits_f64.shape[0])
    target_logprobs_f64 = (logits_f64[row_idx, targets] - row_max[:, 0]) - log_z

    mean_nll = float(-np.mean(target_logprobs_f64))
    try:
        ref_ppl = float(math.exp(mean_nll))
    except OverflowError as exc:
        raise GoldenError("computed reference perplexity overflowed") from exc
    if not math.isfinite(ref_ppl):
        raise GoldenError("computed reference perplexity is non-finite")

    top1_ids = np.argmax(logits, axis=-1).astype(np.int32)
    return target_logprobs_f64.astype(np.float32), top1_ids, ref_ppl


def build_eval_token_sequence(
    base_tokens: Sequence[int],
    *,
    min_tokens: int | None = None,
) -> tuple[int, ...]:
    """Deterministically extend a prompt to at least min_tokens without duplicating leading <bos>."""
    tokens = tuple(base_tokens)
    if not tokens:
        raise GoldenError("token_ids must not be empty")
    if min_tokens is None:
        return tokens
    if type(min_tokens) is not int or min_tokens < MIN_EVAL_TOKENS:
        raise GoldenError(f"min_tokens must be an integer >= {MIN_EVAL_TOKENS}")
    if len(tokens) >= min_tokens:
        return tokens
    body = tokens[1:] if len(tokens) > 1 else tokens
    out = list(tokens)
    while len(out) < min_tokens:
        out.extend(body[: min_tokens - len(out)])
    return tuple(out)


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


def _layer_tensor_names(cfg: Gemma4TextConfig, layer_idx: int, geom: _LayerGeometry) -> list[str]:
    prefix = f"{MODEL_PREFIX}.layers.{layer_idx}."
    suffixes = REQUIRED_LAYER_SUFFIXES + (MOE_LAYER_SUFFIXES if cfg.enable_moe_block else ())
    names = [f"{prefix}{suffix}" for suffix in suffixes]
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


def _run_attention_block(
    x: np.ndarray,
    ctx: _LayerContext,
    *,
    capture_kv_slot: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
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

    if capture_kv_slot is not None:
        kv_key = "full" if ctx.geom.is_full else "swa"
        capture_kv_slot[kv_key] = (
            np.ascontiguousarray(np.transpose(k, (1, 0, 2)), dtype=ml_dtypes.bfloat16),
            np.ascontiguousarray(np.transpose(v, (1, 0, 2)), dtype=ml_dtypes.bfloat16),
        )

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


def _read_layer_scalar(ctx: _LayerContext, prefix: str) -> np.float32:
    scalar_arr = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}layer_scalar").astype(np.float32)
    if scalar_arr.size != 1:
        raise GoldenError(f"tensor '{prefix}layer_scalar' must have 1 element, got shape {list(scalar_arr.shape)}")
    return np.float32(scalar_arr.reshape(()).item())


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
    layer_scalar = _read_layer_scalar(ctx, prefix)
    return np.asarray((x + _rms_norm(down_out, post_ffw_w, ctx.cfg.rms_norm_eps)) * layer_scalar, dtype=np.float32)


def _router_topk_numpy(
    router_logits: np.ndarray,
    per_expert_scale: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    shifted = router_logits - np.max(router_logits, axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    order = np.argsort(-probs, axis=-1, kind="stable")[:, :top_k]
    topk_idx = order.astype(np.int32)
    row_idx = np.arange(probs.shape[0])[:, None]
    topk_probs = probs[row_idx, topk_idx]
    topk_weights = topk_probs / np.sum(topk_probs, axis=-1, keepdims=True)
    topk_weights = topk_weights * per_expert_scale.astype(np.float32)[topk_idx]
    return topk_idx, np.asarray(topk_weights, dtype=np.float32)


def _validate_expert_3d_slice(
    tensor_slice: _TensorSlice | _PtTensorSlice,
    name: str,
    expected_shape: tuple[int, int, int],
) -> None:
    dtype_name = tensor_slice.get_dtype()
    if dtype_name not in ALLOWED_FLOAT_DTYPES:
        raise GoldenError(f"unsupported dtype '{dtype_name}' for tensor '{name}'")
    shape = list(tensor_slice.get_shape())
    if len(shape) != EXPERT_3D_NDIM or tuple(shape) != expected_shape:
        raise GoldenError(f"tensor '{name}' shape {shape} incompatible with expected {list(expected_shape)}")


def _run_moe_ffn_block(
    x: np.ndarray,
    ctx: _LayerContext,
    *,
    capture_router: bool,
) -> np.ndarray:
    cfg = ctx.cfg
    prefix = f"{MODEL_PREFIX}.layers.{ctx.layer_idx}."

    # 1) Dense FFN branch.
    pre_ffw_w = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}pre_feedforward_layernorm.weight")
    dense_in_bf16 = _rms_norm(x, pre_ffw_w, cfg.rms_norm_eps).astype(ml_dtypes.bfloat16)
    gate = _linear_chunked(
        ctx.readers, ctx.weight_map, f"{prefix}mlp.gate_proj.weight", dense_in_bf16, high_precision=False
    )
    up = _linear_chunked(
        ctx.readers, ctx.weight_map, f"{prefix}mlp.up_proj.weight", dense_in_bf16, high_precision=False
    )
    dense_down_in_bf16 = (_gelu_pytorch_tanh(gate) * up).astype(ml_dtypes.bfloat16)
    dense_out = _linear_chunked(
        ctx.readers, ctx.weight_map, f"{prefix}mlp.down_proj.weight", dense_down_in_bf16, high_precision=False
    )
    post_ffw_1_w = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}post_feedforward_layernorm_1.weight")
    h1 = _rms_norm(dense_out, post_ffw_1_w, cfg.rms_norm_eps)

    # 2) Router over raw post-attention residual x (PreNormScaledSoftmax).
    router_scale = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}router.scale").astype(np.float32)
    per_expert_scale = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}router.per_expert_scale")
    r_in_bf16 = (_rms_norm(x, None, cfg.rms_norm_eps) * router_scale * np.float32(cfg.hidden_size**-0.5)).astype(
        ml_dtypes.bfloat16
    )
    router_logits = _linear_chunked(
        ctx.readers, ctx.weight_map, f"{prefix}router.proj.weight", r_in_bf16, high_precision=False
    )
    topk_idx, topk_weights = _router_topk_numpy(router_logits, per_expert_scale, cfg.top_k_experts)
    if capture_router:
        ctx.captured[f"layers.{ctx.layer_idx}.router_logits"] = router_logits.copy()
        ctx.captured[f"layers.{ctx.layer_idx}.router_topk_indices"] = topk_idx.copy()
        ctx.captured[f"layers.{ctx.layer_idx}.router_topk_weights"] = topk_weights.copy()

    # 3) MoE experts branch (lazy per-expert slicing from safetensors).
    pre_ffw_2_w = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}pre_feedforward_layernorm_2.weight")
    moe_in_f32 = _rms_norm(x, pre_ffw_2_w, cfg.rms_norm_eps).astype(ml_dtypes.bfloat16).astype(np.float32)

    gu_name = f"{prefix}experts.gate_up_proj"
    dn_name = f"{prefix}experts.down_proj"
    gu_slice = ctx.readers[ctx.weight_map[gu_name]].get_slice(gu_name)
    dn_slice = ctx.readers[ctx.weight_map[dn_name]].get_slice(dn_name)
    _validate_expert_3d_slice(gu_slice, gu_name, (cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size))
    _validate_expert_3d_slice(dn_slice, dn_name, (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size))

    moe_acc = np.zeros_like(x, dtype=np.float32)
    inter = cfg.moe_intermediate_size
    for expert_id in np.unique(topk_idx).tolist():
        tok_i, slot_i = np.nonzero(topk_idx == expert_id)
        gu_w = gu_slice[expert_id, :, :].astype(np.float32)
        dn_w = dn_slice[expert_id, :, :].astype(np.float32)
        gu_out = np.matmul(moe_in_f32[tok_i], gu_w.T)
        act_bf16 = (_gelu_pytorch_tanh(gu_out[:, :inter]) * gu_out[:, inter:]).astype(ml_dtypes.bfloat16)
        down_e = np.matmul(act_bf16.astype(np.float32), dn_w.T)
        np.add.at(moe_acc, tok_i, down_e * topk_weights[tok_i, slot_i, None])

    post_ffw_2_w = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}post_feedforward_layernorm_2.weight")
    h2 = _rms_norm(moe_acc, post_ffw_2_w, cfg.rms_norm_eps)

    post_ffw_w = _read_small_tensor(ctx.readers, ctx.weight_map, f"{prefix}post_feedforward_layernorm.weight")
    layer_scalar = _read_layer_scalar(ctx, prefix)
    return np.asarray((x + _rms_norm(h1 + h2, post_ffw_w, cfg.rms_norm_eps)) * layer_scalar, dtype=np.float32)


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
    capture_router: bool = False,
    capture_kv_slot: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    layer_shards = dict.fromkeys(weight_map[name] for name in _layer_tensor_names(cfg, layer_idx, geom))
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
        x = _run_attention_block(x, ctx, capture_kv_slot=capture_kv_slot)
        if cfg.enable_moe_block:
            return _run_moe_ffn_block(x, ctx, capture_router=capture_router)
        return _run_mlp_block(x, ctx, student_t_inputs=student_t_inputs)


def _validate_device(device: str) -> str:
    if device not in SUPPORTED_DEVICES:
        raise GoldenError(f"unsupported device '{device}': expected one of {sorted(SUPPORTED_DEVICES)}")
    return device


def _require_cuda_torch() -> None:
    if _TORCH is None:
        raise GoldenError("torch (warp-golden[hf]) is required for --device cuda")
    if not _TORCH.cuda.is_available():
        raise GoldenError("CUDA device requested (--device cuda) but torch.cuda.is_available() is False")


def _open_shard_pt(stack: contextlib.ExitStack, shard_path: Path) -> _PtShardReader:
    if not shard_path.is_file():
        raise GoldenError(f"missing safetensors shard: {shard_path}")
    try:
        reader: _PtShardReader = stack.enter_context(safe_open(str(shard_path), framework="pt", device="cpu"))
    except SafetensorError as exc:
        raise GoldenError(f"invalid safetensors file '{shard_path.name}': {exc}") from exc
    return reader


def _rms_norm_cuda(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    x_f32 = x.float()
    inv_rms = _TORCH.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    out: torch.Tensor = x_f32 * inv_rms
    if weight is not None:
        out = out * weight.float()
    return out


def _build_rope_tables_cuda(
    seq_len: int,
    head_dim: int,
    *,
    rope_theta: float,
    partial_rotary_factor: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    half_dim = head_dim // 2
    rot_pairs = round(half_dim * partial_rotary_factor)
    if rot_pairs <= 0:
        empty: torch.Tensor = _TORCH.empty((seq_len, 0), device=device, dtype=_TORCH.float32)
        return empty, empty, 0
    positions = _TORCH.arange(seq_len, device=device, dtype=_TORCH.float64)
    freq_idx = _TORCH.arange(rot_pairs, device=device, dtype=_TORCH.float64)
    inv_freq = rope_theta ** (-2.0 * freq_idx / float(head_dim))
    angles = positions[:, None] * inv_freq[None, :]
    cos: torch.Tensor = _TORCH.cos(angles).float()[:, None, :]
    sin: torch.Tensor = _TORCH.sin(angles).float()[:, None, :]
    return cos, sin, rot_pairs


def _apply_rope_cuda(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_pairs: int) -> torch.Tensor:
    if rot_pairs <= 0:
        return x
    half_dim = x.shape[-1] // 2
    out = x.clone()
    x1 = out[:, :, :rot_pairs].clone()
    x2 = out[:, :, half_dim : half_dim + rot_pairs].clone()
    out[:, :, :rot_pairs] = x1 * cos - x2 * sin
    out[:, :, half_dim : half_dim + rot_pairs] = x2 * cos + x1 * sin
    return out


def _attention_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sliding_window: int | None,
) -> torch.Tensor:
    seq_len, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_heads // num_kv_heads

    q_h = q.transpose(0, 1).contiguous()
    k_h = k.transpose(0, 1).repeat_interleave(group_size, dim=0).contiguous()
    v_h = v.transpose(0, 1).repeat_interleave(group_size, dim=0).contiguous()

    ctx_h: torch.Tensor = _TORCH.empty_like(q_h)
    device = q.device
    for q_start in range(0, seq_len, ATTN_QUERY_CHUNK):
        q_end = min(q_start + ATTN_QUERY_CHUNK, seq_len)
        k_start = 0 if sliding_window is None else max(0, q_start - sliding_window + 1)
        scores = _TORCH.matmul(q_h[:, q_start:q_end, :], k_h[:, k_start:q_end, :].transpose(-1, -2))
        row_idx = _TORCH.arange(q_start, q_end, device=device)[:, None]
        col_idx = _TORCH.arange(k_start, q_end, device=device)[None, :]
        mask = col_idx <= row_idx
        if sliding_window is not None:
            mask = mask & ((row_idx - col_idx) < sliding_window)
        scores.masked_fill_(~mask[None, :, :], float("-inf"))
        probs = _TORCH.softmax(scores, dim=-1)
        ctx_h[:, q_start:q_end, :] = _TORCH.matmul(probs, v_h[:, k_start:q_end, :])

    return ctx_h.transpose(0, 1).reshape(seq_len, num_heads * head_dim)


def _tensor_to_bf16_numpy(tensor: torch.Tensor) -> np.ndarray:
    raw_u16 = tensor.to(_TORCH.bfloat16).contiguous().cpu().view(_TORCH.uint16).numpy()
    return np.ascontiguousarray(raw_u16.view(ml_dtypes.bfloat16))


def _load_pt_tensor(
    readers: dict[Path, _PtShardReader],
    weight_map: dict[str, Path],
    name: str,
    device: torch.device,
) -> torch.Tensor:
    reader = readers[weight_map[name]]
    tensor_slice = reader.get_slice(name)
    dtype_name = tensor_slice.get_dtype()
    if dtype_name not in ALLOWED_FLOAT_DTYPES:
        raise GoldenError(f"unsupported dtype '{dtype_name}' for tensor '{name}'")
    return reader.get_tensor(name).to(device)


def _run_attention_cuda(x: torch.Tensor, ctx: _CudaLayerContext) -> torch.Tensor:
    device = x.device
    cfg = ctx.cfg
    geom = ctx.geom
    prefix = f"{MODEL_PREFIX}.layers.{ctx.layer_idx}."
    seq_len = int(x.shape[0])

    in_norm_w = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}input_layernorm.weight", device)
    qkv_in = _rms_norm_cuda(x, in_norm_w, cfg.rms_norm_eps).to(_TORCH.bfloat16).float()

    q_name = f"{prefix}self_attn.q_proj.weight"
    k_name = f"{prefix}self_attn.k_proj.weight"
    v_name = f"{prefix}self_attn.v_proj.weight"
    wq = _load_pt_tensor(ctx.readers, ctx.weight_map, q_name, device).float()
    wk = _load_pt_tensor(ctx.readers, ctx.weight_map, k_name, device).float()
    q_proj = _TORCH.nn.functional.linear(qkv_in, wq)
    k_proj = _TORCH.nn.functional.linear(qkv_in, wk)
    del wq, wk
    if geom.k_eq_v:
        v_proj = k_proj
    else:
        wv = _load_pt_tensor(ctx.readers, ctx.weight_map, v_name, device).float()
        v_proj = _TORCH.nn.functional.linear(qkv_in, wv)
        del wv

    expected_q = cfg.num_attention_heads * geom.head_dim
    expected_kv = geom.num_kv_heads * geom.head_dim
    if int(q_proj.shape[1]) != expected_q:
        raise GoldenError(f"tensor '{q_name}' output width {int(q_proj.shape[1])} != {expected_q}")
    if int(k_proj.shape[1]) != expected_kv:
        raise GoldenError(f"tensor '{k_name}' output width {int(k_proj.shape[1])} != {expected_kv}")
    if int(v_proj.shape[1]) != expected_kv:
        raise GoldenError(f"tensor '{v_name}' output width {int(v_proj.shape[1])} != {expected_kv}")

    q_norm_w = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}self_attn.q_norm.weight", device)
    k_norm_w = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}self_attn.k_norm.weight", device)
    q_views = q_proj.view(seq_len, cfg.num_attention_heads, geom.head_dim)
    k_views = k_proj.view(seq_len, geom.num_kv_heads, geom.head_dim)
    v_views = v_proj.view(seq_len, geom.num_kv_heads, geom.head_dim)
    q = _rms_norm_cuda(q_views, q_norm_w, cfg.rms_norm_eps)
    k = _rms_norm_cuda(k_views, k_norm_w, cfg.rms_norm_eps)
    v = _rms_norm_cuda(v_views, None, cfg.rms_norm_eps)

    cos, sin, rot_pairs = ctx.rope_cache
    q = _apply_rope_cuda(q, cos, sin, rot_pairs)
    k = _apply_rope_cuda(k, cos, sin, rot_pairs)

    if ctx.capture_kv_slot is not None:
        kv_key = "full" if geom.is_full else "swa"
        ctx.capture_kv_slot[kv_key] = (
            _tensor_to_bf16_numpy(k.transpose(0, 1)),
            _tensor_to_bf16_numpy(v.transpose(0, 1)),
        )

    attn_out = _attention_cuda(q, k, v, sliding_window=geom.sliding_window)
    o_in = attn_out.to(_TORCH.bfloat16).float()
    wo = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}self_attn.o_proj.weight", device).float()
    o_out = _TORCH.nn.functional.linear(o_in, wo)
    del wo
    post_attn_w = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}post_attention_layernorm.weight", device)
    return x + _rms_norm_cuda(o_out, post_attn_w, cfg.rms_norm_eps)


def _run_dense_mlp_cuda(x: torch.Tensor, ctx: _CudaLayerContext) -> torch.Tensor:
    device = x.device
    prefix = f"{MODEL_PREFIX}.layers.{ctx.layer_idx}."
    pre_ffw_w = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}pre_feedforward_layernorm.weight", device)
    mlp_in = _rms_norm_cuda(x, pre_ffw_w, ctx.cfg.rms_norm_eps).to(_TORCH.bfloat16).float()
    wg = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}mlp.gate_proj.weight", device).float()
    wu = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}mlp.up_proj.weight", device).float()
    gate = _TORCH.nn.functional.linear(mlp_in, wg)
    up = _TORCH.nn.functional.linear(mlp_in, wu)
    del wg, wu
    down_in = (_TORCH.nn.functional.gelu(gate, approximate="tanh") * up).to(_TORCH.bfloat16).float()
    wd = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}mlp.down_proj.weight", device).float()
    down_out: torch.Tensor = _TORCH.nn.functional.linear(down_in, wd)
    del wd
    return down_out


def _run_moe_ffn_cuda(x: torch.Tensor, ctx: _CudaLayerContext) -> torch.Tensor:
    device = x.device
    cfg = ctx.cfg
    prefix = f"{MODEL_PREFIX}.layers.{ctx.layer_idx}."

    dense_out = _run_dense_mlp_cuda(x, ctx)
    post_ffw_1_w = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}post_feedforward_layernorm_1.weight", device)
    h1 = _rms_norm_cuda(dense_out, post_ffw_1_w, cfg.rms_norm_eps)

    router_scale = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}router.scale", device).float()
    per_expert_scale = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}router.per_expert_scale", device).float()
    r_in = (_rms_norm_cuda(x, None, cfg.rms_norm_eps) * router_scale * (cfg.hidden_size**-0.5)).to(_TORCH.bfloat16)
    r_proj = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}router.proj.weight", device).float()
    router_logits = _TORCH.nn.functional.linear(r_in.float(), r_proj)
    del r_proj

    router_logits_np = router_logits.cpu().numpy().astype(np.float32, copy=False)
    pe_scale_np = per_expert_scale.cpu().numpy()
    topk_idx_np, topk_weights_np = _router_topk_numpy(router_logits_np, pe_scale_np, cfg.top_k_experts)
    if ctx.capture_router:
        ctx.captured[f"layers.{ctx.layer_idx}.router_logits"] = router_logits_np.copy()
        ctx.captured[f"layers.{ctx.layer_idx}.router_topk_indices"] = topk_idx_np.copy()
        ctx.captured[f"layers.{ctx.layer_idx}.router_topk_weights"] = topk_weights_np.copy()

    pre_ffw_2_w = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}pre_feedforward_layernorm_2.weight", device)
    moe_in = _rms_norm_cuda(x, pre_ffw_2_w, cfg.rms_norm_eps).to(_TORCH.bfloat16).float()

    gu_name = f"{prefix}experts.gate_up_proj"
    dn_name = f"{prefix}experts.down_proj"
    gu_slice = ctx.readers[ctx.weight_map[gu_name]].get_slice(gu_name)
    dn_slice = ctx.readers[ctx.weight_map[dn_name]].get_slice(dn_name)
    _validate_expert_3d_slice(gu_slice, gu_name, (cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size))
    _validate_expert_3d_slice(dn_slice, dn_name, (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size))

    moe_acc: torch.Tensor = _TORCH.zeros_like(x)
    topk_idx_t = _TORCH.from_numpy(topk_idx_np).to(device)
    topk_w_t = _TORCH.from_numpy(topk_weights_np).to(device)
    inter = cfg.moe_intermediate_size
    for expert_id in np.unique(topk_idx_np).tolist():
        tok_i, slot_i = _TORCH.where(topk_idx_t == expert_id)
        gu_w = gu_slice[expert_id, :, :].to(device).float()
        dn_w = dn_slice[expert_id, :, :].to(device).float()
        gu_out = _TORCH.nn.functional.linear(moe_in[tok_i], gu_w)
        act = (_TORCH.nn.functional.gelu(gu_out[:, :inter], approximate="tanh") * gu_out[:, inter:]).to(_TORCH.bfloat16)
        down_e = _TORCH.nn.functional.linear(act.float(), dn_w)
        moe_acc.index_add_(0, tok_i, down_e * topk_w_t[tok_i, slot_i, None])
        del gu_w, dn_w

    post_ffw_2_w = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}post_feedforward_layernorm_2.weight", device)
    h2 = _rms_norm_cuda(moe_acc, post_ffw_2_w, cfg.rms_norm_eps)
    post_ffw_w = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}post_feedforward_layernorm.weight", device)
    layer_scalar = _load_pt_tensor(ctx.readers, ctx.weight_map, f"{prefix}layer_scalar", device).float().reshape(())
    return (x + _rms_norm_cuda(h1 + h2, post_ffw_w, cfg.rms_norm_eps)) * layer_scalar


def _run_layer_cuda(  # noqa: PLR0913
    x: torch.Tensor,
    cfg: Gemma4TextConfig,
    layer_idx: int,
    geom: _LayerGeometry,
    *,
    weight_map: dict[str, Path],
    rope_cache: tuple[torch.Tensor, torch.Tensor, int],
    capture_router: bool,
    captured: dict[str, np.ndarray],
    capture_kv_slot: dict[str, tuple[np.ndarray, np.ndarray]] | None,
) -> torch.Tensor:
    layer_shards = dict.fromkeys(weight_map[name] for name in _layer_tensor_names(cfg, layer_idx, geom))
    with contextlib.ExitStack() as stack:
        readers = {shard: _open_shard_pt(stack, shard) for shard in layer_shards}
        ctx = _CudaLayerContext(
            cfg=cfg,
            layer_idx=layer_idx,
            geom=geom,
            readers=readers,
            weight_map=weight_map,
            rope_cache=rope_cache,
            capture_router=capture_router,
            captured=captured,
            capture_kv_slot=capture_kv_slot,
        )
        x = _run_attention_cuda(x, ctx)
        if cfg.enable_moe_block:
            return _run_moe_ffn_cuda(x, ctx)
        prefix = f"{MODEL_PREFIX}.layers.{layer_idx}."
        down_out = _run_dense_mlp_cuda(x, ctx)
        post_ffw_w = _load_pt_tensor(readers, weight_map, f"{prefix}post_feedforward_layernorm.weight", x.device)
        layer_scalar = _load_pt_tensor(readers, weight_map, f"{prefix}layer_scalar", x.device).float().reshape(())
        return (x + _rms_norm_cuda(down_out, post_ffw_w, cfg.rms_norm_eps)) * layer_scalar


def _find_last_kv_layers(geometries: Sequence[_LayerGeometry]) -> tuple[int, int]:
    last_swa = max((idx for idx, geom in enumerate(geometries) if not geom.is_full), default=-1)
    last_full = max((idx for idx, geom in enumerate(geometries) if geom.is_full), default=-1)
    if last_swa < 0 or last_full < 0:
        raise GoldenError("capture_shared_kv requires both sliding_attention and full_attention layers")
    return last_swa, last_full


def _run_target_forward_cpu(  # noqa: PLR0913
    cfg: Gemma4TextConfig,
    geometries: Sequence[_LayerGeometry],
    weight_map: dict[str, Path],
    resolved_tokens: tuple[int, ...],
    *,
    selected_set: set[int],
    capture_stage_traces: bool,
    capture_shared_kv: bool,
) -> TargetForwardResult:
    embed_scale = float(ml_dtypes.bfloat16(math.sqrt(cfg.hidden_size)))
    embed_rows = _read_embed_rows(weight_map, resolved_tokens, cfg.hidden_size)
    x = np.asarray(embed_rows.astype(np.float32) * np.float32(embed_scale), dtype=np.float32)
    embed_out = x.copy()

    stage_tensors: dict[str, np.ndarray] = {}
    kv_slots: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    last_swa, last_full = _find_last_kv_layers(geometries) if capture_shared_kv else (-1, -1)

    for layer_idx in range(cfg.num_hidden_layers):
        want_kv = capture_shared_kv and layer_idx in (last_swa, last_full)
        x = _run_layer(
            x,
            cfg,
            layer_idx,
            geometries[layer_idx],
            weight_map,
            capture=False,
            captured=stage_tensors,
            student_t_inputs=None,
            capture_router=capture_stage_traces and cfg.enable_moe_block and layer_idx in selected_set,
            capture_kv_slot=kv_slots if want_kv else None,
        )
        if capture_stage_traces and layer_idx in selected_set:
            stage_tensors[f"layers.{layer_idx}.out"] = x.copy()

    final_norm_shard = weight_map[FINAL_NORM_TENSOR]
    with contextlib.ExitStack() as stack:
        final_readers = {final_norm_shard: _open_shard(stack, final_norm_shard)}
        final_norm_w = _read_small_tensor(final_readers, weight_map, FINAL_NORM_TENSOR)
    lm_head_in_bf16 = _rms_norm(x, final_norm_w, cfg.rms_norm_eps).astype(ml_dtypes.bfloat16)

    shared_kv = (
        SharedKvState(
            swa_k=kv_slots["swa"][0],
            swa_v=kv_slots["swa"][1],
            full_k=kv_slots["full"][0],
            full_v=kv_slots["full"][1],
        )
        if capture_shared_kv
        else None
    )
    return TargetForwardResult(
        embed_out=embed_out,
        lm_head_in_bf16=lm_head_in_bf16,
        stage_tensors=stage_tensors,
        shared_kv=shared_kv,
    )


def _run_target_forward_cuda(  # noqa: PLR0913
    cfg: Gemma4TextConfig,
    geometries: Sequence[_LayerGeometry],
    weight_map: dict[str, Path],
    resolved_tokens: tuple[int, ...],
    *,
    selected_set: set[int],
    capture_stage_traces: bool,
    capture_shared_kv: bool,
) -> TargetForwardResult:
    _require_cuda_torch()
    device = _TORCH.device("cuda")
    prev_tf32 = bool(_TORCH.backends.cuda.matmul.allow_tf32)
    _TORCH.backends.cuda.matmul.allow_tf32 = False

    try:
        with _TORCH.inference_mode():
            embed_scale = float(ml_dtypes.bfloat16(math.sqrt(cfg.hidden_size)))
            embed_rows = _read_embed_rows(weight_map, resolved_tokens, cfg.hidden_size)
            embed_out = np.asarray(embed_rows.astype(np.float32) * np.float32(embed_scale), dtype=np.float32)
            x: torch.Tensor = _TORCH.from_numpy(embed_out).to(device)

            seq_len = len(resolved_tokens)
            rope_swa = _build_rope_tables_cuda(
                seq_len,
                cfg.head_dim,
                rope_theta=cfg.sliding_rope_theta,
                partial_rotary_factor=cfg.sliding_partial_rotary_factor,
                device=device,
            )
            rope_full = _build_rope_tables_cuda(
                seq_len,
                cfg.global_head_dim,
                rope_theta=cfg.full_rope_theta,
                partial_rotary_factor=cfg.full_partial_rotary_factor,
                device=device,
            )

            stage_tensors: dict[str, np.ndarray] = {}
            kv_slots: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            last_swa, last_full = _find_last_kv_layers(geometries) if capture_shared_kv else (-1, -1)

            for layer_idx in range(cfg.num_hidden_layers):
                geom = geometries[layer_idx]
                want_kv = capture_shared_kv and layer_idx in (last_swa, last_full)
                x = _run_layer_cuda(
                    x,
                    cfg,
                    layer_idx,
                    geom,
                    weight_map=weight_map,
                    rope_cache=rope_full if geom.is_full else rope_swa,
                    capture_router=capture_stage_traces and cfg.enable_moe_block and layer_idx in selected_set,
                    captured=stage_tensors,
                    capture_kv_slot=kv_slots if want_kv else None,
                )
                if capture_stage_traces and layer_idx in selected_set:
                    stage_tensors[f"layers.{layer_idx}.out"] = x.cpu().numpy().astype(np.float32, copy=False)

            final_norm_shard = weight_map[FINAL_NORM_TENSOR]
            with contextlib.ExitStack() as stack:
                final_readers = {final_norm_shard: _open_shard_pt(stack, final_norm_shard)}
                final_norm_w = _load_pt_tensor(final_readers, weight_map, FINAL_NORM_TENSOR, device)
            lm_head_in_bf16 = _tensor_to_bf16_numpy(_rms_norm_cuda(x, final_norm_w, cfg.rms_norm_eps))
    finally:
        _TORCH.backends.cuda.matmul.allow_tf32 = prev_tf32
        _TORCH.cuda.empty_cache()

    shared_kv = (
        SharedKvState(
            swa_k=kv_slots["swa"][0],
            swa_v=kv_slots["swa"][1],
            full_k=kv_slots["full"][0],
            full_v=kv_slots["full"][1],
        )
        if capture_shared_kv
        else None
    )
    return TargetForwardResult(
        embed_out=embed_out,
        lm_head_in_bf16=lm_head_in_bf16,
        stage_tensors=stage_tensors,
        shared_kv=shared_kv,
    )


def run_gemma4_target_forward(  # noqa: PLR0913
    input_root: Path,
    cfg: Gemma4TextConfig,
    weight_map: dict[str, Path],
    resolved_tokens: tuple[int, ...],
    *,
    selected_layers: Sequence[int] = (),
    capture_stage_traces: bool = False,
    capture_shared_kv: bool = False,
    device: str = "cpu",
) -> TargetForwardResult:
    """Execute a streaming Gemma 4 target forward pass on CPU (NumPy) or CUDA (PyTorch)."""
    resolved_device = _validate_device(device)
    if not input_root.is_dir():
        raise GoldenError(f"input directory does not exist: {input_root}")
    geometries = _validate_checkpoint_tensors(cfg, weight_map)
    selected_set = set(selected_layers)
    if resolved_device == "cuda":
        return _run_target_forward_cuda(
            cfg,
            geometries,
            weight_map,
            resolved_tokens,
            selected_set=selected_set,
            capture_stage_traces=capture_stage_traces,
            capture_shared_kv=capture_shared_kv,
        )
    return _run_target_forward_cpu(
        cfg,
        geometries,
        weight_map,
        resolved_tokens,
        selected_set=selected_set,
        capture_stage_traces=capture_stage_traces,
        capture_shared_kv=capture_shared_kv,
    )


def _resolve_gemma4_shard_file(input_root: Path, rel_name: str) -> Path:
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
    if input_root.parent.name == "snapshots":
        for blobs_dir in (input_root.parent.parent / "blobs", input_root.parent.parent.parent / "blobs"):
            if blobs_dir.is_dir() and resolved.is_relative_to(blobs_dir.resolve()):
                return resolved
    raise GoldenError(f"file path {rel_name!r} escapes weight_map directory")


def load_gemma4_weight_map(input_root: Path) -> dict[str, Path]:
    """Load safetensors weight_map supporting both repo-local and shared HF hub/blobs symlinks."""
    index_path = input_root / INDEX_SAFETENSORS_FILENAME
    if index_path.is_file():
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
                shard_path = _resolve_gemma4_shard_file(input_root, rel_shard)
                resolved_shards[rel_shard] = shard_path
            weight_map[tensor_name] = shard_path
        return weight_map

    single_path = input_root / SINGLE_SAFETENSORS_FILENAME
    if single_path.is_file():
        try:
            with safe_open(str(single_path), framework="numpy") as reader:
                return dict.fromkeys(reader.keys(), single_path)
        except SafetensorError as exc:
            raise GoldenError(f"invalid safetensors file '{single_path.name}': {exc}") from exc
    raise GoldenError(f"missing {SINGLE_SAFETENSORS_FILENAME} or {INDEX_SAFETENSORS_FILENAME} in {input_root}")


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
    weight_map = load_gemma4_weight_map(input_root)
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


@dataclass(slots=True)
class _LmHeadAccumulator:
    target_ids: np.ndarray
    lse_max: np.ndarray
    lse_sum: np.ndarray
    target_logits: np.ndarray
    best_val: np.ndarray
    best_id: np.ndarray


@dataclass(frozen=True, slots=True)
class _LmHeadEvalResult:
    lm_head_logits: np.ndarray | None
    ref_target_logprobs: np.ndarray
    ref_top1_ids: np.ndarray
    ref_mean_nll: float
    ref_ppl: float


def _accumulate_lm_head_tile(
    acc: _LmHeadAccumulator,
    eval_tile: np.ndarray,
    tok_start: int,
    v_start: int,
) -> None:
    n_rows = int(eval_tile.shape[0])
    v_end = v_start + int(eval_tile.shape[1])
    r_slice = slice(tok_start, tok_start + n_rows)

    local_idx = np.argmax(eval_tile, axis=-1)
    local_max = eval_tile[np.arange(n_rows), local_idx]
    tile_f64 = eval_tile.astype(np.float64)
    tile_max = np.max(tile_f64, axis=-1)

    if v_start == 0:
        acc.lse_max[r_slice] = tile_max
        acc.lse_sum[r_slice] = np.sum(np.exp(tile_f64 - tile_max[:, None]), axis=-1)
        acc.best_val[r_slice] = local_max
        acc.best_id[r_slice] = local_idx.astype(np.int32)
    else:
        new_max = np.maximum(acc.lse_max[r_slice], tile_max)
        acc.lse_sum[r_slice] = acc.lse_sum[r_slice] * np.exp(acc.lse_max[r_slice] - new_max) + np.sum(
            np.exp(tile_f64 - new_max[:, None]), axis=-1
        )
        acc.lse_max[r_slice] = new_max
        better = local_max > acc.best_val[r_slice]
        acc.best_val[r_slice] = np.where(better, local_max, acc.best_val[r_slice])
        acc.best_id[r_slice] = np.where(better, v_start + local_idx.astype(np.int32), acc.best_id[r_slice])

    targets_chunk = acc.target_ids[r_slice]
    in_chunk = (targets_chunk >= v_start) & (targets_chunk < v_end)
    if np.any(in_chunk):
        local_rows = np.nonzero(in_chunk)[0]
        acc.target_logits[tok_start + local_rows] = tile_f64[local_rows, targets_chunk[local_rows] - v_start]


def _validate_embed_slice(tensor_slice: _TensorSlice | _PtTensorSlice, hidden_size: int) -> int:
    dtype_name = tensor_slice.get_dtype()
    if dtype_name not in ALLOWED_FLOAT_DTYPES:
        raise GoldenError(f"unsupported dtype '{dtype_name}' for tensor '{EMBED_TOKENS_TENSOR}'")
    shape = list(tensor_slice.get_shape())
    if len(shape) != MATRIX_NDIM or shape[1] != hidden_size or shape[0] <= 0:
        raise GoldenError(
            f"tensor '{EMBED_TOKENS_TENSOR}' shape {shape} incompatible with activation width {hidden_size}"
        )
    return int(shape[0])


def _finalize_lm_head_result(
    acc: _LmHeadAccumulator,
    lm_head_logits: np.ndarray | None,
) -> _LmHeadEvalResult:
    target_logprobs_f64 = (acc.target_logits - acc.lse_max) - np.log(acc.lse_sum)
    ref_mean_nll = float(-np.mean(target_logprobs_f64))
    try:
        ref_ppl = float(math.exp(ref_mean_nll))
    except OverflowError as exc:
        raise GoldenError("computed reference perplexity overflowed") from exc
    if not math.isfinite(ref_mean_nll) or not math.isfinite(ref_ppl):
        raise GoldenError("computed reference metrics are non-finite")
    return _LmHeadEvalResult(
        lm_head_logits=lm_head_logits,
        ref_target_logprobs=target_logprobs_f64.astype(np.float32),
        ref_top1_ids=acc.best_id,
        ref_mean_nll=ref_mean_nll,
        ref_ppl=ref_ppl,
    )


def _eval_lm_head_streaming(  # noqa: PLR0913
    weight_map: dict[str, Path],
    lm_head_in_bf16: np.ndarray,
    target_ids: np.ndarray,
    *,
    softcap: float,
    logit_start: int | None,
    vocab_chunk_size: int = MATMUL_ROW_CHUNK,
) -> _LmHeadEvalResult:
    seq_len, hidden_size = lm_head_in_bf16.shape
    num_targets = int(target_ids.shape[0])
    lm_head_in_f32 = lm_head_in_bf16.astype(np.float32)

    shard_path = weight_map[EMBED_TOKENS_TENSOR]
    with contextlib.ExitStack() as stack:
        reader = _open_shard(stack, shard_path)
        tensor_slice = reader.get_slice(EMBED_TOKENS_TENSOR)
        vocab_size = _validate_embed_slice(tensor_slice, hidden_size)

        lm_head_logits = (
            np.empty((seq_len - logit_start, vocab_size), dtype=np.float32) if logit_start is not None else None
        )
        acc = _LmHeadAccumulator(
            target_ids=target_ids,
            lse_max=np.full(num_targets, -np.inf, dtype=np.float64),
            lse_sum=np.zeros(num_targets, dtype=np.float64),
            target_logits=np.empty(num_targets, dtype=np.float64),
            best_val=np.full(num_targets, -np.inf, dtype=np.float32),
            best_id=np.zeros(num_targets, dtype=np.int32),
        )

        for v_start in range(0, vocab_size, vocab_chunk_size):
            v_end = min(v_start + vocab_chunk_size, vocab_size)
            w_chunk = tensor_slice[v_start:v_end, :].astype(np.float32)
            for tok_start in range(0, seq_len, LM_HEAD_TOKEN_CHUNK):
                tok_end = min(tok_start + LM_HEAD_TOKEN_CHUNK, seq_len)
                raw_tile = np.matmul(lm_head_in_f32[tok_start:tok_end], w_chunk.T)
                tile = apply_logit_softcap_f32(raw_tile, softcap)
                if lm_head_logits is not None and logit_start is not None and tok_end > logit_start:
                    src_lo = max(0, logit_start - tok_start)
                    dst_lo = max(0, tok_start - logit_start)
                    dst_hi = tok_end - logit_start
                    lm_head_logits[dst_lo:dst_hi, v_start:v_end] = tile[src_lo:]
                eval_end = min(tok_end, num_targets)
                if tok_start < eval_end:
                    _accumulate_lm_head_tile(acc, tile[: eval_end - tok_start], tok_start, v_start)

    return _finalize_lm_head_result(acc, lm_head_logits)


def _eval_lm_head_streaming_cuda(  # noqa: PLR0913
    weight_map: dict[str, Path],
    lm_head_in_bf16: np.ndarray,
    target_ids: np.ndarray,
    *,
    softcap: float,
    logit_start: int | None,
    vocab_chunk_size: int = CUDA_LM_HEAD_VOCAB_CHUNK,
) -> _LmHeadEvalResult:
    _require_cuda_torch()
    device = _TORCH.device("cuda")
    prev_tf32 = bool(_TORCH.backends.cuda.matmul.allow_tf32)
    _TORCH.backends.cuda.matmul.allow_tf32 = False

    seq_len, hidden_size = lm_head_in_bf16.shape
    num_targets = int(target_ids.shape[0])
    shard_path = weight_map[EMBED_TOKENS_TENSOR]

    try:
        with _TORCH.inference_mode(), contextlib.ExitStack() as stack:
            reader = _open_shard_pt(stack, shard_path)
            tensor_slice = reader.get_slice(EMBED_TOKENS_TENSOR)
            vocab_size = _validate_embed_slice(tensor_slice, hidden_size)

            lm_in_gpu = _TORCH.from_numpy(lm_head_in_bf16.astype(np.float32)).to(device)
            lm_head_logits = (
                np.empty((seq_len - logit_start, vocab_size), dtype=np.float32) if logit_start is not None else None
            )
            acc = _LmHeadAccumulator(
                target_ids=target_ids,
                lse_max=np.full(num_targets, -np.inf, dtype=np.float64),
                lse_sum=np.zeros(num_targets, dtype=np.float64),
                target_logits=np.empty(num_targets, dtype=np.float64),
                best_val=np.full(num_targets, -np.inf, dtype=np.float32),
                best_id=np.zeros(num_targets, dtype=np.int32),
            )

            for v_start in range(0, vocab_size, vocab_chunk_size):
                v_end = min(v_start + vocab_chunk_size, vocab_size)
                w_chunk = tensor_slice[v_start:v_end, :].to(device).float()
                raw_chunk = _TORCH.matmul(lm_in_gpu, w_chunk.T)
                del w_chunk
                if softcap > 0.0:
                    capped_chunk = (float(softcap) * _TORCH.tanh(raw_chunk.double() / float(softcap))).float()
                else:
                    capped_chunk = raw_chunk
                tile_np = capped_chunk.cpu().numpy()
                del raw_chunk, capped_chunk
                if not bool(np.isfinite(tile_np).all()):
                    raise GoldenError("lm_head logits contain non-finite values (NaN or Inf)")
                if lm_head_logits is not None and logit_start is not None:
                    lm_head_logits[:, v_start:v_end] = tile_np[logit_start:]
                if num_targets > 0:
                    _accumulate_lm_head_tile(acc, tile_np[:num_targets], 0, v_start)
    finally:
        _TORCH.backends.cuda.matmul.allow_tf32 = prev_tf32
        _TORCH.cuda.empty_cache()

    return _finalize_lm_head_result(acc, lm_head_logits)


def eval_lm_head_rows_streaming(
    weight_map: dict[str, Path],
    tensor_name: str,
    rows_bf16: np.ndarray,
    *,
    softcap: float = 0.0,
    device: str = "cpu",
) -> np.ndarray:
    """Compute exact full-vocab FP32 logits for a small batch of rows via chunked streaming."""
    resolved_device = _validate_device(device)
    rows_f32 = rows_bf16.astype(np.float32)
    num_rows, hidden_size = rows_f32.shape
    shard_path = weight_map[tensor_name]

    if resolved_device == "cuda":
        _require_cuda_torch()
        torch_dev = _TORCH.device("cuda")
        prev_tf32 = bool(_TORCH.backends.cuda.matmul.allow_tf32)
        _TORCH.backends.cuda.matmul.allow_tf32 = False
        try:
            with _TORCH.inference_mode(), contextlib.ExitStack() as stack:
                reader = _open_shard_pt(stack, shard_path)
                tensor_slice = reader.get_slice(tensor_name)
                dtype_name = tensor_slice.get_dtype()
                if dtype_name not in ALLOWED_FLOAT_DTYPES:
                    raise GoldenError(f"unsupported dtype '{dtype_name}' for tensor '{tensor_name}'")
                shape = list(tensor_slice.get_shape())
                if len(shape) != MATRIX_NDIM or shape[1] != hidden_size or shape[0] <= 0:
                    raise GoldenError(f"tensor '{tensor_name}' shape {shape} incompatible with width {hidden_size}")
                vocab_size = int(shape[0])
                out = np.empty((num_rows, vocab_size), dtype=np.float32)
                rows_gpu = _TORCH.from_numpy(rows_f32).to(torch_dev)
                for v_start in range(0, vocab_size, CUDA_LM_HEAD_VOCAB_CHUNK):
                    v_end = min(v_start + CUDA_LM_HEAD_VOCAB_CHUNK, vocab_size)
                    w_chunk = tensor_slice[v_start:v_end, :].to(torch_dev).float()
                    raw = _TORCH.matmul(rows_gpu, w_chunk.T)
                    del w_chunk
                    tile = (
                        (float(softcap) * _TORCH.tanh(raw.double() / float(softcap))).float() if softcap > 0.0 else raw
                    )
                    out[:, v_start:v_end] = tile.cpu().numpy()
                    del raw, tile
                return out
        finally:
            _TORCH.backends.cuda.matmul.allow_tf32 = prev_tf32
            _TORCH.cuda.empty_cache()

    with contextlib.ExitStack() as stack:
        np_reader = _open_shard(stack, shard_path)
        np_slice = np_reader.get_slice(tensor_name)
        dtype_name = np_slice.get_dtype()
        if dtype_name not in ALLOWED_FLOAT_DTYPES:
            raise GoldenError(f"unsupported dtype '{dtype_name}' for tensor '{tensor_name}'")
        shape = list(np_slice.get_shape())
        if len(shape) != MATRIX_NDIM or shape[1] != hidden_size or shape[0] <= 0:
            raise GoldenError(f"tensor '{tensor_name}' shape {shape} incompatible with width {hidden_size}")
        vocab_size = int(shape[0])
        out = np.empty((num_rows, vocab_size), dtype=np.float32)
        for v_start in range(0, vocab_size, MATMUL_ROW_CHUNK):
            v_end = min(v_start + MATMUL_ROW_CHUNK, vocab_size)
            w_np = np_slice[v_start:v_end, :].astype(np.float32)
            out[:, v_start:v_end] = apply_logit_softcap_f32(np.matmul(rows_f32, w_np.T), softcap)
        return out


def capture_runner_eval_package(  # noqa: PLR0913
    input_dir: Path,
    output_dir: Path,
    *,
    repo_id: str = DEFAULT_QAT_REPO_ID,
    revision: str = "",
    layers: Sequence[int] | str | None = None,
    token_ids: Sequence[int] | None = None,
    min_tokens: int | None = None,
    max_logit_rows: int = DEFAULT_MAX_LOGIT_ROWS,
    capture_stage_traces: bool = True,
    capture_final_norm: bool | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run a streaming Gemma 4 forward pass (dense or MoE) and package eval oracles + stage traces."""
    if type(max_logit_rows) is not int or max_logit_rows <= 0:
        raise GoldenError("max_logit_rows must be a positive integer")
    resolved_device = _validate_device(device)

    input_root = input_dir.resolve()
    if not input_root.is_dir():
        raise GoldenError(f"input directory does not exist: {input_root}")

    cfg = parse_gemma4_text_config(input_root)
    selected_layers = _select_capture_layers(cfg, layers)
    base_tokens = _resolve_token_ids(cfg.vocab_size, token_ids)
    resolved_tokens = build_eval_token_sequence(base_tokens, min_tokens=min_tokens)
    if len(resolved_tokens) < MIN_EVAL_TOKENS:
        raise GoldenError(f"capture_runner_eval_package requires at least {MIN_EVAL_TOKENS} tokens")

    weight_map = load_gemma4_weight_map(input_root)
    fwd = run_gemma4_target_forward(
        input_root,
        cfg,
        weight_map,
        resolved_tokens,
        selected_layers=selected_layers,
        capture_stage_traces=capture_stage_traces,
        capture_shared_kv=False,
        device=resolved_device,
    )

    tensors: dict[str, np.ndarray] = {
        "prompt_token_ids": np.asarray(resolved_tokens, dtype=np.int32),
    }
    if capture_stage_traces:
        tensors["embed_out"] = fwd.embed_out
        tensors.update(fwd.stage_tensors)
        want_final_norm = cfg.enable_moe_block if capture_final_norm is None else capture_final_norm
        if want_final_norm:
            tensors["final_norm_out"] = fwd.lm_head_in_bf16.astype(np.float32)

    target_ids = np.asarray(resolved_tokens[1:], dtype=np.int32)
    logit_start = max(0, len(resolved_tokens) - max_logit_rows) if capture_stage_traces else None
    eval_fn = _eval_lm_head_streaming_cuda if resolved_device == "cuda" else _eval_lm_head_streaming
    lm_eval = eval_fn(
        weight_map,
        fwd.lm_head_in_bf16,
        target_ids,
        softcap=cfg.final_logit_softcapping,
        logit_start=logit_start,
    )
    if lm_eval.lm_head_logits is not None:
        tensors["lm_head_logits"] = lm_eval.lm_head_logits
    tensors["ref_target_logprobs"] = lm_eval.ref_target_logprobs
    tensors["ref_top1_ids"] = lm_eval.ref_top1_ids
    tensors["ref_metrics"] = np.array([lm_eval.ref_mean_nll, lm_eval.ref_ppl], dtype=np.float32)

    resolved_revision = revision or _default_revision(input_root)
    return write_package(output_dir, tensors, repo_id=repo_id, revision=resolved_revision)
