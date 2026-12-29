"""Clean-room QwenViT (Qwen4MoeVisionModel), smart_resize, and 3D M-RoPE golden oracles."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import ml_dtypes
import numpy as np
from safetensors import safe_open

from warp_golden.package import (
    GoldenError,
    load_checkpoint_weight_map,
    to_bf16,
    to_f64_finite,
    write_sharded_package,
)
from warp_golden.vision_oracle import (
    _default_revision_from_path,
    _resolve_torch_device_for,
    resolve_hf_cache_snapshot,
)

if TYPE_CHECKING:
    import torch
    from torch.utils.hooks import RemovableHandle

_TORCH: Any
try:
    import torch as _torch_mod

    _TORCH = _torch_mod
except ModuleNotFoundError:
    _TORCH = None

_TRANSFORMERS: Any
_QWEN4_CFG_MOD: Any
_QWEN4_MODELING_MOD: Any
try:
    import transformers as _transformers_mod
    from transformers.models.qwen4_moe import configuration_qwen4_moe as _qwen4_cfg_mod
    from transformers.models.qwen4_moe import modeling_qwen4_moe as _qwen4_modeling_mod

    _TRANSFORMERS = _transformers_mod
    _QWEN4_CFG_MOD = _qwen4_cfg_mod
    _QWEN4_MODELING_MOD = _qwen4_modeling_mod
except ModuleNotFoundError:
    _TRANSFORMERS = None
    _QWEN4_CFG_MOD = None
    _QWEN4_MODELING_MOD = None

DEFAULT_QWEN4_VIT_REPO_ID = "warp/qwen4-vit-oracle"
DEFAULT_QWEN4_VIT_REVISION = "v1.0-s2"
DEFAULT_QWEN4_VIT_SEED = 20260429
QWEN4_HF_CACHE_MODEL_DIR = "models--Qwen--Qwen4-35B-A3B"

QWEN4_VIT_DEPTH = 27
QWEN4_VIT_HIDDEN_SIZE = 1152
QWEN4_VIT_INTERMEDIATE_SIZE = 4304
QWEN4_VIT_NUM_HEADS = 16
QWEN4_VIT_HEAD_DIM = QWEN4_VIT_HIDDEN_SIZE // QWEN4_VIT_NUM_HEADS
QWEN4_VIT_SPATIAL_DIM = QWEN4_VIT_HEAD_DIM // 2
QWEN4_VIT_OUT_HIDDEN_SIZE = 2048
QWEN4_VIT_PATCH_SIZE = 16
QWEN4_VIT_TEMPORAL_PATCH_SIZE = 2
QWEN4_VIT_SPATIAL_MERGE_SIZE = 2
QWEN4_VIT_MERGE_UNIT = QWEN4_VIT_SPATIAL_MERGE_SIZE * QWEN4_VIT_SPATIAL_MERGE_SIZE
QWEN4_VIT_IN_CHANNELS = 3
QWEN4_VIT_POS_GRID_SIDE = 48
QWEN4_VIT_NUM_POS_EMBED = QWEN4_VIT_POS_GRID_SIDE * QWEN4_VIT_POS_GRID_SIDE
QWEN4_VIT_ROPE_THETA = 10000.0
QWEN4_VIT_LAYER_NORM_EPS = 1e-6

QWEN4_SMART_RESIZE_FACTOR = QWEN4_VIT_PATCH_SIZE * QWEN4_VIT_SPATIAL_MERGE_SIZE
QWEN4_SMART_RESIZE_MIN_PIXELS = 65536
QWEN4_SMART_RESIZE_MAX_PIXELS = 16777216
QWEN4_SMART_RESIZE_MAX_ASPECT_RATIO = 200

QWEN4_VISION_START_TOKEN_ID = 248053
QWEN4_VISION_END_TOKEN_ID = 248054
QWEN4_IMAGE_TOKEN_ID = 248056

QWEN4_VISUAL_PREFIX = "model.visual."
QWEN4_UNPREFIXED_VISUAL_PREFIX = "visual."
DEFAULT_HF_VIT_TRACE_BLOCKS: tuple[int, ...] = (0, 13, 26)

_PIXEL_CENTER = 127.5
_SQRT_2 = math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_TANH_COEFF = 0.044715
_NDIM_2 = 2
_NDIM_3 = 3
_NDIM_5 = 5
_ROPE_DIVISOR = 4
_MROPE_AXES = 3
_QKV_PARTS = 3

_SYNTH_HIDDEN_SIZE = 144
_SYNTH_NUM_HEADS = 2
_SYNTH_INTERMEDIATE_SIZE = 288
_SYNTH_OUT_HIDDEN_SIZE = 128

_SMART_RESIZE_TEST_CASES: tuple[tuple[int, int], ...] = (
    (1, 1),
    (10, 10),
    (15, 2500),
    (48, 80),
    (112, 144),
    (256, 256),
    (272, 304),
    (336, 368),
    (512, 512),
    (768, 512),
    (1080, 1920),
    (4096, 4096),
    (5000, 5000),
    (8192, 4096),
    (50, 10000),
)


class _VisionOutputLike(Protocol):
    last_hidden_state: torch.Tensor
    pooler_output: torch.Tensor


class _VisionModelLike(Protocol):
    patch_embed: torch.nn.Module
    blocks: Sequence[torch.nn.Module]
    rotary_emb: torch.nn.Module

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        strict: bool = True,
        assign: bool = False,
    ) -> object:
        """Load weights onto the module."""

    def eval(self) -> object:
        """Set evaluation mode."""

    def __call__(self, hidden_states: torch.Tensor, *, grid_thw: torch.Tensor) -> _VisionOutputLike:
        """Run vision forward pass."""


@dataclass(frozen=True, slots=True)
class Qwen4VitBlockWeights:
    """Biased LayerNorm, QKV/Proj attention, and 2-linear MLP weights for one QwenViT block."""

    norm1_w: np.ndarray
    norm1_b: np.ndarray
    qkv_w: np.ndarray
    qkv_b: np.ndarray
    proj_w: np.ndarray
    proj_b: np.ndarray
    norm2_w: np.ndarray
    norm2_b: np.ndarray
    mlp_fc1_w: np.ndarray
    mlp_fc1_b: np.ndarray
    mlp_fc2_w: np.ndarray
    mlp_fc2_b: np.ndarray


@dataclass(frozen=True, slots=True)
class Qwen4PatchMergerWeights:
    """Biased LayerNorm and 2-linear MLP weights for Qwen4MoeVisionPatchMerger."""

    norm_w: np.ndarray
    norm_b: np.ndarray
    fc1_w: np.ndarray
    fc1_b: np.ndarray
    fc2_w: np.ndarray
    fc2_b: np.ndarray


def _require_qwen4_hf_deps(operation: str) -> None:
    missing = [name for name, mod in (("torch", _TORCH), ("transformers", _TRANSFORMERS)) if mod is None]
    if missing:
        joined = ", ".join(missing)
        raise GoldenError(
            f"{operation} requires the optional 'hf' extra (missing: {joined}); "
            "install with `uv sync --project tools --extra hf`"
        )


def resolve_default_qwen4_35b_snapshot() -> Path:
    """Resolve the local Hugging Face cache snapshot for Qwen/Qwen4-35B-A3B."""
    return resolve_hf_cache_snapshot(QWEN4_HF_CACHE_MODEL_DIR)


def smart_resize_qwen4(  # noqa: PLR0913
    height: int,
    width: int,
    *,
    factor: int = QWEN4_SMART_RESIZE_FACTOR,
    min_pixels: int = QWEN4_SMART_RESIZE_MIN_PIXELS,
    max_pixels: int = QWEN4_SMART_RESIZE_MAX_PIXELS,
    max_aspect_ratio: int = QWEN4_SMART_RESIZE_MAX_ASPECT_RATIO,
) -> tuple[int, int]:
    """Compute Qwen4 smart_resize (H, W) with banker's rounding and max(factor, ...) floor guard."""
    if height <= 0 or width <= 0:
        raise GoldenError(f"height ({height}) and width ({width}) must be positive")
    if factor <= 0 or min_pixels <= 0 or max_pixels < min_pixels or max_aspect_ratio <= 0:
        raise GoldenError(
            f"invalid smart_resize bounds: factor={factor}, min_pixels={min_pixels}, "
            f"max_pixels={max_pixels}, max_aspect_ratio={max_aspect_ratio}"
        )
    aspect = max(height, width) / min(height, width)
    if aspect > max_aspect_ratio:
        raise GoldenError(f"aspect ratio {aspect:.4f} exceeds max_aspect_ratio={max_aspect_ratio}")

    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return max(factor, h_bar), max(factor, w_bar)


def _merge_block_coords(
    grid_h: int,
    grid_w: int,
    merge_size: int = QWEN4_VIT_SPATIAL_MERGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    if grid_h <= 0 or grid_w <= 0 or (grid_h % merge_size) != 0 or (grid_w % merge_size) != 0:
        raise GoldenError(f"grid ({grid_h}, {grid_w}) must be positive multiples of spatial_merge_size={merge_size}")
    num_patches = grid_h * grid_w
    within = np.arange(num_patches, dtype=np.int64)
    blocks_w = grid_w // merge_size
    merge_unit = merge_size * merge_size
    in_col = within % merge_size
    in_row = (within // merge_size) % merge_size
    block_col = (within // merge_unit) % blocks_w
    block_row = within // (merge_unit * blocks_w)
    rows = block_row * merge_size + in_row
    cols = block_col * merge_size + in_col
    return rows, cols


def qwen_patch_rows_ref(
    rgb8_hwc: np.ndarray,
    *,
    fold_temporal: bool = True,
) -> np.ndarray:
    """Reorder 16x16 RGB8 patches into 2x2 merge-block order with (v - 127.5) / 127.5 scaling."""
    arr = np.asarray(rgb8_hwc)
    if arr.ndim != _NDIM_3 or arr.shape[2] != QWEN4_VIT_IN_CHANNELS:
        raise GoldenError(f"rgb8_hwc must have shape [H, W, 3], got {list(arr.shape)}")
    height, width = int(arr.shape[0]), int(arr.shape[1])
    bad_dims = (
        height <= 0
        or width <= 0
        or (height % QWEN4_SMART_RESIZE_FACTOR) != 0
        or (width % QWEN4_SMART_RESIZE_FACTOR) != 0
    )
    if bad_dims:
        raise GoldenError(
            f"rgb8_hwc spatial dims ({height}, {width}) must be positive multiples of {QWEN4_SMART_RESIZE_FACTOR}"
        )

    norm = (arr.astype(np.float32) - np.float32(_PIXEL_CENTER)) / np.float32(_PIXEL_CENTER)
    grid_h = height // QWEN4_VIT_PATCH_SIZE
    grid_w = width // QWEN4_VIT_PATCH_SIZE
    merge = QWEN4_VIT_SPATIAL_MERGE_SIZE
    patch = QWEN4_VIT_PATCH_SIZE
    num_patches = grid_h * grid_w

    # Reorder [H, W, C] -> [block_row, block_col, in_row, in_col, dy, dx, C].
    patches_hwc = norm.reshape(grid_h // merge, merge, patch, grid_w // merge, merge, patch, QWEN4_VIT_IN_CHANNELS)
    patches_hwc = patches_hwc.transpose(0, 3, 1, 4, 2, 5, 6)
    if fold_temporal:
        return np.ascontiguousarray(
            patches_hwc.reshape(num_patches, patch * patch * QWEN4_VIT_IN_CHANNELS),
            dtype=np.float32,
        )

    # Unfolded (c, t, dy, dx) layout matching Qwen2VLImageProcessor.patchify + Conv3d(kernel=(2, 16, 16)).
    patches_chw = patches_hwc.transpose(0, 1, 2, 3, 6, 4, 5)
    patches_cthw = np.broadcast_to(
        patches_chw[:, :, :, :, :, None, :, :],
        (*patches_chw.shape[:5], QWEN4_VIT_TEMPORAL_PATCH_SIZE, patch, patch),
    )
    return np.ascontiguousarray(
        patches_cthw.reshape(
            num_patches,
            QWEN4_VIT_IN_CHANNELS * QWEN4_VIT_TEMPORAL_PATCH_SIZE * patch * patch,
        ),
        dtype=np.float32,
    )


def fold_patch_embed_weight(weight_conv3d: np.ndarray) -> np.ndarray:
    """Fold Conv3d [out, 3, 2, 16, 16] weights across static-image temporal dim into HWC [out, 768]."""
    w_f32 = to_f64_finite(weight_conv3d, "weight_conv3d").astype(np.float32)
    expected_tail = (
        QWEN4_VIT_IN_CHANNELS,
        QWEN4_VIT_TEMPORAL_PATCH_SIZE,
        QWEN4_VIT_PATCH_SIZE,
        QWEN4_VIT_PATCH_SIZE,
    )
    if w_f32.ndim != _NDIM_5 or w_f32.shape[1:] != expected_tail:
        raise GoldenError(f"weight_conv3d must have shape [out, 3, 2, 16, 16], got {list(w_f32.shape)}")
    summed_chw = w_f32[:, :, 0, :, :] + w_f32[:, :, 1, :, :]
    hwc = summed_chw.transpose(0, 2, 3, 1)
    return np.ascontiguousarray(
        hwc.reshape(w_f32.shape[0], QWEN4_VIT_PATCH_SIZE * QWEN4_VIT_PATCH_SIZE * QWEN4_VIT_IN_CHANNELS),
        dtype=np.float32,
    )


def qwen4_patch_embed_ref(
    rgb8_hwc: np.ndarray,
    weight_conv3d: np.ndarray,
    bias: np.ndarray,
    *,
    fold_temporal: bool = True,
) -> np.ndarray:
    """Run Qwen4MoeVisionPatchEmbed (Conv3d or static-folded Conv2d) returning FP32 [N_patches, D]."""
    rows = qwen_patch_rows_ref(rgb8_hwc, fold_temporal=fold_temporal)
    b_f32 = to_f64_finite(bias, "bias").astype(np.float32)
    if fold_temporal:
        w_mat = fold_patch_embed_weight(weight_conv3d)
    else:
        w_raw = to_f64_finite(weight_conv3d, "weight_conv3d").astype(np.float32)
        if w_raw.ndim != _NDIM_5:
            raise GoldenError(f"weight_conv3d must be 5D, got {list(w_raw.shape)}")
        w_mat = w_raw.reshape(w_raw.shape[0], -1)
    if b_f32.shape != (w_mat.shape[0],):
        raise GoldenError(f"bias shape {list(b_f32.shape)} != expected [{w_mat.shape[0]}]")
    return np.ascontiguousarray(np.matmul(rows, w_mat.T) + b_f32[None, :], dtype=np.float32)


def _bilinear_axis_taps_f32(
    index: np.ndarray,
    size: int,
    side: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    src = index.astype(np.float32) * np.float32(side - 1) / np.float32(max(size - 1, 1))
    floor = np.floor(src)
    floor_i = floor.astype(np.int64)
    t0 = np.clip(floor_i, 0, side - 1)
    t1 = np.clip(floor_i + 1, 0, side - 1)
    w0 = np.maximum(np.float32(1.0) - np.abs(src - floor), np.float32(0.0))
    w1 = np.maximum(np.float32(1.0) - np.abs(src - (floor + np.float32(1.0))), np.float32(0.0))
    return t0, t1, w0, w1


def pos_embed_bilinear_ref(
    pos_embed_48x48: np.ndarray,
    grid_h: int,
    grid_w: int,
) -> np.ndarray:
    """Bilinearly resample square pos_embed (align_corners=True, border-clamped FP32) in 2x2 merge order -> BF16."""
    table_f32 = to_f64_finite(pos_embed_48x48, "pos_embed_48x48").astype(np.float32)
    if table_f32.ndim == _NDIM_3:
        if table_f32.shape[0] != table_f32.shape[1] or table_f32.shape[0] <= 0:
            raise GoldenError(f"3D pos_embed must be square [S, S, D], got {list(table_f32.shape)}")
        side = int(table_f32.shape[0])
        table_2d = table_f32.reshape(side * side, table_f32.shape[2])
    elif table_f32.ndim == _NDIM_2:
        side = math.isqrt(int(table_f32.shape[0]))
        if side <= 0 or side * side != int(table_f32.shape[0]):
            raise GoldenError(f"2D pos_embed rows ({table_f32.shape[0]}) must be a positive perfect square")
        table_2d = table_f32
    else:
        raise GoldenError(f"pos_embed_48x48 must be 2D [S*S, D] or 3D [S, S, D], got {list(table_f32.shape)}")

    rows, cols = _merge_block_coords(grid_h, grid_w)
    h0, h1, wh0, wh1 = _bilinear_axis_taps_f32(rows, grid_h, side)
    w0, w1, ww0, ww1 = _bilinear_axis_taps_f32(cols, grid_w, side)

    out_f32 = (
        table_2d[h0 * side + w0] * (wh0 * ww0)[:, None]
        + table_2d[h0 * side + w1] * (wh0 * ww1)[:, None]
        + table_2d[h1 * side + w0] * (wh1 * ww0)[:, None]
        + table_2d[h1 * side + w1] * (wh1 * ww1)[:, None]
    )
    return to_bf16(out_f32)


def vision_rope2d_cos_sin_ref(
    grid_h: int,
    grid_w: int,
    *,
    head_dim: int = QWEN4_VIT_HEAD_DIM,
    theta: float = QWEN4_VIT_ROPE_THETA,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute QwenViT full-head axial 2D-RoPE (cos, sin) of shape [grid_h * grid_w, head_dim] in FP32."""
    if head_dim <= 0 or (head_dim % _ROPE_DIVISOR) != 0:
        raise GoldenError(f"head_dim must be a positive multiple of {_ROPE_DIVISOR}, got {head_dim}")
    if not math.isfinite(theta) or theta <= 0.0:
        raise GoldenError(f"theta must be positive finite, got {theta!r}")

    rows, cols = _merge_block_coords(grid_h, grid_w)
    spatial_dim = head_dim // 2
    exponents = np.arange(0, spatial_dim, 2, dtype=np.float32) / np.float32(spatial_dim)
    inv_freq = np.float32(1.0) / np.power(np.float32(theta), exponents)

    h_freqs = rows.astype(np.float32)[:, None] * inv_freq[None, :]
    w_freqs = cols.astype(np.float32)[:, None] * inv_freq[None, :]
    half_cos = np.concatenate([np.cos(h_freqs), np.cos(w_freqs)], axis=-1)
    half_sin = np.concatenate([np.sin(h_freqs), np.sin(w_freqs)], axis=-1)
    cos = np.ascontiguousarray(np.concatenate([half_cos, half_cos], axis=-1), dtype=np.float32)
    sin = np.ascontiguousarray(np.concatenate([half_sin, half_sin], axis=-1), dtype=np.float32)
    return cos, sin


def _rotate_half_f32(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_vision_rope_cos_sin(
    q: np.ndarray,
    k: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    q_is_bf16 = q.dtype == np.dtype(ml_dtypes.bfloat16)
    k_is_bf16 = k.dtype == np.dtype(ml_dtypes.bfloat16)
    q_f32 = to_f64_finite(q, "q").astype(np.float32)
    k_f32 = to_f64_finite(k, "k").astype(np.float32)
    cos_b = cos[:, None, :]
    sin_b = sin[:, None, :]
    q_rot = (q_f32 * cos_b) + (_rotate_half_f32(q_f32) * sin_b)
    k_rot = (k_f32 * cos_b) + (_rotate_half_f32(k_f32) * sin_b)
    q_out = to_bf16(q_rot) if q_is_bf16 else np.ascontiguousarray(q_rot, dtype=np.float32)
    k_out = to_bf16(k_rot) if k_is_bf16 else np.ascontiguousarray(k_rot, dtype=np.float32)
    return q_out, k_out


def vision_rope2d_neox_ref(
    q: np.ndarray,
    k: np.ndarray,
    grid_h: int,
    grid_w: int,
    theta: float = QWEN4_VIT_ROPE_THETA,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply full-head NeoX 2D-RoPE ([h(18), w(18)] duplicated to 72, rotate_half [0..35] <-> [36..71])."""
    q_arr = np.asarray(q)
    k_arr = np.asarray(k)
    if q_arr.ndim != _NDIM_3 or k_arr.shape != q_arr.shape:
        raise GoldenError(f"q {list(q_arr.shape)} and k {list(k_arr.shape)} must be matching 3D [N, H, D] arrays")
    expected_n = grid_h * grid_w
    if q_arr.shape[0] != expected_n:
        raise GoldenError(f"q/k token count ({q_arr.shape[0]}) != grid_h * grid_w ({expected_n})")
    cos, sin = vision_rope2d_cos_sin_ref(grid_h, grid_w, head_dim=int(q_arr.shape[2]), theta=theta)
    return _apply_vision_rope_cos_sin(q_arr, k_arr, cos, sin)


def layer_norm_ref(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    eps: float = QWEN4_VIT_LAYER_NORM_EPS,
) -> np.ndarray:
    """Compute biased LayerNorm(D, eps=1e-6) in FP32 matching torch.nn.LayerNorm."""
    x_f32 = to_f64_finite(x, "x").astype(np.float32)
    w_f32 = to_f64_finite(weight, "weight").astype(np.float32)
    b_f32 = to_f64_finite(bias, "bias").astype(np.float32)
    if x_f32.ndim < 1 or w_f32.shape != (x_f32.shape[-1],) or b_f32.shape != (x_f32.shape[-1],):
        raise GoldenError(
            f"LayerNorm shape mismatch: x={list(x_f32.shape)}, w={list(w_f32.shape)}, b={list(b_f32.shape)}"
        )
    mean = np.mean(x_f32, axis=-1, keepdims=True)
    centered = x_f32 - mean
    var = np.mean(centered * centered, axis=-1, keepdims=True)
    inv_std = np.float32(1.0) / np.sqrt(var + np.float32(eps))
    return np.ascontiguousarray(centered * inv_std * w_f32 + b_f32, dtype=np.float32)


def gelu_pytorch_tanh_f32(x: np.ndarray) -> np.ndarray:
    """Compute tanh-approximated GELU matching torch.nn.functional.gelu(approximate='tanh')."""
    x_f32 = to_f64_finite(x, "x").astype(np.float32)
    inner = np.float32(_SQRT_2_OVER_PI) * (x_f32 + np.float32(_GELU_TANH_COEFF) * x_f32 * x_f32 * x_f32)
    return np.ascontiguousarray(np.float32(0.5) * x_f32 * (np.float32(1.0) + np.tanh(inner)), dtype=np.float32)


def gelu_exact_erf_f32(x: np.ndarray) -> np.ndarray:
    """Compute exact erf GELU matching torch.nn.GELU(approximate='none')."""
    x_f64 = to_f64_finite(x, "x")
    scaled = x_f64 / _SQRT_2
    erf_vals = np.fromiter(map(math.erf, scaled.ravel().tolist()), dtype=np.float64, count=scaled.size).reshape(
        scaled.shape
    )
    return np.ascontiguousarray(0.5 * x_f64 * (1.0 + erf_vals), dtype=np.float32)


def _normalize_image_grids(
    grids: tuple[int, int] | Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    if isinstance(grids, tuple) and len(grids) == _NDIM_2 and isinstance(grids[0], int) and isinstance(grids[1], int):
        return ((grids[0], grids[1]),)
    normalized: list[tuple[int, int]] = []
    for pair in grids:
        if isinstance(pair, int):
            raise GoldenError(f"image_grids entries must be (grid_h, grid_w) pairs, got {pair!r}")
        normalized.append((int(pair[0]), int(pair[1])))
    if not normalized:
        raise GoldenError("image_grids must be non-empty")
    return tuple(normalized)


def _bidirectional_varlen_attn_f32(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    seqlens: Sequence[int],
) -> np.ndarray:
    total_n, num_heads, head_dim = q.shape
    scale = np.float32(1.0 / math.sqrt(float(head_dim)))
    out = np.empty((total_n, num_heads, head_dim), dtype=np.float32)
    cursor = 0
    for seg_len in seqlens:
        end = cursor + seg_len
        q_seg = np.transpose(q[cursor:end], (1, 0, 2))
        k_seg = np.transpose(k[cursor:end], (1, 0, 2))
        v_seg = np.transpose(v[cursor:end], (1, 0, 2))
        scores = np.matmul(q_seg, np.swapaxes(k_seg, -1, -2)) * scale
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        out[cursor:end] = np.transpose(np.matmul(probs, v_seg), (1, 0, 2))
        cursor = end
    return out.reshape(total_n, num_heads * head_dim)


def _vit_attention_sublayer_f32(  # noqa: PLR0913
    x: np.ndarray,
    weights: Qwen4VitBlockWeights,
    grids: tuple[tuple[int, int], ...],
    *,
    num_heads: int,
    theta: float,
    eps: float,
) -> np.ndarray:
    total_n, hidden_size = int(x.shape[0]), int(x.shape[1])
    head_dim = hidden_size // num_heads
    norm1 = layer_norm_ref(x, weights.norm1_w, weights.norm1_b, eps=eps)
    qkv_w = to_f64_finite(weights.qkv_w, "qkv_w").astype(np.float32)
    qkv_b = to_f64_finite(weights.qkv_b, "qkv_b").astype(np.float32)
    qkv = (np.matmul(norm1, qkv_w.T) + qkv_b[None, :]).reshape(total_n, _QKV_PARTS, num_heads, head_dim)

    cos_sin = [vision_rope2d_cos_sin_ref(gh, gw, head_dim=head_dim, theta=theta) for gh, gw in grids]
    cos_all = np.concatenate([pair[0] for pair in cos_sin], axis=0)
    sin_all = np.concatenate([pair[1] for pair in cos_sin], axis=0)
    q_rot, k_rot = _apply_vision_rope_cos_sin(qkv[:, 0], qkv[:, 1], cos_all, sin_all)

    attn_ctx = _bidirectional_varlen_attn_f32(q_rot, k_rot, qkv[:, 2], [gh * gw for gh, gw in grids])
    proj_w = to_f64_finite(weights.proj_w, "proj_w").astype(np.float32)
    proj_b = to_f64_finite(weights.proj_b, "proj_b").astype(np.float32)
    return np.ascontiguousarray(x + np.matmul(attn_ctx, proj_w.T) + proj_b[None, :], dtype=np.float32)


def _vit_mlp_sublayer_f32(
    h: np.ndarray,
    weights: Qwen4VitBlockWeights,
    *,
    eps: float,
) -> np.ndarray:
    norm2 = layer_norm_ref(h, weights.norm2_w, weights.norm2_b, eps=eps)
    fc1_w = to_f64_finite(weights.mlp_fc1_w, "mlp_fc1_w").astype(np.float32)
    fc1_b = to_f64_finite(weights.mlp_fc1_b, "mlp_fc1_b").astype(np.float32)
    fc2_w = to_f64_finite(weights.mlp_fc2_w, "mlp_fc2_w").astype(np.float32)
    fc2_b = to_f64_finite(weights.mlp_fc2_b, "mlp_fc2_b").astype(np.float32)
    mlp_hidden = gelu_pytorch_tanh_f32(np.matmul(norm2, fc1_w.T) + fc1_b[None, :])
    mlp_out = np.matmul(mlp_hidden, fc2_w.T) + fc2_b[None, :]
    return np.ascontiguousarray(h + mlp_out, dtype=np.float32)


def qwen4_vit_block_ref(  # noqa: PLR0913
    hidden_states: np.ndarray,
    weights: Qwen4VitBlockWeights,
    image_grids: tuple[int, int] | Sequence[tuple[int, int]],
    *,
    num_heads: int = QWEN4_VIT_NUM_HEADS,
    theta: float = QWEN4_VIT_ROPE_THETA,
    eps: float = QWEN4_VIT_LAYER_NORM_EPS,
) -> np.ndarray:
    """Run one Qwen4MoeVisionBlock (LayerNorm+bias, biased QKV/proj, 2D-RoPE, bidir varlen attn, tanh-GELU MLP)."""
    x = to_f64_finite(hidden_states, "hidden_states").astype(np.float32)
    if x.ndim != _NDIM_2 or x.shape[0] == 0:
        raise GoldenError(f"hidden_states must be non-empty 2D [N, D], got {list(x.shape)}")
    total_n, hidden_size = int(x.shape[0]), int(x.shape[1])
    if num_heads <= 0 or (hidden_size % num_heads) != 0:
        raise GoldenError(f"hidden_size ({hidden_size}) not divisible by num_heads ({num_heads})")

    grids = _normalize_image_grids(image_grids)
    expected_n = sum(gh * gw for gh, gw in grids)
    if expected_n != total_n:
        raise GoldenError(f"sum of grid patch counts ({expected_n}) != hidden_states rows ({total_n})")

    after_attn = _vit_attention_sublayer_f32(x, weights, grids, num_heads=num_heads, theta=theta, eps=eps)
    return _vit_mlp_sublayer_f32(after_attn, weights, eps=eps)


def qwen4_patch_merger_ref(
    hidden_states: np.ndarray,
    weights: Qwen4PatchMergerWeights,
    *,
    spatial_merge_size: int = QWEN4_VIT_SPATIAL_MERGE_SIZE,
    eps: float = QWEN4_VIT_LAYER_NORM_EPS,
    use_exact_gelu: bool = True,
) -> np.ndarray:
    """Run Qwen4MoeVisionPatchMerger (use_postshuffle_norm=False -> 2x2 flatten -> fc1 -> exact erf GELU -> fc2)."""
    x = to_f64_finite(hidden_states, "hidden_states").astype(np.float32)
    merge_unit = spatial_merge_size * spatial_merge_size
    if x.ndim != _NDIM_2 or x.shape[0] == 0 or (x.shape[0] % merge_unit) != 0:
        raise GoldenError(
            f"hidden_states must be [N_patches, D] with N_patches % {merge_unit} == 0, got {list(x.shape)}"
        )
    hidden_size = int(x.shape[1])
    merged_dim = hidden_size * merge_unit

    normed = layer_norm_ref(x, weights.norm_w, weights.norm_b, eps=eps)
    merged = normed.reshape(x.shape[0] // merge_unit, merged_dim)

    fc1_w = to_f64_finite(weights.fc1_w, "fc1_w").astype(np.float32)
    fc1_b = to_f64_finite(weights.fc1_b, "fc1_b").astype(np.float32)
    fc2_w = to_f64_finite(weights.fc2_w, "fc2_w").astype(np.float32)
    fc2_b = to_f64_finite(weights.fc2_b, "fc2_b").astype(np.float32)
    if fc1_w.shape != (merged_dim, merged_dim) or fc1_b.shape != (merged_dim,):
        raise GoldenError(f"merger fc1 shapes incompatible with merged_dim={merged_dim}")
    if fc2_w.ndim != _NDIM_2 or fc2_w.shape[1] != merged_dim or fc2_b.shape != (fc2_w.shape[0],):
        raise GoldenError(f"merger fc2 shapes incompatible with merged_dim={merged_dim}")

    fc1_out = np.matmul(merged, fc1_w.T) + fc1_b[None, :]
    act = gelu_exact_erf_f32(fc1_out) if use_exact_gelu else gelu_pytorch_tanh_f32(fc1_out)
    return np.ascontiguousarray(np.matmul(act, fc2_w.T) + fc2_b[None, :], dtype=np.float32)


def _normalize_mrope_grid(grid: Sequence[int]) -> tuple[int, int, int]:
    if len(grid) == _NDIM_2:
        return 1, int(grid[0]), int(grid[1])
    if len(grid) == _MROPE_AXES:
        return int(grid[0]), int(grid[1]), int(grid[2])
    raise GoldenError(f"image grid must have 2 (H, W) or 3 (T, H, W) entries, got {list(grid)}")


def _image_mrope_positions(
    current_pos: int,
    grid_thw: tuple[int, int, int],
    spatial_merge_size: int,
    run_len: int,
) -> np.ndarray:
    grid_t, grid_h, grid_w = grid_thw
    bad_grid = (
        grid_t <= 0
        or grid_h <= 0
        or grid_w <= 0
        or (grid_h % spatial_merge_size) != 0
        or (grid_w % spatial_merge_size) != 0
    )
    if bad_grid:
        raise GoldenError(f"invalid image grid {grid_thw} for spatial_merge_size={spatial_merge_size}")
    llm_t = grid_t
    llm_h = grid_h // spatial_merge_size
    llm_w = grid_w // spatial_merge_size
    expected_tokens = llm_t * llm_h * llm_w
    if run_len != expected_tokens:
        raise GoldenError(
            f"image token span length ({run_len}) != expected merged tokens ({expected_tokens}) for grid {grid_thw}"
        )
    t_pos = np.arange(llm_t, dtype=np.int32) + np.int32(current_pos)
    h_pos = np.arange(llm_h, dtype=np.int32) + np.int32(current_pos)
    w_pos = np.arange(llm_w, dtype=np.int32) + np.int32(current_pos)
    t_grid, h_grid, w_grid = np.meshgrid(t_pos, h_pos, w_pos, indexing="ij")
    return np.stack([t_grid, h_grid, w_grid], axis=0).reshape(_MROPE_AXES, expected_tokens)


def compute_mrope_3d_positions(
    token_ids: Sequence[int] | np.ndarray,
    image_grids: Sequence[Sequence[int]],
    *,
    image_token_id: int = QWEN4_IMAGE_TOKEN_ID,
    spatial_merge_size: int = QWEN4_VIT_SPATIAL_MERGE_SIZE,
) -> tuple[np.ndarray, int]:
    """Compute Qwen4 3D M-RoPE position_ids [3, T] and per-slot mrope_position_delta."""
    ids = list(map(int, np.asarray(token_ids, dtype=np.int64).tolist()))
    if not ids:
        raise GoldenError("token_ids must be non-empty")
    if spatial_merge_size <= 0:
        raise GoldenError(f"spatial_merge_size must be positive, got {spatial_merge_size}")

    grid_iter = iter(map(_normalize_mrope_grid, image_grids))
    parts: list[np.ndarray] = []
    current_pos = 0

    for is_image, group_iter in itertools.groupby(ids, key=lambda tok: tok == image_token_id):
        run_len = len(list(group_iter))
        if not is_image:
            text_pos = np.arange(current_pos, current_pos + run_len, dtype=np.int32)
            parts.append(np.broadcast_to(text_pos[None, :], (_MROPE_AXES, run_len)).copy())
            current_pos += run_len
            continue

        grid_thw = next(grid_iter, None)
        if grid_thw is None:
            raise GoldenError("image token span in token_ids has no matching entry in image_grids")
        vis_pos = _image_mrope_positions(current_pos, grid_thw, spatial_merge_size, run_len)
        parts.append(vis_pos)
        current_pos = int(vis_pos.max()) + 1

    if next(grid_iter, None) is not None:
        raise GoldenError("image_grids contains extra entries not matched by image token spans in token_ids")

    pos_3d = np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.int32)
    mrope_position_delta = int(pos_3d.max()) + 1 - len(ids)
    return pos_3d, mrope_position_delta


def _make_deterministic_rgb8(height: int, width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
    xs = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]
    r = np.clip(np.round(255.0 * (0.6 * xs + 0.4 * np.sin(7.0 * ys) ** 2)), 0, 255)
    g = np.clip(np.round(255.0 * (0.6 * ys + 0.4 * np.cos(5.0 * xs) ** 2)), 0, 255)
    b = np.clip(np.round(255.0 * (0.5 * (1.0 - xs) + 0.5 * np.sin(6.0 * (xs + ys)) ** 2)), 0, 255)
    noise = rng.integers(-16, 17, size=(height, width, QWEN4_VIT_IN_CHANNELS), dtype=np.int16)
    img = np.stack([r, g, b], axis=-1).astype(np.int16) + noise
    return np.ascontiguousarray(np.clip(img, 0, 255), dtype=np.uint8)


def _sample_block_weights(
    rng: np.random.Generator,
    hidden_size: int,
    intermediate_size: int,
) -> Qwen4VitBlockWeights:
    s_in = 1.0 / math.sqrt(float(hidden_size))
    s_mid = 1.0 / math.sqrt(float(intermediate_size))
    return Qwen4VitBlockWeights(
        norm1_w=to_bf16(rng.uniform(0.7, 1.3, size=(hidden_size,))),
        norm1_b=to_bf16(rng.normal(0.0, 0.05, size=(hidden_size,))),
        qkv_w=to_bf16(rng.normal(0.0, s_in, size=(_QKV_PARTS * hidden_size, hidden_size))),
        qkv_b=to_bf16(rng.normal(0.0, 0.05, size=(_QKV_PARTS * hidden_size,))),
        proj_w=to_bf16(rng.normal(0.0, s_in, size=(hidden_size, hidden_size))),
        proj_b=to_bf16(rng.normal(0.0, 0.05, size=(hidden_size,))),
        norm2_w=to_bf16(rng.uniform(0.7, 1.3, size=(hidden_size,))),
        norm2_b=to_bf16(rng.normal(0.0, 0.05, size=(hidden_size,))),
        mlp_fc1_w=to_bf16(rng.normal(0.0, s_in, size=(intermediate_size, hidden_size))),
        mlp_fc1_b=to_bf16(rng.normal(0.0, 0.05, size=(intermediate_size,))),
        mlp_fc2_w=to_bf16(rng.normal(0.0, s_mid, size=(hidden_size, intermediate_size))),
        mlp_fc2_b=to_bf16(rng.normal(0.0, 0.05, size=(hidden_size,))),
    )


def _sample_merger_weights(
    rng: np.random.Generator,
    hidden_size: int,
    out_hidden_size: int,
) -> Qwen4PatchMergerWeights:
    merged_dim = hidden_size * QWEN4_VIT_MERGE_UNIT
    s_merged = 1.0 / math.sqrt(float(merged_dim))
    return Qwen4PatchMergerWeights(
        norm_w=to_bf16(rng.uniform(0.7, 1.3, size=(hidden_size,))),
        norm_b=to_bf16(rng.normal(0.0, 0.05, size=(hidden_size,))),
        fc1_w=to_bf16(rng.normal(0.0, s_merged, size=(merged_dim, merged_dim))),
        fc1_b=to_bf16(rng.normal(0.0, 0.05, size=(merged_dim,))),
        fc2_w=to_bf16(rng.normal(0.0, s_merged, size=(out_hidden_size, merged_dim))),
        fc2_b=to_bf16(rng.normal(0.0, 0.05, size=(out_hidden_size,))),
    )


def _export_block_weights(prefix: str, weights: Qwen4VitBlockWeights) -> dict[str, np.ndarray]:
    return {
        f"{prefix}.norm1.weight": weights.norm1_w,
        f"{prefix}.norm1.bias": weights.norm1_b,
        f"{prefix}.attn.qkv.weight": weights.qkv_w,
        f"{prefix}.attn.qkv.bias": weights.qkv_b,
        f"{prefix}.attn.proj.weight": weights.proj_w,
        f"{prefix}.attn.proj.bias": weights.proj_b,
        f"{prefix}.norm2.weight": weights.norm2_w,
        f"{prefix}.norm2.bias": weights.norm2_b,
        f"{prefix}.mlp.linear_fc1.weight": weights.mlp_fc1_w,
        f"{prefix}.mlp.linear_fc1.bias": weights.mlp_fc1_b,
        f"{prefix}.mlp.linear_fc2.weight": weights.mlp_fc2_w,
        f"{prefix}.mlp.linear_fc2.bias": weights.mlp_fc2_b,
    }


def _build_synth_patch_and_pos(
    rng: np.random.Generator,
    seed: int,
    grids: list[tuple[int, int]],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rgb0 = _make_deterministic_rgb8(64, 96, seed + 1)
    rgb1 = _make_deterministic_rgb8(32, 64, seed + 2)
    patch_w = to_bf16(
        rng.normal(
            0.0,
            0.03,
            size=(
                _SYNTH_HIDDEN_SIZE,
                QWEN4_VIT_IN_CHANNELS,
                QWEN4_VIT_TEMPORAL_PATCH_SIZE,
                QWEN4_VIT_PATCH_SIZE,
                QWEN4_VIT_PATCH_SIZE,
            ),
        )
    )
    patch_b = to_bf16(rng.normal(0.0, 0.05, size=(_SYNTH_HIDDEN_SIZE,)))
    patch_embed_out = np.concatenate(
        [
            qwen4_patch_embed_ref(rgb0, patch_w, patch_b, fold_temporal=True),
            qwen4_patch_embed_ref(rgb1, patch_w, patch_b, fold_temporal=True),
        ],
        axis=0,
    )
    pos_table = to_bf16(rng.normal(0.0, 0.1, size=(QWEN4_VIT_NUM_POS_EMBED, _SYNTH_HIDDEN_SIZE)))
    pos_interp = np.concatenate([pos_embed_bilinear_ref(pos_table, gh, gw) for gh, gw in grids], axis=0)
    post_pos = np.ascontiguousarray(patch_embed_out + pos_interp.astype(np.float32), dtype=np.float32)

    tensors = {
        "synth.rgb8_img0": rgb0,
        "synth.rgb8_img1": rgb1,
        "synth.grid_thw_i32": np.array([[1, gh, gw] for gh, gw in grids], dtype=np.int32),
        "synth.cu_seqlens_i32": np.array([0, 24, 32], dtype=np.int32),
        "synth.patch_rows_folded_f32": np.concatenate(
            [qwen_patch_rows_ref(rgb0, fold_temporal=True), qwen_patch_rows_ref(rgb1, fold_temporal=True)],
            axis=0,
        ),
        "synth.patch_rows_unfolded_f32": np.concatenate(
            [qwen_patch_rows_ref(rgb0, fold_temporal=False), qwen_patch_rows_ref(rgb1, fold_temporal=False)],
            axis=0,
        ),
        "synth.patch_embed.proj.weight": patch_w,
        "synth.patch_embed.proj.weight_folded": to_bf16(fold_patch_embed_weight(patch_w)),
        "synth.patch_embed.proj.bias": patch_b,
        "synth.patch_embed_out_f32": patch_embed_out,
        "synth.pos_embed.weight": pos_table,
        "synth.pos_embed_interp_bf16": pos_interp,
        "synth.post_pos_embed_f32": post_pos,
    }
    return tensors, post_pos


def _build_synthetic_vit_shard(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    grids: list[tuple[int, int]] = [(4, 6), (2, 4)]
    tensors, post_pos = _build_synth_patch_and_pos(rng, seed, grids)

    cos_sin = [vision_rope2d_cos_sin_ref(gh, gw) for gh, gw in grids]
    rope_q_in = to_bf16(rng.normal(0.0, 0.8, size=(24, _SYNTH_NUM_HEADS, QWEN4_VIT_HEAD_DIM)))
    rope_k_in = to_bf16(rng.normal(0.0, 0.8, size=(24, _SYNTH_NUM_HEADS, QWEN4_VIT_HEAD_DIM)))
    rope_q_out, rope_k_out = vision_rope2d_neox_ref(rope_q_in, rope_k_in, grids[0][0], grids[0][1])

    blk0_w = _sample_block_weights(rng, _SYNTH_HIDDEN_SIZE, _SYNTH_INTERMEDIATE_SIZE)
    blk1_w = _sample_block_weights(rng, _SYNTH_HIDDEN_SIZE, _SYNTH_INTERMEDIATE_SIZE)
    blk0_out = qwen4_vit_block_ref(post_pos, blk0_w, grids, num_heads=_SYNTH_NUM_HEADS)
    blk1_out = qwen4_vit_block_ref(blk0_out, blk1_w, grids, num_heads=_SYNTH_NUM_HEADS)

    merger_w = _sample_merger_weights(rng, _SYNTH_HIDDEN_SIZE, _SYNTH_OUT_HIDDEN_SIZE)
    prompt_ids = [
        248045,
        846,
        198,
        QWEN4_VISION_START_TOKEN_ID,
        *([QWEN4_IMAGE_TOKEN_ID] * 6),
        QWEN4_VISION_END_TOKEN_ID,
        321,
        QWEN4_VISION_START_TOKEN_ID,
        *([QWEN4_IMAGE_TOKEN_ID] * 2),
        QWEN4_VISION_END_TOKEN_ID,
        248046,
    ]
    pos_3d, delta = compute_mrope_3d_positions(prompt_ids, grids)

    tensors.update(
        {
            "synth.rope_cos_f32": np.concatenate([pair[0] for pair in cos_sin], axis=0),
            "synth.rope_sin_f32": np.concatenate([pair[1] for pair in cos_sin], axis=0),
            "synth.rope_q_in_bf16": rope_q_in,
            "synth.rope_k_in_bf16": rope_k_in,
            "synth.rope_q_out_bf16": rope_q_out,
            "synth.rope_k_out_bf16": rope_k_out,
            "synth.blocks.0.out_f32": blk0_out,
            "synth.blocks.1.out_f32": blk1_out,
            "synth.merger.norm.weight": merger_w.norm_w,
            "synth.merger.norm.bias": merger_w.norm_b,
            "synth.merger.linear_fc1.weight": merger_w.fc1_w,
            "synth.merger.linear_fc1.bias": merger_w.fc1_b,
            "synth.merger.linear_fc2.weight": merger_w.fc2_w,
            "synth.merger.linear_fc2.bias": merger_w.fc2_b,
            "synth.merger.out_f32": qwen4_patch_merger_ref(blk1_out, merger_w, use_exact_gelu=True),
            "synth.merger.out_tanh_gelu_f32": qwen4_patch_merger_ref(blk1_out, merger_w, use_exact_gelu=False),
            "synth.mrope.token_ids_i32": np.array(prompt_ids, dtype=np.int32),
            "synth.mrope.image_grids_i32": np.array(grids, dtype=np.int32),
            "synth.mrope.position_ids_3d_i32": pos_3d,
            "synth.mrope.position_delta_i32": np.array([delta], dtype=np.int32),
        }
    )
    tensors.update(_export_block_weights("synth.blocks.0", blk0_w))
    tensors.update(_export_block_weights("synth.blocks.1", blk1_w))
    return tensors


def _build_image_dsp_shard(seed: int) -> dict[str, np.ndarray]:
    in_dims = np.array(_SMART_RESIZE_TEST_CASES, dtype=np.int32)
    out_dims = np.array([smart_resize_qwen4(h, w) for h, w in _SMART_RESIZE_TEST_CASES], dtype=np.int32)

    rgb = _make_deterministic_rgb8(64, 96, seed + 101)
    alpha = np.linspace(0, 255, 96, dtype=np.uint8)[None, :]
    alpha_2d = np.broadcast_to(alpha, (64, 96)).copy()
    alpha_2d[:12, :] = 0
    alpha_2d[52:, :] = 255
    rgba8 = np.ascontiguousarray(np.concatenate([rgb, alpha_2d[:, :, None]], axis=-1), dtype=np.uint8)
    # AlphaPolicy::DiscardRgb8 drops alpha verbatim without compositing over white.
    discard_rgb8 = np.ascontiguousarray(rgba8[:, :, :QWEN4_VIT_IN_CHANNELS], dtype=np.uint8)
    discard_patches = qwen_patch_rows_ref(discard_rgb8, fold_temporal=True)

    return {
        "dsp.smart_resize_in_hw_i32": in_dims,
        "dsp.smart_resize_out_hw_i32": out_dims,
        "dsp.discard_rgb8.rgba8_in_u8": rgba8,
        "dsp.discard_rgb8.rgb8_ref_u8": discard_rgb8,
        "dsp.discard_rgb8.patch_rows_folded_f32": discard_patches,
    }


def _load_visual_state_dict(
    weight_map: dict[str, Path],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    prefixed = sorted(name for name in weight_map if name.startswith(QWEN4_VISUAL_PREFIX))
    unprefixed = sorted(name for name in weight_map if name.startswith(QWEN4_UNPREFIXED_VISUAL_PREFIX))
    if prefixed and unprefixed:
        raise GoldenError(
            f"checkpoint mixes '{QWEN4_VISUAL_PREFIX}' and '{QWEN4_UNPREFIXED_VISUAL_PREFIX}' visual prefixes"
        )
    if prefixed:
        prefix, matching = QWEN4_VISUAL_PREFIX, prefixed
    elif unprefixed:
        prefix, matching = QWEN4_UNPREFIXED_VISUAL_PREFIX, unprefixed
    else:
        raise GoldenError(
            f"no visual tensors matching prefix '{QWEN4_VISUAL_PREFIX}' or "
            f"'{QWEN4_UNPREFIXED_VISUAL_PREFIX}' in checkpoint"
        )
    by_shard: dict[Path, list[str]] = {}
    for name in matching:
        by_shard.setdefault(weight_map[name], []).append(name)
    state: dict[str, torch.Tensor] = {}
    for shard_path, names in by_shard.items():
        with safe_open(str(shard_path), framework="pt", device=str(device)) as reader:
            for full_name in names:
                state[full_name[len(prefix) :]] = reader.get_tensor(full_name)
    return state


def _load_hf_visual_model(input_root: Path, device: torch.device) -> _VisionModelLike:
    raw_cfg = _QWEN4_CFG_MOD.Qwen4MoeConfig.from_pretrained(input_root)
    vision_cfg = raw_cfg.vision_config
    if vision_cfg is None:
        raise GoldenError("checkpoint config missing vision_config")
    vision_cfg._attn_implementation = "eager"  # noqa: SLF001

    weight_map = load_checkpoint_weight_map(input_root)
    with _TORCH.device("meta"):
        visual: _VisionModelLike = _QWEN4_MODELING_MOD.Qwen4MoeVisionModel(vision_cfg)
    visual.load_state_dict(_load_visual_state_dict(weight_map, device), strict=True, assign=True)
    visual.rotary_emb = _QWEN4_MODELING_MOD.Qwen4MoeVisionRotaryEmbedding(vision_cfg).to(device)
    visual.eval()
    return visual


def _make_tensor_output_hook(
    captured: dict[str, torch.Tensor],
    key: str,
) -> Callable[[torch.nn.Module, tuple[object, ...], object], None]:
    def _hook(_mod: torch.nn.Module, _inp: tuple[object, ...], out: object) -> None:
        raw = out[0] if isinstance(out, tuple) and out else out
        if not isinstance(raw, _TORCH.Tensor):
            raise GoldenError(f"unexpected non-tensor hook output for '{key}'")
        captured[key] = raw.detach()

    return _hook


def _run_hf_visual_traced(
    visual: _VisionModelLike,
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    valid_blocks: Sequence[int],
) -> tuple[_VisionOutputLike, dict[str, torch.Tensor]]:
    captured: dict[str, torch.Tensor] = {}
    handles: list[RemovableHandle] = [
        visual.patch_embed.register_forward_hook(_make_tensor_output_hook(captured, "patch_embed_out")),
        *(
            visual.blocks[idx].register_forward_hook(_make_tensor_output_hook(captured, f"blocks.{idx}.out"))
            for idx in valid_blocks
        ),
    ]
    try:
        with _TORCH.inference_mode():
            vis_out = visual(pixel_values, grid_thw=grid_thw)
    finally:
        for handle in handles:
            handle.remove()
    return vis_out, captured


def _capture_hf_vit_shard(
    hf_model_dir: Path,
    *,
    seed: int,
    device: str,
    trace_blocks: Sequence[int] = DEFAULT_HF_VIT_TRACE_BLOCKS,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    _require_qwen4_hf_deps("generate-qwen4-vit-ref --hf-model-dir")
    input_root = hf_model_dir.resolve()
    if not input_root.is_dir():
        raise GoldenError(f"hf_model_dir does not exist: {input_root}")

    torch_device = _resolve_torch_device_for(device, _TORCH)
    visual = _load_hf_visual_model(input_root, torch_device)

    rgb0 = _make_deterministic_rgb8(128, 160, seed + 201)
    rgb1 = _make_deterministic_rgb8(64, 96, seed + 202)
    grids: list[tuple[int, int]] = [(8, 10), (4, 6)]
    patches_np = np.concatenate(
        [qwen_patch_rows_ref(rgb0, fold_temporal=False), qwen_patch_rows_ref(rgb1, fold_temporal=False)],
        axis=0,
    )
    pixel_values = _TORCH.from_numpy(patches_np).to(device=torch_device, dtype=_TORCH.bfloat16)
    grid_thw = _TORCH.tensor([[1, 8, 10], [1, 4, 6]], device=torch_device, dtype=_TORCH.long)
    valid_blocks = [idx for idx in trace_blocks if 0 <= idx < len(visual.blocks)]
    vis_out, captured = _run_hf_visual_traced(visual, pixel_values, grid_thw, valid_blocks)

    prompt_ids = [
        248045,
        846,
        198,
        QWEN4_VISION_START_TOKEN_ID,
        *([QWEN4_IMAGE_TOKEN_ID] * 20),
        QWEN4_VISION_END_TOKEN_ID,
        321,
        QWEN4_VISION_START_TOKEN_ID,
        *([QWEN4_IMAGE_TOKEN_ID] * 6),
        QWEN4_VISION_END_TOKEN_ID,
        248046,
    ]
    pos_3d, delta = compute_mrope_3d_positions(prompt_ids, grids)

    shard: dict[str, np.ndarray] = {
        "hf_vit.rgb8_img0": rgb0,
        "hf_vit.rgb8_img1": rgb1,
        "hf_vit.grid_thw_i32": np.array([[1, 8, 10], [1, 4, 6]], dtype=np.int32),
        "hf_vit.patch_embed_out_f32": captured["patch_embed_out"].cpu().float().numpy(),
        "hf_vit.last_hidden_state_f32": vis_out.last_hidden_state.detach().cpu().float().numpy(),
        "hf_vit.merger_out_f32": vis_out.pooler_output.detach().cpu().float().numpy(),
        "hf_vit.mrope.token_ids_i32": np.array(prompt_ids, dtype=np.int32),
        "hf_vit.mrope.position_ids_3d_i32": pos_3d,
        "hf_vit.mrope.position_delta_i32": np.array([delta], dtype=np.int32),
    }
    for idx in valid_blocks:
        shard[f"hf_vit.blocks.{idx}.out_f32"] = captured[f"blocks.{idx}.out"].cpu().float().numpy()

    meta = {
        "hf_checkpoint_revision": _default_revision_from_path(input_root),
        "hf_trace_blocks": ",".join(map(str, valid_blocks)),
        "torch_version": str(_TORCH.__version__),
        "transformers_version": str(_TRANSFORMERS.__version__),
    }
    return shard, meta


def generate_qwen4_vit_golden(  # noqa: PLR0913
    output_dir: Path,
    hf_model_dir: Path | None = None,
    *,
    seed: int = DEFAULT_QWEN4_VIT_SEED,
    repo_id: str = DEFAULT_QWEN4_VIT_REPO_ID,
    revision: str = DEFAULT_QWEN4_VIT_REVISION,
    device: str = "auto",
) -> dict[str, Any]:
    """Generate verified sharded QwenViT + smart_resize + DiscardRgb8 golden package."""
    shards: dict[str, dict[str, np.ndarray]] = {
        "synthetic_vit.safetensors": _build_synthetic_vit_shard(seed),
        "image_dsp.safetensors": _build_image_dsp_shard(seed),
    }
    metadata: dict[str, str] = {
        "seed": str(seed),
        "has_hf_vit": "true" if hf_model_dir is not None else "false",
        "smart_resize_factor": str(QWEN4_SMART_RESIZE_FACTOR),
        "smart_resize_min_pixels": str(QWEN4_SMART_RESIZE_MIN_PIXELS),
        "smart_resize_max_pixels": str(QWEN4_SMART_RESIZE_MAX_PIXELS),
        "smart_resize_max_aspect_ratio": str(QWEN4_SMART_RESIZE_MAX_ASPECT_RATIO),
        "image_token_id": str(QWEN4_IMAGE_TOKEN_ID),
    }
    if hf_model_dir is not None:
        hf_shard, hf_meta = _capture_hf_vit_shard(hf_model_dir, seed=seed, device=device)
        shards["hf_vit.safetensors"] = hf_shard
        metadata.update(hf_meta)

    return write_sharded_package(
        output_dir,
        shards=shards,
        repo_id=repo_id,
        revision=revision,
        metadata=metadata,
    )
