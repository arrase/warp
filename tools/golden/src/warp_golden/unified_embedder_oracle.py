"""Clean-room Hugging Face golden oracle for Gemma 4 12B UnifiedEmbedder (vision + audio + E2E)."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import ml_dtypes  # Registers NumPy's bfloat16 dtype needed by safetensors.numpy.
import numpy as np
from safetensors import safe_open

from warp_golden.activations import _eval_lm_head_streaming, _eval_lm_head_streaming_cuda
from warp_golden.package import (
    DEFAULT_QAT_REPO_ID,
    EMBED_TOKENS_TENSOR,
    FINAL_NORM_TENSOR,
    GoldenError,
    load_checkpoint_weight_map,
    write_sharded_package,
)

if TYPE_CHECKING:
    import torch
    from torch.utils.hooks import RemovableHandle
    from transformers.models.gemma4_unified.configuration_gemma4_unified import (
        Gemma4UnifiedAudioConfig,
        Gemma4UnifiedConfig,
        Gemma4UnifiedTextConfig,
        Gemma4UnifiedVisionConfig,
    )
    from transformers.models.gemma4_unified.feature_extraction_gemma4_unified import (
        Gemma4UnifiedAudioFeatureExtractor,
    )
    from transformers.models.gemma4_unified.image_processing_gemma4_unified import (
        Gemma4UnifiedImageProcessor,
    )
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        Gemma4UnifiedMultimodalEmbedder,
        Gemma4UnifiedVisionEmbedder,
    )

_PIL: Any
_PIL_IMAGE: Any
try:
    import PIL as _PIL_MOD
    from PIL import Image as _PilImage

    _PIL = _PIL_MOD
    _PIL_IMAGE = _PilImage
except ModuleNotFoundError:
    _PIL = None
    _PIL_IMAGE = None

_TORCH: Any
try:
    import torch as _torch_mod

    _TORCH = _torch_mod
except ModuleNotFoundError:
    _TORCH = None

_TORCHVISION: Any
try:
    _TORCHVISION = importlib.import_module("torchvision")
except ModuleNotFoundError:
    _TORCHVISION = None

_TRANSFORMERS: Any
_UNIFIED_CFG_MOD: Any
_UNIFIED_IMG_PROC_MOD: Any
_UNIFIED_AUDIO_FE_MOD: Any
_UNIFIED_MODELING_MOD: Any
try:
    import transformers as _transformers_mod
    from transformers.models.gemma4_unified import (
        configuration_gemma4_unified as _unified_cfg_mod,
    )
    from transformers.models.gemma4_unified import (
        feature_extraction_gemma4_unified as _unified_audio_fe_mod,
    )
    from transformers.models.gemma4_unified import (
        image_processing_gemma4_unified as _unified_img_proc_mod,
    )
    from transformers.models.gemma4_unified import (
        modeling_gemma4_unified as _unified_modeling_mod,
    )

    _TRANSFORMERS = _transformers_mod
    _UNIFIED_CFG_MOD = _unified_cfg_mod
    _UNIFIED_IMG_PROC_MOD = _unified_img_proc_mod
    _UNIFIED_AUDIO_FE_MOD = _unified_audio_fe_mod
    _UNIFIED_MODELING_MOD = _unified_modeling_mod
except ModuleNotFoundError:
    _TRANSFORMERS = None
    _UNIFIED_CFG_MOD = None
    _UNIFIED_IMG_PROC_MOD = None
    _UNIFIED_AUDIO_FE_MOD = None
    _UNIFIED_MODELING_MOD = None

DEFAULT_UNIFIED_EMBEDDER_REPO_ID = DEFAULT_QAT_REPO_ID
DEFAULT_UNIFIED_SEED = 20260419
HF_CACHE_MODEL_DIR = "models--google--gemma-4-12B-it-qat-q4_0-unquantized"

PATCH_SIZE = 16
POOLING_KERNEL_SIZE = 3
MODEL_PATCH_SIZE = PATCH_SIZE * POOLING_KERNEL_SIZE  # 48
MAX_SOFT_TOKENS = 280
AUDIO_SAMPLES_PER_TOKEN = 640
AUDIO_SAMPLE_RATE = 16_000
RGB_CHANNELS = 3
RGB_IMAGE_NDIM = 3
AUDIO_WAVEFORM_NDIM = 1
LOWVAR_CENTER = 128
LOWVAR_EDGE_PROB = 0.125
QUIET_AUDIO_STD = 1e-4

VISION_EMBEDDER_PREFIX = "model.vision_embedder."
EMBED_VISION_PREFIX = "model.embed_vision."
EMBED_AUDIO_PREFIX = "model.embed_audio."
TEXT_LAYER_PREFIX_FMT = "model.language_model.layers.{layer_idx}."

MEDIA_KIND_IMAGE_RGB8 = "image_rgb8"
MEDIA_KIND_AUDIO_PCM16K = "audio_pcm16k"
MEDIA_KIND_ID_IMAGE_RGB8 = 1
MEDIA_KIND_ID_AUDIO_PCM16K = 2
MM_TYPE_TEXT = 0
MM_TYPE_IMAGE = 1
MM_TYPE_AUDIO = 3

VISION_CASE_SPECS: tuple[tuple[str, int, int, str], ...] = (
    ("vis_textured", 240, 336, "textured"),
    ("vis_280", 672, 960, "textured"),
    ("vis_smooth_lowvar", 96, 96, "lowvar"),
)
AUDIO_CASE_SPECS: tuple[tuple[str, int, str], ...] = (
    ("aud_len1", 1, "signal"),
    ("aud_len160", 160, "signal"),
    ("aud_len639", 639, "signal"),
    ("aud_len640", 640, "signal"),
    ("aud_len641", 641, "signal"),
    ("aud_len1000", 1000, "signal"),
    ("aud_silence", 640, "silence"),
    ("aud_quiet", 1280, "quiet"),
    ("aud_30s", 480_000, "signal"),
)
E2E_CHUNKED_AUDIO_SAMPLES = 384_000  # 24 s -> 600 audio tokens (> 512 chunk boundary)
E2E_TRIMODAL_IMG0_SHAPE = (96, 144)
E2E_TRIMODAL_IMG1_SHAPE = (144, 96)
E2E_TRIMODAL_AUD0_SAMPLES = 1280
E2E_TRIMODAL_AUD1_SAMPLES = 641

_TWO_PI = 2.0 * math.pi
_SUPPORTED_DEVICES = frozenset({"auto", "cpu", "cuda"})


class _TokenizerProto(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> Sequence[int]:
        """Encode text into token IDs."""


@dataclass(frozen=True, slots=True)
class _UnifiedSubconfigs:
    vision: Gemma4UnifiedVisionConfig
    audio: Gemma4UnifiedAudioConfig
    text: Gemma4UnifiedTextConfig
    boi_token_id: int
    image_token_id: int
    eoi_token_id: int
    boa_token_id: int
    audio_token_id: int
    eoa_token_id: int


@dataclass(frozen=True, slots=True)
class _UnifiedEncoders:
    img_processor: Gemma4UnifiedImageProcessor
    audio_extractor: Gemma4UnifiedAudioFeatureExtractor
    embed_vision: Gemma4UnifiedVisionEmbedder
    embed_audio: Gemma4UnifiedMultimodalEmbedder
    device: torch.device


@dataclass(frozen=True, slots=True)
class _MediaSpanSpec:
    kind: str
    kind_id: int
    token_offset: int
    token_count: int
    tensor_key: str
    raw_array: np.ndarray
    embeds_bf16: np.ndarray


@dataclass(frozen=True, slots=True)
class _E2EPromptSpec:
    case_id: str
    prompt_tokens: list[int]
    media_spans: list[_MediaSpanSpec]


@dataclass(frozen=True, slots=True)
class _E2EForwardResult:
    embed_out_f32: np.ndarray
    lm_head_in_bf16: np.ndarray


def _require_unified_hf_deps(operation: str) -> None:
    missing = [
        name
        for name, mod in (
            ("pillow", _PIL),
            ("torch", _TORCH),
            ("torchvision", _TORCHVISION),
            ("transformers (gemma4_unified)", _UNIFIED_MODELING_MOD),
        )
        if mod is None
    ]
    if missing:
        joined = ", ".join(missing)
        raise GoldenError(
            f"{operation} requires the optional 'hf' extra (missing: {joined}); "
            "install with `uv sync --project tools --extra hf`"
        )


def resolve_default_gemma4_12b_snapshot() -> Path:
    """Resolve the local Hugging Face cache snapshot for gemma-4-12B-it-qat-q4_0-unquantized."""
    snapshots_dir = Path.home() / ".cache" / "huggingface" / "hub" / HF_CACHE_MODEL_DIR / "snapshots"
    if not snapshots_dir.is_dir():
        raise GoldenError(f"HF snapshot directory not found: {snapshots_dir}")
    candidates = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
    if not candidates:
        raise GoldenError(f"no snapshot found under {snapshots_dir}")
    return candidates[-1]


def _default_revision_from_path(input_root: Path) -> str:
    if input_root.parent.name == "snapshots":
        return input_root.name
    return "local"


def _resolve_torch_device(device: str) -> torch.device:
    if device not in _SUPPORTED_DEVICES:
        raise GoldenError(f"unsupported --device '{device}'; expected one of {sorted(_SUPPORTED_DEVICES)}")
    if device == "auto":
        resolved: torch.device = _TORCH.device("cuda" if _TORCH.cuda.is_available() else "cpu")
        return resolved
    if device == "cuda" and not _TORCH.cuda.is_available():
        raise GoldenError("--device cuda requested, but torch.cuda.is_available() is False")
    resolved_explicit: torch.device = _TORCH.device(device)
    return resolved_explicit


def _bf16_tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    u16 = tensor.detach().to(device="cpu", dtype=_TORCH.bfloat16).contiguous().view(_TORCH.uint16).numpy()
    return np.ascontiguousarray(u16).view(ml_dtypes.bfloat16)


def _make_textured_rgb8(height: int, width: int, seed: int) -> np.ndarray:
    """Build deterministic asymmetric textured RGB8 [H, W, 3] catching (x, y) axis swaps."""
    rng = np.random.default_rng(seed)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
    xs = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]

    r = np.clip(np.round(255.0 * (0.70 * xs + 0.30 * np.sin(11.0 * ys) ** 2)), 0, 255)
    g = np.clip(np.round(255.0 * (0.60 * ys + 0.40 * np.cos(7.0 * xs + 0.5 * ys) ** 2)), 0, 255)
    b = np.clip(np.round(255.0 * (0.55 * (1.0 - xs) + 0.45 * np.sin(5.0 * xs + 9.0 * ys) ** 2)), 0, 255)
    noise = rng.integers(-20, 21, size=(height, width, RGB_CHANNELS), dtype=np.int16)
    img = np.stack([r, g, b], axis=-1).astype(np.int16) + noise
    out: np.ndarray = np.ascontiguousarray(np.clip(img, 0, 255), dtype=np.uint8)

    bh = max(1, min(height // 4, 32))
    bw = max(1, min(width // 4, 32))
    out[:bh, :bw] = np.array([250, 20, 20], dtype=np.uint8)
    out[:bh, width - bw :] = np.array([20, 240, 30], dtype=np.uint8)
    out[height - bh :, :bw] = np.array([30, 40, 245], dtype=np.uint8)
    out[height - bh :, width - bw :] = np.array([245, 230, 25], dtype=np.uint8)
    return out


def _make_lowvar_rgb8(height: int, width: int, seed: int) -> np.ndarray:
    """Build low-variance RGB8 [H, W, 3] clustered at 128 +/- 1 (std ~= 0.002 in [0, 1])."""
    rng = np.random.default_rng(seed)
    u = rng.random((height, width, RGB_CHANNELS))
    out = np.full((height, width, RGB_CHANNELS), LOWVAR_CENTER, dtype=np.uint8)
    out[u < LOWVAR_EDGE_PROB] = LOWVAR_CENTER - 1
    out[u > 1.0 - LOWVAR_EDGE_PROB] = LOWVAR_CENTER + 1
    return np.ascontiguousarray(out, dtype=np.uint8)


def _make_audio_waveform(length: int, kind: str, seed: int) -> np.ndarray:
    """Synthesize deterministic 16 kHz mono F32 audio waveform."""
    if length <= 0:
        raise GoldenError(f"audio length must be positive, got {length}")
    if kind == "silence":
        return np.zeros(length, dtype=np.float32)
    if kind == "quiet":
        rng = np.random.default_rng(seed)
        return np.ascontiguousarray(rng.normal(0.0, QUIET_AUDIO_STD, size=length), dtype=np.float32)
    if kind != "signal":
        raise GoldenError(f"unsupported audio fixture kind '{kind}'")

    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64) / float(AUDIO_SAMPLE_RATE)
    envelope = 0.55 + 0.45 * np.sin(_TWO_PI * 3.7 * t + 0.3)
    base = (
        0.45 * np.cos(_TWO_PI * 185.0 * t + 0.15)
        + 0.28 * np.sin(_TWO_PI * 640.0 * t + 0.6)
        + 0.18 * np.sin(_TWO_PI * 1720.0 * t + 1.1)
        + 0.09 * np.sin(_TWO_PI * 3910.0 * t + 1.9)
    )
    noise = rng.normal(0.0, 0.025, size=length)
    raw = envelope * base + noise
    peak = float(np.max(np.abs(raw)))
    scaled = raw * (0.85 / peak) if peak > 0.0 else raw
    return np.ascontiguousarray(scaled, dtype=np.float32)


def _extract_unified_subconfigs(cfg: Gemma4UnifiedConfig) -> _UnifiedSubconfigs:
    vision_cfg = cfg.vision_config
    audio_cfg = cfg.audio_config
    text_cfg = cfg.text_config
    if not isinstance(vision_cfg, _UNIFIED_CFG_MOD.Gemma4UnifiedVisionConfig):
        raise GoldenError("checkpoint config missing Gemma4UnifiedVisionConfig")
    if not isinstance(audio_cfg, _UNIFIED_CFG_MOD.Gemma4UnifiedAudioConfig):
        raise GoldenError("checkpoint config missing Gemma4UnifiedAudioConfig")
    if not isinstance(text_cfg, _UNIFIED_CFG_MOD.Gemma4UnifiedTextConfig):
        raise GoldenError("checkpoint config missing Gemma4UnifiedTextConfig")

    token_fields = (
        ("boi_token_id", cfg.boi_token_id),
        ("image_token_id", cfg.image_token_id),
        ("eoi_token_id", cfg.eoi_token_id),
        ("boa_token_id", cfg.boa_token_id),
        ("audio_token_id", cfg.audio_token_id),
        ("eoa_token_index", cfg.eoa_token_index),
    )
    resolved_ids: dict[str, int] = {}
    for field_name, val in token_fields:
        if val is None:
            raise GoldenError(f"checkpoint config missing {field_name}")
        resolved_ids[field_name] = int(val)

    return _UnifiedSubconfigs(
        vision=vision_cfg,
        audio=audio_cfg,
        text=text_cfg,
        boi_token_id=resolved_ids["boi_token_id"],
        image_token_id=resolved_ids["image_token_id"],
        eoi_token_id=resolved_ids["eoi_token_id"],
        boa_token_id=resolved_ids["boa_token_id"],
        audio_token_id=resolved_ids["audio_token_id"],
        eoa_token_id=resolved_ids["eoa_token_index"],
    )


def _load_prefixed_state_dict(
    weight_map: dict[str, Path],
    prefix: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    matching = sorted(name for name in weight_map if name.startswith(prefix))
    if not matching:
        raise GoldenError(f"no tensors matching prefix '{prefix}' in checkpoint")

    by_shard: dict[Path, list[str]] = {}
    for name in matching:
        by_shard.setdefault(weight_map[name], []).append(name)

    state: dict[str, torch.Tensor] = {}
    for shard_path, names in by_shard.items():
        with safe_open(str(shard_path), framework="pt", device=str(device)) as reader:
            for full_name in names:
                state[full_name[len(prefix) :]] = reader.get_tensor(full_name)
    return state


def _load_unified_embedder_modules(
    subcfg: _UnifiedSubconfigs,
    weight_map: dict[str, Path],
    device: torch.device,
) -> tuple[Gemma4UnifiedVisionEmbedder, Gemma4UnifiedMultimodalEmbedder]:
    with _TORCH.device("meta"):
        embed_vision: Gemma4UnifiedVisionEmbedder = _UNIFIED_MODELING_MOD.Gemma4UnifiedVisionEmbedder(
            subcfg.vision, subcfg.text
        )
        embed_audio: Gemma4UnifiedMultimodalEmbedder = _UNIFIED_MODELING_MOD.Gemma4UnifiedMultimodalEmbedder(
            subcfg.audio, subcfg.text
        )

    vis_state = _load_prefixed_state_dict(weight_map, VISION_EMBEDDER_PREFIX, device)
    vis_proj_state = _load_prefixed_state_dict(weight_map, EMBED_VISION_PREFIX, device)
    for rel_name, tensor in vis_proj_state.items():
        vis_state[f"multimodal_embedder.{rel_name}"] = tensor
    aud_state = _load_prefixed_state_dict(weight_map, EMBED_AUDIO_PREFIX, device)

    embed_vision.load_state_dict(vis_state, strict=True, assign=True)
    embed_audio.load_state_dict(aud_state, strict=True, assign=True)
    embed_vision.train(mode=False)
    embed_audio.train(mode=False)
    return embed_vision, embed_audio


def _direct_48x48x3_bf16_and_pos(rgb8: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute direct contiguous 48x48x3 HWC raster patches in BF16 [0, 1] and (x, y) positions."""
    if rgb8.ndim != RGB_IMAGE_NDIM or rgb8.shape[2] != RGB_CHANNELS:
        raise GoldenError(f"expected RGB8 image [H, W, 3], got shape {list(rgb8.shape)}")
    height, width = int(rgb8.shape[0]), int(rgb8.shape[1])
    if height % MODEL_PATCH_SIZE != 0 or width % MODEL_PATCH_SIZE != 0:
        raise GoldenError(f"image dimensions ({height}, {width}) must be multiples of {MODEL_PATCH_SIZE}")

    gh = height // MODEL_PATCH_SIZE
    gw = width // MODEL_PATCH_SIZE
    patches_u8 = np.ascontiguousarray(
        rgb8.reshape(gh, MODEL_PATCH_SIZE, gw, MODEL_PATCH_SIZE, RGB_CHANNELS)
        .transpose(0, 2, 1, 3, 4)
        .reshape(gh * gw, MODEL_PATCH_SIZE * MODEL_PATCH_SIZE * RGB_CHANNELS)
    )
    patches_bf16: torch.Tensor = (_TORCH.from_numpy(patches_u8).float() / 255.0).to(dtype=_TORCH.bfloat16)

    xs = _TORCH.arange(gw, device="cpu", dtype=_TORCH.long)
    ys = _TORCH.arange(gh, device="cpu", dtype=_TORCH.long)
    grid_x, grid_y = _TORCH.meshgrid(xs, ys, indexing="xy")
    positions: torch.Tensor = _TORCH.stack([grid_x, grid_y], dim=-1).reshape(gh * gw, 2)
    return patches_bf16, positions


def _make_output_hook(
    captured: dict[str, torch.Tensor],
    key: str,
) -> Callable[[torch.nn.Module, tuple[object, ...], torch.Tensor | tuple[object, ...]], None]:
    def _fn(_mod: torch.nn.Module, _inp: tuple[object, ...], out: torch.Tensor | tuple[object, ...]) -> None:
        raw: object = out[0] if isinstance(out, tuple) and out else out
        if not isinstance(raw, _TORCH.Tensor):
            raise GoldenError(f"unexpected non-tensor hook output for '{key}'")
        captured[key] = raw.detach()

    return _fn


def _make_input_hook(
    captured: dict[str, torch.Tensor],
    key: str,
) -> Callable[[torch.nn.Module, tuple[object, ...]], None]:
    def _fn(_mod: torch.nn.Module, inp: tuple[object, ...]) -> None:
        if not inp or not isinstance(inp[0], _TORCH.Tensor):
            raise GoldenError(f"unexpected non-tensor hook input for '{key}'")
        captured[key] = inp[0].detach()

    return _fn


def _capture_vision_case(
    img_processor: Gemma4UnifiedImageProcessor,
    embed_vision: Gemma4UnifiedVisionEmbedder,
    rgb8: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Run HF Gemma4UnifiedImageProcessor + Gemma4UnifiedVisionEmbedder and extract bisectable BF16 traces."""
    pil_im = _PIL_IMAGE.fromarray(rgb8, mode="RGB")
    feat = img_processor.preprocess(images=pil_im, do_resize=False, return_tensors="pt")
    pixel_values: torch.Tensor = feat["pixel_values"]
    position_ids: torch.Tensor = feat["image_position_ids"]
    valid_mask = (position_ids != -1).all(dim=-1)

    expected_tokens = (int(rgb8.shape[0]) // MODEL_PATCH_SIZE) * (int(rgb8.shape[1]) // MODEL_PATCH_SIZE)
    got_tokens = int(feat["num_soft_tokens_per_image"][0])
    if got_tokens != expected_tokens:
        raise GoldenError(
            f"Gemma4UnifiedImageProcessor soft token count mismatch: expected {expected_tokens}, got {got_tokens}"
        )

    direct_bf16, direct_pos = _direct_48x48x3_bf16_and_pos(rgb8)
    hf_raw_bf16 = pixel_values[valid_mask].to(dtype=_TORCH.bfloat16).cpu()
    hf_pos = position_ids[valid_mask].to(dtype=_TORCH.long).cpu()
    if not bool(_TORCH.equal(hf_raw_bf16, direct_bf16)):
        raise GoldenError("HF patches_merge output is not bit-exact with direct 48x48x3 HWC raster patches")
    if not bool(_TORCH.equal(hf_pos, direct_pos)):
        raise GoldenError("HF merged image_position_ids mismatch direct (x, y) grid coordinates")

    captured: dict[str, torch.Tensor] = {}
    handles: list[RemovableHandle] = [
        embed_vision.patch_ln1.register_forward_hook(_make_output_hook(captured, "after_ln1")),
        embed_vision.patch_dense.register_forward_hook(_make_output_hook(captured, "after_dense")),
        embed_vision.patch_ln2.register_forward_hook(_make_output_hook(captured, "after_ln2")),
        embed_vision.pos_norm.register_forward_pre_hook(_make_input_hook(captured, "after_add_pos")),
        embed_vision.pos_norm.register_forward_hook(_make_output_hook(captured, "after_pos_norm")),
        embed_vision.multimodal_embedder.embedding_pre_projection_norm.register_forward_hook(
            _make_output_hook(captured, "after_rmsnorm")
        ),
    ]

    try:
        with _TORCH.inference_mode():
            vis_out = embed_vision(
                pixel_values.to(device=device),
                position_ids.to(device=device),
                return_dict=True,
            )
            pooler_out: torch.Tensor = vis_out.pooler_output
    finally:
        for handle in handles:
            handle.remove()

    valid_cpu = valid_mask.cpu()
    return {
        "rgb8": np.ascontiguousarray(rgb8, dtype=np.uint8),
        "raw_48x48x3_bf16": _bf16_tensor_to_numpy(hf_raw_bf16),
        "after_ln1": _bf16_tensor_to_numpy(captured["after_ln1"].cpu()[valid_cpu]),
        "after_dense": _bf16_tensor_to_numpy(captured["after_dense"].cpu()[valid_cpu]),
        "after_ln2": _bf16_tensor_to_numpy(captured["after_ln2"].cpu()[valid_cpu]),
        "after_add_pos": _bf16_tensor_to_numpy(captured["after_add_pos"].cpu()[valid_cpu]),
        "after_pos_norm": _bf16_tensor_to_numpy(captured["after_pos_norm"].cpu()[valid_cpu]),
        "after_rmsnorm": _bf16_tensor_to_numpy(captured["after_rmsnorm"].cpu()[valid_cpu]),
        "vision_embeds": _bf16_tensor_to_numpy(pooler_out.cpu()[valid_cpu]),
    }


def _capture_audio_case(
    audio_extractor: Gemma4UnifiedAudioFeatureExtractor,
    embed_audio: Gemma4UnifiedMultimodalEmbedder,
    pcm16k: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Run HF Gemma4UnifiedAudioFeatureExtractor + Gemma4UnifiedMultimodalEmbedder."""
    if pcm16k.ndim != AUDIO_WAVEFORM_NDIM or pcm16k.shape[0] <= 0:
        raise GoldenError(f"expected non-empty 1D F32 waveform, got shape {list(pcm16k.shape)}")
    wav_f32 = np.ascontiguousarray(pcm16k, dtype=np.float32)
    expected_tokens = (int(wav_f32.shape[0]) + AUDIO_SAMPLES_PER_TOKEN - 1) // AUDIO_SAMPLES_PER_TOKEN

    feat = audio_extractor(wav_f32, return_tensors="pt")
    input_features: torch.Tensor = feat["input_features"]
    input_mask: torch.Tensor = feat["input_features_mask"]
    if tuple(input_features.shape) != (1, expected_tokens, AUDIO_SAMPLES_PER_TOKEN):
        raise GoldenError(
            f"Gemma4UnifiedAudioFeatureExtractor shape mismatch: "
            f"expected (1, {expected_tokens}, {AUDIO_SAMPLES_PER_TOKEN}), got {tuple(input_features.shape)}"
        )
    if not bool(input_mask.all().item()):
        raise GoldenError("Gemma4UnifiedAudioFeatureExtractor produced unexpected padding mask entries")

    captured: dict[str, torch.Tensor] = {}
    handle: RemovableHandle = embed_audio.embedding_pre_projection_norm.register_forward_hook(
        _make_output_hook(captured, "after_rmsnorm")
    )
    try:
        with _TORCH.inference_mode():
            audio_embeds: torch.Tensor = embed_audio(input_features.to(device=device))
    finally:
        handle.remove()

    return {
        "pcm16k": wav_f32,
        "after_rmsnorm": _bf16_tensor_to_numpy(captured["after_rmsnorm"].cpu()[0]),
        "audio_embeds": _bf16_tensor_to_numpy(audio_embeds.cpu()[0]),
    }


class _E2EPromptBuilder:
    def __init__(self, case_id: str, tokenizer: _TokenizerProto, subcfg: _UnifiedSubconfigs) -> None:
        self._case_id = case_id
        self._tokenizer = tokenizer
        self._subcfg = subcfg
        self._tokens: list[int] = []
        self._spans: list[_MediaSpanSpec] = []

    def add_text(self, text: str) -> None:
        self._tokens.extend(int(tid) for tid in self._tokenizer.encode(text, add_special_tokens=False))

    def add_image(self, rgb8: np.ndarray, vision_embeds_bf16: np.ndarray) -> None:
        count = int(vision_embeds_bf16.shape[0])
        self._tokens.append(self._subcfg.boi_token_id)
        offset = len(self._tokens)
        self._tokens.extend([self._subcfg.image_token_id] * count)
        self._tokens.append(self._subcfg.eoi_token_id)
        idx = len(self._spans)
        self._spans.append(
            _MediaSpanSpec(
                kind=MEDIA_KIND_IMAGE_RGB8,
                kind_id=MEDIA_KIND_ID_IMAGE_RGB8,
                token_offset=offset,
                token_count=count,
                tensor_key=f"e2e.{self._case_id}.media.{idx}.rgb8",
                raw_array=np.ascontiguousarray(rgb8, dtype=np.uint8),
                embeds_bf16=vision_embeds_bf16,
            )
        )

    def add_audio(self, pcm16k: np.ndarray, audio_embeds_bf16: np.ndarray) -> None:
        count = int(audio_embeds_bf16.shape[0])
        self._tokens.append(self._subcfg.boa_token_id)
        offset = len(self._tokens)
        self._tokens.extend([self._subcfg.audio_token_id] * count)
        self._tokens.append(self._subcfg.eoa_token_id)
        idx = len(self._spans)
        self._spans.append(
            _MediaSpanSpec(
                kind=MEDIA_KIND_AUDIO_PCM16K,
                kind_id=MEDIA_KIND_ID_AUDIO_PCM16K,
                token_offset=offset,
                token_count=count,
                tensor_key=f"e2e.{self._case_id}.media.{idx}.pcm16k",
                raw_array=np.ascontiguousarray(pcm16k, dtype=np.float32),
                embeds_bf16=audio_embeds_bf16,
            )
        )

    def build(self) -> _E2EPromptSpec:
        return _E2EPromptSpec(case_id=self._case_id, prompt_tokens=self._tokens, media_spans=self._spans)


def _build_e2e_prompts(
    input_root: Path,
    subcfg: _UnifiedSubconfigs,
    encoders: _UnifiedEncoders,
    vis_textured_trace: dict[str, np.ndarray],
    *,
    seed: int,
) -> list[_E2EPromptSpec]:
    tokenizer: _TokenizerProto = _TRANSFORMERS.AutoTokenizer.from_pretrained(input_root)

    # 1. e2e_image: text + vis_textured (35 tokens) + text
    img_builder = _E2EPromptBuilder("e2e_image", tokenizer, subcfg)
    img_builder.add_text("<bos><|turn>user\n")
    img_builder.add_image(vis_textured_trace["rgb8"], vis_textured_trace["vision_embeds"])
    img_builder.add_text(
        "Describe the main colors and geometric regions visible in this image.<turn|>\n"
        "<|turn>model\n<|channel>thought\n<channel|>"
        "The image shows distinct colored corners and smooth textured gradients."
    )

    # 2. e2e_audio_chunked: text + 600-token causal audio (24 s) + text
    aud_chunked_pcm = _make_audio_waveform(E2E_CHUNKED_AUDIO_SAMPLES, "signal", seed + 500)
    aud_chunked_trace = _capture_audio_case(
        encoders.audio_extractor, encoders.embed_audio, aud_chunked_pcm, encoders.device
    )
    aud_builder = _E2EPromptBuilder("e2e_audio_chunked", tokenizer, subcfg)
    aud_builder.add_text("<bos><|turn>user\n")
    aud_builder.add_audio(aud_chunked_trace["pcm16k"], aud_chunked_trace["audio_embeds"])
    aud_builder.add_text(
        "Summarize the acoustic tones and cadence in this audio clip.<turn|>\n"
        "<|turn>model\n<|channel>thought\n<channel|>"
        "The recording contains a modulated harmonic signal with steady rhythmic variation."
    )

    # 3. e2e_trimodal: interleaved text + image0 + audio0 + image1 + audio1 + text
    tri_img0_trace = _capture_vision_case(
        encoders.img_processor,
        encoders.embed_vision,
        _make_textured_rgb8(*E2E_TRIMODAL_IMG0_SHAPE, seed + 601),
        encoders.device,
    )
    tri_img1_trace = _capture_vision_case(
        encoders.img_processor,
        encoders.embed_vision,
        _make_textured_rgb8(*E2E_TRIMODAL_IMG1_SHAPE, seed + 602),
        encoders.device,
    )
    tri_aud0_trace = _capture_audio_case(
        encoders.audio_extractor,
        encoders.embed_audio,
        _make_audio_waveform(E2E_TRIMODAL_AUD0_SAMPLES, "signal", seed + 603),
        encoders.device,
    )
    tri_aud1_trace = _capture_audio_case(
        encoders.audio_extractor,
        encoders.embed_audio,
        _make_audio_waveform(E2E_TRIMODAL_AUD1_SAMPLES, "signal", seed + 604),
        encoders.device,
    )

    tri_builder = _E2EPromptBuilder("e2e_trimodal", tokenizer, subcfg)
    tri_builder.add_text("<bos><|turn>user\nFirst image: ")
    tri_builder.add_image(tri_img0_trace["rgb8"], tri_img0_trace["vision_embeds"])
    tri_builder.add_text(" First clip: ")
    tri_builder.add_audio(tri_aud0_trace["pcm16k"], tri_aud0_trace["audio_embeds"])
    tri_builder.add_text(" Second image: ")
    tri_builder.add_image(tri_img1_trace["rgb8"], tri_img1_trace["vision_embeds"])
    tri_builder.add_text(" Second clip: ")
    tri_builder.add_audio(tri_aud1_trace["pcm16k"], tri_aud1_trace["audio_embeds"])
    tri_builder.add_text(
        " Compare both images and audio clips.<turn|>\n"
        "<|turn>model\n<|channel>thought\n<channel|>"
        "The two images differ in orientation and palette while the two clips differ in length."
    )

    return [img_builder.build(), aud_builder.build(), tri_builder.build()]


def _build_prompt_inputs_embeds(
    subcfg: _UnifiedSubconfigs,
    weight_map: dict[str, Path],
    prompt: _E2EPromptSpec,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build scaled text embeddings with unscaled multimodal embeddings scattered into placeholder slots."""
    pad_token_id = 0 if subcfg.text.pad_token_id is None else int(subcfg.text.pad_token_id)
    placeholder_ids = {subcfg.image_token_id, subcfg.audio_token_id}
    llm_ids = [pad_token_id if tok in placeholder_ids else tok for tok in prompt.prompt_tokens]

    unique_ids = sorted(set(llm_ids))
    id_to_row = {tok: idx for idx, tok in enumerate(unique_ids)}

    embed_shard = weight_map[EMBED_TOKENS_TENSOR]
    with safe_open(str(embed_shard), framework="pt", device="cpu") as reader:
        embed_slice = reader.get_slice(EMBED_TOKENS_TENSOR)
        rows = [embed_slice[tok : tok + 1, :] for tok in unique_ids]
    table = _TORCH.cat(rows, dim=0).to(device=device, dtype=_TORCH.bfloat16)

    gather_idx = _TORCH.tensor([id_to_row[tok] for tok in llm_ids], device=device, dtype=_TORCH.long)
    embed_scale = _TORCH.tensor(float(subcfg.text.hidden_size) ** 0.5, device=device, dtype=_TORCH.bfloat16)
    inputs_embeds: torch.Tensor = table[gather_idx] * embed_scale

    scattered_image = 0
    scattered_audio = 0
    for span in prompt.media_spans:
        expected_tok = subcfg.image_token_id if span.kind == MEDIA_KIND_IMAGE_RGB8 else subcfg.audio_token_id
        slot_tokens = prompt.prompt_tokens[span.token_offset : span.token_offset + span.token_count]
        if len(slot_tokens) != span.token_count or any(tid != expected_tok for tid in slot_tokens):
            raise GoldenError(f"{prompt.case_id}: placeholder token mismatch for span at offset {span.token_offset}")
        embeds_u16 = np.ascontiguousarray(span.embeds_bf16.view(np.uint16))
        embeds_t = _TORCH.from_numpy(embeds_u16).view(_TORCH.bfloat16).to(device=device)
        if int(embeds_t.shape[0]) != span.token_count:
            raise GoldenError(
                f"{prompt.case_id}: media embed count {int(embeds_t.shape[0])} != token_count {span.token_count}"
            )
        inputs_embeds[span.token_offset : span.token_offset + span.token_count] = embeds_t
        if span.kind == MEDIA_KIND_IMAGE_RGB8:
            scattered_image += span.token_count
        else:
            scattered_audio += span.token_count

    expected_image = sum(1 for tok in prompt.prompt_tokens if tok == subcfg.image_token_id)
    expected_audio = sum(1 for tok in prompt.prompt_tokens if tok == subcfg.audio_token_id)
    if scattered_image != expected_image or scattered_audio != expected_audio:
        raise GoldenError(
            f"{prompt.case_id}: placeholder count mismatch "
            f"(img {scattered_image}/{expected_image}, aud {scattered_audio}/{expected_audio})"
        )

    mm_types = [
        MM_TYPE_IMAGE
        if tok == subcfg.image_token_id
        else (MM_TYPE_AUDIO if tok == subcfg.audio_token_id else MM_TYPE_TEXT)
        for tok in prompt.prompt_tokens
    ]
    mm_token_type_ids: torch.Tensor = _TORCH.tensor([mm_types], device=device, dtype=_TORCH.long)
    return inputs_embeds.unsqueeze(0), mm_token_type_ids


def _run_streaming_unified_text_forward(
    subcfg: _UnifiedSubconfigs,
    weight_map: dict[str, Path],
    prompts: Sequence[_E2EPromptSpec],
    device: torch.device,
) -> list[_E2EForwardResult]:
    """Stream 48 Gemma4UnifiedTextDecoderLayer blocks once across all E2E prompts on device."""
    text_cfg = subcfg.text
    text_cfg._attn_implementation = "eager"  # noqa: SLF001
    layer_types = text_cfg.layer_types
    if layer_types is None:
        raise GoldenError("Gemma4UnifiedTextConfig missing layer_types")

    rotary_emb = _UNIFIED_MODELING_MOD.Gemma4UnifiedTextRotaryEmbedding(text_cfg).to(device)
    unique_layer_types = set(layer_types)

    hidden_states_list: list[torch.Tensor] = []
    embed_out_f32_list: list[np.ndarray] = []
    pos_ids_list: list[torch.Tensor] = []
    pos_embs_list: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
    masks_list: list[dict[str, torch.Tensor | None]] = []
    shared_kv_list: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []

    for prompt in prompts:
        inputs_embeds, mm_token_type_ids = _build_prompt_inputs_embeds(subcfg, weight_map, prompt, device)
        seq_len = int(inputs_embeds.shape[1])
        position_ids = _TORCH.arange(seq_len, device=device, dtype=_TORCH.long).unsqueeze(0)
        block_seq_ids = _UNIFIED_MODELING_MOD.get_block_sequence_ids_for_mask(mm_token_type_ids, device=device)
        causal_mask_mapping = _UNIFIED_MODELING_MOD.create_masks_for_vision_model(
            config=text_cfg,
            inputs_embeds=inputs_embeds,
            attention_mask=None,
            cache=None,
            position_ids=position_ids,
            block_sequence_ids=block_seq_ids,
        )
        pos_embs = {lt: rotary_emb(inputs_embeds, position_ids, layer_type=lt) for lt in unique_layer_types}
        embed_out_f32_list.append(inputs_embeds[0].detach().cpu().float().numpy())
        hidden_states_list.append(inputs_embeds)
        pos_ids_list.append(position_ids)
        pos_embs_list.append(pos_embs)
        masks_list.append(causal_mask_mapping)
        shared_kv_list.append({})

    with _TORCH.inference_mode():
        for layer_idx in range(int(text_cfg.num_hidden_layers)):
            layer_type = layer_types[layer_idx]
            prefix = TEXT_LAYER_PREFIX_FMT.format(layer_idx=layer_idx)
            with _TORCH.device("meta"):
                layer = _UNIFIED_MODELING_MOD.Gemma4UnifiedTextDecoderLayer(text_cfg, layer_idx)
            layer_state = _load_prefixed_state_dict(weight_map, prefix, device)
            layer.load_state_dict(layer_state, strict=True, assign=True)
            layer.train(mode=False)

            for idx in range(len(prompts)):
                hidden_states_list[idx] = layer(
                    hidden_states_list[idx],
                    shared_kv_states=shared_kv_list[idx],
                    position_embeddings=pos_embs_list[idx][layer_type],
                    attention_mask=masks_list[idx][layer_type],
                    position_ids=pos_ids_list[idx],
                )

            del layer, layer_state
            if device.type == "cuda":
                _TORCH.cuda.empty_cache()

        final_norm = _UNIFIED_MODELING_MOD.Gemma4UnifiedRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        norm_shard = weight_map[FINAL_NORM_TENSOR]
        with safe_open(str(norm_shard), framework="pt", device=str(device)) as reader:
            final_norm.weight = _TORCH.nn.Parameter(reader.get_tensor(FINAL_NORM_TENSOR), requires_grad=False)

        results: list[_E2EForwardResult] = []
        for idx in range(len(prompts)):
            normed = final_norm(hidden_states_list[idx])[0]
            results.append(
                _E2EForwardResult(
                    embed_out_f32=embed_out_f32_list[idx],
                    lm_head_in_bf16=_bf16_tensor_to_numpy(normed),
                )
            )
        return results


def _collect_vision_shard(
    encoders: _UnifiedEncoders,
    *,
    seed: int,
    metadata: dict[str, str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    shard: dict[str, np.ndarray] = {}
    textured_trace: dict[str, np.ndarray] | None = None

    for idx, (case_id, height, width, kind) in enumerate(VISION_CASE_SPECS):
        rgb8 = (
            _make_lowvar_rgb8(height, width, seed + 100 + idx)
            if kind == "lowvar"
            else _make_textured_rgb8(height, width, seed + 100 + idx)
        )
        trace = _capture_vision_case(encoders.img_processor, encoders.embed_vision, rgb8, encoders.device)
        if case_id == "vis_textured":
            textured_trace = trace
        for suffix, arr in trace.items():
            shard[f"vision.{case_id}.{suffix}"] = arr
        metadata[f"vision.{case_id}.height"] = str(height)
        metadata[f"vision.{case_id}.width"] = str(width)
        metadata[f"vision.{case_id}.num_tokens"] = str(int(trace["vision_embeds"].shape[0]))

    if textured_trace is None:
        raise GoldenError("vis_textured vision case missing from VISION_CASE_SPECS")
    return shard, textured_trace


def _collect_audio_shard(
    encoders: _UnifiedEncoders,
    *,
    seed: int,
    metadata: dict[str, str],
) -> dict[str, np.ndarray]:
    shard: dict[str, np.ndarray] = {}
    for idx, (case_id, length, kind) in enumerate(AUDIO_CASE_SPECS):
        pcm16k = _make_audio_waveform(length, kind, seed + 200 + idx)
        trace = _capture_audio_case(encoders.audio_extractor, encoders.embed_audio, pcm16k, encoders.device)
        if kind == "silence" and (
            not bool(np.all(trace["after_rmsnorm"].astype(np.float32) == 0.0))
            or not bool(np.all(trace["audio_embeds"].astype(np.float32) == 0.0))
        ):
            raise GoldenError("aud_silence did not produce exact zero embeddings")
        for suffix, arr in trace.items():
            shard[f"audio.{case_id}.{suffix}"] = arr
        metadata[f"audio.{case_id}.num_samples"] = str(length)
        metadata[f"audio.{case_id}.num_tokens"] = str(int(trace["audio_embeds"].shape[0]))
    return shard


def _collect_e2e_shard(
    subcfg: _UnifiedSubconfigs,
    weight_map: dict[str, Path],
    prompt_outputs: Sequence[tuple[_E2EPromptSpec, _E2EForwardResult]],
    *,
    device: torch.device,
    metadata: dict[str, str],
) -> dict[str, np.ndarray]:
    shard: dict[str, np.ndarray] = {}
    eval_fn = _eval_lm_head_streaming_cuda if device.type == "cuda" else _eval_lm_head_streaming
    softcap = 0.0 if subcfg.text.final_logit_softcapping is None else float(subcfg.text.final_logit_softcapping)

    for prompt, fwd in prompt_outputs:
        target_ids = np.asarray(prompt.prompt_tokens[1:], dtype=np.int32)
        lm_eval = eval_fn(
            weight_map,
            fwd.lm_head_in_bf16,
            target_ids,
            softcap=softcap,
            logit_start=None,
        )

        prefix = f"e2e.{prompt.case_id}"
        shard[f"{prefix}.prompt_tokens"] = np.asarray(prompt.prompt_tokens, dtype=np.int32)
        shard[f"{prefix}.media_spans"] = np.asarray(
            [[sp.kind_id, sp.token_offset, sp.token_count] for sp in prompt.media_spans],
            dtype=np.int32,
        )
        shard[f"{prefix}.embed_out_f32"] = fwd.embed_out_f32
        shard[f"{prefix}.ref_logprobs"] = lm_eval.ref_target_logprobs
        shard[f"{prefix}.argmax_ids"] = lm_eval.ref_top1_ids
        shard[f"{prefix}.ref_metrics"] = np.asarray([lm_eval.ref_mean_nll, lm_eval.ref_ppl], dtype=np.float32)

        metadata[f"{prefix}.num_tokens"] = str(len(prompt.prompt_tokens))
        metadata[f"{prefix}.media_count"] = str(len(prompt.media_spans))
        for idx, sp in enumerate(prompt.media_spans):
            shard[sp.tensor_key] = sp.raw_array
            metadata[f"{prefix}.media.{idx}.kind"] = sp.kind
            metadata[f"{prefix}.media.{idx}.token_offset"] = str(sp.token_offset)
            metadata[f"{prefix}.media.{idx}.token_count"] = str(sp.token_count)
            metadata[f"{prefix}.media.{idx}.tensor_key"] = sp.tensor_key

    return shard


def capture_unified_embedder_package(  # noqa: PLR0913
    output_dir: Path,
    *,
    input_dir: Path | None = None,
    repo_id: str = DEFAULT_UNIFIED_EMBEDDER_REPO_ID,
    revision: str = "",
    seed: int = DEFAULT_UNIFIED_SEED,
    device: str = "auto",
) -> dict[str, Any]:
    """Capture bisectable HF BF16 Gemma 4 12B UnifiedEmbedder + trimodal E2E golden package."""
    _require_unified_hf_deps("capture-unified-embedder")
    input_root = (input_dir or resolve_default_gemma4_12b_snapshot()).resolve()
    if not input_root.is_dir():
        raise GoldenError(f"checkpoint directory does not exist: {input_root}")
    torch_device = _resolve_torch_device(device)

    cfg: Gemma4UnifiedConfig = _TRANSFORMERS.AutoConfig.from_pretrained(input_root)
    subcfg = _extract_unified_subconfigs(cfg)
    weight_map = load_checkpoint_weight_map(input_root)

    img_processor: Gemma4UnifiedImageProcessor = _UNIFIED_IMG_PROC_MOD.Gemma4UnifiedImageProcessor(
        patch_size=PATCH_SIZE,
        pooling_kernel_size=POOLING_KERNEL_SIZE,
        max_soft_tokens=MAX_SOFT_TOKENS,
    )
    audio_extractor: Gemma4UnifiedAudioFeatureExtractor = _UNIFIED_AUDIO_FE_MOD.Gemma4UnifiedAudioFeatureExtractor(
        audio_samples_per_token=AUDIO_SAMPLES_PER_TOKEN,
        sampling_rate=AUDIO_SAMPLE_RATE,
    )

    metadata: dict[str, str] = {
        "device": str(torch_device),
        "transformers_version": str(_TRANSFORMERS.__version__),
        "torch_version": str(_TORCH.__version__),
        "pillow_version": str(_PIL.__version__),
        "vision_case_ids": ",".join(spec[0] for spec in VISION_CASE_SPECS),
        "audio_case_ids": ",".join(spec[0] for spec in AUDIO_CASE_SPECS),
    }

    prev_tf32 = bool(_TORCH.backends.cuda.matmul.allow_tf32)
    _TORCH.backends.cuda.matmul.allow_tf32 = False
    try:
        embed_vision, embed_audio = _load_unified_embedder_modules(subcfg, weight_map, torch_device)
        encoders = _UnifiedEncoders(
            img_processor=img_processor,
            audio_extractor=audio_extractor,
            embed_vision=embed_vision,
            embed_audio=embed_audio,
            device=torch_device,
        )
        vision_shard, vis_textured_trace = _collect_vision_shard(encoders, seed=seed, metadata=metadata)
        audio_shard = _collect_audio_shard(encoders, seed=seed, metadata=metadata)
        e2e_prompts = _build_e2e_prompts(input_root, subcfg, encoders, vis_textured_trace, seed=seed)
        del encoders, embed_vision, embed_audio
        if torch_device.type == "cuda":
            _TORCH.cuda.empty_cache()

        fwd_results = _run_streaming_unified_text_forward(subcfg, weight_map, e2e_prompts, torch_device)
    finally:
        _TORCH.backends.cuda.matmul.allow_tf32 = prev_tf32
        if torch_device.type == "cuda":
            _TORCH.cuda.empty_cache()

    metadata["e2e_case_ids"] = ",".join(prompt.case_id for prompt in e2e_prompts)
    e2e_shard = _collect_e2e_shard(
        subcfg,
        weight_map,
        list(zip(e2e_prompts, fwd_results, strict=True)),
        device=torch_device,
        metadata=metadata,
    )

    resolved_revision = revision or _default_revision_from_path(input_root)
    return write_sharded_package(
        output_dir,
        shards={
            "vision.safetensors": vision_shard,
            "audio.safetensors": audio_shard,
            "e2e.safetensors": e2e_shard,
        },
        repo_id=repo_id,
        revision=resolved_revision,
        metadata=metadata,
    )
