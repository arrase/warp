"""Clean-room Vision DSP and Gemma 4 ViT golden package generators."""

from __future__ import annotations

import importlib
import io
import struct
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from safetensors import safe_open

from warp_golden.activations import DEFAULT_MAX_LOGIT_ROWS, _eval_lm_head_streaming, _eval_lm_head_streaming_cuda
from warp_golden.package import (
    EMBED_TOKENS_TENSOR,
    FINAL_NORM_TENSOR,
    GoldenError,
    load_checkpoint_weight_map,
    write_sharded_package,
)

if TYPE_CHECKING:
    import torch
    from PIL import Image
    from torch.utils.hooks import RemovableHandle
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4Config,
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )
    from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4MultimodalEmbedder,
        Gemma4VisionModel,
    )

_PIL: Any
_PIL_IMAGE: Any
_PIL_IMAGE_OPS: Any
try:
    import PIL as _PIL_MOD
    from PIL import Image as _PilImage
    from PIL import ImageOps as _PilImageOps

    _PIL = _PIL_MOD
    _PIL_IMAGE = _PilImage
    _PIL_IMAGE_OPS = _PilImageOps
except ModuleNotFoundError:
    _PIL = None
    _PIL_IMAGE = None
    _PIL_IMAGE_OPS = None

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
_GEMMA4_CFG_MOD: Any
_GEMMA4_IMG_PROC_MOD: Any
_GEMMA4_MODELING_MOD: Any
try:
    import transformers as _transformers_mod
    from transformers.models.gemma4 import configuration_gemma4 as _gemma4_cfg_mod
    from transformers.models.gemma4 import image_processing_gemma4 as _gemma4_img_proc_mod
    from transformers.models.gemma4 import modeling_gemma4 as _gemma4_modeling_mod

    _TRANSFORMERS = _transformers_mod
    _GEMMA4_CFG_MOD = _gemma4_cfg_mod
    _GEMMA4_IMG_PROC_MOD = _gemma4_img_proc_mod
    _GEMMA4_MODELING_MOD = _gemma4_modeling_mod
except ModuleNotFoundError:
    _TRANSFORMERS = None
    _GEMMA4_CFG_MOD = None
    _GEMMA4_IMG_PROC_MOD = None
    _GEMMA4_MODELING_MOD = None

DEFAULT_VISION_DSP_REPO_ID = "warp/vision-dsp-gemma4"
DEFAULT_VISION_DSP_REVISION = "v0.3-s4"
DEFAULT_VISION_VIT_REPO_ID = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
DEFAULT_VISION_VIT_LAYERS: tuple[int, ...] = (0, 13, 26)
DEFAULT_TEXT_TRACE_LAYERS: tuple[int, ...] = (0, 5, 29)
DEFAULT_VISION_SEED = 20260417

GEMMA4_PATCH_SIZE = 16
GEMMA4_POOLING_KERNEL = 3
GEMMA4_MAX_SOFT_TOKENS = 280
GEMMA4_MAX_PATCHES = GEMMA4_MAX_SOFT_TOKENS * GEMMA4_POOLING_KERNEL * GEMMA4_POOLING_KERNEL

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IEND_MARKER = b"\x00\x00\x00\x00IEND"
EXIF_PREFIX = b"Exif\x00\x00"
EXIF_ORIENTATION_TAG = 0x0112
EXIF_MIN_ORIENTATION = 1
EXIF_MAX_ORIENTATION = 8
TIFF_MAGIC = 0x002A
TIFF_SHORT = 3
TIFF_IFD0_OFFSET = 8

HF_CACHE_MODEL_DIR = "models--google--gemma-4-26B-A4B-it-qat-q4_0-unquantized"
VISION_PREFIX = "model.vision_tower."
EMBED_VISION_PREFIX = "model.embed_vision."
TEXT_LAYER_PREFIX_FMT = "model.language_model.layers.{layer_idx}."
E2E_PROMPT_USER_TEXT = "Describe the main colors and geometric regions visible in this image."
E2E_PROMPT_MODEL_PREFIX = "The image shows distinct colored quadrants and smooth diagonal gradients."

_SUPPORTED_DEVICES = frozenset({"auto", "cpu", "cuda"})


def _require_vision_hf_deps(operation: str) -> None:
    missing = [
        name
        for name, mod in (
            ("pillow", _PIL),
            ("torch", _TORCH),
            ("torchvision", _TORCHVISION),
            ("transformers", _TRANSFORMERS),
        )
        if mod is None
    ]
    if missing:
        joined = ", ".join(missing)
        raise GoldenError(
            f"{operation} requires the optional 'hf' extra (missing: {joined}); "
            "install with `uv sync --project tools --extra hf`"
        )


def _make_synthetic_rgb(width: int, height: int, seed: int) -> np.ndarray:
    """Build deterministic high-frequency + gradient + corner-marker RGB8 image."""
    rng = np.random.default_rng(seed)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
    xs = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]

    r = np.clip(np.round(255.0 * (0.65 * xs + 0.35 * np.sin(9.0 * ys) ** 2)), 0, 255)
    g = np.clip(np.round(255.0 * (0.65 * ys + 0.35 * np.cos(7.0 * xs) ** 2)), 0, 255)
    b = np.clip(np.round(255.0 * (0.5 * (1.0 - xs) + 0.5 * np.sin(5.0 * (xs + ys)) ** 2)), 0, 255)
    noise = rng.integers(-18, 19, size=(height, width, 3), dtype=np.int16)
    img = np.stack([r, g, b], axis=-1).astype(np.int16) + noise
    out: np.ndarray = np.asarray(np.clip(img, 0, 255), dtype=np.uint8)

    # Asymmetric corner markers so every EXIF orientation 1..8 is uniquely distinguishable.
    bh = max(1, min(height // 4, 24))
    bw = max(1, min(width // 4, 24))
    out[:bh, :bw] = np.array([250, 20, 20], dtype=np.uint8)
    out[:bh, width - bw :] = np.array([20, 240, 30], dtype=np.uint8)
    out[height - bh :, :bw] = np.array([30, 40, 245], dtype=np.uint8)
    out[height - bh :, width - bw :] = np.array([245, 230, 25], dtype=np.uint8)
    return out


def _make_synthetic_rgba(width: int, height: int, seed: int) -> np.ndarray:
    rgb = _make_synthetic_rgb(width, height, seed)
    alpha = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    alpha_2d = np.broadcast_to(alpha, (height, width)).copy()
    # Add full-zero and full-255 stripes across rows to cover boundary alpha values.
    alpha_2d[: max(1, height // 6), :] = 0
    alpha_2d[height - max(1, height // 6) :, :] = 255
    return np.concatenate([rgb, alpha_2d[:, :, None]], axis=-1)


def _encode_pil_image(
    im: Image.Image,
    fmt: str,
    save_kwargs: dict[str, object] | None = None,
) -> bytes:
    buf = io.BytesIO()
    if save_kwargs is None:
        im.save(buf, format=fmt)
    else:
        im.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def _encode_rgb_png(width: int, height: int, seed: int) -> bytes:
    return _encode_pil_image(_PIL_IMAGE.fromarray(_make_synthetic_rgb(width, height, seed)), "PNG")


def _build_tiff_orientation_exif(orientation: int, *, big_endian: bool) -> bytes:
    endian = ">" if big_endian else "<"
    marker = b"MM" if big_endian else b"II"
    header = marker + struct.pack(f"{endian}HI", TIFF_MAGIC, TIFF_IFD0_OFFSET)
    ifd_count = struct.pack(f"{endian}H", 1)
    val_field = struct.pack(f"{endian}HH", orientation, 0)
    entry = struct.pack(f"{endian}HHI", EXIF_ORIENTATION_TAG, TIFF_SHORT, 1) + val_field
    next_ifd = struct.pack(f"{endian}I", 0)
    return header + ifd_count + entry + next_ifd


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _inject_png_exif(png_bytes: bytes, tiff_bytes: bytes, *, post_idat: bool) -> bytes:
    if not png_bytes.startswith(PNG_SIGNATURE):
        raise GoldenError("invalid PNG bytes when injecting eXIf chunk")
    exif_chunk = _png_chunk(b"eXIf", tiff_bytes)
    if post_idat:
        iend_pos = png_bytes.rfind(PNG_IEND_MARKER)
        if iend_pos < 0:
            raise GoldenError("PNG missing IEND marker")
        return png_bytes[:iend_pos] + exif_chunk + png_bytes[iend_pos:]

    # Insert immediately after IHDR (8-byte sig + 4 len + 4 type + 13 body + 4 crc = 33 bytes).
    ihdr_end = len(PNG_SIGNATURE) + 4 + 4 + 13 + 4
    return png_bytes[:ihdr_end] + exif_chunk + png_bytes[ihdr_end:]


def _build_png_rgba16(width: int, height: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    rgba16 = rng.integers(0, 65536, size=(height, width, 4), dtype=np.uint16)
    rgba16[0, 0] = np.array([0x0000, 0x0100, 0x7FFF, 0x8000], dtype=np.uint16)
    rgba16[0, 1] = np.array([0xFFFF, 0x8080, 0x4000, 0xFFFF], dtype=np.uint16)
    ihdr = struct.pack(">IIBBBBB", width, height, 16, 6, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + row.astype(">u2").tobytes() for row in rgba16)
    return (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw_rows))
        + _png_chunk(b"IEND", b"")
    )


def _build_paletted_trns_png(width: int, height: int) -> bytes:
    indices = np.zeros((height, width), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            indices[y, x] = (x + 3 * y) % 8
    im = _PIL_IMAGE.fromarray(indices, mode="P")
    palette = [
        255,
        0,
        0,
        0,
        255,
        0,
        0,
        0,
        255,
        255,
        255,
        0,
        255,
        0,
        255,
        0,
        255,
        255,
        120,
        80,
        40,
        20,
        40,
        60,
    ] + [0] * (256 * 3 - 24)
    im.putpalette(palette)
    trns = bytes([0, 64, 128, 192, 255, 32, 200, 255])
    return _encode_pil_image(im, "PNG", {"transparency": trns})


def _build_animated_frames(width: int, height: int, seed: int) -> list[Image.Image]:
    f0 = _PIL_IMAGE.fromarray(_make_synthetic_rgb(width, height, seed), mode="RGB")
    f1 = _PIL_IMAGE.fromarray(np.full((height, width, 3), [240, 10, 10], dtype=np.uint8), mode="RGB")
    f2 = _PIL_IMAGE.fromarray(np.full((height, width, 3), [10, 10, 240], dtype=np.uint8), mode="RGB")
    return [f0, f1, f2]


def _build_vision_dsp_fixtures(seed: int) -> tuple[dict[str, bytes], list[str], list[str]]:
    """Generate deterministic encoded fixtures covering formats, alpha, EXIF, and edge dims."""
    fixtures: dict[str, bytes] = {}
    lossless_ids: list[str] = []
    jpeg_ids: list[str] = []

    def add_lossless(case_id: str, payload: bytes) -> None:
        fixtures[case_id] = payload
        lossless_ids.append(case_id)

    def add_jpeg(case_id: str, payload: bytes) -> None:
        fixtures[case_id] = payload
        jpeg_ids.append(case_id)

    add_lossless("png_rgb8_512", _encode_rgb_png(512, 512, seed + 1))
    add_lossless("png_rgb8_exact_bypass", _encode_rgb_png(768, 768, seed + 2))
    add_lossless(
        "png_rgb8_1x1",
        _encode_pil_image(_PIL_IMAGE.fromarray(np.array([[[56, 234, 68]]], dtype=np.uint8)), "PNG"),
    )
    add_lossless("png_rgb8_odd_dims", _encode_rgb_png(333, 217, seed + 3))
    add_lossless("png_rgb8_1080p", _encode_rgb_png(1920, 1080, seed + 4))
    add_lossless("png_rgb8_extreme_wide", _encode_rgb_png(4000, 10, seed + 5))
    add_lossless("png_rgb8_extreme_tall", _encode_rgb_png(10, 4000, seed + 6))
    add_lossless(
        "png_rgba8_alpha",
        _encode_pil_image(_PIL_IMAGE.fromarray(_make_synthetic_rgba(160, 120, seed + 7), mode="RGBA"), "PNG"),
    )

    lumaa = np.stack(
        [
            np.broadcast_to(np.linspace(0, 255, 128, dtype=np.uint8)[None, :], (96, 128)),
            np.broadcast_to(np.linspace(0, 255, 96, dtype=np.uint8)[:, None], (96, 128)),
        ],
        axis=-1,
    )
    add_lossless("png_lumaa8_alpha", _encode_pil_image(_PIL_IMAGE.fromarray(lumaa, mode="LA"), "PNG"))
    add_lossless("png_rgba16_alpha", _build_png_rgba16(64, 48, seed + 8))
    add_lossless("png_paletted_trns", _build_paletted_trns_png(96, 64))

    luma = _make_synthetic_rgb(120, 80, seed + 9)[:, :, 0]
    add_lossless("png_luma8", _encode_pil_image(_PIL_IMAGE.fromarray(luma, mode="L"), "PNG"))
    add_lossless("bmp_rgb8", _encode_pil_image(_PIL_IMAGE.fromarray(_make_synthetic_rgb(144, 96, seed + 10)), "BMP"))
    add_lossless(
        "webp_lossless_rgb8",
        _encode_pil_image(_PIL_IMAGE.fromarray(_make_synthetic_rgb(160, 112, seed + 11)), "WEBP", {"lossless": True}),
    )
    add_lossless(
        "webp_lossless_rgba8",
        _encode_pil_image(
            _PIL_IMAGE.fromarray(_make_synthetic_rgba(128, 96, seed + 12), mode="RGBA"),
            "WEBP",
            {"lossless": True},
        ),
    )

    anim_frames = _build_animated_frames(96, 72, seed + 13)
    add_lossless(
        "gif_animated_frame0",
        _encode_pil_image(
            anim_frames[0],
            "GIF",
            {"save_all": True, "append_images": anim_frames[1:], "duration": 100, "loop": 0},
        ),
    )
    add_lossless(
        "webp_animated_frame0",
        _encode_pil_image(
            anim_frames[0],
            "WEBP",
            {"save_all": True, "append_images": anim_frames[1:], "duration": 100, "loop": 0, "lossless": True},
        ),
    )

    exif_base_rgb = _make_synthetic_rgb(120, 80, seed + 20)
    exif_base_im = _PIL_IMAGE.fromarray(exif_base_rgb, mode="RGB")
    exif_base_png = _encode_pil_image(exif_base_im, "PNG")

    add_lossless(
        "png_exif_pre_idat_6",
        _inject_png_exif(exif_base_png, _build_tiff_orientation_exif(6, big_endian=False), post_idat=False),
    )
    add_lossless(
        "png_exif_post_idat_8",
        _inject_png_exif(exif_base_png, _build_tiff_orientation_exif(8, big_endian=False), post_idat=True),
    )
    add_lossless(
        "png_exif_big_endian_5",
        _inject_png_exif(exif_base_png, _build_tiff_orientation_exif(5, big_endian=True), post_idat=False),
    )

    for orientation in range(EXIF_MIN_ORIENTATION, EXIF_MAX_ORIENTATION + 1):
        tiff_bytes = _build_tiff_orientation_exif(orientation, big_endian=(orientation % 2 == 0))
        jpeg_bytes = _encode_pil_image(
            exif_base_im,
            "JPEG",
            {"quality": 95, "exif": EXIF_PREFIX + tiff_bytes},
        )
        add_jpeg(f"jpeg_exif_{orientation}", jpeg_bytes)

    return fixtures, lossless_ids, jpeg_ids


def _open_oriented_frame0(raw_bytes: bytes) -> Image.Image:
    im = _PIL_IMAGE.open(io.BytesIO(raw_bytes))
    im.seek(0)
    im.load()
    transposed: Image.Image = _PIL_IMAGE_OPS.exif_transpose(im)
    return transposed


def _pillow_composite_rgb(im: Image.Image, *, composite_white: bool) -> Image.Image:
    if not composite_white:
        return im.convert("RGB")
    has_alpha = "A" in im.getbands() or im.info.get("transparency") is not None
    if has_alpha:
        rgba = im.convert("RGBA")
        white = _PIL_IMAGE.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited: Image.Image = _PIL_IMAGE.alpha_composite(white, rgba).convert("RGB")
        return composited
    return im.convert("RGB")


def _pillow_reference_rgb8(im_oriented: Image.Image, *, composite_white: bool) -> np.ndarray:
    im_rgb = _pillow_composite_rgb(im_oriented, composite_white=composite_white)
    width, height = im_rgb.size
    target_h, target_w = _GEMMA4_IMG_PROC_MOD.get_aspect_ratio_preserving_size(
        height=height,
        width=width,
        patch_size=GEMMA4_PATCH_SIZE,
        max_patches=GEMMA4_MAX_PATCHES,
        pooling_kernel_size=GEMMA4_POOLING_KERNEL,
    )
    if (target_w, target_h) != (width, height):
        im_rgb = im_rgb.resize((target_w, target_h), _PIL_IMAGE.Resampling.BICUBIC)
    return np.ascontiguousarray(np.asarray(im_rgb, dtype=np.uint8))


def _unpatchify_gemma4_rgb8(
    patches: np.ndarray,
    target_h: int,
    target_w: int,
    patch_size: int = GEMMA4_PATCH_SIZE,
) -> np.ndarray:
    ph = target_h // patch_size
    pw = target_w // patch_size
    real = patches[: ph * pw]
    grid = real.reshape(ph, pw, patch_size, patch_size, 3)
    return np.ascontiguousarray(grid.transpose(0, 2, 1, 3, 4).reshape(target_h, target_w, 3))


def _torchvision_reference_rgb8(
    processor: Gemma4ImageProcessor,
    im_oriented: Image.Image,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    # Pass the oriented PIL image (preserving RGBA/LA/P+tRNS) directly to Gemma4ImageProcessor.
    feat = processor.preprocess(images=im_oriented, do_rescale=False, return_tensors="pt")
    patches = feat["pixel_values"][0].to(_TORCH.uint8).cpu().numpy()
    expected_soft_tokens = (target_h // (GEMMA4_PATCH_SIZE * GEMMA4_POOLING_KERNEL)) * (
        target_w // (GEMMA4_PATCH_SIZE * GEMMA4_POOLING_KERNEL)
    )
    got_soft_tokens = int(feat["num_soft_tokens_per_image"][0])
    if got_soft_tokens != expected_soft_tokens:
        raise GoldenError(
            f"Gemma4ImageProcessor soft_tokens mismatch: expected {expected_soft_tokens}, got {got_soft_tokens}"
        )
    return _unpatchify_gemma4_rgb8(patches, target_h, target_w)


def generate_vision_dsp_package(
    output_dir: Path,
    *,
    seed: int = DEFAULT_VISION_SEED,
    repo_id: str = DEFAULT_VISION_DSP_REPO_ID,
    revision: str = DEFAULT_VISION_DSP_REVISION,
) -> dict[str, Any]:
    """Generate deterministic Vision DSP golden package with Pillow and torchvision references."""
    _require_vision_hf_deps("generate-vision-dsp")
    fixtures, lossless_ids, jpeg_ids = _build_vision_dsp_fixtures(seed)
    processor = _GEMMA4_IMG_PROC_MOD.Gemma4ImageProcessor(
        patch_size=GEMMA4_PATCH_SIZE,
        pooling_kernel_size=GEMMA4_POOLING_KERNEL,
        max_soft_tokens=GEMMA4_MAX_SOFT_TOKENS,
    )

    input_shard: dict[str, np.ndarray] = {}
    ref_shard: dict[str, np.ndarray] = {}

    for case_id, raw_bytes in fixtures.items():
        im_oriented = _open_oriented_frame0(raw_bytes)
        pil_rgb = _pillow_reference_rgb8(im_oriented, composite_white=True)
        target_h, target_w = int(pil_rgb.shape[0]), int(pil_rgb.shape[1])
        tv_rgb = _torchvision_reference_rgb8(processor, im_oriented, target_h, target_w)

        input_shard[f"cases.{case_id}.input_bytes"] = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
        ref_shard[f"cases.{case_id}.pillow_rgb8"] = pil_rgb
        ref_shard[f"cases.{case_id}.torchvision_rgb8"] = tv_rgb

        if case_id == "png_rgba8_alpha":
            ref_shard[f"cases.{case_id}.pillow_discard_rgb8"] = _pillow_reference_rgb8(
                im_oriented, composite_white=False
            )

    all_case_ids = list(fixtures.keys())
    metadata = {
        "case_ids": ",".join(all_case_ids),
        "lossless_case_ids": ",".join(lossless_ids),
        "jpeg_case_ids": ",".join(jpeg_ids),
        "pillow_version": _PIL.__version__,
        "transformers_version": _TRANSFORMERS.__version__,
        "torch_version": _TORCH.__version__,
    }

    return write_sharded_package(
        output_dir,
        shards={
            "inputs.safetensors": input_shard,
            "references.safetensors": ref_shard,
        },
        repo_id=repo_id,
        revision=revision,
        metadata=metadata,
    )


def resolve_hf_cache_snapshot(model_cache_dir: str) -> Path:
    """Resolve the newest local Hugging Face cache snapshot for a given hub model directory."""
    snapshots_dir = Path.home() / ".cache" / "huggingface" / "hub" / model_cache_dir / "snapshots"
    if not snapshots_dir.is_dir():
        raise GoldenError(f"HF snapshot directory not found: {snapshots_dir}")
    candidates = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
    if not candidates:
        raise GoldenError(f"no snapshot found under {snapshots_dir}")
    return candidates[-1]


def resolve_default_gemma4_26b_snapshot() -> Path:
    """Resolve the local Hugging Face cache snapshot for gemma-4-26B-A4B-it-qat-q4_0-unquantized."""
    return resolve_hf_cache_snapshot(HF_CACHE_MODEL_DIR)


def _default_revision_from_path(input_root: Path) -> str:
    if input_root.parent.name == "snapshots":
        return input_root.name
    return "local"


class _TorchCudaLike(Protocol):
    def is_available(self) -> bool:
        """Return whether a CUDA device is available."""


class _TorchDeviceModule(Protocol):
    cuda: _TorchCudaLike

    def device(self, name: str) -> torch.device:
        """Construct a torch.device handle."""


def _resolve_torch_device_for(device: str, torch_mod: _TorchDeviceModule) -> torch.device:
    if device not in _SUPPORTED_DEVICES:
        raise GoldenError(f"unsupported --device '{device}'; expected one of {sorted(_SUPPORTED_DEVICES)}")
    if device == "auto":
        resolved: torch.device = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
        return resolved
    if device == "cuda" and not torch_mod.cuda.is_available():
        raise GoldenError("--device cuda requested, but torch.cuda.is_available() is False")
    resolved_explicit: torch.device = torch_mod.device(device)
    return resolved_explicit


def _resolve_torch_device(device: str) -> torch.device:
    return _resolve_torch_device_for(device, _TORCH)


def _make_output_hook_for(
    captured: dict[str, torch.Tensor],
    key: str,
    tensor_cls: type[torch.Tensor],
) -> Callable[[torch.nn.Module, tuple[object, ...], torch.Tensor | tuple[object, ...]], None]:
    def _fn(_mod: torch.nn.Module, _inp: tuple[object, ...], out: torch.Tensor | tuple[object, ...]) -> None:
        raw: object = out[0] if isinstance(out, tuple) and out else out
        if not isinstance(raw, tensor_cls):
            raise GoldenError(f"unexpected non-tensor hook output for '{key}'")
        captured[key] = raw.detach()

    return _fn


def _make_input_hook_for(
    captured: dict[str, torch.Tensor],
    key: str,
    tensor_cls: type[torch.Tensor],
) -> Callable[[torch.nn.Module, tuple[object, ...]], None]:
    def _fn(_mod: torch.nn.Module, inp: tuple[object, ...]) -> None:
        if not inp or not isinstance(inp[0], tensor_cls):
            raise GoldenError(f"unexpected non-tensor hook input for '{key}'")
        captured[key] = inp[0].detach()

    return _fn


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
                rel_name = full_name[len(prefix) :]
                state[rel_name] = reader.get_tensor(full_name)
    return state


def _extract_gemma4_subconfigs(
    cfg: Gemma4Config,
) -> tuple[Gemma4VisionConfig, Gemma4TextConfig, int]:
    vision_cfg = cfg.vision_config
    text_cfg = cfg.text_config
    image_token_id = cfg.image_token_id
    if not isinstance(vision_cfg, _GEMMA4_CFG_MOD.Gemma4VisionConfig):
        raise GoldenError("checkpoint config missing Gemma4VisionConfig")
    if not isinstance(text_cfg, _GEMMA4_CFG_MOD.Gemma4TextConfig):
        raise GoldenError("checkpoint config missing Gemma4TextConfig")
    if image_token_id is None:
        raise GoldenError("checkpoint config missing image_token_id")
    out_vision: Gemma4VisionConfig = vision_cfg
    out_text: Gemma4TextConfig = text_cfg
    return out_vision, out_text, int(image_token_id)


def _load_vision_modules(
    vision_cfg: Gemma4VisionConfig,
    text_cfg: Gemma4TextConfig,
    weight_map: dict[str, Path],
    device: torch.device,
) -> tuple[Gemma4VisionModel, Gemma4MultimodalEmbedder]:
    vision_cfg._attn_implementation = "eager"  # noqa: SLF001
    with _TORCH.device("meta"):
        vision_tower: Gemma4VisionModel = _GEMMA4_MODELING_MOD.Gemma4VisionModel(vision_cfg)
        embed_vision: Gemma4MultimodalEmbedder = _GEMMA4_MODELING_MOD.Gemma4MultimodalEmbedder(vision_cfg, text_cfg)

    vision_state = _load_prefixed_state_dict(weight_map, VISION_PREFIX, device)
    embed_state = _load_prefixed_state_dict(weight_map, EMBED_VISION_PREFIX, device)

    vision_tower.load_state_dict(vision_state, strict=True, assign=True)
    # Materialize non-persistent RoPE inv_freq buffers off the meta device.
    vision_tower.encoder.rotary_emb = _GEMMA4_MODELING_MOD.Gemma4VisionRotaryEmbedding(vision_cfg).to(device)
    embed_vision.load_state_dict(embed_state, strict=True, assign=True)
    vision_tower.train(mode=False)
    embed_vision.train(mode=False)
    return vision_tower, embed_vision


def _rgb8_to_gemma4_patches(
    rgb8: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Convert resized RGB8 [H, W, 3] into padded HF Gemma4VisionModel inputs."""
    height, width = int(rgb8.shape[0]), int(rgb8.shape[1])
    patch_h = height // GEMMA4_PATCH_SIZE
    patch_w = width // GEMMA4_PATCH_SIZE
    num_patches = patch_h * patch_w
    soft_tokens = num_patches // (GEMMA4_POOLING_KERNEL * GEMMA4_POOLING_KERNEL)

    # Reshape [H, W, 3] -> [num_patches, 16*16*3] float32 in [0, 1] matching Gemma4ImageProcessor.
    grid = rgb8.reshape(patch_h, GEMMA4_PATCH_SIZE, patch_w, GEMMA4_PATCH_SIZE, 3)
    patches_np = np.ascontiguousarray(grid.transpose(0, 2, 1, 3, 4).reshape(num_patches, -1))
    patches: torch.Tensor = _TORCH.from_numpy(patches_np).to(device=device, dtype=_TORCH.float32) / 255.0

    xs = _TORCH.arange(patch_w, device=device, dtype=_TORCH.long)
    ys = _TORCH.arange(patch_h, device=device, dtype=_TORCH.long)
    grid_x, grid_y = _TORCH.meshgrid(xs, ys, indexing="xy")
    pos_real: torch.Tensor = _TORCH.stack([grid_x, grid_y], dim=-1).reshape(num_patches, 2)

    pad_len = GEMMA4_MAX_PATCHES - num_patches
    if pad_len > 0:
        patches = _TORCH.nn.functional.pad(patches, (0, 0, 0, pad_len), value=0.0)
        pos_real = _TORCH.nn.functional.pad(pos_real, (0, 0, 0, pad_len), value=-1)

    return patches.unsqueeze(0), pos_real.unsqueeze(0), soft_tokens


def _capture_vision_batch(
    vision_tower: Gemma4VisionModel,
    embed_vision: Gemma4MultimodalEmbedder,
    pixel_values: torch.Tensor,
    position_ids: torch.Tensor,
    trace_layers: Sequence[int],
) -> dict[str, np.ndarray]:
    """Run HF Gemma4VisionModel + Gemma4MultimodalEmbedder and extract unpadded bisectable traces."""
    valid_mask = (position_ids != -1).all(dim=-1)
    captured: dict[str, torch.Tensor] = {}
    handles: list[RemovableHandle] = []

    handles.append(
        vision_tower.patch_embedder.register_forward_hook(_make_output_hook_for(captured, "patch_embed", _TORCH.Tensor))
    )
    handles.extend(
        vision_tower.encoder.layers[layer_idx].register_forward_hook(
            _make_output_hook_for(captured, f"encoder.layers.{layer_idx}.out", _TORCH.Tensor)
        )
        for layer_idx in trace_layers
    )
    handles.append(
        vision_tower.pooler.register_forward_hook(_make_output_hook_for(captured, "pooler_raw", _TORCH.Tensor))
    )

    try:
        with _TORCH.inference_mode():
            vis_out = vision_tower(pixel_values=pixel_values, pixel_position_ids=position_ids)
            vision_tokens = vis_out.last_hidden_state
            projected = embed_vision(vision_tokens)
    finally:
        for h in handles:
            h.remove()

    # Strip padding tokens from patch-level captures so shapes match Warp's unpadded varlen layout.
    valid_cpu = valid_mask.cpu()
    result: dict[str, np.ndarray] = {
        "position_ids": position_ids.cpu()[valid_cpu].to(_TORCH.int32).numpy(),
        "patch_embed": captured["patch_embed"].cpu()[valid_cpu].float().numpy(),
    }
    for layer_idx in trace_layers:
        key = f"encoder.layers.{layer_idx}.out"
        result[key] = captured[key].cpu()[valid_cpu].float().numpy()

    # Pooler output before std_bias/std_scale (still padded in batch layout -> strip using pooler mask).
    pool_raw = captured["pooler_raw"].cpu()
    pool_valid = (position_ids != -1).all(dim=-1).sum(dim=-1) // (GEMMA4_POOLING_KERNEL * GEMMA4_POOLING_KERNEL)
    pool_slices = [pool_raw[b, : int(pool_valid[b])].float().numpy() for b in range(pool_raw.shape[0])]
    result["pooler_out"] = np.concatenate(pool_slices, axis=0)
    result["vision_out"] = vision_tokens.detach().cpu().float().numpy()
    result["embed_vision_out"] = projected.detach().cpu().float().numpy()
    return result


def _build_e2e_multimodal_prompt(
    input_root: Path,
    soft_tokens: int,
) -> tuple[list[int], int, int]:
    """Construct a valid Gemma 4 chat prompt with one image span and return (input_ids, span_start, span_len)."""
    tokenizer: Any = _TRANSFORMERS.AutoTokenizer.from_pretrained(input_root)
    boi_id = int(tokenizer.convert_tokens_to_ids("<|image>"))
    img_id = int(tokenizer.convert_tokens_to_ids("<|image|>"))
    eoi_id = int(tokenizer.convert_tokens_to_ids("<image|>"))

    prefix_ids: list[int] = list(
        tokenizer.encode(
            "<bos><|turn>user\n",
            add_special_tokens=False,
        )
    )
    suffix_ids: list[int] = list(
        tokenizer.encode(
            f"{E2E_PROMPT_USER_TEXT}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>{E2E_PROMPT_MODEL_PREFIX}",
            add_special_tokens=False,
        )
    )

    span_start = len(prefix_ids) + 1  # Strictly after causal <|image> BOI token.
    input_ids = [*prefix_ids, boi_id, *([img_id] * soft_tokens), eoi_id, *suffix_ids]
    return input_ids, span_start, soft_tokens


def _build_text_inputs_embeds(  # noqa: PLR0913
    text_cfg: Gemma4TextConfig,
    image_token_id: int,
    weight_map: dict[str, Path],
    input_ids: list[int],
    vision_embeds_f32: np.ndarray,
    *,
    device: torch.device,
) -> torch.Tensor:
    pad_token_id = 0 if text_cfg.pad_token_id is None else int(text_cfg.pad_token_id)
    llm_ids = [pad_token_id if tok == image_token_id else tok for tok in input_ids]

    unique_ids = sorted(set(llm_ids))
    id_to_row = {tok: idx for idx, tok in enumerate(unique_ids)}

    embed_shard = weight_map[EMBED_TOKENS_TENSOR]
    with safe_open(str(embed_shard), framework="pt", device="cpu") as reader:
        embed_slice = reader.get_slice(EMBED_TOKENS_TENSOR)
        rows = [embed_slice[tok : tok + 1, :] for tok in unique_ids]
    table = _TORCH.cat(rows, dim=0).to(device=device, dtype=_TORCH.bfloat16)

    gather_idx = _TORCH.tensor([id_to_row[tok] for tok in llm_ids], device=device, dtype=_TORCH.long)
    embed_scale = _TORCH.tensor(float(text_cfg.hidden_size) ** 0.5, device=device, dtype=_TORCH.bfloat16)
    inputs_embeds = table[gather_idx] * embed_scale

    ids_tensor = _TORCH.tensor(input_ids, device=device, dtype=_TORCH.long)
    image_mask = ids_tensor == image_token_id
    vis_bf16 = _TORCH.from_numpy(vision_embeds_f32).to(device=device, dtype=_TORCH.bfloat16)
    if int(image_mask.sum().item()) != int(vis_bf16.shape[0]):
        raise GoldenError("e2e image mask count does not match vision embedding count")
    inputs_embeds[image_mask] = vis_bf16
    out: torch.Tensor = inputs_embeds.unsqueeze(0)
    return out


def _run_streaming_multimodal_text_forward(  # noqa: PLR0913
    text_cfg: Gemma4TextConfig,
    image_token_id: int,
    weight_map: dict[str, Path],
    input_ids: list[int],
    vision_embeds_f32: np.ndarray,
    *,
    trace_layers: Sequence[int],
    device: torch.device,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Stream Gemma4TextDecoderLayer weights layer-by-layer through official HF transformers modules."""
    text_cfg._attn_implementation = "eager"  # noqa: SLF001
    text_cfg._experts_implementation = "eager"  # noqa: SLF001
    layer_types = text_cfg.layer_types
    if layer_types is None:
        raise GoldenError("Gemma4TextConfig missing layer_types")

    inputs_embeds = _build_text_inputs_embeds(
        text_cfg,
        image_token_id,
        weight_map,
        input_ids,
        vision_embeds_f32,
        device=device,
    )
    seq_len = int(inputs_embeds.shape[1])

    position_ids = _TORCH.arange(seq_len, device=device, dtype=_TORCH.long).unsqueeze(0)
    mm_token_type_ids = _TORCH.tensor(
        [[1 if tok == image_token_id else 0 for tok in input_ids]],
        device=device,
        dtype=_TORCH.long,
    )
    block_seq_ids = _GEMMA4_MODELING_MOD.get_block_sequence_ids_for_mask(mm_token_type_ids, device=device)
    causal_mask_mapping = _GEMMA4_MODELING_MOD.create_masks_for_vision_model(
        config=text_cfg,
        inputs_embeds=inputs_embeds,
        attention_mask=None,
        cache=None,
        position_ids=position_ids,
        block_sequence_ids=block_seq_ids,
    )

    rotary_emb = _GEMMA4_MODELING_MOD.Gemma4TextRotaryEmbedding(text_cfg).to(device)
    pos_embs = {
        layer_type: rotary_emb(inputs_embeds, position_ids, layer_type=layer_type) for layer_type in set(layer_types)
    }

    stage_tensors: dict[str, np.ndarray] = {}
    trace_set = set(trace_layers)
    hidden_states = inputs_embeds
    shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    with _TORCH.inference_mode():
        for layer_idx in range(int(text_cfg.num_hidden_layers)):
            layer_type = layer_types[layer_idx]
            prefix = TEXT_LAYER_PREFIX_FMT.format(layer_idx=layer_idx)
            with _TORCH.device("meta"):
                layer = _GEMMA4_MODELING_MOD.Gemma4TextDecoderLayer(text_cfg, layer_idx)
            layer_state = _load_prefixed_state_dict(weight_map, prefix, device)
            layer.load_state_dict(layer_state, strict=True, assign=True)
            layer.train(mode=False)

            hidden_states = layer(
                hidden_states,
                shared_kv_states=shared_kv_states,
                position_embeddings=pos_embs[layer_type],
                attention_mask=causal_mask_mapping[layer_type],
                position_ids=position_ids,
            )
            if layer_idx in trace_set:
                stage_tensors[f"e2e.layers.{layer_idx}.out"] = hidden_states[0].detach().cpu().float().numpy()

            del layer, layer_state
            if device.type == "cuda":
                _TORCH.cuda.empty_cache()

        final_norm = _GEMMA4_MODELING_MOD.Gemma4RMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps)
        norm_shard = weight_map[FINAL_NORM_TENSOR]
        with safe_open(str(norm_shard), framework="pt", device=str(device)) as reader:
            final_norm.weight = _TORCH.nn.Parameter(reader.get_tensor(FINAL_NORM_TENSOR), requires_grad=False)
        normed = final_norm(hidden_states)[0]

    embed_out_np = inputs_embeds[0].detach().cpu().float().numpy()
    lm_head_in_bf16 = np.ascontiguousarray(normed.detach().cpu().view(_TORCH.uint16).numpy()).view("bfloat16")
    return embed_out_np, stage_tensors, lm_head_in_bf16


def capture_vision_vit_package(  # noqa: PLR0913
    output_dir: Path,
    *,
    input_dir: Path | None = None,
    repo_id: str = DEFAULT_VISION_VIT_REPO_ID,
    revision: str = "",
    seed: int = DEFAULT_VISION_SEED,
    device: str = "auto",
    max_logit_rows: int = DEFAULT_MAX_LOGIT_ROWS,
) -> dict[str, Any]:
    """Capture bisectable HF BF16 Gemma4ViT + embed_vision + end-to-end multimodal logits."""
    _require_vision_hf_deps("capture-vision-vit")
    input_root = (input_dir or resolve_default_gemma4_26b_snapshot()).resolve()
    if not input_root.is_dir():
        raise GoldenError(f"checkpoint directory does not exist: {input_root}")
    torch_device = _resolve_torch_device(device)

    cfg: Gemma4Config = _TRANSFORMERS.AutoConfig.from_pretrained(input_root)
    vision_cfg, text_cfg, image_token_id = _extract_gemma4_subconfigs(cfg)
    weight_map = load_checkpoint_weight_map(input_root)

    # Two deterministic real-world-like images with heterogeneous aspect ratios (landscape + portrait).
    img0_raw_png = _encode_rgb_png(640, 480, seed + 100)
    img1_raw_png = _encode_rgb_png(480, 800, seed + 101)
    img0_rgb8 = _pillow_reference_rgb8(_open_oriented_frame0(img0_raw_png), composite_white=True)
    img1_rgb8 = _pillow_reference_rgb8(_open_oriented_frame0(img1_raw_png), composite_white=True)

    p0, pos0, st0 = _rgb8_to_gemma4_patches(img0_rgb8, torch_device)
    p1, pos1, st1 = _rgb8_to_gemma4_patches(img1_rgb8, torch_device)
    n_patches_0 = int((pos0 != -1).all(dim=-1).sum().item())
    n_patches_1 = int((pos1 != -1).all(dim=-1).sum().item())

    prev_tf32 = bool(_TORCH.backends.cuda.matmul.allow_tf32)
    _TORCH.backends.cuda.matmul.allow_tf32 = False
    try:
        vision_tower, embed_vision = _load_vision_modules(vision_cfg, text_cfg, weight_map, torch_device)
        single_cap = _capture_vision_batch(vision_tower, embed_vision, p0, pos0, DEFAULT_VISION_VIT_LAYERS)
        multi_cap = _capture_vision_batch(
            vision_tower,
            embed_vision,
            _TORCH.cat([p0, p1], dim=0),
            _TORCH.cat([pos0, pos1], dim=0),
            DEFAULT_VISION_VIT_LAYERS,
        )
        del vision_tower, embed_vision
        if torch_device.type == "cuda":
            _TORCH.cuda.empty_cache()

        input_ids, span_start, span_len = _build_e2e_multimodal_prompt(input_root, st0)
        inputs_embeds_np, text_stages, lm_head_in_bf16 = _run_streaming_multimodal_text_forward(
            text_cfg,
            image_token_id,
            weight_map,
            input_ids,
            single_cap["embed_vision_out"],
            trace_layers=DEFAULT_TEXT_TRACE_LAYERS,
            device=torch_device,
        )
    finally:
        _TORCH.backends.cuda.matmul.allow_tf32 = prev_tf32
        if torch_device.type == "cuda":
            _TORCH.cuda.empty_cache()

    target_ids = np.asarray(input_ids[1:], dtype=np.int32)
    logit_start = max(0, len(input_ids) - max_logit_rows)
    eval_fn = _eval_lm_head_streaming_cuda if torch_device.type == "cuda" else _eval_lm_head_streaming
    softcap = 0.0 if text_cfg.final_logit_softcapping is None else float(text_cfg.final_logit_softcapping)
    lm_eval = eval_fn(
        weight_map,
        lm_head_in_bf16,
        target_ids,
        softcap=softcap,
        logit_start=logit_start,
    )

    vision_shard: dict[str, np.ndarray] = {
        "single.input_png": np.frombuffer(img0_raw_png, dtype=np.uint8).copy(),
        "single.rgb8": img0_rgb8,
        "single.soft_tokens": np.asarray([st0], dtype=np.int32),
        "single.position_ids": single_cap["position_ids"],
        "single.patch_embed": single_cap["patch_embed"],
        "single.pooler_out": single_cap["pooler_out"],
        "single.vision_out": single_cap["vision_out"],
        "single.embed_vision_out": single_cap["embed_vision_out"],
        "multi.img0.input_png": np.frombuffer(img0_raw_png, dtype=np.uint8).copy(),
        "multi.img1.input_png": np.frombuffer(img1_raw_png, dtype=np.uint8).copy(),
        "multi.img0.rgb8": img0_rgb8,
        "multi.img1.rgb8": img1_rgb8,
        "multi.cu_seqlens": np.asarray([0, n_patches_0, n_patches_0 + n_patches_1], dtype=np.int32),
        "multi.soft_tokens_per_image": np.asarray([st0, st1], dtype=np.int32),
        "multi.position_ids": multi_cap["position_ids"],
        "multi.patch_embed": multi_cap["patch_embed"],
        "multi.pooler_out": multi_cap["pooler_out"],
        "multi.vision_out": multi_cap["vision_out"],
        "multi.embed_vision_out": multi_cap["embed_vision_out"],
    }
    for layer_idx in DEFAULT_VISION_VIT_LAYERS:
        key = f"encoder.layers.{layer_idx}.out"
        vision_shard[f"single.{key}"] = single_cap[key]
        vision_shard[f"multi.{key}"] = multi_cap[key]

    e2e_shard: dict[str, np.ndarray] = {
        "e2e.input_ids": np.asarray(input_ids, dtype=np.int32),
        "e2e.image_span": np.asarray([span_start, span_len], dtype=np.int32),
        "e2e.inputs_embeds": inputs_embeds_np,
        "e2e.final_norm_out": lm_head_in_bf16.astype(np.float32),
        "e2e.ref_target_logprobs": lm_eval.ref_target_logprobs,
        "e2e.ref_top1_ids": lm_eval.ref_top1_ids,
        "e2e.ref_metrics": np.asarray([lm_eval.ref_mean_nll, lm_eval.ref_ppl], dtype=np.float32),
        **text_stages,
    }
    if lm_eval.lm_head_logits is not None:
        e2e_shard["e2e.lm_head_logits"] = lm_eval.lm_head_logits

    resolved_revision = revision or _default_revision_from_path(input_root)
    metadata = {
        "device": str(torch_device),
        "transformers_version": _TRANSFORMERS.__version__,
        "torch_version": _TORCH.__version__,
        "pillow_version": _PIL.__version__,
        "single_soft_tokens": str(st0),
        "multi_soft_tokens": f"{st0},{st1}",
    }
    return write_sharded_package(
        output_dir,
        shards={
            "vision.safetensors": vision_shard,
            "e2e.safetensors": e2e_shard,
        },
        repo_id=repo_id,
        revision=resolved_revision,
        metadata=metadata,
    )
