"""Headless unit tests for Vision DSP and Gemma 4 ViT golden oracles."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import ml_dtypes
import numpy as np
import pytest
from _fake_torch import FakeTensor, FakeTorch
from safetensors import safe_open
from safetensors.numpy import save_file

from warp_golden import activations as activations_mod
from warp_golden import vision_oracle as vision_oracle_mod
from warp_golden.cli import run_cli
from warp_golden.package import (
    EMBED_TOKENS_TENSOR,
    FINAL_NORM_TENSOR,
    SINGLE_SAFETENSORS_FILENAME,
    GoldenError,
    verify_package,
)
from warp_golden.vision_oracle import (
    DEFAULT_TEXT_TRACE_LAYERS,
    DEFAULT_VISION_VIT_LAYERS,
    EMBED_VISION_PREFIX,
    EXIF_ORIENTATION_TAG,
    EXIF_PREFIX,
    GEMMA4_MAX_PATCHES,
    GEMMA4_PATCH_SIZE,
    GEMMA4_POOLING_KERNEL,
    HF_CACHE_MODEL_DIR,
    PNG_IEND_MARKER,
    PNG_SIGNATURE,
    TEXT_LAYER_PREFIX_FMT,
    VISION_PREFIX,
    _build_text_inputs_embeds,
    _build_tiff_orientation_exif,
    _capture_vision_batch,
    _default_revision_from_path,
    _extract_gemma4_subconfigs,
    _inject_png_exif,
    _load_prefixed_state_dict,
    _png_chunk,
    _require_vision_hf_deps,
    _resolve_torch_device,
    _rgb8_to_gemma4_patches,
    _run_streaming_multimodal_text_forward,
    _torchvision_reference_rgb8,
    _unpatchify_gemma4_rgb8,
    capture_vision_vit_package,
    generate_vision_dsp_package,
    resolve_default_gemma4_26b_snapshot,
)

VIS_HIDDEN = 12
TEXT_HIDDEN = 8
VOCAB_SIZE = 32
IMAGE_TOKEN_ID = 4
BOI_TOKEN_ID = 3
EOI_TOKEN_ID = 5
NUM_TEXT_LAYERS = 30
NUM_VIT_LAYERS = 27
UNIT_SIZE = GEMMA4_PATCH_SIZE * GEMMA4_POOLING_KERNEL
EXACT_BYPASS_DIM = 768


class _FakeDevice:
    def __init__(self, name: str) -> None:
        self._name = name
        self.type = name.split(":", 1)[0]

    def __str__(self) -> str:
        return self._name

    def __enter__(self) -> _FakeDevice:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


def _unwrap_arr(value: Any) -> Any:
    if isinstance(value, FakeTensor):
        return value.arr
    if isinstance(value, tuple):
        return tuple(_unwrap_arr(item) for item in value)
    return value


class _VisionTensor(FakeTensor):
    """FakeTensor extended with the tensor ops used by vision_oracle.py."""

    __hash__ = None

    def to(
        self,
        target: Any = None,
        *,
        device: Any = None,
        dtype: np.dtype[Any] | None = None,
    ) -> _VisionTensor:
        out_arr = self.arr
        out_dev = self.device
        if isinstance(target, (str, _FakeDevice)):
            out_dev = str(target)
        elif target is not None:
            out_arr = out_arr.astype(target)
        if dtype is not None:
            out_arr = out_arr.astype(dtype)
        if device is not None:
            out_dev = str(device)
        return _VisionTensor(out_arr.copy(), device=out_dev)

    def detach(self) -> _VisionTensor:
        return _VisionTensor(self.arr, device=self.device)

    def float(self) -> _VisionTensor:
        return _VisionTensor(self.arr.astype(np.float32), device=self.device)

    def cpu(self) -> _VisionTensor:
        return _VisionTensor(self.arr, device="cpu")

    def view(self, *args: Any) -> _VisionTensor:
        if len(args) == 1 and isinstance(args[0], np.dtype):
            return _VisionTensor(self.arr.view(args[0]), device=self.device)
        shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
        return _VisionTensor(self.arr.reshape(shape), device=self.device)

    def reshape(self, *args: Any) -> _VisionTensor:
        shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
        return _VisionTensor(self.arr.reshape(shape), device=self.device)

    def unsqueeze(self, dim: int) -> _VisionTensor:
        return _VisionTensor(np.expand_dims(self.arr, axis=dim), device=self.device)

    def all(self, *, dim: int = -1) -> _VisionTensor:
        return _VisionTensor(np.all(self.arr, axis=dim), device=self.device)

    def sum(self, *, dim: int | None = None) -> _VisionTensor:
        res = np.sum(self.arr) if dim is None else np.sum(self.arr, axis=dim)
        return _VisionTensor(np.asarray(res), device=self.device)

    def __getitem__(self, key: Any) -> _VisionTensor:
        return _VisionTensor(self.arr[_unwrap_arr(key)], device=self.device)

    def __ne__(self, other: object) -> Any:
        return _VisionTensor(self.arr != _unwrap_arr(other), device=self.device)

    def __eq__(self, other: object) -> Any:
        return _VisionTensor(self.arr == _unwrap_arr(other), device=self.device)

    def __mul__(self, other: Any) -> _VisionTensor:
        return _VisionTensor(self.arr * _unwrap_arr(other), device=self.device)

    def __truediv__(self, other: Any) -> _VisionTensor:
        return _VisionTensor(self.arr / _unwrap_arr(other), device=self.device)

    def __floordiv__(self, other: Any) -> _VisionTensor:
        return _VisionTensor(self.arr // _unwrap_arr(other), device=self.device)

    def __int__(self) -> int:
        return int(self.arr.item())


class _VisionFunctional:
    def pad(self, tensor: _VisionTensor, pad: tuple[int, int, int, int], *, value: float = 0.0) -> _VisionTensor:
        pad_left, pad_right, pad_top, pad_bottom = pad
        padded = np.pad(
            tensor.arr,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=value,
        )
        return _VisionTensor(padded, device=tensor.device)


class _VisionNN:
    def __init__(self) -> None:
        self.functional = _VisionFunctional()

    def Parameter(self, tensor: _VisionTensor, *, requires_grad: bool = False) -> _VisionTensor:  # noqa: N802
        _ = requires_grad
        return tensor


class _VisionTorch(FakeTorch):
    __version__ = "2.15.0-fake"
    Tensor = _VisionTensor
    uint8 = np.dtype(np.uint8)
    int32 = np.dtype(np.int32)
    long = np.dtype(np.int64)

    def __init__(self, *, cuda_available: bool = True) -> None:
        super().__init__(cuda_available=cuda_available)
        self.nn = _VisionNN()  # type: ignore[assignment]

    def device(self, name: str) -> Any:
        return _FakeDevice(name)

    def from_numpy(self, arr: np.ndarray) -> _VisionTensor:
        return _VisionTensor(np.asarray(arr), device="cpu")

    def tensor(
        self,
        data: Any,
        *,
        device: Any = "cpu",
        dtype: np.dtype[Any] | None = None,
    ) -> _VisionTensor:
        return _VisionTensor(np.asarray(data, dtype=dtype), device=str(device))

    def arange(self, *args: int, device: Any = "cuda", dtype: np.dtype[Any] | None = None) -> _VisionTensor:
        return _VisionTensor(np.arange(*args, dtype=dtype), device=str(device))

    def meshgrid(
        self,
        xs: _VisionTensor,
        ys: _VisionTensor,
        *,
        indexing: str = "xy",
    ) -> tuple[_VisionTensor, _VisionTensor]:
        gx, gy = np.meshgrid(xs.arr, ys.arr, indexing=indexing)  # type: ignore[call-overload]
        return _VisionTensor(gx, device=xs.device), _VisionTensor(gy, device=ys.device)

    def stack(self, tensors: Sequence[_VisionTensor], *, dim: int = 0) -> _VisionTensor:
        return _VisionTensor(np.stack([t.arr for t in tensors], axis=dim), device=tensors[0].device)

    def cat(self, tensors: Sequence[FakeTensor], *, dim: int = -1) -> _VisionTensor:
        return _VisionTensor(np.concatenate([t.arr for t in tensors], axis=dim), device=tensors[0].device)


class _VisionPtSlice:
    def __init__(self, raw_slice: Any) -> None:
        self._slice = raw_slice

    def get_dtype(self) -> str:
        return str(self._slice.get_dtype())

    def get_shape(self) -> list[int]:
        return [int(d) for d in self._slice.get_shape()]

    def __getitem__(self, key: Any) -> _VisionTensor:
        return _VisionTensor(np.asarray(self._slice[key]), device="cpu")


class _VisionPtReader:
    def __init__(self, reader: Any) -> None:
        self._reader = reader

    def keys(self) -> list[str]:
        return list(self._reader.keys())

    def get_slice(self, name: str) -> _VisionPtSlice:
        return _VisionPtSlice(self._reader.get_slice(name))

    def get_tensor(self, name: str) -> _VisionTensor:
        return _VisionTensor(np.asarray(self._reader.get_tensor(name)), device="cpu")


@contextlib.contextmanager
def _vision_safe_open(path: str | Path, *, framework: str = "numpy", device: str = "cpu") -> Iterator[Any]:
    _ = device
    with safe_open(str(path), framework="numpy") as reader:
        yield _VisionPtReader(reader) if framework == "pt" else reader


def _parse_exif_orientation(exif_bytes: bytes) -> int:
    tiff = exif_bytes.removeprefix(EXIF_PREFIX)
    endian = ">" if tiff[:2] == b"MM" else "<"
    (count,) = struct.unpack(f"{endian}H", tiff[8:10])
    for idx in range(count):
        base = 10 + idx * 12
        tag = struct.unpack(f"{endian}H", tiff[base : base + 2])[0]
        if tag == EXIF_ORIENTATION_TAG:
            return int(struct.unpack(f"{endian}H", tiff[base + 8 : base + 10])[0])
    return 1


def _apply_exif_orientation(arr: np.ndarray, orientation: int) -> np.ndarray:
    transforms: dict[int, Callable[[np.ndarray], np.ndarray]] = {
        1: lambda a: a,
        2: np.fliplr,
        3: lambda a: np.rot90(a, 2),
        4: np.flipud,
        5: lambda a: np.swapaxes(a, 0, 1),
        6: lambda a: np.rot90(a, 3),
        7: lambda a: np.rot90(np.fliplr(a), 1),
        8: lambda a: np.rot90(a, 1),
    }
    return np.ascontiguousarray(transforms[orientation](arr))


def _decode_real_png_rgba16(chunks: list[tuple[bytes, bytes]]) -> np.ndarray:
    ihdr = next(data for ctype, data in chunks if ctype == b"IHDR")
    width, height = struct.unpack(">II", ihdr[:8])
    raw = zlib.decompress(b"".join(data for ctype, data in chunks if ctype == b"IDAT"))
    row_bytes = 1 + width * 4 * 2
    out = np.empty((height, width, 4), dtype=np.uint8)
    for y in range(height):
        row = np.frombuffer(raw[y * row_bytes + 1 : (y + 1) * row_bytes], dtype=">u2").reshape(width, 4)
        out[y] = (row >> 8).astype(np.uint8)
    return out


class _FakePilImage:
    def __init__(
        self,
        arr: np.ndarray,
        *,
        mode: str,
        store: dict[int, tuple[np.ndarray, str, np.ndarray | None, dict[str, Any]]],
        palette: np.ndarray | None = None,
        info: dict[str, Any] | None = None,
    ) -> None:
        self.arr = np.asarray(arr, dtype=np.uint8)
        self.mode = mode
        self._store = store
        self._palette = palette
        self.info: dict[str, Any] = {} if info is None else dict(info)

    @property
    def size(self) -> tuple[int, int]:
        return int(self.arr.shape[1]), int(self.arr.shape[0])

    def getbands(self) -> tuple[str, ...]:
        return tuple(self.mode)

    def putpalette(self, palette: Sequence[int]) -> None:
        self._palette = np.asarray(palette, dtype=np.uint8).reshape(256, 3)

    def seek(self, frame: int) -> None:
        assert frame == 0

    def load(self) -> None:
        return None

    def save(self, buf: io.BytesIO, *, format: str, **kwargs: Any) -> None:  # noqa: A002
        saved_info = dict(self.info)
        for key in ("transparency", "exif"):
            if key in kwargs:
                saved_info[key] = kwargs[key]
        token = len(self._store) + 1
        self._store[token] = (self.arr.copy(), self.mode, self._palette, saved_info)
        if format == "PNG":
            w, h = self.size
            ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
            payload = (
                PNG_SIGNATURE
                + _png_chunk(b"IHDR", ihdr)
                + _png_chunk(b"IDAT", b"FAKE" + struct.pack(">I", token))
                + _png_chunk(b"IEND", b"")
            )
            buf.write(payload)
            return
        tag = format.encode("ascii")[:4].ljust(4, b"_")
        buf.write(b"FAKE" + tag + struct.pack(">I", token))

    def _to_rgba_array(self) -> np.ndarray:
        if self.mode == "RGBA":
            return self.arr.copy()
        if self.mode == "RGB":
            alpha = np.full((*self.arr.shape[:2], 1), 255, dtype=np.uint8)
            return np.concatenate([self.arr, alpha], axis=-1)
        if self.mode == "L":
            rgb = np.repeat(self.arr[:, :, None], 3, axis=-1)
            alpha = np.full((*self.arr.shape, 1), 255, dtype=np.uint8)
            return np.concatenate([rgb, alpha], axis=-1)
        if self.mode == "LA":
            rgb = np.repeat(self.arr[:, :, :1], 3, axis=-1)
            return np.concatenate([rgb, self.arr[:, :, 1:2]], axis=-1)
        assert self.mode == "P"
        assert self._palette is not None
        rgb = self._palette[self.arr]
        trns = self.info.get("transparency")
        alpha_lut = np.full(256, 255, dtype=np.uint8)
        if isinstance(trns, (bytes, bytearray)):
            alpha_lut[: len(trns)] = np.frombuffer(trns, dtype=np.uint8)
        return np.concatenate([rgb, alpha_lut[self.arr][:, :, None]], axis=-1)

    def convert(self, target_mode: str) -> _FakePilImage:
        if target_mode == self.mode:
            return _FakePilImage(self.arr.copy(), mode=target_mode, store=self._store, info=self.info)
        rgba = self._to_rgba_array()
        out = rgba[:, :, :3].copy() if target_mode == "RGB" else rgba
        return _FakePilImage(out, mode=target_mode, store=self._store)

    def resize(self, size: tuple[int, int], _resample: int) -> _FakePilImage:
        target_w, target_h = size
        ys = np.linspace(0, self.arr.shape[0] - 1, target_h).round().astype(np.int64)
        xs = np.linspace(0, self.arr.shape[1] - 1, target_w).round().astype(np.int64)
        resized = np.ascontiguousarray(self.arr[np.ix_(ys, xs)])
        return _FakePilImage(resized, mode=self.mode, store=self._store)

    def __array__(self, dtype: np.dtype[Any] | None = None) -> np.ndarray:
        return np.asarray(self.arr, dtype=dtype)


class _FakePilImageModule:
    class Resampling:
        BICUBIC = 3

    def __init__(self) -> None:
        self._store: dict[int, tuple[np.ndarray, str, np.ndarray | None, dict[str, Any]]] = {}

    def fromarray(self, arr: np.ndarray, mode: str | None = None) -> _FakePilImage:
        inferred = mode
        if inferred is None:
            if arr.ndim == 2:
                inferred = "L"
            elif arr.shape[2] == 4:
                inferred = "RGBA"
            else:
                inferred = "RGB"
        return _FakePilImage(arr, mode=inferred, store=self._store)

    def new(self, mode: str, size: tuple[int, int], color: tuple[int, ...]) -> _FakePilImage:
        w, h = size
        arr = np.broadcast_to(np.asarray(color, dtype=np.uint8), (h, w, len(mode))).copy()
        return _FakePilImage(arr, mode=mode, store=self._store)

    def alpha_composite(self, dst: _FakePilImage, src: _FakePilImage) -> _FakePilImage:
        sa = src.arr[:, :, 3:4].astype(np.int32)
        src_rgb = src.arr[:, :, :3].astype(np.int32)
        dst_rgb = dst.arr[:, :, :3].astype(np.int32)
        out_rgb = (src_rgb * sa + dst_rgb * (255 - sa) + 127) // 255
        out_a = np.full((src.arr.shape[0], src.arr.shape[1], 1), 255, dtype=np.uint8)
        return _FakePilImage(
            np.concatenate([out_rgb.astype(np.uint8), out_a], axis=-1),
            mode="RGBA",
            store=self._store,
        )

    def open(self, bio: io.BytesIO) -> _FakePilImage:
        raw = bio.read()
        if raw.startswith(PNG_SIGNATURE):
            chunks: list[tuple[bytes, bytes]] = []
            pos = len(PNG_SIGNATURE)
            while pos + 8 <= len(raw):
                length = struct.unpack(">I", raw[pos : pos + 4])[0]
                ctype = raw[pos + 4 : pos + 8]
                cdata = raw[pos + 8 : pos + 8 + length]
                chunks.append((ctype, cdata))
                pos += 12 + length
            idat = next(data for ctype, data in chunks if ctype == b"IDAT")
            exif_chunks = [data for ctype, data in chunks if ctype == b"eXIf"]
            if idat.startswith(b"FAKE"):
                token = struct.unpack(">I", idat[4:8])[0]
                arr, mode, palette, info = self._store[token]
                merged_info = dict(info)
                if exif_chunks:
                    merged_info["exif"] = exif_chunks[0]
                return _FakePilImage(arr.copy(), mode=mode, store=self._store, palette=palette, info=merged_info)
            rgba = _decode_real_png_rgba16(chunks)
            return _FakePilImage(rgba, mode="RGBA", store=self._store)
        assert raw.startswith(b"FAKE")
        token = struct.unpack(">I", raw[8:12])[0]
        arr, mode, palette, info = self._store[token]
        return _FakePilImage(arr.copy(), mode=mode, store=self._store, palette=palette, info=dict(info))


class _FakePilImageOps:
    def exif_transpose(self, im: _FakePilImage) -> _FakePilImage:
        exif = im.info.get("exif")
        if not isinstance(exif, (bytes, bytearray)):
            return im
        orientation = _parse_exif_orientation(bytes(exif))
        rotated = _apply_exif_orientation(im.arr, orientation)
        new_info = {k: v for k, v in im.info.items() if k != "exif"}
        return _FakePilImage(rotated, mode=im.mode, store=im._store, palette=im._palette, info=new_info)


class _FakePilPackage:
    __version__ = "13.0.0-fake"


@dataclass
class _FakeVisionConfig:
    hidden_size: int = VIS_HIDDEN
    patch_size: int = GEMMA4_PATCH_SIZE
    pooling_kernel_size: int = GEMMA4_POOLING_KERNEL
    _attn_implementation: str = "eager"


@dataclass
class _FakeTextConfig:
    hidden_size: int = TEXT_HIDDEN
    num_hidden_layers: int = NUM_TEXT_LAYERS
    layer_types: list[str] | None = None
    rms_norm_eps: float = 1e-6
    pad_token_id: int | None = 0
    final_logit_softcapping: float | None = 30.0
    vocab_size: int = VOCAB_SIZE
    _attn_implementation: str = "eager"
    _experts_implementation: str = "eager"


@dataclass
class _FakeGemma4Config:
    vision_config: Any
    text_config: Any
    image_token_id: int | None = IMAGE_TOKEN_ID


class _FakeGemma4CfgMod:
    Gemma4VisionConfig = _FakeVisionConfig
    Gemma4TextConfig = _FakeTextConfig


def _fake_aspect_ratio_size(
    *,
    height: int,
    width: int,
    patch_size: int,
    max_patches: int,
    pooling_kernel_size: int,
) -> tuple[int, int]:
    _ = patch_size, max_patches, pooling_kernel_size
    if height == EXACT_BYPASS_DIM and width == EXACT_BYPASS_DIM:
        return EXACT_BYPASS_DIM, EXACT_BYPASS_DIM
    if width > height:
        return UNIT_SIZE, 2 * UNIT_SIZE
    if height > width:
        return 3 * UNIT_SIZE, UNIT_SIZE
    return UNIT_SIZE, UNIT_SIZE


class _FakeGemma4ImageProcessor:
    def __init__(self, *, patch_size: int, pooling_kernel_size: int, max_soft_tokens: int) -> None:
        self.patch_size = patch_size
        self.pooling_kernel_size = pooling_kernel_size
        self.max_soft_tokens = max_soft_tokens
        self.override_soft_tokens: int | None = None

    def preprocess(self, *, images: _FakePilImage, do_rescale: bool, return_tensors: str) -> dict[str, Any]:
        _ = do_rescale, return_tensors
        rgb = vision_oracle_mod._pillow_reference_rgb8(cast(Any, images), composite_white=True)
        target_h, target_w = rgb.shape[:2]
        ph = target_h // self.patch_size
        pw = target_w // self.patch_size
        grid = rgb.reshape(ph, self.patch_size, pw, self.patch_size, 3)
        patches = np.ascontiguousarray(grid.transpose(0, 2, 1, 3, 4).reshape(1, ph * pw, -1))
        soft_tokens = (target_h // UNIT_SIZE) * (target_w // UNIT_SIZE)
        if self.override_soft_tokens is not None:
            soft_tokens = self.override_soft_tokens
        return {
            "pixel_values": _VisionTensor(patches, device="cpu"),
            "num_soft_tokens_per_image": [soft_tokens],
        }


class _FakeGemma4ImgProcMod:
    get_aspect_ratio_preserving_size = staticmethod(_fake_aspect_ratio_size)
    Gemma4ImageProcessor = _FakeGemma4ImageProcessor


class _FakeHandle:
    def __init__(self, hooks: list[Callable[..., Any]], fn: Callable[..., Any]) -> None:
        self._hooks = hooks
        self._fn = fn
        self.removed = False

    def remove(self) -> None:
        self.removed = True
        if self._fn in self._hooks:
            self._hooks.remove(self._fn)


class _HookableModule:
    def __init__(self, forward_fn: Callable[..., Any]) -> None:
        self._forward_fn = forward_fn
        self.hooks: list[Callable[..., Any]] = []

    def register_forward_hook(self, fn: Callable[..., Any]) -> _FakeHandle:
        self.hooks.append(fn)
        return _FakeHandle(self.hooks, fn)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self._forward_fn(*args, **kwargs)
        for hook in list(self.hooks):
            hook(self, args, out)
        return out


class _FakeVisionRotaryEmbedding:
    def __init__(self, _cfg: _FakeVisionConfig) -> None:
        self.device = "cpu"

    def to(self, device: Any) -> _FakeVisionRotaryEmbedding:
        self.device = str(device)
        return self


class _FakeVisionModel:
    def __init__(self, cfg: _FakeVisionConfig) -> None:
        self.cfg = cfg
        self.scale = np.ones((cfg.hidden_size,), dtype=np.float32)
        self.patch_embedder = _HookableModule(self._patch_embed)
        self.encoder = SimpleNamespace(
            layers=[_HookableModule(self._make_layer(i)) for i in range(NUM_VIT_LAYERS)],
            rotary_emb=None,
        )
        self.pooler = _HookableModule(self._pool)
        self.eval_called = False

    def load_state_dict(self, state: dict[str, _VisionTensor], *, strict: bool, assign: bool) -> None:
        assert strict
        assert assign
        self.scale = state["scale"].arr.astype(np.float32)

    def train(self, *, mode: bool = True) -> None:
        self.eval_called = not mode

    def _patch_embed(self, pixel_values: _VisionTensor) -> _VisionTensor:
        proj = pixel_values.arr[:, :, : self.cfg.hidden_size].astype(np.float32) * self.scale
        return _VisionTensor(proj, device=pixel_values.device)

    def _make_layer(self, layer_idx: int) -> Callable[[_VisionTensor], tuple[_VisionTensor]]:
        def _run(x: _VisionTensor) -> tuple[_VisionTensor]:
            return (_VisionTensor((x.arr + 0.01 * (layer_idx + 1)).astype(np.float32), device=x.device),)

        return _run

    def _pool(self, x: _VisionTensor, position_ids: _VisionTensor) -> _VisionTensor:
        batch = x.arr.shape[0]
        k2 = GEMMA4_POOLING_KERNEL * GEMMA4_POOLING_KERNEL
        valid = np.all(position_ids.arr != -1, axis=-1)
        counts = valid.sum(axis=-1) // k2
        max_st = max(int(counts.max()), 1)
        out = np.zeros((batch, max_st, self.cfg.hidden_size), dtype=np.float32)
        for b in range(batch):
            st = int(counts[b])
            out[b, :st] = x.arr[b, : st * k2].reshape(st, k2, self.cfg.hidden_size).mean(axis=1)
        return _VisionTensor(out, device=x.device)

    def __call__(self, *, pixel_values: _VisionTensor, pixel_position_ids: _VisionTensor) -> SimpleNamespace:
        h = self.patch_embedder(pixel_values)
        for layer in self.encoder.layers:
            h = layer(h)[0]
        pooled = self.pooler(h, pixel_position_ids)
        k2 = GEMMA4_POOLING_KERNEL * GEMMA4_POOLING_KERNEL
        counts = np.all(pixel_position_ids.arr != -1, axis=-1).sum(axis=-1) // k2
        slices = [pooled.arr[b, : int(counts[b])] for b in range(pooled.arr.shape[0])]
        return SimpleNamespace(last_hidden_state=_VisionTensor(np.concatenate(slices, axis=0), device=h.device))


class _FakeMultimodalEmbedder:
    def __init__(self, _vis_cfg: _FakeVisionConfig, _text_cfg: _FakeTextConfig) -> None:
        self.proj = np.zeros((TEXT_HIDDEN, VIS_HIDDEN), dtype=np.float32)

    def load_state_dict(self, state: dict[str, _VisionTensor], *, strict: bool, assign: bool) -> None:
        assert strict
        assert assign
        self.proj = state["proj.weight"].arr.astype(np.float32)

    def train(self, *, mode: bool = True) -> None:
        _ = mode

    def __call__(self, vision_tokens: _VisionTensor) -> _VisionTensor:
        return _VisionTensor(vision_tokens.arr.astype(np.float32) @ self.proj.T, device=vision_tokens.device)


class _FakeTextRotaryEmbedding:
    def __init__(self, _cfg: _FakeTextConfig) -> None:
        self.device = "cpu"

    def to(self, device: Any) -> _FakeTextRotaryEmbedding:
        self.device = str(device)
        return self

    def __call__(
        self,
        inputs_embeds: _VisionTensor,
        position_ids: _VisionTensor,
        *,
        layer_type: str,
    ) -> tuple[_VisionTensor, _VisionTensor]:
        _ = layer_type
        ones = np.ones((1, position_ids.shape[1], TEXT_HIDDEN), dtype=np.float32)
        return _VisionTensor(ones, device=inputs_embeds.device), _VisionTensor(ones * 0.0, device=inputs_embeds.device)


class _FakeTextDecoderLayer:
    def __init__(self, _cfg: _FakeTextConfig, layer_idx: int) -> None:
        self.layer_idx = layer_idx
        self.scale = np.ones((TEXT_HIDDEN,), dtype=np.float32)

    def load_state_dict(self, state: dict[str, _VisionTensor], *, strict: bool, assign: bool) -> None:
        assert strict
        assert assign
        self.scale = state["scale"].arr.astype(np.float32)

    def train(self, *, mode: bool = True) -> None:
        _ = mode

    def __call__(
        self,
        hidden_states: _VisionTensor,
        *,
        shared_kv_states: dict[str, Any],
        position_embeddings: Any,
        attention_mask: Any,
        position_ids: Any,
    ) -> _VisionTensor:
        _ = shared_kv_states, position_embeddings, attention_mask, position_ids
        out = (hidden_states.arr.astype(np.float32) * self.scale + 0.005 * (self.layer_idx + 1)).astype(
            ml_dtypes.bfloat16
        )
        return _VisionTensor(out, device=hidden_states.device)


class _FakeRMSNorm:
    def __init__(self, hidden_size: int, *, eps: float) -> None:
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight: _VisionTensor | None = None

    def __call__(self, hidden_states: _VisionTensor) -> _VisionTensor:
        assert self.weight is not None
        x = hidden_states.arr.astype(np.float32)
        inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + self.eps)
        out = (x * inv_rms * self.weight.arr.astype(np.float32)).astype(ml_dtypes.bfloat16)
        return _VisionTensor(out, device=hidden_states.device)


class _FakeGemma4ModelingMod:
    Gemma4VisionModel = _FakeVisionModel
    Gemma4MultimodalEmbedder = _FakeMultimodalEmbedder
    Gemma4VisionRotaryEmbedding = _FakeVisionRotaryEmbedding
    Gemma4TextRotaryEmbedding = _FakeTextRotaryEmbedding
    Gemma4TextDecoderLayer = _FakeTextDecoderLayer
    Gemma4RMSNorm = _FakeRMSNorm

    @staticmethod
    def get_block_sequence_ids_for_mask(mm_token_type_ids: _VisionTensor, *, device: Any) -> _VisionTensor:
        return _VisionTensor(mm_token_type_ids.arr.copy(), device=str(device))

    @staticmethod
    def create_masks_for_vision_model(**kwargs: Any) -> dict[str, None]:
        _ = kwargs
        return {"sliding_attention": None, "full_attention": None}


class _FakeTokenizer:
    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|image>": BOI_TOKEN_ID, "<|image|>": IMAGE_TOKEN_ID, "<image|>": EOI_TOKEN_ID}[token]

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if "<bos>" in text:
            return [2, 6, 7]
        return [8, 9, 10, 11, 12]


def _make_fake_transformers(cfg: _FakeGemma4Config) -> SimpleNamespace:
    return SimpleNamespace(
        __version__="5.0.0-fake",
        AutoConfig=SimpleNamespace(from_pretrained=lambda _path: cfg),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda _path: _FakeTokenizer()),
    )


def _install_vision_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda_available: bool = True,
    cfg: _FakeGemma4Config | None = None,
) -> _VisionTorch:
    fake_torch = _VisionTorch(cuda_available=cuda_available)
    layer_types = ["full_attention" if i % 6 == 5 else "sliding_attention" for i in range(NUM_TEXT_LAYERS)]
    resolved_cfg = cfg or _FakeGemma4Config(
        vision_config=_FakeVisionConfig(),
        text_config=_FakeTextConfig(layer_types=layer_types),
        image_token_id=IMAGE_TOKEN_ID,
    )
    monkeypatch.setattr(vision_oracle_mod, "_PIL", _FakePilPackage())
    monkeypatch.setattr(vision_oracle_mod, "_PIL_IMAGE", _FakePilImageModule())
    monkeypatch.setattr(vision_oracle_mod, "_PIL_IMAGE_OPS", _FakePilImageOps())
    monkeypatch.setattr(vision_oracle_mod, "_TORCH", fake_torch)
    monkeypatch.setattr(vision_oracle_mod, "_TORCHVISION", SimpleNamespace(__version__="0.29.0-fake"))
    monkeypatch.setattr(vision_oracle_mod, "_TRANSFORMERS", _make_fake_transformers(resolved_cfg))
    monkeypatch.setattr(vision_oracle_mod, "_GEMMA4_CFG_MOD", _FakeGemma4CfgMod)
    monkeypatch.setattr(vision_oracle_mod, "_GEMMA4_IMG_PROC_MOD", _FakeGemma4ImgProcMod)
    monkeypatch.setattr(vision_oracle_mod, "_GEMMA4_MODELING_MOD", _FakeGemma4ModelingMod)
    monkeypatch.setattr(vision_oracle_mod, "safe_open", _vision_safe_open)
    monkeypatch.setattr(activations_mod, "_TORCH", fake_torch)
    monkeypatch.setattr(activations_mod, "safe_open", _vision_safe_open)
    return fake_torch


def _write_fake_vit_checkpoint(ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(77)
    weights: dict[str, np.ndarray] = {
        f"{VISION_PREFIX}scale": rng.uniform(0.8, 1.2, size=(VIS_HIDDEN,)).astype(ml_dtypes.bfloat16),
        f"{EMBED_VISION_PREFIX}proj.weight": rng.normal(0.0, 0.2, size=(TEXT_HIDDEN, VIS_HIDDEN)).astype(
            ml_dtypes.bfloat16
        ),
        EMBED_TOKENS_TENSOR: rng.normal(0.0, 0.1, size=(VOCAB_SIZE, TEXT_HIDDEN)).astype(ml_dtypes.bfloat16),
        FINAL_NORM_TENSOR: rng.uniform(0.8, 1.2, size=(TEXT_HIDDEN,)).astype(ml_dtypes.bfloat16),
    }
    for layer_idx in range(NUM_TEXT_LAYERS):
        prefix = TEXT_LAYER_PREFIX_FMT.format(layer_idx=layer_idx)
        weights[f"{prefix}scale"] = rng.uniform(0.95, 1.05, size=(TEXT_HIDDEN,)).astype(ml_dtypes.bfloat16)
    save_file(weights, str(ckpt_dir / SINGLE_SAFETENSORS_FILENAME))
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")


def test_generate_vision_dsp_package_and_cli_headless(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_vision_fakes(monkeypatch)
    pkg_dir = tmp_path / "vision_dsp"
    manifest = generate_vision_dsp_package(pkg_dir, seed=20260417)
    assert verify_package(pkg_dir) == manifest
    assert manifest["metadata"]["pillow_version"] == "13.0.0-fake"

    lossless_ids = manifest["metadata"]["lossless_case_ids"].split(",")
    jpeg_ids = manifest["metadata"]["jpeg_case_ids"].split(",")
    assert "png_rgb8_exact_bypass" in lossless_ids
    assert "png_rgba8_alpha" in lossless_ids
    assert "png_rgba16_alpha" in lossless_ids
    assert "png_paletted_trns" in lossless_ids
    assert "png_exif_post_idat_8" in lossless_ids
    assert len(jpeg_ids) == 8

    with safe_open(str(pkg_dir / "references.safetensors"), framework="numpy") as reader:
        names = set(reader.keys())
        assert "cases.png_rgba8_alpha.pillow_discard_rgb8" in names
        bypass = reader.get_tensor("cases.png_rgb8_exact_bypass.pillow_rgb8")
        assert bypass.shape == (EXACT_BYPASS_DIM, EXACT_BYPASS_DIM, 3)
        for cid in ("png_rgb8_512", "png_rgba8_alpha", "jpeg_exif_6"):
            np.testing.assert_array_equal(
                reader.get_tensor(f"cases.{cid}.pillow_rgb8"),
                reader.get_tensor(f"cases.{cid}.torchvision_rgb8"),
            )

    cli_dir = tmp_path / "vision_dsp_cli"
    assert run_cli(["generate-vision-dsp", "--output", str(cli_dir), "--seed", "123"]) == 0
    assert run_cli(["verify", str(cli_dir)]) == 0


def test_capture_vision_vit_package_cpu_cuda_and_cli_headless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = _install_vision_fakes(monkeypatch, cuda_available=True)
    snap_dir = tmp_path / "snapshots" / "deadbeef1234"
    _write_fake_vit_checkpoint(snap_dir)

    cpu_dir = tmp_path / "vit_cpu"
    cpu_manifest = capture_vision_vit_package(cpu_dir, input_dir=snap_dir, device="cpu", max_logit_rows=4)
    assert verify_package(cpu_dir) == cpu_manifest
    assert cpu_manifest["revision"] == "deadbeef1234"
    assert cpu_manifest["metadata"]["single_soft_tokens"] == "2"
    assert cpu_manifest["metadata"]["multi_soft_tokens"] == "2,3"

    with safe_open(str(cpu_dir / "vision.safetensors"), framework="numpy") as vreader:
        assert np.array_equal(vreader.get_tensor("multi.cu_seqlens"), np.array([0, 18, 45], dtype=np.int32))
        assert np.array_equal(vreader.get_tensor("multi.soft_tokens_per_image"), np.array([2, 3], dtype=np.int32))
        assert vreader.get_tensor("single.position_ids").shape == (18, 2)
        assert vreader.get_tensor("multi.position_ids").shape == (45, 2)
        assert vreader.get_tensor("single.embed_vision_out").shape == (2, TEXT_HIDDEN)
        assert vreader.get_tensor("multi.embed_vision_out").shape == (5, TEXT_HIDDEN)
        for layer_idx in DEFAULT_VISION_VIT_LAYERS:
            assert vreader.get_tensor(f"single.encoder.layers.{layer_idx}.out").shape == (18, VIS_HIDDEN)
            assert vreader.get_tensor(f"multi.encoder.layers.{layer_idx}.out").shape == (45, VIS_HIDDEN)

    with safe_open(str(cpu_dir / "e2e.safetensors"), framework="numpy") as ereader:
        input_ids = ereader.get_tensor("e2e.input_ids")
        span = ereader.get_tensor("e2e.image_span")
        assert int(span[1]) == 2
        assert np.all(input_ids[int(span[0]) : int(span[0]) + int(span[1])] == IMAGE_TOKEN_ID)
        assert ereader.get_tensor("e2e.lm_head_logits").shape == (4, VOCAB_SIZE)
        for layer_idx in DEFAULT_TEXT_TRACE_LAYERS:
            assert ereader.get_tensor(f"e2e.layers.{layer_idx}.out").shape == (len(input_ids), TEXT_HIDDEN)

    fake_torch.backends.cuda.matmul.allow_tf32 = True
    cuda_dir = tmp_path / "vit_cuda"
    cuda_manifest = capture_vision_vit_package(cuda_dir, input_dir=snap_dir, device="cuda", max_logit_rows=4)
    assert verify_package(cuda_dir) == cuda_manifest
    assert fake_torch.backends.cuda.matmul.allow_tf32 is True
    assert fake_torch.cuda.empty_cache_calls > 0

    cli_dir = tmp_path / "vit_cli"
    assert (
        run_cli(
            [
                "capture-vision-vit",
                "--input",
                str(snap_dir),
                "--output",
                str(cli_dir),
                "--device",
                "auto",
                "--max-logit-rows",
                "3",
            ]
        )
        == 0
    )
    assert run_cli(["verify", str(cli_dir)]) == 0


def test_vision_dsp_helpers_and_exif_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_vision_fakes(monkeypatch, cuda_available=False)

    le_tiff = _build_tiff_orientation_exif(6, big_endian=False)
    be_tiff = _build_tiff_orientation_exif(8, big_endian=True)
    assert le_tiff.startswith(b"II")
    assert be_tiff.startswith(b"MM")
    assert _parse_exif_orientation(le_tiff) == 6
    assert _parse_exif_orientation(be_tiff) == 8

    minimal_png = (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", bytes(13))
        + _png_chunk(b"IDAT", b"abc")
        + PNG_IEND_MARKER
        + b"\xae\x42\x60\x82"
    )
    pre_png = _inject_png_exif(minimal_png, le_tiff, post_idat=False)
    post_png = _inject_png_exif(minimal_png, be_tiff, post_idat=True)
    assert pre_png.index(b"eXIf") < pre_png.index(b"IDAT")
    assert post_png.index(b"IDAT") < post_png.index(b"eXIf") < post_png.index(PNG_IEND_MARKER)

    with pytest.raises(GoldenError, match="invalid PNG bytes"):
        _inject_png_exif(b"not-a-png", le_tiff, post_idat=False)
    with pytest.raises(GoldenError, match="PNG missing IEND marker"):
        _inject_png_exif(PNG_SIGNATURE + bytes(40), le_tiff, post_idat=True)

    cpu_dev = cast(Any, _FakeDevice("cpu"))
    small_rgb = np.arange(UNIT_SIZE * UNIT_SIZE * 3, dtype=np.uint8).reshape(UNIT_SIZE, UNIT_SIZE, 3)
    patches_small, pos_small, st_small = _rgb8_to_gemma4_patches(small_rgb, cpu_dev)
    assert st_small == 1
    assert patches_small.shape == (1, GEMMA4_MAX_PATCHES, GEMMA4_PATCH_SIZE * GEMMA4_PATCH_SIZE * 3)
    assert int(pos_small.numpy()[0, -1, 0]) == -1
    recovered = _unpatchify_gemma4_rgb8(
        np.round(patches_small.numpy()[0] * 255.0).astype(np.uint8),
        UNIT_SIZE,
        UNIT_SIZE,
    )
    np.testing.assert_array_equal(recovered, small_rgb)

    full_rgb = np.zeros((45 * GEMMA4_PATCH_SIZE, 56 * GEMMA4_PATCH_SIZE, 3), dtype=np.uint8)
    patches_full, pos_full, st_full = _rgb8_to_gemma4_patches(full_rgb, cpu_dev)
    assert st_full == GEMMA4_MAX_PATCHES // (GEMMA4_POOLING_KERNEL * GEMMA4_POOLING_KERNEL)
    assert patches_full.shape[1] == GEMMA4_MAX_PATCHES
    assert bool(np.all(pos_full.numpy() != -1))

    bad_proc = _FakeGemma4ImageProcessor(
        patch_size=GEMMA4_PATCH_SIZE,
        pooling_kernel_size=GEMMA4_POOLING_KERNEL,
        max_soft_tokens=280,
    )
    bad_proc.override_soft_tokens = 99
    fake_im = cast(Any, vision_oracle_mod._PIL_IMAGE.fromarray(small_rgb, mode="RGB"))
    bad_proc_any = cast(Any, bad_proc)
    with pytest.raises(GoldenError, match="soft_tokens mismatch"):
        _torchvision_reference_rgb8(bad_proc_any, fake_im, UNIT_SIZE, UNIT_SIZE)


def test_vision_vit_snapshot_and_device_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_vision_fakes(monkeypatch, cuda_available=False)

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(GoldenError, match="HF snapshot directory not found"):
        resolve_default_gemma4_26b_snapshot()
    snaps = tmp_path / ".cache" / "huggingface" / "hub" / HF_CACHE_MODEL_DIR / "snapshots"
    snaps.mkdir(parents=True)
    with pytest.raises(GoldenError, match="no snapshot found"):
        resolve_default_gemma4_26b_snapshot()
    (snaps / "aaa111").mkdir()
    (snaps / "zzz999").mkdir()
    resolved_snap = resolve_default_gemma4_26b_snapshot()
    assert resolved_snap.name == "zzz999"
    assert _default_revision_from_path(resolved_snap) == "zzz999"
    assert _default_revision_from_path(tmp_path / "custom") == "local"

    with pytest.raises(GoldenError, match="unsupported --device"):
        _resolve_torch_device("mps")
    with pytest.raises(GoldenError, match=r"cuda\.is_available"):
        _resolve_torch_device("cuda")
    assert str(_resolve_torch_device("auto")) == "cpu"
    assert str(_resolve_torch_device("cpu")) == "cpu"

    cpu_dev = cast(Any, _FakeDevice("cpu"))
    with pytest.raises(GoldenError, match="no tensors matching prefix"):
        _load_prefixed_state_dict({}, VISION_PREFIX, cpu_dev)

    out_missing = tmp_path / "out_missing"
    missing_dir = tmp_path / "nope"
    with pytest.raises(GoldenError, match="checkpoint directory does not exist"):
        capture_vision_vit_package(out_missing, input_dir=missing_dir)


def test_vision_vit_config_and_hook_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_vision_fakes(monkeypatch, cuda_available=False)
    cpu_dev = cast(Any, _FakeDevice("cpu"))

    cfg_no_vision = cast(Any, _FakeGemma4Config(vision_config=None, text_config=_FakeTextConfig()))
    with pytest.raises(GoldenError, match="Gemma4VisionConfig"):
        _extract_gemma4_subconfigs(cfg_no_vision)

    cfg_no_text = cast(Any, _FakeGemma4Config(vision_config=_FakeVisionConfig(), text_config=None))
    with pytest.raises(GoldenError, match="Gemma4TextConfig"):
        _extract_gemma4_subconfigs(cfg_no_text)

    cfg_no_img_id = cast(
        Any,
        _FakeGemma4Config(vision_config=_FakeVisionConfig(), text_config=_FakeTextConfig(), image_token_id=None),
    )
    with pytest.raises(GoldenError, match="image_token_id"):
        _extract_gemma4_subconfigs(cfg_no_img_id)

    small_rgb = np.zeros((UNIT_SIZE, UNIT_SIZE, 3), dtype=np.uint8)
    patches_small, pos_small, _ = _rgb8_to_gemma4_patches(small_rgb, cpu_dev)
    bad_tower = _FakeVisionModel(_FakeVisionConfig())
    bad_tower.patch_embedder = _HookableModule(lambda _x: ())
    bad_embed = _FakeMultimodalEmbedder(_FakeVisionConfig(), _FakeTextConfig())
    bad_tower_any = cast(Any, bad_tower)
    bad_embed_any = cast(Any, bad_embed)
    with pytest.raises(GoldenError, match="unexpected non-tensor hook output"):
        _capture_vision_batch(bad_tower_any, bad_embed_any, patches_small, pos_small, (0,))
    assert not bad_tower.patch_embedder.hooks

    ckpt_dir = tmp_path / "bad_e2e_ckpt"
    _write_fake_vit_checkpoint(ckpt_dir)
    wmap = {EMBED_TOKENS_TENSOR: ckpt_dir / SINGLE_SAFETENSORS_FILENAME}
    text_cfg_full = cast(Any, _FakeTextConfig(layer_types=["full_attention"]))
    embeds_two = np.zeros((2, TEXT_HIDDEN), dtype=np.float32)
    with pytest.raises(GoldenError, match="e2e image mask count"):
        _build_text_inputs_embeds(
            text_cfg_full,
            IMAGE_TOKEN_ID,
            wmap,
            [2, IMAGE_TOKEN_ID, 6],
            embeds_two,
            device=cpu_dev,
        )

    text_cfg_missing_layers = cast(Any, _FakeTextConfig(layer_types=None))
    embeds_empty = np.zeros((0, TEXT_HIDDEN), dtype=np.float32)
    with pytest.raises(GoldenError, match="missing layer_types"):
        _run_streaming_multimodal_text_forward(
            text_cfg_missing_layers,
            IMAGE_TOKEN_ID,
            wmap,
            [2, 6],
            embeds_empty,
            trace_layers=(0,),
            device=cpu_dev,
        )

    monkeypatch.setattr(vision_oracle_mod, "_TORCHVISION", None)
    with pytest.raises(GoldenError, match="missing: torchvision"):
        _require_vision_hf_deps("test-op")
