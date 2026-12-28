"""Headless unit tests for the Gemma 4 12B UnifiedEmbedder golden oracle."""

from __future__ import annotations

import contextlib
import json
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
from warp_golden import unified_embedder_oracle as oracle_mod
from warp_golden.cli import run_cli
from warp_golden.package import (
    EMBED_TOKENS_TENSOR,
    FINAL_NORM_TENSOR,
    SINGLE_SAFETENSORS_FILENAME,
    GoldenError,
    verify_package,
)
from warp_golden.unified_embedder_oracle import (
    AUDIO_CASE_SPECS,
    AUDIO_SAMPLES_PER_TOKEN,
    EMBED_AUDIO_PREFIX,
    EMBED_VISION_PREFIX,
    HF_CACHE_MODEL_DIR,
    MAX_SOFT_TOKENS,
    MEDIA_KIND_AUDIO_PCM16K,
    MEDIA_KIND_ID_AUDIO_PCM16K,
    MEDIA_KIND_ID_IMAGE_RGB8,
    MEDIA_KIND_IMAGE_RGB8,
    MM_TYPE_AUDIO,
    MM_TYPE_IMAGE,
    MM_TYPE_TEXT,
    MODEL_PATCH_SIZE,
    PATCH_SIZE,
    POOLING_KERNEL_SIZE,
    TEXT_LAYER_PREFIX_FMT,
    VISION_CASE_SPECS,
    VISION_EMBEDDER_PREFIX,
    _build_prompt_inputs_embeds,
    _capture_audio_case,
    _capture_vision_case,
    _collect_audio_shard,
    _default_revision_from_path,
    _direct_48x48x3_bf16_and_pos,
    _E2EPromptSpec,
    _extract_unified_subconfigs,
    _load_prefixed_state_dict,
    _make_audio_waveform,
    _make_lowvar_rgb8,
    _MediaSpanSpec,
    _require_unified_hf_deps,
    _resolve_torch_device,
    _run_streaming_unified_text_forward,
    _UnifiedEncoders,
    capture_unified_embedder_package,
    resolve_default_gemma4_12b_snapshot,
)

PATCH_DIM = MODEL_PATCH_SIZE * MODEL_PATCH_SIZE * 3
MM_EMBED_DIM = 8
TEXT_HIDDEN = 8
POS_EMB_SIZE = 32
VOCAB_SIZE = 32
NUM_TEXT_LAYERS = 6

BOI_TOKEN_ID = 20
IMAGE_TOKEN_ID = 21
EOI_TOKEN_ID = 22
BOA_TOKEN_ID = 23
AUDIO_TOKEN_ID = 24
EOA_TOKEN_ID = 25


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


class _UnifiedTensor(FakeTensor):
    __hash__ = None

    def to(
        self,
        target: Any = None,
        *,
        device: Any = None,
        dtype: np.dtype[Any] | None = None,
    ) -> _UnifiedTensor:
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
        return _UnifiedTensor(out_arr.copy(), device=out_dev)

    def detach(self) -> _UnifiedTensor:
        return _UnifiedTensor(self.arr, device=self.device)

    def float(self) -> _UnifiedTensor:
        return _UnifiedTensor(self.arr.astype(np.float32), device=self.device)

    def cpu(self) -> _UnifiedTensor:
        return _UnifiedTensor(self.arr, device="cpu")

    def contiguous(self) -> _UnifiedTensor:
        return _UnifiedTensor(np.ascontiguousarray(self.arr), device=self.device)

    def view(self, *args: Any) -> _UnifiedTensor:
        if len(args) == 1 and isinstance(args[0], np.dtype):
            return _UnifiedTensor(self.arr.view(args[0]), device=self.device)
        shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
        return _UnifiedTensor(self.arr.reshape(shape), device=self.device)

    def reshape(self, *args: Any) -> _UnifiedTensor:
        shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
        return _UnifiedTensor(self.arr.reshape(shape), device=self.device)

    def unsqueeze(self, dim: int) -> _UnifiedTensor:
        return _UnifiedTensor(np.expand_dims(self.arr, axis=dim), device=self.device)

    def all(self, *, dim: int | None = None) -> _UnifiedTensor:
        res = np.all(self.arr) if dim is None else np.all(self.arr, axis=dim)
        return _UnifiedTensor(np.asarray(res), device=self.device)

    def __getitem__(self, key: Any) -> _UnifiedTensor:
        return _UnifiedTensor(self.arr[_unwrap_arr(key)], device=self.device)

    def __ne__(self, other: object) -> Any:
        return _UnifiedTensor(self.arr != _unwrap_arr(other), device=self.device)

    def __mul__(self, other: Any) -> _UnifiedTensor:
        return _UnifiedTensor(self.arr * _unwrap_arr(other), device=self.device)

    def __truediv__(self, other: Any) -> _UnifiedTensor:
        return _UnifiedTensor(self.arr / _unwrap_arr(other), device=self.device)


class _UnifiedNN:
    def Parameter(self, tensor: _UnifiedTensor, *, requires_grad: bool = False) -> _UnifiedTensor:  # noqa: N802
        _ = requires_grad
        return tensor


class _UnifiedTorch(FakeTorch):
    __version__ = "2.15.0-fake"
    Tensor = _UnifiedTensor
    uint8 = np.dtype(np.uint8)
    int32 = np.dtype(np.int32)
    long = np.dtype(np.int64)

    def __init__(self, *, cuda_available: bool = True) -> None:
        super().__init__(cuda_available=cuda_available)
        self.nn = _UnifiedNN()  # type: ignore[assignment]

    def device(self, name: str) -> Any:
        return _FakeDevice(name)

    def from_numpy(self, arr: np.ndarray) -> _UnifiedTensor:
        return _UnifiedTensor(np.asarray(arr), device="cpu")

    def tensor(
        self,
        data: Any,
        *,
        device: Any = "cpu",
        dtype: np.dtype[Any] | None = None,
    ) -> _UnifiedTensor:
        return _UnifiedTensor(np.asarray(data, dtype=dtype), device=str(device))

    def arange(self, *args: int, device: Any = "cuda", dtype: np.dtype[Any] | None = None) -> _UnifiedTensor:
        return _UnifiedTensor(np.arange(*args, dtype=dtype), device=str(device))

    def meshgrid(
        self,
        xs: _UnifiedTensor,
        ys: _UnifiedTensor,
        *,
        indexing: str = "xy",
    ) -> tuple[_UnifiedTensor, _UnifiedTensor]:
        gx, gy = np.meshgrid(xs.arr, ys.arr, indexing=indexing)  # type: ignore[call-overload]
        return _UnifiedTensor(gx, device=xs.device), _UnifiedTensor(gy, device=ys.device)

    def stack(self, tensors: Sequence[_UnifiedTensor], *, dim: int = 0) -> _UnifiedTensor:
        return _UnifiedTensor(np.stack([t.arr for t in tensors], axis=dim), device=tensors[0].device)

    def cat(self, tensors: Sequence[FakeTensor], *, dim: int = -1) -> _UnifiedTensor:
        return _UnifiedTensor(np.concatenate([t.arr for t in tensors], axis=dim), device=tensors[0].device)

    def equal(self, a: _UnifiedTensor, b: _UnifiedTensor) -> bool:
        return a.arr.dtype == b.arr.dtype and a.arr.shape == b.arr.shape and bool(np.array_equal(a.arr, b.arr))


class _UnifiedPtSlice:
    def __init__(self, raw_slice: Any) -> None:
        self._slice = raw_slice

    def get_dtype(self) -> str:
        return str(self._slice.get_dtype())

    def get_shape(self) -> list[int]:
        return [int(d) for d in self._slice.get_shape()]

    def __getitem__(self, key: Any) -> _UnifiedTensor:
        return _UnifiedTensor(np.asarray(self._slice[key]), device="cpu")


class _UnifiedPtReader:
    def __init__(self, reader: Any) -> None:
        self._reader = reader

    def keys(self) -> list[str]:
        return list(self._reader.keys())

    def get_slice(self, name: str) -> _UnifiedPtSlice:
        return _UnifiedPtSlice(self._reader.get_slice(name))

    def get_tensor(self, name: str) -> _UnifiedTensor:
        return _UnifiedTensor(np.asarray(self._reader.get_tensor(name)), device="cpu")


@contextlib.contextmanager
def _unified_safe_open(path: str | Path, *, framework: str = "numpy", device: str = "cpu") -> Iterator[Any]:
    _ = device
    with safe_open(str(path), framework="numpy") as reader:
        yield _UnifiedPtReader(reader) if framework == "pt" else reader


class _FakePilImage:
    def __init__(self, arr: np.ndarray, mode: str) -> None:
        self.arr = np.asarray(arr, dtype=np.uint8)
        self.mode = mode


class _FakePilImageModule:
    def fromarray(self, arr: np.ndarray, mode: str = "RGB") -> _FakePilImage:
        return _FakePilImage(arr, mode=mode)


class _FakePilPackage:
    __version__ = "13.0.0-fake"


@dataclass
class _FakeVisionConfig:
    patch_size: int = PATCH_SIZE
    pooling_kernel_size: int = POOLING_KERNEL_SIZE
    mm_embed_dim: int = MM_EMBED_DIM
    mm_posemb_size: int = POS_EMB_SIZE
    output_proj_dims: int = MM_EMBED_DIM
    rms_norm_eps: float = 1e-6


@dataclass
class _FakeAudioConfig:
    audio_embed_dim: int = AUDIO_SAMPLES_PER_TOKEN
    rms_norm_eps: float = 1e-6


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


@dataclass
class _FakeUnifiedConfig:
    vision_config: Any
    audio_config: Any
    text_config: Any
    boi_token_id: int | None = BOI_TOKEN_ID
    image_token_id: int | None = IMAGE_TOKEN_ID
    eoi_token_id: int | None = EOI_TOKEN_ID
    boa_token_id: int | None = BOA_TOKEN_ID
    audio_token_id: int | None = AUDIO_TOKEN_ID
    eoa_token_index: int | None = EOA_TOKEN_ID


class _FakeUnifiedCfgMod:
    Gemma4UnifiedVisionConfig = _FakeVisionConfig
    Gemma4UnifiedAudioConfig = _FakeAudioConfig
    Gemma4UnifiedTextConfig = _FakeTextConfig


class _FakeImageProcessor:
    def __init__(self, *, patch_size: int, pooling_kernel_size: int, max_soft_tokens: int) -> None:
        self.patch_size = patch_size
        self.pooling_kernel_size = pooling_kernel_size
        self.max_soft_tokens = max_soft_tokens
        self.corrupt_pixels = False
        self.corrupt_pos = False
        self.override_soft_tokens: int | None = None

    def preprocess(self, *, images: _FakePilImage, do_resize: bool, return_tensors: str) -> dict[str, Any]:
        assert do_resize is False
        assert return_tensors == "pt"
        rgb = images.arr
        h, w = rgb.shape[:2]
        gh, gw = h // MODEL_PATCH_SIZE, w // MODEL_PATCH_SIZE
        n_tok = gh * gw
        patches = (
            rgb.reshape(gh, MODEL_PATCH_SIZE, gw, MODEL_PATCH_SIZE, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(n_tok, PATCH_DIM)
            .astype(np.float32)
            / 255.0
        )
        if self.corrupt_pixels:
            patches[0, 0] = 0.0 if patches[0, 0] > 0.5 else 1.0
        gx, gy = np.meshgrid(np.arange(gw, dtype=np.int64), np.arange(gh, dtype=np.int64), indexing="xy")
        pos = np.stack([gx, gy], axis=-1).reshape(n_tok, 2)
        if self.corrupt_pos:
            pos = pos[:, ::-1].copy()

        pad_len = self.max_soft_tokens - n_tok
        if pad_len > 0:
            patches = np.pad(patches, ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
            pos = np.pad(pos, ((0, pad_len), (0, 0)), mode="constant", constant_values=-1)
        reported = n_tok if self.override_soft_tokens is None else self.override_soft_tokens
        return {
            "pixel_values": _UnifiedTensor(patches[None, :, :], device="cpu"),
            "image_position_ids": _UnifiedTensor(pos[None, :, :], device="cpu"),
            "num_soft_tokens_per_image": [reported],
        }


class _FakeAudioFeatureExtractor:
    def __init__(self, *, audio_samples_per_token: int, sampling_rate: int) -> None:
        self.audio_samples_per_token = audio_samples_per_token
        self.sampling_rate = sampling_rate
        self.bad_shape = False
        self.bad_mask = False

    def __call__(self, raw_speech: np.ndarray, *, return_tensors: str) -> dict[str, Any]:
        assert return_tensors == "pt"
        wav = np.asarray(raw_speech, dtype=np.float32)
        pad_len = (-len(wav)) % self.audio_samples_per_token
        if pad_len:
            wav = np.pad(wav, (0, pad_len), mode="constant", constant_values=0.0)
        n_tok = len(wav) // self.audio_samples_per_token
        feats = wav.reshape(1, n_tok, self.audio_samples_per_token)
        if self.bad_shape:
            feats = feats[:, :, :-1]
        mask = np.ones((1, n_tok), dtype=bool)
        if self.bad_mask:
            mask[0, -1] = False
        return {
            "input_features": _UnifiedTensor(feats, device="cpu"),
            "input_features_mask": _UnifiedTensor(mask, device="cpu"),
        }


class _FakeHandle:
    def __init__(self, hooks: list[Callable[..., Any]], fn: Callable[..., Any]) -> None:
        self._hooks = hooks
        self._fn = fn

    def remove(self) -> None:
        if self._fn in self._hooks:
            self._hooks.remove(self._fn)


class _HookableModule:
    def __init__(self, forward_fn: Callable[..., Any]) -> None:
        self._forward_fn = forward_fn
        self.pre_hooks: list[Callable[..., Any]] = []
        self.hooks: list[Callable[..., Any]] = []

    def register_forward_pre_hook(self, fn: Callable[..., Any]) -> _FakeHandle:
        self.pre_hooks.append(fn)
        return _FakeHandle(self.pre_hooks, fn)

    def register_forward_hook(self, fn: Callable[..., Any]) -> _FakeHandle:
        self.hooks.append(fn)
        return _FakeHandle(self.hooks, fn)

    def __call__(self, *args: Any) -> Any:
        for pre in list(self.pre_hooks):
            pre(self, args)
        out = self._forward_fn(*args)
        for hook in list(self.hooks):
            hook(self, args, out)
        return out


def _np_layernorm_bf16(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    xf = x.astype(np.float32)
    mean = np.mean(xf, axis=-1, keepdims=True)
    var = np.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    normed = (xf - mean) / np.sqrt(var + eps)
    out = normed * weight.astype(np.float32) + bias.astype(np.float32)
    return np.asarray(out, dtype=ml_dtypes.bfloat16)


def _np_rmsnorm_bf16(x: np.ndarray, weight: np.ndarray | None, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float32)
    mean_sq = np.mean(xf * xf, axis=-1, keepdims=True) + eps
    out = xf * (mean_sq**-0.5)
    if weight is not None:
        out = out * weight.astype(np.float32)
    return np.asarray(out, dtype=ml_dtypes.bfloat16)


class _FakeMultimodalEmbedder:
    def __init__(self, mm_cfg: Any, text_cfg: _FakeTextConfig) -> None:
        self.eps = mm_cfg.rms_norm_eps
        self.text_hidden = text_cfg.hidden_size
        self.proj_w = np.ones((text_cfg.hidden_size, AUDIO_SAMPLES_PER_TOKEN), dtype=ml_dtypes.bfloat16)
        self.corrupt_silence = False
        self.embedding_pre_projection_norm = _HookableModule(self._rms)

    def load_state_dict(self, state: dict[str, _UnifiedTensor], *, strict: bool, assign: bool) -> None:
        assert strict
        assert assign
        assert set(state.keys()) == {"embedding_projection.weight"}
        self.proj_w = state["embedding_projection.weight"].arr.copy()

    def train(self, *, mode: bool = True) -> None:
        _ = mode

    def _rms(self, x: _UnifiedTensor) -> _UnifiedTensor:
        out = _np_rmsnorm_bf16(x.arr, None, self.eps)
        if self.corrupt_silence:
            out = np.full_like(out, ml_dtypes.bfloat16(0.5))
        return _UnifiedTensor(out, device=x.device)

    def __call__(self, inputs_embeds: _UnifiedTensor) -> _UnifiedTensor:
        x_bf16 = _UnifiedTensor(inputs_embeds.arr.astype(ml_dtypes.bfloat16), device=inputs_embeds.device)
        normed = self.embedding_pre_projection_norm(x_bf16)
        proj = np.matmul(normed.arr.astype(np.float32), self.proj_w.astype(np.float32).T).astype(ml_dtypes.bfloat16)
        return _UnifiedTensor(proj, device=inputs_embeds.device)


class _FakeVisionEmbedder:
    def __init__(self, vision_cfg: _FakeVisionConfig, text_cfg: _FakeTextConfig) -> None:
        self.cfg = vision_cfg
        self.state: dict[str, np.ndarray] = {}
        self.patch_ln1 = _HookableModule(self._ln1)
        self.patch_dense = _HookableModule(self._dense)
        self.patch_ln2 = _HookableModule(self._ln2)
        self.pos_norm = _HookableModule(self._pos_norm)
        self.multimodal_embedder = _FakeMultimodalEmbedder(vision_cfg, text_cfg)

    def load_state_dict(self, state: dict[str, _UnifiedTensor], *, strict: bool, assign: bool) -> None:
        assert strict
        assert assign
        expected_keys = {
            "patch_ln1.weight",
            "patch_ln1.bias",
            "patch_dense.weight",
            "patch_dense.bias",
            "patch_ln2.weight",
            "patch_ln2.bias",
            "pos_embedding",
            "pos_norm.weight",
            "pos_norm.bias",
            "multimodal_embedder.embedding_projection.weight",
        }
        assert set(state.keys()) == expected_keys
        self.state = {k: v.arr.copy() for k, v in state.items()}
        self.multimodal_embedder.load_state_dict(
            {"embedding_projection.weight": state["multimodal_embedder.embedding_projection.weight"]},
            strict=True,
            assign=True,
        )

    def train(self, *, mode: bool = True) -> None:
        _ = mode

    def _ln1(self, x: _UnifiedTensor) -> _UnifiedTensor:
        out = _np_layernorm_bf16(x.arr, self.state["patch_ln1.weight"], self.state["patch_ln1.bias"])
        return _UnifiedTensor(out, device=x.device)

    def _dense(self, x: _UnifiedTensor) -> _UnifiedTensor:
        w = self.state["patch_dense.weight"].astype(np.float32)
        b = self.state["patch_dense.bias"].astype(np.float32)
        out = (np.matmul(x.arr.astype(np.float32), w.T) + b).astype(ml_dtypes.bfloat16)
        return _UnifiedTensor(out, device=x.device)

    def _ln2(self, x: _UnifiedTensor) -> _UnifiedTensor:
        out = _np_layernorm_bf16(x.arr, self.state["patch_ln2.weight"], self.state["patch_ln2.bias"])
        return _UnifiedTensor(out, device=x.device)

    def _pos_norm(self, x: _UnifiedTensor) -> _UnifiedTensor:
        out = _np_layernorm_bf16(x.arr, self.state["pos_norm.weight"], self.state["pos_norm.bias"])
        return _UnifiedTensor(out, device=x.device)

    def __call__(
        self,
        pixel_values: _UnifiedTensor,
        image_position_ids: _UnifiedTensor,
        *,
        return_dict: bool = False,
    ) -> SimpleNamespace:
        _ = return_dict
        pv_bf16 = _UnifiedTensor(pixel_values.arr.astype(ml_dtypes.bfloat16), device=pixel_values.device)
        h = self.patch_ln1(pv_bf16)
        h = self.patch_dense(h)
        h = self.patch_ln2(h)

        pos = image_position_ids.arr
        clamped = np.maximum(pos, 0)
        valid = (pos != -1).astype(np.float32)[..., None]
        pos_emb_tbl = self.state["pos_embedding"].astype(np.float32)
        px = pos_emb_tbl[clamped[..., 0], 0] * valid[..., 0, :]
        py = pos_emb_tbl[clamped[..., 1], 1] * valid[..., 1, :]
        added = (h.arr.astype(np.float32) + (px + py)).astype(ml_dtypes.bfloat16)
        h = self.pos_norm(_UnifiedTensor(added, device=h.device))
        pooled = self.multimodal_embedder(h)
        return SimpleNamespace(last_hidden_state=h, pooler_output=pooled)


class _FakeTextRotaryEmbedding:
    def __init__(self, _cfg: _FakeTextConfig) -> None:
        self.device = "cpu"

    def to(self, device: Any) -> _FakeTextRotaryEmbedding:
        self.device = str(device)
        return self

    def __call__(
        self,
        inputs_embeds: _UnifiedTensor,
        position_ids: _UnifiedTensor,
        *,
        layer_type: str,
    ) -> tuple[_UnifiedTensor, _UnifiedTensor]:
        _ = layer_type
        ones = np.ones((1, position_ids.shape[1], TEXT_HIDDEN), dtype=np.float32)
        return _UnifiedTensor(ones, device=inputs_embeds.device), _UnifiedTensor(
            ones * 0.0, device=inputs_embeds.device
        )


class _FakeTextDecoderLayer:
    def __init__(self, _cfg: _FakeTextConfig, layer_idx: int) -> None:
        self.layer_idx = layer_idx
        self.scale = np.ones((TEXT_HIDDEN,), dtype=np.float32)

    def load_state_dict(self, state: dict[str, _UnifiedTensor], *, strict: bool, assign: bool) -> None:
        assert strict
        assert assign
        self.scale = state["scale"].arr.astype(np.float32)

    def train(self, *, mode: bool = True) -> None:
        _ = mode

    def __call__(
        self,
        hidden_states: _UnifiedTensor,
        *,
        shared_kv_states: dict[str, Any],
        position_embeddings: Any,
        attention_mask: Any,
        position_ids: Any,
    ) -> _UnifiedTensor:
        _ = shared_kv_states, position_embeddings, attention_mask, position_ids
        out = (hidden_states.arr.astype(np.float32) * self.scale + 0.004 * (self.layer_idx + 1)).astype(
            ml_dtypes.bfloat16
        )
        return _UnifiedTensor(out, device=hidden_states.device)


class _FakeRMSNorm:
    def __init__(self, hidden_size: int, *, eps: float) -> None:
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight: _UnifiedTensor | None = None

    def __call__(self, hidden_states: _UnifiedTensor) -> _UnifiedTensor:
        assert self.weight is not None
        out = _np_rmsnorm_bf16(hidden_states.arr, self.weight.arr, self.eps)
        return _UnifiedTensor(out, device=hidden_states.device)


class _FakeUnifiedModelingMod:
    Gemma4UnifiedVisionEmbedder = _FakeVisionEmbedder
    Gemma4UnifiedMultimodalEmbedder = _FakeMultimodalEmbedder
    Gemma4UnifiedTextRotaryEmbedding = _FakeTextRotaryEmbedding
    Gemma4UnifiedTextDecoderLayer = _FakeTextDecoderLayer
    Gemma4UnifiedRMSNorm = _FakeRMSNorm

    def __init__(self) -> None:
        self.seen_mm_types: list[list[int]] = []

    def get_block_sequence_ids_for_mask(self, mm_token_type_ids: _UnifiedTensor, *, device: Any) -> _UnifiedTensor:
        mm_list = [int(v) for v in mm_token_type_ids.arr[0]]
        self.seen_mm_types.append(mm_list)
        is_vis = (mm_token_type_ids.arr == MM_TYPE_IMAGE) | (mm_token_type_ids.arr == 2)
        block_ids = np.where(is_vis, 0, -1).astype(np.int64)
        return _UnifiedTensor(block_ids, device=str(device))

    @staticmethod
    def create_masks_for_vision_model(**kwargs: Any) -> dict[str, None]:
        _ = kwargs
        return {"sliding_attention": None, "full_attention": None}


class _FakeTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if text.startswith("<bos>"):
            return [2, 3, 4]
        if "<turn|>" in text:
            return [10, 11, 12, 13, 14]
        return [6, 7]


def _install_unified_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda_available: bool = True,
    cfg: _FakeUnifiedConfig | None = None,
) -> tuple[_UnifiedTorch, _FakeUnifiedModelingMod]:
    fake_torch = _UnifiedTorch(cuda_available=cuda_available)
    layer_types = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(NUM_TEXT_LAYERS)]
    resolved_cfg = cfg or _FakeUnifiedConfig(
        vision_config=_FakeVisionConfig(),
        audio_config=_FakeAudioConfig(),
        text_config=_FakeTextConfig(layer_types=layer_types),
    )
    modeling_mod = _FakeUnifiedModelingMod()
    transformers_ns = SimpleNamespace(
        __version__="5.27.1-fake",
        AutoConfig=SimpleNamespace(from_pretrained=lambda _path: resolved_cfg),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda _path: _FakeTokenizer()),
    )
    monkeypatch.setattr(oracle_mod, "_PIL", _FakePilPackage())
    monkeypatch.setattr(oracle_mod, "_PIL_IMAGE", _FakePilImageModule())
    monkeypatch.setattr(oracle_mod, "_TORCH", fake_torch)
    monkeypatch.setattr(oracle_mod, "_TORCHVISION", SimpleNamespace(__version__="0.29.0-fake"))
    monkeypatch.setattr(oracle_mod, "_TRANSFORMERS", transformers_ns)
    monkeypatch.setattr(oracle_mod, "_UNIFIED_CFG_MOD", _FakeUnifiedCfgMod)
    monkeypatch.setattr(
        oracle_mod,
        "_UNIFIED_IMG_PROC_MOD",
        SimpleNamespace(Gemma4UnifiedImageProcessor=_FakeImageProcessor),
    )
    monkeypatch.setattr(
        oracle_mod,
        "_UNIFIED_AUDIO_FE_MOD",
        SimpleNamespace(Gemma4UnifiedAudioFeatureExtractor=_FakeAudioFeatureExtractor),
    )
    monkeypatch.setattr(oracle_mod, "_UNIFIED_MODELING_MOD", modeling_mod)
    monkeypatch.setattr(oracle_mod, "safe_open", _unified_safe_open)
    monkeypatch.setattr(activations_mod, "_TORCH", fake_torch)
    monkeypatch.setattr(activations_mod, "safe_open", _unified_safe_open)
    return fake_torch, modeling_mod


def _write_fake_unified_checkpoint(ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    weights: dict[str, np.ndarray] = {
        f"{VISION_EMBEDDER_PREFIX}patch_ln1.weight": rng.uniform(0.9, 1.1, size=(PATCH_DIM,)).astype(
            ml_dtypes.bfloat16
        ),
        f"{VISION_EMBEDDER_PREFIX}patch_ln1.bias": rng.normal(0.0, 0.05, size=(PATCH_DIM,)).astype(ml_dtypes.bfloat16),
        f"{VISION_EMBEDDER_PREFIX}patch_dense.weight": rng.normal(0.0, 0.05, size=(MM_EMBED_DIM, PATCH_DIM)).astype(
            ml_dtypes.bfloat16
        ),
        f"{VISION_EMBEDDER_PREFIX}patch_dense.bias": rng.normal(0.0, 0.05, size=(MM_EMBED_DIM,)).astype(
            ml_dtypes.bfloat16
        ),
        f"{VISION_EMBEDDER_PREFIX}patch_ln2.weight": rng.uniform(0.9, 1.1, size=(MM_EMBED_DIM,)).astype(
            ml_dtypes.bfloat16
        ),
        f"{VISION_EMBEDDER_PREFIX}patch_ln2.bias": rng.normal(0.0, 0.05, size=(MM_EMBED_DIM,)).astype(
            ml_dtypes.bfloat16
        ),
        f"{VISION_EMBEDDER_PREFIX}pos_embedding": rng.normal(0.0, 0.1, size=(POS_EMB_SIZE, 2, MM_EMBED_DIM)).astype(
            ml_dtypes.bfloat16
        ),
        f"{VISION_EMBEDDER_PREFIX}pos_norm.weight": rng.uniform(0.9, 1.1, size=(MM_EMBED_DIM,)).astype(
            ml_dtypes.bfloat16
        ),
        f"{VISION_EMBEDDER_PREFIX}pos_norm.bias": rng.normal(0.0, 0.05, size=(MM_EMBED_DIM,)).astype(
            ml_dtypes.bfloat16
        ),
        f"{EMBED_VISION_PREFIX}embedding_projection.weight": rng.normal(
            0.0, 0.15, size=(TEXT_HIDDEN, MM_EMBED_DIM)
        ).astype(ml_dtypes.bfloat16),
        f"{EMBED_AUDIO_PREFIX}embedding_projection.weight": rng.normal(
            0.0, 0.15, size=(TEXT_HIDDEN, AUDIO_SAMPLES_PER_TOKEN)
        ).astype(ml_dtypes.bfloat16),
        EMBED_TOKENS_TENSOR: rng.normal(0.0, 0.1, size=(VOCAB_SIZE, TEXT_HIDDEN)).astype(ml_dtypes.bfloat16),
        FINAL_NORM_TENSOR: rng.uniform(0.9, 1.1, size=(TEXT_HIDDEN,)).astype(ml_dtypes.bfloat16),
    }
    for layer_idx in range(NUM_TEXT_LAYERS):
        prefix = TEXT_LAYER_PREFIX_FMT.format(layer_idx=layer_idx)
        weights[f"{prefix}scale"] = rng.uniform(0.95, 1.05, size=(TEXT_HIDDEN,)).astype(ml_dtypes.bfloat16)
    save_file(weights, str(ckpt_dir / SINGLE_SAFETENSORS_FILENAME))
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "gemma4_unified"}), encoding="utf-8")


def test_capture_unified_embedder_vision_and_audio_headless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_unified_fakes(monkeypatch, cuda_available=True)
    snap_dir = tmp_path / "snapshots" / "b6ed86275a6a"
    _write_fake_unified_checkpoint(snap_dir)

    pkg_dir = tmp_path / "unified_cpu"
    manifest = capture_unified_embedder_package(pkg_dir, input_dir=snap_dir, device="cpu")
    assert verify_package(pkg_dir) == manifest
    assert manifest["revision"] == "b6ed86275a6a"
    assert set(manifest["files_sha256"]) == {"vision.safetensors", "audio.safetensors", "e2e.safetensors"}

    meta = manifest["metadata"]
    assert meta["vision_case_ids"] == ",".join(spec[0] for spec in VISION_CASE_SPECS)
    assert meta["audio_case_ids"] == ",".join(spec[0] for spec in AUDIO_CASE_SPECS)

    expected_vis_tokens = {"vis_textured": 35, "vis_280": 280, "vis_smooth_lowvar": 4}
    with safe_open(str(pkg_dir / "vision.safetensors"), framework="numpy") as vreader:
        for case_id, height, width, _kind in VISION_CASE_SPECS:
            n_tok = expected_vis_tokens[case_id]
            assert meta[f"vision.{case_id}.num_tokens"] == str(n_tok)
            rgb8 = vreader.get_tensor(f"vision.{case_id}.rgb8")
            assert rgb8.dtype == np.dtype(np.uint8)
            assert rgb8.shape == (height, width, 3)
            assert vreader.get_tensor(f"vision.{case_id}.raw_48x48x3_bf16").shape == (n_tok, PATCH_DIM)
            assert vreader.get_tensor(f"vision.{case_id}.after_ln1").shape == (n_tok, PATCH_DIM)
            for stage in ("after_dense", "after_ln2", "after_add_pos", "after_pos_norm", "after_rmsnorm"):
                arr = vreader.get_tensor(f"vision.{case_id}.{stage}")
                assert arr.dtype == np.dtype(ml_dtypes.bfloat16)
                assert arr.shape == (n_tok, MM_EMBED_DIM)
            embeds = vreader.get_tensor(f"vision.{case_id}.vision_embeds")
            assert embeds.dtype == np.dtype(ml_dtypes.bfloat16)
            assert embeds.shape == (n_tok, TEXT_HIDDEN)
        lowvar_rgb = vreader.get_tensor("vision.vis_smooth_lowvar.rgb8")
        assert 0.0015 < float(np.std(lowvar_rgb.astype(np.float64) / 255.0)) < 0.0025

    expected_aud_tokens = {
        "aud_len1": 1,
        "aud_len160": 1,
        "aud_len639": 1,
        "aud_len640": 1,
        "aud_len641": 2,
        "aud_len1000": 2,
        "aud_silence": 1,
        "aud_quiet": 2,
        "aud_30s": 750,
    }
    with safe_open(str(pkg_dir / "audio.safetensors"), framework="numpy") as areader:
        for case_id, length, _kind in AUDIO_CASE_SPECS:
            n_tok = expected_aud_tokens[case_id]
            assert meta[f"audio.{case_id}.num_samples"] == str(length)
            assert meta[f"audio.{case_id}.num_tokens"] == str(n_tok)
            assert areader.get_tensor(f"audio.{case_id}.pcm16k").shape == (length,)
            assert areader.get_tensor(f"audio.{case_id}.after_rmsnorm").shape == (n_tok, AUDIO_SAMPLES_PER_TOKEN)
            assert areader.get_tensor(f"audio.{case_id}.audio_embeds").shape == (n_tok, TEXT_HIDDEN)
        assert bool(np.all(areader.get_tensor("audio.aud_silence.after_rmsnorm").astype(np.float32) == 0.0))
        assert bool(np.all(areader.get_tensor("audio.aud_silence.audio_embeds").astype(np.float32) == 0.0))
        assert 5e-5 < float(np.std(areader.get_tensor("audio.aud_quiet.pcm16k").astype(np.float64))) < 2e-4


def test_capture_unified_embedder_e2e_cuda_and_cli_headless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch, modeling_mod = _install_unified_fakes(monkeypatch, cuda_available=True)
    snap_dir = tmp_path / "snapshots" / "b6ed86275a6a"
    _write_fake_unified_checkpoint(snap_dir)

    fake_torch.backends.cuda.matmul.allow_tf32 = True
    cuda_dir = tmp_path / "unified_cuda"
    manifest = capture_unified_embedder_package(cuda_dir, input_dir=snap_dir, device="cuda")
    assert verify_package(cuda_dir) == manifest
    assert fake_torch.backends.cuda.matmul.allow_tf32 is True
    assert fake_torch.cuda.empty_cache_calls > 0

    meta = manifest["metadata"]
    assert meta["e2e_case_ids"] == "e2e_image,e2e_audio_chunked,e2e_trimodal"

    expected_cases = (
        ("e2e_image", [(MEDIA_KIND_IMAGE_RGB8, MEDIA_KIND_ID_IMAGE_RGB8, 35)]),
        ("e2e_audio_chunked", [(MEDIA_KIND_AUDIO_PCM16K, MEDIA_KIND_ID_AUDIO_PCM16K, 600)]),
        (
            "e2e_trimodal",
            [
                (MEDIA_KIND_IMAGE_RGB8, MEDIA_KIND_ID_IMAGE_RGB8, 6),
                (MEDIA_KIND_AUDIO_PCM16K, MEDIA_KIND_ID_AUDIO_PCM16K, 2),
                (MEDIA_KIND_IMAGE_RGB8, MEDIA_KIND_ID_IMAGE_RGB8, 6),
                (MEDIA_KIND_AUDIO_PCM16K, MEDIA_KIND_ID_AUDIO_PCM16K, 2),
            ],
        ),
    )
    with safe_open(str(cuda_dir / "e2e.safetensors"), framework="numpy") as ereader:
        for eid, expected_media in expected_cases:
            toks = ereader.get_tensor(f"e2e.{eid}.prompt_tokens")
            spans = ereader.get_tensor(f"e2e.{eid}.media_spans")
            assert ereader.get_tensor(f"e2e.{eid}.embed_out_f32").shape == (len(toks), TEXT_HIDDEN)
            assert ereader.get_tensor(f"e2e.{eid}.ref_logprobs").shape == (len(toks) - 1,)
            assert ereader.get_tensor(f"e2e.{eid}.argmax_ids").shape == (len(toks) - 1,)
            assert meta[f"e2e.{eid}.media_count"] == str(len(expected_media))
            prev_end = 0
            for idx, (kind_str, kind_id, exp_count) in enumerate(expected_media):
                assert meta[f"e2e.{eid}.media.{idx}.kind"] == kind_str
                off = int(meta[f"e2e.{eid}.media.{idx}.token_offset"])
                cnt = int(meta[f"e2e.{eid}.media.{idx}.token_count"])
                key = meta[f"e2e.{eid}.media.{idx}.tensor_key"]
                assert cnt == exp_count
                assert off >= prev_end
                prev_end = off + cnt
                assert tuple(int(v) for v in spans[idx]) == (kind_id, off, cnt)
                expected_tok = IMAGE_TOKEN_ID if kind_str == MEDIA_KIND_IMAGE_RGB8 else AUDIO_TOKEN_ID
                assert bool(np.all(toks[off : off + cnt] == expected_tok))
                raw_media = ereader.get_tensor(key)
                expected_dtype = np.dtype(np.uint8) if kind_str == MEDIA_KIND_IMAGE_RGB8 else np.dtype(np.float32)
                assert raw_media.dtype == expected_dtype

    assert len(modeling_mod.seen_mm_types) == 3
    assert (modeling_mod.seen_mm_types[0].count(MM_TYPE_IMAGE), modeling_mod.seen_mm_types[0].count(MM_TYPE_AUDIO)) == (
        35,
        0,
    )
    assert (modeling_mod.seen_mm_types[1].count(MM_TYPE_IMAGE), modeling_mod.seen_mm_types[1].count(MM_TYPE_AUDIO)) == (
        0,
        600,
    )
    assert (modeling_mod.seen_mm_types[2].count(MM_TYPE_IMAGE), modeling_mod.seen_mm_types[2].count(MM_TYPE_AUDIO)) == (
        12,
        4,
    )
    assert all(v in (MM_TYPE_TEXT, MM_TYPE_IMAGE, MM_TYPE_AUDIO) for mm in modeling_mod.seen_mm_types for v in mm)

    cli_dir = tmp_path / "unified_cli"
    assert run_cli(["capture-unified-embedder", "--input", str(snap_dir), "--output", str(cli_dir)]) == 0
    assert run_cli(["verify", str(cli_dir)]) == 0


def test_unified_embedder_missing_hf_deps_and_device_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_unified_fakes(monkeypatch, cuda_available=False)

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(GoldenError, match="HF snapshot directory not found"):
        resolve_default_gemma4_12b_snapshot()
    snaps = tmp_path / ".cache" / "huggingface" / "hub" / HF_CACHE_MODEL_DIR / "snapshots"
    snaps.mkdir(parents=True)
    with pytest.raises(GoldenError, match="no snapshot found"):
        resolve_default_gemma4_12b_snapshot()
    (snaps / "aaa111").mkdir()
    (snaps / "zzz999").mkdir()
    resolved = resolve_default_gemma4_12b_snapshot()
    assert resolved.name == "zzz999"
    assert _default_revision_from_path(resolved) == "zzz999"
    assert _default_revision_from_path(tmp_path / "custom") == "local"

    with pytest.raises(GoldenError, match="unsupported --device"):
        _resolve_torch_device("mps")
    with pytest.raises(GoldenError, match=r"cuda\.is_available"):
        _resolve_torch_device("cuda")
    assert str(_resolve_torch_device("auto")) == "cpu"
    assert str(_resolve_torch_device("cpu")) == "cpu"

    cpu_dev = cast(Any, _FakeDevice("cpu"))
    with pytest.raises(GoldenError, match="no tensors matching prefix"):
        _load_prefixed_state_dict({}, VISION_EMBEDDER_PREFIX, cpu_dev)
    with pytest.raises(GoldenError, match="checkpoint directory does not exist"):
        capture_unified_embedder_package(tmp_path / "out", input_dir=tmp_path / "missing")

    monkeypatch.setattr(oracle_mod, "_UNIFIED_MODELING_MOD", None)
    with pytest.raises(GoldenError, match="requires the optional 'hf' extra"):
        _require_unified_hf_deps("capture-unified-embedder")
    assert run_cli(["capture-unified-embedder", "--output", str(tmp_path / "cli_fail")]) == 1


def test_unified_embedder_config_and_geometry_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_unified_fakes(monkeypatch, cuda_available=False)

    bad_cfgs = (
        ("Gemma4UnifiedVisionConfig", _FakeUnifiedConfig(None, _FakeAudioConfig(), _FakeTextConfig())),
        ("Gemma4UnifiedAudioConfig", _FakeUnifiedConfig(_FakeVisionConfig(), None, _FakeTextConfig())),
        ("Gemma4UnifiedTextConfig", _FakeUnifiedConfig(_FakeVisionConfig(), _FakeAudioConfig(), None)),
        (
            "eoa_token_index",
            _FakeUnifiedConfig(_FakeVisionConfig(), _FakeAudioConfig(), _FakeTextConfig(), eoa_token_index=None),
        ),
    )
    for pattern, cfg in bad_cfgs:
        with pytest.raises(GoldenError, match=pattern):
            _extract_unified_subconfigs(cast(Any, cfg))

    with pytest.raises(GoldenError, match="expected RGB8 image"):
        _direct_48x48x3_bf16_and_pos(np.zeros((48, 48), dtype=np.uint8))
    with pytest.raises(GoldenError, match="multiples of 48"):
        _direct_48x48x3_bf16_and_pos(np.zeros((50, 48, 3), dtype=np.uint8))
    with pytest.raises(GoldenError, match="audio length must be positive"):
        _make_audio_waveform(0, "signal", 1)
    with pytest.raises(GoldenError, match="unsupported audio fixture kind"):
        _make_audio_waveform(16, "square", 1)


def test_unified_embedder_capture_and_e2e_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_unified_fakes(monkeypatch, cuda_available=False)
    cpu_dev = cast(Any, _FakeDevice("cpu"))

    # Use non-square 48x96 RGB8 so (x, y) swap is observable.
    rect_rgb = _make_lowvar_rgb8(MODEL_PATCH_SIZE, 2 * MODEL_PATCH_SIZE, 1)
    dummy_ev = _FakeVisionEmbedder(_FakeVisionConfig(), _FakeTextConfig())
    bad_proc = _FakeImageProcessor(
        patch_size=PATCH_SIZE,
        pooling_kernel_size=POOLING_KERNEL_SIZE,
        max_soft_tokens=MAX_SOFT_TOKENS,
    )
    bad_proc.override_soft_tokens = 99
    with pytest.raises(GoldenError, match="soft token count mismatch"):
        _capture_vision_case(cast(Any, bad_proc), cast(Any, dummy_ev), rect_rgb, cpu_dev)

    bad_proc.override_soft_tokens = None
    bad_proc.corrupt_pixels = True
    with pytest.raises(GoldenError, match="not bit-exact"):
        _capture_vision_case(cast(Any, bad_proc), cast(Any, dummy_ev), rect_rgb, cpu_dev)

    bad_proc.corrupt_pixels = False
    bad_proc.corrupt_pos = True
    with pytest.raises(GoldenError, match="image_position_ids mismatch"):
        _capture_vision_case(cast(Any, bad_proc), cast(Any, dummy_ev), rect_rgb, cpu_dev)

    bad_proc.corrupt_pos = False
    dummy_ev.patch_ln1 = _HookableModule(lambda _x: ())
    with pytest.raises(GoldenError, match="unexpected non-tensor hook output"):
        _capture_vision_case(cast(Any, bad_proc), cast(Any, dummy_ev), rect_rgb, cpu_dev)
    assert not dummy_ev.patch_ln1.hooks

    good_fe = _FakeAudioFeatureExtractor(audio_samples_per_token=AUDIO_SAMPLES_PER_TOKEN, sampling_rate=16_000)
    good_ea = _FakeMultimodalEmbedder(_FakeAudioConfig(), _FakeTextConfig())
    with pytest.raises(GoldenError, match="non-empty 1D F32 waveform"):
        _capture_audio_case(cast(Any, good_fe), cast(Any, good_ea), np.zeros((2, 2), dtype=np.float32), cpu_dev)

    good_fe.bad_shape = True
    with pytest.raises(GoldenError, match="shape mismatch"):
        _capture_audio_case(cast(Any, good_fe), cast(Any, good_ea), np.ones(16, dtype=np.float32), cpu_dev)
    good_fe.bad_shape = False
    good_fe.bad_mask = True
    with pytest.raises(GoldenError, match="unexpected padding mask"):
        _capture_audio_case(cast(Any, good_fe), cast(Any, good_ea), np.ones(16, dtype=np.float32), cpu_dev)
    good_fe.bad_mask = False

    good_ea.corrupt_silence = True
    encoders = _UnifiedEncoders(
        img_processor=cast(Any, bad_proc),
        audio_extractor=cast(Any, good_fe),
        embed_vision=cast(Any, dummy_ev),
        embed_audio=cast(Any, good_ea),
        device=cpu_dev,
    )
    with pytest.raises(GoldenError, match="aud_silence did not produce exact zero"):
        _collect_audio_shard(encoders, seed=1, metadata={})

    ckpt_dir = tmp_path / "bad_e2e_ckpt"
    _write_fake_unified_checkpoint(ckpt_dir)
    wmap = {EMBED_TOKENS_TENSOR: ckpt_dir / SINGLE_SAFETENSORS_FILENAME}
    subcfg = _extract_unified_subconfigs(
        cast(
            Any,
            _FakeUnifiedConfig(_FakeVisionConfig(), _FakeAudioConfig(), _FakeTextConfig(layer_types=None)),
        )
    )
    span_one = _MediaSpanSpec(
        kind=MEDIA_KIND_IMAGE_RGB8,
        kind_id=MEDIA_KIND_ID_IMAGE_RGB8,
        token_offset=1,
        token_count=1,
        tensor_key="k",
        raw_array=rect_rgb,
        embeds_bf16=np.zeros((1, TEXT_HIDDEN), dtype=ml_dtypes.bfloat16),
    )
    with pytest.raises(GoldenError, match="placeholder token mismatch"):
        _build_prompt_inputs_embeds(subcfg, wmap, _E2EPromptSpec("bad_tok", [2, 3, 4], [span_one]), cpu_dev)
    with pytest.raises(GoldenError, match="placeholder count mismatch"):
        _build_prompt_inputs_embeds(
            subcfg,
            wmap,
            _E2EPromptSpec("extra_tok", [2, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 4], [span_one]),
            cpu_dev,
        )
    with pytest.raises(GoldenError, match="missing layer_types"):
        _run_streaming_unified_text_forward(subcfg, wmap, [], cpu_dev)
