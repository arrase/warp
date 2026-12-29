"""Headless unit tests for the google/embeddinggemma-2 clean-room golden oracle."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import ml_dtypes
import numpy as np
import pytest
from _fake_torch import FakeTensor, FakeTorch
from safetensors import safe_open

from warp_golden import embeddinggemma2_oracle as oracle_mod
from warp_golden.audio_oracle import (
    RESAMPLE_LOWPASS_FILTER_WIDTH,
    RESAMPLE_METHOD,
    RESAMPLE_ROLLOFF,
    TARGET_SAMPLE_RATE,
    expected_mel_frames,
    expected_resample_len,
)
from warp_golden.cli import run_cli
from warp_golden.embeddinggemma2_oracle import (
    AUDIO_30S_MEL_FRAMES,
    AUDIO_CASE_SPECS,
    AUDIO_MAX_SOFT_TOKENS,
    AUDIO_MEL_BINS,
    EMBEDDING_DIM,
    HF_CACHE_MODEL_DIR,
    MEDIA_KIND_ID_AUDIO_MEL128,
    MEDIA_KIND_ID_IMAGE_RGB8,
    MRL_DIMS,
    MULTIMODAL_RETRIEVAL_PAIRS,
    RETRIEVAL_DOCUMENTS,
    RETRIEVAL_FIXTURE_FILENAME,
    RETRIEVAL_QUERIES,
    SHORT_TEXT_CASES,
    SWA_BOUNDARY_SEQ_LEN,
    TEXT_SWA_LAYER_IDX,
    TRIMODAL_CASE_ID,
    VISION_CASE_SPECS,
    VISION_PATCH_SIZE,
    VISION_POOLING_KERNEL,
    _AudioCaseSpec,
    _build_swa_boundary_input_ids,
    _capture_audio_case,
    _capture_vision_case,
    _find_contiguous_span,
    _make_audio_signal,
    _make_pattern_rgb8,
    _OracleRuntime,
    _require_embeddinggemma2_hf_deps,
    _resample_to_16k,
    _resolve_torch_device,
    _VisionCaseSpec,
    capture_embeddinggemma2_package,
    compute_ndcg_at_k,
    compute_sscp,
    evaluate_retrieval_ndcg,
    pool_and_mrl_normalize,
    resolve_default_embeddinggemma2_snapshot,
)
from warp_golden.package import GoldenError, sha256_file, verify_package

TEXT_HIDDEN = 16
TEXT_LAYERS = 6
VIS_HIDDEN = 12
VIS_LAYERS = 16
AUD_HIDDEN = 16
AUD_OUT_PROJ = 24
BOS_TOKEN_ID = 2
EOS_TOKEN_ID = 1
BOI_TOKEN_ID = 255_999
IMAGE_TOKEN_ID = 258_880
EOI_TOKEN_ID = 258_882
BOA_TOKEN_ID = 256_000
AUDIO_TOKEN_ID = 258_881
EOA_TOKEN_ID = 258_883


class _FakeDevice:
    def __init__(self, name: str) -> None:
        self._name = name
        self.type = name.split(":", 1)[0]

    def __str__(self) -> str:
        return self._name


def _unwrap_arr(value: Any) -> Any:
    if isinstance(value, FakeTensor):
        return value.arr
    if isinstance(value, tuple):
        return tuple(_unwrap_arr(item) for item in value)
    return value


class _Eg2Tensor(FakeTensor):
    __hash__ = None

    def to(
        self,
        target: Any = None,
        *,
        device: Any = None,
        dtype: np.dtype[Any] | None = None,
    ) -> _Eg2Tensor:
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
        return _Eg2Tensor(out_arr.copy(), device=out_dev)

    def detach(self) -> _Eg2Tensor:
        return _Eg2Tensor(self.arr, device=self.device)

    def cpu(self) -> _Eg2Tensor:
        return _Eg2Tensor(self.arr, device="cpu")

    def contiguous(self) -> _Eg2Tensor:
        return _Eg2Tensor(np.ascontiguousarray(self.arr), device=self.device)

    def view(self, *args: Any) -> _Eg2Tensor:
        if len(args) == 1 and isinstance(args[0], np.dtype):
            return _Eg2Tensor(self.arr.view(args[0]), device=self.device)
        shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
        return _Eg2Tensor(self.arr.reshape(shape), device=self.device)

    def all(self, *, dim: int | None = None) -> _Eg2Tensor:
        res = np.all(self.arr) if dim is None else np.all(self.arr, axis=dim)
        return _Eg2Tensor(np.asarray(res), device=self.device)

    def sum(self, *, dim: int | None = None) -> _Eg2Tensor:
        res = np.sum(self.arr) if dim is None else np.sum(self.arr, axis=dim)
        return _Eg2Tensor(np.asarray(res), device=self.device)

    def __getitem__(self, key: Any) -> _Eg2Tensor:
        return _Eg2Tensor(self.arr[_unwrap_arr(key)], device=self.device)

    def __ne__(self, other: object) -> Any:
        return _Eg2Tensor(self.arr != _unwrap_arr(other), device=self.device)


class _Eg2Torch(FakeTorch):
    __version__ = "2.15.0-fake"
    Tensor = _Eg2Tensor
    int32 = np.dtype(np.int32)
    long = np.dtype(np.int64)

    def device(self, name: str) -> Any:
        return _FakeDevice(name)

    def from_numpy(self, arr: np.ndarray) -> _Eg2Tensor:
        return _Eg2Tensor(np.asarray(arr), device="cpu")

    def tensor(
        self,
        data: Any,
        *,
        device: Any = "cpu",
        dtype: np.dtype[Any] | None = None,
    ) -> _Eg2Tensor:
        return _Eg2Tensor(np.asarray(data, dtype=dtype), device=str(device))

    def ones(
        self,
        shape: tuple[int, ...],
        *,
        device: Any = "cpu",
        dtype: np.dtype[Any] | None = None,
    ) -> _Eg2Tensor:
        return _Eg2Tensor(np.ones(shape, dtype=dtype or np.int64), device=str(device))


class _FakeTorchaudioFunctional:
    def __init__(self, *, bad_length: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.bad_length = bad_length

    def resample(
        self,
        waveform: _Eg2Tensor,
        orig_freq: int,
        new_freq: int,
        *,
        lowpass_filter_width: int,
        rolloff: float,
        resampling_method: str,
    ) -> _Eg2Tensor:
        assert waveform.dtype == np.dtype(np.float64)
        assert new_freq == TARGET_SAMPLE_RATE
        assert lowpass_filter_width == RESAMPLE_LOWPASS_FILTER_WIDTH
        assert rolloff == RESAMPLE_ROLLOFF
        assert resampling_method == RESAMPLE_METHOD
        src = waveform.numpy()
        self.calls.append({"orig_freq": orig_freq, "src_len": int(src.shape[0])})
        out_len = expected_resample_len(int(src.shape[0]), orig_freq, new_freq)
        if self.bad_length:
            out_len += 1
        idx = np.linspace(0, max(int(src.shape[0]) - 1, 0), out_len, dtype=np.float64)
        return _Eg2Tensor(np.interp(idx, np.arange(src.shape[0], dtype=np.float64), src), device="cpu")


class _FakeTorchaudio:
    __version__ = "2.11.1-fake"

    def __init__(self, *, bad_length: bool = False) -> None:
        self.functional = _FakeTorchaudioFunctional(bad_length=bad_length)


class _FakePilImage:
    def __init__(self, arr: np.ndarray, mode: str) -> None:
        self.arr = np.asarray(arr, dtype=np.uint8)
        self.mode = mode


class _FakePilImageMod:
    def fromarray(self, arr: np.ndarray, mode: str = "RGB") -> _FakePilImage:
        return _FakePilImage(arr, mode=mode)


class _FakePilPkg:
    __version__ = "13.0.0-fake"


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

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        for pre in list(self.pre_hooks):
            pre(self, args)
        out = self._forward_fn(*args, **kwargs)
        for hook in list(self.hooks):
            hook(self, args, out)
        return out


class _FakeTokenizer:
    eos_token_id: int | None = EOS_TOKEN_ID

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        words = [w for w in text.replace("|", " ").split() if w]
        body = [100 + (sum(ord(ch) for ch in w) % 500) for w in words]
        if add_special_tokens:
            return [BOS_TOKEN_ID, *body, EOS_TOKEN_ID]
        return body


class _FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()
        self.calls: list[dict[str, Any]] = []
        self.bad_mel_shape = False
        self.bad_mel_mask = False
        self.bad_patch_count = False

    def _encode_image(self, images: _FakePilImage, out: dict[str, _Eg2Tensor]) -> int:
        h, w = int(images.arr.shape[0]), int(images.arr.shape[1])
        ph, pw = h // VISION_PATCH_SIZE, w // VISION_PATCH_SIZE
        n_patches = ph * pw
        img_soft = n_patches // (VISION_POOLING_KERNEL * VISION_POOLING_KERNEL)
        max_patches = n_patches + 9
        pv = np.zeros((1, max_patches, VISION_PATCH_SIZE * VISION_PATCH_SIZE * 3), dtype=np.float32)
        pv[0, :n_patches] = float(np.mean(images.arr)) / 255.0 + 0.1
        gx, gy = np.meshgrid(np.arange(pw, dtype=np.int64), np.arange(ph, dtype=np.int64), indexing="xy")
        pos = np.full((1, max_patches, 2), -1, dtype=np.int64)
        pos[0, :n_patches] = np.stack([gx, gy], axis=-1).reshape(n_patches, 2)
        if self.bad_patch_count:
            pos[0, n_patches - 1] = -1
        out["pixel_values"] = _Eg2Tensor(pv, device="cpu")
        out["image_position_ids"] = _Eg2Tensor(pos, device="cpu")
        return img_soft

    def _encode_audio(self, audio: np.ndarray, out: dict[str, _Eg2Tensor]) -> int:
        wav = np.asarray(audio, dtype=np.float32)
        t_mel = expected_mel_frames(int(wav.shape[0]))
        aud_soft = compute_sscp(t_mel)
        cols = AUDIO_MEL_BINS + 1 if self.bad_mel_shape else AUDIO_MEL_BINS
        base = float(np.mean(np.abs(wav)))
        mel = np.full((1, t_mel, cols), math.log(base + 0.001), dtype=np.float32)
        mask = np.ones((1, t_mel), dtype=bool)
        if self.bad_mel_mask and t_mel > 0:
            mask[0, -1] = False
        out["input_features"] = _Eg2Tensor(mel, device="cpu")
        out["input_features_mask"] = _Eg2Tensor(mask, device="cpu")
        return aud_soft

    def _build_ids(
        self,
        text: str | None,
        *,
        has_image: bool,
        has_audio: bool,
        img_soft: int,
        aud_soft: int,
    ) -> list[int]:
        ids: list[int] = [BOS_TOKEN_ID]
        if text is None:
            if has_image:
                ids.extend([BOI_TOKEN_ID, *([IMAGE_TOKEN_ID] * img_soft), EOI_TOKEN_ID])
            if has_audio:
                ids.extend([BOA_TOKEN_ID, *([AUDIO_TOKEN_ID] * aud_soft), EOA_TOKEN_ID])
            ids.append(EOS_TOKEN_ID)
            return ids

        for word in text.split():
            if word == "<|image|>":
                ids.extend([BOI_TOKEN_ID, *([IMAGE_TOKEN_ID] * img_soft), EOI_TOKEN_ID])
            elif word == "<|audio|>":
                ids.extend([BOA_TOKEN_ID, *([AUDIO_TOKEN_ID] * aud_soft), EOA_TOKEN_ID])
            else:
                ids.append(100 + (sum(ord(ch) for ch in word) % 500))
        ids.append(EOS_TOKEN_ID)
        return ids

    def __call__(
        self,
        *,
        text: str | None = None,
        images: _FakePilImage | None = None,
        audio: np.ndarray | None = None,
        return_tensors: str = "pt",
        images_kwargs: dict[str, Any] | None = None,
        audio_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, _Eg2Tensor]:
        assert return_tensors == "pt"
        self.calls.append(
            {
                "text": text,
                "has_image": images is not None,
                "has_audio": audio is not None,
                "images_kwargs": images_kwargs,
                "audio_kwargs": audio_kwargs,
            }
        )
        out: dict[str, _Eg2Tensor] = {}
        img_soft = 0
        aud_soft = 0

        if images is not None:
            assert images_kwargs == {"do_resize": False}
            img_soft = self._encode_image(images, out)
        if audio is not None:
            assert audio_kwargs == {"padding": False, "pad_to_multiple_of": None}
            aud_soft = self._encode_audio(audio, out)

        ids = self._build_ids(
            text,
            has_image=images is not None,
            has_audio=audio is not None,
            img_soft=img_soft,
            aud_soft=aud_soft,
        )
        out["input_ids"] = _Eg2Tensor(np.asarray([ids], dtype=np.int64), device="cpu")
        out["attention_mask"] = _Eg2Tensor(np.ones((1, len(ids)), dtype=np.int64), device="cpu")
        return out


@dataclass
class _FakeConfig:
    image_token_id: int | None = IMAGE_TOKEN_ID
    audio_token_id: int | None = AUDIO_TOKEN_ID


class _FakeVisionTower:
    def __init__(self) -> None:
        self.patch_embedder = _HookableModule(self._patch_embed)
        self.encoder = SimpleNamespace(layers=[_HookableModule(self._enc_layer) for _ in range(VIS_LAYERS)])
        self.pooler = _HookableModule(self._pooler)

    def _patch_embed(self, pv: _Eg2Tensor, pos: _Eg2Tensor) -> _Eg2Tensor:
        _ = pos
        b, n, _ = pv.shape
        base = np.mean(pv.arr, axis=-1, keepdims=True)
        out = np.broadcast_to(base, (b, n, VIS_HIDDEN)).astype(ml_dtypes.bfloat16).copy()
        return _Eg2Tensor(out, device=pv.device)

    def _enc_layer(self, h: _Eg2Tensor) -> _Eg2Tensor:
        return _Eg2Tensor((h.arr.astype(np.float32) + 0.01).astype(ml_dtypes.bfloat16), device=h.device)

    def _pooler(self, h: _Eg2Tensor, pos: _Eg2Tensor) -> tuple[_Eg2Tensor, _Eg2Tensor]:
        valid = np.all(pos.arr != -1, axis=-1)
        n_patches = int(np.sum(valid[0]))
        n_soft = n_patches // (VISION_POOLING_KERNEL * VISION_POOLING_KERNEL)
        max_soft = n_soft + 2
        pooled = np.zeros((1, max_soft, VIS_HIDDEN), dtype=np.float32)
        pooled[0, :n_soft] = h.arr[0, :n_soft].astype(np.float32) * 1.5 + 0.2
        mask = np.zeros((1, max_soft), dtype=bool)
        mask[0, :n_soft] = True
        return _Eg2Tensor(pooled, device=h.device), _Eg2Tensor(mask, device=h.device)

    def __call__(self, pixel_values: _Eg2Tensor, image_position_ids: _Eg2Tensor) -> _Eg2Tensor:
        h = self.patch_embedder(pixel_values, image_position_ids)
        for layer in self.encoder.layers:
            h = layer(h)
        pooled, mask = self.pooler(h, image_position_ids)
        return _Eg2Tensor(pooled.arr[mask.arr].astype(ml_dtypes.bfloat16), device=h.device)


class _FakeAudioLayer:
    def __init__(self) -> None:
        self.self_attn = _HookableModule(self._attn)
        self._block = _HookableModule(self._forward)

    def _attn(self, x: _Eg2Tensor) -> tuple[_Eg2Tensor, _Eg2Tensor]:
        out = (x.arr.astype(np.float32) * 0.9 + 0.05).astype(ml_dtypes.bfloat16)
        return _Eg2Tensor(out, device=x.device), _Eg2Tensor(np.ones((1, 1), dtype=np.float32), device=x.device)

    def _forward(self, x: _Eg2Tensor) -> _Eg2Tensor:
        attn_out, _ = self.self_attn(x)
        return _Eg2Tensor((attn_out.arr.astype(np.float32) + 0.02).astype(ml_dtypes.bfloat16), device=x.device)

    def register_forward_hook(self, fn: Callable[..., Any]) -> _FakeHandle:
        return self._block.register_forward_hook(fn)

    def __call__(self, x: _Eg2Tensor) -> _Eg2Tensor:
        return cast(_Eg2Tensor, self._block(x))


class _FakeAudioTower:
    def __init__(self) -> None:
        self.subsample_conv_projection = _HookableModule(self._sscp)
        self.layers = [_FakeAudioLayer()]
        self.output_proj = _HookableModule(self._out_proj)
        self.bad_sscp_mask = False

    def _sscp(self, mel: _Eg2Tensor, mask: _Eg2Tensor) -> tuple[_Eg2Tensor, _Eg2Tensor]:
        _ = mask
        t_mel = mel.shape[1]
        n_soft = compute_sscp(t_mel)
        mean_val = float(np.mean(mel.arr))
        hidden = np.full((1, n_soft, AUD_HIDDEN), mean_val * 0.1 + 0.3, dtype=ml_dtypes.bfloat16)
        out_mask = np.ones((1, n_soft), dtype=bool)
        if self.bad_sscp_mask and n_soft > 0:
            out_mask[0, -1] = False
        return _Eg2Tensor(hidden, device=mel.device), _Eg2Tensor(out_mask, device=mel.device)

    def _out_proj(self, x: _Eg2Tensor) -> _Eg2Tensor:
        out = np.tile(x.arr.astype(np.float32), (1, 1, 2))[:, :, :AUD_OUT_PROJ].astype(ml_dtypes.bfloat16)
        return _Eg2Tensor(out, device=x.device)

    def __call__(self, input_features: _Eg2Tensor, input_features_mask: _Eg2Tensor) -> _Eg2Tensor:
        h, _ = self.subsample_conv_projection(input_features, input_features_mask)
        h = self.layers[0](h)
        return cast(_Eg2Tensor, self.output_proj(h))


class _FakeLanguageModel:
    def __init__(self) -> None:
        self.ple = _HookableModule(self._ple)
        self.layers = [_HookableModule(self._layer) for _ in range(TEXT_LAYERS)]
        self.norm = _HookableModule(self._norm)

    def _ple(self, inputs_embeds: _Eg2Tensor) -> _Eg2Tensor:
        b, s, h = inputs_embeds.shape
        out = np.broadcast_to(inputs_embeds.arr[:, :, None, :], (b, s, TEXT_LAYERS, h)).copy()
        return _Eg2Tensor(out, device=inputs_embeds.device)

    def _layer(self, h: _Eg2Tensor) -> _Eg2Tensor:
        return _Eg2Tensor((h.arr.astype(np.float32) + 0.015).astype(ml_dtypes.bfloat16), device=h.device)

    def _norm(self, h: _Eg2Tensor) -> _Eg2Tensor:
        xf = h.arr.astype(np.float32)
        rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
        return _Eg2Tensor((xf / rms).astype(ml_dtypes.bfloat16), device=h.device)

    def __call__(self, inputs_embeds: _Eg2Tensor) -> _Eg2Tensor:
        _ = self.ple(inputs_embeds)
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        # Project [1, T, TEXT_HIDDEN] -> [1, T, EMBEDDING_DIM] deterministically with varied coordinates.
        base = h.arr.astype(np.float32)
        reps = (EMBEDDING_DIM + TEXT_HIDDEN - 1) // TEXT_HIDDEN
        tiled = np.tile(base, (1, 1, reps))[:, :, :EMBEDDING_DIM]
        scales = np.linspace(0.5, 1.5, EMBEDDING_DIM, dtype=np.float32)[None, None, :]
        proj = (tiled * scales).astype(ml_dtypes.bfloat16)
        return _Eg2Tensor(proj, device=h.device)


class _FakeEmbeddingGemma2Model:
    def __init__(self) -> None:
        self.config = _FakeConfig()
        self.device = "cpu"
        self.vision_tower: _FakeVisionTower | None = _FakeVisionTower()
        self.embed_vision: _HookableModule | None = _HookableModule(self._embed_vis)
        self.audio_tower: _FakeAudioTower | None = _FakeAudioTower()
        self.embed_audio: _HookableModule | None = _HookableModule(self._embed_aud)
        self.language_model = _FakeLanguageModel()
        self.corrupt_audio_soft_tokens = False

    def to(self, device: Any) -> _FakeEmbeddingGemma2Model:
        self.device = str(device)
        return self

    def train(self, *, mode: bool = True) -> None:
        _ = mode

    def _embed_vis(self, x: _Eg2Tensor) -> _Eg2Tensor:
        n = x.shape[0]
        arr = np.broadcast_to(x.arr.astype(np.float32)[:, :1], (n, TEXT_HIDDEN)).astype(ml_dtypes.bfloat16).copy()
        return _Eg2Tensor(arr, device=x.device)

    def _embed_aud(self, x: _Eg2Tensor) -> _Eg2Tensor:
        b, n, _ = x.shape
        out_n = n + 1 if self.corrupt_audio_soft_tokens else n
        arr = np.full((b, out_n, TEXT_HIDDEN), float(np.mean(x.arr.astype(np.float32))) + 0.1, dtype=ml_dtypes.bfloat16)
        return _Eg2Tensor(arr, device=x.device)

    def __call__(
        self,
        *,
        input_ids: _Eg2Tensor,
        attention_mask: _Eg2Tensor | None = None,
        pixel_values: _Eg2Tensor | None = None,
        image_position_ids: _Eg2Tensor | None = None,
        input_features: _Eg2Tensor | None = None,
        input_features_mask: _Eg2Tensor | None = None,
    ) -> SimpleNamespace:
        _ = attention_mask
        ids = input_ids.arr[0].astype(np.float32)
        cols = np.arange(1, TEXT_HIDDEN + 1, dtype=np.float32)[None, :]
        emb = np.sin(ids[:, None] * 0.07 + cols * 0.31) + 0.25
        inputs_embeds = emb[None, :, :].astype(ml_dtypes.bfloat16)

        if pixel_values is not None and image_position_ids is not None:
            assert self.vision_tower is not None
            assert self.embed_vision is not None
            vis_out = self.vision_tower(pixel_values, image_position_ids)
            vis_emb = self.embed_vision(vis_out)
            mask = input_ids.arr[0] == IMAGE_TOKEN_ID
            inputs_embeds[0, mask] = vis_emb.arr

        if input_features is not None and input_features_mask is not None:
            assert self.audio_tower is not None
            assert self.embed_audio is not None
            aud_out = self.audio_tower(input_features, input_features_mask)
            aud_emb = self.embed_audio(aud_out)
            if not self.corrupt_audio_soft_tokens:
                mask = input_ids.arr[0] == AUDIO_TOKEN_ID
                inputs_embeds[0, mask] = aud_emb.arr[0]

        projected = self.language_model(_Eg2Tensor(inputs_embeds, device=self.device))
        return SimpleNamespace(last_hidden_state=projected)


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda_available: bool = True,
) -> tuple[_Eg2Torch, _FakeTorchaudio, _FakeProcessor, _FakeEmbeddingGemma2Model]:
    fake_torch = _Eg2Torch(cuda_available=cuda_available)
    fake_ta = _FakeTorchaudio()
    fake_proc = _FakeProcessor()
    fake_model = _FakeEmbeddingGemma2Model()

    monkeypatch.setattr(oracle_mod, "_PIL", _FakePilPkg())
    monkeypatch.setattr(oracle_mod, "_PIL_IMAGE", _FakePilImageMod())
    monkeypatch.setattr(oracle_mod, "_TORCH", fake_torch)
    monkeypatch.setattr(oracle_mod, "_TORCHAUDIO", fake_ta)
    monkeypatch.setattr(oracle_mod, "_TORCHVISION", SimpleNamespace(__version__="0.29.0-fake"))
    monkeypatch.setattr(oracle_mod, "_TRANSFORMERS", SimpleNamespace(__version__="5.27.1-fake"))
    monkeypatch.setattr(
        oracle_mod,
        "_EMBED_GEMMA2_PROC_MOD",
        SimpleNamespace(EmbeddingGemma2Processor=SimpleNamespace(from_pretrained=lambda _path: fake_proc)),
    )
    monkeypatch.setattr(
        oracle_mod,
        "_EMBED_GEMMA2_MOD",
        SimpleNamespace(
            EmbeddingGemma2Model=SimpleNamespace(from_pretrained=lambda _path, **_kwargs: fake_model),
        ),
    )
    return fake_torch, fake_ta, fake_proc, fake_model


def test_sscp_and_ndcg_helpers() -> None:
    assert compute_sscp(1) == 1
    assert compute_sscp(4) == 1
    assert compute_sscp(5) == 2
    assert compute_sscp(79) == 20
    assert compute_sscp(399) == 100
    assert compute_sscp(AUDIO_30S_MEL_FRAMES) == AUDIO_MAX_SOFT_TOKENS
    with pytest.raises(GoldenError, match="mel_frames must be positive"):
        compute_sscp(0)

    assert compute_ndcg_at_k([2, 1, 0, 0], k=10) == pytest.approx(1.0)
    assert compute_ndcg_at_k([0, 0, 0], k=3) == 0.0
    expected_inv = ((1.0 / math.log2(4.0)) + (3.0 / math.log2(5.0))) / ((3.0 / math.log2(2.0)) + (1.0 / math.log2(3.0)))
    assert compute_ndcg_at_k([0, 0, 1, 2], k=10) == pytest.approx(expected_inv)
    assert compute_ndcg_at_k([0, 2], k=1) == 0.0

    with pytest.raises(GoldenError, match="k must be positive"):
        compute_ndcg_at_k([1], k=0)
    with pytest.raises(GoldenError, match="relevances must be non-empty"):
        compute_ndcg_at_k([])
    with pytest.raises(GoldenError, match="finite non-negative"):
        compute_ndcg_at_k([-1.0])
    with pytest.raises(GoldenError, match="finite non-negative"):
        compute_ndcg_at_k([float("nan")])


def test_pool_mrl_and_retrieval_eval() -> None:
    rng = np.random.default_rng(7)
    tokens = rng.normal(0.0, 1.0, size=(5, EMBEDDING_DIM)).astype(np.float32)
    mask = np.array([1, 1, 1, 0, 0], dtype=np.int64)
    mrl = pool_and_mrl_normalize(tokens, attention_mask=mask)
    pooled_ref = tokens[:3].mean(axis=0, dtype=np.float32)
    for dim in MRL_DIMS:
        vec = mrl[dim]
        assert vec.shape == (dim,)
        assert vec.dtype == np.dtype(np.float32)
        assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-5)
        expected = pooled_ref[:dim] / np.float32(np.linalg.norm(pooled_ref[:dim]))
        assert np.allclose(vec, expected, atol=1e-6)
    # Truncated slice of embed_768 is NOT unit-norm until re-normalized.
    assert float(np.linalg.norm(mrl[768][:128])) < 0.99

    with pytest.raises(GoldenError, match="expected non-empty 2D"):
        pool_and_mrl_normalize(np.ones(8, dtype=np.float32))
    with pytest.raises(GoldenError, match="non-finite"):
        pool_and_mrl_normalize(np.array([[1.0, float("nan")]], dtype=np.float32), dims=(2,))
    with pytest.raises(GoldenError, match="attention_mask length"):
        pool_and_mrl_normalize(tokens, attention_mask=np.ones(2, dtype=np.int64))
    with pytest.raises(GoldenError, match="no active tokens"):
        pool_and_mrl_normalize(tokens, attention_mask=np.zeros(5, dtype=np.int64))
    with pytest.raises(GoldenError, match="invalid MRL dimension"):
        pool_and_mrl_normalize(tokens, dims=(1024,))
    with pytest.raises(GoldenError, match="zero or non-finite L2 norm"):
        pool_and_mrl_normalize(np.zeros((2, 4), dtype=np.float32), dims=(4,))

    q_mat = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    d_mat = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]], dtype=np.float32)
    cos_mat, rankings, per_q, mean_ndcg = evaluate_retrieval_ndcg(q_mat, d_mat, [[0, 2, 1], [2, 0, 1]], k=3)
    assert rankings == [[1, 2, 0], [0, 2, 1]]
    assert cos_mat[0][1] == pytest.approx(1.0)
    assert per_q == [pytest.approx(1.0), pytest.approx(1.0)]
    assert mean_ndcg == pytest.approx(1.0)

    with pytest.raises(GoldenError, match="2D matrices"):
        evaluate_retrieval_ndcg(np.ones(2), d_mat, [[0, 1, 0]])
    with pytest.raises(GoldenError, match="dimension mismatch"):
        evaluate_retrieval_ndcg(np.ones((1, 3)), d_mat, [[0, 1, 0]])
    with pytest.raises(GoldenError, match="qrels row count"):
        evaluate_retrieval_ndcg(q_mat, d_mat, [[0, 1, 0]])
    with pytest.raises(GoldenError, match=r"qrels\[0\] length"):
        evaluate_retrieval_ndcg(q_mat, d_mat, [[0, 1], [1, 0]])
    with pytest.raises(GoldenError, match="zero-norm"):
        evaluate_retrieval_ndcg(np.zeros((1, 2)), d_mat, [[0, 1, 0]])


def _assert_text_and_vision_shards(pkg_dir: Path) -> None:
    with safe_open(str(pkg_dir / "text.safetensors"), framework="numpy") as treader:
        for cid, _prompt in SHORT_TEXT_CASES:
            ids = treader.get_tensor(f"text.{cid}.input_ids")
            t_len = int(ids.shape[0])
            assert ids.dtype == np.dtype(np.int32)
            assert treader.get_tensor(f"text.{cid}.inputs_embeds").shape == (t_len, TEXT_HIDDEN)
            assert treader.get_tensor(f"text.{cid}.ple_all").shape == (t_len, TEXT_LAYERS, TEXT_HIDDEN)
            assert treader.get_tensor(f"text.{cid}.layer0_out").shape == (t_len, TEXT_HIDDEN)
            assert treader.get_tensor(f"text.{cid}.layer5_out").shape == (t_len, TEXT_HIDDEN)
            assert treader.get_tensor(f"text.{cid}.final_norm").shape == (t_len, TEXT_HIDDEN)
            assert treader.get_tensor(f"text.{cid}.projected_tokens").shape == (t_len, EMBEDDING_DIM)
            for dim in MRL_DIMS:
                vec = treader.get_tensor(f"text.{cid}.embed_{dim}")
                assert vec.shape == (dim,)
                assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-5)

        swa_ids = treader.get_tensor("text.text_swa_boundary.input_ids")
        assert swa_ids.shape == (SWA_BOUNDARY_SEQ_LEN,)
        assert treader.get_tensor("text.text_swa_boundary.layer0_out").shape == (SWA_BOUNDARY_SEQ_LEN, TEXT_HIDDEN)
        assert treader.get_tensor("text.text_swa_boundary.layer5_out").shape == (SWA_BOUNDARY_SEQ_LEN, TEXT_HIDDEN)
        assert treader.get_tensor("text.text_swa_boundary.embed_768").shape == (768,)
        assert treader.get_tensor("text.text_swa_boundary.embed_256").shape == (256,)

    with safe_open(str(pkg_dir / "vision.safetensors"), framework="numpy") as vreader:
        for spec in VISION_CASE_SPECS:
            n_patches = (spec.height // VISION_PATCH_SIZE) * (spec.width // VISION_PATCH_SIZE)
            n_soft = n_patches // (VISION_POOLING_KERNEL * VISION_POOLING_KERNEL)
            assert vreader.get_tensor(f"vision.{spec.case_id}.rgb8").shape == (spec.height, spec.width, 3)
            assert vreader.get_tensor(f"vision.{spec.case_id}.patch_embed_out").shape == (n_patches, VIS_HIDDEN)
            assert vreader.get_tensor(f"vision.{spec.case_id}.layer0_out").shape == (n_patches, VIS_HIDDEN)
            assert vreader.get_tensor(f"vision.{spec.case_id}.layer15_out").shape == (n_patches, VIS_HIDDEN)
            pool_out = vreader.get_tensor(f"vision.{spec.case_id}.pooler_out")
            assert pool_out.dtype == np.dtype(np.float32)
            assert pool_out.shape == (n_soft, VIS_HIDDEN)
            assert vreader.get_tensor(f"vision.{spec.case_id}.embed_vision_out").shape == (n_soft, TEXT_HIDDEN)
            for dim in MRL_DIMS:
                assert float(np.linalg.norm(vreader.get_tensor(f"vision.{spec.case_id}.embed_{dim}"))) == pytest.approx(
                    1.0, abs=1e-5
                )


def _assert_audio_e2e_and_retrieval(
    pkg_dir: Path,
    meta: dict[str, str],
    fake_ta: _FakeTorchaudio,
    fake_proc: _FakeProcessor,
) -> None:
    with safe_open(str(pkg_dir / "audio.safetensors"), framework="numpy") as areader:
        assert meta["audio.aud_long_30s.mel_frames"] == str(AUDIO_30S_MEL_FRAMES)
        assert meta["audio.aud_long_30s.num_tokens"] == str(AUDIO_MAX_SOFT_TOKENS)
        assert areader.get_tensor("audio.aud_long_30s.mel128_f32").shape == (AUDIO_30S_MEL_FRAMES, AUDIO_MEL_BINS)
        assert areader.get_tensor("audio.aud_long_30s.embed_audio_out").shape == (AUDIO_MAX_SOFT_TOKENS, TEXT_HIDDEN)
        for cid in ("aud_short_44k", "aud_medium_48k"):
            n_tok = int(meta[f"audio.{cid}.num_tokens"])
            assert areader.get_tensor(f"audio.{cid}.sscp_out").shape == (n_tok, AUD_HIDDEN)
            assert areader.get_tensor(f"audio.{cid}.conformer_layer0_attn_out").shape == (n_tok, AUD_HIDDEN)
            assert areader.get_tensor(f"audio.{cid}.conformer_layer0_out").shape == (n_tok, AUD_HIDDEN)
            assert areader.get_tensor(f"audio.{cid}.conformer_output_proj").shape == (n_tok, AUD_OUT_PROJ)
            assert areader.get_tensor(f"audio.{cid}.embed_audio_out").shape == (n_tok, TEXT_HIDDEN)
        assert bool(np.isfinite(areader.get_tensor("audio.aud_silence.embed_768")).all())
        seen_srs = {call["orig_freq"] for call in fake_ta.functional.calls}
        assert {44_100, 48_000}.issubset(seen_srs)

    with safe_open(str(pkg_dir / "e2e.safetensors"), framework="numpy") as ereader:
        spans = ereader.get_tensor(f"e2e.{TRIMODAL_CASE_ID}.media_spans")
        assert int(spans[0, 0]) == MEDIA_KIND_ID_IMAGE_RGB8
        assert int(spans[1, 0]) == MEDIA_KIND_ID_AUDIO_MEL128
        assert ereader.get_tensor(f"e2e.{TRIMODAL_CASE_ID}.image_rgb8").dtype == np.dtype(np.uint8)
        assert ereader.get_tensor(f"e2e.{TRIMODAL_CASE_ID}.audio_mel128_f32").dtype == np.dtype(np.float32)
        for dim in MRL_DIMS:
            assert ereader.get_tensor(f"e2e.{TRIMODAL_CASE_ID}.embed_{dim}").shape == (dim,)

    for call in fake_proc.calls:
        if call["has_image"] or call["has_audio"]:
            text_arg = call["text"]
            assert text_arg is None or ("task:" not in text_arg and "title:" not in text_arg)

    fixture_path = pkg_dir / RETRIEVAL_FIXTURE_FILENAME
    assert fixture_path.is_file()
    assert meta["retrieval_fixture_sha256"] == sha256_file(fixture_path)
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert len(fixture["text_retrieval"]["queries"]) == len(RETRIEVAL_QUERIES) == 8
    assert len(fixture["text_retrieval"]["documents"]) == len(RETRIEVAL_DOCUMENTS) == 16
    assert len(fixture["multimodal_retrieval"]["pairs"]) == len(MULTIMODAL_RETRIEVAL_PAIRS) == 4
    for dim in MRL_DIMS:
        t_dim = fixture["text_retrieval"]["by_dim"][str(dim)]
        assert len(t_dim["query_embeddings"]) == 8
        assert len(t_dim["document_embeddings"]) == 16
        assert len(t_dim["cosine_matrix"]) == 8
        assert len(t_dim["cosine_matrix"][0]) == 16
        assert 0.0 <= t_dim["mean_ndcg_at_10"] <= 1.0
        m_dim = fixture["multimodal_retrieval"]["by_dim"][str(dim)]
        assert len(m_dim["text_embeddings"]) == 4
        assert len(m_dim["media_embeddings"]) == 4
        assert 0.0 <= m_dim["mean_ndcg_at_4"] <= 1.0


def test_capture_embeddinggemma2_full_package_and_cli_headless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch, fake_ta, fake_proc, _fake_model = _install_fakes(monkeypatch, cuda_available=True)
    snap_dir = tmp_path / "snapshots" / "f9972ac22e69"
    snap_dir.mkdir(parents=True)

    fake_torch.backends.cuda.matmul.allow_tf32 = True
    pkg_dir = tmp_path / "eg2_cuda"
    manifest = capture_embeddinggemma2_package(pkg_dir, input_dir=snap_dir, device="cuda")

    assert verify_package(pkg_dir) == manifest
    assert manifest["revision"] == "f9972ac22e69"
    assert fake_torch.backends.cuda.matmul.allow_tf32 is True
    assert fake_torch.cuda.empty_cache_calls > 0
    assert set(manifest["files_sha256"]) == {
        "text.safetensors",
        "vision.safetensors",
        "audio.safetensors",
        "e2e.safetensors",
        "retrieval.safetensors",
    }

    meta = manifest["metadata"]
    assert meta["text_case_ids"] == "text_query,text_doc,text_swa_boundary"
    assert meta["vision_case_ids"] == ",".join(spec.case_id for spec in VISION_CASE_SPECS)
    assert meta["audio_case_ids"] == ",".join(spec.case_id for spec in AUDIO_CASE_SPECS)
    assert meta["e2e_case_ids"] == TRIMODAL_CASE_ID

    _assert_text_and_vision_shards(pkg_dir)
    _assert_audio_e2e_and_retrieval(pkg_dir, meta, fake_ta, fake_proc)

    cli_dir = tmp_path / "eg2_cli"
    cli_args = ["capture-embeddinggemma2", "--input", str(snap_dir), "--output", str(cli_dir), "--device", "cpu"]
    assert run_cli(cli_args) == 0
    assert run_cli(["verify", str(cli_dir)]) == 0


def test_missing_deps_snapshot_and_device_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fakes(monkeypatch, cuda_available=False)

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(GoldenError, match="HF snapshot directory not found"):
        resolve_default_embeddinggemma2_snapshot()
    snaps = tmp_path / ".cache" / "huggingface" / "hub" / HF_CACHE_MODEL_DIR / "snapshots"
    snaps.mkdir(parents=True)
    with pytest.raises(GoldenError, match="no snapshot found"):
        resolve_default_embeddinggemma2_snapshot()
    (snaps / "aaa111").mkdir()
    (snaps / "zzz999").mkdir()
    assert resolve_default_embeddinggemma2_snapshot().name == "zzz999"

    with pytest.raises(GoldenError, match="unsupported --device"):
        _resolve_torch_device("mps")
    with pytest.raises(GoldenError, match=r"cuda\.is_available"):
        _resolve_torch_device("cuda")
    assert str(_resolve_torch_device("auto")) == "cpu"
    assert str(_resolve_torch_device("cpu")) == "cpu"

    with pytest.raises(GoldenError, match="checkpoint directory does not exist"):
        capture_embeddinggemma2_package(tmp_path / "out", input_dir=tmp_path / "missing")

    monkeypatch.setattr(oracle_mod, "_EMBED_GEMMA2_MOD", None)
    with pytest.raises(GoldenError, match="requires the optional 'hf' extra"):
        _require_embeddinggemma2_hf_deps("capture-embeddinggemma2")
    assert run_cli(["capture-embeddinggemma2", "--output", str(tmp_path / "cli_fail")]) == 1


def test_synthesis_and_span_negative_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_torch, fake_ta, fake_proc, _fake_model = _install_fakes(monkeypatch, cuda_available=False)

    with pytest.raises(GoldenError, match="multiples of 48"):
        _make_pattern_rgb8(50, 48, "stripes", 1)
    with pytest.raises(GoldenError, match="unsupported synthetic image pattern"):
        _make_pattern_rgb8(48, 48, "dots", 1)
    with pytest.raises(GoldenError, match="invalid audio synthesis"):
        _make_audio_signal(0, 16_000, "speech", 1)
    with pytest.raises(GoldenError, match="unsupported audio signal kind"):
        _make_audio_signal(16, 16_000, "square", 1)
    with pytest.raises(GoldenError, match="non-empty 1D F32 waveform"):
        _resample_to_16k(np.zeros((2, 2), dtype=np.float32), 48_000)

    fake_ta.functional.bad_length = True
    with pytest.raises(GoldenError, match="resample length mismatch"):
        _resample_to_16k(np.ones(480, dtype=np.float32), 48_000)
    fake_ta.functional.bad_length = False

    with pytest.raises(GoldenError, match="missing placeholder tokens"):
        _find_contiguous_span(np.array([1, 2, 3], dtype=np.int32), IMAGE_TOKEN_ID, "image")
    with pytest.raises(GoldenError, match="not contiguous"):
        _find_contiguous_span(np.array([IMAGE_TOKEN_ID, 5, IMAGE_TOKEN_ID], dtype=np.int32), IMAGE_TOKEN_ID, "image")

    fake_proc.tokenizer.eos_token_id = None
    with pytest.raises(GoldenError, match="missing eos_token_id"):
        _build_swa_boundary_input_ids(cast(Any, fake_proc))
    fake_proc.tokenizer.eos_token_id = EOS_TOKEN_ID


def test_vision_and_audio_negative_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_torch, _fake_ta, fake_proc, fake_model = _install_fakes(monkeypatch, cuda_available=False)
    runtime = _OracleRuntime(
        model=cast(Any, fake_model),
        processor=cast(Any, fake_proc),
        device=cast(Any, _FakeDevice("cpu")),
    )

    vis_spec = _VisionCaseSpec("v_bad", 48, 48, "textured")
    with pytest.raises(GoldenError, match="expected RGB8 image"):
        _capture_vision_case(runtime, vis_spec, np.zeros((48, 48), dtype=np.uint8), {}, {})

    fake_proc.bad_patch_count = True
    with pytest.raises(GoldenError, match="patch count mismatch"):
        _capture_vision_case(runtime, vis_spec, np.zeros((48, 48, 3), dtype=np.uint8), {}, {})
    fake_proc.bad_patch_count = False

    orig_vt = fake_model.vision_tower
    fake_model.vision_tower = None
    with pytest.raises(GoldenError, match="missing vision_tower"):
        _capture_vision_case(runtime, vis_spec, np.zeros((48, 48, 3), dtype=np.uint8), {}, {})
    fake_model.vision_tower = orig_vt

    assert orig_vt is not None
    orig_vt.patch_embedder = _HookableModule(lambda *_a: ())
    with pytest.raises(GoldenError, match="unexpected non-tensor hook output"):
        _capture_vision_case(runtime, vis_spec, np.zeros((48, 48, 3), dtype=np.uint8), {}, {})
    assert not orig_vt.patch_embedder.hooks

    aud_spec = _AudioCaseSpec("a_bad", TARGET_SAMPLE_RATE, 1600, "speech", capture_tower_stages=True)
    fake_proc.bad_mel_shape = True
    with pytest.raises(GoldenError, match="AUDIO_MEL128 shape mismatch"):
        _capture_audio_case(runtime, aud_spec, np.ones(1600, dtype=np.float32), {}, {})
    fake_proc.bad_mel_shape = False

    fake_proc.bad_mel_mask = True
    with pytest.raises(GoldenError, match="unexpected padding entries"):
        _capture_audio_case(runtime, aud_spec, np.ones(1600, dtype=np.float32), {}, {})
    fake_proc.bad_mel_mask = False

    fake_model.corrupt_audio_soft_tokens = True
    with pytest.raises(GoldenError, match="audio soft token mismatch"):
        _capture_audio_case(runtime, aud_spec, np.ones(1600, dtype=np.float32), {}, {})
    fake_model.corrupt_audio_soft_tokens = False

    assert fake_model.audio_tower is not None
    fake_model.audio_tower.bad_sscp_mask = True
    with pytest.raises(GoldenError, match="unexpected padding mask from subsample_conv_projection"):
        _capture_audio_case(runtime, aud_spec, np.ones(1600, dtype=np.float32), {}, {})
    fake_model.audio_tower.bad_sscp_mask = False

    orig_at = fake_model.audio_tower
    fake_model.audio_tower = None
    with pytest.raises(GoldenError, match="missing audio_tower"):
        _capture_audio_case(runtime, aud_spec, np.ones(1600, dtype=np.float32), {}, {})
    fake_model.audio_tower = orig_at

    assert TEXT_SWA_LAYER_IDX == 0
