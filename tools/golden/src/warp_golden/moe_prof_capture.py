"""Hugging Face MoE expert-frequency collector and WARPPROF binary writer."""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
from safetensors import SafetensorError, safe_open

from warp_golden.package import CONFIG_FILENAME, GoldenError, load_checkpoint_weight_map, load_json_object
from warp_golden.ple_oracle import PleConfig, PleHashParams, build_ple_hash_params, compute_ngram_ids

if TYPE_CHECKING:
    import torch
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRotaryEmbedding
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

_TORCH: Any
_AUTO_MODEL: Any
_AUTO_TOKENIZER: Any
_QWEN4_TEXT_CONFIG: Any
_QWEN4_DECODER_LAYER: Any
_QWEN4_ROTARY_EMB: Any
_CREATE_COMPRESSION_MASK: Any
_CREATE_RECURRENT_MASK: Any
try:
    import torch as _torch_mod
    from transformers import AutoModel, AutoTokenizer
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig as _Qwen4TextCfgCls
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextDecoderLayer as _Qwen4DecoderLayerCls,
    )
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextRotaryEmbedding as _Qwen4RotaryEmbCls,
    )

    _TORCH = _torch_mod
    _AUTO_MODEL = AutoModel
    _AUTO_TOKENIZER = AutoTokenizer
    _QWEN4_TEXT_CONFIG = _Qwen4TextCfgCls
    _QWEN4_DECODER_LAYER = _Qwen4DecoderLayerCls
    _QWEN4_ROTARY_EMB = _Qwen4RotaryEmbCls
    _CREATE_COMPRESSION_MASK = create_compression_mask
    _CREATE_RECURRENT_MASK = create_recurrent_attention_mask
except ModuleNotFoundError:
    _TORCH = None
    _AUTO_MODEL = None
    _AUTO_TOKENIZER = None
    _QWEN4_TEXT_CONFIG = None
    _QWEN4_DECODER_LAYER = None
    _QWEN4_ROTARY_EMB = None
    _CREATE_COMPRESSION_MASK = None
    _CREATE_RECURRENT_MASK = None

WARP_MOE_PROF_MAGIC = b"WARPPROF"
WARP_MOE_PROF_VERSION = 1
WARP_MOE_PROF_FLAG_UNIFORM = 1
WARP_MOE_PROF_HEADER_FMT = "<8sIIIIQ"
WARP_MOE_PROF_HEADER_SIZE = struct.calcsize(WARP_MOE_PROF_HEADER_FMT)
PROF_NDIM = 2
F32_BYTES = 4

DEFAULT_PROF_SAMPLES = 64
DEFAULT_PROF_BATCH_SIZE = 4
DEFAULT_PROF_MAX_LENGTH = 512
DEFAULT_PROF_SEED = 20260420
DEFAULT_ZIPF_ALPHA = 1.15

QWEN4_MODEL_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"})
_TOKENIZER_COMPAT_DIR = "tokenizer-compat"

_CALIBRATION_PROMPTS: tuple[str, ...] = (
    "Explain how virtual memory management avoids fragmentation when mapping 2 MiB pages onto a GPU.",
    "Write a concise C++20 implementation of a lock-free single-producer single-consumer ring buffer.",
    "Compare symmetric group-32 INT4 quantization with two-level block-16 NVFP4 quantization on Blackwell GPUs.",
    "Summarize the trade-offs between sliding-window attention and global attention in long-context transformers.",
    "Analyze why per-expert token dilution changes GEMM tiling efficiency in top-8 Mixture-of-Experts layers.",
    "Describe the steps required to verify SHA-256 integrity of a multi-section binary archive with O_DIRECT reads.",
    "Provide a clear SQL query that ranks daily active sessions by p95 latency per region over the last 7 days.",
    "Explain how deterministic reduction order guarantees bit-identical outputs across speculative decode batch sizes.",
)


class _PrecomputedPleProtocol(Protocol):
    current_embeddings: torch.Tensor | None


def _precomputed_ple_forward(
    self: _PrecomputedPleProtocol,
    input_ids: torch.Tensor,
    cache: object = None,
    **_kwargs: object,
) -> torch.Tensor:
    _ = (input_ids, cache)
    embeddings = self.current_embeddings
    if embeddings is None:
        raise GoldenError("precomputed PLE embeddings were not set before layer forward")
    return embeddings


def _make_precomputed_ple_module() -> _PrecomputedPleProtocol:
    """Create a lightweight torch.nn.Module replacing Qwen4ExpTextNGramEmbedding during capture."""
    mod_cls = type("_PrecomputedPleModule", (_TORCH.nn.Module,), {"forward": _precomputed_ple_forward})
    mod = cast("_PrecomputedPleProtocol", mod_cls())
    mod.current_embeddings = None
    return mod


@dataclass(frozen=True, slots=True)
class _Qwen4StreamContext:
    text_cfg: Qwen4ExpTextConfig
    prefix: str
    weight_map: dict[str, Path]
    batches: list[tuple[torch.Tensor, torch.Tensor]]
    hidden_batches: list[torch.Tensor]
    rotary_emb: Qwen4ExpTextRotaryEmbedding
    torch_device: torch.device


def _validated_freq_2d(freq_2d: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(freq_2d, dtype=np.float32)
    if arr.ndim != PROF_NDIM or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise GoldenError(f"freq_2d must be a non-empty 2D array [L, E], got shape {list(arr.shape)}")
    if not bool(np.isfinite(arr).all()) or bool((arr < np.float32(0.0)).any()):
        raise GoldenError("freq_2d values must be finite and >= 0")
    return arr


def serialize_moe_prof_binary(freq_2d: np.ndarray, *, uniform: bool = False) -> bytes:
    """Serialize [L, E] float32 frequencies into the exact WARPPROF binary format."""
    arr = _validated_freq_2d(freq_2d)
    num_layers, num_experts = arr.shape
    flags = WARP_MOE_PROF_FLAG_UNIFORM if uniform else 0
    header = struct.pack(
        WARP_MOE_PROF_HEADER_FMT,
        WARP_MOE_PROF_MAGIC,
        WARP_MOE_PROF_VERSION,
        flags,
        num_layers,
        num_experts,
        0,
    )
    payload = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    return header + payload


def write_moe_prof_binary(path: Path, freq_2d: np.ndarray, *, uniform: bool = False) -> bytes:
    """Write a WARPPROF binary file matching src/format/moe_layout.cpp::parse_moe_prof."""
    raw = serialize_moe_prof_binary(freq_2d, uniform=uniform)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


def read_moe_prof_binary(
    raw: bytes,
    *,
    expected_layers: int | None = None,
    expected_experts: int | None = None,
) -> tuple[np.ndarray, int]:
    """Parse and validate a WARPPROF binary buffer, returning (freq_2d_f32, flags)."""
    if len(raw) < WARP_MOE_PROF_HEADER_SIZE:
        raise GoldenError("WARPPROF buffer smaller than 32-byte header")
    magic, version, flags, num_layers, num_experts, reserved = struct.unpack(
        WARP_MOE_PROF_HEADER_FMT,
        raw[:WARP_MOE_PROF_HEADER_SIZE],
    )
    if magic != WARP_MOE_PROF_MAGIC:
        raise GoldenError(f"invalid WARPPROF magic: {magic!r}")
    if version != WARP_MOE_PROF_VERSION:
        raise GoldenError(f"unsupported WARPPROF version: {version}")
    if (flags & ~WARP_MOE_PROF_FLAG_UNIFORM) != 0:
        raise GoldenError(f"unsupported WARPPROF flags: 0x{flags:08X}")
    if reserved != 0:
        raise GoldenError(f"non-zero reserved field in WARPPROF header: {reserved}")
    if num_layers == 0 or num_experts == 0:
        raise GoldenError("WARPPROF num_layers and num_experts must be positive")
    if expected_layers is not None and num_layers != expected_layers:
        raise GoldenError(f"WARPPROF num_layers ({num_layers}) != expected ({expected_layers})")
    if expected_experts is not None and num_experts != expected_experts:
        raise GoldenError(f"WARPPROF num_experts ({num_experts}) != expected ({expected_experts})")

    expected_len = WARP_MOE_PROF_HEADER_SIZE + num_layers * num_experts * F32_BYTES
    if len(raw) != expected_len:
        raise GoldenError(f"WARPPROF byte size ({len(raw)}) != expected ({expected_len})")

    freq = np.frombuffer(raw, dtype="<f4", offset=WARP_MOE_PROF_HEADER_SIZE).reshape(num_layers, num_experts).copy()
    arr = _validated_freq_2d(freq.astype(np.float32))
    return arr, int(flags)


def write_moe_prof_json(path: Path, freq_2d: np.ndarray, *, uniform: bool = False) -> dict[str, Any]:
    """Write a JSON expert profile accepted by src/format/moe_layout.cpp::load_moe_profile_file."""
    arr = _validated_freq_2d(freq_2d)
    doc: dict[str, Any] = {
        "num_layers": int(arr.shape[0]),
        "num_experts": int(arr.shape[1]),
        "uniform": uniform,
        "frequencies": [[float(val) for val in row] for row in arr],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def build_synthetic_zipf_profile(
    num_layers: int,
    num_experts: int,
    *,
    alpha: float = DEFAULT_ZIPF_ALPHA,
    seed: int = DEFAULT_PROF_SEED,
    uniform: bool = False,
) -> np.ndarray:
    """Build deterministic [L, E] float32 frequencies (uniform or layer-permuted Zipf)."""
    if num_layers <= 0 or num_experts <= 0:
        raise GoldenError("num_layers and num_experts must be positive")
    if uniform:
        return np.full((num_layers, num_experts), np.float32(1.0 / num_experts), dtype=np.float32)
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise GoldenError(f"zipf alpha must be finite and > 0, got {alpha!r}")

    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    base_weights = 1.0 / np.power(ranks, alpha)
    base_probs = base_weights / np.sum(base_weights)

    freq = np.empty((num_layers, num_experts), dtype=np.float32)
    for layer in range(num_layers):
        perm = rng.permutation(num_experts)
        freq[layer, perm] = base_probs.astype(np.float32)
    return freq


def _extract_moe_config(raw_cfg: dict[str, Any]) -> tuple[int, int, int]:
    nested = raw_cfg.get("text_config")
    cfg: dict[str, Any] = nested if isinstance(nested, dict) else raw_cfg

    num_layers = cfg.get("num_hidden_layers")
    num_experts = cfg.get("num_experts", cfg.get("num_local_experts"))
    top_k = cfg.get("top_k_experts", cfg.get("num_experts_per_tok"))
    if type(num_layers) is not int or num_layers <= 0:
        raise GoldenError(f"{CONFIG_FILENAME} missing positive integer num_hidden_layers")
    if type(num_experts) is not int or num_experts <= 0:
        raise GoldenError(f"{CONFIG_FILENAME} missing positive integer num_experts/num_local_experts")
    if type(top_k) is not int or not (1 <= top_k <= num_experts):
        raise GoldenError(f"{CONFIG_FILENAME} missing valid top_k_experts/num_experts_per_tok")
    return num_layers, num_experts, top_k


def _is_qwen4_moe_config(raw_cfg: dict[str, Any]) -> bool:
    top_type = raw_cfg.get("model_type")
    if isinstance(top_type, str) and top_type in QWEN4_MODEL_TYPES:
        return True
    nested = raw_cfg.get("text_config")
    if isinstance(nested, dict):
        nested_type = nested.get("model_type")
        if isinstance(nested_type, str) and nested_type in QWEN4_MODEL_TYPES:
            return True
    return False


def _build_qwen4_text_config(raw_cfg: dict[str, Any]) -> Qwen4ExpTextConfig:
    nested = raw_cfg.get("text_config")
    cfg_dict: dict[str, Any] = dict(nested) if isinstance(nested, dict) else dict(raw_cfg)
    cfg_dict["model_type"] = "qwen4_exp_text"
    cfg: Qwen4ExpTextConfig = _QWEN4_TEXT_CONFIG(**cfg_dict)
    return cfg


def _load_hf_tokenizer(input_root: Path) -> PreTrainedTokenizerBase:
    try:
        tokenizer: PreTrainedTokenizerBase = _AUTO_TOKENIZER.from_pretrained(str(input_root))
    except (ImportError, ValueError):
        compat_dir = input_root / _TOKENIZER_COMPAT_DIR
        if not compat_dir.is_dir():
            raise
        tokenizer = _AUTO_TOKENIZER.from_pretrained(str(compat_dir))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _build_calibration_prompts(num_samples: int) -> list[str]:
    if num_samples <= 0:
        raise GoldenError("samples must be a positive integer")
    prompts: list[str] = []
    n_base = len(_CALIBRATION_PROMPTS)
    for idx in range(num_samples):
        first = _CALIBRATION_PROMPTS[idx % n_base]
        second = _CALIBRATION_PROMPTS[(idx * 5 + 3) % n_base]
        prompts.append(f"[Sample {idx:04d}] {first}\nFollow-up: {second}")
    return prompts


def _accumulate_router_logits(
    router_logits: Sequence[torch.Tensor | None],
    counts: np.ndarray,
    active_mask_flat: np.ndarray,
    *,
    num_experts: int,
    top_k: int,
) -> None:
    for layer_idx, layer_logits in enumerate(router_logits):
        if layer_logits is None:
            continue
        logits_np = layer_logits.detach().float().cpu().numpy().reshape(-1, num_experts)
        valid_logits = logits_np[active_mask_flat] if logits_np.shape[0] == active_mask_flat.size else logits_np
        if valid_logits.shape[0] == 0:
            continue
        topk_idx = np.argpartition(-valid_logits, kth=top_k - 1, axis=-1)[:, :top_k]
        np.add.at(counts[layer_idx], topk_idx.reshape(-1), 1)


def _load_hf_model_and_device(input_root: Path, device: str) -> tuple[Any, torch.device]:
    dtype = _TORCH.bfloat16
    if device == "auto":
        model = _AUTO_MODEL.from_pretrained(str(input_root), dtype=dtype, device_map="auto")
        model.requires_grad_(requires_grad=False).eval()
        target = getattr(model, "language_model", model)
        return target, next(target.parameters()).device

    torch_device: torch.device = _TORCH.device(device)
    model = _AUTO_MODEL.from_pretrained(str(input_root), dtype=dtype)
    model.requires_grad_(requires_grad=False).eval().to(torch_device)
    target = getattr(model, "language_model", model)
    return target, torch_device


def _normalize_layer_frequencies(counts: np.ndarray, num_experts: int) -> np.ndarray:
    num_layers = int(counts.shape[0])
    freq = np.empty((num_layers, num_experts), dtype=np.float32)
    for layer_idx in range(num_layers):
        row_total = int(np.sum(counts[layer_idx]))
        if row_total > 0:
            freq[layer_idx] = (counts[layer_idx].astype(np.float64) / float(row_total)).astype(np.float32)
        else:
            freq[layer_idx] = np.float32(1.0 / num_experts)
    return freq


def _detect_qwen4_text_prefix(weight_map: dict[str, Path]) -> str:
    for prefix in ("model.language_model.", "language_model.", "model.", ""):
        if f"{prefix}embed_tokens.weight" in weight_map:
            return prefix
    raise GoldenError("checkpoint weight_map missing embed_tokens.weight")


def _resolve_streaming_device(device: str) -> torch.device:
    if device == "auto":
        resolved: torch.device = _TORCH.device("cuda" if _TORCH.cuda.is_available() else "cpu")
        return resolved
    explicit: torch.device = _TORCH.device(device)
    return explicit


def _gather_rows_from_shards(
    shard_tensors: Sequence[tuple[Path, str]],
    unique_row_ids: np.ndarray,
) -> torch.Tensor:
    """Read only unique_row_ids from one or more row-sharded safetensors weight matrices."""
    if unique_row_ids.size == 0:
        raise GoldenError("unique_row_ids must be non-empty")

    shard_bounds: list[tuple[int, int, Path, str]] = []
    cursor = 0
    row_dim = 0
    try:
        for shard_path, tensor_name in shard_tensors:
            with safe_open(str(shard_path), framework="pt") as reader:
                shape = reader.get_slice(tensor_name).get_shape()
            rows_in_shard = int(shape[0])
            row_dim = int(shape[1])
            shard_bounds.append((cursor, cursor + rows_in_shard, shard_path, tensor_name))
            cursor += rows_in_shard

        out: torch.Tensor = _TORCH.empty((int(unique_row_ids.size), row_dim), dtype=_TORCH.bfloat16)
        for start, end, shard_path, tensor_name in shard_bounds:
            mask = (unique_row_ids >= start) & (unique_row_ids < end)
            if not bool(np.any(mask)):
                continue
            out_positions = np.nonzero(mask)[0]
            local_ids = unique_row_ids[out_positions] - start
            with safe_open(str(shard_path), framework="pt") as reader:
                tensor_slice = reader.get_slice(tensor_name)
                for pos, local_idx in zip(out_positions.tolist(), local_ids.tolist(), strict=True):
                    out[pos] = tensor_slice[local_idx : local_idx + 1, :].squeeze(0).to(dtype=_TORCH.bfloat16)
    except SafetensorError as exc:
        raise GoldenError(f"failed reading safetensors rows: {exc}") from exc
    return out


def _ple_embedding_shards(weight_map: dict[str, Path], layer_prefix: str) -> list[tuple[Path, str]]:
    unsharded = f"{layer_prefix}ple.ple_embedding.ngram_embedding.weight"
    if unsharded in weight_map:
        return [(weight_map[unsharded], unsharded)]
    shard_prefix = f"{layer_prefix}ple.ple_embedding.ngram_embedding.shard_"
    matched: list[tuple[int, Path, str]] = []
    for key, path in weight_map.items():
        if key.startswith(shard_prefix) and key.endswith(".weight"):
            idx_raw = key[len(shard_prefix) : -len(".weight")]
            if idx_raw.isdigit():
                matched.append((int(idx_raw), path, key))
    if not matched:
        raise GoldenError(f"missing PLE ngram_embedding weights under prefix '{layer_prefix}'")
    matched.sort(key=lambda item: item[0])
    return [(path, key) for _, path, key in matched]


def _load_layer_state_dict(
    weight_map: dict[str, Path],
    layer_prefix: str,
    torch_device: torch.device,
) -> dict[str, torch.Tensor]:
    by_shard: dict[Path, list[tuple[str, str]]] = defaultdict(list)
    for full_name, shard_path in weight_map.items():
        if not full_name.startswith(layer_prefix):
            continue
        rel_name = full_name[len(layer_prefix) :]
        if rel_name.startswith("ple.ple_embedding."):
            continue
        by_shard[shard_path].append((full_name, rel_name))

    state_dict: dict[str, torch.Tensor] = {}
    try:
        for shard_path, entries in by_shard.items():
            with safe_open(str(shard_path), framework="pt", device=str(torch_device)) as reader:
                for full_name, rel_name in entries:
                    tensor = reader.get_tensor(full_name)
                    state_dict[rel_name] = (
                        tensor if tensor.dtype == _TORCH.float32 else tensor.to(dtype=_TORCH.bfloat16)
                    )
    except SafetensorError as exc:
        raise GoldenError(f"failed loading layer weights for '{layer_prefix}': {exc}") from exc
    return state_dict


def _make_ple_config(text_cfg: Qwen4ExpTextConfig) -> PleConfig:
    eos_raw = text_cfg.eos_token_id
    if eos_raw is None or (isinstance(eos_raw, list) and not eos_raw):
        raise GoldenError("Qwen4 PLE config requires eos_token_id")
    eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
    ple_embed_dim = text_cfg.ple_embed_dim
    if ple_embed_dim is None:
        raise GoldenError("Qwen4 PLE config missing ple_embed_dim")
    return PleConfig(
        hidden_size=int(text_cfg.hidden_size),
        hc_count=int(text_cfg.hc_count),
        ple_embed_dim=int(ple_embed_dim),
        ple_conv_kernel_size=int(text_cfg.ple_conv_kernel_size),
        ngram_size=int(text_cfg.ngram_size),
        heads_per_ngram=int(text_cfg.heads_per_ngram),
        unigram_vocab_size=int(text_cfg.vocab_size),
        ngram_vocab_size_base=int(text_cfg.ngram_vocab_size_base),
        make_ngram_vocab_size_divisible_by=int(text_cfg.make_ngram_vocab_size_divisible_by),
        seed=int(text_cfg.seed),
        eos_token_id=eos_id,
        rms_norm_eps=float(text_cfg.rms_norm_eps),
    )


def _pregather_ple_batch_embeddings(
    batch_ple_ids: Sequence[np.ndarray],
    ple_shards: Sequence[tuple[Path, str]],
    ple_cfg: PleConfig,
    hash_params: PleHashParams,
) -> list[torch.Tensor]:
    """Hash all calibration batches once and gather only unique PLE rows from safetensors shards."""
    per_batch_ngram_ids: list[np.ndarray] = []
    unique_chunks: list[np.ndarray] = []
    for ids_2d in batch_ple_ids:
        rows_list = [compute_ngram_ids(row, params=hash_params, config=ple_cfg)[0] for row in ids_2d]
        ngram_3d = np.stack(rows_list, axis=0)
        per_batch_ngram_ids.append(ngram_3d)
        unique_chunks.append(ngram_3d.reshape(-1))

    unique_ids = np.unique(np.concatenate(unique_chunks, axis=0))
    row_table = _gather_rows_from_shards(ple_shards, unique_ids)

    gathered: list[torch.Tensor] = []
    for ngram_3d in per_batch_ngram_ids:
        compact_idx = np.searchsorted(unique_ids, ngram_3d)
        idx_t = _TORCH.from_numpy(compact_idx.astype(np.int64))
        gathered.append(row_table[idx_t].flatten(-2))
    return gathered


def _encode_calibration_batches(
    tokenizer: PreTrainedTokenizerBase,
    prompts: Sequence[str],
    batch_size: int,
    max_length: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, len(prompts), batch_size):
        encoded = tokenizer(
            list(prompts[start : start + batch_size]),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        batches.append((encoded["input_ids"], encoded["attention_mask"]))
    return batches


def _embed_calibration_batches(
    batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    embed_shard: tuple[Path, str],
    hc_count: int,
) -> list[torch.Tensor]:
    all_ids = np.unique(np.concatenate([ids.numpy().reshape(-1) for ids, _ in batches]))
    embed_table = _gather_rows_from_shards([embed_shard], all_ids)
    hidden_batches: list[torch.Tensor] = []
    for input_ids, _ in batches:
        compact = np.searchsorted(all_ids, input_ids.numpy())
        emb = embed_table[_TORCH.from_numpy(compact.astype(np.int64))]
        hidden_batches.append(emb.repeat(1, 1, hc_count).contiguous())
    return hidden_batches


def _prepare_ple_layer_batches(
    ctx: _Qwen4StreamContext,
    layer_idx: int,
    layer_prefix: str,
) -> list[torch.Tensor]:
    ple_cfg = _make_ple_config(ctx.text_cfg)
    ple_layer_ids = ctx.text_cfg.ple_layer_ids
    if not ple_layer_ids:
        raise GoldenError("Qwen4 PLE layer encountered with empty ple_layer_ids")
    ple_layer_index = list(ple_layer_ids).index(layer_idx + 1)
    hash_params = build_ple_hash_params(ple_cfg, ple_layer_index=ple_layer_index)
    ple_shards = _ple_embedding_shards(ctx.weight_map, layer_prefix)
    ple_ids_np = [
        np.where(attention_mask.bool().numpy(), input_ids.numpy(), ple_cfg.eos_token_id).astype(np.int64)
        for input_ids, attention_mask in ctx.batches
    ]
    return _pregather_ple_batch_embeddings(ple_ids_np, ple_shards, ple_cfg, hash_params)


def _run_streamed_qwen4_layer(
    ctx: _Qwen4StreamContext,
    layer_idx: int,
    counts_row: np.ndarray,
) -> None:
    layer_prefix = f"{ctx.prefix}layers.{layer_idx}."
    with _TORCH.device("meta"):
        layer = _QWEN4_DECODER_LAYER(ctx.text_cfg, layer_idx)
    layer.load_state_dict(
        _load_layer_state_dict(ctx.weight_map, layer_prefix, ctx.torch_device), strict=False, assign=True
    )
    layer.requires_grad_(requires_grad=False).eval()

    ple_batches: list[torch.Tensor] | None = None
    ple_lookup: _PrecomputedPleProtocol | None = None
    if layer.ple is not None:
        ple_batches = _prepare_ple_layer_batches(ctx, layer_idx, layer_prefix)
        ple_lookup = _make_precomputed_ple_module()
        layer.ple.ple_embedding = ple_lookup

    captured: list[torch.Tensor] = []

    def _router_hook(_module: object, _inputs: object, outputs: tuple[torch.Tensor, ...]) -> None:
        captured.append(outputs[0])

    hook = layer.mlp.gate.register_forward_hook(_router_hook)
    try:
        for b_idx, (input_ids, attention_mask) in enumerate(ctx.batches):
            h = ctx.hidden_batches[b_idx].to(device=ctx.torch_device, dtype=_TORCH.bfloat16)
            mask_dev = attention_mask.to(device=ctx.torch_device)
            batch_sz, seq_len = input_ids.shape
            pos_3d = _TORCH.arange(seq_len, device=ctx.torch_device).view(1, 1, -1).expand(3, batch_sz, -1)
            pos_emb = ctx.rotary_emb(h, pos_3d)
            attn_mask = (
                _CREATE_COMPRESSION_MASK(
                    config=ctx.text_cfg, inputs_embeds=h, attention_mask=mask_dev, layer_idx=layer_idx
                )
                if layer.layer_type == "indexed_attention"
                else None
            )
            conv_mask = _CREATE_RECURRENT_MASK(config=ctx.text_cfg, inputs_embeds=h, attention_mask=mask_dev)
            if ple_batches is not None and ple_lookup is not None:
                ple_lookup.current_embeddings = ple_batches[b_idx].to(device=ctx.torch_device, dtype=_TORCH.bfloat16)
            captured.clear()
            h_out = layer(
                h,
                position_embeddings=pos_emb,
                attention_mask=attn_mask,
                conv_mask=conv_mask,
                ple_input_ids=input_ids.to(device=ctx.torch_device),
            )
            if not captured:
                raise GoldenError(f"Qwen4 layer {layer_idx} forward did not emit router_logits")
            active_flat = attention_mask.bool().numpy().reshape(-1)
            _accumulate_router_logits(
                captured,
                counts_row,
                active_flat,
                num_experts=int(ctx.text_cfg.num_experts),
                top_k=int(ctx.text_cfg.num_experts_per_tok),
            )
            ctx.hidden_batches[b_idx] = h_out.detach().cpu()
    finally:
        hook.remove()


def _capture_qwen4_moe_profile_streaming(  # noqa: PLR0913
    input_root: Path,
    raw_cfg: dict[str, Any],
    *,
    prompts: Sequence[str],
    device: str,
    batch_size: int,
    max_length: int,
) -> np.ndarray:
    """Stream Qwen4-MoE / Qwen4-Exp layers one at a time to avoid 38+ GiB PLE & 70 GiB model OOM."""
    if _QWEN4_TEXT_CONFIG is None or _QWEN4_DECODER_LAYER is None or _QWEN4_ROTARY_EMB is None:
        raise GoldenError("transformers with qwen4_exp support is required for Qwen4 MoE profile capture")

    text_cfg = _build_qwen4_text_config(raw_cfg)
    tokenizer = _load_hf_tokenizer(input_root)
    weight_map = load_checkpoint_weight_map(input_root)
    prefix = _detect_qwen4_text_prefix(weight_map)
    torch_device = _resolve_streaming_device(device)

    batches = _encode_calibration_batches(tokenizer, prompts, batch_size, max_length)
    embed_key = f"{prefix}embed_tokens.weight"
    hidden_batches = _embed_calibration_batches(batches, (weight_map[embed_key], embed_key), int(text_cfg.hc_count))
    ctx = _Qwen4StreamContext(
        text_cfg=text_cfg,
        prefix=prefix,
        weight_map=weight_map,
        batches=batches,
        hidden_batches=hidden_batches,
        rotary_emb=_QWEN4_ROTARY_EMB(text_cfg).to(torch_device),
        torch_device=torch_device,
    )

    num_layers = int(text_cfg.num_hidden_layers)
    num_experts = int(text_cfg.num_experts)
    counts = np.zeros((num_layers, num_experts), dtype=np.int64)
    with _TORCH.inference_mode():
        for layer_idx in range(num_layers):
            _run_streamed_qwen4_layer(ctx, layer_idx, counts[layer_idx : layer_idx + 1])
    return _normalize_layer_frequencies(counts, num_experts)


def capture_hf_moe_profile(
    input_dir: Path,
    *,
    samples: int = DEFAULT_PROF_SAMPLES,
    device: str = "cuda",
    batch_size: int = DEFAULT_PROF_BATCH_SIZE,
    max_length: int = DEFAULT_PROF_MAX_LENGTH,
) -> np.ndarray:
    """Run HF calibration forward passes and accumulate per-layer [L, E] expert frequencies."""
    if _TORCH is None or _AUTO_MODEL is None or _AUTO_TOKENIZER is None:
        raise GoldenError("torch and transformers (warp-golden[hf]) are required for HF MoE profile capture")
    input_root = input_dir.resolve()
    if not input_root.is_dir():
        raise GoldenError(f"input snapshot directory does not exist: {input_root}")
    if batch_size <= 0 or max_length <= 0:
        raise GoldenError("batch_size and max_length must be positive integers")

    raw_cfg = load_json_object(input_root / CONFIG_FILENAME, "config")
    num_layers, num_experts, top_k = _extract_moe_config(raw_cfg)
    prompts = _build_calibration_prompts(samples)

    if _is_qwen4_moe_config(raw_cfg):
        return _capture_qwen4_moe_profile_streaming(
            input_root,
            raw_cfg,
            prompts=prompts,
            device=device,
            batch_size=batch_size,
            max_length=max_length,
        )

    tokenizer = _load_hf_tokenizer(input_root)
    target, input_device = _load_hf_model_and_device(input_root, device)

    counts = np.zeros((num_layers, num_experts), dtype=np.int64)
    with _TORCH.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            encoded = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = encoded["input_ids"].to(input_device)
            attention_mask = encoded["attention_mask"].to(input_device)
            outputs = target(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_router_logits=True,
            )
            router_logits = getattr(outputs, "router_logits", None)
            if not router_logits or len(router_logits) != num_layers:
                raise GoldenError("model forward did not return per-layer router_logits for all layers")
            active_flat = attention_mask.bool().cpu().numpy().reshape(-1)
            _accumulate_router_logits(
                router_logits,
                counts,
                active_flat,
                num_experts=num_experts,
                top_k=top_k,
            )

    return _normalize_layer_frequencies(counts, num_experts)


def _safe_cli_output_path(path: Path) -> Path:
    resolved = os.path.realpath(path)
    base_dir = os.path.realpath(Path.cwd())
    if resolved != base_dir and not resolved.startswith(base_dir + os.sep):
        raise GoldenError(f"output path {path} must reside within {base_dir}")
    return Path(resolved)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="warp-golden-capture-moe-prof",
        description="Capture or synthesize [L, E] MoE expert activation profiles into WARPPROF binary format.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, default=None, help="Local HF snapshot directory for PyTorch capture.")
    source.add_argument(
        "--synthetic-fixture",
        action="store_true",
        help="Generate a deterministic synthetic Zipf or uniform WARPPROF fixture without HF weights.",
    )

    parser.add_argument("--output", type=Path, required=True, help="Output WARPPROF binary path (.prof).")
    parser.add_argument("--json-output", type=Path, default=None, help="Optional companion JSON profile path.")
    parser.add_argument("--num-layers", type=int, default=30, help="Layer count for --synthetic-fixture.")
    parser.add_argument("--num-experts", type=int, default=128, help="Expert count for --synthetic-fixture.")
    parser.add_argument("--zipf-alpha", type=float, default=DEFAULT_ZIPF_ALPHA, help="Zipf exponent.")
    parser.add_argument("--uniform", action="store_true", help="Emit uniform 1/E profile with uniform flag set.")
    parser.add_argument("--seed", type=int, default=DEFAULT_PROF_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--samples", type=int, default=DEFAULT_PROF_SAMPLES, help="Calibration prompts for HF capture.")
    parser.add_argument(
        "--device",
        default="cuda",
        help="PyTorch execution device for HF capture ('cuda', 'cpu', or 'auto').",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_PROF_BATCH_SIZE, help="Batch size for HF capture.")
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_PROF_MAX_LENGTH,
        help="Max sequence length for HF capture.",
    )
    return parser


def run_cli(argv: list[str]) -> int:
    args = _build_parser().parse_args(argv)
    try:
        output_path = _safe_cli_output_path(args.output)
        json_path = _safe_cli_output_path(args.json_output) if args.json_output is not None else None
        if args.synthetic_fixture:
            freq = build_synthetic_zipf_profile(
                args.num_layers,
                args.num_experts,
                alpha=args.zipf_alpha,
                seed=args.seed,
                uniform=args.uniform,
            )
            is_uniform = bool(args.uniform)
        else:
            freq = capture_hf_moe_profile(
                args.input,
                samples=args.samples,
                device=args.device,
                batch_size=args.batch_size,
                max_length=args.max_length,
            )
            is_uniform = False

        raw = write_moe_prof_binary(output_path, freq, uniform=is_uniform)
        if json_path is not None:
            write_moe_prof_json(json_path, freq, uniform=is_uniform)
        print(f"wrote WARPPROF [{freq.shape[0]}x{freq.shape[1]}] ({len(raw)} bytes) to {output_path}")
    except GoldenError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    raise SystemExit(run_cli(sys.argv[1:]))


if __name__ == "__main__":
    main()
