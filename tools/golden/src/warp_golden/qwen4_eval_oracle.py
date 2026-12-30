"""Layer-streamed Qwen4 40L backbone activation & forced-score eval golden capture."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from safetensors import SafetensorError, safe_open

from warp_golden.activations import (
    CUDA_LM_HEAD_VOCAB_CHUNK,
    DEFAULT_MAX_LOGIT_ROWS,
    MATMUL_ROW_CHUNK,
    MIN_EVAL_TOKENS,
    _accumulate_lm_head_tile,
    _finalize_lm_head_result,
    _init_lm_head_eval_buffers,
    _LmHeadEvalResult,
    build_eval_token_sequence,
)
from warp_golden.gdn_oracle import GateKind, GdnLayerConfig, GdnLayerWeights, gdn_layer_ref
from warp_golden.hc_oracle import (
    LAYER_TAP_IDS,
    HcWeights,
    hc_combine_ref,
    hc_final_mixer_ref,
    hc_mix_ref,
    init_streams_f64,
)
from warp_golden.package import (
    ALLOWED_FLOAT_DTYPES,
    CONFIG_FILENAME,
    EMBED_TOKENS_TENSOR,
    MODEL_PREFIX,
    TENSORS_FILENAME,
    GoldenError,
    load_checkpoint_weight_map,
    load_json_object,
    sigmoid_f64,
    silu_f64,
    to_bf16,
    write_sharded_package,
)
from warp_golden.ple_oracle import (
    PleConfig,
    PleHashParams,
    PleWeights,
    build_ple_hash_params,
    compute_ngram_ids,
    ple_layer_step_ref,
)
from warp_golden.qsa_oracle import (
    QsaAttentionWeights,
    QsaConfig,
    QsaIndexerWeights,
    qsa_attention_step_ref,
)
from warp_golden.qwen4_vit_oracle import resolve_default_qwen4_35b_snapshot
from warp_golden.vision_oracle import _default_revision_from_path

if TYPE_CHECKING:
    import torch

_TORCH: Any
try:
    import torch as _torch_mod

    _TORCH = _torch_mod
except ModuleNotFoundError:
    _TORCH = None

DEFAULT_QWEN4_EVAL_REPO_ID = "Qwen/Qwen4-35B-A3B"
QWEN4_LM_HEAD_TENSOR = "lm_head.weight"
QWEN4_FINAL_HC_PREFIX = f"{MODEL_PREFIX}.hyper_connection_mixer."
QWEN4_NUM_LAYERS_35B = 40
QWEN4_REPRESENTATIVE_LAYERS: tuple[int, ...] = (0, 1, 3, 20, 24, 28, 32, 36, 39)

# Verified Qwen4 token IDs from tiktoken.model + tokenizer_config.json:
# "<|im_start|>user\nHow does sparse attention work in modern language models?<|im_end|>\n"
# "<|im_start|>assistant\n<think></think>Sparse attention selects top key blocks per query "
# "to reduce memory bandwidth while preserving long context accuracy. It scores compressed "
# "groups and attends only to the most relevant tokens."
DEFAULT_QWEN4_PROMPT_TOKENS: tuple[int, ...] = (
    248045,
    846,
    198,
    4199,
    1503,
    32335,
    6326,
    944,
    303,
    6278,
    3992,
    3983,
    30,
    248046,
    198,
    248045,
    74455,
    198,
    248068,
    248069,
    95088,
    6326,
    47493,
    1844,
    1328,
    9714,
    791,
    3134,
    310,
    7698,
    4779,
    32288,
    1345,
    45328,
    1248,
    2193,
    13016,
    13,
    1049,
    11857,
    29648,
    5038,
    321,
    71495,
    1132,
    310,
    279,
    1379,
    9468,
    10885,
    13,
)

_SUPPORTED_DEVICES = frozenset({"cpu", "cuda"})
_MATRIX_NDIM = 2
_CONV_3D_NDIM = 3
_MROPE_LEN = 3
_LM_HEAD_TOKEN_CHUNK = 32
_DEFAULT_PLE_SEED = 1234
_DEFAULT_PLE_VOCAB_BASE = 10_000_000
_DEFAULT_PLE_VOCAB_DIV = 512
_DEFAULT_ROPE_THETA = 10_000_000.0
_DEFAULT_PARTIAL_ROTARY = 0.25
_DEFAULT_MROPE_SECTION: tuple[int, int, int] = (11, 11, 10)
_DEFAULT_EOS_TOKEN_ID = 248044


class _NpTensorSlice(Protocol):
    def get_dtype(self) -> str:
        """Return safetensors dtype name."""

    def get_shape(self) -> list[int]:
        """Return tensor shape."""

    def __getitem__(self, key: tuple[int | slice, ...]) -> np.ndarray:
        """Read a sliced NumPy array."""


class _NpShardReader(Protocol):
    def get_slice(self, name: str) -> _NpTensorSlice:
        """Return lazy tensor slice handle."""

    def get_tensor(self, name: str) -> np.ndarray:
        """Read full tensor into NumPy."""


class _PtTensorSlice(Protocol):
    def get_dtype(self) -> str:
        """Return safetensors dtype name."""

    def get_shape(self) -> list[int]:
        """Return tensor shape."""

    def __getitem__(self, key: tuple[int | slice, ...]) -> torch.Tensor:
        """Read a sliced PyTorch tensor."""


class _PtShardReader(Protocol):
    def get_slice(self, name: str) -> _PtTensorSlice:
        """Return lazy tensor slice handle."""

    def get_tensor(self, name: str) -> torch.Tensor:
        """Read full tensor into PyTorch."""


@dataclass(frozen=True, slots=True)
class Qwen4EvalTextConfig:
    """Validated Qwen4 text backbone geometry parsed from config.json."""

    num_hidden_layers: int
    hidden_size: int
    vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    layer_types: tuple[str, ...]
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    output_gate_type: GateKind
    hc_count: int
    hc_lowrank: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    rope_theta: float
    partial_rotary_factor: float
    mrope_section: tuple[int, int, int]
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    make_ngram_vocab_size_divisible_by: int
    split_ngram_parts: int
    ple_seed: int
    eos_token_id: int


@dataclass(frozen=True, slots=True)
class Qwen4ForwardResult:
    """Outputs captured from a streaming Qwen4 backbone forward pass."""

    embed_out: np.ndarray
    hyper_connection_mixer_out: np.ndarray
    lm_head_in_bf16: np.ndarray
    stage_tensors: dict[str, np.ndarray]


@dataclass(frozen=True, slots=True)
class _LayerRunContext:
    cfg: Qwen4EvalTextConfig
    weight_map: dict[str, Path]
    token_ids_i64: np.ndarray
    positions: np.ndarray
    ple_zero_based: frozenset[int]
    selected_set: frozenset[int]
    tap_set: frozenset[int]
    capture_stage_traces: bool
    stage_tensors: dict[str, np.ndarray]


def _req_pos_int(obj: dict[str, Any], key: str, default: int | None = None) -> int:
    val = obj.get(key)
    if val is None:
        val = default
    if type(val) is not int or val <= 0:
        raise GoldenError(f"{CONFIG_FILENAME} '{key}' must be a positive integer, got {val!r}")
    return val


def _req_non_neg_int(obj: dict[str, Any], key: str, default: int | None = None) -> int:
    val = obj.get(key)
    if val is None:
        val = default
    if type(val) is not int or val < 0:
        raise GoldenError(f"{CONFIG_FILENAME} '{key}' must be a non-negative integer, got {val!r}")
    return val


def _req_pos_float(obj: dict[str, Any], key: str, default: float | None = None) -> float:
    val = obj.get(key)
    if val is None:
        val = default
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
        raise GoldenError(f"{CONFIG_FILENAME} '{key}' must be a positive finite number, got {val!r}")
    return float(val)


def _parse_eos_token_id(text_cfg: dict[str, Any]) -> int:
    raw = text_cfg.get("eos_token_id", _DEFAULT_EOS_TOKEN_ID)
    if isinstance(raw, list) and raw and type(raw[0]) is int and raw[0] >= 0:
        return int(raw[0])
    if type(raw) is int and raw >= 0:
        return int(raw)
    raise GoldenError(f"{CONFIG_FILENAME} invalid eos_token_id: {raw!r}")


def _parse_gate_kind(text_cfg: dict[str, Any]) -> GateKind:
    raw = text_cfg.get("output_gate_type") or text_cfg.get("hidden_act", "silu")
    if raw == "sigmoid":
        return "sigmoid"
    if raw == "silu":
        return "silu"
    raise GoldenError(f"{CONFIG_FILENAME} unsupported output_gate_type: {raw!r}")


def _parse_layer_types(text_cfg: dict[str, Any], num_layers: int) -> tuple[str, ...]:
    raw = text_cfg.get("layer_types")
    if raw is None:
        interval = _req_pos_int(text_cfg, "full_attention_interval", 4)
        return tuple("linear_attention" if (i + 1) % interval else "indexed_attention" for i in range(num_layers))
    if not isinstance(raw, list) or len(raw) != num_layers or any(not isinstance(v, str) for v in raw):
        raise GoldenError(f"{CONFIG_FILENAME} 'layer_types' must be a list of {num_layers} strings")
    return tuple("indexed_attention" if kind == "full_attention" else kind for kind in raw)


def _parse_rope_params(text_cfg: dict[str, Any]) -> tuple[float, float, tuple[int, int, int]]:
    rp = text_cfg.get("rope_parameters")
    rope_dict = rp if isinstance(rp, dict) else {}
    theta = _req_pos_float(rope_dict, "rope_theta", _DEFAULT_ROPE_THETA)
    fallback_partial = text_cfg.get("partial_rotary_factor", _DEFAULT_PARTIAL_ROTARY)
    partial = _req_pos_float(rope_dict, "partial_rotary_factor", fallback_partial)
    raw_sec = rope_dict.get("mrope_section", list(_DEFAULT_MROPE_SECTION))
    if (
        not isinstance(raw_sec, list)
        or len(raw_sec) != _MROPE_LEN
        or any(type(v) is not int or v <= 0 for v in raw_sec)
    ):
        raise GoldenError(f"{CONFIG_FILENAME} invalid mrope_section: {raw_sec!r}")
    return theta, partial, (int(raw_sec[0]), int(raw_sec[1]), int(raw_sec[2]))


def parse_qwen4_text_config(input_root: Path) -> Qwen4EvalTextConfig:
    """Parse and validate Qwen4 text_config geometry from config.json."""
    raw = load_json_object(input_root / CONFIG_FILENAME, "config")
    nested = raw.get("text_config")
    tc: dict[str, Any] = nested if isinstance(nested, dict) else raw

    num_layers = _req_pos_int(tc, "num_hidden_layers")
    hidden_size = _req_pos_int(tc, "hidden_size")
    theta, partial, mrope_section = _parse_rope_params(tc)

    raw_ple_ids = tc.get("ple_layer_ids") or []
    if not isinstance(raw_ple_ids, list) or any(type(v) is not int or not (1 <= v <= num_layers) for v in raw_ple_ids):
        raise GoldenError(f"{CONFIG_FILENAME} invalid ple_layer_ids: {raw_ple_ids!r}")
    norm_topk = tc.get("norm_topk_prob", True)
    if not isinstance(norm_topk, bool):
        raise GoldenError(f"{CONFIG_FILENAME} 'norm_topk_prob' must be a bool")

    return Qwen4EvalTextConfig(
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=_req_pos_int(tc, "vocab_size"),
        num_attention_heads=_req_pos_int(tc, "num_attention_heads"),
        num_key_value_heads=_req_pos_int(tc, "num_key_value_heads"),
        head_dim=_req_pos_int(tc, "head_dim"),
        rms_norm_eps=_req_pos_float(tc, "rms_norm_eps", 1e-6),
        layer_types=_parse_layer_types(tc, num_layers),
        linear_conv_kernel_dim=_req_pos_int(tc, "linear_conv_kernel_dim", 4),
        linear_key_head_dim=_req_pos_int(tc, "linear_key_head_dim", 128),
        linear_value_head_dim=_req_pos_int(tc, "linear_value_head_dim", 128),
        linear_num_key_heads=_req_pos_int(tc, "linear_num_key_heads", 16),
        linear_num_value_heads=_req_pos_int(tc, "linear_num_value_heads", 32),
        output_gate_type=_parse_gate_kind(tc),
        hc_count=_req_pos_int(tc, "hc_count", 4),
        hc_lowrank=_req_pos_int(tc, "hc_lowrank", 256),
        num_experts=_req_pos_int(tc, "num_experts"),
        num_experts_per_tok=_req_pos_int(tc, "num_experts_per_tok"),
        moe_intermediate_size=_req_pos_int(tc, "moe_intermediate_size"),
        shared_expert_intermediate_size=_req_pos_int(tc, "shared_expert_intermediate_size"),
        norm_topk_prob=norm_topk,
        indexer_n_heads=_req_pos_int(tc, "indexer_n_heads", 4),
        indexer_kv_heads=_req_pos_int(tc, "indexer_kv_heads", 1),
        indexer_head_dim=_req_pos_int(tc, "indexer_head_dim", 128),
        indexer_budget=_req_pos_int(tc, "indexer_budget", 2048),
        indexer_compress_ratio=_req_pos_int(tc, "indexer_compress_ratio", 4),
        rope_theta=theta,
        partial_rotary_factor=partial,
        mrope_section=mrope_section,
        ple_layer_ids=tuple(sorted(set(raw_ple_ids))),
        ple_embed_dim=_req_pos_int(tc, "ple_embed_dim", hidden_size),
        ple_conv_kernel_size=_req_pos_int(tc, "ple_conv_kernel_size", 4),
        ngram_size=_req_pos_int(tc, "ngram_size", 3),
        heads_per_ngram=_req_pos_int(tc, "heads_per_ngram", 8),
        ngram_vocab_size_base=_req_pos_int(tc, "ngram_vocab_size_base", _DEFAULT_PLE_VOCAB_BASE),
        make_ngram_vocab_size_divisible_by=_req_pos_int(
            tc, "make_ngram_vocab_size_divisible_by", _DEFAULT_PLE_VOCAB_DIV
        ),
        split_ngram_parts=_req_pos_int(tc, "split_ngram_parts", 1),
        ple_seed=_req_non_neg_int(tc, "seed", _DEFAULT_PLE_SEED),
        eos_token_id=_parse_eos_token_id(tc),
    )


def _validate_explicit_layers(num_layers: int, layers: Sequence[int]) -> list[int]:
    if not layers:
        raise GoldenError("layers must not be empty")
    for idx in layers:
        if type(idx) is not int or not (0 <= idx < num_layers):
            raise GoldenError(f"layer index {idx!r} out of range [0, {num_layers})")
    return list(dict.fromkeys(layers))


def _default_qwen4_trace_layers(cfg: Qwen4EvalTextConfig) -> list[int]:
    if cfg.num_hidden_layers == QWEN4_NUM_LAYERS_35B:
        return list(QWEN4_REPRESENTATIVE_LAYERS)
    selected = {0, cfg.num_hidden_layers - 1}
    selected.update(ple_1based - 1 for ple_1based in cfg.ple_layer_ids)
    first_qsa = next((i for i, kind in enumerate(cfg.layer_types) if kind == "indexed_attention"), None)
    if first_qsa is not None:
        selected.add(first_qsa)
    selected.update(tap_id for tap_id in LAYER_TAP_IDS if tap_id < cfg.num_hidden_layers)
    return sorted(selected)


def _select_qwen4_trace_layers(cfg: Qwen4EvalTextConfig, layers: Sequence[int] | str | None) -> list[int]:
    if layers == "all":
        return list(range(cfg.num_hidden_layers))
    if isinstance(layers, str):
        raise GoldenError(f"invalid layers selector {layers!r}: expected 'all' or layer indices")
    if layers is not None:
        return _validate_explicit_layers(cfg.num_hidden_layers, layers)
    return _default_qwen4_trace_layers(cfg)


def _resolve_qwen4_tokens(vocab_size: int, token_ids: Sequence[int] | None) -> tuple[int, ...]:
    raw_ids = DEFAULT_QWEN4_PROMPT_TOKENS if token_ids is None else tuple(token_ids)
    if not raw_ids:
        raise GoldenError("token_ids must not be empty")
    for tid in raw_ids:
        if type(tid) is not int or not (0 <= tid < vocab_size):
            raise GoldenError(f"token id {tid!r} out of range [0, {vocab_size})")
    return raw_ids


def _open_np_shard(stack: contextlib.ExitStack, shard_path: Path) -> _NpShardReader:
    if not shard_path.is_file():
        raise GoldenError(f"missing safetensors shard: {shard_path}")
    try:
        reader: _NpShardReader = stack.enter_context(safe_open(str(shard_path), framework="numpy"))
    except SafetensorError as exc:
        raise GoldenError(f"invalid safetensors file '{shard_path.name}': {exc}") from exc
    return reader


def _open_pt_shard(stack: contextlib.ExitStack, shard_path: Path) -> _PtShardReader:
    if not shard_path.is_file():
        raise GoldenError(f"missing safetensors shard: {shard_path}")
    try:
        reader: _PtShardReader = stack.enter_context(safe_open(str(shard_path), framework="pt", device="cpu"))
    except SafetensorError as exc:
        raise GoldenError(f"invalid safetensors file '{shard_path.name}': {exc}") from exc
    return reader


def _read_tensor_f64(weight_map: dict[str, Path], name: str) -> np.ndarray:
    if name not in weight_map:
        raise GoldenError(f"missing required tensor: '{name}'")
    with contextlib.ExitStack() as stack:
        reader = _open_np_shard(stack, weight_map[name])
        return np.ascontiguousarray(reader.get_tensor(name), dtype=np.float64)


def _read_tensor_i64(weight_map: dict[str, Path], name: str) -> np.ndarray:
    if name not in weight_map:
        raise GoldenError(f"missing required tensor: '{name}'")
    with contextlib.ExitStack() as stack:
        reader = _open_np_shard(stack, weight_map[name])
        return np.ascontiguousarray(reader.get_tensor(name), dtype=np.int64)


def _read_embed_rows_f64(weight_map: dict[str, Path], token_ids: tuple[int, ...], hidden_size: int) -> np.ndarray:
    if EMBED_TOKENS_TENSOR not in weight_map:
        raise GoldenError(f"missing required tensor: '{EMBED_TOKENS_TENSOR}'")
    with contextlib.ExitStack() as stack:
        reader = _open_np_shard(stack, weight_map[EMBED_TOKENS_TENSOR])
        ts = reader.get_slice(EMBED_TOKENS_TENSOR)
        shape = list(ts.get_shape())
        if len(shape) != _MATRIX_NDIM or shape[1] != hidden_size or max(token_ids) >= shape[0]:
            raise GoldenError(f"embed_tokens shape {shape} incompatible with hidden_size={hidden_size}")
        unique_rows = {tid: ts[tid, :].astype(np.float64) for tid in dict.fromkeys(token_ids)}
        return np.ascontiguousarray(np.stack([unique_rows[tid] for tid in token_ids], axis=0), dtype=np.float64)


def _load_hc_weights(weight_map: dict[str, Path], prefix: str, *, use_combine: bool) -> HcWeights:
    inject_w = _read_tensor_f64(weight_map, f"{prefix}block_inject_weight.weight") if use_combine else None
    return HcWeights(
        hc_norm_w=_read_tensor_f64(weight_map, f"{prefix}hc_norm.weight"),
        input_mix_weight_down=_read_tensor_f64(weight_map, f"{prefix}input_mix_weight_down.weight"),
        input_mix_weight_up=_read_tensor_f64(weight_map, f"{prefix}input_mix_weight_up.weight"),
        block_inject_weight=inject_w,
    )


def _build_ple_config(cfg: Qwen4EvalTextConfig) -> PleConfig:
    return PleConfig(
        hidden_size=cfg.hidden_size,
        hc_count=cfg.hc_count,
        ple_embed_dim=cfg.ple_embed_dim,
        ple_conv_kernel_size=cfg.ple_conv_kernel_size,
        ngram_size=cfg.ngram_size,
        heads_per_ngram=cfg.heads_per_ngram,
        unigram_vocab_size=cfg.vocab_size,
        ngram_vocab_size_base=cfg.ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=cfg.make_ngram_vocab_size_divisible_by,
        seed=cfg.ple_seed,
        eos_token_id=cfg.eos_token_id,
        rms_norm_eps=cfg.rms_norm_eps,
    )


def _load_ple_hash_params(
    weight_map: dict[str, Path],
    ple_prefix: str,
    ple_cfg: PleConfig,
    ple_layer_index: int,
) -> PleHashParams:
    mult_name = f"{ple_prefix}ple_embedding.layer_multipliers"
    sizes_name = f"{ple_prefix}ple_embedding.ngram_heads_vocab_sizes"
    offsets_name = f"{ple_prefix}ple_embedding.ngram_heads_offsets"
    if mult_name in weight_map and sizes_name in weight_map and offsets_name in weight_map:
        sizes = _read_tensor_i64(weight_map, sizes_name)
        offsets = _read_tensor_i64(weight_map, offsets_name)
        total = int(np.sum(sizes))
        divisor = ple_cfg.make_ngram_vocab_size_divisible_by
        return PleHashParams(
            multipliers_i64=_read_tensor_i64(weight_map, mult_name),
            head_vocab_sizes_i64=sizes,
            head_offsets_i64=offsets,
            total_vocab_size=total,
            padded_vocab_size=math.ceil(total / divisor) * divisor,
        )
    return build_ple_hash_params(ple_cfg, ple_layer_index=ple_layer_index)


def _gather_ple_rows_unsharded(
    weight_map: dict[str, Path],
    tensor_name: str,
    unique_ids: list[int],
) -> dict[int, np.ndarray]:
    with contextlib.ExitStack() as stack:
        reader = _open_np_shard(stack, weight_map[tensor_name])
        ts = reader.get_slice(tensor_name)
        return {row_id: ts[row_id, :].astype(np.float64) for row_id in unique_ids}


def _gather_ple_rows_sharded(
    weight_map: dict[str, Path],
    ple_prefix: str,
    unique_ids: list[int],
) -> dict[int, np.ndarray]:
    shard0_name = f"{ple_prefix}ple_embedding.ngram_embedding.shard_0.weight"
    if shard0_name not in weight_map:
        raise GoldenError(f"missing PLE embedding tensor '{shard0_name}'")
    with contextlib.ExitStack() as stack:
        r0 = _open_np_shard(stack, weight_map[shard0_name])
        rows_per_shard = int(r0.get_slice(shard0_name).get_shape()[0])

    by_shard: dict[int, list[tuple[int, int]]] = {}
    for row_id in unique_ids:
        by_shard.setdefault(row_id // rows_per_shard, []).append((row_id, row_id % rows_per_shard))

    row_cache: dict[int, np.ndarray] = {}
    for shard_idx, pairs in by_shard.items():
        tname = f"{ple_prefix}ple_embedding.ngram_embedding.shard_{shard_idx}.weight"
        if tname not in weight_map:
            raise GoldenError(f"missing PLE embedding shard tensor '{tname}'")
        with contextlib.ExitStack() as stack:
            reader = _open_np_shard(stack, weight_map[tname])
            ts = reader.get_slice(tname)
            for global_id, local_row in pairs:
                row_cache[global_id] = ts[local_row, :].astype(np.float64)
    return row_cache


def _gather_ple_rows_lazy(
    weight_map: dict[str, Path],
    ple_prefix: str,
    ngram_ids: np.ndarray,
    head_dim: int,
) -> np.ndarray:
    unique_ids = sorted({int(row_id) for row_id in ngram_ids.reshape(-1).tolist()})
    unsharded_name = f"{ple_prefix}ple_embedding.ngram_embedding.weight"
    row_cache = (
        _gather_ple_rows_unsharded(weight_map, unsharded_name, unique_ids)
        if unsharded_name in weight_map
        else _gather_ple_rows_sharded(weight_map, ple_prefix, unique_ids)
    )
    seq_len, n_heads = ngram_ids.shape
    rows = [row_cache[int(row_id)] for row_id in ngram_ids.reshape(-1).tolist()]
    return np.ascontiguousarray(np.stack(rows, axis=0).reshape(seq_len, n_heads * head_dim), dtype=np.float64)


def _run_ple_sublayer_cpu(
    streams_flat: np.ndarray,
    token_ids_i64: np.ndarray,
    weight_map: dict[str, Path],
    cfg: Qwen4EvalTextConfig,
    layer_idx: int,
) -> np.ndarray:
    ple_prefix = f"{MODEL_PREFIX}.layers.{layer_idx}.ple."
    ple_cfg = _build_ple_config(cfg)
    ple_layer_index = cfg.ple_layer_ids.index(layer_idx + 1)
    params = _load_ple_hash_params(weight_map, ple_prefix, ple_cfg, ple_layer_index)
    ngram_ids, _ = compute_ngram_ids(token_ids_i64, params=params, config=ple_cfg)
    embeddings = _gather_ple_rows_lazy(weight_map, ple_prefix, ngram_ids, ple_cfg.head_dim_per_ngram)

    conv_w = _read_tensor_f64(weight_map, f"{ple_prefix}conv1d.weight")
    if conv_w.ndim == _CONV_3D_NDIM:
        conv_w = conv_w[:, 0, :]
    weights = PleWeights(
        key_proj_w=_read_tensor_f64(weight_map, f"{ple_prefix}key_proj.weight"),
        value_proj_w=_read_tensor_f64(weight_map, f"{ple_prefix}value_proj.weight"),
        norm_key_w=_read_tensor_f64(weight_map, f"{ple_prefix}norm_key.weight"),
        norm_query_w=_read_tensor_f64(weight_map, f"{ple_prefix}norm_query.weight"),
        norm_conv_w=_read_tensor_f64(weight_map, f"{ple_prefix}norm_conv.weight"),
        conv_w=conv_w,
    )
    step = ple_layer_step_ref(streams_flat, token_ids_i64, embeddings, weights, params=params, config=ple_cfg)
    return step.output_f64


def _run_gdn_sublayer_cpu(
    attn_in: np.ndarray,
    weight_map: dict[str, Path],
    cfg: Qwen4EvalTextConfig,
    layer_idx: int,
) -> np.ndarray:
    prefix = f"{MODEL_PREFIX}.layers.{layer_idx}.linear_attn."
    qkv = attn_in @ _read_tensor_f64(weight_map, f"{prefix}in_proj_qkv.weight").T
    z = attn_in @ _read_tensor_f64(weight_map, f"{prefix}in_proj_z.weight").T
    b = attn_in @ _read_tensor_f64(weight_map, f"{prefix}in_proj_b.weight").T
    a = attn_in @ _read_tensor_f64(weight_map, f"{prefix}in_proj_a.weight").T
    conv_w = _read_tensor_f64(weight_map, f"{prefix}conv1d.weight")
    if conv_w.ndim == _CONV_3D_NDIM:
        conv_w = conv_w[:, 0, :]

    weights = GdnLayerWeights(
        conv_w=conv_w,
        a_log=_read_tensor_f64(weight_map, f"{prefix}A_log"),
        dt_bias=_read_tensor_f64(weight_map, f"{prefix}dt_bias"),
        norm_w=_read_tensor_f64(weight_map, f"{prefix}norm.weight"),
    )
    gdn_cfg = GdnLayerConfig(
        n_k_heads=cfg.linear_num_key_heads,
        n_v_heads=cfg.linear_num_value_heads,
        head_k_dim=cfg.linear_key_head_dim,
        head_v_dim=cfg.linear_value_head_dim,
        gate_kind=cfg.output_gate_type,
        eps=cfg.rms_norm_eps,
    )
    res = gdn_layer_ref(qkv, z, a, b, weights, config=gdn_cfg)
    core_flat = res.out_f64.reshape(attn_in.shape[0], cfg.linear_num_value_heads * cfg.linear_value_head_dim)
    out_w = _read_tensor_f64(weight_map, f"{prefix}out_proj.weight")
    return np.ascontiguousarray(core_flat @ out_w.T, dtype=np.float64)


def _run_qsa_sublayer_cpu(
    attn_in: np.ndarray,
    positions: np.ndarray,
    weight_map: dict[str, Path],
    cfg: Qwen4EvalTextConfig,
    layer_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    prefix = f"{MODEL_PREFIX}.layers.{layer_idx}.self_attn."
    weights = QsaAttentionWeights(
        q_proj_w=_read_tensor_f64(weight_map, f"{prefix}q_proj.weight"),
        k_proj_w=_read_tensor_f64(weight_map, f"{prefix}k_proj.weight"),
        v_proj_w=_read_tensor_f64(weight_map, f"{prefix}v_proj.weight"),
        o_proj_w=_read_tensor_f64(weight_map, f"{prefix}o_proj.weight"),
        q_norm_w=_read_tensor_f64(weight_map, f"{prefix}q_norm.weight"),
        k_norm_w=_read_tensor_f64(weight_map, f"{prefix}k_norm.weight"),
        indexer=QsaIndexerWeights(
            index_qk_proj_w=_read_tensor_f64(weight_map, f"{prefix}indexer.index_qk_proj.weight"),
            q_norm_w=_read_tensor_f64(weight_map, f"{prefix}indexer.q_layernorm.weight"),
            k_norm_w=_read_tensor_f64(weight_map, f"{prefix}indexer.k_layernorm.weight"),
        ),
    )
    qsa_cfg = QsaConfig(
        hidden_size=cfg.hidden_size,
        num_attention_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        partial_rotary_factor=cfg.partial_rotary_factor,
        mrope_section=cfg.mrope_section,
        rope_theta=cfg.rope_theta,
        rms_norm_eps=cfg.rms_norm_eps,
        indexer_n_heads=cfg.indexer_n_heads,
        indexer_kv_heads=cfg.indexer_kv_heads,
        indexer_head_dim=cfg.indexer_head_dim,
        indexer_budget=cfg.indexer_budget,
        indexer_compress_ratio=cfg.indexer_compress_ratio,
    )
    res = qsa_attention_step_ref(attn_in, positions, weights, config=qsa_cfg)
    return res.o_proj_f64, res.topk_indices_i32


def _router_topk_f64(
    logits: np.ndarray,
    top_k: int,
    *,
    norm_topk_prob: bool,
) -> tuple[np.ndarray, np.ndarray]:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    order = np.argsort(-probs, axis=-1, kind="stable")[:, :top_k]
    rows = np.arange(logits.shape[0])[:, None]
    weights = probs[rows, order]
    if norm_topk_prob:
        weights = weights / np.sum(weights, axis=-1, keepdims=True)
    return order.astype(np.int32), weights


def _run_moe_sublayer_cpu(
    mlp_in: np.ndarray,
    weight_map: dict[str, Path],
    cfg: Qwen4EvalTextConfig,
    layer_idx: int,
) -> np.ndarray:
    prefix = f"{MODEL_PREFIX}.layers.{layer_idx}.mlp."
    router_logits = mlp_in @ _read_tensor_f64(weight_map, f"{prefix}gate.weight").T
    topk_idx, topk_weights = _router_topk_f64(router_logits, cfg.num_experts_per_tok, norm_topk_prob=cfg.norm_topk_prob)

    routed_out = np.zeros_like(mlp_in, dtype=np.float64)
    gu_name = f"{prefix}experts.gate_up_proj"
    dn_name = f"{prefix}experts.down_proj"
    if gu_name not in weight_map:
        raise GoldenError(f"missing required tensor: '{gu_name}'")
    if dn_name not in weight_map:
        raise GoldenError(f"missing required tensor: '{dn_name}'")
    inter = cfg.moe_intermediate_size
    with contextlib.ExitStack() as stack:
        gu_reader = _open_np_shard(stack, weight_map[gu_name])
        dn_reader = (
            gu_reader if weight_map[dn_name] == weight_map[gu_name] else _open_np_shard(stack, weight_map[dn_name])
        )
        gu_slice = gu_reader.get_slice(gu_name)
        dn_slice = dn_reader.get_slice(dn_name)
        for expert_id in np.unique(topk_idx).tolist():
            tok_i, slot_i = np.nonzero(topk_idx == expert_id)
            gu_w = gu_slice[expert_id, :, :].astype(np.float64)
            dn_w = dn_slice[expert_id, :, :].astype(np.float64)
            gu_out = mlp_in[tok_i] @ gu_w.T
            act = silu_f64(gu_out[:, :inter]) * gu_out[:, inter:]
            down_e = act @ dn_w.T
            np.add.at(routed_out, tok_i, down_e * topk_weights[tok_i, slot_i, None])

    sh_gate = _read_tensor_f64(weight_map, f"{prefix}shared_expert.gate_proj.weight")
    sh_up = _read_tensor_f64(weight_map, f"{prefix}shared_expert.up_proj.weight")
    sh_down = _read_tensor_f64(weight_map, f"{prefix}shared_expert.down_proj.weight")
    sh_g_w = _read_tensor_f64(weight_map, f"{prefix}shared_expert_gate.weight")
    shared_ffn = (silu_f64(mlp_in @ sh_gate.T) * (mlp_in @ sh_up.T)) @ sh_down.T
    shared_out = sigmoid_f64(mlp_in @ sh_g_w.T) * shared_ffn
    return np.ascontiguousarray(routed_out + shared_out, dtype=np.float64)


def _validate_lm_head_slice(
    ts: _NpTensorSlice | _PtTensorSlice,
    hidden_size: int,
    target_ids: np.ndarray,
) -> int:
    dtype_name = ts.get_dtype()
    if dtype_name not in ALLOWED_FLOAT_DTYPES:
        raise GoldenError(f"unsupported dtype '{dtype_name}' for '{QWEN4_LM_HEAD_TENSOR}'")
    shape = list(ts.get_shape())
    if len(shape) != _MATRIX_NDIM or shape[1] != hidden_size or shape[0] <= 0:
        raise GoldenError(f"'{QWEN4_LM_HEAD_TENSOR}' shape {shape} incompatible with width {hidden_size}")
    vocab_size = int(shape[0])
    if target_ids.size > 0 and vocab_size <= int(target_ids.max()):
        raise GoldenError(
            f"'{QWEN4_LM_HEAD_TENSOR}' vocab_size ({vocab_size}) must exceed max target_id ({int(target_ids.max())})"
        )
    return vocab_size


def _eval_untied_lm_head_cpu(
    weight_map: dict[str, Path],
    lm_head_in_bf16: np.ndarray,
    target_ids: np.ndarray,
    *,
    logit_start: int | None,
) -> _LmHeadEvalResult:
    if QWEN4_LM_HEAD_TENSOR not in weight_map:
        raise GoldenError(f"missing required untied tensor: '{QWEN4_LM_HEAD_TENSOR}'")
    seq_len, hidden_size = lm_head_in_bf16.shape
    num_targets = int(target_ids.shape[0])
    lm_in_f32 = lm_head_in_bf16.astype(np.float32)

    with contextlib.ExitStack() as stack:
        reader = _open_np_shard(stack, weight_map[QWEN4_LM_HEAD_TENSOR])
        ts = reader.get_slice(QWEN4_LM_HEAD_TENSOR)
        vocab_size = _validate_lm_head_slice(ts, hidden_size, target_ids)
        lm_head_logits, acc = _init_lm_head_eval_buffers(seq_len, vocab_size, target_ids, logit_start)

        for v_start in range(0, vocab_size, MATMUL_ROW_CHUNK):
            v_end = min(v_start + MATMUL_ROW_CHUNK, vocab_size)
            w_chunk = ts[v_start:v_end, :].astype(np.float32)
            for tok_start in range(0, seq_len, _LM_HEAD_TOKEN_CHUNK):
                tok_end = min(tok_start + _LM_HEAD_TOKEN_CHUNK, seq_len)
                tile = np.ascontiguousarray(np.matmul(lm_in_f32[tok_start:tok_end], w_chunk.T), dtype=np.float32)
                if not bool(np.isfinite(tile).all()):
                    raise GoldenError("lm_head logits contain non-finite values")
                if lm_head_logits is not None and logit_start is not None and tok_end > logit_start:
                    src_lo = max(0, logit_start - tok_start)
                    dst_lo = max(0, tok_start - logit_start)
                    lm_head_logits[dst_lo : tok_end - logit_start, v_start:v_end] = tile[src_lo:]
                eval_end = min(tok_end, num_targets)
                if tok_start < eval_end:
                    _accumulate_lm_head_tile(acc, tile[: eval_end - tok_start], tok_start, v_start)

    return _finalize_lm_head_result(acc, lm_head_logits)


def _eval_untied_lm_head_cuda(
    weight_map: dict[str, Path],
    lm_head_in_bf16: np.ndarray,
    target_ids: np.ndarray,
    *,
    logit_start: int | None,
) -> _LmHeadEvalResult:
    if _TORCH is None or not _TORCH.cuda.is_available():
        raise GoldenError("--device cuda requires torch with an available CUDA device")
    if QWEN4_LM_HEAD_TENSOR not in weight_map:
        raise GoldenError(f"missing required untied tensor: '{QWEN4_LM_HEAD_TENSOR}'")
    seq_len, hidden_size = lm_head_in_bf16.shape
    num_targets = int(target_ids.shape[0])
    device = _TORCH.device("cuda")
    prev_tf32 = bool(_TORCH.backends.cuda.matmul.allow_tf32)
    _TORCH.backends.cuda.matmul.allow_tf32 = False
    try:
        with _TORCH.inference_mode(), contextlib.ExitStack() as stack:
            reader = _open_pt_shard(stack, weight_map[QWEN4_LM_HEAD_TENSOR])
            ts = reader.get_slice(QWEN4_LM_HEAD_TENSOR)
            vocab_size = _validate_lm_head_slice(ts, hidden_size, target_ids)
            lm_head_logits, acc = _init_lm_head_eval_buffers(seq_len, vocab_size, target_ids, logit_start)
            lm_in_gpu = _TORCH.from_numpy(lm_head_in_bf16.astype(np.float32)).to(device)
            for v_start in range(0, vocab_size, CUDA_LM_HEAD_VOCAB_CHUNK):
                v_end = min(v_start + CUDA_LM_HEAD_VOCAB_CHUNK, vocab_size)
                w_chunk = ts[v_start:v_end, :].to(device).float()
                tile_np = _TORCH.matmul(lm_in_gpu, w_chunk.T).cpu().numpy()
                del w_chunk
                if not bool(np.isfinite(tile_np).all()):
                    raise GoldenError("lm_head logits contain non-finite values")
                if lm_head_logits is not None and logit_start is not None:
                    lm_head_logits[:, v_start:v_end] = tile_np[logit_start:]
                if num_targets > 0:
                    _accumulate_lm_head_tile(acc, tile_np[:num_targets], 0, v_start)
    finally:
        _TORCH.backends.cuda.matmul.allow_tf32 = prev_tf32
        _TORCH.cuda.empty_cache()
    return _finalize_lm_head_result(acc, lm_head_logits)


def _run_sequence_mixer_cpu(
    attn_in: np.ndarray,
    ctx: _LayerRunContext,
    layer_idx: int,
    *,
    traced: bool,
) -> np.ndarray:
    if ctx.cfg.layer_types[layer_idx] == "linear_attention":
        attn_out = _run_gdn_sublayer_cpu(attn_in, ctx.weight_map, ctx.cfg, layer_idx)
        if traced:
            ctx.stage_tensors[f"layers.{layer_idx}.gdn_out"] = attn_out.astype(np.float32)
        return attn_out
    attn_out, topk_i32 = _run_qsa_sublayer_cpu(attn_in, ctx.positions, ctx.weight_map, ctx.cfg, layer_idx)
    if traced:
        ctx.stage_tensors[f"layers.{layer_idx}.qsa_out"] = attn_out.astype(np.float32)
        ctx.stage_tensors[f"layers.{layer_idx}.qsa_topk_indices"] = topk_i32
    return attn_out


def _run_qwen4_layer_cpu(
    streams: np.ndarray,
    ctx: _LayerRunContext,
    layer_idx: int,
) -> np.ndarray:
    cfg = ctx.cfg
    seq_len = int(streams.shape[0])
    prefix = f"{MODEL_PREFIX}.layers.{layer_idx}."
    traced = ctx.capture_stage_traces and layer_idx in ctx.selected_set

    if layer_idx in ctx.ple_zero_based:
        ple_out = _run_ple_sublayer_cpu(
            streams.reshape(seq_len, cfg.hc_count * cfg.hidden_size),
            ctx.token_ids_i64,
            ctx.weight_map,
            cfg,
            layer_idx,
        )
        streams = streams + ple_out.reshape(streams.shape)
        if traced:
            ctx.stage_tensors[f"layers.{layer_idx}.ple_out"] = ple_out.astype(np.float32)

    attn_hc_w = _load_hc_weights(ctx.weight_map, f"{prefix}attn_hyper_connection.", use_combine=True)
    attn_mix = hc_mix_ref(streams, attn_hc_w, hc_count=cfg.hc_count, eps=cfg.rms_norm_eps)
    if attn_mix.injection_weights_f64 is None:
        raise GoldenError("attn_hyper_connection missing injection_weights")

    if ctx.capture_stage_traces and layer_idx in ctx.tap_set:
        ctx.stage_tensors[f"layers.{layer_idx}.tap_block_input"] = attn_mix.block_input_f32.copy()
    if traced:
        ctx.stage_tensors[f"layers.{layer_idx}.attn_block_input"] = attn_mix.block_input_f32.copy()

    attn_out = _run_sequence_mixer_cpu(attn_mix.block_input_f64, ctx, layer_idx, traced=traced)
    streams = hc_combine_ref(streams, attn_out, attn_mix.injection_weights_f64, hc_count=cfg.hc_count)

    mlp_hc_w = _load_hc_weights(ctx.weight_map, f"{prefix}mlp_hyper_connection.", use_combine=True)
    mlp_mix = hc_mix_ref(streams, mlp_hc_w, hc_count=cfg.hc_count, eps=cfg.rms_norm_eps)
    if mlp_mix.injection_weights_f64 is None:
        raise GoldenError("mlp_hyper_connection missing injection_weights")
    mlp_out = _run_moe_sublayer_cpu(mlp_mix.block_input_f64, ctx.weight_map, cfg, layer_idx)
    streams = hc_combine_ref(streams, mlp_out, mlp_mix.injection_weights_f64, hc_count=cfg.hc_count)

    if traced:
        ctx.stage_tensors[f"layers.{layer_idx}.mlp_out"] = mlp_out.astype(np.float32)
        ctx.stage_tensors[f"layers.{layer_idx}.out"] = streams.reshape(seq_len, cfg.hc_count * cfg.hidden_size).astype(
            np.float32
        )
    return streams


def _run_qwen4_backbone_streaming(  # noqa: PLR0913
    cfg: Qwen4EvalTextConfig,
    weight_map: dict[str, Path],
    resolved_tokens: tuple[int, ...],
    *,
    selected_layers: Sequence[int],
    capture_stage_traces: bool,
    position_ids: np.ndarray | None = None,
) -> Qwen4ForwardResult:
    embed_f64 = _read_embed_rows_f64(weight_map, resolved_tokens, cfg.hidden_size)
    streams = init_streams_f64(embed_f64, hc_count=cfg.hc_count)
    stage_tensors: dict[str, np.ndarray] = {}
    ctx = _LayerRunContext(
        cfg=cfg,
        weight_map=weight_map,
        token_ids_i64=np.asarray(resolved_tokens, dtype=np.int64),
        positions=np.arange(len(resolved_tokens), dtype=np.int64) if position_ids is None else position_ids,
        ple_zero_based=frozenset(idx - 1 for idx in cfg.ple_layer_ids),
        selected_set=frozenset(selected_layers),
        tap_set=frozenset(LAYER_TAP_IDS),
        capture_stage_traces=capture_stage_traces,
        stage_tensors=stage_tensors,
    )
    for layer_idx in range(cfg.num_hidden_layers):
        streams = _run_qwen4_layer_cpu(streams, ctx, layer_idx)

    final_hc_w = _load_hc_weights(weight_map, QWEN4_FINAL_HC_PREFIX, use_combine=False)
    final_hidden = hc_final_mixer_ref(streams, final_hc_w, hc_count=cfg.hc_count, eps=cfg.rms_norm_eps)
    return Qwen4ForwardResult(
        embed_out=embed_f64.astype(np.float32),
        hyper_connection_mixer_out=final_hidden.astype(np.float32),
        lm_head_in_bf16=to_bf16(final_hidden),
        stage_tensors=stage_tensors,
    )


def _assemble_qwen4_eval_tensors(
    resolved_tokens: tuple[int, ...],
    fwd: Qwen4ForwardResult,
    lm_eval: _LmHeadEvalResult,
    *,
    capture_stage_traces: bool,
) -> dict[str, np.ndarray]:
    tensors: dict[str, np.ndarray] = {
        "prompt_token_ids": np.asarray(resolved_tokens, dtype=np.int32),
    }
    if capture_stage_traces:
        tensors["embed_out"] = fwd.embed_out
        tensors.update(fwd.stage_tensors)
        tensors["hyper_connection_mixer_out"] = fwd.hyper_connection_mixer_out
    if lm_eval.lm_head_logits is not None:
        tensors["lm_head_logits"] = lm_eval.lm_head_logits
    tensors["ref_target_logprobs"] = lm_eval.ref_target_logprobs
    tensors["ref_top1_ids"] = lm_eval.ref_top1_ids
    tensors["ref_metrics"] = np.array([lm_eval.ref_mean_nll, lm_eval.ref_ppl], dtype=np.float32)
    return tensors


def _validate_eval_capture_args(
    input_dir: Path | None,
    *,
    max_logit_rows: int,
    device: str,
) -> Path:
    if type(max_logit_rows) is not int or max_logit_rows <= 0:
        raise GoldenError("max_logit_rows must be a positive integer")
    if device not in _SUPPORTED_DEVICES:
        raise GoldenError(f"unsupported device '{device}': expected 'cpu' or 'cuda'")
    input_root = (resolve_default_qwen4_35b_snapshot() if input_dir is None else input_dir).resolve()
    if not input_root.is_dir():
        raise GoldenError(f"input directory does not exist: {input_root}")
    return input_root


def capture_qwen4_eval_package(  # noqa: PLR0913
    output_dir: Path,
    *,
    input_dir: Path | None = None,
    repo_id: str = DEFAULT_QWEN4_EVAL_REPO_ID,
    revision: str = "",
    layers: Sequence[int] | str | None = None,
    token_ids: Sequence[int] | None = None,
    min_tokens: int | None = None,
    max_logit_rows: int = DEFAULT_MAX_LOGIT_ROWS,
    capture_stage_traces: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    """Capture bisectable Qwen4 40L backbone activations, LayerTapBuffer inputs, logits, and log-probs."""
    input_root = _validate_eval_capture_args(input_dir, max_logit_rows=max_logit_rows, device=device)

    cfg = parse_qwen4_text_config(input_root)
    selected_layers = _select_qwen4_trace_layers(cfg, layers)
    resolved_tokens = build_eval_token_sequence(_resolve_qwen4_tokens(cfg.vocab_size, token_ids), min_tokens=min_tokens)
    if len(resolved_tokens) < MIN_EVAL_TOKENS:
        raise GoldenError(f"capture_qwen4_eval_package requires at least {MIN_EVAL_TOKENS} tokens")

    weight_map = load_checkpoint_weight_map(input_root)
    fwd = _run_qwen4_backbone_streaming(
        cfg,
        weight_map,
        resolved_tokens,
        selected_layers=selected_layers,
        capture_stage_traces=capture_stage_traces,
    )

    target_ids = np.asarray(resolved_tokens[1:], dtype=np.int32)
    logit_start = max(0, len(resolved_tokens) - max_logit_rows) if capture_stage_traces else None
    eval_fn = _eval_untied_lm_head_cuda if device == "cuda" else _eval_untied_lm_head_cpu
    lm_eval = eval_fn(weight_map, fwd.lm_head_in_bf16, target_ids, logit_start=logit_start)
    tensors = _assemble_qwen4_eval_tensors(
        resolved_tokens,
        fwd,
        lm_eval,
        capture_stage_traces=capture_stage_traces,
    )

    tap_layers_present = [idx for idx in LAYER_TAP_IDS if idx < cfg.num_hidden_layers]
    metadata = {
        "arch": "qwen4_moe",
        "device": device,
        "num_hidden_layers": str(cfg.num_hidden_layers),
        "traced_layers": ",".join(map(str, selected_layers)),
        "tap_layers": ",".join(map(str, tap_layers_present)),
        "ref_mean_nll": f"{lm_eval.ref_mean_nll:.8f}",
        "ref_ppl": f"{lm_eval.ref_ppl:.8f}",
    }
    return write_sharded_package(
        output_dir,
        shards={TENSORS_FILENAME: tensors},
        repo_id=repo_id,
        revision=revision or _default_revision_from_path(input_root),
        metadata=metadata,
    )
