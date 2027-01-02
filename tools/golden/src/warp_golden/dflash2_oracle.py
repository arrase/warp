"""Clean-room pure-NumPy FP64/FP32 DFlash 2 (RadixArk/Qwen4-35B-A3B-Dflash2) golden oracle."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
from safetensors import SafetensorError, safe_open

from warp_golden.dflash2_vocab_capture import (
    DFLASH2_ROW_ALIGN,
    DFLASH2_SHORTLIST_BASE_SIZE,
    DFLASH2_SHORTLIST_PADDED_ROWS,
    QWEN4_DFLASH2_SELECTOR_TOP_K,
    QWEN4_DFLASH2_VOCAB_SIZE,
    parse_shortlist_text,
    validate_shortlist_ids,
)
from warp_golden.package import (
    CONFIG_FILENAME,
    EMBED_TOKENS_TENSOR,
    GoldenError,
    load_checkpoint_weight_map,
    load_json_object,
    silu_f64,
    to_bf16,
    to_f64_finite,
    write_package,
)
from warp_golden.quant_oracle import E4M3_MAX_FINITE, e4m3_lut_f64, f32_to_e4m3_rn_satfinite, quantize_act_fp8
from warp_golden.qwen4_vit_oracle import resolve_default_qwen4_35b_snapshot
from warp_golden.vision_oracle import _default_revision_from_path, resolve_hf_cache_snapshot

DEFAULT_DFLASH2_REPO_ID = "RadixArk/Qwen4-35B-A3B-Dflash2"
DEFAULT_DFLASH2_SYNTH_REPO_ID = "warp/dflash2-oracle"
DEFAULT_DFLASH2_REVISION = "v1.0-s3"
DEFAULT_DFLASH2_SEED = 20260501
DFLASH2_HF_CACHE_MODEL_DIR = "models--RadixArk--Qwen4-35B-A3B-Dflash2"
DFLASH2_ARCHITECTURE = "DFlash2DraftModel"

QWEN4_DFLASH2_NUM_LAYERS = 5
QWEN4_DFLASH2_HIDDEN_SIZE = 2048
QWEN4_DFLASH2_INTERMEDIATE_SIZE = 6144
QWEN4_DFLASH2_NUM_HEADS = 16
QWEN4_DFLASH2_NUM_KV_HEADS = 2
QWEN4_DFLASH2_HEAD_DIM = 128
QWEN4_DFLASH2_SLIDING_WINDOW = 2048
QWEN4_DFLASH2_RMS_NORM_EPS = 1e-6
QWEN4_DFLASH2_ROPE_THETA = 10_000_000.0
QWEN4_DFLASH2_BLOCK_SIZE = 8
QWEN4_DFLASH2_MASK_TOKEN_ID = 248077
QWEN4_DFLASH2_TARGET_LAYER_IDS: tuple[int, ...] = (19, 23, 27, 31, 35)
QWEN4_DFLASH2_CONV_KERNEL_SIZE = 2
QWEN4_DFLASH2_CONV_GROUP_SIZE = 16
QWEN4_DFLASH2_SELECTOR_RANK = 256

DFLASH2_RING_SLACK = 64
DFLASH2_EXPECTED_TENSOR_COUNT = 81
DFLASH2_CONV_PHASES = 2
DFLASH2_CONV_DIRECTIONS = 4

_QWEN4_LM_HEAD_TENSOR = "lm_head.weight"
_ALT_EMBED_TENSOR = "model.embed_tokens.weight"
_FC_WEIGHT_TENSOR = "fc.weight"
_E4M3_LUT_F64 = e4m3_lut_f64()

_NDIM_1 = 1
_NDIM_2 = 2
_NDIM_3 = 3
_LM_HEAD_CHUNK_ROWS = 8192

# Philox4x32-10 constants matching src/speculative/speculative_verify.cpp::philox_uniform_f32.
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_PHILOX_ROUNDS = 10
_MASK_U32 = 0xFFFFFFFF
_MASK_U64 = 0xFFFFFFFFFFFFFFFF
_INV_2_24_F32 = np.float32(1.0 / 16777216.0)


@dataclass(frozen=True, slots=True)
class DFlash2Config:
    """Validated DFlash 2 block speculative drafter configuration."""

    architectures: tuple[str, ...]
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    is_causal: bool
    sliding_window: int
    rms_norm_eps: float
    use_gemma_norm: bool
    partial_rotary_factor: float
    rope_theta: float
    block_size: int
    mask_token_id: int
    target_layer_ids: tuple[int, ...]
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    vocab_size: int

    @property
    def num_conv_groups(self) -> int:
        return self.hidden_size // self.conv_group_size

    @property
    def num_draft_tokens(self) -> int:
        return self.block_size - 1

    @property
    def kv_ring_capacity(self) -> int:
        return self.sliding_window + DFLASH2_RING_SLACK

    @property
    def attn_scale(self) -> float:
        return 1.0 / math.sqrt(float(self.head_dim))


@dataclass(frozen=True, slots=True)
class DFlash2LayerWeights:
    """All 15 BF16 weights for one DFlash 2 sliding-window + dyn_conv2 layer."""

    input_layernorm_w: np.ndarray
    post_attention_layernorm_w: np.ndarray
    q_proj_w: np.ndarray
    k_proj_w: np.ndarray
    v_proj_w: np.ndarray
    o_proj_w: np.ndarray
    q_norm_w: np.ndarray
    k_norm_w: np.ndarray
    gate_proj_w: np.ndarray
    up_proj_w: np.ndarray
    down_proj_w: np.ndarray
    attn_conv_base: np.ndarray
    attn_conv_proj_w: np.ndarray
    mlp_conv_base: np.ndarray
    mlp_conv_proj_w: np.ndarray


@dataclass(frozen=True, slots=True)
class DFlash2Weights:
    """All 6 + 15*L BF16 weights for a DFlash 2 draft model."""

    fc_w: np.ndarray
    hidden_norm_w: np.ndarray
    norm_w: np.ndarray
    selector_hidden_proj_w: np.ndarray
    selector_pred_cb: np.ndarray
    selector_succ_cb: np.ndarray
    layers: tuple[DFlash2LayerWeights, ...]


@dataclass(frozen=True, slots=True)
class DFlash2TapCommitResult:
    """Outputs of projecting and committing target taps into the circular KV rings."""

    ctx_hidden: np.ndarray
    ctx_k: np.ndarray
    ctx_v: np.ndarray
    k_ring: np.ndarray
    v_ring: np.ndarray


@dataclass(frozen=True, slots=True)
class CandidatePathResult:
    """Outputs of bilinear candidate_path selection over top-k shortlist candidates."""

    selected_tokens: np.ndarray
    selected_q_ids: np.ndarray
    selected_q_probs: np.ndarray
    selected_scores: np.ndarray
    selected_conf: np.ndarray


@dataclass(frozen=True, slots=True)
class DFlash2ForwardOptions:
    """Optional sampling and pre-populated KV ring state for dflash2_forward_block_ref."""

    temperature: float = 0.0
    seed: int = 0
    k_ring: np.ndarray | None = None
    v_ring: np.ndarray | None = None


_DEFAULT_DFLASH2_FORWARD_OPTIONS = DFlash2ForwardOptions()


@dataclass(frozen=True, slots=True)
class DFlash2ForwardBlockResult:
    """Bisectable per-stage outputs of one full DFlash 2 commit + draft block."""

    ctx_hidden: np.ndarray
    layer0_pre_conv: np.ndarray
    layer0_attn_out: np.ndarray
    layer0_post_attn: np.ndarray
    layer0_mlp_out: np.ndarray
    final_norm: np.ndarray
    head_topk_ids: np.ndarray
    head_topk_logits: np.ndarray
    selector_h: np.ndarray
    selected_tokens: np.ndarray
    selected_q_ids: np.ndarray
    selected_q_probs: np.ndarray
    selected_conf: np.ndarray
    k_ring: np.ndarray
    v_ring: np.ndarray


def _require_pos_int(obj: dict[str, Any], key: str, label: str) -> int:
    val = obj.get(key)
    if type(val) is not int or val <= 0:
        raise GoldenError(f"{label} '{key}' must be a positive integer, got {val!r}")
    return val


def _require_bool(obj: dict[str, Any], key: str, label: str) -> bool:
    val = obj.get(key)
    if not isinstance(val, bool):
        raise GoldenError(f"{label} '{key}' must be a boolean, got {val!r}")
    return val


def _require_pos_float(obj: dict[str, Any], key: str, label: str) -> float:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
        raise GoldenError(f"{label} '{key}' must be a finite positive number, got {val!r}")
    return float(val)


def _collect_positive_float_field(dicts: list[tuple[str, dict[str, Any]]], key: str) -> list[float]:
    return [_require_pos_float(obj, key, label) for label, obj in dicts if obj.get(key) is not None]


def _parse_rope_config(raw: dict[str, Any]) -> tuple[float, float]:
    """Parse full-head 1D NeoX RoPE (partial_rotary_factor, rope_theta) across top-level & rope_parameters."""
    for key in ("rope_is_neox_style", "is_neox_style"):
        if key in raw and raw[key] is not True:
            raise GoldenError(f"{CONFIG_FILENAME} '{key}' must be True for 1D NeoX RoPE")

    nested = [(name, sub) for name in ("rope_parameters", "rope_scaling") if isinstance(sub := raw.get(name), dict)]
    for name, sub in nested:
        if "rope_type" in sub and sub["rope_type"] != "default":
            raise GoldenError(
                f"{CONFIG_FILENAME} unsupported {name}.rope_type {sub['rope_type']!r}: expected 'default'"
            )

    sources = [(CONFIG_FILENAME, raw), *nested]
    theta_candidates = _collect_positive_float_field(sources, "rope_theta")
    if not theta_candidates:
        raise GoldenError(f"{CONFIG_FILENAME} missing rope_theta (top-level or rope_parameters.rope_theta)")
    rope_theta = theta_candidates[0]
    if any(not math.isclose(t, rope_theta, rel_tol=0.0, abs_tol=1e-9) for t in theta_candidates[1:]):
        raise GoldenError(f"{CONFIG_FILENAME} conflicting rope_theta values: {theta_candidates}")

    prf_candidates = _collect_positive_float_field(sources, "partial_rotary_factor")
    partial_rotary_factor = prf_candidates[0] if prf_candidates else 1.0
    if any(not math.isclose(p, 1.0, rel_tol=0.0, abs_tol=1e-9) for p in prf_candidates):
        raise GoldenError(
            f"{CONFIG_FILENAME} DFlash 2 requires full-head RoPE (partial_rotary_factor == 1.0), got {prf_candidates}"
        )
    return partial_rotary_factor, rope_theta


def _validate_dflash_subconfig_flags(raw: dict[str, Any], dc: dict[str, Any], num_layers: int) -> None:
    if raw.get("hidden_act", "silu") != "silu":
        raise GoldenError(f"{CONFIG_FILENAME} hidden_act must be 'silu', got {raw.get('hidden_act')!r}")
    if (
        raw.get("attention_bias", False)
        or raw.get("attention_sink_bias", False)
        or dc.get("attention_sink_bias", False)
    ):
        raise GoldenError(f"{CONFIG_FILENAME} DFlash 2 does not support attention_bias or attention_sink_bias")
    if dc.get("attention_mode", "gqa") != "gqa":
        raise GoldenError(f"{CONFIG_FILENAME} dflash_config.attention_mode must be 'gqa'")
    out_mult = dc.get("output_multiplier", 1.0)
    if (
        isinstance(out_mult, bool)
        or not isinstance(out_mult, (int, float))
        or not math.isclose(float(out_mult), 1.0, rel_tol=0.0, abs_tol=1e-9)
    ):
        raise GoldenError(f"{CONFIG_FILENAME} dflash_config.output_multiplier must be 1.0, got {out_mult!r}")
    for opt_key in ("final_logit_softcapping", "projector_type", "attention_value_scale"):
        if dc.get(opt_key) is not None:
            raise GoldenError(f"{CONFIG_FILENAME} unsupported dflash_config.{opt_key}={dc[opt_key]!r}")
    layer_types = raw.get("layer_types")
    if layer_types is not None and (
        not isinstance(layer_types, list)
        or len(layer_types) != num_layers
        or any(kind != "sliding_attention" for kind in layer_types)
    ):
        raise GoldenError(f"{CONFIG_FILENAME} layer_types must be ['sliding_attention'] * {num_layers}")


def _parse_dflash_block_and_targets(
    raw: dict[str, Any], dc: dict[str, Any], vocab_size: int
) -> tuple[int, int, tuple[int, ...]]:
    top_block = raw.get("block_size")
    dc_block = dc.get("block_size")
    if top_block is not None and dc_block is not None and top_block != dc_block:
        raise GoldenError(f"{CONFIG_FILENAME} conflicting block_size ({top_block} vs {dc_block})")
    block_size = dc_block if dc_block is not None else top_block
    if type(block_size) is not int or block_size != QWEN4_DFLASH2_BLOCK_SIZE:
        raise GoldenError(f"{CONFIG_FILENAME} block_size must be {QWEN4_DFLASH2_BLOCK_SIZE}, got {block_size!r}")

    mask_token_id = dc.get("mask_token_id")
    if type(mask_token_id) is not int or not (0 <= mask_token_id < vocab_size):
        raise GoldenError(f"{CONFIG_FILENAME} dflash_config.mask_token_id {mask_token_id!r} out of [0, {vocab_size})")

    raw_targets = dc.get("target_layer_ids")
    if (
        not isinstance(raw_targets, list)
        or not raw_targets
        or any(type(item) is not int or item < 0 for item in raw_targets)
    ):
        raise GoldenError(f"{CONFIG_FILENAME} dflash_config.target_layer_ids must be a non-empty list of ints >= 0")
    if len(set(raw_targets)) != len(raw_targets) or raw_targets != sorted(raw_targets):
        raise GoldenError(f"{CONFIG_FILENAME} dflash_config.target_layer_ids must be strictly ascending: {raw_targets}")
    return block_size, mask_token_id, tuple(raw_targets)


def parse_dflash2_config_dict(raw: dict[str, Any]) -> DFlash2Config:
    """Parse and validate a DFlash 2 config.json dictionary."""
    archs = raw.get("architectures")
    if archs != [DFLASH2_ARCHITECTURE]:
        raise GoldenError(f"{CONFIG_FILENAME} architectures must be [{DFLASH2_ARCHITECTURE!r}], got {archs!r}")

    dc = raw.get("dflash_config")
    if not isinstance(dc, dict):
        raise GoldenError(f"{CONFIG_FILENAME} missing 'dflash_config' object")

    num_hidden_layers = _require_pos_int(raw, "num_hidden_layers", CONFIG_FILENAME)
    hidden_size = _require_pos_int(raw, "hidden_size", CONFIG_FILENAME)
    intermediate_size = _require_pos_int(raw, "intermediate_size", CONFIG_FILENAME)
    num_attention_heads = _require_pos_int(raw, "num_attention_heads", CONFIG_FILENAME)
    num_key_value_heads = _require_pos_int(raw, "num_key_value_heads", CONFIG_FILENAME)
    head_dim = _require_pos_int(raw, "head_dim", CONFIG_FILENAME)
    if (num_attention_heads % num_key_value_heads) != 0:
        raise GoldenError("num_attention_heads must be divisible by num_key_value_heads")
    if (head_dim % 2) != 0:
        raise GoldenError(f"head_dim must be even for NeoX RoPE, got {head_dim}")

    is_causal = _require_bool(raw, "is_causal", CONFIG_FILENAME)
    sliding_window = _require_pos_int(raw, "sliding_window", CONFIG_FILENAME)
    rms_norm_eps = _require_pos_float(raw, "rms_norm_eps", CONFIG_FILENAME)

    use_gemma_norm = raw.get("use_gemma_norm", False)
    if use_gemma_norm is not False:
        raise GoldenError(
            f"{CONFIG_FILENAME} use_gemma_norm must be False (direct * w RMSNorm), got {use_gemma_norm!r}"
        )

    vocab_size = _require_pos_int(raw, "vocab_size", CONFIG_FILENAME)
    partial_rotary_factor, rope_theta = _parse_rope_config(raw)
    _validate_dflash_subconfig_flags(raw, dc, num_hidden_layers)
    block_size, mask_token_id, target_layer_ids = _parse_dflash_block_and_targets(raw, dc, vocab_size)

    conv_kernel_size = _require_pos_int(dc, "conv_kernel_size", "dflash_config")
    if conv_kernel_size != QWEN4_DFLASH2_CONV_KERNEL_SIZE:
        raise GoldenError(
            f"{CONFIG_FILENAME} dflash_config.conv_kernel_size must be {QWEN4_DFLASH2_CONV_KERNEL_SIZE}, "
            f"got {conv_kernel_size}"
        )
    conv_group_size = _require_pos_int(dc, "conv_group_size", "dflash_config")
    if (hidden_size % conv_group_size) != 0:
        raise GoldenError(f"hidden_size ({hidden_size}) must be divisible by conv_group_size ({conv_group_size})")

    selector_rank = _require_pos_int(dc, "selector_rank", "dflash_config")
    selector_top_k = _require_pos_int(dc, "selector_top_k", "dflash_config")
    if selector_top_k > vocab_size:
        raise GoldenError(f"selector_top_k ({selector_top_k}) > vocab_size ({vocab_size})")

    return DFlash2Config(
        architectures=(DFLASH2_ARCHITECTURE,),
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        is_causal=is_causal,
        sliding_window=sliding_window,
        rms_norm_eps=rms_norm_eps,
        use_gemma_norm=False,
        partial_rotary_factor=partial_rotary_factor,
        rope_theta=rope_theta,
        block_size=block_size,
        mask_token_id=mask_token_id,
        target_layer_ids=target_layer_ids,
        conv_kernel_size=conv_kernel_size,
        conv_group_size=conv_group_size,
        selector_rank=selector_rank,
        selector_top_k=selector_top_k,
        vocab_size=vocab_size,
    )


def parse_dflash2_config(path: Path) -> DFlash2Config:
    """Parse and validate DFlash 2 config.json from a checkpoint directory or file path."""
    cfg_path = path / CONFIG_FILENAME if path.is_dir() else path
    return parse_dflash2_config_dict(load_json_object(cfg_path, "DFlash 2 config"))


def validate_qwen4_dflash2_config(cfg: DFlash2Config) -> None:
    """Verify exact RadixArk/Qwen4-35B-A3B-Dflash2 production dimensions."""
    expected_fields: tuple[tuple[str, Any, Any], ...] = (
        ("num_hidden_layers", cfg.num_hidden_layers, QWEN4_DFLASH2_NUM_LAYERS),
        ("hidden_size", cfg.hidden_size, QWEN4_DFLASH2_HIDDEN_SIZE),
        ("intermediate_size", cfg.intermediate_size, QWEN4_DFLASH2_INTERMEDIATE_SIZE),
        ("num_attention_heads", cfg.num_attention_heads, QWEN4_DFLASH2_NUM_HEADS),
        ("num_key_value_heads", cfg.num_key_value_heads, QWEN4_DFLASH2_NUM_KV_HEADS),
        ("head_dim", cfg.head_dim, QWEN4_DFLASH2_HEAD_DIM),
        ("is_causal", cfg.is_causal, True),
        ("sliding_window", cfg.sliding_window, QWEN4_DFLASH2_SLIDING_WINDOW),
        ("rms_norm_eps", cfg.rms_norm_eps, QWEN4_DFLASH2_RMS_NORM_EPS),
        ("use_gemma_norm", cfg.use_gemma_norm, False),
        ("partial_rotary_factor", cfg.partial_rotary_factor, 1.0),
        ("rope_theta", cfg.rope_theta, QWEN4_DFLASH2_ROPE_THETA),
        ("block_size", cfg.block_size, QWEN4_DFLASH2_BLOCK_SIZE),
        ("mask_token_id", cfg.mask_token_id, QWEN4_DFLASH2_MASK_TOKEN_ID),
        ("target_layer_ids", cfg.target_layer_ids, QWEN4_DFLASH2_TARGET_LAYER_IDS),
        ("conv_kernel_size", cfg.conv_kernel_size, QWEN4_DFLASH2_CONV_KERNEL_SIZE),
        ("conv_group_size", cfg.conv_group_size, QWEN4_DFLASH2_CONV_GROUP_SIZE),
        ("selector_rank", cfg.selector_rank, QWEN4_DFLASH2_SELECTOR_RANK),
        ("selector_top_k", cfg.selector_top_k, QWEN4_DFLASH2_SELECTOR_TOP_K),
        ("vocab_size", cfg.vocab_size, QWEN4_DFLASH2_VOCAB_SIZE),
    )
    for field_name, actual, expected in expected_fields:
        if actual != expected:
            raise GoldenError(f"Qwen4 DFlash 2 config mismatch for {field_name}: {actual!r} != {expected!r}")


def expected_dflash2_tensor_shapes(cfg: DFlash2Config) -> dict[str, tuple[int, ...]]:
    """Return the exact 6 + 15*L (81 for L=5) expected BF16 tensor names and shapes."""
    h = cfg.hidden_size
    ff = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    hd = cfg.head_dim
    conv_rows = DFLASH2_CONV_DIRECTIONS * cfg.num_conv_groups
    rank = cfg.selector_rank
    vocab = cfg.vocab_size

    shapes: dict[str, tuple[int, ...]] = {
        _FC_WEIGHT_TENSOR: (h, len(cfg.target_layer_ids) * h),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        "candidate_selector.hidden_projection.weight": (rank, h),
        "candidate_selector.predecessor_codebook": (vocab, rank),
        "candidate_selector.successor_codebook": (vocab, rank),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        shapes.update(
            {
                f"{p}input_layernorm.weight": (h,),
                f"{p}post_attention_layernorm.weight": (h,),
                f"{p}self_attn.q_proj.weight": (q_dim, h),
                f"{p}self_attn.k_proj.weight": (kv_dim, h),
                f"{p}self_attn.v_proj.weight": (kv_dim, h),
                f"{p}self_attn.o_proj.weight": (h, q_dim),
                f"{p}self_attn.q_norm.weight": (hd,),
                f"{p}self_attn.k_norm.weight": (hd,),
                f"{p}mlp.gate_proj.weight": (ff, h),
                f"{p}mlp.up_proj.weight": (ff, h),
                f"{p}mlp.down_proj.weight": (h, ff),
                f"{p}attention_conv.base_kernel": (DFLASH2_CONV_PHASES, cfg.conv_kernel_size, h),
                f"{p}attention_conv.kernel_projection.weight": (conv_rows, h),
                f"{p}mlp_conv.base_kernel": (DFLASH2_CONV_PHASES, cfg.conv_kernel_size, h),
                f"{p}mlp_conv.kernel_projection.weight": (conv_rows, h),
            }
        )
    return shapes


def validate_dflash2_checkpoint_tensors(cfg: DFlash2Config, weight_map: dict[str, Path]) -> dict[str, tuple[int, ...]]:
    """Validate that all 6 + 15*L expected DFlash 2 BF16 tensors exist with exact shapes."""
    expected = expected_dflash2_tensor_shapes(cfg)
    missing = sorted(set(expected) - set(weight_map))
    if missing:
        raise GoldenError(f"DFlash 2 checkpoint missing {len(missing)} required tensors: {missing[:6]}")
    extra = sorted(set(weight_map) - set(expected))
    if extra:
        raise GoldenError(f"DFlash 2 checkpoint has {len(extra)} unexpected tensors: {extra[:6]}")

    shards = dict.fromkeys(weight_map[name] for name in expected)
    with contextlib.ExitStack() as stack:
        readers: dict[Path, Any] = {}
        for shard_path in shards:
            try:
                readers[shard_path] = stack.enter_context(safe_open(str(shard_path), framework="numpy"))
            except SafetensorError as exc:
                raise GoldenError(f"invalid DFlash 2 safetensors file '{shard_path.name}': {exc}") from exc

        for name, exp_shape in expected.items():
            ts = readers[weight_map[name]].get_slice(name)
            dtype_name = ts.get_dtype()
            if dtype_name != "BF16":
                raise GoldenError(f"DFlash 2 tensor '{name}' has dtype '{dtype_name}', expected 'BF16'")
            actual_shape = tuple(int(d) for d in ts.get_shape())
            if actual_shape != exp_shape:
                raise GoldenError(f"DFlash 2 tensor '{name}' shape {actual_shape} != expected {exp_shape}")
    return expected


def load_dflash2_weights(model_dir: Path, cfg: DFlash2Config) -> DFlash2Weights:
    """Validate and load all 6 + 15*L BF16 tensors from a local DFlash 2 checkpoint."""
    weight_map = load_checkpoint_weight_map(model_dir.resolve())
    expected = validate_dflash2_checkpoint_tensors(cfg, weight_map)
    shards = dict.fromkeys(weight_map[name] for name in expected)
    raw: dict[str, np.ndarray] = {}
    with contextlib.ExitStack() as stack:
        readers = {shard: stack.enter_context(safe_open(str(shard), framework="numpy")) for shard in shards}
        for name in expected:
            raw[name] = np.ascontiguousarray(readers[weight_map[name]].get_tensor(name))

    layers: list[DFlash2LayerWeights] = []
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        layers.append(
            DFlash2LayerWeights(
                input_layernorm_w=raw[f"{p}input_layernorm.weight"],
                post_attention_layernorm_w=raw[f"{p}post_attention_layernorm.weight"],
                q_proj_w=raw[f"{p}self_attn.q_proj.weight"],
                k_proj_w=raw[f"{p}self_attn.k_proj.weight"],
                v_proj_w=raw[f"{p}self_attn.v_proj.weight"],
                o_proj_w=raw[f"{p}self_attn.o_proj.weight"],
                q_norm_w=raw[f"{p}self_attn.q_norm.weight"],
                k_norm_w=raw[f"{p}self_attn.k_norm.weight"],
                gate_proj_w=raw[f"{p}mlp.gate_proj.weight"],
                up_proj_w=raw[f"{p}mlp.up_proj.weight"],
                down_proj_w=raw[f"{p}mlp.down_proj.weight"],
                attn_conv_base=raw[f"{p}attention_conv.base_kernel"],
                attn_conv_proj_w=raw[f"{p}attention_conv.kernel_projection.weight"],
                mlp_conv_base=raw[f"{p}mlp_conv.base_kernel"],
                mlp_conv_proj_w=raw[f"{p}mlp_conv.kernel_projection.weight"],
            )
        )
    return DFlash2Weights(
        fc_w=raw[_FC_WEIGHT_TENSOR],
        hidden_norm_w=raw["hidden_norm.weight"],
        norm_w=raw["norm.weight"],
        selector_hidden_proj_w=raw["candidate_selector.hidden_projection.weight"],
        selector_pred_cb=raw["candidate_selector.predecessor_codebook"],
        selector_succ_cb=raw["candidate_selector.successor_codebook"],
        layers=tuple(layers),
    )


def build_synthetic_dflash2_weights(cfg: DFlash2Config, rng: np.random.Generator) -> DFlash2Weights:
    """Create deterministic BF16 DFlash 2 weights matching expected_dflash2_tensor_shapes(cfg)."""
    h = cfg.hidden_size
    ff = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    hd = cfg.head_dim
    conv_rows = DFLASH2_CONV_DIRECTIONS * cfg.num_conv_groups
    s_h = 1.0 / math.sqrt(float(h))
    s_ff = 1.0 / math.sqrt(float(ff))
    s_q = 1.0 / math.sqrt(float(q_dim))
    s_fc = 1.0 / math.sqrt(float(len(cfg.target_layer_ids) * h))
    s_rank = 1.0 / math.sqrt(float(cfg.selector_rank))

    layers = [
        DFlash2LayerWeights(
            input_layernorm_w=to_bf16(rng.uniform(0.7, 1.3, size=(h,))),
            post_attention_layernorm_w=to_bf16(rng.uniform(0.7, 1.3, size=(h,))),
            q_proj_w=to_bf16(rng.normal(0.0, s_h, size=(q_dim, h))),
            k_proj_w=to_bf16(rng.normal(0.0, s_h, size=(kv_dim, h))),
            v_proj_w=to_bf16(rng.normal(0.0, s_h, size=(kv_dim, h))),
            o_proj_w=to_bf16(rng.normal(0.0, s_q, size=(h, q_dim))),
            q_norm_w=to_bf16(rng.uniform(0.7, 1.3, size=(hd,))),
            k_norm_w=to_bf16(rng.uniform(0.7, 1.3, size=(hd,))),
            gate_proj_w=to_bf16(rng.normal(0.0, s_h, size=(ff, h))),
            up_proj_w=to_bf16(rng.normal(0.0, s_h, size=(ff, h))),
            down_proj_w=to_bf16(rng.normal(0.0, s_ff, size=(h, ff))),
            attn_conv_base=to_bf16(rng.normal(0.0, 0.35, size=(DFLASH2_CONV_PHASES, cfg.conv_kernel_size, h))),
            attn_conv_proj_w=to_bf16(rng.normal(0.0, s_h, size=(conv_rows, h))),
            mlp_conv_base=to_bf16(rng.normal(0.0, 0.35, size=(DFLASH2_CONV_PHASES, cfg.conv_kernel_size, h))),
            mlp_conv_proj_w=to_bf16(rng.normal(0.0, s_h, size=(conv_rows, h))),
        )
        for _ in range(cfg.num_hidden_layers)
    ]

    return DFlash2Weights(
        fc_w=to_bf16(rng.normal(0.0, s_fc, size=(h, len(cfg.target_layer_ids) * h))),
        hidden_norm_w=to_bf16(rng.uniform(0.7, 1.3, size=(h,))),
        norm_w=to_bf16(rng.uniform(0.7, 1.3, size=(h,))),
        selector_hidden_proj_w=to_bf16(rng.normal(0.0, s_h, size=(cfg.selector_rank, h))),
        selector_pred_cb=to_bf16(rng.normal(0.0, s_rank, size=(cfg.vocab_size, cfg.selector_rank))),
        selector_succ_cb=to_bf16(rng.normal(0.0, s_rank, size=(cfg.vocab_size, cfg.selector_rank))),
        layers=tuple(layers),
    )


def rmsnorm_ref(x: np.ndarray, w: np.ndarray, eps: float = QWEN4_DFLASH2_RMS_NORM_EPS) -> np.ndarray:
    """Direct * w RMSNorm in FP64 (use_gemma_norm=False; NEVER (1 + w))."""
    if not math.isfinite(eps) or eps <= 0.0:
        raise GoldenError(f"rms_norm_eps must be finite and > 0, got {eps!r}")
    x_f64 = to_f64_finite(x, "x")
    w_f64 = to_f64_finite(w, "w")
    if x_f64.ndim == 0 or x_f64.shape[-1] == 0:
        raise GoldenError(f"rmsnorm_ref requires non-empty input with ndim >= 1, got {list(x_f64.shape)}")
    if w_f64.shape != (x_f64.shape[-1],):
        raise GoldenError(f"rmsnorm_ref weight shape {list(w_f64.shape)} != expected [{x_f64.shape[-1]}]")
    inv_rms = 1.0 / np.sqrt(np.mean(x_f64 * x_f64, axis=-1, keepdims=True) + float(eps))
    return np.ascontiguousarray((x_f64 * inv_rms) * w_f64, dtype=np.float64)


def rope_neox_1d_ref(x: np.ndarray, positions: np.ndarray, theta: float = QWEN4_DFLASH2_ROPE_THETA) -> np.ndarray:
    """Full-head 1D NeoX rotate_half RoPE over [T, n_heads, head_dim] with scalar positions [T]."""
    if not math.isfinite(theta) or theta <= 0.0:
        raise GoldenError(f"rope_theta must be finite and > 0, got {theta!r}")
    x_f64 = to_f64_finite(x, "x")
    if x_f64.ndim != _NDIM_3 or x_f64.shape[0] == 0 or x_f64.shape[1] == 0 or (x_f64.shape[2] % 2) != 0:
        raise GoldenError(f"rope_neox_1d_ref expects [T, H, even_HD], got {list(x_f64.shape)}")
    pos = np.asarray(positions, dtype=np.int64)
    if pos.shape != (x_f64.shape[0],):
        raise GoldenError(f"positions shape {list(pos.shape)} != expected [{x_f64.shape[0]}]")

    head_dim = x_f64.shape[2]
    half = head_dim // 2
    freq_idx = np.arange(half, dtype=np.float64)
    inv_freq = float(theta) ** (-2.0 * freq_idx / float(head_dim))
    angles = pos.astype(np.float64)[:, None] * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]

    x1 = x_f64[:, :, :half]
    x2 = x_f64[:, :, half:]
    out = np.empty_like(x_f64)
    out[:, :, :half] = x1 * cos - x2 * sin
    out[:, :, half:] = x1 * sin + x2 * cos
    return np.ascontiguousarray(out, dtype=np.float64)


def _validate_dyn_conv2_shapes(
    arr: np.ndarray,
    base_kernel: np.ndarray,
    dyn_weights: np.ndarray,
    conv_group_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    if type(conv_group_size) is not int or conv_group_size <= 0:
        raise GoldenError(f"conv_group_size must be a positive integer, got {conv_group_size!r}")
    x_f64 = to_f64_finite(arr, "x")
    base_f64 = to_f64_finite(base_kernel, "base_kernel")
    dyn_f64 = to_f64_finite(dyn_weights, "dyn_weights")
    if x_f64.ndim != _NDIM_2 or x_f64.shape[0] == 0 or (x_f64.shape[1] % conv_group_size) != 0:
        raise GoldenError(f"invalid dyn_conv2 input shape {list(x_f64.shape)} for conv_group_size={conv_group_size}")
    seq_len, hidden_size = x_f64.shape
    groups = hidden_size // conv_group_size
    if base_f64.shape == (DFLASH2_CONV_PHASES, QWEN4_DFLASH2_CONV_KERNEL_SIZE, hidden_size):
        # C-order [0,0]=pre tap0, [0,1]=pre tap1, [1,0]=post tap0, [1,1]=post tap1 matches (4, H) identically.
        base_f64 = np.ascontiguousarray(base_f64.reshape(DFLASH2_CONV_DIRECTIONS, hidden_size))
    elif base_f64.shape != (DFLASH2_CONV_DIRECTIONS, hidden_size):
        raise GoldenError(
            f"base_kernel shape {list(base_f64.shape)} != expected "
            f"[{DFLASH2_CONV_PHASES}, {QWEN4_DFLASH2_CONV_KERNEL_SIZE}, {hidden_size}] "
            f"or [{DFLASH2_CONV_DIRECTIONS}, {hidden_size}]"
        )
    if dyn_f64.shape != (seq_len, DFLASH2_CONV_DIRECTIONS * groups):
        raise GoldenError(
            f"dyn_weights shape {list(dyn_f64.shape)} != expected [{seq_len}, {DFLASH2_CONV_DIRECTIONS * groups}]"
        )
    return x_f64, base_f64, dyn_f64, groups


def dyn_conv2_pre_ref(
    xn: np.ndarray,
    base_kernel: np.ndarray,
    dyn_weights: np.ndarray,
    conv_group_size: int = QWEN4_DFLASH2_CONV_GROUP_SIZE,
) -> np.ndarray:
    """Pre-sublayer 2-tap grouped causal dynamic convolution (t == 0 strictly zero-padded)."""
    xn_f64, base_f64, dyn_f64, groups = _validate_dyn_conv2_shapes(xn, base_kernel, dyn_weights, conv_group_size)
    d0 = np.repeat(dyn_f64[:, :groups], conv_group_size, axis=-1)
    d1 = np.repeat(dyn_f64[:, groups : 2 * groups], conv_group_size, axis=-1)
    out = (base_f64[0:1, :] + d0) * xn_f64
    if xn_f64.shape[0] > 1:
        out[1:] += (base_f64[1:2, :] + d1[1:]) * xn_f64[:-1]
    return np.ascontiguousarray(out, dtype=np.float64)


def dyn_conv2_post_add_ref(
    x_res: np.ndarray,
    sublayer_out: np.ndarray,
    base_kernel: np.ndarray,
    dyn_weights: np.ndarray,
    conv_group_size: int = QWEN4_DFLASH2_CONV_GROUP_SIZE,
) -> np.ndarray:
    """Post-sublayer 2-tap grouped causal dynamic convolution plus residual add (t == 0 zero-padded)."""
    sub_f64, base_f64, dyn_f64, groups = _validate_dyn_conv2_shapes(
        sublayer_out, base_kernel, dyn_weights, conv_group_size
    )
    res_f64 = to_f64_finite(x_res, "x_res")
    if res_f64.shape != sub_f64.shape:
        raise GoldenError(f"x_res shape {list(res_f64.shape)} != sublayer_out shape {list(sub_f64.shape)}")

    d2 = np.repeat(dyn_f64[:, 2 * groups : 3 * groups], conv_group_size, axis=-1)
    d3 = np.repeat(dyn_f64[:, 3 * groups : 4 * groups], conv_group_size, axis=-1)
    conv_out = (base_f64[2:3, :] + d2) * sub_f64
    if sub_f64.shape[0] > 1:
        conv_out[1:] += (base_f64[3:4, :] + d3[1:]) * sub_f64[:-1]
    return np.ascontiguousarray(res_f64 + conv_out, dtype=np.float64)


def pack_tap_commit_ref(  # noqa: PLR0913
    taps: np.ndarray,
    weights: DFlash2Weights,
    positions: np.ndarray,
    cfg: DFlash2Config,
    *,
    k_ring: np.ndarray | None = None,
    v_ring: np.ndarray | None = None,
) -> DFlash2TapCommitResult:
    """Project [num_taps, T, H] target taps -> fc + hidden_norm -> per-layer K/V written into circular KV rings."""
    taps_f64 = to_f64_finite(taps, "taps")
    num_taps = len(cfg.target_layer_ids)
    if taps_f64.ndim != _NDIM_3 or taps_f64.shape[0] != num_taps or taps_f64.shape[2] != cfg.hidden_size:
        raise GoldenError(f"taps must have shape [{num_taps}, T, {cfg.hidden_size}], got {list(taps_f64.shape)}")
    seq_len = taps_f64.shape[1]
    if seq_len == 0:
        raise GoldenError("taps sequence length must be > 0")
    pos = np.asarray(positions, dtype=np.int64)
    if pos.shape != (seq_len,) or bool((pos < 0).any()):
        raise GoldenError(f"positions must be non-negative int array of shape [{seq_len}]")

    packed = np.ascontiguousarray(np.transpose(taps_f64, (1, 0, 2)).reshape(seq_len, num_taps * cfg.hidden_size))
    fc_w = to_f64_finite(weights.fc_w, _FC_WEIGHT_TENSOR)
    ctx_hidden = rmsnorm_ref(packed @ fc_w.T, weights.hidden_norm_w, cfg.rms_norm_eps)

    cap = cfg.kv_ring_capacity
    ring_shape = (cfg.num_hidden_layers, cap, cfg.num_key_value_heads, cfg.head_dim)
    k_ring_out = np.zeros(ring_shape, dtype=np.float64) if k_ring is None else to_f64_finite(k_ring, "k_ring").copy()
    v_ring_out = np.zeros(ring_shape, dtype=np.float64) if v_ring is None else to_f64_finite(v_ring, "v_ring").copy()
    if k_ring_out.shape != ring_shape or v_ring_out.shape != ring_shape:
        raise GoldenError(f"k_ring/v_ring must have shape {list(ring_shape)}")

    ctx_k = np.empty((cfg.num_hidden_layers, seq_len, cfg.num_key_value_heads, cfg.head_dim), dtype=np.float64)
    ctx_v = np.empty((cfg.num_hidden_layers, seq_len, cfg.num_key_value_heads, cfg.head_dim), dtype=np.float64)
    ring_idx = pos % cap

    for layer_idx, layer in enumerate(weights.layers):
        k_proj = (ctx_hidden @ to_f64_finite(layer.k_proj_w, "k_proj").T).reshape(
            seq_len, cfg.num_key_value_heads, cfg.head_dim
        )
        v_proj = (ctx_hidden @ to_f64_finite(layer.v_proj_w, "v_proj").T).reshape(
            seq_len, cfg.num_key_value_heads, cfg.head_dim
        )
        k_rot = rope_neox_1d_ref(rmsnorm_ref(k_proj, layer.k_norm_w, cfg.rms_norm_eps), pos, cfg.rope_theta)
        ctx_k[layer_idx] = k_rot
        ctx_v[layer_idx] = v_proj
        k_ring_out[layer_idx, ring_idx] = k_rot
        v_ring_out[layer_idx, ring_idx] = v_proj

    return DFlash2TapCommitResult(
        ctx_hidden=ctx_hidden,
        ctx_k=ctx_k,
        ctx_v=ctx_v,
        k_ring=k_ring_out,
        v_ring=v_ring_out,
    )


def ring_sliding_window_attn_ref(  # noqa: PLR0913, PLR0917
    q: np.ndarray,
    k_ring: np.ndarray,
    v_ring: np.ndarray,
    pos0: int,
    min_pos: int,
    window: int,
    is_causal: bool,  # noqa: FBT001
    attn_scale: float,
) -> np.ndarray:
    """Sliding-window GQA over circular KV ring supporting both is_causal=True and is_causal=False."""
    q_f64 = to_f64_finite(q, "q")
    k_f64 = to_f64_finite(k_ring, "k_ring")
    v_f64 = to_f64_finite(v_ring, "v_ring")
    if q_f64.ndim != _NDIM_3 or k_f64.ndim != _NDIM_3 or v_f64.ndim != _NDIM_3:
        raise GoldenError("q, k_ring, and v_ring must be 3D tensors")
    block_size, num_heads, head_dim = q_f64.shape
    cap, num_kv_heads, kv_hd = k_f64.shape
    if v_f64.shape != k_f64.shape or kv_hd != head_dim or (num_heads % num_kv_heads) != 0:
        raise GoldenError(f"incompatible attention shapes q={list(q_f64.shape)}, k_ring={list(k_f64.shape)}")
    if pos0 < 0 or min_pos < 0 or window <= 0 or not math.isfinite(attn_scale) or attn_scale <= 0.0:
        raise GoldenError(f"invalid attention parameters pos0={pos0}, min_pos={min_pos}, window={window}")

    group_size = num_heads // num_kv_heads
    out = np.empty_like(q_f64)
    for t in range(block_size):
        row_hi = (pos0 + t + 1) if is_causal else (pos0 + block_size)
        row_lo = max(min_pos, (pos0 + t - window + 1) if is_causal else (pos0 - window + 1))
        if row_lo >= row_hi:
            raise GoldenError(f"empty attention window [{row_lo}, {row_hi}) at pos0={pos0}, t={t}")
        if (row_hi - row_lo) > cap:
            raise GoldenError(f"attention span {row_hi - row_lo} exceeds circular ring capacity {cap}")

        ring_idx = np.arange(row_lo, row_hi, dtype=np.int64) % cap
        k_win = np.repeat(k_f64[ring_idx], group_size, axis=1)
        v_win = np.repeat(v_f64[ring_idx], group_size, axis=1)

        scores = np.einsum("hd,lhd->hl", q_f64[t], k_win) * float(attn_scale)
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        out[t] = np.einsum("hl,lhd->hd", probs, v_win)

    return np.ascontiguousarray(out, dtype=np.float64)


def quantize_lm_head_fp8_dequant_ref(lm_head_bf16: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Per-tensor FP8 E4M3FN quantization + exact dequantization matching Warp's d_lm_head_fp8."""
    codes_u8, scale_inv = quantize_act_fp8(lm_head_bf16)
    dequant_f64 = np.ascontiguousarray(_E4M3_LUT_F64[codes_u8] * float(scale_inv), dtype=np.float64)
    return codes_u8, float(scale_inv), dequant_f64


def _resolve_valid_shortlist_ids(
    row_ids_padded: np.ndarray | None,
    vocab_size: int,
    top_k: int,
) -> np.ndarray:
    if row_ids_padded is None:
        if vocab_size < top_k:
            raise GoldenError(f"shortlist has only {vocab_size} valid IDs, need at least top_k={top_k}")
        return np.arange(vocab_size, dtype=np.int32)
    raw_ids = np.asarray(row_ids_padded, dtype=np.int64)
    if raw_ids.ndim != _NDIM_1 or raw_ids.size == 0:
        raise GoldenError(f"row_ids_padded must be a non-empty 1D array, got {list(raw_ids.shape)}")
    if bool((raw_ids < -1).any()) or bool((raw_ids >= vocab_size).any()):
        raise GoldenError(f"row_ids_padded contains out-of-range ID outside {{-1}} U [0, {vocab_size})")
    valid_ids = raw_ids[raw_ids >= 0].astype(np.int32)
    if valid_ids.size != int(np.unique(valid_ids).size):
        raise GoldenError("row_ids_padded contains duplicate valid token IDs")
    if valid_ids.size < top_k:
        raise GoldenError(f"shortlist has only {valid_ids.size} valid IDs, need at least top_k={top_k}")
    return valid_ids


def head_topk_shortlist_fp8_ref(
    norm_rows_1_to_7: np.ndarray,
    lm_head_fp8_dequant: np.ndarray,
    row_ids_padded: np.ndarray | None,
    top_k: int = QWEN4_DFLASH2_SELECTOR_TOP_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact shortlist top-k logits skipping -1 sentinels with lower-token-ID tie breaking."""
    if type(top_k) is not int or top_k <= 0:
        raise GoldenError(f"top_k must be a positive integer, got {top_k!r}")
    x_f64 = to_f64_finite(norm_rows_1_to_7, "norm_rows_1_to_7")
    if x_f64.ndim != _NDIM_2 or x_f64.shape[0] == 0:
        raise GoldenError(f"norm_rows_1_to_7 must be 2D [D, H], got {list(x_f64.shape)}")
    if lm_head_fp8_dequant.ndim != _NDIM_2 or lm_head_fp8_dequant.shape[1] != x_f64.shape[1]:
        raise GoldenError(
            f"lm_head_fp8_dequant shape {list(lm_head_fp8_dequant.shape)} incompatible with H={x_f64.shape[1]}"
        )
    valid_ids = _resolve_valid_shortlist_ids(row_ids_padded, int(lm_head_fp8_dequant.shape[0]), top_k)

    # Slice before FP64 conversion so full 248,320-vocab checkpoints only materialize shortlisted rows.
    w_sub = to_f64_finite(lm_head_fp8_dequant[valid_ids], "lm_head_fp8_dequant[valid_ids]")
    logits = np.ascontiguousarray(x_f64 @ w_sub.T, dtype=np.float64)

    num_drafts = x_f64.shape[0]
    topk_ids = np.empty((num_drafts, top_k), dtype=np.int32)
    topk_logits = np.empty((num_drafts, top_k), dtype=np.float64)
    for row_idx in range(num_drafts):
        row_scores = logits[row_idx]
        # Lexsort primary key: -score (descending score), secondary key: valid_ids (ascending token_id).
        order = np.lexsort((valid_ids, -row_scores))[:top_k]
        topk_ids[row_idx] = valid_ids[order]
        topk_logits[row_idx] = row_scores[order]

    return topk_ids, topk_logits


def philox_uniform_f32(seed: int, step_idx: int) -> float:
    """Bit-exact Philox4x32-10 uniform [0, 1) draw matching src/speculative/speculative_verify.cpp."""
    seed_u64 = int(seed) & _MASK_U64
    step_u64 = int(step_idx) & _MASK_U64
    k0 = seed_u64 & _MASK_U32
    k1 = (seed_u64 >> 32) & _MASK_U32
    c0 = step_u64 & _MASK_U32
    c1 = (step_u64 >> 32) & _MASK_U32
    c2 = 0
    c3 = 0

    for _ in range(_PHILOX_ROUNDS):
        p0 = _PHILOX_M0 * c0
        p1 = _PHILOX_M1 * c2
        hi0 = (p0 >> 32) & _MASK_U32
        lo0 = p0 & _MASK_U32
        hi1 = (p1 >> 32) & _MASK_U32
        lo1 = p1 & _MASK_U32
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 = (k0 + _PHILOX_W0) & _MASK_U32
        k1 = (k1 + _PHILOX_W1) & _MASK_U32

    return float(np.float32(c0 >> 8) * _INV_2_24_F32)


def _select_candidate_from_scores(
    row_ids: np.ndarray,
    scores: np.ndarray,
    temperature: float,
    seed: int,
    step_pos: int,
) -> tuple[int, np.ndarray, float]:
    valid_indices = [k for k in range(row_ids.shape[0]) if int(row_ids[k]) >= 0]
    if not valid_indices:
        raise GoldenError("candidate_path_ref row has no valid candidates")

    best_k = min(valid_indices, key=lambda k: (-float(scores[k]), int(row_ids[k])))
    best_s = float(scores[best_k])

    valid_mask = row_ids >= 0
    shifted = np.where(valid_mask, scores - best_s, -np.inf)
    z1 = float(np.sum(np.where(valid_mask, np.exp(shifted), 0.0)))
    conf = 1.0 / z1 if z1 > 0.0 else 0.0

    q_probs = np.zeros(row_ids.shape[0], dtype=np.float64)
    if temperature <= 0.0:
        q_probs[best_k] = 1.0
        return best_k, q_probs, conf

    inv_t = 1.0 / temperature
    exps = np.where(valid_mask, np.exp(shifted * inv_t), 0.0)
    zt = float(np.sum(exps))
    q_probs = exps / zt

    u = philox_uniform_f32(seed, step_pos)
    cdf = 0.0
    pick = valid_indices[-1]
    for k in valid_indices:
        prob = float(q_probs[k])
        if prob <= 0.0:
            continue
        cdf += prob
        if u < cdf:
            pick = k
            break
    return pick, q_probs, conf


def _score_candidate_row(
    row_ids: np.ndarray,
    row_logits: np.ndarray,
    ph: np.ndarray,
    succ_cb: np.ndarray,
    vocab_size: int,
) -> np.ndarray:
    scores = np.full((row_ids.shape[0],), -np.inf, dtype=np.float64)
    for k in range(row_ids.shape[0]):
        cand = int(row_ids[k])
        if cand < 0:
            continue
        if cand >= vocab_size:
            raise GoldenError(f"candidate token {cand} out of [0, {vocab_size})")
        succ_row = to_f64_finite(succ_cb[cand], "succ_cb[cand]")
        scores[k] = float(row_logits[k]) + float(np.dot(ph, succ_row))
    return scores


def candidate_path_ref(  # noqa: PLR0913, PLR0917
    top_ids: np.ndarray,
    top_logits: np.ndarray,
    h_proj: np.ndarray,
    pred_cb: np.ndarray,
    succ_cb: np.ndarray,
    anchor_id: int,
    temperature: float = 0.0,
    seed: int = 0,
    pos0: int = 0,
) -> CandidatePathResult:
    """Sequential bilinear path selection over top-k candidates with greedy (T=0) or Philox (T>0)."""
    ids_i32 = np.ascontiguousarray(top_ids, dtype=np.int32)
    logits_f64 = to_f64_finite(top_logits, "top_logits")
    h_f64 = to_f64_finite(h_proj, "h_proj")
    if ids_i32.ndim != _NDIM_2 or logits_f64.shape != ids_i32.shape:
        raise GoldenError(f"top_ids {list(ids_i32.shape)} and top_logits {list(logits_f64.shape)} must match 2D [D, K]")
    num_drafts, top_k = ids_i32.shape
    if h_f64.ndim != _NDIM_2 or h_f64.shape[0] != num_drafts:
        raise GoldenError(f"h_proj must have shape [{num_drafts}, rank], got {list(h_f64.shape)}")
    rank = h_f64.shape[1]
    if pred_cb.ndim != _NDIM_2 or succ_cb.ndim != _NDIM_2 or pred_cb.shape != succ_cb.shape or pred_cb.shape[1] != rank:
        raise GoldenError(f"pred_cb/succ_cb must have shape [V, {rank}]")
    vocab_size = int(pred_cb.shape[0])
    if not (0 <= anchor_id < vocab_size):
        raise GoldenError(f"anchor_id {anchor_id} out of [0, {vocab_size})")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise GoldenError(f"temperature must be finite and >= 0, got {temperature!r}")

    selected_tokens = np.empty((num_drafts,), dtype=np.int32)
    selected_q_ids = ids_i32.copy()
    selected_q_probs = np.zeros((num_drafts, top_k), dtype=np.float64)
    selected_scores = np.full((num_drafts, top_k), -np.inf, dtype=np.float64)
    selected_conf = np.zeros((num_drafts,), dtype=np.float64)

    prev = int(anchor_id)
    for p in range(num_drafts):
        pred_row = to_f64_finite(pred_cb[prev], "pred_cb[prev]")
        ph = pred_row * h_f64[p]
        scores = _score_candidate_row(ids_i32[p], logits_f64[p], ph, succ_cb, vocab_size)
        pick, q_probs, conf = _select_candidate_from_scores(ids_i32[p], scores, float(temperature), seed, pos0 + p)
        selected_scores[p] = scores
        selected_q_probs[p] = q_probs
        selected_conf[p] = conf
        selected_tokens[p] = ids_i32[p, pick]
        prev = int(selected_tokens[p])

    return CandidatePathResult(
        selected_tokens=selected_tokens,
        selected_q_ids=selected_q_ids,
        selected_q_probs=selected_q_probs,
        selected_scores=selected_scores,
        selected_conf=selected_conf,
    )


def _run_dflash2_layer(  # noqa: PLR0913
    x: np.ndarray,
    layer: DFlash2LayerWeights,
    k_ring_layer: np.ndarray,
    v_ring_layer: np.ndarray,
    *,
    block_positions: np.ndarray,
    pos0: int,
    min_pos: int,
    cfg: DFlash2Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    block_size = cfg.block_size
    cap = cfg.kv_ring_capacity

    xn = rmsnorm_ref(x, layer.input_layernorm_w, cfg.rms_norm_eps)
    dyn_a = xn @ to_f64_finite(layer.attn_conv_proj_w, "attn_conv_proj").T
    attn_in = dyn_conv2_pre_ref(xn, layer.attn_conv_base, dyn_a, cfg.conv_group_size)

    q = (attn_in @ to_f64_finite(layer.q_proj_w, "q_proj").T).reshape(block_size, cfg.num_attention_heads, cfg.head_dim)
    k = (attn_in @ to_f64_finite(layer.k_proj_w, "k_proj").T).reshape(block_size, cfg.num_key_value_heads, cfg.head_dim)
    v = (attn_in @ to_f64_finite(layer.v_proj_w, "v_proj").T).reshape(block_size, cfg.num_key_value_heads, cfg.head_dim)
    q = rope_neox_1d_ref(rmsnorm_ref(q, layer.q_norm_w, cfg.rms_norm_eps), block_positions, cfg.rope_theta)
    k = rope_neox_1d_ref(rmsnorm_ref(k, layer.k_norm_w, cfg.rms_norm_eps), block_positions, cfg.rope_theta)

    ring_slots = block_positions % cap
    k_ring_layer[ring_slots] = k
    v_ring_layer[ring_slots] = v

    attn_ctx = ring_sliding_window_attn_ref(
        q,
        k_ring_layer,
        v_ring_layer,
        pos0,
        min_pos,
        cfg.sliding_window,
        cfg.is_causal,
        cfg.attn_scale,
    )
    attn_out = (
        attn_ctx.reshape(block_size, cfg.num_attention_heads * cfg.head_dim) @ to_f64_finite(layer.o_proj_w, "o_proj").T
    )
    post_attn = dyn_conv2_post_add_ref(x, attn_out, layer.attn_conv_base, dyn_a, cfg.conv_group_size)

    xn2 = rmsnorm_ref(post_attn, layer.post_attention_layernorm_w, cfg.rms_norm_eps)
    dyn_m = xn2 @ to_f64_finite(layer.mlp_conv_proj_w, "mlp_conv_proj").T
    mlp_in = dyn_conv2_pre_ref(xn2, layer.mlp_conv_base, dyn_m, cfg.conv_group_size)
    gate = mlp_in @ to_f64_finite(layer.gate_proj_w, "gate_proj").T
    up = mlp_in @ to_f64_finite(layer.up_proj_w, "up_proj").T
    mlp_out = (silu_f64(gate) * up) @ to_f64_finite(layer.down_proj_w, "down_proj").T
    x_next = dyn_conv2_post_add_ref(post_attn, mlp_out, layer.mlp_conv_base, dyn_m, cfg.conv_group_size)

    return x_next, attn_in, attn_out, post_attn, mlp_out


def dflash2_forward_block_ref(  # noqa: PLR0913, PLR0917
    commit_taps: np.ndarray,
    commit_positions: np.ndarray,
    anchor_id: int,
    pos0: int,
    min_pos: int,
    weights: DFlash2Weights,
    cfg: DFlash2Config,
    embed_tokens: np.ndarray,
    lm_head_fp8_dequant: np.ndarray,
    row_ids_padded: np.ndarray | None = None,
    *,
    options: DFlash2ForwardOptions = _DEFAULT_DFLASH2_FORWARD_OPTIONS,
) -> DFlash2ForwardBlockResult:
    """Run full DFlash 2 commit + draft block [anchor, mask x (B-1)] returning bisectable stage tensors."""
    commit_res = pack_tap_commit_ref(
        commit_taps, weights, commit_positions, cfg, k_ring=options.k_ring, v_ring=options.v_ring
    )
    k_ring_cur = commit_res.k_ring.copy()
    v_ring_cur = commit_res.v_ring.copy()

    if embed_tokens.ndim != _NDIM_2 or embed_tokens.shape != (cfg.vocab_size, cfg.hidden_size):
        raise GoldenError(
            f"embed_tokens must have shape [{cfg.vocab_size}, {cfg.hidden_size}], got {list(embed_tokens.shape)}"
        )
    if not (0 <= anchor_id < cfg.vocab_size):
        raise GoldenError(f"anchor_id {anchor_id} out of [0, {cfg.vocab_size})")

    anchor_emb = to_f64_finite(embed_tokens[anchor_id], "embed_tokens[anchor_id]")
    mask_emb = to_f64_finite(embed_tokens[cfg.mask_token_id], "embed_tokens[mask_token_id]")
    x = np.vstack([anchor_emb[None, :], np.repeat(mask_emb[None, :], cfg.block_size - 1, axis=0)])
    block_positions = np.arange(pos0, pos0 + cfg.block_size, dtype=np.int64)

    layer0_pre_conv = np.empty((cfg.block_size, cfg.hidden_size), dtype=np.float64)
    layer0_attn_out = np.empty((cfg.block_size, cfg.hidden_size), dtype=np.float64)
    layer0_post_attn = np.empty((cfg.block_size, cfg.hidden_size), dtype=np.float64)
    layer0_mlp_out = np.empty((cfg.block_size, cfg.hidden_size), dtype=np.float64)

    for layer_idx, layer in enumerate(weights.layers):
        x, pre_conv, attn_out, post_attn, mlp_out = _run_dflash2_layer(
            x,
            layer,
            k_ring_cur[layer_idx],
            v_ring_cur[layer_idx],
            block_positions=block_positions,
            pos0=pos0,
            min_pos=min_pos,
            cfg=cfg,
        )
        if layer_idx == 0:
            layer0_pre_conv = pre_conv
            layer0_attn_out = attn_out
            layer0_post_attn = post_attn
            layer0_mlp_out = mlp_out

    final_norm = rmsnorm_ref(x[1:], weights.norm_w, cfg.rms_norm_eps)
    head_topk_ids, head_topk_logits = head_topk_shortlist_fp8_ref(
        final_norm, lm_head_fp8_dequant, row_ids_padded, top_k=cfg.selector_top_k
    )
    selector_h = np.ascontiguousarray(
        final_norm @ to_f64_finite(weights.selector_hidden_proj_w, "selector_hidden_proj").T,
        dtype=np.float64,
    )
    sel = candidate_path_ref(
        head_topk_ids,
        head_topk_logits,
        selector_h,
        weights.selector_pred_cb,
        weights.selector_succ_cb,
        anchor_id,
        temperature=options.temperature,
        seed=options.seed,
        pos0=pos0,
    )

    return DFlash2ForwardBlockResult(
        ctx_hidden=commit_res.ctx_hidden,
        layer0_pre_conv=layer0_pre_conv,
        layer0_attn_out=layer0_attn_out,
        layer0_post_attn=layer0_post_attn,
        layer0_mlp_out=layer0_mlp_out,
        final_norm=final_norm,
        head_topk_ids=head_topk_ids,
        head_topk_logits=head_topk_logits,
        selector_h=selector_h,
        selected_tokens=sel.selected_tokens,
        selected_q_ids=sel.selected_q_ids,
        selected_q_probs=sel.selected_q_probs,
        selected_conf=sel.selected_conf,
        k_ring=k_ring_cur,
        v_ring=v_ring_cur,
    )


def _pack_weights_for_fixture(weights: DFlash2Weights) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {
        "weights.fc.weight": weights.fc_w,
        "weights.hidden_norm.weight": weights.hidden_norm_w,
        "weights.norm.weight": weights.norm_w,
        "weights.candidate_selector.hidden_projection.weight": weights.selector_hidden_proj_w,
        "weights.candidate_selector.predecessor_codebook": weights.selector_pred_cb,
        "weights.candidate_selector.successor_codebook": weights.selector_succ_cb,
    }
    for i, layer in enumerate(weights.layers):
        p = f"weights.layers.{i}."
        out.update(
            {
                f"{p}input_layernorm.weight": layer.input_layernorm_w,
                f"{p}post_attention_layernorm.weight": layer.post_attention_layernorm_w,
                f"{p}self_attn.q_proj.weight": layer.q_proj_w,
                f"{p}self_attn.k_proj.weight": layer.k_proj_w,
                f"{p}self_attn.v_proj.weight": layer.v_proj_w,
                f"{p}self_attn.o_proj.weight": layer.o_proj_w,
                f"{p}self_attn.q_norm.weight": layer.q_norm_w,
                f"{p}self_attn.k_norm.weight": layer.k_norm_w,
                f"{p}mlp.gate_proj.weight": layer.gate_proj_w,
                f"{p}mlp.up_proj.weight": layer.up_proj_w,
                f"{p}mlp.down_proj.weight": layer.down_proj_w,
                f"{p}attention_conv.base_kernel": layer.attn_conv_base,
                f"{p}attention_conv.kernel_projection.weight": layer.attn_conv_proj_w,
                f"{p}mlp_conv.base_kernel": layer.mlp_conv_base,
                f"{p}mlp_conv.kernel_projection.weight": layer.mlp_conv_proj_w,
            }
        )
    return out


def _pack_stage_tensors(prefix: str, res: DFlash2ForwardBlockResult) -> dict[str, np.ndarray]:
    return {
        f"{prefix}.ctx_hidden_f32": np.ascontiguousarray(res.ctx_hidden, dtype=np.float32),
        f"{prefix}.layer0_pre_conv_f32": np.ascontiguousarray(res.layer0_pre_conv, dtype=np.float32),
        f"{prefix}.layer0_attn_out_f32": np.ascontiguousarray(res.layer0_attn_out, dtype=np.float32),
        f"{prefix}.layer0_post_attn_f32": np.ascontiguousarray(res.layer0_post_attn, dtype=np.float32),
        f"{prefix}.layer0_mlp_out_f32": np.ascontiguousarray(res.layer0_mlp_out, dtype=np.float32),
        f"{prefix}.final_norm_f32": np.ascontiguousarray(res.final_norm, dtype=np.float32),
        f"{prefix}.head_topk_ids_i32": np.ascontiguousarray(res.head_topk_ids, dtype=np.int32),
        f"{prefix}.head_topk_logits_f32": np.ascontiguousarray(res.head_topk_logits, dtype=np.float32),
        f"{prefix}.selector_h_f32": np.ascontiguousarray(res.selector_h, dtype=np.float32),
        f"{prefix}.selected_tokens_i32": np.ascontiguousarray(res.selected_tokens, dtype=np.int32),
        f"{prefix}.selected_q_ids_i32": np.ascontiguousarray(res.selected_q_ids, dtype=np.int32),
        f"{prefix}.selected_q_probs_f32": np.ascontiguousarray(res.selected_q_probs, dtype=np.float32),
        f"{prefix}.selected_conf_f32": np.ascontiguousarray(res.selected_conf, dtype=np.float32),
    }


def make_synthetic_dflash2_config(*, is_causal: bool = True) -> DFlash2Config:
    """Create a tiny self-contained synthetic DFlash 2 config for fast unit and kernel parity tests."""
    return DFlash2Config(
        architectures=(DFLASH2_ARCHITECTURE,),
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        is_causal=is_causal,
        sliding_window=16,
        rms_norm_eps=QWEN4_DFLASH2_RMS_NORM_EPS,
        use_gemma_norm=False,
        partial_rotary_factor=1.0,
        rope_theta=QWEN4_DFLASH2_ROPE_THETA,
        block_size=QWEN4_DFLASH2_BLOCK_SIZE,
        mask_token_id=61,
        target_layer_ids=(1, 3, 5, 7, 9),
        conv_kernel_size=QWEN4_DFLASH2_CONV_KERNEL_SIZE,
        conv_group_size=QWEN4_DFLASH2_CONV_GROUP_SIZE,
        selector_rank=16,
        selector_top_k=8,
        vocab_size=64,
    )


def _capture_synthetic_dflash2_tensors(seed: int, temperature: float) -> dict[str, np.ndarray]:
    if not math.isfinite(temperature) or temperature < 0.0:
        raise GoldenError(f"temperature must be finite and >= 0, got {temperature!r}")
    philox_seed = seed & 0x7FFFFFFF
    rng = np.random.default_rng(seed)
    cfg = make_synthetic_dflash2_config(is_causal=True)
    weights = build_synthetic_dflash2_weights(cfg, rng)
    embed_tokens = to_bf16(rng.normal(0.0, 0.7, size=(cfg.vocab_size, cfg.hidden_size)))
    lm_head_bf16 = to_bf16(rng.normal(0.0, 0.4, size=(cfg.vocab_size, cfg.hidden_size)))
    lm_head_fp8_u8, lm_head_scale, lm_head_dequant = quantize_lm_head_fp8_dequant_ref(lm_head_bf16)

    ctx_len = 6
    commit_taps = to_bf16(rng.normal(0.0, 0.8, size=(len(cfg.target_layer_ids), ctx_len, cfg.hidden_size)))
    commit_positions = np.arange(ctx_len, dtype=np.int32)
    anchor_id = 7
    pos0 = ctx_len
    min_pos = 0

    # 128-aligned shortlist with 48 valid token IDs + 80 (-1) sentinel tail entries.
    row_ids_padded = np.full((DFLASH2_ROW_ALIGN,), -1, dtype=np.int32)
    row_ids_padded[:48] = np.arange(48, dtype=np.int32)

    greedy_res = dflash2_forward_block_ref(
        commit_taps,
        commit_positions,
        anchor_id,
        pos0,
        min_pos,
        weights,
        cfg,
        embed_tokens,
        lm_head_dequant,
        row_ids_padded,
        options=DFlash2ForwardOptions(temperature=0.0, seed=philox_seed),
    )
    stoch_temp = float(temperature) if temperature > 0.0 else 0.8
    stoch_res = dflash2_forward_block_ref(
        commit_taps,
        commit_positions,
        anchor_id,
        pos0,
        min_pos,
        weights,
        cfg,
        embed_tokens,
        lm_head_dequant,
        row_ids_padded,
        options=DFlash2ForwardOptions(temperature=stoch_temp, seed=philox_seed),
    )

    tensors: dict[str, np.ndarray] = {
        "meta.config_i32": np.array(
            [
                cfg.num_hidden_layers,
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                int(cfg.is_causal),
                cfg.sliding_window,
                cfg.block_size,
                cfg.mask_token_id,
                cfg.conv_kernel_size,
                cfg.conv_group_size,
                cfg.selector_rank,
                cfg.selector_top_k,
                cfg.vocab_size,
            ],
            dtype=np.int32,
        ),
        "meta.target_layer_ids_i32": np.array(cfg.target_layer_ids, dtype=np.int32),
        "meta.rms_norm_eps_f32": np.array([cfg.rms_norm_eps], dtype=np.float32),
        "meta.rope_theta_f32": np.array([cfg.rope_theta], dtype=np.float32),
        "meta.temperature_f32": np.array([stoch_temp], dtype=np.float32),
        "meta.seed_i32": np.array([philox_seed], dtype=np.int32),
        "inputs.commit_taps_bf16": commit_taps,
        "inputs.commit_positions_i32": commit_positions,
        "inputs.anchor_id_i32": np.array([anchor_id], dtype=np.int32),
        "inputs.pos0_i32": np.array([pos0], dtype=np.int32),
        "inputs.min_pos_i32": np.array([min_pos], dtype=np.int32),
        "inputs.row_ids_padded_i32": row_ids_padded,
        "inputs.embed_tokens_bf16": embed_tokens,
        "inputs.lm_head_fp8_u8": lm_head_fp8_u8,
        "inputs.lm_head_scale_inv_f32": np.array([lm_head_scale], dtype=np.float32),
    }
    tensors.update(_pack_weights_for_fixture(weights))
    tensors.update(_pack_stage_tensors("greedy", greedy_res))
    tensors.update(_pack_stage_tensors("stochastic", stoch_res))
    return tensors


def _resolve_target_embed_and_lm_head(
    target_root: Path,
    cfg: DFlash2Config,
    anchor_id: int,
    row_ids_padded: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Read target anchor/mask embeddings and FP8-quantized shortlisted lm_head rows lazily."""
    weight_map = load_checkpoint_weight_map(target_root)
    embed_key = EMBED_TOKENS_TENSOR if EMBED_TOKENS_TENSOR in weight_map else _ALT_EMBED_TENSOR
    if embed_key not in weight_map:
        raise GoldenError(f"target checkpoint missing embed_tokens ({EMBED_TOKENS_TENSOR} or {_ALT_EMBED_TENSOR})")
    if _QWEN4_LM_HEAD_TENSOR not in weight_map:
        raise GoldenError(f"target checkpoint missing '{_QWEN4_LM_HEAD_TENSOR}'")

    with safe_open(str(weight_map[embed_key]), framework="numpy") as reader:
        es = reader.get_slice(embed_key)
        e_shape = tuple(int(d) for d in es.get_shape())
        if e_shape != (cfg.vocab_size, cfg.hidden_size):
            raise GoldenError(f"target embed_tokens shape {e_shape} != expected {(cfg.vocab_size, cfg.hidden_size)}")
        anchor_emb = np.ascontiguousarray(es[anchor_id : anchor_id + 1, :][0], dtype=ml_dtypes.bfloat16)
        mask_emb = np.ascontiguousarray(es[cfg.mask_token_id : cfg.mask_token_id + 1, :][0], dtype=ml_dtypes.bfloat16)

    valid_ids = row_ids_padded[row_ids_padded >= 0]
    with safe_open(str(weight_map[_QWEN4_LM_HEAD_TENSOR]), framework="numpy") as reader:
        ls = reader.get_slice(_QWEN4_LM_HEAD_TENSOR)
        l_shape = tuple(int(d) for d in ls.get_shape())
        if l_shape != (cfg.vocab_size, cfg.hidden_size):
            raise GoldenError(f"target lm_head shape {l_shape} != expected {(cfg.vocab_size, cfg.hidden_size)}")
        amax_f32 = np.float32(0.0)
        for v0 in range(0, cfg.vocab_size, _LM_HEAD_CHUNK_ROWS):
            v1 = min(v0 + _LM_HEAD_CHUNK_ROWS, cfg.vocab_size)
            chunk = ls[v0:v1, :].astype(np.float32)
            if not bool(np.isfinite(chunk).all()):
                raise GoldenError("target lm_head contains non-finite values")
            chunk_max = np.float32(np.max(np.abs(chunk)))
            amax_f32 = max(amax_f32, chunk_max)
        scale_f32 = (
            np.float32(1.0)
            if amax_f32 <= np.float32(0.0)
            else np.float32(np.divide(amax_f32, np.float32(E4M3_MAX_FINITE), dtype=np.float32))
        )
        scale_inv = float(scale_f32)

        shortlist_dequant = np.empty((valid_ids.size, cfg.hidden_size), dtype=np.float64)
        for out_idx, tok_id in enumerate(valid_ids.tolist()):
            row_f32 = ls[tok_id : tok_id + 1, :].astype(np.float32)
            codes = f32_to_e4m3_rn_satfinite(np.divide(row_f32, scale_f32, dtype=np.float32))
            shortlist_dequant[out_idx] = _E4M3_LUT_F64[codes[0]] * scale_inv

    return anchor_emb, mask_emb, shortlist_dequant, scale_inv


def _run_real_checkpoint_forward(
    drafter_root: Path,
    target_root: Path,
    vocab_shortlist_path: Path | None,
    seed: int,
    temperature: float,
) -> tuple[DFlash2Config, dict[str, np.ndarray]]:
    if not math.isfinite(temperature) or temperature < 0.0:
        raise GoldenError(f"temperature must be finite and >= 0, got {temperature!r}")
    philox_seed = seed & 0x7FFFFFFF
    cfg = parse_dflash2_config(drafter_root)
    validate_qwen4_dflash2_config(cfg)
    row_ids_padded = _load_padded_shortlist_rows(
        vocab_shortlist_path,
        vocab_size=cfg.vocab_size,
        min_size=cfg.selector_top_k,
    )
    weights = load_dflash2_weights(drafter_root, cfg)

    rng = np.random.default_rng(seed)
    ctx_len = cfg.block_size
    commit_taps = to_bf16(rng.normal(0.0, 0.5, size=(len(cfg.target_layer_ids), ctx_len, cfg.hidden_size)))
    commit_positions = np.arange(ctx_len, dtype=np.int32)
    anchor_id = int(row_ids_padded[0])
    pos0 = ctx_len
    min_pos = 0

    anchor_emb, mask_emb, shortlist_dequant, lm_head_scale = _resolve_target_embed_and_lm_head(
        target_root, cfg, anchor_id, row_ids_padded
    )

    commit_res = pack_tap_commit_ref(commit_taps, weights, commit_positions, cfg)
    k_ring_cur = commit_res.k_ring.copy()
    v_ring_cur = commit_res.v_ring.copy()

    x = np.vstack(
        [
            to_f64_finite(anchor_emb, "anchor_emb")[None, :],
            np.repeat(to_f64_finite(mask_emb, "mask_emb")[None, :], cfg.block_size - 1, axis=0),
        ]
    )
    block_positions = np.arange(pos0, pos0 + cfg.block_size, dtype=np.int64)

    layer0_pre_conv = np.empty_like(x)
    layer0_attn_out = np.empty_like(x)
    layer0_post_attn = np.empty_like(x)
    layer0_mlp_out = np.empty_like(x)
    for layer_idx, layer in enumerate(weights.layers):
        x, pre_conv, attn_out, post_attn, mlp_out = _run_dflash2_layer(
            x,
            layer,
            k_ring_cur[layer_idx],
            v_ring_cur[layer_idx],
            block_positions=block_positions,
            pos0=pos0,
            min_pos=min_pos,
            cfg=cfg,
        )
        if layer_idx == 0:
            layer0_pre_conv, layer0_attn_out, layer0_post_attn, layer0_mlp_out = pre_conv, attn_out, post_attn, mlp_out

    final_norm = rmsnorm_ref(x[1:], weights.norm_w, cfg.rms_norm_eps)
    valid_ids = row_ids_padded[row_ids_padded >= 0]
    logits = np.ascontiguousarray(final_norm @ shortlist_dequant.T, dtype=np.float64)
    head_topk_ids = np.empty((cfg.num_draft_tokens, cfg.selector_top_k), dtype=np.int32)
    head_topk_logits = np.empty((cfg.num_draft_tokens, cfg.selector_top_k), dtype=np.float64)
    for row_idx in range(cfg.num_draft_tokens):
        order = np.lexsort((valid_ids, -logits[row_idx]))[: cfg.selector_top_k]
        head_topk_ids[row_idx] = valid_ids[order]
        head_topk_logits[row_idx] = logits[row_idx, order]

    selector_h = np.ascontiguousarray(
        final_norm @ to_f64_finite(weights.selector_hidden_proj_w, "selector_hidden_proj").T,
        dtype=np.float64,
    )
    sel = candidate_path_ref(
        head_topk_ids,
        head_topk_logits,
        selector_h,
        weights.selector_pred_cb,
        weights.selector_succ_cb,
        anchor_id,
        temperature=temperature,
        seed=philox_seed,
        pos0=pos0,
    )

    res = DFlash2ForwardBlockResult(
        ctx_hidden=commit_res.ctx_hidden,
        layer0_pre_conv=layer0_pre_conv,
        layer0_attn_out=layer0_attn_out,
        layer0_post_attn=layer0_post_attn,
        layer0_mlp_out=layer0_mlp_out,
        final_norm=final_norm,
        head_topk_ids=head_topk_ids,
        head_topk_logits=head_topk_logits,
        selector_h=selector_h,
        selected_tokens=sel.selected_tokens,
        selected_q_ids=sel.selected_q_ids,
        selected_q_probs=sel.selected_q_probs,
        selected_conf=sel.selected_conf,
        k_ring=k_ring_cur,
        v_ring=v_ring_cur,
    )
    tensors: dict[str, np.ndarray] = {
        "meta.temperature_f32": np.array([temperature], dtype=np.float32),
        "meta.seed_i32": np.array([philox_seed], dtype=np.int32),
        "inputs.commit_taps_bf16": commit_taps,
        "inputs.commit_positions_i32": commit_positions,
        "inputs.anchor_id_i32": np.array([anchor_id], dtype=np.int32),
        "inputs.pos0_i32": np.array([pos0], dtype=np.int32),
        "inputs.min_pos_i32": np.array([min_pos], dtype=np.int32),
        "inputs.row_ids_padded_i32": row_ids_padded,
        "inputs.lm_head_scale_inv_f32": np.array([lm_head_scale], dtype=np.float32),
    }
    tensors.update(_pack_stage_tensors("trace", res))
    return cfg, tensors


def _load_padded_shortlist_rows(
    shortlist_path: Path | None,
    *,
    vocab_size: int = QWEN4_DFLASH2_VOCAB_SIZE,
    min_size: int = QWEN4_DFLASH2_SELECTOR_TOP_K,
) -> np.ndarray:
    if shortlist_path is None:
        ids = validate_shortlist_ids(
            range(min(DFLASH2_SHORTLIST_BASE_SIZE, vocab_size)),
            vocab_size=vocab_size,
            min_size=min_size,
        )
    else:
        resolved = shortlist_path.resolve()
        if not resolved.is_file():
            raise GoldenError(f"missing shortlist text file: {resolved}")
        ids, _ = parse_shortlist_text(
            resolved.read_text(encoding="utf-8"),
            vocab_size=vocab_size,
            min_size=min_size,
        )
    if len(ids) > DFLASH2_SHORTLIST_PADDED_ROWS:
        raise GoldenError(f"shortlist count {len(ids)} exceeds padded capacity {DFLASH2_SHORTLIST_PADDED_ROWS}")
    padded = np.full((DFLASH2_SHORTLIST_PADDED_ROWS,), -1, dtype=np.int32)
    padded[: len(ids)] = np.asarray(ids, dtype=np.int32)
    return padded


def capture_dflash2_trace_package(  # noqa: PLR0913
    output_dir: Path,
    *,
    drafter_dir: Path | None = None,
    target_dir: Path | None = None,
    synthetic_fixture: bool = False,
    vocab_shortlist_path: Path | None = None,
    seed: int = DEFAULT_DFLASH2_SEED,
    repo_id: str = "",
    revision: str = "",
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Write a verified warp-golden DFlash 2 package (synthetic tiny fixture or real checkpoint)."""
    if synthetic_fixture:
        tensors = _capture_synthetic_dflash2_tensors(seed, temperature)
        return write_package(
            output_dir,
            tensors,
            repo_id=repo_id or DEFAULT_DFLASH2_SYNTH_REPO_ID,
            revision=revision or DEFAULT_DFLASH2_REVISION,
        )

    drafter_root = (
        drafter_dir.resolve() if drafter_dir is not None else resolve_hf_cache_snapshot(DFLASH2_HF_CACHE_MODEL_DIR)
    )
    target_root = target_dir.resolve() if target_dir is not None else resolve_default_qwen4_35b_snapshot()
    _, tensors = _run_real_checkpoint_forward(drafter_root, target_root, vocab_shortlist_path, seed, temperature)
    return write_package(
        output_dir,
        tensors,
        repo_id=repo_id or DEFAULT_DFLASH2_REPO_ID,
        revision=revision or _default_revision_from_path(drafter_root),
    )
