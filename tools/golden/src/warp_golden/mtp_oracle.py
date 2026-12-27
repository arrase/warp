"""Clean-room Gemma 4 FROZEN_KV_MTP assistant oracle capture (12B + 26B)."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import ml_dtypes
import numpy as np
from safetensors import SafetensorError, safe_open

from warp_golden.activations import (
    MATRIX_NDIM,
    Gemma4TextConfig,
    SharedKvState,
    _default_revision,
    _gelu_pytorch_tanh,
    _open_shard,
    _open_shard_pt,
    _read_embed_rows,
    _require_cuda_torch,
    _resolve_token_ids,
    _rms_norm,
    _rms_norm_cuda,
    _ShardReader,
    _validate_device,
    apply_logit_softcap_f32,
    eval_lm_head_rows_streaming,
    load_gemma4_weight_map,
    parse_gemma4_text_config,
    run_gemma4_target_forward,
)
from warp_golden.package import (
    ALLOWED_FLOAT_DTYPES,
    CONFIG_FILENAME,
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

DEFAULT_MTP_DRAFT_STEPS = 7
ASSISTANT_MODEL_TYPES = frozenset({"gemma4_assistant", "gemma4_unified_assistant"})
ASSISTANT_PRE_PROJ_TENSOR = "pre_projection.weight"
ASSISTANT_POST_PROJ_TENSOR = "post_projection.weight"
ASSISTANT_EMBED_TENSOR = "model.embed_tokens.weight"
ASSISTANT_FINAL_NORM_TENSOR = "model.norm.weight"
ASSISTANT_LAYER_SUFFIXES = (
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.o_proj.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "post_feedforward_layernorm.weight",
    "layer_scalar",
)


@dataclass(frozen=True, slots=True)
class Gemma4AssistantConfig:
    """Validated Gemma 4 FROZEN_KV_MTP assistant configuration."""

    model_type: str
    backbone_hidden_size: int
    use_ordered_embeddings: bool
    text_config: Gemma4TextConfig


@dataclass(frozen=True, slots=True)
class _AssistantLayerSpec:
    layer_idx: int
    is_full: bool
    head_dim: int
    num_kv_heads: int
    rope_theta: float
    partial_rotary_factor: float
    sliding_window: int | None


@dataclass(frozen=True, slots=True)
class _MtpRolloutPlan:
    target_cfg: Gemma4TextConfig
    target_weight_map: dict[str, Path]
    assistant_cfg: Gemma4AssistantConfig
    assistant_weight_map: dict[str, Path]
    layer_specs: tuple[_AssistantLayerSpec, ...]
    shared_kv: SharedKvState
    target_x_norm_bf16: np.ndarray
    anchor_token_id: int
    draft_pos: int
    num_draft_steps: int


@dataclass(frozen=True, slots=True)
class _MtpRolloutBuffers:
    step_input_tokens: np.ndarray
    draft_tokens: np.ndarray
    draft_top1_logits: np.ndarray
    draft_logits: np.ndarray
    stage_tensors: dict[str, np.ndarray]


def parse_gemma4_assistant_config(assistant_root: Path) -> Gemma4AssistantConfig:
    """Parse and validate a Gemma 4 assistant config.json."""
    raw = load_json_object(assistant_root / CONFIG_FILENAME, "assistant config")
    model_type = raw.get("model_type")
    if not isinstance(model_type, str) or model_type not in ASSISTANT_MODEL_TYPES:
        raise GoldenError(
            f"unsupported assistant model_type {model_type!r}: expected one of {sorted(ASSISTANT_MODEL_TYPES)}"
        )
    backbone_hidden = raw.get("backbone_hidden_size")
    if type(backbone_hidden) is not int or backbone_hidden <= 0:
        raise GoldenError(f"{CONFIG_FILENAME} 'backbone_hidden_size' must be a positive integer")
    use_ordered = raw.get("use_ordered_embeddings", False)
    if not isinstance(use_ordered, bool):
        raise GoldenError(f"{CONFIG_FILENAME} 'use_ordered_embeddings' must be a boolean")
    if use_ordered:
        raise GoldenError("use_ordered_embeddings=True (masked centroid embedder) is not supported")

    text_cfg = parse_gemma4_text_config(assistant_root)
    if text_cfg.enable_moe_block:
        raise GoldenError("Gemma 4 assistant must have enable_moe_block=False")
    if len(text_cfg.layer_types) != text_cfg.num_hidden_layers:
        raise GoldenError("Gemma 4 assistant config must declare explicit layer_types for all layers")
    for kind in text_cfg.layer_types:
        if kind not in ("sliding_attention", "full_attention"):
            raise GoldenError(f"unsupported assistant layer_type {kind!r}")

    return Gemma4AssistantConfig(
        model_type=model_type,
        backbone_hidden_size=backbone_hidden,
        use_ordered_embeddings=use_ordered,
        text_config=text_cfg,
    )


def _validate_target_assistant_compatibility(
    target_cfg: Gemma4TextConfig,
    assistant_cfg: Gemma4AssistantConfig,
) -> tuple[_AssistantLayerSpec, ...]:
    at = assistant_cfg.text_config
    if assistant_cfg.backbone_hidden_size != target_cfg.hidden_size:
        raise GoldenError(
            f"assistant backbone_hidden_size ({assistant_cfg.backbone_hidden_size}) != "
            f"target hidden_size ({target_cfg.hidden_size})"
        )
    checks = (
        ("vocab_size", at.vocab_size, target_cfg.vocab_size),
        ("head_dim", at.head_dim, target_cfg.head_dim),
        ("global_head_dim", at.global_head_dim, target_cfg.global_head_dim),
        ("num_key_value_heads", at.num_key_value_heads, target_cfg.num_key_value_heads),
        ("num_global_key_value_heads", at.num_global_key_value_heads, target_cfg.num_global_key_value_heads),
        ("sliding_window", at.sliding_window, target_cfg.sliding_window),
    )
    for field_name, a_val, t_val in checks:
        if a_val != t_val:
            raise GoldenError(f"assistant {field_name} ({a_val}) != target {field_name} ({t_val})")

    specs: list[_AssistantLayerSpec] = []
    for layer_idx, kind in enumerate(at.layer_types):
        is_full = kind == "full_attention"
        if is_full:
            specs.append(
                _AssistantLayerSpec(
                    layer_idx=layer_idx,
                    is_full=True,
                    head_dim=at.global_head_dim,
                    num_kv_heads=at.num_global_key_value_heads,
                    rope_theta=at.full_rope_theta,
                    partial_rotary_factor=at.full_partial_rotary_factor,
                    sliding_window=None,
                )
            )
        else:
            specs.append(
                _AssistantLayerSpec(
                    layer_idx=layer_idx,
                    is_full=False,
                    head_dim=at.head_dim,
                    num_kv_heads=at.num_key_value_heads,
                    rope_theta=at.sliding_rope_theta,
                    partial_rotary_factor=at.sliding_partial_rotary_factor,
                    sliding_window=at.sliding_window,
                )
            )
    return tuple(specs)


def _validate_assistant_weights(
    assistant_cfg: Gemma4AssistantConfig,
    weight_map: dict[str, Path],
) -> None:
    required = [
        ASSISTANT_PRE_PROJ_TENSOR,
        ASSISTANT_POST_PROJ_TENSOR,
        ASSISTANT_EMBED_TENSOR,
        ASSISTANT_FINAL_NORM_TENSOR,
    ]
    for layer_idx in range(assistant_cfg.text_config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}."
        required.extend(f"{prefix}{suffix}" for suffix in ASSISTANT_LAYER_SUFFIXES)
    for name in required:
        if name not in weight_map:
            raise GoldenError(f"missing required assistant tensor: '{name}'")


def _apply_rope_single_pos_numpy(
    q: np.ndarray,
    position: int,
    *,
    rope_theta: float,
    partial_rotary_factor: float,
) -> np.ndarray:
    """Apply Gemma 4 (proportional) RoPE to a single-token query [n_head, head_dim]."""
    _, head_dim = q.shape
    half_dim = head_dim // 2
    rot_pairs = round(half_dim * partial_rotary_factor)
    if rot_pairs <= 0:
        return q
    freq_idx = np.arange(rot_pairs, dtype=np.float64)
    inv_freq = rope_theta ** (-2.0 * freq_idx / float(head_dim))
    angles = float(position) * inv_freq
    cos = np.cos(angles).astype(np.float32)[None, :]
    sin = np.sin(angles).astype(np.float32)[None, :]

    out = q.astype(np.float32, copy=True)
    x1 = out[:, :rot_pairs].copy()
    x2 = out[:, half_dim : half_dim + rot_pairs].copy()
    out[:, :rot_pairs] = x1 * cos - x2 * sin
    out[:, half_dim : half_dim + rot_pairs] = x2 * cos + x1 * sin
    return out


def _cross_attention_single_numpy(
    q: np.ndarray,
    k_kv: np.ndarray,
    v_kv: np.ndarray,
    *,
    position: int,
    sliding_window: int | None,
) -> np.ndarray:
    """Attend single query [n_head, hd] to frozen target KV [n_kv, kv_len, hd] with scale=1.0."""
    num_heads, head_dim = q.shape
    num_kv_heads, kv_len, _ = k_kv.shape
    group_size = num_heads // num_kv_heads
    k_start = 0 if sliding_window is None else max(0, position - sliding_window + 1)
    k_end = min(position + 1, kv_len)

    k_slice = np.repeat(k_kv[:, k_start:k_end, :].astype(np.float32), group_size, axis=0)
    v_slice = np.repeat(v_kv[:, k_start:k_end, :].astype(np.float32), group_size, axis=0)

    scores = np.einsum("hd,hld->hl", q.astype(np.float32), k_slice)
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    ctx = np.einsum("hl,hld->hd", probs, v_slice)
    return np.asarray(ctx.reshape(1, num_heads * head_dim), dtype=np.float32)


def _read_assistant_tensor_numpy(
    readers: dict[Path, _ShardReader],
    weight_map: dict[str, Path],
    name: str,
) -> np.ndarray:
    reader = readers[weight_map[name]]
    tensor_slice = reader.get_slice(name)
    dtype_name = tensor_slice.get_dtype()
    if dtype_name not in ALLOWED_FLOAT_DTYPES:
        raise GoldenError(f"unsupported dtype '{dtype_name}' for assistant tensor '{name}'")
    return np.asarray(reader.get_tensor(name))


def _load_assistant_body_numpy(
    assistant_cfg: Gemma4AssistantConfig,
    weight_map: dict[str, Path],
) -> dict[str, np.ndarray]:
    body_names = [ASSISTANT_PRE_PROJ_TENSOR, ASSISTANT_POST_PROJ_TENSOR, ASSISTANT_FINAL_NORM_TENSOR]
    for layer_idx in range(assistant_cfg.text_config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}."
        body_names.extend(f"{prefix}{suffix}" for suffix in ASSISTANT_LAYER_SUFFIXES)

    shards = dict.fromkeys(weight_map[name] for name in body_names)
    with contextlib.ExitStack() as stack:
        readers = {shard: _open_shard(stack, shard) for shard in shards}
        return {name: _read_assistant_tensor_numpy(readers, weight_map, name) for name in body_names}


def _linear_f32_numpy(x_bf16: np.ndarray, weight: np.ndarray, name: str) -> np.ndarray:
    if weight.ndim != MATRIX_NDIM or weight.shape[1] != x_bf16.shape[1]:
        raise GoldenError(
            f"assistant tensor '{name}' shape {list(weight.shape)} incompatible with width {x_bf16.shape[1]}"
        )
    return np.asarray(np.matmul(x_bf16.astype(np.float32), weight.astype(np.float32).T), dtype=np.float32)


def _run_assistant_layer_numpy(
    x: np.ndarray,
    spec: _AssistantLayerSpec,
    plan: _MtpRolloutPlan,
    weights: dict[str, np.ndarray],
) -> np.ndarray:
    at = plan.assistant_cfg.text_config
    prefix = f"model.layers.{spec.layer_idx}."
    xn_bf16 = _rms_norm(x, weights[f"{prefix}input_layernorm.weight"], at.rms_norm_eps).astype(ml_dtypes.bfloat16)
    q_proj = _linear_f32_numpy(xn_bf16, weights[f"{prefix}self_attn.q_proj.weight"], f"{prefix}self_attn.q_proj.weight")
    expected_q = at.num_attention_heads * spec.head_dim
    if q_proj.shape[1] != expected_q:
        raise GoldenError(f"assistant q_proj width {q_proj.shape[1]} != {expected_q}")
    q = _rms_norm(
        q_proj.reshape(at.num_attention_heads, spec.head_dim),
        weights[f"{prefix}self_attn.q_norm.weight"],
        at.rms_norm_eps,
    )
    q = _apply_rope_single_pos_numpy(
        q,
        plan.draft_pos,
        rope_theta=spec.rope_theta,
        partial_rotary_factor=spec.partial_rotary_factor,
    )
    kv = plan.shared_kv
    k_kv, v_kv = (kv.full_k, kv.full_v) if spec.is_full else (kv.swa_k, kv.swa_v)
    ctx_bf16 = _cross_attention_single_numpy(
        q,
        k_kv,
        v_kv,
        position=plan.draft_pos,
        sliding_window=spec.sliding_window,
    ).astype(ml_dtypes.bfloat16)
    o_out = _linear_f32_numpy(ctx_bf16, weights[f"{prefix}self_attn.o_proj.weight"], f"{prefix}self_attn.o_proj.weight")
    post_attn_w = weights[f"{prefix}post_attention_layernorm.weight"]
    x = np.asarray(x + _rms_norm(o_out, post_attn_w, at.rms_norm_eps), dtype=np.float32)

    pre_ffw_w = weights[f"{prefix}pre_feedforward_layernorm.weight"]
    xn2_bf16 = _rms_norm(x, pre_ffw_w, at.rms_norm_eps).astype(ml_dtypes.bfloat16)
    gate = _linear_f32_numpy(xn2_bf16, weights[f"{prefix}mlp.gate_proj.weight"], f"{prefix}mlp.gate_proj.weight")
    up = _linear_f32_numpy(xn2_bf16, weights[f"{prefix}mlp.up_proj.weight"], f"{prefix}mlp.up_proj.weight")
    down_in_bf16 = (_gelu_pytorch_tanh(gate) * up).astype(ml_dtypes.bfloat16)
    down = _linear_f32_numpy(down_in_bf16, weights[f"{prefix}mlp.down_proj.weight"], f"{prefix}mlp.down_proj.weight")

    scalar_arr = weights[f"{prefix}layer_scalar"].astype(np.float32)
    if scalar_arr.size != 1:
        raise GoldenError(f"assistant tensor '{prefix}layer_scalar' must have 1 element")
    layer_scalar = np.float32(scalar_arr.reshape(()).item())
    post_ffw_w = weights[f"{prefix}post_feedforward_layernorm.weight"]
    return np.asarray((x + _rms_norm(down, post_ffw_w, at.rms_norm_eps)) * layer_scalar, dtype=np.float32)


def _rollout_assistant_cpu(plan: _MtpRolloutPlan) -> _MtpRolloutBuffers:
    at = plan.assistant_cfg.text_config
    weights = _load_assistant_body_numpy(plan.assistant_cfg, plan.assistant_weight_map)
    target_embed_scale = float(ml_dtypes.bfloat16(math.sqrt(plan.target_cfg.hidden_size)))

    step_input_tokens = np.empty(plan.num_draft_steps, dtype=np.int32)
    draft_tokens = np.empty(plan.num_draft_steps, dtype=np.int32)
    draft_top1_logits = np.empty(plan.num_draft_steps, dtype=np.float32)
    draft_logits = np.empty((plan.num_draft_steps, at.vocab_size), dtype=np.float32)
    stage_tensors: dict[str, np.ndarray] = {}

    cur_tok = plan.anchor_token_id
    cur_hidden_bf16 = plan.target_x_norm_bf16

    for step in range(plan.num_draft_steps):
        step_input_tokens[step] = cur_tok
        raw_emb = _read_embed_rows(plan.target_weight_map, (cur_tok,), plan.target_cfg.hidden_size)
        tok_emb_bf16 = (raw_emb.astype(np.float32) * np.float32(target_embed_scale)).astype(ml_dtypes.bfloat16)
        concat_bf16 = np.concatenate((tok_emb_bf16, cur_hidden_bf16), axis=-1)

        x = _linear_f32_numpy(concat_bf16, weights[ASSISTANT_PRE_PROJ_TENSOR], ASSISTANT_PRE_PROJ_TENSOR)
        stage_tensors[f"steps.{step}.pre_proj_out"] = x.copy()

        for spec in plan.layer_specs:
            x = _run_assistant_layer_numpy(x, spec, plan, weights)
            stage_tensors[f"steps.{step}.layers.{spec.layer_idx}.out"] = x.copy()

        fn_bf16 = _rms_norm(x, weights[ASSISTANT_FINAL_NORM_TENSOR], at.rms_norm_eps).astype(ml_dtypes.bfloat16)
        stage_tensors[f"steps.{step}.final_norm_out"] = fn_bf16.astype(np.float32)

        post_proj = _linear_f32_numpy(fn_bf16, weights[ASSISTANT_POST_PROJ_TENSOR], ASSISTANT_POST_PROJ_TENSOR)
        stage_tensors[f"steps.{step}.post_proj_out"] = post_proj.copy()

        step_logits = eval_lm_head_rows_streaming(
            plan.assistant_weight_map,
            ASSISTANT_EMBED_TENSOR,
            fn_bf16,
            softcap=at.final_logit_softcapping,
            device="cpu",
        )
        draft_logits[step] = step_logits[0]
        next_tok = int(np.argmax(step_logits[0]))
        draft_tokens[step] = next_tok
        draft_top1_logits[step] = float(step_logits[0, next_tok])

        cur_tok = next_tok
        cur_hidden_bf16 = post_proj.astype(ml_dtypes.bfloat16)

    return _MtpRolloutBuffers(
        step_input_tokens=step_input_tokens,
        draft_tokens=draft_tokens,
        draft_top1_logits=draft_top1_logits,
        draft_logits=draft_logits,
        stage_tensors=stage_tensors,
    )


def _apply_rope_single_pos_cuda(
    q: torch.Tensor,
    position: int,
    *,
    rope_theta: float,
    partial_rotary_factor: float,
) -> torch.Tensor:
    _, head_dim = q.shape
    half_dim = head_dim // 2
    rot_pairs = round(half_dim * partial_rotary_factor)
    if rot_pairs <= 0:
        return q
    freq_idx = _TORCH.arange(rot_pairs, device=q.device, dtype=_TORCH.float64)
    inv_freq = rope_theta ** (-2.0 * freq_idx / float(head_dim))
    angles = float(position) * inv_freq
    cos = _TORCH.cos(angles).float()[None, :]
    sin = _TORCH.sin(angles).float()[None, :]

    out = q.clone()
    x1 = out[:, :rot_pairs].clone()
    x2 = out[:, half_dim : half_dim + rot_pairs].clone()
    out[:, :rot_pairs] = x1 * cos - x2 * sin
    out[:, half_dim : half_dim + rot_pairs] = x2 * cos + x1 * sin
    return out


def _cross_attention_single_cuda(
    q: torch.Tensor,
    k_kv: torch.Tensor,
    v_kv: torch.Tensor,
    *,
    position: int,
    sliding_window: int | None,
) -> torch.Tensor:
    num_heads, head_dim = q.shape
    num_kv_heads, kv_len, _ = k_kv.shape
    group_size = num_heads // num_kv_heads
    k_start = 0 if sliding_window is None else max(0, position - sliding_window + 1)
    k_end = min(position + 1, kv_len)

    k_slice = k_kv[:, k_start:k_end, :].repeat_interleave(group_size, dim=0)
    v_slice = v_kv[:, k_start:k_end, :].repeat_interleave(group_size, dim=0)

    scores = _TORCH.einsum("hd,hld->hl", q, k_slice)
    probs = _TORCH.softmax(scores, dim=-1)
    ctx: torch.Tensor = _TORCH.einsum("hl,hld->hd", probs, v_slice)
    return ctx.reshape(1, num_heads * head_dim)


def _load_assistant_all_cuda(
    assistant_cfg: Gemma4AssistantConfig,
    weight_map: dict[str, Path],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    names = [
        ASSISTANT_PRE_PROJ_TENSOR,
        ASSISTANT_POST_PROJ_TENSOR,
        ASSISTANT_FINAL_NORM_TENSOR,
        ASSISTANT_EMBED_TENSOR,
    ]
    for layer_idx in range(assistant_cfg.text_config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}."
        names.extend(f"{prefix}{suffix}" for suffix in ASSISTANT_LAYER_SUFFIXES)

    shards = dict.fromkeys(weight_map[name] for name in names)
    with contextlib.ExitStack() as stack:
        readers = {shard: _open_shard_pt(stack, shard) for shard in shards}
        loaded: dict[str, torch.Tensor] = {}
        for name in names:
            reader = readers[weight_map[name]]
            dtype_name = reader.get_slice(name).get_dtype()
            if dtype_name not in ALLOWED_FLOAT_DTYPES:
                raise GoldenError(f"unsupported dtype '{dtype_name}' for assistant tensor '{name}'")
            loaded[name] = reader.get_tensor(name).to(device)
        return loaded


def _run_assistant_layer_cuda(
    x: torch.Tensor,
    spec: _AssistantLayerSpec,
    plan: _MtpRolloutPlan,
    weights: dict[str, torch.Tensor],
    kv_pair: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    at = plan.assistant_cfg.text_config
    prefix = f"model.layers.{spec.layer_idx}."
    xn = _rms_norm_cuda(x, weights[f"{prefix}input_layernorm.weight"], at.rms_norm_eps)
    xn = xn.to(_TORCH.bfloat16).float()
    q_proj = _TORCH.nn.functional.linear(xn, weights[f"{prefix}self_attn.q_proj.weight"].float())
    q = _rms_norm_cuda(
        q_proj.view(at.num_attention_heads, spec.head_dim),
        weights[f"{prefix}self_attn.q_norm.weight"],
        at.rms_norm_eps,
    )
    q = _apply_rope_single_pos_cuda(
        q,
        plan.draft_pos,
        rope_theta=spec.rope_theta,
        partial_rotary_factor=spec.partial_rotary_factor,
    )
    ctx = (
        _cross_attention_single_cuda(
            q,
            kv_pair[0],
            kv_pair[1],
            position=plan.draft_pos,
            sliding_window=spec.sliding_window,
        )
        .to(_TORCH.bfloat16)
        .float()
    )
    o_out = _TORCH.nn.functional.linear(ctx, weights[f"{prefix}self_attn.o_proj.weight"].float())
    x = x + _rms_norm_cuda(o_out, weights[f"{prefix}post_attention_layernorm.weight"], at.rms_norm_eps)

    xn2 = _rms_norm_cuda(x, weights[f"{prefix}pre_feedforward_layernorm.weight"], at.rms_norm_eps)
    xn2 = xn2.to(_TORCH.bfloat16).float()
    gate = _TORCH.nn.functional.linear(xn2, weights[f"{prefix}mlp.gate_proj.weight"].float())
    up = _TORCH.nn.functional.linear(xn2, weights[f"{prefix}mlp.up_proj.weight"].float())
    down_in = (_TORCH.nn.functional.gelu(gate, approximate="tanh") * up).to(_TORCH.bfloat16).float()
    down = _TORCH.nn.functional.linear(down_in, weights[f"{prefix}mlp.down_proj.weight"].float())
    layer_scalar = weights[f"{prefix}layer_scalar"].float().reshape(())
    post_ffw_w = weights[f"{prefix}post_feedforward_layernorm.weight"]
    return (x + _rms_norm_cuda(down, post_ffw_w, at.rms_norm_eps)) * layer_scalar


def _rollout_assistant_cuda(plan: _MtpRolloutPlan) -> _MtpRolloutBuffers:
    _require_cuda_torch()
    device = _TORCH.device("cuda")
    at = plan.assistant_cfg.text_config
    prev_tf32 = bool(_TORCH.backends.cuda.matmul.allow_tf32)
    _TORCH.backends.cuda.matmul.allow_tf32 = False

    step_input_tokens = np.empty(plan.num_draft_steps, dtype=np.int32)
    draft_tokens = np.empty(plan.num_draft_steps, dtype=np.int32)
    draft_top1_logits = np.empty(plan.num_draft_steps, dtype=np.float32)
    draft_logits = np.empty((plan.num_draft_steps, at.vocab_size), dtype=np.float32)
    stage_tensors: dict[str, np.ndarray] = {}

    try:
        with _TORCH.inference_mode():
            weights = _load_assistant_all_cuda(plan.assistant_cfg, plan.assistant_weight_map, device)
            swa_kv: tuple[torch.Tensor, torch.Tensor] = (
                _TORCH.from_numpy(plan.shared_kv.swa_k.astype(np.float32)).to(device),
                _TORCH.from_numpy(plan.shared_kv.swa_v.astype(np.float32)).to(device),
            )
            full_kv: tuple[torch.Tensor, torch.Tensor] = (
                _TORCH.from_numpy(plan.shared_kv.full_k.astype(np.float32)).to(device),
                _TORCH.from_numpy(plan.shared_kv.full_v.astype(np.float32)).to(device),
            )
            lm_head_w = weights[ASSISTANT_EMBED_TENSOR]
            target_embed_scale = float(ml_dtypes.bfloat16(math.sqrt(plan.target_cfg.hidden_size)))

            cur_tok = plan.anchor_token_id
            cur_hidden: torch.Tensor = _TORCH.from_numpy(plan.target_x_norm_bf16.astype(np.float32)).to(device)

            for step in range(plan.num_draft_steps):
                step_input_tokens[step] = cur_tok
                raw_emb = _read_embed_rows(plan.target_weight_map, (cur_tok,), plan.target_cfg.hidden_size)
                tok_emb_bf16 = (raw_emb.astype(np.float32) * np.float32(target_embed_scale)).astype(ml_dtypes.bfloat16)
                tok_emb_t = _TORCH.from_numpy(tok_emb_bf16.astype(np.float32)).to(device)
                concat_in = _TORCH.cat((tok_emb_t, cur_hidden), dim=-1)

                x: torch.Tensor = _TORCH.nn.functional.linear(concat_in, weights[ASSISTANT_PRE_PROJ_TENSOR].float())
                stage_tensors[f"steps.{step}.pre_proj_out"] = x.cpu().numpy().astype(np.float32, copy=False)

                for spec in plan.layer_specs:
                    kv_pair = full_kv if spec.is_full else swa_kv
                    x = _run_assistant_layer_cuda(x, spec, plan, weights, kv_pair)
                    stage_tensors[f"steps.{step}.layers.{spec.layer_idx}.out"] = (
                        x.cpu().numpy().astype(np.float32, copy=False)
                    )

                fn = _rms_norm_cuda(x, weights[ASSISTANT_FINAL_NORM_TENSOR], at.rms_norm_eps)
                fn_bf16_f32 = fn.to(_TORCH.bfloat16).float()
                stage_tensors[f"steps.{step}.final_norm_out"] = fn_bf16_f32.cpu().numpy().astype(np.float32, copy=False)

                post_proj = _TORCH.nn.functional.linear(fn_bf16_f32, weights[ASSISTANT_POST_PROJ_TENSOR].float())
                stage_tensors[f"steps.{step}.post_proj_out"] = post_proj.cpu().numpy().astype(np.float32, copy=False)

                raw_logits = _TORCH.nn.functional.linear(fn_bf16_f32, lm_head_w.float())
                step_logits = apply_logit_softcap_f32(raw_logits.cpu().numpy(), at.final_logit_softcapping)
                draft_logits[step] = step_logits[0]
                next_tok = int(np.argmax(step_logits[0]))
                draft_tokens[step] = next_tok
                draft_top1_logits[step] = float(step_logits[0, next_tok])

                cur_tok = next_tok
                cur_hidden = post_proj.to(_TORCH.bfloat16).float()
    finally:
        _TORCH.backends.cuda.matmul.allow_tf32 = prev_tf32
        _TORCH.cuda.empty_cache()

    return _MtpRolloutBuffers(
        step_input_tokens=step_input_tokens,
        draft_tokens=draft_tokens,
        draft_top1_logits=draft_top1_logits,
        draft_logits=draft_logits,
        stage_tensors=stage_tensors,
    )


def _validate_assistant_safetensors(assistant_root: Path, weight_map: dict[str, Path]) -> None:
    if not assistant_root.is_dir():
        raise GoldenError(f"assistant directory does not exist: {assistant_root}")
    for shard_path in dict.fromkeys(weight_map.values()):
        if not shard_path.is_file():
            raise GoldenError(f"missing assistant safetensors shard: {shard_path}")
        try:
            with safe_open(str(shard_path), framework="numpy") as reader:
                if not reader.keys():
                    raise GoldenError(f"assistant safetensors file '{shard_path.name}' contains no tensors")
        except SafetensorError as exc:
            raise GoldenError(f"invalid assistant safetensors file '{shard_path.name}': {exc}") from exc


def capture_mtp_trace_package(  # noqa: PLR0913
    target_dir: Path,
    assistant_dir: Path,
    output_dir: Path,
    *,
    repo_id: str = "",
    revision: str = "",
    token_ids: Sequence[int] | None = None,
    num_draft_steps: int = DEFAULT_MTP_DRAFT_STEPS,
    device: str = "cpu",
) -> dict[str, Any]:
    """Capture a clean-room FROZEN_KV_MTP golden trace (target prefill + K recurrent draft steps)."""
    if type(num_draft_steps) is not int or num_draft_steps <= 0:
        raise GoldenError("num_draft_steps must be a positive integer")
    resolved_device = _validate_device(device)

    target_root = target_dir.resolve()
    assistant_root = assistant_dir.resolve()
    if not target_root.is_dir():
        raise GoldenError(f"target directory does not exist: {target_root}")
    if not assistant_root.is_dir():
        raise GoldenError(f"assistant directory does not exist: {assistant_root}")

    target_cfg = parse_gemma4_text_config(target_root)
    assistant_cfg = parse_gemma4_assistant_config(assistant_root)
    layer_specs = _validate_target_assistant_compatibility(target_cfg, assistant_cfg)

    resolved_tokens = _resolve_token_ids(target_cfg.vocab_size, token_ids)
    target_weight_map = load_gemma4_weight_map(target_root)
    assistant_weight_map = load_gemma4_weight_map(assistant_root)
    _validate_assistant_weights(assistant_cfg, assistant_weight_map)
    _validate_assistant_safetensors(assistant_root, assistant_weight_map)

    fwd = run_gemma4_target_forward(
        target_root,
        target_cfg,
        target_weight_map,
        resolved_tokens,
        selected_layers=(),
        capture_stage_traces=False,
        capture_shared_kv=True,
        device=resolved_device,
    )
    if fwd.shared_kv is None:
        raise GoldenError("target forward did not capture shared KV states")

    target_x_norm_bf16 = fwd.lm_head_in_bf16[-1:].copy()
    target_last_logits = eval_lm_head_rows_streaming(
        target_weight_map,
        "model.language_model.embed_tokens.weight",
        target_x_norm_bf16,
        softcap=target_cfg.final_logit_softcapping,
        device=resolved_device,
    )
    anchor_token_id = int(np.argmax(target_last_logits[0]))
    kv_len = len(resolved_tokens)
    draft_pos = kv_len

    plan = _MtpRolloutPlan(
        target_cfg=target_cfg,
        target_weight_map=target_weight_map,
        assistant_cfg=assistant_cfg,
        assistant_weight_map=assistant_weight_map,
        layer_specs=layer_specs,
        shared_kv=fwd.shared_kv,
        target_x_norm_bf16=target_x_norm_bf16,
        anchor_token_id=anchor_token_id,
        draft_pos=draft_pos,
        num_draft_steps=num_draft_steps,
    )
    rollout = _rollout_assistant_cuda(plan) if resolved_device == "cuda" else _rollout_assistant_cpu(plan)

    tensors: dict[str, np.ndarray] = {
        "prompt_token_ids": np.asarray(resolved_tokens, dtype=np.int32),
        "anchor_token_id": np.asarray([anchor_token_id], dtype=np.int32),
        "draft_position_id": np.asarray([draft_pos], dtype=np.int32),
        "kv_len": np.asarray([kv_len], dtype=np.int32),
        "target_x_norm": target_x_norm_bf16.astype(np.float32),
        "target_swa_k": fwd.shared_kv.swa_k,
        "target_swa_v": fwd.shared_kv.swa_v,
        "target_full_k": fwd.shared_kv.full_k,
        "target_full_v": fwd.shared_kv.full_v,
        "step_input_token_ids": rollout.step_input_tokens,
        "draft_token_ids": rollout.draft_tokens,
        "draft_top1_logits": rollout.draft_top1_logits,
        "draft_logits": rollout.draft_logits,
        **rollout.stage_tensors,
    }

    resolved_repo_id = repo_id or assistant_root.name
    resolved_revision = revision or _default_revision(assistant_root)
    return write_package(output_dir, tensors, repo_id=resolved_repo_id, revision=resolved_revision)
