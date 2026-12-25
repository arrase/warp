"""Hugging Face capture driver for perplexity-ai/pplx-decider-flash-v1.3 calibration and validation."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import ml_dtypes
import numpy as np
import torch
from safetensors.torch import load_file as load_torch_safetensors
from transformers import AutoModel, AutoTokenizer
from transformers.masking_utils import create_recurrent_attention_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    apply_rotary_pos_emb,
    causal_conv1d_fn,
)

from warp_golden.calibration import (
    CalibrationShardRecord,
    HessianAccumulator,
    finalize_calibration_package,
    write_layer_calibration_shard,
)
from warp_golden.gdn_oracle import (
    ATTN_HEAD_DIM,
    ATTN_N_HEAD,
    ATTN_N_KV,
    ATTN_ROPE_THETA,
    ATTN_ROTARY_DIM,
    GDN_HEAD_DIM,
    GDN_N_K_HEADS,
    GDN_N_V_HEADS,
    STATE_SEGMENT,
    GdnLayerConfig,
    GdnLayerWeights,
    NonPagedFa2Config,
    build_isolated_positions,
    build_isolated_prev_idx,
    gdn_gates_ref,
    gdn_layer_ref,
    nonpaged_gated_fa2_ref,
)
from warp_golden.package import (
    CONFIG_FILENAME,
    GoldenError,
    load_json_object,
    verify_package,
    write_package,
)
from warp_golden.pplx_phase12_capture import (
    CONTEXT_END,
    DECISION_CONFIG_FILENAME,
    DEFAULT_INSTRUCTIONS,
    DEFAULT_PPLX_REPO_ID,
    MARKER,
    MAX_OPTIONS,
    READOUT_SAFETENSORS_FILENAME,
    RELEASE_MANIFEST_FILENAME,
    SEPARATOR,
    SYSTEM_PROMPT,
    capture_phase12_ece_dataset,
    capture_phase12_tokenizer_golden,
)
from warp_golden.pplx_phase12_capture import EncodedPlan as _EncodedPlan
from warp_golden.pplx_phase12_capture import ProtocolEncoder as _ProtocolEncoder
from warp_golden.pplx_phase12_capture import TokenizerLike as _TokenizerLike
from warp_golden.pplx_phase12_capture import build_phase12_runner_requests as _build_phase12_runner_requests
from warp_golden.pplx_phase12_capture import default_revision as _default_revision
from warp_golden.pplx_phase12_capture import load_snapshot_protocol_meta as _load_snapshot_protocol_meta
from warp_golden.pplx_phase12_capture import single_token_id as _single_token_id
from warp_golden.quant_oracle import (
    PPLX_HIDDEN_SIZE,
    PPLX_INTERMEDIATE_SIZE,
    STUDENT_T_CLAMP,
    STUDENT_T_DF,
    STUDENT_T_ROWS,
)

__all__ = [
    "CONTEXT_END",
    "DECISION_CONFIG_FILENAME",
    "DEFAULT_INSTRUCTIONS",
    "DEFAULT_PPLX_REPO_ID",
    "MARKER",
    "MAX_OPTIONS",
    "READOUT_SAFETENSORS_FILENAME",
    "RELEASE_MANIFEST_FILENAME",
    "SEPARATOR",
    "SYSTEM_PROMPT",
    "capture_phase12_ece_dataset",
    "capture_phase12_runner_golden",
    "capture_phase12_tokenizer_golden",
    "capture_pplx_internal_package",
    "capture_pplx_packages",
    "main",
    "run_cli",
]

DEFAULT_SAMPLES = 256
DEFAULT_VAL_PROMPTS = 16
DEFAULT_BATCH_SIZE = 8
DEFAULT_LAYERS_PER_PASS = 8
DEFAULT_STUDENT_T_SEED = 20260410
REPRESENTATIVE_LAYERS: tuple[int, ...] = (0, 3, 31)

_SCENARIO_STATES: tuple[str, ...] = (
    (
        "User asks: Compare the latency tradeoffs between NVFP4 block-16 quantization "
        "and FP8 per-tensor scaling on Blackwell GPUs for 4B dense classifiers."
    ),
    (
        "Support ticket #4821: Customer reports intermittent 504 timeouts on "
        "/v1/chat/completions when streaming responses exceed 8192 output tokens behind nginx."
    ),
    (
        '{"service": "search-router", "region": "us-east-1", "p99_ms": 18.4, '
        '"cache_hit_rate": 0.91, "query": "latest federal reserve rate decision"}'
    ),
    (
        "Pull request diff summary: Refactored lock-free SPSC ring buffer to use "
        "acquire/release atomics instead of relaxed loads on head and tail indices."
    ),
    "Snippet: def parse_header(buf): return struct.unpack('<Q', buf[:8])[0] if len(buf) >= 8 else raise_invalid()",
    (
        "Research abstract: Gated Delta Networks combine linear-time recurrent state transitions "
        "with periodic full-attention layers to retain long-context recall."
    ),
    (
        "Product review: Battery lasts two full workdays and keyboard travel feels crisp, "
        "though fan noise spikes under sustained compilation workloads."
    ),
    (
        "Incident timeline: 14:02 UTC canary deployed; 14:05 UTC error budget burn alert fired; "
        "14:09 UTC traffic shifted back to previous revision."
    ),
    (
        "Medical FAQ excerpt: Routine vaccination schedules reduce severe outcomes across age groups; "
        "consult a licensed clinician for personalized guidance."
    ),
    (
        "Financial filing note: Operating margin expanded 210 basis points year over year "
        "driven by lower inference infrastructure cost per million tokens."
    ),
    (
        "Travel request: Direct morning flights from Madrid to Zurich next Tuesday "
        "with carry-on luggage only and flexible cancellation."
    ),
    (
        "SQL migration review: ALTER TABLE sessions ADD COLUMN expires_at TIMESTAMPTZ "
        "NOT NULL DEFAULT now() + interval '7 days';"
    ),
    (
        "Security advisory: Reject relative paths containing parent directory traversal "
        "segments before opening archive entries."
    ),
    (
        "Cooking question: How do I prevent risotto from turning gummy while keeping "
        "a creamy starch emulsion using Arborio rice?"
    ),
    "Academic citation check: Verify whether the quoted ablation table matches the published arXiv PDF version 2.",
    (
        "Chat transcript: User uploaded a stack trace from CUDA 13.1 compute-sanitizer memcheck "
        "reporting a 4-byte out-of-bounds read in kernel epilogue."
    ),
)

_QUESTION_TEMPLATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Route this request to the best execution tier.",
        (
            "Fast local lookup without web search",
            "Single-step web search",
            "Deep multi-step reasoning",
            "Direct code execution",
        ),
    ),
    (
        "Determine whether fresh real-time external information is required.",
        (
            "No / false: timeless knowledge or self-contained input",
            "Yes / true: requires up-to-date external facts",
        ),
    ),
    (
        "Score the technical complexity of the shared state from 0 (trivial) to 4 (expert systems).",
        (
            "0: Trivial everyday query",
            "1: Straightforward single-concept topic",
            "2: Moderate domain knowledge",
            "3: Advanced engineering",
            "4: Deep specialist analysis",
        ),
    ),
    (
        "Classify the primary content domain.",
        (
            "Systems & ML engineering",
            "Software debugging & DevOps",
            "Finance & business",
            "Science & medicine",
            "Lifestyle & general",
            "Security & compliance",
        ),
    ),
    (
        "Decide whether the state contains structured machine-readable data or code.",
        (
            "Plain prose only",
            "Mixed prose with inline technical tokens",
            "Structured JSON, SQL, or source code",
        ),
    ),
    (
        "Select the urgency and risk level for automated triage.",
        (
            "Low: informational",
            "Medium: degraded performance or review needed",
            "High: production outage or security defect",
        ),
    ),
    (
        "Evaluate whether additional clarification from the user is needed before acting.",
        ("Sufficient context to proceed", "Minor ambiguity with safe default", "Critical missing requirements"),
    ),
    (
        "Assign the expected response length profile.",
        ("Concise one-line verdict", "Short structured summary", "Detailed step-by-step walkthrough"),
    ),
)

_STATE_VARIANT_COUNT = 4
_STATE_VARIANT_CONTEXT = 1
_STATE_VARIANT_RECORD = 2


class _HookHandle(Protocol):
    def remove(self) -> None:
        """Unregister a forward pre-hook."""


_PreHookFn = Callable[[Any, tuple[torch.Tensor, ...]], None]


class _EmbedLike(Protocol):
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed input token IDs."""

    def register_forward_hook(self, hook: Callable[..., Any]) -> _HookHandle:
        """Attach a forward hook receiving inputs and output."""


class _LinearLike(Protocol):
    weight: torch.Tensor

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Apply linear projection."""

    def register_forward_pre_hook(self, hook: _PreHookFn) -> _HookHandle:
        """Attach a forward pre-hook receiving input tensors."""


class _NormLike(Protocol):
    weight: torch.Tensor

    def __call__(self, *args: torch.Tensor) -> torch.Tensor:
        """Apply normalization."""

    def register_forward_hook(self, hook: Callable[..., Any]) -> _HookHandle:
        """Attach a forward hook receiving inputs and output."""


class _Conv1dLike(Protocol):
    weight: torch.Tensor
    bias: torch.Tensor | None


class _MlpLike(Protocol):
    gate_proj: _LinearLike
    up_proj: _LinearLike
    down_proj: _LinearLike

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Apply MLP transformation."""


class _LinearAttnLike(Protocol):
    in_proj_qkv: _LinearLike
    in_proj_z: _LinearLike
    in_proj_a: _LinearLike
    in_proj_b: _LinearLike
    out_proj: _LinearLike
    conv1d: _Conv1dLike
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    norm: _NormLike
    activation: str
    forward: Callable[..., torch.Tensor]

    def register_forward_pre_hook(self, hook: Callable[..., Any], *, with_kwargs: bool = False) -> _HookHandle:
        """Attach a forward pre-hook."""


class _SelfAttnLike(Protocol):
    q_proj: _LinearLike
    k_proj: _LinearLike
    v_proj: _LinearLike
    o_proj: _LinearLike
    q_norm: _NormLike
    k_norm: _NormLike
    head_dim: int
    scaling: float

    def register_forward_pre_hook(self, hook: Callable[..., Any], *, with_kwargs: bool = False) -> _HookHandle:
        """Attach a forward pre-hook."""


class _DecoderLayerLike(Protocol):
    input_layernorm: _NormLike
    post_attention_layernorm: _NormLike
    mlp: _MlpLike
    linear_attn: _LinearAttnLike
    self_attn: _SelfAttnLike

    def register_forward_pre_hook(self, hook: Callable[..., Any], *, with_kwargs: bool = False) -> _HookHandle:
        """Attach a forward pre-hook."""

    def register_forward_hook(self, hook: Callable[..., Any]) -> _HookHandle:
        """Attach a forward hook."""


class _TextModelLike(Protocol):
    config: Any
    embed_tokens: _EmbedLike
    layers: Sequence[_DecoderLayerLike]
    norm: _NormLike

    def register_forward_pre_hook(self, hook: Callable[..., Any], *, with_kwargs: bool = False) -> _HookHandle:
        """Attach a forward pre-hook receiving kwargs."""


class _BackboneOutput(Protocol):
    last_hidden_state: torch.Tensor


class _BackboneLike(Protocol):
    language_model: _TextModelLike

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_cache: bool = False,
    ) -> _BackboneOutput:
        """Run a forward pass."""


@dataclass(frozen=True, slots=True)
class _PromptSample:
    state: str
    instructions: str
    options: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _CaptureConfig:
    input_dir: Path
    cal_output: Path
    golden_output: Path
    samples: int
    device: str
    batch_size: int
    layers_per_pass: int
    repo_id: str
    revision: str
    student_t_seed: int


def _build_prompt_samples(num_samples: int, *, offset: int = 0) -> list[_PromptSample]:
    samples: list[_PromptSample] = []
    n_states = len(_SCENARIO_STATES)
    n_questions = len(_QUESTION_TEMPLATES)
    for idx in range(offset, offset + num_samples):
        base_state = _SCENARIO_STATES[idx % n_states]
        secondary_state = _SCENARIO_STATES[(idx * 7 + 3) % n_states]
        instructions, opts = _QUESTION_TEMPLATES[(idx // n_states + idx * 3) % n_questions]
        variant = idx % _STATE_VARIANT_COUNT
        if variant == 0:
            state = base_state
        elif variant == _STATE_VARIANT_CONTEXT:
            state = f"[Context #{idx:04d}] {base_state}\nAdditional note: {secondary_state}"
        elif variant == _STATE_VARIANT_RECORD:
            state = f"Record {idx:04d} | priority={(idx % 5) + 1}\n{base_state}\nFollow-up: {secondary_state}"
        else:
            state = (
                f"{base_state}\n\nRelated excerpt ({idx:04d}):\n"
                f"{secondary_state}\nSummary checkpoint: verify constraints."
            )
        samples.append(_PromptSample(state=state, instructions=instructions, options=opts))
    return samples


def _encode_context_ids(
    tokenizer: _TokenizerLike,
    state: str,
    *,
    separator_id: int,
) -> list[int]:
    state_block = f"State:\n{state}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": state_block + CONTEXT_END},
    ]
    templated = str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    )
    cut = templated.index(CONTEXT_END)
    context_ids = [int(t) for t in tokenizer.encode(templated[:cut], add_special_tokens=False)]
    return [*context_ids, separator_id]


def _encode_question_ids(
    tokenizer: _TokenizerLike,
    codes: Sequence[str],
    instructions: str,
    options: Sequence[str],
    *,
    marker_id: int,
) -> list[int]:
    option_lines = "\n".join(f"{code}: {desc}" for code, desc in zip(codes, options, strict=False))
    question_block = f"Question:\n{instructions}\nOptions:\n{option_lines}"
    question_ids = [int(t) for t in tokenizer.encode(question_block, add_special_tokens=False)]
    return [*question_ids, marker_id]


def _encode_prompt(
    tokenizer: _TokenizerLike,
    codes: Sequence[str],
    sample: _PromptSample,
    *,
    separator_id: int,
    marker_id: int,
) -> list[int]:
    context_ids = _encode_context_ids(tokenizer, sample.state, separator_id=separator_id)
    question_ids = _encode_question_ids(tokenizer, codes, sample.instructions, sample.options, marker_id=marker_id)
    return [*context_ids, *question_ids]


def _enable_noncausal_full_attention(text_model: _TextModelLike) -> None:
    """Match pplx_decider's noncausal full-attention / causal linear-attention forward hook."""

    def mask_inputs(
        module: _TextModelLike,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        embeddings = kwargs.get("inputs_embeds")
        if embeddings is None:
            embeddings = module.embed_tokens(kwargs["input_ids"])
        padding = kwargs.get("attention_mask")
        if padding is None:
            padding = torch.ones(embeddings.shape[:2], device=embeddings.device, dtype=torch.bool)
        if isinstance(padding, dict):
            return args, kwargs
        kwargs["attention_mask"] = {
            "full_attention": padding[:, None, None, :].bool(),
            "linear_attention": create_recurrent_attention_mask(
                config=module.config,
                inputs_embeds=embeddings,
                attention_mask=padding,
            ),
        }
        return args, kwargs

    text_model.register_forward_pre_hook(mask_inputs, with_kwargs=True)


def _left_pad_batch(
    sequences: Sequence[Sequence[int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(seq) for seq in sequences)
    input_ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for row, seq in enumerate(sequences):
        start = width - len(seq)
        input_ids[row, start:] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row, start:] = 1
    return input_ids.to(device), attention_mask.to(device)


def _layer_hook_modules(layer: _DecoderLayerLike, layer_type: str) -> dict[str, _LinearLike]:
    if layer_type == "linear_attention":
        return {
            "mlp_in": layer.mlp.gate_proj,
            "down_in": layer.mlp.down_proj,
            "attn_in": layer.linear_attn.in_proj_qkv,
            "o_in": layer.linear_attn.out_proj,
        }
    if layer_type == "full_attention":
        return {
            "mlp_in": layer.mlp.gate_proj,
            "down_in": layer.mlp.down_proj,
            "attn_in": layer.self_attn.q_proj,
            "o_in": layer.self_attn.o_proj,
        }
    raise GoldenError(f"unsupported Qwen3.5 layer_type: {layer_type!r}")


def _make_hessian_pre_hook(
    target_acc: HessianAccumulator,
    active_mask: list[torch.Tensor],
) -> _PreHookFn:
    def pre_hook(_module: object, inputs: tuple[torch.Tensor, ...]) -> None:
        hidden = inputs[0].detach()
        valid = hidden[active_mask[0]].float().cpu().numpy()
        target_acc.update(valid)

    return pre_hook


def _capture_calibration_shards(  # noqa: PLR0913
    backbone: _BackboneLike,
    layer_types: Sequence[str],
    encoded_batches: Sequence[list[list[int]]],
    *,
    pad_id: int,
    device: torch.device,
    cal_output: Path,
    layers_per_pass: int,
) -> list[CalibrationShardRecord]:
    text_model = backbone.language_model
    num_layers = len(layer_types)
    shard_records: list[CalibrationShardRecord] = []
    active_mask: list[torch.Tensor] = []

    for group_start in range(0, num_layers, layers_per_pass):
        group_end = min(group_start + layers_per_pass, num_layers)
        layer_accs: dict[int, dict[str, HessianAccumulator]] = {}
        handles: list[_HookHandle] = []

        for layer_idx in range(group_start, group_end):
            modules = _layer_hook_modules(text_model.layers[layer_idx], layer_types[layer_idx])
            accs: dict[str, HessianAccumulator] = {}
            for proj_name, mod in modules.items():
                acc = HessianAccumulator(int(mod.weight.shape[1]))
                accs[proj_name] = acc
                handles.append(mod.register_forward_pre_hook(_make_hessian_pre_hook(acc, active_mask)))
            layer_accs[layer_idx] = accs

        try:
            with torch.inference_mode():
                for batch_seqs in encoded_batches:
                    input_ids, attention_mask = _left_pad_batch(batch_seqs, pad_id, device)
                    active_mask.clear()
                    active_mask.append(attention_mask.bool())
                    backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()

        shard_records.extend(
            write_layer_calibration_shard(cal_output, layer_idx, layer_accs[layer_idx])
            for layer_idx in range(group_start, group_end)
        )
        layer_accs.clear()

    return shard_records


def _torch_bf16_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    u16 = tensor.detach().to(dtype=torch.bfloat16, device="cpu").contiguous().view(torch.uint16).numpy()
    return np.ascontiguousarray(u16.view(ml_dtypes.bfloat16))


def _torch_f32_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().to(dtype=torch.float32, device="cpu").numpy(), dtype=np.float32)


def _fp64_linear_ref_f32(x_bf16: np.ndarray, weight: torch.Tensor) -> np.ndarray:
    x_f64 = x_bf16.astype(np.float64)
    w_f64 = _torch_bf16_to_numpy(weight).astype(np.float64)
    return np.ascontiguousarray(np.matmul(x_f64, w_f64.T), dtype=np.float32)


def _make_bf16_capture_hook(captured: dict[str, np.ndarray], tensor_key: str) -> _PreHookFn:
    def pre_hook(_module: object, inputs: tuple[torch.Tensor, ...]) -> None:
        captured[tensor_key] = _torch_bf16_to_numpy(inputs[0][0])

    return pre_hook


def _build_layer_validation_refs(
    text_model: _TextModelLike,
    layer_types: Sequence[str],
    captured_inputs: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    tensors: dict[str, np.ndarray] = {}
    for layer_idx in REPRESENTATIVE_LAYERS:
        layer = text_model.layers[layer_idx]
        mlp_in = captured_inputs[f"layers.{layer_idx}.mlp_in"]
        down_in = captured_inputs[f"layers.{layer_idx}.down_in"]
        attn_in = captured_inputs[f"layers.{layer_idx}.attn_in"]
        o_in = captured_inputs[f"layers.{layer_idx}.o_in"]

        tensors[f"layers.{layer_idx}.mlp_in"] = mlp_in
        tensors[f"layers.{layer_idx}.gate_ref"] = _fp64_linear_ref_f32(mlp_in, layer.mlp.gate_proj.weight)
        tensors[f"layers.{layer_idx}.up_ref"] = _fp64_linear_ref_f32(mlp_in, layer.mlp.up_proj.weight)
        tensors[f"layers.{layer_idx}.down_in"] = down_in
        tensors[f"layers.{layer_idx}.down_ref"] = _fp64_linear_ref_f32(down_in, layer.mlp.down_proj.weight)
        tensors[f"layers.{layer_idx}.attn_in"] = attn_in
        tensors[f"layers.{layer_idx}.o_in"] = o_in

        if layer_types[layer_idx] == "linear_attention":
            la = layer.linear_attn
            tensors[f"layers.{layer_idx}.in_proj_qkv_ref"] = _fp64_linear_ref_f32(attn_in, la.in_proj_qkv.weight)
            tensors[f"layers.{layer_idx}.in_proj_z_ref"] = _fp64_linear_ref_f32(attn_in, la.in_proj_z.weight)
            tensors[f"layers.{layer_idx}.in_proj_a_ref"] = _fp64_linear_ref_f32(attn_in, la.in_proj_a.weight)
            tensors[f"layers.{layer_idx}.in_proj_b_ref"] = _fp64_linear_ref_f32(attn_in, la.in_proj_b.weight)
            tensors[f"layers.{layer_idx}.o_ref"] = _fp64_linear_ref_f32(o_in, la.out_proj.weight)
        else:
            sa = layer.self_attn
            tensors[f"layers.{layer_idx}.q_ref"] = _fp64_linear_ref_f32(attn_in, sa.q_proj.weight)
            tensors[f"layers.{layer_idx}.k_ref"] = _fp64_linear_ref_f32(attn_in, sa.k_proj.weight)
            tensors[f"layers.{layer_idx}.v_ref"] = _fp64_linear_ref_f32(attn_in, sa.v_proj.weight)
            tensors[f"layers.{layer_idx}.o_ref"] = _fp64_linear_ref_f32(o_in, sa.o_proj.weight)
    return tensors


def _build_student_t_validation_refs(last_layer: _DecoderLayerLike, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    hidden_draw = rng.standard_t(STUDENT_T_DF, size=(STUDENT_T_ROWS, PPLX_HIDDEN_SIZE))
    inter_draw = rng.standard_t(STUDENT_T_DF, size=(STUDENT_T_ROWS, PPLX_INTERMEDIATE_SIZE))
    st_mlp_in = np.ascontiguousarray(np.clip(hidden_draw, -STUDENT_T_CLAMP, STUDENT_T_CLAMP), dtype=ml_dtypes.bfloat16)
    st_down_in = np.ascontiguousarray(np.clip(inter_draw, -STUDENT_T_CLAMP, STUDENT_T_CLAMP), dtype=ml_dtypes.bfloat16)
    return {
        "student_t_nu3.mlp_in": st_mlp_in,
        "student_t_nu3.gate_ref": _fp64_linear_ref_f32(st_mlp_in, last_layer.mlp.gate_proj.weight),
        "student_t_nu3.up_ref": _fp64_linear_ref_f32(st_mlp_in, last_layer.mlp.up_proj.weight),
        "student_t_nu3.down_in": st_down_in,
        "student_t_nu3.down_ref": _fp64_linear_ref_f32(st_down_in, last_layer.mlp.down_proj.weight),
    }


def _capture_validation_golden(  # noqa: PLR0913
    backbone: _BackboneLike,
    layer_types: Sequence[str],
    readout_weight: torch.Tensor,
    temperature: float,
    val_sequences: Sequence[list[int]],
    *,
    pad_id: int,
    device: torch.device,
    student_t_seed: int,
) -> dict[str, np.ndarray]:
    text_model = backbone.language_model
    captured_inputs: dict[str, np.ndarray] = {}
    handles: list[_HookHandle] = []

    for layer_idx in REPRESENTATIVE_LAYERS:
        modules = _layer_hook_modules(text_model.layers[layer_idx], layer_types[layer_idx])
        for proj_name, mod in modules.items():
            key = f"layers.{layer_idx}.{proj_name}"
            handles.append(mod.register_forward_pre_hook(_make_bf16_capture_hook(captured_inputs, key)))

    try:
        seq0_ids = torch.tensor([val_sequences[0]], dtype=torch.long, device=device)
        seq0_mask = torch.ones_like(seq0_ids)
        with torch.inference_mode():
            backbone(input_ids=seq0_ids, attention_mask=seq0_mask, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    with torch.inference_mode():
        val_ids, val_mask = _left_pad_batch(val_sequences, pad_id, device)
        last_hidden = backbone(input_ids=val_ids, attention_mask=val_mask, use_cache=False).last_hidden_state
        readout_in = _torch_bf16_to_numpy(last_hidden[:, -1, :])

    readout_logits = _fp64_linear_ref_f32(readout_in, readout_weight)
    tensors: dict[str, np.ndarray] = {
        "val_token_ids": np.array(val_sequences[0], dtype=np.int32),
        "readout_temperature": np.array([temperature], dtype=np.float32),
        "readout_in": readout_in,
        "readout_logits_ref": readout_logits,
        "readout_scaled_logits_ref": np.ascontiguousarray(
            readout_logits.astype(np.float64) / float(temperature),
            dtype=np.float32,
        ),
    }
    tensors.update(_build_layer_validation_refs(text_model, layer_types, captured_inputs))
    tensors.update(_build_student_t_validation_refs(text_model.layers[REPRESENTATIVE_LAYERS[-1]], student_t_seed))
    return tensors


def capture_pplx_packages(cfg: _CaptureConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run HF capture for pplx-decider-flash-v1.3, writing sharded calibration and golden packages."""
    input_root = cfg.input_dir.resolve()
    if not input_root.is_dir():
        raise GoldenError(f"input snapshot directory does not exist: {input_root}")
    if cfg.samples <= 0 or cfg.batch_size <= 0 or cfg.layers_per_pass <= 0:
        raise GoldenError("samples, batch_size, and layers_per_pass must be positive integers")

    config_doc = load_json_object(input_root / CONFIG_FILENAME, "config")
    text_cfg = config_doc.get("text_config")
    if not isinstance(text_cfg, dict) or not isinstance(text_cfg.get("layer_types"), list):
        raise GoldenError(f"{CONFIG_FILENAME} missing text_config.layer_types")
    layer_types = [str(kind) for kind in text_cfg["layer_types"]]

    release_doc = load_json_object(input_root / RELEASE_MANIFEST_FILENAME, "release-manifest")
    temperature = float(release_doc["temperature"])
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise GoldenError(f"invalid release-manifest temperature: {temperature!r}")

    decision_doc = load_json_object(input_root / DECISION_CONFIG_FILENAME, "decision-config")
    codes = [str(code) for code in decision_doc["codes"]]

    readout_tensors = load_torch_safetensors(str(input_root / READOUT_SAFETENSORS_FILENAME))
    readout_weight = readout_tensors["weight"]

    tokenizer = cast(_TokenizerLike, AutoTokenizer.from_pretrained(str(input_root)))
    tokenizer.padding_side = "left"
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
    separator_id = _single_token_id(tokenizer, SEPARATOR)
    marker_id = _single_token_id(tokenizer, MARKER)

    cal_samples = _build_prompt_samples(cfg.samples, offset=0)
    cal_encoded = [
        _encode_prompt(tokenizer, codes, sample, separator_id=separator_id, marker_id=marker_id)
        for sample in cal_samples
    ]
    cal_batches = [cal_encoded[i : i + cfg.batch_size] for i in range(0, len(cal_encoded), cfg.batch_size)]

    val_samples = _build_prompt_samples(DEFAULT_VAL_PROMPTS, offset=10000)
    val_encoded = [
        _encode_prompt(tokenizer, codes, sample, separator_id=separator_id, marker_id=marker_id)
        for sample in val_samples
    ]

    device = torch.device(cfg.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.enable_cudnn_sdp(enabled=False)
    raw_model = AutoModel.from_pretrained(str(input_root), dtype=dtype, attn_implementation="sdpa")
    raw_model.requires_grad_(requires_grad=False).eval().to(device)
    backbone: _BackboneLike = raw_model
    _enable_noncausal_full_attention(backbone.language_model)

    revision = cfg.revision or _default_revision(input_root)
    shards = _capture_calibration_shards(
        backbone,
        layer_types,
        cal_batches,
        pad_id=pad_id,
        device=device,
        cal_output=cfg.cal_output,
        layers_per_pass=cfg.layers_per_pass,
    )
    cal_manifest = finalize_calibration_package(
        cfg.cal_output,
        shards,
        repo_id=cfg.repo_id,
        revision=revision,
        metadata={
            "kind": "calibration_hessians",
            "samples": str(cfg.samples),
            "num_layers": str(len(layer_types)),
            "temperature": f"{temperature:.16g}",
        },
    )

    val_tensors = _capture_validation_golden(
        backbone,
        layer_types,
        readout_weight,
        temperature,
        val_encoded,
        pad_id=pad_id,
        device=device,
        student_t_seed=cfg.student_t_seed,
    )
    golden_manifest = write_package(
        cfg.golden_output,
        val_tensors,
        repo_id=cfg.repo_id,
        revision=revision,
    )
    return cal_manifest, golden_manifest


_INTERNAL_GDN_LAYER = 0
_INTERNAL_ATTN_LAYERS: tuple[int, ...] = (3, 31)
_GDN_PARITY_REL_L2_LIMIT = 5e-3
_ATTN_PARITY_REL_L2_LIMIT = 1e-2
_PARITY_COSINE_MIN = 0.9999
_KEY_SEP_CU_SEQLENS = "sep.cu_seqlens"
_KEY_ISO_CU_UNITS = "iso.cu_units"
_KEY_SEP_L31_PRUNE = "sep.l31.prune_last_gated_out"
_KEY_ISO_L31_PRUNE = "iso.l31.prune_last_gated_out"
_PPLX_GDN_CFG = GdnLayerConfig(
    n_k_heads=GDN_N_K_HEADS,
    n_v_heads=GDN_N_V_HEADS,
    head_k_dim=GDN_HEAD_DIM,
    head_v_dim=GDN_HEAD_DIM,
    gate_kind="silu",
)
_PPLX_FA2_CFG = NonPagedFa2Config(rope_theta=ATTN_ROPE_THETA, rotary_dim=ATTN_ROTARY_DIM)


def _rel_l2_and_cosine(got: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    r_norm = float(np.linalg.norm(r))
    g_norm = float(np.linalg.norm(g))
    if not (math.isfinite(g_norm) and math.isfinite(r_norm)):
        return float("nan"), float("nan")
    rel_l2 = float(np.linalg.norm(g - r) / r_norm) if r_norm > 0.0 else float(np.linalg.norm(g - r))
    if g_norm > 0.0 and r_norm > 0.0:
        cosine = float(np.dot(g, r) / (g_norm * r_norm))
    elif g_norm <= 0.0 and r_norm <= 0.0:
        cosine = 1.0
    else:
        cosine = 0.0
    return rel_l2, cosine


def _assert_parity(label: str, got: np.ndarray, ref: np.ndarray, *, max_rel_l2: float) -> tuple[float, float]:
    rel_l2, cosine = _rel_l2_and_cosine(got, ref)
    if not np.isfinite(rel_l2) or not np.isfinite(cosine) or rel_l2 >= max_rel_l2 or cosine <= _PARITY_COSINE_MIN:
        raise GoldenError(
            f"oracle parity check failed for {label}: rel_l2={rel_l2:.6g} (limit {max_rel_l2}), "
            f"cosine={cosine:.8f} (min {_PARITY_COSINE_MIN})"
        )
    return rel_l2, cosine


_ApplyRopeFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]
_apply_rotary_pos_emb: _ApplyRopeFn = cast(_ApplyRopeFn, apply_rotary_pos_emb)


def _capture_attn_layer_tensors(
    self_attn: _SelfAttnLike,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor,
    *,
    marker_offsets: Sequence[int] | None,
) -> dict[str, np.ndarray]:
    """Run exact Qwen3_5Attention SDPA steps on hooked layer input and capture pre-/post-gate tensors."""
    bsz, seq_len, _ = hidden_states.shape
    hd = self_attn.head_dim
    q_proj_out = self_attn.q_proj(hidden_states)
    k_proj_out = self_attn.k_proj(hidden_states)
    v_proj_out = self_attn.v_proj(hidden_states)

    q_raw, gate = torch.chunk(q_proj_out.view(bsz, seq_len, -1, hd * 2), 2, dim=-1)
    q_normed = self_attn.q_norm(q_raw).transpose(1, 2)
    k_normed = self_attn.k_norm(k_proj_out.view(bsz, seq_len, -1, hd)).transpose(1, 2)
    v_states = v_proj_out.view(bsz, seq_len, -1, hd).transpose(1, 2)

    cos, sin = position_embeddings
    q_rot, k_rot = _apply_rotary_pos_emb(q_normed, k_normed, cos, sin)

    pre_gate = torch.nn.functional.scaled_dot_product_attention(
        q_rot,
        k_rot,
        v_states,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
        scale=self_attn.scaling,
        enable_gqa=True,
    ).transpose(1, 2)
    gated = pre_gate * torch.sigmoid(gate)

    result: dict[str, np.ndarray] = {
        "q_proj_out": _torch_bf16_to_numpy(q_proj_out[0]),
        "k_proj_out": _torch_bf16_to_numpy(k_proj_out[0]),
        "v_proj_out": _torch_bf16_to_numpy(v_proj_out[0]),
        "q_prepped": _torch_bf16_to_numpy(q_rot.transpose(1, 2)[0]),
        "k_prepped": _torch_bf16_to_numpy(k_rot.transpose(1, 2)[0]),
        "attn_pre_gate_out": _torch_bf16_to_numpy(pre_gate[0]),
        "attn_gated_out": _torch_bf16_to_numpy(gated[0]),
    }

    if marker_offsets is not None:
        sel = torch.tensor(marker_offsets, dtype=torch.long, device=hidden_states.device)
        sel_mask = attention_mask[:, :, sel, :] if attention_mask.shape[2] > 1 else attention_mask
        prune_pre = torch.nn.functional.scaled_dot_product_attention(
            q_rot[:, :, sel, :],
            k_rot,
            v_states,
            attn_mask=sel_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=self_attn.scaling,
            enable_gqa=True,
        ).transpose(1, 2)
        prune_gated = prune_pre * torch.sigmoid(gate[:, sel, :, :])
        result["prune_last_pre_gate_out"] = _torch_bf16_to_numpy(prune_pre[0])
        result["prune_last_gated_out"] = _torch_bf16_to_numpy(prune_gated[0])

    return result


_AttnCapturedInput = tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]


def _register_attn_capture_hooks(
    text_model: _TextModelLike,
    attn_inputs: dict[int, _AttnCapturedInput],
    o_proj_ins: dict[int, torch.Tensor],
) -> list[_HookHandle]:
    handles: list[_HookHandle] = []
    for layer_idx in _INTERNAL_ATTN_LAYERS:
        sa = text_model.layers[layer_idx].self_attn

        def _capture_sa_in(
            _mod: object,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            idx: int = layer_idx,
            dst: dict[int, _AttnCapturedInput] = attn_inputs,
        ) -> None:
            hs = args[0] if args else kwargs["hidden_states"]
            dst[idx] = (hs.detach(), kwargs["position_embeddings"], kwargs["attention_mask"])

        def _capture_o_in(
            _mod: object,
            inputs: tuple[torch.Tensor, ...],
            idx: int = layer_idx,
            dst: dict[int, torch.Tensor] = o_proj_ins,
        ) -> None:
            dst[idx] = inputs[0].detach()

        handles.append(sa.register_forward_pre_hook(_capture_sa_in, with_kwargs=True))
        handles.append(sa.o_proj.register_forward_pre_hook(_capture_o_in))
    return handles


def _verify_and_extract_attn_captures(
    text_model: _TextModelLike,
    attn_inputs: dict[int, _AttnCapturedInput],
    o_proj_ins: dict[int, torch.Tensor],
    *,
    last_layer_markers: Sequence[int],
    mode_tag: str,
) -> dict[int, dict[str, np.ndarray]]:
    captured: dict[int, dict[str, np.ndarray]] = {}
    for layer_idx in _INTERNAL_ATTN_LAYERS:
        sa = text_model.layers[layer_idx].self_attn
        hs, pos_emb, mask = attn_inputs[layer_idx]
        markers = last_layer_markers if layer_idx == _INTERNAL_ATTN_LAYERS[-1] else None
        cap = _capture_attn_layer_tensors(sa, hs, pos_emb, mask, marker_offsets=markers)
        seq_len = int(hs.shape[1])
        hooked_gated = _torch_bf16_to_numpy(o_proj_ins[layer_idx][0].reshape(seq_len, ATTN_N_HEAD, ATTN_HEAD_DIM))
        if not np.array_equal(cap["attn_gated_out"], hooked_gated):
            raise GoldenError(f"{mode_tag} layer {layer_idx} SDPA recompute diverged from hooked o_proj input")
        captured[layer_idx] = cap
    return captured


def _compute_hf_gdn_gates(
    la: _LinearAttnLike,
    a: torch.Tensor,
    b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = -la.A_log.float().exp() * torch.nn.functional.softplus(a.float() + la.dt_bias)
    beta = b.sigmoid()
    return g, beta


def _capture_single_separate_seq(
    backbone: _BackboneLike,
    seq: list[int],
    *,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[int, dict[str, np.ndarray]]]:
    text_model = backbone.language_model
    la0 = text_model.layers[_INTERNAL_GDN_LAYER].linear_attn
    l0_cur: dict[str, np.ndarray] = {}
    attn_inputs: dict[int, _AttnCapturedInput] = {}
    o_proj_ins: dict[int, torch.Tensor] = {}

    def _capture_l0_in(_mod: object, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        hs = args[0] if args else kwargs["hidden_states"]
        qkv = la0.in_proj_qkv(hs)
        a_out = la0.in_proj_a(hs)
        b_out = la0.in_proj_b(hs)
        l0_cur["in_proj_qkv"] = _torch_bf16_to_numpy(qkv[0])
        l0_cur["in_proj_z"] = _torch_bf16_to_numpy(la0.in_proj_z(hs)[0])
        l0_cur["in_proj_a"] = _torch_bf16_to_numpy(a_out[0])
        l0_cur["in_proj_b"] = _torch_bf16_to_numpy(b_out[0])
        g_t, beta_t = _compute_hf_gdn_gates(la0, a_out, b_out)
        l0_cur["g"] = _torch_f32_to_numpy(g_t[0])
        l0_cur["beta"] = _torch_f32_to_numpy(beta_t[0])
        conv_out = causal_conv1d_fn(
            qkv.transpose(1, 2),
            la0.conv1d.weight.squeeze(1),
            la0.conv1d.bias,
            activation=la0.activation,
        ).transpose(1, 2)
        l0_cur["conv_out"] = _torch_bf16_to_numpy(conv_out[0])

    def _capture_l0_norm(_mod: object, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        l0_cur["core_out"] = _torch_bf16_to_numpy(inputs[0].reshape(len(seq), GDN_N_V_HEADS, GDN_HEAD_DIM))
        l0_cur["gated_norm_out"] = _torch_bf16_to_numpy(output.reshape(len(seq), GDN_N_V_HEADS, GDN_HEAD_DIM))

    handles: list[_HookHandle] = [
        la0.register_forward_pre_hook(_capture_l0_in, with_kwargs=True),
        la0.norm.register_forward_hook(_capture_l0_norm),
        *_register_attn_capture_hooks(text_model, attn_inputs, o_proj_ins),
    ]
    try:
        seq_ids = torch.tensor([seq], dtype=torch.long, device=device)
        seq_mask = torch.ones_like(seq_ids)
        with torch.inference_mode():
            backbone(input_ids=seq_ids, attention_mask=seq_mask, use_cache=False)
            attn_caps = _verify_and_extract_attn_captures(
                text_model,
                attn_inputs,
                o_proj_ins,
                last_layer_markers=[len(seq) - 1],
                mode_tag="sep",
            )
    finally:
        for handle in handles:
            handle.remove()
    return l0_cur, attn_caps


def _run_separate_internal_capture(
    backbone: _BackboneLike,
    sequences: Sequence[list[int]],
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Run 2 independent sequences in separate mode and pack captured Layer 0/3/31 tensors."""
    per_seq_l0: list[dict[str, np.ndarray]] = []
    per_seq_attn: dict[int, list[dict[str, np.ndarray]]] = {idx: [] for idx in _INTERNAL_ATTN_LAYERS}

    for seq in sequences:
        l0_cur, attn_caps = _capture_single_separate_seq(backbone, seq, device=device)
        per_seq_l0.append(l0_cur)
        for layer_idx in _INTERNAL_ATTN_LAYERS:
            per_seq_attn[layer_idx].append(attn_caps[layer_idx])

    lengths = [len(seq) for seq in sequences]
    cu = np.concatenate([np.array([0], dtype=np.int32), np.cumsum(lengths, dtype=np.int32)])
    positions = np.concatenate([np.arange(n, dtype=np.int32) for n in lengths])
    markers_arr = (cu[1:] - 1).astype(np.int32)
    packed: dict[str, np.ndarray] = {
        _KEY_SEP_CU_SEQLENS: cu,
        "sep.positions": positions,
        "sep.marker_offsets": markers_arr,
        "sep.prune_cu_q": np.arange(len(sequences) + 1, dtype=np.int32),
    }
    for key in per_seq_l0[0]:
        packed[f"sep.l0.{key}"] = np.ascontiguousarray(np.concatenate([d[key] for d in per_seq_l0], axis=0))
    for layer_idx in _INTERNAL_ATTN_LAYERS:
        for key in per_seq_attn[layer_idx][0]:
            packed[f"sep.l{layer_idx}.{key}"] = np.ascontiguousarray(
                np.concatenate([d[key] for d in per_seq_attn[layer_idx]], axis=0)
            )
    return packed


def _build_isolated_full_attn_mask(segments: Sequence[int], device: torch.device) -> torch.Tensor:
    segs_list: list[torch.Tensor] = [torch.full((segments[0],), STATE_SEGMENT, dtype=torch.long)]
    for q_idx, q_len in enumerate(segments[1:]):
        segs_list.append(torch.full((q_len,), q_idx, dtype=torch.long))
    seg_ids = torch.cat(segs_list).to(device)
    allowed = (
        (seg_ids[None, :] == STATE_SEGMENT)
        | (seg_ids[:, None] == seg_ids[None, :])
        | (seg_ids[:, None] == STATE_SEGMENT)
    )
    return allowed[None, None, :, :]


def _run_isolated_l0_capture(  # noqa: PLR0913
    orig_fwd: Callable[..., torch.Tensor],
    la_mod: _LinearAttnLike,
    hidden_states: torch.Tensor,
    *,
    state_len: int,
    block_ranges: Sequence[tuple[int, int]],
    l0_capture: dict[str, np.ndarray],
    call_args: tuple[object, ...],
    call_kwargs: dict[str, object],
) -> torch.Tensor:
    total_len = int(hidden_states.shape[1])
    qkv_full = la_mod.in_proj_qkv(hidden_states)
    a_full = la_mod.in_proj_a(hidden_states)
    b_full = la_mod.in_proj_b(hidden_states)
    l0_capture["in_proj_qkv"] = _torch_bf16_to_numpy(qkv_full[0])
    l0_capture["in_proj_z"] = _torch_bf16_to_numpy(la_mod.in_proj_z(hidden_states)[0])
    l0_capture["in_proj_a"] = _torch_bf16_to_numpy(a_full[0])
    l0_capture["in_proj_b"] = _torch_bf16_to_numpy(b_full[0])
    g_full, beta_full = _compute_hf_gdn_gates(la_mod, a_full, b_full)
    l0_capture["g"] = _torch_f32_to_numpy(g_full[0])
    l0_capture["beta"] = _torch_f32_to_numpy(beta_full[0])

    core_parts: list[torch.Tensor] = []
    norm_parts: list[torch.Tensor] = []

    def _norm_rec(_m: object, ins: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        core_parts.append(ins[0].detach())
        norm_parts.append(out.detach())

    rec_handle = la_mod.norm.register_forward_hook(_norm_rec)
    try:
        first_end = block_ranges[0][1]
        out_full = orig_fwd(hidden_states, *call_args, **call_kwargs)
        conv_first = causal_conv1d_fn(
            qkv_full[:, :first_end].transpose(1, 2),
            la_mod.conv1d.weight.squeeze(1),
            la_mod.conv1d.bias,
            activation=la_mod.activation,
        ).transpose(1, 2)
        conv_parts: list[torch.Tensor] = [conv_first[0]]
        core_stitched: list[torch.Tensor] = [core_parts[-1].reshape(total_len, GDN_N_V_HEADS, GDN_HEAD_DIM)[:first_end]]
        norm_stitched: list[torch.Tensor] = [norm_parts[-1].reshape(total_len, GDN_N_V_HEADS, GDN_HEAD_DIM)[:first_end]]

        result = out_full.clone()
        for b_start, b_end in block_ranges[1:]:
            sub_hs = torch.cat([hidden_states[:, :state_len], hidden_states[:, b_start:b_end]], dim=1)
            sub_out = orig_fwd(sub_hs, *call_args, **call_kwargs)
            result[:, b_start:b_end] = sub_out[:, state_len:]

            sub_qkv = torch.cat([qkv_full[:, :state_len], qkv_full[:, b_start:b_end]], dim=1)
            sub_conv = causal_conv1d_fn(
                sub_qkv.transpose(1, 2),
                la_mod.conv1d.weight.squeeze(1),
                la_mod.conv1d.bias,
                activation=la_mod.activation,
            ).transpose(1, 2)
            conv_parts.append(sub_conv[0, state_len:])
            sub_len = state_len + (b_end - b_start)
            core_stitched.append(core_parts[-1].reshape(sub_len, GDN_N_V_HEADS, GDN_HEAD_DIM)[state_len:])
            norm_stitched.append(norm_parts[-1].reshape(sub_len, GDN_N_V_HEADS, GDN_HEAD_DIM)[state_len:])

        l0_capture["conv_out"] = _torch_bf16_to_numpy(torch.cat(conv_parts, dim=0))
        l0_capture["core_out"] = _torch_bf16_to_numpy(torch.cat(core_stitched, dim=0))
        l0_capture["gated_norm_out"] = _torch_bf16_to_numpy(torch.cat(norm_stitched, dim=0))
        return result
    finally:
        rec_handle.remove()


def _make_restarted_linear_attn(
    orig_fwd: Callable[..., torch.Tensor],
    la_mod: _LinearAttnLike,
    *,
    state_len: int,
    block_ranges: Sequence[tuple[int, int]],
    l0_capture: dict[str, np.ndarray] | None,
) -> Callable[..., torch.Tensor]:
    def _wrapper(hidden_states: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        if l0_capture is not None:
            return _run_isolated_l0_capture(
                orig_fwd,
                la_mod,
                hidden_states,
                state_len=state_len,
                block_ranges=block_ranges,
                l0_capture=l0_capture,
                call_args=args,
                call_kwargs=kwargs,
            )
        result = orig_fwd(hidden_states, *args, **kwargs).clone()
        for b_start, b_end in block_ranges[1:]:
            sub_hs = torch.cat([hidden_states[:, :state_len], hidden_states[:, b_start:b_end]], dim=1)
            sub_out = orig_fwd(sub_hs, *args, **kwargs)
            result[:, b_start:b_end] = sub_out[:, state_len:]
        return result

    return _wrapper


def _pack_isolated_capture(
    segments: Sequence[int],
    marker_offsets: Sequence[int],
    l0_capture: dict[str, np.ndarray],
    attn_captured: dict[int, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    total_len = sum(segments)
    packed: dict[str, np.ndarray] = {
        "iso.segments": np.array(segments, dtype=np.int32),
        "iso.prev_idx": build_isolated_prev_idx([segments]),
        "iso.positions": build_isolated_positions([segments]),
        "iso.marker_offsets": np.array(marker_offsets, dtype=np.int32),
        "iso.prune_cu_q": np.array([0, len(marker_offsets)], dtype=np.int32),
        _KEY_ISO_CU_UNITS: np.array([0, total_len], dtype=np.int32),
    }
    for key, val in l0_capture.items():
        packed[f"iso.l0.{key}"] = val
    for layer_idx, cap in attn_captured.items():
        for key, val in cap.items():
            packed[f"iso.l{layer_idx}.{key}"] = val
    return packed


def _run_isolated_internal_capture(
    backbone: _BackboneLike,
    layer_types: Sequence[str],
    token_ids: Sequence[int],
    segments: Sequence[int],
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Run 1 shared state + 3 questions in isolated mode matching pplx_decider/model.py."""
    text_model = backbone.language_model
    state_len = int(segments[0])
    positions_np = build_isolated_positions([segments])
    iso_mask = _build_isolated_full_attn_mask(segments, device)

    block_ranges: list[tuple[int, int]] = []
    cursor = state_len
    for q_len in segments[1:]:
        block_ranges.append((cursor, cursor + q_len))
        cursor += q_len
    marker_offsets = [end - 1 for _, end in block_ranges]

    l0_capture: dict[str, np.ndarray] = {}
    attn_inputs: dict[int, _AttnCapturedInput] = {}
    o_proj_ins: dict[int, torch.Tensor] = {}

    def _set_iso_positions(
        _mod: object,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        pos_t = torch.tensor(positions_np, dtype=torch.long, device=device)
        kwargs["position_ids"] = pos_t.view(1, 1, -1).expand(4, 1, -1)
        return args, kwargs

    def _set_iso_mask(
        _mod: object,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        kwargs["attention_mask"] = iso_mask
        return args, kwargs

    handles: list[_HookHandle] = [
        text_model.register_forward_pre_hook(_set_iso_positions, with_kwargs=True),
        *_register_attn_capture_hooks(text_model, attn_inputs, o_proj_ins),
    ]
    orig_forwards: list[tuple[_LinearAttnLike, Callable[..., torch.Tensor]]] = []

    for layer_idx, kind in enumerate(layer_types):
        layer = text_model.layers[layer_idx]
        if kind == "full_attention":
            handles.append(layer.register_forward_pre_hook(_set_iso_mask, with_kwargs=True))
        else:
            la = layer.linear_attn
            orig_fwd = la.forward
            orig_forwards.append((la, orig_fwd))
            la.forward = _make_restarted_linear_attn(
                orig_fwd,
                la,
                state_len=state_len,
                block_ranges=block_ranges,
                l0_capture=l0_capture if layer_idx == _INTERNAL_GDN_LAYER else None,
            )

    try:
        ids_t = torch.tensor([token_ids], dtype=torch.long, device=device)
        mask_t = torch.ones_like(ids_t)
        with torch.inference_mode():
            backbone(input_ids=ids_t, attention_mask=mask_t, use_cache=False)
            attn_captured = _verify_and_extract_attn_captures(
                text_model,
                attn_inputs,
                o_proj_ins,
                last_layer_markers=marker_offsets,
                mode_tag="iso",
            )
    finally:
        for handle in handles:
            handle.remove()
        for la_mod, orig_fwd in orig_forwards:
            la_mod.forward = orig_fwd

    return _pack_isolated_capture(segments, marker_offsets, l0_capture, attn_captured)


def _cross_check_l0_mode_parity(
    tensors: dict[str, np.ndarray],
    mode: str,
    *,
    cu_seqlens: np.ndarray | None = None,
    prev_idx: np.ndarray | None = None,
    isolated_segments: tuple[tuple[int, ...], ...] | None = None,
) -> dict[str, tuple[float, float]]:
    a_log = tensors["l0.A_log"]
    dt_bias = tensors["l0.dt_bias"]
    g_ref, beta_ref = gdn_gates_ref(
        tensors[f"{mode}.l0.in_proj_a"],
        tensors[f"{mode}.l0.in_proj_b"],
        a_log,
        dt_bias,
    )
    gdn_ref = gdn_layer_ref(
        tensors[f"{mode}.l0.in_proj_qkv"],
        tensors[f"{mode}.l0.in_proj_z"],
        tensors[f"{mode}.l0.in_proj_a"],
        tensors[f"{mode}.l0.in_proj_b"],
        GdnLayerWeights(
            conv_w=tensors["l0.conv1d_weight"],
            a_log=a_log,
            dt_bias=dt_bias,
            norm_w=tensors["l0.norm_weight"],
        ),
        config=_PPLX_GDN_CFG,
        cu_seqlens=cu_seqlens,
        prev_idx=prev_idx,
        isolated_segments=isolated_segments,
    )
    checks: tuple[tuple[str, np.ndarray], ...] = (
        ("conv_out", gdn_ref.conv_out_f64),
        ("g", g_ref),
        ("beta", beta_ref),
        ("core_out", gdn_ref.core_out_f64),
        ("gated_norm_out", gdn_ref.out_f64),
    )
    return {
        f"{mode}.l0.{field}": _assert_parity(
            f"{mode}.l0.{field}",
            tensors[f"{mode}.l0.{field}"],
            ref,
            max_rel_l2=_GDN_PARITY_REL_L2_LIMIT,
        )
        for field, ref in checks
    }


def _cross_check_attn_layer_mode_parity(
    tensors: dict[str, np.ndarray],
    mode: str,
    layer_idx: int,
    *,
    cu_seqlens: np.ndarray,
    isolated_segments: tuple[tuple[int, ...], ...] | None = None,
) -> dict[str, tuple[float, float]]:
    fa2_ref = nonpaged_gated_fa2_ref(
        tensors[f"{mode}.l{layer_idx}.q_proj_out"],
        tensors[f"{mode}.l{layer_idx}.k_proj_out"].reshape(-1, ATTN_N_KV, ATTN_HEAD_DIM),
        tensors[f"{mode}.l{layer_idx}.v_proj_out"].reshape(-1, ATTN_N_KV, ATTN_HEAD_DIM),
        tensors[f"l{layer_idx}.q_norm_w"],
        tensors[f"l{layer_idx}.k_norm_w"],
        tensors[f"{mode}.positions"],
        cu_seqlens,
        cu_seqlens,
        isolated_segments=isolated_segments,
        config=_PPLX_FA2_CFG,
    )
    checks: tuple[tuple[str, np.ndarray], ...] = (
        ("q_prepped", fa2_ref.q_prepped_f64),
        ("k_prepped", fa2_ref.k_prepped_f64),
        ("attn_pre_gate_out", fa2_ref.o_pre_gate_f64),
        ("attn_gated_out", fa2_ref.o_gated_f64),
    )
    return {
        f"{mode}.l{layer_idx}.{field}": _assert_parity(
            f"{mode}.l{layer_idx}.{field}",
            tensors[f"{mode}.l{layer_idx}.{field}"],
            ref,
            max_rel_l2=_ATTN_PARITY_REL_L2_LIMIT,
        )
        for field, ref in checks
    }


def _cross_check_internal_parity(tensors: dict[str, np.ndarray]) -> dict[str, tuple[float, float]]:
    """Cross-check captured real HF BF16/F32 tensors against clean-room pure-NumPy FP64 gdn_oracle."""
    metrics: dict[str, tuple[float, float]] = {}
    iso_segments = (tuple(int(s) for s in tensors["iso.segments"].tolist()),)

    metrics.update(_cross_check_l0_mode_parity(tensors, "sep", cu_seqlens=tensors[_KEY_SEP_CU_SEQLENS]))
    metrics.update(
        _cross_check_l0_mode_parity(
            tensors,
            "iso",
            prev_idx=tensors["iso.prev_idx"],
            isolated_segments=iso_segments,
        )
    )

    for layer_idx in _INTERNAL_ATTN_LAYERS:
        metrics.update(
            _cross_check_attn_layer_mode_parity(tensors, "sep", layer_idx, cu_seqlens=tensors[_KEY_SEP_CU_SEQLENS])
        )
        metrics.update(
            _cross_check_attn_layer_mode_parity(
                tensors,
                "iso",
                layer_idx,
                cu_seqlens=tensors[_KEY_ISO_CU_UNITS],
                isolated_segments=iso_segments,
            )
        )

    sep_markers = tensors["sep.marker_offsets"]
    sep_l31_prune = nonpaged_gated_fa2_ref(
        np.ascontiguousarray(tensors["sep.l31.q_proj_out"][sep_markers]),
        tensors["sep.l31.k_proj_out"].reshape(-1, ATTN_N_KV, ATTN_HEAD_DIM),
        tensors["sep.l31.v_proj_out"].reshape(-1, ATTN_N_KV, ATTN_HEAD_DIM),
        tensors["l31.q_norm_w"],
        tensors["l31.k_norm_w"],
        tensors["sep.positions"],
        tensors["sep.prune_cu_q"],
        tensors[_KEY_SEP_CU_SEQLENS],
        q_row_offsets=sep_markers,
        config=_PPLX_FA2_CFG,
    )
    metrics[_KEY_SEP_L31_PRUNE] = _assert_parity(
        _KEY_SEP_L31_PRUNE,
        tensors[_KEY_SEP_L31_PRUNE],
        sep_l31_prune.o_gated_f64,
        max_rel_l2=_ATTN_PARITY_REL_L2_LIMIT,
    )

    iso_markers = tensors["iso.marker_offsets"]
    iso_l31_prune = nonpaged_gated_fa2_ref(
        np.ascontiguousarray(tensors["iso.l31.q_proj_out"][iso_markers]),
        tensors["iso.l31.k_proj_out"].reshape(-1, ATTN_N_KV, ATTN_HEAD_DIM),
        tensors["iso.l31.v_proj_out"].reshape(-1, ATTN_N_KV, ATTN_HEAD_DIM),
        tensors["l31.q_norm_w"],
        tensors["l31.k_norm_w"],
        tensors["iso.positions"],
        tensors["iso.prune_cu_q"],
        tensors[_KEY_ISO_CU_UNITS],
        isolated_segments=iso_segments,
        q_row_offsets=iso_markers,
        config=_PPLX_FA2_CFG,
    )
    metrics[_KEY_ISO_L31_PRUNE] = _assert_parity(
        _KEY_ISO_L31_PRUNE,
        tensors[_KEY_ISO_L31_PRUNE],
        iso_l31_prune.o_gated_f64,
        max_rel_l2=_ATTN_PARITY_REL_L2_LIMIT,
    )
    return metrics


def capture_pplx_internal_package(
    input_dir: Path,
    output_dir: Path,
    *,
    device: str = "cuda",
    repo_id: str = DEFAULT_PPLX_REPO_ID,
    revision: str = "",
) -> tuple[dict[str, Any], dict[str, tuple[float, float]]]:
    """Capture real Layer 0/3/31 internal tensors in separate & isolated modes and cross-check gdn_oracle."""
    input_root = input_dir.resolve()
    if not input_root.is_dir():
        raise GoldenError(f"input snapshot directory does not exist: {input_root}")

    config_doc = load_json_object(input_root / CONFIG_FILENAME, "config")
    text_cfg = config_doc.get("text_config")
    if not isinstance(text_cfg, dict) or not isinstance(text_cfg.get("layer_types"), list):
        raise GoldenError(f"{CONFIG_FILENAME} missing text_config.layer_types")
    layer_types = [str(kind) for kind in text_cfg["layer_types"]]

    decision_doc = load_json_object(input_root / DECISION_CONFIG_FILENAME, "decision-config")
    codes = [str(code) for code in decision_doc["codes"]]

    tokenizer = cast(_TokenizerLike, AutoTokenizer.from_pretrained(str(input_root)))
    tokenizer.padding_side = "left"
    separator_id = _single_token_id(tokenizer, SEPARATOR)
    marker_id = _single_token_id(tokenizer, MARKER)

    sep_samples = _build_prompt_samples(2, offset=20000)
    sep_sequences = [
        _encode_prompt(tokenizer, codes, sample, separator_id=separator_id, marker_id=marker_id)
        for sample in sep_samples
    ]

    iso_context_ids = _encode_context_ids(tokenizer, _SCENARIO_STATES[5], separator_id=separator_id)
    iso_question_blocks = [
        _encode_question_ids(tokenizer, codes, instr, opts, marker_id=marker_id)
        for instr, opts in _QUESTION_TEMPLATES[:3]
    ]
    iso_token_ids = [*iso_context_ids, *(tok for block in iso_question_blocks for tok in block)]
    iso_segments = [len(iso_context_ids), *(len(block) for block in iso_question_blocks)]

    torch_device = torch.device(device)
    dtype = torch.bfloat16 if torch_device.type == "cuda" else torch.float32
    if torch_device.type == "cuda":
        torch.backends.cuda.enable_cudnn_sdp(enabled=False)
    raw_model = AutoModel.from_pretrained(str(input_root), dtype=dtype, attn_implementation="sdpa")
    raw_model.requires_grad_(requires_grad=False).eval().to(torch_device)
    backbone: _BackboneLike = raw_model
    _enable_noncausal_full_attention(backbone.language_model)

    text_model = backbone.language_model
    la0 = text_model.layers[_INTERNAL_GDN_LAYER].linear_attn
    tensors: dict[str, np.ndarray] = {
        "l0.conv1d_weight": _torch_bf16_to_numpy(la0.conv1d.weight.squeeze(1)),
        "l0.A_log": _torch_f32_to_numpy(la0.A_log),
        "l0.dt_bias": _torch_f32_to_numpy(la0.dt_bias),
        "l0.norm_weight": _torch_bf16_to_numpy(la0.norm.weight),
    }
    for layer_idx in _INTERNAL_ATTN_LAYERS:
        sa = text_model.layers[layer_idx].self_attn
        tensors[f"l{layer_idx}.q_norm_w"] = _torch_bf16_to_numpy(sa.q_norm.weight)
        tensors[f"l{layer_idx}.k_norm_w"] = _torch_bf16_to_numpy(sa.k_norm.weight)

    tensors.update(_run_separate_internal_capture(backbone, sep_sequences, device=torch_device))
    tensors.update(
        _run_isolated_internal_capture(backbone, layer_types, iso_token_ids, iso_segments, device=torch_device)
    )

    parity = _cross_check_internal_parity(tensors)
    eff_revision = revision or _default_revision(input_root)
    manifest = write_package(output_dir, tensors, repo_id=repo_id, revision=eff_revision)
    return manifest, parity


_PHASE12_RUNNER_CHECKPOINT_LAYERS: tuple[int, ...] = (0, 3, 30)
_PHASE12_LAST_LAYER = 31
_PHASE12_PRUNE_PARITY_LIMIT = 1e-2


def _run_layer31_prune_last(
    text_model: _TextModelLike,
    h30: torch.Tensor,
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    attn_mask: torch.Tensor,
    marker_offsets: Sequence[int],
) -> torch.Tensor:
    """Compute Layer-31 full attention + MLP + final norm strictly at marker rows (fast.py:last_layer_at)."""
    layer = text_model.layers[_PHASE12_LAST_LAYER]
    sa = layer.self_attn
    x = layer.input_layernorm(h30)
    seq_len = int(x.shape[1])
    hd = sa.head_dim
    sel = torch.tensor(marker_offsets, dtype=torch.long, device=h30.device)
    n_sel = int(sel.shape[0])

    k_normed = sa.k_norm(sa.k_proj(x).view(1, seq_len, -1, hd)).transpose(1, 2)
    v_states = sa.v_proj(x).view(1, seq_len, -1, hd).transpose(1, 2)
    q_raw, gate = torch.chunk(sa.q_proj(x[:, sel]).view(1, n_sel, -1, hd * 2), 2, dim=-1)
    q_normed = sa.q_norm(q_raw).transpose(1, 2)

    cos, sin = pos_emb
    q_rot, _ = _apply_rotary_pos_emb(q_normed, q_normed, cos[:, sel], sin[:, sel])
    _, k_rot = _apply_rotary_pos_emb(k_normed, k_normed, cos, sin)

    sel_mask = attn_mask[:, :, sel, :] if attn_mask.shape[2] > 1 else attn_mask
    attn_out = torch.nn.functional.scaled_dot_product_attention(
        q_rot,
        k_rot,
        v_states,
        attn_mask=sel_mask,
        dropout_p=0.0,
        is_causal=False,
        scale=sa.scaling,
        enable_gqa=True,
    ).transpose(1, 2)
    gated = (attn_out * torch.sigmoid(gate)).reshape(1, n_sel, -1)
    hs = h30[:, sel] + sa.o_proj(gated)
    hs = hs + layer.mlp(layer.post_attention_layernorm(hs))
    return text_model.norm(hs)


def _capture_runner_single_seq(
    backbone: _BackboneLike,
    readout_weight: torch.Tensor,
    token_ids: Sequence[int],
    marker_offsets: Sequence[int],
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    text_model = backbone.language_model
    checkpoints: dict[str, torch.Tensor] = {}
    l31_ctx: dict[str, Any] = {}

    def _rec_embed(_mod: object, _ins: tuple[Any, ...], out: torch.Tensor) -> None:
        checkpoints["embed_out"] = out.detach()

    def _rec_layer(name: str) -> Callable[..., None]:
        def _hook(_mod: object, _ins: tuple[Any, ...], out: torch.Tensor | tuple[torch.Tensor, ...]) -> None:
            tensor_out = out[0] if isinstance(out, tuple) else out
            checkpoints[name] = tensor_out.detach()

        return _hook

    def _rec_l31_in(_mod: object, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        l31_ctx["pos_emb"] = kwargs["position_embeddings"]
        l31_ctx["mask"] = kwargs["attention_mask"]

    handles: list[_HookHandle] = [
        text_model.embed_tokens.register_forward_hook(_rec_embed),
        *(
            text_model.layers[idx].register_forward_hook(_rec_layer(f"l{idx}_out"))
            for idx in _PHASE12_RUNNER_CHECKPOINT_LAYERS
        ),
        text_model.layers[_PHASE12_LAST_LAYER].self_attn.register_forward_pre_hook(_rec_l31_in, with_kwargs=True),
    ]
    try:
        ids_t = torch.tensor([token_ids], dtype=torch.long, device=device)
        mask_t = torch.ones_like(ids_t)
        with torch.inference_mode():
            last_hidden = backbone(input_ids=ids_t, attention_mask=mask_t, use_cache=False).last_hidden_state
            sel_t = torch.tensor(marker_offsets, dtype=torch.long, device=device)
            unpruned_norm = last_hidden[:, sel_t, :]
            prune_norm = _run_layer31_prune_last(
                text_model,
                checkpoints["l30_out"],
                l31_ctx["pos_emb"],
                l31_ctx["mask"],
                marker_offsets,
            )
    finally:
        for handle in handles:
            handle.remove()

    unpruned_np = _torch_bf16_to_numpy(unpruned_norm[0])
    prune_np = _torch_bf16_to_numpy(prune_norm[0])
    return {
        "embed_out": _torch_bf16_to_numpy(checkpoints["embed_out"][0]),
        "l0_out": _torch_bf16_to_numpy(checkpoints["l0_out"][0]),
        "l3_out": _torch_bf16_to_numpy(checkpoints["l3_out"][0]),
        "l30_out": _torch_bf16_to_numpy(checkpoints["l30_out"][0]),
        "unpruned_norm_out": unpruned_np,
        "prune_last_norm_out": prune_np,
        "unpruned_readout_logits": _fp64_linear_ref_f32(unpruned_np, readout_weight),
        "prune_last_readout_logits": _fp64_linear_ref_f32(prune_np, readout_weight),
    }


def _capture_runner_separate_case(
    backbone: _BackboneLike,
    readout_weight: torch.Tensor,
    plans: Sequence[_EncodedPlan],
    prefix: str,
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    per_seq = [
        _capture_runner_single_seq(backbone, readout_weight, plan.input_ids, plan.marker_offsets, device=device)
        for plan in plans
    ]
    lengths = [len(plan.input_ids) for plan in plans]
    cu = np.concatenate([np.array([0], dtype=np.int32), np.cumsum(lengths, dtype=np.int32)])
    positions = np.concatenate([np.arange(n, dtype=np.int32) for n in lengths])
    markers = np.array(
        [int(cu[i]) + m for i, plan in enumerate(plans) for m in plan.marker_offsets],
        dtype=np.int32,
    )
    opt_counts = np.array([c for plan in plans for c in plan.option_counts], dtype=np.int32)
    input_ids = np.array([tok for plan in plans for tok in plan.input_ids], dtype=np.int32)

    out: dict[str, np.ndarray] = {
        f"{prefix}.input_ids": input_ids,
        f"{prefix}.cu_seqlens": cu,
        f"{prefix}.positions": positions,
        f"{prefix}.marker_offsets": markers,
        f"{prefix}.option_counts": opt_counts,
    }
    for key in per_seq[0]:
        out[f"{prefix}.{key}"] = np.ascontiguousarray(np.concatenate([d[key] for d in per_seq], axis=0))

    _assert_parity(
        f"{prefix}.prune_last_norm_out",
        out[f"{prefix}.prune_last_norm_out"],
        out[f"{prefix}.unpruned_norm_out"],
        max_rel_l2=_PHASE12_PRUNE_PARITY_LIMIT,
    )
    _assert_parity(
        f"{prefix}.prune_last_readout_logits",
        out[f"{prefix}.prune_last_readout_logits"],
        out[f"{prefix}.unpruned_readout_logits"],
        max_rel_l2=_PHASE12_PRUNE_PARITY_LIMIT,
    )
    return out


def _capture_runner_isolated_case(  # noqa: PLR0913
    backbone: _BackboneLike,
    layer_types: Sequence[str],
    readout_weight: torch.Tensor,
    plan: _EncodedPlan,
    prefix: str,
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    text_model = backbone.language_model
    segments = list(plan.segments)
    state_len = segments[0]
    positions_np = build_isolated_positions([segments])
    iso_mask = _build_isolated_full_attn_mask(segments, device)

    block_ranges: list[tuple[int, int]] = []
    cursor = state_len
    for q_len in segments[1:]:
        block_ranges.append((cursor, cursor + q_len))
        cursor += q_len

    def _set_iso_positions(
        _mod: object,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        pos_t = torch.tensor(positions_np, dtype=torch.long, device=device)
        kwargs["position_ids"] = pos_t.view(1, 1, -1).expand(4, 1, -1)
        return args, kwargs

    def _set_iso_mask(
        _mod: object,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        kwargs["attention_mask"] = iso_mask
        return args, kwargs

    handles: list[_HookHandle] = [text_model.register_forward_pre_hook(_set_iso_positions, with_kwargs=True)]
    orig_forwards: list[tuple[_LinearAttnLike, Callable[..., torch.Tensor]]] = []
    for layer_idx, kind in enumerate(layer_types):
        layer = text_model.layers[layer_idx]
        if kind == "full_attention":
            handles.append(layer.register_forward_pre_hook(_set_iso_mask, with_kwargs=True))
        else:
            la = layer.linear_attn
            orig_fwd = la.forward
            orig_forwards.append((la, orig_fwd))
            la.forward = _make_restarted_linear_attn(
                orig_fwd,
                la,
                state_len=state_len,
                block_ranges=block_ranges,
                l0_capture=None,
            )

    try:
        captured = _capture_runner_single_seq(
            backbone,
            readout_weight,
            plan.input_ids,
            plan.marker_offsets,
            device=device,
        )
    finally:
        for handle in handles:
            handle.remove()
        for la_mod, orig_fwd in orig_forwards:
            la_mod.forward = orig_fwd

    out: dict[str, np.ndarray] = {
        f"{prefix}.input_ids": np.array(plan.input_ids, dtype=np.int32),
        f"{prefix}.unit_seg_offsets": np.array([0, len(segments)], dtype=np.int32),
        f"{prefix}.seg_lengths": np.array(segments, dtype=np.int32),
        f"{prefix}.positions": positions_np,
        f"{prefix}.prev_idx": build_isolated_prev_idx([segments]),
        f"{prefix}.marker_offsets": np.array(plan.marker_offsets, dtype=np.int32),
        f"{prefix}.option_counts": np.array(plan.option_counts, dtype=np.int32),
    }
    for key, val in captured.items():
        out[f"{prefix}.{key}"] = val

    _assert_parity(
        f"{prefix}.prune_last_norm_out",
        out[f"{prefix}.prune_last_norm_out"],
        out[f"{prefix}.unpruned_norm_out"],
        max_rel_l2=_PHASE12_PRUNE_PARITY_LIMIT,
    )
    _assert_parity(
        f"{prefix}.prune_last_readout_logits",
        out[f"{prefix}.prune_last_readout_logits"],
        out[f"{prefix}.unpruned_readout_logits"],
        max_rel_l2=_PHASE12_PRUNE_PARITY_LIMIT,
    )
    return out


def capture_phase12_runner_golden(
    input_dir: Path,
    output_dir: Path,
    *,
    device: str = "cuda",
    repo_id: str = DEFAULT_PPLX_REPO_ID,
    revision: str = "",
) -> dict[str, Any]:
    """Capture Phase 12 bisectable 32-layer runner checkpoints + prune_last parity from HF BF16."""
    input_root = input_dir.resolve()
    if not input_root.is_dir():
        raise GoldenError(f"input snapshot directory does not exist: {input_root}")

    codes, _, temperature, layer_types = _load_snapshot_protocol_meta(input_root)
    readout_weight = load_torch_safetensors(str(input_root / READOUT_SAFETENSORS_FILENAME))["weight"]

    tokenizer = cast(_TokenizerLike, AutoTokenizer.from_pretrained(str(input_root)))
    tokenizer.padding_side = "left"
    encoder = _ProtocolEncoder(tokenizer, codes)

    req_c1, req_c1b, req_c23, req_c4 = _build_phase12_runner_requests()
    c1_plans = encoder.plan(req_c1, mode="separate")
    c1b_plans = encoder.plan(req_c1b, mode="separate")
    c2_plans = encoder.plan(req_c23, mode="separate")
    c3_plans = encoder.plan(req_c23, mode="isolated")
    c4_plans = encoder.plan(req_c4, mode="separate")

    torch_device = torch.device(device)
    dtype = torch.bfloat16 if torch_device.type == "cuda" else torch.float32
    if torch_device.type == "cuda":
        torch.backends.cuda.enable_cudnn_sdp(enabled=False)
    raw_model = AutoModel.from_pretrained(str(input_root), dtype=dtype, attn_implementation="sdpa")
    raw_model.requires_grad_(requires_grad=False).eval().to(torch_device)
    backbone: _BackboneLike = raw_model
    _enable_noncausal_full_attention(backbone.language_model)

    tensors: dict[str, np.ndarray] = {
        "readout_temperature": np.array([temperature], dtype=np.float64),
    }
    tensors.update(
        _capture_runner_separate_case(backbone, readout_weight, c1_plans, "case1_short_sep", device=torch_device)
    )
    tensors.update(
        _capture_runner_separate_case(backbone, readout_weight, c1b_plans, "case1b_noul_sep", device=torch_device)
    )
    tensors.update(
        _capture_runner_separate_case(backbone, readout_weight, c2_plans, "case2_multi_sep", device=torch_device)
    )
    tensors.update(
        _capture_runner_isolated_case(
            backbone,
            layer_types,
            readout_weight,
            c3_plans[0],
            "case3_multi_iso",
            device=torch_device,
        )
    )
    tensors.update(
        _capture_runner_separate_case(backbone, readout_weight, c4_plans, "case4_choice_255", device=torch_device)
    )

    eff_revision = revision or _default_revision(input_root)
    manifest = write_package(output_dir, tensors, repo_id=repo_id, revision=eff_revision)
    verify_package(output_dir)
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="warp-golden-capture-pplx",
        description="Capture calibration Hessians and validation activations from pplx-decider-flash-v1.3.",
    )
    parser.add_argument("--input", type=Path, required=True, help="Local HF snapshot directory.")
    parser.add_argument(
        "--cal-output",
        type=Path,
        default=None,
        help="Output directory for per-layer calibration shards.",
    )
    parser.add_argument(
        "--golden-output",
        type=Path,
        default=None,
        help="Output directory for validation golden package.",
    )
    parser.add_argument(
        "--internal-output",
        type=Path,
        default=None,
        help="Output directory for Phase 11 Layer 0/3/31 internal tensor capture (separate & isolated modes).",
    )
    parser.add_argument(
        "--phase12-runner-golden",
        type=Path,
        default=None,
        help="Output directory for Phase 12 bisectable 32-layer runner golden package.",
    )
    parser.add_argument(
        "--phase12-ece-dataset",
        type=Path,
        default=None,
        help="Output JSON path for Phase 12 360-item pre-tokenized ECE validation dataset.",
    )
    parser.add_argument(
        "--phase12-tokenizer-golden",
        type=Path,
        default=None,
        help="Output JSON path for Phase 12 tokenizer + joint-chunked-readout-v1 golden vectors.",
    )
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="Number of calibration prompts (128-512).")
    parser.add_argument("--device", default="cuda", help="PyTorch execution device (e.g. 'cuda' or 'cpu').")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Calibration forward batch size.")
    parser.add_argument(
        "--layers-per-pass",
        type=int,
        default=DEFAULT_LAYERS_PER_PASS,
        help="Number of layers accumulated per streaming pass to bound host RAM.",
    )
    parser.add_argument("--repo-id", default=DEFAULT_PPLX_REPO_ID, help="Repository ID recorded in manifest.json.")
    parser.add_argument("--revision", default="", help="Revision recorded in manifest.json.")
    parser.add_argument(
        "--student-t-seed",
        type=int,
        default=DEFAULT_STUDENT_T_SEED,
        help="Deterministic seed for Student-t (nu=3) heavy-tailed validation fixtures.",
    )
    return parser


def _dispatch_cli_actions(args: argparse.Namespace, *, want_cal_golden: bool) -> None:
    if want_cal_golden:
        cfg = _CaptureConfig(
            input_dir=args.input,
            cal_output=args.cal_output,
            golden_output=args.golden_output,
            samples=args.samples,
            device=args.device,
            batch_size=args.batch_size,
            layers_per_pass=args.layers_per_pass,
            repo_id=args.repo_id,
            revision=args.revision,
            student_t_seed=args.student_t_seed,
        )
        cal_manifest, golden_manifest = capture_pplx_packages(cfg)
        print(
            f"captured calibration ({len(cal_manifest['files_sha256'])} shards, "
            f"{len(cal_manifest['tensors'])} tensors) at {args.cal_output} and validation "
            f"({len(golden_manifest['tensors'])} tensors) at {args.golden_output}"
        )
    if args.internal_output is not None:
        internal_manifest, parity = capture_pplx_internal_package(
            args.input,
            args.internal_output,
            device=args.device,
            repo_id=args.repo_id,
            revision=args.revision,
        )
        print(f"captured internal tensors ({len(internal_manifest['tensors'])} tensors) at {args.internal_output}")
        for name, (rel_l2, cosine) in parity.items():
            print(f"  oracle parity {name}: rel_l2={rel_l2:.6g}, cosine={cosine:.8f}")
    if args.phase12_runner_golden is not None:
        runner_manifest = capture_phase12_runner_golden(
            args.input,
            args.phase12_runner_golden,
            device=args.device,
            repo_id=args.repo_id,
            revision=args.revision,
        )
        print(
            f"captured phase12 runner golden ({len(runner_manifest['tensors'])} tensors) "
            f"at {args.phase12_runner_golden}"
        )
    if args.phase12_ece_dataset is not None or args.phase12_tokenizer_golden is not None:
        input_root = args.input.resolve()
        if not input_root.is_dir():
            raise GoldenError(f"input snapshot directory does not exist: {input_root}")
        tokenizer = cast(_TokenizerLike, AutoTokenizer.from_pretrained(str(input_root)))
        if args.phase12_ece_dataset is not None:
            ece_doc = capture_phase12_ece_dataset(
                args.input,
                args.phase12_ece_dataset,
                tokenizer,
                repo_id=args.repo_id,
                revision=args.revision,
            )
            print(f"captured phase12 ECE dataset ({ece_doc['num_items']} items) at {args.phase12_ece_dataset}")
        if args.phase12_tokenizer_golden is not None:
            tok_doc = capture_phase12_tokenizer_golden(
                args.input,
                args.phase12_tokenizer_golden,
                tokenizer,
                repo_id=args.repo_id,
                revision=args.revision,
            )
            print(
                f"captured phase12 tokenizer golden ({len(tok_doc['raw_cases'])} raw, "
                f"{len(tok_doc['encoder_cases'])} encoder cases) at {args.phase12_tokenizer_golden}"
            )


def run_cli(argv: list[str]) -> int:
    args = _build_parser().parse_args(argv)
    want_cal_golden = args.cal_output is not None or args.golden_output is not None
    if want_cal_golden and (args.cal_output is None or args.golden_output is None):
        print("error: --cal-output and --golden-output must be provided together", file=sys.stderr)
        return 1
    has_any = (
        want_cal_golden
        or args.internal_output is not None
        or args.phase12_runner_golden is not None
        or args.phase12_ece_dataset is not None
        or args.phase12_tokenizer_golden is not None
    )
    if not has_any:
        print(
            "error: specify at least one output flag (--internal-output, --cal-output/--golden-output, "
            "--phase12-runner-golden, --phase12-ece-dataset, or --phase12-tokenizer-golden)",
            file=sys.stderr,
        )
        return 1

    try:
        _dispatch_cli_actions(args, want_cal_golden=want_cal_golden)
    except GoldenError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    raise SystemExit(run_cli(sys.argv[1:]))


if __name__ == "__main__":
    main()
