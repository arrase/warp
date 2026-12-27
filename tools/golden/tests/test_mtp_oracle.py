"""Unit tests for Gemma 4 MoE runner capture and FROZEN_KV_MTP assistant oracles."""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
import pytest
from _fake_torch import FakeTensor, FakeTorch, fake_safe_open
from safetensors import safe_open
from safetensors.numpy import save_file

from warp_golden import activations as activations_mod
from warp_golden import mtp_oracle as mtp_oracle_mod
from warp_golden.activations import (
    TargetForwardResult,
    _gelu_pytorch_tanh,
    _rms_norm,
    capture_runner_eval_package,
    load_gemma4_weight_map,
    parse_gemma4_text_config,
)
from warp_golden.cli import run_cli
from warp_golden.mtp_oracle import (
    ASSISTANT_EMBED_TENSOR,
    ASSISTANT_FINAL_NORM_TENSOR,
    ASSISTANT_POST_PROJ_TENSOR,
    ASSISTANT_PRE_PROJ_TENSOR,
    _apply_rope_single_pos_cuda,
    _apply_rope_single_pos_numpy,
    _linear_f32_numpy,
    _load_assistant_all_cuda,
    _read_assistant_tensor_numpy,
    _validate_assistant_safetensors,
    _validate_assistant_weights,
    _validate_target_assistant_compatibility,
    capture_mtp_trace_package,
    parse_gemma4_assistant_config,
)
from warp_golden.package import (
    CONFIG_FILENAME,
    EMBED_TOKENS_TENSOR,
    FINAL_NORM_TENSOR,
    MODEL_PREFIX,
    SINGLE_SAFETENSORS_FILENAME,
    TENSORS_FILENAME,
    GoldenError,
    verify_package,
)

_TORCH: Any
try:
    import torch as _torch_mod

    _TORCH = _torch_mod
except ModuleNotFoundError:
    _TORCH = None

HIDDEN_SIZE = 64
DENSE_INTER = 96
MOE_INTER = 32
NUM_EXPERTS = 6
TOP_K = 2
ASST_HIDDEN = 32
ASST_INTER = 64
VOCAB_SIZE = 96
NUM_HEADS = 4
SWA_KV_HEADS = 2
SWA_HEAD_DIM = 16
FULL_KV_HEADS = 1
FULL_HEAD_DIM = 32
SLIDING_WINDOW = 4
RMS_NORM_EPS = 1e-6
TEST_TOKENS = (2, 7, 15, 29, 41, 55, 68, 83)


def _bf16(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=ml_dtypes.bfloat16)


def _load_pkg(pkg_dir: Path) -> dict[str, np.ndarray]:
    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        names = list(reader.keys())
        return {name: reader.get_tensor(name) for name in names}


def _build_target_config(*, enable_moe: bool) -> dict[str, Any]:
    text_cfg: dict[str, Any] = {
        "attention_k_eq_v": True,
        "enable_moe_block": enable_moe,
        "final_logit_softcapping": 30.0,
        "global_head_dim": FULL_HEAD_DIM,
        "head_dim": SWA_HEAD_DIM,
        "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": DENSE_INTER,
        "layer_types": ["sliding_attention", "full_attention"],
        "num_attention_heads": NUM_HEADS,
        "num_global_key_value_heads": FULL_KV_HEADS,
        "num_hidden_layers": 2,
        "num_key_value_heads": SWA_KV_HEADS,
        "rms_norm_eps": RMS_NORM_EPS,
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
        },
        "sliding_window": SLIDING_WINDOW,
        "vocab_size": VOCAB_SIZE,
    }
    if enable_moe:
        text_cfg["num_experts"] = NUM_EXPERTS
        text_cfg["top_k_experts"] = TOP_K
        text_cfg["moe_intermediate_size"] = MOE_INTER
    return {
        "model_type": "gemma4" if enable_moe else "gemma4_unified",
        "text_config": text_cfg,
    }


def _build_target_weights(*, enable_moe: bool, seed: int = 101) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights: dict[str, np.ndarray] = {
        EMBED_TOKENS_TENSOR: _bf16(rng.normal(0.0, 0.06, size=(VOCAB_SIZE, HIDDEN_SIZE))),
        FINAL_NORM_TENSOR: _bf16(rng.uniform(0.7, 1.3, size=(HIDDEN_SIZE,))),
    }
    layer_specs = [
        (0, SWA_KV_HEADS, SWA_HEAD_DIM, True, 0.85),
        (1, FULL_KV_HEADS, FULL_HEAD_DIM, False, 0.70),
    ]
    for layer_idx, n_kv, hd, has_v, scalar in layer_specs:
        p = f"{MODEL_PREFIX}.layers.{layer_idx}."
        q_dim = NUM_HEADS * hd
        kv_dim = n_kv * hd
        weights[f"{p}input_layernorm.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(HIDDEN_SIZE,)))
        weights[f"{p}self_attn.q_proj.weight"] = _bf16(rng.normal(0.0, 0.08, size=(q_dim, HIDDEN_SIZE)))
        weights[f"{p}self_attn.k_proj.weight"] = _bf16(rng.normal(0.0, 0.08, size=(kv_dim, HIDDEN_SIZE)))
        if has_v:
            weights[f"{p}self_attn.v_proj.weight"] = _bf16(rng.normal(0.0, 0.08, size=(kv_dim, HIDDEN_SIZE)))
        weights[f"{p}self_attn.q_norm.weight"] = _bf16(rng.uniform(0.8, 1.2, size=(hd,)))
        weights[f"{p}self_attn.k_norm.weight"] = _bf16(rng.uniform(0.8, 1.2, size=(hd,)))
        weights[f"{p}self_attn.o_proj.weight"] = _bf16(rng.normal(0.0, 0.08, size=(HIDDEN_SIZE, q_dim)))
        weights[f"{p}post_attention_layernorm.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(HIDDEN_SIZE,)))
        weights[f"{p}pre_feedforward_layernorm.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(HIDDEN_SIZE,)))
        weights[f"{p}mlp.gate_proj.weight"] = _bf16(rng.normal(0.0, 0.1, size=(DENSE_INTER, HIDDEN_SIZE)))
        weights[f"{p}mlp.up_proj.weight"] = _bf16(rng.normal(0.0, 0.1, size=(DENSE_INTER, HIDDEN_SIZE)))
        weights[f"{p}mlp.down_proj.weight"] = _bf16(rng.normal(0.0, 0.08, size=(HIDDEN_SIZE, DENSE_INTER)))
        weights[f"{p}post_feedforward_layernorm.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(HIDDEN_SIZE,)))
        weights[f"{p}layer_scalar"] = _bf16(np.array([scalar], dtype=np.float32))
        if enable_moe:
            weights[f"{p}post_feedforward_layernorm_1.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(HIDDEN_SIZE,)))
            weights[f"{p}pre_feedforward_layernorm_2.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(HIDDEN_SIZE,)))
            weights[f"{p}post_feedforward_layernorm_2.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(HIDDEN_SIZE,)))
            weights[f"{p}router.proj.weight"] = _bf16(rng.normal(0.0, 0.2, size=(NUM_EXPERTS, HIDDEN_SIZE)))
            weights[f"{p}router.scale"] = _bf16(rng.uniform(0.8, 1.2, size=(HIDDEN_SIZE,)))
            weights[f"{p}router.per_expert_scale"] = _bf16(rng.uniform(0.6, 1.4, size=(NUM_EXPERTS,)))
            weights[f"{p}experts.gate_up_proj"] = _bf16(
                rng.normal(0.0, 0.1, size=(NUM_EXPERTS, 2 * MOE_INTER, HIDDEN_SIZE))
            )
            weights[f"{p}experts.down_proj"] = _bf16(rng.normal(0.0, 0.08, size=(NUM_EXPERTS, HIDDEN_SIZE, MOE_INTER)))
    return weights


def _build_assistant_config(
    *,
    model_type: str = "gemma4_assistant",
    backbone_hidden: int = HIDDEN_SIZE,
    use_ordered: bool = False,
) -> dict[str, Any]:
    return {
        "model_type": model_type,
        "backbone_hidden_size": backbone_hidden,
        "use_ordered_embeddings": use_ordered,
        "tie_word_embeddings": True,
        "text_config": {
            "attention_k_eq_v": True,
            "enable_moe_block": False,
            "final_logit_softcapping": None,
            "global_head_dim": FULL_HEAD_DIM,
            "head_dim": SWA_HEAD_DIM,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": ASST_HIDDEN,
            "intermediate_size": ASST_INTER,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "num_attention_heads": NUM_HEADS,
            "num_global_key_value_heads": FULL_KV_HEADS,
            "num_hidden_layers": 4,
            "num_key_value_heads": SWA_KV_HEADS,
            "num_kv_shared_layers": 4,
            "rms_norm_eps": RMS_NORM_EPS,
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            },
            "sliding_window": SLIDING_WINDOW,
            "vocab_size": VOCAB_SIZE,
        },
    }


def _build_assistant_weights(seed: int = 202) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights: dict[str, np.ndarray] = {
        ASSISTANT_PRE_PROJ_TENSOR: _bf16(rng.normal(0.0, 0.08, size=(ASST_HIDDEN, 2 * HIDDEN_SIZE))),
        ASSISTANT_POST_PROJ_TENSOR: _bf16(rng.normal(0.0, 0.08, size=(HIDDEN_SIZE, ASST_HIDDEN))),
        ASSISTANT_FINAL_NORM_TENSOR: _bf16(rng.uniform(0.7, 1.3, size=(ASST_HIDDEN,))),
        ASSISTANT_EMBED_TENSOR: _bf16(rng.normal(0.0, 0.12, size=(VOCAB_SIZE, ASST_HIDDEN))),
    }
    scalars = (0.25, 0.65, 0.55, 0.45)
    for layer_idx, scalar in enumerate(scalars):
        is_full = layer_idx == 3
        hd = FULL_HEAD_DIM if is_full else SWA_HEAD_DIM
        q_dim = NUM_HEADS * hd
        p = f"model.layers.{layer_idx}."
        weights[f"{p}input_layernorm.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(ASST_HIDDEN,)))
        weights[f"{p}self_attn.q_proj.weight"] = _bf16(rng.normal(0.0, 0.09, size=(q_dim, ASST_HIDDEN)))
        weights[f"{p}self_attn.q_norm.weight"] = _bf16(rng.uniform(0.8, 1.2, size=(hd,)))
        weights[f"{p}self_attn.o_proj.weight"] = _bf16(rng.normal(0.0, 0.09, size=(ASST_HIDDEN, q_dim)))
        weights[f"{p}post_attention_layernorm.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(ASST_HIDDEN,)))
        weights[f"{p}pre_feedforward_layernorm.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(ASST_HIDDEN,)))
        weights[f"{p}mlp.gate_proj.weight"] = _bf16(rng.normal(0.0, 0.1, size=(ASST_INTER, ASST_HIDDEN)))
        weights[f"{p}mlp.up_proj.weight"] = _bf16(rng.normal(0.0, 0.1, size=(ASST_INTER, ASST_HIDDEN)))
        weights[f"{p}mlp.down_proj.weight"] = _bf16(rng.normal(0.0, 0.09, size=(ASST_HIDDEN, ASST_INTER)))
        weights[f"{p}post_feedforward_layernorm.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(ASST_HIDDEN,)))
        weights[f"{p}layer_scalar"] = _bf16(np.array([scalar], dtype=np.float32))
    return weights


def _write_ckpt(ckpt_dir: Path, cfg: dict[str, Any], weights: dict[str, np.ndarray]) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / CONFIG_FILENAME).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    save_file(weights, str(ckpt_dir / SINGLE_SAFETENSORS_FILENAME))


def test_moe_runner_eval_captures_router_all_layers_and_cuda_parity(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "moe_target"
    weights = _build_target_weights(enable_moe=True, seed=71)
    _write_ckpt(ckpt_dir, _build_target_config(enable_moe=True), weights)

    cfg = parse_gemma4_text_config(ckpt_dir)
    assert cfg.enable_moe_block is True
    assert cfg.num_experts == NUM_EXPERTS
    assert cfg.top_k_experts == TOP_K
    assert cfg.moe_intermediate_size == MOE_INTER

    cpu_dir = tmp_path / "moe_cpu"
    manifest = capture_runner_eval_package(
        ckpt_dir,
        cpu_dir,
        repo_id="warp/synthetic-gemma4-26b",
        revision="rev-moe",
        layers="all",
        token_ids=TEST_TOKENS,
        max_logit_rows=4,
        device="cpu",
    )
    assert verify_package(cpu_dir) == manifest

    seq_len = len(TEST_TOKENS)
    expected_keys = {
        "prompt_token_ids",
        "embed_out",
        "layers.0.out",
        "layers.0.router_logits",
        "layers.0.router_topk_indices",
        "layers.0.router_topk_weights",
        "layers.1.out",
        "layers.1.router_logits",
        "layers.1.router_topk_indices",
        "layers.1.router_topk_weights",
        "final_norm_out",
        "lm_head_logits",
        "ref_target_logprobs",
        "ref_top1_ids",
        "ref_metrics",
    }
    cpu_tensors = _load_pkg(cpu_dir)
    assert set(cpu_tensors.keys()) == expected_keys
    assert cpu_tensors["layers.0.router_logits"].shape == (seq_len, NUM_EXPERTS)
    assert cpu_tensors["layers.0.router_topk_indices"].shape == (seq_len, TOP_K)
    assert cpu_tensors["layers.0.router_topk_weights"].shape == (seq_len, TOP_K)
    assert cpu_tensors["final_norm_out"].shape == (seq_len, HIDDEN_SIZE)

    # Independently verify router top-k renormalization + per_expert_scale from router_logits.
    for layer_idx in (0, 1):
        rlog = cpu_tensors[f"layers.{layer_idx}.router_logits"].astype(np.float64)
        pe_scale = weights[f"{MODEL_PREFIX}.layers.{layer_idx}.router.per_expert_scale"].astype(np.float64)
        probs = np.exp(rlog - np.max(rlog, axis=-1, keepdims=True))
        probs /= np.sum(probs, axis=-1, keepdims=True)
        idx = cpu_tensors[f"layers.{layer_idx}.router_topk_indices"]
        row_i = np.arange(seq_len)[:, None]
        sel_p = probs[row_i, idx]
        exp_w = (sel_p / np.sum(sel_p, axis=-1, keepdims=True)) * pe_scale[idx]
        np.testing.assert_allclose(cpu_tensors[f"layers.{layer_idx}.router_topk_weights"], exp_w, rtol=1e-5, atol=1e-6)

    # Independently verify final_norm_out matches RMSNorm(layers.1.out) cast to BF16.
    exp_fn = _rms_norm(cpu_tensors["layers.1.out"], weights[FINAL_NORM_TENSOR], RMS_NORM_EPS).astype(ml_dtypes.bfloat16)
    np.testing.assert_allclose(cpu_tensors["final_norm_out"], exp_fn.astype(np.float32), rtol=0.0, atol=0.0)

    # Verify CLI --layers all works cleanly.
    cli_dir = tmp_path / "moe_cli"
    assert (
        run_cli(
            [
                "capture-runner-eval",
                "--input",
                str(ckpt_dir),
                "--output",
                str(cli_dir),
                "--layers",
                "all",
                "--token-ids",
                ",".join(str(t) for t in TEST_TOKENS),
                "--max-logit-rows",
                "4",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert run_cli(["verify", str(cli_dir)]) == 0

    if _TORCH is not None and _TORCH.cuda.is_available():
        cuda_dir = tmp_path / "moe_cuda"
        capture_runner_eval_package(
            ckpt_dir,
            cuda_dir,
            repo_id="warp/synthetic-gemma4-26b",
            revision="rev-moe",
            layers="all",
            token_ids=TEST_TOKENS,
            max_logit_rows=4,
            device="cuda",
        )
        assert verify_package(cuda_dir)["repo_id"] == "warp/synthetic-gemma4-26b"
        cuda_tensors = _load_pkg(cuda_dir)
        for key, cpu_val in cpu_tensors.items():
            if np.issubdtype(cpu_val.dtype, np.integer):
                assert np.array_equal(cuda_tensors[key], cpu_val), f"integer mismatch on {key}"
            else:
                np.testing.assert_allclose(cuda_tensors[key], cpu_val, rtol=1e-4, atol=1e-4, err_msg=key)


def _assert_mtp_recurrent_math(
    tensors: dict[str, np.ndarray],
    target_weights: dict[str, np.ndarray],
    asst_weights: dict[str, np.ndarray],
    num_steps: int,
) -> None:
    anchor = int(tensors["anchor_token_id"][0])
    assert int(tensors["step_input_token_ids"][0]) == anchor
    embed_scale = float(ml_dtypes.bfloat16(math.sqrt(HIDDEN_SIZE)))
    tok0_emb = (target_weights[EMBED_TOKENS_TENSOR][anchor : anchor + 1].astype(np.float32) * embed_scale).astype(
        ml_dtypes.bfloat16
    )
    x_norm_bf16 = tensors["target_x_norm"].astype(ml_dtypes.bfloat16)
    concat0 = np.concatenate((tok0_emb, x_norm_bf16), axis=-1).astype(np.float32)
    exp_pre0 = concat0 @ asst_weights[ASSISTANT_PRE_PROJ_TENSOR].astype(np.float32).T
    np.testing.assert_allclose(tensors["steps.0.pre_proj_out"], exp_pre0, rtol=1e-6, atol=1e-6)

    # Negative check: swapped concat order [hidden, embed] must NOT match pre_proj_out.
    swapped0 = np.concatenate((x_norm_bf16, tok0_emb), axis=-1).astype(np.float32)
    swapped_pre0 = swapped0 @ asst_weights[ASSISTANT_PRE_PROJ_TENSOR].astype(np.float32).T
    assert not np.allclose(tensors["steps.0.pre_proj_out"], swapped_pre0, atol=1e-3)

    for step in range(num_steps):
        fn_step = tensors[f"steps.{step}.final_norm_out"]
        exp_post = fn_step @ asst_weights[ASSISTANT_POST_PROJ_TENSOR].astype(np.float32).T
        np.testing.assert_allclose(tensors[f"steps.{step}.post_proj_out"], exp_post, rtol=1e-6, atol=1e-6)

        # Assistant lm_head uses raw tied embed_tokens without embed_scale or softcap.
        exp_logits = fn_step @ asst_weights[ASSISTANT_EMBED_TENSOR].astype(np.float32).T
        np.testing.assert_allclose(tensors["draft_logits"][step : step + 1], exp_logits, rtol=1e-6, atol=1e-6)
        assert int(tensors["draft_token_ids"][step]) == int(np.argmax(exp_logits[0]))

        if step + 1 < num_steps:
            next_tok = int(tensors["draft_token_ids"][step])
            assert int(tensors["step_input_token_ids"][step + 1]) == next_tok
            tok_emb = (
                target_weights[EMBED_TOKENS_TENSOR][next_tok : next_tok + 1].astype(np.float32) * embed_scale
            ).astype(ml_dtypes.bfloat16)
            prev_post_bf16 = tensors[f"steps.{step}.post_proj_out"].astype(ml_dtypes.bfloat16)
            exp_pre_next = (
                np.concatenate((tok_emb, prev_post_bf16), axis=-1).astype(np.float32)
                @ asst_weights[ASSISTANT_PRE_PROJ_TENSOR].astype(np.float32).T
            )
            np.testing.assert_allclose(tensors[f"steps.{step + 1}.pre_proj_out"], exp_pre_next, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("enable_moe", "asst_model_type"),
    [
        (False, "gemma4_unified_assistant"),
        (True, "gemma4_assistant"),
    ],
)
def test_capture_mtp_trace_math_and_cuda_parity(
    tmp_path: Path,
    enable_moe: bool,
    asst_model_type: str,
) -> None:
    target_dir = tmp_path / "target"
    asst_dir = tmp_path / "assistant"
    target_weights = _build_target_weights(enable_moe=enable_moe, seed=303 if enable_moe else 304)
    asst_weights = _build_assistant_weights(seed=404 if enable_moe else 405)
    _write_ckpt(target_dir, _build_target_config(enable_moe=enable_moe), target_weights)
    _write_ckpt(asst_dir, _build_assistant_config(model_type=asst_model_type), asst_weights)

    num_steps = 4
    cpu_out = tmp_path / "mtp_cpu"
    manifest = capture_mtp_trace_package(
        target_dir,
        asst_dir,
        cpu_out,
        repo_id="warp/synthetic-mtp",
        revision="rev-mtp",
        token_ids=TEST_TOKENS,
        num_draft_steps=num_steps,
        device="cpu",
    )
    assert verify_package(cpu_out) == manifest
    tensors = _load_pkg(cpu_out)

    seq_len = len(TEST_TOKENS)
    assert int(tensors["draft_position_id"][0]) == seq_len
    assert int(tensors["kv_len"][0]) == seq_len
    assert tensors["target_x_norm"].shape == (1, HIDDEN_SIZE)
    assert tensors["target_swa_k"].shape == (SWA_KV_HEADS, seq_len, SWA_HEAD_DIM)
    assert tensors["target_swa_v"].shape == (SWA_KV_HEADS, seq_len, SWA_HEAD_DIM)
    assert tensors["target_full_k"].shape == (FULL_KV_HEADS, seq_len, FULL_HEAD_DIM)
    assert tensors["target_full_v"].shape == (FULL_KV_HEADS, seq_len, FULL_HEAD_DIM)
    assert tensors["draft_token_ids"].shape == (num_steps,)
    assert tensors["draft_logits"].shape == (num_steps, VOCAB_SIZE)

    _assert_mtp_recurrent_math(tensors, target_weights, asst_weights, num_steps)

    # Verify CLI capture-mtp-trace round-trip.
    cli_out = tmp_path / "mtp_cli"
    assert (
        run_cli(
            [
                "capture-mtp-trace",
                "--target",
                str(target_dir),
                "--assistant",
                str(asst_dir),
                "--output",
                str(cli_out),
                "--token-ids",
                ",".join(str(t) for t in TEST_TOKENS),
                "--num-draft-steps",
                str(num_steps),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert run_cli(["verify", str(cli_out)]) == 0

    if _TORCH is not None and _TORCH.cuda.is_available():
        cuda_out = tmp_path / "mtp_cuda"
        capture_mtp_trace_package(
            target_dir,
            asst_dir,
            cuda_out,
            repo_id="warp/synthetic-mtp",
            revision="rev-mtp",
            token_ids=TEST_TOKENS,
            num_draft_steps=num_steps,
            device="cuda",
        )
        assert verify_package(cuda_out)["repo_id"] == "warp/synthetic-mtp"
        cuda_tensors = _load_pkg(cuda_out)
        for key, cpu_val in tensors.items():
            if np.issubdtype(cpu_val.dtype, np.integer):
                assert np.array_equal(cuda_tensors[key], cpu_val), f"integer mismatch on {key}"
            else:
                np.testing.assert_allclose(cuda_tensors[key], cpu_val, rtol=1e-4, atol=1e-4, err_msg=key)


def test_mtp_and_moe_negative_validations(tmp_path: Path) -> None:
    target_dir = tmp_path / "target"
    asst_dir = tmp_path / "asst"
    _write_ckpt(target_dir, _build_target_config(enable_moe=False), _build_target_weights(enable_moe=False))
    _write_ckpt(asst_dir, _build_assistant_config(), _build_assistant_weights())

    # 1) Ordered embeddings rejected.
    ord_dir = tmp_path / "asst_ordered"
    _write_ckpt(ord_dir, _build_assistant_config(use_ordered=True), _build_assistant_weights())
    with pytest.raises(GoldenError, match="use_ordered_embeddings"):
        parse_gemma4_assistant_config(ord_dir)

    # 2) Mismatched backbone_hidden_size rejected.
    bad_bb_dir = tmp_path / "asst_bad_bb"
    _write_ckpt(bad_bb_dir, _build_assistant_config(backbone_hidden=HIDDEN_SIZE * 2), _build_assistant_weights())
    with pytest.raises(GoldenError, match="backbone_hidden_size"):
        capture_mtp_trace_package(target_dir, bad_bb_dir, tmp_path / "out_bad_bb", token_ids=TEST_TOKENS)

    # 3) Non-positive num_draft_steps rejected.
    with pytest.raises(GoldenError, match="num_draft_steps"):
        capture_mtp_trace_package(
            target_dir, asst_dir, tmp_path / "out_bad_steps", token_ids=TEST_TOKENS, num_draft_steps=0
        )

    # 4) Missing MoE router tensor fails cleanly.
    bad_moe_dir = tmp_path / "bad_moe"
    bad_moe_w = _build_target_weights(enable_moe=True)
    del bad_moe_w[f"{MODEL_PREFIX}.layers.0.router.scale"]
    _write_ckpt(bad_moe_dir, _build_target_config(enable_moe=True), bad_moe_w)
    with pytest.raises(GoldenError, match=r"router\.scale"):
        capture_runner_eval_package(bad_moe_dir, tmp_path / "out_bad_moe", token_ids=TEST_TOKENS)

    # 5) Invalid MoE top_k_experts > num_experts rejected.
    bad_cfg = _build_target_config(enable_moe=True)
    bad_cfg["text_config"]["top_k_experts"] = NUM_EXPERTS + 1
    bad_cfg_dir = tmp_path / "bad_moe_cfg"
    bad_cfg_dir.mkdir()
    (bad_cfg_dir / CONFIG_FILENAME).write_text(json.dumps(bad_cfg), encoding="utf-8")
    with pytest.raises(GoldenError, match="top_k_experts"):
        parse_gemma4_text_config(bad_cfg_dir)

    # 6) Shared HF hub/blobs symlink resolution succeeds while path traversal is rejected.
    hub_blobs = tmp_path / "hub" / "blobs" / "ab"
    hub_blobs.mkdir(parents=True)
    snap_dir = tmp_path / "hub" / "models--org--demo" / "snapshots" / "deadbeef"
    snap_dir.mkdir(parents=True)
    blob_file = hub_blobs / "blob0"
    save_file({EMBED_TOKENS_TENSOR: _bf16(np.ones((4, 4), dtype=np.float32))}, str(blob_file))
    (snap_dir / "model-00001-of-00001.safetensors").symlink_to(blob_file)
    (snap_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {EMBED_TOKENS_TENSOR: "model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    resolved_map = load_gemma4_weight_map(snap_dir.resolve())
    assert resolved_map[EMBED_TOKENS_TENSOR] == blob_file.resolve()

    outside_file = tmp_path / "outside.safetensors"
    save_file({EMBED_TOKENS_TENSOR: _bf16(np.ones((4, 4), dtype=np.float32))}, str(outside_file))
    bad_snap = tmp_path / "hub" / "models--org--bad" / "snapshots" / "badsha"
    bad_snap.mkdir(parents=True)
    (bad_snap / "escape.safetensors").symlink_to(outside_file)
    (bad_snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {EMBED_TOKENS_TENSOR: "escape.safetensors"}}),
        encoding="utf-8",
    )
    resolved_bad_snap = bad_snap.resolve()
    with pytest.raises(GoldenError, match="escapes weight_map directory"):
        load_gemma4_weight_map(resolved_bad_snap)

    # 7) Verify GeGLU activation helper finite check on synthetic values.
    assert np.isfinite(_gelu_pytorch_tanh(np.array([-2.0, 0.0, 2.0], dtype=np.float32))).all()


def test_mtp_assistant_config_and_weight_validation_edges(tmp_path: Path) -> None:
    target_dir = tmp_path / "target"
    asst_dir = tmp_path / "asst"
    _write_ckpt(target_dir, _build_target_config(enable_moe=False), _build_target_weights(enable_moe=False))
    _write_ckpt(asst_dir, _build_assistant_config(), _build_assistant_weights())

    bad_cfg_cases: list[tuple[str, dict[str, Any], str]] = [
        ("bad_type", _build_assistant_config(model_type="unknown_asst"), "unsupported assistant model_type"),
        ("bad_bb", _build_assistant_config(backbone_hidden=0), "backbone_hidden_size"),
    ]
    bad_ordered = _build_assistant_config()
    bad_ordered["use_ordered_embeddings"] = "no"
    bad_cfg_cases.append(("bad_ordered_type", bad_ordered, "use_ordered_embeddings"))

    bad_moe_asst = _build_assistant_config()
    bad_moe_asst["text_config"]["enable_moe_block"] = True
    bad_moe_asst["text_config"]["num_experts"] = NUM_EXPERTS
    bad_moe_asst["text_config"]["top_k_experts"] = TOP_K
    bad_moe_asst["text_config"]["moe_intermediate_size"] = MOE_INTER
    bad_cfg_cases.append(("moe_asst", bad_moe_asst, "enable_moe_block=False"))

    bad_lt_len = _build_assistant_config()
    bad_lt_len["text_config"]["layer_types"] = ["sliding_attention"]
    bad_cfg_cases.append(("lt_len", bad_lt_len, "layer_types"))

    bad_lt_val = _build_assistant_config()
    bad_lt_val["text_config"]["layer_types"] = [
        "sliding_attention",
        "linear_attention",
        "sliding_attention",
        "full_attention",
    ]
    bad_cfg_cases.append(("lt_val", bad_lt_val, "layer_type"))

    for tag, bad_doc, pattern in bad_cfg_cases:
        d = tmp_path / f"cfg_{tag}"
        d.mkdir()
        (d / CONFIG_FILENAME).write_text(json.dumps(bad_doc), encoding="utf-8")
        with pytest.raises(GoldenError, match=pattern):
            parse_gemma4_assistant_config(d)

    target_cfg = parse_gemma4_text_config(target_dir)
    asst_cfg = parse_gemma4_assistant_config(asst_dir)
    bad_vocab_doc = _build_assistant_config()
    bad_vocab_doc["text_config"]["vocab_size"] = VOCAB_SIZE + 8
    bad_vocab_dir = tmp_path / "bad_vocab_asst"
    bad_vocab_dir.mkdir()
    (bad_vocab_dir / CONFIG_FILENAME).write_text(json.dumps(bad_vocab_doc), encoding="utf-8")
    bad_vocab_cfg = parse_gemma4_assistant_config(bad_vocab_dir)
    with pytest.raises(GoldenError, match="assistant vocab_size"):
        _validate_target_assistant_compatibility(target_cfg, bad_vocab_cfg)

    with pytest.raises(GoldenError, match="missing required assistant tensor"):
        _validate_assistant_weights(asst_cfg, {})


def test_mtp_rollout_and_safetensors_validation_edges(tmp_path: Path) -> None:
    target_dir = tmp_path / "target"
    asst_dir = tmp_path / "asst"
    asst_cfg_doc = _build_assistant_config()
    asst_weights = _build_assistant_weights()
    _write_ckpt(target_dir, _build_target_config(enable_moe=False), _build_target_weights(enable_moe=False))
    _write_ckpt(asst_dir, asst_cfg_doc, asst_weights)

    q_sample = np.ones((NUM_HEADS, SWA_HEAD_DIM), dtype=np.float32)
    assert _apply_rope_single_pos_numpy(q_sample, 5, rope_theta=10000.0, partial_rotary_factor=0.0) is q_sample

    int_shard = tmp_path / "int_asst.safetensors"
    save_file({"bad_t": np.ones((4, 4), dtype=np.int32)}, str(int_shard))
    with contextlib.ExitStack() as stack:
        readers = {int_shard: activations_mod._open_shard(stack, int_shard)}
        with pytest.raises(GoldenError, match="unsupported dtype"):
            _read_assistant_tensor_numpy(readers, {"bad_t": int_shard}, "bad_t")

    x_bad = _bf16(np.ones((1, 8), dtype=np.float32))
    w_bad = _bf16(np.ones((4, 4), dtype=np.float32))
    with pytest.raises(GoldenError, match="incompatible with width"):
        _linear_f32_numpy(x_bad, w_bad, "w")

    bad_q_w = dict(asst_weights)
    bad_q_w["model.layers.0.self_attn.q_proj.weight"] = _bf16(
        np.zeros((NUM_HEADS * SWA_HEAD_DIM - 1, ASST_HIDDEN), dtype=np.float32)
    )
    bad_q_dir = tmp_path / "asst_bad_q"
    _write_ckpt(bad_q_dir, asst_cfg_doc, bad_q_w)
    out_bad_q = tmp_path / "out_bad_q"
    with pytest.raises(GoldenError, match="q_proj width"):
        capture_mtp_trace_package(target_dir, bad_q_dir, out_bad_q, token_ids=TEST_TOKENS, num_draft_steps=1)

    bad_sc_w = dict(asst_weights)
    bad_sc_w["model.layers.0.layer_scalar"] = _bf16(np.array([1.0, 2.0], dtype=np.float32))
    bad_sc_dir = tmp_path / "asst_bad_sc"
    _write_ckpt(bad_sc_dir, asst_cfg_doc, bad_sc_w)
    out_bad_sc = tmp_path / "out_bad_sc"
    with pytest.raises(GoldenError, match="must have 1 element"):
        capture_mtp_trace_package(target_dir, bad_sc_dir, out_bad_sc, token_ids=TEST_TOKENS, num_draft_steps=1)

    missing_dir = tmp_path / "missing_asst_dir"
    with pytest.raises(GoldenError, match="assistant directory does not exist"):
        _validate_assistant_safetensors(missing_dir, {})

    missing_shard = tmp_path / "missing_shard.safetensors"
    with pytest.raises(GoldenError, match="missing assistant safetensors shard"):
        _validate_assistant_safetensors(asst_dir, {"t": missing_shard})

    corrupt_shard = tmp_path / "corrupt_asst.safetensors"
    corrupt_shard.write_bytes(b"corrupt")
    with pytest.raises(GoldenError, match="invalid assistant safetensors file"):
        _validate_assistant_safetensors(asst_dir, {"t": corrupt_shard})

    empty_shard = tmp_path / "empty_asst.safetensors"
    save_file({}, str(empty_shard))
    with pytest.raises(GoldenError, match="contains no tensors"):
        _validate_assistant_safetensors(asst_dir, {"t": empty_shard})


def test_cli_capture_mtp_trace_tokens_file_and_missing_kv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target_dir = tmp_path / "target"
    asst_dir = tmp_path / "asst"
    _write_ckpt(target_dir, _build_target_config(enable_moe=False), _build_target_weights(enable_moe=False))
    _write_ckpt(asst_dir, _build_assistant_config(), _build_assistant_weights())

    missing_dir = tmp_path / "missing_dir"
    out_missing = tmp_path / "out_missing"
    with pytest.raises(GoldenError, match="target directory does not exist"):
        capture_mtp_trace_package(missing_dir, asst_dir, out_missing, token_ids=TEST_TOKENS)
    with pytest.raises(GoldenError, match="assistant directory does not exist"):
        capture_mtp_trace_package(target_dir, missing_dir, out_missing, token_ids=TEST_TOKENS)

    tokens_file = tmp_path / "mtp_tokens.json"
    tokens_file.write_text(json.dumps(list(TEST_TOKENS)), encoding="utf-8")
    cli_tok_out = tmp_path / "mtp_cli_file"
    assert (
        run_cli(
            [
                "capture-mtp-trace",
                "--target",
                str(target_dir),
                "--assistant",
                str(asst_dir),
                "--output",
                str(cli_tok_out),
                "--tokens-file",
                str(tokens_file),
                "--num-draft-steps",
                "2",
            ]
        )
        == 0
    )
    assert (
        run_cli(
            [
                "capture-mtp-trace",
                "--target",
                str(target_dir),
                "--assistant",
                str(asst_dir),
                "--output",
                str(tmp_path / "mtp_cli_conflict"),
                "--token-ids",
                "2,7",
                "--tokens-file",
                str(tokens_file),
            ]
        )
        == 1
    )

    def fake_forward_no_kv(*_args: Any, **_kwargs: Any) -> TargetForwardResult:
        return TargetForwardResult(
            embed_out=np.zeros((len(TEST_TOKENS), HIDDEN_SIZE), dtype=np.float32),
            lm_head_in_bf16=_bf16(np.zeros((len(TEST_TOKENS), HIDDEN_SIZE), dtype=np.float32)),
            stage_tensors={},
            shared_kv=None,
        )

    monkeypatch.setattr(mtp_oracle_mod, "run_gemma4_target_forward", fake_forward_no_kv)
    out_no_kv = tmp_path / "out_no_kv"
    with pytest.raises(GoldenError, match="did not capture shared KV"):
        capture_mtp_trace_package(target_dir, asst_dir, out_no_kv, token_ids=TEST_TOKENS, num_draft_steps=1)


def test_moe_and_mtp_cuda_paths_parity_with_fake_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = FakeTorch(cuda_available=True)
    monkeypatch.setattr(activations_mod, "_TORCH", fake_torch)
    monkeypatch.setattr(activations_mod, "safe_open", fake_safe_open)
    monkeypatch.setattr(mtp_oracle_mod, "_TORCH", fake_torch)

    moe_dir = tmp_path / "moe_ckpt"
    _write_ckpt(moe_dir, _build_target_config(enable_moe=True), _build_target_weights(enable_moe=True, seed=91))
    moe_cpu = tmp_path / "moe_cpu"
    moe_cuda = tmp_path / "moe_cuda"
    capture_runner_eval_package(moe_dir, moe_cpu, layers="all", token_ids=TEST_TOKENS, max_logit_rows=3, device="cpu")
    capture_runner_eval_package(moe_dir, moe_cuda, layers="all", token_ids=TEST_TOKENS, max_logit_rows=3, device="cuda")

    moe_cpu_t = _load_pkg(moe_cpu)
    moe_cuda_t = _load_pkg(moe_cuda)
    assert set(moe_cpu_t) == set(moe_cuda_t)
    for key, cpu_val in moe_cpu_t.items():
        if np.issubdtype(cpu_val.dtype, np.integer):
            assert np.array_equal(moe_cuda_t[key], cpu_val), key
        else:
            np.testing.assert_allclose(moe_cuda_t[key], cpu_val, rtol=1e-4, atol=1e-4, err_msg=key)

    asst_dir = tmp_path / "asst_ckpt"
    _write_ckpt(asst_dir, _build_assistant_config(), _build_assistant_weights(seed=211))
    mtp_cpu = tmp_path / "mtp_cpu"
    mtp_cuda = tmp_path / "mtp_cuda"
    capture_mtp_trace_package(moe_dir, asst_dir, mtp_cpu, token_ids=TEST_TOKENS, num_draft_steps=3, device="cpu")
    capture_mtp_trace_package(moe_dir, asst_dir, mtp_cuda, token_ids=TEST_TOKENS, num_draft_steps=3, device="cuda")

    mtp_cpu_t = _load_pkg(mtp_cpu)
    mtp_cuda_t = _load_pkg(mtp_cuda)
    assert set(mtp_cpu_t) == set(mtp_cuda_t)
    for key, cpu_val in mtp_cpu_t.items():
        if np.issubdtype(cpu_val.dtype, np.integer):
            assert np.array_equal(mtp_cuda_t[key], cpu_val), key
        else:
            np.testing.assert_allclose(mtp_cuda_t[key], cpu_val, rtol=1e-4, atol=1e-4, err_msg=key)

    q_cuda: Any = FakeTensor(np.ones((NUM_HEADS, SWA_HEAD_DIM), dtype=np.float32))
    assert _apply_rope_single_pos_cuda(q_cuda, 3, rope_theta=10000.0, partial_rotary_factor=0.0) is q_cuda

    asst_cfg = parse_gemma4_assistant_config(asst_dir)
    bad_asst_weights = _build_assistant_weights(seed=212)
    bad_asst_weights[ASSISTANT_PRE_PROJ_TENSOR] = np.ones((ASST_HIDDEN, 2 * HIDDEN_SIZE), dtype=np.int32)
    bad_asst_dir = tmp_path / "bad_asst_dtype"
    _write_ckpt(bad_asst_dir, _build_assistant_config(), bad_asst_weights)
    bad_asst_map = load_gemma4_weight_map(bad_asst_dir)
    cuda_dev: Any = "cuda"
    with pytest.raises(GoldenError, match="unsupported dtype"):
        _load_assistant_all_cuda(asst_cfg, bad_asst_map, cuda_dev)
