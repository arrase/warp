"""Tests for pure-NumPy Gemma 4 activation capture and FP64 reference generation."""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any, cast

import ml_dtypes
import numpy as np
import pytest
from _fake_torch import FakeTensor, FakeTorch, fake_safe_open
from safetensors import safe_open
from safetensors.numpy import save_file

from warp_golden import activations as activations_mod
from warp_golden.activations import (
    DEFAULT_FINAL_LOGIT_SOFTCAPPING,
    STUDENT_T_SEED,
    _apply_rope,
    _apply_rope_cuda,
    _build_rope_tables_cuda,
    _eval_lm_head_streaming,
    _eval_lm_head_streaming_cuda,
    _find_last_kv_layers,
    _gelu_pytorch_tanh,
    _load_pt_tensor,
    _open_shard_pt,
    _require_cuda_torch,
    _rms_norm,
    _select_capture_layers,
    _validate_device,
    _validate_expert_3d_slice,
    apply_logit_softcap_f32,
    build_eval_token_sequence,
    capture_activations_package,
    capture_runner_eval_package,
    compute_ref_logprobs_and_top1,
    eval_lm_head_rows_streaming,
    parse_gemma4_text_config,
    run_gemma4_target_forward,
)
from warp_golden.cli import _load_tokens_file, _parse_layers_arg, run_cli
from warp_golden.package import (
    CONFIG_FILENAME,
    EMBED_TOKENS_TENSOR,
    FINAL_NORM_TENSOR,
    INDEX_SAFETENSORS_FILENAME,
    MODEL_PREFIX,
    SINGLE_SAFETENSORS_FILENAME,
    TENSORS_FILENAME,
    GoldenError,
    load_checkpoint_weight_map,
    verify_package,
)

HIDDEN_SIZE = 64
INTERMEDIATE_SIZE = 128
VOCAB_SIZE = 128
NUM_HEADS = 4
SWA_KV_HEADS = 2
SWA_HEAD_DIM = 32
FULL_KV_HEADS = 1
FULL_HEAD_DIM = 64
SLIDING_WINDOW = 4
RMS_NORM_EPS = 1e-6
TEST_TOKENS = (2, 7, 15, 31, 42, 63, 99, 120)


def _synthetic_config() -> dict[str, Any]:
    return {
        "model_type": "gemma4_unified",
        "text_config": {
            "attention_k_eq_v": True,
            "global_head_dim": FULL_HEAD_DIM,
            "head_dim": SWA_HEAD_DIM,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": HIDDEN_SIZE,
            "intermediate_size": INTERMEDIATE_SIZE,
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
        },
    }


def _bf16(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=ml_dtypes.bfloat16)


def _build_synthetic_weights(seed: int = 17) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights: dict[str, np.ndarray] = {
        EMBED_TOKENS_TENSOR: _bf16(rng.normal(0.0, 0.05, size=(VOCAB_SIZE, HIDDEN_SIZE))),
        FINAL_NORM_TENSOR: _bf16(rng.uniform(0.7, 1.3, size=(HIDDEN_SIZE,))),
    }

    layer_specs = [
        (0, SWA_KV_HEADS, SWA_HEAD_DIM, True, 0.85),
        (1, FULL_KV_HEADS, FULL_HEAD_DIM, False, 0.65),
    ]
    for layer_idx, n_kv, hd, has_v, scalar in layer_specs:
        prefix = f"{MODEL_PREFIX}.layers.{layer_idx}."
        q_dim = NUM_HEADS * hd
        kv_dim = n_kv * hd
        weights[f"{prefix}input_layernorm.weight"] = _bf16(rng.uniform(0.6, 1.4, size=(HIDDEN_SIZE,)))
        weights[f"{prefix}self_attn.q_proj.weight"] = _bf16(rng.normal(0.0, 0.08, size=(q_dim, HIDDEN_SIZE)))
        weights[f"{prefix}self_attn.k_proj.weight"] = _bf16(rng.normal(0.0, 0.08, size=(kv_dim, HIDDEN_SIZE)))
        if has_v:
            weights[f"{prefix}self_attn.v_proj.weight"] = _bf16(rng.normal(0.0, 0.08, size=(kv_dim, HIDDEN_SIZE)))
        weights[f"{prefix}self_attn.q_norm.weight"] = _bf16(rng.uniform(0.8, 1.2, size=(hd,)))
        weights[f"{prefix}self_attn.k_norm.weight"] = _bf16(rng.uniform(0.8, 1.2, size=(hd,)))
        weights[f"{prefix}self_attn.o_proj.weight"] = _bf16(rng.normal(0.0, 0.08, size=(HIDDEN_SIZE, q_dim)))
        weights[f"{prefix}post_attention_layernorm.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(HIDDEN_SIZE,)))
        weights[f"{prefix}pre_feedforward_layernorm.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(HIDDEN_SIZE,)))
        weights[f"{prefix}mlp.gate_proj.weight"] = _bf16(rng.normal(0.0, 0.12, size=(INTERMEDIATE_SIZE, HIDDEN_SIZE)))
        weights[f"{prefix}mlp.up_proj.weight"] = _bf16(rng.normal(0.0, 0.12, size=(INTERMEDIATE_SIZE, HIDDEN_SIZE)))
        weights[f"{prefix}mlp.down_proj.weight"] = _bf16(rng.normal(0.0, 0.08, size=(HIDDEN_SIZE, INTERMEDIATE_SIZE)))
        weights[f"{prefix}post_feedforward_layernorm.weight"] = _bf16(rng.uniform(0.7, 1.3, size=(HIDDEN_SIZE,)))
        weights[f"{prefix}layer_scalar"] = _bf16(np.array([scalar], dtype=np.float32))
    return weights


def _write_checkpoint(
    ckpt_dir: Path,
    weights: dict[str, np.ndarray],
    *,
    sharded: bool = False,
    config: dict[str, Any] | None = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = _synthetic_config() if config is None else config
    (ckpt_dir / CONFIG_FILENAME).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if not sharded:
        save_file(weights, str(ckpt_dir / SINGLE_SAFETENSORS_FILENAME))
        return

    keys = sorted(weights)
    mid = len(keys) // 2
    shard_a = {k: weights[k] for k in keys[:mid]}
    shard_b = {k: weights[k] for k in keys[mid:]}
    save_file(shard_a, str(ckpt_dir / "model-00001-of-00002.safetensors"))
    save_file(shard_b, str(ckpt_dir / "model-00002-of-00002.safetensors"))
    weight_map = dict.fromkeys(shard_a, "model-00001-of-00002.safetensors") | dict.fromkeys(
        shard_b, "model-00002-of-00002.safetensors"
    )
    index_doc = {"metadata": {}, "weight_map": weight_map}
    (ckpt_dir / INDEX_SAFETENSORS_FILENAME).write_text(json.dumps(index_doc, indent=2), encoding="utf-8")


def _load_package_tensors(pkg_dir: Path) -> dict[str, np.ndarray]:
    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        names = list(reader.keys())
        return {name: reader.get_tensor(name) for name in names}


def _fp64_matmul_ref(x_bf16: np.ndarray, *weight_mats: np.ndarray) -> np.ndarray:
    fused = np.concatenate(weight_mats, axis=0)
    return (x_bf16.astype(np.float64) @ fused.astype(np.float64).T).astype(np.float32)


def test_capture_activations_shapes_dtypes_and_fp64_oracles(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    out_dir = tmp_path / "acts"
    weights = _build_synthetic_weights()
    _write_checkpoint(ckpt_dir, weights)

    manifest = capture_activations_package(
        ckpt_dir,
        out_dir,
        repo_id="warp/synthetic-gemma4",
        revision="rev-test",
        token_ids=TEST_TOKENS,
    )
    verified = verify_package(out_dir)
    assert verified == manifest
    assert manifest["repo_id"] == "warp/synthetic-gemma4"
    assert manifest["revision"] == "rev-test"

    seq_len = len(TEST_TOKENS)
    expected_specs: dict[str, tuple[str, list[int]]] = {
        "layers.0.qkv_in": ("BF16", [seq_len, HIDDEN_SIZE]),
        "layers.0.qkv_ref": ("F32", [seq_len, (NUM_HEADS + 2 * SWA_KV_HEADS) * SWA_HEAD_DIM]),
        "layers.0.o_in": ("BF16", [seq_len, NUM_HEADS * SWA_HEAD_DIM]),
        "layers.0.o_ref": ("F32", [seq_len, HIDDEN_SIZE]),
        "layers.0.gate_up_in": ("BF16", [seq_len, HIDDEN_SIZE]),
        "layers.0.gate_up_ref": ("F32", [seq_len, 2 * INTERMEDIATE_SIZE]),
        "layers.0.down_in": ("BF16", [seq_len, INTERMEDIATE_SIZE]),
        "layers.0.down_ref": ("F32", [seq_len, HIDDEN_SIZE]),
        "layers.1.qkv_in": ("BF16", [seq_len, HIDDEN_SIZE]),
        "layers.1.qk_ref": ("F32", [seq_len, (NUM_HEADS + FULL_KV_HEADS) * FULL_HEAD_DIM]),
        "layers.1.o_in": ("BF16", [seq_len, NUM_HEADS * FULL_HEAD_DIM]),
        "layers.1.o_ref": ("F32", [seq_len, HIDDEN_SIZE]),
        "layers.1.gate_up_in": ("BF16", [seq_len, HIDDEN_SIZE]),
        "layers.1.gate_up_ref": ("F32", [seq_len, 2 * INTERMEDIATE_SIZE]),
        "layers.1.down_in": ("BF16", [seq_len, INTERMEDIATE_SIZE]),
        "layers.1.down_ref": ("F32", [seq_len, HIDDEN_SIZE]),
        "lm_head_in": ("BF16", [seq_len, HIDDEN_SIZE]),
        "student_t_nu3.gate_up_in": ("BF16", [seq_len, HIDDEN_SIZE]),
        "student_t_nu3.gate_up_ref": ("F32", [seq_len, 2 * INTERMEDIATE_SIZE]),
        "student_t_nu3.down_in": ("BF16", [seq_len, INTERMEDIATE_SIZE]),
        "student_t_nu3.down_ref": ("F32", [seq_len, HIDDEN_SIZE]),
    }
    actual_specs = {entry["name"]: (entry["dtype"], entry["shape"]) for entry in manifest["tensors"]}
    assert actual_specs == expected_specs

    tensors = _load_package_tensors(out_dir)
    for name, arr in tensors.items():
        assert np.isfinite(arr).all(), f"{name} has non-finite values"
        assert float(np.max(np.abs(arr.astype(np.float32)))) > 0.0, f"{name} is all zeros"

    # Verify embed_scale = bf16(sqrt(hidden_size)) and direct * w RMSNorm on layer 0 input.
    embed_scale = float(ml_dtypes.bfloat16(math.sqrt(HIDDEN_SIZE)))
    x0 = weights[EMBED_TOKENS_TENSOR][list(TEST_TOKENS)].astype(np.float32) * np.float32(embed_scale)
    expected_qkv_in = _rms_norm(x0, weights[f"{MODEL_PREFIX}.layers.0.input_layernorm.weight"], RMS_NORM_EPS).astype(
        ml_dtypes.bfloat16
    )
    assert np.array_equal(tensors["layers.0.qkv_in"], expected_qkv_in)

    # Verify clean-room FP64 unquantized reference outputs match bit-for-bit across all projections.
    p0 = f"{MODEL_PREFIX}.layers.0."
    assert np.array_equal(
        tensors["layers.0.qkv_ref"],
        _fp64_matmul_ref(
            tensors["layers.0.qkv_in"],
            weights[f"{p0}self_attn.q_proj.weight"],
            weights[f"{p0}self_attn.k_proj.weight"],
            weights[f"{p0}self_attn.v_proj.weight"],
        ),
    )
    assert np.array_equal(
        tensors["layers.0.o_ref"],
        _fp64_matmul_ref(tensors["layers.0.o_in"], weights[f"{p0}self_attn.o_proj.weight"]),
    )
    assert np.array_equal(
        tensors["layers.0.gate_up_ref"],
        _fp64_matmul_ref(
            tensors["layers.0.gate_up_in"],
            weights[f"{p0}mlp.gate_proj.weight"],
            weights[f"{p0}mlp.up_proj.weight"],
        ),
    )
    assert np.array_equal(
        tensors["layers.0.down_ref"],
        _fp64_matmul_ref(tensors["layers.0.down_in"], weights[f"{p0}mlp.down_proj.weight"]),
    )

    # Verify GeGLU relationship between gate_up_ref and down_in.
    gate0 = tensors["layers.0.gate_up_ref"][:, :INTERMEDIATE_SIZE]
    up0 = tensors["layers.0.gate_up_ref"][:, INTERMEDIATE_SIZE:]
    expected_down_in0 = (_gelu_pytorch_tanh(gate0) * up0).astype(ml_dtypes.bfloat16)
    assert np.array_equal(tensors["layers.0.down_in"], expected_down_in0)

    # Verify layer 1 (k_eq_v full attention) and Student-t nu=3 against layer 1 weights.
    p1 = f"{MODEL_PREFIX}.layers.1."
    assert np.array_equal(
        tensors["layers.1.qk_ref"],
        _fp64_matmul_ref(
            tensors["layers.1.qkv_in"],
            weights[f"{p1}self_attn.q_proj.weight"],
            weights[f"{p1}self_attn.k_proj.weight"],
        ),
    )
    assert np.array_equal(
        tensors["layers.1.o_ref"],
        _fp64_matmul_ref(tensors["layers.1.o_in"], weights[f"{p1}self_attn.o_proj.weight"]),
    )
    assert np.array_equal(
        tensors["student_t_nu3.gate_up_ref"],
        _fp64_matmul_ref(
            tensors["student_t_nu3.gate_up_in"],
            weights[f"{p1}mlp.gate_proj.weight"],
            weights[f"{p1}mlp.up_proj.weight"],
        ),
    )
    assert np.array_equal(
        tensors["student_t_nu3.down_ref"],
        _fp64_matmul_ref(tensors["student_t_nu3.down_in"], weights[f"{p1}mlp.down_proj.weight"]),
    )


def test_proportional_rope_leaves_unrotated_dims_untouched() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 2, 64)).astype(np.float32)
    rotated = _apply_rope(x, rope_theta=1_000_000.0, partial_rotary_factor=0.25)

    # half_dim=32, rot_pairs=8: [8:32] and [40:64] must be bit-identical; pos=0 must be unchanged.
    assert np.array_equal(rotated[0], x[0])
    assert np.array_equal(rotated[:, :, 8:32], x[:, :, 8:32])
    assert np.array_equal(rotated[:, :, 40:64], x[:, :, 40:64])
    assert not np.array_equal(rotated[1:, :, :8], x[1:, :, :8])
    assert not np.array_equal(rotated[1:, :, 32:40], x[1:, :, 32:40])
    # Orthogonal rotation must preserve per-head Euclidean norms.
    np.testing.assert_allclose(np.linalg.norm(rotated, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-5, atol=1e-5)

    # Basis-vector orthogonality at pos=1 (theta=1.0 rad on pair 0): catches in-place x1 view aliasing.
    basis = np.array([[[1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
    rot_basis = _apply_rope(basis, rope_theta=10_000.0, partial_rotary_factor=1.0)
    expected_pos1 = np.array([math.cos(1.0), 0.0, math.sin(1.0), 0.0], dtype=np.float32)
    np.testing.assert_allclose(rot_basis[1, 0], expected_pos1, rtol=1e-6, atol=1e-6)


def test_causal_and_sliding_window_isolation(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    weights = _build_synthetic_weights(seed=23)
    _write_checkpoint(ckpt_dir, weights)

    base_dir = tmp_path / "base"
    future_dir = tmp_path / "future"
    old_dir = tmp_path / "old"

    capture_activations_package(ckpt_dir, base_dir, token_ids=TEST_TOKENS)

    # Mutate last token: rows 0..N-2 must stay bit-identical across all layers.
    mutated_future = (*TEST_TOKENS[:-1], 5)
    capture_activations_package(ckpt_dir, future_dir, token_ids=mutated_future)

    # Mutate token 0: at pos=SLIDING_WINDOW (index 4), layer 0 SWA cannot attend to pos=0.
    mutated_old = (5, *TEST_TOKENS[1:])
    capture_activations_package(ckpt_dir, old_dir, token_ids=mutated_old)

    base = _load_package_tensors(base_dir)
    future = _load_package_tensors(future_dir)
    old = _load_package_tensors(old_dir)

    assert np.array_equal(base["layers.0.o_in"][:-1], future["layers.0.o_in"][:-1])
    assert np.array_equal(base["layers.1.down_in"][:-1], future["layers.1.down_in"][:-1])
    assert np.array_equal(base["lm_head_in"][:-1], future["lm_head_in"][:-1])

    assert np.array_equal(base["layers.0.o_in"][SLIDING_WINDOW:], old["layers.0.o_in"][SLIDING_WINDOW:])
    assert not np.array_equal(base["layers.0.o_in"][0:SLIDING_WINDOW], old["layers.0.o_in"][0:SLIDING_WINDOW])


def test_sharded_checkpoint_and_student_t_determinism(tmp_path: Path) -> None:
    weights = _build_synthetic_weights(seed=99)
    single_ckpt = tmp_path / "single_ckpt"
    sharded_ckpt = tmp_path / "sharded_ckpt"
    _write_checkpoint(single_ckpt, weights, sharded=False)
    _write_checkpoint(sharded_ckpt, weights, sharded=True)

    single_out = tmp_path / "single_out"
    sharded_out = tmp_path / "sharded_out"
    other_seed_out = tmp_path / "other_seed_out"

    m_single = capture_activations_package(
        single_ckpt, single_out, token_ids=TEST_TOKENS, student_t_seed=STUDENT_T_SEED
    )
    m_sharded = capture_activations_package(
        sharded_ckpt, sharded_out, token_ids=TEST_TOKENS, student_t_seed=STUDENT_T_SEED
    )
    capture_activations_package(sharded_ckpt, other_seed_out, token_ids=TEST_TOKENS, student_t_seed=STUDENT_T_SEED + 1)

    assert m_single["files_sha256"] == m_sharded["files_sha256"]

    t_default = _load_package_tensors(sharded_out)
    t_other = _load_package_tensors(other_seed_out)
    assert np.array_equal(t_default["layers.1.down_in"], t_other["layers.1.down_in"])
    assert not np.array_equal(t_default["student_t_nu3.down_in"], t_other["student_t_nu3.down_in"])


def test_cli_capture_activations_and_snapshot_revision(tmp_path: Path) -> None:
    snap_sha = "abcdef1234567890"
    ckpt_dir = tmp_path / "snapshots" / snap_sha
    out_dir = tmp_path / "cli_out"
    _write_checkpoint(ckpt_dir, _build_synthetic_weights(seed=31))

    token_csv = ",".join(str(t) for t in TEST_TOKENS)
    rc = run_cli(
        [
            "capture-activations",
            "--input",
            str(ckpt_dir),
            "--output",
            str(out_dir),
            "--layers",
            "0,1",
            "--token-ids",
            token_csv,
            "--student-t-seed",
            "20260405",
        ]
    )
    assert rc == 0
    assert run_cli(["verify", str(out_dir)]) == 0

    manifest = verify_package(out_dir)
    assert manifest["revision"] == snap_sha


def test_capture_activations_negative_validations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_dir = tmp_path / "ckpt"
    weights = _build_synthetic_weights(seed=5)
    _write_checkpoint(ckpt_dir, weights)

    # Missing --output without WARP_GOLDEN_DIR.
    monkeypatch.delenv("WARP_GOLDEN_DIR", raising=False)
    assert run_cli(["capture-activations", "--input", str(ckpt_dir), "--token-ids", "0,1"]) == 1

    # Default Gemma 4 prompt tokens exceed synthetic vocab_size=128.
    assert run_cli(["capture-activations", "--input", str(ckpt_dir), "--output", str(tmp_path / "o1")]) == 1

    # Malformed --token-ids and out-of-range --layers.
    assert (
        run_cli(
            [
                "capture-activations",
                "--input",
                str(ckpt_dir),
                "--output",
                str(tmp_path / "o2"),
                "--token-ids",
                "1,abc",
            ]
        )
        == 1
    )
    assert (
        run_cli(
            [
                "capture-activations",
                "--input",
                str(ckpt_dir),
                "--output",
                str(tmp_path / "o3"),
                "--layers",
                "0,99",
                "--token-ids",
                "0,1",
            ]
        )
        == 1
    )

    # Missing v_proj on a sliding_attention layer must fail even when attention_k_eq_v=True.
    bad_ckpt = tmp_path / "missing_v"
    bad_weights = dict(weights)
    del bad_weights[f"{MODEL_PREFIX}.layers.0.self_attn.v_proj.weight"]
    _write_checkpoint(bad_ckpt, bad_weights)
    with pytest.raises(GoldenError, match="v_proj"):
        capture_activations_package(bad_ckpt, tmp_path / "o4", token_ids=(0, 1))

    # Shard path traversal must be rejected.
    escape_ckpt = tmp_path / "escape_ckpt"
    escape_ckpt.mkdir()
    (escape_ckpt / CONFIG_FILENAME).write_text(json.dumps(_synthetic_config()), encoding="utf-8")
    (escape_ckpt / INDEX_SAFETENSORS_FILENAME).write_text(
        json.dumps({"weight_map": {EMBED_TOKENS_TENSOR: "../outside.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(GoldenError, match="invalid relative file path"):
        capture_activations_package(escape_ckpt, tmp_path / "o5", token_ids=(0, 1))


@pytest.mark.parametrize("proj_name", ["q_proj", "k_proj", "v_proj"])
def test_capture_activations_rejects_mismatched_projection_shape(tmp_path: Path, proj_name: str) -> None:
    ckpt_dir = tmp_path / f"bad_{proj_name}"
    weights = _build_synthetic_weights(seed=11)
    tensor_key = f"{MODEL_PREFIX}.layers.0.self_attn.{proj_name}.weight"
    weights[tensor_key] = weights[tensor_key][:-8, :]
    _write_checkpoint(ckpt_dir, weights)

    with pytest.raises(GoldenError, match=f"{proj_name}.weight.*output width"):
        capture_activations_package(ckpt_dir, tmp_path / f"out_{proj_name}", token_ids=(0, 1))

    assert (
        run_cli(
            [
                "capture-activations",
                "--input",
                str(ckpt_dir),
                "--output",
                str(tmp_path / f"cli_out_{proj_name}"),
                "--token-ids",
                "0,1",
            ]
        )
        == 1
    )


def test_parse_final_logit_softcapping_variants(tmp_path: Path) -> None:
    # Default 30.0 when omitted.
    default_dir = tmp_path / "cfg_default"
    default_dir.mkdir()
    (default_dir / CONFIG_FILENAME).write_text(json.dumps(_synthetic_config()), encoding="utf-8")
    assert parse_gemma4_text_config(default_dir).final_logit_softcapping == DEFAULT_FINAL_LOGIT_SOFTCAPPING

    # Explicit null disables softcapping (0.0).
    null_cfg = _synthetic_config()
    null_cfg["text_config"]["final_logit_softcapping"] = None
    null_dir = tmp_path / "cfg_null"
    null_dir.mkdir()
    (null_dir / CONFIG_FILENAME).write_text(json.dumps(null_cfg), encoding="utf-8")
    assert parse_gemma4_text_config(null_dir).final_logit_softcapping == 0.0

    # Explicit positive value is preserved.
    custom_cfg = _synthetic_config()
    custom_cfg["text_config"]["final_logit_softcapping"] = 12.5
    custom_dir = tmp_path / "cfg_custom"
    custom_dir.mkdir()
    (custom_dir / CONFIG_FILENAME).write_text(json.dumps(custom_cfg), encoding="utf-8")
    assert parse_gemma4_text_config(custom_dir).final_logit_softcapping == 12.5

    # Negative or boolean softcap is rejected.
    for bad_val in (-1.0, True, "30.0"):
        bad_cfg = _synthetic_config()
        bad_cfg["text_config"]["final_logit_softcapping"] = bad_val
        bad_dir = tmp_path / f"cfg_bad_{type(bad_val).__name__}"
        bad_dir.mkdir()
        (bad_dir / CONFIG_FILENAME).write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(GoldenError, match="final_logit_softcapping"):
            parse_gemma4_text_config(bad_dir)


def test_apply_logit_softcap_and_compute_ref_logprobs_and_top1() -> None:
    raw = np.array([[0.0, 15.0, -600.0, 600.0], [3.0, 3.0, -1.0, 2.0]], dtype=np.float32)
    capped = apply_logit_softcap_f32(raw, 30.0)
    assert capped.dtype == np.float32
    expected_row0 = np.array([0.0, 30.0 * math.tanh(0.5), -30.0, 30.0], dtype=np.float32)
    np.testing.assert_allclose(capped[0], expected_row0, rtol=1e-6, atol=1e-6)
    assert np.array_equal(apply_logit_softcap_f32(raw, 0.0), raw)

    with pytest.raises(GoldenError, match="softcap"):
        apply_logit_softcap_f32(raw, -5.0)
    with pytest.raises(GoldenError, match="non-finite"):
        apply_logit_softcap_f32(np.array([[float("nan")]], dtype=np.float32), 30.0)

    # Analytic log_softmax with exact-FP32 large shift + lowest-ID tie breaking on row 1.
    logits = np.array(
        [
            [1000.0, 1000.0, 999.0, 999.0],
            [-500.0, -499.0, -499.0, -500.0],
        ],
        dtype=np.float32,
    )
    targets = np.array([0, 1], dtype=np.int32)
    logprobs, top1, ppl = compute_ref_logprobs_and_top1(logits, targets)

    assert logprobs.dtype == np.float32
    assert top1.dtype == np.int32
    expected_lp0 = -math.log(2.0 + 2.0 * math.exp(-1.0))
    expected_lp1 = -math.log(2.0 + 2.0 * math.exp(-1.0))
    np.testing.assert_allclose(logprobs, np.array([expected_lp0, expected_lp1], dtype=np.float32), rtol=1e-6)
    assert np.array_equal(top1, np.array([0, 1], dtype=np.int32))
    assert ppl == pytest.approx(math.exp(-0.5 * (expected_lp0 + expected_lp1)), rel=1e-6)

    with pytest.raises(GoldenError, match="target_ids length"):
        compute_ref_logprobs_and_top1(logits, np.array([0], dtype=np.int32))
    with pytest.raises(GoldenError, match="outside"):
        compute_ref_logprobs_and_top1(logits, np.array([0, 4], dtype=np.int32))
    with pytest.raises(GoldenError, match="non-finite"):
        compute_ref_logprobs_and_top1(np.array([[1.0, float("inf")]], dtype=np.float32), np.array([0], dtype=np.int32))

    # Extreme shift [1e17, 1e17]: (x - max) - log(sum_exp) avoids catastrophic cancellation.
    extreme_logits = np.array([[1e17, 1e17]], dtype=np.float32)
    ext_lp, ext_top1, ext_ppl = compute_ref_logprobs_and_top1(extreme_logits, np.array([0], dtype=np.int32))
    np.testing.assert_allclose(ext_lp, np.array([-math.log(2.0)], dtype=np.float32), rtol=1e-6)
    assert np.array_equal(ext_top1, np.array([0], dtype=np.int32))
    assert ext_ppl == pytest.approx(2.0, rel=1e-6)

    # OverflowError from math.exp(mean_nll) wraps cleanly as GoldenError.
    with pytest.raises(GoldenError, match="overflowed"):
        compute_ref_logprobs_and_top1(
            np.array([[0.0, 1000.0]], dtype=np.float32),
            np.array([0], dtype=np.int32),
        )


def test_eval_lm_head_streaming_extreme_shift_and_ppl_overflow(tmp_path: Path) -> None:
    # Build tiny 2-vocab checkpoint so _eval_lm_head_streaming produces [1e17, 1e17] and [0, 1000].
    def _run_tiny(w_rows: np.ndarray, lm_in: np.ndarray, name: str) -> tuple[np.ndarray, float]:
        ckpt_dir = tmp_path / name
        ckpt_dir.mkdir()
        save_file({EMBED_TOKENS_TENSOR: w_rows.astype(np.float32)}, str(ckpt_dir / SINGLE_SAFETENSORS_FILENAME))
        wmap = {EMBED_TOKENS_TENSOR: ckpt_dir / SINGLE_SAFETENSORS_FILENAME}
        res = _eval_lm_head_streaming(
            wmap,
            lm_in.astype(np.float32),
            np.array([0], dtype=np.int32),
            softcap=0.0,
            logit_start=None,
            vocab_chunk_size=1,
        )
        return res.ref_target_logprobs, res.ref_ppl

    lp, ppl = _run_tiny(
        np.array([[1e17, 0.0], [1e17, 0.0]], dtype=np.float32),
        np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        "extreme",
    )
    np.testing.assert_allclose(lp, np.array([-math.log(2.0)], dtype=np.float32), rtol=1e-6)
    assert ppl == pytest.approx(2.0, rel=1e-6)

    with pytest.raises(GoldenError, match="overflowed"):
        _run_tiny(
            np.array([[0.0, 0.0], [1000.0, 0.0]], dtype=np.float32),
            np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            "overflow",
        )


def test_build_eval_token_sequence_preserves_single_bos() -> None:
    base = (2, 10, 20, 30)
    assert build_eval_token_sequence(base, min_tokens=None) == base
    assert build_eval_token_sequence(base, min_tokens=4) == base
    extended = build_eval_token_sequence(base, min_tokens=11)
    assert extended == (2, 10, 20, 30, 10, 20, 30, 10, 20, 30, 10)
    assert extended.count(2) == 1

    with pytest.raises(GoldenError, match="min_tokens"):
        build_eval_token_sequence(base, min_tokens=1)


def test_capture_runner_eval_package_traces_softcap_and_streaming_parity(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    out_dir = tmp_path / "runner_eval"
    weights = _build_synthetic_weights(seed=41)
    # Amplify embedding scale slightly so logits exercise softcap cleanly.
    weights[EMBED_TOKENS_TENSOR] = _bf16(weights[EMBED_TOKENS_TENSOR].astype(np.float32) * 8.0)
    cfg = _synthetic_config()
    cfg["text_config"]["final_logit_softcapping"] = 5.0
    _write_checkpoint(ckpt_dir, weights, config=cfg)

    manifest = capture_runner_eval_package(
        ckpt_dir,
        out_dir,
        repo_id="warp/synthetic-runner-eval",
        revision="rev-eval",
        token_ids=TEST_TOKENS,
        max_logit_rows=3,
    )
    assert verify_package(out_dir) == manifest

    seq_len = len(TEST_TOKENS)
    expected_specs: dict[str, tuple[str, list[int]]] = {
        "embed_out": ("F32", [seq_len, HIDDEN_SIZE]),
        "layers.0.out": ("F32", [seq_len, HIDDEN_SIZE]),
        "layers.1.out": ("F32", [seq_len, HIDDEN_SIZE]),
        "lm_head_logits": ("F32", [3, VOCAB_SIZE]),
        "prompt_token_ids": ("I32", [seq_len]),
        "ref_metrics": ("F32", [2]),
        "ref_target_logprobs": ("F32", [seq_len - 1]),
        "ref_top1_ids": ("I32", [seq_len - 1]),
    }
    actual_specs = {entry["name"]: (entry["dtype"], entry["shape"]) for entry in manifest["tensors"]}
    assert actual_specs == expected_specs

    tensors = _load_package_tensors(out_dir)
    assert np.array_equal(tensors["prompt_token_ids"], np.array(TEST_TOKENS, dtype=np.int32))
    assert float(np.max(np.abs(tensors["lm_head_logits"]))) <= 5.0

    # Verify embed_out directly against scaled embed_tokens lookup.
    embed_scale = float(ml_dtypes.bfloat16(math.sqrt(HIDDEN_SIZE)))
    expected_embed = weights[EMBED_TOKENS_TENSOR][list(TEST_TOKENS)].astype(np.float32) * np.float32(embed_scale)
    assert np.array_equal(tensors["embed_out"], expected_embed)

    # Recompute full logits from layers.1.out independently and verify trailing rows + streaming parity.
    lm_in = _rms_norm(tensors["layers.1.out"], weights[FINAL_NORM_TENSOR], RMS_NORM_EPS).astype(ml_dtypes.bfloat16)
    full_raw_logits = np.matmul(
        lm_in.astype(np.float32),
        weights[EMBED_TOKENS_TENSOR].astype(np.float32).T,
    )
    full_capped_logits = apply_logit_softcap_f32(full_raw_logits, 5.0)
    np.testing.assert_allclose(tensors["lm_head_logits"], full_capped_logits[-3:], rtol=1e-6, atol=1e-6)

    expected_lp, expected_top1, expected_ppl = compute_ref_logprobs_and_top1(
        full_capped_logits[:-1], np.array(TEST_TOKENS[1:], dtype=np.int32)
    )
    np.testing.assert_allclose(tensors["ref_target_logprobs"], expected_lp, rtol=1e-6, atol=1e-6)
    assert np.array_equal(tensors["ref_top1_ids"], expected_top1)
    assert float(tensors["ref_metrics"][1]) == pytest.approx(expected_ppl, rel=1e-5)
    assert float(tensors["ref_metrics"][0]) == pytest.approx(math.log(expected_ppl), rel=1e-5)

    # Explicitly exercise multi-chunk vocab streaming (vocab_chunk_size=37 < VOCAB_SIZE=128).
    weight_map = load_checkpoint_weight_map(ckpt_dir)
    multi = _eval_lm_head_streaming(
        weight_map,
        lm_in,
        np.array(TEST_TOKENS[1:], dtype=np.int32),
        softcap=5.0,
        logit_start=seq_len - 3,
        vocab_chunk_size=37,
    )
    assert multi.lm_head_logits is not None
    np.testing.assert_allclose(multi.lm_head_logits, full_capped_logits[-3:], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(multi.ref_target_logprobs, expected_lp, rtol=1e-6, atol=1e-6)
    assert np.array_equal(multi.ref_top1_ids, expected_top1)
    assert multi.ref_ppl == pytest.approx(expected_ppl, rel=1e-6)

    # Also verify full-row capture when max_logit_rows >= T and softcap=None (disabled).
    uncapped_ckpt = tmp_path / "uncapped_ckpt"
    uncapped_cfg = _synthetic_config()
    uncapped_cfg["text_config"]["final_logit_softcapping"] = None
    _write_checkpoint(uncapped_ckpt, weights, config=uncapped_cfg)
    uncapped_out = tmp_path / "uncapped_out"
    capture_runner_eval_package(
        uncapped_ckpt,
        uncapped_out,
        token_ids=TEST_TOKENS,
        max_logit_rows=16,
    )
    uncapped_tensors = _load_package_tensors(uncapped_out)
    assert uncapped_tensors["lm_head_logits"].shape == (seq_len, VOCAB_SIZE)
    np.testing.assert_allclose(uncapped_tensors["lm_head_logits"], full_raw_logits, rtol=1e-6, atol=1e-6)


def test_capture_runner_eval_swa_crossing_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_dir = tmp_path / "ckpt_swa"
    weights = _build_synthetic_weights(seed=53)
    _write_checkpoint(ckpt_dir, weights, sharded=True)

    # Cross SLIDING_WINDOW=4 with min_tokens=16 (> 4) and verify SWA eviction vs Global propagation.
    base_dir = tmp_path / "swa_base"
    mut_dir = tmp_path / "swa_mut"
    capture_runner_eval_package(ckpt_dir, base_dir, token_ids=TEST_TOKENS, min_tokens=16, max_logit_rows=4)
    mutated_tokens = (5, *TEST_TOKENS[1:])
    capture_runner_eval_package(ckpt_dir, mut_dir, token_ids=mutated_tokens, min_tokens=16, max_logit_rows=4)

    base = _load_package_tensors(base_dir)
    mut = _load_package_tensors(mut_dir)
    assert base["prompt_token_ids"].shape == (16,)
    assert base["ref_target_logprobs"].shape == (15,)
    assert base["ref_top1_ids"].shape == (15,)
    # Layer 0 (SWA W=4) at pos >= 4 cannot attend to pos 0, so mutating token 0 leaves layers.0.out[4:] identical.
    assert np.array_equal(base["layers.0.out"][SLIDING_WINDOW:], mut["layers.0.out"][SLIDING_WINDOW:])
    assert not np.array_equal(base["layers.0.out"][:SLIDING_WINDOW], mut["layers.0.out"][:SLIDING_WINDOW])
    # Layer 1 (Global full attention) attends to pos 0 even beyond W=4, so layers.1.out[4:] diverges.
    assert not np.array_equal(base["layers.1.out"][SLIDING_WINDOW:], mut["layers.1.out"][SLIDING_WINDOW:])

    # CLI capture-runner-eval with --tokens-file (JSON array), --min-tokens, and --no-stage-traces.
    tokens_json = tmp_path / "tokens.json"
    tokens_json.write_text(json.dumps(list(TEST_TOKENS)), encoding="utf-8")
    compact_dir = tmp_path / "cli_compact"
    rc = run_cli(
        [
            "capture-runner-eval",
            "--input",
            str(ckpt_dir),
            "--output",
            str(compact_dir),
            "--tokens-file",
            str(tokens_json),
            "--min-tokens",
            "16",
            "--no-stage-traces",
        ]
    )
    assert rc == 0
    assert run_cli(["verify", str(compact_dir)]) == 0

    compact = _load_package_tensors(compact_dir)
    assert set(compact.keys()) == {"prompt_token_ids", "ref_target_logprobs", "ref_top1_ids", "ref_metrics"}
    assert np.array_equal(compact["prompt_token_ids"], base["prompt_token_ids"])
    assert np.array_equal(compact["ref_target_logprobs"], base["ref_target_logprobs"])
    assert np.array_equal(compact["ref_top1_ids"], base["ref_top1_ids"])

    # CLI negative checks.
    monkeypatch.delenv("WARP_GOLDEN_DIR", raising=False)
    assert run_cli(["capture-runner-eval", "--input", str(ckpt_dir), "--token-ids", "0,1"]) == 1
    assert (
        run_cli(
            [
                "capture-runner-eval",
                "--input",
                str(ckpt_dir),
                "--output",
                str(tmp_path / "bad_both"),
                "--token-ids",
                "0,1",
                "--tokens-file",
                str(tokens_json),
            ]
        )
        == 1
    )
    assert (
        run_cli(
            [
                "capture-runner-eval",
                "--input",
                str(ckpt_dir),
                "--output",
                str(tmp_path / "bad_one_tok"),
                "--token-ids",
                "0",
            ]
        )
        == 1
    )
    assert (
        run_cli(
            [
                "capture-runner-eval",
                "--input",
                str(ckpt_dir),
                "--output",
                str(tmp_path / "bad_rows"),
                "--token-ids",
                "0,1",
                "--max-logit-rows",
                "0",
            ]
        )
        == 1
    )


def test_activations_non_cuda_validation_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad_moe_cfg = _synthetic_config()
    bad_moe_cfg["text_config"]["enable_moe_block"] = "yes"
    bad_moe_dir = tmp_path / "bad_moe_flag"
    bad_moe_dir.mkdir()
    (bad_moe_dir / CONFIG_FILENAME).write_text(json.dumps(bad_moe_cfg), encoding="utf-8")
    with pytest.raises(GoldenError, match="enable_moe_block"):
        parse_gemma4_text_config(bad_moe_dir)

    ckpt_dir = tmp_path / "ckpt_valid"
    weights = _build_synthetic_weights(seed=61)
    _write_checkpoint(ckpt_dir, weights)
    cfg = parse_gemma4_text_config(ckpt_dir)

    with pytest.raises(GoldenError, match="invalid layers selector"):
        _select_capture_layers(cfg, "bogus")
    with pytest.raises(GoldenError, match="unsupported device"):
        _validate_device("tpu")

    monkeypatch.setattr(activations_mod, "_TORCH", None)
    with pytest.raises(GoldenError, match="required for --device cuda"):
        _require_cuda_torch()
    monkeypatch.setattr(activations_mod, "_TORCH", FakeTorch(cuda_available=False))
    with pytest.raises(GoldenError, match=r"torch\.cuda\.is_available\(\) is False"):
        _require_cuda_torch()

    bad_scalar_dir = tmp_path / "bad_scalar"
    bad_scalar_w = dict(weights)
    bad_scalar_w[f"{MODEL_PREFIX}.layers.0.layer_scalar"] = _bf16(np.array([1.0, 2.0], dtype=np.float32))
    _write_checkpoint(bad_scalar_dir, bad_scalar_w)
    out_scalar = tmp_path / "out_scalar"
    with pytest.raises(GoldenError, match="must have 1 element"):
        capture_activations_package(bad_scalar_dir, out_scalar, token_ids=TEST_TOKENS)

    expert_shard = tmp_path / "expert_bad.safetensors"
    save_file(
        {
            "bad_dtype": np.zeros((2, 4, 4), dtype=np.int32),
            "bad_shape": _bf16(np.zeros((2, 3, 4), dtype=np.float32)),
        },
        str(expert_shard),
    )
    with safe_open(str(expert_shard), framework="numpy") as reader:
        dtype_slice = reader.get_slice("bad_dtype")
        shape_slice = reader.get_slice("bad_shape")
        with pytest.raises(GoldenError, match="unsupported dtype"):
            _validate_expert_3d_slice(dtype_slice, "bad_dtype", (2, 4, 4))
        with pytest.raises(GoldenError, match="incompatible with expected"):
            _validate_expert_3d_slice(shape_slice, "bad_shape", (2, 4, 4))


def test_activations_kv_lm_head_and_cli_token_helpers(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt_cli"
    _write_checkpoint(ckpt_dir, _build_synthetic_weights(seed=62))
    cfg = parse_gemma4_text_config(ckpt_dir)

    swa_geoms = [
        activations_mod._LayerGeometry(
            is_full=False,
            head_dim=SWA_HEAD_DIM,
            num_kv_heads=SWA_KV_HEADS,
            k_eq_v=False,
            sliding_window=SLIDING_WINDOW,
            rope_theta=10000.0,
            partial_rotary_factor=1.0,
        )
    ]
    with pytest.raises(GoldenError, match="requires both sliding_attention and full_attention"):
        _find_last_kv_layers(swa_geoms)

    missing_root = tmp_path / "does_not_exist"
    weight_map = load_checkpoint_weight_map(ckpt_dir)
    with pytest.raises(GoldenError, match="input directory does not exist"):
        run_gemma4_target_forward(missing_root, cfg, weight_map, TEST_TOKENS)

    rows_bf16 = _bf16(np.ones((2, HIDDEN_SIZE), dtype=np.float32))
    bad_lm_shard = tmp_path / "bad_lm.safetensors"
    save_file(
        {
            "int_emb": np.ones((VOCAB_SIZE, HIDDEN_SIZE), dtype=np.int32),
            "narrow_emb": _bf16(np.ones((VOCAB_SIZE, HIDDEN_SIZE // 2), dtype=np.float32)),
        },
        str(bad_lm_shard),
    )
    bad_lm_map = {"int_emb": bad_lm_shard, "narrow_emb": bad_lm_shard}
    with pytest.raises(GoldenError, match="unsupported dtype"):
        eval_lm_head_rows_streaming(bad_lm_map, "int_emb", rows_bf16, device="cpu")
    with pytest.raises(GoldenError, match="incompatible with width"):
        eval_lm_head_rows_streaming(bad_lm_map, "narrow_emb", rows_bf16, device="cpu")

    assert _parse_layers_arg("ALL") == "all"
    assert _parse_layers_arg("0,1") == [0, 1]
    csv_tokens = tmp_path / "tokens.txt"
    csv_tokens.write_text("2, 7 15\n31", encoding="utf-8")
    assert _load_tokens_file(csv_tokens) == [2, 7, 15, 31]

    cli_all_dir = tmp_path / "cli_all_layers"
    rc = run_cli(
        [
            "capture-runner-eval",
            "--input",
            str(ckpt_dir),
            "--output",
            str(cli_all_dir),
            "--layers",
            "all",
            "--tokens-file",
            str(csv_tokens),
        ]
    )
    assert rc == 0

    missing_tok = tmp_path / "missing_tok.txt"
    with pytest.raises(GoldenError, match="missing --tokens-file"):
        _load_tokens_file(missing_tok)

    bad_tok_files = [
        ("empty_tok.txt", "   \n", "is empty"),
        ("bad_json.json", "[1, 2", "invalid JSON"),
        ("bad_list.json", '["a"]', "non-empty JSON list of integers"),
        ("bad_int.txt", "1, nope", "invalid integer token ID"),
    ]
    for filename, content, pattern in bad_tok_files:
        path = tmp_path / filename
        path.write_text(content, encoding="utf-8")
        with pytest.raises(GoldenError, match=pattern):
            _load_tokens_file(path)


def test_activations_cuda_parity_with_fake_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = FakeTorch(cuda_available=True)
    monkeypatch.setattr(activations_mod, "_TORCH", fake_torch)
    monkeypatch.setattr(activations_mod, "safe_open", fake_safe_open)

    ckpt_dir = tmp_path / "dense_ckpt"
    weights = _build_synthetic_weights(seed=77)
    cfg = _synthetic_config()
    cfg["text_config"]["final_logit_softcapping"] = 10.0
    _write_checkpoint(ckpt_dir, weights, config=cfg)

    cpu_dir = tmp_path / "dense_cpu"
    cuda_dir = tmp_path / "dense_cuda"
    capture_runner_eval_package(ckpt_dir, cpu_dir, token_ids=TEST_TOKENS, max_logit_rows=4, device="cpu")
    capture_runner_eval_package(ckpt_dir, cuda_dir, token_ids=TEST_TOKENS, max_logit_rows=4, device="cuda")

    cpu_tensors = _load_package_tensors(cpu_dir)
    cuda_tensors = _load_package_tensors(cuda_dir)
    assert set(cpu_tensors) == set(cuda_tensors)
    for key, cpu_val in cpu_tensors.items():
        if np.issubdtype(cpu_val.dtype, np.integer):
            assert np.array_equal(cuda_tensors[key], cpu_val), key
        else:
            np.testing.assert_allclose(cuda_tensors[key], cpu_val, rtol=1e-4, atol=1e-4, err_msg=key)
    assert fake_torch.backends.cuda.matmul.allow_tf32 is True
    assert fake_torch.cuda.empty_cache_calls >= 2

    weight_map = load_checkpoint_weight_map(ckpt_dir)
    rows_bf16 = _bf16(np.ones((2, HIDDEN_SIZE), dtype=np.float32) * 0.25)
    cpu_rows = eval_lm_head_rows_streaming(weight_map, EMBED_TOKENS_TENSOR, rows_bf16, softcap=10.0, device="cpu")
    cuda_rows = eval_lm_head_rows_streaming(weight_map, EMBED_TOKENS_TENSOR, rows_bf16, softcap=10.0, device="cuda")
    np.testing.assert_allclose(cuda_rows, cpu_rows, rtol=1e-5, atol=1e-5)

    uncapped_cpu = _eval_lm_head_streaming(
        weight_map, rows_bf16, np.array([TEST_TOKENS[1]], dtype=np.int32), softcap=0.0, logit_start=None
    )
    uncapped_cuda = _eval_lm_head_streaming_cuda(
        weight_map, rows_bf16, np.array([TEST_TOKENS[1]], dtype=np.int32), softcap=0.0, logit_start=None
    )
    np.testing.assert_allclose(
        uncapped_cuda.ref_target_logprobs, uncapped_cpu.ref_target_logprobs, rtol=1e-5, atol=1e-5
    )

    empty_cos, empty_sin, rot_pairs = _build_rope_tables_cuda(
        4, SWA_HEAD_DIM, rope_theta=10000.0, partial_rotary_factor=0.0, device=cast(Any, "cuda")
    )
    assert rot_pairs == 0
    assert empty_cos.shape == (4, 0)
    sample_q: Any = FakeTensor(np.ones((4, NUM_HEADS, SWA_HEAD_DIM), dtype=np.float32))
    assert _apply_rope_cuda(sample_q, empty_cos, empty_sin, 0) is sample_q


def test_activations_cuda_error_paths_with_fake_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = FakeTorch(cuda_available=True)
    monkeypatch.setattr(activations_mod, "_TORCH", fake_torch)
    monkeypatch.setattr(activations_mod, "safe_open", fake_safe_open)

    missing_shard = tmp_path / "missing.safetensors"
    with contextlib.ExitStack() as stack, pytest.raises(GoldenError, match="missing safetensors shard"):
        _open_shard_pt(stack, missing_shard)

    corrupt_shard = tmp_path / "corrupt.safetensors"
    corrupt_shard.write_bytes(b"not-safetensors")
    with contextlib.ExitStack() as stack, pytest.raises(GoldenError, match="invalid safetensors file"):
        _open_shard_pt(stack, corrupt_shard)

    bad_shard = tmp_path / "bad_cuda.safetensors"
    save_file(
        {
            "int_t": np.ones((VOCAB_SIZE, HIDDEN_SIZE), dtype=np.int32),
            "narrow_t": _bf16(np.ones((VOCAB_SIZE, HIDDEN_SIZE // 2), dtype=np.float32)),
            EMBED_TOKENS_TENSOR: np.full((VOCAB_SIZE, HIDDEN_SIZE), np.nan, dtype=np.float32),
        },
        str(bad_shard),
    )
    bad_map = {"int_t": bad_shard, "narrow_t": bad_shard, EMBED_TOKENS_TENSOR: bad_shard}
    cuda_dev: Any = "cuda"
    with contextlib.ExitStack() as stack:
        readers = {bad_shard: _open_shard_pt(stack, bad_shard)}
        with pytest.raises(GoldenError, match="unsupported dtype"):
            _load_pt_tensor(readers, bad_map, "int_t", cuda_dev)

    rows_bf16 = _bf16(np.ones((2, HIDDEN_SIZE), dtype=np.float32) * 0.25)
    with pytest.raises(GoldenError, match="unsupported dtype"):
        eval_lm_head_rows_streaming(bad_map, "int_t", rows_bf16, device="cuda")
    with pytest.raises(GoldenError, match="incompatible with width"):
        eval_lm_head_rows_streaming(bad_map, "narrow_t", rows_bf16, device="cuda")

    nan_targets = np.array([1], dtype=np.int32)
    with pytest.raises(GoldenError, match="non-finite"):
        _eval_lm_head_streaming_cuda(bad_map, rows_bf16, nan_targets, softcap=0.0, logit_start=None)

    ckpt_dir = tmp_path / "dense_proj_ckpt"
    weights = _build_synthetic_weights(seed=79)
    cfg = _synthetic_config()
    _write_checkpoint(ckpt_dir, weights, config=cfg)
    parsed_cfg = parse_gemma4_text_config(ckpt_dir)
    for bad_proj_key, bad_rows in (
        ("self_attn.q_proj.weight", NUM_HEADS * SWA_HEAD_DIM - 1),
        ("self_attn.k_proj.weight", SWA_KV_HEADS * SWA_HEAD_DIM - 1),
        ("self_attn.v_proj.weight", SWA_KV_HEADS * SWA_HEAD_DIM - 1),
    ):
        bad_w = dict(weights)
        bad_w[f"{MODEL_PREFIX}.layers.0.{bad_proj_key}"] = _bf16(np.zeros((bad_rows, HIDDEN_SIZE), dtype=np.float32))
        bad_proj_dir = tmp_path / f"bad_{bad_proj_key.replace('.', '_')}"
        _write_checkpoint(bad_proj_dir, bad_w, config=cfg)
        bad_proj_map = load_checkpoint_weight_map(bad_proj_dir)
        with pytest.raises(GoldenError, match="output width"):
            run_gemma4_target_forward(bad_proj_dir, parsed_cfg, bad_proj_map, TEST_TOKENS, device="cuda")
