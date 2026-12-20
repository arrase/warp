"""Tests for pure-NumPy Gemma 4 activation capture and FP64 reference generation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from warp_golden.activations import (
    STUDENT_T_SEED,
    _apply_rope,
    _gelu_pytorch_tanh,
    _rms_norm,
    capture_activations_package,
)
from warp_golden.cli import run_cli
from warp_golden.package import (
    CONFIG_FILENAME,
    EMBED_TOKENS_TENSOR,
    FINAL_NORM_TENSOR,
    INDEX_SAFETENSORS_FILENAME,
    MODEL_PREFIX,
    SINGLE_SAFETENSORS_FILENAME,
    TENSORS_FILENAME,
    GoldenError,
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
