"""Tests for streaming FP64 Hessian calibration accumulation and sharded packaging."""

from __future__ import annotations

from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
from safetensors import safe_open

from warp_golden.calibration import (
    LAYER_CALIBRATION_PROJECTIONS,
    HessianAccumulator,
    finalize_calibration_package,
    layer_shard_filename,
    write_layer_calibration_shard,
)
from warp_golden.package import GoldenError, verify_package


def test_hessian_accumulator_matches_naive_fp64() -> None:
    rng = np.random.default_rng(2026)
    dim = 24
    batch1 = rng.normal(0.0, 1.5, size=(13, dim)).astype(ml_dtypes.bfloat16)
    batch2 = rng.normal(0.0, 2.0, size=(3, 7, dim)).astype(np.float32)  # 3D [B, S, D]
    batch3 = rng.normal(-0.5, 0.75, size=(5, dim)).astype(np.float64)

    acc = HessianAccumulator(dim)
    acc.update(batch1)
    acc.update(batch2)
    acc.update(batch3)

    all_rows = np.vstack(
        [
            batch1.astype(np.float64),
            batch2.reshape(-1, dim).astype(np.float64),
            batch3,
        ]
    )
    expected_h = 2.0 * (all_rows.T @ all_rows)
    expected_absmean = np.mean(np.abs(all_rows), axis=0)
    expected_absmax = np.max(np.abs(all_rows), axis=0)

    assert acc.dim == dim
    assert acc.num_tokens == all_rows.shape[0]
    assert np.allclose(acc.hessian_f64, expected_h, rtol=1e-13, atol=1e-12)
    assert np.allclose(acc.act_absmean_f64, expected_absmean, rtol=1e-14, atol=1e-14)
    assert np.array_equal(acc.act_absmax_f64, expected_absmax)

    exported = acc.export("layers.0.mlp_in")
    assert set(exported) == {
        "layers.0.mlp_in.H",
        "layers.0.mlp_in.act_absmean",
        "layers.0.mlp_in.act_absmax",
        "layers.0.mlp_in.num_tokens",
    }
    h_f32 = exported["layers.0.mlp_in.H"]
    assert h_f32.dtype == np.dtype(np.float32)
    assert h_f32.shape == (dim, dim)
    assert np.array_equal(h_f32, h_f32.T)
    assert np.allclose(h_f32, expected_h.astype(np.float32), rtol=1e-6, atol=1e-5)
    assert exported["layers.0.mlp_in.act_absmean"].dtype == np.dtype(np.float32)
    assert exported["layers.0.mlp_in.act_absmax"].dtype == np.dtype(np.float32)
    assert exported["layers.0.mlp_in.num_tokens"].dtype == np.dtype(np.int32)
    assert exported["layers.0.mlp_in.num_tokens"].tolist() == [all_rows.shape[0]]


def test_hessian_accumulator_negative_controls() -> None:
    with pytest.raises(GoldenError, match="positive integer"):
        HessianAccumulator(0)
    with pytest.raises(GoldenError, match="positive integer"):
        HessianAccumulator(-4)

    acc = HessianAccumulator(8)
    with pytest.raises(GoldenError, match="empty HessianAccumulator"):
        acc.export()
    with pytest.raises(GoldenError, match="before accumulating"):
        _ = acc.act_absmean_f64
    with pytest.raises(GoldenError, match="last dim 8"):
        acc.update(np.ones((4, 16), dtype=np.float32))
    with pytest.raises(GoldenError, match="ndim >= 2"):
        acc.update(np.ones((8,), dtype=np.float32))
    with pytest.raises(GoldenError, match="zero rows"):
        acc.update(np.empty((0, 8), dtype=np.float32))
    with pytest.raises(GoldenError, match="non-finite"):
        acc.update(np.array([[1.0] * 7 + [float("nan")]], dtype=np.float32))
    with pytest.raises(GoldenError, match="non-finite"):
        acc.update(np.array([[1.0] * 7 + [float("inf")]], dtype=np.float32))


def test_sharded_layer_calibration_package_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    cal_dir = tmp_path / "cal_pkg"
    dims = {"mlp_in": 16, "down_in": 32, "attn_in": 16, "o_in": 24}

    shards = []
    for layer_idx in range(4):
        accs: dict[str, HessianAccumulator] = {}
        for proj_name in LAYER_CALIBRATION_PROJECTIONS:
            acc = HessianAccumulator(dims[proj_name])
            acc.update(rng.normal(0.0, 1.0, size=(12, dims[proj_name])).astype(np.float32))
            acc.update(rng.normal(0.0, 1.0, size=(8, dims[proj_name])).astype(np.float32))
            accs[proj_name] = acc
        shards.append(write_layer_calibration_shard(cal_dir, layer_idx, accs))

    manifest = finalize_calibration_package(
        cal_dir,
        shards,
        repo_id="perplexity-ai/pplx-decider-flash-v1.3",
        revision="test-rev",
        metadata={"samples": "20", "num_layers": "4"},
    )
    assert verify_package(cal_dir) == manifest
    assert manifest["metadata"] == {"samples": "20", "num_layers": "4"}
    assert list(manifest["files_sha256"]) == [layer_shard_filename(i) for i in range(4)]
    assert len(manifest["tensors"]) == 4 * len(LAYER_CALIBRATION_PROJECTIONS) * 4

    with safe_open(str(cal_dir / "layer_02.safetensors"), framework="numpy") as reader:
        h = reader.get_tensor("layers.2.down_in.H")
        n = reader.get_tensor("layers.2.down_in.num_tokens")
        assert h.shape == (32, 32)
        assert h.dtype == np.dtype(np.float32)
        assert np.array_equal(h, h.T)
        assert n.tolist() == [20]

    # Negative controls: duplicate shard and empty shard list fail finalize.
    with pytest.raises(GoldenError, match="duplicate calibration shard"):
        finalize_calibration_package(cal_dir, [shards[0], shards[0]], repo_id="r", revision="v")
    with pytest.raises(GoldenError, match="shards must be non-empty"):
        finalize_calibration_package(cal_dir, [], repo_id="r", revision="v")

    # Red control: single-byte tamper in layer_03.safetensors fails verify_package.
    shard3 = cal_dir / "layer_03.safetensors"
    raw = bytearray(shard3.read_bytes())
    raw[-1] ^= 0x01
    shard3.write_bytes(bytes(raw))
    with pytest.raises(GoldenError, match="SHA-256 mismatch"):
        verify_package(cal_dir)
