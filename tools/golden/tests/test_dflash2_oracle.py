"""Headless pytest unit tests for Phase 23 DFlash 2 golden oracle and vocabulary calibrator."""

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

import warp_golden.dflash2_oracle as dflash2_oracle_mod
from warp_golden.cli import run_cli as run_golden_cli
from warp_golden.dflash2_oracle import (
    DFLASH2_ARCHITECTURE,
    DFLASH2_EXPECTED_TENSOR_COUNT,
    DFLASH2_HF_CACHE_MODEL_DIR,
    DFLASH2_RING_SLACK,
    QWEN4_DFLASH2_MASK_TOKEN_ID,
    QWEN4_DFLASH2_TARGET_LAYER_IDS,
    DFlash2ForwardOptions,
    _load_padded_shortlist_rows,
    _resolve_target_embed_and_lm_head,
    build_synthetic_dflash2_weights,
    candidate_path_ref,
    capture_dflash2_trace_package,
    dflash2_forward_block_ref,
    dyn_conv2_post_add_ref,
    dyn_conv2_pre_ref,
    expected_dflash2_tensor_shapes,
    head_topk_shortlist_fp8_ref,
    load_dflash2_weights,
    make_synthetic_dflash2_config,
    pack_tap_commit_ref,
    parse_dflash2_config,
    parse_dflash2_config_dict,
    philox_uniform_f32,
    quantize_lm_head_fp8_dequant_ref,
    ring_sliding_window_attn_ref,
    rmsnorm_ref,
    rope_neox_1d_ref,
    validate_dflash2_checkpoint_tensors,
    validate_qwen4_dflash2_config,
)
from warp_golden.dflash2_vocab_capture import (
    ASCII_BYTE_COUNT,
    DFLASH2_SHORTLIST_BASE_SIZE,
    DFLASH2_SHORTLIST_PADDED_ROWS,
    QWEN4_DFLASH2_VOCAB_SIZE,
    QWEN4_SPECIAL_CONTROL_IDS,
    calibrate_dflash2_shortlist,
    export_dflash2_shortlist,
    format_shortlist_text,
    padded_shortlist_rows,
    parse_shortlist_binary,
    parse_shortlist_text,
    serialize_shortlist_binary,
    validate_shortlist_ids,
)
from warp_golden.dflash2_vocab_capture import (
    run_cli as run_vocab_cli,
)
from warp_golden.package import (
    CONFIG_FILENAME,
    SINGLE_SAFETENSORS_FILENAME,
    TENSORS_FILENAME,
    GoldenError,
    load_checkpoint_weight_map,
    to_bf16,
    verify_package,
)
from warp_golden.qwen4_vit_oracle import resolve_default_qwen4_35b_snapshot
from warp_golden.vision_oracle import resolve_hf_cache_snapshot


def _qwen4_dflash2_config_dict() -> dict[str, Any]:
    return {
        "architectures": [DFLASH2_ARCHITECTURE],
        "num_hidden_layers": 5,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "is_causal": True,
        "layer_types": ["sliding_attention"] * 5,
        "sliding_window": 2048,
        "rms_norm_eps": 1e-6,
        "use_gemma_norm": False,
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_sink_bias": False,
        "rope_theta": 10000000,
        "partial_rotary_factor": 1.0,
        "rope_parameters": {
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
        },
        "rope_is_neox_style": True,
        "vocab_size": QWEN4_DFLASH2_VOCAB_SIZE,
        "block_size": 8,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": list(QWEN4_DFLASH2_TARGET_LAYER_IDS),
            "mask_token_id": QWEN4_DFLASH2_MASK_TOKEN_ID,
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
            "projector_type": None,
            "attention_sink_bias": False,
            "attention_value_scale": None,
        },
    }


def test_parse_dflash2_config_valid_nested_rope_and_negative_controls() -> None:
    cfg = parse_dflash2_config_dict(_qwen4_dflash2_config_dict())
    validate_qwen4_dflash2_config(cfg)
    assert cfg.is_causal is True
    assert cfg.use_gemma_norm is False
    assert cfg.num_conv_groups == 128
    assert cfg.kv_ring_capacity == 2048 + DFLASH2_RING_SLACK
    expected_shapes = expected_dflash2_tensor_shapes(cfg)
    assert len(expected_shapes) == DFLASH2_EXPECTED_TENSOR_COUNT
    assert expected_shapes["layers.0.attention_conv.base_kernel"] == (2, 2, 2048)
    assert expected_shapes["layers.0.mlp_conv.base_kernel"] == (2, 2, 2048)

    # Parse rope_theta strictly from nested rope_parameters when top-level rope_theta is absent.
    nested_only = _qwen4_dflash2_config_dict()
    del nested_only["rope_theta"]
    cfg_nested = parse_dflash2_config_dict(nested_only)
    assert cfg_nested.rope_theta == 1e7

    # Parse rope_theta strictly from top-level when rope_parameters is absent.
    top_only = _qwen4_dflash2_config_dict()
    del top_only["rope_parameters"]
    cfg_top = parse_dflash2_config_dict(top_only)
    assert cfg_top.rope_theta == 1e7

    # Negative controls: wrong block_size, wrong conv_kernel_size, use_gemma_norm=True, partial RoPE, wrong arch.
    bad_block = _qwen4_dflash2_config_dict()
    bad_block["block_size"] = 4
    bad_block["dflash_config"]["block_size"] = 4
    with pytest.raises(GoldenError, match="block_size"):
        parse_dflash2_config_dict(bad_block)

    bad_conv = _qwen4_dflash2_config_dict()
    bad_conv["dflash_config"]["conv_kernel_size"] = 4
    with pytest.raises(GoldenError, match="conv_kernel_size"):
        parse_dflash2_config_dict(bad_conv)

    bad_norm = _qwen4_dflash2_config_dict()
    bad_norm["use_gemma_norm"] = True
    with pytest.raises(GoldenError, match="use_gemma_norm"):
        parse_dflash2_config_dict(bad_norm)

    bad_rope = _qwen4_dflash2_config_dict()
    bad_rope["partial_rotary_factor"] = 0.25
    with pytest.raises(GoldenError, match="partial_rotary_factor"):
        parse_dflash2_config_dict(bad_rope)

    bad_theta_conflict = _qwen4_dflash2_config_dict()
    bad_theta_conflict["rope_parameters"]["rope_theta"] = 500000.0
    with pytest.raises(GoldenError, match="conflicting rope_theta"):
        parse_dflash2_config_dict(bad_theta_conflict)

    bad_arch = _qwen4_dflash2_config_dict()
    bad_arch["architectures"] = ["Qwen3ForCausalLM"]
    with pytest.raises(GoldenError, match="architectures"):
        parse_dflash2_config_dict(bad_arch)


def test_cached_real_dflash2_checkpoint_config_and_81_tensors() -> None:
    # If the real RadixArk/Qwen4-35B-A3B-Dflash2 snapshot is cached locally, validate config + all 81 tensors.
    try:
        cached_dir = resolve_hf_cache_snapshot(DFLASH2_HF_CACHE_MODEL_DIR)
    except GoldenError:
        cached_dir = None
    if cached_dir is not None and (cached_dir / CONFIG_FILENAME).is_file():
        real_cfg = parse_dflash2_config(cached_dir)
        validate_qwen4_dflash2_config(real_cfg)
        if (cached_dir / SINGLE_SAFETENSORS_FILENAME).is_file():
            validated_real = validate_dflash2_checkpoint_tensors(real_cfg, load_checkpoint_weight_map(cached_dir))
            assert len(validated_real) == DFLASH2_EXPECTED_TENSOR_COUNT
            assert validated_real["layers.0.attention_conv.base_kernel"] == (2, 2, 2048)
            assert validated_real["layers.4.mlp_conv.base_kernel"] == (2, 2, 2048)


def test_validate_81_dflash2_checkpoint_tensors(tmp_path: Path) -> None:
    # Build a tiny L=5 checkpoint (6 + 15*5 = 81 tensors) and verify exact schema + negative controls.
    cfg_dict = _qwen4_dflash2_config_dict()
    cfg_dict.update(
        {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "sliding_window": 16,
            "vocab_size": 64,
        }
    )
    cfg_dict["dflash_config"].update(
        {
            "mask_token_id": 61,
            "conv_group_size": 16,
            "selector_rank": 16,
            "selector_top_k": 8,
        }
    )
    cfg = parse_dflash2_config_dict(cfg_dict)
    shapes = expected_dflash2_tensor_shapes(cfg)
    assert len(shapes) == DFLASH2_EXPECTED_TENSOR_COUNT
    assert shapes["layers.0.attention_conv.base_kernel"] == (2, 2, 32)
    assert shapes["layers.4.mlp_conv.base_kernel"] == (2, 2, 32)

    tensors = {name: np.zeros(shape, dtype=ml_dtypes.bfloat16) for name, shape in shapes.items()}
    ckpt_dir = tmp_path / "df2_ckpt"
    ckpt_dir.mkdir()
    save_file(tensors, str(ckpt_dir / SINGLE_SAFETENSORS_FILENAME))
    validated = validate_dflash2_checkpoint_tensors(cfg, load_checkpoint_weight_map(ckpt_dir))
    assert len(validated) == DFLASH2_EXPECTED_TENSOR_COUNT
    loaded = load_dflash2_weights(ckpt_dir, cfg)
    assert loaded.layers[0].attn_conv_base.shape == (2, 2, 32)
    assert loaded.layers[4].mlp_conv_base.shape == (2, 2, 32)

    # Reject missing tensor.
    missing_dir = tmp_path / "df2_missing"
    missing_dir.mkdir()
    partial = dict(tensors)
    del partial["layers.4.mlp_conv.base_kernel"]
    save_file(partial, str(missing_dir / SINGLE_SAFETENSORS_FILENAME))
    with pytest.raises(GoldenError, match="missing"):
        validate_dflash2_checkpoint_tensors(cfg, load_checkpoint_weight_map(missing_dir))

    # Reject non-BF16 dtype.
    bad_dtype_dir = tmp_path / "df2_bad_dtype"
    bad_dtype_dir.mkdir()
    bad_dtype = dict(tensors)
    bad_dtype["fc.weight"] = np.zeros(shapes["fc.weight"], dtype=np.float32)
    save_file(bad_dtype, str(bad_dtype_dir / SINGLE_SAFETENSORS_FILENAME))
    with pytest.raises(GoldenError, match="BF16"):
        validate_dflash2_checkpoint_tensors(cfg, load_checkpoint_weight_map(bad_dtype_dir))

    # Reject wrong shape (including stale 2D [4, H] base_kernel instead of real 3D [2, 2, H]).
    bad_shape_dir = tmp_path / "df2_bad_shape"
    bad_shape_dir.mkdir()
    bad_shape = dict(tensors)
    bad_shape["fc.weight"] = np.zeros((32, 32), dtype=ml_dtypes.bfloat16)
    save_file(bad_shape, str(bad_shape_dir / SINGLE_SAFETENSORS_FILENAME))
    with pytest.raises(GoldenError, match="shape"):
        validate_dflash2_checkpoint_tensors(cfg, load_checkpoint_weight_map(bad_shape_dir))

    bad_base2d_dir = tmp_path / "df2_bad_base2d"
    bad_base2d_dir.mkdir()
    bad_base2d = dict(tensors)
    bad_base2d["layers.0.attention_conv.base_kernel"] = np.zeros((4, 32), dtype=ml_dtypes.bfloat16)
    save_file(bad_base2d, str(bad_base2d_dir / SINGLE_SAFETENSORS_FILENAME))
    with pytest.raises(GoldenError, match="shape"):
        validate_dflash2_checkpoint_tensors(cfg, load_checkpoint_weight_map(bad_base2d_dir))


def test_rmsnorm_direct_weight_and_rope_neox_1d() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 2.0, size=(4, 16))
    # Direct * w RMSNorm (use_gemma_norm=False): zero weights MUST yield exact zeros (unlike (1 + w)).
    assert np.array_equal(rmsnorm_ref(x, np.zeros(16)), np.zeros_like(x))
    w = rng.uniform(0.5, 1.5, size=(16,))
    expected = (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)) * w
    assert np.allclose(rmsnorm_ref(x, w, eps=1e-6), expected, rtol=0.0, atol=1e-14)

    # Full-head 1D NeoX RoPE: pos=0 is identity, all positions preserve L2 norm.
    q = rng.normal(0.0, 1.0, size=(5, 4, 16))
    positions = np.array([0, 1, 7, 1024, 99999], dtype=np.int64)
    q_rot = rope_neox_1d_ref(q, positions, theta=1e7)
    assert np.allclose(q_rot[0], q[0], rtol=0.0, atol=1e-15)
    assert np.allclose(np.linalg.norm(q_rot, axis=-1), np.linalg.norm(q, axis=-1), rtol=0.0, atol=1e-13)
    assert not np.allclose(q_rot[1:], q[1:])


def test_dyn_conv2_t0_zero_padding_and_post_residual() -> None:
    rng = np.random.default_rng(22)
    block_size, hidden, group_size = 8, 32, 16
    groups = hidden // group_size
    xn = rng.normal(0.0, 1.0, size=(block_size, hidden))
    base_3d = rng.normal(0.0, 0.5, size=(2, 2, hidden))
    base = base_3d.reshape(4, hidden)
    dyn = rng.normal(0.0, 0.5, size=(block_size, 4 * groups))

    pre = dyn_conv2_pre_ref(xn, base_3d, dyn, conv_group_size=group_size)
    # 3D (2, 2, H) C-order [0,0]=pre tap0, [0,1]=pre tap1, [1,0]=post tap0, [1,1]=post tap1 matches (4, H) identically.
    assert np.array_equal(pre, dyn_conv2_pre_ref(xn, base, dyn, conv_group_size=group_size))
    # Row t == 0 MUST ignore base[0, 1] and dyn[0, groups:2*groups] (strictly zero-padded).
    base_mut = base_3d.copy()
    base_mut[0, 1] += 100.0
    dyn_mut = dyn.copy()
    dyn_mut[0, groups : 2 * groups] += 50.0
    pre_mut = dyn_conv2_pre_ref(xn, base_mut, dyn_mut, conv_group_size=group_size)
    assert np.array_equal(pre[0], pre_mut[0])
    assert not np.allclose(pre[1:], pre_mut[1:])

    # Explicit elementwise check for group sharing at t == 0 and t == 3.
    for c in range(hidden):
        g = c // group_size
        assert math.isclose(pre[0, c], (base_3d[0, 0, c] + dyn[0, g]) * xn[0, c], rel_tol=0.0, abs_tol=1e-14)
        exp_t3 = (base_3d[0, 0, c] + dyn[3, g]) * xn[3, c] + (base_3d[0, 1, c] + dyn[3, groups + g]) * xn[2, c]
        assert math.isclose(pre[3, c], exp_t3, rel_tol=0.0, abs_tol=1e-14)

    # Post-sublayer conv2 + residual add: t == 0 also ignores base[1, 1] and dyn[0, 3*groups:4*groups].
    x_res = rng.normal(0.0, 1.0, size=(block_size, hidden))
    sub_out = rng.normal(0.0, 1.0, size=(block_size, hidden))
    post = dyn_conv2_post_add_ref(x_res, sub_out, base_3d, dyn, conv_group_size=group_size)
    assert np.array_equal(post, dyn_conv2_post_add_ref(x_res, sub_out, base, dyn, conv_group_size=group_size))
    base_mut3 = base_3d.copy()
    base_mut3[1, 1] -= 100.0
    dyn_mut3 = dyn.copy()
    dyn_mut3[0, 3 * groups : 4 * groups] -= 50.0
    post_mut3 = dyn_conv2_post_add_ref(x_res, sub_out, base_mut3, dyn_mut3, conv_group_size=group_size)
    assert np.array_equal(post[0], post_mut3[0])
    assert not np.allclose(post[1:], post_mut3[1:])


def test_ring_sliding_window_attn_causal_vs_noncausal_and_ring_wrap() -> None:
    rng = np.random.default_rng(33)
    block_size, n_heads, n_kv, hd = 8, 4, 2, 8
    window = 12
    cap = window + DFLASH2_RING_SLACK
    pos0 = cap - 3  # Forces circular wrap inside the 8-token draft block.
    min_pos_matched = pos0 - 4  # At t == B-1 (7), pos0 + 7 - 12 + 1 == pos0 - 4 == min_pos_matched.

    k_ring = rng.normal(0.0, 1.0, size=(cap, n_kv, hd))
    v_ring = rng.normal(0.0, 1.0, size=(cap, n_kv, hd))
    q = rng.normal(0.0, 1.0, size=(block_size, n_heads, hd))
    scale = 1.0 / math.sqrt(float(hd))

    out_causal = ring_sliding_window_attn_ref(
        q, k_ring, v_ring, pos0, min_pos_matched, window, is_causal=True, attn_scale=scale
    )
    out_noncausal = ring_sliding_window_attn_ref(
        q, k_ring, v_ring, pos0, min_pos_matched, window, is_causal=False, attn_scale=scale
    )

    # Causal vs non-causal MUST differ on rows 0..B-2 (future block tokens masked when is_causal=True).
    for t in range(block_size - 1):
        assert not np.allclose(out_causal[t], out_noncausal[t], rtol=0.0, atol=1e-4)
    # At t == B-1 with min_pos = pos0 - 4, both see the exact same [pos0 - 4, pos0 + 8).
    assert np.allclose(out_causal[-1], out_noncausal[-1], rtol=0.0, atol=1e-13)

    # With min_pos = pos0 - 5, causal slides row_lo to pos0 - 4 at t == B-1 while non-causal keeps pos0 - 5.
    out_causal_wide = ring_sliding_window_attn_ref(
        q, k_ring, v_ring, pos0, pos0 - 5, window, is_causal=True, attn_scale=scale
    )
    out_noncausal_wide = ring_sliding_window_attn_ref(
        q, k_ring, v_ring, pos0, pos0 - 5, window, is_causal=False, attn_scale=scale
    )
    assert np.allclose(out_causal_wide[-1], out_causal[-1], rtol=0.0, atol=1e-14)
    assert not np.allclose(out_causal_wide[-1], out_noncausal_wide[-1], rtol=0.0, atol=1e-4)

    # Poisoning ring cells strictly older than min_pos MUST leave outputs bit-identical (PrefixCache safety).
    k_poison = k_ring.copy()
    v_poison = v_ring.copy()
    stale_slot = (min_pos_matched - 1) % cap
    k_poison[stale_slot] += 1000.0
    v_poison[stale_slot] -= 1000.0
    out_after_poison = ring_sliding_window_attn_ref(
        q, k_poison, v_poison, pos0, min_pos_matched, window, is_causal=True, attn_scale=scale
    )
    assert np.array_equal(out_causal, out_after_poison)


def test_head_topk_shortlist_sentinel_skip_and_lower_id_tie_break() -> None:
    vocab, hidden = 64, 16
    lm_head = np.zeros((vocab, hidden), dtype=np.float64)
    # Place equal-score rows at IDs 42, 12, 5, 30; place a huge score at unlisted ID 60.
    lm_head[42, 0] = 3.0
    lm_head[12, 0] = 3.0
    lm_head[5, 0] = 3.0
    lm_head[30, 0] = 3.0
    lm_head[17, 0] = 5.0
    lm_head[60, 0] = 999.0  # Unlisted: MUST NOT appear in shortlist top-k.

    # Unsorted order in row_ids_padded with -1 sentinels interleaved and padded to 128.
    row_ids = np.full((128,), -1, dtype=np.int32)
    row_ids[0] = 42
    row_ids[1] = -1
    row_ids[2] = 12
    row_ids[3] = 5
    row_ids[4] = 30
    row_ids[5] = 17
    row_ids[6:20] = np.array([1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16], dtype=np.int32)

    norm_rows = np.zeros((2, hidden), dtype=np.float64)
    norm_rows[0, 0] = 1.0
    norm_rows[1, 0] = 2.0

    topk_ids, topk_logits = head_topk_shortlist_fp8_ref(norm_rows, lm_head, row_ids, top_k=5)
    assert topk_ids.shape == (2, 5)
    # Highest score is ID 17 (5.0), then tied 3.0 broken strictly by ascending token_id: 5, 12, 30, 42.
    assert topk_ids[0].tolist() == [17, 5, 12, 30, 42]
    assert topk_ids[1].tolist() == [17, 5, 12, 30, 42]
    assert np.allclose(topk_logits[0], [5.0, 3.0, 3.0, 3.0, 3.0], atol=1e-14)
    assert np.allclose(topk_logits[1], [10.0, 6.0, 6.0, 6.0, 6.0], atol=1e-14)
    assert 60 not in topk_ids

    # Negative controls: duplicate valid ID and out-of-range ID.
    bad_dup = row_ids.copy()
    bad_dup[1] = 42
    with pytest.raises(GoldenError, match="duplicate"):
        head_topk_shortlist_fp8_ref(norm_rows, lm_head, bad_dup, top_k=5)

    bad_oob = row_ids.copy()
    bad_oob[1] = vocab
    with pytest.raises(GoldenError, match="out-of-range"):
        head_topk_shortlist_fp8_ref(norm_rows, lm_head, bad_oob, top_k=5)


def test_candidate_path_bilinear_scoring_and_lse_cancellation_invariance() -> None:
    rng = np.random.default_rng(44)
    num_drafts, top_k, rank, vocab = 7, 8, 16, 64
    top_ids = np.vstack([rng.choice(vocab, size=top_k, replace=False) for _ in range(num_drafts)]).astype(np.int32)
    top_logits = rng.normal(0.0, 2.0, size=(num_drafts, top_k))
    h_proj = rng.normal(0.0, 0.5, size=(num_drafts, rank))
    pred_cb = to_bf16(rng.normal(0.0, 0.5, size=(vocab, rank)))
    succ_cb = to_bf16(rng.normal(0.0, 0.5, size=(vocab, rank)))
    anchor_id = 9

    # Exact manual bilinear score check on position 0 and chained position 1.
    greedy = candidate_path_ref(top_ids, top_logits, h_proj, pred_cb, succ_cb, anchor_id, temperature=0.0)
    pred0 = pred_cb[anchor_id].astype(np.float64)
    for k in range(top_k):
        cand = int(top_ids[0, k])
        exp_score = top_logits[0, k] + float(np.sum((pred0 * h_proj[0]) * succ_cb[cand].astype(np.float64)))
        assert math.isclose(greedy.selected_scores[0, k], exp_score, rel_tol=0.0, abs_tol=1e-13)
    assert greedy.selected_tokens[0] == top_ids[0, int(np.argmax(greedy.selected_scores[0]))]
    assert np.allclose(np.sum(greedy.selected_q_probs, axis=-1), 1.0, atol=1e-15)

    # Exact LSE cancellation invariance: shifting every row by arbitrary -LSE[p] leaves greedy & stochastic invariant.
    lse_shift = rng.uniform(5.0, 50.0, size=(num_drafts, 1))
    shifted_logits = top_logits - lse_shift

    greedy_shifted = candidate_path_ref(top_ids, shifted_logits, h_proj, pred_cb, succ_cb, anchor_id, temperature=0.0)
    assert np.array_equal(greedy.selected_tokens, greedy_shifted.selected_tokens)
    assert np.allclose(greedy.selected_q_probs, greedy_shifted.selected_q_probs, rtol=0.0, atol=1e-14)
    assert np.allclose(greedy.selected_conf, greedy_shifted.selected_conf, rtol=0.0, atol=1e-14)

    stoch = candidate_path_ref(
        top_ids, top_logits, h_proj, pred_cb, succ_cb, anchor_id, temperature=0.75, seed=12345, pos0=100
    )
    stoch_shifted = candidate_path_ref(
        top_ids, shifted_logits, h_proj, pred_cb, succ_cb, anchor_id, temperature=0.75, seed=12345, pos0=100
    )
    assert np.array_equal(stoch.selected_tokens, stoch_shifted.selected_tokens)
    assert np.allclose(stoch.selected_q_probs, stoch_shifted.selected_q_probs, rtol=0.0, atol=1e-13)
    assert np.allclose(np.sum(stoch.selected_q_probs, axis=-1), 1.0, atol=1e-13)

    # Philox uniform sanity: deterministic, bounded in [0, 1), distinct across steps/seeds.
    u0 = philox_uniform_f32(12345, 100)
    u1 = philox_uniform_f32(12345, 101)
    u_other = philox_uniform_f32(54321, 100)
    assert 0.0 <= u0 < 1.0
    assert 0.0 <= u1 < 1.0
    assert u0 == philox_uniform_f32(12345, 100)
    assert u0 != u1
    assert u0 != u_other


def test_forward_block_causal_sensitivity_and_synthetic_package_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    cfg_causal = make_synthetic_dflash2_config(is_causal=True)
    cfg_noncausal = make_synthetic_dflash2_config(is_causal=False)
    weights = build_synthetic_dflash2_weights(cfg_causal, rng)
    assert weights.layers[0].attn_conv_base.shape == (2, 2, cfg_causal.hidden_size)
    assert weights.layers[0].mlp_conv_base.shape == (2, 2, cfg_causal.hidden_size)
    embed_tokens = to_bf16(rng.normal(0.0, 0.7, size=(cfg_causal.vocab_size, cfg_causal.hidden_size)))
    lm_head_bf16 = to_bf16(rng.normal(0.0, 0.4, size=(cfg_causal.vocab_size, cfg_causal.hidden_size)))
    _, _, lm_head_dequant = quantize_lm_head_fp8_dequant_ref(lm_head_bf16)

    taps = to_bf16(rng.normal(0.0, 0.8, size=(len(cfg_causal.target_layer_ids), 6, cfg_causal.hidden_size)))
    commit_pos = np.arange(6, dtype=np.int32)
    row_ids = np.full((128,), -1, dtype=np.int32)
    row_ids[:48] = np.arange(48, dtype=np.int32)

    commit_only = pack_tap_commit_ref(taps, weights, commit_pos, cfg_causal)
    assert commit_only.ctx_hidden.shape == (6, cfg_causal.hidden_size)
    assert commit_only.k_ring.shape == (
        cfg_causal.num_hidden_layers,
        cfg_causal.kv_ring_capacity,
        cfg_causal.num_key_value_heads,
        cfg_causal.head_dim,
    )

    res_causal = dflash2_forward_block_ref(
        taps, commit_pos, 7, 6, 0, weights, cfg_causal, embed_tokens, lm_head_dequant, row_ids
    )
    res_noncausal = dflash2_forward_block_ref(
        taps, commit_pos, 7, 6, 0, weights, cfg_noncausal, embed_tokens, lm_head_dequant, row_ids
    )
    assert np.array_equal(res_causal.ctx_hidden, res_noncausal.ctx_hidden)
    assert not np.allclose(res_causal.layer0_attn_out[:-1], res_noncausal.layer0_attn_out[:-1])
    assert not np.allclose(res_causal.final_norm, res_noncausal.final_norm)

    # Full synthetic package round-trip via Python API and CLI.
    pkg_a = tmp_path / "df2_pkg_a"
    pkg_b = tmp_path / "df2_pkg_b"
    manifest_a = capture_dflash2_trace_package(pkg_a, synthetic_fixture=True)
    assert run_golden_cli(["capture-dflash2-trace", "--synthetic-fixture", "--output", str(pkg_b)]) == 0
    manifest_b = verify_package(pkg_b)
    assert manifest_a["files_sha256"] == manifest_b["files_sha256"]

    with safe_open(str(pkg_a / TENSORS_FILENAME), framework="numpy") as reader:
        keys = set(reader.keys())
        for stage in (
            "ctx_hidden_f32",
            "layer0_pre_conv_f32",
            "layer0_attn_out_f32",
            "layer0_post_attn_f32",
            "layer0_mlp_out_f32",
            "final_norm_f32",
            "head_topk_ids_i32",
            "head_topk_logits_f32",
            "selector_h_f32",
            "selected_tokens_i32",
            "selected_q_ids_i32",
            "selected_q_probs_f32",
        ):
            assert f"greedy.{stage}" in keys
            assert f"stochastic.{stage}" in keys
        assert reader.get_tensor("greedy.selected_tokens_i32").shape == (7,)
        assert reader.get_tensor("greedy.head_topk_ids_i32").shape == (7, 8)
        assert reader.get_tensor("inputs.row_ids_padded_i32").shape == (128,)
        assert reader.get_tensor("weights.layers.0.attention_conv.base_kernel").shape == (2, 2, 32)
        assert reader.get_tensor("weights.layers.0.mlp_conv.base_kernel").shape == (2, 2, 32)
        assert "meta.temperature_f32" in keys
        assert "meta.seed_i32" in keys
        assert "meta.stochastic_temp_f32" not in keys


def test_synthetic_package_masks_high_bit_philox_seed_and_records_meta(tmp_path: Path) -> None:
    # High-bit seed (> 0x7FFFFFFF) MUST be masked to meta.seed_i32 BEFORE Philox sampling.
    high_seed = 0x80001234
    masked_seed = high_seed & 0x7FFFFFFF
    assert philox_uniform_f32(high_seed, 6) != philox_uniform_f32(masked_seed, 6)
    pkg_hi = tmp_path / "df2_pkg_high_seed"
    capture_dflash2_trace_package(pkg_hi, synthetic_fixture=True, seed=high_seed, temperature=0.75)
    with safe_open(str(pkg_hi / TENSORS_FILENAME), framework="numpy") as reader:
        recorded_seed = int(reader.get_tensor("meta.seed_i32")[0])
        recorded_temp = float(reader.get_tensor("meta.temperature_f32")[0])
        assert recorded_seed == masked_seed
        assert math.isclose(recorded_temp, 0.75, rel_tol=0.0, abs_tol=1e-7)
        # Re-run candidate_path_ref with recorded meta.seed_i32 and meta.temperature_f32 -> exact match.
        repro = candidate_path_ref(
            reader.get_tensor("stochastic.head_topk_ids_i32"),
            reader.get_tensor("stochastic.head_topk_logits_f32"),
            reader.get_tensor("stochastic.selector_h_f32"),
            reader.get_tensor("weights.candidate_selector.predecessor_codebook"),
            reader.get_tensor("weights.candidate_selector.successor_codebook"),
            int(reader.get_tensor("inputs.anchor_id_i32")[0]),
            temperature=recorded_temp,
            seed=recorded_seed,
            pos0=int(reader.get_tensor("inputs.pos0_i32")[0]),
        )
        assert np.array_equal(repro.selected_tokens, reader.get_tensor("stochastic.selected_tokens_i32"))
        assert np.allclose(repro.selected_q_probs, reader.get_tensor("stochastic.selected_q_probs_f32"), atol=1e-6)


def test_resolve_target_lm_head_fp8_exact_f32_division_and_shortlist_validation(tmp_path: Path) -> None:
    cfg = make_synthetic_dflash2_config(is_causal=True)
    rng = np.random.default_rng(77)

    # Craft BF16 lm_head weights with amax=13.0 and boundary element 0.0005950927734375 where
    # FP32 division differs in both scale and E4M3 code from FP64 scale + FP32 reciprocal multiply,
    # locking exact parity with src/format/gptq_gpu.cu:294 and quantize_lm_head_fp8_dequant_ref.
    lm_head_bf16 = to_bf16(np.clip(rng.normal(0.0, 1.37, size=(cfg.vocab_size, cfg.hidden_size)), -5.0, 5.0))
    lm_head_bf16[0, 0] = ml_dtypes.bfloat16(13.0)
    lm_head_bf16[1, 0] = ml_dtypes.bfloat16(0.0005950927734375)
    embed_bf16 = to_bf16(rng.normal(0.0, 0.5, size=(cfg.vocab_size, cfg.hidden_size)))

    target_dir = tmp_path / "target_ckpt"
    target_dir.mkdir()
    save_file(
        {"model.embed_tokens.weight": embed_bf16, "lm_head.weight": lm_head_bf16},
        str(target_dir / SINGLE_SAFETENSORS_FILENAME),
    )

    _, ref_scale, ref_dequant = quantize_lm_head_fp8_dequant_ref(lm_head_bf16)
    shortlist_ids = np.array([0, 1, 2, 5, 7, 9, 12, 15, 20, 31], dtype=np.int32)
    row_ids_padded = np.full((128,), -1, dtype=np.int32)
    row_ids_padded[: shortlist_ids.size] = shortlist_ids
    anchor_emb, mask_emb, got_dequant, got_scale = _resolve_target_embed_and_lm_head(
        target_dir, cfg, anchor_id=5, row_ids_padded=row_ids_padded
    )
    assert np.array_equal(anchor_emb, embed_bf16[5])
    assert np.array_equal(mask_emb, embed_bf16[cfg.mask_token_id])
    assert got_scale == ref_scale
    assert np.array_equal(got_dequant, ref_dequant[shortlist_ids])

    # Shortlist text with inline '#' comments and inline n_vocab= MUST parse and validate cleanly.
    sl_path = tmp_path / "shortlist_inline.txt"
    sl_path.write_text(
        f"# header comment (n_vocab={cfg.vocab_size})\n"
        "0 1 2 5 # first four ids\n"
        f"7 9 12 15 20 31 # inline n_vocab={cfg.vocab_size}\n",
        encoding="utf-8",
    )
    padded_loaded = _load_padded_shortlist_rows(sl_path, vocab_size=cfg.vocab_size, min_size=cfg.selector_top_k)
    assert padded_loaded.shape == (DFLASH2_SHORTLIST_PADDED_ROWS,)
    assert padded_loaded[: shortlist_ids.size].tolist() == shortlist_ids.tolist()
    assert bool((padded_loaded[shortlist_ids.size :] == -1).all())

    # Negative controls for _load_padded_shortlist_rows via reused parse_shortlist_text / validate_shortlist_ids.
    bad_cases = [
        ("bad_nv.txt", "# n_vocab=999\n0 1 2 3 4 5 6 7\n", "n_vocab"),
        ("bad_dup.txt", "0 1 2 2 4 5 6 7 # dup\n", "duplicate"),
        ("bad_short.txt", "0 1 2 3 # fewer than selector_top_k=8\n", "minimum"),
        ("bad_oob.txt", f"0 1 2 3 4 5 6 {cfg.vocab_size}\n", "out of bounds"),
    ]
    for fname, content, match in bad_cases:
        bad_path = tmp_path / fname
        bad_path.write_text(content, encoding="utf-8")
        with pytest.raises(GoldenError, match=match):
            _load_padded_shortlist_rows(bad_path, vocab_size=cfg.vocab_size, min_size=cfg.selector_top_k)


def test_real_mode_capture_records_masked_seed_and_temperature_meta(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = make_synthetic_dflash2_config(is_causal=True)
    rng = np.random.default_rng(78)
    embed_bf16 = to_bf16(rng.normal(0.0, 0.5, size=(cfg.vocab_size, cfg.hidden_size)))
    lm_head_bf16 = to_bf16(rng.normal(0.0, 0.4, size=(cfg.vocab_size, cfg.hidden_size)))
    _, _, ref_dequant = quantize_lm_head_fp8_dequant_ref(lm_head_bf16)

    target_dir = tmp_path / "target_ckpt"
    target_dir.mkdir()
    save_file(
        {"model.embed_tokens.weight": embed_bf16, "lm_head.weight": lm_head_bf16},
        str(target_dir / SINGLE_SAFETENSORS_FILENAME),
    )

    sl_path = tmp_path / "shortlist_inline.txt"
    sl_path.write_text(
        f"# n_vocab={cfg.vocab_size}\n0 1 2 5 7 9 12 15 20 31 # inline comment\n",
        encoding="utf-8",
    )

    drafter_dir = tmp_path / "drafter_ckpt"
    drafter_dir.mkdir()
    drafter_cfg_dict = _qwen4_dflash2_config_dict()
    drafter_cfg_dict.update(
        {
            "num_hidden_layers": cfg.num_hidden_layers,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "head_dim": cfg.head_dim,
            "layer_types": ["sliding_attention"] * cfg.num_hidden_layers,
            "sliding_window": cfg.sliding_window,
            "vocab_size": cfg.vocab_size,
        }
    )
    drafter_cfg_dict["dflash_config"].update(
        {
            "target_layer_ids": list(cfg.target_layer_ids),
            "mask_token_id": cfg.mask_token_id,
            "conv_group_size": cfg.conv_group_size,
            "selector_rank": cfg.selector_rank,
            "selector_top_k": cfg.selector_top_k,
        }
    )
    (drafter_dir / CONFIG_FILENAME).write_text(json.dumps(drafter_cfg_dict, indent=2) + "\n", encoding="utf-8")
    weights = build_synthetic_dflash2_weights(cfg, rng)
    drafter_tensors: dict[str, np.ndarray] = {
        "fc.weight": weights.fc_w,
        "hidden_norm.weight": weights.hidden_norm_w,
        "norm.weight": weights.norm_w,
        "candidate_selector.hidden_projection.weight": weights.selector_hidden_proj_w,
        "candidate_selector.predecessor_codebook": weights.selector_pred_cb,
        "candidate_selector.successor_codebook": weights.selector_succ_cb,
    }
    for i, layer in enumerate(weights.layers):
        p = f"layers.{i}."
        drafter_tensors.update(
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
    save_file(drafter_tensors, str(drafter_dir / SINGLE_SAFETENSORS_FILENAME))

    monkeypatch.setattr(dflash2_oracle_mod, "validate_qwen4_dflash2_config", lambda _cfg: None)
    real_pkg = tmp_path / "real_pkg"
    high_seed = 0x90004321
    capture_dflash2_trace_package(
        real_pkg,
        drafter_dir=drafter_dir,
        target_dir=target_dir,
        vocab_shortlist_path=sl_path,
        seed=high_seed,
        temperature=0.6,
    )
    verify_package(real_pkg)
    with safe_open(str(real_pkg / TENSORS_FILENAME), framework="numpy") as reader:
        keys = set(reader.keys())
        assert "meta.seed_i32" in keys
        assert "meta.temperature_f32" in keys
        assert int(reader.get_tensor("meta.seed_i32")[0]) == (high_seed & 0x7FFFFFFF)
        assert math.isclose(float(reader.get_tensor("meta.temperature_f32")[0]), 0.6, rel_tol=0.0, abs_tol=1e-6)
        ref_block = dflash2_forward_block_ref(
            reader.get_tensor("inputs.commit_taps_bf16"),
            reader.get_tensor("inputs.commit_positions_i32"),
            int(reader.get_tensor("inputs.anchor_id_i32")[0]),
            int(reader.get_tensor("inputs.pos0_i32")[0]),
            int(reader.get_tensor("inputs.min_pos_i32")[0]),
            weights,
            cfg,
            embed_bf16,
            ref_dequant,
            reader.get_tensor("inputs.row_ids_padded_i32"),
            options=DFlash2ForwardOptions(temperature=0.6, seed=high_seed & 0x7FFFFFFF),
        )
        assert np.array_equal(ref_block.selected_tokens, reader.get_tensor("trace.selected_tokens_i32"))
        assert np.allclose(ref_block.head_topk_logits, reader.get_tensor("trace.head_topk_logits_f32"), atol=1e-5)


def test_dflash2_vocab_capture_validation_and_calibration() -> None:
    assert padded_shortlist_rows(DFLASH2_SHORTLIST_BASE_SIZE) == DFLASH2_SHORTLIST_PADDED_ROWS

    # Negative controls for uniqueness, bounds, and sorting.
    with pytest.raises(GoldenError, match="duplicate"):
        validate_shortlist_ids([0, 1, 2, 2, 4], vocab_size=100, min_size=4)
    with pytest.raises(GoldenError, match="strictly ascending"):
        validate_shortlist_ids([0, 1, 5, 3, 6], vocab_size=100, min_size=4)
    with pytest.raises(GoldenError, match="out of bounds"):
        validate_shortlist_ids([-1, 0, 1, 2], vocab_size=100, min_size=4)
    with pytest.raises(GoldenError, match="out of bounds"):
        validate_shortlist_ids([0, 1, 2, 100], vocab_size=100, min_size=4)
    with pytest.raises(GoldenError, match="minimum"):
        validate_shortlist_ids([0, 1, 2], vocab_size=100, min_size=4)

    # Synthetic calibration: pins ASCII 0..127 + special tokens, ranks frequent tokens first, sorts ascending.
    vocab_size = 512
    pinned_specials = (500, 501, 502)

    def _fake_encode(text: str) -> list[int]:
        if "hot" in text:
            return [350, 350, 350, 351, 351, 352, 65, 500]
        return [400, 401]

    ids, meta = calibrate_dflash2_shortlist(
        _fake_encode,
        ["hot sample", "hot sample", "cold sample"],
        shortlist_size=140,
        vocab_size=vocab_size,
        pinned_special_ids=pinned_specials,
    )
    assert len(ids) == 140
    assert ids == sorted(set(ids))
    assert all(tok in ids for tok in range(ASCII_BYTE_COUNT))
    assert all(tok in ids for tok in pinned_specials)
    assert 350 in ids
    assert 351 in ids
    assert meta["observed_corpus_tokens"] == 18

    # Text & binary <I round-trip + n_vocab mismatch rejection.
    text_out = format_shortlist_text(ids, vocab_size=vocab_size)
    parsed_ids, parsed_nv = parse_shortlist_text(text_out, vocab_size=vocab_size)
    assert parsed_ids == ids
    assert parsed_nv == vocab_size
    with pytest.raises(GoldenError, match="n_vocab"):
        parse_shortlist_text(text_out, vocab_size=vocab_size + 1)

    raw_bin = serialize_shortlist_binary(ids, vocab_size=vocab_size)
    assert len(raw_bin) == 140 * 4
    assert parse_shortlist_binary(raw_bin, vocab_size=vocab_size) == ids


def test_dflash2_vocab_capture_cli_and_qwen4_tiktoken(tmp_path: Path) -> None:
    vocab_size = 512
    ids = [*range(ASCII_BYTE_COUNT), 200, 205, 300, 350, 400, 450, 500, 501, 502, 503, 504, 505]
    in_txt = tmp_path / "in_shortlist.txt"
    out_txt = tmp_path / "out_shortlist.txt"
    out_bin = tmp_path / "out_shortlist.bin"
    out_stats = tmp_path / "out_stats.json"
    export_dflash2_shortlist(ids, in_txt, vocab_size=vocab_size, source="test")

    rc1 = run_vocab_cli(
        [
            "--import-text",
            str(in_txt),
            "--output",
            str(out_txt),
            "--binary-output",
            str(out_bin),
            "--stats-json",
            str(out_stats),
            "--vocab-size",
            str(vocab_size),
        ]
    )
    assert rc1 == 0
    assert parse_shortlist_binary(out_bin.read_bytes(), vocab_size=vocab_size) == ids
    stats = json.loads(out_stats.read_text(encoding="utf-8"))
    assert stats["shortlist_size"] == len(ids)
    assert stats["ascii_0_127_covered"] == ASCII_BYTE_COUNT
    assert stats["n_vocab"] == vocab_size

    out_txt2 = tmp_path / "out_shortlist2.txt"
    rc2 = run_golden_cli(
        [
            "capture-dflash2-vocab",
            "--import-text",
            str(in_txt),
            "--output",
            str(out_txt2),
            "--vocab-size",
            str(vocab_size),
        ]
    )
    assert rc2 == 0
    assert parse_shortlist_text(out_txt2.read_text(encoding="utf-8"), vocab_size=vocab_size)[0] == ids

    # If Qwen4 tiktoken.model is cached locally, also verify live 24,000-token calibration end-to-end.
    try:
        qwen4_snap = resolve_default_qwen4_35b_snapshot()
    except GoldenError:
        qwen4_snap = None
    if qwen4_snap is not None and (qwen4_snap / "tiktoken.model").is_file():
        cal_txt = tmp_path / "qwen4_cal.txt"
        cal_bin = tmp_path / "qwen4_cal.bin"
        cal_stats = tmp_path / "qwen4_cal.json"
        rc_cal = run_vocab_cli(
            [
                "--tiktoken",
                str(qwen4_snap / "tiktoken.model"),
                "--output",
                str(cal_txt),
                "--binary-output",
                str(cal_bin),
                "--stats-json",
                str(cal_stats),
            ]
        )
        assert rc_cal == 0
        cal_ids = parse_shortlist_binary(cal_bin.read_bytes(), vocab_size=QWEN4_DFLASH2_VOCAB_SIZE)
        assert len(cal_ids) == DFLASH2_SHORTLIST_BASE_SIZE
        assert all(tok in cal_ids for tok in range(ASCII_BYTE_COUNT))
        assert all(tok in cal_ids for tok in QWEN4_SPECIAL_CONTROL_IDS)
        cal_meta = json.loads(cal_stats.read_text(encoding="utf-8"))
        assert cal_meta["padded_rows"] == DFLASH2_SHORTLIST_PADDED_ROWS
        assert cal_meta["special_control_covered"] == len(QWEN4_SPECIAL_CONTROL_IDS)
