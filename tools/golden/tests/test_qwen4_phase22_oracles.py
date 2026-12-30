"""Headless pytest unit tests for Phase 22 Qwen4 ViT, tokenizer, and eval oracles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import ml_dtypes
import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

import warp_golden.qwen4_tokenizer_oracle as tok_oracle_mod
from warp_golden.cli import run_cli as run_golden_cli
from warp_golden.package import (
    CONFIG_FILENAME,
    EMBED_TOKENS_TENSOR,
    MODEL_PREFIX,
    SINGLE_SAFETENSORS_FILENAME,
    TENSORS_FILENAME,
    GoldenError,
    to_bf16,
    verify_package,
)
from warp_golden.ple_oracle import PleConfig, build_ple_hash_params
from warp_golden.qwen4_eval_oracle import (
    DEFAULT_QWEN4_PROMPT_TOKENS,
    QWEN4_FINAL_HC_PREFIX,
    QWEN4_LM_HEAD_TENSOR,
    capture_qwen4_eval_package,
    parse_qwen4_text_config,
)
from warp_golden.qwen4_tokenizer_oracle import (
    QWEN4_IM_END_TOKEN_ID,
    QWEN4_IM_START_TOKEN_ID,
    QWEN4_NUL_TOKEN_ID,
    QWEN4_THINK_CLOSE_ID,
    QWEN4_THINK_OPEN_ID,
    QWEN4_TOOL_CALL_CLOSE_ID,
    QWEN4_TOOL_CALL_OPEN_ID,
    QWEN4_VOCAB_SIZE,
    TOKENIZER_PARITY_FILENAME,
    build_chat_encoder_cases,
    build_invalid_chat_cases,
    build_raw_tokenizer_cases,
    build_tokenizer_parity_payload,
    expand_image_pad_tokens,
    generate_qwen4_tokenizer_parity_fixture,
    load_official_qwen4_tokenizer,
    load_qwen4_encoding_module,
)
from warp_golden.qwen4_vit_oracle import (
    QWEN4_IMAGE_TOKEN_ID,
    QWEN4_SMART_RESIZE_FACTOR,
    QWEN4_SMART_RESIZE_MAX_PIXELS,
    QWEN4_SMART_RESIZE_MIN_PIXELS,
    QWEN4_VISION_END_TOKEN_ID,
    QWEN4_VISION_START_TOKEN_ID,
    QWEN4_VIT_HEAD_DIM,
    QWEN4_VIT_POS_GRID_SIDE,
    Qwen4PatchMergerWeights,
    Qwen4VitBlockWeights,
    compute_mrope_3d_positions,
    fold_patch_embed_weight,
    gelu_exact_erf_f32,
    gelu_pytorch_tanh_f32,
    generate_qwen4_vit_golden,
    pos_embed_bilinear_ref,
    qwen4_patch_embed_ref,
    qwen4_patch_merger_ref,
    qwen4_vit_block_ref,
    qwen_patch_rows_ref,
    resolve_default_qwen4_35b_snapshot,
    smart_resize_qwen4,
    vision_rope2d_cos_sin_ref,
    vision_rope2d_neox_ref,
)

_TORCH: Any
_QWEN4_CFG_MOD: Any
_QWEN4_MODELING_MOD: Any
_VISION_UTILS_MOD: Any
_HF_SMART_RESIZE: Any
try:
    import torch as _torch_mod
    from transformers import vision_utils as _vision_utils_mod
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize as _hf_smart_resize_fn
    from transformers.models.qwen4_moe import configuration_qwen4_moe as _qwen4_cfg_mod
    from transformers.models.qwen4_moe import modeling_qwen4_moe as _qwen4_modeling_mod

    _TORCH = _torch_mod
    _QWEN4_CFG_MOD = _qwen4_cfg_mod
    _QWEN4_MODELING_MOD = _qwen4_modeling_mod
    _VISION_UTILS_MOD = _vision_utils_mod
    _HF_SMART_RESIZE = _hf_smart_resize_fn
except ModuleNotFoundError:
    _TORCH = None
    _QWEN4_CFG_MOD = None
    _QWEN4_MODELING_MOD = None
    _VISION_UTILS_MOD = None
    _HF_SMART_RESIZE = None

_SKIP_NO_HF = pytest.mark.skipif(
    _TORCH is None or _QWEN4_CFG_MOD is None or _QWEN4_MODELING_MOD is None,
    reason="requires optional warp-golden[hf] deps (torch + transformers qwen4_moe)",
)


def _cached_qwen4_snapshot() -> Path | None:
    try:
        return resolve_default_qwen4_35b_snapshot()
    except GoldenError:
        return None


def test_smart_resize_qwen4_bankers_rounding_and_bounds() -> None:
    # Exact 32*k + 16 banker's rounding (round-to-even) edges with small min_pixels.
    bankers_cases = [
        (48, 80, 64, 64),  # 1.5 -> 2, 2.5 -> 2
        (112, 144, 128, 128),  # 3.5 -> 4, 4.5 -> 4
        (272, 304, 256, 320),  # 8.5 -> 8, 9.5 -> 10
        (336, 368, 320, 384),  # 10.5 -> 10, 11.5 -> 12
    ]
    for h, w, exp_h, exp_w in bankers_cases:
        assert smart_resize_qwen4(h, w, min_pixels=1024) == (exp_h, exp_w)

    # Default Qwen4 bounds: min_pixels=65536, max_pixels=16777216, factor=32.
    assert smart_resize_qwen4(272, 304) == (256, 320)
    assert smart_resize_qwen4(336, 368) == (320, 384)
    assert smart_resize_qwen4(4096, 4096) == (4096, 4096)

    for h, w in ((1, 1), (10, 10), (15, 2500), (5000, 5000), (8192, 4096), (50, 10000)):
        out_h, out_w = smart_resize_qwen4(h, w)
        assert out_h >= QWEN4_SMART_RESIZE_FACTOR
        assert out_w >= QWEN4_SMART_RESIZE_FACTOR
        assert out_h % QWEN4_SMART_RESIZE_FACTOR == 0
        assert out_w % QWEN4_SMART_RESIZE_FACTOR == 0
        assert out_h * out_w <= QWEN4_SMART_RESIZE_MAX_PIXELS
        if h * w <= QWEN4_SMART_RESIZE_MAX_PIXELS:
            assert out_h * out_w >= QWEN4_SMART_RESIZE_MIN_PIXELS

    # Floor guard max(factor, floor(height / beta / factor) * factor) when downscaling narrow images.
    narrow_h, narrow_w = smart_resize_qwen4(100, 10000, factor=32, min_pixels=1024, max_pixels=65536)
    assert narrow_h == 32
    assert narrow_w >= 32
    assert narrow_w % 32 == 0

    # Aspect ratio 200:1 is accepted; > 200:1 is rejected.
    ar_ok_h, ar_ok_w = smart_resize_qwen4(10, 2000)
    assert ar_ok_h % 32 == 0
    assert ar_ok_w % 32 == 0
    with pytest.raises(GoldenError, match="aspect ratio"):
        smart_resize_qwen4(10, 2001)
    with pytest.raises(GoldenError, match="positive"):
        smart_resize_qwen4(0, 64)

    if _HF_SMART_RESIZE is not None:
        for h, w in ((1, 1), (48, 80), (272, 304), (336, 368), (1080, 1920), (5000, 5000), (50, 10000)):
            assert smart_resize_qwen4(h, w) == _HF_SMART_RESIZE(
                h,
                w,
                factor=QWEN4_SMART_RESIZE_FACTOR,
                min_pixels=QWEN4_SMART_RESIZE_MIN_PIXELS,
                max_pixels=QWEN4_SMART_RESIZE_MAX_PIXELS,
            )


def test_qwen_patch_rows_ref_merge_order_and_folded_vs_unfolded_equivalence() -> None:
    rng = np.random.default_rng(42)
    height, width = 64, 96  # grid_h=4, grid_w=6 -> 2x3 merge blocks -> 24 patches
    rgb8 = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    rgb8[0, 0] = np.array([0, 128, 255], dtype=np.uint8)

    folded = qwen_patch_rows_ref(rgb8, fold_temporal=True)
    unfolded = qwen_patch_rows_ref(rgb8, fold_temporal=False)
    assert folded.shape == (24, 768)
    assert unfolded.shape == (24, 1536)
    assert np.isclose(folded[0, 0], -1.0, atol=1e-7)
    assert np.isclose(folded[0, 2], 1.0, atol=1e-7)

    # Verify exact 2x2 merge-block order (block_row, block_col, in_row, in_col).
    norm = (rgb8.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
    assert np.array_equal(folded[1].reshape(16, 16, 3), norm[0:16, 16:32, :])
    assert np.array_equal(folded[2].reshape(16, 16, 3), norm[16:32, 0:16, :])
    assert np.array_equal(folded[4].reshape(16, 16, 3), norm[0:16, 32:48, :])

    # Verify Conv3d folded (768-ch HWC) vs unfolded (1536-ch c,t,dy,dx) equivalence.
    w_conv3d = rng.normal(0.0, 0.05, size=(64, 3, 2, 16, 16)).astype(np.float32)
    bias = rng.normal(0.0, 0.02, size=(64,)).astype(np.float32)
    out_folded = qwen4_patch_embed_ref(rgb8, w_conv3d, bias, fold_temporal=True)
    out_unfolded = qwen4_patch_embed_ref(rgb8, w_conv3d, bias, fold_temporal=False)
    assert fold_patch_embed_weight(w_conv3d).shape == (64, 768)
    assert np.allclose(out_folded, out_unfolded, rtol=0.0, atol=2e-5)

    with pytest.raises(GoldenError, match="multiples of 32"):
        qwen_patch_rows_ref(np.zeros((48, 64, 3), dtype=np.uint8))
    with pytest.raises(GoldenError, match="shape"):
        qwen_patch_rows_ref(np.zeros((64, 64, 4), dtype=np.uint8))


def test_pos_embed_bilinear_ref_align_corners_and_merge_order() -> None:
    rng = np.random.default_rng(101)
    side = QWEN4_VIT_POS_GRID_SIDE
    hidden = 32
    table = to_bf16(rng.normal(0.0, 0.5, size=(side * side, hidden)))

    # 48x48 identity in 2x2 merge-block order.
    same = pos_embed_bilinear_ref(table, side, side)
    assert same.dtype == np.dtype(ml_dtypes.bfloat16)
    assert same.shape == (side * side, hidden)
    expected_merge = (
        table.reshape(side // 2, 2, side // 2, 2, hidden).transpose(0, 2, 1, 3, 4).reshape(side * side, hidden)
    )
    assert np.array_equal(same, expected_merge)

    # Corner preservation (align_corners=True) on non-square grid (4, 6).
    out = pos_embed_bilinear_ref(table, 4, 6)
    assert out.shape == (24, hidden)
    assert np.array_equal(out[0], table[0])
    assert np.array_equal(out[9], table[side - 1])
    assert np.array_equal(out[14], table[(side - 1) * side])
    assert np.array_equal(out[23], table[side * side - 1])

    if _TORCH is not None and _VISION_UTILS_MOD is not None:
        grid_thw = _TORCH.tensor([[1, 4, 6]], dtype=_TORCH.long)
        indices, weights = _VISION_UTILS_MOD.get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=side,
            mode="bilinear",
            align_corners=True,
            spatial_merge_size=2,
        )
        t_table = _TORCH.from_numpy(table.astype(np.float32)).to(_TORCH.bfloat16)
        hf_pos = (t_table[indices] * weights[:, :, None]).sum(1).to(_TORCH.bfloat16)
        assert np.allclose(out.astype(np.float32), hf_pos.float().numpy(), rtol=0.0, atol=1e-6)


def test_vision_rope2d_neox_ref_properties_and_hf_parity() -> None:
    rng = np.random.default_rng(202)
    grid_h, grid_w = 4, 6
    cos, sin = vision_rope2d_cos_sin_ref(grid_h, grid_w)
    assert cos.shape == (24, QWEN4_VIT_HEAD_DIM)
    assert np.array_equal(cos[:, :36], cos[:, 36:])
    assert np.array_equal(sin[:, :36], sin[:, 36:])
    assert np.allclose(cos[0], 1.0, atol=1e-7)
    assert np.allclose(sin[0], 0.0, atol=1e-7)

    q_f32 = rng.normal(0.0, 1.0, size=(24, 4, QWEN4_VIT_HEAD_DIM)).astype(np.float32)
    k_f32 = rng.normal(0.0, 1.0, size=(24, 4, QWEN4_VIT_HEAD_DIM)).astype(np.float32)
    q_rot, k_rot = vision_rope2d_neox_ref(q_f32, k_f32, grid_h, grid_w)
    assert q_rot.dtype == np.float32
    assert np.allclose(q_rot[0], q_f32[0], atol=1e-6)
    assert np.allclose(np.linalg.norm(q_rot, axis=-1), np.linalg.norm(q_f32, axis=-1), atol=1e-5)
    assert np.allclose(np.linalg.norm(k_rot, axis=-1), np.linalg.norm(k_f32, axis=-1), atol=1e-5)

    q_bf16, k_bf16 = vision_rope2d_neox_ref(to_bf16(q_f32), to_bf16(k_f32), grid_h, grid_w)
    assert q_bf16.dtype == np.dtype(ml_dtypes.bfloat16)
    assert k_bf16.dtype == np.dtype(ml_dtypes.bfloat16)

    if _TORCH is not None and _QWEN4_CFG_MOD is not None and _QWEN4_MODELING_MOD is not None:
        vcfg = _QWEN4_CFG_MOD.Qwen4MoeVisionConfig(hidden_size=4 * QWEN4_VIT_HEAD_DIM, num_heads=4, depth=1)
        rope = _QWEN4_MODELING_MOD.Qwen4MoeVisionRotaryEmbedding(vcfg)
        pos_ids = _VISION_UTILS_MOD.get_vision_position_ids(_TORCH.tensor([[1, grid_h, grid_w]]), 2)
        hf_cos, hf_sin = rope(_TORCH.empty(1), pos_ids)
        hf_q, hf_k = _QWEN4_MODELING_MOD.apply_rotary_pos_emb_vision(
            _TORCH.from_numpy(q_f32), _TORCH.from_numpy(k_f32), hf_cos, hf_sin
        )
        assert np.allclose(q_rot, hf_q.numpy(), rtol=0.0, atol=2e-6)
        assert np.allclose(k_rot, hf_k.numpy(), rtol=0.0, atol=2e-6)


def test_qwen4_vit_block_and_patch_merger_exact_gelu_vs_tanh_delta() -> None:
    rng = np.random.default_rng(303)
    hidden = 144  # 2 heads x 72 head_dim
    inter = 288
    out_hidden = 128
    grids = [(4, 6), (2, 4)]

    x = rng.normal(0.0, 0.8, size=(32, hidden)).astype(np.float32)
    bw = Qwen4VitBlockWeights(
        norm1_w=rng.uniform(0.8, 1.2, size=(hidden,)).astype(np.float32),
        norm1_b=rng.normal(0.0, 0.05, size=(hidden,)).astype(np.float32),
        qkv_w=rng.normal(0.0, 0.06, size=(3 * hidden, hidden)).astype(np.float32),
        qkv_b=rng.normal(0.0, 0.05, size=(3 * hidden,)).astype(np.float32),
        proj_w=rng.normal(0.0, 0.06, size=(hidden, hidden)).astype(np.float32),
        proj_b=rng.normal(0.0, 0.05, size=(hidden,)).astype(np.float32),
        norm2_w=rng.uniform(0.8, 1.2, size=(hidden,)).astype(np.float32),
        norm2_b=rng.normal(0.0, 0.05, size=(hidden,)).astype(np.float32),
        mlp_fc1_w=rng.normal(0.0, 0.06, size=(inter, hidden)).astype(np.float32),
        mlp_fc1_b=rng.normal(0.0, 0.05, size=(inter,)).astype(np.float32),
        mlp_fc2_w=rng.normal(0.0, 0.06, size=(hidden, inter)).astype(np.float32),
        mlp_fc2_b=rng.normal(0.0, 0.05, size=(hidden,)).astype(np.float32),
    )

    out_a = qwen4_vit_block_ref(x, bw, grids, num_heads=2)
    x_mut = x.copy()
    x_mut[24:] += 50.0  # Mutate second image only.
    out_b = qwen4_vit_block_ref(x_mut, bw, grids, num_heads=2)
    assert np.array_equal(out_a[:24], out_b[:24])
    assert not np.array_equal(out_a[24:], out_b[24:])

    # PatchMerger: verify exact erf GELU vs tanh GELU produces a measurable delta.
    merged_dim = hidden * 4
    mw = Qwen4PatchMergerWeights(
        norm_w=rng.uniform(0.8, 1.2, size=(hidden,)).astype(np.float32),
        norm_b=rng.normal(0.0, 0.05, size=(hidden,)).astype(np.float32),
        fc1_w=rng.normal(0.0, 0.2, size=(merged_dim, merged_dim)).astype(np.float32),
        fc1_b=rng.normal(0.0, 0.1, size=(merged_dim,)).astype(np.float32),
        fc2_w=rng.normal(0.0, 0.2, size=(out_hidden, merged_dim)).astype(np.float32),
        fc2_b=rng.normal(0.0, 0.05, size=(out_hidden,)).astype(np.float32),
    )
    probe = np.linspace(-3.0, 3.0, 61, dtype=np.float32)
    assert float(np.max(np.abs(gelu_exact_erf_f32(probe) - gelu_pytorch_tanh_f32(probe)))) > 1e-4

    merger_exact = qwen4_patch_merger_ref(out_a, mw, use_exact_gelu=True)
    merger_tanh = qwen4_patch_merger_ref(out_a, mw, use_exact_gelu=False)
    assert merger_exact.shape == (8, out_hidden)
    assert float(np.max(np.abs(merger_exact - merger_tanh))) > 1e-4


@_SKIP_NO_HF
def test_qwen4_vit_block_and_merger_match_hf_qwen4_moe() -> None:
    _TORCH.manual_seed(404)
    vcfg = _QWEN4_CFG_MOD.Qwen4MoeVisionConfig(
        depth=1,
        hidden_size=144,
        intermediate_size=288,
        num_heads=2,
        out_hidden_size=128,
        num_position_embeddings=2304,
    )
    vcfg._attn_implementation = "eager"
    hf_blk = _QWEN4_MODELING_MOD.Qwen4MoeVisionBlock(vcfg).eval()
    hf_merger = _QWEN4_MODELING_MOD.Qwen4MoeVisionPatchMerger(vcfg, use_postshuffle_norm=False).eval()
    hf_rope = _QWEN4_MODELING_MOD.Qwen4MoeVisionRotaryEmbedding(vcfg).eval()

    grids = [(4, 6), (2, 4)]
    grid_thw = _TORCH.tensor([[1, 4, 6], [1, 2, 4]], dtype=_TORCH.long)
    cu_seqlens = _TORCH.tensor([0, 24, 32], dtype=_TORCH.int32)
    x_t = _TORCH.randn(32, 144, dtype=_TORCH.float32)

    with _TORCH.no_grad():
        pos_ids = _VISION_UTILS_MOD.get_vision_position_ids(grid_thw, 2)
        pos_emb = hf_rope(x_t, pos_ids)
        hf_blk_out = hf_blk(x_t, cu_seqlens=cu_seqlens, position_embeddings=pos_emb)
        hf_merger_out = hf_merger(hf_blk_out)

    bw = Qwen4VitBlockWeights(
        norm1_w=hf_blk.norm1.weight.detach().numpy(),
        norm1_b=hf_blk.norm1.bias.detach().numpy(),
        qkv_w=hf_blk.attn.qkv.weight.detach().numpy(),
        qkv_b=hf_blk.attn.qkv.bias.detach().numpy(),
        proj_w=hf_blk.attn.proj.weight.detach().numpy(),
        proj_b=hf_blk.attn.proj.bias.detach().numpy(),
        norm2_w=hf_blk.norm2.weight.detach().numpy(),
        norm2_b=hf_blk.norm2.bias.detach().numpy(),
        mlp_fc1_w=hf_blk.mlp.linear_fc1.weight.detach().numpy(),
        mlp_fc1_b=hf_blk.mlp.linear_fc1.bias.detach().numpy(),
        mlp_fc2_w=hf_blk.mlp.linear_fc2.weight.detach().numpy(),
        mlp_fc2_b=hf_blk.mlp.linear_fc2.bias.detach().numpy(),
    )
    mw = Qwen4PatchMergerWeights(
        norm_w=hf_merger.norm.weight.detach().numpy(),
        norm_b=hf_merger.norm.bias.detach().numpy(),
        fc1_w=hf_merger.linear_fc1.weight.detach().numpy(),
        fc1_b=hf_merger.linear_fc1.bias.detach().numpy(),
        fc2_w=hf_merger.linear_fc2.weight.detach().numpy(),
        fc2_b=hf_merger.linear_fc2.bias.detach().numpy(),
    )

    ref_blk_out = qwen4_vit_block_ref(x_t.numpy(), bw, grids, num_heads=2)
    ref_merger_out = qwen4_patch_merger_ref(ref_blk_out, mw, use_exact_gelu=True)
    assert np.allclose(ref_blk_out, hf_blk_out.numpy(), rtol=0.0, atol=2e-5)
    assert np.allclose(ref_merger_out, hf_merger_out.numpy(), rtol=0.0, atol=2e-5)


def test_compute_mrope_3d_positions_and_delta_and_negative_controls() -> None:
    pos_txt, delta_txt = compute_mrope_3d_positions([10, 11, 12, 13], [])
    assert pos_txt.shape == (3, 4)
    assert delta_txt == 0
    assert np.array_equal(pos_txt[0], np.array([0, 1, 2, 3], dtype=np.int32))
    assert np.array_equal(pos_txt[1], pos_txt[0])
    assert np.array_equal(pos_txt[2], pos_txt[0])

    ids = [10, QWEN4_VISION_START_TOKEN_ID, *([QWEN4_IMAGE_TOKEN_ID] * 6), QWEN4_VISION_END_TOKEN_ID, 20]
    pos_3d, delta = compute_mrope_3d_positions(ids, [(4, 6)])
    assert pos_3d.shape == (3, 10)
    assert pos_3d[:, 0].tolist() == [0, 0, 0]
    assert pos_3d[:, 1].tolist() == [1, 1, 1]
    assert pos_3d[0, 2:8].tolist() == [2, 2, 2, 2, 2, 2]
    assert pos_3d[1, 2:8].tolist() == [2, 2, 2, 3, 3, 3]
    assert pos_3d[2, 2:8].tolist() == [2, 3, 4, 2, 3, 4]
    assert pos_3d[:, 8].tolist() == [5, 5, 5]
    assert pos_3d[:, 9].tolist() == [6, 6, 6]
    assert delta == -3

    multi_ids = [
        1,
        QWEN4_VISION_START_TOKEN_ID,
        *([QWEN4_IMAGE_TOKEN_ID] * 8),
        QWEN4_VISION_END_TOKEN_ID,
        2,
        QWEN4_VISION_START_TOKEN_ID,
        *([QWEN4_IMAGE_TOKEN_ID] * 3),
        QWEN4_VISION_END_TOKEN_ID,
        3,
    ]
    pos_m, delta_m = compute_mrope_3d_positions(multi_ids, [(4, 8), (6, 2)])
    assert int(pos_m.max()) == 13
    assert delta_m == 14 - len(multi_ids)

    with pytest.raises(GoldenError, match="expected merged tokens"):
        compute_mrope_3d_positions(ids, [(4, 4)])
    with pytest.raises(GoldenError, match="no matching entry"):
        compute_mrope_3d_positions(ids, [])
    with pytest.raises(GoldenError, match="extra entries"):
        compute_mrope_3d_positions(ids, [(4, 6), (2, 2)])

    if _TORCH is not None and _QWEN4_CFG_MOD is not None and _QWEN4_MODELING_MOD is not None:
        m_cfg = _QWEN4_CFG_MOD.Qwen4MoeConfig(
            vision_config={
                "depth": 1,
                "hidden_size": 72,
                "num_heads": 1,
                "intermediate_size": 72,
                "out_hidden_size": 32,
            },
            text_config={
                "num_hidden_layers": 1,
                "hidden_size": 32,
                "vocab_size": 248320,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "layer_types": ["linear_attention"],
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "hc_count": 4,
                "hc_lowrank": 16,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 16,
                "shared_expert_intermediate_size": 16,
                "ple_layer_ids": [],
            },
        )
        with _TORCH.device("meta"):
            hf_model = _QWEN4_MODELING_MOD.Qwen4MoeModel(m_cfg)
        t_ids = _TORCH.tensor([multi_ids], dtype=_TORCH.long)
        mm_type = (t_ids == QWEN4_IMAGE_TOKEN_ID).to(_TORCH.int32)
        grid_thw = _TORCH.tensor([[1, 4, 8], [1, 6, 2]], dtype=_TORCH.long)
        hf_pos, hf_delta = hf_model.get_rope_index(t_ids, mm_type, image_grid_thw=grid_thw)
        assert np.array_equal(pos_m, hf_pos[:, 0, :].numpy().astype(np.int32))
        assert delta_m == int(hf_delta.item())


def test_generate_qwen4_vit_golden_package_and_cli(tmp_path: Path) -> None:
    pkg1 = tmp_path / "qwen4_vit_1"
    assert run_golden_cli(["generate-qwen4-vit-ref", "--output", str(pkg1)]) == 0
    m1 = verify_package(pkg1)
    assert m1["metadata"]["has_hf_vit"] == "false"
    assert set(m1["files_sha256"]) == {"synthetic_vit.safetensors", "image_dsp.safetensors"}

    with safe_open(str(pkg1 / "image_dsp.safetensors"), framework="numpy") as reader:
        rgba = reader.get_tensor("dsp.discard_rgb8.rgba8_in_u8")
        rgb = reader.get_tensor("dsp.discard_rgb8.rgb8_ref_u8")
        assert np.array_equal(rgb[0], rgba[0, :, :3])
        assert int(rgba[0, 0, 3]) == 0

    with safe_open(str(pkg1 / "synthetic_vit.safetensors"), framework="numpy") as reader:
        out_exact = reader.get_tensor("synth.merger.out_f32")
        out_tanh = reader.get_tensor("synth.merger.out_tanh_gelu_f32")
        assert float(np.max(np.abs(out_exact - out_tanh))) > 1e-5

    pkg2 = tmp_path / "qwen4_vit_2"
    m2 = generate_qwen4_vit_golden(pkg2)
    assert m2["files_sha256"] == m1["files_sha256"]


def _encode_utf8_bytes(text: str) -> list[int]:
    return [QWEN4_NUL_TOKEN_ID if b == 0 else b + 1000 for b in text.encode("utf-8")]


class _StubTokenizer:
    """Deterministic byte-level stub implementing Qwen4TokenizerLike for headless tests."""

    _SPECIALS: ClassVar[dict[str, int]] = {
        "<|endoftext|>": 248044,
        "<|im_start|>": QWEN4_IM_START_TOKEN_ID,
        "<|im_end|>": QWEN4_IM_END_TOKEN_ID,
        "<|vision_start|>": QWEN4_VISION_START_TOKEN_ID,
        "<|vision_end|>": QWEN4_VISION_END_TOKEN_ID,
        "<|image_pad|>": QWEN4_IMAGE_TOKEN_ID,
        "<tool_call>": QWEN4_TOOL_CALL_OPEN_ID,
        "</tool_call>": QWEN4_TOOL_CALL_CLOSE_ID,
        "<|fim_prefix|>": 248060,
        "<think>": QWEN4_THINK_OPEN_ID,
        "</think>": QWEN4_THINK_CLOSE_ID,
    }

    @property
    def vocab_size(self) -> int:
        return QWEN4_VOCAB_SIZE

    def _match_special(self, text: str, pos: int) -> tuple[str, int] | None:
        for tok_str, tok_id in self._SPECIALS.items():
            if text.startswith(tok_str, pos):
                return tok_str, tok_id
        return None

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not allow_special:
            return _encode_utf8_bytes(text)
        out: list[int] = []
        pos = 0
        while pos < len(text):
            matched = self._match_special(text, pos)
            if matched is not None:
                out.append(matched[1])
                pos += len(matched[0])
            else:
                out.extend(_encode_utf8_bytes(text[pos]))
                pos += 1
        return out

    def decode(self, token_ids: int | list[int]) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else token_ids
        rev = {v: k for k, v in self._SPECIALS.items()}
        chunks: list[bytes] = []
        for tid in ids:
            if tid in rev:
                chunks.append(rev[tid].encode("utf-8"))
            elif tid == QWEN4_NUL_TOKEN_ID:
                chunks.append(b"\x00")
            else:
                chunks.append(bytes([tid - 1000]))
        return b"".join(chunks).decode("utf-8", errors="replace")


def test_qwen4_tokenizer_oracle_cases_and_expansion() -> None:
    raw_cases = build_raw_tokenizer_cases()
    raw_names = {c.name for c in raw_cases}
    assert {"combining_nfd_cafe", "combining_nfc_cafe", "nul_byte_single", "emoji_zwj_sequences"} <= raw_names
    nfd_text = next(c.text for c in raw_cases if c.name == "combining_nfd_cafe")
    nfc_text = next(c.text for c in raw_cases if c.name == "combining_nfc_cafe")
    assert nfd_text == "cafe\u0301"
    assert nfc_text == "caf\u00e9"
    assert nfd_text != nfc_text

    chat_names = {c.name for c in build_chat_encoder_cases()}
    assert {
        "developer_to_system",
        "reasoning_field_alias",
        "reasoning_effort_xhigh",
        "reasoning_effort_high",
        "reasoning_effort_low",
        "reasoning_effort_off",
        "preserve_thinking_true",
        "preserve_thinking_false",
        "tools_xml_string_object_and_nonstring_args",
        "reorder_tool_results_unresolved_unchanged",
        "reorder_tool_results_with_images",
        "vision_expansion_and_anti_injection",
    } <= chat_names
    assert len(build_invalid_chat_cases()) >= 4

    expanded = expand_image_pad_tokens(
        [1, QWEN4_VISION_START_TOKEN_ID, QWEN4_IMAGE_TOKEN_ID, QWEN4_VISION_END_TOKEN_ID, 2],
        [(4, 6)],
    )
    assert expanded == [1, QWEN4_VISION_START_TOKEN_ID, *([QWEN4_IMAGE_TOKEN_ID] * 6), QWEN4_VISION_END_TOKEN_ID, 2]
    with pytest.raises(GoldenError, match="image pads"):
        expand_image_pad_tokens([1, QWEN4_IMAGE_TOKEN_ID], [(4, 6), (2, 2)])


def test_qwen4_tokenizer_oracle_stub_payload_and_missing_deps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snap = _cached_qwen4_snapshot()
    if snap is not None:
        enc_mod = load_qwen4_encoding_module(snap)
        payload = build_tokenizer_parity_payload(_StubTokenizer(), enc_mod.Qwen4ChatEncoder)
        assert payload["vocab_size"] == QWEN4_VOCAB_SIZE
        raw_by_name = {entry["name"]: entry for entry in payload["raw_cases"]}
        assert raw_by_name["nul_byte_single"]["encode_ordinary"] == [QWEN4_NUL_TOKEN_ID]
        assert (
            raw_by_name["combining_nfd_cafe"]["encode_ordinary"] != raw_by_name["combining_nfc_cafe"]["encode_ordinary"]
        )
        chat_by_name = {entry["name"]: entry for entry in payload["chat_cases"]}
        assert chat_by_name["reasoning_effort_xhigh"]["prompt_opens_thought"] is True
        assert chat_by_name["reasoning_effort_off"]["prompt_opens_thought"] is False
        assert chat_by_name["no_generation_prompt"]["prompt_opens_thought"] is False
        assert "Historical thought" in chat_by_name["preserve_thinking_true"]["rendered_string"]
        assert "Historical thought" not in chat_by_name["preserve_thinking_false"]["rendered_string"]
        reordered_str = chat_by_name["reorder_tool_results_with_images"]["rendered_string"]
        assert reordered_str.index("AAPL chart:") < reordered_str.index("MSFT chart:")
        unresolved_str = chat_by_name["reorder_tool_results_unresolved_unchanged"]["rendered_string"]
        assert unresolved_str.index("second_stays_first") < unresolved_str.index("unresolved_stays_second")

    monkeypatch.setattr(tok_oracle_mod, "_TIKTOKEN", None)
    with pytest.raises(GoldenError, match="requires the optional 'hf' extra"):
        generate_qwen4_tokenizer_parity_fixture(tmp_path / TOKENIZER_PARITY_FILENAME, input_dir=tmp_path)
    assert run_golden_cli(["generate-qwen4-tokenizer-ref", "--input", str(tmp_path), "--output", str(tmp_path)]) == 1


@pytest.mark.skipif(
    tok_oracle_mod._TIKTOKEN is None or tok_oracle_mod._TRANSFORMERS is None or _cached_qwen4_snapshot() is None,
    reason="requires tiktoken, transformers, and cached Qwen/Qwen4-35B-A3B snapshot",
)
def test_qwen4_tokenizer_oracle_real_checkpoint_parity(tmp_path: Path) -> None:
    out_file = tmp_path / TOKENIZER_PARITY_FILENAME
    assert run_golden_cli(["generate-qwen4-tokenizer-ref", "--output", str(out_file)]) == 0
    doc = json.loads(out_file.read_text(encoding="utf-8"))
    assert doc["vocab_size"] == QWEN4_VOCAB_SIZE
    raw_by_name = {entry["name"]: entry for entry in doc["raw_cases"]}
    assert raw_by_name["nul_byte_single"]["encode_ordinary"] == [QWEN4_NUL_TOKEN_ID]
    nfd_ord = raw_by_name["combining_nfd_cafe"]["encode_ordinary"]
    nfc_ord = raw_by_name["combining_nfc_cafe"]["encode_ordinary"]
    assert nfd_ord != nfc_ord
    assert raw_by_name["special_chat_delimiters"]["encode_special"][0] == QWEN4_IM_START_TOKEN_ID
    assert QWEN4_IM_START_TOKEN_ID not in raw_by_name["special_chat_delimiters"]["encode_ordinary"]

    snap = _cached_qwen4_snapshot()
    assert snap is not None
    tokenizer, _ = load_official_qwen4_tokenizer(snap)
    decoded_prompt = tokenizer.decode(list(DEFAULT_QWEN4_PROMPT_TOKENS))
    reencoded_prompt = tokenizer.tokenize_segment(decoded_prompt, allow_special=True)
    assert tuple(reencoded_prompt) == DEFAULT_QWEN4_PROMPT_TOKENS


def _tiny_qwen4_config_doc() -> dict[str, Any]:
    return {
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 4,
            "hidden_size": 32,
            "vocab_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "output_gate_type": "sigmoid",
            "hc_count": 4,
            "hc_lowrank": 16,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "norm_topk_prob": True,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
            "ple_layer_ids": [2],
            "ple_embed_dim": 32,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 32,
            "make_ngram_vocab_size_divisible_by": 8,
            "split_ngram_parts": 2,
            "seed": 1234,
            "eos_token_id": 2,
            "bos_token_id": 2,
            "tie_word_embeddings": False,
        },
    }


def _populate_tiny_ple_weights(rng: np.random.Generator, tensors: dict[str, np.ndarray], prefix: str) -> None:
    ple_cfg = PleConfig(
        hidden_size=32,
        hc_count=4,
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        unigram_vocab_size=64,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=8,
        seed=1234,
        eos_token_id=2,
    )
    ple_params = build_ple_hash_params(ple_cfg, ple_layer_index=0)
    rows_per_shard = ple_params.padded_vocab_size // 2
    ple_p = f"{prefix}ple."
    tensors[f"{ple_p}key_proj.weight"] = to_bf16(rng.normal(0.0, 0.1, size=(128, 32)))
    tensors[f"{ple_p}value_proj.weight"] = to_bf16(rng.normal(0.0, 0.1, size=(32, 32)))
    tensors[f"{ple_p}norm_key.weight"] = to_bf16(rng.uniform(-0.2, 0.2, size=(128,)))
    tensors[f"{ple_p}norm_query.weight"] = to_bf16(rng.uniform(-0.2, 0.2, size=(128,)))
    tensors[f"{ple_p}norm_conv.weight"] = to_bf16(rng.uniform(-0.2, 0.2, size=(128,)))
    tensors[f"{ple_p}conv1d.weight"] = to_bf16(rng.normal(0.0, 0.1, size=(128, 1, 4)))
    tensors[f"{ple_p}ple_embedding.layer_multipliers"] = ple_params.multipliers_i64
    tensors[f"{ple_p}ple_embedding.ngram_heads_vocab_sizes"] = ple_params.head_vocab_sizes_i64
    tensors[f"{ple_p}ple_embedding.ngram_heads_offsets"] = ple_params.head_offsets_i64
    full_table = to_bf16(rng.normal(0.0, 0.3, size=(ple_params.padded_vocab_size, ple_cfg.head_dim_per_ngram)))
    tensors[f"{ple_p}ple_embedding.ngram_embedding.shard_0.weight"] = np.ascontiguousarray(full_table[:rows_per_shard])
    tensors[f"{ple_p}ple_embedding.ngram_embedding.shard_1.weight"] = np.ascontiguousarray(full_table[rows_per_shard:])


def _populate_tiny_layer_weights(
    rng: np.random.Generator,
    tensors: dict[str, np.ndarray],
    layer_idx: int,
    layer_type: str,
) -> None:
    p = f"{MODEL_PREFIX}.layers.{layer_idx}."
    for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
        tensors[f"{p}{hc_name}.hc_norm.weight"] = to_bf16(rng.uniform(-0.2, 0.2, size=(128,)))
        tensors[f"{p}{hc_name}.input_mix_weight_down.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(16, 128)))
        tensors[f"{p}{hc_name}.input_mix_weight_up.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(128, 16)))
        tensors[f"{p}{hc_name}.block_inject_weight.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(4, 128)))

    if layer_idx == 1:
        _populate_tiny_ple_weights(rng, tensors, p)

    if layer_type == "linear_attention":
        lp = f"{p}linear_attn."
        tensors[f"{lp}in_proj_qkv.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(64, 32)))
        tensors[f"{lp}in_proj_z.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(32, 32)))
        tensors[f"{lp}in_proj_b.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(4, 32)))
        tensors[f"{lp}in_proj_a.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(4, 32)))
        tensors[f"{lp}conv1d.weight"] = to_bf16(rng.normal(0.0, 0.1, size=(64, 1, 4)))
        tensors[f"{lp}A_log"] = to_bf16(rng.uniform(-1.0, 0.5, size=(4,)))
        tensors[f"{lp}dt_bias"] = to_bf16(rng.uniform(-0.2, 0.5, size=(4,)))
        tensors[f"{lp}norm.weight"] = to_bf16(rng.uniform(0.8, 1.2, size=(8,)))
        tensors[f"{lp}out_proj.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(32, 32)))
    else:
        ap = f"{p}self_attn."
        tensors[f"{ap}q_proj.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(256, 32)))
        tensors[f"{ap}k_proj.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(64, 32)))
        tensors[f"{ap}v_proj.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(64, 32)))
        tensors[f"{ap}o_proj.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(32, 128)))
        tensors[f"{ap}q_norm.weight"] = to_bf16(rng.uniform(-0.2, 0.2, size=(32,)))
        tensors[f"{ap}k_norm.weight"] = to_bf16(rng.uniform(-0.2, 0.2, size=(32,)))
        tensors[f"{ap}indexer.index_qk_proj.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(48, 32)))
        tensors[f"{ap}indexer.q_layernorm.weight"] = to_bf16(rng.uniform(-0.2, 0.2, size=(16,)))
        tensors[f"{ap}indexer.k_layernorm.weight"] = to_bf16(rng.uniform(-0.2, 0.2, size=(16,)))

    mp = f"{p}mlp."
    tensors[f"{mp}gate.weight"] = to_bf16(rng.normal(0.0, 0.1, size=(4, 32)))
    tensors[f"{mp}experts.gate_up_proj"] = to_bf16(rng.normal(0.0, 0.08, size=(4, 32, 32)))
    tensors[f"{mp}experts.down_proj"] = to_bf16(rng.normal(0.0, 0.08, size=(4, 32, 16)))
    tensors[f"{mp}shared_expert.gate_proj.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(16, 32)))
    tensors[f"{mp}shared_expert.up_proj.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(16, 32)))
    tensors[f"{mp}shared_expert.down_proj.weight"] = to_bf16(rng.normal(0.0, 0.08, size=(32, 16)))
    tensors[f"{mp}shared_expert_gate.weight"] = to_bf16(rng.normal(0.0, 0.1, size=(1, 32)))


def _build_tiny_qwen4_checkpoint(ckpt_dir: Path, *, seed: int = 777) -> tuple[dict[str, Any], list[int]]:
    rng = np.random.default_rng(seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg_doc = _tiny_qwen4_config_doc()
    (ckpt_dir / CONFIG_FILENAME).write_text(json.dumps(cfg_doc, indent=2) + "\n", encoding="utf-8")

    tensors: dict[str, np.ndarray] = {
        EMBED_TOKENS_TENSOR: to_bf16(rng.normal(0.0, 0.4, size=(64, 32))),
        QWEN4_LM_HEAD_TENSOR: to_bf16(rng.normal(0.0, 0.2, size=(64, 32))),
        f"{QWEN4_FINAL_HC_PREFIX}hc_norm.weight": to_bf16(rng.uniform(-0.2, 0.2, size=(128,))),
        f"{QWEN4_FINAL_HC_PREFIX}input_mix_weight_down.weight": to_bf16(rng.normal(0.0, 0.08, size=(16, 128))),
        f"{QWEN4_FINAL_HC_PREFIX}input_mix_weight_up.weight": to_bf16(rng.normal(0.0, 0.08, size=(128, 16))),
    }
    for layer_idx, layer_type in enumerate(cfg_doc["text_config"]["layer_types"]):
        _populate_tiny_layer_weights(rng, tensors, layer_idx, layer_type)

    save_file(tensors, str(ckpt_dir / SINGLE_SAFETENSORS_FILENAME))
    return cfg_doc, [5, 12, 7, 19, 2, 31, 44, 9, 15, 22]


def _load_tiny_hf_text_model(ckpt_dir: Path, cfg_doc: dict[str, Any]) -> Any:
    text_cfg = _QWEN4_CFG_MOD.Qwen4MoeTextConfig(**cfg_doc["text_config"])
    text_cfg._attn_implementation = "eager"
    model = _QWEN4_MODELING_MOD.Qwen4MoeTextModel(text_cfg).to(dtype=_TORCH.float32).eval()
    lm_head = _TORCH.nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False).to(dtype=_TORCH.float32).eval()

    state: dict[str, Any] = {}
    ple_shards: dict[int, Any] = {}
    prefix = f"{MODEL_PREFIX}."
    with safe_open(str(ckpt_dir / SINGLE_SAFETENSORS_FILENAME), framework="pt", device="cpu") as reader:
        for key in list(reader.keys()):
            if key == QWEN4_LM_HEAD_TENSOR:
                lm_head.weight.data.copy_(reader.get_tensor(key).float())
            elif ".ngram_embedding.shard_" in key:
                shard_idx = int(key.rsplit("shard_", 1)[1].split(".", 1)[0])
                ple_shards[shard_idx] = reader.get_tensor(key).float()
            elif key.startswith(prefix):
                t = reader.get_tensor(key)
                state[key[len(prefix) :]] = t if t.dtype == _TORCH.int64 else t.float()

    state["layers.1.ple.ple_embedding.ngram_embedding.weight"] = _TORCH.cat(
        [ple_shards[idx] for idx in sorted(ple_shards)],
        dim=0,
    )
    model.load_state_dict(state, strict=True)
    return model, lm_head


def test_capture_qwen4_eval_package_headless_and_hf_parity(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "tiny_qwen4"
    cfg_doc, tokens = _build_tiny_qwen4_checkpoint(ckpt_dir)

    parsed_cfg = parse_qwen4_text_config(ckpt_dir)
    assert parsed_cfg.num_hidden_layers == 4
    assert parsed_cfg.layer_types == ("linear_attention", "linear_attention", "linear_attention", "indexed_attention")
    assert parsed_cfg.output_gate_type == "sigmoid"

    pkg_dir = tmp_path / "qwen4_eval_pkg"
    tok_csv = ",".join(str(t) for t in tokens)
    rc = run_golden_cli(
        [
            "capture-qwen4-eval",
            "--input",
            str(ckpt_dir),
            "--output",
            str(pkg_dir),
            "--token-ids",
            tok_csv,
            "--max-logit-rows",
            "4",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    manifest = verify_package(pkg_dir)
    assert manifest["metadata"]["arch"] == "qwen4_moe"

    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        names = set(reader.keys())
        assert {
            "prompt_token_ids",
            "embed_out",
            "layers.0.gdn_out",
            "layers.1.ple_out",
            "layers.1.gdn_out",
            "layers.3.qsa_out",
            "layers.3.qsa_topk_indices",
            "layers.3.out",
            "hyper_connection_mixer_out",
            "lm_head_logits",
            "ref_target_logprobs",
            "ref_top1_ids",
            "ref_metrics",
        } <= names
        assert reader.get_tensor("prompt_token_ids").tolist() == tokens
        assert reader.get_tensor("lm_head_logits").shape == (4, 64)
        assert reader.get_tensor("ref_target_logprobs").shape == (len(tokens) - 1,)
        assert reader.get_tensor("ref_top1_ids").shape == (len(tokens) - 1,)
        got_mixer = reader.get_tensor("hyper_connection_mixer_out")
        got_logits = reader.get_tensor("lm_head_logits")
        got_lp = reader.get_tensor("ref_target_logprobs")

    compact_dir = tmp_path / "qwen4_eval_compact"
    capture_qwen4_eval_package(
        compact_dir,
        input_dir=ckpt_dir,
        token_ids=tokens,
        capture_stage_traces=False,
        device="cpu",
    )
    verify_package(compact_dir)
    with safe_open(str(compact_dir / TENSORS_FILENAME), framework="numpy") as reader:
        assert "layers.0.gdn_out" not in set(reader.keys())
        assert "lm_head_logits" not in set(reader.keys())
        assert np.array_equal(reader.get_tensor("ref_target_logprobs"), got_lp)

    if _TORCH is not None and _QWEN4_CFG_MOD is not None and _QWEN4_MODELING_MOD is not None:
        hf_model, hf_lm_head = _load_tiny_hf_text_model(ckpt_dir, cfg_doc)
        with _TORCH.no_grad():
            t_in = _TORCH.tensor([tokens], dtype=_TORCH.long)
            hf_out = hf_model(input_ids=t_in, use_cache=False).last_hidden_state[0]
            hf_logits = hf_lm_head(hf_out.to(_TORCH.bfloat16).float()).numpy()
        assert np.allclose(got_mixer, hf_out.numpy(), rtol=0.0, atol=2e-4)
        assert np.allclose(got_logits, hf_logits[-4:], rtol=0.0, atol=5e-4)


def test_qwen4_eval_oracle_validation_edge_cases(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "tiny_qwen4_edges"
    cfg_doc, tokens = _build_tiny_qwen4_checkpoint(ckpt_dir)

    # seed == 0 is valid (non-negative integer).
    cfg_zero_seed = json.loads(json.dumps(cfg_doc))
    cfg_zero_seed["text_config"]["seed"] = 0
    (ckpt_dir / CONFIG_FILENAME).write_text(json.dumps(cfg_zero_seed) + "\n", encoding="utf-8")
    assert parse_qwen4_text_config(ckpt_dir).ple_seed == 0

    # Negative eos_token_id list entry is rejected.
    cfg_neg_eos = json.loads(json.dumps(cfg_doc))
    cfg_neg_eos["text_config"]["eos_token_id"] = [-1]
    (ckpt_dir / CONFIG_FILENAME).write_text(json.dumps(cfg_neg_eos) + "\n", encoding="utf-8")
    with pytest.raises(GoldenError, match="invalid eos_token_id"):
        parse_qwen4_text_config(ckpt_dir)

    # Restore valid config, inject NaN in lm_head.weight -> CPU path raises GoldenError.
    (ckpt_dir / CONFIG_FILENAME).write_text(json.dumps(cfg_doc) + "\n", encoding="utf-8")
    with safe_open(str(ckpt_dir / SINGLE_SAFETENSORS_FILENAME), framework="numpy") as reader:
        tensors = {k: reader.get_tensor(k) for k in list(reader.keys())}
    nan_tensors = dict(tensors)
    bad_lm = nan_tensors[QWEN4_LM_HEAD_TENSOR].astype(np.float32)
    bad_lm[0, 0] = np.nan
    nan_tensors[QWEN4_LM_HEAD_TENSOR] = to_bf16(bad_lm)
    nan_dir = tmp_path / "tiny_qwen4_nan_lm"
    nan_dir.mkdir()
    (nan_dir / CONFIG_FILENAME).write_text(json.dumps(cfg_doc) + "\n", encoding="utf-8")
    save_file(nan_tensors, str(nan_dir / SINGLE_SAFETENSORS_FILENAME))
    with pytest.raises(GoldenError, match="non-finite"):
        capture_qwen4_eval_package(tmp_path / "out_nan", input_dir=nan_dir, token_ids=tokens, device="cpu")

    # Missing MoE expert tensor raises GoldenError (never raw KeyError).
    miss_tensors = {k: v for k, v in tensors.items() if k != f"{MODEL_PREFIX}.layers.0.mlp.experts.gate_up_proj"}
    miss_dir = tmp_path / "tiny_qwen4_miss_moe"
    miss_dir.mkdir()
    (miss_dir / CONFIG_FILENAME).write_text(json.dumps(cfg_doc) + "\n", encoding="utf-8")
    save_file(miss_tensors, str(miss_dir / SINGLE_SAFETENSORS_FILENAME))
    with pytest.raises(GoldenError, match="missing required tensor"):
        capture_qwen4_eval_package(tmp_path / "out_miss", input_dir=miss_dir, token_ids=tokens, device="cpu")
