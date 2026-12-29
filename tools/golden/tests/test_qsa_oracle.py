"""Pytest suite for clean-room QSA oracle cross-verified against transformers qwen4_exp."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
import pytest
from safetensors import safe_open

from warp_golden.cli import run_cli as run_golden_cli
from warp_golden.package import TENSORS_FILENAME, GoldenError, verify_package
from warp_golden.qsa_oracle import (
    DEFAULT_QSA_CONFIG,
    QSA_HEAD_DIM,
    QSA_INDEXER_BUDGET,
    QSA_INDEXER_COMPRESS_RATIO,
    QSA_INDEXER_HEAD_DIM,
    QSA_INDEXER_N_HEADS,
    QSA_MAX_SELECTED_KEYS,
    QSA_MROPE_SECTION,
    QSA_NUM_ATTENTION_HEADS,
    QSA_NUM_KV_HEADS,
    QSA_PARTIAL_ROTARY_FACTOR,
    QSA_ROPE_THETA,
    QSA_ROTARY_DIM,
    Int8KvQuantized,
    Nvfp4FwhtKvQuantized,
    QsaAttentionWeights,
    QsaConfig,
    QsaIndexerWeights,
    apply_mrope_f64,
    compute_mrope_cos_sin_f64,
    dequantize_kv_int8,
    dequantize_kv_nvfp4_fwht256,
    fwht_f64,
    generate_qsa_ref_package,
    hadamard_matrix_f64,
    qsa_attention_step_ref,
    qsa_indexer_rollback,
    qsa_indexer_step_ref,
    qsa_kv_rollback,
    qsa_sparse_attention_core_ref,
    quantize_kv_int8,
    quantize_kv_nvfp4_fwht256,
    rmsnorm_one_plus_w,
)
from warp_golden.quant_oracle import UE4M3_MAX_CODE

_TORCH: Any
_DYNAMIC_CACHE: Any
_CREATE_COMPRESSION_MASK: Any
_QWEN4_TEXT_CONFIG: Any
_QWEN4_ATTENTION: Any
_QWEN4_QSA_INDEXER: Any
_QWEN4_RMS_NORM: Any
_QWEN4_ROTARY_EMB: Any
_APPLY_ROTARY_POS_EMB: Any
try:
    import torch as _torch_mod
    from transformers.cache_utils import DynamicCache as _DynamicCacheCls
    from transformers.masking_utils import create_compression_mask as _create_compression_mask_fn
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig as _Qwen4TextCfgCls
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextAttention as _Qwen4AttnCls,
    )
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextQSAIndexer as _Qwen4IndexerCls,
    )
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextRMSNorm as _Qwen4RmsNormCls,
    )
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextRotaryEmbedding as _Qwen4RotaryEmbCls,
    )
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        apply_rotary_pos_emb as _apply_rotary_pos_emb_fn,
    )

    _TORCH = _torch_mod
    _DYNAMIC_CACHE = _DynamicCacheCls
    _CREATE_COMPRESSION_MASK = _create_compression_mask_fn
    _QWEN4_TEXT_CONFIG = _Qwen4TextCfgCls
    _QWEN4_ATTENTION = _Qwen4AttnCls
    _QWEN4_QSA_INDEXER = _Qwen4IndexerCls
    _QWEN4_RMS_NORM = _Qwen4RmsNormCls
    _QWEN4_ROTARY_EMB = _Qwen4RotaryEmbCls
    _APPLY_ROTARY_POS_EMB = _apply_rotary_pos_emb_fn
except ModuleNotFoundError:
    _TORCH = None
    _DYNAMIC_CACHE = None
    _CREATE_COMPRESSION_MASK = None
    _QWEN4_TEXT_CONFIG = None
    _QWEN4_ATTENTION = None
    _QWEN4_QSA_INDEXER = None
    _QWEN4_RMS_NORM = None
    _QWEN4_ROTARY_EMB = None
    _APPLY_ROTARY_POS_EMB = None

_SKIP_NO_HF = pytest.mark.skipif(
    _TORCH is None or _QWEN4_TEXT_CONFIG is None or _QWEN4_ATTENTION is None,
    reason="requires optional warp-golden[hf] deps (torch + transformers qwen4_exp)",
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).reshape(-1)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(a64 - b64) / np.linalg.norm(b64))


def _make_hf_qsa_config(
    *,
    hidden_size: int = 256,
    indexer_budget: int = 16,
    num_attention_heads: int = QSA_NUM_ATTENTION_HEADS,
    num_kv_heads: int = QSA_NUM_KV_HEADS,
    head_dim: int = QSA_HEAD_DIM,
) -> Any:
    cfg = _QWEN4_TEXT_CONFIG(
        vocab_size=1024,
        hidden_size=hidden_size,
        num_hidden_layers=1,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        layer_types=["indexed_attention"],
        indexer_n_heads=QSA_INDEXER_N_HEADS,
        indexer_kv_heads=1,
        indexer_head_dim=QSA_INDEXER_HEAD_DIM,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=QSA_INDEXER_COMPRESS_RATIO,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": QSA_ROPE_THETA,
            "partial_rotary_factor": QSA_PARTIAL_ROTARY_FACTOR,
            "mrope_section": list(QSA_MROPE_SECTION),
            "mrope_interleaved": True,
        },
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    cfg._attn_implementation = "eager"
    return cfg


def test_qsa_constants_match_qwen4_35b_a3b() -> None:
    assert DEFAULT_QSA_CONFIG.num_attention_heads == 16
    assert DEFAULT_QSA_CONFIG.num_kv_heads == 2
    assert DEFAULT_QSA_CONFIG.head_dim == 256
    assert DEFAULT_QSA_CONFIG.rotary_dim == 64
    assert DEFAULT_QSA_CONFIG.mrope_section == (11, 11, 10)
    assert DEFAULT_QSA_CONFIG.indexer_n_heads == 4
    assert DEFAULT_QSA_CONFIG.indexer_kv_heads == 1
    assert DEFAULT_QSA_CONFIG.indexer_head_dim == 128
    assert DEFAULT_QSA_CONFIG.indexer_budget == 2048
    assert DEFAULT_QSA_CONFIG.indexer_compress_ratio == 4
    assert DEFAULT_QSA_CONFIG.group_budget == 512
    assert DEFAULT_QSA_CONFIG.max_selected_keys == 2051
    assert QSA_MAX_SELECTED_KEYS == 2051


@_SKIP_NO_HF
def test_mrope_3d_and_rmsnorm_match_hf_qwen4_exp() -> None:
    cfg = _make_hf_qsa_config()
    hf_rope = _QWEN4_ROTARY_EMB(cfg)
    hf_norm = _QWEN4_RMS_NORM(QSA_HEAD_DIM, eps=1e-6)

    rng = np.random.default_rng(11)
    norm_w = rng.uniform(-0.5, 0.7, size=(QSA_HEAD_DIM,)).astype(np.float32)
    with _TORCH.no_grad():
        hf_norm.weight.copy_(_TORCH.from_numpy(norm_w))

    # 3D multimodal (T, H, W) positions with distinct spatial coords.
    pos_3d = np.array(
        [
            [0, 1, 2, 2, 2, 2, 5, 6],
            [0, 1, 2, 2, 3, 3, 5, 6],
            [0, 1, 2, 3, 2, 3, 5, 6],
        ],
        dtype=np.int64,
    )
    x_f32 = rng.normal(0.0, 1.2, size=(8, QSA_NUM_ATTENTION_HEADS, QSA_HEAD_DIM)).astype(np.float32)

    # Compare 3D M-RoPE cos/sin and rotation against HF.
    cos_ref, sin_ref = compute_mrope_cos_sin_f64(pos_3d)
    assert cos_ref.shape == (8, QSA_ROTARY_DIM)
    assert sin_ref.shape == (8, QSA_ROTARY_DIM)

    with _TORCH.no_grad():
        x_t = _TORCH.from_numpy(x_f32).unsqueeze(0)  # [1, T, H, D]
        pos_t = _TORCH.from_numpy(pos_3d).unsqueeze(1)  # [3, 1, T]
        hf_cos, hf_sin = hf_rope(x_t, pos_t)
        hf_rot = _APPLY_ROTARY_POS_EMB(x_t, cos=hf_cos, sin=hf_sin, unsqueeze_dim=2).squeeze(0).numpy()
        hf_normed = hf_norm(x_t).squeeze(0).numpy()

    assert np.allclose(cos_ref, hf_cos.squeeze(0).numpy(), rtol=0.0, atol=2e-6)
    assert np.allclose(sin_ref, hf_sin.squeeze(0).numpy(), rtol=0.0, atol=2e-6)

    rot_ref = apply_mrope_f64(x_f32, cos_ref, sin_ref)
    assert np.allclose(rot_ref, hf_rot, rtol=0.0, atol=5e-6)
    # Unrotated suffix [64:256] must remain exact.
    assert np.array_equal(rot_ref[..., QSA_ROTARY_DIM:], x_f32.astype(np.float64)[..., QSA_ROTARY_DIM:])

    norm_ref = rmsnorm_one_plus_w(x_f32, norm_w, eps=1e-6)
    assert np.allclose(norm_ref, hf_normed, rtol=0.0, atol=1e-6)


@_SKIP_NO_HF
def test_qsa_indexer_matches_hf_across_group_boundaries_and_tail() -> None:
    _TORCH.manual_seed(17)
    cfg = _make_hf_qsa_config(hidden_size=128, indexer_budget=12)
    hf_rope = _QWEN4_ROTARY_EMB(cfg)
    hf_indexer = _QWEN4_QSA_INDEXER(cfg, layer_idx=0).eval()
    with _TORCH.no_grad():
        hf_indexer.q_layernorm.weight.uniform_(-0.3, 0.4)
        hf_indexer.k_layernorm.weight.uniform_(-0.3, 0.4)

    oracle_cfg = QsaConfig(hidden_size=128, indexer_budget=12)
    weights = QsaIndexerWeights(
        index_qk_proj_w=hf_indexer.index_qk_proj.weight.detach().float().numpy(),
        q_norm_w=hf_indexer.q_layernorm.weight.detach().float().numpy(),
        k_norm_w=hf_indexer.k_layernorm.weight.detach().float().numpy(),
    )

    # Full 25-token pass (6 complete groups + 1 tail token; budget=12 -> topk_3*4 + 3 tail = 15 indices).
    seq_len = 25
    h_t = _TORCH.randn(1, seq_len, 128, dtype=_TORCH.float32)
    pos_3d = _TORCH.arange(seq_len, dtype=_TORCH.long).view(1, 1, -1).expand(3, 1, -1)

    with _TORCH.no_grad():
        hf_cos, hf_sin = hf_rope(h_t, pos_3d)
        comp_mask = _CREATE_COMPRESSION_MASK(config=cfg, inputs_embeds=h_t, attention_mask=None, layer_idx=0)
        hf_topk = hf_indexer(h_t, (hf_cos, hf_sin), comp_mask).squeeze(0).numpy()

    cos_ref, sin_ref = compute_mrope_cos_sin_f64(np.arange(seq_len, dtype=np.int64))
    res_full = qsa_indexer_step_ref(h_t.squeeze(0).numpy(), cos_ref, sin_ref, weights, config=oracle_cfg)
    assert res_full.topk_indices_i32.shape == (seq_len, 12 + 3)
    assert np.array_equal(res_full.topk_indices_i32, hf_topk)

    # Verify early query positions: q=0..2 have 0 complete groups -> only tail slots populated, budget slots == -1.
    assert np.all(res_full.topk_indices_i32[0, :12] == -1)
    assert res_full.topk_indices_i32[0, 12:].tolist() == [0, -1, -1]
    assert res_full.topk_indices_i32[2, 12:].tolist() == [0, 1, 2]
    # q=3 completes group 0 [0,1,2,3], leaving empty tail [-1,-1,-1].
    assert res_full.topk_indices_i32[3, :4].tolist() == [0, 1, 2, 3]
    assert res_full.topk_indices_i32[3, 12:].tolist() == [-1, -1, -1]
    # q=24 has 6 complete groups (selects topk_3 = 12 keys) + 1 tail key [24, -1, -1].
    assert int(np.sum(res_full.topk_indices_i32[24] >= 0)) == 13
    assert res_full.topk_indices_i32[24, 12:].tolist() == [24, -1, -1]

    # Multi-step streaming with HF DynamicCache: prefill 13 (3 groups + 1 tail) -> chunk 5 -> decode 7.
    cache = _DYNAMIC_CACHE(config=cfg)
    h_np = h_t.squeeze(0).numpy()
    state = None
    chunks = [(0, 13), (13, 18), (18, 25)]
    for start, end in chunks:
        with _TORCH.no_grad():
            h_chunk = h_t[:, start:end]
            p_chunk = pos_3d[:, :, start:end]
            c_cos, c_sin = hf_rope(h_chunk, p_chunk)
            c_mask = _CREATE_COMPRESSION_MASK(
                config=cfg, inputs_embeds=h_chunk, attention_mask=None, cache=cache, layer_idx=0
            )
            hf_step = hf_indexer(h_chunk, (c_cos, c_sin), c_mask, cache=cache).squeeze(0).numpy()
            # Advance cache seq_len via dummy K/V update so get_query_offset matches end.
            dummy_kv = _TORCH.zeros(1, QSA_NUM_KV_HEADS, end - start, QSA_HEAD_DIM)
            cache.update(dummy_kv, dummy_kv, 0)

        step_res = qsa_indexer_step_ref(
            h_np[start:end],
            cos_ref[start:end],
            sin_ref[start:end],
            weights,
            config=oracle_cfg,
            state=state,
        )
        state = step_res.next_state
        assert np.array_equal(step_res.topk_indices_i32, hf_step)
        assert np.array_equal(step_res.topk_indices_i32, res_full.topk_indices_i32[start:end])


def test_qsa_indexer_deterministic_tie_break_and_relu_before_sum() -> None:
    cfg = QsaConfig(
        hidden_size=32,
        head_dim=64,
        partial_rotary_factor=0.5,
        mrope_section=(6, 5, 5),
        indexer_head_dim=32,
        indexer_budget=8,
    )
    # All-zero projections produce identical 0.0 scores -> deterministic lowest indices [0, 1].
    zero_w = QsaIndexerWeights(
        index_qk_proj_w=np.zeros((5 * 32, 32), dtype=np.float64),
        q_norm_w=np.zeros(32, dtype=np.float64),
        k_norm_w=np.zeros(32, dtype=np.float64),
    )
    h = np.ones((16, 32), dtype=np.float64)
    cos, sin = compute_mrope_cos_sin_f64(
        np.arange(16, dtype=np.int64),
        head_dim=64,
        partial_rotary_factor=0.5,
        mrope_section=(6, 5, 5),
    )
    res = qsa_indexer_step_ref(h, cos, sin, zero_w, config=cfg)
    assert res.topk_indices_i32[15, :8].tolist() == [0, 1, 2, 3, 4, 5, 6, 7]

    # Negative/positive per-head dot products: ReLU BEFORE summing must strictly differ from ReLU AFTER summing.
    rng = np.random.default_rng(77)
    w_mix = QsaIndexerWeights(
        index_qk_proj_w=rng.normal(0.0, 0.5, size=(5 * 32, 32)),
        q_norm_w=rng.uniform(-0.2, 0.2, size=(32,)),
        k_norm_w=rng.uniform(-0.2, 0.2, size=(32,)),
    )
    h_rand = rng.normal(0.0, 1.0, size=(12, 32))
    res_mix = qsa_indexer_step_ref(h_rand, cos[:12], sin[:12], w_mix, config=cfg)
    raw_dots = np.matmul(
        res_mix.q_prepped_f64.astype(np.float32),
        res_mix.next_state.compressed_k_f64.astype(np.float32).T,
    )
    wrong_after_sum = np.maximum(np.sum(raw_dots, axis=1), 0.0) * cfg.indexer_scale
    assert float(np.max(np.abs(res_mix.scores_f64[11] - wrong_after_sum[11]))) > 0.1


def test_fwht256_orthogonality_and_kv_quant_roundtrip() -> None:
    h_mat = hadamard_matrix_f64(QSA_HEAD_DIM)
    assert np.allclose(h_mat, h_mat.T, rtol=0.0, atol=1e-15)
    assert np.allclose(h_mat @ h_mat, np.eye(QSA_HEAD_DIM), rtol=0.0, atol=1e-13)

    rng = np.random.default_rng(31)
    q = rng.normal(0.0, 1.0, size=(6, QSA_NUM_ATTENTION_HEADS, QSA_HEAD_DIM))
    k = rng.normal(0.0, 1.0, size=(6, QSA_NUM_KV_HEADS, QSA_HEAD_DIM))

    q_fwht = fwht_f64(q)
    assert np.allclose(q_fwht, q @ h_mat, rtol=0.0, atol=1e-13)
    assert np.allclose(fwht_f64(q_fwht), q, rtol=0.0, atol=1e-13)
    # Inner product invariance: (QH)(KH)^T == QK^T.
    k_fwht = fwht_f64(k)
    assert np.allclose(q_fwht[:, 0] @ k_fwht[:, 0].T, q[:, 0] @ k[:, 0].T, rtol=0.0, atol=1e-12)

    # INT8 KV quant/dequant with FP16 scales (group_size=32 & full-head group_size=256) + zero-row handling.
    k_with_zero = k.copy()
    k_with_zero[0, 0, :] = 0.0
    int8_q = quantize_kv_int8(k_with_zero, group_size=32)
    assert int8_q.scales_f16.dtype == np.dtype(np.float16)
    assert int8_q.scales_f16.shape == (6, QSA_NUM_KV_HEADS, QSA_HEAD_DIM // 32)
    # Match torch.float16 bit pattern exactly when torch is installed.
    if _TORCH is not None:
        assert np.array_equal(
            int8_q.scales_f16.view(np.uint16),
            _TORCH.from_numpy(int8_q.scales_f16).to(_TORCH.float16).numpy().view(np.uint16),
        )
    int8_deq = dequantize_kv_int8(int8_q)
    assert np.array_equal(int8_deq[0, 0], np.zeros(QSA_HEAD_DIM))
    assert _rel_l2(int8_deq, k_with_zero) < 0.015

    int8_per_head = quantize_kv_int8(k_with_zero, group_size=QSA_HEAD_DIM)
    assert int8_per_head.scales_f16.dtype == np.dtype(np.float16)
    assert int8_per_head.scales_f16.shape == (6, QSA_NUM_KV_HEADS, 1)
    assert _rel_l2(dequantize_kv_int8(int8_per_head), k_with_zero) < 0.025

    # Negative control: non-finite FP16 scale rejected strictly.
    bad_f16_scales = int8_q.scales_f16.copy()
    bad_f16_scales[1, 0, 0] = np.float16(np.nan)
    with pytest.raises(GoldenError, match="non-finite"):
        dequantize_kv_int8(Int8KvQuantized(codes_i8=int8_q.codes_i8, scales_f16=bad_f16_scales, group_size=32))

    # NVFP4+FWHT256 KV quant/dequant: UE4M3 <= 0x7E, zero-vector handling, spatial vs Hadamard domain.
    nv_q = quantize_kv_nvfp4_fwht256(k_with_zero)
    assert int(np.max(nv_q.scales_u8)) <= UE4M3_MAX_CODE
    assert np.all(nv_q.scales_u8[0, 0] == 0)
    nv_deq_had = dequantize_kv_nvfp4_fwht256(nv_q, inverse_fwht=False)
    nv_deq_spa = dequantize_kv_nvfp4_fwht256(nv_q, inverse_fwht=True)
    assert np.allclose(fwht_f64(nv_deq_had), nv_deq_spa, rtol=0.0, atol=1e-13)
    assert _rel_l2(nv_deq_spa, k_with_zero) < 0.14

    # Negative control: illegal UE4M3 scale byte 0x7F rejected.
    bad_scales = nv_q.scales_u8.copy()
    bad_scales[1, 0, 0] = 0x7F
    with pytest.raises(GoldenError, match="illegal UE4M3 scale"):
        dequantize_kv_nvfp4_fwht256(
            Nvfp4FwhtKvQuantized(codes_u8=nv_q.codes_u8, scales_u8=bad_scales, global_scales_f32=nv_q.global_scales_f32)
        )


@_SKIP_NO_HF
def test_full_qsa_attention_matches_hf_and_verify_rollback_exact() -> None:
    _TORCH.manual_seed(43)
    cfg = _make_hf_qsa_config(hidden_size=128, indexer_budget=16)
    hf_rope = _QWEN4_ROTARY_EMB(cfg)
    hf_attn = _QWEN4_ATTENTION(cfg, layer_idx=0).eval()
    with _TORCH.no_grad():
        hf_attn.q_norm.weight.uniform_(-0.3, 0.4)
        hf_attn.k_norm.weight.uniform_(-0.3, 0.4)
        hf_attn.indexer.q_layernorm.weight.uniform_(-0.3, 0.4)
        hf_attn.indexer.k_layernorm.weight.uniform_(-0.3, 0.4)

    oracle_cfg = QsaConfig(hidden_size=128, indexer_budget=16)
    weights = QsaAttentionWeights(
        q_proj_w=hf_attn.q_proj.weight.detach().float().numpy(),
        k_proj_w=hf_attn.k_proj.weight.detach().float().numpy(),
        v_proj_w=hf_attn.v_proj.weight.detach().float().numpy(),
        o_proj_w=hf_attn.o_proj.weight.detach().float().numpy(),
        q_norm_w=hf_attn.q_norm.weight.detach().float().numpy(),
        k_norm_w=hf_attn.k_norm.weight.detach().float().numpy(),
        indexer=QsaIndexerWeights(
            index_qk_proj_w=hf_attn.indexer.index_qk_proj.weight.detach().float().numpy(),
            q_norm_w=hf_attn.indexer.q_layernorm.weight.detach().float().numpy(),
            k_norm_w=hf_attn.indexer.k_layernorm.weight.detach().float().numpy(),
        ),
    )

    seq_len = 29
    h_t = _TORCH.randn(1, seq_len, 128, dtype=_TORCH.float32)
    pos_3d = _TORCH.arange(seq_len, dtype=_TORCH.long).view(1, 1, -1).expand(3, 1, -1)
    with _TORCH.no_grad():
        hf_cos, hf_sin = hf_rope(h_t, pos_3d)
        comp_mask = _CREATE_COMPRESSION_MASK(config=cfg, inputs_embeds=h_t, attention_mask=None, layer_idx=0)
        hf_out, _ = hf_attn(h_t, (hf_cos, hf_sin), attention_mask=comp_mask)

    h_np = h_t.squeeze(0).numpy()
    pos_np = np.arange(seq_len, dtype=np.int64)
    res_exact = qsa_attention_step_ref(h_np, pos_np, weights, config=oracle_cfg, kv_mode="exact")
    assert np.allclose(res_exact.o_proj_f64, hf_out.squeeze(0).numpy(), rtol=0.0, atol=2e-5)

    # Quantized INT8 and NVFP4+FWHT256 KV modes stay closely aligned with exact sparse attention.
    res_int8 = qsa_attention_step_ref(h_np, pos_np, weights, config=oracle_cfg, kv_mode="int8")
    res_nvfp4 = qsa_attention_step_ref(h_np, pos_np, weights, config=oracle_cfg, kv_mode="nvfp4_fwht256")
    assert _rel_l2(res_int8.o_gated_f64, res_exact.o_gated_f64) < 0.02
    assert _rel_l2(res_nvfp4.o_gated_f64, res_exact.o_gated_f64) < 0.15

    # O(1) Hadamard-domain sparse attention equals explicit spatial-domain dequantized attention to < 1e-12.
    k_spa = dequantize_kv_nvfp4_fwht256(quantize_kv_nvfp4_fwht256(res_exact.next_kv_state.k_f64), inverse_fwht=True)
    v_spa = dequantize_kv_nvfp4_fwht256(quantize_kv_nvfp4_fwht256(res_exact.next_kv_state.v_f64), inverse_fwht=True)
    gate_zero = np.zeros_like(res_exact.q_prepped_f64)
    o_had, _ = qsa_sparse_attention_core_ref(
        res_exact.q_prepped_f64,
        res_exact.next_kv_state.k_f64,
        res_exact.next_kv_state.v_f64,
        gate_zero,
        res_exact.topk_indices_i32,
        kv_mode="nvfp4_fwht256",
    )
    o_spa, _ = qsa_sparse_attention_core_ref(
        res_exact.q_prepped_f64,
        k_spa,
        v_spa,
        gate_zero,
        res_exact.topk_indices_i32,
        kv_mode="exact",
    )
    assert np.allclose(o_had, o_spa, rtol=0.0, atol=1e-12)

    # Multi-step NT=8 verify + rollback (accept 0, 5, 8) matches fresh causal runs bit-for-bit.
    prefill_len = 13
    verify_nt = 8
    pre = qsa_attention_step_ref(h_np[:prefill_len], pos_np[:prefill_len], weights, config=oracle_cfg)
    for accept_len in (0, 5, 8):
        rolled = qsa_kv_rollback(
            pre.next_kv_state,
            h_np[prefill_len : prefill_len + verify_nt],
            pos_np[prefill_len : prefill_len + verify_nt],
            weights,
            accept_len=accept_len,
            config=oracle_cfg,
        )
        assert rolled.k_f64.shape[0] == prefill_len + accept_len
        assert rolled.indexer_state.past_len == prefill_len + accept_len
        assert rolled.indexer_state.tail_k_f64.shape[0] == (prefill_len + accept_len) % QSA_INDEXER_COMPRESS_RATIO

        # Verify next 3 tokens after rollback match a fresh continuous run of [prefill + accepted + next3].
        next_start = prefill_len + accept_len
        next_end = next_start + 3
        cont = qsa_attention_step_ref(
            h_np[next_start:next_end],
            pos_np[next_start:next_end],
            weights,
            config=oracle_cfg,
            kv_state=rolled,
        )
        fresh = qsa_attention_step_ref(h_np[:next_end], pos_np[:next_end], weights, config=oracle_cfg)
        assert np.array_equal(cont.topk_indices_i32, fresh.topk_indices_i32[next_start:next_end])
        assert np.allclose(cont.o_proj_f64, fresh.o_proj_f64[next_start:next_end], rtol=0.0, atol=1e-12)

    # Direct indexer rollback helper matches full kv rollback.
    cos_all, sin_all = compute_mrope_cos_sin_f64(pos_np)
    idx_rolled = qsa_indexer_rollback(
        pre.next_kv_state.indexer_state,
        h_np[prefill_len : prefill_len + verify_nt],
        cos_all[prefill_len : prefill_len + verify_nt],
        sin_all[prefill_len : prefill_len + verify_nt],
        weights.indexer,
        accept_len=5,
        config=oracle_cfg,
    )
    assert idx_rolled.past_len == prefill_len + 5


def test_generate_qsa_ref_package_and_cli(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "qsa_ref"
    assert run_golden_cli(["generate-qsa-ref", "--output", str(pkg_dir)]) == 0
    manifest = verify_package(pkg_dir)
    assert manifest["repo_id"] == "warp/qsa-oracle"

    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        cos_full = reader.get_tensor("mrope_3d.cos_f32")
        sin_full = reader.get_tensor("mrope_3d.sin_f32")
        cos_half = reader.get_tensor("mrope_3d.cos_half_f32")
        sin_half = reader.get_tensor("mrope_3d.sin_half_f32")
        assert cos_full.shape == (12, QSA_ROTARY_DIM)
        assert cos_half.shape == (12, QSA_ROTARY_DIM // 2)
        assert sin_half.shape == (12, QSA_ROTARY_DIM // 2)
        assert np.array_equal(cos_full[:, : QSA_ROTARY_DIM // 2], cos_half)
        assert np.array_equal(cos_full[:, QSA_ROTARY_DIM // 2 :], cos_half)
        assert np.array_equal(sin_full[:, : QSA_ROTARY_DIM // 2], sin_half)
        assert np.array_equal(sin_full[:, QSA_ROTARY_DIM // 2 :], sin_half)
        int8_scales = reader.get_tensor("kv_quant.int8_scales_f16")
        assert int8_scales.dtype == np.dtype(np.float16)
        assert int8_scales.shape == (12, QSA_NUM_KV_HEADS, QSA_HEAD_DIM // 32)
        assert reader.get_tensor("fwht256.out_f32").shape == (8, QSA_HEAD_DIM)
        assert int(np.max(reader.get_tensor("kv_quant.nvfp4_scales_u8"))) <= UE4M3_MAX_CODE
        assert reader.get_tensor("qsa_verify_rollback.verify_topk_i32").shape == (8, 19)
        o_exact = reader.get_tensor("qsa_verify_rollback.verify_o_gated_exact_f32")
        o_int8 = reader.get_tensor("qsa_verify_rollback.verify_o_gated_int8_f32")
        o_nvfp4 = reader.get_tensor("qsa_verify_rollback.verify_o_gated_nvfp4_f32")
        assert _rel_l2(o_int8, o_exact) < 0.02
        assert _rel_l2(o_nvfp4, o_exact) < 0.15

    # Determinism check.
    pkg_dir_2 = tmp_path / "qsa_ref_2"
    manifest_2 = generate_qsa_ref_package(pkg_dir_2)
    assert manifest_2["files_sha256"] == manifest["files_sha256"]

    # Negative validation checks.
    with pytest.raises(GoldenError, match="power of two"):
        hadamard_matrix_f64(192)
    with pytest.raises(GoldenError, match="indexer_budget"):
        qsa_indexer_step_ref(
            np.ones((4, 16)),
            np.ones((4, 4)),
            np.ones((4, 4)),
            QsaIndexerWeights(np.zeros((20, 16)), np.zeros(4), np.zeros(4)),
            config=QsaConfig(
                hidden_size=16, head_dim=16, mrope_section=(1, 1, 0), indexer_head_dim=4, indexer_budget=7
            ),
        )
    assert QSA_INDEXER_BUDGET == 2048
    assert ml_dtypes.bfloat16 is not None
