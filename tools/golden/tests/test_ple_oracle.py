"""Pytest suite for PLE oracle (SplitMix64, IQ4_NL_ROW, PLELayer) & Qwen4 MoE profile capture."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors import safe_open

from warp_golden.cli import run_cli as run_golden_cli
from warp_golden.moe_prof_capture import (
    WARP_MOE_PROF_HEADER_SIZE,
    _build_calibration_prompts,
    build_synthetic_zipf_profile,
    capture_hf_moe_profile,
    read_moe_prof_binary,
    serialize_moe_prof_binary,
)
from warp_golden.package import TENSORS_FILENAME, GoldenError, verify_package
from warp_golden.ple_oracle import (
    DEFAULT_PLE_CONFIG,
    IQ4_NL_BLOCK_SIZE,
    IQ4_NL_ROW_BYTES,
    IQ4_NL_ROW_DIM,
    KVALUES_IQ4NL,
    PLE_CONV_DILATION,
    PLE_EOS_TOKEN_ID,
    PLE_EXPECTED_PADDED_VOCAB_SIZE,
    PLE_HEADS_PER_NGRAM,
    PLE_NGRAM_SIZE,
    PLE_NGRAM_VOCAB_SIZE_BASE,
    PLE_SHORT_CONV_STATE_LEN,
    PLE_UNIGRAM_VOCAB_SIZE,
    PLE_VOCAB_DIVISOR,
    PleConfig,
    PleWeights,
    build_layer_multipliers,
    build_ple_hash_params,
    compute_ngram_ids,
    dequantize_row_iq4_nl_ref,
    dilated_causal_conv1d_silu_ref,
    generate_ple_ref_package,
    ple_layer_step_ref,
    ple_state_rollback,
    quantize_row_iq4_nl_ref,
    rollback_conv_state,
    rollback_ngram_context,
    shift_right_ignore_eos,
    signed_sqrt_cross_gate_f64,
)

_TORCH: Any
_SAVE_TORCH_FILE: Any
_DYNAMIC_CACHE: Any
_QWEN4_TEXT_CONFIG: Any
_QWEN4_TEXT_MODEL: Any
_QWEN4_NGRAM_EMBED: Any
_QWEN4_PLE_LAYER: Any
_HF_BUILD_LAYER_MULTIPLIERS: Any
try:
    import torch as _torch_mod
    from safetensors.torch import save_file as _save_torch_file_fn
    from transformers.cache_utils import DynamicCache as _DynamicCacheCls
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig as _Qwen4TextCfgCls
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextModel as _Qwen4TextModelCls,
    )
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextNGramEmbedding as _Qwen4NGramEmbedCls,
    )
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextPLELayer as _Qwen4PleLayerCls,
    )
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        _build_layer_multipliers as _hf_build_layer_multipliers_fn,
    )

    _TORCH = _torch_mod
    _SAVE_TORCH_FILE = _save_torch_file_fn
    _DYNAMIC_CACHE = _DynamicCacheCls
    _QWEN4_TEXT_CONFIG = _Qwen4TextCfgCls
    _QWEN4_TEXT_MODEL = _Qwen4TextModelCls
    _QWEN4_NGRAM_EMBED = _Qwen4NGramEmbedCls
    _QWEN4_PLE_LAYER = _Qwen4PleLayerCls
    _HF_BUILD_LAYER_MULTIPLIERS = _hf_build_layer_multipliers_fn
except ModuleNotFoundError:
    _TORCH = None
    _SAVE_TORCH_FILE = None
    _DYNAMIC_CACHE = None
    _QWEN4_TEXT_CONFIG = None
    _QWEN4_TEXT_MODEL = None
    _QWEN4_NGRAM_EMBED = None
    _QWEN4_PLE_LAYER = None
    _HF_BUILD_LAYER_MULTIPLIERS = None

_SKIP_NO_HF = pytest.mark.skipif(
    _TORCH is None or _QWEN4_TEXT_CONFIG is None or _QWEN4_PLE_LAYER is None,
    reason="requires optional warp-golden[hf] deps (torch + transformers qwen4_exp)",
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).reshape(-1)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(a64 - b64) / np.linalg.norm(b64))


def _make_hf_ple_config(
    *,
    vocab_size: int = 1024,
    hidden_size: int = 64,
    ple_embed_dim: int = 64,
    heads_per_ngram: int = 2,
    ngram_vocab_size_base: int = 100,
    make_divisible_by: int = 16,
    eos_token_id: int = 2,
    num_hidden_layers: int = 2,
) -> Any:
    return _QWEN4_TEXT_CONFIG(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        rms_norm_eps=1e-6,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=ple_embed_dim,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=make_divisible_by,
        seed=1234,
        eos_token_id=eos_token_id,
        layer_types=["linear_attention"] * num_hidden_layers,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        output_gate_type="sigmoid",
    )


def test_qwen4_35b_a3b_prime_head_sizes_and_splitmix64_exact_match() -> None:
    params = build_ple_hash_params(DEFAULT_PLE_CONFIG, ple_layer_index=0)
    assert len(params.head_vocab_sizes_i64) == 16
    assert len(params.head_offsets_i64) == 16
    assert int(np.sum(params.head_vocab_sizes_i64)) == params.total_vocab_size
    assert params.total_vocab_size == 160_003_086
    assert params.padded_vocab_size == 160_003_584
    assert params.padded_vocab_size == PLE_EXPECTED_PADDED_VOCAB_SIZE
    assert params.padded_vocab_size % PLE_VOCAB_DIVISOR == 0
    assert params.padded_vocab_size % 128 == 0  # Divisible by split_ngram_parts=128.

    # Verify exact SplitMix64 multipliers against upstream modeling_qwen4_exp._build_layer_multipliers.
    ref_mults = build_layer_multipliers(PLE_UNIGRAM_VOCAB_SIZE, PLE_NGRAM_SIZE, 0, 1234)
    assert np.array_equal(params.multipliers_i64, ref_mults)
    if _HF_BUILD_LAYER_MULTIPLIERS is not None:
        hf_mults = _HF_BUILD_LAYER_MULTIPLIERS(PLE_UNIGRAM_VOCAB_SIZE, PLE_NGRAM_SIZE, 0, 1234).numpy()
        assert np.array_equal(ref_mults, hf_mults)
    assert PLE_NGRAM_VOCAB_SIZE_BASE == 10_000_000
    assert PLE_HEADS_PER_NGRAM == 8
    assert PLE_EOS_TOKEN_ID == 248044


@_SKIP_NO_HF
def test_ngram_shift_and_caching_match_hf_qwen4_exp() -> None:
    cfg = _make_hf_ple_config()
    assert cfg.ple_embed_dim is not None
    ple_embed_dim = cfg.ple_embed_dim
    hf_embed = _QWEN4_NGRAM_EMBED(cfg, ple_embed_dim, layer_idx=1, ple_layer_index=0).eval()
    # Encode row index directly into embedding column 0 so we can read back exact hashed row IDs from HF forward!
    num_rows, head_dim = hf_embed.ngram_embedding.weight.shape
    with _TORCH.no_grad():
        row_ids = _TORCH.arange(num_rows, dtype=_TORCH.float32).unsqueeze(1).expand(num_rows, head_dim)
        hf_embed.ngram_embedding.weight.copy_(row_ids)

    oracle_cfg = PleConfig(
        hidden_size=cfg.hidden_size,
        hc_count=cfg.hc_count,
        ple_embed_dim=ple_embed_dim,
        ple_conv_kernel_size=cfg.ple_conv_kernel_size,
        ngram_size=cfg.ngram_size,
        heads_per_ngram=cfg.heads_per_ngram,
        unigram_vocab_size=cfg.vocab_size,
        ngram_vocab_size_base=cfg.ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=cfg.make_ngram_vocab_size_divisible_by,
        seed=cfg.seed,
        eos_token_id=2,
    )
    params = build_ple_hash_params(oracle_cfg, ple_layer_index=0)
    assert np.array_equal(params.head_vocab_sizes_i64, hf_embed.ngram_heads_vocab_sizes.numpy())
    assert np.array_equal(params.head_offsets_i64, hf_embed.ngram_heads_offsets.numpy())
    assert np.array_equal(params.multipliers_i64, hf_embed.layer_multipliers.numpy())

    # Test _shift_right_ignore_eos across start-of-seq, mid-seq EOS, and consecutive EOS.
    tok_seq = np.array([10, 20, 2, 30, 40, 2, 2, 50, 60, 70], dtype=np.int64)
    for shift in (0, 1, 2):
        hf_shifted = hf_embed._shift_right_ignore_eos(_TORCH.from_numpy(tok_seq).unsqueeze(0), shift).squeeze(0).numpy()
        ref_shifted = shift_right_ignore_eos(tok_seq, shift, eos_token_id=2)
        assert np.array_equal(ref_shifted, hf_shifted)

    # Full pass vs HF forward.
    with _TORCH.no_grad():
        hf_out_full = hf_embed(_TORCH.from_numpy(tok_seq).unsqueeze(0), cache=None).squeeze(0)
        hf_ids_full = hf_out_full.reshape(tok_seq.size, oracle_cfg.ngram_heads, head_dim)[:, :, 0].long().numpy()
    ref_ids_full, ref_ctx_full = compute_ngram_ids(tok_seq, params=params, config=oracle_cfg)
    assert np.array_equal(ref_ids_full, hf_ids_full)
    assert ref_ctx_full.tolist() == [60, 70]

    # Multi-step cached pass (prefill 1 token < context_len=2, then 4, then 5) matches HF DynamicCache bit-exact.
    cache = _DYNAMIC_CACHE(config=cfg)
    ctx: np.ndarray | None = None
    for start, end in ((0, 1), (1, 5), (5, 10)):
        chunk = tok_seq[start:end]
        with _TORCH.no_grad():
            hf_chunk = hf_embed(_TORCH.from_numpy(chunk).unsqueeze(0), cache=cache).squeeze(0)
            hf_chunk_ids = hf_chunk.reshape(chunk.size, oracle_cfg.ngram_heads, head_dim)[:, :, 0].long().numpy()
        ref_chunk_ids, ctx = compute_ngram_ids(chunk, params=params, config=oracle_cfg, prev_context=ctx)
        assert np.array_equal(ref_chunk_ids, hf_chunk_ids)
        assert np.array_equal(ref_chunk_ids, ref_ids_full[start:end])

    # NT=8 verify + rollback across EOS boundary.
    pre_ids, pre_ctx = compute_ngram_ids(tok_seq[:4], params=params, config=oracle_cfg)
    _ = pre_ids
    for accept_len in (0, 1, 3, 6):
        rolled_ctx = rollback_ngram_context(pre_ctx, tok_seq[4:], accept_len, config=oracle_cfg)
        next_ids, _ = compute_ngram_ids(
            tok_seq[4 + accept_len : 4 + accept_len + 2] if 4 + accept_len < 9 else np.array([80, 90], dtype=np.int64),
            params=params,
            config=oracle_cfg,
            prev_context=rolled_ctx,
        )
        if 4 + accept_len < 9:
            assert np.array_equal(next_ids, ref_ids_full[4 + accept_len : 4 + accept_len + 2])


def test_iq4_nl_row_layout_roundtrip_refinement_and_negative_controls() -> None:
    assert len(KVALUES_IQ4NL) == 16
    assert IQ4_NL_ROW_BYTES == 72
    assert IQ4_NL_ROW_DIM == 128

    rng = np.random.default_rng(55)
    # 1. Exact grid-representable rows with both positive and negative FP16 scales round-trip bit-exact!
    lut = np.array(KVALUES_IQ4NL, dtype=np.float64)
    for scale_val in (0.03125, -0.0625, 0.125, -0.25):
        codes = rng.integers(0, 16, size=(IQ4_NL_ROW_DIM,))
        # Guarantee each 32-element block contains at least one extreme at kvalues_iq4nl[0] = -127.
        codes[0::IQ4_NL_BLOCK_SIZE] = 0
        row_exact = (lut[codes] * scale_val).astype(np.float64)
        packed = quantize_row_iq4_nl_ref(row_exact, refine_steps=2)
        assert packed.shape == (IQ4_NL_ROW_BYTES,)
        # Verify exact block_iq4_nl binary format: 2 B little-endian FP16 scale + 16 B split-16 nibbles.
        d0 = struct.unpack("<e", packed[:2].tobytes())[0]
        assert d0 == pytest.approx(scale_val, abs=0.0)
        assert (packed[2] & 0x0F) == int(codes[0])
        assert (packed[2] >> 4) == int(codes[16])

        deq = dequantize_row_iq4_nl_ref(packed, row_dim=IQ4_NL_ROW_DIM)
        assert np.array_equal(deq, row_exact)

    # 2. All-zero row encodes to zero bytes and dequantizes to exact zeros.
    zero_packed = quantize_row_iq4_nl_ref(np.zeros(IQ4_NL_ROW_DIM, dtype=np.float32))
    assert np.all(zero_packed == 0)
    assert np.array_equal(dequantize_row_iq4_nl_ref(zero_packed), np.zeros(IQ4_NL_ROW_DIM))

    # 3. 2-step L2 refinement achieves strictly lower RMSE than 0-step absmax initialization on Gaussian rows.
    gauss = rng.normal(0.0, 0.5, size=(32, IQ4_NL_ROW_DIM)).astype(np.float32)
    p0 = quantize_row_iq4_nl_ref(gauss, refine_steps=0)
    p2 = quantize_row_iq4_nl_ref(gauss, refine_steps=2)
    err0 = _rel_l2(dequantize_row_iq4_nl_ref(p0), gauss)
    err2 = _rel_l2(dequantize_row_iq4_nl_ref(p2), gauss)
    assert err2 < err0
    assert err2 < 0.08

    # 4. Negative controls: NaN / Inf FP16 scale bytes rejected strictly.
    for bad_u16 in (0x7E00, 0x7C00, 0xFC00):
        tampered = p2[0].copy()
        tampered[:2] = np.frombuffer(struct.pack("<H", bad_u16), dtype=np.uint8)
        with pytest.raises(GoldenError, match="non-finite FP16 scale"):
            dequantize_row_iq4_nl_ref(tampered)


@_SKIP_NO_HF
def test_ple_layer_signed_sqrt_dilated_conv_and_rollback_match_hf() -> None:
    _TORCH.manual_seed(91)
    cfg = _make_hf_ple_config(hidden_size=64, ple_embed_dim=64, heads_per_ngram=2)
    hf_ple = _QWEN4_PLE_LAYER(cfg, layer_idx=1, ple_layer_index=0).eval()
    with _TORCH.no_grad():
        hf_ple.norm_key.weight.uniform_(-0.3, 0.4)
        hf_ple.norm_query.weight.uniform_(-0.3, 0.4)
        hf_ple.norm_conv.weight.uniform_(-0.3, 0.4)
        hf_ple.conv1d.weight.normal_(0.0, 0.3)

    assert cfg.ple_embed_dim is not None
    oracle_cfg = PleConfig(
        hidden_size=cfg.hidden_size,
        hc_count=cfg.hc_count,
        ple_embed_dim=cfg.ple_embed_dim,
        ple_conv_kernel_size=cfg.ple_conv_kernel_size,
        ngram_size=cfg.ngram_size,
        heads_per_ngram=cfg.heads_per_ngram,
        unigram_vocab_size=cfg.vocab_size,
        ngram_vocab_size_base=cfg.ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=cfg.make_ngram_vocab_size_divisible_by,
        seed=cfg.seed,
        eos_token_id=2,
    )
    params = build_ple_hash_params(oracle_cfg, ple_layer_index=0)
    weights = PleWeights(
        key_proj_w=hf_ple.key_proj.weight.detach().float().numpy(),
        value_proj_w=hf_ple.value_proj.weight.detach().float().numpy(),
        norm_key_w=hf_ple.norm_key.weight.detach().float().numpy(),
        norm_query_w=hf_ple.norm_query.weight.detach().float().numpy(),
        norm_conv_w=hf_ple.norm_conv.weight.detach().float().numpy(),
        conv_w=hf_ple.conv1d.weight.detach().float().squeeze(1).numpy(),
    )

    seq_len = 22  # Exercises all 4 dilated taps (0, 3, 6, 9) and 9-token state.
    hc_hidden = cfg.hc_count * cfg.hidden_size
    h_t = _TORCH.randn(1, seq_len, hc_hidden, dtype=_TORCH.float32)
    ids_np = np.array(
        [5, 6, 7, 2, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        dtype=np.int64,
    )
    ids_t = _TORCH.from_numpy(ids_np).unsqueeze(0)

    with _TORCH.no_grad():
        hf_emb = hf_ple.ple_embedding(ids_t, cache=None).squeeze(0).numpy()
        hf_out_full = hf_ple(h_t, ids_t, cache=None).squeeze(0).numpy()

    h_np = h_t.squeeze(0).numpy()
    res_full = ple_layer_step_ref(h_np, ids_np, hf_emb, weights, params=params, config=oracle_cfg)
    assert np.allclose(res_full.output_f64, hf_out_full, rtol=0.0, atol=2e-5)

    # Verify signed-sqrt cross-gate directly at zero and tiny magnitudes (eps=1e-6 clamp).
    k_zero = np.zeros((1, 4, 16), dtype=np.float32)
    q_one = np.ones((1, 4, 16), dtype=np.float32)
    g_zero, sig_zero = signed_sqrt_cross_gate_f64(k_zero, q_one, eps=1e-6)
    assert np.all(g_zero == 0.0)
    assert np.allclose(sig_zero, 0.5, rtol=0.0, atol=1e-12)

    # Multi-step streaming with HF DynamicCache (prefill 11 -> NT=8 -> 3) matches full pass.
    cache = _DYNAMIC_CACHE(config=cfg)
    state = None
    for start, end in ((0, 11), (11, 19), (19, 22)):
        with _TORCH.no_grad():
            hf_step = hf_ple(h_t[:, start:end], ids_t[:, start:end], cache=cache).squeeze(0).numpy()
        step_res = ple_layer_step_ref(
            h_np[start:end],
            ids_np[start:end],
            hf_emb[start:end],
            weights,
            params=params,
            config=oracle_cfg,
            state=state,
        )
        state = step_res.next_state
        assert np.allclose(step_res.output_f64, hf_step, rtol=0.0, atol=2e-5)
        assert np.allclose(step_res.output_f64, res_full.output_f64[start:end], rtol=0.0, atol=1e-12)

    # Transactional NT=8 verify + rollback (accept_len in {0, 4, 8}) matches fresh run bit-for-bit.
    pre_res = ple_layer_step_ref(h_np[:11], ids_np[:11], hf_emb[:11], weights, params=params, config=oracle_cfg)
    for accept_len in (0, 4, 8):
        rolled = ple_state_rollback(
            pre_res.next_state,
            h_np[11:19],
            ids_np[11:19],
            hf_emb[11:19],
            weights,
            accept_len=accept_len,
            params=params,
            config=oracle_cfg,
        )
        assert rolled.conv_state_f64.shape == (hc_hidden, PLE_SHORT_CONV_STATE_LEN)
        nxt_start = 11 + accept_len
        nxt_end = nxt_start + 3
        nxt_res = ple_layer_step_ref(
            h_np[nxt_start:nxt_end],
            ids_np[nxt_start:nxt_end],
            hf_emb[nxt_start:nxt_end],
            weights,
            params=params,
            config=oracle_cfg,
            state=rolled,
        )
        assert np.allclose(nxt_res.output_f64, res_full.output_f64[nxt_start:nxt_end], rtol=0.0, atol=1e-12)

    # Direct dilated Conv1d rollback matches standalone continuation.
    conv_x = np.random.default_rng(12).normal(0.0, 1.0, size=(18, 16))
    conv_w = np.random.default_rng(13).normal(0.0, 0.4, size=(16, 4))
    full_c, _ = dilated_causal_conv1d_silu_ref(conv_x, conv_w, dilation=PLE_CONV_DILATION)
    _, st_c = dilated_causal_conv1d_silu_ref(conv_x[:10], conv_w, dilation=PLE_CONV_DILATION)
    rolled_c = rollback_conv_state(st_c, conv_x[10:18], 5)
    tail_c, _ = dilated_causal_conv1d_silu_ref(
        conv_x[15:18], conv_w, dilation=PLE_CONV_DILATION, initial_state=rolled_c
    )
    assert np.allclose(tail_c, full_c[15:18], rtol=0.0, atol=1e-13)


_EOS_SYMBOL = "<eos>"
_PAD_SYMBOL = "<pad>"


class _DummyTokenizer:
    """Deterministic lightweight tokenizer for headless HF MoE profile capture tests."""

    pad_token_id: int | None = 0
    eos_token_id: int = 2
    eos_token: str = _EOS_SYMBOL
    pad_token: str = _PAD_SYMBOL

    def __call__(
        self,
        prompts: list[str],
        *,
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 32,
    ) -> dict[str, Any]:
        _ = (return_tensors, padding, truncation)
        rows = [
            [3 + (ord(ch) % 60) for ch in prompt[: min(max_length, 8 + (idx % 5))]]
            for idx, prompt in enumerate(prompts)
        ]
        width = max(len(r) for r in rows)
        ids = _TORCH.zeros((len(rows), width), dtype=_TORCH.long)
        mask = _TORCH.zeros((len(rows), width), dtype=_TORCH.long)
        for row_idx, row in enumerate(rows):
            ids[row_idx, : len(row)] = _TORCH.tensor(row, dtype=_TORCH.long)
            mask[row_idx, : len(row)] = 1
        return {"input_ids": ids, "attention_mask": mask}


@_SKIP_NO_HF
@pytest.mark.parametrize(
    "case",
    [
        ("qwen4_moe", "qwen4_moe_text", True, True),
        ("qwen4_exp", "qwen4_exp_text", False, False),
    ],
)
def test_moe_prof_capture_qwen4_streaming_matches_full_hf_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, str, bool, bool],
) -> None:
    model_type, text_model_type, sharded_ple, use_compat_tokenizer = case
    _TORCH.manual_seed(2026)
    cfg = _QWEN4_TEXT_CONFIG(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        rms_norm_eps=1e-6,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=100,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        seed=1234,
        eos_token_id=2,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        output_gate_type="sigmoid",
    )
    cfg._attn_implementation = "eager"
    model = _QWEN4_TEXT_MODEL(cfg).to(dtype=_TORCH.bfloat16).eval()

    # Write synthetic HF checkpoint with either sharded PLE (qwen4_moe) or unsharded PLE (qwen4_exp).
    ckpt_dir = tmp_path / f"ckpt_{model_type}"
    ckpt_dir.mkdir()
    text_cfg_dict: dict[str, Any] = cfg.to_dict()
    text_cfg_dict["model_type"] = text_model_type
    text_cfg_dict["layer_types"] = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    config_doc = {"model_type": model_type, "text_config": text_cfg_dict}
    (ckpt_dir / "config.json").write_text(json.dumps(config_doc, indent=2), encoding="utf-8")

    raw_sd = model.state_dict()
    saved_sd: dict[str, Any] = {}
    ple_key = "layers.1.ple.ple_embedding.ngram_embedding.weight"
    for name, tensor in raw_sd.items():
        if sharded_ple and name == ple_key:
            chunks = _TORCH.chunk(tensor, 4, dim=0)
            for idx, chunk in enumerate(chunks):
                saved_sd[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{idx}.weight"] = (
                    chunk.contiguous()
                )
        else:
            saved_sd[f"model.language_model.{name}"] = tensor.contiguous()
    _SAVE_TORCH_FILE(saved_sd, str(ckpt_dir / "model.safetensors"))

    dummy_tok = _DummyTokenizer()
    if use_compat_tokenizer:
        (ckpt_dir / "tokenizer-compat").mkdir()

        def _fake_from_pretrained(path_str: str) -> _DummyTokenizer:
            if Path(path_str).name != "tokenizer-compat":
                raise ValueError("`tiktoken` is required to read a `tiktoken` file.")
            return dummy_tok
    else:

        def _fake_from_pretrained(path_str: str) -> _DummyTokenizer:
            _ = path_str
            return dummy_tok

    monkeypatch.setattr("warp_golden.moe_prof_capture._AUTO_TOKENIZER.from_pretrained", _fake_from_pretrained)

    freq_streamed = capture_hf_moe_profile(ckpt_dir, samples=6, device="cpu", batch_size=2, max_length=24)
    assert freq_streamed.shape == (4, 8)
    assert np.allclose(np.sum(freq_streamed, axis=-1), 1.0, rtol=0.0, atol=1e-6)

    # Compare bit-for-bit against direct full-model forward with output_router_logits=True.
    prompts = _build_calibration_prompts(6)
    counts_ref = np.zeros((4, 8), dtype=np.int64)
    with _TORCH.inference_mode():
        for start in range(0, 6, 2):
            enc = dummy_tok(prompts[start : start + 2], max_length=24)
            out = model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                use_cache=False,
                output_router_logits=True,
            )
            active = enc["attention_mask"].bool().numpy().reshape(-1)
            for layer_idx, rl in enumerate(out.router_logits):
                logits_np = rl.float().numpy().reshape(-1, 8)[active]
                topk_idx = np.argpartition(-logits_np, kth=1, axis=-1)[:, :2]
                np.add.at(counts_ref[layer_idx], topk_idx.reshape(-1), 1)
    freq_ref = (counts_ref.astype(np.float64) / np.sum(counts_ref, axis=-1, keepdims=True)).astype(np.float32)
    assert np.array_equal(freq_streamed, freq_ref)


def test_qwen4_40x256_zipf_warpprof_binary_exact_40kib() -> None:
    freq = build_synthetic_zipf_profile(40, 256, alpha=1.15, seed=20260421)
    assert freq.shape == (40, 256)
    assert np.allclose(np.sum(freq, axis=-1), 1.0, rtol=0.0, atol=1e-5)
    raw = serialize_moe_prof_binary(freq, uniform=False)
    assert len(raw) == WARP_MOE_PROF_HEADER_SIZE + 40 * 256 * 4
    assert len(raw) - WARP_MOE_PROF_HEADER_SIZE == 40_960
    parsed, flags = read_moe_prof_binary(raw, expected_layers=40, expected_experts=256)
    assert flags == 0
    assert np.array_equal(parsed, freq)


def test_generate_ple_ref_package_and_cli(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "ple_ref"
    assert run_golden_cli(["generate-ple-ref", "--output", str(pkg_dir)]) == 0
    manifest = verify_package(pkg_dir)
    assert manifest["repo_id"] == "warp/ple-oracle"

    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        assert reader.get_tensor("ple_hash_qwen4.padded_vocab_size_i32").tolist() == [160_003_584]
        assert reader.get_tensor("ple_hash_qwen4.head_vocab_sizes_i32").shape == (16,)
        assert reader.get_tensor("iq4_nl_row.packed_u8").shape == (8, IQ4_NL_ROW_BYTES)
        assert reader.get_tensor("iq4_nl_row.kvalues_i32").tolist() == list(KVALUES_IQ4NL)
        emb_packed = reader.get_tensor("ple_verify_rollback.emb_packed_u8")
        emb_deq = reader.get_tensor("ple_verify_rollback.emb_deq_bf16")
        assert emb_packed.shape == (22 * 4, IQ4_NL_ROW_BYTES)
        assert emb_deq.shape == (22, 512)
        assert reader.get_tensor("ple_verify_rollback.key_proj_w_bf16").shape == (512, 512)
        assert reader.get_tensor("ple_verify_rollback.value_proj_w_bf16").shape == (128, 512)
        assert reader.get_tensor("ple_verify_rollback.rolled_conv_state_f32").shape == (
            512,
            PLE_SHORT_CONV_STATE_LEN,
        )
        # Packed per-head rows dequantize directly into emb_deq_bf16.
        expected_deq = dequantize_row_iq4_nl_ref(emb_packed, row_dim=IQ4_NL_ROW_DIM).reshape(22, 512)
        assert np.array_equal(emb_deq.astype(np.float32), expected_deq.astype(emb_deq.dtype).astype(np.float32))

    pkg_dir_2 = tmp_path / "ple_ref_2"
    manifest_2 = generate_ple_ref_package(pkg_dir_2)
    assert manifest_2["files_sha256"] == manifest["files_sha256"]
