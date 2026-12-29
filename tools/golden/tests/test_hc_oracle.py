"""Pytest suite for clean-room 4-HC (GatedResidual) & LayerTapBuffer oracle cross-verified against qwen4_exp."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors import safe_open

from warp_golden.cli import run_cli as run_golden_cli
from warp_golden.hc_oracle import (
    DFLASH_TARGET_LAYER_IDS,
    HC_COUNT,
    HC_DEFAULT_LOWRANK,
    HC_HIDDEN_SIZE,
    LAYER_TAP_IDS,
    LONG_SEQ_NO_ALIAS_2049,
    LONG_SEQ_NO_ALIAS_4096,
    HcWeights,
    LayerTapBufferRef,
    generate_hc_ref_package,
    grouped_rmsnorm_one_plus_w_f64,
    hc_combine_and_mix_ref,
    hc_combine_ref,
    hc_final_mixer_ref,
    hc_mix_ref,
    init_streams_f64,
)
from warp_golden.package import TENSORS_FILENAME, GoldenError, verify_package

_TORCH: Any
_QWEN4_TEXT_CONFIG: Any
_QWEN4_GATED_RESIDUAL: Any
try:
    import torch as _torch_mod
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig as _Qwen4TextCfgCls
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual as _Qwen4GatedResidualCls

    _TORCH = _torch_mod
    _QWEN4_TEXT_CONFIG = _Qwen4TextCfgCls
    _QWEN4_GATED_RESIDUAL = _Qwen4GatedResidualCls
except ModuleNotFoundError:
    _TORCH = None
    _QWEN4_TEXT_CONFIG = None
    _QWEN4_GATED_RESIDUAL = None

_SKIP_NO_HF = pytest.mark.skipif(
    _TORCH is None or _QWEN4_TEXT_CONFIG is None or _QWEN4_GATED_RESIDUAL is None,
    reason="requires optional warp-golden[hf] deps (torch + transformers qwen4_exp)",
)


def _make_hf_hc_config(hidden_size: int, hc_lowrank: int, hc_count: int = HC_COUNT) -> Any:
    return _QWEN4_TEXT_CONFIG(
        vocab_size=512,
        hidden_size=hidden_size,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=max(16, hidden_size // 4),
        rms_norm_eps=1e-6,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        layer_types=["linear_attention"],
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )


def _weights_from_hf(module: Any) -> HcWeights:
    return HcWeights(
        hc_norm_w=module.hc_norm.weight.detach().float().numpy(),
        input_mix_weight_down=module.input_mix_weight_down.weight.detach().float().numpy(),
        input_mix_weight_up=module.input_mix_weight_up.weight.detach().float().numpy(),
        block_inject_weight=(
            module.block_inject_weight.weight.detach().float().numpy()
            if module.block_inject_weight is not None
            else None
        ),
    )


@_SKIP_NO_HF
@pytest.mark.parametrize("hc_lowrank", [256, 320])
def test_hc_mix_combine_and_final_mixer_match_hf_qwen4_exp(hc_lowrank: int) -> None:
    _TORCH.manual_seed(100 + hc_lowrank)
    hidden_size = 256
    seq_len = 7
    cfg = _make_hf_hc_config(hidden_size=hidden_size, hc_lowrank=hc_lowrank)

    hf_attn_hc = _QWEN4_GATED_RESIDUAL(cfg, use_combine=True).eval()
    hf_mlp_hc = _QWEN4_GATED_RESIDUAL(cfg, use_combine=True).eval()
    hf_final_hc = _QWEN4_GATED_RESIDUAL(cfg, use_combine=False).eval()
    with _TORCH.no_grad():
        for mod in (hf_attn_hc, hf_mlp_hc, hf_final_hc):
            mod.hc_norm.weight.uniform_(-0.4, 0.5)

    w_attn = _weights_from_hf(hf_attn_hc)
    w_mlp = _weights_from_hf(hf_mlp_hc)
    w_final = _weights_from_hf(hf_final_hc)

    embed_t = _TORCH.randn(1, seq_len, hidden_size, dtype=_TORCH.float32)
    attn_out_t = _TORCH.randn(1, seq_len, hidden_size, dtype=_TORCH.float32)
    mlp_out_t = _TORCH.randn(1, seq_len, hidden_size, dtype=_TORCH.float32)

    with _TORCH.no_grad():
        hf_streams0 = embed_t.repeat(1, 1, HC_COUNT)
        hf_attn_in, hf_hyper0, hf_attn_inj = hf_attn_hc(hf_streams0)
        hf_streams1 = hf_hyper0 + (attn_out_t.unsqueeze(-2) * hf_attn_inj.unsqueeze(-1)).flatten(-2)

        hf_mlp_in, hf_hyper1, hf_mlp_inj = hf_mlp_hc(hf_streams1)
        hf_streams2 = hf_hyper1 + (mlp_out_t.unsqueeze(-2) * hf_mlp_inj.unsqueeze(-1)).flatten(-2)

        hf_final_out = hf_final_hc(hf_streams2)

    # Clean-room oracle check: init_streams, mix, combine, delayed combine_and_mix, final_mixer.
    streams0 = init_streams_f64(embed_t.squeeze(0).numpy())
    assert np.allclose(streams0.reshape(seq_len, -1), hf_streams0.squeeze(0).numpy(), rtol=0.0, atol=1e-7)

    mix_attn = hc_mix_ref(streams0, w_attn)
    assert mix_attn.injection_weights_f64 is not None
    assert np.allclose(mix_attn.block_input_f64, hf_attn_in.squeeze(0).numpy(), rtol=0.0, atol=2e-6)
    assert np.allclose(mix_attn.injection_weights_f64, hf_attn_inj.squeeze(0).numpy(), rtol=0.0, atol=2e-6)

    # Delayed-combine fusion matches sequential combine + mix to machine epsilon AND matches HF.
    streams1_seq = hc_combine_ref(streams0, attn_out_t.squeeze(0).numpy(), mix_attn.injection_weights_f64)
    mix_mlp_seq = hc_mix_ref(streams1_seq, w_mlp)
    fused = hc_combine_and_mix_ref(streams0, attn_out_t.squeeze(0).numpy(), mix_attn.injection_weights_f64, w_mlp)

    assert np.allclose(fused.updated_streams_f64, streams1_seq, rtol=0.0, atol=1e-15)
    assert np.allclose(fused.mix.block_input_f64, mix_mlp_seq.block_input_f64, rtol=0.0, atol=1e-15)
    assert np.allclose(
        fused.updated_streams_f64.reshape(seq_len, -1), hf_streams1.squeeze(0).numpy(), rtol=0.0, atol=2e-6
    )
    assert np.allclose(fused.mix.block_input_f64, hf_mlp_in.squeeze(0).numpy(), rtol=0.0, atol=2e-6)
    assert fused.mix.injection_weights_f64 is not None
    assert np.allclose(fused.mix.injection_weights_f64, hf_mlp_inj.squeeze(0).numpy(), rtol=0.0, atol=2e-6)

    streams2 = hc_combine_ref(fused.updated_streams_f64, mlp_out_t.squeeze(0).numpy(), fused.mix.injection_weights_f64)
    final_out = hc_final_mixer_ref(streams2, w_final)
    assert np.allclose(final_out, hf_final_out.squeeze(0).numpy(), rtol=0.0, atol=2e-6)

    # Verify grouped RMSNorm matches HF hc_norm directly.
    with _TORCH.no_grad():
        hf_normed = hf_attn_hc.hc_norm(hf_streams1).squeeze(0).numpy()
    ref_normed = grouped_rmsnorm_one_plus_w_f64(streams1_seq.reshape(seq_len, -1), w_attn.hc_norm_w, hidden_size)
    assert np.allclose(ref_normed, hf_normed, rtol=0.0, atol=2e-6)


@pytest.mark.parametrize("seq_len", [LONG_SEQ_NO_ALIAS_2049, LONG_SEQ_NO_ALIAS_4096])
def test_long_sequence_no_aliasing_and_token_independence(seq_len: int) -> None:
    rng = np.random.default_rng(seq_len)
    hidden = 64
    lowrank = 32
    hc_hidden = HC_COUNT * hidden

    streams = rng.normal(0.0, 0.9, size=(seq_len, HC_COUNT, hidden))
    block_out = rng.normal(0.0, 0.6, size=(seq_len, hidden))
    weights = HcWeights(
        hc_norm_w=rng.uniform(-0.3, 0.3, size=(hc_hidden,)),
        input_mix_weight_down=rng.normal(0.0, 0.05, size=(lowrank, hc_hidden)),
        input_mix_weight_up=rng.normal(0.0, 0.05, size=(hc_hidden, lowrank)),
        block_inject_weight=rng.normal(0.0, 0.05, size=(HC_COUNT, hc_hidden)),
    )

    mix_all = hc_mix_ref(streams, weights)
    assert mix_all.injection_weights_f64 is not None
    comb_all = hc_combine_ref(streams, block_out, mix_all.injection_weights_f64)

    # Spot-check tokens straddling the 2048 boundary (0, 2047, 2048, seq_len - 1) against standalone single-token runs.
    for tok_idx in (0, 2047, 2048, seq_len - 1):
        mix_solo = hc_mix_ref(streams[tok_idx : tok_idx + 1], weights)
        assert mix_solo.injection_weights_f64 is not None
        comb_solo = hc_combine_ref(
            streams[tok_idx : tok_idx + 1],
            block_out[tok_idx : tok_idx + 1],
            mix_solo.injection_weights_f64,
        )
        assert np.allclose(mix_all.block_input_f64[tok_idx], mix_solo.block_input_f64[0], rtol=0.0, atol=1e-13)
        assert np.allclose(comb_all[tok_idx], comb_solo[0], rtol=0.0, atol=1e-13)

    # Mutating token 2048 must leave tokens [0..2047] bit-identical (zero cross-token aliasing).
    streams_mut = streams.copy()
    streams_mut[2048] += 100.0
    mix_mut = hc_mix_ref(streams_mut, weights)
    assert mix_mut.injection_weights_f64 is not None
    comb_mut = hc_combine_ref(streams_mut, block_out, mix_mut.injection_weights_f64)
    assert np.array_equal(mix_mut.block_input_f64[:2048], mix_all.block_input_f64[:2048])
    assert np.array_equal(comb_mut[:2048], comb_all[:2048])
    assert not np.array_equal(comb_mut[2048], comb_all[2048])


def test_layer_tap_buffer_dual_lane_prefill_wrap_and_decode_commit() -> None:
    assert LAYER_TAP_IDS == (20, 24, 28, 32, 36)
    assert tuple(layer_id + 1 for layer_id in DFLASH_TARGET_LAYER_IDS) == LAYER_TAP_IDS

    rng = np.random.default_rng(707)
    hidden = 32
    tap = LayerTapBufferRef(hidden_size=hidden, tap_layers=LAYER_TAP_IDS, prefill_max_rows=10, decode_max_rows=8)

    # Non-tapped layers return False and do not alter state.
    assert tap.capture(0, np.ones((4, hidden)), lane="prefill") is False
    assert tap.capture(19, np.ones((4, hidden)), lane="prefill") is False
    assert tap.total_committed == 0

    # Prefill 12 rows (> prefill_max_rows=10) wraps ring buffer and advances min_pos to 2.
    pre_by_slot: dict[int, np.ndarray] = {}
    for layer_idx in range(40):
        rows = rng.normal(0.0, 1.0, size=(12, hidden))
        if tap.capture(layer_idx, rows, lane="prefill"):
            pre_by_slot[layer_idx] = rows
    assert set(pre_by_slot.keys()) == set(LAYER_TAP_IDS)
    assert tap.total_committed == 12
    assert tap.valid_prefill_rows == 10
    assert tap.min_pos == 2
    win_pre = tap.read_prefill_window()
    for slot, layer_idx in enumerate(LAYER_TAP_IDS):
        assert np.array_equal(win_pre[slot], pre_by_slot[layer_idx][2:])

    # Decode NT=8 capture, then accept 3 (discarding rejected rows 3..7).
    dec_by_slot: dict[int, np.ndarray] = {}
    for layer_idx in LAYER_TAP_IDS:
        dec_rows = rng.normal(0.0, 1.0, size=(8, hidden))
        assert tap.capture(layer_idx, dec_rows, lane="decode") is True
        dec_by_slot[layer_idx] = dec_rows
    assert tap.pending_decode_rows == 8
    tap.commit_decode(3)
    assert tap.pending_decode_rows == 0
    assert tap.total_committed == 15
    assert tap.min_pos == 5
    win_after = tap.read_prefill_window()
    for slot, layer_idx in enumerate(LAYER_TAP_IDS):
        expected = np.vstack([pre_by_slot[layer_idx][5:], dec_by_slot[layer_idx][:3]])
        assert np.array_equal(win_after[slot], expected)

    # Negative controls: decode overflow, incomplete commit, invalid accept_count.
    with pytest.raises(GoldenError, match="decode_max_rows"):
        tap.capture(20, np.ones((9, hidden)), lane="decode")
    with pytest.raises(GoldenError, match="all tapped layers"):
        tap.commit_decode(0)


def test_generate_hc_ref_package_and_cli(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "hc_ref"
    assert run_golden_cli(["generate-hc-ref", "--output", str(pkg_dir)]) == 0
    manifest = verify_package(pkg_dir)
    assert manifest["repo_id"] == "warp/hc-tap-oracle"

    with safe_open(str(pkg_dir / TENSORS_FILENAME), framework="numpy") as reader:
        assert reader.get_tensor("hc_decode_t1.final_mixed_f32").shape == (1, HC_HIDDEN_SIZE)
        assert reader.get_tensor("hc_verify_t8.after_mlp_streams_f32").shape == (8, HC_COUNT, HC_HIDDEN_SIZE)
        assert reader.get_tensor("hc_decode_t1.attn_down_w_bf16").shape == (
            HC_DEFAULT_LOWRANK,
            HC_COUNT * HC_HIDDEN_SIZE,
        )
        assert reader.get_tensor("hc_no_alias_t2049.combined_streams_f32").shape == (2049, HC_COUNT, 64)
        assert reader.get_tensor("hc_no_alias_t4096.combined_streams_f32").shape == (4096, HC_COUNT, 64)
        assert reader.get_tensor("layer_tap_dual_lane.tap_layers_i32").tolist() == [20, 24, 28, 32, 36]
        assert reader.get_tensor("layer_tap_dual_lane.min_pos_after_commit_i32").tolist() == [1]
        assert reader.get_tensor("layer_tap_dual_lane.valid_rows_after_commit_i32").tolist() == [20]

    pkg_dir_2 = tmp_path / "hc_ref_2"
    manifest_2 = generate_hc_ref_package(pkg_dir_2)
    assert manifest_2["files_sha256"] == manifest["files_sha256"]

    # Negative control: final_mixer rejects weights that carry block_inject_weight.
    bad_w = HcWeights(
        hc_norm_w=np.zeros(16),
        input_mix_weight_down=np.zeros((4, 16)),
        input_mix_weight_up=np.zeros((16, 4)),
        block_inject_weight=np.zeros((4, 16)),
    )
    with pytest.raises(GoldenError, match="block_inject_weight=None"):
        hc_final_mixer_ref(np.ones((2, 4, 4)), bad_w)
