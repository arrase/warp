"""Clean-room pure-NumPy FP64/FP32/BF16 4-HC (GatedResidual) and LayerTapBuffer oracles for Warp."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import ml_dtypes
import numpy as np

from warp_golden.package import GoldenError, write_package
from warp_golden.quant_oracle import rmsnorm

DEFAULT_HC_REPO_ID = "warp/hc-tap-oracle"
DEFAULT_HC_REVISION = "v1.0-s1"
DEFAULT_HC_SEED = 20260422

HC_COUNT = 4
HC_HIDDEN_SIZE = 2048
HC_DEFAULT_LOWRANK = 256
HC_RMS_NORM_EPS = 1e-6

# 0-based decoder layer indices whose pre-input_layernorm attn_hyper_connection mixed block_input
# matches DFlash 2 target_layer_ids = [19, 23, 27, 31, 35] -> hidden_states[i + 1].
LAYER_TAP_IDS: tuple[int, ...] = (20, 24, 28, 32, 36)
DFLASH_TARGET_LAYER_IDS: tuple[int, ...] = (19, 23, 27, 31, 35)
TAP_PREFILL_MAX_ROWS = 2048
TAP_DECODE_MAX_ROWS = 8
LONG_SEQ_NO_ALIAS_2049 = 2049
LONG_SEQ_NO_ALIAS_4096 = 4096

MATRIX_NDIM = 2
STREAM_TENSOR_NDIM = 3

TapLane = Literal["prefill", "decode"]


@dataclass(frozen=True, slots=True)
class HcWeights:
    """Weights for Qwen4ExpTextGatedResidual (block_inject_weight=None for final_mixer)."""

    hc_norm_w: np.ndarray
    input_mix_weight_down: np.ndarray
    input_mix_weight_up: np.ndarray
    block_inject_weight: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class HcMixResult:
    """Outputs of 4-HC mix (mixed block_input and optional injection_weights)."""

    block_input_f64: np.ndarray
    block_input_f32: np.ndarray
    block_input_bf16: np.ndarray
    injection_weights_f64: np.ndarray | None
    injection_weights_f32: np.ndarray | None


@dataclass(frozen=True, slots=True)
class HcCombineAndMixResult:
    """Outputs of fused delayed-combine + next-sublayer mix."""

    updated_streams_f64: np.ndarray
    updated_streams_f32: np.ndarray
    updated_streams_bf16: np.ndarray
    mix: HcMixResult


def _to_f64_finite(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not bool(np.isfinite(out).all()):
        raise GoldenError(f"{name} contains non-finite values")
    return out


def _to_bf16(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=ml_dtypes.bfloat16)


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    pos = x >= 0.0
    exp_neg = np.exp(np.where(pos, -x, 0.0))
    exp_pos = np.exp(np.where(pos, 0.0, x))
    return np.asarray(np.where(pos, 1.0 / (1.0 + exp_neg), exp_pos / (1.0 + exp_pos)), dtype=np.float64)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    return np.asarray(x * _sigmoid_f64(x), dtype=np.float64)


def _as_streams_3d(streams: np.ndarray, hc_count: int) -> np.ndarray:
    if hc_count <= 1:
        raise GoldenError(f"hc_count must be > 1, got {hc_count}")
    arr = _to_f64_finite(streams, "streams")
    if arr.ndim == STREAM_TENSOR_NDIM:
        if arr.shape[0] == 0 or arr.shape[1] != hc_count or arr.shape[2] == 0:
            raise GoldenError(f"3D streams must have shape [T, {hc_count}, E], got {list(arr.shape)}")
        return arr
    if arr.ndim == MATRIX_NDIM:
        if arr.shape[0] == 0 or arr.shape[1] == 0 or (arr.shape[1] % hc_count) != 0:
            raise GoldenError(f"2D streams width must be divisible by {hc_count}, got {list(arr.shape)}")
        return np.ascontiguousarray(arr.reshape(arr.shape[0], hc_count, arr.shape[1] // hc_count))
    raise GoldenError(f"streams must be 2D [T, S*E] or 3D [T, S, E], got shape {list(arr.shape)}")


def grouped_rmsnorm_one_plus_w_f64(
    x: np.ndarray,
    weight: np.ndarray,
    group_size: int,
    *,
    eps: float = HC_RMS_NORM_EPS,
) -> np.ndarray:
    """Compute exact grouped (1 + w) RMSNorm matching Qwen4ExpTextRMSNorm(hc_count * E, group_size=E)."""
    x_f64 = _to_f64_finite(x, "x")
    w_f64 = _to_f64_finite(weight, "weight")
    if x_f64.ndim != MATRIX_NDIM or x_f64.shape[0] == 0 or group_size <= 0 or (x_f64.shape[1] % group_size) != 0:
        raise GoldenError(f"invalid grouped RMSNorm input shape {list(x_f64.shape)} for group_size={group_size}")
    if w_f64.shape != (x_f64.shape[1],):
        raise GoldenError(f"weight shape {list(w_f64.shape)} != expected [{x_f64.shape[1]}]")

    groups = x_f64.shape[1] // group_size
    normed = rmsnorm(x_f64.reshape(x_f64.shape[0], groups, group_size), None, eps=eps).reshape(x_f64.shape)
    return np.ascontiguousarray(normed * (1.0 + w_f64[None, :]), dtype=np.float64)


def init_streams_f64(embed: np.ndarray, *, hc_count: int = HC_COUNT) -> np.ndarray:
    """Initialize token-major [T, hc_count, E] streams by broadcasting [T, E] embeddings."""
    if hc_count <= 1:
        raise GoldenError(f"hc_count must be > 1, got {hc_count}")
    emb = _to_f64_finite(embed, "embed")
    if emb.ndim != MATRIX_NDIM or emb.shape[0] == 0 or emb.shape[1] == 0:
        raise GoldenError(f"embed must be non-empty 2D [T, E], got {list(emb.shape)}")
    return np.ascontiguousarray(np.repeat(emb[:, None, :], hc_count, axis=1), dtype=np.float64)


def hc_mix_ref(
    streams: np.ndarray,
    weights: HcWeights,
    *,
    hc_count: int = HC_COUNT,
    eps: float = HC_RMS_NORM_EPS,
) -> HcMixResult:
    """Compute Qwen4ExpTextGatedResidual forward mix over token-major [T, S, E] or flat [T, S*E] streams."""
    streams_3d = _as_streams_3d(streams, hc_count)
    seq_len, _, hidden_size = streams_3d.shape
    hc_hidden = hc_count * hidden_size
    flat_in = streams_3d.reshape(seq_len, hc_hidden)

    w_down = _to_f64_finite(weights.input_mix_weight_down, "input_mix_weight_down")
    w_up = _to_f64_finite(weights.input_mix_weight_up, "input_mix_weight_up")
    if w_down.ndim != MATRIX_NDIM or w_down.shape[1] != hc_hidden or w_down.shape[0] == 0:
        raise GoldenError(f"input_mix_weight_down must have shape [R, {hc_hidden}], got {list(w_down.shape)}")
    lowrank = w_down.shape[0]
    if w_up.shape != (hc_hidden, lowrank):
        raise GoldenError(f"input_mix_weight_up must have shape [{hc_hidden}, {lowrank}], got {list(w_up.shape)}")

    normed = grouped_rmsnorm_one_plus_w_f64(flat_in, weights.hc_norm_w, hidden_size, eps=eps)
    mix_down = _silu_f64((normed @ w_down.T) / float(hc_count))
    mix_up = _sigmoid_f64(mix_down @ w_up.T).reshape(seq_len, hc_count, hidden_size)
    block_input_f64 = np.ascontiguousarray(
        np.mean(mix_up * normed.reshape(seq_len, hc_count, hidden_size), axis=1),
        dtype=np.float64,
    )

    if weights.block_inject_weight is None:
        inj_f64 = None
        inj_f32 = None
    else:
        w_inj = _to_f64_finite(weights.block_inject_weight, "block_inject_weight")
        if w_inj.shape != (hc_count, hc_hidden):
            raise GoldenError(f"block_inject_weight must have shape [{hc_count}, {hc_hidden}], got {list(w_inj.shape)}")
        inj_f64 = np.ascontiguousarray(2.0 * _sigmoid_f64((normed @ w_inj.T) / float(hc_count)), dtype=np.float64)
        inj_f32 = np.ascontiguousarray(inj_f64, dtype=np.float32)

    return HcMixResult(
        block_input_f64=block_input_f64,
        block_input_f32=np.ascontiguousarray(block_input_f64, dtype=np.float32),
        block_input_bf16=_to_bf16(block_input_f64),
        injection_weights_f64=inj_f64,
        injection_weights_f32=inj_f32,
    )


def hc_combine_ref(
    streams: np.ndarray,
    block_out: np.ndarray,
    injection_weights: np.ndarray,
    *,
    hc_count: int = HC_COUNT,
) -> np.ndarray:
    """Compute aliasing-free token-major residual combine: H'[t, s, d] = H[t, s, d] + out[t, d] * w[t, s]."""
    streams_3d = _as_streams_3d(streams, hc_count)
    seq_len, _, hidden_size = streams_3d.shape
    out_f64 = _to_f64_finite(block_out, "block_out")
    inj_f64 = _to_f64_finite(injection_weights, "injection_weights")
    if out_f64.shape != (seq_len, hidden_size):
        raise GoldenError(f"block_out shape {list(out_f64.shape)} != expected [{seq_len}, {hidden_size}]")
    if inj_f64.shape != (seq_len, hc_count):
        raise GoldenError(f"injection_weights shape {list(inj_f64.shape)} != expected [{seq_len}, {hc_count}]")
    return np.ascontiguousarray(streams_3d + out_f64[:, None, :] * inj_f64[:, :, None], dtype=np.float64)


def hc_combine_and_mix_ref(  # noqa: PLR0913
    streams: np.ndarray,
    prev_block_out: np.ndarray,
    prev_injection_weights: np.ndarray,
    next_weights: HcWeights,
    *,
    hc_count: int = HC_COUNT,
    eps: float = HC_RMS_NORM_EPS,
) -> HcCombineAndMixResult:
    """Compute delayed-combine fusion: residual inject previous sublayer output, then mix for next sublayer."""
    updated = hc_combine_ref(streams, prev_block_out, prev_injection_weights, hc_count=hc_count)
    mix_res = hc_mix_ref(updated, next_weights, hc_count=hc_count, eps=eps)
    return HcCombineAndMixResult(
        updated_streams_f64=updated,
        updated_streams_f32=np.ascontiguousarray(updated, dtype=np.float32),
        updated_streams_bf16=_to_bf16(updated),
        mix=mix_res,
    )


def hc_final_mixer_ref(
    streams: np.ndarray,
    weights: HcWeights,
    *,
    hc_count: int = HC_COUNT,
    eps: float = HC_RMS_NORM_EPS,
) -> np.ndarray:
    """Compute final hyper_connection_mixer (use_combine=False) collapsing [T, S, E] -> [T, E]."""
    if weights.block_inject_weight is not None:
        raise GoldenError("hc_final_mixer_ref requires block_inject_weight=None (use_combine=False)")
    return hc_mix_ref(streams, weights, hc_count=hc_count, eps=eps).block_input_f64


class LayerTapBufferRef:
    """Clean-room dual-lane LayerTapBuffer reference for DFlash 2 at layers (20, 24, 28, 32, 36)."""

    def __init__(
        self,
        hidden_size: int = HC_HIDDEN_SIZE,
        *,
        tap_layers: tuple[int, ...] = LAYER_TAP_IDS,
        prefill_max_rows: int = TAP_PREFILL_MAX_ROWS,
        decode_max_rows: int = TAP_DECODE_MAX_ROWS,
    ) -> None:
        if hidden_size <= 0 or prefill_max_rows <= 0 or decode_max_rows <= 0:
            raise GoldenError("LayerTapBufferRef dimensions must be positive")
        if not tap_layers or len(set(tap_layers)) != len(tap_layers):
            raise GoldenError("tap_layers must be a non-empty tuple of distinct layer indices")
        self.hidden_size = hidden_size
        self.tap_layers = tap_layers
        self._layer_to_slot = {layer_id: idx for idx, layer_id in enumerate(tap_layers)}
        self.prefill_max_rows = prefill_max_rows
        self.decode_max_rows = decode_max_rows

        num_taps = len(tap_layers)
        self.prefill_lane = np.zeros((num_taps, prefill_max_rows, hidden_size), dtype=np.float64)
        self.decode_lane = np.zeros((num_taps, decode_max_rows, hidden_size), dtype=np.float64)
        self.total_committed = 0
        self.pending_decode_rows = 0
        self._prefill_seen: set[int] = set()
        self._decode_seen: set[int] = set()
        self._pending_prefill_rows = 0

    @property
    def valid_prefill_rows(self) -> int:
        return min(self.total_committed, self.prefill_max_rows)

    @property
    def min_pos(self) -> int:
        return max(0, self.total_committed - self.prefill_max_rows)

    def _append_prefill_rows(self, slot: int, rows: np.ndarray, start_pos: int) -> None:
        num_rows = rows.shape[0]
        if num_rows >= self.prefill_max_rows:
            tail = rows[-self.prefill_max_rows :]
            base_pos = start_pos + num_rows - self.prefill_max_rows
            for offset in range(self.prefill_max_rows):
                ring_idx = (base_pos + offset) % self.prefill_max_rows
                self.prefill_lane[slot, ring_idx] = tail[offset]
            return
        for offset in range(num_rows):
            ring_idx = (start_pos + offset) % self.prefill_max_rows
            self.prefill_lane[slot, ring_idx] = rows[offset]

    def _capture_prefill(self, slot: int, rows: np.ndarray) -> None:
        if not self._prefill_seen:
            self._pending_prefill_rows = rows.shape[0]
        elif rows.shape[0] != self._pending_prefill_rows:
            raise GoldenError(f"prefill capture row mismatch: {rows.shape[0]} != {self._pending_prefill_rows}")
        self._append_prefill_rows(slot, rows, self.total_committed)
        self._prefill_seen.add(slot)
        if len(self._prefill_seen) == len(self.tap_layers):
            self.total_committed += self._pending_prefill_rows
            self._prefill_seen.clear()
            self._pending_prefill_rows = 0

    def _capture_decode(self, slot: int, rows: np.ndarray) -> None:
        if rows.shape[0] > self.decode_max_rows:
            raise GoldenError(f"decode capture rows ({rows.shape[0]}) > decode_max_rows ({self.decode_max_rows})")
        if not self._decode_seen:
            self.pending_decode_rows = rows.shape[0]
        elif rows.shape[0] != self.pending_decode_rows:
            raise GoldenError(f"decode capture row mismatch: {rows.shape[0]} != {self.pending_decode_rows}")
        self.decode_lane[slot, : rows.shape[0]] = rows
        self._decode_seen.add(slot)

    def capture(self, layer_idx: int, block_input: np.ndarray, *, lane: TapLane) -> bool:
        """Capture mixed block_input into prefill_lane or decode_lane when layer_idx is tapped."""
        slot = self._layer_to_slot.get(layer_idx)
        if slot is None:
            return False
        rows = _to_f64_finite(block_input, "block_input")
        if rows.ndim != MATRIX_NDIM or rows.shape[0] == 0 or rows.shape[1] != self.hidden_size:
            raise GoldenError(f"block_input must have shape [T, {self.hidden_size}], got {list(rows.shape)}")
        if lane == "prefill":
            self._capture_prefill(slot, rows)
            return True
        if lane == "decode":
            self._capture_decode(slot, rows)
            return True
        raise GoldenError(f"unsupported tap lane: {lane!r}")

    def commit_decode(self, accept_count: int) -> None:
        """Commit accept_count rows (0..pending_decode_rows) from decode_lane into prefill_lane."""
        if len(self._decode_seen) != len(self.tap_layers):
            raise GoldenError("cannot commit decode_lane before all tapped layers have captured")
        if accept_count < 0 or accept_count > self.pending_decode_rows:
            raise GoldenError(f"accept_count ({accept_count}) must lie in [0, {self.pending_decode_rows}]")
        if accept_count > 0:
            for slot in range(len(self.tap_layers)):
                self._append_prefill_rows(slot, self.decode_lane[slot, :accept_count], self.total_committed)
            self.total_committed += accept_count
        self.pending_decode_rows = 0
        self._decode_seen.clear()

    def read_prefill_window(self) -> np.ndarray:
        """Read chronological committed context window of shape [num_taps, valid_prefill_rows, E]."""
        count = self.valid_prefill_rows
        if count == 0:
            return np.zeros((len(self.tap_layers), 0, self.hidden_size), dtype=np.float64)
        start = self.min_pos
        indices = [(start + offset) % self.prefill_max_rows for offset in range(count)]
        return np.ascontiguousarray(self.prefill_lane[:, indices, :], dtype=np.float64)

    def read_decode_pending(self) -> np.ndarray:
        """Read uncommitted decode_lane rows of shape [num_taps, pending_decode_rows, E]."""
        return np.ascontiguousarray(self.decode_lane[:, : self.pending_decode_rows, :], dtype=np.float64)


def _sample_hc_weights(
    rng: np.random.Generator,
    hidden_size: int,
    lowrank: int,
    *,
    hc_count: int = HC_COUNT,
    use_combine: bool = True,
) -> HcWeights:
    hc_hidden = hc_count * hidden_size
    s_down = 1.0 / math.sqrt(float(hc_hidden))
    s_up = 1.0 / math.sqrt(float(lowrank))
    return HcWeights(
        hc_norm_w=_to_bf16(rng.uniform(-0.35, 0.45, size=(hc_hidden,))),
        input_mix_weight_down=_to_bf16(rng.normal(0.0, s_down, size=(lowrank, hc_hidden))),
        input_mix_weight_up=_to_bf16(rng.normal(0.0, s_up, size=(hc_hidden, lowrank))),
        block_inject_weight=_to_bf16(rng.normal(0.0, s_down, size=(hc_count, hc_hidden))) if use_combine else None,
    )


def _require_array(arr: np.ndarray | None, name: str) -> np.ndarray:
    if arr is None:
        raise GoldenError(f"expected non-None array for '{name}'")
    return arr


def _build_full_width_hc_fixture(rng: np.random.Generator, prefix: str, seq_len: int) -> dict[str, np.ndarray]:
    embed = _to_bf16(rng.normal(0.0, 0.9, size=(seq_len, HC_HIDDEN_SIZE)))
    streams0 = init_streams_f64(embed)
    w_attn = _sample_hc_weights(rng, HC_HIDDEN_SIZE, HC_DEFAULT_LOWRANK, use_combine=True)
    w_mlp = _sample_hc_weights(rng, HC_HIDDEN_SIZE, HC_DEFAULT_LOWRANK, use_combine=True)
    w_final = _sample_hc_weights(rng, HC_HIDDEN_SIZE, HC_DEFAULT_LOWRANK, use_combine=False)

    attn_mix = hc_mix_ref(streams0, w_attn)
    attn_out = _to_bf16(rng.normal(0.0, 0.7, size=(seq_len, HC_HIDDEN_SIZE)))
    attn_inj_f64 = _require_array(attn_mix.injection_weights_f64, "attn_mix.injection_weights_f64")
    fused = hc_combine_and_mix_ref(streams0, attn_out, attn_inj_f64, w_mlp)
    mlp_out = _to_bf16(rng.normal(0.0, 0.6, size=(seq_len, HC_HIDDEN_SIZE)))
    mlp_inj_f64 = _require_array(fused.mix.injection_weights_f64, "fused.mix.injection_weights_f64")
    streams2 = hc_combine_ref(fused.updated_streams_f64, mlp_out, mlp_inj_f64)
    final_out = hc_final_mixer_ref(streams2, w_final)

    return {
        f"{prefix}.embed_bf16": embed,
        f"{prefix}.attn_norm_w_bf16": w_attn.hc_norm_w,
        f"{prefix}.attn_down_w_bf16": w_attn.input_mix_weight_down,
        f"{prefix}.attn_up_w_bf16": w_attn.input_mix_weight_up,
        f"{prefix}.attn_inject_w_bf16": _require_array(w_attn.block_inject_weight, "w_attn.block_inject_weight"),
        f"{prefix}.attn_block_out_bf16": attn_out,
        f"{prefix}.mlp_norm_w_bf16": w_mlp.hc_norm_w,
        f"{prefix}.mlp_down_w_bf16": w_mlp.input_mix_weight_down,
        f"{prefix}.mlp_up_w_bf16": w_mlp.input_mix_weight_up,
        f"{prefix}.mlp_inject_w_bf16": _require_array(w_mlp.block_inject_weight, "w_mlp.block_inject_weight"),
        f"{prefix}.mlp_block_out_bf16": mlp_out,
        f"{prefix}.final_norm_w_bf16": w_final.hc_norm_w,
        f"{prefix}.final_down_w_bf16": w_final.input_mix_weight_down,
        f"{prefix}.final_up_w_bf16": w_final.input_mix_weight_up,
        f"{prefix}.attn_block_input_f32": attn_mix.block_input_f32,
        f"{prefix}.attn_injection_weights_f32": _require_array(
            attn_mix.injection_weights_f32, "attn_mix.injection_weights_f32"
        ),
        f"{prefix}.after_attn_streams_f32": fused.updated_streams_f32,
        f"{prefix}.mlp_block_input_f32": fused.mix.block_input_f32,
        f"{prefix}.mlp_injection_weights_f32": _require_array(
            fused.mix.injection_weights_f32, "fused.mix.injection_weights_f32"
        ),
        f"{prefix}.after_mlp_streams_f32": np.ascontiguousarray(streams2, dtype=np.float32),
        f"{prefix}.final_mixed_f32": np.ascontiguousarray(final_out, dtype=np.float32),
    }


def _build_long_seq_no_alias_fixture(rng: np.random.Generator, seq_len: int) -> dict[str, np.ndarray]:
    hidden = 64
    lowrank = 32
    streams = _to_bf16(rng.normal(0.0, 0.8, size=(seq_len, HC_COUNT, hidden)))
    w = _sample_hc_weights(rng, hidden, lowrank, use_combine=True)
    block_out = _to_bf16(rng.normal(0.0, 0.5, size=(seq_len, hidden)))
    mix_res = hc_mix_ref(streams, w)
    combined = hc_combine_ref(
        streams, block_out, _require_array(mix_res.injection_weights_f64, "mix_res.injection_weights_f64")
    )
    prefix = f"hc_no_alias_t{seq_len}"
    return {
        f"{prefix}.streams_bf16": streams,
        f"{prefix}.norm_w_bf16": w.hc_norm_w,
        f"{prefix}.down_w_bf16": w.input_mix_weight_down,
        f"{prefix}.up_w_bf16": w.input_mix_weight_up,
        f"{prefix}.inject_w_bf16": _require_array(w.block_inject_weight, "w.block_inject_weight"),
        f"{prefix}.block_out_bf16": block_out,
        f"{prefix}.block_input_f32": mix_res.block_input_f32,
        f"{prefix}.injection_weights_f32": _require_array(
            mix_res.injection_weights_f32, "mix_res.injection_weights_f32"
        ),
        f"{prefix}.combined_streams_f32": np.ascontiguousarray(combined, dtype=np.float32),
    }


def _build_layer_tap_fixture(rng: np.random.Generator) -> dict[str, np.ndarray]:
    hidden = 128
    prefill_len = 16
    decode_nt = 8
    accept_count = 5
    tap = LayerTapBufferRef(hidden_size=hidden, tap_layers=LAYER_TAP_IDS, prefill_max_rows=20, decode_max_rows=8)

    prefill_inputs = np.empty((len(LAYER_TAP_IDS), prefill_len, hidden), dtype=ml_dtypes.bfloat16)
    decode_inputs = np.empty((len(LAYER_TAP_IDS), decode_nt, hidden), dtype=ml_dtypes.bfloat16)

    for layer_idx in range(40):
        row_pre = _to_bf16(rng.normal(0.0, 0.9, size=(prefill_len, hidden)))
        if tap.capture(layer_idx, row_pre, lane="prefill"):
            prefill_inputs[LAYER_TAP_IDS.index(layer_idx)] = row_pre

    for layer_idx in range(40):
        row_dec = _to_bf16(rng.normal(0.0, 0.9, size=(decode_nt, hidden)))
        if tap.capture(layer_idx, row_dec, lane="decode"):
            decode_inputs[LAYER_TAP_IDS.index(layer_idx)] = row_dec

    decode_before_commit = tap.read_decode_pending()
    tap.commit_decode(accept_count)
    window_after_commit = tap.read_prefill_window()

    prefix = "layer_tap_dual_lane"
    return {
        f"{prefix}.tap_layers_i32": np.array(LAYER_TAP_IDS, dtype=np.int32),
        f"{prefix}.prefill_inputs_bf16": prefill_inputs,
        f"{prefix}.decode_inputs_bf16": decode_inputs,
        f"{prefix}.accept_count_i32": np.array([accept_count], dtype=np.int32),
        f"{prefix}.min_pos_after_commit_i32": np.array([tap.min_pos], dtype=np.int32),
        f"{prefix}.valid_rows_after_commit_i32": np.array([tap.valid_prefill_rows], dtype=np.int32),
        f"{prefix}.decode_lane_f32": np.ascontiguousarray(decode_before_commit, dtype=np.float32),
        f"{prefix}.prefill_window_after_commit_f32": np.ascontiguousarray(window_after_commit, dtype=np.float32),
    }


def generate_hc_ref_package(
    output_dir: Path,
    *,
    seed: int = DEFAULT_HC_SEED,
    repo_id: str = DEFAULT_HC_REPO_ID,
    revision: str = DEFAULT_HC_REVISION,
) -> dict[str, Any]:
    """Generate a verified GoldenPackage containing clean-room Phase 21 4-HC and LayerTapBuffer oracles."""
    rng = np.random.default_rng(seed)
    tensors: dict[str, np.ndarray] = {}
    tensors.update(_build_full_width_hc_fixture(rng, "hc_decode_t1", 1))
    tensors.update(_build_full_width_hc_fixture(rng, "hc_verify_t8", 8))
    tensors.update(_build_long_seq_no_alias_fixture(rng, LONG_SEQ_NO_ALIAS_2049))
    tensors.update(_build_long_seq_no_alias_fixture(rng, LONG_SEQ_NO_ALIAS_4096))
    tensors.update(_build_layer_tap_fixture(rng))
    return write_package(output_dir, tensors, repo_id=repo_id, revision=revision)
