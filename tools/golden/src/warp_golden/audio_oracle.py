"""Clean-room Audio DSP golden package generator (FP64 torchaudio + Gemma4AudioFeatureExtractor)."""

from __future__ import annotations

import importlib
import math
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from warp_golden.package import GoldenError, write_sharded_package

if TYPE_CHECKING:
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor

_TORCH: Any
try:
    import torch as _torch_mod

    _TORCH = _torch_mod
except ModuleNotFoundError:
    _TORCH = None

_TORCHAUDIO: Any
try:
    _TORCHAUDIO = importlib.import_module("torchaudio")
except ModuleNotFoundError:
    _TORCHAUDIO = None

_TRANSFORMERS: Any
_GEMMA4_AUDIO_FE_MOD: Any
try:
    import transformers as _transformers_mod
    from transformers.models.gemma4 import feature_extraction_gemma4 as _gemma4_audio_fe_mod

    _TRANSFORMERS = _transformers_mod
    _GEMMA4_AUDIO_FE_MOD = _gemma4_audio_fe_mod
except ModuleNotFoundError:
    _TRANSFORMERS = None
    _GEMMA4_AUDIO_FE_MOD = None

DEFAULT_AUDIO_DSP_REPO_ID = "warp/audio-dsp-gemma4"
DEFAULT_AUDIO_DSP_REVISION = "v0.4-s1"
DEFAULT_AUDIO_SEED = 20260418
DEFAULT_FFMPEG_BIN = "/usr/bin/ffmpeg"

TARGET_SAMPLE_RATE = 16_000
RESAMPLE_LOWPASS_FILTER_WIDTH = 6
RESAMPLE_ROLLOFF = 0.99
RESAMPLE_METHOD = "sinc_interp_hann"

MEL_NUM_BINS = 128
MEL_HOP_LENGTH = 160
MEL_MIN_SAMPLES = MEL_HOP_LENGTH + 1
MEL_SUBSAMPLE_FACTOR = 4
MEL_MAX_SOFT_TOKENS = 750
PCM_SAMPLES_PER_TOKEN = 640

WAV_FORMAT_PCM = 1
WAV_FORMAT_IEEE_FLOAT = 3
WAV_FMT_CHUNK_SIZE = 16
WAV_RIFF_HEADER_OVERHEAD = 4
BITS_PER_BYTE = 8
PCM_U8_BITS = 8
PCM_S16_BITS = 16
PCM_S24_BITS = 24
PCM_S32_BITS = 32
PCM_F32_BITS = 32
PCM_U8_BIAS = 128.0
PCM_U8_SCALE = 128.0
PCM_U8_MAX = 255
PCM_S16_MAX = 32767
PCM_S16_MIN = -32768
PCM_S16_SCALE = 32768.0
PCM_S24_MAX = 8388607
PCM_S24_MIN = -8388608
PCM_S24_SCALE = 8388608.0
PCM_S32_MAX = 2147483647
PCM_S32_MIN = -2147483648
PCM_S32_SCALE = 2147483648.0
PCM_S24_BYTE_WIDTH = 3
PCM_S32_BYTE_WIDTH = 4
EXPECTED_PCM_NDIM = 2

EDGE_SAMPLE_RATES: tuple[int, ...] = (
    8000,
    11025,
    16000,
    22050,
    24000,
    32000,
    44100,
    48000,
    96000,
)
SIGNAL_SPECS: tuple[tuple[str, str], ...] = (
    ("chirp", "chirp"),
    ("speech", "speech"),
    ("noise", "noise"),
    ("dc_1_0", "dc_1.0"),
    ("sine_100", "sine_100"),
    ("sine_440", "sine_440"),
    ("sine_1000", "sine_1000"),
    ("sine_5000", "sine_5000"),
)
MEL_BOUNDARY_LENGTHS: tuple[int, ...] = (
    161,
    320,
    321,
    640,
    641,
    800,
    801,
    16000,
    480000,
)
RESAMPLE_SHORT_EDGE_CASES: tuple[tuple[str, int, int], ...] = (
    ("edge_1sample_48000", 48000, 1),
    ("edge_short_44100", 44100, 45),
)

_SINE_FREQS_HZ: dict[str, float] = {
    "sine_100": 100.0,
    "sine_440": 440.0,
    "sine_1000": 1000.0,
    "sine_5000": 5000.0,
}
_TWO_PI = 2.0 * math.pi
_RESAMPLE_MAIN_SIGNALS = frozenset({"chirp", "speech", "noise"})
_RESAMPLE_MAIN_DIVISOR = 4
_RESAMPLE_MAIN_OFFSET = 17
_RESAMPLE_TONE_DIVISOR = 5
_RESAMPLE_TONE_OFFSET = 13
_LOSSLESS_DURATION_DIVISOR = 2
_NEG_OPUS_DURATION_DIVISOR = 4


@dataclass(frozen=True)
class _WavFixtureSpec:
    case_id: str
    codec: str
    sample_rate: int
    channels: int
    seed_offset: int


@dataclass(frozen=True)
class _FfmpegFixtureSpec:
    case_id: str
    container: str
    codec: str
    sample_rate: int
    channels: int
    duration_samples: int
    seed_offset: int
    extension: str
    encode_args: tuple[str, ...]
    lossless: bool = False
    negative_error: str | None = None


_WAV_FIXTURES: tuple[_WavFixtureSpec, ...] = (
    _WavFixtureSpec("wav_s16le_mono_16000", "pcm_s16le", 16000, 1, 101),
    _WavFixtureSpec("wav_s16le_stereo_44100", "pcm_s16le", 44100, 2, 102),
    _WavFixtureSpec("wav_s16le_4ch_48000", "pcm_s16le", 48000, 4, 103),
    _WavFixtureSpec("wav_s24le_stereo_48000", "pcm_s24le", 48000, 2, 104),
    _WavFixtureSpec("wav_f32le_stereo_44100", "pcm_f32le", 44100, 2, 105),
    _WavFixtureSpec("wav_f32le_mono_16000", "pcm_f32le", 16000, 1, 106),
    _WavFixtureSpec("wav_u8_mono_16000", "pcm_u8", 16000, 1, 107),
    _WavFixtureSpec("wav_s32le_stereo_48000", "pcm_s32le", 48000, 2, 108),
)

_FFMPEG_FIXTURES: tuple[_FfmpegFixtureSpec, ...] = (
    _FfmpegFixtureSpec(
        case_id="flac_s16_stereo_48000",
        container="flac",
        codec="flac",
        sample_rate=48000,
        channels=2,
        duration_samples=48000 // _LOSSLESS_DURATION_DIVISOR,
        seed_offset=201,
        extension=".flac",
        encode_args=("-c:a", "flac", "-compression_level", "5", "-f", "flac"),
        lossless=True,
    ),
    _FfmpegFixtureSpec(
        case_id="mp3_stereo_44100",
        container="mp3",
        codec="mp3",
        sample_rate=44100,
        channels=2,
        duration_samples=44100,
        seed_offset=202,
        extension=".mp3",
        encode_args=("-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3"),
    ),
    _FfmpegFixtureSpec(
        case_id="m4a_aac_stereo_48000",
        container="mp4",
        codec="aac_lc",
        sample_rate=48000,
        channels=2,
        duration_samples=48000,
        seed_offset=203,
        extension=".m4a",
        encode_args=("-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4"),
    ),
    _FfmpegFixtureSpec(
        case_id="adts_aac_stereo_48000",
        container="adts",
        codec="aac_lc",
        sample_rate=48000,
        channels=2,
        duration_samples=48000,
        seed_offset=204,
        extension=".aac",
        encode_args=("-c:a", "aac", "-b:a", "192k", "-f", "adts"),
    ),
    _FfmpegFixtureSpec(
        case_id="ogg_vorbis_stereo_44100",
        container="ogg",
        codec="vorbis",
        sample_rate=44100,
        channels=2,
        duration_samples=44100,
        seed_offset=205,
        extension=".ogg",
        encode_args=("-c:a", "libvorbis", "-q:a", "5", "-f", "ogg"),
    ),
    _FfmpegFixtureSpec(
        case_id="neg_ogg_opus_stereo_48000",
        container="ogg",
        codec="opus",
        sample_rate=48000,
        channels=2,
        duration_samples=48000 // _NEG_OPUS_DURATION_DIVISOR,
        seed_offset=206,
        extension=".opus",
        encode_args=("-c:a", "libopus", "-b:a", "96k", "-f", "ogg"),
        negative_error="unsupported_audio_codec",
    ),
)


def _require_audio_hf_deps(operation: str) -> None:
    missing = [
        name
        for name, mod in (
            ("torch", _TORCH),
            ("torchaudio", _TORCHAUDIO),
            ("transformers", _TRANSFORMERS),
        )
        if mod is None
    ]
    if missing:
        joined = ", ".join(missing)
        raise GoldenError(
            f"{operation} requires the optional 'hf' extra (missing: {joined}); "
            "install with `uv sync --project tools --extra hf`"
        )


def expected_resample_len(src_len: int, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE) -> int:
    """Compute exact output length ceil(src_len * nf / of) for torchaudio.functional.resample."""
    if src_len <= 0 or orig_sr <= 0 or target_sr <= 0:
        raise GoldenError(f"invalid resample dimensions: src_len={src_len}, orig_sr={orig_sr}, target_sr={target_sr}")
    g = math.gcd(orig_sr, target_sr)
    of = orig_sr // g
    nf = target_sr // g
    return (src_len * nf + of - 1) // of


def expected_mel_frames(num_samples_16k: int) -> int:
    """Compute exact unpadded valid Mel frame count matching Gemma4AudioFeatureExtractor."""
    if num_samples_16k < MEL_MIN_SAMPLES:
        return 0
    return (num_samples_16k - MEL_MIN_SAMPLES) // MEL_HOP_LENGTH + 1


def expected_m_pcm(num_samples_16k: int) -> int:
    """Compute Gemma 4 AUDIO_PCM16K soft token count ceil(L / 640)."""
    if num_samples_16k <= 0:
        raise GoldenError(f"num_samples_16k must be positive, got {num_samples_16k}")
    return (num_samples_16k + PCM_SAMPLES_PER_TOKEN - 1) // PCM_SAMPLES_PER_TOKEN


def expected_m_mel(mel_frames: int) -> int:
    """Compute EmbeddingGemma-2 AUDIO_MEL128 soft token count min(ceil(T_mel / 4), 750)."""
    if mel_frames <= 0:
        raise GoldenError(f"mel_frames must be positive, got {mel_frames}")
    return min((mel_frames + MEL_SUBSAMPLE_FACTOR - 1) // MEL_SUBSAMPLE_FACTOR, MEL_MAX_SOFT_TOKENS)


def _synthesize_signal(signal_name: str, length: int, sample_rate: int, seed: int) -> np.ndarray:
    """Synthesize deterministic f32 mono audio waveform for the requested signal type."""
    if length <= 0 or sample_rate <= 0:
        raise GoldenError(f"invalid synthesis parameters: length={length}, sample_rate={sample_rate}")
    t = np.arange(length, dtype=np.float64) / float(sample_rate)

    if signal_name == "dc_1.0":
        return np.ones(length, dtype=np.float32)

    if signal_name in _SINE_FREQS_HZ:
        freq = _SINE_FREQS_HZ[signal_name]
        return np.ascontiguousarray(np.sin(_TWO_PI * freq * t), dtype=np.float32)

    if signal_name == "chirp":
        f0 = 80.0
        f1 = min(0.45 * float(sample_rate), 7500.0)
        duration = max(float(length) / float(sample_rate), 1.0 / float(sample_rate))
        phase = _TWO_PI * (f0 * t + 0.5 * (f1 - f0) * (t * t) / duration)
        return np.ascontiguousarray(0.85 * np.sin(phase), dtype=np.float32)

    if signal_name == "speech":
        rng = np.random.default_rng(seed)
        envelope = 0.55 + 0.45 * np.sin(_TWO_PI * 4.5 * t)
        f0_phase = _TWO_PI * (120.0 * t + (25.0 / (_TWO_PI * 3.0)) * (1.0 - np.cos(_TWO_PI * 3.0 * t)))
        voiced = (
            0.40 * np.sin(f0_phase)
            + 0.25 * np.sin(2.0 * f0_phase + 0.4)
            + 0.22 * np.sin(_TWO_PI * 700.0 * t + 0.2)
            + 0.18 * np.sin(_TWO_PI * 1550.0 * t + 0.7)
            + 0.12 * np.sin(_TWO_PI * 2850.0 * t + 1.1)
            + 0.08 * np.sin(_TWO_PI * 4200.0 * t + 1.5)
        )
        breath = rng.normal(0.0, 0.03, size=length)
        raw = envelope * voiced + breath
        peak = float(np.max(np.abs(raw)))
        scaled = raw * (0.85 / peak) if peak > 0.0 else raw
        return np.ascontiguousarray(scaled, dtype=np.float32)

    if signal_name == "noise":
        rng = np.random.default_rng(seed)
        raw_noise = rng.normal(0.0, 0.25, size=length)
        return np.ascontiguousarray(np.clip(raw_noise, -0.95, 0.95), dtype=np.float32)

    raise GoldenError(f"unsupported audio signal name: '{signal_name}'")


def _synthesize_multichannel_f64(length: int, sample_rate: int, channels: int, seed: int) -> np.ndarray:
    """Synthesize deterministic [length, channels] f64 audio with distinct per-channel content."""
    if channels <= 0:
        raise GoldenError(f"channels must be positive, got {channels}")
    ch_signals = ("speech", "chirp", "sine_440", "noise")
    cols = [
        _synthesize_signal(ch_signals[ch % len(ch_signals)], length, sample_rate, seed + ch * 17).astype(np.float64)
        * (0.85 - 0.1 * (ch % len(ch_signals)))
        for ch in range(channels)
    ]
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)


def _quantize_pcm_and_encode_wav(
    samples_f64: np.ndarray,
    sample_rate: int,
    codec: str,
) -> tuple[bytes, np.ndarray]:
    """Encode [N, C] f64 audio to RIFF WAV bytes and return (wav_bytes, exact_decoded_mono_f32)."""
    if samples_f64.ndim != EXPECTED_PCM_NDIM or samples_f64.shape[0] <= 0 or samples_f64.shape[1] <= 0:
        raise GoldenError(f"expected non-empty 2D [N, C] audio array, got shape {samples_f64.shape}")
    clipped = np.clip(samples_f64, -0.95, 0.95)
    n_channels = int(clipped.shape[1])

    if codec == "pcm_u8":
        audio_format, bits = WAV_FORMAT_PCM, PCM_U8_BITS
        quant = np.clip(np.round(clipped * PCM_U8_SCALE + PCM_U8_BIAS), 0, PCM_U8_MAX).astype(np.uint8)
        payload = quant.tobytes()
        decoded_f32 = ((quant.astype(np.float64) - PCM_U8_BIAS) / PCM_U8_SCALE).astype(np.float32)
    elif codec == "pcm_s16le":
        audio_format, bits = WAV_FORMAT_PCM, PCM_S16_BITS
        quant = np.clip(np.round(clipped * PCM_S16_MAX), PCM_S16_MIN, PCM_S16_MAX).astype("<i2")
        payload = quant.tobytes()
        decoded_f32 = (quant.astype(np.float64) / PCM_S16_SCALE).astype(np.float32)
    elif codec == "pcm_s24le":
        audio_format, bits = WAV_FORMAT_PCM, PCM_S24_BITS
        quant = np.clip(np.round(clipped * PCM_S24_MAX), PCM_S24_MIN, PCM_S24_MAX).astype("<i4")
        raw32 = quant.view(np.uint8).reshape(-1, PCM_S32_BYTE_WIDTH)
        payload = np.ascontiguousarray(raw32[:, :PCM_S24_BYTE_WIDTH]).tobytes()
        decoded_f32 = (quant.astype(np.float64) / PCM_S24_SCALE).astype(np.float32)
    elif codec == "pcm_s32le":
        audio_format, bits = WAV_FORMAT_PCM, PCM_S32_BITS
        quant = np.clip(np.round(clipped * PCM_S32_MAX), PCM_S32_MIN, PCM_S32_MAX).astype("<i4")
        payload = quant.tobytes()
        decoded_f32 = (quant.astype(np.float64) / PCM_S32_SCALE).astype(np.float32)
    elif codec == "pcm_f32le":
        audio_format, bits = WAV_FORMAT_IEEE_FLOAT, PCM_F32_BITS
        quant_f32 = clipped.astype("<f4")
        payload = quant_f32.tobytes()
        decoded_f32 = quant_f32.astype(np.float32, copy=False)
    else:
        raise GoldenError(f"unsupported WAV codec: '{codec}'")

    block_align = n_channels * (bits // BITS_PER_BYTE)
    byte_rate = sample_rate * block_align
    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        WAV_FMT_CHUNK_SIZE,
        audio_format,
        n_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits,
    )
    data_chunk = struct.pack("<4sI", b"data", len(payload)) + payload
    if len(payload) % 2 == 1:
        data_chunk += b"\x00"
    riff_size = WAV_RIFF_HEADER_OVERHEAD + len(fmt_chunk) + len(data_chunk)
    wav_bytes = struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE") + fmt_chunk + data_chunk
    mono_f32 = np.ascontiguousarray(decoded_f32.mean(axis=1, dtype=np.float64), dtype=np.float32)
    return wav_bytes, mono_f32


def _run_ffmpeg(args: list[str], *, ffmpeg_bin: str = DEFAULT_FFMPEG_BIN) -> bytes:
    """Invoke ffmpeg directly with an explicit argument list (no shell) and return stdout."""
    if not Path(ffmpeg_bin).is_file():
        raise GoldenError(f"ffmpeg binary not found: {ffmpeg_bin}")
    cmd = [ffmpeg_bin, *args]
    proc = subprocess.run(cmd, check=False, capture_output=True)  # noqa: S603
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise GoldenError(f"ffmpeg exited with code {proc.returncode}: {err_msg}")
    return proc.stdout


def _probe_ffmpeg_version(ffmpeg_bin: str) -> str:
    raw = _run_ffmpeg(["-version"], ffmpeg_bin=ffmpeg_bin)
    first_line = raw.decode("utf-8", errors="replace").splitlines()[0].strip()
    return first_line or "unknown"


def _encode_container_via_ffmpeg(
    wav_bytes: bytes,
    spec: _FfmpegFixtureSpec,
    *,
    ffmpeg_bin: str,
) -> bytes:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        in_path = tmp_root / "input.wav"
        out_path = tmp_root / f"output{spec.extension}"
        in_path.write_bytes(wav_bytes)
        _run_ffmpeg(
            [
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(in_path),
                "-map_metadata",
                "-1",
                "-fflags",
                "+bitexact",
                "-flags:a",
                "+bitexact",
                *spec.encode_args,
                str(out_path),
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
        return out_path.read_bytes()


def _decode_container_mono_via_ffmpeg(
    encoded_bytes: bytes,
    spec: _FfmpegFixtureSpec,
    *,
    ffmpeg_bin: str,
) -> np.ndarray:
    """Decode encoded audio to multi-channel f32le via ffmpeg and compute exact arithmetic channel mean."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        in_path = Path(tmp_dir) / f"input{spec.extension}"
        in_path.write_bytes(encoded_bytes)
        raw_pcm = _run_ffmpeg(
            [
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(in_path),
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ar",
                str(spec.sample_rate),
                "-",
            ],
            ffmpeg_bin=ffmpeg_bin,
        )
    pcm = np.frombuffer(raw_pcm, dtype="<f4")
    if pcm.size == 0 or pcm.size % spec.channels != 0:
        raise GoldenError(
            f"unexpected decoded PCM length {pcm.size} for case '{spec.case_id}' ({spec.channels} channels)"
        )
    frames = pcm.reshape(-1, spec.channels)
    return np.ascontiguousarray(frames.mean(axis=1, dtype=np.float64), dtype=np.float32)


def _resample_fp64_to_16k(waveform_f32: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample f32 waveform to 16 kHz via clean-room FP64 torchaudio sinc_interp_hann."""
    wav_f64 = np.ascontiguousarray(waveform_f32, dtype=np.float64)
    resampled = _TORCHAUDIO.functional.resample(
        _TORCH.from_numpy(wav_f64),
        orig_sr,
        TARGET_SAMPLE_RATE,
        lowpass_filter_width=RESAMPLE_LOWPASS_FILTER_WIDTH,
        rolloff=RESAMPLE_ROLLOFF,
        resampling_method=RESAMPLE_METHOD,
    )
    out = np.ascontiguousarray(resampled.numpy(), dtype=np.float32)
    exp_len = expected_resample_len(int(wav_f64.shape[0]), orig_sr)
    if out.shape != (exp_len,):
        raise GoldenError(
            f"torchaudio resample length mismatch for orig_sr={orig_sr}: expected ({exp_len},), got {out.shape}"
        )
    return out


def _extract_mel128(
    feature_extractor: Gemma4AudioFeatureExtractor,
    waveform_16k_f32: np.ndarray,
) -> np.ndarray:
    """Compute exact unpadded [T_mel, 128] f32 log-Mel spectrogram via Gemma4AudioFeatureExtractor."""
    wav_f32 = np.ascontiguousarray(waveform_16k_f32, dtype=np.float32)
    exp_frames = expected_mel_frames(int(wav_f32.shape[0]))
    if exp_frames <= 0:
        raise GoldenError(f"waveform length {wav_f32.shape[0]} too short for AUDIO_MEL128")
    batch = feature_extractor([wav_f32], padding=False, pad_to_multiple_of=None)
    mel = np.ascontiguousarray(batch["input_features"][0], dtype=np.float32)
    mask = np.asarray(batch["input_features_mask"][0], dtype=bool)
    if mel.shape != (exp_frames, MEL_NUM_BINS):
        raise GoldenError(
            f"Gemma4AudioFeatureExtractor shape mismatch: expected ({exp_frames}, {MEL_NUM_BINS}), got {mel.shape}"
        )
    if mask.shape != (exp_frames,) or not bool(np.all(mask)):
        raise GoldenError(
            f"Gemma4AudioFeatureExtractor mask mismatch: shape={mask.shape}, all_true={bool(np.all(mask))}"
        )
    return mel


def _build_resample_cases(
    seed: int,
    metadata: dict[str, str],
) -> tuple[dict[str, np.ndarray], list[str]]:
    shard: dict[str, np.ndarray] = {}
    case_ids: list[str] = []

    def _add_case(case_id: str, signal_label: str, orig_sr: int, src: np.ndarray) -> None:
        pcm16k = _resample_fp64_to_16k(src, orig_sr)
        pcm16k_len = int(pcm16k.shape[0])
        shard[f"src.{case_id}"] = src
        shard[f"pcm16k.{case_id}"] = pcm16k
        case_ids.append(case_id)
        metadata[f"case.{case_id}.signal"] = signal_label
        metadata[f"case.{case_id}.orig_sr"] = str(orig_sr)
        metadata[f"case.{case_id}.src_len"] = str(int(src.shape[0]))
        metadata[f"case.{case_id}.pcm16k_len"] = str(pcm16k_len)
        metadata[f"case.{case_id}.m_pcm"] = str(expected_m_pcm(pcm16k_len))

    for rate_idx, orig_sr in enumerate(EDGE_SAMPLE_RATES):
        for sig_idx, (sig_slug, sig_label) in enumerate(SIGNAL_SPECS):
            if sig_label in _RESAMPLE_MAIN_SIGNALS:
                length = orig_sr // _RESAMPLE_MAIN_DIVISOR + _RESAMPLE_MAIN_OFFSET
            else:
                length = orig_sr // _RESAMPLE_TONE_DIVISOR + _RESAMPLE_TONE_OFFSET
            src = _synthesize_signal(sig_label, length, orig_sr, seed + rate_idx * 100 + sig_idx)
            _add_case(f"resample_{sig_slug}_{orig_sr}", sig_label, orig_sr, src)

    for edge_idx, (case_id, orig_sr, length) in enumerate(RESAMPLE_SHORT_EDGE_CASES):
        src = _synthesize_signal("speech", length, orig_sr, seed + 9000 + edge_idx)
        _add_case(case_id, "speech", orig_sr, src)

    return shard, case_ids


def _build_mel_cases(
    feature_extractor: Gemma4AudioFeatureExtractor,
    seed: int,
    metadata: dict[str, str],
) -> tuple[dict[str, np.ndarray], list[str], list[str]]:
    shard: dict[str, np.ndarray] = {}
    signal_case_ids: list[str] = []
    boundary_case_ids: list[str] = []

    def _add_case(case_id: str, signal_label: str, wav_16k: np.ndarray, bucket: list[str]) -> None:
        mel = _extract_mel128(feature_extractor, wav_16k)
        src_len = int(wav_16k.shape[0])
        mel_frames = int(mel.shape[0])
        shard[f"src.{case_id}"] = wav_16k
        shard[f"mel128.{case_id}"] = mel
        bucket.append(case_id)
        metadata[f"case.{case_id}.signal"] = signal_label
        metadata[f"case.{case_id}.orig_sr"] = str(TARGET_SAMPLE_RATE)
        metadata[f"case.{case_id}.src_len"] = str(src_len)
        metadata[f"case.{case_id}.mel_frames"] = str(mel_frames)
        metadata[f"case.{case_id}.m_pcm"] = str(expected_m_pcm(src_len))
        metadata[f"case.{case_id}.m_mel"] = str(expected_m_mel(mel_frames))

    for sig_idx, (sig_slug, sig_label) in enumerate(SIGNAL_SPECS):
        wav = _synthesize_signal(sig_label, TARGET_SAMPLE_RATE, TARGET_SAMPLE_RATE, seed + 5000 + sig_idx)
        _add_case(f"mel_{sig_slug}", sig_label, wav, signal_case_ids)

    for len_idx, length in enumerate(MEL_BOUNDARY_LENGTHS):
        wav = _synthesize_signal("speech", length, TARGET_SAMPLE_RATE, seed + 6000 + len_idx)
        _add_case(f"mel_len_{length}", "speech", wav, boundary_case_ids)

    return shard, signal_case_ids, boundary_case_ids


def _record_container_refs(  # noqa: PLR0913
    shard: dict[str, np.ndarray],
    metadata: dict[str, str],
    feature_extractor: Gemma4AudioFeatureExtractor,
    *,
    case_id: str,
    container: str,
    codec: str,
    orig_sr: int,
    channels: int,
    raw_bytes: bytes,
    mono_src_f32: np.ndarray,
    input_src_frames: int,
) -> None:
    pcm16k = _resample_fp64_to_16k(mono_src_f32, orig_sr)
    mel128 = _extract_mel128(feature_extractor, pcm16k)
    pcm16k_len = int(pcm16k.shape[0])
    mel_frames = int(mel128.shape[0])

    shard[f"bytes.{case_id}"] = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
    shard[f"pcm16k.{case_id}"] = pcm16k
    shard[f"mel128.{case_id}"] = mel128

    metadata[f"case.{case_id}.container"] = container
    metadata[f"case.{case_id}.codec"] = codec
    metadata[f"case.{case_id}.orig_sr"] = str(orig_sr)
    metadata[f"case.{case_id}.channels"] = str(channels)
    metadata[f"case.{case_id}.input_src_frames"] = str(input_src_frames)
    metadata[f"case.{case_id}.src_frames"] = str(int(mono_src_f32.shape[0]))
    metadata[f"case.{case_id}.pcm16k_len"] = str(pcm16k_len)
    metadata[f"case.{case_id}.mel_frames"] = str(mel_frames)
    metadata[f"case.{case_id}.m_pcm"] = str(expected_m_pcm(pcm16k_len))
    metadata[f"case.{case_id}.m_mel"] = str(expected_m_mel(mel_frames))


def _build_container_cases(
    feature_extractor: Gemma4AudioFeatureExtractor,
    seed: int,
    ffmpeg_bin: str,
    metadata: dict[str, str],
) -> tuple[dict[str, np.ndarray], list[str], list[str], list[str]]:
    shard: dict[str, np.ndarray] = {}
    lossless_ids: list[str] = []
    lossy_ids: list[str] = []
    negative_ids: list[str] = []

    for wav_spec in _WAV_FIXTURES:
        length = wav_spec.sample_rate // _LOSSLESS_DURATION_DIVISOR
        multi_f64 = _synthesize_multichannel_f64(
            length,
            wav_spec.sample_rate,
            wav_spec.channels,
            seed + wav_spec.seed_offset,
        )
        wav_bytes, mono_f32 = _quantize_pcm_and_encode_wav(multi_f64, wav_spec.sample_rate, wav_spec.codec)
        _record_container_refs(
            shard,
            metadata,
            feature_extractor,
            case_id=wav_spec.case_id,
            container="wav",
            codec=wav_spec.codec,
            orig_sr=wav_spec.sample_rate,
            channels=wav_spec.channels,
            raw_bytes=wav_bytes,
            mono_src_f32=mono_f32,
            input_src_frames=length,
        )
        lossless_ids.append(wav_spec.case_id)

    for ff_spec in _FFMPEG_FIXTURES:
        multi_f64 = _synthesize_multichannel_f64(
            ff_spec.duration_samples,
            ff_spec.sample_rate,
            ff_spec.channels,
            seed + ff_spec.seed_offset,
        )
        wav_bytes, exact_mono_f32 = _quantize_pcm_and_encode_wav(multi_f64, ff_spec.sample_rate, "pcm_s16le")
        encoded_bytes = _encode_container_via_ffmpeg(wav_bytes, ff_spec, ffmpeg_bin=ffmpeg_bin)

        if ff_spec.negative_error is not None:
            shard[f"bytes.{ff_spec.case_id}"] = np.frombuffer(encoded_bytes, dtype=np.uint8).copy()
            metadata[f"case.{ff_spec.case_id}.container"] = ff_spec.container
            metadata[f"case.{ff_spec.case_id}.codec"] = ff_spec.codec
            metadata[f"case.{ff_spec.case_id}.orig_sr"] = str(ff_spec.sample_rate)
            metadata[f"case.{ff_spec.case_id}.channels"] = str(ff_spec.channels)
            metadata[f"case.{ff_spec.case_id}.expected_error"] = ff_spec.negative_error
            negative_ids.append(ff_spec.case_id)
            continue

        decoded_mono = _decode_container_mono_via_ffmpeg(encoded_bytes, ff_spec, ffmpeg_bin=ffmpeg_bin)
        if ff_spec.lossless:
            if decoded_mono.shape != exact_mono_f32.shape or not bool(np.array_equal(decoded_mono, exact_mono_f32)):
                raise GoldenError(f"lossless roundtrip mismatch for '{ff_spec.case_id}'")
            ref_mono = exact_mono_f32
            lossless_ids.append(ff_spec.case_id)
        else:
            ref_mono = decoded_mono
            lossy_ids.append(ff_spec.case_id)

        _record_container_refs(
            shard,
            metadata,
            feature_extractor,
            case_id=ff_spec.case_id,
            container=ff_spec.container,
            codec=ff_spec.codec,
            orig_sr=ff_spec.sample_rate,
            channels=ff_spec.channels,
            raw_bytes=encoded_bytes,
            mono_src_f32=ref_mono,
            input_src_frames=ff_spec.duration_samples,
        )

    return shard, lossless_ids, lossy_ids, negative_ids


def generate_audio_dsp_package(
    output_dir: Path,
    *,
    seed: int = DEFAULT_AUDIO_SEED,
    repo_id: str = DEFAULT_AUDIO_DSP_REPO_ID,
    revision: str = DEFAULT_AUDIO_DSP_REVISION,
    ffmpeg_bin: str = DEFAULT_FFMPEG_BIN,
) -> dict[str, Any]:
    """Generate deterministic Audio DSP golden package with FP64 torchaudio and Gemma4AudioFeatureExtractor."""
    _require_audio_hf_deps("generate-audio-dsp")
    ffmpeg_version = _probe_ffmpeg_version(ffmpeg_bin)
    feature_extractor: Gemma4AudioFeatureExtractor = _GEMMA4_AUDIO_FE_MOD.Gemma4AudioFeatureExtractor()

    metadata: dict[str, str] = {}
    resample_shard, resample_ids = _build_resample_cases(seed, metadata)
    mel_shard, mel_signal_ids, mel_boundary_ids = _build_mel_cases(feature_extractor, seed, metadata)
    container_shard, lossless_ids, lossy_ids, negative_ids = _build_container_cases(
        feature_extractor,
        seed,
        ffmpeg_bin,
        metadata,
    )

    mel_all_ids = [*mel_signal_ids, *mel_boundary_ids]
    metadata.update(
        {
            "resample_case_ids": ",".join(resample_ids),
            "mel_case_ids": ",".join(mel_all_ids),
            "mel_signal_case_ids": ",".join(mel_signal_ids),
            "mel_boundary_case_ids": ",".join(mel_boundary_ids),
            "lossless_container_case_ids": ",".join(lossless_ids),
            "lossy_container_case_ids": ",".join(lossy_ids),
            "negative_container_case_ids": ",".join(negative_ids),
            "torch_version": str(_TORCH.__version__),
            "torchaudio_version": str(_TORCHAUDIO.__version__),
            "transformers_version": str(_TRANSFORMERS.__version__),
            "ffmpeg_version": ffmpeg_version,
        }
    )

    return write_sharded_package(
        output_dir,
        shards={
            "resample.safetensors": resample_shard,
            "mel.safetensors": mel_shard,
            "containers.safetensors": container_shard,
        },
        repo_id=repo_id,
        revision=revision,
        metadata=metadata,
    )
