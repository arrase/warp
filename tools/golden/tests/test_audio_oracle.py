"""Headless unit tests for the Audio DSP golden oracle."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from safetensors import safe_open

from warp_golden import audio_oracle as audio_oracle_mod
from warp_golden.audio_oracle import (
    EDGE_SAMPLE_RATES,
    MEL_BOUNDARY_LENGTHS,
    MEL_NUM_BINS,
    RESAMPLE_LOWPASS_FILTER_WIDTH,
    RESAMPLE_METHOD,
    RESAMPLE_ROLLOFF,
    SIGNAL_SPECS,
    TARGET_SAMPLE_RATE,
    WAV_FORMAT_IEEE_FLOAT,
    WAV_FORMAT_PCM,
    _decode_container_mono_via_ffmpeg,
    _extract_mel128,
    _FfmpegFixtureSpec,
    _quantize_pcm_and_encode_wav,
    _require_audio_hf_deps,
    _resample_fp64_to_16k,
    _run_ffmpeg,
    _synthesize_multichannel_f64,
    _synthesize_signal,
    expected_m_mel,
    expected_m_pcm,
    expected_mel_frames,
    expected_resample_len,
    generate_audio_dsp_package,
)
from warp_golden.cli import run_cli
from warp_golden.package import GoldenError, verify_package


class _FakeAudioTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._arr.dtype

    def numpy(self) -> np.ndarray:
        return self._arr.copy()


class _FakeTorch:
    __version__ = "2.15.0-fake"

    def from_numpy(self, arr: np.ndarray) -> _FakeAudioTensor:
        return _FakeAudioTensor(arr)


class _FakeTorchaudioFunctional:
    def __init__(self, *, bad_length: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.bad_length = bad_length

    def resample(
        self,
        waveform: _FakeAudioTensor,
        orig_freq: int,
        new_freq: int,
        *,
        lowpass_filter_width: int,
        rolloff: float,
        resampling_method: str,
    ) -> _FakeAudioTensor:
        assert waveform.dtype == np.dtype(np.float64)
        assert new_freq == TARGET_SAMPLE_RATE
        assert lowpass_filter_width == RESAMPLE_LOWPASS_FILTER_WIDTH
        assert rolloff == RESAMPLE_ROLLOFF
        assert resampling_method == RESAMPLE_METHOD
        self.calls.append({"orig_freq": orig_freq, "src_len": int(waveform.numpy().shape[0])})

        src = waveform.numpy()
        out_len = expected_resample_len(int(src.shape[0]), orig_freq, new_freq)
        if self.bad_length:
            out_len += 1
        if orig_freq == new_freq and not self.bad_length:
            return _FakeAudioTensor(src.copy())
        idx = np.linspace(0, max(int(src.shape[0]) - 1, 0), out_len, dtype=np.float64)
        out = np.interp(idx, np.arange(src.shape[0], dtype=np.float64), src)
        return _FakeAudioTensor(out)


class _FakeTorchaudio:
    __version__ = "2.11.1-fake"

    def __init__(self, *, bad_length: bool = False) -> None:
        self.functional = _FakeTorchaudioFunctional(bad_length=bad_length)


class _FakeGemma4AudioFeatureExtractor:
    def __init__(self, *, bad_shape: bool = False, bad_mask: bool = False) -> None:
        self.bad_shape = bad_shape
        self.bad_mask = bad_mask
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        raw_speech: list[np.ndarray],
        *,
        padding: bool,
        pad_to_multiple_of: int | None,
    ) -> dict[str, list[np.ndarray]]:
        assert isinstance(raw_speech, list)
        assert len(raw_speech) == 1
        assert padding is False
        assert pad_to_multiple_of is None
        wav = np.asarray(raw_speech[0], dtype=np.float32)
        self.calls.append({"len": int(wav.shape[0])})

        t_mel = expected_mel_frames(int(wav.shape[0]))
        cols = MEL_NUM_BINS + 1 if self.bad_shape else MEL_NUM_BINS
        base = float(np.mean(np.abs(wav)))
        mel = np.full((t_mel, cols), np.log(base + 0.001), dtype=np.float32)
        mask = np.ones((t_mel,), dtype=bool)
        if self.bad_mask and t_mel > 0:
            mask[-1] = False
        return {"input_features": [mel], "input_features_mask": [mask]}


def _parse_wav_pcm_s16le(wav_bytes: bytes) -> tuple[int, int, np.ndarray]:
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
    fmt_tag, channels, sample_rate, _byte_rate, _block_align, bits = struct.unpack("<HHIIHH", wav_bytes[20:36])
    assert fmt_tag == WAV_FORMAT_PCM
    assert bits == 16
    data_size = struct.unpack("<I", wav_bytes[40:44])[0]
    pcm = np.frombuffer(wav_bytes[44 : 44 + data_size], dtype="<i2").reshape(-1, channels)
    return sample_rate, channels, pcm


class _FakeFfmpegRunner:
    def __init__(self, *, corrupt_flac: bool = False) -> None:
        self.corrupt_flac = corrupt_flac
        self.commands: list[list[str]] = []

    def __call__(self, args: list[str], *, ffmpeg_bin: str = audio_oracle_mod.DEFAULT_FFMPEG_BIN) -> bytes:
        _ = ffmpeg_bin
        self.commands.append(list(args))
        if args == ["-version"]:
            return b"ffmpeg version 8.0.1-fake\n"
        if "-i" in args and args[-1] == "-":
            in_path = Path(args[args.index("-i") + 1])
            payload = in_path.read_bytes()
            assert payload.startswith(b"FAKEMUX")
            ext_len = payload[7]
            ext = payload[8 : 8 + ext_len].decode("ascii")
            body = payload[8 + ext_len :]
            _sr, _ch, pcm_i16 = _parse_wav_pcm_s16le(body)
            pcm_f32 = (pcm_i16.astype(np.float64) / 32768.0).astype("<f4")
            if self.corrupt_flac and ext == ".flac":
                pcm_f32 = pcm_f32.copy()
                pcm_f32[0, 0] += 0.25
            elif ext not in (".flac", ".opus"):
                # Simulate slight lossy codec perturbation + encoder frame framing.
                pcm_f32 = np.ascontiguousarray(pcm_f32[:-8] * 0.995, dtype="<f4")
            return pcm_f32.tobytes()

        in_path = Path(args[args.index("-i") + 1])
        out_path = Path(args[-1])
        ext_bytes = out_path.suffix.encode("ascii")
        out_path.write_bytes(b"FAKEMUX" + bytes([len(ext_bytes)]) + ext_bytes + in_path.read_bytes())
        return b""


def _install_audio_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    corrupt_flac: bool = False,
) -> tuple[_FakeTorchaudio, _FakeFfmpegRunner]:
    fake_torch = _FakeTorch()
    fake_ta = _FakeTorchaudio()
    fake_ffmpeg = _FakeFfmpegRunner(corrupt_flac=corrupt_flac)
    monkeypatch.setattr(audio_oracle_mod, "_TORCH", fake_torch)
    monkeypatch.setattr(audio_oracle_mod, "_TORCHAUDIO", fake_ta)
    monkeypatch.setattr(audio_oracle_mod, "_TRANSFORMERS", SimpleNamespace(__version__="5.27.1-fake"))
    monkeypatch.setattr(
        audio_oracle_mod,
        "_GEMMA4_AUDIO_FE_MOD",
        SimpleNamespace(Gemma4AudioFeatureExtractor=_FakeGemma4AudioFeatureExtractor),
    )
    monkeypatch.setattr(audio_oracle_mod, "_run_ffmpeg", fake_ffmpeg)
    return fake_ta, fake_ffmpeg


def test_math_formulas_and_boundary_invariants() -> None:
    assert expected_resample_len(16000, 16000) == 16000
    assert expected_resample_len(44100, 44100) == 16000
    assert expected_resample_len(1, 48000) == 1
    assert expected_resample_len(45, 44100) == 17
    assert expected_resample_len(1, 8000) == 2

    expected_boundary_frames = {
        0: 0,
        1: 0,
        160: 0,
        161: 1,
        320: 1,
        321: 2,
        640: 3,
        641: 4,
        800: 4,
        801: 5,
        16000: 99,
        480000: 2999,
    }
    for length, exp_t in expected_boundary_frames.items():
        assert expected_mel_frames(length) == exp_t

    assert expected_m_pcm(1) == 1
    assert expected_m_pcm(640) == 1
    assert expected_m_pcm(641) == 2
    assert expected_m_pcm(16000) == 25
    assert expected_m_pcm(480000) == 750

    assert expected_m_mel(1) == 1
    assert expected_m_mel(4) == 1
    assert expected_m_mel(5) == 2
    assert expected_m_mel(99) == 25
    assert expected_m_mel(2999) == 750
    assert expected_m_mel(5000) == 750

    with pytest.raises(GoldenError, match="invalid resample dimensions"):
        expected_resample_len(0, 16000)
    with pytest.raises(GoldenError, match="num_samples_16k must be positive"):
        expected_m_pcm(0)
    with pytest.raises(GoldenError, match="mel_frames must be positive"):
        expected_m_mel(0)


def test_signal_synthesis_and_wav_encoding() -> None:
    for _slug, label in SIGNAL_SPECS:
        a = _synthesize_signal(label, 512, 16000, seed=77)
        b = _synthesize_signal(label, 512, 16000, seed=77)
        assert a.dtype == np.dtype(np.float32)
        assert a.shape == (512,)
        assert bool(np.isfinite(a).all())
        np.testing.assert_array_equal(a, b)

    dc = _synthesize_signal("dc_1.0", 64, 16000, seed=1)
    np.testing.assert_array_equal(dc, np.ones(64, dtype=np.float32))

    multi = _synthesize_multichannel_f64(256, 48000, 4, seed=42)
    assert multi.shape == (256, 4)
    assert not np.allclose(multi[:, 0], multi[:, 1])

    for codec, expected_fmt, expected_bits, channels, length in (
        ("pcm_u8", WAV_FORMAT_PCM, 8, 1, 127),
        ("pcm_s16le", WAV_FORMAT_PCM, 16, 2, 128),
        ("pcm_s24le", WAV_FORMAT_PCM, 24, 2, 128),
        ("pcm_s32le", WAV_FORMAT_PCM, 32, 2, 128),
        ("pcm_f32le", WAV_FORMAT_IEEE_FLOAT, 32, 4, 128),
    ):
        src = _synthesize_multichannel_f64(length, 48000, channels, seed=99)
        wav_bytes, mono = _quantize_pcm_and_encode_wav(src, 48000, codec)
        assert wav_bytes[:4] == b"RIFF"
        assert wav_bytes[8:12] == b"WAVE"
        audio_fmt, ch, sr, _br, align, bits = struct.unpack("<HHIIHH", wav_bytes[20:36])
        assert (audio_fmt, ch, sr, align, bits) == (
            expected_fmt,
            channels,
            48000,
            channels * (expected_bits // 8),
            expected_bits,
        )
        assert len(wav_bytes) % 2 == 0
        assert mono.shape == (length,)
        assert mono.dtype == np.dtype(np.float32)

    with pytest.raises(GoldenError, match="invalid synthesis parameters"):
        _synthesize_signal("chirp", 0, 16000, seed=1)
    with pytest.raises(GoldenError, match="unsupported audio signal"):
        _synthesize_signal("triangle", 64, 16000, seed=1)
    with pytest.raises(GoldenError, match="channels must be positive"):
        _synthesize_multichannel_f64(64, 16000, 0, seed=1)
    with pytest.raises(GoldenError, match="expected non-empty 2D"):
        _quantize_pcm_and_encode_wav(np.zeros((10,), dtype=np.float64), 16000, "pcm_s16le")
    with pytest.raises(GoldenError, match="unsupported WAV codec"):
        _quantize_pcm_and_encode_wav(np.zeros((10, 1), dtype=np.float64), 16000, "pcm_alaw")


def test_generate_audio_dsp_package_and_cli_headless(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ta, fake_ffmpeg = _install_audio_fakes(monkeypatch)
    pkg_dir = tmp_path / "audio_dsp"
    manifest = generate_audio_dsp_package(pkg_dir, seed=20260418)
    assert verify_package(pkg_dir) == manifest

    meta = manifest["metadata"]
    assert meta["torch_version"] == "2.15.0-fake"
    assert meta["torchaudio_version"] == "2.11.1-fake"
    assert meta["transformers_version"] == "5.27.1-fake"
    assert meta["ffmpeg_version"] == "ffmpeg version 8.0.1-fake"

    resample_ids = meta["resample_case_ids"].split(",")
    assert len(resample_ids) == len(EDGE_SAMPLE_RATES) * len(SIGNAL_SPECS) + 2
    for sr in EDGE_SAMPLE_RATES:
        assert f"resample_chirp_{sr}" in resample_ids
        assert meta[f"case.resample_chirp_{sr}.orig_sr"] == str(sr)

    mel_signal_ids = meta["mel_signal_case_ids"].split(",")
    mel_boundary_ids = meta["mel_boundary_case_ids"].split(",")
    assert len(mel_signal_ids) == len(SIGNAL_SPECS)
    assert len(mel_boundary_ids) == len(MEL_BOUNDARY_LENGTHS)
    assert (
        meta["case.mel_len_16000.mel_frames"],
        meta["case.mel_len_480000.mel_frames"],
        meta["case.mel_len_480000.m_pcm"],
        meta["case.mel_len_480000.m_mel"],
    ) == ("99", "2999", "750", "750")
    assert (
        meta["case.mel_len_640.m_pcm"],
        meta["case.mel_len_640.m_mel"],
        meta["case.mel_len_641.m_pcm"],
        meta["case.mel_len_641.m_mel"],
        meta["case.mel_len_801.m_pcm"],
        meta["case.mel_len_801.m_mel"],
    ) == ("1", "1", "2", "1", "2", "2")

    lossless_ids = meta["lossless_container_case_ids"].split(",")
    lossy_ids = meta["lossy_container_case_ids"].split(",")
    negative_ids = meta["negative_container_case_ids"].split(",")
    assert "wav_s16le_mono_16000" in lossless_ids
    assert "wav_s16le_4ch_48000" in lossless_ids
    assert "wav_s24le_stereo_48000" in lossless_ids
    assert "wav_f32le_stereo_44100" in lossless_ids
    assert "flac_s16_stereo_48000" in lossless_ids
    assert set(lossy_ids) == {
        "mp3_stereo_44100",
        "m4a_aac_stereo_48000",
        "adts_aac_stereo_48000",
        "ogg_vorbis_stereo_44100",
    }
    assert negative_ids == ["neg_ogg_opus_stereo_48000"]
    assert meta["case.neg_ogg_opus_stereo_48000.expected_error"] == "unsupported_audio_codec"

    with safe_open(str(pkg_dir / "mel.safetensors"), framework="numpy") as mel_reader:
        assert mel_reader.get_tensor("mel128.mel_len_161").shape == (1, MEL_NUM_BINS)
        assert mel_reader.get_tensor("mel128.mel_len_480000").shape == (2999, MEL_NUM_BINS)

    with safe_open(str(pkg_dir / "containers.safetensors"), framework="numpy") as ctr_reader:
        opus_bytes = ctr_reader.get_tensor("bytes.neg_ogg_opus_stereo_48000")
        assert opus_bytes.dtype == np.dtype(np.uint8)
        assert opus_bytes.size > 0
        assert "pcm16k.neg_ogg_opus_stereo_48000" not in set(ctr_reader.keys())
        assert ctr_reader.get_tensor("pcm16k.wav_s16le_mono_16000").shape == (8000,)

    assert len(fake_ta.functional.calls) == len(resample_ids) + len(lossless_ids) + len(lossy_ids)
    assert len(fake_ffmpeg.commands) > 0

    cli_dir = tmp_path / "audio_dsp_cli"
    assert run_cli(["generate-audio-dsp", "--output", str(cli_dir), "--seed", "77"]) == 0
    assert run_cli(["verify", str(cli_dir)]) == 0


def test_audio_oracle_guards_and_error_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_audio_fakes(monkeypatch)

    monkeypatch.setattr(audio_oracle_mod, "_TORCHAUDIO", None)
    with pytest.raises(GoldenError, match="missing: torchaudio"):
        _require_audio_hf_deps("generate-audio-dsp")

    _install_audio_fakes(monkeypatch)
    monkeypatch.setattr(audio_oracle_mod, "_TORCHAUDIO", _FakeTorchaudio(bad_length=True))
    with pytest.raises(GoldenError, match="resample length mismatch"):
        _resample_fp64_to_16k(np.ones(100, dtype=np.float32), 48000)

    bad_shape_fe: Any = _FakeGemma4AudioFeatureExtractor(bad_shape=True)
    with pytest.raises(GoldenError, match="shape mismatch"):
        _extract_mel128(bad_shape_fe, np.ones(320, dtype=np.float32))

    bad_mask_fe: Any = _FakeGemma4AudioFeatureExtractor(bad_mask=True)
    with pytest.raises(GoldenError, match="mask mismatch"):
        _extract_mel128(bad_mask_fe, np.ones(320, dtype=np.float32))

    ok_fe: Any = _FakeGemma4AudioFeatureExtractor()
    with pytest.raises(GoldenError, match="too short for AUDIO_MEL128"):
        _extract_mel128(ok_fe, np.ones(160, dtype=np.float32))

    _install_audio_fakes(monkeypatch, corrupt_flac=True)
    with pytest.raises(GoldenError, match="lossless roundtrip mismatch"):
        generate_audio_dsp_package(tmp_path / "bad_flac")

    monkeypatch.setattr(audio_oracle_mod, "_run_ffmpeg", lambda *_args, **_kwargs: b"\x00\x00\x00\x00")
    spec = _FfmpegFixtureSpec(
        case_id="bad_decode",
        container="flac",
        codec="flac",
        sample_rate=48000,
        channels=2,
        duration_samples=100,
        seed_offset=1,
        extension=".flac",
        encode_args=(),
    )
    with pytest.raises(GoldenError, match="unexpected decoded PCM length"):
        _decode_container_mono_via_ffmpeg(b"raw", spec, ffmpeg_bin="/usr/bin/ffmpeg")


def test_run_ffmpeg_subprocess_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing_bin = str(tmp_path / "no_ffmpeg")
    with pytest.raises(GoldenError, match="ffmpeg binary not found"):
        _run_ffmpeg(["-version"], ffmpeg_bin=missing_bin)

    fake_bin = tmp_path / "fake_ffmpeg"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=[str(fake_bin)],
            returncode=2,
            stdout=b"",
            stderr=b"encoder failed",
        ),
    )
    with pytest.raises(GoldenError, match="ffmpeg exited with code 2: encoder failed"):
        _run_ffmpeg(["-version"], ffmpeg_bin=str(fake_bin))

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            args=[str(fake_bin)],
            returncode=0,
            stdout=b"ffmpeg ok\n",
            stderr=b"",
        ),
    )
    assert _run_ffmpeg(["-version"], ffmpeg_bin=str(fake_bin)) == b"ffmpeg ok\n"
