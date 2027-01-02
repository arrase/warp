"""Tests for warp_bench.bench_suite."""

from __future__ import annotations

import json
import stat
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import warp_bench
from warp_bench import bench_suite
from warp_bench.bench_suite import (
    WARP_FILE_HEADER_STRUCT,
    WARP_MAGIC,
    WARP_SECTION_ENTRY_STRUCT,
    WARP_VERSION,
    ProbeEnvironment,
    gemm_ref_filename,
    l2_baseline_filename,
    main,
    parse_suites_filter,
    probe_environment,
    read_warp_model_id,
    reference_matches,
    run_audio_dsp_bench,
    run_image_dsp_bench,
    run_qwen4_tokenizer_bench,
    run_warp_bench,
)


def write_fake_warp(
    path: Path,
    meta_payload: bytes | None,
    *,
    section_name: str = "meta",
    extra_sections: Sequence[tuple[str, bytes]] = (),
) -> Path:
    sections: list[tuple[str, bytes]] = []
    if meta_payload is not None:
        sections.append((section_name, meta_payload))
    sections.extend(extra_sections)

    data_offset = 65536
    entries = bytearray()
    payloads = bytearray()
    for name, payload in sections:
        name_bytes = name.encode("utf-8").ljust(48, b"\x00")[:48]
        entries.extend(
            WARP_SECTION_ENTRY_STRUCT.pack(
                name_bytes,
                data_offset + len(payloads),
                len(payload),
                len(payload),
                4096,
                0,
                b"\x00" * 32,
                b"\x00" * 16,
            )
        )
        payloads.extend(payload)

    file_size = data_offset + len(payloads)
    header = WARP_FILE_HEADER_STRUCT.pack(
        WARP_MAGIC,
        WARP_VERSION,
        1,
        0,
        len(sections),
        0,
        file_size,
        b"\x00" * 32,
        b"\x00" * 56,
    )
    padding = b"\x00" * (data_offset - len(header) - len(entries))
    path.write_bytes(header + bytes(entries) + padding + bytes(payloads))
    return path


def make_bench_doc(
    *,
    schema_version: Any = 1,
    build_type: Any = "Release",
    gpu_slug: str = "rtx5060ti_16g",
    cuda_version: str = "13.1",
    driver_version: str = "595.112.07",
    model_id: str | None = "gemma4:12b-it-qat",
    throttled: Any = False,
    cases: Any = None,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "git_sha": "abc1234",
        "build_type": build_type,
        "cuda_version": cuda_version,
        "driver_version": driver_version,
        "gpu_name": "NVIDIA GeForce RTX 5060 Ti",
        "gpu_slug": gpu_slug,
        "sm_count": 36,
        "vram_usable_mib": 15200.0,
        "cpu_model": "Test CPU",
        "cpu_isa": "AVX2",
        "prober_roofline": None,
        "throttled": throttled,
        "clocks_event_reasons": 0x20 if throttled else 0,
        "model_id": model_id,
        "model_sha256": None,
        "cases": [{"id": "case_0"}] if cases is None else cases,
    }


def make_probe_stdout(
    *,
    gpu_slug: str = "rtx5060ti_16g",
    cuda_version: str = "13.1",
    driver_version: str = "595.112.07",
) -> str:
    return json.dumps(
        {
            "gpu_slug": gpu_slug,
            "cuda_version": cuda_version,
            "driver_version": driver_version,
        }
    )


def test_read_warp_model_id_valid_and_edge_cases(tmp_path: Path) -> None:
    good = write_fake_warp(tmp_path / "good.warp", b'{"schema_version":1,"model_id":"gemma4:12b-it-qat"}')
    assert read_warp_model_id(good) == "gemma4:12b-it-qat"

    no_meta = write_fake_warp(tmp_path / "no_meta.warp", b"tok", section_name="tokenizer")
    assert read_warp_model_id(no_meta) is None

    empty_id = write_fake_warp(tmp_path / "empty.warp", b'{"model_id":""}')
    assert read_warp_model_id(empty_id) is None

    non_dict = write_fake_warp(tmp_path / "list.warp", b"[]")
    assert read_warp_model_id(non_dict) is None

    zero_sections = write_fake_warp(tmp_path / "zero_sec.warp", None)
    with pytest.raises(ValueError, match=r"invalid \.warp v1 header"):
        read_warp_model_id(zero_sections)

    truncated = tmp_path / "trunc.warp"
    truncated.write_bytes(b"WARP")
    with pytest.raises(ValueError, match=r"truncated \.warp header"):
        read_warp_model_id(truncated)

    bad_magic = tmp_path / "bad_magic.warp"
    bad_magic.write_bytes(b"X" * WARP_FILE_HEADER_STRUCT.size)
    with pytest.raises(ValueError, match=r"invalid \.warp v1 header"):
        read_warp_model_id(bad_magic)

    short_file = tmp_path / "short_file.warp"
    short_file.write_bytes(
        WARP_FILE_HEADER_STRUCT.pack(WARP_MAGIC, WARP_VERSION, 1, 0, 1, 0, 65536, b"\x00" * 32, b"\x00" * 56)
    )
    with pytest.raises(ValueError, match=r"invalid \.warp file size"):
        read_warp_model_id(short_file)

    size_mismatch = tmp_path / "size_mismatch.warp"
    bad_hdr = WARP_FILE_HEADER_STRUCT.pack(WARP_MAGIC, WARP_VERSION, 1, 0, 1, 0, 65537, b"\x00" * 32, b"\x00" * 56)
    size_mismatch.write_bytes(bad_hdr + b"\x00" * (65536 - len(bad_hdr)))
    with pytest.raises(ValueError, match=r"invalid \.warp file size"):
        read_warp_model_id(size_mismatch)

    for label, offset, size in (
        ("huge_size", 65536, (1 << 63) + 16),
        ("over_cap", 65536, 65 * 1024 * 1024),
        ("zero_size", 65536, 0),
        ("before_header", 4096, 32),
        ("past_eof", 65536, 64),
    ):
        bad_meta = tmp_path / f"{label}.warp"
        header = WARP_FILE_HEADER_STRUCT.pack(WARP_MAGIC, WARP_VERSION, 1, 0, 1, 0, 65536, b"\x00" * 32, b"\x00" * 56)
        entry = WARP_SECTION_ENTRY_STRUCT.pack(
            b"meta".ljust(48, b"\x00"), offset, size, size, 4096, 0, b"\x00" * 32, b"\x00" * 16
        )
        bad_meta.write_bytes(header + entry + b"\x00" * (65536 - len(header) - len(entry)))
        with pytest.raises(ValueError, match="out of bounds"):
            read_warp_model_id(bad_meta)


def test_probe_environment_parses_and_validates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_ok(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[-2:] == ["--skip-benchmarks", "--json"]
        return subprocess.CompletedProcess(cmd, 0, stdout=make_probe_stdout(), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_ok)
    env = probe_environment(tmp_path)
    assert env == ProbeEnvironment("rtx5060ti_16g", "13.1", "595.112.07")

    def fake_fail(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="no GPU")

    monkeypatch.setattr(subprocess, "run", fake_fail)
    with pytest.raises(RuntimeError, match="warp-probe failed: no GPU"):
        probe_environment(tmp_path)

    def fake_non_obj(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_non_obj)
    with pytest.raises(ValueError, match="must be an object"):
        probe_environment(tmp_path)

    def fake_missing_key(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout='{"gpu_slug":"rtx5060ti_16g"}', stderr="")

    monkeypatch.setattr(subprocess, "run", fake_missing_key)
    with pytest.raises(ValueError, match="missing non-empty 'cuda_version'"):
        probe_environment(tmp_path)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, True),
        ({"gpu_slug": "rtx5090_32g"}, False),
        ({"cuda_version": "13.2"}, False),
        ({"driver_version": "596.00"}, False),
        ({"model_id": "other:model"}, False),
        ({"schema_version": 2}, False),
        ({"build_type": "Debug"}, False),
        ({"throttled": True}, False),
        ({"throttled": None}, False),
        ({"cases": []}, False),
    ],
)
def test_reference_matches_all_four_keys(
    tmp_path: Path,
    overrides: dict[str, Any],
    expected: bool,
) -> None:
    env = ProbeEnvironment("rtx5060ti_16g", "13.1", "595.112.07")
    ref_path = tmp_path / "l1_gemm_ref_gemma4_12b.json"
    ref_path.write_text(json.dumps(make_bench_doc(**overrides)), encoding="utf-8")

    assert reference_matches(ref_path, env, "gemma4:12b-it-qat") is expected
    assert reference_matches(ref_path, env, None) is False
    assert reference_matches(tmp_path / "missing.json", env, "gemma4:12b-it-qat") is False

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{bad", encoding="utf-8")
    assert reference_matches(corrupt, env, "gemma4:12b-it-qat") is False


def _resolve_fake_doc_model_id(cmd: list[str], level: str, suite: str, model: str | None) -> str | None:
    if level == "l2":
        return model
    if suite in ("prober", "vmm", "attn", "gdn", "moe_gpu", "moe_cpu", "qwen4_prims"):
        return None
    if "--file" in cmd:
        return read_warp_model_id(Path(cmd[cmd.index("--file") + 1]))
    return "gemma4:12b-it-qat"


def _make_fake_subprocess(
    *,
    throttled_suites: set[str] | None = None,
    diff_fail_suites: set[str] | None = None,
    bench_fail_suite: str | None = None,
    recorded_cmds: list[list[str]],
    env_doc: dict[str, str] | None = None,
    doc_overrides: dict[str, Any] | None = None,
) -> Any:
    throttled = throttled_suites or set()
    diff_fail = diff_fail_suites or set()
    overrides = doc_overrides or {}
    probe_fields = env_doc or {
        "gpu_slug": "rtx5060ti_16g",
        "cuda_version": "13.1",
        "driver_version": "595.112.07",
    }

    def _run_fake_dsp(cmd: list[str], suite_name: str) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[cmd.index("--output") + 1])
        gpu_slug = cmd[cmd.index("--gpu-slug") + 1]
        if bench_fail_suite == suite_name:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"{suite_name} boom")
        doc = make_bench_doc(
            gpu_slug=gpu_slug,
            cuda_version="cpu-only",
            driver_version="cpu-only",
            model_id=None,
            throttled=suite_name in throttled or out_path.stem in throttled,
            **overrides,
        )
        out_path.write_text(json.dumps(doc), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    dsp_bins = {
        "bench_image_dsp": "image_dsp",
        "bench_audio_dsp": "audio_dsp",
        "bench_qwen4_tokenizer": "qwen4_tokenizer",
    }

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        exe = Path(cmd[0]).name
        if exe == "warp-probe":
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(probe_fields), stderr="")
        if exe in dsp_bins:
            return _run_fake_dsp(cmd, dsp_bins[exe])
        if exe == "warp-bench":
            level = cmd[cmd.index("--level") + 1]
            model = cmd[cmd.index("--model") + 1] if level == "l2" else None
            out_path = Path(cmd[cmd.index("--output") + 1])
            suite = out_path.stem if level == "l2" else cmd[cmd.index("--suite") + 1]
            if suite == bench_fail_suite:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"{suite} boom")
            doc = make_bench_doc(
                gpu_slug=probe_fields["gpu_slug"],
                cuda_version=probe_fields["cuda_version"],
                driver_version=probe_fields["driver_version"],
                model_id=_resolve_fake_doc_model_id(cmd, level, suite, model),
                throttled=suite in throttled or out_path.stem in throttled,
                **overrides,
            )
            out_path.write_text(json.dumps(doc), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if len(cmd) >= 2 and Path(cmd[1]).name == "bench_diff.py":
            baseline_name = Path(cmd[-2]).name
            suite = baseline_name.removeprefix("l1_").removesuffix(".json")
            if suite in diff_fail:
                return subprocess.CompletedProcess(cmd, 1, stdout="Result: FAIL\n", stderr="diff err\n")
            return subprocess.CompletedProcess(cmd, 0, stdout="Result: PASS\n", stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    return fake_run


def test_check_skips_matching_gemm_ref_and_checks_baselines(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    reference_dir = benchmarks_dir / "reference" / "rtx5060ti_16g"
    baselines_dir.mkdir(parents=True)
    reference_dir.mkdir(parents=True)
    (baselines_dir / "l1_prober.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_vmm.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_attn.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_gdn.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_moe_gpu.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_moe_cpu.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_qwen4_prims.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_image_dsp.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_audio_dsp.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_qwen4_tokenizer.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_io.json").write_text(json.dumps(make_bench_doc()), encoding="utf-8")
    (baselines_dir / "l1_gemm_int4.json").write_text(json.dumps(make_bench_doc()), encoding="utf-8")
    (reference_dir / "l1_gemm_ref_gemma4_12b.json").write_text(json.dumps(make_bench_doc()), encoding="utf-8")
    warp_file = write_fake_warp(tmp_path / "model.warp", b'{"model_id":"gemma4:12b-it-qat"}')

    recorded: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded))

    rc = main(
        [
            "check",
            "--warp-file",
            str(warp_file),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )

    out = capsys.readouterr().out
    assert rc == 0
    assert "SKIP l1_gemm_ref" in out
    assert "RUN l1_image_dsp" in out
    assert "RUN l1_audio_dsp" in out
    bench_cmds = [cmd for cmd in recorded if Path(cmd[0]).name == "warp-bench"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in bench_cmds] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_int4",
    ]
    dsp_cmds = [cmd for cmd in recorded if Path(cmd[0]).name == "bench_image_dsp"]
    assert len(dsp_cmds) == 1
    assert dsp_cmds[0][dsp_cmds[0].index("--gpu-slug") + 1] == "rtx5060ti_16g"
    audio_dsp_cmds = [cmd for cmd in recorded if Path(cmd[0]).name == "bench_audio_dsp"]
    assert len(audio_dsp_cmds) == 1
    assert audio_dsp_cmds[0][audio_dsp_cmds[0].index("--gpu-slug") + 1] == "rtx5060ti_16g"
    int4_cmd = bench_cmds[-1]
    assert int4_cmd[int4_cmd.index("--reference") + 1] == str(reference_dir / "l1_gemm_ref_gemma4_12b.json")


def test_check_reruns_gemm_ref_when_driver_changes_and_warns_if_throttled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    reference_dir = benchmarks_dir / "reference" / "rtx5060ti_16g"
    baselines_dir.mkdir(parents=True)
    reference_dir.mkdir(parents=True)
    (baselines_dir / "l1_prober.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_vmm.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_attn.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_gdn.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_moe_gpu.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_moe_cpu.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_qwen4_prims.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_image_dsp.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_audio_dsp.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_qwen4_tokenizer.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_io.json").write_text(json.dumps(make_bench_doc()), encoding="utf-8")
    (baselines_dir / "l1_gemm_int4.json").write_text(json.dumps(make_bench_doc()), encoding="utf-8")
    (reference_dir / "l1_gemm_ref_gemma4_12b.json").write_text(
        json.dumps(make_bench_doc(driver_version="590.00")), encoding="utf-8"
    )
    warp_file = write_fake_warp(tmp_path / "model.warp", b'{"model_id":"gemma4:12b-it-qat"}')

    recorded: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_subprocess(throttled_suites={"gemm_ref"}, recorded_cmds=recorded),
    )

    rc = main(
        [
            "check",
            "--warp-file",
            str(warp_file),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )

    captured = capsys.readouterr()
    assert rc == 0
    assert "RUN l1_gemm_ref" in captured.out
    assert "uv run --project tools bench-suite update --warp-file" in captured.out
    assert "WARNING: l1_gemm_ref reported throttled=True" in captured.err
    bench_cmds = [cmd for cmd in recorded if Path(cmd[0]).name == "warp-bench"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in bench_cmds] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_ref",
        "gemm_int4",
    ]
    fresh_ref = bench_cmds[8][bench_cmds[8].index("--output") + 1]
    int4_cmd = bench_cmds[-1]
    assert int4_cmd[int4_cmd.index("--reference") + 1] == fresh_ref
    assert fresh_ref != str(reference_dir / "l1_gemm_ref_gemma4_12b.json")


@pytest.mark.parametrize("ref_state", ["missing", "corrupt"])
def test_check_passes_fresh_tmp_reference_when_reference_missing_or_corrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ref_state: str,
) -> None:
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    reference_dir = benchmarks_dir / "reference" / "rtx5060ti_16g"
    baselines_dir.mkdir(parents=True)
    (baselines_dir / "l1_prober.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_vmm.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_attn.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_gdn.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_moe_gpu.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_moe_cpu.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_qwen4_prims.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_image_dsp.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_audio_dsp.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_qwen4_tokenizer.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_io.json").write_text(json.dumps(make_bench_doc()), encoding="utf-8")
    (baselines_dir / "l1_gemm_int4.json").write_text(json.dumps(make_bench_doc()), encoding="utf-8")
    if ref_state == "corrupt":
        reference_dir.mkdir(parents=True)
        (reference_dir / "l1_gemm_ref_gemma4_12b.json").write_text("{corrupt", encoding="utf-8")
    warp_file = write_fake_warp(tmp_path / "model.warp", b'{"model_id":"gemma4:12b-it-qat"}')

    recorded: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded))

    rc = main(
        [
            "check",
            "--warp-file",
            str(warp_file),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc == 0
    bench_cmds = [cmd for cmd in recorded if Path(cmd[0]).name == "warp-bench"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in bench_cmds] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_ref",
        "gemm_int4",
    ]
    fresh_ref = bench_cmds[8][bench_cmds[8].index("--output") + 1]
    assert bench_cmds[-1][bench_cmds[-1].index("--reference") + 1] == fresh_ref
    assert fresh_ref != str(reference_dir / "l1_gemm_ref_gemma4_12b.json")


def test_check_fails_on_missing_baseline_or_diff_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmarks_dir = tmp_path / "benchmarks"
    recorded: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded))

    rc_missing = main(["check", "--build", str(tmp_path / "build"), "--benchmarks-dir", str(benchmarks_dir)])
    assert rc_missing == 1
    assert "missing baseline" in capsys.readouterr().err

    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    baselines_dir.mkdir(parents=True)
    independent_files = (
        "l1_prober.json",
        "l1_vmm.json",
        "l1_attn.json",
        "l1_gdn.json",
        "l1_moe_gpu.json",
        "l1_moe_cpu.json",
        "l1_qwen4_prims.json",
        "l1_image_dsp.json",
        "l1_audio_dsp.json",
        "l1_qwen4_tokenizer.json",
    )
    for filename in independent_files:
        rc_missing_file = main(["check", "--build", str(tmp_path / "build"), "--benchmarks-dir", str(benchmarks_dir)])
        assert rc_missing_file == 1
        assert filename in capsys.readouterr().err
        (baselines_dir / filename).write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")

    for failing_suite in (
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "image_dsp",
        "audio_dsp",
        "qwen4_tokenizer",
    ):
        monkeypatch.setattr(
            subprocess,
            "run",
            _make_fake_subprocess(diff_fail_suites={failing_suite}, recorded_cmds=recorded),
        )
        rc_diff = main(["check", "--build", str(tmp_path / "build"), "--benchmarks-dir", str(benchmarks_dir)])
        captured = capsys.readouterr()
        assert rc_diff == 1
        assert "Result: FAIL" in captured.out
        assert "diff err" in captured.err


def test_update_writes_all_jsons_and_skips_matching_reference_on_second_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmarks_dir = tmp_path / "benchmarks"
    warp_file = write_fake_warp(tmp_path / "model.warp", b'{"model_id":"gemma4:12b-it-qat"}')

    recorded_first: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_first))
    rc1 = main(
        [
            "update",
            "--warp-file",
            str(warp_file),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc1 == 0
    written_files = [
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_prober.json",
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_vmm.json",
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_attn.json",
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_gdn.json",
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_moe_gpu.json",
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_moe_cpu.json",
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_qwen4_prims.json",
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_image_dsp.json",
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_audio_dsp.json",
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_qwen4_tokenizer.json",
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_io.json",
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_gemm_int4.json",
        benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l2_gemma4_12b.json",
        benchmarks_dir / "reference" / "rtx5060ti_16g" / "l1_gemm_ref_gemma4_12b.json",
    ]
    for path in written_files:
        assert path.is_file()
        assert stat.S_IMODE(path.stat().st_mode) == 0o644
    ref_file = written_files[-1]
    first_cmds = [cmd for cmd in recorded_first if Path(cmd[0]).name == "warp-bench"]
    l1_first_cmds = [cmd for cmd in first_cmds if cmd[cmd.index("--level") + 1] == "l1"]
    l2_first_cmds = [cmd for cmd in first_cmds if cmd[cmd.index("--level") + 1] == "l2"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in l1_first_cmds] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_ref",
        "gemm_int4",
    ]
    assert len(l2_first_cmds) == 1
    assert l2_first_cmds[0][l2_first_cmds[0].index("--model") + 1] == "gemma4:12b-it-qat"
    assert l2_first_cmds[0][l2_first_cmds[0].index("--file") + 1] == str(warp_file)
    # First run passes the freshly staged tmp l1_gemm_ref_gemma4_12b.json output directly into gemm_int4.
    staged_ref_out = l1_first_cmds[8][l1_first_cmds[8].index("--output") + 1]
    assert l1_first_cmds[9][l1_first_cmds[9].index("--reference") + 1] == staged_ref_out

    recorded_second: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_second))
    rc2 = main(
        [
            "update",
            "--warp-file",
            str(warp_file),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc2 == 0
    assert "SKIP l1_gemm_ref" in capsys.readouterr().out
    second_cmds = [cmd for cmd in recorded_second if Path(cmd[0]).name == "warp-bench"]
    l1_second_cmds = [cmd for cmd in second_cmds if cmd[cmd.index("--level") + 1] == "l1"]
    l2_second_cmds = [cmd for cmd in second_cmds if cmd[cmd.index("--level") + 1] == "l2"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in l1_second_cmds] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_int4",
    ]
    assert l1_second_cmds[8][l1_second_cmds[8].index("--reference") + 1] == str(ref_file)
    assert len(l2_second_cmds) == 1


@pytest.mark.parametrize(
    "throttled_suite",
    [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "image_dsp",
        "audio_dsp",
        "qwen4_tokenizer",
        "io",
        "gemm_ref",
        "gemm_int4",
        "l2_gemma4_12b",
    ],
)
def test_update_refuses_to_write_any_json_when_throttled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    throttled_suite: str,
) -> None:
    benchmarks_dir = tmp_path / "benchmarks"
    warp_file = write_fake_warp(tmp_path / "model.warp", b'{"model_id":"gemma4:12b-it-qat"}')

    recorded: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_subprocess(throttled_suites={throttled_suite}, recorded_cmds=recorded),
    )

    rc = main(
        [
            "update",
            "--warp-file",
            str(warp_file),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )

    assert rc == 1
    assert "refusing to update benchmarks" in capsys.readouterr().err
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_prober.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_vmm.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_attn.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_gdn.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_moe_gpu.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_moe_cpu.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_qwen4_prims.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_image_dsp.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_audio_dsp.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_qwen4_tokenizer.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_io.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_gemm_int4.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l2_gemma4_12b.json").exists()
    assert not (benchmarks_dir / "reference" / "rtx5060ti_16g" / "l1_gemm_ref_gemma4_12b.json").exists()


def test_main_handles_warp_bench_error_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    recorded: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_subprocess(bench_fail_suite="prober", recorded_cmds=recorded),
    )

    rc = main(["update", "--build", str(tmp_path / "build"), "--benchmarks-dir", str(tmp_path / "benchmarks")])
    assert rc == 1
    assert "warp-bench (prober) failed: prober boom" in capsys.readouterr().err
    assert bench_suite.BENCH_DIFF_SCRIPT.name == "bench_diff.py"


@pytest.mark.parametrize(
    ("doc_overrides", "expected_err"),
    [
        ({"build_type": "Debug"}, "build_type='Debug'"),
        ({"schema_version": 2}, "bench_result.v1.json"),
        ({"cases": []}, "emitted no benchmark cases"),
    ],
)
def test_update_refuses_invalid_or_debug_docs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    doc_overrides: dict[str, Any],
    expected_err: str,
) -> None:
    benchmarks_dir = tmp_path / "benchmarks"
    recorded: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_subprocess(recorded_cmds=recorded, doc_overrides=doc_overrides),
    )

    rc = main(["update", "--build", str(tmp_path / "build"), "--benchmarks-dir", str(benchmarks_dir)])
    assert rc == 1
    assert expected_err in capsys.readouterr().err
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_prober.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_vmm.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_attn.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_gdn.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_moe_gpu.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_moe_cpu.json").exists()
    assert not (benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_qwen4_prims.json").exists()


def test_check_resolves_dot_build_dir_and_warns_on_debug_reference_and_missing_io_hint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    baselines_dir.mkdir(parents=True)
    (baselines_dir / "l1_prober.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_vmm.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_attn.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_gdn.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_moe_gpu.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_moe_cpu.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_qwen4_prims.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_image_dsp.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_audio_dsp.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_qwen4_tokenizer.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    warp_file = write_fake_warp(tmp_path / "model.warp", b'{"model_id":"gemma4:12b-it-qat"}')

    recorded: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_subprocess(recorded_cmds=recorded, doc_overrides={"build_type": "Debug"}),
    )

    rc = main(
        [
            "check",
            "--warp-file",
            str(warp_file),
            "--build",
            ".",
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert Path(recorded[0][0]) == tmp_path / "warp-probe"
    assert "uv run --project tools bench-suite update --warp-file" in captured.err
    assert "WARNING: l1_gemm_ref reported build_type='Debug'" in captured.err


def test_run_warp_bench_l2_cli_and_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    warp_file = write_fake_warp(tmp_path / "gemma4.warp", b'{"model_id":"gemma4:12b-it-qat"}')
    out_path = tmp_path / "l2.json"
    recorded: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded))

    doc = run_warp_bench(
        tmp_path / "build",
        "engine",
        out_path,
        warp_file,
        level="l2",
        model_id="gemma4:12b-it-qat",
    )
    assert doc["model_id"] == "gemma4:12b-it-qat"
    assert recorded == [
        [
            str((tmp_path / "build").resolve() / "warp-bench"),
            "--level",
            "l2",
            "--model",
            "gemma4:12b-it-qat",
            "--file",
            str(warp_file),
            "--output",
            str(out_path),
        ]
    ]

    with pytest.raises(ValueError, match="requires both model_id and warp_file"):
        run_warp_bench(tmp_path / "build", "engine", out_path, warp_file, level="l2", model_id=None)
    with pytest.raises(ValueError, match="requires both model_id and warp_file"):
        run_warp_bench(tmp_path / "build", "engine", out_path, None, level="l2", model_id="gemma4:12b-it-qat")
    with pytest.raises(ValueError, match="unsupported benchmark level"):
        run_warp_bench(tmp_path / "build", "engine", out_path, warp_file, level="l3")
    with pytest.raises(ValueError, match="unsupported L2 --model-id"):
        l2_baseline_filename("unknown:model")

    called_on_invalid = len(recorded)
    for bad_suite in ("--self-test", "-x", "prober --help", ""):
        with pytest.raises(ValueError, match="invalid suite"):
            run_warp_bench(tmp_path / "build", bad_suite, out_path)
    for bad_model in ("--file", "-m", "gemma4 12b", "gemma4;id", ""):
        with pytest.raises(ValueError, match="invalid model_id"):
            run_warp_bench(tmp_path / "build", "engine", out_path, warp_file, level="l2", model_id=bad_model)
    assert len(recorded) == called_on_invalid

    monkeypatch.chdir(tmp_path)
    dash_warp = write_fake_warp(tmp_path / "-evil.warp", b'{"model_id":"gemma4:12b-it-qat"}')
    run_warp_bench(tmp_path / "build", "io", out_path, Path("-evil.warp"))
    passed_file = recorded[-1][recorded[-1].index("--file") + 1]
    assert passed_file == str(dash_warp.resolve())
    assert not passed_file.startswith("-")


def test_check_runs_l2_when_baseline_present_and_respects_skip_l2(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    reference_dir = benchmarks_dir / "reference" / "rtx5060ti_16g"
    baselines_dir.mkdir(parents=True)
    reference_dir.mkdir(parents=True)
    (baselines_dir / "l1_prober.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_vmm.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_attn.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_gdn.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_moe_gpu.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_moe_cpu.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_qwen4_prims.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_image_dsp.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_audio_dsp.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_qwen4_tokenizer.json").write_text(json.dumps(make_bench_doc(model_id=None)), encoding="utf-8")
    (baselines_dir / "l1_io.json").write_text(json.dumps(make_bench_doc()), encoding="utf-8")
    (baselines_dir / "l1_gemm_int4.json").write_text(json.dumps(make_bench_doc()), encoding="utf-8")
    (baselines_dir / "l2_gemma4_12b.json").write_text(json.dumps(make_bench_doc()), encoding="utf-8")
    (reference_dir / "l1_gemm_ref_gemma4_12b.json").write_text(json.dumps(make_bench_doc()), encoding="utf-8")
    warp_file = write_fake_warp(tmp_path / "model.warp", b'{"model_id":"gemma4:12b-it-qat"}')

    recorded: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded))
    rc_ok = main(
        [
            "check",
            "--warp-file",
            str(warp_file),
            "--model-id",
            "gemma4:12b-it-qat",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_ok == 0
    assert "RUN l2_gemma4_12b" in capsys.readouterr().out
    l2_cmds = [cmd for cmd in recorded if Path(cmd[0]).name == "warp-bench" and "--model" in cmd]
    assert len(l2_cmds) == 1
    assert l2_cmds[0][l2_cmds[0].index("--level") + 1] == "l2"
    assert l2_cmds[0][l2_cmds[0].index("--model") + 1] == "gemma4:12b-it-qat"

    # Diff failure on L2 fails check with exit code 1.
    recorded_fail: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_subprocess(diff_fail_suites={"l2_gemma4_12b"}, recorded_cmds=recorded_fail),
    )
    rc_fail = main(
        [
            "check",
            "--warp-file",
            str(warp_file),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_fail == 1

    # --skip-l2 suppresses L2 execution on both check and update.
    recorded_skip: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_skip))
    rc_skip = main(
        [
            "check",
            "--warp-file",
            str(warp_file),
            "--skip-l2",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_skip == 0
    assert not [cmd for cmd in recorded_skip if Path(cmd[0]).name == "warp-bench" and "--model" in cmd]

    skip_update_dir = tmp_path / "benchmarks_skip_l2"
    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(warp_file),
            "--skip-l2",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(skip_update_dir),
        ]
    )
    assert rc_upd == 0
    assert (skip_update_dir / "baselines" / "rtx5060ti_16g" / "l1_gemm_int4.json").is_file()
    assert not (skip_update_dir / "baselines" / "rtx5060ti_16g" / "l2_gemma4_12b.json").exists()
    assert not [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench" and "--model" in cmd]


def test_bench_suite_optional_l3_check_update_and_skip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert bench_suite.l3_baseline_filename("gemma4:12b-it-qat") == "l3_gemma4_12b.json"
    with pytest.raises(ValueError, match="unsupported L3 --model-id"):
        bench_suite.l3_baseline_filename("unknown:model")

    warp_file = write_fake_warp(tmp_path / "model.warp", b'{"model_id":"gemma4:12b-it-qat"}')
    warp_bin = tmp_path / "warp"
    warp_bin.write_bytes(b"")
    benchmarks_dir = tmp_path / "benchmarks"
    recorded: list[list[str]] = []
    base_fake = _make_fake_subprocess(recorded_cmds=recorded)

    def fake_with_l3(cmd: list[str], **kwargs: Any) -> Any:
        if len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py":
            recorded.append(cmd)
            out_path = Path(cmd[cmd.index("--output") + 1])
            out_path.write_text(json.dumps(make_bench_doc(model_id="gemma4:12b-it-qat")), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return base_fake(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_with_l3)
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(warp_file),
            "--warp-bin",
            str(warp_bin),
            "--l3-port",
            "19090",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    l3_file = benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l3_gemma4_12b.json"
    assert l3_file.is_file()
    serve_cmds = [cmd for cmd in recorded if len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py"]
    assert len(serve_cmds) == 1
    assert serve_cmds[0][serve_cmds[0].index("--port") + 1] == "19090"
    assert "--server-arg=--disable-prefix-cache" in serve_cmds[0]
    assert "--server-arg=--speculative" in serve_cmds[0]
    assert "--server-arg=disabled" in serve_cmds[0]

    recorded_chk: list[list[str]] = []
    base_chk = _make_fake_subprocess(recorded_cmds=recorded_chk)

    def fake_chk(cmd: list[str], **kwargs: Any) -> Any:
        if len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py":
            recorded_chk.append(cmd)
            out_path = Path(cmd[cmd.index("--output") + 1])
            out_path.write_text(json.dumps(make_bench_doc(model_id="gemma4:12b-it-qat")), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return base_chk(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_chk)
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(warp_file),
            "--l3-url",
            "http://127.0.0.1:19090",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    assert "RUN l3_gemma4_12b" in capsys.readouterr().out
    assert any(len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py" for cmd in recorded_chk)

    recorded_skip: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_skip))
    rc_skip = main(
        [
            "check",
            "--warp-file",
            str(warp_file),
            "--l3-url",
            "http://127.0.0.1:19090",
            "--skip-l3",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_skip == 0
    assert not any(len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py" for cmd in recorded_skip)


def test_gemm_ref_filename_registry_fallback_and_validation() -> None:
    assert warp_bench.gemm_ref_filename is gemm_ref_filename
    assert gemm_ref_filename("gemma4:12b-it-qat") == "l1_gemm_ref_gemma4_12b.json"
    assert gemm_ref_filename("gemma4:26b-a4b-it-qat") == "l1_gemm_ref_gemma4_26b.json"
    assert gemm_ref_filename("pplx-decider:4b") == "l1_gemm_ref_pplx_decider_4b.json"
    assert gemm_ref_filename("qwen4:35b-a3b") == "l1_gemm_ref_qwen4_35b_a3b.json"
    assert gemm_ref_filename("My.Model/v2") == "l1_gemm_ref_my_model_v2.json"

    for bad_id in ("", "   ", "---", "///"):
        with pytest.raises(ValueError, match="invalid model_id"):
            gemm_ref_filename(bad_id)

    assert l2_baseline_filename("gemma4:12b-it-qat") == "l2_gemma4_12b.json"
    assert l2_baseline_filename("gemma4:26b-a4b-it-qat") == "l2_gemma4_26b.json"
    assert l2_baseline_filename("pplx-decider:4b") == "l2_pplx_decider_4b.json"
    assert l2_baseline_filename("qwen4:35b-a3b") == "l2_qwen4_35b_a3b.json"
    assert bench_suite.l3_baseline_filename("gemma4:12b-it-qat") == "l3_gemma4_12b.json"
    assert bench_suite.l3_baseline_filename("gemma4:26b-a4b-it-qat") == "l3_gemma4_26b.json"
    assert bench_suite.l3_baseline_filename("pplx-decider:4b") == "l3_pplx_decider_4b.json"
    assert bench_suite.l3_baseline_filename("qwen4:35b-a3b") == "l3_qwen4_35b_a3b.json"
    with pytest.raises(ValueError, match="unsupported L2 --model-id"):
        l2_baseline_filename("unknown:model")
    with pytest.raises(ValueError, match="unsupported L3 --model-id"):
        bench_suite.l3_baseline_filename("unknown:model")


def test_single_pplx_warp_file_update_check_and_missing_baseline_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmarks_dir = tmp_path / "benchmarks"
    pplx_warp = write_fake_warp(tmp_path / "pplx.warp", b'{"model_id":"pplx-decider:4b"}')

    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(pplx_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0

    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    reference_dir = benchmarks_dir / "reference" / "rtx5060ti_16g"
    assert (baselines_dir / "l1_prober.json").is_file()
    assert (baselines_dir / "l1_vmm.json").is_file()
    assert (baselines_dir / "l1_attn.json").is_file()
    assert (baselines_dir / "l1_gdn.json").is_file()
    assert (baselines_dir / "l1_moe_gpu.json").is_file()
    assert (baselines_dir / "l1_moe_cpu.json").is_file()
    assert (baselines_dir / "l1_qwen4_prims.json").is_file()
    assert (baselines_dir / "l1_image_dsp.json").is_file()
    assert (baselines_dir / "l1_audio_dsp.json").is_file()
    assert (baselines_dir / "l1_qwen4_tokenizer.json").is_file()
    assert (baselines_dir / "l1_io.json").is_file()
    assert (baselines_dir / "l1_gemm_sm120a.json").is_file()
    assert (baselines_dir / "l2_pplx_decider_4b.json").is_file()
    assert (reference_dir / "l1_gemm_ref_pplx_decider_4b.json").is_file()
    assert not (baselines_dir / "l1_gemm_int4.json").exists()
    assert not (baselines_dir / "l1_vision.json").exists()
    assert not (baselines_dir / "l2_gemma4_12b.json").exists()

    upd_cmds = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    l1_upd_cmds = [cmd for cmd in upd_cmds if cmd[cmd.index("--level") + 1] == "l1"]
    l2_upd_cmds = [cmd for cmd in upd_cmds if cmd[cmd.index("--level") + 1] == "l2"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in l1_upd_cmds] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_ref",
        "gemm_sm120a",
    ]
    assert len(l2_upd_cmds) == 1
    assert l2_upd_cmds[0][l2_upd_cmds[0].index("--model") + 1] == "pplx-decider:4b"

    # Check skips matching per-model reference and verifies l1_gemm_sm120a + l2_pplx_decider_4b.
    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(pplx_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    chk_out = capsys.readouterr().out
    assert "SKIP l1_gemm_ref" in chk_out
    assert "RUN l2_pplx_decider_4b" in chk_out
    chk_cmds = [cmd for cmd in recorded_chk if Path(cmd[0]).name == "warp-bench"]
    l1_chk_cmds = [cmd for cmd in chk_cmds if cmd[cmd.index("--level") + 1] == "l1"]
    l2_chk_cmds = [cmd for cmd in chk_cmds if cmd[cmd.index("--level") + 1] == "l2"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in l1_chk_cmds] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_sm120a",
    ]
    assert l1_chk_cmds[-1][l1_chk_cmds[-1].index("--reference") + 1] == str(
        reference_dir / "l1_gemm_ref_pplx_decider_4b.json"
    )
    assert len(l2_chk_cmds) == 1
    assert l2_chk_cmds[0][l2_chk_cmds[0].index("--model") + 1] == "pplx-decider:4b"

    # Removing l1_gemm_sm120a.json must fail loudly in check (never silently skip).
    (baselines_dir / "l1_gemm_sm120a.json").unlink()
    rc_missing = main(
        [
            "check",
            "--warp-file",
            str(pplx_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_missing == 1
    assert "missing baseline" in capsys.readouterr().err


def test_multi_model_update_check_and_atomic_throttle_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gemma4_warp = write_fake_warp(tmp_path / "gemma4.warp", b'{"model_id":"gemma4:12b-it-qat"}')
    pplx_warp = write_fake_warp(tmp_path / "pplx.warp", b'{"model_id":"pplx-decider:4b"}')

    # 1. Atomic throttle rejection: if the second model's gemm_ref, gemm_sm120a, or l2 throttles,
    #    ZERO files from ANY suite or model may be written.
    for late_throttled in ("l1_gemm_ref_pplx_decider_4b", "gemm_sm120a", "l2_pplx_decider_4b"):
        throttled_dir = tmp_path / f"throttled_{late_throttled}"
        recorded_th: list[list[str]] = []
        monkeypatch.setattr(
            subprocess,
            "run",
            _make_fake_subprocess(throttled_suites={late_throttled}, recorded_cmds=recorded_th),
        )
        rc_th = main(
            [
                "update",
                "--warp-file",
                str(gemma4_warp),
                "--warp-file",
                str(pplx_warp),
                "--build",
                str(tmp_path / "build"),
                "--benchmarks-dir",
                str(throttled_dir),
            ]
        )
        assert rc_th == 1
        assert "refusing to update benchmarks" in capsys.readouterr().err
        assert not throttled_dir.exists()

    # 2. Clean multi-model update writes all baselines + both per-model reference JSONs, running io once.
    benchmarks_dir = tmp_path / "benchmarks"
    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(gemma4_warp),
            "--warp-file",
            str(pplx_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0

    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    reference_dir = benchmarks_dir / "reference" / "rtx5060ti_16g"
    expected_files = [
        baselines_dir / "l1_prober.json",
        baselines_dir / "l1_vmm.json",
        baselines_dir / "l1_attn.json",
        baselines_dir / "l1_gdn.json",
        baselines_dir / "l1_moe_gpu.json",
        baselines_dir / "l1_moe_cpu.json",
        baselines_dir / "l1_qwen4_prims.json",
        baselines_dir / "l1_image_dsp.json",
        baselines_dir / "l1_audio_dsp.json",
        baselines_dir / "l1_qwen4_tokenizer.json",
        baselines_dir / "l1_io.json",
        baselines_dir / "l1_gemm_int4.json",
        baselines_dir / "l1_gemm_sm120a.json",
        baselines_dir / "l2_gemma4_12b.json",
        baselines_dir / "l2_pplx_decider_4b.json",
        reference_dir / "l1_gemm_ref_gemma4_12b.json",
        reference_dir / "l1_gemm_ref_pplx_decider_4b.json",
    ]
    for path in expected_files:
        assert path.is_file(), f"expected {path} to be written"

    upd_bench = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    l1_upd = [cmd for cmd in upd_bench if cmd[cmd.index("--level") + 1] == "l1"]
    l2_upd = [cmd for cmd in upd_bench if cmd[cmd.index("--level") + 1] == "l2"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in l1_upd] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_ref",
        "gemm_int4",
        "gemm_ref",
        "gemm_sm120a",
    ]
    assert l1_upd[7][l1_upd[7].index("--file") + 1] == str(gemma4_warp)
    assert l1_upd[8][l1_upd[8].index("--file") + 1] == str(gemma4_warp)
    assert l1_upd[10][l1_upd[10].index("--file") + 1] == str(pplx_warp)
    assert [cmd[cmd.index("--model") + 1] for cmd in l2_upd] == ["gemma4:12b-it-qat", "pplx-decider:4b"]

    # 3. Second check skips BOTH matching references, runs io once, checks both GEMM suites + both L2s.
    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(gemma4_warp),
            "--warp-file",
            str(pplx_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    out = capsys.readouterr().out
    assert rc_chk == 0
    assert out.count("SKIP l1_gemm_ref") == 2
    chk_bench = [cmd for cmd in recorded_chk if Path(cmd[0]).name == "warp-bench"]
    l1_chk = [cmd for cmd in chk_bench if cmd[cmd.index("--level") + 1] == "l1"]
    l2_chk = [cmd for cmd in chk_bench if cmd[cmd.index("--level") + 1] == "l2"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in l1_chk] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_int4",
        "gemm_sm120a",
    ]
    assert l1_chk[8][l1_chk[8].index("--reference") + 1] == str(reference_dir / "l1_gemm_ref_gemma4_12b.json")
    assert l1_chk[9][l1_chk[9].index("--reference") + 1] == str(reference_dir / "l1_gemm_ref_pplx_decider_4b.json")
    assert [cmd[cmd.index("--model") + 1] for cmd in l2_chk] == ["gemma4:12b-it-qat", "pplx-decider:4b"]


def test_suites_filtering_and_error_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert parse_suites_filter(None) is None
    assert parse_suites_filter("gemm_ref,gemm_sm120a") == {"gemm_ref", "gemm_sm120a"}
    assert parse_suites_filter("attn,gdn,moe_gpu,moe_cpu") == {"attn", "gdn", "moe_gpu", "moe_cpu"}
    with pytest.raises(ValueError, match="non-empty comma-separated"):
        parse_suites_filter("")
    with pytest.raises(ValueError, match="non-empty comma-separated"):
        parse_suites_filter("gemm_ref,")
    with pytest.raises(ValueError, match="unsupported --suites"):
        parse_suites_filter("gemm_ref,bogus")

    gemma4_warp = write_fake_warp(tmp_path / "gemma4.warp", b'{"model_id":"gemma4:12b-it-qat"}')
    pplx_warp = write_fake_warp(tmp_path / "pplx.warp", b'{"model_id":"pplx-decider:4b"}')
    benchmarks_dir = tmp_path / "benchmarks"

    # --suites gemm_ref generates ONLY l1_gemm_ref_pplx_decider_4b.json without running gemm_sm120a or L1 baselines.
    recorded_ref: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_ref))
    rc_ref = main(
        [
            "update",
            "--warp-file",
            str(pplx_warp),
            "--suites",
            "gemm_ref",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_ref == 0
    ref_file = benchmarks_dir / "reference" / "rtx5060ti_16g" / "l1_gemm_ref_pplx_decider_4b.json"
    assert ref_file.is_file()
    assert not (benchmarks_dir / "baselines").exists()
    bench_cmds = [cmd for cmd in recorded_ref if Path(cmd[0]).name == "warp-bench"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in bench_cmds] == ["gemm_ref"]

    # --suites gemm_sm120a with both warp files runs ONLY pplx's gemm_sm120a (reusing matching reference).
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    baselines_dir.mkdir(parents=True)
    (baselines_dir / "l1_gemm_sm120a.json").write_text(
        json.dumps(make_bench_doc(model_id="pplx-decider:4b")), encoding="utf-8"
    )
    recorded_sm: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_sm))
    rc_sm = main(
        [
            "check",
            "--warp-file",
            str(gemma4_warp),
            "--warp-file",
            str(pplx_warp),
            "--suites",
            "gemm_sm120a",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_sm == 0
    sm_cmds = [cmd for cmd in recorded_sm if Path(cmd[0]).name == "warp-bench"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in sm_cmds] == ["gemm_sm120a"]
    assert sm_cmds[0][sm_cmds[0].index("--reference") + 1] == str(ref_file)

    # Validation errors fail cleanly with exit code 1.
    no_id_warp = write_fake_warp(tmp_path / "noid.warp", b'{"schema_version":1}')
    unknown_warp = write_fake_warp(tmp_path / "other.warp", b'{"model_id":"unknown-model:1b"}')
    for argv, expected_err in (
        (["check", "--suites", "gemm_ref", "--build", str(tmp_path / "b")], "requires at least one --warp-file"),
        (
            ["check", "--warp-file", str(gemma4_warp), "--suites", "gemm_sm120a", "--build", str(tmp_path / "b")],
            "matched no provided --warp-file",
        ),
        (
            ["check", "--warp-file", str(gemma4_warp), "--suites", "l2", "--skip-l2", "--build", str(tmp_path / "b")],
            "without --skip-l2",
        ),
        (
            ["check", "--warp-file", str(gemma4_warp), "--suites", "l3", "--build", str(tmp_path / "b")],
            "requires --warp-bin or --l3-url",
        ),
        (
            [
                "check",
                "--warp-file",
                str(gemma4_warp),
                "--warp-file",
                str(gemma4_warp),
                "--build",
                str(tmp_path / "b"),
            ],
            "duplicate --warp-file",
        ),
        (["check", "--warp-file", str(no_id_warp), "--build", str(tmp_path / "b")], "missing model_id"),
        (["check", "--warp-file", str(unknown_warp), "--build", str(tmp_path / "b")], "unsupported model_id"),
    ):
        rc_err = main(argv)
        assert rc_err == 1
        assert expected_err in capsys.readouterr().err


def test_pplx_l3_update_and_check_via_bench_suite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pplx_warp = write_fake_warp(tmp_path / "pplx.warp", b'{"model_id":"pplx-decider:4b"}')
    warp_bin = tmp_path / "warp"
    warp_bin.write_bytes(b"")
    benchmarks_dir = tmp_path / "benchmarks"

    recorded: list[list[str]] = []
    base_fake = _make_fake_subprocess(recorded_cmds=recorded)

    def fake_with_l3(cmd: list[str], **kwargs: Any) -> Any:
        if len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py":
            recorded.append(cmd)
            out_path = Path(cmd[cmd.index("--output") + 1])
            out_path.write_text(json.dumps(make_bench_doc(model_id="pplx-decider:4b")), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return base_fake(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_with_l3)
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(pplx_warp),
            "--warp-bin",
            str(warp_bin),
            "--suites",
            "l2,l3",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    assert (baselines_dir / "l2_pplx_decider_4b.json").is_file()
    assert (baselines_dir / "l3_pplx_decider_4b.json").is_file()
    serve_cmds = [cmd for cmd in recorded if len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py"]
    assert len(serve_cmds) == 1
    assert serve_cmds[0][serve_cmds[0].index("--model") + 1] == "pplx-decider:4b"

    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(pplx_warp),
            "--l3-url",
            "http://127.0.0.1:18080",
            "--suites",
            "l3",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    assert "RUN l3_pplx_decider_4b" in capsys.readouterr().out


def test_moe_gpu_suite_and_gemma4_26b_gemm_ref_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gemma4_26b_warp = write_fake_warp(tmp_path / "gemma4_26b.warp", b'{"model_id":"gemma4:26b-a4b-it-qat"}')
    benchmarks_dir = tmp_path / "benchmarks"

    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(gemma4_26b_warp),
            "--suites",
            "moe_gpu,gemm_ref",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0

    moe_baseline = benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_moe_gpu.json"
    ref_26b = benchmarks_dir / "reference" / "rtx5060ti_16g" / "l1_gemm_ref_gemma4_26b.json"
    assert moe_baseline.is_file()
    assert ref_26b.is_file()
    upd_cmds = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in upd_cmds] == ["moe_gpu", "gemm_ref"]

    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(gemma4_26b_warp),
            "--suites",
            "moe_gpu,gemm_ref",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    out = capsys.readouterr().out
    assert "RUN l1_moe_gpu" in out
    assert "SKIP l1_gemm_ref" in out
    chk_cmds = [cmd for cmd in recorded_chk if Path(cmd[0]).name == "warp-bench"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in chk_cmds] == ["moe_gpu"]


def test_gemma4_26b_standalone_update_and_check_without_suites(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gemma4_26b_warp = write_fake_warp(
        tmp_path / "gemma4_26b.warp",
        b'{"model_id":"gemma4:26b-a4b-it-qat"}',
        extra_sections=[("vision", b"vit")],
    )
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    reference_dir = benchmarks_dir / "reference" / "rtx5060ti_16g"

    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(gemma4_26b_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    for filename in (
        "l1_prober.json",
        "l1_vmm.json",
        "l1_attn.json",
        "l1_gdn.json",
        "l1_moe_gpu.json",
        "l1_moe_cpu.json",
        "l1_qwen4_prims.json",
        "l1_image_dsp.json",
        "l1_audio_dsp.json",
        "l1_qwen4_tokenizer.json",
        "l1_io.json",
        "l1_vision.json",
        "l2_gemma4_26b.json",
    ):
        assert (baselines_dir / filename).is_file()
    ref_26b = reference_dir / "l1_gemm_ref_gemma4_26b.json"
    assert ref_26b.is_file()
    assert not (baselines_dir / "l1_gemm_int4.json").exists()
    assert not (baselines_dir / "l1_gemm_sm120a.json").exists()

    upd_cmds = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    l1_upd_cmds = [cmd for cmd in upd_cmds if cmd[cmd.index("--level") + 1] == "l1"]
    l2_upd_cmds = [cmd for cmd in upd_cmds if cmd[cmd.index("--level") + 1] == "l2"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in l1_upd_cmds] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_ref",
        "vision",
    ]
    assert [cmd[cmd.index("--model") + 1] for cmd in l2_upd_cmds] == ["gemma4:26b-a4b-it-qat"]

    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(gemma4_26b_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    assert "SKIP l1_gemm_ref" in capsys.readouterr().out
    chk_cmds = [cmd for cmd in recorded_chk if Path(cmd[0]).name == "warp-bench"]
    l1_chk_cmds = [cmd for cmd in chk_cmds if cmd[cmd.index("--level") + 1] == "l1"]
    l2_chk_cmds = [cmd for cmd in chk_cmds if cmd[cmd.index("--level") + 1] == "l2"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in l1_chk_cmds] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "vision",
    ]
    assert [cmd[cmd.index("--model") + 1] for cmd in l2_chk_cmds] == ["gemma4:26b-a4b-it-qat"]

    # Missing reference re-runs gemm_ref cleanly and still runs vision without model GEMM.
    ref_26b.unlink()
    recorded_stale: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_stale))
    rc_stale = main(
        [
            "check",
            "--warp-file",
            str(gemma4_26b_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_stale == 0
    assert "RUN l1_gemm_ref" in capsys.readouterr().out
    stale_cmds = [cmd for cmd in recorded_stale if Path(cmd[0]).name == "warp-bench"]
    l1_stale_cmds = [cmd for cmd in stale_cmds if cmd[cmd.index("--level") + 1] == "l1"]
    l2_stale_cmds = [cmd for cmd in stale_cmds if cmd[cmd.index("--level") + 1] == "l2"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in l1_stale_cmds] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_ref",
        "vision",
    ]
    assert [cmd[cmd.index("--model") + 1] for cmd in l2_stale_cmds] == ["gemma4:26b-a4b-it-qat"]

    # Requesting a model GEMM suite against a gemm_suite=None model fails cleanly.
    recorded_bad: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_bad))
    rc_bad = main(
        [
            "check",
            "--warp-file",
            str(gemma4_26b_warp),
            "--suites",
            "gemm_int4",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_bad == 1
    assert "matched no provided --warp-file" in capsys.readouterr().err
    assert not [cmd for cmd in recorded_bad if Path(cmd[0]).name == "warp-bench"]


def test_gemma4_26b_combined_with_gemma4_12b_and_pplx_without_suites(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gemma4_12b_warp = write_fake_warp(tmp_path / "gemma4_12b.warp", b'{"model_id":"gemma4:12b-it-qat"}')
    gemma4_26b_warp = write_fake_warp(
        tmp_path / "gemma4_26b.warp",
        b'{"model_id":"gemma4:26b-a4b-it-qat"}',
        extra_sections=[("vision", b"vit")],
    )
    pplx_warp = write_fake_warp(tmp_path / "pplx.warp", b'{"model_id":"pplx-decider:4b"}')
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    reference_dir = benchmarks_dir / "reference" / "rtx5060ti_16g"

    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(gemma4_12b_warp),
            "--warp-file",
            str(gemma4_26b_warp),
            "--warp-file",
            str(pplx_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    for path in (
        baselines_dir / "l1_prober.json",
        baselines_dir / "l1_vmm.json",
        baselines_dir / "l1_attn.json",
        baselines_dir / "l1_gdn.json",
        baselines_dir / "l1_moe_gpu.json",
        baselines_dir / "l1_moe_cpu.json",
        baselines_dir / "l1_qwen4_prims.json",
        baselines_dir / "l1_image_dsp.json",
        baselines_dir / "l1_audio_dsp.json",
        baselines_dir / "l1_qwen4_tokenizer.json",
        baselines_dir / "l1_io.json",
        baselines_dir / "l1_gemm_int4.json",
        baselines_dir / "l1_vision.json",
        baselines_dir / "l1_gemm_sm120a.json",
        baselines_dir / "l2_gemma4_12b.json",
        baselines_dir / "l2_gemma4_26b.json",
        baselines_dir / "l2_pplx_decider_4b.json",
        reference_dir / "l1_gemm_ref_gemma4_12b.json",
        reference_dir / "l1_gemm_ref_gemma4_26b.json",
        reference_dir / "l1_gemm_ref_pplx_decider_4b.json",
    ):
        assert path.is_file(), f"expected {path} to be written"

    upd_bench = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    l1_upd = [cmd for cmd in upd_bench if cmd[cmd.index("--level") + 1] == "l1"]
    l2_upd = [cmd for cmd in upd_bench if cmd[cmd.index("--level") + 1] == "l2"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in l1_upd] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_ref",
        "gemm_int4",
        "gemm_ref",
        "vision",
        "gemm_ref",
        "gemm_sm120a",
    ]
    assert [cmd[cmd.index("--model") + 1] for cmd in l2_upd] == [
        "gemma4:12b-it-qat",
        "gemma4:26b-a4b-it-qat",
        "pplx-decider:4b",
    ]

    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(gemma4_12b_warp),
            "--warp-file",
            str(gemma4_26b_warp),
            "--warp-file",
            str(pplx_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    assert capsys.readouterr().out.count("SKIP l1_gemm_ref") == 3
    chk_bench = [cmd for cmd in recorded_chk if Path(cmd[0]).name == "warp-bench"]
    l1_chk = [cmd for cmd in chk_bench if cmd[cmd.index("--level") + 1] == "l1"]
    l2_chk = [cmd for cmd in chk_bench if cmd[cmd.index("--level") + 1] == "l2"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in l1_chk] == [
        "prober",
        "vmm",
        "attn",
        "gdn",
        "moe_gpu",
        "moe_cpu",
        "qwen4_prims",
        "io",
        "gemm_int4",
        "vision",
        "gemm_sm120a",
    ]
    assert [cmd[cmd.index("--model") + 1] for cmd in l2_chk] == [
        "gemma4:12b-it-qat",
        "gemma4:26b-a4b-it-qat",
        "pplx-decider:4b",
    ]


@pytest.mark.parametrize("command", ["check", "update"])
def test_unknown_model_fails_fast_before_running_any_gpu_suite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    gemma4_warp = write_fake_warp(tmp_path / "gemma4.warp", b'{"model_id":"gemma4:12b-it-qat"}')
    unknown_warp = write_fake_warp(tmp_path / "unknown.warp", b'{"model_id":"unknown-model:1b"}')
    benchmarks_dir = tmp_path / "benchmarks"

    recorded: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded))
    rc = main(
        [
            command,
            "--warp-file",
            str(gemma4_warp),
            "--warp-file",
            str(unknown_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc == 1
    assert "unsupported model_id 'unknown-model:1b'" in capsys.readouterr().err
    assert not [cmd for cmd in recorded if Path(cmd[0]).name == "warp-bench"]
    assert not benchmarks_dir.exists()


def test_moe_cpu_suite_standalone_update_and_check(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    benchmarks_dir = tmp_path / "benchmarks"
    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))

    rc_upd = main(
        [
            "update",
            "--suites",
            "moe_cpu",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    moe_cpu_baseline = benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_moe_cpu.json"
    assert moe_cpu_baseline.is_file()
    upd_cmds = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in upd_cmds] == ["moe_cpu"]

    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--suites",
            "moe_cpu",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    assert "RUN l1_moe_cpu" in capsys.readouterr().out
    chk_cmds = [cmd for cmd in recorded_chk if Path(cmd[0]).name == "warp-bench"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in chk_cmds] == ["moe_cpu"]


def test_gemma4_26b_l3_update_and_check_via_bench_suite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gemma4_26b_warp = write_fake_warp(tmp_path / "gemma4_26b.warp", b'{"model_id":"gemma4:26b-a4b-it-qat"}')
    warp_bin = tmp_path / "warp"
    warp_bin.write_bytes(b"")
    benchmarks_dir = tmp_path / "benchmarks"

    recorded: list[list[str]] = []
    base_fake = _make_fake_subprocess(recorded_cmds=recorded)

    def fake_with_l3(cmd: list[str], **kwargs: Any) -> Any:
        if len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py":
            recorded.append(cmd)
            out_path = Path(cmd[cmd.index("--output") + 1])
            out_path.write_text(json.dumps(make_bench_doc(model_id="gemma4:26b-a4b-it-qat")), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return base_fake(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_with_l3)
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(gemma4_26b_warp),
            "--warp-bin",
            str(warp_bin),
            "--suites",
            "l2,l3",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    assert (baselines_dir / "l2_gemma4_26b.json").is_file()
    assert (baselines_dir / "l3_gemma4_26b.json").is_file()
    serve_cmds = [cmd for cmd in recorded if len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py"]
    assert len(serve_cmds) == 1
    assert serve_cmds[0][serve_cmds[0].index("--model") + 1] == "gemma4:26b-a4b-it-qat"
    assert "--server-arg=--disable-prefix-cache" in serve_cmds[0]
    assert "--server-arg=--max-batch" in serve_cmds[0]
    assert "--server-arg=2" in serve_cmds[0]
    assert bench_suite.MODEL_BENCH_SPECS["gemma4:12b-it-qat"].l3_server_args == (
        "--disable-prefix-cache",
        "--speculative",
        "disabled",
    )
    assert bench_suite.MODEL_BENCH_SPECS["gemma4:26b-a4b-it-qat"].l3_server_args == (
        "--disable-prefix-cache",
        "--max-batch",
        "2",
    )

    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(gemma4_26b_warp),
            "--l3-url",
            "http://127.0.0.1:18080",
            "--suites",
            "l3",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    assert "RUN l3_gemma4_26b" in capsys.readouterr().out


def test_image_dsp_suite_standalone_update_check_and_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert parse_suites_filter("image_dsp,vision") == {"image_dsp", "vision"}
    benchmarks_dir = tmp_path / "benchmarks"
    custom_dsp_bin = tmp_path / "bin" / "bench_image_dsp"

    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--suites",
            "image_dsp",
            "--image-dsp-bin",
            str(custom_dsp_bin),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    dsp_baseline = benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_image_dsp.json"
    assert dsp_baseline.is_file()
    assert not [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    dsp_cmds = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "bench_image_dsp"]
    assert len(dsp_cmds) == 1
    assert dsp_cmds[0][0] == str(custom_dsp_bin.resolve())
    assert dsp_cmds[0][dsp_cmds[0].index("--gpu-slug") + 1] == "rtx5060ti_16g"

    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--suites",
            "image_dsp",
            "--image-dsp-bin",
            str(custom_dsp_bin),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    assert "RUN l1_image_dsp" in capsys.readouterr().out
    assert not [cmd for cmd in recorded_chk if Path(cmd[0]).name == "warp-bench"]

    # Non-zero exit from bench_image_dsp surfaces clearly.
    recorded_err: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_subprocess(bench_fail_suite="image_dsp", recorded_cmds=recorded_err),
    )
    with pytest.raises(RuntimeError, match="bench_image_dsp failed: image_dsp boom"):
        run_image_dsp_bench(custom_dsp_bin, "rtx5060ti_16g", tmp_path / "out.json")


def test_audio_dsp_suite_standalone_update_check_and_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert parse_suites_filter("audio_dsp,image_dsp") == {"audio_dsp", "image_dsp"}
    benchmarks_dir = tmp_path / "benchmarks"
    custom_audio_bin = tmp_path / "bin" / "bench_audio_dsp"

    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--suites",
            "audio_dsp",
            "--audio-dsp-bin",
            str(custom_audio_bin),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    dsp_baseline = benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_audio_dsp.json"
    assert dsp_baseline.is_file()
    assert not [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    assert not [cmd for cmd in recorded_upd if Path(cmd[0]).name == "bench_image_dsp"]
    dsp_cmds = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "bench_audio_dsp"]
    assert len(dsp_cmds) == 1
    assert dsp_cmds[0][0] == str(custom_audio_bin.resolve())
    assert dsp_cmds[0][dsp_cmds[0].index("--gpu-slug") + 1] == "rtx5060ti_16g"

    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--suites",
            "audio_dsp",
            "--audio-dsp-bin",
            str(custom_audio_bin),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    assert "RUN l1_audio_dsp" in capsys.readouterr().out
    assert not [cmd for cmd in recorded_chk if Path(cmd[0]).name == "warp-bench"]

    # Non-zero exit from bench_audio_dsp surfaces clearly.
    recorded_err: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_subprocess(bench_fail_suite="audio_dsp", recorded_cmds=recorded_err),
    )
    with pytest.raises(RuntimeError, match="bench_audio_dsp failed: audio_dsp boom"):
        run_audio_dsp_bench(custom_audio_bin, "rtx5060ti_16g", tmp_path / "out.json")


def test_vision_suite_gemma4_26b_only_update_check_and_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gemma4_12b_warp = write_fake_warp(tmp_path / "gemma4_12b.warp", b'{"model_id":"gemma4:12b-it-qat"}')
    gemma4_26b_warp = write_fake_warp(
        tmp_path / "gemma4_26b.warp",
        b'{"model_id":"gemma4:26b-a4b-it-qat"}',
        extra_sections=[("vision", b"vit")],
    )
    pplx_warp = write_fake_warp(tmp_path / "pplx.warp", b'{"model_id":"pplx-decider:4b"}')
    benchmarks_dir = tmp_path / "benchmarks"

    # --suites vision requires a vision-capable model (gemma4:26b-a4b-it-qat).
    recorded_bad: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_bad))
    for bad_argv in (
        ["check", "--suites", "vision", "--build", str(tmp_path / "build"), "--benchmarks-dir", str(benchmarks_dir)],
        [
            "check",
            "--warp-file",
            str(gemma4_12b_warp),
            "--suites",
            "vision",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ],
        [
            "check",
            "--warp-file",
            str(pplx_warp),
            "--suites",
            "vision",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ],
    ):
        assert main(bad_argv) == 1
        assert "matched no provided --warp-file" in capsys.readouterr().err

    # --suites vision on gemma4:26b runs ONLY l1_vision (no gemm_ref, no image_dsp).
    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(gemma4_12b_warp),
            "--warp-file",
            str(gemma4_26b_warp),
            "--suites",
            "vision",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    vision_baseline = benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_vision.json"
    assert vision_baseline.is_file()
    assert not (benchmarks_dir / "reference").exists()
    upd_cmds = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in upd_cmds] == ["vision"]
    assert upd_cmds[0][upd_cmds[0].index("--file") + 1] == str(gemma4_26b_warp)

    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(gemma4_26b_warp),
            "--suites",
            "vision",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    assert "RUN l1_vision" in capsys.readouterr().out
    chk_cmds = [cmd for cmd in recorded_chk if Path(cmd[0]).name == "warp-bench"]
    assert [cmd[cmd.index("--suite") + 1] for cmd in chk_cmds] == ["vision"]

    # Missing l1_vision.json fails check loudly.
    vision_baseline.unlink()
    rc_missing = main(
        [
            "check",
            "--warp-file",
            str(gemma4_26b_warp),
            "--suites",
            "vision",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_missing == 1
    assert "l1_vision.json" in capsys.readouterr().err


def test_text_only_gemma4_26b_skips_vision_by_default_and_rejects_explicit_vision_suite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    text_only_26b_warp = write_fake_warp(tmp_path / "gemma4_26b_text.warp", b'{"model_id":"gemma4:26b-a4b-it-qat"}')
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"

    # Default update (suites=None) skips l1_vision cleanly with a SKIP log.
    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(text_only_26b_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    assert "[bench_suite] SKIP l1_vision" in capsys.readouterr().out
    assert not (baselines_dir / "l1_vision.json").exists()
    assert (baselines_dir / "l2_gemma4_26b.json").is_file()
    upd_l1 = [
        cmd[cmd.index("--suite") + 1]
        for cmd in recorded_upd
        if Path(cmd[0]).name == "warp-bench" and cmd[cmd.index("--level") + 1] == "l1"
    ]
    assert "vision" not in upd_l1

    # Default check (suites=None) also skips l1_vision cleanly without requiring l1_vision.json.
    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(text_only_26b_warp),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    assert "[bench_suite] SKIP l1_vision" in capsys.readouterr().out
    chk_l1 = [
        cmd[cmd.index("--suite") + 1]
        for cmd in recorded_chk
        if Path(cmd[0]).name == "warp-bench" and cmd[cmd.index("--level") + 1] == "l1"
    ]
    assert "vision" not in chk_l1

    # Explicit --suites vision rejects text-only 26b before running any GPU suite.
    for command in ("check", "update"):
        recorded_bad: list[list[str]] = []
        monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_bad))
        rc_bad = main(
            [
                command,
                "--warp-file",
                str(text_only_26b_warp),
                "--suites",
                "vision",
                "--build",
                str(tmp_path / "build"),
                "--benchmarks-dir",
                str(benchmarks_dir),
            ]
        )
        assert rc_bad == 1
        assert "matched no provided --warp-file with a 'vision' section" in capsys.readouterr().err
        assert not [cmd for cmd in recorded_bad if Path(cmd[0]).name == "warp-bench"]


def test_unified_embedder_suite_gemma4_12b_and_no_collision_with_26b_vision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gemma4_12b_mm = write_fake_warp(
        tmp_path / "gemma4_12b_mm.warp",
        b'{"model_id":"gemma4:12b-it-qat"}',
        extra_sections=[("gemma4_unified", b"unified")],
    )
    gemma4_12b_text = write_fake_warp(
        tmp_path / "gemma4_12b_text.warp",
        b'{"model_id":"gemma4:12b-it-qat"}',
    )
    gemma4_26b_mm = write_fake_warp(
        tmp_path / "gemma4_26b_mm.warp",
        b'{"model_id":"gemma4:26b-a4b-it-qat"}',
        extra_sections=[("vision", b"vit")],
    )
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"

    assert bench_suite._read_warp_header_info(gemma4_12b_mm) == (
        "gemma4:12b-it-qat",
        frozenset({"gemma4_unified"}),
    )
    assert bench_suite._read_warp_header_info(gemma4_26b_mm) == (
        "gemma4:26b-a4b-it-qat",
        frozenset({"vision"}),
    )
    assert bench_suite._read_warp_header_info(gemma4_12b_text) == (
        "gemma4:12b-it-qat",
        frozenset(),
    )
    assert parse_suites_filter("unified_embedder,vision") == {"unified_embedder", "vision"}

    # Multi-model update with both 12b (gemma4_unified) and 26b (vision) writes disjoint baselines.
    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(gemma4_12b_mm),
            "--warp-file",
            str(gemma4_26b_mm),
            "--suites",
            "unified_embedder,vision",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    assert (baselines_dir / "l1_unified_embedder.json").is_file()
    assert (baselines_dir / "l1_vision.json").is_file()

    bench_cmds = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    suite_to_file = {cmd[cmd.index("--suite") + 1]: cmd[cmd.index("--file") + 1] for cmd in bench_cmds}
    assert suite_to_file == {
        "unified_embedder": str(gemma4_12b_mm),
        "vision": str(gemma4_26b_mm),
    }

    # Check runs both suites against their distinct baseline JSON files.
    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(gemma4_12b_mm),
            "--warp-file",
            str(gemma4_26b_mm),
            "--suites",
            "unified_embedder,vision",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    chk_out = capsys.readouterr().out
    assert "RUN l1_unified_embedder" in chk_out
    assert "RUN l1_vision" in chk_out

    # Explicit --suites unified_embedder rejects text-only 12b and 26b-only inputs.
    for bad_warp in (gemma4_12b_text, gemma4_26b_mm):
        recorded_bad: list[list[str]] = []
        monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_bad))
        rc_bad = main(
            [
                "check",
                "--warp-file",
                str(bad_warp),
                "--suites",
                "unified_embedder",
                "--build",
                str(tmp_path / "build"),
                "--benchmarks-dir",
                str(benchmarks_dir),
            ]
        )
        assert rc_bad == 1
        assert "matched no provided --warp-file with a 'gemma4_unified' section" in capsys.readouterr().err
        assert not [cmd for cmd in recorded_bad if Path(cmd[0]).name == "warp-bench"]

    # Default check (suites=None) skips l1_unified_embedder cleanly on text-only 12b.
    recorded_skip: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_skip))
    rc_skip = main(
        [
            "update",
            "--warp-file",
            str(gemma4_12b_text),
            "--skip-l2",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(tmp_path / "benchmarks_text_only"),
        ]
    )
    assert rc_skip == 0
    assert "[bench_suite] SKIP l1_unified_embedder" in capsys.readouterr().out
    assert not (tmp_path / "benchmarks_text_only" / "baselines" / "rtx5060ti_16g" / "l1_unified_embedder.json").exists()


def test_embeddinggemma2_standalone_l1_l2_l3_update_and_check(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert gemm_ref_filename("embeddinggemma-2:latest") == "l1_gemm_ref_embeddinggemma_2.json"
    assert l2_baseline_filename("embeddinggemma-2:latest") == "l2_embeddinggemma_2.json"
    assert bench_suite.l3_baseline_filename("embeddinggemma-2:latest") == "l3_embeddinggemma_2.json"
    assert parse_suites_filter("embgemma2_encoders,vision,unified_embedder") == {
        "embgemma2_encoders",
        "vision",
        "unified_embedder",
    }

    embg2_warp = write_fake_warp(
        tmp_path / "embeddinggemma-2.warp",
        b'{"model_id":"embeddinggemma-2:latest"}',
        extra_sections=[("vision", b"vit16"), ("audio", b"conformer12")],
    )
    warp_bin = tmp_path / "warp"
    warp_bin.write_bytes(b"")
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"

    recorded_upd: list[list[str]] = []
    base_upd = _make_fake_subprocess(recorded_cmds=recorded_upd)

    def fake_with_l3(cmd: list[str], **kwargs: Any) -> Any:
        if len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py":
            recorded_upd.append(cmd)
            out_path = Path(cmd[cmd.index("--output") + 1])
            out_path.write_text(
                json.dumps(make_bench_doc(model_id="embeddinggemma-2:latest")),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return base_upd(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_with_l3)
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(embg2_warp),
            "--warp-bin",
            str(warp_bin),
            "--suites",
            "embgemma2_encoders,l2,l3",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    assert (baselines_dir / "l1_embgemma2_encoders.json").is_file()
    assert (baselines_dir / "l2_embeddinggemma_2.json").is_file()
    assert (baselines_dir / "l3_embeddinggemma_2.json").is_file()
    assert not (baselines_dir / "l1_vision.json").exists()
    assert not (baselines_dir / "l1_unified_embedder.json").exists()

    bench_cmds = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    l1_cmds = [cmd for cmd in bench_cmds if cmd[cmd.index("--level") + 1] == "l1"]
    l2_cmds = [cmd for cmd in bench_cmds if cmd[cmd.index("--level") + 1] == "l2"]
    serve_cmds = [cmd for cmd in recorded_upd if len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py"]

    assert len(l1_cmds) == 1
    assert l1_cmds[0][l1_cmds[0].index("--suite") + 1] == "embgemma2_encoders"
    assert l1_cmds[0][l1_cmds[0].index("--file") + 1] == str(embg2_warp)
    assert Path(l1_cmds[0][l1_cmds[0].index("--output") + 1]).name == "l1_embgemma2_encoders.json"

    assert len(l2_cmds) == 1
    assert l2_cmds[0][l2_cmds[0].index("--model") + 1] == "embeddinggemma-2:latest"
    assert l2_cmds[0][l2_cmds[0].index("--file") + 1] == str(embg2_warp)
    assert Path(l2_cmds[0][l2_cmds[0].index("--output") + 1]).name == "l2_embeddinggemma_2.json"

    assert len(serve_cmds) == 1
    assert serve_cmds[0][serve_cmds[0].index("--model") + 1] == "embeddinggemma-2:latest"
    assert serve_cmds[0][serve_cmds[0].index("--model-path") + 1] == str(embg2_warp)
    assert Path(serve_cmds[0][serve_cmds[0].index("--output") + 1]).name == "l3_embeddinggemma_2.json"

    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(embg2_warp),
            "--l3-url",
            "http://127.0.0.1:18080",
            "--suites",
            "embgemma2_encoders,l2,l3",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    out = capsys.readouterr().out
    assert "RUN l1_embgemma2_encoders" in out
    assert "RUN l2_embeddinggemma_2" in out
    assert "RUN l3_embeddinggemma_2" in out


def test_embeddinggemma2_zero_collision_with_vision_and_unified(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    embg2_warp = write_fake_warp(
        tmp_path / "embeddinggemma-2.warp",
        b'{"model_id":"embeddinggemma-2:latest"}',
        extra_sections=[("vision", b"vit16"), ("audio", b"conformer12")],
    )
    embg2_text_only = write_fake_warp(
        tmp_path / "embeddinggemma-2-text.warp",
        b'{"model_id":"embeddinggemma-2:latest"}',
    )
    gemma4_12b_mm = write_fake_warp(
        tmp_path / "gemma4_12b_mm.warp",
        b'{"model_id":"gemma4:12b-it-qat"}',
        extra_sections=[("gemma4_unified", b"unified")],
    )
    gemma4_26b_mm = write_fake_warp(
        tmp_path / "gemma4_26b_mm.warp",
        b'{"model_id":"gemma4:26b-a4b-it-qat"}',
        extra_sections=[("vision", b"vit27")],
    )
    multi_dir = tmp_path / "benchmarks_multi"
    multi_base = multi_dir / "baselines" / "rtx5060ti_16g"

    recorded_multi: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_multi))
    rc_multi = main(
        [
            "update",
            "--warp-file",
            str(gemma4_12b_mm),
            "--warp-file",
            str(gemma4_26b_mm),
            "--warp-file",
            str(embg2_warp),
            "--suites",
            "unified_embedder,vision,embgemma2_encoders",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(multi_dir),
        ]
    )
    assert rc_multi == 0
    assert (multi_base / "l1_unified_embedder.json").is_file()
    assert (multi_base / "l1_vision.json").is_file()
    assert (multi_base / "l1_embgemma2_encoders.json").is_file()
    multi_bench = [cmd for cmd in recorded_multi if Path(cmd[0]).name == "warp-bench"]
    assert {cmd[cmd.index("--suite") + 1]: cmd[cmd.index("--file") + 1] for cmd in multi_bench} == {
        "unified_embedder": str(gemma4_12b_mm),
        "vision": str(gemma4_26b_mm),
        "embgemma2_encoders": str(embg2_warp),
    }

    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(gemma4_12b_mm),
            "--warp-file",
            str(gemma4_26b_mm),
            "--warp-file",
            str(embg2_warp),
            "--suites",
            "unified_embedder,vision,embgemma2_encoders",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(multi_dir),
        ]
    )
    assert rc_chk == 0
    out = capsys.readouterr().out
    assert "RUN l1_unified_embedder" in out
    assert "RUN l1_vision" in out
    assert "RUN l1_embgemma2_encoders" in out

    for bad_warp in (gemma4_26b_mm, embg2_text_only):
        recorded_bad: list[list[str]] = []
        monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_bad))
        rc_bad = main(
            [
                "check",
                "--warp-file",
                str(bad_warp),
                "--suites",
                "embgemma2_encoders",
                "--build",
                str(tmp_path / "build"),
                "--benchmarks-dir",
                str(multi_dir),
            ]
        )
        assert rc_bad == 1
        assert "matched no provided --warp-file with a 'vision' section" in capsys.readouterr().err
        assert not [cmd for cmd in recorded_bad if Path(cmd[0]).name == "warp-bench"]

    recorded_skip: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_skip))
    rc_skip = main(
        [
            "update",
            "--warp-file",
            str(embg2_text_only),
            "--skip-l2",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(tmp_path / "benchmarks_embg2_text_only"),
        ]
    )
    assert rc_skip == 0
    assert "[bench_suite] SKIP l1_embgemma2_encoders" in capsys.readouterr().out
    assert not (
        tmp_path / "benchmarks_embg2_text_only" / "baselines" / "rtx5060ti_16g" / "l1_embgemma2_encoders.json"
    ).exists()


def test_embeddinggemma2_short_alias_and_default_skips_gemm_ref(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert gemm_ref_filename("embeddinggemma-2") == "l1_gemm_ref_embeddinggemma_2.json"
    assert l2_baseline_filename("embeddinggemma-2") == "l2_embeddinggemma_2.json"
    assert bench_suite.l3_baseline_filename("embeddinggemma-2") == "l3_embeddinggemma_2.json"

    embg2_warp = write_fake_warp(
        tmp_path / "embeddinggemma-2.warp",
        b'{"model_id":"embeddinggemma-2:latest"}',
        extra_sections=[("vision", b"vit16"), ("audio", b"conformer12")],
    )
    benchmarks_dir = tmp_path / "benchmarks"
    reference_dir = benchmarks_dir / "reference" / "rtx5060ti_16g"

    # Default update (suites=None) with --model-id embeddinggemma-2 normalizes alias and skips gemm_ref.
    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(embg2_warp),
            "--model-id",
            "embeddinggemma-2",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    assert not (reference_dir / "l1_gemm_ref_embeddinggemma_2.json").exists()
    l1_suites_upd = [
        cmd[cmd.index("--suite") + 1]
        for cmd in recorded_upd
        if Path(cmd[0]).name == "warp-bench" and cmd[cmd.index("--level") + 1] == "l1"
    ]
    assert "gemm_ref" not in l1_suites_upd
    assert "embgemma2_encoders" in l1_suites_upd

    # Default check (suites=None) also skips gemm_ref automatically when ref does not exist.
    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(embg2_warp),
            "--model-id",
            "embeddinggemma-2",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    l1_suites_chk = [
        cmd[cmd.index("--suite") + 1]
        for cmd in recorded_chk
        if Path(cmd[0]).name == "warp-bench" and cmd[cmd.index("--level") + 1] == "l1"
    ]
    assert "gemm_ref" not in l1_suites_chk
    assert "embgemma2_encoders" in l1_suites_chk

    # Explicit --suites gemm_ref still runs gemm_ref on demand.
    recorded_ref: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_ref))
    rc_ref = main(
        [
            "update",
            "--warp-file",
            str(embg2_warp),
            "--suites",
            "gemm_ref",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_ref == 0
    assert (reference_dir / "l1_gemm_ref_embeddinggemma_2.json").is_file()
    assert [
        cmd[cmd.index("--suite") + 1]
        for cmd in recorded_ref
        if Path(cmd[0]).name == "warp-bench" and cmd[cmd.index("--level") + 1] == "l1"
    ] == ["gemm_ref"]


def test_qwen4_prims_standalone_and_qwen4_gemm_ref(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert parse_suites_filter("qwen4_prims,gemm_ref") == {"qwen4_prims", "gemm_ref"}
    qwen4_warp = write_fake_warp(tmp_path / "qwen4.warp", b'{"model_id":"qwen4:35b-a3b"}')
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    reference_dir = benchmarks_dir / "reference" / "rtx5060ti_16g"

    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(qwen4_warp),
            "--suites",
            "qwen4_prims,gemm_ref",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    assert (baselines_dir / "l1_qwen4_prims.json").is_file()
    assert (reference_dir / "l1_gemm_ref_qwen4_35b_a3b.json").is_file()
    upd_suites = [
        cmd[cmd.index("--suite") + 1]
        for cmd in recorded_upd
        if Path(cmd[0]).name == "warp-bench" and cmd[cmd.index("--level") + 1] == "l1"
    ]
    assert upd_suites == ["qwen4_prims", "gemm_ref"]

    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(qwen4_warp),
            "--suites",
            "qwen4_prims,gemm_ref",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    out = capsys.readouterr().out
    assert "RUN l1_qwen4_prims" in out
    assert "SKIP l1_gemm_ref" in out


def test_qwen4_tokenizer_suite_standalone_update_check_and_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert parse_suites_filter("qwen4_tokenizer,qwen_vit") == {"qwen4_tokenizer", "qwen_vit"}
    benchmarks_dir = tmp_path / "benchmarks"
    custom_tok_bin = tmp_path / "bin" / "bench_qwen4_tokenizer"

    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--suites",
            "qwen4_tokenizer",
            "--qwen4-tokenizer-bin",
            str(custom_tok_bin),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    tok_baseline = benchmarks_dir / "baselines" / "rtx5060ti_16g" / "l1_qwen4_tokenizer.json"
    assert tok_baseline.is_file()
    assert not [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    tok_cmds = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "bench_qwen4_tokenizer"]
    assert len(tok_cmds) == 1
    assert tok_cmds[0][0] == str(custom_tok_bin.resolve())
    assert tok_cmds[0][tok_cmds[0].index("--gpu-slug") + 1] == "rtx5060ti_16g"

    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--suites",
            "qwen4_tokenizer",
            "--qwen4-tokenizer-bin",
            str(custom_tok_bin),
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    assert "RUN l1_qwen4_tokenizer" in capsys.readouterr().out

    recorded_err: list[list[str]] = []
    monkeypatch.setattr(
        subprocess,
        "run",
        _make_fake_subprocess(bench_fail_suite="qwen4_tokenizer", recorded_cmds=recorded_err),
    )
    with pytest.raises(RuntimeError, match="bench_qwen4_tokenizer failed: qwen4_tokenizer boom"):
        run_qwen4_tokenizer_bench(custom_tok_bin, "rtx5060ti_16g", tmp_path / "out.json")


def _make_fake_subprocess_with_l3(recorded_cmds: list[list[str]]) -> Any:
    base = _make_fake_subprocess(recorded_cmds=recorded_cmds)

    def _run(cmd: list[str], **kwargs: Any) -> Any:
        if len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py":
            recorded_cmds.append(cmd)
            out_path = Path(cmd[cmd.index("--output") + 1])
            model_val = cmd[cmd.index("--model") + 1]
            out_path.write_text(json.dumps(make_bench_doc(model_id=model_val)), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return base(cmd, **kwargs)

    return _run


def test_qwen4_35b_a3b_l1_l2_l3_update_with_embed_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    qwen4_warp = write_fake_warp(
        tmp_path / "qwen4.warp",
        b'{"model_id":"qwen4:35b-a3b"}',
        extra_sections=[("vision", b"qwenvit27")],
    )
    embg2_warp = write_fake_warp(
        tmp_path / "embeddinggemma-2.warp",
        b'{"model_id":"embeddinggemma-2:latest"}',
        extra_sections=[("vision", b"vit16")],
    )
    warp_bin = tmp_path / "warp"
    warp_bin.write_bytes(b"")
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"

    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess_with_l3(recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(qwen4_warp),
            "--embed-file",
            str(embg2_warp),
            "--warp-bin",
            str(warp_bin),
            "--suites",
            "qwen_vit,qwen4_tokenizer,l2,l3",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    for name in ("l1_qwen_vit.json", "l1_qwen4_tokenizer.json", "l2_qwen4_35b_a3b.json", "l3_qwen4_35b_a3b.json"):
        assert (baselines_dir / name).is_file()
    assert not (baselines_dir / "l1_vision.json").exists()

    bench_cmds = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    vit_cmd = next(cmd for cmd in bench_cmds if cmd[cmd.index("--level") + 1] == "l1")
    assert vit_cmd[vit_cmd.index("--suite") + 1] == "qwen_vit"
    assert vit_cmd[vit_cmd.index("--file") + 1] == str(qwen4_warp)
    assert vit_cmd[vit_cmd.index("--embed-file") + 1] == str(embg2_warp)

    l2_cmd = next(cmd for cmd in bench_cmds if cmd[cmd.index("--level") + 1] == "l2")
    assert l2_cmd[l2_cmd.index("--model") + 1] == "qwen4:35b-a3b"
    assert l2_cmd[l2_cmd.index("--file") + 1] == str(qwen4_warp)

    serve_cmds = [cmd for cmd in recorded_upd if len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py"]
    assert len(serve_cmds) == 1
    assert serve_cmds[0][serve_cmds[0].index("--model") + 1] == "qwen4:35b-a3b"
    assert serve_cmds[0][serve_cmds[0].index("--extra-model-path") + 1] == str(embg2_warp)
    assert "--server-arg=--speculative" not in serve_cmds[0]
    assert "--server-arg=--disable-prefix-cache" not in serve_cmds[0]
    assert "--server-arg=--max-batch" in serve_cmds[0]
    assert "--server-arg=2" in serve_cmds[0]


def test_qwen4_35b_a3b_check_auto_embed_and_zero_collision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    qwen4_warp = write_fake_warp(
        tmp_path / "qwen4.warp",
        b'{"model_id":"qwen4:35b-a3b"}',
        extra_sections=[("vision", b"qwenvit27")],
    )
    embg2_warp = write_fake_warp(
        tmp_path / "embeddinggemma-2.warp",
        b'{"model_id":"embeddinggemma-2:latest"}',
        extra_sections=[("vision", b"vit16")],
    )
    gemma4_26b_warp = write_fake_warp(
        tmp_path / "gemma4_26b.warp",
        b'{"model_id":"gemma4:26b-a4b-it-qat"}',
        extra_sections=[("vision", b"vit27")],
    )
    warp_bin = tmp_path / "warp"
    warp_bin.write_bytes(b"")
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"
    baselines_dir.mkdir(parents=True)
    for name, mid in (
        ("l1_qwen_vit.json", "qwen4:35b-a3b"),
        ("l1_qwen4_tokenizer.json", None),
        ("l2_qwen4_35b_a3b.json", "qwen4:35b-a3b"),
        ("l3_qwen4_35b_a3b.json", "qwen4:35b-a3b"),
    ):
        (baselines_dir / name).write_text(json.dumps(make_bench_doc(model_id=mid)), encoding="utf-8")

    # Auto-detects embeddinggemma-2 from --warp-file for both qwen_vit --embed-file and L3 --extra-model-path.
    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess_with_l3(recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(qwen4_warp),
            "--warp-file",
            str(embg2_warp),
            "--model-id",
            "qwen4:35b-a3b",
            "--warp-bin",
            str(warp_bin),
            "--suites",
            "qwen_vit,qwen4_tokenizer,l2,l3",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    out = capsys.readouterr().out
    assert "RUN l1_qwen_vit" in out
    assert "RUN l1_qwen4_tokenizer" in out
    assert "RUN l2_qwen4_35b_a3b" in out
    assert "RUN l3_qwen4_35b_a3b" in out
    vit_cmd = next(
        cmd for cmd in recorded_chk if Path(cmd[0]).name == "warp-bench" and cmd[cmd.index("--level") + 1] == "l1"
    )
    assert vit_cmd[vit_cmd.index("--embed-file") + 1] == str(embg2_warp)
    serve_cmd = next(cmd for cmd in recorded_chk if len(cmd) >= 2 and Path(cmd[1]).name == "bench_serve.py")
    assert serve_cmd[serve_cmd.index("--extra-model-path") + 1] == str(embg2_warp)

    # Gemma4 26B vision section must NOT satisfy qwen_vit (zero collision).
    rc_bad = main(
        [
            "check",
            "--warp-file",
            str(gemma4_26b_warp),
            "--suites",
            "qwen_vit",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_bad == 1
    assert "matched no provided --warp-file with a 'vision' section" in capsys.readouterr().err


def test_qwen4_dflash2_l1_suite_registration_update_check_and_zero_collision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "dflash2" in bench_suite.VALID_SUITES
    assert parse_suites_filter("dflash2") == {"dflash2"}
    assert parse_suites_filter("dflash2,qwen_vit") == {"dflash2", "qwen_vit"}

    qwen4_dflash = write_fake_warp(
        tmp_path / "qwen4_dflash.warp",
        b'{"model_id":"qwen4:35b-a3b"}',
        extra_sections=[("vision", b"qwenvit27"), ("drafter/dflash2", b"dflash2_weights")],
    )
    qwen4_no_drafter = write_fake_warp(
        tmp_path / "qwen4_base.warp",
        b'{"model_id":"qwen4:35b-a3b"}',
        extra_sections=[("vision", b"qwenvit27")],
    )
    assert bench_suite.has_warp_section(qwen4_dflash, "drafter/dflash2") is True
    assert bench_suite.has_warp_section(qwen4_no_drafter, "drafter/dflash2") is False
    assert bench_suite.has_warp_section(qwen4_dflash, "vision") is True
    gemma4_26b_warp = write_fake_warp(
        tmp_path / "gemma4_26b.warp",
        b'{"model_id":"gemma4:26b-a4b-it-qat"}',
        extra_sections=[("drafter/dflash2", b"wrong_model")],
    )
    benchmarks_dir = tmp_path / "benchmarks"
    baselines_dir = benchmarks_dir / "baselines" / "rtx5060ti_16g"

    recorded_upd: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_upd))
    rc_upd = main(
        [
            "update",
            "--warp-file",
            str(qwen4_dflash),
            "--suites",
            "dflash2",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_upd == 0
    assert (baselines_dir / "l1_dflash2.json").is_file()
    bench_cmds = [cmd for cmd in recorded_upd if Path(cmd[0]).name == "warp-bench"]
    assert len(bench_cmds) == 1
    dflash_cmd = bench_cmds[0]
    assert dflash_cmd[dflash_cmd.index("--level") + 1] == "l1"
    assert dflash_cmd[dflash_cmd.index("--suite") + 1] == "dflash2"
    assert dflash_cmd[dflash_cmd.index("--file") + 1] == str(qwen4_dflash)
    assert "--reference" not in dflash_cmd
    assert Path(dflash_cmd[dflash_cmd.index("--output") + 1]).name == "l1_dflash2.json"

    recorded_chk: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_chk))
    rc_chk = main(
        [
            "check",
            "--warp-file",
            str(qwen4_dflash),
            "--suites",
            "dflash2",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(benchmarks_dir),
        ]
    )
    assert rc_chk == 0
    assert "RUN l1_dflash2" in capsys.readouterr().out
    diff_cmds = [cmd for cmd in recorded_chk if len(cmd) >= 2 and Path(cmd[1]).name == "bench_diff.py"]
    assert len(diff_cmds) == 1
    assert Path(diff_cmds[0][-2]) == baselines_dir / "l1_dflash2.json"

    # Negative: qwen4 without drafter/dflash2 and non-qwen4 models must not satisfy --suites dflash2.
    for bad_warp in (qwen4_no_drafter, gemma4_26b_warp):
        recorded_bad: list[list[str]] = []
        monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_bad))
        rc_bad = main(
            [
                "check",
                "--warp-file",
                str(bad_warp),
                "--suites",
                "dflash2",
                "--build",
                str(tmp_path / "build"),
                "--benchmarks-dir",
                str(benchmarks_dir),
            ]
        )
        assert rc_bad == 1
        assert "matched no provided --warp-file with a 'drafter/dflash2' section" in capsys.readouterr().err
        assert not [cmd for cmd in recorded_bad if Path(cmd[0]).name == "warp-bench"]

    # Default update (no --suites) with qwen4 lacking drafter/dflash2 skips l1_dflash2 cleanly.
    skip_dir = tmp_path / "benchmarks_skip_dflash2"
    recorded_skip: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _make_fake_subprocess(recorded_cmds=recorded_skip))
    rc_skip = main(
        [
            "update",
            "--warp-file",
            str(qwen4_no_drafter),
            "--skip-l2",
            "--build",
            str(tmp_path / "build"),
            "--benchmarks-dir",
            str(skip_dir),
        ]
    )
    assert rc_skip == 0
    assert "[bench_suite] SKIP l1_dflash2" in capsys.readouterr().out
    assert not (skip_dir / "baselines" / "rtx5060ti_16g" / "l1_dflash2.json").exists()
