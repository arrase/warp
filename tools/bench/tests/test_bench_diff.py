"""Tests for warp_bench.bench_diff."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from warp_bench.bench_diff import compare_runs

BENCH_DIFF_SCRIPT = Path(__file__).resolve().parents[1] / "src" / "warp_bench" / "bench_diff.py"


def make_case(
    *,
    case_id: str = "l1_memcpy_bw",
    level: str = "L1",
    suite: str = "self_test",
    metric: str = "bandwidth",
    unit: str = "GB/s",
    direction: str = "higher_is_better",
    p50: float = 100.0,
    p95: float = 102.0,
    p99: float = 103.0,
    min_val: float = 96.0,
    iqr: float = 1.0,
    vram_peak_mib: float = 512.0,
    sla_limit: float | None = None,
    mbu_pct: float | None = 80.0,
    mfu_pct: float | None = None,
    ddr_bw_pct: float | None = None,
) -> dict[str, Any]:
    return {
        "id": case_id,
        "level": level,
        "suite": suite,
        "metric": metric,
        "unit": unit,
        "direction": direction,
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "min": min_val,
        "iqr": iqr,
        "vram_peak_mib": vram_peak_mib,
        "pinned_ram_peak_mib": 0.0,
        "rss_peak_mib": 64.0,
        "sla_limit": sla_limit,
        "mbu_pct": mbu_pct,
        "mfu_pct": mfu_pct,
        "ddr_bw_pct": ddr_bw_pct,
        "telemetry": {
            "sm_clock_mhz_before": 2500,
            "sm_clock_mhz_after": 2500,
            "mem_clock_mhz_before": 14000,
            "mem_clock_mhz_after": 14000,
            "power_w_before": 40.0,
            "power_w_after": 120.0,
            "temp_c_before": 45,
            "temp_c_after": 55,
            "clocks_event_reasons": 0,
        },
    }


def make_result(
    cases: list[dict[str, Any]],
    *,
    schema_version: Any = 1,
    build_type: Any = "Release",
    gpu_slug: str = "rtx5060ti_16g",
    throttled: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "git_sha": "abc1234",
        "build_type": build_type,
        "cuda_version": "13.1",
        "driver_version": "570.124",
        "gpu_name": "NVIDIA GeForce RTX 5060 Ti",
        "gpu_slug": gpu_slug,
        "sm_count": 36,
        "vram_usable_mib": 15200.0,
        "cpu_model": "Intel Core i5-13400F",
        "cpu_isa": "AVX2+VNNI",
        "prober_roofline": None,
        "throttled": throttled,
        "clocks_event_reasons": 0,
        "model_id": None,
        "model_sha256": None,
        "cases": cases,
    }


def write_pair(
    tmp_path: Path,
    baseline: dict[str, Any],
    current: dict[str, Any],
) -> tuple[Path, Path]:
    base_path = tmp_path / "baseline.json"
    cur_path = tmp_path / "current.json"
    base_path.write_text(json.dumps(baseline), encoding="utf-8")
    cur_path.write_text(json.dumps(current), encoding="utf-8")
    return base_path, cur_path


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(BENCH_DIFF_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_identical_copies_pass_and_emit_markdown(tmp_path: Path) -> None:
    doc = make_result(
        [
            make_case(
                case_id="l1_bw",
                level="L1",
                direction="higher_is_better",
                p50=380.0,
                p95=375.0,
                mbu_pct=89.5,
                mfu_pct=None,
                vram_peak_mib=16.0,
            ),
            make_case(
                case_id="l3_p0_ultra",
                level="L3",
                metric="latency",
                unit="ms",
                direction="lower_is_better",
                p50=1.20,
                p95=1.45,
                sla_limit=2.0,
                mbu_pct=None,
                mfu_pct=None,
                vram_peak_mib=512.0,
            ),
        ]
    )
    base_path, cur_path = write_pair(tmp_path, doc, copy.deepcopy(doc))

    proc = run_cli("--strict", str(base_path), str(cur_path))

    assert proc.returncode == 0
    assert "| Case | Level | Metric |" in proc.stdout
    assert "| l1_bw | L1 | bandwidth (GB/s) | 380.00 | 380.00 | 375.00 | 375.00 | +0.00% (p50) |" in proc.stdout
    assert "| l3_p0_ultra | L3 | latency (ms) | 1.200 | 1.200 | 1.450 | 1.450 | +0.00% (p95) |" in proc.stdout
    assert "Result: PASS (2 case(s))" in proc.stdout


def test_cli_direct_shebang_execution(tmp_path: Path) -> None:
    doc = make_result([make_case()])
    base_path, cur_path = write_pair(tmp_path, doc, copy.deepcopy(doc))

    proc = subprocess.run(
        [str(BENCH_DIFF_SCRIPT), "--strict", str(base_path), str(cur_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0
    assert "Result: PASS (1 case(s))" in proc.stdout


@pytest.mark.parametrize(
    ("direction", "base_p50", "cur_p50", "should_fail"),
    [
        ("higher_is_better", 100.0, 97.1, False),
        ("higher_is_better", 100.0, 96.9, True),
        ("lower_is_better", 100.0, 102.9, False),
        ("lower_is_better", 100.0, 103.1, True),
    ],
)
def test_l1_regression_thresholds_on_p50(
    direction: str,
    base_p50: float,
    cur_p50: float,
    should_fail: bool,
) -> None:
    unit = "GB/s" if direction == "higher_is_better" else "us"
    base = make_result([make_case(level="L1", unit=unit, direction=direction, p50=base_p50, p95=100.0)])
    # Perturb p95 sharply to confirm L1 evaluates only p50.
    cur = make_result([make_case(level="L1", unit=unit, direction=direction, p50=cur_p50, p95=120.0)])

    report, violations = compare_runs(base, cur)

    assert bool(violations) is should_fail
    assert "(p50)" in report


@pytest.mark.parametrize("level", ["L2", "L3"])
@pytest.mark.parametrize(
    ("cur_p50", "should_fail"),
    [
        (95.1, False),
        (94.9, True),
    ],
)
def test_l2_l3_higher_is_better_evaluated_on_p50(
    level: str,
    cur_p50: float,
    should_fail: bool,
) -> None:
    base = make_result(
        [
            make_case(
                case_id="decode_tok_s",
                level=level,
                metric="throughput",
                unit="tok/s",
                direction="higher_is_better",
                p50=100.0,
                p95=90.0,
            )
        ]
    )
    cur = make_result(
        [
            make_case(
                case_id="decode_tok_s",
                level=level,
                metric="throughput",
                unit="tok/s",
                direction="higher_is_better",
                p50=cur_p50,
                p95=90.0,
            )
        ]
    )

    report, violations = compare_runs(base, cur)

    assert bool(violations) is should_fail
    assert "(p50)" in report


@pytest.mark.parametrize("level", ["L2", "L3"])
@pytest.mark.parametrize(
    ("cur_p50", "cur_p95", "should_fail"),
    [
        (100.0, 104.9, False),
        (100.0, 105.1, True),
        # 10% p50 wobble must NOT fail when p95 stays within 5%.
        (110.0, 104.0, False),
        # 6% p95 regression MUST fail even when p50 is unchanged.
        (100.0, 106.0, True),
    ],
)
def test_l2_l3_lower_is_better_evaluated_on_p95(
    level: str,
    cur_p50: float,
    cur_p95: float,
    should_fail: bool,
) -> None:
    base = make_result(
        [
            make_case(
                case_id="itl_ms",
                level=level,
                metric="latency",
                unit="ms",
                direction="lower_is_better",
                p50=100.0,
                p95=100.0,
            )
        ]
    )
    cur = make_result(
        [
            make_case(
                case_id="itl_ms",
                level=level,
                metric="latency",
                unit="ms",
                direction="lower_is_better",
                p50=cur_p50,
                p95=cur_p95,
            )
        ]
    )

    report, violations = compare_runs(base, cur)

    assert bool(violations) is should_fail
    assert "(p95)" in report


@pytest.mark.parametrize(
    ("base_vram", "cur_vram", "should_fail"),
    [
        (70.0, 77.0, False),  # +7.0 MiB (+10%) passes: delta <= 8 MiB
        (1000.0, 1010.0, False),  # +10.0 MiB (+1%) passes: <= 2% and <= 64 MiB
        (400.0, 410.0, True),  # +10.0 MiB (+2.5%) fails: > 8 MiB and > 2%
        (13000.0, 13065.0, True),  # +65.0 MiB (+0.5%) fails: > 64 MiB
        (0.0, 9.0, True),  # +9.0 MiB on 0 MiB base fails: > 8 MiB and base <= 0
    ],
)
def test_vram_growth_thresholds(
    base_vram: float,
    cur_vram: float,
    should_fail: bool,
) -> None:
    base = make_result([make_case(vram_peak_mib=base_vram)])
    cur = make_result([make_case(vram_peak_mib=cur_vram)])

    _, violations = compare_runs(base, cur)

    assert bool(violations) is should_fail


@pytest.mark.parametrize(
    ("direction", "p50", "p95", "sla_limit", "should_fail"),
    [
        ("lower_is_better", 1.5, 2.0, 2.0, False),
        ("lower_is_better", 1.5, 2.01, 2.0, True),
        ("higher_is_better", 100.0, 90.0, 100.0, False),
        ("higher_is_better", 99.9, 90.0, 100.0, True),
    ],
)
def test_sla_limit_pass_and_fail(
    direction: str,
    p50: float,
    p95: float,
    sla_limit: float,
    should_fail: bool,
) -> None:
    unit = "ms" if direction == "lower_is_better" else "tok/s"
    base = make_result(
        [
            make_case(
                level="L3",
                unit=unit,
                direction=direction,
                p50=p50,
                p95=p95,
                sla_limit=sla_limit,
            )
        ]
    )
    cur = copy.deepcopy(base)

    _, violations = compare_runs(base, cur)

    assert bool(violations) is should_fail


def test_sla_falls_back_to_baseline_and_checks_new_cases() -> None:
    base = make_result(
        [
            make_case(
                case_id="existing_case",
                level="L3",
                unit="ms",
                direction="lower_is_better",
                p50=1.5,
                p95=1.9,
                iqr=0.05,
                sla_limit=2.0,
            )
        ]
    )
    cur = make_result(
        [
            make_case(
                case_id="existing_case",
                level="L3",
                unit="ms",
                direction="lower_is_better",
                p50=1.5,
                p95=2.05,
                iqr=0.05,
                sla_limit=None,
            ),
            make_case(
                case_id="new_case_fail",
                level="L3",
                unit="ms",
                direction="lower_is_better",
                p50=1.0,
                p95=2.5,
                sla_limit=2.0,
            ),
            make_case(
                case_id="new_case_pass",
                level="L3",
                unit="ms",
                direction="lower_is_better",
                p50=1.0,
                p95=1.8,
                sla_limit=2.0,
            ),
        ]
    )

    report, violations = compare_runs(base, cur)

    assert len(violations) == 3  # existing_case p95 regression + existing_case SLA + new_case_fail SLA
    assert any("existing_case: SLA violated" in v for v in violations)
    assert any("new_case_fail: SLA violated" in v for v in violations)
    assert not any("new_case_pass" in v for v in violations)
    assert "| new_case_fail |" in report
    assert "| new_case_pass |" in report


@pytest.mark.parametrize(
    ("bad_level", "bad_direction", "expected_substrings"),
    [
        ("L9", "lower_is_better", ["unsupported level"]),
        ("L3", "sideways", ["unsupported direction"]),
        ("L9", "sideways", ["unsupported level", "unsupported direction"]),
    ],
)
def test_new_case_invalid_level_or_direction_fails(
    bad_level: str,
    bad_direction: str,
    expected_substrings: list[str],
) -> None:
    base = make_result([make_case(case_id="base_case")])
    cur = make_result(
        [
            make_case(case_id="base_case"),
            make_case(
                case_id="new_bad_case",
                level=bad_level,
                direction=bad_direction,
                p50=10.0,
                p95=999.0,
                sla_limit=2.0,
            ),
        ]
    )

    report, violations = compare_runs(base, cur)

    for expected in expected_substrings:
        assert any(expected in v for v in violations)
    assert "| new_bad_case |" in report
    assert "FAIL" in report


@pytest.mark.parametrize("where", ["baseline", "current"])
def test_throttled_fails(where: str) -> None:
    base = make_result([make_case()], throttled=(where == "baseline"))
    cur = make_result([make_case()], throttled=(where == "current"))

    _, violations = compare_runs(base, cur)

    assert any("throttled" in v for v in violations)


@pytest.mark.parametrize("bad_version", [0, 2, "1", True, None])
def test_schema_version_mismatch_fails(tmp_path: Path, bad_version: Any) -> None:
    base = make_result([make_case()])
    cur = make_result([make_case()], schema_version=bad_version)

    _, violations = compare_runs(base, cur)

    assert any("schema_version" in v for v in violations)

    base_path, cur_path = write_pair(tmp_path, base, cur)
    strict_proc = run_cli("--strict", str(base_path), str(cur_path))
    nonstrict_proc = run_cli(str(base_path), str(cur_path))
    assert strict_proc.returncode == 1
    assert nonstrict_proc.returncode == 1


def test_gpu_slug_mismatch_fails() -> None:
    base = make_result([make_case()], gpu_slug="rtx5060ti_16g")
    cur = make_result([make_case()], gpu_slug="rtx5090_32g")

    _, violations = compare_runs(base, cur)

    assert any("gpu_slug mismatch" in v for v in violations)


@pytest.mark.parametrize(
    ("field", "cur_value"),
    [
        ("unit", "tok/s"),
        ("direction", "lower_is_better"),
        ("level", "L2"),
    ],
)
def test_case_metadata_mismatch_fails(field: str, cur_value: str) -> None:
    base_case = make_case(level="L1", unit="GB/s", direction="higher_is_better")
    cur_case = copy.deepcopy(base_case)
    cur_case[field] = cur_value

    _, violations = compare_runs(make_result([base_case]), make_result([cur_case]))

    assert any(f"{field} mismatch" in v for v in violations)


def test_missing_baseline_case_fails() -> None:
    base = make_result([make_case(case_id="case_a"), make_case(case_id="case_b")])
    cur = make_result([make_case(case_id="case_a")])

    report, violations = compare_runs(base, cur)

    assert any("case_b: missing from current results" in v for v in violations)
    assert "| case_b | L1 | bandwidth (GB/s) | 100.00 | MISSING |" in report


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_cli_rejects_non_finite_json_constants(tmp_path: Path, constant: str) -> None:
    base = make_result([make_case(p50=100.0)])
    base_path = tmp_path / "baseline.json"
    cur_path = tmp_path / "current.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    cur_text = json.dumps(base).replace('"p50": 100.0', f'"p50": {constant}')
    cur_path.write_text(cur_text, encoding="utf-8")

    proc = run_cli("--strict", str(base_path), str(cur_path))

    assert proc.returncode == 1
    assert "non-finite JSON constant" in proc.stderr
    assert "Traceback" not in proc.stderr


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_compare_runs_rejects_non_finite_floats(bad_value: float) -> None:
    base = make_result([make_case(p50=100.0)])
    cur = make_result([make_case(p50=bad_value)])

    _, violations = compare_runs(base, cur)

    assert any("must be a finite number" in v for v in violations)


@pytest.mark.parametrize("missing_key", ["build_type", "gpu_slug", "throttled", "cases"])
def test_missing_required_root_key_fails_cleanly(
    tmp_path: Path,
    missing_key: str,
) -> None:
    base = make_result([make_case()])
    cur = make_result([make_case()])
    del cur[missing_key]
    base_path, cur_path = write_pair(tmp_path, base, cur)

    strict_proc = run_cli("--strict", str(base_path), str(cur_path))
    nonstrict_proc = run_cli(str(base_path), str(cur_path))

    assert strict_proc.returncode == 1
    assert nonstrict_proc.returncode == 1
    assert f"missing required root key(s): {missing_key}" in strict_proc.stdout
    assert "Traceback" not in strict_proc.stderr
    assert "Traceback" not in nonstrict_proc.stderr


@pytest.mark.parametrize("missing_key", ["p50", "p95", "iqr", "vram_peak_mib", "direction"])
def test_missing_required_case_key_fails_cleanly(
    tmp_path: Path,
    missing_key: str,
) -> None:
    base = make_result([make_case()])
    cur = make_result([make_case()])
    del cur["cases"][0][missing_key]
    base_path, cur_path = write_pair(tmp_path, base, cur)

    strict_proc = run_cli("--strict", str(base_path), str(cur_path))
    nonstrict_proc = run_cli(str(base_path), str(cur_path))

    assert strict_proc.returncode == 1
    assert nonstrict_proc.returncode == 1
    assert f"missing required key(s): {missing_key}" in strict_proc.stdout
    assert "Traceback" not in strict_proc.stderr
    assert "Traceback" not in nonstrict_proc.stderr


def test_non_strict_mode_exits_zero_on_regression_and_renders_table(tmp_path: Path) -> None:
    base = make_result([make_case(level="L1", p50=100.0)])
    cur = make_result([make_case(level="L1", p50=90.0)])
    base_path, cur_path = write_pair(tmp_path, base, cur)

    proc = run_cli(str(base_path), str(cur_path))

    assert proc.returncode == 0
    assert "| Case | Level | Metric |" in proc.stdout
    assert "-10.00% (p50)" in proc.stdout
    assert "FAIL" in proc.stdout


def test_cli_strict_flag_works_before_and_after_paths(tmp_path: Path) -> None:
    base = make_result([make_case(level="L1", p50=100.0)])
    cur = make_result([make_case(level="L1", p50=96.0)])
    base_path, cur_path = write_pair(tmp_path, base, cur)

    before = run_cli("--strict", str(base_path), str(cur_path))
    after = run_cli(str(base_path), str(cur_path), "--strict")

    assert before.returncode == 1
    assert after.returncode == 1
    assert before.stdout == after.stdout


def test_cli_invalid_json_exits_nonzero(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.json"
    good_path = tmp_path / "good.json"
    bad_path.write_text("{not valid json", encoding="utf-8")
    good_path.write_text(json.dumps(make_result([make_case()])), encoding="utf-8")

    proc = run_cli(str(bad_path), str(good_path))

    assert proc.returncode == 1
    assert "error:" in proc.stderr


@pytest.mark.parametrize("where", ["baseline", "current"])
def test_duplicate_case_ids_fail_in_strict_and_non_strict_modes(tmp_path: Path, where: str) -> None:
    dup_cases = [make_case(case_id="dup_case"), make_case(case_id="dup_case")]
    single_case = [make_case(case_id="dup_case")]
    base = make_result(dup_cases if where == "baseline" else single_case)
    cur = make_result(dup_cases if where == "current" else single_case)

    _, violations = compare_runs(base, cur)
    assert any("duplicate case id" in v for v in violations)

    base_path, cur_path = write_pair(tmp_path, base, cur)
    strict_proc = run_cli("--strict", str(base_path), str(cur_path))
    nonstrict_proc = run_cli(str(base_path), str(cur_path))
    assert strict_proc.returncode == 1
    assert nonstrict_proc.returncode == 1
    assert "duplicate case id" in strict_proc.stdout
    assert "duplicate case id" in nonstrict_proc.stdout


@pytest.mark.parametrize("where", ["baseline", "current"])
def test_non_release_build_type_fails_strict_and_renders_table_non_strict(
    tmp_path: Path,
    where: str,
) -> None:
    base = make_result([make_case()], build_type="Debug" if where == "baseline" else "Release")
    cur = make_result([make_case()], build_type="Debug" if where == "current" else "Release")
    base_path, cur_path = write_pair(tmp_path, base, cur)

    strict_proc = run_cli("--strict", str(base_path), str(cur_path))
    nonstrict_proc = run_cli(str(base_path), str(cur_path))

    assert strict_proc.returncode == 1
    assert nonstrict_proc.returncode == 0
    assert "| Case | Level | Metric |" in strict_proc.stdout
    assert "| Case | Level | Metric |" in nonstrict_proc.stdout
    assert f"{where} build_type must be 'Release'" in strict_proc.stdout
    assert f"{where} build_type must be 'Release'" in nonstrict_proc.stdout


def test_non_string_build_type_fails_structurally(tmp_path: Path) -> None:
    base = make_result([make_case()])
    cur = make_result([make_case()], build_type=123)
    base_path, cur_path = write_pair(tmp_path, base, cur)

    proc = run_cli(str(base_path), str(cur_path))

    assert proc.returncode == 1
    assert "'build_type' must be a string" in proc.stdout


@pytest.mark.parametrize(
    ("base_p50", "cur_p50", "should_fail"),
    [
        (0.0, -1.0, True),
        (-2.0, -3.0, True),
        (0.0, 0.0, False),
        (0.0, 5.0, False),
    ],
)
def test_higher_is_better_non_positive_baseline_regression(
    base_p50: float,
    cur_p50: float,
    should_fail: bool,
) -> None:
    base = make_result([make_case(direction="higher_is_better", p50=base_p50)])
    cur = make_result([make_case(direction="higher_is_better", p50=cur_p50)])

    report, violations = compare_runs(base, cur)

    assert bool(violations) is should_fail
    if should_fail:
        assert "-inf% (p50)" in report


def test_noise_aware_gate_absorbs_high_noise_small_regression() -> None:
    # Combined relative IQR = (8.0 + 8.0) / (2 * 100.0) = 8%, absorbing a 5% L1 regression.
    base = make_result([make_case(level="L1", direction="higher_is_better", p50=100.0, iqr=8.0)])
    cur = make_result([make_case(level="L1", direction="higher_is_better", p50=95.0, iqr=8.0)])

    _, violations = compare_runs(base, cur)

    assert not violations


def test_noise_aware_gate_fails_low_noise_and_reports_noise_floor() -> None:
    # Low noise (1% IQR) with 4% L1 regression fails against the 3.0% base limit.
    base_low = make_result([make_case(level="L1", direction="higher_is_better", p50=100.0, iqr=1.0)])
    cur_low = make_result([make_case(level="L1", direction="higher_is_better", p50=96.0, iqr=1.0)])
    _, low_violations = compare_runs(base_low, cur_low)
    assert len(low_violations) == 1
    assert "limit -3.0%" in low_violations[0]
    assert "noise floor" not in low_violations[0]

    # High noise (8% IQR) with 10% L1 regression still fails and reports the 8.0% noise floor.
    base_high = make_result([make_case(level="L1", direction="higher_is_better", p50=100.0, iqr=8.0)])
    cur_high = make_result([make_case(level="L1", direction="higher_is_better", p50=90.0, iqr=8.0)])
    _, high_violations = compare_runs(base_high, cur_high)
    assert len(high_violations) == 1
    assert "limit -8.0% (noise floor 8.0%)" in high_violations[0]


def test_noise_aware_gate_leaves_sla_and_vram_unchanged() -> None:
    base = make_result(
        [
            make_case(
                level="L1",
                unit="ms",
                direction="lower_is_better",
                p50=10.0,
                p95=15.0,
                iqr=5.0,
                vram_peak_mib=400.0,
                sla_limit=20.0,
            )
        ]
    )
    cur = make_result(
        [
            make_case(
                level="L1",
                unit="ms",
                direction="lower_is_better",
                p50=12.0,
                p95=25.0,
                iqr=5.0,
                vram_peak_mib=420.0,
                sla_limit=20.0,
            )
        ]
    )

    _, violations = compare_runs(base, cur)

    assert len(violations) == 2
    assert any("SLA violated" in v for v in violations)
    assert any("vram_peak_mib regression" in v for v in violations)


@pytest.mark.parametrize(("field", "bad_val"), [("iqr", -0.1), ("vram_peak_mib", -1.0)])
def test_negative_iqr_or_vram_fails_structurally(field: str, bad_val: float) -> None:
    base = make_result([make_case()])
    cur_case = make_case()
    cur_case[field] = bad_val
    cur = make_result([cur_case])

    _, violations = compare_runs(base, cur)

    assert any(f"'{field}' must be >= 0" in v for v in violations)


def test_overflowing_noise_and_infinite_regression_cannot_waive_failure() -> None:
    base = make_result([make_case(level="L1", unit="ms", direction="lower_is_better", p50=1e-309, iqr=1e308)])
    cur = make_result([make_case(level="L1", unit="ms", direction="lower_is_better", p50=1.0, iqr=1e308)])

    report, violations = compare_runs(base, cur)

    assert len(violations) == 1
    assert "performance regression" in violations[0]
    assert "-inf% (p50)" in report


@pytest.mark.parametrize("cur_p50", [0.0, -5.0])
def test_total_throughput_collapse_cannot_be_waived_by_noise(cur_p50: float) -> None:
    base = make_result([make_case(level="L1", direction="higher_is_better", p50=100.0, iqr=1.0)])
    cur = make_result([make_case(level="L1", direction="higher_is_better", p50=cur_p50, iqr=250.0)])

    _, violations = compare_runs(base, cur)

    assert len(violations) == 1
    assert "performance regression" in violations[0]


def test_ddr_bw_pct_renders_in_roofline_column_for_matched_and_new_cases() -> None:
    base = make_result(
        [
            make_case(
                case_id="l1_moe_cpu_int4",
                suite="moe_cpu",
                metric="bandwidth",
                unit="GB/s",
                p50=38.0,
                p95=37.5,
                mbu_pct=None,
                mfu_pct=None,
                ddr_bw_pct=89.0,
            ),
            make_case(
                case_id="l1_gpu_case",
                mbu_pct=82.5,
                mfu_pct=None,
                ddr_bw_pct=50.0,
            ),
        ]
    )
    cur = make_result(
        [
            make_case(
                case_id="l1_moe_cpu_int4",
                suite="moe_cpu",
                metric="bandwidth",
                unit="GB/s",
                p50=39.0,
                p95=38.5,
                mbu_pct=None,
                mfu_pct=None,
                ddr_bw_pct=91.3,
            ),
            make_case(
                case_id="l1_gpu_case",
                mbu_pct=82.5,
                mfu_pct=None,
                ddr_bw_pct=50.0,
            ),
            make_case(
                case_id="l1_moe_cpu_nvfp4",
                suite="moe_cpu",
                metric="bandwidth",
                unit="GB/s",
                p50=36.0,
                p95=35.5,
                mbu_pct=None,
                mfu_pct=None,
                ddr_bw_pct=84.2,
            ),
        ]
    )

    report, violations = compare_runs(base, cur)

    assert not violations
    assert "| l1_moe_cpu_int4 |" in report
    assert "| DDR 91.3% |" in report
    assert "| l1_moe_cpu_nvfp4 |" in report
    assert "| DDR 84.2% |" in report
    # When mbu_pct or mfu_pct is present, normal MBU% / MFU% formatting takes precedence.
    assert "| 82.5% (+0.0pp) / - |" in report
    assert "DDR 50.0%" not in report


def test_omitted_ddr_bw_pct_key_remains_valid() -> None:
    case_without_ddr = make_case(case_id="legacy_case", mbu_pct=None, mfu_pct=None)
    del case_without_ddr["ddr_bw_pct"]
    base = make_result([case_without_ddr])
    cur = copy.deepcopy(base)

    report, violations = compare_runs(base, cur)

    assert not violations
    assert "| legacy_case |" in report
    assert "DDR " not in report


@pytest.mark.parametrize("bad_ddr", ["85.0", True, False, float("nan"), float("inf"), float("-inf"), {}])
def test_invalid_ddr_bw_pct_fails_structurally(bad_ddr: Any) -> None:
    base = make_result([make_case(mbu_pct=None, mfu_pct=None, ddr_bw_pct=80.0)])
    cur = make_result([make_case(mbu_pct=None, mfu_pct=None, ddr_bw_pct=bad_ddr)])

    _, violations = compare_runs(base, cur)

    assert any("'ddr_bw_pct' must be null or a finite number" in v for v in violations)
