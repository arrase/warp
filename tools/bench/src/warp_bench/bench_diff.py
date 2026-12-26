#!/usr/bin/env python3
"""Compare two Warp bench_result.v1.json files and enforce CI gates."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, NoReturn

L1_MAX_REGRESSION = 0.03
L2_L3_MAX_REGRESSION = 0.05
VRAM_ABS_LIMIT_MIB = 64.0
VRAM_NOISE_FLOOR_MIB = 8.0
VRAM_REL_LIMIT = 0.02
SMALL_VALUE_THRESHOLD = 10.0

VALID_LEVELS = ("L1", "L2", "L3")
VALID_DIRECTIONS = ("higher_is_better", "lower_is_better")
REQUIRED_ROOT_KEYS = ("build_type", "throttled", "gpu_slug", "cases")
REQUIRED_CASE_KEYS = (
    "id",
    "level",
    "metric",
    "unit",
    "direction",
    "p50",
    "p95",
    "iqr",
    "vram_peak_mib",
    "sla_limit",
    "mbu_pct",
    "mfu_pct",
)
REQUIRED_STRING_CASE_KEYS = ("id", "level", "metric", "unit", "direction")
REQUIRED_NUMERIC_CASE_KEYS = ("p50", "p95", "iqr", "vram_peak_mib")
NULLABLE_NUMERIC_CASE_KEYS = ("sla_limit", "mbu_pct", "mfu_pct")
OPTIONAL_NULLABLE_NUMERIC_CASE_KEYS = ("ddr_bw_pct",)

TABLE_HEADERS = [
    "Case",
    "Level",
    "Metric",
    "Base p50",
    "Cur p50",
    "Base p95",
    "Cur p95",
    "Delta",
    "MBU% / MFU%",
    "VRAM (MiB)",
    "SLA",
    "Status",
]
TABLE_ALIGNMENTS = [
    ":---",
    ":---:",
    ":---",
    "---:",
    "---:",
    "---:",
    "---:",
    "---:",
    "---:",
    "---:",
    "---:",
    ":---:",
]


def is_schema_v1(doc: dict[str, Any]) -> bool:
    version = doc.get("schema_version")
    return type(version) is int and version == 1


def is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_case_structure(label: str, idx: int, case: object) -> list[str]:
    if not isinstance(case, dict):
        return [f"{label} cases[{idx}]: entry must be an object"]
    missing_case = [key for key in REQUIRED_CASE_KEYS if key not in case]
    if missing_case:
        case_ref = case.get("id", f"index {idx}")
        return [f"{label} cases[{idx}] ({case_ref}): missing required key(s): {', '.join(missing_case)}"]
    case_id = case["id"]
    errors = [
        f"{label} cases[{idx}] ({case_id!r}): '{key}' must be a string"
        for key in REQUIRED_STRING_CASE_KEYS
        if not isinstance(case[key], str)
    ]
    errors.extend(
        f"{label} cases[{idx}] ({case_id!r}): '{key}' must be a finite number"
        for key in REQUIRED_NUMERIC_CASE_KEYS
        if not is_finite_number(case[key])
    )
    errors.extend(
        f"{label} cases[{idx}] ({case_id!r}): '{key}' must be >= 0"
        for key in ("iqr", "vram_peak_mib")
        if is_finite_number(case[key]) and case[key] < 0
    )
    errors.extend(
        f"{label} cases[{idx}] ({case_id!r}): '{key}' must be null or a finite number"
        for key in NULLABLE_NUMERIC_CASE_KEYS
        if case[key] is not None and not is_finite_number(case[key])
    )
    errors.extend(
        f"{label} cases[{idx}] ({case_id!r}): '{key}' must be null or a finite number"
        for key in OPTIONAL_NULLABLE_NUMERIC_CASE_KEYS
        if key in case and case[key] is not None and not is_finite_number(case[key])
    )
    return errors


def validate_v1_structure(label: str, doc: dict[str, Any]) -> list[str]:
    missing_root = [key for key in REQUIRED_ROOT_KEYS if key not in doc]
    if missing_root:
        return [f"{label}: missing required root key(s): {', '.join(missing_root)}"]

    errors = [
        f"{label}: '{key}' must be a string" for key in ("build_type", "gpu_slug") if not isinstance(doc[key], str)
    ]
    if not isinstance(doc["throttled"], bool):
        errors.append(f"{label}: 'throttled' must be a boolean")
    if not isinstance(doc["cases"], list):
        errors.append(f"{label}: 'cases' must be a list")
        return errors

    seen_ids: set[str] = set()
    for idx, case in enumerate(doc["cases"]):
        errors.extend(_validate_case_structure(label, idx, case))
        if isinstance(case, dict) and "id" in case and isinstance(case["id"], str):
            case_id = case["id"]
            if case_id in seen_ids:
                errors.append(f"{label} cases[{idx}] ({case_id!r}): duplicate case id")
            seen_ids.add(case_id)
    return errors


def validate_case_enums(case: dict[str, Any]) -> list[str]:
    case_id = case["id"]
    errors: list[str] = []
    if case["level"] not in VALID_LEVELS:
        errors.append(f"{case_id}: unsupported level {case['level']!r}")
    if case["direction"] not in VALID_DIRECTIONS:
        errors.append(f"{case_id}: unsupported direction {case['direction']!r}")
    return errors


def format_value(value: float) -> str:
    if abs(value) < SMALL_VALUE_THRESHOLD:
        return f"{value:.3f}"
    return f"{value:.2f}"


def format_signed_pct(pct: float) -> str:
    if math.isinf(pct):
        return "-inf%" if pct < 0.0 else "+inf%"
    rounded = round(pct, 2) + 0.0
    return f"{rounded:+.2f}%"


def format_roofline_metric(cur_val: float | None, base_val: float | None) -> str:
    if cur_val is None:
        return "-"
    if base_val is None:
        return f"{cur_val:.1f}%"
    delta = round(cur_val - base_val, 1) + 0.0
    return f"{cur_val:.1f}% ({delta:+.1f}pp)"


def format_roofline(
    cur_mbu: float | None,
    cur_mfu: float | None,
    base_mbu: float | None,
    base_mfu: float | None,
    cur_ddr: float | None = None,
) -> str:
    if cur_mbu is None and cur_mfu is None:
        if cur_ddr is not None:
            return f"DDR {cur_ddr:.1f}%"
        return "-"
    mbu = format_roofline_metric(cur_mbu, base_mbu)
    mfu = format_roofline_metric(cur_mfu, base_mfu)
    return f"{mbu} / {mfu}"


def format_vram_delta(base_vram: float, cur_vram: float) -> str:
    delta = cur_vram - base_vram
    delta_rounded = round(delta, 1) + 0.0
    if base_vram > 0.0:
        pct = round((delta / base_vram) * 100.0, 1) + 0.0
        return f"{cur_vram:.1f} ({delta_rounded:+.1f}, {pct:+.1f}%)"
    return f"{cur_vram:.1f} ({delta_rounded:+.1f})"


def format_sla(direction: str, sla_limit: float | None) -> str:
    if sla_limit is None:
        return "-"
    if direction == "lower_is_better":
        op = "<="
    elif direction == "higher_is_better":
        op = ">="
    else:
        op = "?"
    return f"{op} {format_value(sla_limit)}"


def check_sla(case_id: str, cur: dict[str, Any], sla_limit: float | None) -> list[str]:
    if sla_limit is None:
        return []
    direction = cur["direction"]
    if direction == "lower_is_better" and cur["p95"] > sla_limit:
        return [(f"{case_id}: SLA violated (p95={format_value(cur['p95'])} > {format_value(sla_limit)} {cur['unit']})")]
    if direction == "higher_is_better" and cur["p50"] < sla_limit:
        return [(f"{case_id}: SLA violated (p50={format_value(cur['p50'])} < {format_value(sla_limit)} {cur['unit']})")]
    return []


def check_vram(case_id: str, base_vram: float, cur_vram: float) -> list[str]:
    delta = cur_vram - base_vram
    abs_fail = delta > VRAM_ABS_LIMIT_MIB
    rel_fail = delta > VRAM_NOISE_FLOOR_MIB and (base_vram <= 0.0 or (delta / base_vram) > VRAM_REL_LIMIT)
    if abs_fail or rel_fail:
        return [
            (f"{case_id}: vram_peak_mib regression ({base_vram:.1f} -> {cur_vram:.1f} MiB, delta={delta:+.1f} MiB)")
        ]
    return []


def _compute_regression(base_val: float, cur_val: float, direction: str) -> float:
    if base_val > 0.0:
        return (base_val - cur_val) / base_val if direction == "higher_is_better" else (cur_val - base_val) / base_val
    is_worse = (direction == "lower_is_better" and cur_val > base_val) or (
        direction == "higher_is_better" and cur_val < base_val
    )
    return math.inf if is_worse else 0.0


def _compute_noise_floor(base: dict[str, Any], cur: dict[str, Any], base_val: float) -> float:
    if base_val <= 0.0:
        return 0.0
    return 0.5 * ((float(base["iqr"]) / base_val) + (float(cur["iqr"]) / base_val))


def _is_regression_violation(
    regression: float,
    noise: float,
    effective_limit: float,
    *,
    throughput_collapsed: bool,
) -> bool:
    if throughput_collapsed or not math.isfinite(noise):
        return True
    if math.isinf(regression):
        return regression > 0.0
    return regression > effective_limit


def check_performance(base: dict[str, Any], cur: dict[str, Any]) -> tuple[str, list[str]]:
    case_id = cur["id"]
    level = cur["level"]
    direction = cur["direction"]

    if level == "L1":
        stat_key = "p50"
        max_regression = L1_MAX_REGRESSION
    else:
        stat_key = "p50" if direction == "higher_is_better" else "p95"
        max_regression = L2_L3_MAX_REGRESSION

    base_val = base[stat_key]
    cur_val = cur[stat_key]
    regression = _compute_regression(base_val, cur_val, direction)

    # Positive delta always represents an improvement; negative represents a regression.
    improvement_pct = -regression * 100.0
    delta_str = f"{format_signed_pct(improvement_pct)} ({stat_key})"

    noise = _compute_noise_floor(base, cur, base_val)
    effective_limit = max(max_regression, noise) if math.isfinite(noise) else max_regression
    throughput_collapsed = direction == "higher_is_better" and base_val > 0.0 and cur_val <= 0.0
    if _is_regression_violation(regression, noise, effective_limit, throughput_collapsed=throughput_collapsed):
        limit_detail = (
            f"limit -{effective_limit * 100.0:.1f}% (noise floor {noise * 100.0:.1f}%)"
            if math.isfinite(noise) and noise > max_regression
            else f"limit -{effective_limit * 100.0:.1f}%"
        )
        return delta_str, [
            (
                f"{case_id}: {level} performance regression on {stat_key} "
                f"({format_value(base_val)} -> {format_value(cur_val)} {cur['unit']}, "
                f"{format_signed_pct(improvement_pct)}, {limit_detail})"
            )
        ]
    return delta_str, []


def render_report(rows: list[list[str]], violations: list[str]) -> str:
    lines = [
        "| " + " | ".join(TABLE_HEADERS) + " |",
        "| " + " | ".join(TABLE_ALIGNMENTS) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
    ]
    if violations:
        lines.append(f"Result: FAIL ({len(violations)} violation(s))")
        lines.extend(f"- {violation}" for violation in violations)
    else:
        lines.append(f"Result: PASS ({len(rows)} case(s))")
    return "\n".join(lines)


def _missing_case_row(base: dict[str, Any]) -> list[str]:
    return [
        base["id"],
        base["level"],
        f"{base['metric']} ({base['unit']})",
        format_value(base["p50"]),
        "MISSING",
        format_value(base["p95"]),
        "MISSING",
        "MISSING",
        "-",
        f"{base['vram_peak_mib']:.1f} (missing)",
        format_sla(base["direction"], base["sla_limit"]),
        "FAIL",
    ]


def _compare_matched_case(base: dict[str, Any], cur: dict[str, Any]) -> tuple[list[str], list[str]]:
    case_id = base["id"]
    case_violations = [
        f"{case_id}: {field} mismatch (baseline={base[field]!r}, current={cur[field]!r})"
        for field in ("unit", "direction", "level")
        if base[field] != cur[field]
    ]

    enum_errors = validate_case_enums(cur)
    case_violations.extend(enum_errors)

    if not case_violations:
        delta_str, perf_violations = check_performance(base, cur)
        case_violations.extend(perf_violations)
    else:
        delta_str = "INVALID" if enum_errors else "MISMATCH"

    case_violations.extend(check_vram(case_id, base["vram_peak_mib"], cur["vram_peak_mib"]))

    same_semantics = base["unit"] == cur["unit"] and base["direction"] == cur["direction"]
    sla_limit = cur["sla_limit"] if cur["sla_limit"] is not None or not same_semantics else base["sla_limit"]
    if cur["direction"] in VALID_DIRECTIONS:
        case_violations.extend(check_sla(case_id, cur, sla_limit))

    level_col = cur["level"] if base["level"] == cur["level"] else f"{base['level']} -> {cur['level']}"
    metric_col = (
        f"{cur['metric']} ({cur['unit']})"
        if base["unit"] == cur["unit"]
        else f"{cur['metric']} ({base['unit']} -> {cur['unit']})"
    )
    row = [
        case_id,
        level_col,
        metric_col,
        format_value(base["p50"]),
        format_value(cur["p50"]),
        format_value(base["p95"]),
        format_value(cur["p95"]),
        delta_str,
        format_roofline(cur["mbu_pct"], cur["mfu_pct"], base["mbu_pct"], base["mfu_pct"], cur.get("ddr_bw_pct")),
        format_vram_delta(base["vram_peak_mib"], cur["vram_peak_mib"]),
        format_sla(cur["direction"], sla_limit),
        "FAIL" if case_violations else "PASS",
    ]
    return row, case_violations


def _evaluate_new_case(cur: dict[str, Any]) -> tuple[list[str], list[str]]:
    case_id = cur["id"]
    case_violations = validate_case_enums(cur)
    sla_limit = cur["sla_limit"]
    if cur["direction"] in VALID_DIRECTIONS:
        case_violations.extend(check_sla(case_id, cur, sla_limit))
    row = [
        case_id,
        cur["level"],
        f"{cur['metric']} ({cur['unit']})",
        "-",
        format_value(cur["p50"]),
        "-",
        format_value(cur["p95"]),
        "NEW",
        format_roofline(cur["mbu_pct"], cur["mfu_pct"], None, None, cur.get("ddr_bw_pct")),
        f"{cur['vram_peak_mib']:.1f} (new)",
        format_sla(cur["direction"], sla_limit),
        "FAIL" if case_violations else "PASS",
    ]
    return row, case_violations


def _validate_run_metadata(baseline: dict[str, Any], current: dict[str, Any]) -> list[str]:
    violations: list[str] = []
    if baseline["build_type"] != "Release":
        violations.append(f"baseline build_type must be 'Release', got {baseline['build_type']!r}")
    if current["build_type"] != "Release":
        violations.append(f"current build_type must be 'Release', got {current['build_type']!r}")
    if baseline["throttled"]:
        violations.append("baseline run was throttled (throttled=true)")
    if current["throttled"]:
        violations.append("current run was throttled (throttled=true)")
    if baseline["gpu_slug"] != current["gpu_slug"]:
        violations.append(f"gpu_slug mismatch: baseline={baseline['gpu_slug']!r}, current={current['gpu_slug']!r}")
    return violations


def _validate_documents(baseline: dict[str, Any], current: dict[str, Any]) -> list[str]:
    schema_violations: list[str] = []
    if not is_schema_v1(baseline):
        schema_violations.append(f"baseline schema_version must be 1, got {baseline.get('schema_version')!r}")
    if not is_schema_v1(current):
        schema_violations.append(f"current schema_version must be 1, got {current.get('schema_version')!r}")
    if schema_violations:
        return schema_violations
    return validate_v1_structure("baseline", baseline) + validate_v1_structure("current", current)


def _compare_valid_runs(baseline: dict[str, Any], current: dict[str, Any]) -> tuple[str, list[str]]:
    violations = _validate_run_metadata(baseline, current)
    current_by_id = {case["id"]: case for case in current["cases"]}
    baseline_ids = {case["id"] for case in baseline["cases"]}
    rows: list[list[str]] = []

    for base in baseline["cases"]:
        case_id = base["id"]
        if case_id not in current_by_id:
            violations.append(f"{case_id}: missing from current results")
            rows.append(_missing_case_row(base))
        else:
            row, case_violations = _compare_matched_case(base, current_by_id[case_id])
            violations.extend(case_violations)
            rows.append(row)

    for cur in current["cases"]:
        if cur["id"] not in baseline_ids:
            row, case_violations = _evaluate_new_case(cur)
            violations.extend(case_violations)
            rows.append(row)

    return render_report(rows, violations), violations


def compare_runs(baseline: dict[str, Any], current: dict[str, Any]) -> tuple[str, list[str]]:
    doc_errors = _validate_documents(baseline, current)
    if doc_errors:
        return render_report([], doc_errors), doc_errors
    return _compare_valid_runs(baseline, current)


def reject_non_finite(constant: str) -> NoReturn:
    raise ValueError(f"non-finite JSON constant not allowed: {constant}")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle, parse_constant=reject_non_finite)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare Warp bench_result.v1.json files and enforce CI gates.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 if any regression, VRAM, SLA, or metadata violation is found.",
    )
    parser.add_argument(
        "baseline",
        type=Path,
        help="Path to baseline bench_result.v1.json",
    )
    parser.add_argument(
        "current",
        type=Path,
        help="Path to current bench_result.v1.json",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        baseline = load_json(args.baseline)
        current = load_json(args.current)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    doc_errors = _validate_documents(baseline, current)
    if doc_errors:
        print(render_report([], doc_errors))
        return 1

    report, violations = _compare_valid_runs(baseline, current)
    print(report)
    if violations and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
