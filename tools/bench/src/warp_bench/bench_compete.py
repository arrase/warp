#!/usr/bin/env python3
"""Generic config-driven OpenAI HTTP/SSE competitive benchmark comparator (Scenario 1)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from warp_bench.bench_diff import load_json
from warp_bench.bench_serve import (
    GEMMA4_12B_ACTIVE_WEIGHT_BYTES,
    GEMMA4_12B_KV_BYTES_PER_TOKEN,
    calibrate_cold_word_budget,
    collect_batch_decode_itl_ms,
    compute_batch_decode_tok_s,
    compute_decode_mbu_pct,
    compute_stats,
    make_cold_prompt,
    make_decode_prompt,
    run_warp_probe,
    terminate_process,
    wait_for_health,
)
from warp_bench.bench_suite import DEFAULT_L2_MODEL_ID, REPO_ROOT
from warp_bench.nvml_helper import NvmlMonitor, VramPeakPoller, is_throttled, wait_for_clean_vram
from warp_bench.sse_client import KeepAliveHttpClient, StreamMetrics

DEFAULT_PREFILL_LENS = (512, 4096, 32768)
DEFAULT_DECODE_TOKENS = 256
DEFAULT_BATCHES = (1, 4)
_MIN_DIVISOR = 1e-12
_PARITY_EXCERPT_CHARS = 120
_PARITY_PROMPT = (
    "Explain in clear, concise technical prose how virtual memory paging maps virtual addresses "
    "to physical pages using page tables and a TLB."
)
_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_MIN_ENGINES_FOR_RATIO = 2


@dataclass(frozen=True)
class EngineTarget:
    name: str
    model: str
    url: str
    cmd: tuple[str, ...] = ()
    version_cmd: tuple[str, ...] = ()
    health_url: str | None = None
    api_key: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    quant_label: str = ""
    startup_timeout_s: float = 180.0
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CompeteConfig:
    engines: tuple[EngineTarget, ...]
    prefill_lens: tuple[int, ...] = DEFAULT_PREFILL_LENS
    decode_tokens: int = DEFAULT_DECODE_TOKENS
    batches: tuple[int, ...] = DEFAULT_BATCHES
    warmup: int = 1
    passes: int = 5
    timeout_s: float = 300.0
    baseline_engine: str | None = None
    gddr7_bw_gbs: float = 0.0
    active_weight_bytes: int | None = None
    device_index: int = 0
    no_nvml: bool = False
    vram_settle_tolerance_mib: float = 256.0
    vram_settle_timeout_s: float = 15.0
    out_dir: Path | None = None
    markdown_out: Path | None = None
    strict: bool = False


def _parse_int_csv(raw: str, name: str) -> tuple[int, ...]:
    stripped = raw.strip()
    if not stripped:
        return ()
    values: list[int] = []
    for part in stripped.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"--{name} must not contain empty entries")
        val = int(token)
        if val <= 0:
            raise ValueError(f"--{name} entries must be > 0, got {val}")
        values.append(val)
    return tuple(values)


def _as_str_tuple(raw: object, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(item, str) and item for item in raw):
        raise ValueError(f"engine '{field_name}' must be a list of non-empty strings")
    return tuple(raw)


def _parse_engine_entry(entry: dict[str, Any]) -> EngineTarget:
    for required in ("name", "model", "url"):
        val = entry.get(required)
        if not isinstance(val, str) or not val:
            raise ValueError(f"engine entry missing non-empty string '{required}'")
    extra_body = entry.get("extra_body", {})
    if not isinstance(extra_body, dict):
        raise ValueError(f"engine {entry['name']!r}: 'extra_body' must be a JSON object")
    env_map = entry.get("env", {})
    if not isinstance(env_map, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env_map.items()):
        raise ValueError(f"engine {entry['name']!r}: 'env' must be a string-to-string object")
    return EngineTarget(
        name=entry["name"],
        model=entry["model"],
        url=entry["url"],
        cmd=_as_str_tuple(entry.get("cmd"), "cmd"),
        version_cmd=_as_str_tuple(entry.get("version_cmd"), "version_cmd"),
        health_url=entry.get("health_url") if isinstance(entry.get("health_url"), str) else None,
        api_key=entry.get("api_key") if isinstance(entry.get("api_key"), str) else None,
        extra_body=dict(extra_body),
        quant_label=str(entry.get("quant_label", "")),
        startup_timeout_s=float(entry.get("startup_timeout_s", 180.0)),
        cwd=entry.get("cwd") if isinstance(entry.get("cwd"), str) else None,
        env=dict(env_map),
    )


def load_engines_from_config(config_path: Path) -> tuple[EngineTarget, ...]:
    """Load EngineTarget entries from a JSON config file (either array or {'engines': [...]})."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    entries = raw.get("engines") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{config_path}: expected non-empty engine list or {{'engines': [...]}}")
    targets: list[EngineTarget] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"{config_path}: engine[{idx}] must be a JSON object")
        target = _parse_engine_entry(item)
        if target.name in seen_names:
            raise ValueError(f"{config_path}: duplicate engine name {target.name!r}")
        seen_names.add(target.name)
        targets.append(target)
    return tuple(targets)


def parse_engine_cli_spec(spec: str) -> EngineTarget:
    """Parse a CLI --engine spec (JSON object or comma-separated key=value pairs)."""
    trimmed = spec.strip()
    if trimmed.startswith("{"):
        parsed = json.loads(trimmed)
        if not isinstance(parsed, dict):
            raise ValueError("--engine JSON must be an object")
        return _parse_engine_entry(parsed)
    kv: dict[str, Any] = {}
    for pair in trimmed.split(","):
        if "=" not in pair:
            raise ValueError(f"invalid --engine segment {pair!r} (expected key=value)")
        key, val = pair.split("=", 1)
        kv[key.strip()] = val.strip()
    return _parse_engine_entry(kv)


def _capture_version(target: EngineTarget) -> str:
    if not target.version_cmd:
        return "unknown"
    # Explicit user-configured engine version argv list (no shell).
    proc = subprocess.run(  # noqa: S603
        list(target.version_cmd),
        capture_output=True,
        text=True,
        check=False,
        timeout=15.0,
    )
    output = (proc.stdout or proc.stderr).strip()
    return output.splitlines()[0] if output else f"exit={proc.returncode}"


def _build_request_payload(
    target: EngineTarget,
    prompt: str,
    *,
    max_tokens: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "temperature": 0.0,
        "enable_thinking": False,
        "stream_options": {"include_usage": True},
    }
    if target.extra_body:
        payload.update(target.extra_body)
    payload["model"] = target.model
    payload["messages"] = [{"role": "user", "content": prompt}]
    payload["max_tokens"] = max_tokens
    payload["stream"] = True
    return payload


@dataclass(frozen=True)
class _EngineRunEnv:
    client: KeepAliveHttpClient
    monitor: NvmlMonitor
    target: EngineTarget
    config: CompeteConfig
    pid: int | None


def _resolve_mbu(
    env: _EngineRunEnv,
    *,
    tok_s_p50: float,
    batch_size: int,
    prompt_tokens: int,
) -> float | None:
    if env.config.gddr7_bw_gbs <= 0.0 or tok_s_p50 <= 0.0:
        return None
    weight_bytes = env.config.active_weight_bytes
    if weight_bytes is None and "12b" in env.target.model.lower():
        weight_bytes = GEMMA4_12B_ACTIVE_WEIGHT_BYTES
    if not weight_bytes or weight_bytes <= 0:
        return None
    avg_ctx = max(1, prompt_tokens + (env.config.decode_tokens // 2))
    kv_per_seq = avg_ctx * GEMMA4_12B_KV_BYTES_PER_TOKEN if "12b" in env.target.model.lower() else 0
    return compute_decode_mbu_pct(tok_s_p50, env.config.gddr7_bw_gbs, weight_bytes, kv_per_seq, batch_size)


async def _bench_prefill(
    env: _EngineRunEnv,
    *,
    prompt_len: int,
    nonce_base: int,
) -> dict[str, Any]:
    await env.client.prewarm(1)
    nonce_cursor = nonce_base

    def next_nonce() -> int:
        nonlocal nonce_cursor
        val = nonce_cursor
        nonce_cursor += 1
        return val

    async def send_prefill(prompt: str) -> StreamMetrics:
        return await env.client.stream_chat_completion(_build_request_payload(env.target, prompt, max_tokens=1))

    word_budget = await calibrate_cold_word_budget(
        send_prefill,
        target_tokens=prompt_len,
        warmup=env.config.warmup,
        next_nonce=next_nonce,
    )

    tok_s_samples: list[float] = []
    ttft_samples: list[float] = []
    prompt_tokens_list: list[int] = []
    with VramPeakPoller(env.monitor, pid=env.pid) as poller:
        for _ in range(env.config.passes):
            prompt = make_cold_prompt(prompt_len, nonce=next_nonce(), word_budget=word_budget)
            metrics = await send_prefill(prompt)
            actual_prompt = metrics.prompt_tokens if metrics.prompt_tokens > 0 else prompt_len
            prompt_tokens_list.append(actual_prompt)
            ttft_samples.append(metrics.ttft_ms)
            tok_s_samples.append(float(actual_prompt) / max(metrics.ttft_ms / 1e3, _MIN_DIVISOR))
        poll = poller.stop()

    tok_stats = compute_stats(tok_s_samples)
    ttft_stats = compute_stats(ttft_samples)
    return {
        "id": f"pp{prompt_len}",
        "kind": "prefill",
        "prompt_len": prompt_len,
        "prompt_tokens_observed": round(compute_stats([float(x) for x in prompt_tokens_list]).p50),
        "tok_s_p50": tok_stats.p50,
        "tok_s_p95": tok_stats.p95,
        "ttft_p50_ms": ttft_stats.p50,
        "ttft_p95_ms": ttft_stats.p95,
        "itl_p50_ms": None,
        "itl_p95_ms": None,
        "mbu_pct": None,
        "vram_peak_mib": poll.vram_peak_mib,
        "clocks_event_reasons": poll.clocks_event_reasons,
        "throttled": is_throttled(poll.clocks_event_reasons),
        "completion_tokens": 1,
        "expected_completion_tokens": 1,
        "token_count_mismatch": False,
    }


async def _bench_decode(
    env: _EngineRunEnv,
    *,
    batch_size: int,
    nonce_base: int,
) -> dict[str, Any]:
    await env.client.prewarm(batch_size)
    decode_tokens = env.config.decode_tokens

    async def run_once(nonce: int) -> list[StreamMetrics]:
        payloads = [
            _build_request_payload(env.target, make_decode_prompt(nonce=nonce, slot=slot), max_tokens=decode_tokens)
            for slot in range(batch_size)
        ]
        return list(await asyncio.gather(*(env.client.stream_chat_completion(p) for p in payloads)))

    for w_idx in range(env.config.warmup):
        await run_once(nonce_base + w_idx)

    tok_s_samples: list[float] = []
    ttft_samples: list[float] = []
    itl_samples: list[float] = []
    completion_counts: list[int] = []
    prompt_tokens_observed = 128

    with VramPeakPoller(env.monitor, pid=env.pid) as poller:
        for p_idx in range(env.config.passes):
            batch_metrics = await run_once(nonce_base + env.config.warmup + p_idx)
            tok_s_samples.append(compute_batch_decode_tok_s(batch_metrics))
            itl_samples.extend(collect_batch_decode_itl_ms(batch_metrics))
            for item in batch_metrics:
                if item.prompt_tokens > 0:
                    prompt_tokens_observed = item.prompt_tokens
                ttft_samples.append(item.ttft_ms)
                toks = item.completion_tokens if item.completion_tokens > 0 else item.emitted_deltas
                completion_counts.append(toks)
        poll = poller.stop()

    if not itl_samples:
        itl_samples = [0.0]

    tok_stats = compute_stats(tok_s_samples)
    ttft_stats = compute_stats(ttft_samples)
    itl_stats = compute_stats(itl_samples)
    median_comp = round(compute_stats([float(c) for c in completion_counts]).p50)
    mismatch = any(c != decode_tokens for c in completion_counts)
    mbu_pct = _resolve_mbu(
        env,
        tok_s_p50=tok_stats.p50,
        batch_size=batch_size,
        prompt_tokens=prompt_tokens_observed,
    )
    return {
        "id": f"tg{decode_tokens}_b{batch_size}",
        "kind": "decode",
        "batch_size": batch_size,
        "decode_tokens": decode_tokens,
        "tok_s_p50": tok_stats.p50,
        "tok_s_p95": tok_stats.p95,
        "ttft_p50_ms": ttft_stats.p50,
        "ttft_p95_ms": ttft_stats.p95,
        "itl_p50_ms": itl_stats.p50,
        "itl_p95_ms": itl_stats.p95,
        "mbu_pct": mbu_pct,
        "vram_peak_mib": poll.vram_peak_mib,
        "clocks_event_reasons": poll.clocks_event_reasons,
        "throttled": is_throttled(poll.clocks_event_reasons),
        "completion_tokens": median_comp,
        "completion_tokens_all": completion_counts,
        "expected_completion_tokens": decode_tokens,
        "token_count_mismatch": mismatch,
    }


async def _run_parity_check(
    client: KeepAliveHttpClient,
    target: EngineTarget,
    *,
    decode_tokens: int,
) -> dict[str, Any]:
    payload = _build_request_payload(target, _PARITY_PROMPT, max_tokens=min(decode_tokens, 64))
    metrics = await client.stream_chat_completion(payload)
    digest = hashlib.sha256(metrics.content_text.encode("utf-8")).hexdigest()
    excerpt = " ".join(metrics.content_text.split())[:_PARITY_EXCERPT_CHARS]
    return {
        "prompt": _PARITY_PROMPT,
        "sha256": digest,
        "excerpt": excerpt,
        "completion_tokens": metrics.completion_tokens if metrics.completion_tokens > 0 else metrics.emitted_deltas,
        "finish_reason": metrics.finish_reason,
    }


def _spawn_engine_process(
    target: EngineTarget,
    stack: contextlib.ExitStack,
) -> tuple[subprocess.Popen[bytes], IO[bytes]]:
    child_env = {**os.environ, **target.env} if target.env else None
    stderr_file = stack.enter_context(tempfile.TemporaryFile())  # noqa: SIM115
    # Explicit user-configured server argv list (no shell).
    proc = subprocess.Popen(  # noqa: S603
        list(target.cmd),
        cwd=target.cwd,
        env=child_env,
        stdout=subprocess.DEVNULL,
        stderr=stderr_file,
        start_new_session=True,
    )
    return proc, stderr_file


async def _run_single_engine(
    target: EngineTarget,
    config: CompeteConfig,
    monitor: NvmlMonitor,
    *,
    idle_vram_mib: float,
) -> dict[str, Any]:
    if monitor.available:
        wait_for_clean_vram(
            monitor,
            max_used_mib=idle_vram_mib + config.vram_settle_tolerance_mib,
            timeout_s=config.vram_settle_timeout_s,
        )

    version = _capture_version(target)
    with contextlib.ExitStack() as stack:
        proc: subprocess.Popen[bytes] | None = None
        stderr_file: IO[bytes] | None = None
        try:
            if target.cmd:
                proc, stderr_file = await asyncio.to_thread(_spawn_engine_process, target, stack)
            await wait_for_health(
                target.url,
                health_url=target.health_url,
                api_key=target.api_key,
                proc=proc,
                stderr_file=stderr_file,
                timeout_s=target.startup_timeout_s,
            )

            pid = proc.pid if proc is not None else None
            cases: list[dict[str, Any]] = []
            nonce_cursor = 100
            async with KeepAliveHttpClient(target.url, api_key=target.api_key, timeout_s=config.timeout_s) as client:
                env = _EngineRunEnv(client=client, monitor=monitor, target=target, config=config, pid=pid)
                for prompt_len in config.prefill_lens:
                    cases.append(await _bench_prefill(env, prompt_len=prompt_len, nonce_base=nonce_cursor))
                    nonce_cursor += 1000

                for batch_size in config.batches:
                    cases.append(await _bench_decode(env, batch_size=batch_size, nonce_base=nonce_cursor))
                    nonce_cursor += 1000

                parity = await _run_parity_check(client, target, decode_tokens=config.decode_tokens)
        finally:
            if proc is not None:
                terminate_process(proc)
                if monitor.available:
                    wait_for_clean_vram(
                        monitor,
                        max_used_mib=idle_vram_mib + config.vram_settle_tolerance_mib,
                        timeout_s=config.vram_settle_timeout_s,
                    )

    combined_reasons = 0
    peak_vram_mib = 0.0
    mismatched_cases: list[str] = []
    for case in cases:
        combined_reasons |= int(case["clocks_event_reasons"])
        peak_vram_mib = max(peak_vram_mib, float(case["vram_peak_mib"]))
        if case["token_count_mismatch"]:
            mismatched_cases.append(str(case["id"]))

    return {
        "schema_version": 1,
        "scenario": "scenario_1_dense_non_mtp",
        "name": target.name,
        "model": target.model,
        "quant_label": target.quant_label,
        "version": version,
        "url": target.url,
        "cmd": list(target.cmd),
        "throttled": is_throttled(combined_reasons),
        "clocks_event_reasons": combined_reasons,
        "vram_peak_mib": peak_vram_mib,
        "token_count_mismatches": mismatched_cases,
        "parity": parity,
        "cases": cases,
    }


def _fmt_num(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}"


def _fmt_ratio(numerator: float | None, denominator: float | None) -> str:
    if numerator is None or denominator is None or denominator <= 0.0:
        return "-"
    return f"{numerator / denominator:.2f}\u00d7"


def _select_ratio_pair(
    reports: list[dict[str, Any]],
    baseline_engine: str | None,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if len(reports) < _MIN_ENGINES_FOR_RATIO:
        return None
    if baseline_engine is not None:
        ref = next((r for r in reports if r["name"] == baseline_engine), None)
        primary = next((r for r in reports if r["name"] != baseline_engine), None)
        if ref is not None and primary is not None:
            return primary, ref
    return reports[0], reports[1]


def _collect_case_ids(reports: list[dict[str, Any]]) -> list[str]:
    case_ids: list[str] = []
    for report in reports:
        for case in report["cases"]:
            cid = str(case["id"])
            if cid not in case_ids:
                case_ids.append(cid)
    return case_ids


def _render_per_case_section(
    reports: list[dict[str, Any]],
    case_ids: list[str],
    by_engine: dict[str, dict[str, dict[str, Any]]],
) -> list[str]:
    lines = [
        "### Per-Case Metrics",
        "",
        "| Case | Engine | tok/s (p50) | TTFT p50 (ms) | ITL p50 / p95 (ms) | MBU% | VRAM (MiB) | Tokens |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for cid in case_ids:
        for report in reports:
            case = by_engine[str(report["name"])].get(cid)
            if case is None:
                continue
            itl_col = f"{case['itl_p50_ms']:.2f} / {case['itl_p95_ms']:.2f}" if case["itl_p50_ms"] is not None else "-"
            mbu_col = f"{case['mbu_pct']:.1f}%" if case["mbu_pct"] is not None else "-"
            tok_col = str(case["completion_tokens"])
            if case["token_count_mismatch"]:
                tok_col = f"{tok_col} (!= {case['expected_completion_tokens']})"
            lines.append(
                f"| {cid} | {report['name']} | {_fmt_num(case['tok_s_p50'])} | "
                f"{_fmt_num(case['ttft_p50_ms'])} | {itl_col} | {mbu_col} | "
                f"{case['vram_peak_mib']:.1f} | {tok_col} |"
            )
    lines.append("")
    return lines


def _render_ratio_section(
    primary: dict[str, Any],
    reference: dict[str, Any],
    case_ids: list[str],
    by_engine: dict[str, dict[str, dict[str, Any]]],
) -> list[str]:
    p_name = str(primary["name"])
    r_name = str(reference["name"])
    lines = [
        f"### Speedup Ratios (`{p_name}` vs `{r_name}`)",
        "",
        (
            f"| Case | tok/s ({p_name}/{r_name}) | TTFT ({r_name}/{p_name}) | "
            f"ITL p50 ({r_name}/{p_name}) | VRAM ({p_name}/{r_name}) |"
        ),
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for cid in case_ids:
        p_case = by_engine[p_name].get(cid)
        r_case = by_engine[r_name].get(cid)
        if p_case is None or r_case is None:
            continue
        lines.append(
            f"| {cid} | {_fmt_ratio(p_case['tok_s_p50'], r_case['tok_s_p50'])} | "
            f"{_fmt_ratio(r_case['ttft_p50_ms'], p_case['ttft_p50_ms'])} | "
            f"{_fmt_ratio(r_case['itl_p50_ms'], p_case['itl_p50_ms'])} | "
            f"{_fmt_ratio(p_case['vram_peak_mib'], r_case['vram_peak_mib'])} |"
        )
    lines.append("")
    return lines


def render_comparison_markdown(
    reports: list[dict[str, Any]],
    *,
    baseline_engine: str | None = None,
) -> str:
    """Render comparative Markdown summary with speedup/ratio columns and parity details."""
    lines = [
        "## Competitive Comparison — Scenario 1 (Non-MTP)",
        "",
        "### Engines",
        "",
        "| Engine | Model | Quant | Version | Peak VRAM (MiB) | Throttled | Parity SHA-256 (12) |",
        "| :--- | :--- | :--- | :--- | ---: | :---: | :--- |",
    ]
    for report in reports:
        sha_short = str(report.get("parity", {}).get("sha256", ""))[:12] or "-"
        lines.append(
            f"| {report['name']} | {report['model']} | {report['quant_label'] or '-'} | "
            f"{report['version']} | {report['vram_peak_mib']:.1f} | "
            f"{'YES' if report['throttled'] else 'no'} | `{sha_short}` |"
        )
    lines.append("")

    case_ids = _collect_case_ids(reports)
    by_engine: dict[str, dict[str, dict[str, Any]]] = {
        str(r["name"]): {str(c["id"]): c for c in r["cases"]} for r in reports
    }
    lines.extend(_render_per_case_section(reports, case_ids, by_engine))

    ratio_pair = _select_ratio_pair(reports, baseline_engine)
    if ratio_pair is not None:
        lines.extend(_render_ratio_section(ratio_pair[0], ratio_pair[1], case_ids, by_engine))

    lines.extend(["### Output Parity Excerpts", ""])
    for report in reports:
        parity = report.get("parity", {})
        excerpt = str(parity.get("excerpt", ""))
        sha = str(parity.get("sha256", ""))[:16]
        lines.append(f"- **{report['name']}** (`{sha}`): {excerpt}")

    return "\n".join(lines) + "\n"


def _slugify_filename(name: str) -> str:
    slug = _SLUG_RE.sub("_", name).strip("._-")
    return slug or "engine"


def _validate_compete_config(config: CompeteConfig) -> None:
    if not config.engines:
        raise ValueError("at least one engine must be specified via --config or --engine")
    if config.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if config.passes < 1:
        raise ValueError("--passes must be >= 1")
    if config.decode_tokens < 1:
        raise ValueError("--decode-tokens must be >= 1")


def _write_compete_outputs(config: CompeteConfig, reports: list[dict[str, Any]], markdown: str) -> None:
    if config.out_dir is not None:
        config.out_dir.mkdir(parents=True, exist_ok=True)
        for report in reports:
            out_file = config.out_dir / f"{_slugify_filename(str(report['name']))}.json"
            out_file.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        summary_file = config.out_dir / "summary.json"
        summary_file.write_text(
            json.dumps({"schema_version": 1, "engines": reports}, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if config.markdown_out is not None:
        config.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        config.markdown_out.write_text(markdown, encoding="utf-8")


async def run_compete_async(
    config: CompeteConfig,
    *,
    monitor: NvmlMonitor | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Run all configured engines sequentially and emit JSON reports + Markdown comparison."""
    _validate_compete_config(config)
    owned_monitor = monitor is None
    if monitor is None:
        monitor = (
            NvmlMonitor.try_open(library_path="__disabled__")
            if config.no_nvml
            else NvmlMonitor.try_open(device_index=config.device_index)
        )

    try:
        idle_vram_mib = monitor.read_snapshot().vram_used_mib if monitor.available else 0.0
        reports = [
            await _run_single_engine(target, config, monitor, idle_vram_mib=idle_vram_mib) for target in config.engines
        ]
    finally:
        if owned_monitor:
            monitor.close()

    markdown = render_comparison_markdown(reports, baseline_engine=config.baseline_engine)
    _write_compete_outputs(config, reports, markdown)
    return reports, markdown


def _resolve_gddr7_bw_gbs(
    explicit_bw: float | None,
    l2_baseline_path: Path | None,
    build_dir: Path,
    *,
    no_probe: bool,
) -> float:
    if explicit_bw is not None:
        return explicit_bw
    if l2_baseline_path is not None:
        doc = load_json(l2_baseline_path)
        roofline = doc.get("prober_roofline")
        if isinstance(roofline, dict) and isinstance(roofline.get("gddr7_bw_gbs"), (int, float)):
            return float(roofline["gddr7_bw_gbs"])
    if not no_probe:
        probe_bin = build_dir / "warp-probe"
        if probe_bin.is_file():
            probe_doc = run_warp_probe(probe_bin)
            roofline = probe_doc.get("prober_roofline")
            if isinstance(roofline, dict) and isinstance(roofline.get("gddr7_bw_gbs"), (int, float)):
                return float(roofline["gddr7_bw_gbs"])
    return 0.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generic config-driven OpenAI HTTP/SSE competitive comparator.")
    parser.add_argument("--config", type=Path, default=None, help="JSON config describing engine targets.")
    parser.add_argument(
        "--engine",
        action="append",
        default=[],
        help="Engine target as JSON object or key=value CSV (repeatable).",
    )
    parser.add_argument(
        "--prefill-lens",
        type=str,
        default="512,4096,32768",
        help="Comma-separated prefill prompt lengths (default: 512,4096,32768).",
    )
    parser.add_argument(
        "--decode-tokens",
        type=int,
        default=DEFAULT_DECODE_TOKENS,
        help=f"Decode generation token count (default: {DEFAULT_DECODE_TOKENS}).",
    )
    parser.add_argument(
        "--batches",
        type=str,
        default="1,4",
        help="Comma-separated decode concurrency batch sizes (default: 1,4).",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup passes per case (default: 1).")
    parser.add_argument("--passes", type=int, default=5, help="Measured passes per case (default: 5).")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-request timeout in seconds.")
    parser.add_argument("--baseline-engine", type=str, default=None, help="Reference engine name for speedup ratios.")
    parser.add_argument("--gddr7-bw-gbs", type=float, default=None, help="Empirical GDDR7 bandwidth (GB/s) for MBU%%.")
    parser.add_argument("--l2-baseline", type=Path, default=None, help="L2 baseline JSON supplying GDDR7 roofline.")
    parser.add_argument(
        "--build",
        type=Path,
        default=REPO_ROOT / "build",
        help="CMake build dir containing warp-probe.",
    )
    parser.add_argument("--no-probe", action="store_true", help="Skip warp-probe lookup for GDDR7 bandwidth.")
    parser.add_argument("--active-weight-bytes", type=int, default=None, help="Override active weight bytes for MBU%%.")
    parser.add_argument("--device", type=int, default=0, help="GPU device index for NVML (default: 0).")
    parser.add_argument("--no-nvml", action="store_true", help="Disable NVML telemetry/VRAM settling.")
    parser.add_argument(
        "--vram-settle-tolerance-mib",
        type=float,
        default=256.0,
        help="Allowed idle VRAM headroom above baseline between sequential engines.",
    )
    parser.add_argument("--vram-settle-timeout", type=float, default=15.0, help="Seconds to wait for VRAM release.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory for per-engine JSON reports.")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Optional path for Markdown comparison table.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if any engine was throttled or had completion token mismatches.",
    )
    return parser


def _resolve_engines_from_args(args: argparse.Namespace) -> tuple[EngineTarget, ...]:
    engines: list[EngineTarget] = []
    if args.config is not None:
        engines.extend(load_engines_from_config(args.config))
    engines.extend(parse_engine_cli_spec(spec) for spec in args.engine)
    if not engines:
        raise ValueError(
            f"no engines provided; pass --config <path.json> or --engine name=warp,model={DEFAULT_L2_MODEL_ID},url=..."
        )
    if len({e.name for e in engines}) != len(engines):
        raise ValueError("duplicate engine names across --config / --engine inputs")
    return tuple(engines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        engines = _resolve_engines_from_args(args)
        gddr7_bw_gbs = _resolve_gddr7_bw_gbs(
            args.gddr7_bw_gbs,
            args.l2_baseline,
            args.build,
            no_probe=args.no_probe,
        )
        config = CompeteConfig(
            engines=engines,
            prefill_lens=_parse_int_csv(args.prefill_lens, "prefill-lens"),
            decode_tokens=args.decode_tokens,
            batches=_parse_int_csv(args.batches, "batches"),
            warmup=args.warmup,
            passes=args.passes,
            timeout_s=args.timeout,
            baseline_engine=args.baseline_engine,
            gddr7_bw_gbs=gddr7_bw_gbs,
            active_weight_bytes=args.active_weight_bytes,
            device_index=args.device,
            no_nvml=args.no_nvml,
            vram_settle_tolerance_mib=args.vram_settle_tolerance_mib,
            vram_settle_timeout_s=args.vram_settle_timeout,
            out_dir=args.out_dir,
            markdown_out=args.markdown_out,
            strict=args.strict,
        )
        reports, markdown = asyncio.run(run_compete_async(config))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(markdown, end="")
    if config.strict:
        for report in reports:
            if report["throttled"] or report["token_count_mismatches"]:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
