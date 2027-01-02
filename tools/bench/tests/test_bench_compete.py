"""Tests for warp_bench.bench_compete."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import socket
import stat
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from warp_bench import bench_compete
from warp_bench.bench_compete import (
    MODEL_FOOTPRINT_SPECS,
    CompeteConfig,
    EngineTarget,
    _build_compete_config_from_args,
    _build_decode_prompt_for_corpus,
    _build_request_payload,
    _EngineRunEnv,
    _fmt_quality,
    _parse_corpora_csv,
    _parse_engine_entry,
    _parse_optional_bool,
    _parse_optional_int_list,
    _parse_optional_pos_int,
    _resolve_mbu,
    _scrape_engine_metrics,
    _split_endpoint_url,
    _validate_compete_config,
    build_parser,
    infer_model_family,
    load_engines_from_config,
    parse_engine_cli_spec,
    render_comparison_markdown,
    resolve_scenario_plan,
    run_compete_async,
)
from warp_bench.bench_serve import compute_decode_mbu_pct
from warp_bench.nvml_helper import NullNvmlBackend, NvmlMonitor, NvmlSnapshot, wait_for_clean_vram
from warp_bench.sse_client import HttpStatusError, KeepAliveHttpClient

_MOCK_OPENAI_ENGINE_SCRIPT = """#!/usr/bin/env python3
import http.server
import json
import signal
import sys
import time

port = int(sys.argv[1])
delay_ms = float(sys.argv[2])
loading_polls = int(sys.argv[3])
short_tokens = int(sys.argv[4])
log_path = sys.argv[5]
state = {"health_polls": 0}

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    def log_message(self, *_args):
        return
    def _send_json(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/health":
            state["health_polls"] += 1
            loaded = state["health_polls"] > loading_polls
            self._send_json(200, {"status": "ok", "loaded": loaded})
        else:
            self._send_json(404, {"error": "not found"})
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\\n")
        max_tokens = int(payload.get("max_tokens", 8))
        gen_count = short_tokens if (short_tokens > 0 and max_tokens > 1) else max_tokens
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def write_chunk(raw):
            self.wfile.write(f"{len(raw):x}\\r\\n".encode("ascii") + raw + b"\\r\\n")
            self.wfile.flush()

        write_chunk(b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\\n\\n')
        for idx in range(gen_count):
            time.sleep(delay_ms / 1000.0)
            frame = {"choices": [{"index": 0, "delta": {"content": f"w{idx} "}}]}
            write_chunk(f"data: {json.dumps(frame, separators=(',', ':'))}\\n\\n".encode("utf-8"))
        write_chunk(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\\n\\n')
        prompt_toks = 512 if max_tokens == 1 else 128
        usage = {
            "choices": [],
            "usage": {"prompt_tokens": prompt_toks, "completion_tokens": gen_count},
        }
        write_chunk(f"data: {json.dumps(usage, separators=(',', ':'))}\\n\\n".encode("utf-8"))
        write_chunk(b"data: [DONE]\\n\\n")
        self.wfile.write(b"0\\r\\n\\r\\n")
        self.wfile.flush()

server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
signal.signal(signal.SIGTERM, lambda *_a: sys.exit(0))
server.serve_forever()
"""


class _ScriptedNvmlBackend:
    def __init__(self, vram_mib: float = 7200.0, reasons: int = 0) -> None:
        self.vram_mib = vram_mib
        self.reasons = reasons
        self._active = False

    def read_snapshot(self, pid: int | None = None) -> NvmlSnapshot:
        used = self.vram_mib if pid is not None else 200.0
        return NvmlSnapshot(
            sm_clock_mhz=2760,
            mem_clock_mhz=13801,
            power_w=135.0,
            temp_c=60,
            clocks_event_reasons=self.reasons if pid is not None else 0,
            vram_used_mib=used,
            vram_free_mib=16000.0 - used,
            vram_total_mib=16000.0,
        )

    def close(self) -> None:
        return


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_mock_engine_script(tmp_path: Path) -> Path:
    script = tmp_path / "mock_engine.py"
    script.write_text(_MOCK_OPENAI_ENGINE_SCRIPT, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_bench_compete_two_engines_with_basalt_loaded_polling_and_ratios(tmp_path: Path) -> None:
    script = _write_mock_engine_script(tmp_path)
    port_warp = _pick_free_port()
    port_basalt = _pick_free_port()
    warp_log = tmp_path / "warp_reqs.jsonl"
    basalt_log = tmp_path / "basalt_reqs.jsonl"

    config_path = tmp_path / "compete.json"
    config_doc = {
        "engines": [
            {
                "name": "warp",
                "model": "gemma4:12b-it-qat",
                "url": f"http://127.0.0.1:{port_warp}",
                "cmd": [sys.executable, str(script), str(port_warp), "2.0", "0", "0", str(warp_log)],
                "version_cmd": [sys.executable, "-c", "print('warp 0.1.0')"],
                "quant_label": "INT4_SYM_G32",
                "extra_body": {"enable_thinking": False, "seed": 42},
            },
            {
                "name": "basalt",
                "model": "gemma4:12b-it-qat",
                "url": f"http://127.0.0.1:{port_basalt}",
                "health_url": f"http://127.0.0.1:{port_basalt}/health",
                "cmd": [sys.executable, str(script), str(port_basalt), "6.0", "2", "0", str(basalt_log)],
                "version_cmd": [sys.executable, "-c", "print('basalt 0.9.1')"],
                "quant_label": "Q4_K_M",
                "extra_body": {"enable_thinking": False},
            },
        ]
    }
    config_path.write_text(json.dumps(config_doc), encoding="utf-8")

    out_dir = tmp_path / "reports"
    md_out = tmp_path / "comparison.md"
    engines = load_engines_from_config(config_path)
    assert [e.name for e in engines] == ["warp", "basalt"]

    fake_monitor = NvmlMonitor(_ScriptedNvmlBackend(vram_mib=7300.0, reasons=0))
    cfg = CompeteConfig(
        engines=engines,
        prefill_lens=(512,),
        decode_tokens=6,
        batches=(1, 2),
        warmup=1,
        passes=2,
        gddr7_bw_gbs=420.1,
        out_dir=out_dir,
        markdown_out=md_out,
    )
    reports, markdown = asyncio.run(run_compete_async(cfg, monitor=fake_monitor))

    assert len(reports) == 2
    warp_rep, basalt_rep = reports
    assert warp_rep["version"] == "warp 0.1.0"
    assert basalt_rep["version"] == "basalt 0.9.1"
    assert warp_rep["throttled"] is False
    assert basalt_rep["throttled"] is False
    assert warp_rep["token_count_mismatches"] == []
    assert basalt_rep["token_count_mismatches"] == []
    assert warp_rep["parity"]["sha256"] == basalt_rep["parity"]["sha256"]

    # Verify per-engine JSONs and summary written cleanly.
    assert (out_dir / "warp.json").is_file()
    assert (out_dir / "basalt.json").is_file()
    assert (out_dir / "summary.json").is_file()
    assert md_out.is_file()

    # Verify cold prefill nonces are unique across passes and extra_body merged.
    warp_reqs = [json.loads(line) for line in warp_log.read_text(encoding="utf-8").splitlines()]
    assert all(req.get("seed") == 42 for req in warp_reqs)
    pp_prompts = [req["messages"][0]["content"] for req in warp_reqs if req["max_tokens"] == 1]
    assert len(pp_prompts) == 3  # 1 warmup + 2 passes
    assert len(set(pp_prompts)) == 3

    # Warp (2ms/tok) should be clearly faster than basalt (6ms/tok) with multiplication-sign ratios in Markdown.
    warp_tg1 = next(c for c in warp_rep["cases"] if c["id"] == "tg6_b1")
    basalt_tg1 = next(c for c in basalt_rep["cases"] if c["id"] == "tg6_b1")
    assert warp_tg1["tok_s_p50"] > basalt_tg1["tok_s_p50"] * 1.5
    assert warp_tg1["mbu_pct"] is not None
    assert warp_tg1["mbu_pct"] > 0.0
    assert "### Speedup Ratios (`warp` vs `basalt`)" in markdown
    assert "\u00d7" in markdown


def test_bench_compete_strict_flags_token_mismatch_and_throttling(tmp_path: Path) -> None:
    script = _write_mock_engine_script(tmp_path)
    port = _pick_free_port()
    log_path = tmp_path / "short_reqs.jsonl"

    # Mock engine emits only 3 tokens when 6 are requested -> token_count_mismatch=True.
    cfg_path = tmp_path / "short.json"
    cfg_path.write_text(
        json.dumps(
            [
                {
                    "name": "short_engine",
                    "model": "gemma4:12b-it-qat",
                    "url": f"http://127.0.0.1:{port}",
                    "cmd": [sys.executable, str(script), str(port), "1.0", "0", "3", str(log_path)],
                }
            ]
        ),
        encoding="utf-8",
    )
    rc = bench_compete.main(
        [
            "--config",
            str(cfg_path),
            "--prefill-lens",
            "",
            "--decode-tokens",
            "6",
            "--batches",
            "1",
            "--warmup",
            "0",
            "--passes",
            "1",
            "--no-nvml",
            "--no-probe",
            "--strict",
        ]
    )
    assert rc == 1

    # Throttled NVML backend marks report throttled=True.
    port2 = _pick_free_port()
    target = EngineTarget(
        name="hot_engine",
        model="gemma4:12b-it-qat",
        url=f"http://127.0.0.1:{port2}",
        cmd=(sys.executable, str(script), str(port2), "1.0", "0", "0", str(tmp_path / "hot.jsonl")),
    )
    throttled_mon = NvmlMonitor(_ScriptedNvmlBackend(vram_mib=7400.0, reasons=0x40))
    reports, md = asyncio.run(
        run_compete_async(
            CompeteConfig(engines=(target,), prefill_lens=(), decode_tokens=4, batches=(1,), warmup=0, passes=1),
            monitor=throttled_mon,
        )
    )
    assert reports[0]["throttled"] is True
    assert "| hot_engine |" in md
    assert "| YES |" in md


def test_parse_engine_specs_and_markdown_ratio_math() -> None:
    t_kv = parse_engine_cli_spec("name=warp,model=gemma4:12b-it-qat,url=http://127.0.0.1:8080,quant_label=INT4")
    assert t_kv.name == "warp"
    assert t_kv.quant_label == "INT4"

    t_json = parse_engine_cli_spec(
        json.dumps({"name": "basalt", "model": "gemma4:12b-it-qat", "url": "http://127.0.0.1:8081"})
    )
    assert t_json.name == "basalt"

    with pytest.raises(ValueError, match="expected key=value"):
        parse_engine_cli_spec("not_a_pair")

    def make_rep(
        name: str,
        tok_s: float,
        ttft: float,
        itl: float,
        vram: float,
        *,
        rss: float = 4000.0,
        tau: float | None = None,
    ) -> dict[str, Any]:
        return {
            "name": name,
            "model": "gemma4:12b-it-qat",
            "quant_label": "4bit",
            "version": "1.0",
            "vram_peak_mib": vram,
            "rss_peak_mib": rss,
            "throttled": False,
            "parity": {"sha256": "abcdef0123456789", "excerpt": "hello"},
            "cases": [
                {
                    "id": "tg256_b1",
                    "tok_s_p50": tok_s,
                    "ttft_p50_ms": ttft,
                    "itl_p50_ms": itl,
                    "itl_p95_ms": itl * 1.1,
                    "mbu_pct": 80.0,
                    "vram_peak_mib": vram,
                    "rss_peak_mib": rss,
                    "mean_accepted_per_step": tau,
                    "drafter_ms_per_step": 1.5 if tau is not None else None,
                    "completion_tokens": 256,
                    "expected_completion_tokens": 256,
                    "token_count_mismatch": False,
                }
            ],
        }

    md = render_comparison_markdown(
        [
            make_rep("warp", 100.0, 20.0, 10.0, 7000.0, rss=3000.0),
            make_rep("basalt", 50.0, 40.0, 20.0, 7000.0, rss=6000.0),
        ],
        baseline_engine="basalt",
    )
    assert "| tg256_b1 | 2.00\u00d7 | 2.00\u00d7 | 2.00\u00d7 | 2.00\u00d7 | 1.00\u00d7 | 0.50\u00d7 |" in md

    md_spec = render_comparison_markdown(
        [
            make_rep("warp", 150.0, 20.0, 6.0, 7400.0, rss=3200.0, tau=3.0),
            make_rep("basalt", 100.0, 40.0, 12.0, 7400.0, rss=6400.0, tau=2.0),
        ],
        baseline_engine="basalt",
    )
    expected_spec_row = (
        "| tg256_b1 | 1.50\u00d7 | 2.00\u00d7 | 2.00\u00d7 | 2.00\u00d7 | 1.00\u00d7 | 0.50\u00d7 | 1.50\u00d7 |"
    )
    assert expected_spec_row in md_spec
    assert "\u03c4 (tok/step)" in md_spec


def test_extra_body_cannot_overwrite_invariants_but_overrides_optional_keys() -> None:
    target = EngineTarget(
        name="vllm",
        model="gemma4:12b-it-qat",
        url="http://127.0.0.1:8000",
        extra_body={
            "model": "hijacked-model",
            "messages": [{"role": "system", "content": "hijacked"}],
            "max_tokens": 9999,
            "stream": False,
            "temperature": 0.2,
            "enable_thinking": True,
            "stream_options": {"include_usage": False},
            "chat_template_kwargs": {"enable_thinking": False},
            "seed": 123,
            "ignore_eos": True,
        },
    )
    payload = _build_request_payload(target, "exact harness prompt", max_tokens=256)
    # Harness invariants must never be overwritten by extra_body.
    assert payload["model"] == "gemma4:12b-it-qat"
    assert payload["messages"] == [{"role": "user", "content": "exact harness prompt"}]
    assert payload["max_tokens"] == 256
    assert payload["stream"] is True
    # Optional overrides and engine-specific keys are preserved.
    assert payload["temperature"] == 0.2
    assert payload["enable_thinking"] is True
    assert payload["stream_options"] == {"include_usage": False}
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["seed"] == 123
    assert payload["ignore_eos"] is True


class _CoolingNvmlBackend:
    def __init__(self, idle_snapshots: list[NvmlSnapshot]) -> None:
        self._idle_snapshots = list(idle_snapshots)
        self._idle_idx = 0
        self.idle_polls = 0

    def read_snapshot(self, pid: int | None = None) -> NvmlSnapshot:
        if pid is not None:
            return NvmlSnapshot(2760, 13801, 130.0, 60, 0, 7200.0, 8800.0, 16000.0)
        self.idle_polls += 1
        snap = self._idle_snapshots[min(self._idle_idx, len(self._idle_snapshots) - 1)]
        self._idle_idx += 1
        return snap

    def close(self) -> None:
        return


def test_inter_engine_cooldown_waits_for_thermal_throttle_to_clear() -> None:
    # VRAM is already low (200 MiB), but GPU is thermally throttled (0x40) for first two polls.
    cooling = _CoolingNvmlBackend(
        [
            NvmlSnapshot(1800, 13801, 80.0, 84, 0x40, 200.0),
            NvmlSnapshot(2100, 13801, 50.0, 78, 0x20, 200.0),
            NvmlSnapshot(2700, 13801, 25.0, 62, 0x00, 200.0),
        ]
    )
    snap = wait_for_clean_vram(NvmlMonitor(cooling), max_used_mib=400.0, timeout_s=1.0, poll_interval_s=0.01)
    assert snap.clocks_event_reasons == 0
    assert cooling.idle_polls == 3

    # Persistent thermal throttle past timeout raises RuntimeError.
    still_hot = _CoolingNvmlBackend([NvmlSnapshot(1800, 13801, 90.0, 86, 0x40, 200.0)])
    with pytest.raises(RuntimeError, match="throttled"):
        wait_for_clean_vram(NvmlMonitor(still_hot), max_used_mib=400.0, timeout_s=0.03, poll_interval_s=0.01)


def test_bench_compete_prefill_self_calibration_and_large_stderr(tmp_path: Path) -> None:
    script = tmp_path / "calibrating_engine.py"
    script.write_text(
        """#!/usr/bin/env python3
import http.server
import json
import signal
import sys

port = int(sys.argv[1])
log_path = sys.argv[2]

# Emit >128 KiB on stderr to verify TemporaryFile avoids 64 KiB pipe deadlock.
sys.stderr.write("E" * (160 * 1024) + "\\n")
sys.stderr.flush()

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_args):
        return
    def do_GET(self):
        body = b'{"status":"ok","loaded":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\\n")
        content = payload["messages"][0]["content"]
        # Simulate +14 chat-template tokens on top of whitespace-delimited words.
        prompt_toks = len(content.split()) + 14
        body = (
            b'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\\n\\n'
            + f'data: {{"choices":[],"usage":{{"prompt_tokens":{prompt_toks},"completion_tokens":1}}}}\\n\\n'.encode()
            + b'data: [DONE]\\n\\n'
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
signal.signal(signal.SIGTERM, lambda *_a: sys.exit(0))
server.serve_forever()
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)

    port = _pick_free_port()
    log_path = tmp_path / "cal_reqs.jsonl"
    target = EngineTarget(
        name="cal_engine",
        model="gemma4:12b-it-qat",
        url=f"http://127.0.0.1:{port}",
        cmd=(sys.executable, str(script), str(port), str(log_path)),
    )
    reports, _ = asyncio.run(
        run_compete_async(
            CompeteConfig(
                engines=(target,),
                prefill_lens=(512,),
                decode_tokens=4,
                batches=(),
                warmup=1,
                passes=2,
                no_nvml=True,
            )
        )
    )
    pp_case = next(c for c in reports[0]["cases"] if c["id"] == "pp512")
    assert pp_case["prompt_tokens_observed"] == 512
    reqs = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    pp_reqs = [r for r in reqs if r["max_tokens"] == 1]
    assert len(pp_reqs) == 4  # 1 initial warmup + 1 re-check + 2 measured passes
    assert len({r["messages"][0]["content"] for r in pp_reqs}) == 4
    for r in pp_reqs[-2:]:
        assert len(r["messages"][0]["content"].split()) + 14 == 512


_MOCK_SPEC_MOE_ENGINE_SCRIPT = """#!/usr/bin/env python3
import http.server
import json
import signal
import sys
import time

port = int(sys.argv[1])
delay_ms = float(sys.argv[2])
accepted_per_req = int(sys.argv[3])
log_path = sys.argv[4]
counters = {
    "draft": 0,
    "accepted": 0,
    "verify": 0,
    "suffix": 0,
    "drafter_us": 0,
    "moe_gpu_us": 0,
    "moe_cpu_us": 0,
    "moe_cold": 0,
}

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    def log_message(self, *_args):
        return
    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/health":
            self._send(200, "application/json", b'{"status":"ok","loaded":true}')
        elif self.path == "/metrics":
            prom = "\\n".join([
                f"warp_engine_spec_draft_tokens_total {counters['draft']}",
                f"warp_engine_spec_accepted_tokens_total {counters['accepted']}",
                f"warp_engine_spec_verify_steps_total {counters['verify']}",
                f"warp_engine_spec_suffix_hits_total {counters['suffix']}",
                f"warp_engine_spec_drafter_time_us_total {counters['drafter_us']}",
                f"warp_engine_moe_gpu_time_us_total {counters['moe_gpu_us']}",
                f"warp_engine_moe_cpu_time_us_total {counters['moe_cpu_us']}",
                f"warp_engine_moe_cold_experts_total {counters['moe_cold']}",
                "warp_engine_vram_moe_bytes 8589934592",
                'warp_model_vram_moe_bytes{model="gemma4:26b-a4b-it-qat"} 8589934592',
                'warp_model_moe_hot_experts{model="gemma4:26b-a4b-it-qat"} 2880',
                'warp_model_moe_total_experts{model="gemma4:26b-a4b-it-qat"} 3840',
            ]) + "\\n"
            self._send(200, "text/plain", prom.encode("utf-8"))
        else:
            self._send(404, "application/json", b'{"error":"not found"}')
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\\n")
        max_tokens = int(payload.get("max_tokens", 6))
        if max_tokens > 1:
            counters["draft"] += 25
            counters["accepted"] += accepted_per_req
            counters["verify"] += 5
            counters["suffix"] += 2
            counters["drafter_us"] += 10000
            counters["moe_gpu_us"] += 75000
            counters["moe_cpu_us"] += 25000
            counters["moe_cold"] += 16
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        def write_chunk(raw):
            self.wfile.write(f"{len(raw):x}\\r\\n".encode("ascii") + raw + b"\\r\\n")
            self.wfile.flush()
        write_chunk(b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\\n\\n')
        for idx in range(max_tokens):
            time.sleep(delay_ms / 1000.0)
            frame = {"choices": [{"index": 0, "delta": {"content": f"t{idx} "}}]}
            write_chunk(f"data: {json.dumps(frame, separators=(',', ':'))}\\n\\n".encode("utf-8"))
        write_chunk(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\\n\\n')
        prompt_toks = 64 if max_tokens == 1 else 160
        usage = {"choices": [], "usage": {"prompt_tokens": prompt_toks, "completion_tokens": max_tokens}}
        write_chunk(f"data: {json.dumps(usage, separators=(',', ':'))}\\n\\n".encode("utf-8"))
        write_chunk(b"data: [DONE]\\n\\n")
        self.wfile.write(b"0\\r\\n\\r\\n")
        self.wfile.flush()

server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
signal.signal(signal.SIGTERM, lambda *_a: sys.exit(0))
server.serve_forever()
"""


def test_scenario_plan_resolution_model_family_inference_and_validation() -> None:
    dummy_target = EngineTarget(name="warp", model="gemma4:12b-it-qat", url="http://127.0.0.1:8080")
    p1 = resolve_scenario_plan(CompeteConfig(engines=(dummy_target,), scenario="1"))
    assert p1.scenario_id == "scenario_1_dense_non_mtp"
    assert p1.prefill_lens == (512, 4096, 32768)
    assert p1.batches == (1, 4)
    assert p1.corpora == ("default",)

    p1_spec = resolve_scenario_plan(CompeteConfig(engines=(dummy_target,), scenario="1", include_speculative=True))
    assert p1_spec.scenario_id == "scenario_1_dense_mtp"
    assert p1_spec.corpora == ("default", "prose", "code")

    p1_mtp = resolve_scenario_plan(CompeteConfig(engines=(dummy_target,), scenario="1_mtp"))
    assert p1_mtp.scenario_id == "scenario_1_dense_mtp"
    assert p1_mtp.corpora == ("prose", "code")

    p2 = resolve_scenario_plan(CompeteConfig(engines=(dummy_target,), scenario="2"))
    assert p2.scenario_id == "scenario_2_moe_26b"
    assert p2.prefill_lens == (4096, 32768)
    assert p2.batches == (1, 2)
    assert p2.corpora == ("prose", "code")

    assert infer_model_family("gemma4:12b-it-qat") == "gemma4_12b"
    assert infer_model_family("gemma4:26b-a4b-it-qat") == "gemma4_26b"
    assert infer_model_family("qwen4:35b-a3b") == "qwen4_35b"
    assert infer_model_family("custom:7b") is None

    with pytest.raises(ValueError, match="unsupported --scenario"):
        resolve_scenario_plan(CompeteConfig(engines=(dummy_target,), scenario="99"))
    with pytest.raises(ValueError, match="unsupported corpus"):
        resolve_scenario_plan(CompeteConfig(engines=(dummy_target,), scenario="1", corpora=("poetry",)))
    with pytest.raises(ValueError, match="unsupported model_family"):
        parse_engine_cli_spec(
            json.dumps(
                {
                    "name": "x",
                    "model": "m",
                    "url": "http://127.0.0.1:8080",
                    "model_family": "unknown_family",
                }
            )
        )
    with pytest.raises(ValueError, match="must be > 0"):
        parse_engine_cli_spec(
            json.dumps(
                {
                    "name": "x",
                    "model": "m",
                    "url": "http://127.0.0.1:8080",
                    "active_weight_bytes_per_token": 0,
                }
            )
        )


def _write_mock_spec_moe_script(tmp_path: Path) -> Path:
    script = tmp_path / "mock_spec_moe.py"
    script.write_text(_MOCK_SPEC_MOE_ENGINE_SCRIPT, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_bench_compete_scenario_2_moe_26b_metrics_ram_and_quality(tmp_path: Path) -> None:
    script = _write_mock_spec_moe_script(tmp_path)
    port_warp = _pick_free_port()
    port_basalt = _pick_free_port()

    warp_qual_path = tmp_path / "warp_eval_26b.json"
    warp_qual_path.write_text(
        json.dumps(
            {
                "mode": "forced-score",
                "passed": True,
                "ref_ppl": 7.12,
                "got_ppl": 7.14,
                "forced_score": {"mean_abs_nats": 0.0285, "passed": True},
            }
        ),
        encoding="utf-8",
    )
    basalt_qual_path = tmp_path / "basalt_eval_26b.json"
    basalt_qual_path.write_text(
        json.dumps({"passed": True, "ppl": 7.19, "forced_score_agreement": 0.0312}),
        encoding="utf-8",
    )

    cfg_path = tmp_path / "scenario2.json"
    cfg_path.write_text(
        json.dumps(
            {
                "scenario": "2",
                "baseline_engine": "basalt",
                "prefill_lens": [64],
                "decode_tokens": 6,
                "batches": [1, 2],
                "engines": [
                    {
                        "name": "warp",
                        "model": "gemma4:26b-a4b-it-qat",
                        "model_family": "gemma4_26b",
                        "url": f"http://127.0.0.1:{port_warp}",
                        "cmd": [sys.executable, str(script), str(port_warp), "2.0", "15", str(tmp_path / "w.jsonl")],
                        "version_cmd": [sys.executable, "-c", "print('warp 0.3.0')"],
                        "quant_label": "INT4_SYM_G32",
                        "scrape_warp_metrics": True,
                        "quality_report_json": str(warp_qual_path),
                    },
                    {
                        "name": "basalt",
                        "model": "gemma4:26b-a4b-it-qat",
                        "active_weight_bytes_per_token": 2_600_000_000,
                        "url": f"http://127.0.0.1:{port_basalt}",
                        "metrics_url": f"http://127.0.0.1:{port_basalt}/metrics",
                        "cmd": [sys.executable, str(script), str(port_basalt), "4.0", "10", str(tmp_path / "b.jsonl")],
                        "version_cmd": [sys.executable, "-c", "print('basalt v0.8.0')"],
                        "quant_label": "Q4_0",
                        "quality_report_json": str(basalt_qual_path),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "s2_reports"
    md_out = tmp_path / "s2_compare.md"
    rc = bench_compete.main(
        [
            "--config",
            str(cfg_path),
            "--warmup",
            "0",
            "--passes",
            "2",
            "--gddr7-bw-gbs",
            "420.1",
            "--no-nvml",
            "--no-probe",
            "--out-dir",
            str(out_dir),
            "--markdown-out",
            str(md_out),
            "--strict",
        ]
    )
    assert rc == 0

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["scenario"] == "scenario_2_moe_26b"
    warp_rep, basalt_rep = summary["engines"]
    assert warp_rep["model_family"] == "gemma4_26b"
    assert warp_rep["rss_peak_mib"] > 0.0
    assert basalt_rep["rss_peak_mib"] > 0.0
    assert warp_rep["quality"]["forced_score_mean_abs_nats"] == pytest.approx(0.0285)
    assert basalt_rep["quality"]["got_ppl"] == pytest.approx(7.19)
    assert [c["id"] for c in warp_rep["cases"]] == [
        "pp64",
        "tg6_b1_prose",
        "tg6_b1_code",
        "tg6_b2_prose",
        "tg6_b2_code",
    ]
    warp_code = next(c for c in warp_rep["cases"] if c["id"] == "tg6_b1_code")
    basalt_code = next(c for c in basalt_rep["cases"] if c["id"] == "tg6_b1_code")
    assert warp_code["mean_accepted_per_step"] == pytest.approx(4.0)
    assert basalt_code["mean_accepted_per_step"] == pytest.approx(3.0)
    assert warp_code["drafter_ms_per_step"] == pytest.approx(2.0)
    assert warp_code["moe_gpu_pct"] == pytest.approx(75.0)
    assert warp_code["moe_cpu_pct"] == pytest.approx(25.0)
    assert warp_code["vram_moe_mib"] == pytest.approx(8192.0)
    assert warp_code["mbu_pct"] is not None
    assert basalt_code["mbu_pct"] is not None

    md = md_out.read_text(encoding="utf-8")
    assert "## Competitive Comparison \u2014 Scenario 2 (MoE Spilled / Resident)" in md
    assert "Peak RAM (MiB)" in md
    assert "fsa=0.0285 nats, ppl=7.140" in md
    assert "75.0% / 25.0%" in md
    assert "\u03c4 (warp/basalt)" in md
    assert "1.33\u00d7" in md


def test_bench_compete_scenario_1_include_speculative_uses_real_corpora(tmp_path: Path) -> None:
    script = _write_mock_spec_moe_script(tmp_path)
    port_s1 = _pick_free_port()
    s1_log = tmp_path / "s1_mtp.jsonl"
    s1_target = EngineTarget(
        name="warp_12b",
        model="gemma4:12b-it-qat",
        url=f"http://127.0.0.1:{port_s1}",
        cmd=(sys.executable, str(script), str(port_s1), "1.0", "15", str(s1_log)),
        scrape_warp_metrics=True,
    )
    s1_reports, s1_md = asyncio.run(
        run_compete_async(
            CompeteConfig(
                engines=(s1_target,),
                scenario="1",
                include_speculative=True,
                prefill_lens=(),
                decode_tokens=4,
                batches=(1,),
                warmup=0,
                passes=1,
                no_nvml=True,
            )
        )
    )
    assert s1_reports[0]["scenario"] == "scenario_1_dense_mtp"
    assert [c["id"] for c in s1_reports[0]["cases"]] == ["tg4_b1", "tg4_b1_prose", "tg4_b1_code"]
    assert "Scenario 1 (Dense + MTP)" in s1_md
    s1_reqs = [json.loads(line) for line in s1_log.read_text(encoding="utf-8").splitlines()]
    s1_prompts = [str(r["messages"][0]["content"]) for r in s1_reqs]
    assert any("Technical review request #" in p for p in s1_prompts)
    assert any("Engineering task #" in p and "```" in p for p in s1_prompts)


def test_bench_compete_model_family_precedence_and_plan_default_fallback(tmp_path: Path) -> None:
    # 1) _resolve_mbu precedence: target.model_family > config.model_family > infer > plan.default_model_family
    opaque_target = EngineTarget(name="opaque", model="local-gguf-model", url="http://127.0.0.1:9")
    cfg_with_family = CompeteConfig(
        engines=(opaque_target,),
        scenario="2",
        model_family="qwen4_35b",
        decode_tokens=128,
        gddr7_bw_gbs=420.0,
    )
    plan_with_family = resolve_scenario_plan(cfg_with_family)
    env_cfg = _EngineRunEnv(
        client=KeepAliveHttpClient(opaque_target.url),
        monitor=NvmlMonitor(NullNvmlBackend()),
        target=opaque_target,
        config=cfg_with_family,
        plan=plan_with_family,
        pid=None,
    )
    qwen_spec = MODEL_FOOTPRINT_SPECS["qwen4_35b"]
    expected_qwen_mbu = compute_decode_mbu_pct(
        100.0, 420.0, qwen_spec.active_weight_bytes_per_token, qwen_spec.kv_bytes_per_seq(192), 1
    )
    assert _resolve_mbu(env_cfg, tok_s_p50=100.0, batch_size=1, prompt_tokens=128) == pytest.approx(expected_qwen_mbu)

    # Without target.model_family or config.model_family, opaque model falls back to plan.default_model_family.
    cfg_default = CompeteConfig(
        engines=(opaque_target,),
        scenario="2",
        decode_tokens=128,
        gddr7_bw_gbs=420.0,
    )
    plan_default = resolve_scenario_plan(cfg_default)
    env_default = _EngineRunEnv(
        client=KeepAliveHttpClient(opaque_target.url),
        monitor=NvmlMonitor(NullNvmlBackend()),
        target=opaque_target,
        config=cfg_default,
        plan=plan_default,
        pid=None,
    )
    g26_spec = MODEL_FOOTPRINT_SPECS["gemma4_26b"]
    expected_26b_mbu = compute_decode_mbu_pct(
        100.0, 420.0, g26_spec.active_weight_bytes_per_token, g26_spec.kv_bytes_per_seq(192), 1
    )
    assert _resolve_mbu(env_default, tok_s_p50=100.0, batch_size=1, prompt_tokens=128) == pytest.approx(
        expected_26b_mbu
    )

    # 2) End-to-end report JSON emits effective model_family from config.model_family / plan.default_model_family.
    script = _write_mock_spec_moe_script(tmp_path)
    port_a = _pick_free_port()
    target_a = EngineTarget(
        name="engine_a",
        model="local-gguf-model",
        url=f"http://127.0.0.1:{port_a}",
        cmd=(sys.executable, str(script), str(port_a), "1.0", "15", str(tmp_path / "a.jsonl")),
    )
    reports_cfg, _ = asyncio.run(
        run_compete_async(
            CompeteConfig(
                engines=(target_a,),
                scenario="2",
                model_family="qwen4_35b",
                prefill_lens=(),
                decode_tokens=4,
                batches=(1,),
                corpora=("prose",),
                warmup=0,
                passes=1,
                gddr7_bw_gbs=420.0,
                no_nvml=True,
            )
        )
    )
    assert reports_cfg[0]["model_family"] == "qwen4_35b"
    assert reports_cfg[0]["cases"][0]["mbu_pct"] is not None

    port_b = _pick_free_port()
    target_b = EngineTarget(
        name="engine_b",
        model="local-gguf-model",
        url=f"http://127.0.0.1:{port_b}",
        cmd=(sys.executable, str(script), str(port_b), "1.0", "15", str(tmp_path / "b.jsonl")),
    )
    reports_plan, _ = asyncio.run(
        run_compete_async(
            CompeteConfig(
                engines=(target_b,),
                scenario="2",
                prefill_lens=(),
                decode_tokens=4,
                batches=(1,),
                corpora=("prose",),
                warmup=0,
                passes=1,
                gddr7_bw_gbs=420.0,
                no_nvml=True,
            )
        )
    )
    assert reports_plan[0]["model_family"] == "gemma4_26b"
    assert reports_plan[0]["cases"][0]["mbu_pct"] is not None


def test_bench_compete_parsing_helpers_and_formatting() -> None:
    assert _parse_corpora_csv("prose, code, prose") == ("prose", "code")
    with pytest.raises(ValueError, match="empty entries"):
        _parse_corpora_csv("prose, ")
    with pytest.raises(ValueError, match="unsupported --corpora"):
        _parse_corpora_csv("prose,invalid")

    with pytest.raises(ValueError, match="must be a positive integer"):
        _parse_optional_pos_int({"name": "e", "pid": True}, "pid")

    for raw_true in (True, "true", "1", "YES"):
        assert _parse_optional_bool({"name": "e", "flag": raw_true}, "flag") is True
    for raw_false in (False, "false", "0", "no"):
        assert _parse_optional_bool({"name": "e", "flag": raw_false}, "flag") is False
    with pytest.raises(ValueError, match="must be a boolean"):
        _parse_optional_bool({"name": "e", "flag": "maybe"}, "flag")
    with pytest.raises(ValueError, match="must be a boolean"):
        _parse_optional_bool({"name": "e", "flag": 2}, "flag")

    with pytest.raises(ValueError, match="missing non-empty string 'model'"):
        _parse_engine_entry({"name": "e", "model": "", "url": "http://127.0.0.1:8000"})
    with pytest.raises(ValueError, match="'extra_body' must be a JSON object"):
        _parse_engine_entry({"name": "e", "model": "m", "url": "http://127.0.0.1:8000", "extra_body": []})
    with pytest.raises(ValueError, match="'env' must be a string-to-string object"):
        _parse_engine_entry({"name": "e", "model": "m", "url": "http://127.0.0.1:8000", "env": {"K": 1}})

    assert "```" not in _build_decode_prompt_for_corpus("prose", nonce=1, slot=0)
    assert "```" in _build_decode_prompt_for_corpus("code", nonce=1, slot=0)
    assert _build_decode_prompt_for_corpus("decode", nonce=1, slot=0)

    assert _split_endpoint_url("http://127.0.0.1:8000", None, "/metrics") == ("http://127.0.0.1:8000", "/metrics")
    assert _split_endpoint_url("http://127.0.0.1:8000", "/prom", "/metrics") == ("http://127.0.0.1:8000", "/prom")
    assert _split_endpoint_url("http://127.0.0.1:8000", "http://127.0.0.1:9000/prom?fmt=1", "/metrics") == (
        "http://127.0.0.1:9000",
        "/prom?fmt=1",
    )

    assert _fmt_quality(None) == "-"
    assert _fmt_quality({}) == "-"
    assert _fmt_quality({"got_ppl": 7.5, "passed": False}) == "ppl=7.500, FAIL"


def test_bench_compete_config_validation_and_arg_building(tmp_path: Path) -> None:
    assert _parse_optional_int_list([64, 128], "prefill_lens") == (64, 128)
    with pytest.raises(ValueError, match="must be a list of positive integers"):
        _parse_optional_int_list([True], "prefill_lens")
    with pytest.raises(ValueError, match="must be a list of positive integers"):
        _parse_optional_int_list("64", "prefill_lens")

    dummy_target = EngineTarget(name="w", model="m", url="http://127.0.0.1:8000")
    bad_configs = [
        (CompeteConfig(engines=()), "at least one engine"),
        (CompeteConfig(engines=(dummy_target,), warmup=-1), "--warmup"),
        (CompeteConfig(engines=(dummy_target,), passes=0), "--passes"),
        (CompeteConfig(engines=(dummy_target,), decode_tokens=0), "--decode-tokens"),
        (CompeteConfig(engines=(dummy_target,), model_family="bad_family"), "unsupported --model-family"),
    ]
    for bad_cfg, pattern in bad_configs:
        with pytest.raises(ValueError, match=pattern):
            _validate_compete_config(bad_cfg)

    cfg_path = tmp_path / "meta.json"
    cfg_path.write_text(
        json.dumps(
            {
                "scenario": "2",
                "active_weight_bytes_per_token": 2_500_000_000,
                "model_family": "gemma4_26b",
                "baseline_engine": "warp",
                "engines": [{"name": "warp", "model": "m", "url": "http://127.0.0.1:8000"}],
            }
        ),
        encoding="utf-8",
    )
    parsed_args = build_parser().parse_args(
        ["--config", str(cfg_path), "--corpora", "prose,code", "--no-probe", "--no-nvml"]
    )
    built = _build_compete_config_from_args(parsed_args)
    assert built.active_weight_bytes == 2_500_000_000
    assert built.corpora == ("prose", "code")
    assert built.model_family == "gemma4_26b"
    assert built.baseline_engine == "warp"

    empty_args = build_parser().parse_args(["--no-probe", "--no-nvml"])
    with pytest.raises(ValueError, match="no engines provided"):
        _build_compete_config_from_args(empty_args)

    dup_args = build_parser().parse_args(
        [
            "--config",
            str(cfg_path),
            "--engine",
            "name=warp,model=m,url=http://127.0.0.1:8001",
            "--no-probe",
            "--no-nvml",
        ]
    )
    with pytest.raises(ValueError, match="duplicate engine names"):
        _build_compete_config_from_args(dup_args)


def test_bench_compete_scrape_metrics_cross_origin_and_errors(tmp_path: Path) -> None:
    script = _write_mock_spec_moe_script(tmp_path)
    metrics_port = _pick_free_port()
    dead_port = _pick_free_port()
    log_path = tmp_path / "metrics_origin.jsonl"
    metrics_target = EngineTarget(
        name="warp_x",
        model="gemma4:26b-a4b-it-qat",
        url="http://127.0.0.1:1",
        metrics_url=f"http://127.0.0.1:{metrics_port}/metrics",
        cmd=(sys.executable, str(script), str(metrics_port), "1.0", "10", str(log_path)),
    )

    async def exercise_scrape() -> tuple[Any, Any, Any]:
        proc = await asyncio.create_subprocess_exec(*metrics_target.cmd)
        try:
            async with KeepAliveHttpClient(f"http://127.0.0.1:{metrics_port}", timeout_s=5.0) as health_client:
                for _ in range(50):
                    with contextlib.suppress(OSError):
                        status, _ = await health_client.get_text("/health")
                        if status == 200:
                            break
                    await asyncio.sleep(0.05)

            cfg = CompeteConfig(engines=(metrics_target,), scenario="2", no_nvml=True)
            plan = resolve_scenario_plan(cfg)
            monitor = NvmlMonitor(NullNvmlBackend())
            async with KeepAliveHttpClient("http://127.0.0.1:1", timeout_s=1.0) as client:
                env_ok = _EngineRunEnv(
                    client=client, monitor=monitor, target=metrics_target, config=cfg, plan=plan, pid=None
                )
                snap_ok = await _scrape_engine_metrics(env_ok)

                bad_path_target = EngineTarget(
                    name="warp_404",
                    model="gemma4:26b-a4b-it-qat",
                    url="http://127.0.0.1:1",
                    metrics_url=f"http://127.0.0.1:{metrics_port}/missing",
                )
                env_404 = _EngineRunEnv(
                    client=client, monitor=monitor, target=bad_path_target, config=cfg, plan=plan, pid=None
                )
                snap_404 = await _scrape_engine_metrics(env_404)

                dead_target = EngineTarget(
                    name="warp_dead",
                    model="gemma4:26b-a4b-it-qat",
                    url="http://127.0.0.1:1",
                    metrics_url=f"http://127.0.0.1:{dead_port}/metrics",
                )
                env_dead = _EngineRunEnv(
                    client=client, monitor=monitor, target=dead_target, config=cfg, plan=plan, pid=None
                )
                snap_dead = await _scrape_engine_metrics(env_dead)
                return snap_ok, snap_404, snap_dead
        finally:
            proc.terminate()
            await proc.wait()

    snap_ok, snap_404, snap_dead = asyncio.run(exercise_scrape())
    assert snap_ok is not None
    assert snap_ok.vram_moe_bytes == 8_589_934_592
    assert snap_404 is None
    assert snap_dead is None


@dataclass
class _MockMultiModalCoexistServer:
    delay_per_token_s: float = 0.008
    embed_delay_s: float = 0.0005
    embed_503_every: int = 0
    expose_pipe_b_metrics: bool = False
    chat_requests: list[dict[str, Any]] = field(default_factory=list)
    embed_requests: list[dict[str, Any]] = field(default_factory=list)
    classify_requests: list[dict[str, Any]] = field(default_factory=list)
    rerank_requests: list[dict[str, Any]] = field(default_factory=list)
    embed_calls: int = 0
    preempt_yields_total: int = 0
    graph_launches_total: int = 0
    _server: asyncio.AbstractServer | None = None
    port: int = 0

    async def start(self) -> str:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        self.port = int(self._server.sockets[0].getsockname()[1])
        return f"http://127.0.0.1:{self.port}"

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        head = (
            f"HTTP/1.1 {status} OK\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: keep-alive\r\n\r\n"
        ).encode("ascii")
        writer.write(head + body)
        await writer.drain()

    async def _send_text(self, writer: asyncio.StreamWriter, status: int, text: str) -> None:
        body = text.encode("utf-8")
        head = (
            f"HTTP/1.1 {status} OK\r\n"
            "Content-Type: text/plain\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: keep-alive\r\n\r\n"
        ).encode("ascii")
        writer.write(head + body)
        await writer.drain()

    async def _handle_chat(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        self.chat_requests.append(payload)
        max_tokens = int(payload.get("max_tokens", 6))
        head = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: keep-alive\r\n\r\n"
        ).encode("ascii")
        writer.write(head)
        await writer.drain()

        async def write_chunk(raw: bytes) -> None:
            writer.write(f"{len(raw):x}\r\n".encode("ascii") + raw + b"\r\n")
            await writer.drain()

        await write_chunk(b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n')
        for idx in range(max_tokens):
            await asyncio.sleep(self.delay_per_token_s)
            frame = {"choices": [{"index": 0, "delta": {"content": f"w{idx} "}}]}
            await write_chunk(f"data: {json.dumps(frame, separators=(',', ':'))}\n\n".encode())
        await write_chunk(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\n')
        usage = {"choices": [], "usage": {"prompt_tokens": 128, "completion_tokens": max_tokens}}
        await write_chunk(f"data: {json.dumps(usage, separators=(',', ':'))}\n\n".encode())
        await write_chunk(b"data: [DONE]\n\n")
        writer.write(b"0\r\n\r\n")
        await writer.drain()

    async def _handle_embeddings(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        self.embed_requests.append(payload)
        self.embed_calls += 1
        if self.embed_delay_s > 0.0:
            await asyncio.sleep(self.embed_delay_s)
        if self.embed_503_every > 0 and (self.embed_calls % self.embed_503_every == 0):
            await self._send_json(writer, 503, {"error": {"message": "capacity exceeded"}})
            return
        self.graph_launches_total += 1
        self.preempt_yields_total += 2
        b64_vec = base64.b64encode(struct.pack("<4f", 0.5, 0.5, 0.5, 0.5)).decode("ascii")
        resp = {
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": b64_vec}],
            "model": payload.get("model", "embeddinggemma-2:latest"),
            "usage": {"prompt_tokens": 32, "total_tokens": 32},
        }
        await self._send_json(writer, 200, resp)

    async def _dispatch(self, writer: asyncio.StreamWriter, method: str, path: str, body: bytes) -> None:
        if method == "GET" and path == "/health":
            await self._send_json(writer, 200, {"status": "ok", "loaded": True})
        elif method == "GET" and path == "/metrics" and self.expose_pipe_b_metrics:
            prom = "\n".join(
                [
                    f"warp_embed_requests_total {self.embed_calls}",
                    f"warp_embed_items_total {self.embed_calls}",
                    f"warp_embed_graph_launches_total {self.graph_launches_total}",
                    "warp_embed_eager_launches_total 0",
                    f"warp_pipe_a_preempt_yields_total {self.preempt_yields_total}",
                    "warp_green_ctx_active 0",
                    "warp_green_ctx_p0_sms 0",
                    "warp_green_ctx_backfill_sms 0",
                ]
            )
            await self._send_text(writer, 200, prom + "\n")
        elif method == "POST" and path == "/v1/chat/completions":
            await self._handle_chat(writer, json.loads(body.decode("utf-8")))
        elif method == "POST" and path == "/v1/embeddings":
            await self._handle_embeddings(writer, json.loads(body.decode("utf-8")))
        elif method == "POST" and path == "/v1/classify":
            payload = json.loads(body.decode("utf-8"))
            self.classify_requests.append(payload)
            await self._send_json(writer, 200, {"model": payload["model"], "results": {"needs_web": {"noul": 0.9}}})
        elif method == "POST" and path == "/v1/rerank":
            payload = json.loads(body.decode("utf-8"))
            self.rerank_requests.append(payload)
            await self._send_json(
                writer,
                200,
                {
                    "id": "rerank-1",
                    "model": payload["model"],
                    "mode": payload.get("mode", "hybrid"),
                    "results": [{"index": 0, "relevance_score": 0.98}],
                    "usage": {"total_tokens": 128},
                },
            )
        else:
            await self._send_json(writer, 404, {"error": "not found"})

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                req_line = await reader.readline()
                if not req_line:
                    break
                method, path, _ = req_line.decode("latin-1").strip().split(" ", 2)
                content_len = 0
                while True:
                    h_line = await reader.readline()
                    if not h_line or h_line in (b"\r\n", b"\n"):
                        break
                    k, v = h_line.decode("latin-1").split(":", 1)
                    if k.strip().lower() == "content-length":
                        content_len = int(v.strip())
                body = await reader.readexactly(content_len) if content_len > 0 else b""
                await self._dispatch(writer, method, path, body)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            await writer.wait_closed()


def _assert_scenario_5_results(
    reports: list[dict[str, Any]],
    md: str,
    warp_srv: _MockMultiModalCoexistServer,
    basalt_srv: _MockMultiModalCoexistServer,
) -> None:
    warp_rep, basalt_rep, embed_only_rep = reports
    assert warp_rep["scenario"] == "scenario_5_multimodal_e2e"
    warp_by_id = {c["id"]: c for c in warp_rep["cases"]}
    basalt_by_id = {c["id"]: c for c in basalt_rep["cases"]}
    embed_only_by_id = {c["id"]: c for c in embed_only_rep["cases"]}

    assert warp_by_id["mm_chat_vision_single"]["status"] == "ok"
    assert warp_by_id["mm_chat_vision_single"]["ttft_p50_ms"] > 0.0
    assert warp_by_id["mm_chat_vision_single"]["tok_s_p50"] > 0.0
    assert warp_by_id["mm_chat_vision_single"]["e2e_ms"] > 0.0
    assert warp_by_id["mm_chat_audio_30s"]["status"] == "ok"
    assert warp_by_id["mm_embed_trimodal"]["status"] == "ok"
    assert warp_by_id["mm_embed_trimodal"]["e2e_ms"] > 0.0

    # Basalt ran vision only and gracefully marked audio + trimodal embed as unsupported without hitting those routes.
    assert basalt_by_id["mm_chat_vision_single"]["status"] == "ok"
    assert basalt_by_id["mm_chat_audio_30s"]["status"] == "unsupported"
    assert basalt_by_id["mm_embed_trimodal"]["status"] == "unsupported"
    assert basalt_srv.embed_requests == []
    assert embed_only_by_id["mm_embed_trimodal"]["status"] == "ok"
    assert embed_only_by_id["mm_chat_vision_single"]["status"] == "unsupported"

    # Verify Warp received image_url, 30s input_audio, and trimodal embed payloads.
    mm_chat_parts = [
        p.get("type")
        for r in warp_srv.chat_requests
        if isinstance(r["messages"][0]["content"], list)
        for p in r["messages"][0]["content"]
    ]
    assert "image_url" in mm_chat_parts
    assert "input_audio" in mm_chat_parts
    assert len(warp_srv.embed_requests) == 2
    tri_parts = warp_srv.embed_requests[0]["input"]["content"]
    assert [p["type"] for p in tri_parts] == ["text", "image_url", "input_audio"]

    assert "## Competitive Comparison \u2014 Scenario 5 (E2E Multimodal Image + Audio)" in md
    assert "### Per-Case Multimodal Metrics" in md
    assert "unsupported (multimodal_audio=false)" in md
    assert "unsupported (supports_embeddings=false)" in md
    assert "### Speedup Ratios (`warp` vs `basalt`)" in md


def test_bench_compete_scenario_5_multimodal_and_unsupported_handling(tmp_path: Path) -> None:
    async def scenario() -> tuple[
        list[dict[str, Any]], str, _MockMultiModalCoexistServer, _MockMultiModalCoexistServer
    ]:
        warp_srv = _MockMultiModalCoexistServer(delay_per_token_s=0.002)
        basalt_srv = _MockMultiModalCoexistServer(delay_per_token_s=0.005)
        embed_only_srv = _MockMultiModalCoexistServer(delay_per_token_s=0.001)
        warp_url = await warp_srv.start()
        basalt_url = await basalt_srv.start()
        embed_only_url = await embed_only_srv.start()
        try:
            cfg_path = tmp_path / "scenario5_engines.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "scenario": "5",
                        "baseline_engine": "basalt",
                        "decode_tokens": 4,
                        "engines": [
                            {
                                "name": "warp",
                                "chat_model": "gemma4:12b-it-qat",
                                "embed_model": "embeddinggemma-2:latest",
                                "url": warp_url,
                                "multimodal_vision": True,
                                "multimodal_audio": True,
                                "supports_embeddings": True,
                            },
                            {
                                "name": "basalt",
                                "chat_model": "gemma4:12b-it-qat",
                                "url": basalt_url,
                                "multimodal_vision": True,
                                "multimodal_audio": False,
                                "supports_embeddings": False,
                            },
                            {
                                "name": "embed_only",
                                "embed_model": "embeddinggemma-2:latest",
                                "url": embed_only_url,
                                "multimodal_vision": False,
                                "multimodal_audio": False,
                                "supports_embeddings": True,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out_dir = tmp_path / "s5_out"
            md_out = tmp_path / "s5.md"
            parsed = build_parser().parse_args(
                [
                    "--engines-config",
                    str(cfg_path),
                    "--scenario",
                    "5",
                    "--warmup",
                    "0",
                    "--passes",
                    "2",
                    "--no-nvml",
                    "--no-probe",
                    "--out-dir",
                    str(out_dir),
                    "--markdown-out",
                    str(md_out),
                ]
            )
            reports, md = await run_compete_async(_build_compete_config_from_args(parsed))
            assert (out_dir / "summary.json").is_file()
            assert md_out.is_file()
            assert embed_only_srv.chat_requests == []
            return reports, md, warp_srv, basalt_srv
        finally:
            await warp_srv.stop()
            await basalt_srv.stop()
            await embed_only_srv.stop()

    reports, md, warp_srv, basalt_srv = asyncio.run(scenario())
    _assert_scenario_5_results(reports, md, warp_srv, basalt_srv)


def _assert_scenario_6_results(reports: list[dict[str, Any]], md: str, summary: dict[str, Any]) -> None:
    assert summary["schema_version"] == 1
    assert summary["scenario"] == "scenario_6_coexistence_p0_ultra"

    warp_rep, sidecar_rep, starved_rep = reports
    warp_by_id = {c["id"]: c for c in warp_rep["cases"]}
    sidecar_by_id = {c["id"]: c for c in sidecar_rep["cases"]}
    starved_by_id = {c["id"]: c for c in starved_rep["cases"]}

    embed_case = warp_by_id["coexist_p0_ultra_embed"]
    assert embed_case["status"] == "ok"
    assert embed_case["saturation_batch_size"] == 2
    assert embed_case["p50_ms"] > 0.0
    assert embed_case["p95_ms"] >= embed_case["p50_ms"]
    assert embed_case["max_ms"] >= embed_case["p95_ms"]
    assert embed_case["http_503_count"] == 0
    assert embed_case["zero_503"] is True
    assert embed_case["pipe_a_decode_tok_s"] > 0.0
    assert embed_case["pipe_a_idle_decode_tok_s"] > 0.0
    assert embed_case["decode_retention_pct"] > 0.0
    assert embed_case["pipe_a_preempt_yields"] == 8
    assert embed_case["embed_graph_launches"] == 4
    assert embed_case["green_ctx_active"] == 0

    assert warp_by_id["coexist_p0_system1_classify"]["status"] == "ok"
    assert warp_by_id["coexist_p0_system1_classify"]["p50_ms"] > 0.0
    assert warp_by_id["coexist_rerank_hybrid"]["status"] == "ok"
    assert warp_by_id["coexist_rerank_hybrid"]["p95_ms"] > 0.0

    # Sidecar suffered HTTP 503 on 2 of 4 requests and gracefully marks missing classify/hybrid unsupported.
    assert sidecar_by_id["coexist_p0_ultra_embed"]["http_503_count"] == 2
    assert sidecar_by_id["coexist_p0_ultra_embed"]["zero_503"] is False
    assert sidecar_by_id["coexist_p0_ultra_embed"]["total_requests"] == 4
    assert sidecar_by_id["coexist_p0_system1_classify"]["status"] == "unsupported"
    assert sidecar_by_id["coexist_rerank_hybrid"]["status"] == "unsupported"

    # 100%-503 starved engine records saturated_503 cleanly without crashing.
    assert starved_by_id["coexist_p0_ultra_embed"]["status"] == "saturated_503"
    assert starved_by_id["coexist_p0_ultra_embed"]["p50_ms"] is None
    assert starved_by_id["coexist_p0_ultra_embed"]["http_503_count"] == 4

    assert "## Competitive Comparison \u2014 Scenario 6 (Multi-Model Coexistence & P0-Ultra / P0-System1)" in md
    assert "### Per-Case Coexistence Metrics" in md
    assert "Pipe A tok/s (idle -> sat)" in md
    assert "Retention%" in md
    assert "unsupported (classify_model not configured)" in md
    assert "### Speedup Ratios (`warp` vs `sidecar`)" in md


def test_bench_compete_scenario_6_coexistence_p0_ultra_system1_and_503s(tmp_path: Path) -> None:
    async def scenario() -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
        warp_srv = _MockMultiModalCoexistServer(
            delay_per_token_s=0.01,
            embed_delay_s=0.0005,
            expose_pipe_b_metrics=True,
        )
        sidecar_srv = _MockMultiModalCoexistServer(
            delay_per_token_s=0.012,
            embed_delay_s=0.002,
            embed_503_every=2,
        )
        starved_srv = _MockMultiModalCoexistServer(
            delay_per_token_s=0.01,
            embed_delay_s=0.0005,
            embed_503_every=1,
        )
        warp_url = await warp_srv.start()
        sidecar_url = await sidecar_srv.start()
        starved_url = await starved_srv.start()
        try:
            cfg_path = tmp_path / "scenario6_engines.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "scenario": "6",
                        "baseline_engine": "sidecar",
                        "decode_tokens": 6,
                        "batches": [2],
                        "engines": [
                            {
                                "name": "warp",
                                "chat_model": "gemma4:12b-it-qat",
                                "embed_model": "embeddinggemma-2:latest",
                                "classify_model": "pplx-decider:4b",
                                "url": warp_url,
                                "scrape_warp_metrics": True,
                            },
                            {
                                "name": "sidecar",
                                "chat_model": "gemma4:12b-it-qat",
                                "embed_model": "embeddinggemma-2:latest",
                                "url": sidecar_url,
                            },
                            {
                                "name": "starved",
                                "chat_model": "gemma4:12b-it-qat",
                                "embed_model": "embeddinggemma-2:latest",
                                "url": starved_url,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out_dir = tmp_path / "s6_out"
            md_out = tmp_path / "s6.md"
            parsed = build_parser().parse_args(
                [
                    "--engines-config",
                    str(cfg_path),
                    "--scenario",
                    "6",
                    "--warmup",
                    "0",
                    "--passes",
                    "4",
                    "--no-nvml",
                    "--no-probe",
                    "--out-dir",
                    str(out_dir),
                    "--markdown-out",
                    str(md_out),
                ]
            )
            reports, md = await run_compete_async(_build_compete_config_from_args(parsed))
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            assert len(warp_srv.classify_requests) == 4
            assert len(warp_srv.rerank_requests) == 4
            assert warp_srv.rerank_requests[0]["mode"] == "hybrid"
            assert warp_srv.rerank_requests[0]["top_n"] == 3
            assert warp_srv.rerank_requests[0]["pre_filter_k"] == 9
            return reports, md, summary
        finally:
            await warp_srv.stop()
            await sidecar_srv.stop()
            await starved_srv.stop()

    reports, md, summary = asyncio.run(scenario())
    _assert_scenario_6_results(reports, md, summary)


def test_bench_compete_empty_optional_str_and_full_endpoint_url_normalization() -> None:
    parsed = _parse_engine_entry(
        {
            "name": "split_srv",
            "model": "gemma4:12b-it-qat",
            "url": "http://127.0.0.1:8000",
            "embed_url": "",
            "classify_url": "",
            "metrics_url": "",
        }
    )
    assert parsed.embed_url is None
    assert parsed.classify_url is None
    assert parsed.metrics_url is None

    assert bench_compete._normalize_service_base_url(None) is None
    assert bench_compete._normalize_service_base_url("http://127.0.0.1:8081") == "http://127.0.0.1:8081"
    assert bench_compete._normalize_service_base_url("http://127.0.0.1:8081/") == "http://127.0.0.1:8081"
    assert bench_compete._normalize_service_base_url("http://127.0.0.1:8081/v1/embeddings") == "http://127.0.0.1:8081"
    assert bench_compete._normalize_service_base_url("http://127.0.0.1:8082/v1/classify") == "http://127.0.0.1:8082"
    assert (
        bench_compete._normalize_service_base_url("http://127.0.0.1:8083/api/v1/rerank") == "http://127.0.0.1:8083/api"
    )
    assert _split_endpoint_url("http://127.0.0.1:8000", "http://127.0.0.1:9000/", "/metrics") == (
        "http://127.0.0.1:9000",
        "/metrics",
    )

    # Verify full endpoint URLs (with /v1/embeddings and /v1/classify) never double-join paths live.
    async def run_split_full_urls() -> tuple[int, int, int]:
        chat_srv = _MockMultiModalCoexistServer(delay_per_token_s=0.008)
        embed_srv = _MockMultiModalCoexistServer(embed_delay_s=0.0005)
        classify_srv = _MockMultiModalCoexistServer()
        chat_url = await chat_srv.start()
        embed_url = await embed_srv.start()
        classify_url = await classify_srv.start()
        try:
            target = EngineTarget(
                name="split_full",
                model="gemma4:12b-it-qat",
                chat_model="gemma4:12b-it-qat",
                embed_model="embeddinggemma-2:latest",
                classify_model="pplx-decider:4b",
                url=chat_url,
                embed_url=f"{embed_url}/v1/embeddings",
                classify_url=f"{classify_url}/v1/classify",
            )
            reports, _ = await run_compete_async(
                CompeteConfig(
                    engines=(target,),
                    scenario="6",
                    decode_tokens=4,
                    batches=(1,),
                    warmup=0,
                    passes=2,
                    no_nvml=True,
                )
            )
            by_id = {c["id"]: c for c in reports[0]["cases"]}
            assert by_id["coexist_p0_ultra_embed"]["status"] == "ok"
            assert by_id["coexist_p0_system1_classify"]["status"] == "ok"
            assert by_id["coexist_rerank_hybrid"]["status"] == "ok"
            return (
                len(embed_srv.embed_requests),
                len(classify_srv.classify_requests),
                len(embed_srv.rerank_requests),
            )
        finally:
            await chat_srv.stop()
            await embed_srv.stop()
            await classify_srv.stop()

    assert asyncio.run(run_split_full_urls()) == (2, 2, 2)


def test_qwen4_35b_footprint_matches_bench_serve_and_infer_family() -> None:
    spec = MODEL_FOOTPRINT_SPECS["qwen4_35b"]
    assert spec.active_weight_bytes_per_token == 2_912_043_008
    assert spec.global_kv_bytes_per_token == 10_880
    assert spec.indexer_k_bytes_per_token == 640
    assert spec.indexer_k_window == 2048

    # Short context (<= 2048): reads all tokens for QSA KV + Indexer K.
    assert spec.kv_bytes_per_seq(512) == 512 * 10_880 + 512 * 640
    # Deep context (> 2048): QSA KV read is capped at 2048 selected tokens, Indexer K scans full context.
    assert spec.kv_bytes_per_seq(32_768) == 2048 * 10_880 + 32_768 * 640
    # Stored KV footprint retains both QSA KV and Indexer K for all context tokens.
    assert spec.kv_storage_bytes_per_seq(32_768) == 32_768 * (10_880 + 640)

    assert infer_model_family("qwen4:35b-a3b") == "qwen4_35b"
    assert infer_model_family("qwen4-dflash2-custom") == "qwen4_35b"


def test_scenario_2_qwen4_35b_dflash2_vs_basalt(tmp_path: Path) -> None:
    # Plan resolution uses scenario_2_moe_qwen4_35b when model_family or target model is qwen4/35b.
    qwen_target = EngineTarget(name="warp_dflash2_on", model="qwen4:35b-a3b", url="http://127.0.0.1:8080")
    plan_inferred = resolve_scenario_plan(CompeteConfig(engines=(qwen_target,), scenario="2"))
    assert plan_inferred.scenario_id == "scenario_2_moe_qwen4_35b"
    assert plan_inferred.default_model_family == "qwen4_35b"

    opaque = EngineTarget(name="opaque", model="local-model", url="http://127.0.0.1:8080")
    plan_explicit = resolve_scenario_plan(CompeteConfig(engines=(opaque,), scenario="2", model_family="qwen4_35b"))
    assert plan_explicit.scenario_id == "scenario_2_moe_qwen4_35b"

    script = _write_mock_spec_moe_script(tmp_path)
    port_warp_on = _pick_free_port()
    port_warp_off = _pick_free_port()
    port_basalt = _pick_free_port()
    cfg_path = tmp_path / "scenario2_qwen4.json"
    cfg_path.write_text(
        json.dumps(
            {
                "scenario": "2",
                "baseline_engine": "basalt",
                "prefill_lens": [64],
                "decode_tokens": 6,
                "batches": [1, 2],
                "engines": [
                    {
                        "name": "warp_dflash2_on",
                        "model": "qwen4:35b-a3b",
                        "url": f"http://127.0.0.1:{port_warp_on}",
                        "cmd": [
                            sys.executable,
                            str(script),
                            str(port_warp_on),
                            "1.5",
                            "20",
                            str(tmp_path / "w_on.jsonl"),
                        ],
                        "version_cmd": [sys.executable, "-c", "print('warp 1.0.0')"],
                        "quant_label": "NVFP4+DFlash2",
                        "scrape_warp_metrics": True,
                    },
                    {
                        "name": "warp_dflash2_off",
                        "model": "qwen4:35b-a3b",
                        "url": f"http://127.0.0.1:{port_warp_off}",
                        "cmd": [
                            sys.executable,
                            str(script),
                            str(port_warp_off),
                            "3.5",
                            "0",
                            str(tmp_path / "w_off.jsonl"),
                        ],
                        "version_cmd": [sys.executable, "-c", "print('warp 1.0.0')"],
                        "quant_label": "NVFP4",
                        "scrape_warp_metrics": True,
                    },
                    {
                        "name": "basalt",
                        "model": "qwen4:35b-a3b",
                        "url": f"http://127.0.0.1:{port_basalt}",
                        "cmd": [
                            sys.executable,
                            str(script),
                            str(port_basalt),
                            "4.5",
                            "10",
                            str(tmp_path / "basalt.jsonl"),
                        ],
                        "version_cmd": [sys.executable, "-c", "print('basalt 0.9.0')"],
                        "quant_label": "Q4_0+DFlash2",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "s2_qwen4_out"
    md_out = tmp_path / "s2_qwen4.md"
    rc = bench_compete.main(
        [
            "--config",
            str(cfg_path),
            "--warmup",
            "0",
            "--passes",
            "1",
            "--gddr7-bw-gbs",
            "422.8",
            "--no-nvml",
            "--no-probe",
            "--out-dir",
            str(out_dir),
            "--markdown-out",
            str(md_out),
            "--strict",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["scenario"] == "scenario_2_moe_qwen4_35b"
    assert [e["name"] for e in summary["engines"]] == ["warp_dflash2_on", "warp_dflash2_off", "basalt"]
    assert all(e["model_family"] == "qwen4_35b" for e in summary["engines"])

    warp_on_code = next(c for c in summary["engines"][0]["cases"] if c["id"] == "tg6_b1_code")
    assert warp_on_code["mean_accepted_per_step"] == pytest.approx(5.0)
    assert warp_on_code["drafter_ms_per_step"] == pytest.approx(2.0)
    assert warp_on_code["moe_gpu_pct"] == pytest.approx(75.0)
    assert warp_on_code["mbu_pct"] is not None

    md = md_out.read_text(encoding="utf-8")
    assert "## Competitive Comparison \u2014 Scenario 2 (MoE Qwen4 35B-A3B DFlash 2)" in md
    assert "### Speedup Ratios (`warp_dflash2_on` vs `basalt`)" in md


@dataclass
class _MockPrefixCacheServer:
    cold_ttft_s: float = 0.04
    warm_ttft_s: float = 0.004
    decode_delay_s: float = 0.002
    refuse_over_words: int = 0
    tokens_per_word: float = 1.0
    max_context_tokens: int = 0
    refuse_status_code: int = 503
    refuse_message: str = "capacity exceeded: 128K KV exceeds 16GB VRAM"
    expose_warp_metrics: bool = False
    vram_kv_bytes: int = 377_487_360
    prefix_hits: int = 0
    prefix_misses: int = 0
    prefix_hit_tokens: int = 0
    seen_prefixes: set[str] = field(default_factory=set)
    prompts_seen: list[str] = field(default_factory=list)
    _server: asyncio.AbstractServer | None = None
    port: int = 0

    async def start(self) -> str:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        self.port = int(self._server.sockets[0].getsockname()[1])
        return f"http://127.0.0.1:{self.port}"

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _send_bytes(self, writer: asyncio.StreamWriter, status: int, ctype: str, body: bytes) -> None:
        head = (
            f"HTTP/1.1 {status} OK\r\n"
            f"Content-Type: {ctype}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: keep-alive\r\n\r\n"
        ).encode("ascii")
        writer.write(head + body)
        await writer.drain()

    async def _handle_chat(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        content = str(payload["messages"][0]["content"])
        self.prompts_seen.append(content)
        words = content.split()
        word_count = len(words)
        prompt_tokens = round(word_count * self.tokens_per_word) + 10
        if self.refuse_over_words > 0 and word_count > self.refuse_over_words:
            err = json.dumps({"error": {"message": self.refuse_message}}).encode("utf-8")
            await self._send_bytes(writer, self.refuse_status_code, "application/json", err)
            return
        if self.max_context_tokens > 0 and prompt_tokens > self.max_context_tokens:
            err = json.dumps(
                {"error": {"message": f"prompt tokens {prompt_tokens} exceed max_context {self.max_context_tokens}"}}
            ).encode("utf-8")
            await self._send_bytes(writer, 400, "application/json", err)
            return

        prefix_key = " ".join(words[: max(1, min(64, word_count - 16))])
        is_hit = prefix_key in self.seen_prefixes
        self.seen_prefixes.add(prefix_key)
        if is_hit:
            self.prefix_hits += 1
            self.prefix_hit_tokens += max(0, word_count - 32)
            await asyncio.sleep(self.warm_ttft_s)
        else:
            self.prefix_misses += 1
            await asyncio.sleep(self.cold_ttft_s)

        max_tokens = int(payload.get("max_tokens", 4))
        head = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: keep-alive\r\n\r\n"
        ).encode("ascii")
        writer.write(head)
        await writer.drain()

        async def write_chunk(raw: bytes) -> None:
            writer.write(f"{len(raw):x}\r\n".encode("ascii") + raw + b"\r\n")
            await writer.drain()

        await write_chunk(b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n')
        for idx in range(max_tokens):
            if idx > 0:
                await asyncio.sleep(self.decode_delay_s)
            frame = {"choices": [{"index": 0, "delta": {"content": f"w{idx} "}}]}
            await write_chunk(f"data: {json.dumps(frame, separators=(',', ':'))}\n\n".encode())
        await write_chunk(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\n')
        usage = {
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": max_tokens,
                "prompt_tokens_details": {"cached_tokens": max(0, word_count - 32) if is_hit else 0},
            },
        }
        await write_chunk(f"data: {json.dumps(usage, separators=(',', ':'))}\n\n".encode())
        await write_chunk(b"data: [DONE]\n\n")
        writer.write(b"0\r\n\r\n")
        await writer.drain()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                req_line = await reader.readline()
                if not req_line:
                    break
                method, path, _ = req_line.decode("latin-1").strip().split(" ", 2)
                content_len = 0
                while True:
                    h_line = await reader.readline()
                    if not h_line or h_line in (b"\r\n", b"\n"):
                        break
                    k, v = h_line.decode("latin-1").split(":", 1)
                    if k.strip().lower() == "content-length":
                        content_len = int(v.strip())
                body = await reader.readexactly(content_len) if content_len > 0 else b""
                if method == "GET" and path == "/health":
                    await self._send_bytes(writer, 200, "application/json", b'{"status":"ok","loaded":true}')
                elif method == "GET" and path == "/metrics" and self.expose_warp_metrics:
                    prom = "\n".join(
                        [
                            f"warp_engine_prefix_cache_hits {self.prefix_hits}",
                            f"warp_engine_prefix_cache_hit_tokens {self.prefix_hit_tokens}",
                            f"warp_engine_prefix_cache_misses {self.prefix_misses}",
                            f'warp_model_vram_kv_bytes{{model="qwen4:35b-a3b"}} {self.vram_kv_bytes}',
                        ]
                    )
                    await self._send_bytes(writer, 200, "text/plain", (prom + "\n").encode("utf-8"))
                elif method == "POST" and path == "/v1/chat/completions":
                    await self._handle_chat(writer, json.loads(body.decode("utf-8")))
                else:
                    await self._send_bytes(writer, 404, "application/json", b'{"error":"not found"}')
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            await writer.wait_closed()


def test_scenario_3_plan_resolution_and_cold_vs_warm_prompt_construction() -> None:
    qwen_target = EngineTarget(name="warp", model="qwen4:35b-a3b", url="http://127.0.0.1:8080")
    p3_qwen = resolve_scenario_plan(CompeteConfig(engines=(qwen_target,), scenario="3"))
    assert p3_qwen.scenario_id == "scenario_3_long_context_prefix_cache"
    assert p3_qwen.prefill_lens == (32768, 131072)
    assert p3_qwen.batches == (1,)
    assert p3_qwen.corpora == ("default",)
    assert p3_qwen.default_model_family == "qwen4_35b"

    g12_target = EngineTarget(name="warp", model="gemma4:12b-it-qat", url="http://127.0.0.1:8080")
    p3_12b = resolve_scenario_plan(CompeteConfig(engines=(g12_target,), scenario="3"))
    assert p3_12b.default_model_family == "gemma4_12b"

    # CLI defaults decode_tokens to 64 for Scenario 3.
    parsed = build_parser().parse_args(
        [
            "--scenario",
            "3",
            "--engine",
            "name=warp,model=qwen4:35b-a3b,url=http://127.0.0.1:8080",
            "--no-probe",
            "--no-nvml",
        ]
    )
    built = _build_compete_config_from_args(parsed)
    assert built.decode_tokens == 64

    # Cold prompts vary leading salt; warm prompts share identical >99% long prefix + unique short suffix.
    cold_a = bench_compete._make_scenario_3_cold_prompt(32768, nonce=1, word_budget=32700)
    cold_b = bench_compete._make_scenario_3_cold_prompt(32768, nonce=2, word_budget=32700)
    assert cold_a[:40] != cold_b[:40]

    shared = bench_compete._make_scenario_3_warm_prefix(32768, word_budget=32700)
    warm_0 = bench_compete._make_scenario_3_warm_prompt(shared, turn_idx=0)
    warm_1 = bench_compete._make_scenario_3_warm_prompt(shared, turn_idx=1)
    assert warm_0.startswith(shared)
    assert warm_1.startswith(shared)
    assert warm_0 != warm_1
    assert len(shared) / len(warm_0) > 0.99


def _assert_scenario_3_results(reports: list[dict[str, Any]], md: str, summary: dict[str, Any]) -> None:
    assert summary["schema_version"] == 1
    assert summary["scenario"] == "scenario_3_long_context_prefix_cache"

    warp_rep, basalt_rep, short_rep = reports
    warp_by_id = {c["id"]: c for c in warp_rep["cases"]}
    basalt_by_id = {c["id"]: c for c in basalt_rep["cases"]}
    short_by_id = {c["id"]: c for c in short_rep["cases"]}

    # Verify 32K cold + warm cases on Warp and Basalt.
    w_cold = warp_by_id["pp32768_cold"]
    w_warm = warp_by_id["pp32768_warm_prefix_hit"]
    assert w_cold["status"] == "ok"
    assert w_cold["ttft_p50_ms"] > 0.0
    assert w_cold["prefill_tok_s_p50"] > 0.0
    assert w_cold["tok_s_p50"] > 0.0
    assert w_cold["itl_p50_ms"] > 0.0
    assert w_cold["kv_vram_mib"] == pytest.approx(360.0)
    assert w_cold["kv_bytes_estimated"] > 0
    assert w_cold["warm_ttft_speedup"] is None
    assert w_cold["prefix_cache_hit_token_rate"] == pytest.approx(0.0)

    assert w_warm["status"] == "ok"
    assert w_warm["ttft_p50_ms"] < w_cold["ttft_p50_ms"]
    assert w_warm["warm_ttft_speedup"] > 2.0
    assert w_warm["prefix_cache_hit_rate"] == pytest.approx(1.0)
    assert 0.99 < w_warm["prefix_cache_hit_token_rate"] <= 1.0
    assert w_warm["tok_s_p50"] > 0.0

    b_warm = basalt_by_id["pp32768_warm_prefix_hit"]
    assert b_warm["status"] == "ok"
    assert b_warm["warm_ttft_speedup"] > 2.0
    assert b_warm["prefix_cache_hit_rate"] is None
    assert b_warm["prefix_cache_hit_token_rate"] is None
    assert b_warm["kv_vram_mib"] is None

    # Verify graceful refusal on 128K (HTTP 503 -> refused, HTTP 400 -> unsupported) without crash.
    assert warp_by_id["pp131072_cold"]["status"] == "ok"
    assert warp_by_id["pp131072_warm_prefix_hit"]["status"] == "ok"
    assert basalt_by_id["pp131072_cold"]["status"] == "refused"
    assert basalt_by_id["pp131072_warm_prefix_hit"]["status"] == "refused"
    assert "HTTP 503" in basalt_by_id["pp131072_cold"]["reason"]
    assert short_by_id["pp131072_cold"]["status"] == "unsupported"
    assert "HTTP 400" in short_by_id["pp131072_cold"]["reason"]

    # Verify Scenario 3 Markdown comparison table and headers.
    assert "## Competitive Comparison \u2014 Scenario 3 (Long Context 32K / 128K & Prefix Cache)" in md
    assert "### Long Context & Prefix Cache Metrics" in md
    expected_hdr = (
        "| Engine | Context | Cold TTFT (ms) | Warm TTFT (ms) | Cache Speedup | "
        "Deep ITL p50/p95 (ms) | Deep tok/s | VRAM (MiB) | RAM (MiB) |"
    )
    assert expected_hdr in md
    assert "| warp | 32K |" in md
    assert "| warp | 128K |" in md
    assert "| basalt | 128K | refused (HTTP 503" in md
    assert "| short_ctx | 128K | unsupported (HTTP 400" in md
    assert "### Speedup Ratios (`warp` vs `basalt`)" in md


def test_bench_compete_scenario_3_long_context_prefix_cache_and_refusal(tmp_path: Path) -> None:
    async def scenario() -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
        warp_srv = _MockPrefixCacheServer(
            cold_ttft_s=0.04,
            warm_ttft_s=0.004,
            decode_delay_s=0.002,
            expose_warp_metrics=True,
            vram_kv_bytes=377_487_360,
        )
        basalt_srv = _MockPrefixCacheServer(
            cold_ttft_s=0.06,
            warm_ttft_s=0.01,
            decode_delay_s=0.003,
            refuse_over_words=65_536,
            refuse_status_code=503,
            refuse_message="capacity exceeded: 128K KV exceeds 16GB VRAM",
        )
        unsupported_srv = _MockPrefixCacheServer(
            cold_ttft_s=0.05,
            warm_ttft_s=0.01,
            decode_delay_s=0.003,
            refuse_over_words=65_536,
            refuse_status_code=400,
            refuse_message="context length 131072 exceeds model max 32768",
        )
        warp_url = await warp_srv.start()
        basalt_url = await basalt_srv.start()
        unsupported_url = await unsupported_srv.start()
        try:
            cfg_path = tmp_path / "scenario3.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "scenario": "3",
                        "baseline_engine": "basalt",
                        "prefill_lens": [32768, 131072],
                        "decode_tokens": 4,
                        "engines": [
                            {
                                "name": "warp",
                                "model": "qwen4:35b-a3b",
                                "url": warp_url,
                                "scrape_warp_metrics": True,
                            },
                            {
                                "name": "basalt",
                                "model": "qwen4:35b-a3b",
                                "url": basalt_url,
                            },
                            {
                                "name": "short_ctx",
                                "model": "qwen4:35b-a3b",
                                "url": unsupported_url,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out_dir = tmp_path / "s3_out"
            md_out = tmp_path / "s3.md"
            parsed = build_parser().parse_args(
                [
                    "--config",
                    str(cfg_path),
                    "--warmup",
                    "0",
                    "--passes",
                    "2",
                    "--gddr7-bw-gbs",
                    "422.8",
                    "--no-nvml",
                    "--no-probe",
                    "--out-dir",
                    str(out_dir),
                    "--markdown-out",
                    str(md_out),
                ]
            )
            reports, md = await run_compete_async(_build_compete_config_from_args(parsed))
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            return reports, md, summary
        finally:
            await warp_srv.stop()
            await basalt_srv.stop()
            await unsupported_srv.stop()

    reports, md, summary = asyncio.run(scenario())
    _assert_scenario_3_results(reports, md, summary)


def test_bench_compete_scenario_3_http_500_oom_refusal_vs_unrelated_error() -> None:
    async def run_engine(status_code: int, message: str) -> list[dict[str, Any]]:
        srv = _MockPrefixCacheServer(
            cold_ttft_s=0.01,
            warm_ttft_s=0.002,
            decode_delay_s=0.001,
            refuse_over_words=100,
            refuse_status_code=status_code,
            refuse_message=message,
        )
        url = await srv.start()
        try:
            cfg = CompeteConfig(
                engines=(EngineTarget(name="oom_eng", model="qwen4:35b-a3b", url=url),),
                scenario="3",
                prefill_lens=(256,),
                decode_tokens=4,
                warmup=0,
                passes=1,
                no_nvml=True,
            )
            reports, _ = await run_compete_async(cfg)
            return reports
        finally:
            await srv.stop()

    # 1. HTTP 500 with OOM / capacity hint classifies cleanly as "refused".
    oom_reports = asyncio.run(run_engine(500, "CUDA out of memory allocating 128K KV cache"))
    oom_cases = {c["id"]: c for c in oom_reports[0]["cases"]}
    assert oom_cases["pp256_cold"]["status"] == "refused"
    assert oom_cases["pp256_warm_prefix_hit"]["status"] == "refused"
    assert oom_cases["pp256_cold"]["prefix_cache_hit_token_rate"] is None
    assert "HTTP 500" in oom_cases["pp256_cold"]["reason"]

    # 2. Unrelated HTTP 500 without capacity hint propagates HttpStatusError loudly.
    coro = run_engine(500, "internal null pointer dereference in JSON encoder")
    with pytest.raises(HttpStatusError, match="HTTP 500"):
        asyncio.run(coro)


def test_bench_compete_scenario_3_128k_tiktoken_never_overshoots_max_context() -> None:
    async def run_128k_tiktoken() -> tuple[list[dict[str, Any]], _MockPrefixCacheServer]:
        srv = _MockPrefixCacheServer(
            cold_ttft_s=0.005,
            warm_ttft_s=0.001,
            decode_delay_s=0.001,
            tokens_per_word=1.25,
            max_context_tokens=147_456,
            expose_warp_metrics=True,
        )
        url = await srv.start()
        try:
            cfg = CompeteConfig(
                engines=(
                    EngineTarget(
                        name="warp_qwen4",
                        model="qwen4:35b-a3b",
                        url=url,
                        scrape_warp_metrics=True,
                    ),
                ),
                scenario="3",
                prefill_lens=(131_072,),
                decode_tokens=4,
                warmup=1,
                passes=1,
                no_nvml=True,
            )
            reports, _ = await run_compete_async(cfg)
            return reports, srv
        finally:
            await srv.stop()

    reports, srv = asyncio.run(run_128k_tiktoken())
    cases = {c["id"]: c for c in reports[0]["cases"]}
    cold = cases["pp131072_cold"]
    warm = cases["pp131072_warm_prefix_hit"]
    assert cold["status"] == "ok"
    assert warm["status"] == "ok"
    assert 130_000 <= cold["prompt_tokens_observed"] <= 132_000
    assert 130_000 <= warm["prompt_tokens_observed"] <= 132_000
    assert all(round(len(p.split()) * 1.25) + 10 <= 147_456 for p in srv.prompts_seen)
