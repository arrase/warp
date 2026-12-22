"""Tests for warp_bench.bench_compete."""

from __future__ import annotations

import asyncio
import json
import socket
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from warp_bench import bench_compete
from warp_bench.bench_compete import (
    CompeteConfig,
    EngineTarget,
    _build_request_payload,
    load_engines_from_config,
    parse_engine_cli_spec,
    render_comparison_markdown,
    run_compete_async,
)
from warp_bench.nvml_helper import NvmlMonitor, NvmlSnapshot, wait_for_clean_vram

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

    def make_rep(name: str, tok_s: float, ttft: float, itl: float, vram: float) -> dict[str, Any]:
        return {
            "name": name,
            "model": "gemma4:12b-it-qat",
            "quant_label": "4bit",
            "version": "1.0",
            "vram_peak_mib": vram,
            "throttled": False,
            "parity": {"sha256": "abcdef0123456789", "excerpt": "hello"},
            "cases": [
                {
                    "id": "tg256_b1",
                    "tok_s_p50": tok_s,
                    "ttft_p50_ms": ttft,
                    "itl_p50_ms": itl,
                    "itl_p95_ms": itl + 1.0,
                    "mbu_pct": 80.0,
                    "vram_peak_mib": vram,
                    "completion_tokens": 256,
                    "expected_completion_tokens": 256,
                    "token_count_mismatch": False,
                }
            ],
        }

    md = render_comparison_markdown(
        [make_rep("warp", 100.0, 20.0, 10.0, 7000.0), make_rep("basalt", 50.0, 40.0, 20.0, 7000.0)],
        baseline_engine="basalt",
    )
    assert "| tg256_b1 | 2.00\u00d7 | 2.00\u00d7 | 2.00\u00d7 | 1.00\u00d7 |" in md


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
