"""Tests for nvml_helper, sse_client, and bench_serve."""

from __future__ import annotations

import asyncio
import base64
import copy
import ctypes
import json
import os
import socket
import stat
import struct
import subprocess
import sys
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from warp_bench import bench_serve, sse_client
from warp_bench.bench_diff import compare_runs, is_schema_v1
from warp_bench.bench_serve import (
    EMBEDDING_GEMMA2_MODEL_ID,
    GEMMA4_12B_ACTIVE_WEIGHT_BYTES,
    GEMMA4_26B_ACTIVE_WEIGHT_BYTES,
    GEMMA4_26B_MODEL_ID,
    PPLX_DECIDER_MODEL_ID,
    QWEN4_35B_ACTIVE_WEIGHT_BYTES,
    QWEN4_35B_MODEL_ID,
    QWEN4_35B_QSA_INDEXER_BUDGET,
    QWEN4_35B_QSA_INDEXER_K_BYTES_PER_TOKEN,
    QWEN4_35B_QSA_KV_BYTES_PER_TOKEN,
    ServeBenchConfig,
    _MbuQuery,
    _resolve_active_weight_bytes,
    _resolve_case_mbu,
    _resolve_kv_bytes_per_seq,
    _RunContext,
    _server_supports_multimodal,
    _server_supports_vision,
    _validate_serve_flags,
    build_phase16_case_extras,
    build_pipe_b_case_extras,
    calibrate_cold_word_budget,
    collect_batch_decode_itl_ms,
    compute_batch_decode_tok_s,
    compute_gdn_cache_metrics_delta,
    compute_phase16_metrics_delta,
    compute_pipe_b_metrics_delta,
    compute_stats,
    default_cold_word_budget,
    default_l3_cases,
    format_bench_result_json,
    is_embedding_gemma2_model,
    make_code_corpus_prompt,
    make_cold_prompt,
    make_deterministic_png_bytes,
    make_deterministic_png_data_uri,
    make_deterministic_wav_base64,
    make_deterministic_wav_bytes,
    make_prose_corpus_prompt,
    merge_gdn_cache_extras,
    parse_gdn_cache_metrics,
    parse_l3_case_filter,
    parse_phase16_metrics,
    parse_pipe_b_metrics,
    parse_prometheus_metrics,
    read_proc_vm_hwm_mib,
    render_l3_vs_l2_overhead,
    run_l3_bench_async,
    terminate_process,
    wait_for_health,
)
from warp_bench.bench_suite import (
    WARP_FILE_HEADER_STRUCT,
    WARP_MAGIC,
    WARP_SECTION_ENTRY_STRUCT,
    WARP_VERSION,
)
from warp_bench.nvml_helper import (
    _NVML_ERROR_INSUFFICIENT_SIZE,
    _NVML_MEMORY_V2_VERSION,
    _NVML_VALUE_NOT_AVAILABLE_U64,
    THROTTLE_MASK,
    CtypesNvmlBackend,
    HostRamPeakPoller,
    HostRamSnapshot,
    NullNvmlBackend,
    NvmlMonitor,
    NvmlSnapshot,
    NvmlUnavailableError,
    VramPeakPoller,
    _NvmlMemoryV2,
    collect_process_tree_pids,
    is_throttled,
    read_process_tree_host_ram_mib,
    sum_process_tree_vram_mib,
    wait_for_clean_vram,
)
from warp_bench.sse_client import HttpStatusError, KeepAliveHttpClient, StreamMetrics, parse_sse_frames

BENCH_DIFF_SCRIPT = Path(__file__).resolve().parents[1] / "src" / "warp_bench" / "bench_diff.py"


class _FakeNvmlBackend:
    def __init__(self, snapshots: list[NvmlSnapshot]) -> None:
        self._snapshots = list(snapshots)
        self._idx = 0
        self.closed = False
        self.pids_seen: list[int | None] = []

    def read_snapshot(self, pid: int | None = None) -> NvmlSnapshot:
        self.pids_seen.append(pid)
        snap = self._snapshots[min(self._idx, len(self._snapshots) - 1)]
        self._idx += 1
        return snap

    def close(self) -> None:
        self.closed = True


@dataclass
class _MockSseServer:
    chunked: bool = True
    required_api_key: str | None = None
    delay_per_token_s: float = 0.002
    initial_empty_role: bool = True
    emit_reasoning: bool = False
    emit_tool_calls: bool = False
    leak_raw_xml_in_tools: bool = False
    tools_finish_reason_override: str | None = None
    tools_suppress_tool_calls: bool = False
    split_chunk_mid_line: bool = False
    pinned_ram_bytes: int = 1984 * 1024 * 1024
    vram_weights_bytes: int = 7_169_384_293
    expose_decode_steps: bool = False
    decode_steps_per_request: int = 0
    decode_steps_total: int = 0
    expose_phase16_metrics: bool = False
    spec_draft_per_req: int = 0
    spec_accepted_per_req: int = 0
    spec_verify_per_req: int = 0
    spec_suffix_per_req: int = 0
    spec_drafter_us_per_req: int = 0
    moe_gpu_us_per_req: int = 0
    moe_cpu_us_per_req: int = 0
    moe_cold_per_req: int = 0
    vram_moe_bytes: int = 0
    moe_hot_experts: int = 0
    moe_total_experts: int = 0
    expose_vision_metrics: bool = False
    model_has_vision: int = 1
    model_has_audio: int | None = None
    vision_mode: int | None = None
    vision_encode_us_per_req: int = 0
    audio_encode_us_per_req: int = 0
    encoder_borrow_per_req: int = 0
    encoder_borrow_us_per_req: int = 0
    vram_vision_bytes: int = 0
    pinned_vision_bytes: int = 0
    vision_images_per_req: int = 1
    vision_images_total: int = 0
    vision_encode_us_total: int = 0
    audio_encode_us_total: int = 0
    audio_clips_total: int = 0
    encoder_borrow_total: int = 0
    encoder_borrow_us_total: int = 0
    spec_draft_total: int = 0
    spec_accepted_total: int = 0
    spec_verify_total: int = 0
    spec_suffix_total: int = 0
    spec_drafter_us_total: int = 0
    moe_gpu_us_total: int = 0
    moe_cpu_us_total: int = 0
    moe_cold_total: int = 0
    template_overhead_tokens: int | None = None
    model_ids: list[str] = field(default_factory=lambda: ["gemma4:12b-it-qat"])
    model_vram_weights_bytes: dict[str, int] = field(default_factory=dict)
    chat_status_code: int = 200
    classify_status_code: int = 200
    classify_raw_error_body: bytes | None = None
    classify_delay_s: float = 0.001
    embed_status_code: int = 200
    embed_delay_s: float = 0.001
    rerank_status_code: int = 200
    rerank_delay_s: float = 0.001
    expose_pipe_b_metrics: bool = False
    embed_requests_total: int = 0
    embed_items_total: int = 0
    embed_graph_launches_total: int = 0
    embed_eager_launches_total: int = 0
    pipe_a_preempt_yields_per_embed: int = 0
    pipe_a_preempt_yields_total: int = 0
    green_ctx_active: int = 0
    green_ctx_p0_sms: int = 0
    green_ctx_backfill_sms: int = 0
    expose_gdn_cache_metrics: bool = False
    gdn_evacuated_per_req: int = 0
    gdn_restored_per_req: int = 0
    gdn_evicted_per_req: int = 0
    gdn_evacuated_total: int = 0
    gdn_restored_total: int = 0
    gdn_live: int = 0
    gdn_evicted_total: int = 0
    gdn_pinned_bytes: int = 0
    vram_gdn_bytes: int = 0
    host_ple_bytes: int = 0
    vram_audio_bytes: int = 0
    pinned_audio_bytes: int = 0
    chat_chunks_emitted: int = 0
    chat_streams_completed: int = 0
    classify_overlap_observations: list[tuple[int, int]] = field(default_factory=list)
    embed_overlap_observations: list[tuple[int, int]] = field(default_factory=list)
    requests_received: list[dict[str, Any]] = field(default_factory=list)
    classify_requests_received: list[dict[str, Any]] = field(default_factory=list)
    embed_requests_received: list[dict[str, Any]] = field(default_factory=list)
    rerank_requests_received: list[dict[str, Any]] = field(default_factory=list)
    auth_headers_seen: list[str | None] = field(default_factory=list)
    _server: asyncio.AbstractServer | None = None
    port: int = 0

    async def start(self) -> str:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])
        return f"http://127.0.0.1:{self.port}"

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _write_response(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        content_type: str,
        body: bytes,
    ) -> None:
        reason = "OK" if status == 200 else "Unauthorized"
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: keep-alive\r\n\r\n"
        ).encode("ascii")
        writer.write(head + body)
        await writer.drain()

    async def _write_chunk(self, writer: asyncio.StreamWriter, data: bytes) -> None:
        writer.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
        await writer.drain()

    def _build_sse_events(self, payload: dict[str, Any]) -> list[bytes]:
        max_tokens = int(payload.get("max_tokens", 4))
        has_tools = bool(payload.get("tools")) or self.emit_tool_calls
        events: list[bytes] = []
        if self.initial_empty_role:
            events.append(b'data: {"id":"req-1","choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n')

        emitted = 0
        if self.emit_reasoning:
            events.append(b'data: {"id":"req-1","choices":[{"index":0,"delta":{"reasoning":"think "}}]}\n\n')
            events.append(b'data: {"id":"req-1","choices":[{"index":0,"delta":{"reasoning_content":"step"}}]}\n\n')
            emitted += 2

        if has_tools and not self.tools_suppress_tool_calls:
            if self.leak_raw_xml_in_tools:
                events.append(
                    b'data: {"id":"req-1","choices":[{"index":0,'
                    b'"delta":{"content":"<tool_call><function=search_flights>"}}]}\n\n'
                )
                emitted += 1
            events.append(
                b'data: {"id":"req-1","choices":[{"index":0,"delta":{"tool_calls":'
                b'[{"index":0,"id":"call_0","type":"function","function":{"name":"search_flights","arguments":""}}]}}]}\n\n'
            )
            emitted += 1
            for idx in range(max(1, max_tokens - emitted)):
                frag = json.dumps({"idx": idx}) if idx == 0 else f"_{idx}"
                frame = {
                    "id": "req-1",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [{"index": 0, "function": {"arguments": frag}}],
                            },
                        }
                    ],
                }
                events.append(f"data: {json.dumps(frame, separators=(',', ':'))}\n\n".encode())
                emitted += 1
            finish_reason = self.tools_finish_reason_override or "tool_calls"
        else:
            count = max(1, max_tokens - emitted)
            for idx in range(count):
                frame = {
                    "id": "req-1",
                    "choices": [{"index": 0, "delta": {"content": f"t{idx} "}}],
                }
                events.append(f"data: {json.dumps(frame, separators=(',', ':'))}\n\n".encode())
                emitted += 1
            finish_reason = "stop" if max_tokens == 1 else "length"

        finish_frame = {"id": "req-1", "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}
        events.append(f"data: {json.dumps(finish_frame, separators=(',', ':'))}\n\n".encode())
        if self.template_overhead_tokens is not None:
            messages = payload.get("messages", [])
            content = str(messages[0].get("content", "")) if messages else ""
            prompt_tokens = len(content.split()) + self.template_overhead_tokens
        else:
            prompt_tokens = 512 if max_tokens == 1 else 128
        usage_frame = {
            "id": "req-1",
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": emitted,
                "total_tokens": prompt_tokens + emitted,
                "prompt_tokens_details": {"cached_tokens": 16},
                "completion_tokens_details": {"reasoning_tokens": 2 if self.emit_reasoning else 0},
            },
        }
        events.append(f"data: {json.dumps(usage_frame, separators=(',', ':'))}\n\n".encode())
        events.append(b"data: [DONE]\n\n")
        return events

    async def _send_sse_response(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        events = self._build_sse_events(payload)
        if not self.chunked:
            await self._write_response(writer, 200, "text/event-stream", b"".join(events))
            return
        head = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Transfer-Encoding: chunked\r\n"
            "Connection: keep-alive\r\n\r\n"
        ).encode("ascii")
        writer.write(head)
        await writer.drain()
        for event in events:
            if self.delay_per_token_s > 0:
                await asyncio.sleep(self.delay_per_token_s)
            if self.split_chunk_mid_line and len(event) > 12:
                await self._write_chunk(writer, event[:12])
                await self._write_chunk(writer, event[12:])
            else:
                await self._write_chunk(writer, event)
            self.chat_chunks_emitted += 1
        writer.write(b"0\r\n\r\n")
        await writer.drain()
        self.chat_streams_completed += 1

    async def _handle_metrics_get(self, writer: asyncio.StreamWriter) -> None:
        prom_lines = [
            "# TYPE warp_pinned_ram_peak_bytes gauge",
            f"warp_pinned_ram_peak_bytes {self.pinned_ram_bytes}",
            f'warp_vram_weights_bytes{{model="gemma4:12b-it-qat"}} {self.vram_weights_bytes}',
        ]
        for mid, wbytes in self.model_vram_weights_bytes.items():
            prom_lines.append(f'warp_model_vram_weights_bytes{{model="{mid}"}} {wbytes}')
        if self.expose_decode_steps:
            prom_lines.append(f'warp_engine_decode_steps{{model="gemma4:12b-it-qat"}} {self.decode_steps_total}')
        if self.expose_phase16_metrics:
            primary_id = self.model_ids[0] if self.model_ids else GEMMA4_26B_MODEL_ID
            prom_lines.extend(
                [
                    f"warp_engine_spec_draft_tokens_total {self.spec_draft_total}",
                    f"warp_engine_spec_accepted_tokens_total {self.spec_accepted_total}",
                    f"warp_engine_spec_verify_steps_total {self.spec_verify_total}",
                    f"warp_engine_spec_suffix_hits_total {self.spec_suffix_total}",
                    f"warp_engine_spec_drafter_time_us_total {self.spec_drafter_us_total}",
                    f"warp_engine_moe_gpu_time_us_total {self.moe_gpu_us_total}",
                    f"warp_engine_moe_cpu_time_us_total {self.moe_cpu_us_total}",
                    f"warp_engine_moe_cold_experts_total {self.moe_cold_total}",
                    f"warp_engine_vram_moe_bytes {self.vram_moe_bytes}",
                    f'warp_model_vram_moe_bytes{{model="{primary_id}"}} {self.vram_moe_bytes}',
                    f'warp_model_moe_hot_experts{{model="{primary_id}"}} {self.moe_hot_experts}',
                    f'warp_model_moe_total_experts{{model="{primary_id}"}} {self.moe_total_experts}',
                ]
            )
        if self.expose_vision_metrics:
            primary_id = self.model_ids[0] if self.model_ids else GEMMA4_26B_MODEL_ID
            prom_lines.extend(
                [
                    f'warp_model_has_vision{{model="{primary_id}"}} {self.model_has_vision}',
                    f'warp_model_vram_vision_bytes{{model="{primary_id}"}} {self.vram_vision_bytes}',
                    f'warp_model_pinned_vision_bytes{{model="{primary_id}"}} {self.pinned_vision_bytes}',
                    f"warp_engine_vision_images_total {self.vision_images_total}",
                    f"warp_engine_vision_encode_time_us_total {self.vision_encode_us_total}",
                    f"warp_engine_encoder_borrow_count {self.encoder_borrow_total}",
                    f"warp_engine_encoder_borrow_time_us_total {self.encoder_borrow_us_total}",
                ]
            )
            if self.vision_mode is not None:
                prom_lines.append(f'warp_model_vision_mode{{model="{primary_id}"}} {self.vision_mode}')
            if self.model_has_audio is not None:
                prom_lines.extend(
                    [
                        f'warp_model_has_audio{{model="{primary_id}"}} {self.model_has_audio}',
                        f"warp_engine_audio_clips_total {self.audio_clips_total}",
                        f"warp_engine_audio_encode_time_us_total {self.audio_encode_us_total}",
                    ]
                )
        if self.expose_pipe_b_metrics:
            primary_id = self.model_ids[0] if self.model_ids else EMBEDDING_GEMMA2_MODEL_ID
            prom_lines.extend(
                [
                    f"warp_embed_requests_total {self.embed_requests_total}",
                    f"warp_embed_items_total {self.embed_items_total}",
                    f"warp_embed_graph_launches_total {self.embed_graph_launches_total}",
                    f"warp_embed_eager_launches_total {self.embed_eager_launches_total}",
                    f"warp_pipe_a_preempt_yields_total {self.pipe_a_preempt_yields_total}",
                    f"warp_green_ctx_active {self.green_ctx_active}",
                    f"warp_green_ctx_p0_sms {self.green_ctx_p0_sms}",
                    f"warp_green_ctx_backfill_sms {self.green_ctx_backfill_sms}",
                    f'warp_model_vram_audio_bytes{{model="{primary_id}"}} {self.vram_audio_bytes}',
                    f'warp_model_pinned_audio_bytes{{model="{primary_id}"}} {self.pinned_audio_bytes}',
                ]
            )
        if self.expose_gdn_cache_metrics:
            primary_id = self.model_ids[0] if self.model_ids else QWEN4_35B_MODEL_ID
            prom_lines.extend(
                [
                    f"warp_engine_gdn_snapshots_evacuated_total {self.gdn_evacuated_total}",
                    f"warp_engine_gdn_snapshots_restored_total {self.gdn_restored_total}",
                    f"warp_engine_gdn_snapshots_live {self.gdn_live}",
                    f"warp_engine_gdn_snapshots_evicted_total {self.gdn_evicted_total}",
                    f"warp_engine_gdn_snapshots_pinned_bytes {self.gdn_pinned_bytes}",
                    f'warp_model_vram_gdn_bytes{{model="{primary_id}"}} {self.vram_gdn_bytes}',
                    f'warp_model_host_ple_bytes{{model="{primary_id}"}} {self.host_ple_bytes}',
                ]
            )
        prom = ("\n".join(prom_lines) + "\n").encode()
        await self._write_response(writer, 200, "text/plain; version=0.0.4", prom)

    async def _handle_chat_post(self, writer: asyncio.StreamWriter, body: bytes) -> None:
        payload = json.loads(body.decode("utf-8"))
        self.requests_received.append(payload)
        if self.chat_status_code != 200:
            await self._write_response(writer, self.chat_status_code, "text/plain", b"chat backend failed")
            return
        if self.expose_decode_steps and self.decode_steps_per_request > 0:
            self.decode_steps_total += self.decode_steps_per_request
        if self.expose_phase16_metrics:
            self.spec_draft_total += self.spec_draft_per_req
            self.spec_accepted_total += self.spec_accepted_per_req
            self.spec_verify_total += self.spec_verify_per_req
            self.spec_suffix_total += self.spec_suffix_per_req
            self.spec_drafter_us_total += self.spec_drafter_us_per_req
            self.moe_gpu_us_total += self.moe_gpu_us_per_req
            self.moe_cpu_us_total += self.moe_cpu_us_per_req
            self.moe_cold_total += self.moe_cold_per_req
        if self.expose_vision_metrics:
            messages = payload.get("messages", [])
            content = messages[0].get("content") if messages else None
            if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") == "image_url" for part in content
            ):
                self.vision_images_total += self.vision_images_per_req
                self.vision_encode_us_total += self.vision_encode_us_per_req
                self.encoder_borrow_total += self.encoder_borrow_per_req
                self.encoder_borrow_us_total += self.encoder_borrow_us_per_req
            if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") == "input_audio" for part in content
            ):
                self.audio_clips_total += 1
                self.audio_encode_us_total += self.audio_encode_us_per_req
        if self.expose_gdn_cache_metrics:
            self.gdn_evacuated_total += self.gdn_evacuated_per_req
            self.gdn_restored_total += self.gdn_restored_per_req
            self.gdn_evicted_total += self.gdn_evicted_per_req
        await self._send_sse_response(writer, payload)

    async def _handle_classify_post(self, writer: asyncio.StreamWriter, body: bytes) -> None:
        self.classify_overlap_observations.append((self.chat_chunks_emitted, self.chat_streams_completed))
        payload = json.loads(body.decode("utf-8"))
        self.classify_requests_received.append(payload)
        if self.classify_delay_s > 0.0:
            await asyncio.sleep(self.classify_delay_s)
        if self.classify_status_code != 200:
            if self.classify_raw_error_body is not None:
                await self._write_response(
                    writer,
                    self.classify_status_code,
                    "text/plain",
                    self.classify_raw_error_body,
                )
                return
            err_body = json.dumps({"error": {"message": "classify failed"}}).encode("utf-8")
            await self._write_response(writer, self.classify_status_code, "application/json", err_body)
            return
        resp_obj = {
            "model": payload.get("model", "pplx-decider:4b"),
            "mode": payload.get("mode", "separate"),
            "results": {qkey: {"noul": 0.9, "margin": 2.1} for qkey in payload.get("questions", {})},
        }
        resp_bytes = json.dumps(resp_obj, separators=(",", ":")).encode("utf-8")
        await self._write_response(writer, 200, "application/json", resp_bytes)

    async def _handle_embeddings_post(self, writer: asyncio.StreamWriter, body: bytes) -> None:
        self.embed_overlap_observations.append((self.chat_chunks_emitted, self.chat_streams_completed))
        payload = json.loads(body.decode("utf-8"))
        self.embed_requests_received.append(payload)
        if self.embed_delay_s > 0.0:
            await asyncio.sleep(self.embed_delay_s)
        if self.embed_status_code != 200:
            err_body = json.dumps({"error": {"message": "embeddings failed"}}).encode("utf-8")
            await self._write_response(writer, self.embed_status_code, "application/json", err_body)
            return
        raw_input = payload.get("input")
        item_count = len(raw_input) if isinstance(raw_input, list) else 1
        dim = int(payload.get("dimensions", 768))
        enc_fmt = str(payload.get("encoding_format", "float"))
        self.embed_requests_total += 1
        self.embed_items_total += item_count
        if item_count == 1 and isinstance(raw_input, str):
            self.embed_graph_launches_total += 1
        else:
            self.embed_eager_launches_total += 1
        self.pipe_a_preempt_yields_total += self.pipe_a_preempt_yields_per_embed
        b64_vec = base64.b64encode(struct.pack(f"<{dim}f", *([0.125] * dim))).decode("ascii")
        data = [
            {
                "object": "embedding",
                "index": idx,
                "embedding": b64_vec if enc_fmt == "base64" else [0.125] * min(dim, 8),
            }
            for idx in range(item_count)
        ]
        resp_obj = {
            "object": "list",
            "data": data,
            "model": payload.get("model", EMBEDDING_GEMMA2_MODEL_ID),
            "usage": {"prompt_tokens": 32 * item_count, "total_tokens": 32 * item_count},
        }
        await self._write_response(writer, 200, "application/json", json.dumps(resp_obj).encode("utf-8"))

    async def _handle_rerank_post(self, writer: asyncio.StreamWriter, body: bytes) -> None:
        payload = json.loads(body.decode("utf-8"))
        self.rerank_requests_received.append(payload)
        if self.rerank_delay_s > 0.0:
            await asyncio.sleep(self.rerank_delay_s)
        if self.rerank_status_code != 200:
            err_body = json.dumps({"error": {"message": "rerank failed"}}).encode("utf-8")
            await self._write_response(writer, self.rerank_status_code, "application/json", err_body)
            return
        docs = payload.get("documents", [])
        top_n = int(payload.get("top_n", len(docs)))
        mode = str(payload.get("mode", "dense"))
        self.embed_requests_total += 1
        self.embed_items_total += 1 + len(docs)
        self.embed_eager_launches_total += 1
        results = [{"index": idx, "relevance_score": 1.0 - idx * 0.05} for idx in range(min(top_n, len(docs)))]
        resp_obj = {
            "id": "rerank-1",
            "model": payload.get("model", EMBEDDING_GEMMA2_MODEL_ID),
            "mode": mode,
            "results": results,
            "usage": {"total_tokens": 256},
        }
        await self._write_response(writer, 200, "application/json", json.dumps(resp_obj).encode("utf-8"))

    async def _dispatch_request(
        self,
        writer: asyncio.StreamWriter,
        method: str,
        path: str,
        headers: dict[str, str],
        body: bytes,
    ) -> None:
        self.auth_headers_seen.append(headers.get("authorization"))
        if self.required_api_key and path.startswith("/v1/"):
            expected = f"Bearer {self.required_api_key}"
            if headers.get("authorization") != expected:
                await self._write_response(writer, 401, "application/json", b'{"error":{"message":"unauth"}}')
                return

        if method == "GET" and path == "/health":
            await self._write_response(writer, 200, "application/json", b'{"status":"ok","loaded":true}')
        elif method == "GET" and path == "/v1/models":
            models_payload = {"object": "list", "data": [{"id": mid} for mid in self.model_ids]}
            body_bytes = json.dumps(models_payload, separators=(",", ":")).encode("utf-8")
            await self._write_response(writer, 200, "application/json", body_bytes)
        elif method == "GET" and path == "/metrics":
            await self._handle_metrics_get(writer)
        elif method == "POST" and path == "/v1/chat/completions":
            await self._handle_chat_post(writer, body)
        elif method == "POST" and path == "/v1/classify":
            await self._handle_classify_post(writer, body)
        elif method == "POST" and path == "/v1/embeddings":
            await self._handle_embeddings_post(writer, body)
        elif method == "POST" and path == "/v1/rerank":
            await self._handle_rerank_post(writer, body)
        else:
            await self._write_response(writer, 404, "application/json", b'{"error":"not found"}')

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            while True:
                req_line = await reader.readline()
                if not req_line:
                    break
                method, path, _ = req_line.decode("latin-1").strip().split(" ", 2)
                headers: dict[str, str] = {}
                while True:
                    h_line = await reader.readline()
                    if not h_line or h_line in (b"\r\n", b"\n"):
                        break
                    k, v = h_line.decode("latin-1").split(":", 1)
                    headers[k.strip().lower()] = v.strip()
                content_len = int(headers.get("content-length", "0"))
                body = await reader.readexactly(content_len) if content_len > 0 else b""
                await self._dispatch_request(writer, method, path, headers, body)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            await writer.wait_closed()


def test_nvml_process_tree_vram_and_rss_ignore_unrelated_desktop_procs(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    # Synthetic /proc:
    # - 100: Python launcher (pgrp leader 100, ppid 1, no CUDA)
    # - 101: C++ engine child (comm with spaces & parens, ppid 100, pgrp 100, 8192 MiB VRAM)
    # - 102: Grandchild CUDA worker (ppid 101, pgrp 100, 512 MiB VRAM)
    # - 103: Detached pgrp member reparented to init (ppid 1, pgrp 100, 256 MiB VRAM)
    # - 999: Unrelated Wayland/Chrome desktop GPU client (ppid 1, pgrp 999, 1024 MiB VRAM)
    entries = {
        100: ("python3", 1, 100, 102400),
        101: ("basalt (engine worker)", 100, 100, 204800),
        102: ("cuda-worker", 101, 100, 51200),
        103: ("pgrp-helper", 1, 100, 10240),
        999: ("kwin_wayland", 1, 999, 999999),
    }
    for pid, (comm, ppid, pgid, vm_hwm_kib) in entries.items():
        pdir = proc_root / str(pid)
        pdir.mkdir(parents=True)
        (pdir / "stat").write_text(f"{pid} ({comm}) S {ppid} {pgid} {pgid} 0 -1\n", encoding="utf-8")
        (pdir / "status").write_text(f"Name:\t{comm}\nVmHWM:\t{vm_hwm_kib} kB\n", encoding="utf-8")
    (proc_root / "self").mkdir()

    tree = collect_process_tree_pids(100, proc_root=proc_root)
    assert tree == {100, 101, 102, 103}

    mib = 1024 * 1024
    compute_procs = [
        (101, 8192 * mib),
        (102, 512 * mib),
        (103, 256 * mib),
        (999, 1024 * mib),
    ]
    assert sum_process_tree_vram_mib(100, compute_procs, proc_root=proc_root) == pytest.approx(8960.0)
    # Single-process launcher/engine (no CUDA children, only desktop GPU proc) returns None -> fallback path.
    assert sum_process_tree_vram_mib(100, [(999, 1024 * mib)], proc_root=proc_root) is None
    # NVML_VALUE_NOT_AVAILABLE entries are ignored without corrupting the sum.
    assert sum_process_tree_vram_mib(
        100,
        [(101, _NVML_VALUE_NOT_AVAILABLE_U64), (102, 512 * mib)],
        proc_root=proc_root,
    ) == pytest.approx(512.0)
    assert sum_process_tree_vram_mib(0, compute_procs, proc_root=proc_root) is None
    # Process-tree peak RSS sums launcher + children + pgrp without desktop process.
    assert read_proc_vm_hwm_mib(100, proc_root=proc_root) == pytest.approx((102400 + 204800 + 51200 + 10240) / 1024.0)


def test_nvml_throttle_mask_and_vram_peak_poller() -> None:
    assert THROTTLE_MASK == 0xE8
    assert ctypes.sizeof(_NvmlMemoryV2) == 40

    # Explicitly non-throttling reasons must return False.
    for non_throttle in (0x00, 0x01, 0x02, 0x04, 0x10, 0x100, 0x01 | 0x04 | 0x100):
        assert is_throttled(non_throttle) is False
        assert NvmlMonitor.is_throttled(non_throttle) is False

    # Any bit in 0xE8 must return True.
    for throttle_bit in (0x08, 0x20, 0x40, 0x80, 0x04 | 0x40):
        assert is_throttled(throttle_bit) is True
        assert NvmlMonitor.is_throttled(throttle_bit) is True

    backend = _FakeNvmlBackend(
        [
            NvmlSnapshot(2700, 13801, 60.0, 52, 0x04, 7100.0, 8000.0, 16000.0),
            NvmlSnapshot(2760, 13801, 135.0, 61, 0x40, 7450.0, 7650.0, 16000.0),
            NvmlSnapshot(2745, 13801, 128.0, 62, 0x00, 7320.0, 7780.0, 16000.0),
        ]
    )
    with NvmlMonitor(backend) as monitor:
        with VramPeakPoller(monitor, interval_s=0.01, pid=4242) as poller:
            time.sleep(0.035)
            summary = poller.stop()
        assert summary.vram_peak_mib == 7450.0
        assert summary.clocks_event_reasons == (0x04 | 0x40)
        assert is_throttled(summary.clocks_event_reasons) is True
        telem = summary.telemetry.to_dict()
        assert telem["sm_clock_mhz_before"] == 2700
        assert telem["sm_clock_mhz_after"] == 2745
        assert telem["temp_c_before"] == 52
        assert telem["temp_c_after"] == 62
        assert telem["clocks_event_reasons"] == (0x04 | 0x40)
        assert all(p == 4242 for p in backend.pids_seen)
    assert backend.closed is True

    settle_backend = _FakeNvmlBackend(
        [
            NvmlSnapshot(0, 0, 0.0, 40, 0, 1200.0),
            NvmlSnapshot(0, 0, 0.0, 40, 0, 350.0),
        ]
    )
    settle_mon = NvmlMonitor(settle_backend)
    snap = wait_for_clean_vram(settle_mon, max_used_mib=400.0, timeout_s=1.0, poll_interval_s=0.01)
    assert snap.vram_used_mib == 350.0

    stuck_mon = NvmlMonitor(_FakeNvmlBackend([NvmlSnapshot(0, 0, 0.0, 40, 0, 900.0)]))
    with pytest.raises(RuntimeError, match="did not settle"):
        wait_for_clean_vram(stuck_mon, max_used_mib=400.0, timeout_s=0.03, poll_interval_s=0.01)


def test_parse_sse_frames_skips_non_tokens_and_counts_all_delta_types() -> None:
    t0 = 1_000_000_000
    raw_frames = [
        (t0 + 1_000_000, b'{"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}'),
        (t0 + 10_000_000, b'{"choices":[{"index":0,"delta":{"reasoning":"plan"}}]}'),
        (t0 + 20_000_000, b'{"choices":[{"index":0,"delta":{"reasoning_content":"!"}}]}'),
        (t0 + 30_000_000, b'{"choices":[{"index":0,"delta":{"content":"Hi"}}]}'),
        (
            t0 + 40_000_000,
            b'{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":""}}]}}]}',
        ),
        (
            t0 + 50_000_000,
            b'{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}',
        ),
        (t0 + 55_000_000, b'{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}'),
        (
            t0 + 56_000_000,
            (
                b'{"choices":[],"usage":{"prompt_tokens":32,"completion_tokens":5,'
                b'"prompt_tokens_details":{"cached_tokens":8},"completion_tokens_details":{"reasoning_tokens":2}}}'
            ),
        ),
        (t0 + 57_000_000, b"[DONE]"),
    ]
    metrics = parse_sse_frames(raw_frames, t_start_ns=t0, t_end_ns=t0 + 58_000_000, status_code=200)
    assert metrics.ttft_ms == pytest.approx(10.0)
    assert metrics.e2e_ms == pytest.approx(58.0)
    assert metrics.emitted_deltas == 5
    assert metrics.itl_ms_list == pytest.approx([10.0, 10.0, 10.0, 10.0])
    assert metrics.prompt_tokens == 32
    assert metrics.completion_tokens == 5
    assert metrics.cached_tokens == 8
    assert metrics.reasoning_tokens == 2
    assert metrics.finish_reason == "tool_calls"
    assert metrics.content_text == "Hi"
    assert metrics.tool_calls_count == 1
    assert metrics.status_code == 200


def _install_deferred_json_spy(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Track json.loads calls that happen while SSE stream readers are active."""
    state = {"active": False}
    counts = [0]
    orig_loads = json.loads
    orig_read_chunked = sse_client._read_sse_chunked
    orig_read_cl = sse_client._read_sse_content_length

    def spy_loads(data: Any, *args: Any, **kwargs: Any) -> Any:
        if state["active"]:
            counts[0] += 1
        return orig_loads(data, *args, **kwargs)

    async def wrapped_chunked(
        reader: asyncio.StreamReader,
        *,
        first_token_event: asyncio.Event | None = None,
    ) -> list[tuple[int, bytes]]:
        state["active"] = True
        try:
            return await orig_read_chunked(reader, first_token_event=first_token_event)
        finally:
            state["active"] = False

    async def wrapped_cl(
        reader: asyncio.StreamReader,
        length: int,
        *,
        first_token_event: asyncio.Event | None = None,
    ) -> list[tuple[int, bytes]]:
        state["active"] = True
        try:
            return await orig_read_cl(reader, length, first_token_event=first_token_event)
        finally:
            state["active"] = False

    monkeypatch.setattr(sse_client, "_read_sse_chunked", wrapped_chunked)
    monkeypatch.setattr(sse_client, "_read_sse_content_length", wrapped_cl)
    monkeypatch.setattr(json, "loads", spy_loads)
    return counts


@pytest.mark.parametrize(("chunked", "split_mid"), [(True, False), (True, True), (False, False)])
def test_sse_client_tcp_nodelay_keepalive_auth_and_deferred_json_parsing(
    monkeypatch: pytest.MonkeyPatch,
    chunked: bool,
    split_mid: bool,
) -> None:
    loads_during_stream = _install_deferred_json_spy(monkeypatch)

    async def scenario() -> None:
        server = _MockSseServer(
            chunked=chunked,
            split_chunk_mid_line=split_mid,
            required_api_key="secret-token",
            delay_per_token_s=0.002 if chunked else 0.0,
            emit_reasoning=True,
        )
        url = await server.start()
        try:
            async with KeepAliveHttpClient(url, api_key="secret-token") as client:
                await client.prewarm(1)
                sock = client._idle[0].writer.get_extra_info("socket")
                assert int(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)) == 1

                m1 = await client.stream_chat_completion(
                    {"model": "gemma4:12b-it-qat", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}
                )
                m2 = await client.stream_chat_completion(
                    {"model": "gemma4:12b-it-qat", "messages": [{"role": "user", "content": "hi2"}], "max_tokens": 5}
                )
                assert client.opened_connections == 1
                assert m1.emitted_deltas == 5
                assert m2.emitted_deltas == 5
                assert m1.reasoning_tokens == 2
                assert m1.cached_tokens == 16
                assert len(m1.itl_ms_list) == 4
                assert m1.content_text == "t0 t1 t2 "

            async with KeepAliveHttpClient(url, api_key="wrong") as bad_client:
                with pytest.raises(HttpStatusError) as exc_info:
                    await bad_client.stream_chat_completion({"model": "gemma4:12b-it-qat", "messages": []})
                assert exc_info.value.status_code == 401
        finally:
            await server.stop()

    asyncio.run(scenario())
    assert loads_during_stream == [0]


def _make_sample_l2_baseline() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "git_sha": "deadbeef",
        "build_type": "Release",
        "cuda_version": "13.1",
        "driver_version": "595.112.07",
        "gpu_name": "NVIDIA GeForce RTX 5060 Ti",
        "gpu_slug": "rtx5060ti_16g",
        "sm_count": 36,
        "vram_usable_mib": 14546.25,
        "cpu_model": "Test CPU",
        "cpu_isa": "AVX2+VNNI",
        "prober_roofline": {
            "gddr7_bw_gbs": 420.10,
            "ddr_bw_gbs": 44.4,
            "pcie_h2d_gbs": 12.9,
            "pcie_d2h_gbs": 14.2,
            "bf16_tflops": 51.8,
            "fp8_tflops": 206.8,
            "int8_tops": 206.8,
            "nvfp4_tflops": 413.6,
            "sm_clock_mhz": 2820,
            "l2_cache_bytes": 33554432,
            "cpu_llc_bytes": 20971520,
            "probe_duration_ms": 38.2,
        },
        "throttled": False,
        "clocks_event_reasons": 0,
        "model_id": "gemma4:12b-it-qat",
        "model_sha256": "0" * 64,
        "cases": [
            {
                "id": "l2_pp512_ttft_ms",
                "level": "L2",
                "suite": "engine",
                "metric": "ttft",
                "unit": "ms",
                "direction": "lower_is_better",
                "p50": 50.0,
                "p95": 52.0,
                "p99": 53.0,
                "min": 49.0,
                "iqr": 0.5,
                "vram_peak_mib": 7396.0,
                "pinned_ram_peak_mib": 1984.0,
                "rss_peak_mib": 2921.0,
                "sla_limit": None,
                "mbu_pct": None,
                "mfu_pct": None,
                "ddr_bw_pct": None,
                "telemetry": None,
            },
            {
                "id": "l2_tg128_b1_tok_s",
                "level": "L2",
                "suite": "engine",
                "metric": "decode_throughput",
                "unit": "tok/s",
                "direction": "higher_is_better",
                "p50": 50.0,
                "p95": 50.5,
                "p99": 50.6,
                "min": 49.5,
                "iqr": 0.3,
                "vram_peak_mib": 7314.0,
                "pinned_ram_peak_mib": 1984.0,
                "rss_peak_mib": 2921.0,
                "sla_limit": None,
                "mbu_pct": 85.0,
                "mfu_pct": None,
                "ddr_bw_pct": None,
                "telemetry": None,
            },
        ],
    }


def _assert_overhead_gates(l2_doc: dict[str, Any], l3_doc: dict[str, Any]) -> None:
    good_l3 = copy.deepcopy(l3_doc)
    for case in good_l3["cases"]:
        if case["id"] == "l3_pp512_ttft_ms":
            case["p50"] = 50.8
        if case["id"] == "l3_tg128_b1_tok_s":
            case["p50"] = 49.5
    ok_md, ok_violations = render_l3_vs_l2_overhead(l2_doc, good_l3)
    assert not ok_violations
    assert "Overhead Gate: PASS" in ok_md

    bad_l3 = copy.deepcopy(good_l3)
    for case in bad_l3["cases"]:
        if case["id"] == "l3_pp512_ttft_ms":
            case["p50"] = 52.5
        if case["id"] == "l3_tg128_b1_tok_s":
            case["p50"] = 48.0
    bad_md, bad_violations = render_l3_vs_l2_overhead(l2_doc, bad_l3)
    assert len(bad_violations) == 2
    assert "Overhead Gate: FAIL" in bad_md


def test_bench_serve_emits_valid_v1_json_passing_bench_diff_and_overhead_gate(tmp_path: Path) -> None:
    l2_doc = _make_sample_l2_baseline()
    l2_baseline_path = tmp_path / "l2_gemma4_12b.json"
    l2_baseline_path.write_text(json.dumps(l2_doc), encoding="utf-8")

    async def run_suite() -> dict[str, Any]:
        server = _MockSseServer(chunked=True, delay_per_token_s=0.001)
        url = await server.start()
        fake_nvml = NvmlMonitor(_FakeNvmlBackend([NvmlSnapshot(2775, 13801, 134.5, 59, 0x04, 7350.0, 7200.0, 16000.0)]))
        try:
            config = ServeBenchConfig(
                url=url,
                server_pid=os.getpid(),
                warmup=1,
                passes=2,
                max_tokens=6,
                no_probe=True,
                l2_baseline_path=l2_baseline_path,
            )
            doc, _ = await run_l3_bench_async(config, monitor=fake_nvml)
            return doc
        finally:
            await server.stop()

    doc = asyncio.run(run_suite())
    assert is_schema_v1(doc)
    assert doc["throttled"] is False
    assert doc["clocks_event_reasons"] == 0x04
    assert doc["gpu_slug"] == "rtx5060ti_16g"
    assert doc["model_id"] == "gemma4:12b-it-qat"
    assert [c["id"] for c in doc["cases"]] == [
        "l3_pp512_tok_s",
        "l3_pp512_ttft_ms",
        "l3_tg128_b1_tok_s",
        "l3_tg128_b1_itl_ms",
        "l3_tg128_b2_tok_s",
        "l3_tg128_b2_itl_ms",
        "l3_tg128_b4_tok_s",
        "l3_tg128_b4_itl_ms",
        "l3_tg128_b1_llg_json_tok_s",
        "l3_tg128_b1_llg_json_itl_ms",
        "l3_tg128_b1_llg_tools_tok_s",
        "l3_tg128_b1_llg_tools_itl_ms",
    ]
    b1_case = next(c for c in doc["cases"] if c["id"] == "l3_tg128_b1_tok_s")
    assert b1_case["level"] == "L3"
    assert b1_case["mbu_pct"] is not None
    assert b1_case["mbu_pct"] > 0.0
    assert b1_case["pinned_ram_peak_mib"] == pytest.approx(1984.0)
    assert b1_case["rss_peak_mib"] > 0.0
    assert b1_case["vram_peak_mib"] == pytest.approx(7350.0)
    assert b1_case["telemetry"]["sm_clock_mhz_after"] == 2775

    serialized = format_bench_result_json(doc)
    case_lines = [line for line in serialized.splitlines() if line.startswith('    {"ddr_bw_pct":')]
    assert len(case_lines) == len(doc["cases"])

    report, violations = compare_runs(doc, copy.deepcopy(doc))
    assert not violations
    assert "Result: PASS (12 case(s))" in report

    p1 = tmp_path / "l3_base.json"
    p2 = tmp_path / "l3_cur.json"
    p1.write_text(serialized, encoding="utf-8")
    p2.write_text(serialized, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(BENCH_DIFF_SCRIPT), "--strict", str(p1), str(p2)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    _assert_overhead_gates(l2_doc, doc)


def test_bench_serve_autolaunch_cli_and_sigterm_cleanup(tmp_path: Path) -> None:
    mock_bin = tmp_path / "mock_warp"
    mock_bin.write_text(
        """#!/usr/bin/env python3
import http.server
import json
import signal
import sys

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_args):
        return
    def do_GET(self):
        if self.path == "/health":
            body = b'{"status":"ok","loaded":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/metrics":
            body = b"warp_pinned_ram_peak_bytes 1048576\\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = b'{"object":"list","data":[{"id":"gemma4:12b-it-qat"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        events = [
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\\n\\n',
            b'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\\n\\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":512,"completion_tokens":1}}\\n\\n',
            b'data: [DONE]\\n\\n',
        ]
        body = b"".join(events)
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
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", 0))
        free_port = int(probe_sock.getsockname()[1])

    model_path = tmp_path / "dummy.warp"
    model_path.write_bytes(b"not-a-real-warp")
    out_json = tmp_path / "l3_out.json"
    rc = bench_serve.main(
        [
            "--warp-bin",
            str(mock_bin),
            "--model-path",
            str(model_path),
            "--port",
            str(free_port),
            "--model",
            "gemma4:12b-it-qat",
            "--cases",
            "pp512",
            "--warmup",
            "0",
            "--passes",
            "2",
            "--no-probe",
            "--no-nvml",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    out_doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert [c["id"] for c in out_doc["cases"]] == ["l3_pp512_tok_s", "l3_pp512_ttft_ms"]
    assert out_doc["cases"][0]["pinned_ram_peak_mib"] == pytest.approx(1.0)
    assert out_doc["cases"][0]["rss_peak_mib"] > 0.0


def test_helper_parsers_and_validation() -> None:
    assert parse_l3_case_filter(None) == bench_serve.L3_VALID_CASES
    assert parse_l3_case_filter("tg128_b4,pp512") == ("pp512", "tg128_b4")
    with pytest.raises(ValueError, match="unsupported --cases"):
        parse_l3_case_filter("pp999")
    with pytest.raises(ValueError, match="empty entries"):
        parse_l3_case_filter("pp512,")

    stats = compute_stats([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats.min == 10.0
    assert stats.p50 == 30.0
    assert stats.iqr == 20.0

    prom = parse_prometheus_metrics('# HELP x\nwarp_pinned_ram_peak_bytes{m="a"} 2097152\n')
    assert prom["warp_pinned_ram_peak_bytes"] == 2097152.0
    assert read_proc_vm_hwm_mib(os.getpid()) > 0.0
    assert read_proc_vm_hwm_mib(None) == 0.0


def test_cold_prompt_budget_and_warmup_self_calibration() -> None:
    assert default_cold_word_budget(32768) == 32768 - 34
    assert default_cold_word_budget(512) == 512 - 34
    assert default_cold_word_budget(16) == 8

    # End-to-end calibration in _run_pp512_case against a server with fixed template overhead.
    async def run_pp512() -> tuple[list[dict[str, Any]], dict[str, Any]]:
        server = _MockSseServer(chunked=True, delay_per_token_s=0.0, template_overhead_tokens=11)
        url = await server.start()
        try:
            config = ServeBenchConfig(
                url=url,
                cases=("pp512",),
                warmup=1,
                passes=3,
                no_probe=True,
                no_nvml=True,
            )
            doc, _ = await run_l3_bench_async(config)
            return server.requests_received, doc
        finally:
            await server.stop()

    reqs, doc = asyncio.run(run_pp512())
    # Warmup (off-target) + 1 re-check + 3 measured passes = 5 requests.
    assert len(reqs) == 5
    # Measured passes (last 3) must hit exact 512 tokens (words + 11 template overhead).
    for req in reqs[-3:]:
        prompt_text = str(req["messages"][0]["content"])
        assert len(prompt_text.split()) + 11 == 512
    assert len({str(r["messages"][0]["content"]) for r in reqs}) == 5
    assert [c["id"] for c in doc["cases"]] == ["l3_pp512_tok_s", "l3_pp512_ttft_ms"]

    # Nonlinear shift on re-check adjusts once more cleanly.
    seen_budgets: list[int] = []
    call_idx = 0

    async def fake_send(prompt: str) -> StreamMetrics:
        nonlocal call_idx
        call_idx += 1
        words = len(prompt.split())
        seen_budgets.append(words)
        # First call off by -14, re-check off by +1 due to subword boundary.
        extra = 1 if call_idx == 2 else 0
        prompt_toks = words + 10 + extra
        return StreamMetrics(
            ttft_ms=1.0,
            e2e_ms=1.0,
            itl_ms_list=[],
            prompt_tokens=prompt_toks,
            completion_tokens=1,
            cached_tokens=0,
            reasoning_tokens=0,
            emitted_deltas=1,
            finish_reason="stop",
            content_text="x",
            tool_calls_count=0,
            status_code=200,
        )

    nonce = 1

    def next_nonce() -> int:
        nonlocal nonce
        val = nonce
        nonce += 1
        return val

    calibrated = asyncio.run(calibrate_cold_word_budget(fake_send, target_tokens=512, warmup=1, next_nonce=next_nonce))
    assert call_idx == 2
    final_prompt = make_cold_prompt(512, nonce=99, word_budget=calibrated)
    assert len(final_prompt.split()) + 10 == 511  # Adjusted by -1 after +1 re-check overshoot.


def test_calibrate_cold_word_budget_tiktoken_128k_never_exceeds_max_context() -> None:
    target_tokens = 131_072
    max_context = 147_456
    tok_per_word = 1.25
    template_overhead = 16

    def tokenize_len(prompt: str) -> int:
        return round(len(prompt.split()) * tok_per_word) + template_overhead

    # Consecutive nonces (even and odd) must visit all 64 vocabulary words uniformly so
    # tokens/word does not drift between probe and measured passes on BPE tokenizers.
    for test_nonce in (1, 2, 9, 10):
        sample_words = make_cold_prompt(1024, nonce=test_nonce, word_budget=64).split()[5:69]
        assert len({w.rstrip(".") for w in sample_words}) == 64

    for warmup in (1, 0):
        observed_prompts: list[int] = []

        async def fake_tiktoken_send(prompt: str, *, _obs: list[int] = observed_prompts) -> StreamMetrics:
            prompt_toks = tokenize_len(prompt)
            assert prompt_toks <= max_context, f"calibration probe overshot max_context: {prompt_toks} > {max_context}"
            _obs.append(prompt_toks)
            return StreamMetrics(
                ttft_ms=1.0,
                e2e_ms=1.0,
                itl_ms_list=[],
                prompt_tokens=prompt_toks,
                completion_tokens=1,
                cached_tokens=0,
                reasoning_tokens=0,
                emitted_deltas=1,
                finish_reason="stop",
                content_text="x",
                tool_calls_count=0,
                status_code=200,
            )

        nonce = 1

        def next_nonce() -> int:
            nonlocal nonce
            val = nonce
            nonce += 1
            return val

        calibrated = asyncio.run(
            calibrate_cold_word_budget(
                fake_tiktoken_send,
                target_tokens=target_tokens,
                warmup=warmup,
                next_nonce=next_nonce,
            )
        )
        assert observed_prompts
        assert max(observed_prompts) <= max_context
        final_tokens = tokenize_len(make_cold_prompt(target_tokens, nonce=99, word_budget=calibrated))
        assert final_tokens <= max_context
        if warmup == 1:
            assert abs(final_tokens - target_tokens) <= 4
        else:
            assert target_tokens * 0.95 <= final_tokens <= target_tokens


def test_batch_decode_tok_s_and_itl_remove_prefill_stagger_bias() -> None:
    ms = 1_000_000

    # Serialized prefill stagger (Warp-style B=4): first tokens arrive at 10, 20, 30, 40 ms,
    # then all 4 streams decode in lockstep every 10 ms from 50 ms through 1310 ms (127 steps).
    serialized_streams: list[StreamMetrics] = []
    for slot in range(4):
        first_ns = (slot + 1) * 10 * ms
        decode_ts = tuple((50 + step * 10) * ms for step in range(127))
        ts = (first_ns, *decode_ts)
        itl = [(ts[i] - ts[i - 1]) / 1e6 for i in range(1, len(ts))]
        serialized_streams.append(
            StreamMetrics(
                ttft_ms=first_ns / 1e6,
                e2e_ms=ts[-1] / 1e6,
                itl_ms_list=itl,
                prompt_tokens=128,
                completion_tokens=128,
                cached_tokens=0,
                reasoning_tokens=0,
                emitted_deltas=128,
                finish_reason="length",
                content_text="x",
                tool_calls_count=0,
                status_code=200,
                first_token_ns=ts[0],
                last_token_ns=ts[-1],
                token_ts_ns=ts,
            )
        )

    # True batched decode: 4 streams * 127 tokens / 1.27 s = 400.0 tok/s (no stagger penalty).
    assert compute_batch_decode_tok_s(serialized_streams) == pytest.approx(400.0)
    batch_itl = collect_batch_decode_itl_ms(serialized_streams)
    assert batch_itl
    itl_stats = compute_stats(batch_itl)
    assert itl_stats.p50 == pytest.approx(10.0)
    assert itl_stats.p95 == pytest.approx(10.0)
    assert itl_stats.p99 == pytest.approx(10.0)

    # Overlapped decode during prefill stagger (continuous batching): stream 0 already decoded at
    # 20, 30, 40 ms before stream 3 finishes prefill at 40 ms. Must NOT overcount pre-40ms tokens.
    overlap_streams: list[StreamMetrics] = []
    stream_ts_list = [
        (10 * ms, 20 * ms, 30 * ms, 40 * ms, 50 * ms, 60 * ms, 70 * ms),
        (20 * ms, 30 * ms, 40 * ms, 50 * ms, 60 * ms, 70 * ms),
        (30 * ms, 40 * ms, 50 * ms, 60 * ms, 70 * ms),
        (40 * ms, 50 * ms, 60 * ms, 70 * ms),
    ]
    for ts in stream_ts_list:
        itl = [(ts[i] - ts[i - 1]) / 1e6 for i in range(1, len(ts))]
        overlap_streams.append(
            StreamMetrics(
                ttft_ms=ts[0] / 1e6,
                e2e_ms=ts[-1] / 1e6,
                itl_ms_list=itl,
                prompt_tokens=128,
                completion_tokens=len(ts),
                cached_tokens=0,
                reasoning_tokens=0,
                emitted_deltas=len(ts),
                finish_reason="length",
                content_text="x",
                tool_calls_count=0,
                status_code=200,
                first_token_ns=ts[0],
                last_token_ns=ts[-1],
                token_ts_ns=ts,
            )
        )
    # Strictly after t_dec_start=40ms: 3 tokens per stream * 4 = 12 tokens over 30 ms = 400.0 tok/s.
    assert compute_batch_decode_tok_s(overlap_streams) == pytest.approx(400.0)
    overlap_itl = collect_batch_decode_itl_ms(overlap_streams)
    assert all(val == pytest.approx(10.0) for val in overlap_itl)

    # Usage-scaled coalesced SSE deltas: 21 completion tokens across 11 deltas -> scale 20/10 = 2.0.
    coalesced: list[StreamMetrics] = []
    for slot in range(2):
        first_ns = (slot + 1) * 10 * ms
        ts = (first_ns, *(30 * ms + step * 10 * ms for step in range(10)))
        coalesced.append(
            StreamMetrics(
                ttft_ms=first_ns / 1e6,
                e2e_ms=ts[-1] / 1e6,
                itl_ms_list=[10.0] * 10,
                prompt_tokens=64,
                completion_tokens=21,
                cached_tokens=0,
                reasoning_tokens=0,
                emitted_deltas=11,
                finish_reason="length",
                content_text="x",
                tool_calls_count=0,
                status_code=200,
                first_token_ns=ts[0],
                last_token_ns=ts[-1],
                token_ts_ns=ts,
            )
        )
    # t_dec_start=20ms, t_dec_end=120ms (0.1s), 10 post deltas * scale 2.0 * 2 streams = 40 -> 400.0 tok/s.
    assert compute_batch_decode_tok_s(coalesced) == pytest.approx(400.0)


def _read_http_request(reader: asyncio.StreamReader) -> Any:
    async def _inner() -> bool:
        req_line = await reader.readline()
        if not req_line:
            return False
        content_len = 0
        while True:
            h_line = await reader.readline()
            if not h_line or h_line in (b"\r\n", b"\n"):
                break
            k, v = h_line.decode("latin-1").split(":", 1)
            if k.strip().lower() == "content-length":
                content_len = int(v.strip())
        if content_len > 0:
            await reader.readexactly(content_len)
        return True

    return _inner()


def test_sse_client_stale_keepalive_single_retry() -> None:
    async def scenario() -> None:
        conn_count = 0

        async def handle_stale_keepalive(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            nonlocal conn_count
            conn_count += 1
            my_conn = conn_count
            try:
                if not await _read_http_request(reader):
                    return
                body = (
                    b'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
                    b'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":1}}\n\n'
                    b"data: [DONE]\n\n"
                )
                head = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    "Connection: keep-alive\r\n\r\n"
                ).encode("ascii")
                writer.write(head + body)
                await writer.drain()
                if my_conn == 1:
                    # Drop idle socket as soon as the 2nd request starts arriving without sending headers.
                    await reader.read(64)
                    return
            finally:
                writer.close()
                await writer.wait_closed()

        srv_stale = await asyncio.start_server(handle_stale_keepalive, "127.0.0.1", 0)
        port_stale = int(srv_stale.sockets[0].getsockname()[1])
        try:
            async with KeepAliveHttpClient(f"http://127.0.0.1:{port_stale}", timeout_s=5.0) as client:
                m1 = await client.stream_chat_completion({"model": "m", "messages": []})
                assert m1.content_text == "ok"
                assert client.opened_connections == 1
                m2 = await client.stream_chat_completion({"model": "m", "messages": []})
                assert m2.content_text == "ok"
                assert client.opened_connections == 2
                assert m2.ttft_ms < 500.0
                assert len(m2.token_ts_ns) == 1
        finally:
            srv_stale.close()
            await srv_stale.wait_closed()

    asyncio.run(scenario())


def test_sse_client_content_length_without_trailing_newline() -> None:
    async def scenario() -> None:
        async def handle_no_trailing_nl(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                for idx in range(2):
                    if not await _read_http_request(reader):
                        return
                    body = f'data: {{"choices":[{{"index":0,"delta":{{"content":"msg{idx}"}}}}]}}'.encode()
                    head = (
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream\r\n"
                        f"Content-Length: {len(body)}\r\n"
                        "Connection: keep-alive\r\n\r\n"
                    ).encode("ascii")
                    writer.write(head + body)
                    await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        srv_cl = await asyncio.start_server(handle_no_trailing_nl, "127.0.0.1", 0)
        port_cl = int(srv_cl.sockets[0].getsockname()[1])
        try:
            async with KeepAliveHttpClient(f"http://127.0.0.1:{port_cl}", timeout_s=2.0) as client:
                r1 = await client.stream_chat_completion({"model": "m", "messages": []})
                r2 = await client.stream_chat_completion({"model": "m", "messages": []})
                assert r1.content_text == "msg0"
                assert r2.content_text == "msg1"
                assert client.opened_connections == 1
        finally:
            srv_cl.close()
            await srv_cl.wait_closed()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "raw_response",
    [
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhelloXX0\r\n\r\n",
    ],
)
def test_sse_client_rejects_truncated_and_malformed_chunked_framing(raw_response: bytes) -> None:
    async def scenario() -> None:
        async def handle_bad_chunked(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await _read_http_request(reader)
                writer.write(raw_response)
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        srv_bad = await asyncio.start_server(handle_bad_chunked, "127.0.0.1", 0)
        port_bad = int(srv_bad.sockets[0].getsockname()[1])
        try:
            async with KeepAliveHttpClient(f"http://127.0.0.1:{port_bad}", timeout_s=2.0) as client:
                with pytest.raises(ConnectionError):
                    await client.request("GET", "/bad")
                with pytest.raises(ConnectionError):
                    await client.stream_chat_completion({"model": "m", "messages": []})
        finally:
            srv_bad.close()
            await srv_bad.wait_closed()

    asyncio.run(scenario())


def test_subprocess_large_stderr_no_deadlock_and_process_group_cleanup(tmp_path: Path) -> None:
    child_pid_file = tmp_path / "child.pid"
    mock_bin = tmp_path / "noisy_warp"
    mock_bin.write_text(
        f"""#!/usr/bin/env python3
import http.server
import signal
import subprocess
import sys

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])

# Write > 128 KiB to stderr (far exceeding Linux 64 KiB pipe buffer).
sys.stderr.write("X" * (200 * 1024) + "\\n")
sys.stderr.flush()

# Spawn a background child in the same process group to verify process-group cleanup.
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({str(child_pid_file)!r}, "w", encoding="utf-8") as fh:
    fh.write(str(child.pid))

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_args):
        return
    def do_GET(self):
        body = b'{{"status":"ok","loaded":true}}' if self.path == "/health" else b"warp_pinned_ram_peak_bytes 0\\n"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        body = (
            b'data: {{"choices":[{{"index":0,"delta":{{"content":"ok"}}}}]}}\\n\\n'
            b'data: {{"choices":[],"usage":{{"prompt_tokens":512,"completion_tokens":1}}}}\\n\\n'
            b'data: [DONE]\\n\\n'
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
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", 0))
        free_port = int(probe_sock.getsockname()[1])

    model_path = tmp_path / "dummy.warp"
    model_path.write_bytes(b"not-a-real-warp")
    doc, _ = asyncio.run(
        run_l3_bench_async(
            ServeBenchConfig(
                warp_bin=mock_bin,
                model_path=model_path,
                port=free_port,
                model_id="gemma4:12b-it-qat",
                cases=("pp512",),
                warmup=0,
                passes=1,
                no_probe=True,
                no_nvml=True,
            )
        )
    )
    assert len(doc["cases"]) == 2
    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)

    # Premature crash surfaces tail of TemporaryFile stderr in RuntimeError.
    crash_bin = tmp_path / "crash_warp"
    crash_bin.write_text(
        """#!/usr/bin/env python3
import sys
sys.stderr.write("noise\\n" * 20000)
sys.stderr.write("FATAL: synthetic crash sentinel\\n")
sys.stderr.flush()
sys.exit(2)
""",
        encoding="utf-8",
    )
    crash_bin.chmod(crash_bin.stat().st_mode | stat.S_IXUSR)
    with pytest.raises(RuntimeError, match="FATAL: synthetic crash sentinel"):
        asyncio.run(
            run_l3_bench_async(
                ServeBenchConfig(
                    warp_bin=crash_bin,
                    model_path=model_path,
                    port=free_port,
                    model_id="gemma4:12b-it-qat",
                    cases=("pp512",),
                    startup_timeout_s=5.0,
                    no_probe=True,
                    no_nvml=True,
                )
            )
        )

    # Stubborn process ignoring SIGTERM is cleaned up via SIGKILL process-group fallback.
    stubborn = subprocess.Popen(
        [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    terminate_process(stubborn, timeout_s=0.15)
    assert stubborn.poll() is not None
    with pytest.raises(ProcessLookupError):
        os.killpg(stubborn.pid, 0)


def test_llg_mbu_uses_decode_steps_metric_or_none_when_absent(tmp_path: Path) -> None:
    l2_doc = _make_sample_l2_baseline()
    l2_baseline_path = tmp_path / "l2.json"
    l2_baseline_path.write_text(json.dumps(l2_doc), encoding="utf-8")

    # 1. With decode_steps exposed: 20 emitted tokens over ~180 ms (~105 tok/s -> would be >180% MBU
    # if naively computed from tok/s), but only 6 GPU decode_steps -> true MBU ~55% (<100%).
    async def run_with_steps() -> dict[str, Any]:
        server = _MockSseServer(
            chunked=True,
            delay_per_token_s=0.008,
            expose_decode_steps=True,
            decode_steps_per_request=6,
        )
        url = await server.start()
        try:
            doc, _ = await run_l3_bench_async(
                ServeBenchConfig(
                    url=url,
                    cases=("tg128_b1_llg_json",),
                    warmup=0,
                    passes=2,
                    max_tokens=20,
                    no_probe=True,
                    no_nvml=True,
                    l2_baseline_path=l2_baseline_path,
                )
            )
            return doc
        finally:
            await server.stop()

    doc_with = asyncio.run(run_with_steps())
    llg_case = next(c for c in doc_with["cases"] if c["id"] == "l3_tg128_b1_llg_json_tok_s")
    assert llg_case["mbu_pct"] is not None
    assert 0.0 < llg_case["mbu_pct"] < 100.0

    # 2. Without decode_steps in /metrics: mbu_pct must be None (never inflated from tok/s).
    async def run_without_steps() -> dict[str, Any]:
        server = _MockSseServer(chunked=True, delay_per_token_s=0.002, expose_decode_steps=False)
        url = await server.start()
        try:
            doc, _ = await run_l3_bench_async(
                ServeBenchConfig(
                    url=url,
                    cases=("tg128_b1_llg_json", "tg128_b1_llg_tools"),
                    warmup=0,
                    passes=1,
                    max_tokens=8,
                    no_probe=True,
                    no_nvml=True,
                    l2_baseline_path=l2_baseline_path,
                )
            )
            return doc
        finally:
            await server.stop()

    doc_without = asyncio.run(run_without_steps())
    for cid in ("l3_tg128_b1_llg_json_tok_s", "l3_tg128_b1_llg_tools_tok_s"):
        case = next(c for c in doc_without["cases"] if c["id"] == cid)
        assert case["mbu_pct"] is None

    # Verify premature exit path without stderr_file.
    proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"], stdout=subprocess.DEVNULL)
    proc.wait(timeout=5.0)
    with pytest.raises(RuntimeError, match="code 3"):
        asyncio.run(wait_for_health("http://127.0.0.1:9", proc=proc, timeout_s=1.0))


class _FakeNvmlFn:
    def __init__(self, impl: Callable[..., int]) -> None:
        self._impl = impl
        self.argtypes: Any = None
        self.restype: Any = None

    def __call__(self, *args: Any) -> int:
        return self._impl(*args)


@dataclass
class _FakeNvmlLib:
    init_rc: int = 0
    index_rc: int = 0
    handle_value: int = 0x1234
    has_pci: bool = True
    pci_rc: int = 0
    clock_rc: int = 0
    sm_clock: int = 2760
    mem_clock: int = 13801
    power_rc: int = 0
    power_mw: int = 135_500
    temp_rc: int = 0
    temp_c: int = 61
    reasons_rc: int = 0
    reasons: int = 0x04
    has_mem_v2: bool = True
    mem_v2_rc: int = 0
    mem_v2_mib: tuple[int, int, int] = (7000, 9000, 16000)
    has_mem_v1: bool = True
    mem_v1_rc: int = 0
    mem_v1_mib: tuple[int, int, int] = (6500, 9500, 16000)
    has_compute_procs: bool = True
    proc_responses: list[tuple[int, int, list[tuple[int, int]]]] = field(default_factory=lambda: [(0, 0, [])])
    shutdown_calls: int = 0
    pci_calls: list[bytes] = field(default_factory=list)
    index_calls: list[int] = field(default_factory=list)
    mem_v2_versions_seen: list[int] = field(default_factory=list)
    proc_caps_seen: list[int] = field(default_factory=list)
    _proc_idx: int = 0

    def __post_init__(self) -> None:
        self.nvmlInit_v2 = _FakeNvmlFn(self._init)
        self.nvmlShutdown = _FakeNvmlFn(self._shutdown)
        self.nvmlDeviceGetHandleByIndex_v2 = _FakeNvmlFn(self._by_index)
        self.nvmlDeviceGetClockInfo = _FakeNvmlFn(self._clock)
        self.nvmlDeviceGetPowerUsage = _FakeNvmlFn(self._power)
        self.nvmlDeviceGetTemperature = _FakeNvmlFn(self._temp)
        self.nvmlDeviceGetCurrentClocksEventReasons = _FakeNvmlFn(self._reasons)
        if self.has_pci:
            self.nvmlDeviceGetHandleByPciBusId_v2 = _FakeNvmlFn(self._by_pci)
        if self.has_mem_v2:
            self.nvmlDeviceGetMemoryInfo_v2 = _FakeNvmlFn(self._mem_v2)
        if self.has_mem_v1:
            self.nvmlDeviceGetMemoryInfo = _FakeNvmlFn(self._mem_v1)
        if self.has_compute_procs:
            self.nvmlDeviceGetComputeRunningProcesses_v3 = _FakeNvmlFn(self._procs)

    def _init(self) -> int:
        return self.init_rc

    def _shutdown(self) -> int:
        self.shutdown_calls += 1
        return 0

    def _by_index(self, index: int, dev_ref: Any) -> int:
        self.index_calls.append(index)
        if self.index_rc == 0:
            dev_ref._obj.value = self.handle_value
        return self.index_rc

    def _by_pci(self, pci_bytes: bytes, dev_ref: Any) -> int:
        self.pci_calls.append(pci_bytes)
        if self.pci_rc == 0:
            dev_ref._obj.value = self.handle_value
        return self.pci_rc

    def _clock(self, _dev: Any, clock_type: int, val_ref: Any) -> int:
        if self.clock_rc == 0:
            val_ref._obj.value = self.sm_clock if clock_type == 1 else self.mem_clock
        return self.clock_rc

    def _power(self, _dev: Any, val_ref: Any) -> int:
        if self.power_rc == 0:
            val_ref._obj.value = self.power_mw
        return self.power_rc

    def _temp(self, _dev: Any, _sensor: int, val_ref: Any) -> int:
        if self.temp_rc == 0:
            val_ref._obj.value = self.temp_c
        return self.temp_rc

    def _reasons(self, _dev: Any, val_ref: Any) -> int:
        if self.reasons_rc == 0:
            val_ref._obj.value = self.reasons
        return self.reasons_rc

    def _mem_v2(self, _dev: Any, mem_ref: Any) -> int:
        mem = mem_ref._obj
        self.mem_v2_versions_seen.append(int(mem.version))
        if self.mem_v2_rc == 0:
            mib = 1024 * 1024
            mem.used, mem.free, mem.total = (v * mib for v in self.mem_v2_mib)
        return self.mem_v2_rc

    def _mem_v1(self, _dev: Any, mem_ref: Any) -> int:
        mem = mem_ref._obj
        if self.mem_v1_rc == 0:
            mib = 1024 * 1024
            mem.used, mem.free, mem.total = (v * mib for v in self.mem_v1_mib)
        return self.mem_v1_rc

    def _procs(self, _dev: Any, count_ref: Any, buf: Any) -> int:
        self.proc_caps_seen.append(int(count_ref._obj.value))
        rc, out_count, items = self.proc_responses[min(self._proc_idx, len(self.proc_responses) - 1)]
        self._proc_idx += 1
        count_ref._obj.value = out_count
        if rc == 0:
            for idx, (pid, mem_bytes) in enumerate(items[: len(buf)]):
                buf[idx].pid = pid
                buf[idx].usedGpuMemory = mem_bytes
        return rc


def test_ctypes_nvml_backend_init_errors_and_device_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_oserror(_path: str) -> Any:
        raise OSError("libnvidia-ml.so.1 missing")

    monkeypatch.setattr(ctypes, "CDLL", raise_oserror)
    with pytest.raises(NvmlUnavailableError, match="failed to load"):
        CtypesNvmlBackend()

    fallback_mon = NvmlMonitor.try_open()
    assert fallback_mon.available is False
    assert isinstance(fallback_mon._backend, NullNvmlBackend)
    zero_snap = fallback_mon.read_snapshot(pid=1234)
    assert zero_snap == NvmlSnapshot(0, 0, 0.0, 0, 0, 0.0, 0.0, 0.0)
    fallback_mon.close()

    init_fail_lib = _FakeNvmlLib(init_rc=99)
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: init_fail_lib)
    with pytest.raises(NvmlUnavailableError, match="nvmlInit_v2 failed with status 99"):
        CtypesNvmlBackend()
    assert init_fail_lib.shutdown_calls == 0

    idx_fail_lib = _FakeNvmlLib(index_rc=6)
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: idx_fail_lib)
    with pytest.raises(NvmlUnavailableError, match="rc=6"):
        CtypesNvmlBackend(device_index=2)
    assert idx_fail_lib.index_calls == [2]
    assert idx_fail_lib.shutdown_calls == 1

    null_handle_lib = _FakeNvmlLib(index_rc=0, handle_value=0)
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: null_handle_lib)
    with pytest.raises(NvmlUnavailableError, match="acquire NVML device handle"):
        CtypesNvmlBackend()
    assert null_handle_lib.shutdown_calls == 1

    pci_lib = _FakeNvmlLib(has_pci=True)
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: pci_lib)
    with NvmlMonitor.open(pci_bus_id="0000:01:00.0") as mon:
        assert mon.available is True
        assert pci_lib.pci_calls == [b"0000:01:00.0"]
        assert pci_lib.index_calls == []
    assert pci_lib.shutdown_calls == 1

    no_pci_lib = _FakeNvmlLib(has_pci=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: no_pci_lib)
    backend = CtypesNvmlBackend(device_index=1, pci_bus_id="0000:01:00.0")
    assert no_pci_lib.index_calls == [1]
    backend.close()
    backend.close()
    assert no_pci_lib.shutdown_calls == 1


def test_ctypes_nvml_backend_queries_memory_fallbacks_and_proc_resize(monkeypatch: pytest.MonkeyPatch) -> None:
    mib = 1024 * 1024
    my_pid = os.getpid()

    # Happy path: v2 memory, all telemetry queries, and INSUFFICIENT_SIZE resize retry matching current PID.
    full_lib = _FakeNvmlLib(
        proc_responses=[
            (_NVML_ERROR_INSUFFICIENT_SIZE, 24, []),
            (0, 1, [(my_pid, 4096 * mib)]),
        ]
    )
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: full_lib)
    with NvmlMonitor.try_open() as mon:
        assert mon.available is True
        dev_snap = mon.read_snapshot()
        assert dev_snap == NvmlSnapshot(
            sm_clock_mhz=2760,
            mem_clock_mhz=13801,
            power_w=135.5,
            temp_c=61,
            clocks_event_reasons=0x04,
            vram_used_mib=7000.0,
            vram_free_mib=9000.0,
            vram_total_mib=16000.0,
        )
        assert full_lib.mem_v2_versions_seen == [_NVML_MEMORY_V2_VERSION]

        pid_snap = mon.read_snapshot(pid=my_pid)
        assert pid_snap.vram_used_mib == pytest.approx(4096.0)
        assert full_lib.proc_caps_seen == [16, 32]

    # Telemetry error return codes fall back to zero; v2 memory failure falls back to v1; unmatched PID falls back.
    fallback_lib = _FakeNvmlLib(
        clock_rc=3,
        power_rc=3,
        temp_rc=3,
        reasons_rc=3,
        mem_v2_rc=3,
        mem_v1_mib=(6500, 9500, 16000),
        proc_responses=[(0, 1, [(999_999, 1024 * mib)])],
    )
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: fallback_lib)
    with NvmlMonitor.open() as mon:
        snap = mon.read_snapshot(pid=my_pid)
        assert snap == NvmlSnapshot(0, 0, 0.0, 0, 0, 6500.0, 9500.0, 16000.0)

    # Missing v2/v1 memory symbols -> (0, 0, 0); non-retryable compute_procs error -> fallback.
    empty_mem_lib = _FakeNvmlLib(
        has_mem_v2=False,
        has_mem_v1=False,
        proc_responses=[(99, 0, [])],
    )
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: empty_mem_lib)
    with NvmlMonitor.open() as mon:
        assert mon.read_snapshot(pid=my_pid).vram_total_mib == 0.0

    # Persistent INSUFFICIENT_SIZE exhausts 4 retries and missing compute_procs symbol returns None cleanly.
    retry_exhaust_lib = _FakeNvmlLib(proc_responses=[(_NVML_ERROR_INSUFFICIENT_SIZE, 20, [])])
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: retry_exhaust_lib)
    with NvmlMonitor.open() as mon:
        snap_retry = mon.read_snapshot(pid=my_pid)
        assert snap_retry.vram_used_mib == pytest.approx(7000.0)
        assert len(retry_exhaust_lib.proc_caps_seen) == 4

    no_procs_lib = _FakeNvmlLib(has_compute_procs=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: no_procs_lib)
    with NvmlMonitor.open() as mon:
        assert mon.read_snapshot(pid=my_pid).vram_used_mib == pytest.approx(7000.0)


def test_nvml_poller_error_paths_throttled_wait_and_malformed_proc(tmp_path: Path) -> None:
    monitor = NvmlMonitor(_FakeNvmlBackend([NvmlSnapshot(2700, 13801, 50.0, 45, 0, 500.0)]))

    with pytest.raises(ValueError, match="interval_s must be > 0"):
        VramPeakPoller(monitor, interval_s=0.0)

    poller = VramPeakPoller(monitor, interval_s=0.01)
    initial_summary = poller.summary
    assert initial_summary is None
    with pytest.raises(RuntimeError, match="was not started"):
        poller.stop()

    poller.start()
    try:
        with pytest.raises(RuntimeError, match="already running"):
            poller.start()
    finally:
        summary = poller.stop()
    assert poller.summary == summary

    # Context manager __exit__ automatically stops the poller when stop() was not called manually.
    with VramPeakPoller(monitor, interval_s=0.01) as auto_poller:
        before_exit = auto_poller.summary
        assert before_exit is None
    after_exit = auto_poller.summary
    assert after_exit is not None
    assert after_exit.vram_peak_mib == pytest.approx(500.0)

    # wait_for_clean_vram raises when VRAM is clean but GPU stays thermally throttled.
    hot_monitor = NvmlMonitor(_FakeNvmlBackend([NvmlSnapshot(1800, 13801, 90.0, 86, 0x40, 100.0)]))
    with pytest.raises(RuntimeError, match="throttled"):
        wait_for_clean_vram(hot_monitor, max_used_mib=400.0, timeout_s=0.03, poll_interval_s=0.01)

    # Malformed /proc entries and missing proc_root are skipped cleanly without raising.
    proc_root = tmp_path / "bad_proc"
    proc_root.mkdir()
    (proc_root / "101").mkdir()  # missing stat file -> OSError branch
    (proc_root / "102").mkdir()
    (proc_root / "102" / "stat").write_text("102 malformed no parens", encoding="utf-8")
    (proc_root / "103").mkdir()
    (proc_root / "103" / "stat").write_text("103 (short) S 100\n", encoding="utf-8")
    (proc_root / "104").mkdir()
    (proc_root / "104" / "stat").write_text("104 (badint) S nope bad\n", encoding="utf-8")
    assert collect_process_tree_pids(100, proc_root=proc_root) == {100}
    assert collect_process_tree_pids(100, proc_root=tmp_path / "nonexistent_proc") == {100}


def test_sse_client_post_json_timing_and_keepalive_reuse() -> None:
    async def scenario() -> None:
        server = _MockSseServer(classify_delay_s=0.002, model_ids=["pplx-decider:4b"])
        url = await server.start()
        try:
            async with KeepAliveHttpClient(url) as client:
                await client.prewarm(1)
                ms1, st1, body1 = await client.post_json(
                    "/v1/classify",
                    {
                        "model": "pplx-decider:4b",
                        "mode": "separate",
                        "state": "hi",
                        "questions": {"q": {"type": "noul"}},
                    },
                )
                ms2, st2, body2 = await client.post_json(
                    "/v1/classify",
                    {
                        "model": "pplx-decider:4b",
                        "mode": "isolated",
                        "state": "hi",
                        "questions": {"q": {"type": "noul"}},
                    },
                )
                assert client.opened_connections == 1
                assert st1 == 200
                assert st2 == 200
                assert ms1 > 0.0
                assert ms2 > 0.0
                assert body1["mode"] == "separate"
                assert body2["mode"] == "isolated"
        finally:
            await server.stop()

    asyncio.run(scenario())


def test_pplx_case_filter_sla_and_mbu_helpers() -> None:
    assert parse_l3_case_filter(None, model_id=bench_serve.PPLX_DECIDER_MODEL_ID) == bench_serve.L3_PPLX_VALID_CASES
    assert (
        parse_l3_case_filter(None, model_id=bench_serve.PPLX_DECIDER_MODEL_ID, has_extra_models=True)
        == bench_serve.L3_PPLX_ALL_CASES
    )
    assert parse_l3_case_filter(
        "classify_multi_iso,classify_short_noul,coexist_12b_pplx",
        model_id=bench_serve.PPLX_DECIDER_MODEL_ID,
    ) == ("classify_short_noul", "classify_multi_iso", "coexist_12b_pplx")
    with pytest.raises(ValueError, match="unsupported --cases"):
        parse_l3_case_filter("pp512", model_id=bench_serve.PPLX_DECIDER_MODEL_ID)
    with pytest.raises(ValueError, match="unsupported --cases"):
        parse_l3_case_filter("classify_short_noul", model_id="gemma4:12b-it-qat")

    assert (
        bench_serve.compute_pplx_short_classify_sla_ms(
            tier="32G", vram_usable_mib=29_000.0, sm_count=170, gddr7_bw_gbs=1792.0
        )
        == 3.0
    )
    assert (
        bench_serve.compute_pplx_short_classify_sla_ms(
            tier=None, vram_usable_mib=28_000.0, sm_count=170, gddr7_bw_gbs=0.0
        )
        == 3.0
    )
    assert (
        bench_serve.compute_pplx_short_classify_sla_ms(
            tier="16G", vram_usable_mib=14_500.0, sm_count=70, gddr7_bw_gbs=896.0
        )
        == 9.0
    )
    assert (
        bench_serve.compute_pplx_short_classify_sla_ms(
            tier="16G", vram_usable_mib=14_500.0, sm_count=70, gddr7_bw_gbs=0.0
        )
        == 9.0
    )
    assert (
        bench_serve.compute_pplx_short_classify_sla_ms(
            tier="16G", vram_usable_mib=14_500.0, sm_count=36, gddr7_bw_gbs=423.0
        )
        == 12.0
    )

    bw = 423.0
    weights = bench_serve.PPLX_DECIDER_ACTIVE_WEIGHT_BYTES
    floor_ms = float(weights) / (bw * 1e6)
    assert bench_serve.compute_classify_mbu_pct(floor_ms, bw, weights) == pytest.approx(100.0)
    assert bench_serve.compute_classify_mbu_pct(floor_ms * 2.0, bw, weights) == pytest.approx(50.0)
    assert bench_serve.compute_classify_mbu_pct(0.0, bw, weights) is None


def test_bench_serve_pplx_classify_suite(tmp_path: Path) -> None:
    l2_pplx = _make_sample_l2_baseline()
    l2_pplx["model_id"] = "pplx-decider:4b"
    l2_pplx["cases"] = [
        {
            **l2_pplx["cases"][0],
            "id": "l2_classify_short_noul_latency_ms",
            "metric": "classify_latency",
            "p50": 10.5,
            "p95": 10.8,
            "sla_limit": 12.0,
        }
    ]
    l2_path = tmp_path / "l2_pplx_decider_4b.json"
    l2_path.write_text(json.dumps(l2_pplx), encoding="utf-8")

    async def run_pplx_solo() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        server = _MockSseServer(
            classify_delay_s=0.001,
            model_ids=["pplx-decider:4b"],
            pinned_ram_bytes=1212 * 1024 * 1024,
        )
        url = await server.start()
        fake_nvml = NvmlMonitor(_FakeNvmlBackend([NvmlSnapshot(2775, 13801, 95.0, 54, 0x04, 3150.0, 12800.0, 16000.0)]))
        try:
            config = ServeBenchConfig(
                url=url,
                server_pid=os.getpid(),
                model_id="pplx-decider:4b",
                warmup=1,
                passes=2,
                no_probe=True,
                l2_baseline_path=l2_path,
            )
            doc, _ = await run_l3_bench_async(config, monitor=fake_nvml)
            return doc, list(server.classify_requests_received)
        finally:
            await server.stop()

    doc, reqs = asyncio.run(run_pplx_solo())
    assert is_schema_v1(doc)
    assert doc["model_id"] == "pplx-decider:4b"
    assert doc["throttled"] is False
    assert [c["id"] for c in doc["cases"]] == [
        "l3_classify_short_noul_latency_ms",
        "l3_classify_short_noul_req_s",
        "l3_classify_choice_4_latency_ms",
        "l3_classify_choice_4_req_s",
        "l3_classify_opts_255_latency_ms",
        "l3_classify_opts_255_req_s",
        "l3_classify_multi_sep_latency_ms",
        "l3_classify_multi_sep_q_s",
        "l3_classify_multi_iso_latency_ms",
        "l3_classify_multi_iso_q_s",
    ]
    short_case = doc["cases"][0]
    assert short_case["sla_limit"] == 12.0
    assert short_case["mbu_pct"] is not None
    assert short_case["mbu_pct"] > 0.0
    assert short_case["vram_peak_mib"] == pytest.approx(3150.0)
    assert short_case["pinned_ram_peak_mib"] == pytest.approx(1212.0)

    modes_seen = [r["mode"] for r in reqs]
    assert "separate" in modes_seen
    assert "isolated" in modes_seen
    assert any(len(r["questions"].get("topic_255", {}).get("criteria", {})) == 255 for r in reqs)
    assert any(r["mode"] == "isolated" and len(r["questions"]) == 8 for r in reqs)

    report, violations = compare_runs(doc, copy.deepcopy(doc))
    assert not violations
    assert "Result: PASS (10 case(s))" in report


def test_bench_serve_pplx_coexistence_and_chat_error() -> None:
    async def run_coexist() -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[tuple[int, int]]]:
        server = _MockSseServer(
            chunked=True,
            delay_per_token_s=0.015,
            classify_delay_s=0.001,
            model_ids=["pplx-decider:4b", "gemma4:12b-it-qat"],
        )
        url = await server.start()
        try:
            config = ServeBenchConfig(
                url=url,
                model_id="pplx-decider:4b",
                cases=("coexist_12b_pplx",),
                warmup=0,
                passes=2,
                max_tokens=8,
                no_probe=True,
                no_nvml=True,
            )
            coexist_doc, _ = await run_l3_bench_async(config)
            return (
                coexist_doc,
                list(server.requests_received),
                list(server.classify_requests_received),
                list(server.classify_overlap_observations),
            )
        finally:
            await server.stop()

    coexist_doc, chat_reqs, cls_reqs, observations = asyncio.run(run_coexist())
    assert [c["id"] for c in coexist_doc["cases"]] == [
        "l3_coexist_12b_pplx_latency_ms",
        "l3_coexist_12b_pplx_req_s",
    ]
    assert len(chat_reqs) == 2
    assert all(r["model"] == "gemma4:12b-it-qat" for r in chat_reqs)
    assert len(cls_reqs) == 2
    assert all(r["model"] == "pplx-decider:4b" for r in cls_reqs)
    # Classify must fire after the first SSE chunk arrived AND while chat stream is still active.
    assert observations[0][0] >= 1
    assert observations[0][1] == 0
    assert observations[1][0] > observations[0][0]
    assert observations[1][1] == 1

    # Chat failure surfaces immediately via chat_task without sending /v1/classify.
    async def run_chat_error() -> list[dict[str, Any]]:
        server = _MockSseServer(
            chat_status_code=500,
            model_ids=["pplx-decider:4b", "gemma4:12b-it-qat"],
        )
        url = await server.start()
        try:
            config = ServeBenchConfig(
                url=url,
                model_id="pplx-decider:4b",
                cases=("coexist_12b_pplx",),
                warmup=0,
                passes=1,
                no_probe=True,
                no_nvml=True,
            )
            with pytest.raises(HttpStatusError) as exc_info:
                await run_l3_bench_async(config)
            assert exc_info.value.status_code == 500
            return list(server.classify_requests_received)
        finally:
            await server.stop()

    assert asyncio.run(run_chat_error()) == []


def test_bench_serve_pplx_classify_errors_and_coexist_validation(tmp_path: Path) -> None:
    # JSON 400 and non-JSON / invalid-UTF8 502 error bodies raise HttpStatusError cleanly.
    async def run_error() -> None:
        server = _MockSseServer(classify_status_code=400, model_ids=["pplx-decider:4b"])
        url = await server.start()
        try:
            config = ServeBenchConfig(
                url=url,
                model_id="pplx-decider:4b",
                cases=("classify_short_noul",),
                warmup=0,
                passes=1,
                no_probe=True,
                no_nvml=True,
            )
            with pytest.raises(HttpStatusError) as exc_info:
                await run_l3_bench_async(config)
            assert exc_info.value.status_code == 400
        finally:
            await server.stop()

        plain_server = _MockSseServer(
            classify_status_code=502,
            classify_raw_error_body=b"502 Bad Gateway \xff",
            model_ids=["pplx-decider:4b"],
        )
        plain_url = await plain_server.start()
        try:
            async with KeepAliveHttpClient(plain_url) as client:
                _, st, body = await client.post_json("/v1/classify", {"model": "pplx-decider:4b"})
                assert st == 502
                assert body == "502 Bad Gateway \ufffd"

            config = ServeBenchConfig(
                url=plain_url,
                model_id="pplx-decider:4b",
                cases=("classify_short_noul",),
                warmup=0,
                passes=1,
                no_probe=True,
                no_nvml=True,
            )
            with pytest.raises(HttpStatusError) as exc_info:
                await run_l3_bench_async(config)
            assert exc_info.value.status_code == 502
            assert "502 Bad Gateway" in exc_info.value.body
        finally:
            await plain_server.stop()

    asyncio.run(run_error())

    # Fail fast when coexist_12b_pplx is requested with --warp-bin and no --extra-model-path.
    dummy_bin = tmp_path / "nonexistent_warp"
    dummy_model = tmp_path / "pplx.warp"
    with pytest.raises(ValueError, match="requires --extra-model-path"):
        asyncio.run(
            run_l3_bench_async(
                ServeBenchConfig(
                    warp_bin=dummy_bin,
                    model_path=dummy_model,
                    cases=("coexist_12b_pplx",),
                    no_probe=True,
                    no_nvml=True,
                )
            )
        )


def test_bench_serve_deferred_pplx_case_validation_and_mbu_sources(tmp_path: Path) -> None:
    # 1) --url without --model + pplx --cases succeeds via /v1/models auto-detection.
    #    Also verify labeled warp_model_vram_weights_bytes{model="pplx-decider:4b"} beats gemma4's gauge.
    async def run_url_autodetect() -> None:
        server = _MockSseServer(
            classify_delay_s=0.002,
            model_ids=["pplx-decider:4b"],
            model_vram_weights_bytes={
                "gemma4:12b-it-qat": 7_169_384_293,
                "pplx-decider:4b": 4_000_000_000,
            },
        )
        url = await server.start()
        try:
            out_json = tmp_path / "url_pplx.json"
            l2_no_mbu = _make_sample_l2_baseline()
            l2_no_mbu["model_id"] = ""
            l2_no_mbu["cases"] = []
            l2_path = tmp_path / "roofline_only.json"
            l2_path.write_text(json.dumps(l2_no_mbu), encoding="utf-8")

            rc = await asyncio.to_thread(
                bench_serve.main,
                [
                    "--url",
                    url,
                    "--cases",
                    "classify_short_noul",
                    "--warmup",
                    "0",
                    "--passes",
                    "2",
                    "--no-probe",
                    "--no-nvml",
                    "--l2-baseline",
                    str(l2_path),
                    "--output",
                    str(out_json),
                ],
            )
            assert rc == 0
            doc = json.loads(out_json.read_text(encoding="utf-8"))
            assert doc["model_id"] == "pplx-decider:4b"
            lat_case = doc["cases"][0]
            expected_mbu = bench_serve.compute_classify_mbu_pct(lat_case["p50"], 420.10, 4_000_000_000)
            assert lat_case["mbu_pct"] == pytest.approx(expected_mbu)

            # 2) Scaling MBU directly from l2_baseline when l2_classify_short_noul_latency_ms has mbu_pct.
            l2_with_mbu = _make_sample_l2_baseline()
            l2_with_mbu["model_id"] = "pplx-decider:4b"
            l2_with_mbu["cases"] = [
                {
                    **l2_with_mbu["cases"][0],
                    "id": "l2_classify_short_noul_latency_ms",
                    "p50": 10.0,
                    "mbu_pct": 50.0,
                }
            ]
            l2_mbu_path = tmp_path / "l2_mbu.json"
            l2_mbu_path.write_text(json.dumps(l2_with_mbu), encoding="utf-8")
            doc_scaled, _ = await run_l3_bench_async(
                ServeBenchConfig(
                    url=url,
                    cases=("classify_short_noul",),
                    warmup=0,
                    passes=2,
                    no_probe=True,
                    no_nvml=True,
                    l2_baseline_path=l2_mbu_path,
                )
            )
            scaled_case = doc_scaled["cases"][0]
            assert scaled_case["mbu_pct"] == pytest.approx(50.0 * (10.0 / scaled_case["p50"]))

            # Invalid case rejected after /v1/models resolution.
            with pytest.raises(ValueError, match="unsupported --cases"):
                await run_l3_bench_async(
                    ServeBenchConfig(
                        url=url,
                        cases=("pp512",),
                        warmup=0,
                        passes=1,
                        no_probe=True,
                        no_nvml=True,
                    )
                )
        finally:
            await server.stop()

    asyncio.run(run_url_autodetect())

    # 3) --warp-bin + Safetensors directory (without --model) + pplx --cases succeeds.
    st_dir = tmp_path / "pplx-safetensors"
    st_dir.mkdir()
    (st_dir / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
    mock_bin = tmp_path / "mock_warp_st"
    mock_bin.write_text(
        """#!/usr/bin/env python3
import http.server
import json
import signal
import sys

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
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
            self._send(200, "text/plain", b"warp_pinned_ram_peak_bytes 0\\n")
        else:
            self._send(200, "application/json", b'{"object":"list","data":[{"id":"pplx-decider:4b"}]}')
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        self._send(200, "application/json", b'{"model":"pplx-decider:4b","results":{}}')

server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
signal.signal(signal.SIGTERM, lambda *_a: sys.exit(0))
server.serve_forever()
""",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", 0))
        free_port = int(probe_sock.getsockname()[1])

    out_st = tmp_path / "st_pplx.json"
    rc = bench_serve.main(
        [
            "--warp-bin",
            str(mock_bin),
            "--model-path",
            str(st_dir),
            "--port",
            str(free_port),
            "--cases",
            "classify_short_noul",
            "--warmup",
            "0",
            "--passes",
            "1",
            "--no-probe",
            "--no-nvml",
            "--output",
            str(out_st),
        ]
    )
    assert rc == 0
    st_doc = json.loads(out_st.read_text(encoding="utf-8"))
    assert st_doc["model_id"] == "pplx-decider:4b"
    assert [c["id"] for c in st_doc["cases"]] == [
        "l3_classify_short_noul_latency_ms",
        "l3_classify_short_noul_req_s",
    ]


def test_bench_serve_extra_model_path_launches_repeatable_model_flags(tmp_path: Path) -> None:
    argv_log = tmp_path / "argv.json"
    mock_bin = tmp_path / "mock_warp_multi"
    mock_bin.write_text(
        f"""#!/usr/bin/env python3
import http.server
import json
import signal
import sys

with open({str(argv_log)!r}, "w", encoding="utf-8") as fh:
    json.dump(sys.argv[1:], fh)

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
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
            self._send(200, "application/json", b'{{"status":"ok","loaded":true}}')
        elif self.path == "/metrics":
            self._send(200, "text/plain", b"warp_pinned_ram_peak_bytes 0\\n")
        else:
            payload = {{"object": "list", "data": [{{"id": "pplx-decider:4b"}}, {{"id": "gemma4:12b-it-qat"}}]}}
            self._send(200, "application/json", json.dumps(payload).encode())
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        if self.path == "/v1/classify":
            self._send(200, "application/json", b'{{"model":"pplx-decider:4b","results":{{}}}}')
        else:
            body = (
                b'data: {{"choices":[{{"index":0,"delta":{{"content":"ok"}}}}]}}\\n\\n'
                b'data: {{"choices":[],"usage":{{"prompt_tokens":32,"completion_tokens":1}}}}\\n\\n'
                b'data: [DONE]\\n\\n'
            )
            self._send(200, "text/event-stream", body)

server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
signal.signal(signal.SIGTERM, lambda *_a: sys.exit(0))
server.serve_forever()
""",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", 0))
        free_port = int(probe_sock.getsockname()[1])

    m1 = tmp_path / "pplx.warp"
    m2 = tmp_path / "gemma4.warp"
    m1.write_bytes(b"stub1")
    m2.write_bytes(b"stub2")
    out_json = tmp_path / "l3_pplx_multi.json"

    rc = bench_serve.main(
        [
            "--warp-bin",
            str(mock_bin),
            "--model-path",
            str(m1),
            "--extra-model-path",
            str(m2),
            "--port",
            str(free_port),
            "--model",
            "pplx-decider:4b",
            "--cases",
            "classify_short_noul,coexist_12b_pplx",
            "--warmup",
            "0",
            "--passes",
            "1",
            "--no-probe",
            "--no-nvml",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    seen_argv = json.loads(argv_log.read_text(encoding="utf-8"))
    model_flags = [seen_argv[i + 1] for i, tok in enumerate(seen_argv) if tok == "--model"]
    assert model_flags == [str(m1.resolve()), str(m2.resolve())]
    out_doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert [c["id"] for c in out_doc["cases"]] == [
        "l3_classify_short_noul_latency_ms",
        "l3_classify_short_noul_req_s",
        "l3_coexist_12b_pplx_latency_ms",
        "l3_coexist_12b_pplx_req_s",
    ]


def test_host_ram_peak_poller_proc_tree_vm_rss_vm_lck_and_errors(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc"
    # Root 100 -> PPID child 101 -> task/*/children grandchild 102 (no PPID link in stat!)
    # + detached pgrp member 103; unrelated desktop proc 999 with massive RSS/VmLck must be ignored.
    entries = {
        100: ("warp", 1, 100, 102_400, 32_768),
        101: ("worker (moe)", 100, 100, 204_800, 65_536),
        102: ("task-child", 1, 555, 51_200, 16_384),
        103: ("pgrp-helper", 1, 100, 10_240, 0),
        999: ("kwin_wayland", 1, 999, 8_388_608, 4_194_304),
    }
    for pid, (comm, ppid, pgid, rss_kib, lck_kib) in entries.items():
        pdir = proc_root / str(pid)
        pdir.mkdir(parents=True)
        (pdir / "stat").write_text(f"{pid} ({comm}) S {ppid} {pgid} {pgid} 0 -1\n", encoding="utf-8")
        (pdir / "status").write_text(
            f"Name:\t{comm}\nVmRSS:\t{rss_kib} kB\nVmLck:\t{lck_kib} kB\n",
            encoding="utf-8",
        )
    # Link 102 strictly via /proc/101/task/101/children to verify task-children traversal.
    task_dir = proc_root / "101" / "task" / "101"
    task_dir.mkdir(parents=True)
    (task_dir / "children").write_text("102 \n", encoding="utf-8")

    assert collect_process_tree_pids(100, proc_root=proc_root) == {100, 101, 102, 103}
    snap = read_process_tree_host_ram_mib(100, proc_root=proc_root)
    assert snap.rss_mib == pytest.approx((102_400 + 204_800 + 51_200 + 10_240) / 1024.0)
    assert snap.vm_lck_mib == pytest.approx((32_768 + 65_536 + 16_384) / 1024.0)
    assert read_process_tree_host_ram_mib(None, proc_root=proc_root) == HostRamSnapshot(0.0, 0.0)
    assert read_process_tree_host_ram_mib(0, proc_root=proc_root) == HostRamSnapshot(0.0, 0.0)

    # Dynamic mid-case spike is captured by background 10 ms poller even after RSS drops back down.
    with HostRamPeakPoller(pid=100, interval_s=0.01, proc_root=proc_root) as poller:
        time.sleep(0.025)
        (proc_root / "101" / "status").write_text(
            "Name:\tworker (moe)\nVmRSS:\t1048576 kB\nVmLck:\t524288 kB\n",
            encoding="utf-8",
        )
        time.sleep(0.035)
        (proc_root / "101" / "status").write_text(
            "Name:\tworker (moe)\nVmRSS:\t204800 kB\nVmLck:\t65536 kB\n",
            encoding="utf-8",
        )
        summary = poller.stop()

    expected_peak_rss = (102_400 + 1_048_576 + 51_200 + 10_240) / 1024.0
    expected_peak_lck = (32_768 + 524_288 + 16_384) / 1024.0
    assert summary.rss_peak_mib == pytest.approx(expected_peak_rss)
    assert summary.vm_lck_peak_mib == pytest.approx(expected_peak_lck)
    assert summary.after.rss_mib == pytest.approx(snap.rss_mib)
    assert summary.before.rss_mib == pytest.approx(snap.rss_mib)

    # Error paths and pid=None context manager exit.
    with pytest.raises(ValueError, match="interval_s must be > 0"):
        HostRamPeakPoller(pid=100, interval_s=0.0)
    idle_poller = HostRamPeakPoller(pid=None, interval_s=0.01, proc_root=proc_root)
    with pytest.raises(RuntimeError, match="was not started"):
        idle_poller.stop()
    with idle_poller, pytest.raises(RuntimeError, match="already running"):
        idle_poller.start()
    assert idle_poller.summary is not None
    assert idle_poller.summary.rss_peak_mib == 0.0
    assert idle_poller.summary.vm_lck_peak_mib == 0.0


def test_phase16_prometheus_delta_parsing_and_extras() -> None:
    before_text = """
# TYPE warp_engine_decode_steps counter
warp_engine_decode_steps 10
warp_engine_spec_draft_tokens_total 50
warp_engine_spec_accepted_tokens_total 30
warp_engine_spec_verify_steps_total 10
warp_engine_spec_suffix_hits_total 2
warp_engine_spec_drafter_time_us_total 12000
warp_engine_moe_gpu_time_us_total 100000
warp_engine_moe_cpu_time_us_total 50000
warp_engine_moe_cold_experts_total 40
warp_engine_vram_moe_bytes 8589934592
warp_model_vram_moe_bytes{model="gemma4:26b-a4b-it-qat"} 8589934592
warp_model_moe_hot_experts{model="gemma4:26b-a4b-it-qat"} 2880
warp_model_moe_total_experts{model="gemma4:26b-a4b-it-qat"} 3840
"""
    after_text = """
warp_engine_decode_steps 30
warp_engine_spec_draft_tokens_total 150
warp_engine_spec_accepted_tokens_total 90
warp_engine_spec_verify_steps_total 30
warp_engine_spec_suffix_hits_total 7
warp_engine_spec_drafter_time_us_total 52000
warp_engine_moe_gpu_time_us_total 400000
warp_engine_moe_cpu_time_us_total 150000
warp_engine_moe_cold_experts_total 160
warp_engine_vram_moe_bytes 8589934592
warp_model_vram_moe_bytes{model="gemma4:26b-a4b-it-qat"} 8589934592
warp_model_moe_hot_experts{model="gemma4:26b-a4b-it-qat"} 2880
warp_model_moe_total_experts{model="gemma4:26b-a4b-it-qat"} 3840
"""
    before = parse_phase16_metrics(before_text, model_id=GEMMA4_26B_MODEL_ID)
    after = parse_phase16_metrics(after_text, model_id=GEMMA4_26B_MODEL_ID)
    delta = compute_phase16_metrics_delta(before, after)

    assert delta.decode_steps == 20
    assert delta.spec_draft_tokens == 100
    assert delta.spec_accepted_tokens == 60
    assert delta.spec_verify_steps == 20
    assert delta.spec_suffix_hits == 5
    assert delta.tokens_per_verify_step == pytest.approx(1.0 + 60.0 / 20.0)
    assert delta.spec_acceptance_rate == pytest.approx(0.60)
    assert delta.drafter_ms_per_step == pytest.approx((40_000.0 / 1000.0) / 20.0)
    assert delta.moe_gpu_pct == pytest.approx((300_000.0 / 400_000.0) * 100.0)
    assert delta.moe_cpu_pct == pytest.approx((100_000.0 / 400_000.0) * 100.0)
    assert delta.moe_cold_experts == 120
    assert delta.vram_moe_mib == pytest.approx(8192.0)
    assert delta.moe_hot_experts == 2880
    assert delta.moe_total_experts == 3840

    extras = build_phase16_case_extras(
        delta,
        vram_peak_mib=12400.0,
        rss_peak_mib=14200.0,
        vm_lck_peak_mib=2048.0,
    )
    assert extras is not None
    assert extras["tokens_per_verify_step"] == pytest.approx(4.0)
    assert extras["spec_acceptance_rate"] == pytest.approx(0.60)
    assert extras["drafter_ms_per_step"] == pytest.approx(2.0)
    assert extras["moe_gpu_pct"] == pytest.approx(75.0)
    assert extras["moe_cpu_pct"] == pytest.approx(25.0)
    assert extras["vram_peak_mib"] == pytest.approx(12400.0)
    assert extras["rss_peak_mib"] == pytest.approx(14200.0)
    assert extras["vm_lck_peak_mib"] == pytest.approx(2048.0)

    # Empty non-MTP / non-MoE delta omits extras cleanly (v0.2 compatibility).
    empty_delta = compute_phase16_metrics_delta(parse_phase16_metrics(""), parse_phase16_metrics(""))
    assert build_phase16_case_extras(empty_delta, vram_peak_mib=7396.0, rss_peak_mib=2760.0) is None


def test_realistic_prose_and_code_corpora_prompts() -> None:
    prose_p = make_prose_corpus_prompt(nonce=1, slot=0)
    code_p = make_code_corpus_prompt(nonce=1, slot=0)
    assert "```" not in prose_p
    assert "```" in code_p
    assert len(prose_p) > 200
    assert len(code_p) > 300
    assert make_prose_corpus_prompt(nonce=1, slot=0) != make_prose_corpus_prompt(nonce=2, slot=0)
    assert make_code_corpus_prompt(nonce=1, slot=0) != make_code_corpus_prompt(nonce=2, slot=0)


def test_bench_serve_gemma4_26b_full_profile_realistic_corpora_and_extras(tmp_path: Path) -> None:
    l2_doc = _make_sample_l2_baseline()
    l2_doc["model_id"] = GEMMA4_26B_MODEL_ID
    l2_doc["cases"] = []
    l2_path = tmp_path / "l2_gemma4_26b_roofline.json"
    l2_path.write_text(json.dumps(l2_doc), encoding="utf-8")

    async def run_26b() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        server = _MockSseServer(
            chunked=True,
            delay_per_token_s=0.001,
            model_ids=[GEMMA4_26B_MODEL_ID],
            vram_weights_bytes=1_708_455_936,
            model_vram_weights_bytes={GEMMA4_26B_MODEL_ID: 1_708_455_936},
            expose_phase16_metrics=True,
            spec_draft_per_req=25,
            spec_accepted_per_req=15,
            spec_verify_per_req=5,
            spec_suffix_per_req=2,
            spec_drafter_us_per_req=10_000,
            moe_gpu_us_per_req=60_000,
            moe_cpu_us_per_req=20_000,
            moe_cold_per_req=12,
            vram_moe_bytes=8_589_934_592,
            moe_hot_experts=2880,
            moe_total_experts=3840,
        )
        url = await server.start()
        snap_26b = NvmlSnapshot(2760, 13801, 145.0, 62, 0x0, 12_300.0, 3700.0, 16000.0)
        fake_nvml = NvmlMonitor(_FakeNvmlBackend([snap_26b]))
        try:
            config = ServeBenchConfig(
                url=url,
                server_pid=os.getpid(),
                model_id=GEMMA4_26B_MODEL_ID,
                warmup=0,
                passes=2,
                max_tokens=6,
                no_probe=True,
                l2_baseline_path=l2_path,
            )
            doc, _ = await run_l3_bench_async(config, monitor=fake_nvml)
            return doc, list(server.requests_received)
        finally:
            await server.stop()

    doc, reqs = asyncio.run(run_26b())
    assert is_schema_v1(doc)
    assert doc["model_id"] == GEMMA4_26B_MODEL_ID
    expected_ids = [
        "l3_pp512_tok_s",
        "l3_pp512_ttft_ms",
        "l3_pp4096_tok_s",
        "l3_pp4096_ttft_ms",
        "l3_pp32768_tok_s",
        "l3_pp32768_ttft_ms",
        "l3_tg128_b1_tok_s",
        "l3_tg128_b1_itl_ms",
        "l3_tg128_b2_tok_s",
        "l3_tg128_b2_itl_ms",
        "l3_tg256_b1_prose_mtp_tok_s",
        "l3_tg256_b1_prose_mtp_itl_ms",
        "l3_tg256_b1_code_mtp_tok_s",
        "l3_tg256_b1_code_mtp_itl_ms",
        "l3_tg256_b2_code_mtp_tok_s",
        "l3_tg256_b2_code_mtp_itl_ms",
        "l3_tg128_b1_llg_json_mtp_tok_s",
        "l3_tg128_b1_llg_json_mtp_itl_ms",
        "l3_tg128_b1_llg_tools_mtp_tok_s",
        "l3_tg128_b1_llg_tools_mtp_itl_ms",
        "l3_vision_single_img_ttft",
        "l3_vision_multi_img_ttft",
    ]
    assert [c["id"] for c in doc["cases"]] == expected_ids

    code_case = next(c for c in doc["cases"] if c["id"] == "l3_tg256_b1_code_mtp_tok_s")
    assert code_case["mbu_pct"] is not None
    assert code_case["mbu_pct"] > 0.0
    extras = code_case["extras"]
    assert extras["tokens_per_verify_step"] == pytest.approx(4.0)
    assert extras["spec_acceptance_rate"] == pytest.approx(0.6)
    assert extras["drafter_ms_per_step"] == pytest.approx(2.0)
    assert extras["moe_gpu_pct"] == pytest.approx(75.0)
    assert extras["moe_cpu_pct"] == pytest.approx(25.0)
    assert extras["vram_moe_mib"] == pytest.approx(8192.0)
    assert extras["moe_hot_experts"] == 2880
    assert extras["moe_total_experts"] == 3840
    assert extras["vram_peak_mib"] == pytest.approx(12_300.0)
    assert extras["rss_peak_mib"] > 0.0

    # Verify realistic code, prose, and multimodal vision prompts were sent to the server.
    contents = [str(r["messages"][0]["content"]) for r in reqs]
    assert any("Technical review request #" in c for c in contents)
    assert any("Engineering task #" in c and "```" in c for c in contents)
    assert any(r.get("response_format", {}).get("type") == "json_schema" for r in reqs)
    assert any(bool(r.get("tools")) for r in reqs)
    vision_reqs = [r for r in reqs if isinstance(r["messages"][0]["content"], list)]
    assert len(vision_reqs) == 4
    single_img_parts = [p for p in vision_reqs[0]["messages"][0]["content"] if p["type"] == "image_url"]
    multi_img_parts = [p for p in vision_reqs[-1]["messages"][0]["content"] if p["type"] == "image_url"]
    assert len(single_img_parts) == 1
    assert len(multi_img_parts) == 2

    report, violations = compare_runs(doc, copy.deepcopy(doc))
    assert not violations
    assert "Result: PASS (22 case(s))" in report


def test_bench_serve_speculative_and_moe_vram_budget_cli_forwarding_and_12b_compat(tmp_path: Path) -> None:
    # 12B non-MTP compatibility vs optional MTP/multimodal cases, and 26B --speculative disabled subset.
    assert default_l3_cases("gemma4:12b-it-qat", speculative="disabled", include_vision=False) == (
        bench_serve.L3_VALID_CASES
    )
    assert default_l3_cases("gemma4:12b-it-qat", speculative=None, include_vision=False) == bench_serve.L3_VALID_CASES
    assert default_l3_cases("gemma4:12b-it-qat", speculative="disabled") == (
        *bench_serve.L3_VALID_CASES,
        *bench_serve.L3_GEMMA4_12B_MULTIMODAL_CASES,
    )
    assert default_l3_cases("gemma4:12b-it-qat", speculative="enabled") == bench_serve.L3_GEMMA4_12B_ALL_CASES
    assert default_l3_cases("gemma4:12b-it-qat", speculative="enabled", include_vision=False) == (
        bench_serve.L3_GEMMA4_12B_TEXT_ALL_CASES
    )
    assert default_l3_cases(GEMMA4_26B_MODEL_ID, speculative="disabled") == (
        *bench_serve.L3_GEMMA4_26B_NON_MTP_CASES,
        *bench_serve.L3_GEMMA4_26B_VISION_CASES,
    )
    assert (
        default_l3_cases(GEMMA4_26B_MODEL_ID, speculative="disabled", include_vision=False)
        == bench_serve.L3_GEMMA4_26B_NON_MTP_CASES
    )
    assert default_l3_cases(GEMMA4_26B_MODEL_ID, speculative="auto") == bench_serve.L3_GEMMA4_26B_VALID_CASES
    assert (
        default_l3_cases(GEMMA4_26B_MODEL_ID, speculative="auto", include_vision=False)
        == bench_serve.L3_GEMMA4_26B_TEXT_CASES
    )
    assert parse_l3_case_filter("tg256_b1_code_mtp,pp512", model_id="gemma4:12b-it-qat") == (
        "pp512",
        "tg256_b1_code_mtp",
    )

    # Validation rejects bogus speculative mode or invalid moe_vram_budget.
    with pytest.raises(ValueError, match="unsupported --speculative"):
        asyncio.run(run_l3_bench_async(ServeBenchConfig(url="http://127.0.0.1:9", speculative="bogus")))
    with pytest.raises(ValueError, match="invalid --moe-vram-budget"):
        asyncio.run(run_l3_bench_async(ServeBenchConfig(url="http://127.0.0.1:9", moe_vram_budget="8TB")))

    # Auto-launch forwards --speculative and --moe-vram-budget verbatim to 'warp serve'.
    argv_log = tmp_path / "serve_argv.json"
    mock_bin = tmp_path / "mock_warp_spec"
    mock_bin.write_text(
        f"""#!/usr/bin/env python3
import http.server
import json
import signal
import sys

with open({str(argv_log)!r}, "w", encoding="utf-8") as fh:
    json.dump(sys.argv[1:], fh)

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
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
            self._send(200, "application/json", b'{{"status":"ok","loaded":true}}')
        elif self.path == "/metrics":
            self._send(200, "text/plain", b"warp_engine_vram_moe_bytes 8589934592\\n")
        else:
            self._send(200, "application/json", b'{{"object":"list","data":[{{"id":"gemma4:26b-a4b-it-qat"}}]}}')
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        body = (
            b'data: {{"choices":[{{"index":0,"delta":{{"content":"ok"}}}}]}}\\n\\n'
            b'data: {{"choices":[],"usage":{{"prompt_tokens":512,"completion_tokens":1}}}}\\n\\n'
            b'data: [DONE]\\n\\n'
        )
        self._send(200, "text/event-stream", body)

server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
signal.signal(signal.SIGTERM, lambda *_a: sys.exit(0))
server.serve_forever()
""",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", 0))
        free_port = int(probe_sock.getsockname()[1])

    model_file = tmp_path / "gemma4_26b.warp"
    model_file.write_bytes(b"stub")
    out_json = tmp_path / "l3_26b.json"

    rc = bench_serve.main(
        [
            "--warp-bin",
            str(mock_bin),
            "--model-path",
            str(model_file),
            "--port",
            str(free_port),
            "--model",
            GEMMA4_26B_MODEL_ID,
            "--speculative",
            "enabled",
            "--moe-vram-budget",
            "8GiB",
            "--cases",
            "pp512",
            "--warmup",
            "0",
            "--passes",
            "1",
            "--no-probe",
            "--no-nvml",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    seen_argv = json.loads(argv_log.read_text(encoding="utf-8"))
    assert seen_argv[seen_argv.index("--speculative") + 1] == "enabled"
    assert seen_argv[seen_argv.index("--moe-vram-budget") + 1] == "8GiB"
    out_doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert out_doc["cases"][0]["extras"]["vram_moe_mib"] == pytest.approx(8192.0)


def _make_mbu_test_ctx(
    *,
    model_id: str,
    gddr7_bw_gbs: float = 420.0,
    active_weight_bytes: int | None = None,
    l2_baseline: dict[str, Any] | None = None,
) -> _RunContext:
    return _RunContext(
        client=KeepAliveHttpClient("http://127.0.0.1:9"),
        monitor=NvmlMonitor(NullNvmlBackend()),
        model_id=model_id,
        server_pid=None,
        warmup=0,
        passes=1,
        max_tokens=128,
        gddr7_bw_gbs=gddr7_bw_gbs,
        active_weight_bytes=active_weight_bytes,
        l2_baseline=l2_baseline,
    )


def test_resolve_case_mbu_normalizes_speculative_baseline_tau() -> None:
    baseline = {
        "prober_roofline": {"gddr7_bw_gbs": 420.0},
        "cases": [
            {
                "id": "l2_tg256_b1_code_mtp_tok_s",
                "p50": 160.0,
                "mbu_pct": 60.0,
                "extras": {"tokens_per_verify_step": 4.0},
            },
            {
                "id": "l2_tg128_b1_tok_s",
                "p50": 50.0,
                "mbu_pct": 85.0,
                "extras": {"tokens_per_verify_step": True},
            },
        ],
    }
    ctx = _make_mbu_test_ctx(model_id=GEMMA4_26B_MODEL_ID, gddr7_bw_gbs=420.0, l2_baseline=baseline)
    # query.tok_s_p50 is already normalized to verify steps/s (160 / 4 = 40); must NOT double-divide by tau.
    same_rate_mbu = _resolve_case_mbu(
        ctx,
        _MbuQuery(
            l2_case_id="l2_tg256_b1_code_mtp_tok_s",
            tok_s_p50=40.0,
            batch_size=1,
            prompt_tokens=128,
            gen_tokens=256,
        ),
        "",
    )
    assert same_rate_mbu == pytest.approx(60.0)

    # Scaling with different step rate and bandwidth still applies linearly.
    ctx_faster_bw = _make_mbu_test_ctx(model_id=GEMMA4_26B_MODEL_ID, gddr7_bw_gbs=840.0, l2_baseline=baseline)
    scaled_mbu = _resolve_case_mbu(
        ctx_faster_bw,
        _MbuQuery(
            l2_case_id="l2_tg256_b1_code_mtp_tok_s",
            tok_s_p50=50.0,
            batch_size=1,
            prompt_tokens=128,
            gen_tokens=256,
        ),
        "",
    )
    assert scaled_mbu == pytest.approx(60.0 * (50.0 / 40.0) * (420.0 / 840.0))

    # Non-numeric / bool tau does not alter base_p50.
    non_spec_mbu = _resolve_case_mbu(
        ctx,
        _MbuQuery(
            l2_case_id="l2_tg128_b1_tok_s",
            tok_s_p50=50.0,
            batch_size=1,
            prompt_tokens=128,
            gen_tokens=128,
        ),
        "",
    )
    assert non_spec_mbu == pytest.approx(85.0)


def test_resolve_active_weight_bytes_excludes_drafter_vram_and_prefers_labeled_metric() -> None:
    prom_with_drafter = "\n".join(
        [
            'warp_model_vram_weights_bytes{model="gemma4:12b-it-qat"} 7532000000',
            'warp_model_vram_weights_bytes{model="gemma4:26b-a4b-it-qat"} 2070000000',
            'warp_model_vram_weights_bytes{model="custom:7b"} 4100000000',
            "warp_engine_vram_weights_bytes 13702000000",
        ]
    )

    # Known models return their active weight constants, ignoring drafter/mtp VRAM in /metrics.
    ctx_12b = _make_mbu_test_ctx(model_id="gemma4:12b-it-qat")
    assert _resolve_active_weight_bytes(ctx_12b, prom_with_drafter) == GEMMA4_12B_ACTIVE_WEIGHT_BYTES
    ctx_26b = _make_mbu_test_ctx(model_id=GEMMA4_26B_MODEL_ID)
    assert _resolve_active_weight_bytes(ctx_26b, prom_with_drafter) == GEMMA4_26B_ACTIVE_WEIGHT_BYTES

    # Explicit override always wins.
    ctx_override = _make_mbu_test_ctx(model_id=GEMMA4_26B_MODEL_ID, active_weight_bytes=3_000_000_000)
    assert _resolve_active_weight_bytes(ctx_override, prom_with_drafter) == 3_000_000_000

    # Unknown model prefers model-labeled gauge over engine total, and falls back to engine total only.
    ctx_custom = _make_mbu_test_ctx(model_id="custom:7b")
    assert _resolve_active_weight_bytes(ctx_custom, prom_with_drafter) == 4_100_000_000
    ctx_unlabeled = _make_mbu_test_ctx(model_id="unlabeled:3b")
    assert _resolve_active_weight_bytes(ctx_unlabeled, prom_with_drafter) == 13_702_000_000
    prom_other_only = 'warp_model_vram_weights_bytes{model="custom:7b"} 4100000000\n'
    assert _resolve_active_weight_bytes(ctx_unlabeled, prom_other_only) == 0
    assert _resolve_active_weight_bytes(ctx_unlabeled, "") == 0
    assert _resolve_kv_bytes_per_seq("unlabeled:3b", 256) == 0


def test_resolve_case_mbu_and_serve_flags_edge_branches(tmp_path: Path) -> None:
    query = _MbuQuery(l2_case_id="l2_tg128_b1_tok_s", tok_s_p50=40.0, batch_size=1, prompt_tokens=128, gen_tokens=128)
    assert _resolve_case_mbu(_make_mbu_test_ctx(model_id="custom:7b", gddr7_bw_gbs=0.0), query, "") is None
    assert _resolve_case_mbu(_make_mbu_test_ctx(model_id="custom:7b", gddr7_bw_gbs=420.0), query, "") is None

    bad_bw_baseline = {
        "prober_roofline": {"gddr7_bw_gbs": 0.0},
        "cases": [{"id": "l2_tg128_b1_tok_s", "p50": 40.0, "mbu_pct": 80.0}],
    }
    ctx_bad_bw = _make_mbu_test_ctx(model_id=GEMMA4_26B_MODEL_ID, gddr7_bw_gbs=420.0, l2_baseline=bad_bw_baseline)
    assert _resolve_case_mbu(ctx_bad_bw, query, "") is not None

    mixed_baseline: dict[str, Any] = {
        "prober_roofline": {"gddr7_bw_gbs": 420.0},
        "cases": [
            "not-a-dict",
            {"id": "other_case", "p50": 40.0, "mbu_pct": 80.0},
            {"id": "l2_tg128_b1_tok_s", "p50": "bad", "mbu_pct": 80.0},
            {"id": "l2_tg128_b1_tok_s", "p50": 40.0, "mbu_pct": 0.0},
            {"id": "l2_tg128_b1_tok_s", "p50": 40.0, "mbu_pct": 72.5, "extras": "not-a-dict"},
        ],
    }
    ctx_mixed = _make_mbu_test_ctx(model_id=GEMMA4_26B_MODEL_ID, gddr7_bw_gbs=420.0, l2_baseline=mixed_baseline)
    assert _resolve_case_mbu(ctx_mixed, query, "") == pytest.approx(72.5)

    invalid_flag_configs = [
        (ServeBenchConfig(url="http://127.0.0.1:8000", speculative="bogus"), "unsupported --speculative"),
        (ServeBenchConfig(url="http://127.0.0.1:8000", moe_vram_budget="not-a-size"), "invalid --moe-vram-budget"),
        (ServeBenchConfig(url="http://127.0.0.1:8000", cases=("",)), "--cases must not contain empty entries"),
        (
            ServeBenchConfig(warp_bin=tmp_path / "warp", cases=("coexist_12b_pplx",)),
            "requires --extra-model-path",
        ),
    ]
    for bad_cfg, pattern in invalid_flag_configs:
        with pytest.raises(ValueError, match=pattern):
            _validate_serve_flags(bad_cfg)


def test_nvml_helper_proc_read_oserror_paths(tmp_path: Path) -> None:
    proc_root = tmp_path / "proc_err"
    pdir = proc_root / "200"
    pdir.mkdir(parents=True)
    (pdir / "stat").write_text("200 (warp) S 1 200 200 0 -1\n", encoding="utf-8")
    # Make task/200/children a directory so read_text raises IsADirectoryError (OSError).
    (pdir / "task" / "200" / "children").mkdir(parents=True)
    # Omit 200/status so _read_single_pid_host_ram_kib hits its OSError path.
    assert collect_process_tree_pids(200, proc_root=proc_root) == {200}
    assert read_process_tree_host_ram_mib(200, proc_root=proc_root) == HostRamSnapshot(0.0, 0.0)


def test_deterministic_png_generator_valid_768x768_and_unique_seeds() -> None:
    png_a = make_deterministic_png_bytes(768, 768, seed=1)
    png_a_repeat = make_deterministic_png_bytes(768, 768, seed=1)
    png_b = make_deterministic_png_bytes(768, 768, seed=2)
    assert png_a == png_a_repeat
    assert png_a != png_b
    assert png_a[:8] == b"\x89PNG\r\n\x1a\n"

    # Parse every PNG chunk, verify CRC32, IHDR geometry, and decompressed RGB scanline length.
    offset = 8
    chunks: dict[bytes, bytes] = {}
    while offset < len(png_a):
        length = struct.unpack(">I", png_a[offset : offset + 4])[0]
        ctype = png_a[offset + 4 : offset + 8]
        cdata = png_a[offset + 8 : offset + 8 + length]
        crc = struct.unpack(">I", png_a[offset + 8 + length : offset + 12 + length])[0]
        assert crc == (zlib.crc32(ctype + cdata) & 0xFFFFFFFF)
        chunks[ctype] = cdata
        offset += 12 + length

    width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert (width, height, bit_depth, color_type, comp, flt, interlace) == (768, 768, 8, 2, 0, 0, 0)
    raw = zlib.decompress(chunks[b"IDAT"])
    assert len(raw) == 768 * (1 + 768 * 3)

    uri = make_deterministic_png_data_uri(768, 768, seed=3)
    assert uri.startswith("data:image/png;base64,")
    assert base64.b64decode(uri.removeprefix("data:image/png;base64,")) == make_deterministic_png_bytes(
        768, 768, seed=3
    )
    with pytest.raises(ValueError, match="must be positive"):
        make_deterministic_png_bytes(0, 768)


def test_bench_serve_gemma4_26b_vision_cases_and_telemetry(tmp_path: Path) -> None:
    l2_doc = _make_sample_l2_baseline()
    l2_doc["model_id"] = GEMMA4_26B_MODEL_ID
    l2_doc["cases"] = []
    l2_path = tmp_path / "l2_gemma4_26b.json"
    l2_path.write_text(json.dumps(l2_doc), encoding="utf-8")

    async def run_vision_cases() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        server = _MockSseServer(
            chunked=True,
            delay_per_token_s=0.001,
            model_ids=[GEMMA4_26B_MODEL_ID],
            expose_vision_metrics=True,
            model_has_vision=1,
            vision_encode_us_per_req=25_000,
            encoder_borrow_per_req=1,
            encoder_borrow_us_per_req=2_800,
            vram_vision_bytes=0,
            pinned_vision_bytes=1_145_588_832,
        )
        url = await server.start()
        snap = NvmlSnapshot(2760, 13801, 140.0, 58, 0x0, 13_400.0, 2600.0, 16000.0)
        fake_nvml = NvmlMonitor(_FakeNvmlBackend([snap]))
        try:
            config = ServeBenchConfig(
                url=url,
                server_pid=os.getpid(),
                model_id=GEMMA4_26B_MODEL_ID,
                cases=("vision_single_img", "vision_multi_img"),
                warmup=1,
                passes=2,
                no_probe=True,
                l2_baseline_path=l2_path,
            )
            doc, _ = await run_l3_bench_async(config, monitor=fake_nvml)
            return doc, list(server.requests_received)
        finally:
            await server.stop()

    doc, reqs = asyncio.run(run_vision_cases())
    assert [c["id"] for c in doc["cases"]] == ["l3_vision_single_img_ttft", "l3_vision_multi_img_ttft"]
    for case in doc["cases"]:
        assert case["level"] == "L3"
        assert case["metric"] == "vision_ttft"
        assert case["unit"] == "ms"
        assert case["direction"] == "lower_is_better"
        assert case["vram_peak_mib"] == pytest.approx(13_400.0)
        assert case["rss_peak_mib"] > 0.0
        assert case["extras"]["vision_encode_ms_per_req"] == pytest.approx(25.0)
        assert case["extras"]["encoder_borrow_count"] == 2
        assert case["extras"]["encoder_borrow_ms"] == pytest.approx(5.6)
        assert case["extras"]["pinned_vision_mib"] == pytest.approx(1_145_588_832 / (1024.0 * 1024.0))

    # 1 warmup + 2 timed for single (3 reqs) and 1 warmup + 2 timed for multi (3 reqs), max_tokens=32.
    assert len(reqs) == 6
    assert all(r["max_tokens"] == 32 for r in reqs)
    single_parts = reqs[0]["messages"][0]["content"]
    assert [p["type"] for p in single_parts] == ["image_url", "text"]
    assert single_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    multi_parts = reqs[-1]["messages"][0]["content"]
    assert [p["type"] for p in multi_parts] == ["image_url", "image_url", "text"]
    assert multi_parts[0]["image_url"]["url"] != multi_parts[1]["image_url"]["url"]

    # Comparing new vision cases against a text-only Phase 16 baseline passes bench_diff --strict as NEW.
    text_only_baseline = copy.deepcopy(doc)
    text_only_baseline["cases"] = []
    report_new, violations_new = compare_runs(text_only_baseline, doc)
    assert not violations_new
    assert "NEW" in report_new


def test_bench_serve_gemma4_26b_vision_auto_detection_and_include_flag(tmp_path: Path) -> None:
    l2_doc = _make_sample_l2_baseline()
    l2_doc["model_id"] = GEMMA4_26B_MODEL_ID
    l2_doc["cases"] = []
    l2_path = tmp_path / "l2_gemma4_26b.json"
    l2_path.write_text(json.dumps(l2_doc), encoding="utf-8")

    async def run_text_only_26b(*, include_vision: bool | None) -> list[str]:
        server = _MockSseServer(
            chunked=True,
            delay_per_token_s=0.0,
            model_ids=[GEMMA4_26B_MODEL_ID],
            expose_vision_metrics=True,
            model_has_vision=0,
        )
        url = await server.start()
        fake_nvml = NvmlMonitor(NullNvmlBackend())
        try:
            config = ServeBenchConfig(
                url=url,
                model_id=GEMMA4_26B_MODEL_ID,
                speculative="disabled",
                include_vision=include_vision,
                warmup=0,
                passes=1,
                max_tokens=4,
                no_probe=True,
                l2_baseline_path=l2_path,
            )
            result_doc, _ = await run_l3_bench_async(config, monitor=fake_nvml)
            return [c["id"] for c in result_doc["cases"]]
        finally:
            await server.stop()

    auto_ids = asyncio.run(run_text_only_26b(include_vision=None))
    assert "l3_vision_single_img_ttft" not in auto_ids
    assert "l3_vision_multi_img_ttft" not in auto_ids
    forced_ids = asyncio.run(run_text_only_26b(include_vision=True))
    assert forced_ids[-2:] == ["l3_vision_single_img_ttft", "l3_vision_multi_img_ttft"]


def test_server_supports_vision_respects_vision_mode_disabled() -> None:
    async def check_mode(vision_mode: int) -> bool:
        server = _MockSseServer(
            chunked=True,
            delay_per_token_s=0.0,
            model_ids=[GEMMA4_26B_MODEL_ID],
            expose_vision_metrics=True,
            model_has_vision=1,
            vision_mode=vision_mode,
        )
        url = await server.start()
        try:
            async with KeepAliveHttpClient(url) as client:
                return await _server_supports_vision(client, GEMMA4_26B_MODEL_ID)
        finally:
            await server.stop()

    assert asyncio.run(check_mode(3)) is False
    assert asyncio.run(check_mode(2)) is True


def test_deterministic_wav_generator_valid_48khz_pcm16_and_unique_seeds() -> None:
    wav_a = make_deterministic_wav_bytes(1.0, sample_rate=48_000, seed=1)
    wav_a_repeat = make_deterministic_wav_bytes(1.0, sample_rate=48_000, seed=1)
    wav_b = make_deterministic_wav_bytes(1.0, sample_rate=48_000, seed=2)
    assert wav_a == wav_a_repeat
    assert wav_a != wav_b

    (
        riff,
        riff_size,
        wave,
        fmt,
        fmt_size,
        audio_fmt,
        channels,
        sr,
        byte_rate,
        block_align,
        bps,
        data_tag,
        data_size,
    ) = struct.unpack("<4sI4s4sIHHIIHH4sI", wav_a[:44])
    assert (riff, wave, fmt, fmt_size, audio_fmt, channels, sr, bps, data_tag) == (
        b"RIFF",
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        48_000,
        16,
        b"data",
    )
    assert byte_rate == 48_000 * 2
    assert block_align == 2
    assert data_size == 48_000 * 2
    assert riff_size == 36 + data_size
    assert len(wav_a) == 44 + data_size

    wav_30s_b64 = make_deterministic_wav_base64(30.0, sample_rate=48_000, seed=5)
    assert not wav_30s_b64.startswith("data:")
    wav_30s_raw = base64.b64decode(wav_30s_b64)
    assert len(wav_30s_raw) == 44 + 30 * 48_000 * 2
    assert wav_30s_raw[:4] == b"RIFF"

    with pytest.raises(ValueError, match="duration_s"):
        make_deterministic_wav_bytes(0.0)
    with pytest.raises(ValueError, match="sample_rate"):
        make_deterministic_wav_bytes(1.0, sample_rate=0)


def test_bench_serve_gemma4_12b_multimodal_cases_payloads_and_telemetry(tmp_path: Path) -> None:
    l2_doc = _make_sample_l2_baseline()
    l2_doc["model_id"] = "gemma4:12b-it-qat"
    l2_doc["cases"] = []
    l2_path = tmp_path / "l2_gemma4_12b.json"
    l2_path.write_text(json.dumps(l2_doc), encoding="utf-8")

    async def run_mm_cases() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        server = _MockSseServer(
            chunked=True,
            delay_per_token_s=0.001,
            model_ids=["gemma4:12b-it-qat"],
            expose_vision_metrics=True,
            model_has_vision=1,
            model_has_audio=1,
            vision_mode=1,
            vision_encode_us_per_req=1_800,
            audio_encode_us_per_req=400,
            vram_vision_bytes=104_857_600,
            pinned_vision_bytes=0,
        )
        url = await server.start()
        snap = NvmlSnapshot(2760, 13801, 140.0, 58, 0x0, 7_500.0, 2600.0, 16000.0)
        fake_nvml = NvmlMonitor(_FakeNvmlBackend([snap]))
        try:
            config = ServeBenchConfig(
                url=url,
                server_pid=os.getpid(),
                model_id="gemma4:12b-it-qat",
                cases=bench_serve.L3_GEMMA4_12B_MULTIMODAL_CASES,
                warmup=1,
                passes=2,
                no_probe=True,
                l2_baseline_path=l2_path,
            )
            doc, _ = await run_l3_bench_async(config, monitor=fake_nvml)
            return doc, list(server.requests_received)
        finally:
            await server.stop()

    doc, reqs = asyncio.run(run_mm_cases())
    assert [c["id"] for c in doc["cases"]] == [
        "l3_vision_single_img_ttft",
        "l3_audio_30s_wav_ttft",
        "l3_trimodal_img_audio_ttft",
    ]
    assert [c["metric"] for c in doc["cases"]] == ["vision_ttft", "audio_ttft", "trimodal_ttft"]
    vis_case, aud_case, tri_case = doc["cases"]
    assert vis_case["extras"]["vision_encode_ms_per_req"] == pytest.approx(1.8)
    assert vis_case["extras"]["vram_vision_mib"] == pytest.approx(100.0)
    assert aud_case["extras"]["audio_encode_ms_per_req"] == pytest.approx(0.4)
    assert tri_case["extras"]["vision_encode_ms_per_req"] == pytest.approx(1.8)
    assert tri_case["extras"]["audio_encode_ms_per_req"] == pytest.approx(0.4)

    # 3 cases * (1 warmup + 2 measured) = 9 requests.
    assert len(reqs) == 9
    vis_parts = reqs[0]["messages"][0]["content"]
    assert [p["type"] for p in vis_parts] == ["image_url", "text"]
    assert vis_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")

    aud_parts = reqs[3]["messages"][0]["content"]
    assert [p["type"] for p in aud_parts] == ["input_audio", "text"]
    assert aud_parts[0]["input_audio"]["format"] == "wav"
    assert not aud_parts[0]["input_audio"]["data"].startswith("data:")
    aud_wav = base64.b64decode(aud_parts[0]["input_audio"]["data"])
    assert aud_wav[:4] == b"RIFF"
    assert len(aud_wav) == 44 + 30 * 48_000 * 2

    tri_parts = reqs[6]["messages"][0]["content"]
    assert [p["type"] for p in tri_parts] == ["image_url", "input_audio", "text"]
    assert tri_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert tri_parts[1]["input_audio"]["format"] == "wav"


def test_bench_serve_gemma4_12b_multimodal_auto_detection(tmp_path: Path) -> None:
    l2_doc = _make_sample_l2_baseline()
    l2_doc["model_id"] = "gemma4:12b-it-qat"
    l2_doc["cases"] = []
    l2_path = tmp_path / "l2_gemma4_12b.json"
    l2_path.write_text(json.dumps(l2_doc), encoding="utf-8")

    async def probe_and_run(*, has_vision: int, has_audio: int | None, vision_mode: int) -> tuple[bool, list[str]]:
        server = _MockSseServer(
            chunked=True,
            delay_per_token_s=0.0,
            model_ids=["gemma4:12b-it-qat"],
            expose_vision_metrics=True,
            model_has_vision=has_vision,
            model_has_audio=has_audio,
            vision_mode=vision_mode,
        )
        url = await server.start()
        fake_nvml = NvmlMonitor(NullNvmlBackend())
        try:
            async with KeepAliveHttpClient(url) as client:
                supported = await _server_supports_multimodal(client, "gemma4:12b-it-qat")
            config = ServeBenchConfig(
                url=url,
                model_id="gemma4:12b-it-qat",
                speculative="disabled",
                warmup=0,
                passes=1,
                max_tokens=4,
                no_probe=True,
                l2_baseline_path=l2_path,
            )
            doc, _ = await run_l3_bench_async(config, monitor=fake_nvml)
            return supported, [c["id"] for c in doc["cases"]]
        finally:
            await server.stop()

    sup_mm, ids_mm = asyncio.run(probe_and_run(has_vision=1, has_audio=1, vision_mode=1))
    assert sup_mm is True
    assert ids_mm[-3:] == [
        "l3_vision_single_img_ttft",
        "l3_audio_30s_wav_ttft",
        "l3_trimodal_img_audio_ttft",
    ]

    sup_no_audio, ids_no_audio = asyncio.run(probe_and_run(has_vision=1, has_audio=0, vision_mode=1))
    assert sup_no_audio is False
    assert "l3_audio_30s_wav_ttft" not in ids_no_audio

    sup_disabled, ids_disabled = asyncio.run(probe_and_run(has_vision=1, has_audio=1, vision_mode=3))
    assert sup_disabled is False
    assert "l3_vision_single_img_ttft" not in ids_disabled


def test_embgemma2_model_normalization_case_filters_and_pipe_b_metrics() -> None:
    assert is_embedding_gemma2_model(EMBEDDING_GEMMA2_MODEL_ID) is True
    assert is_embedding_gemma2_model("embeddinggemma-2") is True
    assert is_embedding_gemma2_model("EMBEDDINGGEMMA-2:fp8") is True
    assert is_embedding_gemma2_model("gemma4:12b-it-qat") is False
    assert is_embedding_gemma2_model(None) is False

    assert default_l3_cases(EMBEDDING_GEMMA2_MODEL_ID) == bench_serve.L3_EMBGEMMA2_VALID_CASES
    assert default_l3_cases("embeddinggemma-2", coexist_models=("gemma4:12b-it-qat",)) == (
        *bench_serve.L3_EMBGEMMA2_VALID_CASES,
        bench_serve.L3_EMBGEMMA2_COEXIST_12B_CASE,
    )
    assert (
        default_l3_cases(
            EMBEDDING_GEMMA2_MODEL_ID,
            coexist_models=("gemma4:12b-it-qat", GEMMA4_26B_MODEL_ID, PPLX_DECIDER_MODEL_ID),
        )
        == bench_serve.L3_EMBGEMMA2_ALL_CASES
    )
    assert parse_l3_case_filter(
        "rerank_dense_16,embed_text_b1_s32_b64,coexist_26b_embgemma2",
        model_id="embeddinggemma-2",
    ) == ("embed_text_b1_s32_b64", "rerank_dense_16", "coexist_26b_embgemma2")
    with pytest.raises(ValueError, match="unsupported --cases"):
        parse_l3_case_filter("pp512", model_id=EMBEDDING_GEMMA2_MODEL_ID)

    before_prom = "\n".join(
        [
            "warp_embed_requests_total 10",
            "warp_embed_items_total 20",
            "warp_embed_graph_launches_total 8",
            "warp_embed_eager_launches_total 2",
            "warp_pipe_a_preempt_yields_total 5",
            "warp_green_ctx_active 1",
            "warp_green_ctx_p0_sms 16",
            "warp_green_ctx_backfill_sms 154",
            "warp_engine_pinned_ram_peak_bytes 536870912",
        ]
    )
    after_prom = "\n".join(
        [
            "warp_embed_requests_total 25",
            "warp_embed_items_total 84",
            "warp_embed_graph_launches_total 22",
            "warp_embed_eager_launches_total 3",
            "warp_pipe_a_preempt_yields_total 17",
            "warp_green_ctx_active 1",
            "warp_green_ctx_p0_sms 16",
            "warp_green_ctx_backfill_sms 154",
            "warp_engine_pinned_ram_peak_bytes 536870912",
        ]
    )
    delta = compute_pipe_b_metrics_delta(parse_pipe_b_metrics(before_prom), parse_pipe_b_metrics(after_prom))
    assert delta.embed_requests == 15
    assert delta.embed_items == 64
    assert delta.embed_graph_launches == 14
    assert delta.embed_eager_launches == 1
    assert delta.pipe_a_preempt_yields == 12
    assert delta.green_ctx_active == 1
    assert delta.green_ctx_p0_sms == 16
    assert delta.green_ctx_backfill_sms == 154
    extras = build_pipe_b_case_extras(delta, vram_peak_mib=1420.0, rss_peak_mib=980.0, pipe_a_decode_tok_s=52.3)
    assert extras["pipe_a_preempt_yields"] == 12
    assert extras["embed_graph_launches"] == 14
    assert extras["green_ctx_active"] == 1
    assert extras["green_ctx_p0_sms"] == 16
    assert extras["green_ctx_backfill_sms"] == 154
    assert extras["pipe_a_decode_tok_s"] == pytest.approx(52.3)


def test_bench_serve_embgemma2_full_l3_suite_and_bench_diff(tmp_path: Path) -> None:
    l2_doc = _make_sample_l2_baseline()
    l2_doc["model_id"] = EMBEDDING_GEMMA2_MODEL_ID
    l2_doc["cases"] = []
    l2_path = tmp_path / "l2_embgemma2.json"
    l2_path.write_text(json.dumps(l2_doc), encoding="utf-8")

    async def run_embgemma2() -> tuple[dict[str, Any], _MockSseServer]:
        server = _MockSseServer(
            embed_delay_s=0.0005,
            rerank_delay_s=0.001,
            model_ids=[EMBEDDING_GEMMA2_MODEL_ID],
            expose_pipe_b_metrics=True,
            green_ctx_active=0,
            vram_audio_bytes=0,
            pinned_audio_bytes=611_221_504,
            pinned_ram_bytes=940 * 1024 * 1024,
        )
        url = await server.start()
        fake_nvml = NvmlMonitor(_FakeNvmlBackend([NvmlSnapshot(2775, 13801, 75.0, 52, 0x0, 1450.0, 14550.0, 16000.0)]))
        try:
            config = ServeBenchConfig(
                url=url,
                server_pid=os.getpid(),
                model_id="embeddinggemma-2",
                warmup=1,
                passes=2,
                no_probe=True,
                l2_baseline_path=l2_path,
            )
            doc, _ = await run_l3_bench_async(config, monitor=fake_nvml)
            return doc, server
        finally:
            await server.stop()

    doc, server = asyncio.run(run_embgemma2())
    assert is_schema_v1(doc)
    assert doc["model_id"] == EMBEDDING_GEMMA2_MODEL_ID
    assert doc["throttled"] is False
    # Embed-only run must never send any /v1/chat/completions warmup or timed requests.
    assert server.requests_received == []
    assert [c["id"] for c in doc["cases"]] == [
        "l3_embed_text_b1_s32_float_ms",
        "l3_embed_text_b1_s32_b64_ms",
        "l3_embed_text_b64_s64_emb_s",
        "l3_embed_image_single_ms",
        "l3_embed_audio_30s_ms",
        "l3_embed_trimodal_ms",
        "l3_rerank_dense_16_ms",
    ]
    by_id = {c["id"]: c for c in doc["cases"]}
    assert by_id["l3_embed_text_b1_s32_float_ms"]["sla_limit"] == 2.5
    assert by_id["l3_embed_text_b1_s32_b64_ms"]["sla_limit"] == 2.5
    assert by_id["l3_embed_text_b64_s64_emb_s"]["unit"] == "emb/s"
    assert by_id["l3_embed_text_b64_s64_emb_s"]["direction"] == "higher_is_better"
    assert by_id["l3_embed_text_b1_s32_b64_ms"]["extras"]["embed_graph_launches"] == 2
    assert by_id["l3_embed_text_b64_s64_emb_s"]["extras"]["embed_items"] == 128
    assert by_id["l3_embed_audio_30s_ms"]["extras"]["pinned_audio_mib"] == pytest.approx(611_221_504 / (1024.0**2))
    assert by_id["l3_rerank_dense_16_ms"]["extras"]["rerank_docs_s"] > 0.0

    # Verify exact request wire payloads across float, base64, B=64, image, 30s audio, trimodal, and dense rerank.
    embed_reqs = server.embed_requests_received
    assert any(
        r["encoding_format"] == "float" and r["dimensions"] == 768 and isinstance(r["input"], str) for r in embed_reqs
    )
    assert any(
        r["encoding_format"] == "base64" and r["dimensions"] == 768 and isinstance(r["input"], str) for r in embed_reqs
    )
    assert any(isinstance(r["input"], list) and len(r["input"]) == 64 for r in embed_reqs)
    mm_reqs = [r["input"]["content"] for r in embed_reqs if isinstance(r["input"], dict)]
    assert any([p["type"] for p in parts] == ["image_url"] for parts in mm_reqs)
    assert any([p["type"] for p in parts] == ["input_audio"] for parts in mm_reqs)
    assert any([p["type"] for p in parts] == ["text", "image_url", "input_audio"] for parts in mm_reqs)

    assert len(server.rerank_requests_received) == 3  # 1 warmup + 2 passes
    rerank_req = server.rerank_requests_received[0]
    assert rerank_req["mode"] == "dense"
    assert rerank_req["dimensions"] == 256
    assert len(rerank_req["documents"]) == 16

    report, violations = compare_runs(doc, copy.deepcopy(doc))
    assert not violations
    assert "Result: PASS (7 case(s))" in report


def test_bench_serve_embgemma2_coexist_12b_26b_and_hybrid() -> None:
    async def run_coexist_all() -> tuple[dict[str, Any], _MockSseServer]:
        server = _MockSseServer(
            chunked=True,
            delay_per_token_s=0.015,
            embed_delay_s=0.0005,
            rerank_delay_s=0.001,
            model_ids=[
                "gemma4:12b-it-qat",
                GEMMA4_26B_MODEL_ID,
                PPLX_DECIDER_MODEL_ID,
                EMBEDDING_GEMMA2_MODEL_ID,
            ],
            expose_pipe_b_metrics=True,
            pipe_a_preempt_yields_per_embed=3,
            green_ctx_active=0,
        )
        url = await server.start()
        try:
            config = ServeBenchConfig(
                url=url,
                cases=("coexist_12b_embgemma2", "coexist_26b_embgemma2", "rerank_hybrid_16"),
                warmup=0,
                passes=2,
                max_tokens=8,
                no_probe=True,
                no_nvml=True,
            )
            doc, _ = await run_l3_bench_async(config)
            return doc, server
        finally:
            await server.stop()

    doc, server = asyncio.run(run_coexist_all())
    # Auto-detects embeddinggemma-2:latest even when gemma4:12b-it-qat appears first in /v1/models.
    assert doc["model_id"] == EMBEDDING_GEMMA2_MODEL_ID
    assert [c["id"] for c in doc["cases"]] == [
        "l3_coexist_12b_embgemma2_ms",
        "l3_coexist_26b_embgemma2_ms",
        "l3_rerank_hybrid_16_ms",
    ]
    c12, c26, chybrid = doc["cases"]
    for coexist_case in (c12, c26):
        assert coexist_case["sla_limit"] == 2.5
        extras = coexist_case["extras"]
        assert extras["pipe_a_preempt_yields"] == 6
        assert extras["embed_graph_launches"] == 2
        assert extras["green_ctx_active"] == 0
        assert extras["pipe_a_decode_tok_s"] > 0.0

    # Background chat saturation hit both 12b and 26b, and embeddings overlapped active chat chunks.
    chat_models = {r["model"] for r in server.requests_received}
    assert chat_models == {"gemma4:12b-it-qat", GEMMA4_26B_MODEL_ID}
    assert server.embed_overlap_observations[0][0] >= 1
    assert server.embed_overlap_observations[0][1] == 0

    assert len(server.rerank_requests_received) == 2
    hreq = server.rerank_requests_received[0]
    assert hreq["mode"] == "hybrid"
    assert hreq["dimensions"] == 256
    assert hreq["top_n"] == 3
    assert hreq["pre_filter_k"] == 9
    assert hreq["cross_encoder_model"] == PPLX_DECIDER_MODEL_ID
    assert len(hreq["documents"]) == 16
    assert chybrid["unit"] == "ms"


def test_bench_serve_embgemma2_cli_aliases_and_error_paths(tmp_path: Path) -> None:
    emb_file = tmp_path / "emb.warp"
    chat_file = tmp_path / "12b.warp"
    parsed = bench_serve.build_parser().parse_args(
        [
            "--warp-bin",
            str(tmp_path / "warp"),
            "--warp-file",
            str(emb_file),
            "--coexist-file",
            str(chat_file),
            "--coexist-model",
            "gemma4:12b-it-qat",
        ]
    )
    assert parsed.model_path == emb_file
    assert parsed.extra_model_path == [chat_file]
    assert parsed.coexist_model == "gemma4:12b-it-qat"

    with pytest.raises(ValueError, match="requires --extra-model-path"):
        asyncio.run(
            run_l3_bench_async(
                ServeBenchConfig(
                    warp_bin=tmp_path / "warp",
                    model_path=emb_file,
                    cases=("coexist_12b_embgemma2",),
                    no_probe=True,
                    no_nvml=True,
                )
            )
        )

    # Chat error during coexistence aborts immediately without calling /v1/embeddings.
    async def run_chat_fail() -> list[dict[str, Any]]:
        fail_srv = _MockSseServer(chat_status_code=500, model_ids=[EMBEDDING_GEMMA2_MODEL_ID, "gemma4:12b-it-qat"])
        fail_url = await fail_srv.start()
        try:
            with pytest.raises(HttpStatusError) as exc_info:
                await run_l3_bench_async(
                    ServeBenchConfig(
                        url=fail_url,
                        model_id=EMBEDDING_GEMMA2_MODEL_ID,
                        cases=("coexist_12b_embgemma2",),
                        warmup=0,
                        passes=1,
                        no_probe=True,
                        no_nvml=True,
                    )
                )
            assert exc_info.value.status_code == 500
            return list(fail_srv.embed_requests_received)
        finally:
            await fail_srv.stop()

    assert asyncio.run(run_chat_fail()) == []

    # Embeddings and rerank HTTP errors propagate cleanly via HttpStatusError.
    async def run_pipe_b_errors() -> None:
        err_srv = _MockSseServer(
            embed_status_code=400,
            rerank_status_code=404,
            model_ids=[EMBEDDING_GEMMA2_MODEL_ID],
        )
        err_url = await err_srv.start()
        try:
            with pytest.raises(HttpStatusError) as emb_exc:
                await run_l3_bench_async(
                    ServeBenchConfig(
                        url=err_url,
                        model_id=EMBEDDING_GEMMA2_MODEL_ID,
                        cases=("embed_text_b1_s32_b64",),
                        warmup=0,
                        passes=1,
                        no_probe=True,
                        no_nvml=True,
                    )
                )
            assert emb_exc.value.status_code == 400
            with pytest.raises(HttpStatusError) as rrk_exc:
                await run_l3_bench_async(
                    ServeBenchConfig(
                        url=err_url,
                        model_id=EMBEDDING_GEMMA2_MODEL_ID,
                        cases=("rerank_dense_16",),
                        warmup=0,
                        passes=1,
                        no_probe=True,
                        no_nvml=True,
                    )
                )
            assert rrk_exc.value.status_code == 404
        finally:
            await err_srv.stop()

    asyncio.run(run_pipe_b_errors())


def test_bench_serve_embgemma2_coexist_routing_and_l3_vs_l2_overhead() -> None:
    # 1. --coexist-model without "pplx" routes cleanly to rerank_hybrid_16 when no chat coexist is active.
    async def run_custom_rerank_model() -> list[dict[str, Any]]:
        srv = _MockSseServer(
            rerank_delay_s=0.0005,
            model_ids=[EMBEDDING_GEMMA2_MODEL_ID, "custom-reranker:4b"],
            expose_pipe_b_metrics=True,
        )
        url = await srv.start()
        try:
            await run_l3_bench_async(
                ServeBenchConfig(
                    url=url,
                    model_id=EMBEDDING_GEMMA2_MODEL_ID,
                    coexist_model_id="custom-reranker:4b",
                    cases=("rerank_hybrid_16",),
                    warmup=0,
                    passes=1,
                    no_probe=True,
                    no_nvml=True,
                )
            )
            return list(srv.rerank_requests_received)
        finally:
            await srv.stop()

    rerank_reqs = asyncio.run(run_custom_rerank_model())
    assert len(rerank_reqs) == 1
    assert rerank_reqs[0]["cross_encoder_model"] == "custom-reranker:4b"

    # 2. Both 12b + 26b coexist selected together: --coexist-model overrides ONLY the matching family.
    async def run_dual_family_override() -> list[str]:
        srv = _MockSseServer(
            chunked=True,
            delay_per_token_s=0.008,
            embed_delay_s=0.0005,
            model_ids=[EMBEDDING_GEMMA2_MODEL_ID, "gemma4:12b-custom", GEMMA4_26B_MODEL_ID],
            expose_pipe_b_metrics=True,
        )
        url = await srv.start()
        try:
            await run_l3_bench_async(
                ServeBenchConfig(
                    url=url,
                    model_id=EMBEDDING_GEMMA2_MODEL_ID,
                    coexist_model_id="gemma4:12b-custom",
                    cases=("coexist_12b_embgemma2", "coexist_26b_embgemma2"),
                    warmup=0,
                    passes=1,
                    max_tokens=4,
                    no_probe=True,
                    no_nvml=True,
                )
            )
            return sorted({r["model"] for r in srv.requests_received})
        finally:
            await srv.stop()

    assert asyncio.run(run_dual_family_override()) == ["gemma4:12b-custom", GEMMA4_26B_MODEL_ID]

    # 3. Non-default chat model loaded in coexist_models is selected instead of unloaded gemma4:12b-it-qat.
    fake_client = KeepAliveHttpClient("http://127.0.0.1:1")
    ctx_fallback = _RunContext(
        client=fake_client,
        monitor=NvmlMonitor(NullNvmlBackend()),
        model_id=EMBEDDING_GEMMA2_MODEL_ID,
        server_pid=None,
        warmup=0,
        passes=1,
        max_tokens=8,
        gddr7_bw_gbs=0.0,
        active_weight_bytes=None,
        l2_baseline=None,
        coexist_models=("qwen4:14b-custom", PPLX_DECIDER_MODEL_ID),
    )
    assert (
        bench_serve._resolve_embgemma2_coexist_chat_id(
            ctx_fallback, default_chat_model="gemma4:12b-it-qat", both_chat_coexist=False
        )
        == "qwen4:14b-custom"
    )

    # 4. render_l3_vs_l2_overhead pairs L3 embedding cases with l2_embed_* baselines automatically.
    l2_doc = {
        "cases": [
            {
                "id": "l2_embed_text_b1_s32_ms",
                "metric": "embed_latency",
                "unit": "ms",
                "direction": "lower_is_better",
                "p50": 1.70,
            },
            {
                "id": "l2_embed_text_b64_s64_emb_s",
                "metric": "embed_throughput",
                "unit": "emb/s",
                "direction": "higher_is_better",
                "p50": 1900.0,
            },
            {
                "id": "l2_embed_image_1img_ms",
                "metric": "embed_image_latency",
                "unit": "ms",
                "direction": "lower_is_better",
                "p50": 40.0,
            },
            {
                "id": "l2_embed_audio_30s_ms",
                "metric": "embed_audio_latency",
                "unit": "ms",
                "direction": "lower_is_better",
                "p50": 62.0,
            },
            {
                "id": "l2_embed_trimodal_e2e_ms",
                "metric": "embed_trimodal_latency",
                "unit": "ms",
                "direction": "lower_is_better",
                "p50": 100.0,
            },
        ]
    }
    l3_doc = {
        "cases": [
            {
                "id": "l3_embed_text_b1_s32_float_ms",
                "metric": "embed_latency",
                "unit": "ms",
                "direction": "lower_is_better",
                "p50": 1.91,
            },
            {
                "id": "l3_embed_text_b1_s32_b64_ms",
                "metric": "embed_latency",
                "unit": "ms",
                "direction": "lower_is_better",
                "p50": 1.87,
            },
            {
                "id": "l3_embed_text_b64_s64_emb_s",
                "metric": "embed_throughput",
                "unit": "emb/s",
                "direction": "higher_is_better",
                "p50": 1750.0,
            },
            {
                "id": "l3_embed_image_single_ms",
                "metric": "embed_image_latency",
                "unit": "ms",
                "direction": "lower_is_better",
                "p50": 39.0,
            },
            {
                "id": "l3_embed_audio_30s_ms",
                "metric": "embed_audio_latency",
                "unit": "ms",
                "direction": "lower_is_better",
                "p50": 74.0,
            },
            {
                "id": "l3_embed_trimodal_ms",
                "metric": "embed_trimodal_latency",
                "unit": "ms",
                "direction": "lower_is_better",
                "p50": 90.0,
            },
        ]
    }
    md, violations = render_l3_vs_l2_overhead(l2_doc, l3_doc)
    assert not violations
    for expected_id in (
        "l3_embed_text_b1_s32_float_ms",
        "l3_embed_text_b1_s32_b64_ms",
        "l3_embed_text_b64_s64_emb_s",
        "l3_embed_image_single_ms",
        "l3_embed_audio_30s_ms",
        "l3_embed_trimodal_ms",
    ):
        assert expected_id in md


def test_bench_serve_qwen4_cli_flags_forwarding_and_case_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    qwen_file = tmp_path / "qwen4.warp"
    emb_file = tmp_path / "emb.warp"
    warp_bin = tmp_path / "warp"
    parsed = bench_serve.build_parser().parse_args(
        [
            "--warp-bin",
            str(warp_bin),
            "--model-path",
            str(qwen_file),
            "--extra-model-path",
            str(emb_file),
            "--model",
            QWEN4_35B_MODEL_ID,
            "--kv-codec",
            "nvfp4_fwht256",
            "--ple-placement",
            "host_ram",
        ]
    )
    assert parsed.kv_codec == "nvfp4_fwht256"
    assert parsed.ple_placement == "host_ram"

    with pytest.raises(ValueError, match="unsupported --kv-codec"):
        _validate_serve_flags(ServeBenchConfig(url="http://127.0.0.1:8080", kv_codec="invalid"))
    with pytest.raises(ValueError, match="unsupported --ple-placement"):
        _validate_serve_flags(ServeBenchConfig(url="http://127.0.0.1:8080", ple_placement="disk"))
    with pytest.raises(ValueError, match="requires --extra-model-path"):
        _validate_serve_flags(
            ServeBenchConfig(
                warp_bin=warp_bin,
                model_path=qwen_file,
                cases=("coexist_qwen4_65k_vit_embgemma2",),
            )
        )

    assert default_l3_cases(QWEN4_35B_MODEL_ID, include_vision=False) == (
        "ttft",
        "tg_b1",
        "prefix_cached",
        "tools_xml_sse",
    )
    assert default_l3_cases(QWEN4_35B_MODEL_ID, include_vision=True) == (
        "ttft",
        "tg_b1",
        "prefix_cached",
        "tools_xml_sse",
        "vision_4096",
    )
    assert default_l3_cases(QWEN4_35B_MODEL_ID, has_extra_models=True, include_vision=True) == (
        "ttft",
        "tg_b1",
        "prefix_cached",
        "tools_xml_sse",
        "vision_4096",
        "coexist_qwen4_65k_vit_embgemma2",
    )
    assert parse_l3_case_filter("vision_4096,ttft", model_id=QWEN4_35B_MODEL_ID) == ("ttft", "vision_4096")
    with pytest.raises(ValueError, match="unsupported --cases entry"):
        parse_l3_case_filter("pp512", model_id=QWEN4_35B_MODEL_ID)

    spawned_cmds: list[list[str]] = []

    class _DummyPopen:
        pid = 12345

    def fake_popen(cmd: list[str], **_kwargs: Any) -> Any:
        spawned_cmds.append(cmd)
        return _DummyPopen()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with (tmp_path / "stderr.log").open("wb+") as err_f:
        cfg = ServeBenchConfig(
            warp_bin=warp_bin,
            model_path=qwen_file,
            extra_model_paths=(emb_file,),
            kv_codec="int8",
            ple_placement="nvme_iouring",
            speculative="disabled",
        )
        _, url = bench_serve._launch_warp_server(cfg, stderr_file=err_f)
    assert url == "http://127.0.0.1:8080"
    assert len(spawned_cmds) == 1
    cmd = spawned_cmds[0]
    assert cmd[cmd.index("--kv-codec") + 1] == "int8"
    assert cmd[cmd.index("--ple-placement") + 1] == "nvme_iouring"
    assert cmd[cmd.index("--speculative") + 1] == "disabled"
    assert str(emb_file.resolve()) in cmd


def test_bench_serve_qwen4_gdn_cache_metrics_parsing() -> None:
    snap_before = parse_gdn_cache_metrics(
        "warp_engine_gdn_snapshots_evacuated_total 2\n"
        "warp_engine_gdn_snapshots_restored_total 1\n"
        "warp_engine_gdn_snapshots_live 3\n"
        "warp_engine_gdn_snapshots_evicted_total 0\n"
        "warp_engine_gdn_snapshots_pinned_bytes 197591040\n",
        model_id=QWEN4_35B_MODEL_ID,
    )
    snap_after = parse_gdn_cache_metrics(
        "warp_engine_gdn_snapshots_evacuated_total 5\n"
        "warp_engine_gdn_snapshots_restored_total 4\n"
        "warp_engine_gdn_snapshots_live 4\n"
        "warp_engine_gdn_snapshots_evicted_total 1\n"
        "warp_engine_gdn_snapshots_pinned_bytes 263454720\n"
        f'warp_model_vram_gdn_bytes{{model="{QWEN4_35B_MODEL_ID}"}} 335544320\n'
        f'warp_model_host_ple_bytes{{model="{QWEN4_35B_MODEL_ID}"}} 11703119872\n',
        model_id=QWEN4_35B_MODEL_ID,
    )
    gdn_delta = compute_gdn_cache_metrics_delta(snap_before, snap_after)
    merged = merge_gdn_cache_extras(None, gdn_delta)
    assert merged["gdn_snapshots_evacuated"] == 3
    assert merged["gdn_snapshots_restored"] == 3
    assert merged["gdn_snapshots_live"] == 4
    assert merged["gdn_snapshots_evicted"] == 1
    assert merged["gdn_snapshots_pinned_bytes"] == 263454720
    assert merged["vram_gdn_mib"] == pytest.approx(320.0)
    assert merged["host_ple_mib"] == pytest.approx(11703119872 / (1024.0**2))


def test_bench_serve_qwen4_all_l3_cases_and_gdn_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench_serve, "_QWEN4_COEXIST_PROBE_INTERVAL_S", 0.01)

    async def run_all() -> tuple[dict[str, Any], _MockSseServer]:
        server = _MockSseServer(
            chunked=True,
            delay_per_token_s=0.04,
            embed_delay_s=0.0,
            model_ids=[QWEN4_35B_MODEL_ID, EMBEDDING_GEMMA2_MODEL_ID],
            expose_phase16_metrics=True,
            moe_gpu_us_per_req=1200,
            moe_cpu_us_per_req=400,
            moe_cold_per_req=3,
            vram_moe_bytes=8 * 1024 * 1024 * 1024,
            moe_hot_experts=100,
            moe_total_experts=256,
            expose_vision_metrics=True,
            model_has_vision=1,
            vision_encode_us_per_req=25000,
            encoder_borrow_per_req=1,
            encoder_borrow_us_per_req=800,
            vram_vision_bytes=893_142_496,
            expose_pipe_b_metrics=True,
            pipe_a_preempt_yields_per_embed=2,
            green_ctx_active=0,
            expose_gdn_cache_metrics=True,
            gdn_evacuated_per_req=1,
            gdn_restored_per_req=1,
            gdn_evicted_per_req=0,
            gdn_live=2,
            gdn_pinned_bytes=131_727_360,
            vram_gdn_bytes=335_544_320,
            host_ple_bytes=11_703_119_872,
        )
        url = await server.start()
        try:
            config = ServeBenchConfig(
                url=url,
                model_id=QWEN4_35B_MODEL_ID,
                coexist_model_id=EMBEDDING_GEMMA2_MODEL_ID,
                warmup=0,
                passes=2,
                max_tokens=8,
                no_probe=True,
                no_nvml=True,
            )
            doc, _ = await run_l3_bench_async(config)
            return doc, server
        finally:
            await server.stop()

    doc, server = asyncio.run(run_all())
    assert is_schema_v1(doc)
    assert doc["model_id"] == QWEN4_35B_MODEL_ID
    assert [c["id"] for c in doc["cases"]] == [
        "l3_qwen4_ttft_p50_ms",
        "l3_qwen4_tg_b1_tok_s",
        "l3_qwen4_prefix_cached_ttft_ms",
        "l3_qwen4_tools_xml_sse_ms",
        "l3_qwen4_vision_4096_ttft_ms",
        "l3_coexist_qwen4_65k_vit_embgemma2_ms",
    ]
    by_id = {c["id"]: c for c in doc["cases"]}

    # Verify all 5 GDN/PLE Prefix Cache metrics are captured on every Qwen4 L3 case.
    for case in doc["cases"]:
        extras = case["extras"]
        for key in (
            "gdn_snapshots_evacuated",
            "gdn_snapshots_restored",
            "gdn_snapshots_live",
            "gdn_snapshots_evicted",
            "gdn_snapshots_pinned_bytes",
        ):
            assert key in extras
        assert extras["gdn_snapshots_live"] == 2
        assert extras["gdn_snapshots_pinned_bytes"] == 131_727_360

    assert by_id["l3_qwen4_prefix_cached_ttft_ms"]["extras"]["gdn_snapshots_restored"] == 2
    assert by_id["l3_qwen4_vision_4096_ttft_ms"]["extras"]["patches"] == 4096

    coexist = by_id["l3_coexist_qwen4_65k_vit_embgemma2_ms"]
    assert coexist["sla_limit"] == 2.5
    assert coexist["extras"]["patches"] == 65536
    assert coexist["extras"]["image_size"] == 4096
    assert coexist["extras"]["pipe_a_preempt_yields"] == 4
    assert coexist["extras"]["embed_graph_launches"] == 2
    assert coexist["extras"]["qwen4_vit_overlapping_probes"] == 2
    assert coexist["extras"]["qwen4_vit_vision_images"] == 1

    # Inspect decoded PNG IHDR dimensions sent for vision_4096 (1024x1024) and 65K coexist (4096x4096).
    image_dims: set[tuple[int, int]] = set()
    for req in server.requests_received:
        content = req["messages"][0]["content"]
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") == "image_url":
                b64 = part["image_url"]["url"].split(",", 1)[1]
                raw_png = base64.b64decode(b64)
                w, h = struct.unpack(">II", raw_png[16:24])
                image_dims.add((w, h))
    assert image_dims == {(1024, 1024), (4096, 4096)}
    assert all(r["model"] == EMBEDDING_GEMMA2_MODEL_ID for r in server.embed_requests_received)

    # Normalize nondeterministic mock HTTP wall-clock latency before self-comparing so busy
    # CI runners never flake on the 2.5 ms real-hardware SLA gate.
    assert coexist["p95"] > 0.0
    deterministic_doc = copy.deepcopy(doc)
    for case in deterministic_doc["cases"]:
        if case["id"] == "l3_coexist_qwen4_65k_vit_embgemma2_ms":
            case["p50"] = 1.0
            case["p95"] = 1.5
    report, violations = compare_runs(deterministic_doc, copy.deepcopy(deterministic_doc))
    assert not violations
    assert "Result: PASS (6 case(s))" in report


def test_bench_serve_qwen4_overhead_gate_and_fallback_mbu() -> None:
    # 1. Overhead gate enforces L3_DECODE_OVERHEAD_LIMIT_PCT (< 2.0%) on l3_qwen4_tg_b1_tok_s
    #    and l3_qwen4_tg_b1_dflash2_tok_s (aliased to l2_tg256_b1_code_dflash2_tok_s).
    l2_doc = {
        "cases": [
            {
                "id": "l2_tg128_b1_prose_tok_s",
                "metric": "decode_throughput",
                "unit": "tok/s",
                "direction": "higher_is_better",
                "p50": 100.0,
            },
            {
                "id": "l2_tg256_b1_code_dflash2_tok_s",
                "metric": "decode_throughput",
                "unit": "tok/s",
                "direction": "higher_is_better",
                "p50": 260.0,
            },
            {
                "id": "l2_pp4096_cached_ttft_ms",
                "metric": "ttft_cached",
                "unit": "ms",
                "direction": "lower_is_better",
                "p50": 45.0,
            },
        ]
    }
    good_l3 = {
        "cases": [
            {
                "id": "l3_qwen4_tg_b1_tok_s",
                "metric": "decode_throughput",
                "unit": "tok/s",
                "direction": "higher_is_better",
                "p50": 98.5,
            },
            {
                "id": "l3_qwen4_tg_b1_dflash2_tok_s",
                "metric": "decode_throughput",
                "unit": "tok/s",
                "direction": "higher_is_better",
                "p50": 256.0,
            },
            {
                "id": "l3_qwen4_prefix_cached_ttft_ms",
                "metric": "ttft_cached",
                "unit": "ms",
                "direction": "lower_is_better",
                "p50": 46.0,
            },
        ]
    }
    ok_md, ok_violations = render_l3_vs_l2_overhead(l2_doc, good_l3)
    assert not ok_violations
    assert "l3_qwen4_tg_b1_tok_s" in ok_md
    assert "l3_qwen4_tg_b1_dflash2_tok_s" in ok_md
    assert "| PASS |" in ok_md

    bad_l3 = {
        "cases": [
            {
                "id": "l3_qwen4_tg_b1_tok_s",
                "metric": "decode_throughput",
                "unit": "tok/s",
                "direction": "higher_is_better",
                "p50": 97.5,
            },
            {
                "id": "l3_qwen4_tg_b1_dflash2_tok_s",
                "metric": "decode_throughput",
                "unit": "tok/s",
                "direction": "higher_is_better",
                "p50": 250.0,
            },
        ]
    }
    bad_md, bad_violations = render_l3_vs_l2_overhead(l2_doc, bad_l3)
    assert len(bad_violations) == 2
    assert any("l3_qwen4_tg_b1_tok_s" in v for v in bad_violations)
    assert any("l3_qwen4_tg_b1_dflash2_tok_s" in v for v in bad_violations)
    assert "| FAIL |" in bad_md

    # 2. Fallback MBU uses QWEN4_35B_ACTIVE_WEIGHT_BYTES and QSA indexer_budget=2048 + compressed indexer K.
    ctx_qwen4 = _make_mbu_test_ctx(model_id=QWEN4_35B_MODEL_ID, gddr7_bw_gbs=448.0)
    assert _resolve_active_weight_bytes(ctx_qwen4, "") == QWEN4_35B_ACTIVE_WEIGHT_BYTES

    short_ctx = 512
    assert _resolve_kv_bytes_per_seq(QWEN4_35B_MODEL_ID, short_ctx) == (
        short_ctx * QWEN4_35B_QSA_KV_BYTES_PER_TOKEN + short_ctx * QWEN4_35B_QSA_INDEXER_K_BYTES_PER_TOKEN
    )
    long_ctx = 32_768
    assert _resolve_kv_bytes_per_seq(QWEN4_35B_MODEL_ID, long_ctx) == (
        QWEN4_35B_QSA_INDEXER_BUDGET * QWEN4_35B_QSA_KV_BYTES_PER_TOKEN
        + long_ctx * QWEN4_35B_QSA_INDEXER_K_BYTES_PER_TOKEN
    )

    mbu = _resolve_case_mbu(
        ctx_qwen4,
        _MbuQuery(l2_case_id="l2_tg512_b1_tok_s", tok_s_p50=110.0, batch_size=1, prompt_tokens=128, gen_tokens=128),
        "",
    )
    assert mbu is not None
    expected_bytes = QWEN4_35B_ACTIVE_WEIGHT_BYTES + _resolve_kv_bytes_per_seq(QWEN4_35B_MODEL_ID, 192)
    assert mbu == pytest.approx(((110.0 * expected_bytes) / (448.0 * 1e9)) * 100.0)


def test_bench_serve_qwen4_coexist_65k_vit_diagnostic_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench_serve, "_QWEN4_COEXIST_ENTRY_TIMEOUT_S", 0.02)
    monkeypatch.setattr(bench_serve, "_QWEN4_COEXIST_ENTRY_POLL_S", 0.005)
    monkeypatch.setattr(bench_serve, "_QWEN4_COEXIST_PROBE_INTERVAL_S", 0.005)

    def run_coexist(server: _MockSseServer, *, passes: int = 2) -> dict[str, Any]:
        async def _run() -> dict[str, Any]:
            url = await server.start()
            try:
                config = ServeBenchConfig(
                    url=url,
                    model_id=QWEN4_35B_MODEL_ID,
                    coexist_model_id=EMBEDDING_GEMMA2_MODEL_ID,
                    cases=("coexist_qwen4_65k_vit_embgemma2",),
                    warmup=0,
                    passes=passes,
                    max_tokens=8,
                    no_probe=True,
                    no_nvml=True,
                )
                doc, _ = await run_l3_bench_async(config)
                return doc
            finally:
                await server.stop()

        return asyncio.run(_run())

    # 1. Green Contexts active (green_ctx_active=1): waits entry timeout and succeeds with 0 preemption yields.
    green_server = _MockSseServer(
        chunked=True,
        delay_per_token_s=0.04,
        embed_delay_s=0.0,
        model_ids=[QWEN4_35B_MODEL_ID, EMBEDDING_GEMMA2_MODEL_ID],
        expose_vision_metrics=True,
        model_has_vision=1,
        expose_pipe_b_metrics=True,
        pipe_a_preempt_yields_per_embed=0,
        green_ctx_active=1,
        expose_gdn_cache_metrics=True,
    )
    green_doc = run_coexist(green_server, passes=5)
    coexist_case = green_doc["cases"][0]
    assert coexist_case["extras"]["qwen4_vit_overlapping_probes"] >= 1
    assert coexist_case["extras"]["qwen4_vit_vision_images"] == 1
    assert coexist_case["extras"]["green_ctx_active"] == 1

    # 2. Negative red controls:
    # (a) Background QwenViT HTTP 500 error fails loudly.
    err_server = _MockSseServer(
        chunked=True,
        chat_status_code=500,
        embed_delay_s=0.0,
        model_ids=[QWEN4_35B_MODEL_ID, EMBEDDING_GEMMA2_MODEL_ID],
        expose_vision_metrics=True,
        model_has_vision=1,
        expose_pipe_b_metrics=True,
    )
    with pytest.raises(sse_client.HttpStatusError):
        run_coexist(err_server)

    # (b) QwenViT completes instantly before any measured probe overlaps -> fails loudly.
    instant_server = _MockSseServer(
        chunked=False,
        delay_per_token_s=0.0,
        embed_delay_s=0.005,
        model_ids=[QWEN4_35B_MODEL_ID, EMBEDDING_GEMMA2_MODEL_ID],
        expose_vision_metrics=True,
        model_has_vision=1,
        expose_pipe_b_metrics=True,
        pipe_a_preempt_yields_per_embed=1,
    )
    with pytest.raises(RuntimeError, match="zero /v1/embeddings probes overlapped"):
        run_coexist(instant_server)

    # (c) warp_engine_vision_images_total does not increment -> fails loudly.
    no_vision_server = _MockSseServer(
        chunked=True,
        delay_per_token_s=0.04,
        embed_delay_s=0.0,
        model_ids=[QWEN4_35B_MODEL_ID, EMBEDDING_GEMMA2_MODEL_ID],
        expose_vision_metrics=True,
        model_has_vision=1,
        vision_images_per_req=0,
        expose_pipe_b_metrics=True,
        pipe_a_preempt_yields_per_embed=1,
    )
    with pytest.raises(RuntimeError, match="warp_engine_vision_images_total did not increment"):
        run_coexist(no_vision_server)

    # (d) Cooperative preemption mode (green_ctx_active=0) with zero yields -> fails loudly.
    no_yield_server = _MockSseServer(
        chunked=True,
        delay_per_token_s=0.04,
        embed_delay_s=0.0,
        model_ids=[QWEN4_35B_MODEL_ID, EMBEDDING_GEMMA2_MODEL_ID],
        expose_vision_metrics=True,
        model_has_vision=1,
        expose_pipe_b_metrics=True,
        pipe_a_preempt_yields_per_embed=0,
        green_ctx_active=0,
    )
    with pytest.raises(RuntimeError, match="zero Pipeline A preemption yields"):
        run_coexist(no_yield_server)


def test_bench_serve_qwen4_dflash2_case_selection_and_flags(tmp_path: Path) -> None:
    qwen_file = tmp_path / "qwen4.warp"
    warp_bin = tmp_path / "warp"
    parsed = bench_serve.build_parser().parse_args(
        [
            "--url",
            "http://127.0.0.1:8080",
            "--model",
            QWEN4_35B_MODEL_ID,
            "--include-dflash2",
        ]
    )
    assert parsed.include_dflash2 is True

    # Phase 22 default remains unchanged when include_dflash2 is False.
    assert default_l3_cases(QWEN4_35B_MODEL_ID, include_vision=False) == (
        "ttft",
        "tg_b1",
        "prefix_cached",
        "tools_xml_sse",
    )
    assert default_l3_cases(QWEN4_35B_MODEL_ID, include_vision=False, include_dflash2=True) == (
        "ttft",
        "tg_b1",
        "prefix_cached",
        "tools_xml_sse",
        "tg_b1_dflash2",
        "tools_xml_sse_dflash2",
    )
    assert default_l3_cases(
        QWEN4_35B_MODEL_ID,
        has_extra_models=True,
        include_vision=True,
        include_dflash2=True,
    ) == (
        "ttft",
        "tg_b1",
        "prefix_cached",
        "tools_xml_sse",
        "tg_b1_dflash2",
        "tools_xml_sse_dflash2",
        "vision_4096",
        "coexist_qwen4_65k_vit_embgemma2",
        "coexist_dflash2_embgemma2",
    )
    assert "tg_b1_dflash2" in default_l3_cases(QWEN4_35B_MODEL_ID, speculative="enabled", include_vision=False)
    assert parse_l3_case_filter("coexist_dflash2_embgemma2,tg_b1_dflash2", model_id=QWEN4_35B_MODEL_ID) == (
        "tg_b1_dflash2",
        "coexist_dflash2_embgemma2",
    )
    with pytest.raises(ValueError, match="requires --extra-model-path"):
        _validate_serve_flags(
            ServeBenchConfig(
                warp_bin=warp_bin,
                model_path=qwen_file,
                cases=("coexist_dflash2_embgemma2",),
            )
        )


def _write_minimal_warp(
    path: Path,
    meta_payload: bytes,
    *,
    extra_sections: Sequence[tuple[str, bytes]] = (),
) -> Path:
    sections: list[tuple[str, bytes]] = [("meta", meta_payload), *extra_sections]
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


async def _run_qwen4_dflash2_mock_suite(
    *,
    model_path: Path | None = None,
    include_dflash2: bool | None = None,
    server_args: tuple[str, ...] = (),
    l2_baseline_path: Path | None = None,
) -> tuple[dict[str, Any], _MockSseServer]:
    server = _MockSseServer(
        chunked=True,
        delay_per_token_s=0.002,
        embed_delay_s=0.0,
        model_ids=[QWEN4_35B_MODEL_ID, EMBEDDING_GEMMA2_MODEL_ID],
        expose_phase16_metrics=True,
        spec_draft_per_req=28,
        spec_accepted_per_req=14,
        spec_verify_per_req=4,
        spec_suffix_per_req=1,
        spec_drafter_us_per_req=2800,
        moe_gpu_us_per_req=1200,
        moe_cpu_us_per_req=400,
        moe_cold_per_req=2,
        vram_moe_bytes=8 * 1024 * 1024 * 1024,
        moe_hot_experts=5500,
        moe_total_experts=10240,
        expose_vision_metrics=True,
        model_has_vision=0,
        expose_pipe_b_metrics=True,
        pipe_a_preempt_yields_per_embed=2,
        green_ctx_active=0,
        expose_gdn_cache_metrics=True,
        gdn_evacuated_per_req=1,
        gdn_live=2,
        gdn_pinned_bytes=131_727_360,
        vram_gdn_bytes=335_544_320,
        host_ple_bytes=85_000_000,
    )
    url = await server.start()
    try:
        config = ServeBenchConfig(
            url=url,
            model_path=model_path,
            model_id=QWEN4_35B_MODEL_ID,
            coexist_model_id=EMBEDDING_GEMMA2_MODEL_ID,
            include_dflash2=include_dflash2,
            server_args=server_args,
            l2_baseline_path=l2_baseline_path,
            warmup=0,
            passes=2,
            max_tokens=8,
            no_probe=True,
            no_nvml=True,
        )
        doc, _ = await run_l3_bench_async(config)
        return doc, server
    finally:
        await server.stop()


def test_bench_serve_qwen4_dflash2_l3_cases_and_mbu(tmp_path: Path) -> None:
    qwen4_with_dflash2 = _write_minimal_warp(
        tmp_path / "qwen4_dflash2.warp",
        b'{"model_id":"qwen4:35b-a3b"}',
        extra_sections=[("drafter/dflash2", b"dflash2")],
    )
    l2_baseline_file = tmp_path / "l2_qwen4.json"
    l2_baseline_file.write_text(
        json.dumps(
            {
                "prober_roofline": {"gddr7_bw_gbs": 422.8},
                "cases": [
                    {"id": "l2_tg512_b1_tok_s", "p50": 80.0, "mbu_pct": 55.0},
                    {"id": "l2_tg256_b1_code_tok_s", "p50": 75.0, "mbu_pct": 52.0},
                ],
            }
        ),
        encoding="utf-8",
    )

    doc, server = asyncio.run(
        _run_qwen4_dflash2_mock_suite(model_path=qwen4_with_dflash2, l2_baseline_path=l2_baseline_file)
    )
    assert is_schema_v1(doc)
    by_id = {c["id"]: c for c in doc["cases"]}
    assert "l3_qwen4_tg_b1_dflash2_tok_s" in by_id
    assert "l3_qwen4_tools_xml_sse_dflash2_ms" in by_id
    assert "l3_coexist_dflash2_embgemma2_ms" in by_id

    # Verify tg_b1 divides tok/s by tau=4.5 when DFlash 2 is active so MBU% reflects physical forward steps.
    tg_b1 = by_id["l3_qwen4_tg_b1_tok_s"]
    assert tg_b1["mbu_pct"] == pytest.approx(55.0 * ((tg_b1["p50"] / 4.5) / 80.0))

    tg_df2 = by_id["l3_qwen4_tg_b1_dflash2_tok_s"]
    assert tg_df2["unit"] == "tok/s"
    assert tg_df2["direction"] == "higher_is_better"
    assert tg_df2["p50"] > 0.0
    assert tg_df2["extras"]["itl_p50_ms"] > 0.0
    assert tg_df2["extras"]["itl_p95_ms"] >= tg_df2["extras"]["itl_p50_ms"]
    assert tg_df2["extras"]["spec_mean_accepted"] == pytest.approx(4.5)
    assert tg_df2["extras"]["tokens_per_verify_step"] == pytest.approx(4.5)
    assert tg_df2["extras"]["spec_accept_rate"] == pytest.approx(0.5)
    assert tg_df2["extras"]["drafter_ms_per_step"] == pytest.approx(0.7)
    assert "speedup_vs_tg_b1" not in tg_df2["extras"]
    assert tg_df2["extras"]["speedup_vs_l2_off"] == pytest.approx(tg_df2["p50"] / 75.0)

    # Verify tg_b1_dflash2 sent realistic code prompts matching l2_tg256_b1_code_dflash2_tok_s.
    all_prompts = [str(r["messages"][0]["content"]) for r in server.requests_received]
    assert any("Engineering task #" in p and "```" in p for p in all_prompts)

    tools_df2 = by_id["l3_qwen4_tools_xml_sse_dflash2_ms"]
    assert tools_df2["unit"] == "ms"
    assert tools_df2["extras"]["decode_tok_s_p50"] > 0.0
    assert tools_df2["extras"]["tool_calls_count"] == 2
    assert tools_df2["extras"]["spec_mean_accepted"] == pytest.approx(4.5)

    coexist_df2 = by_id["l3_coexist_dflash2_embgemma2_ms"]
    assert coexist_df2["sla_limit"] == 2.5
    assert coexist_df2["extras"]["http_503_count"] == 0
    assert coexist_df2["extras"]["pipe_a_decode_tok_s"] > 0.0
    assert coexist_df2["extras"]["pipe_a_idle_decode_tok_s"] > 0.0
    assert coexist_df2["extras"]["decode_retention_pct"] > 0.0
    assert coexist_df2["extras"]["pipe_a_preempt_yields"] == 4
    assert coexist_df2["extras"]["spec_mean_accepted"] == pytest.approx(4.5)


def test_bench_serve_qwen4_dflash2_auto_detection_and_suppression(tmp_path: Path) -> None:
    qwen4_with_dflash2 = _write_minimal_warp(
        tmp_path / "qwen4_dflash2.warp",
        b'{"model_id":"qwen4:35b-a3b"}',
        extra_sections=[("drafter/dflash2", b"dflash2")],
    )
    qwen4_without_dflash2 = _write_minimal_warp(
        tmp_path / "qwen4_base.warp",
        b'{"model_id":"qwen4:35b-a3b"}',
    )

    # 1. Without --l2-baseline, speedup_vs_l2_off is cleanly omitted; --include-dflash2 enables cases on external URL.
    explicit_doc, _ = asyncio.run(_run_qwen4_dflash2_mock_suite(model_path=None, include_dflash2=True))
    explicit_by_id = {c["id"]: c for c in explicit_doc["cases"]}
    assert "l3_qwen4_tg_b1_dflash2_tok_s" in explicit_by_id
    assert "speedup_vs_l2_off" not in explicit_by_id["l3_qwen4_tg_b1_dflash2_tok_s"]["extras"]

    # 2. External --url without --model-path and without --include-dflash2 omits DFlash 2 cases.
    no_path_doc, _ = asyncio.run(_run_qwen4_dflash2_mock_suite(model_path=None, include_dflash2=None))
    assert "l3_qwen4_tg_b1_dflash2_tok_s" not in {c["id"] for c in no_path_doc["cases"]}

    # 3. .warp without drafter/dflash2 omits DFlash 2 cases.
    no_section_doc, _ = asyncio.run(_run_qwen4_dflash2_mock_suite(model_path=qwen4_without_dflash2))
    assert "l3_qwen4_tg_b1_dflash2_tok_s" not in {c["id"] for c in no_section_doc["cases"]}

    # 4. Disabling DFlash 2 via server_args (disabled or suffix_only) suppresses DFlash 2 cases even with section.
    for args in (("--speculative", "disabled"), ("--speculative", "suffix_only"), ("--speculative=suffix_only",)):
        disabled_doc, _ = asyncio.run(_run_qwen4_dflash2_mock_suite(model_path=qwen4_with_dflash2, server_args=args))
        disabled_ids = {c["id"] for c in disabled_doc["cases"]}
        assert "l3_qwen4_tg_b1_dflash2_tok_s" not in disabled_ids
        assert "l3_qwen4_tools_xml_sse_dflash2_ms" not in disabled_ids
        assert "l3_coexist_dflash2_embgemma2_ms" not in disabled_ids


def test_bench_serve_qwen4_dflash2_negative_red_controls() -> None:
    def run_case(server: _MockSseServer, case_name: str) -> dict[str, Any]:
        async def _run() -> dict[str, Any]:
            url = await server.start()
            try:
                config = ServeBenchConfig(
                    url=url,
                    model_id=QWEN4_35B_MODEL_ID,
                    coexist_model_id=EMBEDDING_GEMMA2_MODEL_ID,
                    cases=(case_name,),
                    warmup=0,
                    passes=1,
                    max_tokens=6,
                    no_probe=True,
                    no_nvml=True,
                )
                doc, _ = await run_l3_bench_async(config)
                return doc
            finally:
                await server.stop()

        return asyncio.run(_run())

    # 1. Raw XML <tool_call> leaked into delta.content -> fails loudly.
    xml_leak_server = _MockSseServer(
        model_ids=[QWEN4_35B_MODEL_ID],
        leak_raw_xml_in_tools=True,
    )
    with pytest.raises(RuntimeError, match=r"raw XML marker '<tool_call' leaked into SSE delta\.content"):
        run_case(xml_leak_server, "tools_xml_sse_dflash2")

    # 2. Wrong finish_reason (stop instead of tool_calls) -> fails loudly.
    bad_finish_server = _MockSseServer(
        model_ids=[QWEN4_35B_MODEL_ID],
        tools_finish_reason_override="stop",
    )
    with pytest.raises(RuntimeError, match="expected finish_reason='tool_calls', got 'stop'"):
        run_case(bad_finish_server, "tools_xml_sse_dflash2")

    # 3. Missing tool_calls deltas -> fails loudly.
    no_tools_server = _MockSseServer(
        model_ids=[QWEN4_35B_MODEL_ID],
        tools_suppress_tool_calls=True,
    )
    with pytest.raises(RuntimeError, match="zero OpenAI SSE tool_calls deltas"):
        run_case(no_tools_server, "tools_xml_sse_dflash2")

    # 4. Coexist HTTP 503 on /v1/embeddings -> fails loudly.
    busy_503_server = _MockSseServer(
        delay_per_token_s=0.005,
        embed_status_code=503,
        model_ids=[QWEN4_35B_MODEL_ID, EMBEDDING_GEMMA2_MODEL_ID],
    )
    with pytest.raises(RuntimeError, match="received HTTP 503 on /v1/embeddings"):
        run_case(busy_503_server, "coexist_dflash2_embgemma2")

    # 5. Inactive speculative decoding (spec_verify_steps == 0) fails loudly on all 3 DFlash 2 cases.
    for case_name in ("tg_b1_dflash2", "tools_xml_sse_dflash2", "coexist_dflash2_embgemma2"):
        inactive_spec_server = _MockSseServer(
            delay_per_token_s=0.002,
            embed_delay_s=0.0,
            model_ids=[QWEN4_35B_MODEL_ID, EMBEDDING_GEMMA2_MODEL_ID],
            expose_phase16_metrics=True,
            spec_draft_per_req=0,
            spec_verify_per_req=0,
            expose_pipe_b_metrics=True,
            pipe_a_preempt_yields_per_embed=2,
        )
        with pytest.raises(RuntimeError, match="speculative decoding was inactive"):
            run_case(inactive_spec_server, case_name)

    # 6. Coexist with green_ctx_active == 0 and pipe_a_preempt_yields == 0 fails loudly.
    no_overlap_server = _MockSseServer(
        delay_per_token_s=0.002,
        embed_delay_s=0.0,
        model_ids=[QWEN4_35B_MODEL_ID, EMBEDDING_GEMMA2_MODEL_ID],
        expose_phase16_metrics=True,
        spec_draft_per_req=28,
        spec_accepted_per_req=14,
        spec_verify_per_req=4,
        expose_pipe_b_metrics=True,
        pipe_a_preempt_yields_per_embed=0,
        green_ctx_active=0,
    )
    with pytest.raises(RuntimeError, match="zero Pipeline A preemption yields"):
        run_case(no_overlap_server, "coexist_dflash2_embgemma2")

    # 7. Coexist with green_ctx_active == 1 and 0 preemption yields passes cleanly.
    green_ctx_server = _MockSseServer(
        delay_per_token_s=0.002,
        embed_delay_s=0.0,
        model_ids=[QWEN4_35B_MODEL_ID, EMBEDDING_GEMMA2_MODEL_ID],
        expose_phase16_metrics=True,
        spec_draft_per_req=28,
        spec_accepted_per_req=14,
        spec_verify_per_req=4,
        expose_pipe_b_metrics=True,
        pipe_a_preempt_yields_per_embed=0,
        green_ctx_active=1,
    )
    green_doc = run_case(green_ctx_server, "coexist_dflash2_embgemma2")
    assert green_doc["cases"][0]["extras"]["green_ctx_active"] == 1


def test_coexist_dflash2_embgemma2_warms_pipe_a_and_keeps_payloads_consistent() -> None:
    async def run_with_warmup() -> tuple[dict[str, Any], _MockSseServer]:
        server = _MockSseServer(
            chunked=True,
            delay_per_token_s=0.002,
            embed_delay_s=0.0,
            model_ids=[QWEN4_35B_MODEL_ID, EMBEDDING_GEMMA2_MODEL_ID],
            expose_phase16_metrics=True,
            spec_draft_per_req=28,
            spec_accepted_per_req=14,
            spec_verify_per_req=4,
            expose_pipe_b_metrics=True,
            pipe_a_preempt_yields_per_embed=2,
            green_ctx_active=0,
        )
        url = await server.start()
        try:
            config = ServeBenchConfig(
                url=url,
                model_id=QWEN4_35B_MODEL_ID,
                coexist_model_id=EMBEDDING_GEMMA2_MODEL_ID,
                cases=("coexist_dflash2_embgemma2",),
                warmup=1,
                passes=2,
                max_tokens=6,
                no_probe=True,
                no_nvml=True,
            )
            doc, _ = await run_l3_bench_async(config)
            return doc, server
        finally:
            await server.stop()

    doc, server = asyncio.run(run_with_warmup())
    assert doc["cases"][0]["id"] == "l3_coexist_dflash2_embgemma2_ms"
    # Warmup (1) + measured probes (2) = 3 embedding requests.
    assert len(server.embed_requests_received) == 3
    # At least 1 Pipeline A warmup + 2 idle + 1 saturation chat requests, all with consistent kwargs.
    assert len(server.requests_received) >= 4
    assert all(req.get("chat_template_kwargs") == {"enable_thinking": False} for req in server.requests_received)
