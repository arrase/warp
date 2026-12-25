"""Zero-bloat asyncio HTTP/1.1 keep-alive SSE client with TCP_NODELAY and deferred JSON parsing."""

from __future__ import annotations

import asyncio
import json
import socket
import time
from collections import deque
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

_STREAM_READER_LIMIT = 4 * 1024 * 1024
_DEFAULT_HTTP_PORT = 80
_DEFAULT_HTTPS_PORT = 443
_HTTP_OK_MIN = 200
_HTTP_OK_MAX = 299
_HTTP_STATUS_MIN_PARTS = 2
_SSE_DATA_PREFIX = b"data:"
_SSE_DONE_BYTES = b"[DONE]"
_SSE_READ_CHUNK_SIZE = 65536


class HttpStatusError(RuntimeError):
    """Raised when an HTTP endpoint returns a non-2xx status code."""

    def __init__(self, status_code: int, body: str) -> None:
        self.status_code = status_code
        self.body = body
        preview = body.strip()[:300]
        super().__init__(f"HTTP {status_code}: {preview}" if preview else f"HTTP {status_code}")


@dataclass(frozen=True)
class StreamMetrics:
    ttft_ms: float
    e2e_ms: float
    itl_ms_list: list[float]
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    emitted_deltas: int
    finish_reason: str | None
    content_text: str
    tool_calls_count: int
    status_code: int
    first_token_ns: int = 0
    last_token_ns: int = 0
    token_ts_ns: tuple[int, ...] = ()


@dataclass(frozen=True)
class HttpResponse:
    status_code: int
    headers: dict[str, str]
    body: bytes


@dataclass
class _HttpConnection:
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter

    def is_usable(self) -> bool:
        return not self.writer.is_closing() and not self.reader.at_eof()

    async def close(self) -> None:
        if not self.writer.is_closing():
            self.writer.close()
        try:
            await self.writer.wait_closed()
        except OSError:
            return


def _parse_base_url(base_url: str) -> tuple[str, str, int, str, str]:
    parsed = urlsplit(base_url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme {parsed.scheme!r} in {base_url!r}")
    if not parsed.hostname:
        raise ValueError(f"missing host in URL {base_url!r}")
    default_port = _DEFAULT_HTTPS_PORT if scheme == "https" else _DEFAULT_HTTP_PORT
    port = parsed.port if parsed.port is not None else default_port
    host_header = parsed.hostname if parsed.port is None else f"{parsed.hostname}:{port}"
    if ":" in parsed.hostname and not host_header.startswith("["):
        host_header = f"[{parsed.hostname}]" if parsed.port is None else f"[{parsed.hostname}]:{port}"
    base_path = parsed.path.rstrip("/")
    return scheme, parsed.hostname, port, host_header, base_path


def _join_path(base_path: str, path: str) -> str:
    if not path.startswith("/"):
        path = f"/{path}"
    return f"{base_path}{path}" if base_path else path


async def _read_status_line(reader: asyncio.StreamReader) -> int:
    status_line = await reader.readline()
    if not status_line:
        raise ConnectionError("server closed connection before sending HTTP status line")
    parts = status_line.decode("latin-1").strip().split(" ", 2)
    if len(parts) < _HTTP_STATUS_MIN_PARTS or not parts[0].startswith("HTTP/"):
        raise ConnectionError(f"malformed HTTP status line: {status_line!r}")
    return int(parts[1])


async def _read_header_lines(reader: asyncio.StreamReader) -> dict[str, str]:
    headers: dict[str, str] = {}
    while True:
        line = await reader.readline()
        if not line:
            raise ConnectionError("server closed connection while reading HTTP headers")
        if line in (b"\r\n", b"\n"):
            break
        decoded = line.decode("latin-1")
        if ":" in decoded:
            key, value = decoded.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    return headers


async def _consume_chunk_crlf(reader: asyncio.StreamReader) -> None:
    if await reader.readexactly(2) != b"\r\n":
        raise ConnectionError("malformed chunk terminator (expected CRLF)")


async def _consume_chunked_trailers(reader: asyncio.StreamReader) -> None:
    while True:
        trailer = await reader.readline()
        if not trailer:
            raise ConnectionError("unexpected EOF reading chunked trailers")
        if trailer in (b"\r\n", b"\n"):
            return


async def _read_chunked_body(reader: asyncio.StreamReader) -> bytes:
    out = bytearray()
    while True:
        size_line = await reader.readline()
        if not size_line:
            raise ConnectionError("unexpected EOF reading chunk size")
        size_token = size_line.split(b";", 1)[0].strip()
        chunk_size = int(size_token, 16)
        if chunk_size == 0:
            await _consume_chunked_trailers(reader)
            return bytes(out)
        out.extend(await reader.readexactly(chunk_size))
        await _consume_chunk_crlf(reader)


async def _read_fixed_or_eof_body(reader: asyncio.StreamReader, headers: dict[str, str]) -> bytes:
    if "chunked" in headers.get("transfer-encoding", "").lower():
        return await _read_chunked_body(reader)
    content_length = headers.get("content-length")
    if content_length is not None:
        return await reader.readexactly(int(content_length))
    return await reader.read()


def _extract_sse_data_payload(line: bytes) -> bytes | None:
    stripped = line.rstrip(b"\r\n")
    if not stripped.startswith(_SSE_DATA_PREFIX):
        return None
    payload = stripped[len(_SSE_DATA_PREFIX) :]
    if payload.startswith(b" "):
        payload = payload[1:]
    return payload


def _drain_complete_lines(buf: bytearray, ts_ns: int, raw_frames: list[tuple[int, bytes]]) -> None:
    start = 0
    while True:
        nl = buf.find(b"\n", start)
        if nl == -1:
            break
        payload = _extract_sse_data_payload(bytes(buf[start : nl + 1]))
        if payload is not None:
            raw_frames.append((ts_ns, payload))
        start = nl + 1
    if start > 0:
        del buf[:start]


async def _read_sse_chunked(
    reader: asyncio.StreamReader,
    *,
    first_token_event: asyncio.Event | None = None,
) -> list[tuple[int, bytes]]:
    raw_frames: list[tuple[int, bytes]] = []
    buf = bytearray()
    while True:
        size_line = await reader.readline()
        if not size_line:
            raise ConnectionError("unexpected EOF reading SSE chunk size")
        chunk_size = int(size_line.split(b";", 1)[0].strip(), 16)
        if chunk_size == 0:
            await _consume_chunked_trailers(reader)
            break
        chunk = await reader.readexactly(chunk_size)
        ts_ns = time.perf_counter_ns()
        if first_token_event is not None and not first_token_event.is_set():
            first_token_event.set()
        await _consume_chunk_crlf(reader)
        buf.extend(chunk)
        _drain_complete_lines(buf, ts_ns, raw_frames)
    if buf:
        payload = _extract_sse_data_payload(bytes(buf))
        if payload is not None:
            raw_frames.append((time.perf_counter_ns(), payload))
    return raw_frames


async def _read_sse_content_length(
    reader: asyncio.StreamReader,
    length: int,
    *,
    first_token_event: asyncio.Event | None = None,
) -> list[tuple[int, bytes]]:
    raw_frames: list[tuple[int, bytes]] = []
    remaining = length
    buf = bytearray()
    last_ts_ns = time.perf_counter_ns()
    while remaining > 0:
        chunk = await reader.read(min(remaining, _SSE_READ_CHUNK_SIZE))
        if not chunk:
            raise ConnectionError("unexpected EOF reading Content-Length SSE stream")
        last_ts_ns = time.perf_counter_ns()
        if first_token_event is not None and not first_token_event.is_set():
            first_token_event.set()
        buf.extend(chunk)
        remaining -= len(chunk)
        _drain_complete_lines(buf, last_ts_ns, raw_frames)
    if buf:
        payload = _extract_sse_data_payload(bytes(buf))
        if payload is not None:
            raw_frames.append((last_ts_ns, payload))
    return raw_frames


async def _read_sse_until_eof(
    reader: asyncio.StreamReader,
    *,
    first_token_event: asyncio.Event | None = None,
) -> list[tuple[int, bytes]]:
    raw_frames: list[tuple[int, bytes]] = []
    while True:
        line = await reader.readline()
        if not line:
            break
        ts_ns = time.perf_counter_ns()
        if first_token_event is not None and not first_token_event.is_set() and line.strip():
            first_token_event.set()
        payload = _extract_sse_data_payload(line)
        if payload is not None:
            raw_frames.append((ts_ns, payload))
    return raw_frames


def _is_non_empty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _inspect_tool_call_item(item: object, seen_indices: set[int]) -> tuple[bool, int]:
    if not isinstance(item, dict):
        return False, 0
    func = item.get("function")
    if not isinstance(func, dict):
        return False, 0
    has_name = _is_non_empty_str(func.get("name"))
    has_args = _is_non_empty_str(func.get("arguments"))
    if not (has_name or has_args):
        return False, 0
    idx = item.get("index")
    if type(idx) is int:
        seen_indices.add(idx)
        return True, 0
    return True, 1 if has_name else 0


def _has_tool_call_delta(tool_calls: object, seen_indices: set[int]) -> tuple[bool, int]:
    if not isinstance(tool_calls, list):
        return False, 0
    token_bearing = False
    untagged = 0
    for item in tool_calls:
        item_bearing, item_untagged = _inspect_tool_call_item(item, seen_indices)
        if item_bearing:
            token_bearing = True
        untagged += item_untagged
    return token_bearing, untagged


def _extract_usage_counts(
    usage: object,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    reasoning_tokens: int,
) -> tuple[int, int, int, int]:
    if not isinstance(usage, dict):
        return prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens
    if type(usage.get("prompt_tokens")) is int:
        prompt_tokens = int(usage["prompt_tokens"])
    if type(usage.get("completion_tokens")) is int:
        completion_tokens = int(usage["completion_tokens"])
    prompt_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_details, dict) and type(prompt_details.get("cached_tokens")) is int:
        cached_tokens = int(prompt_details["cached_tokens"])
    comp_details = usage.get("completion_tokens_details")
    if isinstance(comp_details, dict) and type(comp_details.get("reasoning_tokens")) is int:
        reasoning_tokens = int(comp_details["reasoning_tokens"])
    return prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens


def _inspect_choice_delta(
    choice: dict[str, Any],
    content_parts: list[str],
    seen_tool_indices: set[int],
) -> tuple[str | None, bool, int]:
    raw_finish = choice.get("finish_reason")
    finish_reason = raw_finish if isinstance(raw_finish, str) and raw_finish else None
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        return finish_reason, False, 0

    is_token_bearing = False
    content = delta.get("content")
    if isinstance(content, str) and content:
        content_parts.append(content)
        is_token_bearing = True
    if any(isinstance(delta.get(key), str) and delta[key] for key in ("reasoning", "reasoning_content")):
        is_token_bearing = True
    tool_bearing, added_untagged = _has_tool_call_delta(delta.get("tool_calls"), seen_tool_indices)
    if tool_bearing:
        is_token_bearing = True
    return finish_reason, is_token_bearing, added_untagged


def _decode_sse_frame(raw_payload: bytes) -> dict[str, Any] | None:
    if not raw_payload or raw_payload == _SSE_DONE_BYTES:
        return None
    frame = json.loads(raw_payload)
    return frame if isinstance(frame, dict) else None


def _first_choice_dict(frame: dict[str, Any]) -> dict[str, Any] | None:
    choices = frame.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0]
    return None


def _compute_stream_timings(
    token_ts_ns: list[int],
    t_start_ns: int,
    t_end_ns: int,
) -> tuple[float, float, int, int, list[float]]:
    e2e_ms = max(0.0, (t_end_ns - t_start_ns) / 1e6)
    if not token_ts_ns:
        return e2e_ms, e2e_ms, 0, 0, []
    first_token_ns = token_ts_ns[0]
    last_token_ns = token_ts_ns[-1]
    ttft_ms = max(0.0, (first_token_ns - t_start_ns) / 1e6)
    itl_ms_list = [max(0.0, (token_ts_ns[i] - token_ts_ns[i - 1]) / 1e6) for i in range(1, len(token_ts_ns))]
    return ttft_ms, e2e_ms, first_token_ns, last_token_ns, itl_ms_list


def parse_sse_frames(
    raw_frames: list[tuple[int, bytes]],
    *,
    t_start_ns: int,
    t_end_ns: int,
    status_code: int,
) -> StreamMetrics:
    """Parse deferred raw SSE frames into StreamMetrics without distorting stream timings."""
    token_ts_ns: list[int] = []
    content_parts: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    reasoning_tokens = 0
    finish_reason: str | None = None
    seen_tool_indices: set[int] = set()
    untagged_tool_calls = 0

    for ts_ns, raw_payload in raw_frames:
        frame = _decode_sse_frame(raw_payload)
        if frame is None:
            continue
        prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens = _extract_usage_counts(
            frame.get("usage"),
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            reasoning_tokens,
        )
        choice = _first_choice_dict(frame)
        if choice is None:
            continue
        frame_finish, is_token_bearing, added_untagged = _inspect_choice_delta(
            choice,
            content_parts,
            seen_tool_indices,
        )
        if frame_finish is not None:
            finish_reason = frame_finish
        untagged_tool_calls += added_untagged
        if is_token_bearing:
            token_ts_ns.append(ts_ns)

    ttft_ms, e2e_ms, first_token_ns, last_token_ns, itl_ms_list = _compute_stream_timings(
        token_ts_ns,
        t_start_ns,
        t_end_ns,
    )

    return StreamMetrics(
        ttft_ms=ttft_ms,
        e2e_ms=e2e_ms,
        itl_ms_list=itl_ms_list,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
        emitted_deltas=len(token_ts_ns),
        finish_reason=finish_reason,
        content_text="".join(content_parts),
        tool_calls_count=len(seen_tool_indices) + untagged_tool_calls,
        status_code=status_code,
        first_token_ns=first_token_ns,
        last_token_ns=last_token_ns,
        token_ts_ns=tuple(token_ts_ns),
    )


class KeepAliveHttpClient:
    """Persistent HTTP/1.1 keep-alive client with TCP_NODELAY=1 and connection pooling."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        scheme, host, port, host_header, base_path = _parse_base_url(base_url)
        self._scheme = scheme
        self._host = host
        self._port = port
        self._host_header = host_header
        self._base_path = base_path
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._idle: deque[_HttpConnection] = deque()
        self._opened_connections = 0

    @property
    def opened_connections(self) -> int:
        return self._opened_connections

    async def _open_connection(self) -> _HttpConnection:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(
                self._host,
                self._port,
                ssl=self._scheme == "https",
                limit=_STREAM_READER_LIMIT,
            ),
            timeout=self._timeout_s,
        )
        sock = writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._opened_connections += 1
        return _HttpConnection(reader=reader, writer=writer)

    async def _acquire(self) -> tuple[_HttpConnection, bool]:
        while self._idle:
            conn = self._idle.popleft()
            if conn.is_usable():
                return conn, True
            await conn.close()
        return await self._open_connection(), False

    async def _release(self, conn: _HttpConnection, *, keep_alive: bool) -> None:
        if keep_alive and conn.is_usable():
            self._idle.append(conn)
        else:
            await conn.close()

    async def prewarm(self, count: int = 1) -> None:
        needed = max(0, count - len(self._idle))
        if needed == 0:
            return
        conns = await asyncio.gather(*(self._open_connection() for _ in range(needed)))
        self._idle.extend(conns)

    def _build_request_bytes(
        self,
        method: str,
        path: str,
        *,
        accept: str,
        body: bytes | None = None,
    ) -> bytes:
        full_path = _join_path(self._base_path, path)
        lines = [
            f"{method} {full_path} HTTP/1.1",
            f"Host: {self._host_header}",
            "Connection: keep-alive",
            f"Accept: {accept}",
        ]
        if self._api_key:
            lines.append(f"Authorization: Bearer {self._api_key}")
        if body is not None:
            lines.append("Content-Type: application/json")
            lines.append(f"Content-Length: {len(body)}")
        header_bytes = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")
        return header_bytes + body if body is not None else header_bytes

    async def _send_and_read_headers(
        self,
        req_bytes: bytes,
    ) -> tuple[_HttpConnection, int, dict[str, str], int]:
        conn, reused = await self._acquire()
        while True:
            try:
                t_start_ns = time.perf_counter_ns()
                conn.writer.write(req_bytes)
                await asyncio.wait_for(conn.writer.drain(), timeout=self._timeout_s)
                status_code = await asyncio.wait_for(_read_status_line(conn.reader), timeout=self._timeout_s)
            except TimeoutError:
                await conn.close()
                raise
            except (OSError, asyncio.IncompleteReadError):
                await conn.close()
                if not reused:
                    raise
                conn = await self._open_connection()
                reused = False
                continue
            except BaseException:
                await conn.close()
                raise

            try:
                headers = await asyncio.wait_for(_read_header_lines(conn.reader), timeout=self._timeout_s)
            except BaseException:
                await conn.close()
                raise
            return conn, status_code, headers, t_start_ns

    async def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        accept: str = "application/json",
    ) -> HttpResponse:
        req_bytes = self._build_request_bytes(method, path, accept=accept, body=body)
        conn, status_code, headers, _ = await self._send_and_read_headers(req_bytes)
        keep_alive = False
        try:
            resp_body = await asyncio.wait_for(
                _read_fixed_or_eof_body(conn.reader, headers),
                timeout=self._timeout_s,
            )
            has_framing = "chunked" in headers.get("transfer-encoding", "").lower() or "content-length" in headers
            keep_alive = has_framing and headers.get("connection", "").lower() != "close"
            return HttpResponse(status_code=status_code, headers=headers, body=resp_body)
        finally:
            await self._release(conn, keep_alive=keep_alive)

    async def get_text(self, path: str) -> tuple[int, str]:
        resp = await self.request("GET", path, accept="*/*")
        return resp.status_code, resp.body.decode("utf-8", errors="replace")

    async def get_json(self, path: str) -> tuple[int, Any]:
        status, text = await self.get_text(path)
        return status, json.loads(text)

    async def post_json(
        self,
        path: str,
        payload: dict[str, Any],
    ) -> tuple[float, int, Any]:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        req_bytes = self._build_request_bytes("POST", path, accept="application/json", body=body)
        conn, status_code, headers, t_start_ns = await self._send_and_read_headers(req_bytes)
        keep_alive = False
        try:
            resp_body = await asyncio.wait_for(
                _read_fixed_or_eof_body(conn.reader, headers),
                timeout=self._timeout_s,
            )
            t_end_ns = time.perf_counter_ns()
            has_framing = "chunked" in headers.get("transfer-encoding", "").lower() or "content-length" in headers
            keep_alive = has_framing and headers.get("connection", "").lower() != "close"
        finally:
            await self._release(conn, keep_alive=keep_alive)

        elapsed_ms = max(0.0, (t_end_ns - t_start_ns) / 1e6)
        if not (_HTTP_OK_MIN <= status_code <= _HTTP_OK_MAX):
            text = resp_body.decode("utf-8", errors="replace")
            try:
                return elapsed_ms, status_code, json.loads(text)
            except json.JSONDecodeError:
                return elapsed_ms, status_code, text
        return elapsed_ms, status_code, json.loads(resp_body.decode("utf-8"))

    async def stream_chat_completion(
        self,
        payload: dict[str, Any],
        *,
        path: str = "/v1/chat/completions",
        first_token_event: asyncio.Event | None = None,
    ) -> StreamMetrics:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        req_bytes = self._build_request_bytes("POST", path, accept="text/event-stream", body=body)
        conn, status_code, headers, t_start_ns = await self._send_and_read_headers(req_bytes)
        keep_alive = False
        try:
            if not (_HTTP_OK_MIN <= status_code <= _HTTP_OK_MAX):
                err_body = await asyncio.wait_for(
                    _read_fixed_or_eof_body(conn.reader, headers),
                    timeout=self._timeout_s,
                )
                has_framing = "chunked" in headers.get("transfer-encoding", "").lower() or "content-length" in headers
                keep_alive = has_framing and headers.get("connection", "").lower() != "close"
                raise HttpStatusError(status_code, err_body.decode("utf-8", errors="replace"))

            is_chunked = "chunked" in headers.get("transfer-encoding", "").lower()
            content_length = headers.get("content-length")
            if is_chunked:
                raw_frames = await asyncio.wait_for(
                    _read_sse_chunked(conn.reader, first_token_event=first_token_event),
                    timeout=self._timeout_s,
                )
                keep_alive = headers.get("connection", "").lower() != "close"
            elif content_length is not None:
                raw_frames = await asyncio.wait_for(
                    _read_sse_content_length(
                        conn.reader,
                        int(content_length),
                        first_token_event=first_token_event,
                    ),
                    timeout=self._timeout_s,
                )
                keep_alive = headers.get("connection", "").lower() != "close"
            else:
                raw_frames = await asyncio.wait_for(
                    _read_sse_until_eof(conn.reader, first_token_event=first_token_event),
                    timeout=self._timeout_s,
                )
                keep_alive = False
            t_end_ns = time.perf_counter_ns()
        finally:
            await self._release(conn, keep_alive=keep_alive)

        # Deferred JSON parsing happens strictly after stream termination and connection release.
        return parse_sse_frames(raw_frames, t_start_ns=t_start_ns, t_end_ns=t_end_ns, status_code=status_code)

    async def close(self) -> None:
        while self._idle:
            conn = self._idle.popleft()
            await conn.close()

    async def __aenter__(self) -> KeepAliveHttpClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()
