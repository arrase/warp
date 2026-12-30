use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Barrier, oneshot};
use warp_ffi::{
    AudioMode, ModelLoadError, PlePlacement, VisionMode, WarpEngine, WarpEngineOptions,
    WarpModelConfig, inspect_model_spec, prober_run, sys,
};
use warp_security::SecurityConfig;
use warp_server::{
    AppState, ModelHandle, ModelLoadSpec, PROMETHEUS_CONTENT_TYPE, PrepareInput,
    ServerRuntimeConfig, WarpRuntime, serve_with_shutdown,
};
use warp_tokenizer::ChatMessage;

const MODEL_ID: &str = "gemma4:12b-it-qat";

struct LiveReconfigServer {
    addr: SocketAddr,
    state: Option<Arc<AppState>>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl LiveReconfigServer {
    async fn start(
        model_path: PathBuf,
        max_batch: u32,
        max_context_tokens: u32,
        max_concurrency: usize,
    ) -> Self {
        let prober = prober_run(0, 0, true).expect("warp_prober_run");
        let engine = WarpEngine::create(&WarpEngineOptions {
            preprobed_result: Some(prober),
            ..Default::default()
        })
        .expect("warp_engine_create");

        let runtime_cfg = ServerRuntimeConfig {
            max_concurrency,
            ..ServerRuntimeConfig::default()
        };
        let specs = vec![ModelLoadSpec {
            path: model_path,
            model_id_override: Some(MODEL_ID.to_owned()),
            max_batch,
            max_context_tokens,
            flags: sys::WARP_MODEL_FLAG_NONE,
            kv_codec: sys::WARP_KV_CODEC_AUTO,
            speculative: sys::WARP_SPECULATIVE_AUTO,
            moe_vram_budget_bytes: 0,
            vision_mode: VisionMode::Auto,
            audio_mode: AudioMode::Auto,
            ple_placement: PlePlacement::Auto,
        }];
        let runtime = Arc::new(WarpRuntime::start(engine, &specs).expect("WarpRuntime::start"));
        let state = Arc::new(
            AppState::from_runtime(runtime, prober, runtime_cfg).expect("AppState::from_runtime"),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let security_cfg = Arc::new(SecurityConfig::default());
        let (shutdown_tx, shutdown_rx) = oneshot::channel();

        let server_state = Arc::clone(&state);
        let handle = tokio::spawn(async move {
            let _ = serve_with_shutdown(listener, server_state, security_cfg, async move {
                let _ = shutdown_rx.await;
            })
            .await;
        });

        let (st, models) = http_json(addr, "GET", "/v1/models", None).await;
        assert_eq!(st, 200);
        assert_eq!(models["data"][0]["id"], MODEL_ID);

        Self {
            addr,
            state: Some(state),
            shutdown_tx: Some(shutdown_tx),
            handle: Some(handle),
        }
    }

    fn state(&self) -> Arc<AppState> {
        Arc::clone(self.state.as_ref().expect("server already stopped"))
    }

    async fn stop(mut self) {
        // Drop the test's AppState reference first so serve_with_shutdown owns the final drop order.
        let _ = self.state.take();
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            handle.await.expect("server task join");
        }
    }
}

fn resolve_test_model_path() -> PathBuf {
    if let Ok(p) = std::env::var("WARP_TEST_MODEL") {
        let path = PathBuf::from(p);
        assert!(
            path.is_file(),
            "WARP_TEST_MODEL does not exist: {}",
            path.display()
        );
        return path;
    }
    let default_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.warp_golden/gemma4:12b-it-qat-mxfp8.warp");
    assert!(
        default_path.is_file(),
        "set WARP_TEST_MODEL or provide {}",
        default_path.display()
    );
    default_path
}

struct RawHttpResponse {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_head(reader: &mut BufReader<TcpStream>) -> (u16, HashMap<String, String>) {
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .await
        .expect("read status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("parse status");

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).await.expect("read header");
        if line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }
    (status, headers)
}

async fn read_chunked_body(reader: &mut BufReader<TcpStream>) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        reader.read_line(&mut size_line).await.expect("chunk size");
        let hex = size_line.split(';').next().unwrap().trim();
        let size = usize::from_str_radix(hex, 16).expect("parse hex chunk size");
        if size == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer).await;
            break;
        }
        let mut buf = vec![0u8; size];
        reader.read_exact(&mut buf).await.expect("chunk data");
        out.extend_from_slice(&buf);
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).await.expect("chunk crlf");
    }
    out
}

async fn write_http_request(
    stream: &mut TcpStream,
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&Value>,
) {
    let body_bytes = body.map(|v| serde_json::to_vec(v).expect("serialize JSON"));
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n",
        addr.port()
    );
    if let Some(bytes) = &body_bytes {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", bytes.len()));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).await.expect("write head");
    if let Some(bytes) = &body_bytes {
        stream.write_all(bytes).await.expect("write body");
    }
}

async fn read_http_body(
    reader: &mut BufReader<TcpStream>,
    headers: &HashMap<String, String>,
) -> Vec<u8> {
    if headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
    {
        read_chunked_body(reader).await
    } else if let Some(len) = headers.get("content-length") {
        let n: usize = len.parse().expect("content-length");
        let mut buf = vec![0u8; n];
        reader.read_exact(&mut buf).await.expect("read exact body");
        buf
    } else {
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf).await.expect("read to eof");
        buf
    }
}

async fn read_http_response(stream: TcpStream) -> RawHttpResponse {
    let mut reader = BufReader::new(stream);
    let (status, headers) = read_http_head(&mut reader).await;
    let body = read_http_body(&mut reader, &headers).await;
    RawHttpResponse {
        status,
        headers,
        body,
    }
}

fn assert_sse_headers(headers: &HashMap<String, String>) -> String {
    assert_eq!(
        headers
            .get("content-type")
            .map(|v| v.to_ascii_lowercase())
            .as_deref(),
        Some("text/event-stream"),
        "expected content-type: text/event-stream, got headers={headers:?}"
    );
    assert_eq!(
        headers
            .get("cache-control")
            .map(|v| v.to_ascii_lowercase())
            .as_deref(),
        Some("no-cache"),
        "expected cache-control: no-cache, got headers={headers:?}"
    );
    assert_eq!(
        headers
            .get("x-accel-buffering")
            .map(|v| v.to_ascii_lowercase())
            .as_deref(),
        Some("no"),
        "expected x-accel-buffering: no, got headers={headers:?}"
    );
    assert!(
        headers
            .get("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked")),
        "expected transfer-encoding: chunked, got headers={headers:?}"
    );
    let request_id = headers
        .get("x-request-id")
        .unwrap_or_else(|| panic!("missing x-request-id header in SSE response: {headers:?}"));
    assert!(
        !request_id.trim().is_empty(),
        "empty x-request-id header in SSE response: {headers:?}"
    );
    request_id.clone()
}

async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> RawHttpResponse {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let _ = stream.set_nodelay(true);
    write_http_request(&mut stream, addr, method, path, body).await;
    read_http_response(stream).await
}

async fn http_json(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&Value>,
) -> (u16, Value) {
    let resp = http_request(addr, method, path, body).await;
    let val: Value = serde_json::from_slice(&resp.body).unwrap_or_else(|err| {
        panic!(
            "expected JSON from {method} {path} (status {}), got '{}': {err}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        )
    });
    (resp.status, val)
}

async fn scrape_metrics(addr: SocketAddr) -> HashMap<String, String> {
    let resp = http_request(addr, "GET", "/metrics", None).await;
    assert_eq!(resp.status, 200);
    assert_eq!(
        resp.headers.get("content-type").map(String::as_str),
        Some(PROMETHEUS_CONTENT_TYPE),
        "unexpected /metrics content-type: {:?}",
        resp.headers
    );
    assert_eq!(
        resp.headers
            .get("cache-control")
            .map(|v| v.to_ascii_lowercase())
            .as_deref(),
        Some("no-cache"),
        "unexpected /metrics cache-control: {:?}",
        resp.headers
    );
    let text = String::from_utf8(resp.body).expect("utf8 metrics");
    let mut map = HashMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(name_and_labels) = parts.next() else {
            continue;
        };
        let Some(val_str) = parts.next() else {
            continue;
        };
        let name = name_and_labels.split('{').next().unwrap_or(name_and_labels);
        map.insert(name.to_owned(), val_str.to_owned());
    }
    map
}

fn metric_u64(metrics: &HashMap<String, String>, name: &str) -> u64 {
    metrics
        .get(name)
        .unwrap_or_else(|| panic!("missing metric '{name}' in /metrics"))
        .parse::<u64>()
        .unwrap_or_else(|err| panic!("metric '{name}' is not a valid u64: {err}"))
}

async fn wait_for_zero_leaks(addr: SocketAddr) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let m = scrape_metrics(addr).await;
        let swa = metric_u64(&m, "warp_engine_kv_swa_live_blocks");
        let global = metric_u64(&m, "warp_engine_kv_global_live_blocks");
        let leases = metric_u64(&m, "warp_engine_staging_leases_live");
        let slabs = metric_u64(&m, "warp_engine_output_slabs_live");
        let active = metric_u64(&m, "warp_http_active_requests");
        let kv_bytes = metric_u64(&m, "warp_engine_vram_kv_bytes");
        if swa == 0 && global == 0 && leases == 0 && slabs == 0 && active == 0 && kv_bytes == 0 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "resource leak detected: swa={swa} global={global} leases={leases} slabs={slabs} active={active} kv_bytes={kv_bytes}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

enum SseOutcome {
    Ok(String),
    CapacityExceeded,
}

fn validate_sse_body(body: &[u8], expected_request_id: &str) -> String {
    let sse_text = String::from_utf8(body.to_vec()).expect("SSE body must be valid UTF-8");
    let mut data_lines = Vec::new();
    for line in sse_text.lines() {
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        if let Some(data) = line.strip_prefix("data: ") {
            data_lines.push(data);
        } else {
            panic!("unexpected non-SSE line in event stream: {line:?}\nfull body:\n{sse_text}");
        }
    }
    assert!(
        !data_lines.is_empty(),
        "SSE stream contained zero data lines: {sse_text}"
    );
    assert_eq!(
        *data_lines.last().unwrap(),
        "[DONE]",
        "SSE stream missing terminal data: [DONE]: {sse_text}"
    );

    let frames: Vec<Value> = data_lines[..data_lines.len() - 1]
        .iter()
        .map(|raw| {
            let frame: Value = serde_json::from_str(raw)
                .unwrap_or_else(|err| panic!("corrupted SSE JSON frame '{raw}': {err}"));
            assert!(
                frame.get("error").is_none(),
                "mid-stream SSE error frame (possible CUDA/engine failure): {frame}"
            );
            assert_eq!(
                frame["object"], "chat.completion.chunk",
                "unexpected SSE chunk object: {frame}"
            );
            let frame_id = frame["id"]
                .as_str()
                .unwrap_or_else(|| panic!("SSE chunk missing string id: {frame}"));
            assert!(
                !frame_id.trim().is_empty(),
                "SSE chunk has empty id: {frame}"
            );
            assert_eq!(
                frame_id, expected_request_id,
                "inconsistent SSE chunk id vs x-request-id header: {frame}"
            );
            frame
        })
        .collect();
    assert!(
        frames.len() >= 3,
        "expected role + terminal finish + usage SSE frames, got {}: {sse_text}",
        frames.len()
    );
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");

    for frame in &frames[..frames.len() - 2] {
        assert!(
            frame["choices"][0]["finish_reason"].is_null(),
            "unexpected non-null finish_reason before terminal choice frame: {frame}"
        );
    }

    let finish_frame = &frames[frames.len() - 2];
    let finish_reason = finish_frame["choices"]
        .as_array()
        .and_then(|c| c.first())
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str)
        .unwrap_or_else(|| {
            panic!("expected terminal finish_reason before usage frame: {finish_frame}")
        });
    assert!(
        matches!(finish_reason, "stop" | "length"),
        "unexpected terminal finish_reason '{finish_reason}': {finish_frame}"
    );

    let mut content = String::new();
    for frame in &frames {
        if let Some(chunk) = frame["choices"]
            .as_array()
            .and_then(|c| c.first())
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("content"))
            .and_then(Value::as_str)
        {
            content.push_str(chunk);
        }
    }
    assert!(
        !content.trim().is_empty(),
        "SSE stream completed with empty content: {sse_text}"
    );

    let usage_frame = frames.last().unwrap();
    assert!(
        usage_frame["choices"].as_array().unwrap().is_empty(),
        "expected final usage frame before [DONE]: {usage_frame}"
    );
    let prompt_tokens = usage_frame["usage"]["prompt_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("missing prompt_tokens in usage frame: {usage_frame}"));
    let completion_tokens = usage_frame["usage"]["completion_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("missing completion_tokens in usage frame: {usage_frame}"));
    let total_tokens = usage_frame["usage"]["total_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("missing total_tokens in usage frame: {usage_frame}"));
    assert!(
        prompt_tokens > 0,
        "expected prompt_tokens > 0: {usage_frame}"
    );
    assert!(
        completion_tokens > 0,
        "expected completion_tokens > 0: {usage_frame}"
    );
    assert_eq!(
        total_tokens,
        prompt_tokens + completion_tokens,
        "expected total_tokens == prompt_tokens + completion_tokens: {usage_frame}"
    );
    content
}

fn assert_capacity_exceeded_body(body: &[u8]) {
    const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;
    assert!(
        body.len() <= MAX_ERROR_BODY_BYTES,
        "unexpectedly large 503 error body ({} bytes)",
        body.len()
    );
    let body_str = std::str::from_utf8(body).unwrap_or_else(|err| {
        panic!(
            "expected UTF-8 JSON 503 error envelope, got '{}': {err}",
            String::from_utf8_lossy(body)
        )
    });
    let trimmed = body_str.trim();
    assert!(
        trimmed.starts_with("{\"error\":{")
            && trimmed.ends_with("}}")
            && trimmed.contains("\"type\":\"server_error\"")
            && trimmed.contains("\"code\":\"capacity_exceeded\""),
        "unexpected 503 capacity_exceeded body: {trimmed}"
    );
}

async fn send_sse_chat(addr: SocketAddr, prompt: &str, max_tokens: u32) -> SseOutcome {
    let payload = json!({
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": true,
        "stream_options": {"include_usage": true},
        "enable_thinking": false
    });
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let _ = stream.set_nodelay(true);
    write_http_request(
        &mut stream,
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&payload),
    )
    .await;

    let mut reader = BufReader::new(stream);
    let (status, headers) = read_http_head(&mut reader).await;
    match status {
        200 => {
            let request_id = assert_sse_headers(&headers);
            let body = read_chunked_body(&mut reader).await;
            SseOutcome::Ok(validate_sse_body(&body, &request_id))
        }
        503 => {
            let body = read_http_body(&mut reader, &headers).await;
            assert_capacity_exceeded_body(&body);
            SseOutcome::CapacityExceeded
        }
        other => {
            let body = read_http_body(&mut reader, &headers).await;
            panic!(
                "unexpected HTTP status {other} during live SSE request: {}",
                String::from_utf8_lossy(&body)
            );
        }
    }
}

struct SseWorkerPool {
    stop: Arc<AtomicBool>,
    ok_count: Arc<AtomicUsize>,
    retry_503_count: Arc<AtomicUsize>,
    handles: Vec<tokio::task::JoinHandle<()>>,
}

impl SseWorkerPool {
    fn start(addr: SocketAddr, workers: usize) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let ok_count = Arc::new(AtomicUsize::new(0));
        let retry_503_count = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::with_capacity(workers);

        for worker_idx in 0..workers {
            let stop = Arc::clone(&stop);
            let ok_count = Arc::clone(&ok_count);
            let retry_503_count = Arc::clone(&retry_503_count);
            handles.push(tokio::spawn(async move {
                let mut iter = 0usize;
                while !stop.load(Ordering::Acquire) {
                    let prompt = format!(
                        "Worker {worker_idx} turn {iter}: list three colors in one short sentence."
                    );
                    iter += 1;
                    match send_sse_chat(addr, &prompt, 24).await {
                        SseOutcome::Ok(_) => {
                            ok_count.fetch_add(1, Ordering::AcqRel);
                        }
                        SseOutcome::CapacityExceeded => {
                            retry_503_count.fetch_add(1, Ordering::AcqRel);
                            tokio::time::sleep(Duration::from_millis(10)).await;
                        }
                    }
                }
            }));
        }

        Self {
            stop,
            ok_count,
            retry_503_count,
            handles,
        }
    }

    fn ok_count(&self) -> usize {
        self.ok_count.load(Ordering::Acquire)
    }

    fn retry_503_count(&self) -> usize {
        self.retry_503_count.load(Ordering::Acquire)
    }

    async fn wait_for_additional_ok(&mut self, delta: usize, timeout: Duration) {
        let target = self.ok_count() + delta;
        let deadline = Instant::now() + timeout;
        while self.ok_count() < target {
            if let Some(idx) = self
                .handles
                .iter()
                .position(tokio::task::JoinHandle::is_finished)
            {
                self.stop.store(true, Ordering::Release);
                let finished = self.handles.swap_remove(idx);
                for handle in self.handles.drain(..) {
                    handle.abort();
                }
                match finished.await {
                    Ok(()) => panic!("SSE worker exited unexpectedly before stop was signaled"),
                    Err(join_err) if join_err.is_panic() => {
                        std::panic::resume_unwind(join_err.into_panic());
                    }
                    Err(join_err) => {
                        panic!("SSE worker terminated unexpectedly: {join_err}");
                    }
                }
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for SSE workers to reach ok_count={target} (current={}, retries_503={})",
                self.ok_count(),
                self.retry_503_count()
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    async fn stop_and_join(self) -> (usize, usize) {
        self.stop.store(true, Ordering::Release);
        for handle in self.handles {
            handle
                .await
                .expect("SSE worker panicked during concurrent hot reconfiguration");
        }
        (
            self.ok_count.load(Ordering::Acquire),
            self.retry_503_count.load(Ordering::Acquire),
        )
    }
}

#[allow(clippy::result_large_err)]
async fn reconfigure_async(
    state: &Arc<AppState>,
    cfg: WarpModelConfig,
) -> Result<sys::warp_model_load_result_t, ModelLoadError> {
    let state = Arc::clone(state);
    tokio::task::spawn_blocking(move || state.reconfigure_model(&cfg))
        .await
        .expect("reconfigure_model blocking task panicked")
}

fn build_prompt_exceeding_tokens(
    model: &dyn ModelHandle,
    min_exclusive_tokens: usize,
    max_tokens_budget: usize,
) -> (String, usize) {
    let mut clauses = 200usize;
    loop {
        let content = (0..clauses)
            .map(|i| format!("segment {i}: alpha beta gamma."))
            .collect::<Vec<_>>()
            .join(" ");
        let input = PrepareInput {
            messages: vec![ChatMessage::user(content.clone())],
            tools: None,
            tool_choice: None,
            parallel_tool_calls: false,
            response_format: None,
            enable_thinking: Some(false),
            preserve_thinking: Some(false),
            reasoning_effort: None,
            reasoning_budget_tokens: None,
        };
        let prepared = model
            .prepare_request(&input, &|| false)
            .expect("prepare long prompt");
        let len = prepared.prompt_tokens.len();
        if len > min_exclusive_tokens {
            assert!(
                len <= max_tokens_budget,
                "prompt token count {len} exceeded helper budget {max_tokens_budget}"
            );
            return (content, len);
        }
        clauses += 50;
    }
}

fn query_single_model(engine: &WarpEngine) -> sys::warp_model_info_t {
    let models = engine.models_query(16).expect("warp_models_query");
    assert_eq!(models.len(), 1, "expected exactly 1 loaded model");
    models[0]
}

fn assert_model_info_unchanged(
    before: &sys::warp_model_info_t,
    after: &sys::warp_model_info_t,
    check_live_fields: bool,
) {
    assert_eq!(after.residency, before.residency);
    assert_eq!(after.model_id, before.model_id);
    assert_eq!(after.max_context_tokens, before.max_context_tokens);
    assert_eq!(after.max_batch, before.max_batch);
    assert_eq!(after.max_chunk_tokens, before.max_chunk_tokens);
    assert_eq!(after.active_flags, before.active_flags);
    assert_eq!(after.kv_codec, before.kv_codec);
    assert_eq!(after.speculative, before.speculative);
    assert_eq!(after.priority, before.priority);
    assert_eq!(after.profile, before.profile);
    assert_eq!(after.prefix_cache_enabled, before.prefix_cache_enabled);
    assert_eq!(after.cuda_graphs_enabled, before.cuda_graphs_enabled);
    assert_eq!(after.is_mlocked, before.is_mlocked);
    assert_eq!(after.vram_weights_bytes, before.vram_weights_bytes);
    assert_eq!(after.vram_kv_budget_bytes, before.vram_kv_budget_bytes);
    assert_eq!(after.vram_gdn_bytes, before.vram_gdn_bytes);
    assert_eq!(
        after.vram_mmu_overhead_bytes,
        before.vram_mmu_overhead_bytes
    );
    assert_eq!(after.pinned_ram_bytes, before.pinned_ram_bytes);
    assert_eq!(
        after.pinned_driver_ram_overhead_bytes,
        before.pinned_driver_ram_overhead_bytes
    );
    assert_eq!(after.host_mlocked_bytes, before.host_mlocked_bytes);
    assert_eq!(after.host_parked_bytes, before.host_parked_bytes);
    if check_live_fields {
        assert_eq!(after.in_flight_requests, before.in_flight_requests);
        assert_eq!(after.vram_kv_bytes, before.vram_kv_bytes);
        assert_eq!(after.vram_graphs_bytes, before.vram_graphs_bytes);
    }
}

fn assert_metrics_unchanged(
    before: &sys::warp_engine_metrics_t,
    after: &sys::warp_engine_metrics_t,
    check_live_fields: bool,
) {
    assert_eq!(after.vram_weights_bytes, before.vram_weights_bytes);
    assert_eq!(after.vram_scratch_bytes, before.vram_scratch_bytes);
    assert_eq!(
        after.vram_cublaslt_workspace_bytes,
        before.vram_cublaslt_workspace_bytes
    );
    assert_eq!(
        after.vram_cublaslt_reserved_bytes,
        before.vram_cublaslt_reserved_bytes
    );
    assert_eq!(
        after.vram_mmu_overhead_bytes,
        before.vram_mmu_overhead_bytes
    );
    assert_eq!(
        after.pinned_ram_current_bytes,
        before.pinned_ram_current_bytes
    );
    assert_eq!(
        after.pinned_driver_ram_overhead_bytes,
        before.pinned_driver_ram_overhead_bytes
    );
    assert_eq!(
        after.host_mlocked_current_bytes,
        before.host_mlocked_current_bytes
    );
    assert_eq!(
        after.host_parked_current_bytes,
        before.host_parked_current_bytes
    );
    assert_eq!(after.refused_capacity_total, before.refused_capacity_total);

    if check_live_fields {
        assert_eq!(after.decode_steps, before.decode_steps);
        assert_eq!(after.graph_launches, before.graph_launches);
        assert_eq!(after.eager_decode_launches, before.eager_decode_launches);
        assert_eq!(after.captured_graph_count, before.captured_graph_count);
        assert_eq!(after.prefix_cache_hits, before.prefix_cache_hits);
        assert_eq!(after.prefix_cache_misses, before.prefix_cache_misses);
        assert_eq!(after.kv_swa_live_blocks, before.kv_swa_live_blocks);
        assert_eq!(after.kv_global_live_blocks, before.kv_global_live_blocks);
        assert_eq!(after.vram_kv_bytes, before.vram_kv_bytes);
        assert_eq!(
            after.vram_cuda_graphs_reserved_bytes,
            before.vram_cuda_graphs_reserved_bytes
        );
        assert_eq!(
            after.vram_reservoir_used_bytes,
            before.vram_reservoir_used_bytes
        );
        assert_eq!(
            after.vram_reservoir_free_bytes,
            before.vram_reservoir_free_bytes
        );
        assert_eq!(after.staging_leases_live, before.staging_leases_live);
        assert_eq!(after.output_slabs_live, before.output_slabs_live);
        assert_eq!(after.spsc_occupancy, before.spsc_occupancy);
    }
}

fn build_over_budget_dry_run_config(
    vram_usable_bytes: u64,
    native_context_tokens: u32,
) -> WarpModelConfig {
    const GIB: u64 = 1024 * 1024 * 1024;
    let mut cfg = WarpModelConfig::reconfigure(MODEL_ID);
    cfg.flags = sys::WARP_MODEL_FLAG_DRY_RUN;
    cfg.max_context_tokens = native_context_tokens;
    // Gemma 4 12B BF16 KV at 256K native context uses ~2.80 GiB/seq and ~193 KiB/seq of
    // persistent VA_Scratch (max 30 seqs under the 8 MiB persistent cap => ~92 GiB VRAM).
    // Scale max_batch from vram_usable_bytes on 16-48 GB GPUs; on 96 GB GPUs where usable VRAM
    // can exceed 92 GiB, widen max_chunk_tokens to 12288 at max_batch = 13 (~97 GiB VRAM,
    // ~7.82 MiB persistent scratch) so dry_run deterministically reports
    // WARP_INFEASIBLE_VRAM_BUDGET without tripping WARP_INFEASIBLE_PERSISTENT_SCRATCH.
    if vram_usable_bytes >= 84 * GIB {
        cfg.max_batch = 13;
        cfg.max_chunk_tokens = 12_288;
    } else {
        cfg.max_batch = ((vram_usable_bytes / (2 * GIB)) + 2).clamp(8, 30) as u32;
    }
    cfg
}

async fn await_stream_ready(
    label: &str,
    ready_rx: oneshot::Receiver<()>,
    handle: tokio::task::JoinHandle<String>,
) -> tokio::task::JoinHandle<String> {
    if ready_rx.await.is_ok() {
        return handle;
    }
    match handle.await {
        Ok(body) => panic!(
            "{label} finished before signaling first token (body_len={})",
            body.len()
        ),
        Err(join_err) if join_err.is_panic() => std::panic::resume_unwind(join_err.into_panic()),
        Err(join_err) => panic!("{label} failed before signaling first token: {join_err}"),
    }
}

async fn stream_sse_signaling_first_token(
    addr: SocketAddr,
    prompt: &str,
    max_tokens: u32,
    first_token_tx: oneshot::Sender<()>,
) -> String {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let _ = stream.set_nodelay(true);
    let payload = json!({
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "logit_bias": {"1": -100, "50": -100, "106": -100},
        "stream": true,
        "stream_options": {"include_usage": true},
        "enable_thinking": false
    });
    write_http_request(
        &mut stream,
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&payload),
    )
    .await;

    let mut reader = BufReader::new(stream);
    let (status, headers) = read_http_head(&mut reader).await;
    if status != 200 {
        let body = read_http_body(&mut reader, &headers).await;
        panic!(
            "healthy saturation stream must return 200, got {status}: {}",
            String::from_utf8_lossy(&body)
        );
    }
    let request_id = assert_sse_headers(&headers);

    let mut full_body = Vec::new();
    let mut pending_line = String::new();
    let mut signaled = Some(first_token_tx);

    loop {
        let mut size_line = String::new();
        reader.read_line(&mut size_line).await.expect("chunk size");
        let hex = size_line.split(';').next().unwrap().trim();
        let size = usize::from_str_radix(hex, 16).expect("parse hex chunk size");
        if size == 0 {
            let mut trailer = String::new();
            let _ = reader.read_line(&mut trailer).await;
            break;
        }
        let mut chunk = vec![0u8; size];
        reader.read_exact(&mut chunk).await.expect("chunk data");
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).await.expect("chunk crlf");

        full_body.extend_from_slice(&chunk);
        if signaled.is_some() {
            pending_line.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(pos) = pending_line.find('\n') {
                let line = pending_line[..pos].trim_end_matches('\r').to_owned();
                pending_line.drain(..=pos);
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                if data == "[DONE]" {
                    continue;
                }
                let frame: Value = serde_json::from_str(data).expect("valid SSE JSON");
                assert!(frame.get("error").is_none(), "SSE error frame: {frame}");
                let has_content = frame["choices"]
                    .as_array()
                    .and_then(|c| c.first())
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get("content"))
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty());
                if has_content && let Some(tx) = signaled.take() {
                    let _ = tx.send(());
                }
            }
        }
    }

    assert!(
        signaled.is_none(),
        "healthy SSE stream finished before signaling first content token"
    );
    validate_sse_body(&full_body, &request_id)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires sm_120 GPU and .warp_golden/gemma4:12b-it-qat-mxfp8.warp"]
async fn gpu_hot_reconfig_e2e_live_sse_dry_run_and_saturation() {
    let model_path = resolve_test_model_path();
    let inspected_spec = inspect_model_spec(&model_path).expect("CPU-only inspect_model_spec");
    assert!(
        inspected_spec.native_context_tokens >= 16_384,
        "unexpected native_context_tokens={}",
        inspected_spec.native_context_tokens
    );

    // 1. Boot server with initial max_batch = 2, max_context_tokens = 8192, max_concurrency = 2.
    let srv = LiveReconfigServer::start(model_path, 2, 8192, 2).await;

    {
        let state = srv.state();
        let engine = Arc::clone(state.runtime().expect("attached WarpRuntime").engine());
        let model = state
            .backend
            .get_chat_model(MODEL_ID)
            .expect("chat model handle");

        let (health_st, health) = http_json(srv.addr, "GET", "/health", None).await;
        assert_eq!(health_st, 200);
        assert_eq!(health["status"], "ok");
        assert_eq!(state.admission_capacity(), 2);
        assert_eq!(model.max_context_tokens(), 8192);

        let initial_metrics = scrape_metrics(srv.addr).await;
        let baseline_reservoir_used =
            metric_u64(&initial_metrics, "warp_engine_vram_reservoir_used_bytes");
        let initial_weights = metric_u64(&initial_metrics, "warp_engine_vram_weights_bytes");
        let initial_scratch = metric_u64(&initial_metrics, "warp_engine_vram_scratch_bytes");
        assert!(baseline_reservoir_used > 0);
        assert_eq!(
            baseline_reservoir_used,
            initial_weights + initial_scratch,
            "initial idle reservoir usage must equal weights + scratch"
        );

        let (long_prompt, long_prompt_tokens) =
            build_prompt_exceeding_tokens(model.as_ref(), 2048, 8192);
        assert!(long_prompt_tokens > 2048);

        // 2a. Shrink max_context_tokens (8192 -> 2048) under live concurrent SSE traffic.
        let mut pool = SseWorkerPool::start(srv.addr, 2);
        pool.wait_for_additional_ok(2, Duration::from_secs(60))
            .await;

        let mut shrink_cfg = WarpModelConfig::reconfigure(MODEL_ID);
        shrink_cfg.max_context_tokens = 2048;
        let shrink_res = reconfigure_async(&state, shrink_cfg)
            .await
            .expect("shrink 8192 -> 2048 must succeed");
        assert_eq!(shrink_res.feasible, 1);
        assert_eq!(shrink_res.max_context_tokens, 2048);
        assert_eq!(shrink_res.max_batch, 2);
        assert_eq!(model.max_context_tokens(), 2048);
        assert_eq!(state.admission_capacity(), 2);

        pool.wait_for_additional_ok(2, Duration::from_secs(60))
            .await;
        let (shrink_ok, _) = pool.stop_and_join().await;
        assert!(shrink_ok >= 4);

        // Prompt exceeding 2048 tokens must immediately return HTTP 400 (live AtomicU32 refresh).
        let (st, err_val) = http_json(
            srv.addr,
            "POST",
            "/v1/chat/completions",
            Some(&json!({
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": long_prompt}],
                "temperature": 0.0,
                "max_tokens": 8,
                "enable_thinking": false
            })),
        )
        .await;
        assert_eq!(st, 400, "prompt > 2048 tokens must be rejected: {err_val}");
        assert_eq!(err_val["error"]["code"], "context_length_exceeded");

        // 2b. Expand max_context_tokens (2048 -> 16384) and max_batch (2 -> 4) under live SSE.
        let mut pool = SseWorkerPool::start(srv.addr, 2);
        pool.wait_for_additional_ok(2, Duration::from_secs(60))
            .await;

        let mut expand_cfg = WarpModelConfig::reconfigure(MODEL_ID);
        expand_cfg.max_context_tokens = 16_384;
        expand_cfg.max_batch = 4;
        let expand_res = reconfigure_async(&state, expand_cfg)
            .await
            .expect("expand 2048 -> 16384, max_batch 2 -> 4 must succeed");
        assert_eq!(expand_res.feasible, 1);
        assert_eq!(expand_res.max_context_tokens, 16_384);
        assert_eq!(expand_res.max_batch, 4);
        assert_eq!(model.max_context_tokens(), 16_384);
        assert_eq!(state.admission_capacity(), 4);

        pool.wait_for_additional_ok(2, Duration::from_secs(60))
            .await;
        let (expand_ok, _) = pool.stop_and_join().await;
        assert!(expand_ok >= 4);

        // Same > 2048-token prompt must now succeed with HTTP 200.
        let (st, ok_val) = http_json(
            srv.addr,
            "POST",
            "/v1/chat/completions",
            Some(&json!({
                "model": MODEL_ID,
                "messages": [{"role": "user", "content": long_prompt}],
                "temperature": 0.0,
                "max_tokens": 8,
                "enable_thinking": false
            })),
        )
        .await;
        assert_eq!(st, 200, "prompt > 2048 tokens must now succeed: {ok_val}");
        assert!(
            !ok_val["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .trim()
                .is_empty()
        );

        // 4 simultaneous /v1/chat/completions requests succeed concurrently (proving 2 -> 4 permits).
        let barrier = Arc::new(Barrier::new(4));
        let mut concurrent_handles = Vec::with_capacity(4);
        for slot in 0..4usize {
            let addr = srv.addr;
            let barrier = Arc::clone(&barrier);
            concurrent_handles.push(tokio::spawn(async move {
                let mut stream = TcpStream::connect(addr).await.expect("connect");
                let _ = stream.set_nodelay(true);
                let payload = json!({
                    "model": MODEL_ID,
                    "messages": [{
                        "role": "user",
                        "content": format!("Concurrent slot {slot}: list five prime numbers briefly.")
                    }],
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "stream": true,
                    "stream_options": {"include_usage": true},
                    "enable_thinking": false
                });
                barrier.wait().await;
                write_http_request(
                    &mut stream,
                    addr,
                    "POST",
                    "/v1/chat/completions",
                    Some(&payload),
                )
                .await;
                let mut reader = BufReader::new(stream);
                let (status, headers) = read_http_head(&mut reader).await;
                if status != 200 {
                    let body = read_http_body(&mut reader, &headers).await;
                    panic!(
                        "concurrent slot {slot} must succeed with 4 permits, got {status}: {}",
                        String::from_utf8_lossy(&body)
                    );
                }
                let request_id = assert_sse_headers(&headers);
                let body = read_chunked_body(&mut reader).await;
                validate_sse_body(&body, &request_id)
            }));
        }
        for handle in concurrent_handles {
            let content = handle.await.expect("concurrent slot task join");
            assert!(!content.trim().is_empty());
        }

        // 2c. Toggle prefix_cache (DISABLE_PREFIX_CACHE on, then back off) under live SSE.
        let mut pool = SseWorkerPool::start(srv.addr, 2);
        pool.wait_for_additional_ok(2, Duration::from_secs(60))
            .await;

        let mut disable_pc_cfg = WarpModelConfig::reconfigure(MODEL_ID);
        disable_pc_cfg.flags = sys::WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;
        let disable_pc_res = reconfigure_async(&state, disable_pc_cfg)
            .await
            .expect("DISABLE_PREFIX_CACHE reconfig must succeed");
        assert_eq!(disable_pc_res.feasible, 1);
        assert_eq!(disable_pc_res.max_context_tokens, 16_384);
        assert_eq!(disable_pc_res.max_batch, 4);
        assert_eq!(query_single_model(&engine).prefix_cache_enabled, 0);

        pool.wait_for_additional_ok(2, Duration::from_secs(60))
            .await;

        let mut enable_pc_cfg = WarpModelConfig::reconfigure(MODEL_ID);
        enable_pc_cfg.flags = sys::WARP_MODEL_FLAG_NONE;
        let enable_pc_res = reconfigure_async(&state, enable_pc_cfg)
            .await
            .expect("re-enable prefix_cache reconfig must succeed");
        assert_eq!(enable_pc_res.feasible, 1);
        assert_eq!(enable_pc_res.max_context_tokens, 16_384);
        assert_eq!(enable_pc_res.max_batch, 4);
        assert_eq!(query_single_model(&engine).prefix_cache_enabled, 1);

        pool.wait_for_additional_ok(2, Duration::from_secs(60))
            .await;
        let (pc_ok, _) = pool.stop_and_join().await;
        assert!(pc_ok >= 6);

        match send_sse_chat(srv.addr, "Say hello in three words.", 16).await {
            SseOutcome::Ok(text) => assert!(!text.trim().is_empty()),
            SseOutcome::CapacityExceeded => {
                panic!("post-prefix-cache-toggle SSE request unexpectedly returned 503")
            }
        }

        // 2d. Over-budget WARP_MODEL_FLAG_DRY_RUN during live traffic.
        let over_budget_dry_run = build_over_budget_dry_run_config(
            state.prober.vram_usable_bytes,
            inspected_spec.native_context_tokens,
        );

        let mut pool = SseWorkerPool::start(srv.addr, 2);
        pool.wait_for_additional_ok(2, Duration::from_secs(60))
            .await;

        let models_before = query_single_model(&engine);
        let metrics_before = engine.metrics().expect("metrics before live dry_run");
        let retries_before = pool.retry_503_count();

        let dry_err = reconfigure_async(&state, over_budget_dry_run.clone())
            .await
            .expect_err("over-budget DRY_RUN must return Err(ModelLoadError)");
        assert_eq!(dry_err.error.status(), sys::WARP_REFUSED_CAPACITY);
        assert_eq!(dry_err.result.feasible, 0);
        assert_eq!(dry_err.result.feasibility.feasible, 0);
        assert_eq!(
            dry_err.result.feasibility.infeasible_reason,
            sys::WARP_INFEASIBLE_VRAM_BUDGET as u32
        );
        assert!(
            dry_err.result.feasibility.vram_deficit_bytes > 0,
            "expected vram_deficit_bytes > 0: {:?}",
            dry_err.result.feasibility
        );
        assert!(
            dry_err.result.feasibility.max_achievable_context_tokens > 0
                && dry_err.result.feasibility.max_achievable_context_tokens
                    < inspected_spec.native_context_tokens,
            "expected 0 < max_achievable_context_tokens < {}: {:?}",
            inspected_spec.native_context_tokens,
            dry_err.result.feasibility
        );

        let models_after = query_single_model(&engine);
        let metrics_after = engine.metrics().expect("metrics after live dry_run");
        assert_model_info_unchanged(&models_before, &models_after, false);
        assert_metrics_unchanged(&metrics_before, &metrics_after, false);
        assert_eq!(state.admission_capacity(), 4);
        assert_eq!(model.max_context_tokens(), 16_384);

        pool.wait_for_additional_ok(2, Duration::from_secs(60))
            .await;
        assert_eq!(
            pool.retry_503_count(),
            retries_before,
            "DRY_RUN must never enter DRAINING_FOR_RECONFIG or cause 503s on live traffic"
        );
        let (dry_ok, _) = pool.stop_and_join().await;
        assert!(dry_ok >= 4);

        // Also verify exact full-field invariance of models_query() and metrics() when idle.
        engine
            .cache_clear(None)
            .expect("cache_clear before idle dry_run");
        wait_for_zero_leaks(srv.addr).await;
        let idle_models_before = query_single_model(&engine);
        let idle_metrics_before = engine.metrics().expect("idle metrics before dry_run");
        let idle_dry_err = reconfigure_async(&state, over_budget_dry_run)
            .await
            .expect_err("idle over-budget DRY_RUN must fail cleanly");
        assert_eq!(idle_dry_err.error.status(), sys::WARP_REFUSED_CAPACITY);
        assert_eq!(idle_dry_err.result.feasible, 0);
        assert_eq!(
            idle_dry_err.result.feasibility.infeasible_reason,
            sys::WARP_INFEASIBLE_VRAM_BUDGET as u32
        );
        assert!(idle_dry_err.result.feasibility.vram_deficit_bytes > 0);
        assert!(
            idle_dry_err
                .result
                .feasibility
                .max_achievable_context_tokens
                > 0
                && idle_dry_err
                    .result
                    .feasibility
                    .max_achievable_context_tokens
                    < inspected_spec.native_context_tokens
        );
        let idle_models_after = query_single_model(&engine);
        let idle_metrics_after = engine.metrics().expect("idle metrics after dry_run");
        assert_model_info_unchanged(&idle_models_before, &idle_models_after, true);
        assert_metrics_unchanged(&idle_metrics_before, &idle_metrics_after, true);

        // 2e. Synchronous HTTP 503 capacity_exceeded saturation + /metrics reconciliation.
        // Shrink engine max_batch 4 -> 2 while AppState::admission stays at 4 (monotonic),
        // ensuring excess concurrent requests hit C++ warp_submit() synchronously and trigger
        // WARP_REFUSED_CAPACITY (incrementing warp_engine_refused_capacity_total).
        let mut shrink_batch_cfg = WarpModelConfig::reconfigure(MODEL_ID);
        shrink_batch_cfg.max_batch = 2;
        let shrink_batch_res = reconfigure_async(&state, shrink_batch_cfg)
            .await
            .expect("shrink max_batch 4 -> 2 must succeed");
        assert_eq!(shrink_batch_res.max_batch, 2);
        assert_eq!(shrink_batch_res.max_context_tokens, 16_384);
        assert_eq!(state.admission_capacity(), 4);
        assert_eq!(query_single_model(&engine).max_batch, 2);

        let refused_before = engine
            .metrics()
            .expect("metrics before saturation")
            .refused_capacity_total;

        let (ready1_tx, ready1_rx) = oneshot::channel();
        let (ready2_tx, ready2_rx) = oneshot::channel();
        let addr1 = srv.addr;
        let addr2 = srv.addr;
        let healthy1 = tokio::spawn(async move {
            stream_sse_signaling_first_token(
                addr1,
                "Stream A: Count slowly from 1 to 200, writing one number per line with its English word.",
                128,
                ready1_tx,
            )
            .await
        });
        let healthy2 = tokio::spawn(async move {
            stream_sse_signaling_first_token(
                addr2,
                "Stream B: Count slowly from 1 to 200, writing one number per line with its English word.",
                128,
                ready2_tx,
            )
            .await
        });

        let healthy1 = await_stream_ready("healthy stream 1", ready1_rx, healthy1).await;
        let healthy2 = await_stream_ready("healthy stream 2", ready2_rx, healthy2).await;

        // Saturate beyond live max_batch = 2 with 4 simultaneous excess requests.
        let sat_barrier = Arc::new(Barrier::new(4));
        let mut excess_handles = Vec::with_capacity(4);
        for idx in 0..4usize {
            let addr = srv.addr;
            let sat_barrier = Arc::clone(&sat_barrier);
            excess_handles.push(tokio::spawn(async move {
                let mut stream = TcpStream::connect(addr).await.expect("connect");
                let _ = stream.set_nodelay(true);
                let payload = json!({
                    "model": MODEL_ID,
                    "messages": [{"role": "user", "content": format!("Excess request {idx}: hi.")}],
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "enable_thinking": false
                });
                sat_barrier.wait().await;
                write_http_request(
                    &mut stream,
                    addr,
                    "POST",
                    "/v1/chat/completions",
                    Some(&payload),
                )
                .await;
                let resp = read_http_response(stream).await;
                (resp.status, resp.body)
            }));
        }

        for handle in excess_handles {
            let (st, body) = handle.await.expect("excess task join");
            assert_eq!(
                st,
                503,
                "excess request must fail fast with 503: {}",
                String::from_utf8_lossy(&body)
            );
            assert_capacity_exceeded_body(&body);
        }

        // Healthy in-flight streams must complete cleanly without disruption.
        let out1 = healthy1.await.expect("healthy stream 1 join");
        let out2 = healthy2.await.expect("healthy stream 2 join");
        assert!(!out1.trim().is_empty());
        assert!(!out2.trim().is_empty());

        engine
            .cache_clear(None)
            .expect("cache_clear before final metrics reconciliation");
        wait_for_zero_leaks(srv.addr).await;

        let final_metrics = scrape_metrics(srv.addr).await;
        let final_engine_metrics = engine.metrics().expect("final engine metrics");
        let refused_total = metric_u64(&final_metrics, "warp_engine_refused_capacity_total");
        assert!(
            refused_total >= refused_before + 2,
            "expected warp_engine_refused_capacity_total >= {} (2 free Rust permits hitting C++ warp_submit), got {refused_total}",
            refused_before + 2
        );
        assert_eq!(
            metric_u64(&final_metrics, "warp_model_max_context_tokens"),
            16_384
        );
        assert_eq!(metric_u64(&final_metrics, "warp_model_max_batch"), 2);

        let engine_graphs_reserved = metric_u64(
            &final_metrics,
            "warp_engine_vram_cuda_graphs_reserved_bytes",
        );
        let model_graphs_reserved = metric_u64(&final_metrics, "warp_model_vram_graphs_bytes");
        assert_eq!(
            engine_graphs_reserved, model_graphs_reserved,
            "engine CUDA graph reservation must equal single-model graph bytes"
        );
        assert!(
            engine_graphs_reserved > 0,
            "expected captured CUDA graph reservation > 0 after generation traffic"
        );
        assert!(state.prober.cuda_graphs_pool_bytes > 0);
        assert!(
            engine_graphs_reserved <= state.prober.cuda_graphs_pool_bytes,
            "CUDA graphs reserved ({engine_graphs_reserved}) exceeded pool budget ({})",
            state.prober.cuda_graphs_pool_bytes
        );

        let final_reservoir_free =
            metric_u64(&final_metrics, "warp_engine_vram_reservoir_free_bytes");
        assert_eq!(
            final_reservoir_free, final_engine_metrics.vram_reservoir_free_bytes,
            "/metrics reservoir free bytes must match engine.metrics()"
        );
        assert_eq!(
            final_reservoir_free, 0,
            "cache_clear trims reservoir free pool to 0 bytes"
        );

        let final_mmu_overhead = metric_u64(&final_metrics, "warp_engine_vram_mmu_overhead_bytes");
        let final_pinned_ram = metric_u64(&final_metrics, "warp_engine_pinned_ram_current_bytes");
        assert!(
            final_mmu_overhead > 0,
            "expected warp_engine_vram_mmu_overhead_bytes > 0 with pinned staging/embeddings"
        );
        assert_eq!(
            final_mmu_overhead, final_engine_metrics.vram_mmu_overhead_bytes,
            "/metrics MMU overhead must match engine.metrics()"
        );
        assert!(
            final_mmu_overhead >= final_pinned_ram.div_ceil(512),
            "expected MMU overhead ({final_mmu_overhead}) >= ceil(pinned_ram / 512) ({})",
            final_pinned_ram.div_ceil(512)
        );

        assert_eq!(
            metric_u64(&final_metrics, "warp_engine_staging_leases_live"),
            0
        );
        assert_eq!(
            metric_u64(&final_metrics, "warp_engine_output_slabs_live"),
            0
        );
        assert_eq!(
            metric_u64(&final_metrics, "warp_engine_kv_swa_live_blocks"),
            0
        );
        assert_eq!(
            metric_u64(&final_metrics, "warp_engine_kv_global_live_blocks"),
            0
        );
        assert_eq!(metric_u64(&final_metrics, "warp_http_active_requests"), 0);

        let final_reservoir_used =
            metric_u64(&final_metrics, "warp_engine_vram_reservoir_used_bytes");
        let final_weights = metric_u64(&final_metrics, "warp_engine_vram_weights_bytes");
        let final_scratch = metric_u64(&final_metrics, "warp_engine_vram_scratch_bytes");
        let final_kv = metric_u64(&final_metrics, "warp_engine_vram_kv_bytes");
        assert_eq!(final_kv, 0);
        assert_eq!(
            final_reservoir_used,
            final_weights + final_scratch + final_kv,
            "reservoir used bytes must reconcile exactly with weights + scratch + kv"
        );
        assert_eq!(
            final_reservoir_used, baseline_reservoir_used,
            "reservoir used bytes must return to exact baseline after drain (0 leaked 2 MiB pages)"
        );
    }

    srv.stop().await;
}
