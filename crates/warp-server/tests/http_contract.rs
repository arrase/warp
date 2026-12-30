use std::collections::HashMap;
use std::fs;
use std::net::{IpAddr, Ipv4Addr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use http::{Method, Request, StatusCode, header};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, mpsc, oneshot};
use tower::ServiceExt;
use warp_ffi::{WarpError, sys};
use warp_security::{ApiError, DEFAULT_MAX_BODY_BYTES, SecurityConfig};
use warp_server::state::map_warp_error;
use warp_server::{
    AppState, CancelHandle, ChatCompletionRequest, ChatTemplateKwargsDto, ChunkDelta, EventFields,
    EventStreamRx, EventTopLogprobs, InferenceBackend, JsonSchemaFormatDto, LoadedModel, MockEvent,
    ModelHandle, ModelQueryEntry, PROMETHEUS_CONTENT_TYPE, PrepareInput, PreparedPrompt,
    ReasoningEffortDto, ResponseFormatDto, ServerMetrics, ServerRuntimeConfig, StopSequences,
    StreamOptionsDto, SubmitParams, ToolChoiceDto, Usage, build_router, serve_with_shutdown,
};
use warp_tokenizer::gemma4::{Gemma4Template, RenderOptions};
use warp_tokenizer::{
    ChatMessage, CompiledGrammar, ContentPart, ImageUrlPart, InputAudioPart, MessageContent,
    ResponseFormat, TokenizerError, ToolChoice, ToolDefinition, ToolFunctionDefinition,
};

struct StubModel {
    model_id: String,
    max_context_tokens: AtomicU32,
    vocab: Vec<Vec<u8>>,
    fail_with_fuel: bool,
    custom_template: Option<Gemma4Template>,
}

impl StubModel {
    fn new(model_id: &str) -> Self {
        let mut vocab = vec![Vec::new(); 120];
        vocab[1] = b"<eos>".to_vec();
        vocab[10] = b"Hello".to_vec();
        vocab[11] = b", ".to_vec();
        vocab[12] = b"world".to_vec();
        vocab[13] = b"!".to_vec();
        vocab[14] = b"STOP".to_vec();
        vocab[15] = b"after".to_vec();
        vocab[16] = b"think ".to_vec();
        vocab[17] = b"step".to_vec();
        vocab[18] = b"call:get_weather{city:".to_vec();
        vocab[19] = b"Madrid".to_vec();
        vocab[20] = b"}".to_vec();
        vocab[21] = b"call:broken{city:".to_vec();
        vocab[22] = b"thought".to_vec();
        vocab[23] = b"User:".to_vec();
        vocab[48] = b"<|tool_call>".to_vec();
        vocab[49] = b"<tool_call|>".to_vec();
        vocab[52] = b"<|\"|>".to_vec();
        vocab[100] = b"<|channel>".to_vec();
        vocab[101] = b"<channel|>".to_vec();
        vocab[106] = b"<turn|>".to_vec();
        vocab[107] = b"\n".to_vec();
        Self {
            model_id: model_id.to_owned(),
            max_context_tokens: AtomicU32::new(4096),
            vocab,
            fail_with_fuel: false,
            custom_template: None,
        }
    }
}

impl ModelHandle for StubModel {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_context_tokens(&self) -> u32 {
        self.max_context_tokens.load(Ordering::Acquire)
    }

    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn default_temperature(&self) -> f32 {
        0.0
    }

    fn default_top_k(&self) -> i32 {
        64
    }

    fn default_top_p(&self) -> f32 {
        0.95
    }

    fn prepare_request(
        &self,
        input: &PrepareInput,
        _is_cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedPrompt, TokenizerError> {
        let enable_thinking =
            input
                .enable_thinking
                .unwrap_or_else(|| match input.reasoning_effort {
                    Some(
                        ReasoningEffortDto::Low
                        | ReasoningEffortDto::Medium
                        | ReasoningEffortDto::High
                        | ReasoningEffortDto::Xhigh,
                    ) => true,
                    Some(ReasoningEffortDto::None | ReasoningEffortDto::Off) => false,
                    None => input.reasoning_budget_tokens.is_some_and(|b| b > 0),
                });
        let preserve_thinking = input.preserve_thinking.unwrap_or(false);
        if let Some(tpl) = &self.custom_template {
            let _ = tpl.render(
                &input.messages,
                input.tools.as_deref(),
                RenderOptions {
                    enable_thinking,
                    preserve_thinking,
                },
            )?;
        }
        if self.fail_with_fuel {
            return Err(TokenizerError::TemplateFuelExceeded);
        }
        Ok(PreparedPrompt {
            prompt_tokens: vec![2, 10, 11, 12],
            enable_thinking,
            reasoning_effort: input.reasoning_effort,
            prompt_opens_thought: false,
            image_spans: Vec::new(),
            audio_spans: Vec::new(),
            grammar: CompiledGrammar {
                matcher: None,
                lazy_tool_trigger: false,
                grammar_after_thought: enable_thinking,
                extra_logit_biases: Vec::new(),
            },
        })
    }

    fn token_bytes(&self, token_id: i32) -> &[u8] {
        usize::try_from(token_id)
            .ok()
            .and_then(|id| self.vocab.get(id))
            .map_or(&[], Vec::as_slice)
    }

    fn is_special_token(&self, token_id: i32) -> bool {
        matches!(token_id, 1 | 48 | 49 | 50 | 52 | 100 | 101 | 105 | 106)
    }
}

type SubmitHandler =
    Box<dyn Fn(&SubmitParams, mpsc::UnboundedSender<MockEvent>) + Send + Sync + 'static>;

struct MockBackend {
    model: Arc<StubModel>,
    refuse_capacity: AtomicBool,
    fail_models_query: AtomicBool,
    fail_engine_metrics: AtomicBool,
    fail_answer_now: AtomicBool,
    cancelled_ids: Mutex<Vec<u64>>,
    cancel_notify: Notify,
    answer_now_ids: Mutex<Vec<u64>>,
    submit_count: AtomicUsize,
    on_submit: Mutex<Option<SubmitHandler>>,
    models_snapshot: Mutex<Vec<ModelQueryEntry>>,
    metrics_snapshot: Mutex<sys::warp_engine_metrics_t>,
}

impl MockBackend {
    fn new(model: StubModel) -> Arc<Self> {
        let default_model_entry = ModelQueryEntry {
            model_id: model.model_id.clone(),
            residency: sys::WARP_RESIDENCY_VRAM_ACTIVE as u32,
            max_batch: 4,
            max_context_tokens: 4096,
            in_flight_requests: 0,
            vram_weights_bytes: 7_000_000_000,
            vram_kv_bytes: 1_000_000,
            vram_kv_budget_bytes: 2_684_354_560,
            vram_gdn_bytes: 0,
            vram_graphs_bytes: 67_108_864,
            pinned_ram_bytes: 1_500_000_000,
            host_mlocked_bytes: 0,
            host_parked_bytes: 0,
            is_mlocked: false,
            vram_moe_bytes: 8_589_934_592,
            moe_hot_experts: 2800,
            moe_total_experts: 3840,
            vision_mode: sys::WARP_VISION_MODE_ENCODER_REGION as u32,
            has_vision: true,
            has_audio: true,
            vram_vision_bytes: 0,
            pinned_vision_bytes: 1_145_588_832,
            ..Default::default()
        };
        let metrics = sys::warp_engine_metrics_t {
            decode_steps: 42,
            vram_weights_bytes: 7_000_000_000,
            pinned_ram_peak_bytes: 1_500_000_000,
            vram_scratch_bytes: 536_870_912,
            vram_cuda_graphs_reserved_bytes: 201_326_592,
            vram_cublaslt_workspace_bytes: 33_554_432,
            vram_cublaslt_reserved_bytes: 33_554_432,
            vram_mmu_overhead_bytes: 6_291_456,
            pinned_driver_ram_overhead_bytes: 41_943_040,
            vram_reservoir_used_bytes: 8_589_934_592,
            vram_reservoir_free_bytes: 1_073_741_824,
            host_parked_current_bytes: 0,
            host_parked_peak_bytes: 2_585_356_288,
            refused_capacity_total: 3,
            vram_moe_bytes: 8_589_934_592,
            spec_draft_tokens_total: 120,
            spec_accepted_tokens_total: 90,
            spec_verify_steps_total: 30,
            spec_suffix_hits_total: 12,
            spec_drafter_time_us: 4500,
            moe_gpu_time_us: 9000,
            moe_cpu_time_us: 6000,
            moe_cold_experts_total: 240,
            vision_images_total: 7,
            vision_encode_time_us: 12_345,
            encoder_borrow_count: 4,
            encoder_borrow_time_us: 8_900,
            audio_clips_total: 3,
            audio_encode_time_us: 4_567,
            gdn_snapshots_evacuated_total: 11,
            gdn_snapshots_restored_total: 9,
            gdn_snapshots_live: 4,
            gdn_snapshots_evicted_total: 2,
            gdn_snapshots_pinned_bytes: 268_435_456,
            ..Default::default()
        };
        Arc::new(Self {
            model: Arc::new(model),
            refuse_capacity: AtomicBool::new(false),
            fail_models_query: AtomicBool::new(false),
            fail_engine_metrics: AtomicBool::new(false),
            fail_answer_now: AtomicBool::new(false),
            cancelled_ids: Mutex::new(Vec::new()),
            cancel_notify: Notify::new(),
            answer_now_ids: Mutex::new(Vec::new()),
            submit_count: AtomicUsize::new(0),
            on_submit: Mutex::new(None),
            models_snapshot: Mutex::new(vec![default_model_entry]),
            metrics_snapshot: Mutex::new(metrics),
        })
    }

    fn set_submit_handler<F>(&self, f: F)
    where
        F: Fn(&SubmitParams, mpsc::UnboundedSender<MockEvent>) + Send + Sync + 'static,
    {
        *self.on_submit.lock().expect("lock") = Some(Box::new(f));
    }

    fn cancel(&self, request_id: u64) {
        self.cancelled_ids.lock().expect("lock").push(request_id);
        self.cancel_notify.notify_waiters();
    }

    fn answer_now(&self, request_id: u64) -> Result<(), ApiError> {
        if self.fail_answer_now.load(Ordering::Acquire) {
            return Err(ApiError::internal("simulated answer-now backend failure"));
        }
        self.answer_now_ids.lock().expect("lock").push(request_id);
        Ok(())
    }
}

fn token_event(
    token_id: i32,
    finished: bool,
    finish_reason: sys::warp_finish_reason_t,
) -> MockEvent {
    MockEvent {
        event: EventFields {
            token_id,
            logprob: -0.25,
            step_index: 0,
            status: sys::WARP_OK as u32,
            aux_u32: 0,
            flags: if finished {
                sys::WARP_EVENT_FLAG_FINISHED
            } else {
                sys::WARP_EVENT_FLAG_NONE
            },
            top_logprobs_count: 0,
            event_kind: sys::WARP_EVENT_TOKEN as u8,
            reasoning_phase: sys::WARP_PHASE_ANSWER as u8,
            finish_reason: finish_reason as u8,
        },
        top_logprobs: Vec::new(),
        classify_logits: Vec::new(),
        embed_floats: Vec::new(),
    }
}

/// Thin Arc-backed wrapper so `register_and_submit` can attach a real `CancelHandle::Backend`
/// pointing back to the shared `MockBackend`.
struct SharedMockBackend(Arc<MockBackend>);

impl InferenceBackend for SharedMockBackend {
    fn get_model(&self, model_id: &str) -> Option<Arc<dyn ModelHandle>> {
        if model_id == self.0.model.model_id {
            Some(Arc::clone(&self.0.model) as Arc<dyn ModelHandle>)
        } else {
            None
        }
    }

    fn models_query(&self) -> Result<Vec<ModelQueryEntry>, ApiError> {
        if self.0.fail_models_query.load(Ordering::Acquire) {
            return Err(ApiError::internal("simulated models_query failure"));
        }
        Ok(self.0.models_snapshot.lock().expect("lock").clone())
    }

    fn engine_metrics(&self) -> Result<sys::warp_engine_metrics_t, ApiError> {
        if self.0.fail_engine_metrics.load(Ordering::Acquire) {
            return Err(ApiError::internal("simulated engine_metrics failure"));
        }
        Ok(*self.0.metrics_snapshot.lock().expect("lock"))
    }

    fn register_and_submit(
        &self,
        params: SubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError> {
        self.0.submit_count.fetch_add(1, Ordering::AcqRel);
        if self.0.refuse_capacity.load(Ordering::Acquire) {
            return Err(ApiError::capacity_exceeded("engine queue full"));
        }
        let (tx, rx) = mpsc::unbounded_channel();
        if let Some(handler) = self.0.on_submit.lock().expect("lock").as_ref() {
            handler(&params, tx);
        } else {
            let _ = tx.send(token_event(10, false, sys::WARP_FINISH_NONE));
            let _ = tx.send(token_event(11, false, sys::WARP_FINISH_NONE));
            let _ = tx.send(token_event(12, false, sys::WARP_FINISH_NONE));
            let _ = tx.send(token_event(106, true, sys::WARP_FINISH_STOP));
        }

        let cancel_handle = CancelHandle::Backend {
            backend: Arc::new(SharedMockBackend(Arc::clone(&self.0))),
            request_id: params.request_id,
            active: true,
        };
        Ok((EventStreamRx::Mock(rx), cancel_handle))
    }

    fn unregister_stream(&self, _request_id: u64) {}

    fn cancel(&self, request_id: u64) {
        self.0.cancel(request_id);
    }

    fn answer_now(&self, request_id: u64) -> Result<(), ApiError> {
        self.0.answer_now(request_id)
    }
}

fn make_app(
    backend: Arc<MockBackend>,
    security_cfg: SecurityConfig,
    runtime_cfg: ServerRuntimeConfig,
) -> (axum::Router, Arc<AppState>) {
    let wrapped: Arc<dyn InferenceBackend> = Arc::new(SharedMockBackend(backend));
    let state =
        Arc::new(AppState::from_backend_for_test(wrapped, runtime_cfg).expect("build AppState"));
    let router = build_router(Arc::clone(&state), Arc::new(security_cfg));
    (router, state)
}

async fn read_json(resp: axum::response::Response) -> (StatusCode, Value) {
    let status = resp.status();
    let body = resp
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    let val: Value = serde_json::from_slice(&body).unwrap_or_else(|err| {
        panic!(
            "expected JSON body for status {status}, got '{}': {err}",
            String::from_utf8_lossy(&body)
        )
    });
    (status, val)
}

fn post_json_req(uri: &str, body: Value) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header(header::HOST, "127.0.0.1:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("build request")
}

#[tokio::test]
async fn security_auth_origin_host_content_type_and_body_limits() {
    let backend = MockBackend::new(StubModel::new("test-model"));

    // 1. Loopback with API key: /health and /metrics open, /v1/* requires Bearer token.
    let loopback_sec = SecurityConfig::new(
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        8080,
        Some("secret-token"),
        256,
    )
    .expect("valid loopback security config");
    let (app, _) = make_app(
        Arc::clone(&backend),
        loopback_sec,
        ServerRuntimeConfig::default(),
    );

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .header(header::HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(val["status"], "ok");

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header(header::HOST, "localhost:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(header::CONTENT_TYPE).unwrap(),
        PROMETHEUS_CONTENT_TYPE
    );

    // Missing API key -> 401 JSON
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header(header::HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);
    assert_eq!(val["error"]["code"], "invalid_api_key");

    // Cross-site / Origin / DNS rebinding Host -> 403 JSON
    for req in [
        Request::builder()
            .uri("/health")
            .header(header::HOST, "127.0.0.1:8080")
            .header("sec-fetch-site", "cross-site")
            .body(Body::empty())
            .unwrap(),
        Request::builder()
            .uri("/health")
            .header(header::HOST, "127.0.0.1:8080")
            .header(header::ORIGIN, "null")
            .body(Body::empty())
            .unwrap(),
        Request::builder()
            .uri("/health")
            .header(header::HOST, "127.0.0.1:8080")
            .header(header::ORIGIN, "file:///tmp/evil.html")
            .body(Body::empty())
            .unwrap(),
        Request::builder()
            .uri("/health")
            .header(header::HOST, "attacker.example:8080")
            .body(Body::empty())
            .unwrap(),
    ] {
        let resp = app.clone().oneshot(req).await.unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::FORBIDDEN);
        assert_eq!(val["error"]["type"], "forbidden_error");
    }

    // Wrong Content-Type -> 415 JSON
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::HOST, "127.0.0.1:8080")
                .header(header::AUTHORIZATION, "Bearer secret-token")
                .header(header::CONTENT_TYPE, "text/plain")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(val["error"]["code"], "unsupported_media_type");

    // Oversized body without Content-Length (chunked limit via Limited -> BytesRejection -> 413 JSON)
    let huge = "x".repeat(512);
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(header::HOST, "127.0.0.1:8080")
                .header(header::AUTHORIZATION, "Bearer secret-token")
                .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
                .body(Body::from(format!(
                    r#"{{"model":"test-model","messages":[{{"role":"user","content":"{huge}"}}]}}"#
                )))
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(val["error"]["code"], "payload_too_large");

    // 2. Non-loopback bind: /metrics requires API key, /health still open.
    let lan_sec = SecurityConfig::new(
        IpAddr::V4(Ipv4Addr::UNSPECIFIED),
        8080,
        Some("lan-key"),
        DEFAULT_MAX_BODY_BYTES,
    )
    .expect("valid lan security config");
    let (lan_app, _) = make_app(backend, lan_sec, ServerRuntimeConfig::default());

    let resp = lan_app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .header(header::HOST, "192.168.1.50:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = lan_app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header(header::HOST, "192.168.1.50:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, _) = read_json(resp).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    let resp = lan_app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header(header::HOST, "192.168.1.50:8080")
                .header(header::AUTHORIZATION, "Bearer lan-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn dto_validation_rejects_invalid_requests_before_backend() {
    let backend = MockBackend::new(StubModel::new("test-model"));
    let (app, _) = make_app(
        Arc::clone(&backend),
        SecurityConfig::default(),
        ServerRuntimeConfig::default(),
    );

    let bad_payloads = vec![
        // n != 1
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "n": 2}),
        // top_logprobs > 20
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "logprobs": true, "top_logprobs": 21}),
        // top_logprobs without logprobs=true
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "top_logprobs": 5}),
        // max_tokens == 0 and negative
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}),
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": -4}),
        // > 4 stop sequences
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stop": ["a", "b", "c", "d", "e"]}),
        // simultaneous tools + response_format json_schema
        json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}}
        }),
        // simultaneous tools + response_format json_object
        json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "response_format": {"type": "json_object"}
        }),
        // unsupported content part kind & capability-rejected image_url on text-only stub
        json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": [{"type": "video_url", "text": "x"}]}]
        }),
        json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]
        }),
        // invalid sampling ranges
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "temperature": -0.1}),
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "top_p": 0.0}),
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "top_p": 1.1}),
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "min_p": -0.5}),
        json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "min_p": 1.2}),
    ];

    for payload in bad_payloads {
        let resp = app
            .clone()
            .oneshot(post_json_req("/v1/chat/completions", payload.clone()))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "payload should fail: {payload}"
        );
        assert_eq!(val["error"]["type"], "invalid_request_error");
    }

    // Audio sent to an audio-incapable model must return HTTP 400 audio_not_supported.
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]}]
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(val["error"]["type"], "invalid_request_error");
    assert_eq!(val["error"]["code"], "audio_not_supported");

    // Unknown model -> 404
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({"model": "missing-model", "messages": [{"role": "user", "content": "hi"}]}),
        ))
        .await
        .unwrap();
    let (st, _) = read_json(resp).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // Backend must NEVER have been invoked for any rejected request!
    assert_eq!(backend.submit_count.load(Ordering::Acquire), 0);
}

#[tokio::test]
async fn template_fuel_abort_returns_clean_400() {
    let mut model = StubModel::new("test-model");
    model.custom_template = Some(
        Gemma4Template::new(
            r#"{% for i in range(100000) %}{% for j in range(100000) %}x{% endfor %}{% endfor %}"#,
        )
        .expect("template compiles"),
    );
    let backend = MockBackend::new(model);
    let (app, _) = make_app(
        Arc::clone(&backend),
        SecurityConfig::default(),
        ServerRuntimeConfig::default(),
    );

    let resp = app
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(val["error"]["code"], "template_fuel_exceeded");
    assert_eq!(backend.submit_count.load(Ordering::Acquire), 0);
}

#[tokio::test]
async fn ops_answer_now_404_models_and_metrics_render_all_23_engine_fields() {
    let backend = MockBackend::new(StubModel::new("gemma4:12b-it-qat"));
    let (app, _) = make_app(
        Arc::clone(&backend),
        SecurityConfig::default(),
        ServerRuntimeConfig::default(),
    );

    // Unknown answer-now -> 404 JSON
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/requests/chatcmpl-unknown/answer-now",
            json!({}),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_eq!(val["error"]["code"], "not_found");

    // GET /v1/models
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header(header::HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(val["object"], "list");
    assert_eq!(val["data"][0]["id"], "gemma4:12b-it-qat");

    // GET /metrics -> verify all 23 engine fields + per-model labels + HTTP metrics
    let resp = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header(header::HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(header::CACHE_CONTROL).unwrap(),
        "no-cache"
    );
    let body = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();

    for expected in [
        "warp_engine_decode_steps 42",
        "warp_engine_graph_launches",
        "warp_engine_eager_decode_launches",
        "warp_engine_captured_graph_count",
        "warp_engine_prefix_cache_hits",
        "warp_engine_prefix_cache_hit_tokens",
        "warp_engine_prefix_cache_misses",
        "warp_engine_kv_swa_live_blocks",
        "warp_engine_kv_global_live_blocks",
        "warp_engine_vram_weights_bytes 7000000000",
        "warp_engine_vram_kv_bytes",
        "warp_engine_pinned_ram_current_bytes",
        "warp_engine_pinned_ram_peak_bytes 1500000000",
        "warp_engine_staging_leases_live",
        "warp_engine_output_slabs_live",
        "warp_engine_spsc_occupancy",
        "warp_engine_spsc_backpressure_stalls",
        "warp_engine_eventfd_writes_total",
        "warp_engine_llg_validate_count",
        "warp_engine_llg_validate_p50_ns",
        "warp_engine_llg_mask_count",
        "warp_engine_llg_reject_count",
        "warp_engine_llg_ff_tokens_total",
        "warp_engine_vram_scratch_bytes 536870912",
        "warp_engine_vram_cuda_graphs_reserved_bytes 201326592",
        "warp_engine_vram_cublaslt_workspace_bytes 33554432",
        "warp_engine_vram_cublaslt_reserved_bytes 33554432",
        "warp_engine_vram_mmu_overhead_bytes 6291456",
        "warp_engine_pinned_driver_ram_overhead_bytes 41943040",
        "warp_engine_vram_reservoir_used_bytes 8589934592",
        "warp_engine_vram_reservoir_free_bytes 1073741824",
        "warp_engine_host_parked_current_bytes 0",
        "warp_engine_host_parked_peak_bytes 2585356288",
        "warp_engine_refused_capacity_total 3",
        "warp_engine_vram_moe_bytes 8589934592",
        "warp_engine_spec_draft_tokens_total 120",
        "warp_engine_spec_accepted_tokens_total 90",
        "warp_engine_spec_verify_steps_total 30",
        "warp_engine_spec_suffix_hits_total 12",
        "warp_engine_spec_drafter_time_us_total 4500",
        "warp_engine_moe_gpu_time_us_total 9000",
        "warp_engine_moe_cpu_time_us_total 6000",
        "warp_engine_moe_cold_experts_total 240",
        "warp_engine_vision_images_total 7",
        "warp_engine_vision_encode_time_us_total 12345",
        "warp_engine_encoder_borrow_count 4",
        "warp_engine_encoder_borrow_time_us_total 8900",
        "warp_engine_audio_clips_total 3",
        "warp_engine_audio_encode_time_us_total 4567",
        "warp_engine_gdn_snapshots_evacuated_total 11",
        "warp_engine_gdn_snapshots_restored_total 9",
        "warp_engine_gdn_snapshots_live 4",
        "warp_engine_gdn_snapshots_evicted_total 2",
        "warp_engine_gdn_snapshots_pinned_bytes 268435456",
        "warp_model_residency{model=\"gemma4:12b-it-qat\"} 1",
        "warp_model_vram_kv_budget_bytes{model=\"gemma4:12b-it-qat\"} 2684354560",
        "warp_model_vram_gdn_bytes{model=\"gemma4:12b-it-qat\"} 0",
        "warp_model_vram_graphs_bytes{model=\"gemma4:12b-it-qat\"} 67108864",
        "warp_model_host_parked_bytes{model=\"gemma4:12b-it-qat\"} 0",
        "warp_model_vram_moe_bytes{model=\"gemma4:12b-it-qat\"} 8589934592",
        "warp_model_moe_hot_experts{model=\"gemma4:12b-it-qat\"} 2800",
        "warp_model_moe_total_experts{model=\"gemma4:12b-it-qat\"} 3840",
        "warp_model_vision_mode{model=\"gemma4:12b-it-qat\"} 2",
        "warp_model_has_vision{model=\"gemma4:12b-it-qat\"} 1",
        "warp_model_has_audio{model=\"gemma4:12b-it-qat\"} 1",
        "warp_model_vram_vision_bytes{model=\"gemma4:12b-it-qat\"} 0",
        "warp_model_pinned_vision_bytes{model=\"gemma4:12b-it-qat\"} 1145588832",
        "warp_http_active_requests",
    ] {
        assert!(
            body.contains(expected),
            "missing metric '{expected}' in:\n{body}"
        );
    }
}

#[tokio::test]
async fn sse_streaming_include_usage_logprobs_and_non_streaming_tool_calls() {
    let backend = MockBackend::new(StubModel::new("test-model"));
    backend.set_submit_handler(|_params, tx| {
        let mut first = token_event(10, false, sys::WARP_FINISH_NONE);
        first.event.top_logprobs_count = 2;
        first.top_logprobs = vec![
            sys::warp_top_logprob_t {
                token_id: 10,
                logprob: -0.1,
            },
            sys::warp_top_logprob_t {
                token_id: 12,
                logprob: f32::NEG_INFINITY, // must be filtered cleanly
            },
        ];
        let mut forced_ff = token_event(12, false, sys::WARP_FINISH_NONE);
        forced_ff.event.flags |= sys::WARP_EVENT_FLAG_FORCED;
        forced_ff.event.logprob = 0.0;
        let _ = tx.send(first);
        let _ = tx.send(forced_ff);
        let _ = tx.send(token_event(106, true, sys::WARP_FINISH_STOP));
    });

    let (app, _) = make_app(
        Arc::clone(&backend),
        SecurityConfig::default(),
        ServerRuntimeConfig::default(),
    );

    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true,
                "stream_options": {"include_usage": true},
                "logprobs": true,
                "top_logprobs": 2
            }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(resp.headers().get("x-request-id").is_some());
    assert_eq!(resp.headers().get("x-accel-buffering").unwrap(), "no");

    let sse_text = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let data_lines: Vec<&str> = sse_text
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(*data_lines.last().unwrap(), "[DONE]");
    let frames: Vec<Value> = data_lines[..data_lines.len() - 1]
        .iter()
        .map(|s| serde_json::from_str(s).expect("valid SSE JSON"))
        .collect();
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(frames[1]["choices"][0]["delta"]["content"], "Hello");
    assert_eq!(
        frames[1]["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(frames[2]["choices"][0]["delta"]["content"], "world");
    assert!(
        frames[2]["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    let usage_frame = frames.last().unwrap();
    assert!(usage_frame["choices"].as_array().unwrap().is_empty());
    assert_eq!(usage_frame["usage"]["prompt_tokens"], 4);
    assert_eq!(usage_frame["usage"]["completion_tokens"], 3);

    // Non-streaming tool call: 1 complete tool call + 1 truncated incomplete tool call
    // -> incomplete excluded, message.content is None, finish_reason == "length" (truncated on 2nd).
    backend.set_submit_handler(|_params, tx| {
        for tok in [48, 18, 52, 19, 52, 20, 49, 48, 21, 52] {
            let _ = tx.send(token_event(tok, false, sys::WARP_FINISH_NONE));
        }
        let _ = tx.send(token_event(19, true, sys::WARP_FINISH_LENGTH));
    });
    let resp = app
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK);
    assert!(val["choices"][0]["message"]["content"].is_null());
    let calls = val["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    let args: HashMap<String, Value> =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args.get("city").unwrap(), "Madrid");
}

#[tokio::test]
async fn cancel_on_drop_and_capacity_exceeded_503_over_real_tcp() {
    let backend = MockBackend::new(StubModel::new("test-model"));
    let (hold_tx_slot, hold_rx_slot) = oneshot::channel::<mpsc::UnboundedSender<MockEvent>>();
    let hold_tx_slot = Arc::new(Mutex::new(Some(hold_tx_slot)));

    backend.set_submit_handler(move |_params, tx| {
        let _ = tx.send(token_event(10, false, sys::WARP_FINISH_NONE));
        if let Some(slot) = hold_tx_slot.lock().expect("lock").take() {
            let _ = slot.send(tx);
        }
    });

    let runtime_cfg = ServerRuntimeConfig {
        max_concurrency: 1,
        ..ServerRuntimeConfig::default()
    };
    let wrapped: Arc<dyn InferenceBackend> = Arc::new(SharedMockBackend(Arc::clone(&backend)));
    let state = Arc::new(AppState::from_backend_for_test(wrapped, runtime_cfg).unwrap());

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let security_cfg = Arc::new(SecurityConfig::default());
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    let server_state = Arc::clone(&state);
    let server_handle = tokio::spawn(async move {
        let _ = serve_with_shutdown(listener, server_state, security_cfg, async move {
            let _ = shutdown_rx.await;
        })
        .await;
    });

    // Open client 1 SSE stream and read initial frames so it holds the sole concurrency permit.
    let mut conn1 = TcpStream::connect(addr).await.unwrap();
    let body1 = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "slow"}],
        "stream": true
    })
    .to_string();
    let req1 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        addr.port(),
        body1.len(),
        body1
    );
    conn1.write_all(req1.as_bytes()).await.unwrap();
    let mut reader1 = BufReader::new(conn1);
    let mut status_line = String::new();
    reader1.read_line(&mut status_line).await.unwrap();
    assert!(
        status_line.starts_with("HTTP/1.1 200"),
        "expected HTTP/1.1 200 status line"
    );
    // Drain headers
    loop {
        let mut line = String::new();
        reader1.read_line(&mut line).await.unwrap();
        if line == "\r\n" || line == "\n" {
            break;
        }
    }
    // Wait until the stream producer channel is captured (request is actively streaming).
    let live_tx = tokio::time::timeout(Duration::from_secs(3), hold_rx_slot)
        .await
        .expect("timed out waiting for active stream")
        .unwrap();

    // Client 2 must immediately receive 503 capacity_exceeded while client 1 holds the permit.
    let mut conn2 = TcpStream::connect(addr).await.unwrap();
    let req2 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
        addr.port(),
        body1.len(),
        body1
    );
    conn2.write_all(req2.as_bytes()).await.unwrap();
    let mut resp2_raw = Vec::new();
    conn2.read_to_end(&mut resp2_raw).await.unwrap();
    let resp2_text = String::from_utf8_lossy(&resp2_raw);
    assert!(
        resp2_text.starts_with("HTTP/1.1 503"),
        "expected HTTP/1.1 503 response"
    );
    let json2: Value = serde_json::from_str(resp2_text.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(json2["error"]["code"], "capacity_exceeded");

    // Abruptly drop client 1 TCP connection and feed a token so Hyper detects broken pipe -> drop stream!
    drop(reader1);
    for _ in 0..8 {
        let _ = live_tx.send(token_event(11, false, sys::WARP_FINISH_NONE));
        tokio::time::sleep(Duration::from_millis(10)).await;
        if !backend.cancelled_ids.lock().expect("lock").is_empty() {
            break;
        }
    }
    assert!(
        !backend.cancelled_ids.lock().expect("lock").is_empty(),
        "dropping SSE TCP client must trigger backend.cancel()"
    );
    assert!(
        state.active_requests.read().expect("lock").is_empty(),
        "active_requests must be cleaned up on drop"
    );
    assert_eq!(
        state.admission_pipe_a.available_permits(),
        1,
        "admission permit must be returned on drop"
    );

    let _ = shutdown_tx.send(());
    server_handle.await.unwrap();
}

#[tokio::test]
async fn stop_sequence_and_backend_refused_capacity_and_active_answer_now() {
    let backend = MockBackend::new(StubModel::new("test-model"));
    backend.set_submit_handler(|_params, tx| {
        let _ = tx.send(token_event(10, false, sys::WARP_FINISH_NONE)); // "Hello"
        let _ = tx.send(token_event(14, false, sys::WARP_FINISH_NONE)); // "STOP"
        let _ = tx.send(token_event(15, true, sys::WARP_FINISH_STOP)); // "after"
    });
    let (app, state) = make_app(
        Arc::clone(&backend),
        SecurityConfig::default(),
        ServerRuntimeConfig::default(),
    );

    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stop": ["STOP"]
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(val["choices"][0]["message"]["content"], "Hello");
    assert_eq!(val["choices"][0]["finish_reason"], "stop");
    assert!(!backend.cancelled_ids.lock().expect("lock").is_empty());

    // Backend capacity refusal -> 503 capacity_exceeded and zero leaked active_requests
    backend.refuse_capacity.store(true, Ordering::Release);
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(val["error"]["code"], "capacity_exceeded");
    assert!(state.active_requests.read().expect("lock").is_empty());

    // Active answer-now returns 200 accepted and dispatches request_id to backend
    {
        state
            .active_requests
            .write()
            .expect("lock")
            .insert("chatcmpl-live-42".to_owned(), 42);
    }
    let resp = app
        .oneshot(post_json_req(
            "/v1/requests/chatcmpl-live-42/answer-now",
            json!({}),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(val["id"], "chatcmpl-live-42");
    assert_eq!(val["status"], "accepted");
    assert_eq!(*backend.answer_now_ids.lock().expect("lock"), vec![42]);
}

fn error_event(status: sys::warp_status_t) -> MockEvent {
    MockEvent {
        event: EventFields {
            token_id: -1,
            logprob: 0.0,
            step_index: 0,
            status: status as u32,
            aux_u32: 0,
            flags: sys::WARP_EVENT_FLAG_FINISHED,
            top_logprobs_count: 0,
            event_kind: sys::WARP_EVENT_ERROR as u8,
            reasoning_phase: sys::WARP_PHASE_ANSWER as u8,
            finish_reason: sys::WARP_FINISH_ERROR as u8,
        },
        top_logprobs: Vec::new(),
        classify_logits: Vec::new(),
        embed_floats: Vec::new(),
    }
}

fn complete_event(
    finish_reason: sys::warp_finish_reason_t,
    status: sys::warp_status_t,
) -> MockEvent {
    MockEvent {
        event: EventFields {
            token_id: -1,
            logprob: 0.0,
            step_index: 0,
            status: status as u32,
            aux_u32: 0,
            flags: sys::WARP_EVENT_FLAG_FINISHED,
            top_logprobs_count: 0,
            event_kind: sys::WARP_EVENT_COMPLETE as u8,
            reasoning_phase: sys::WARP_PHASE_ANSWER as u8,
            finish_reason: finish_reason as u8,
        },
        top_logprobs: Vec::new(),
        classify_logits: Vec::new(),
        embed_floats: Vec::new(),
    }
}

async fn read_sse_data_lines(resp: axum::response::Response) -> Vec<String> {
    let text = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    text.lines()
        .filter_map(|l| l.strip_prefix("data: ").map(str::to_owned))
        .collect()
}

#[tokio::test]
async fn engine_errors_and_unexpected_channel_drop_never_forge_stop() {
    let backend = MockBackend::new(StubModel::new("test-model"));
    let (app, state) = make_app(
        Arc::clone(&backend),
        SecurityConfig::default(),
        ServerRuntimeConfig::default(),
    );

    // 1. Non-streaming WARP_EVENT_ERROR (CUDA -> 500, capacity -> 503).
    backend.set_submit_handler(|_params, tx| {
        let _ = tx.send(token_event(10, false, sys::WARP_FINISH_NONE));
        let _ = tx.send(error_event(sys::WARP_ERR_CUDA));
    });
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(val["error"]["code"], "internal_error");

    backend.set_submit_handler(|_params, tx| {
        let _ = tx.send(error_event(sys::WARP_REFUSED_CAPACITY));
    });
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(val["error"]["code"], "capacity_exceeded");

    // 2. Non-streaming WARP_EVENT_COMPLETE with WARP_FINISH_ERROR / WARP_FINISH_CANCELLED -> 500.
    for finish in [sys::WARP_FINISH_ERROR, sys::WARP_FINISH_CANCELLED] {
        backend.set_submit_handler(move |_params, tx| {
            let _ = tx.send(token_event(10, false, sys::WARP_FINISH_NONE));
            let _ = tx.send(complete_event(finish, sys::WARP_OK));
        });
        let resp = app
            .clone()
            .oneshot(post_json_req(
                "/v1/chat/completions",
                json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}),
            ))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(val["error"]["message"].is_string());
    }

    // 3. Non-streaming unexpected channel drop without terminal event -> 500.
    backend.set_submit_handler(|_params, tx| {
        let _ = tx.send(token_event(10, false, sys::WARP_FINISH_NONE));
        drop(tx);
    });
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        val["error"]["message"]
            .as_str()
            .unwrap()
            .contains("terminated unexpectedly")
    );

    // 4. Streaming SSE WARP_EVENT_ERROR -> emits data: {"error":...}, never finish_reason: "stop".
    backend.set_submit_handler(|_params, tx| {
        let _ = tx.send(token_event(10, false, sys::WARP_FINISH_NONE));
        let _ = tx.send(error_event(sys::WARP_REFUSED_CAPACITY));
    });
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": true}),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let data_lines = read_sse_data_lines(resp).await;
    assert!(!data_lines.iter().any(|l| l == "[DONE]"));
    let frames: Vec<Value> = data_lines
        .iter()
        .map(|s| serde_json::from_str(s).expect("valid SSE JSON"))
        .collect();
    assert!(
        !frames
            .iter()
            .any(|f| f["choices"][0]["finish_reason"] == "stop")
    );
    let err_frame = frames.last().expect("error frame");
    assert_eq!(err_frame["error"]["code"], "capacity_exceeded");

    // 5. Streaming SSE WARP_EVENT_COMPLETE with WARP_FINISH_CANCELLED -> emits error frame.
    backend.set_submit_handler(|_params, tx| {
        let _ = tx.send(complete_event(sys::WARP_FINISH_CANCELLED, sys::WARP_OK));
    });
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": true}),
        ))
        .await
        .unwrap();
    let data_lines = read_sse_data_lines(resp).await;
    let frames: Vec<Value> = data_lines
        .iter()
        .map(|s| serde_json::from_str(s).expect("valid SSE JSON"))
        .collect();
    assert!(
        !frames
            .iter()
            .any(|f| f["choices"][0]["finish_reason"] == "stop")
    );
    assert!(frames.last().unwrap()["error"].is_object());

    // 6. Streaming SSE unexpected channel drop -> emits error frame, no forged stop.
    backend.set_submit_handler(|_params, tx| {
        let _ = tx.send(token_event(10, false, sys::WARP_FINISH_NONE));
        drop(tx);
    });
    let resp = app
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": true}),
        ))
        .await
        .unwrap();
    let data_lines = read_sse_data_lines(resp).await;
    let frames: Vec<Value> = data_lines
        .iter()
        .map(|s| serde_json::from_str(s).expect("valid SSE JSON"))
        .collect();
    assert!(
        !frames
            .iter()
            .any(|f| f["choices"][0]["finish_reason"] == "stop")
    );
    let err_frame = frames.last().expect("error frame");
    assert!(
        err_frame["error"]["message"]
            .as_str()
            .unwrap()
            .contains("terminated unexpectedly")
    );
    assert!(state.active_requests.read().expect("lock").is_empty());
    assert_eq!(
        state.admission_pipe_a.available_permits(),
        ServerRuntimeConfig::default().max_concurrency
    );
}

#[tokio::test]
async fn logprobs_exclude_framing_control_and_stop_suppressed_tokens() {
    let backend = MockBackend::new(StubModel::new("test-model"));
    let (app, _) = make_app(
        Arc::clone(&backend),
        SecurityConfig::default(),
        ServerRuntimeConfig::default(),
    );

    // 1. Non-streaming: `<|channel>thought\n<channel|>HelloSTOPafter` with stop=["STOP"].
    backend.set_submit_handler(|_params, tx| {
        for tok in [100, 22, 107, 101, 10, 14, 15] {
            let _ = tx.send(token_event(tok, false, sys::WARP_FINISH_NONE));
        }
        let _ = tx.send(token_event(106, true, sys::WARP_FINISH_STOP));
    });
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "logprobs": true,
                "stop": ["STOP"]
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(val["choices"][0]["message"]["content"], "Hello");
    let lp_tokens: Vec<&str> = val["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["token"].as_str().unwrap())
        .collect();
    assert_eq!(lp_tokens, vec!["Hello"]);

    // 2. Streaming SSE: `<|channel>thought\n<channel|>Hello\nUser:after` with stop=["\nUser:"].
    backend.set_submit_handler(|_params, tx| {
        for tok in [100, 22, 107, 101, 10, 107, 23, 15] {
            let _ = tx.send(token_event(tok, false, sys::WARP_FINISH_NONE));
        }
        let _ = tx.send(token_event(106, true, sys::WARP_FINISH_STOP));
    });
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true,
                "logprobs": true,
                "stop": ["\nUser:"]
            }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let data_lines = read_sse_data_lines(resp).await;
    assert_eq!(data_lines.last().unwrap(), "[DONE]");
    let frames: Vec<Value> = data_lines[..data_lines.len() - 1]
        .iter()
        .map(|s| serde_json::from_str(s).expect("valid SSE JSON"))
        .collect();
    let mut streamed_content = String::new();
    let mut streamed_lp_tokens = Vec::new();
    for frame in &frames {
        if let Some(c) = frame["choices"][0]["delta"]["content"].as_str() {
            streamed_content.push_str(c);
        }
        if let Some(arr) = frame["choices"][0]["logprobs"]["content"].as_array() {
            for item in arr {
                streamed_lp_tokens.push(item["token"].as_str().unwrap().to_owned());
            }
        }
    }
    assert_eq!(streamed_content, "Hello");
    assert_eq!(streamed_lp_tokens, vec!["Hello"]);
    let final_choice = &frames.last().unwrap()["choices"][0];
    assert_eq!(final_choice["finish_reason"], "stop");
    assert!(
        final_choice["logprobs"].is_null(),
        "final finish_reason chunk must not carry orphan logprobs: {final_choice}"
    );

    // 3. WARP_FINISH_GRAMMAR_STOP on `<turn|>` excludes `<turn|>` from logprobs.
    backend.set_submit_handler(|_params, tx| {
        let _ = tx.send(token_event(10, false, sys::WARP_FINISH_NONE));
        let _ = tx.send(token_event(20, false, sys::WARP_FINISH_NONE));
        let _ = tx.send(token_event(106, true, sys::WARP_FINISH_GRAMMAR_STOP));
    });
    let resp = app
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "logprobs": true
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK);
    let lp_tokens: Vec<&str> = val["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["token"].as_str().unwrap())
        .collect();
    assert_eq!(lp_tokens, vec!["Hello", "}"]);
}

#[tokio::test]
async fn sse_stop_matcher_zero_holdback_and_multi_token_split_match() {
    let backend = MockBackend::new(StubModel::new("test-model"));
    let (tx_slot, rx_slot) = oneshot::channel::<mpsc::UnboundedSender<MockEvent>>();
    let tx_slot = Arc::new(Mutex::new(Some(tx_slot)));

    backend.set_submit_handler(move |_params, tx| {
        // Send a single 5-byte token ("Hello") and hold the channel open!
        let _ = tx.send(token_event(10, false, sys::WARP_FINISH_NONE));
        if let Some(slot) = tx_slot.lock().expect("lock").take() {
            let _ = slot.send(tx);
        }
    });

    let wrapped: Arc<dyn InferenceBackend> = Arc::new(SharedMockBackend(Arc::clone(&backend)));
    let state =
        Arc::new(AppState::from_backend_for_test(wrapped, ServerRuntimeConfig::default()).unwrap());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let server_handle = tokio::spawn(async move {
        let _ = serve_with_shutdown(
            listener,
            state,
            Arc::new(SecurityConfig::default()),
            async move {
                let _ = shutdown_rx.await;
            },
        )
        .await;
    });

    let mut conn = TcpStream::connect(addr).await.unwrap();
    let body = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
        "stop": ["THIS_IS_A_30_BYTE_STOP_SEQ_123", "\nUser:"]
    })
    .to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        addr.port(),
        body.len(),
        body
    );
    conn.write_all(req.as_bytes()).await.unwrap();
    let mut reader = BufReader::new(conn);

    // Drain status + headers.
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        if line == "\r\n" || line == "\n" {
            break;
        }
    }

    let live_tx = tokio::time::timeout(Duration::from_secs(2), rx_slot)
        .await
        .expect("producer captured")
        .unwrap();

    // "Hello" (5 bytes) must arrive immediately even with a 30-byte stop sequence configured!
    let mut saw_hello = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while tokio::time::Instant::now() < deadline {
        let mut line = String::new();
        let n = tokio::time::timeout(Duration::from_secs(1), reader.read_line(&mut line))
            .await
            .expect("0-byte holdback must deliver 'Hello' without waiting for more tokens")
            .unwrap();
        assert!(n > 0);
        if let Some(json_str) = line.trim().strip_prefix("data: ")
            && let Ok(val) = serde_json::from_str::<Value>(json_str)
            && val["choices"][0]["delta"]["content"] == "Hello"
        {
            saw_hello = true;
            break;
        }
    }
    assert!(
        saw_hello,
        "expected immediate 'Hello' delta with 0-byte holdback"
    );

    // Now send split stop sequence `"\n"` + `"User:"` + `"after"` and verify clean stop!
    let _ = live_tx.send(token_event(107, false, sys::WARP_FINISH_NONE)); // "\n"
    let _ = live_tx.send(token_event(23, false, sys::WARP_FINISH_NONE)); // "User:"
    let _ = live_tx.send(token_event(15, true, sys::WARP_FINISH_STOP)); // "after"

    let mut remaining_content = String::new();
    let mut saw_done = false;
    while tokio::time::Instant::now() < deadline {
        let mut line = String::new();
        let n = tokio::time::timeout(Duration::from_secs(2), reader.read_line(&mut line))
            .await
            .expect("stream finishes on split stop sequence")
            .unwrap();
        if n == 0 {
            break;
        }
        if let Some(data) = line.trim().strip_prefix("data: ") {
            if data == "[DONE]" {
                saw_done = true;
                break;
            }
            if let Ok(val) = serde_json::from_str::<Value>(data)
                && let Some(c) = val["choices"][0]["delta"]["content"].as_str()
            {
                remaining_content.push_str(c);
            }
        }
    }
    assert!(saw_done);
    assert!(
        remaining_content.is_empty(),
        "split stop sequence must suppress '\\n', 'User:', and trailing tokens ({} unexpected bytes)",
        remaining_content.len()
    );

    let _ = shutdown_tx.send(());
    server_handle.await.unwrap();
}

#[test]
fn server_metrics_concurrent_active_requests_ends_at_exact_zero() {
    let metrics = Arc::new(ServerMetrics::new());
    let mut handles = Vec::new();
    for _ in 0..16 {
        let m = Arc::clone(&metrics);
        handles.push(std::thread::spawn(move || {
            for _ in 0..2_000 {
                m.inc_active_requests();
                std::hint::black_box(());
                m.dec_active_requests();
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread");
    }

    let rendered = metrics.render(&sys::warp_engine_metrics_t::default(), &[]);
    assert!(
        rendered.contains("# HELP warp_http_active_requests"),
        "missing HELP line in:\n{rendered}"
    );
    assert_eq!(
        rendered
            .matches("# TYPE warp_http_active_requests gauge")
            .count(),
        1,
        "expected exactly one TYPE declaration in:\n{rendered}"
    );
    assert!(
        rendered.contains("\nwarp_http_active_requests 0\n")
            || rendered.starts_with("warp_http_active_requests 0\n"),
        "expected exact 0 active requests in:\n{rendered}"
    );
}

fn minimal_chat_req() -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .expect("minimal request deserializes")
}

fn sample_tool(name: &str) -> ToolDefinition {
    ToolDefinition {
        kind: "function".to_owned(),
        function: ToolFunctionDefinition {
            name: name.to_owned(),
            description: Some("sample tool".to_owned()),
            parameters: Some(json!({"type": "object", "properties": {}})),
        },
    }
}

#[test]
fn dto_validation_covers_all_fields_bounds_and_helpers() {
    // ToolChoiceDto deserialization + conversion + invalid cases.
    let tc_auto: ToolChoiceDto = serde_json::from_value(json!("auto")).unwrap();
    let tc_req: ToolChoiceDto = serde_json::from_value(json!("required")).unwrap();
    let tc_none: ToolChoiceDto = serde_json::from_value(json!("none")).unwrap();
    let tc_named: ToolChoiceDto = serde_json::from_value(json!({
        "type": "function",
        "function": {"name": "get_weather"}
    }))
    .unwrap();
    assert_eq!(tc_auto.to_tokenizer_choice(), ToolChoice::Auto);
    assert_eq!(tc_req.to_tokenizer_choice(), ToolChoice::Required);
    assert_eq!(tc_none.to_tokenizer_choice(), ToolChoice::None);
    assert_eq!(
        tc_named.to_tokenizer_choice(),
        ToolChoice::Named("get_weather".to_owned())
    );
    assert!(serde_json::from_value::<ToolChoiceDto>(json!("bogus")).is_err());
    assert!(
        serde_json::from_value::<ToolChoiceDto>(json!({
            "type": "tool",
            "function": {"name": "x"}
        }))
        .is_err()
    );
    assert!(
        serde_json::from_value::<ToolChoiceDto>(json!({
            "type": "function",
            "function": {"name": "   "}
        }))
        .is_err()
    );

    // ResponseFormatDto helpers.
    let rf_text = ResponseFormatDto::Text;
    let rf_obj = ResponseFormatDto::JsonObject;
    let rf_schema = ResponseFormatDto::JsonSchema {
        json_schema: JsonSchemaFormatDto {
            name: Some("s".to_owned()),
            description: Some("d".to_owned()),
            schema: json!({"type": "object"}),
            strict: Some(true),
        },
    };
    assert!(!rf_text.is_structured());
    assert!(rf_obj.is_structured());
    assert!(rf_schema.is_structured());
    assert_eq!(rf_text.to_tokenizer_format(), ResponseFormat::Text);
    assert_eq!(rf_obj.to_tokenizer_format(), ResponseFormat::JsonObject);
    assert_eq!(
        rf_schema.to_tokenizer_format(),
        ResponseFormat::JsonSchema {
            schema: json!({"type": "object"})
        }
    );

    // ReasoningEffortDto::to_raw and case-insensitive deserialization.
    assert_eq!(
        ReasoningEffortDto::None.to_raw(),
        sys::WARP_REASONING_EFFORT_NONE
    );
    assert_eq!(
        ReasoningEffortDto::Off.to_raw(),
        sys::WARP_REASONING_EFFORT_NONE
    );
    assert_eq!(
        ReasoningEffortDto::Low.to_raw(),
        sys::WARP_REASONING_EFFORT_LOW
    );
    assert_eq!(
        ReasoningEffortDto::Medium.to_raw(),
        sys::WARP_REASONING_EFFORT_MEDIUM
    );
    assert_eq!(
        ReasoningEffortDto::High.to_raw(),
        sys::WARP_REASONING_EFFORT_HIGH
    );
    assert_eq!(
        ReasoningEffortDto::Xhigh.to_raw(),
        sys::WARP_REASONING_EFFORT_XHIGH
    );
    assert_eq!(
        serde_json::from_str::<ReasoningEffortDto>("\"XHIGH\"").unwrap(),
        ReasoningEffortDto::Xhigh
    );
    assert_eq!(
        serde_json::from_str::<ReasoningEffortDto>("\"Off\"").unwrap(),
        ReasoningEffortDto::Off
    );
    assert!(serde_json::from_str::<ReasoningEffortDto>("\"ultra\"").is_err());

    // StopSequences::into_vec.
    assert_eq!(
        StopSequences::Single("END".to_owned()).into_vec(),
        vec!["END"]
    );
    assert_eq!(
        StopSequences::Multiple(vec!["A".to_owned(), "B".to_owned()]).into_vec(),
        vec!["A", "B"]
    );

    // Model / messages / content parts / n validation.
    let mut r = minimal_chat_req();
    r.model = "   ".to_owned();
    assert_eq!(r.validate().unwrap_err().status, StatusCode::BAD_REQUEST);

    let mut r = minimal_chat_req();
    r.messages.clear();
    assert_eq!(r.validate().unwrap_err().status, StatusCode::BAD_REQUEST);

    let mut r = minimal_chat_req();
    r.messages[0].role = "admin".to_owned();
    assert_eq!(r.validate().unwrap_err().status, StatusCode::BAD_REQUEST);

    let mut r = minimal_chat_req();
    r.messages[0].content = Some(MessageContent::Parts(vec![ContentPart {
        kind: "image_url".to_owned(),
        text: None,
        image_url: None,
        input_audio: None,
    }]));
    assert_eq!(r.validate().unwrap_err().status, StatusCode::BAD_REQUEST);

    let mut r = minimal_chat_req();
    r.messages[0].content = Some(MessageContent::Parts(vec![ContentPart {
        kind: "image_url".to_owned(),
        text: None,
        image_url: Some(ImageUrlPart {
            url: "   ".to_owned(),
            detail: None,
        }),
        input_audio: None,
    }]));
    assert_eq!(r.validate().unwrap_err().status, StatusCode::BAD_REQUEST);

    let mut r = minimal_chat_req();
    r.messages[0].role = "assistant".to_owned();
    r.messages[0].content = Some(MessageContent::Parts(vec![ContentPart {
        kind: "image_url".to_owned(),
        text: None,
        image_url: Some(ImageUrlPart {
            url: "data:image/png;base64,AAAA".to_owned(),
            detail: None,
        }),
        input_audio: None,
    }]));
    assert_eq!(r.validate().unwrap_err().status, StatusCode::BAD_REQUEST);

    let mut r = minimal_chat_req();
    r.messages[0].content = Some(MessageContent::Parts(vec![ContentPart {
        kind: "image_url".to_owned(),
        text: None,
        image_url: Some(ImageUrlPart {
            url: "data:image/png;base64,AAAA".to_owned(),
            detail: None,
        }),
        input_audio: None,
    }]));
    assert!(r.validate().is_ok());
    assert!(r.has_image_parts());
    assert!(!r.has_audio_parts());
    assert_eq!(r.count_image_parts(), 1);
    assert_eq!(r.count_audio_parts(), 0);

    // input_audio DTO validation: missing body, blank data, disallowed role, valid user & tool.
    let mut r = minimal_chat_req();
    r.messages[0].content = Some(MessageContent::Parts(vec![ContentPart {
        kind: "input_audio".to_owned(),
        text: None,
        image_url: None,
        input_audio: None,
    }]));
    assert_eq!(r.validate().unwrap_err().status, StatusCode::BAD_REQUEST);

    let mut r = minimal_chat_req();
    r.messages[0].content = Some(MessageContent::Parts(vec![ContentPart {
        kind: "input_audio".to_owned(),
        text: None,
        image_url: None,
        input_audio: Some(InputAudioPart {
            data: "   ".to_owned(),
            format: Some("wav".to_owned()),
        }),
    }]));
    assert_eq!(r.validate().unwrap_err().status, StatusCode::BAD_REQUEST);

    let mut r = minimal_chat_req();
    r.messages[0].role = "assistant".to_owned();
    r.messages[0].content = Some(MessageContent::Parts(vec![ContentPart {
        kind: "input_audio".to_owned(),
        text: None,
        image_url: None,
        input_audio: Some(InputAudioPart {
            data: "AAAA".to_owned(),
            format: Some("wav".to_owned()),
        }),
    }]));
    assert_eq!(r.validate().unwrap_err().status, StatusCode::BAD_REQUEST);

    let mut r = minimal_chat_req();
    r.messages[0].content = Some(MessageContent::Parts(vec![ContentPart {
        kind: "input_audio".to_owned(),
        text: None,
        image_url: None,
        input_audio: Some(InputAudioPart {
            data: "AAAA".to_owned(),
            format: Some("wav".to_owned()),
        }),
    }]));
    r.messages.push(ChatMessage {
        role: "tool".to_owned(),
        content: Some(MessageContent::Parts(vec![ContentPart {
            kind: "input_audio".to_owned(),
            text: None,
            image_url: None,
            input_audio: Some(InputAudioPart {
                data: "BBBBBBBB".to_owned(),
                format: None,
            }),
        }])),
        name: None,
        tool_call_id: Some("call_0".to_owned()),
        tool_calls: None,
        reasoning: None,
        reasoning_content: None,
    });
    assert!(r.validate().is_ok());
    assert!(r.has_audio_parts());
    assert_eq!(r.count_audio_parts(), 2);

    let mut r = minimal_chat_req();
    r.messages[0].content = Some(MessageContent::Parts(vec![ContentPart {
        kind: "text".to_owned(),
        text: None,
        image_url: None,
        input_audio: None,
    }]));
    assert_eq!(r.validate().unwrap_err().status, StatusCode::BAD_REQUEST);

    let mut r = minimal_chat_req();
    r.messages[0].content = Some(MessageContent::Parts(vec![ContentPart {
        kind: "text".to_owned(),
        text: Some("ok part".to_owned()),
        image_url: None,
        input_audio: None,
    }]));
    assert!(r.validate().is_ok());
    assert!(!r.has_image_parts());

    let mut r = minimal_chat_req();
    r.n = Some(2);
    assert_eq!(r.validate().unwrap_err().status, StatusCode::BAD_REQUEST);
    r.n = Some(1);
    assert!(r.validate().is_ok());

    // max_tokens and max_completion_tokens bounds + precedence.
    for bad in [0, -5, i64::from(i32::MAX) + 1] {
        let mut r = minimal_chat_req();
        r.max_tokens = Some(bad);
        assert!(r.validate().is_err());

        let mut r2 = minimal_chat_req();
        r2.max_completion_tokens = Some(bad);
        assert!(r2.validate().is_err());
    }
    let mut r = minimal_chat_req();
    r.max_tokens = Some(100);
    r.max_completion_tokens = Some(250);
    assert_eq!(r.validate().unwrap().max_new_tokens, Some(250));

    // Sampling parameter bounds.
    for bad_temp in [-0.1f32, f32::NAN, f32::INFINITY] {
        let mut r = minimal_chat_req();
        r.temperature = Some(bad_temp);
        assert!(r.validate().is_err());
    }
    for bad_top_p in [0.0f32, -0.5, 1.01, f32::NAN] {
        let mut r = minimal_chat_req();
        r.top_p = Some(bad_top_p);
        assert!(r.validate().is_err());
    }
    let mut r = minimal_chat_req();
    r.top_k = Some(-1);
    assert!(r.validate().is_err());

    for bad_min_p in [-0.01f32, 1.01, f32::NAN] {
        let mut r = minimal_chat_req();
        r.min_p = Some(bad_min_p);
        assert!(r.validate().is_err());
    }
    let mut r = minimal_chat_req();
    r.temperature = Some(0.0);
    r.top_p = Some(1.0);
    r.top_k = Some(0);
    r.min_p = Some(0.05);
    r.seed = Some(42);
    assert!(r.validate().is_ok());

    // Reasoning parameters negative bounds.
    for field in 0..4 {
        let mut r = minimal_chat_req();
        match field {
            0 => r.reasoning_budget_tokens = Some(-1),
            1 => r.answer_room = Some(-1),
            2 => r.soft_stop_tokens = Some(-1),
            _ => r.thinking_loop_tokens = Some(-1),
        }
        assert!(r.validate().is_err());
    }

    // logprobs / top_logprobs bounds.
    let mut r = minimal_chat_req();
    r.top_logprobs = Some(1);
    assert!(r.validate().is_err());
    r.logprobs = Some(true);
    r.top_logprobs = Some(-1);
    assert!(r.validate().is_err());
    r.top_logprobs = Some(21);
    assert!(r.validate().is_err());
    r.top_logprobs = Some(5);
    let vp = r.validate().unwrap();
    assert!(vp.include_logprobs);
    assert_eq!(vp.top_logprobs, 5);

    // stop sequences validation.
    let mut r = minimal_chat_req();
    r.stop = Some(StopSequences::Single(String::new()));
    assert!(r.validate().is_err());
    r.stop = Some(StopSequences::Multiple(vec![
        "a".into(),
        "b".into(),
        "c".into(),
        "d".into(),
        "e".into(),
    ]));
    assert!(r.validate().is_err());
    r.stop = Some(StopSequences::Multiple(vec!["a".into(), String::new()]));
    assert!(r.validate().is_err());
    r.stop = Some(StopSequences::Single("STOP".into()));
    assert!(r.validate().is_ok());

    // logit_bias validation (non-int, negative, non-finite, valid).
    for (k, v) in [
        ("not_an_int", 1.0f32),
        ("-5", 1.0),
        ("10", f32::NAN),
        ("10", f32::INFINITY),
    ] {
        let mut r = minimal_chat_req();
        r.logit_bias = Some(HashMap::from([(k.to_owned(), v)]));
        assert!(r.validate().is_err());
    }
    let mut r = minimal_chat_req();
    r.logit_bias = Some(HashMap::from([("7".to_owned(), -2.5)]));
    let vp = r.validate().unwrap();
    assert_eq!(vp.user_logit_biases.len(), 1);
    assert_eq!(vp.user_logit_biases[0].token_id, 7);

    // tools + tool_choice + response_format combinations.
    let mut r = minimal_chat_req();
    r.tools = Some(vec![ToolDefinition {
        kind: "retrieval".to_owned(),
        function: ToolFunctionDefinition {
            name: "f".to_owned(),
            description: None,
            parameters: None,
        },
    }]);
    assert!(r.validate().is_err());

    let mut r = minimal_chat_req();
    r.tools = Some(vec![sample_tool("weather")]);
    r.response_format = Some(ResponseFormatDto::JsonObject);
    assert!(r.validate().is_err());
    r.response_format = Some(ResponseFormatDto::Text);
    assert!(r.validate().is_ok());

    let mut r = minimal_chat_req();
    r.tool_choice = Some(ToolChoiceDto::Required);
    assert!(r.validate().is_err());
    r.tool_choice = Some(ToolChoiceDto::Named("weather".to_owned()));
    assert!(r.validate().is_err());
    r.tools = Some(vec![sample_tool("other")]);
    assert!(r.validate().is_err());
    r.tools = Some(vec![sample_tool("weather")]);
    assert!(r.validate().is_ok());

    // Thinking / preserve_thinking / stream_options / parallel_tool_calls resolution.
    let mut r = minimal_chat_req();
    assert!(!r.resolved_enable_thinking());
    assert!(!r.resolved_preserve_thinking());
    r.reasoning_budget_tokens = Some(128);
    assert!(r.resolved_enable_thinking());
    r.reasoning_effort = Some(ReasoningEffortDto::None);
    assert!(!r.resolved_enable_thinking());
    r.reasoning_effort = Some(ReasoningEffortDto::Off);
    assert!(!r.resolved_enable_thinking());
    r.reasoning_effort = Some(ReasoningEffortDto::High);
    assert!(r.resolved_enable_thinking());
    r.reasoning_effort = Some(ReasoningEffortDto::Xhigh);
    assert!(r.resolved_enable_thinking());
    r.chat_template_kwargs = Some(ChatTemplateKwargsDto {
        enable_thinking: Some(false),
        preserve_thinking: Some(true),
    });
    assert!(!r.resolved_enable_thinking());
    assert!(r.resolved_preserve_thinking());
    r.enable_thinking = Some(true);
    r.preserve_thinking = Some(false);
    assert!(r.resolved_enable_thinking());
    assert!(!r.resolved_preserve_thinking());

    r.parallel_tool_calls = Some(false);
    r.stream = Some(true);
    r.stream_options = Some(StreamOptionsDto {
        include_usage: true,
    });
    let vp = r.validate().unwrap();
    assert!(!vp.parallel_tool_calls);
    assert!(vp.stream);
    assert!(vp.include_usage);

    // needs_grammar_compilation + approx_input_bytes + ChunkDelta + Usage.
    let mut r = minimal_chat_req();
    assert!(!r.needs_grammar_compilation());
    r.response_format = Some(ResponseFormatDto::Text);
    assert!(!r.needs_grammar_compilation());
    r.response_format = Some(ResponseFormatDto::JsonObject);
    assert!(r.needs_grammar_compilation());
    r.response_format = None;
    r.tools = Some(vec![sample_tool("weather")]);
    assert!(r.needs_grammar_compilation());
    r.tool_choice = Some(ToolChoiceDto::None);
    assert!(!r.needs_grammar_compilation());

    let mut rich = minimal_chat_req();
    rich.messages.push(ChatMessage {
        role: "assistant".to_owned(),
        content: Some(MessageContent::Parts(vec![
            ContentPart {
                kind: "text".to_owned(),
                text: Some("part".to_owned()),
                image_url: None,
                input_audio: None,
            },
            ContentPart {
                kind: "text".to_owned(),
                text: None,
                image_url: None,
                input_audio: None,
            },
        ])),
        name: None,
        tool_call_id: None,
        tool_calls: None,
        reasoning: Some("r1".to_owned()),
        reasoning_content: Some("r2".to_owned()),
    });
    rich.tools = Some(vec![sample_tool("weather")]);
    let base_bytes = rich.approx_input_bytes();
    assert!(base_bytes > 80);

    rich.messages.push(ChatMessage {
        role: "user".to_owned(),
        content: Some(MessageContent::Parts(vec![ContentPart {
            kind: "image_url".to_owned(),
            text: None,
            image_url: Some(ImageUrlPart {
                url: "data:image/png;base64,AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA".to_owned(),
                detail: None,
            }),
            input_audio: None,
        }])),
        name: None,
        tool_call_id: None,
        tool_calls: None,
        reasoning: None,
        reasoning_content: None,
    });
    let img_bytes = rich.approx_input_bytes();
    assert!(img_bytes >= base_bytes + 62);

    rich.messages.push(ChatMessage {
        role: "user".to_owned(),
        content: Some(MessageContent::Parts(vec![ContentPart {
            kind: "input_audio".to_owned(),
            text: None,
            image_url: None,
            input_audio: Some(InputAudioPart {
                data: "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA".to_owned(),
                format: Some("wav".to_owned()),
            }),
        }])),
        name: None,
        tool_call_id: None,
        tool_calls: None,
        reasoning: None,
        reasoning_content: None,
    });
    assert!(rich.approx_input_bytes() >= img_bytes + 48);

    assert!(ChunkDelta::default().is_empty());
    let usage = Usage::new(10, 20, 4, 8);
    assert_eq!(usage.total_tokens, 30);
    assert_eq!(usage.prompt_tokens_details.unwrap().cached_tokens, 4);
    assert_eq!(usage.completion_tokens_details.unwrap().reasoning_tokens, 8);
}

#[tokio::test]
async fn ops_routes_cover_answer_now_models_metrics_and_not_found_branches() {
    let backend = MockBackend::new(StubModel::new("test-model"));
    let sec_cfg = SecurityConfig::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080, None, 64).unwrap();
    let (app, state) = make_app(
        Arc::clone(&backend),
        sec_cfg,
        ServerRuntimeConfig::default(),
    );

    // 1. Not found route returns 404 JSON.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/nonexistent")
                .header(header::HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert_eq!(val["error"]["message"], "Endpoint not found");

    // 2. list_models happy path + backend error path.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header(header::HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(val["data"][0]["id"], "test-model");

    backend.fail_models_query.store(true, Ordering::Release);
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header(header::HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, _) = read_json(resp).await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);

    // 3. metrics error on models_query and error on engine_metrics.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header(header::HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, _) = read_json(resp).await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
    backend.fail_models_query.store(false, Ordering::Release);

    backend.fail_engine_metrics.store(true, Ordering::Release);
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .header(header::HOST, "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, _) = read_json(resp).await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
    backend.fail_engine_metrics.store(false, Ordering::Release);

    // 4. answer_now: empty body, whitespace body, malformed JSON, non-object JSON, oversized body,
    // unknown request id, and backend error.
    state
        .active_requests
        .write()
        .expect("lock")
        .insert("req-1".to_owned(), 101);

    for raw_body in ["", "  \t\r\n "] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/requests/req-1/answer-now")
                    .header(header::HOST, "127.0.0.1:8080")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(raw_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(val["status"], "accepted");
    }

    for invalid_body in ["{bad", "123", "[1,2]", "\"str\""] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/requests/req-1/answer-now")
                    .header(header::HOST, "127.0.0.1:8080")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(invalid_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "body={invalid_body}");
        assert_eq!(val["error"]["code"], "invalid_json");
    }

    // Oversized body (> 64 bytes max_body_bytes) -> 413 Payload Too Large.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/requests/req-1/answer-now")
                .header(header::HOST, "127.0.0.1:8080")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(" ".repeat(128)))
                .unwrap(),
        )
        .await
        .unwrap();
    let (st, _) = read_json(resp).await;
    assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE);

    // Unknown request ID -> 404.
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/requests/does-not-exist/answer-now",
            json!({}),
        ))
        .await
        .unwrap();
    let (st, _) = read_json(resp).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // Backend answer_now failure -> 500.
    backend.fail_answer_now.store(true, Ordering::Release);
    let resp = app
        .oneshot(post_json_req("/v1/requests/req-1/answer-now", json!({})))
        .await
        .unwrap();
    let (st, _) = read_json(resp).await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);

    state.shutdown().await;
}

struct TempWarpGuard(PathBuf);

impl Drop for TempWarpGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn crc32c(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    !crc
}

fn write_synthetic_warp(tag: &str, meta_bytes: &[u8], tok_bytes: &[u8]) -> TempWarpGuard {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    const HEADER_SIZE: usize = 65_536;
    const ALIGN_4K: usize = 4_096;

    let mut header = vec![0u8; HEADER_SIZE];
    let mut payload = Vec::new();
    let mut offset = HEADER_SIZE as u64;

    for (idx, (name, data)) in [("meta", meta_bytes), ("tokenizer", tok_bytes)]
        .iter()
        .enumerate()
    {
        let stored = data.len().div_ceil(ALIGN_4K) * ALIGN_4K;
        let off = 128 + idx * 128;
        header[off..off + name.len()].copy_from_slice(name.as_bytes());
        header[off + 48..off + 56].copy_from_slice(&offset.to_le_bytes());
        header[off + 56..off + 64].copy_from_slice(&(data.len() as u64).to_le_bytes());
        header[off + 64..off + 72].copy_from_slice(&(stored as u64).to_le_bytes());
        header[off + 72..off + 76].copy_from_slice(&(ALIGN_4K as u32).to_le_bytes());
        payload.extend_from_slice(data);
        payload.resize(payload.len() + (stored - data.len()), 0u8);
        offset += stored as u64;
    }

    header[0..8].copy_from_slice(b"WARPFILE");
    header[8..12].copy_from_slice(&1u32.to_le_bytes());
    header[12..16].copy_from_slice(&1u32.to_le_bytes());
    header[24..28].copy_from_slice(&2u32.to_le_bytes());
    header[32..40].copy_from_slice(&offset.to_le_bytes());
    let crc = crc32c(&header);
    header[28..32].copy_from_slice(&crc.to_le_bytes());

    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "warp_server_test_{}_{}_{}.warp",
        tag,
        std::process::id(),
        id
    ));
    let mut full = Vec::with_capacity(offset as usize);
    full.extend_from_slice(&header);
    full.extend_from_slice(&payload);
    fs::write(&path, &full).expect("write synthetic .warp");
    TempWarpGuard(path)
}

fn minimal_gemma4_tokenizer_json() -> Vec<u8> {
    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    let specials = [
        (0u32, "<pad>"),
        (1, "<eos>"),
        (2, "<bos>"),
        (3, "<unk>"),
        (46, "<|tool>"),
        (47, "<tool|>"),
        (48, "<|tool_call>"),
        (49, "<tool_call|>"),
        (50, "<|tool_response>"),
        (51, "<tool_response|>"),
        (52, "<|\"|>"),
        (98, "<|think|>"),
        (100, "<|channel>"),
        (101, "<channel|>"),
        (105, "<|turn>"),
        (106, "<turn|>"),
    ];
    for (id, tok) in specials {
        vocab.insert(tok.to_owned(), json!(id));
        added.push(json!({
            "id": id,
            "content": tok,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    }
    vocab.insert("\n".to_owned(), json!(107));
    for byte in 0u16..=255u16 {
        vocab.insert(format!("<0x{byte:02X}>"), json!(238 + byte));
    }
    vocab.insert("hello".to_owned(), json!(500));
    vocab.insert("\u{2581}world".to_owned(), json!(501));

    serde_json::to_vec(&json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": { "type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "never", "split": true },
        "post_processor": null,
        "decoder": {
            "type": "Sequence",
            "decoders": [
                { "type": "Replace", "pattern": { "String": "\u{2581}" }, "content": " " },
                { "type": "ByteFallback" },
                { "type": "Fuse" }
            ]
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "<unk>",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": true,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        }
    }))
    .unwrap()
}

#[test]
fn loaded_model_and_state_cpu_helpers_from_synthetic_warp() {
    let tok_json = minimal_gemma4_tokenizer_json();
    let meta_json = serde_json::to_vec(&json!({
        "model_id": "meta-model",
        "chat_template": "{{ bos_token }}{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}",
        "generation_config": { "temperature": 0.6, "top_k": 32, "top_p": 0.9 }
    }))
    .unwrap();
    let warp_file = write_synthetic_warp("loaded", &meta_json, &tok_json);

    let loaded = LoadedModel::load_metadata_and_tokenizer(&warp_file.0, None)
        .expect("LoadedModel loads from synthetic .warp");
    assert_eq!(loaded.model_id(), "meta-model");
    assert_eq!(loaded.max_context_tokens(), 32768);
    assert_eq!(loaded.max_batch(), 4);
    loaded.update_limits(8192, 2);
    assert_eq!(loaded.max_context_tokens(), 8192);
    assert_eq!(loaded.max_batch(), 2);
    // Zero values preserve existing limits.
    loaded.update_limits(0, 0);
    assert_eq!(loaded.max_context_tokens(), 8192);
    assert_eq!(loaded.max_batch(), 2);
    loaded.update_limits(32768, 4);
    assert_eq!(loaded.max_context_tokens(), 32768);
    assert_eq!(loaded.max_batch(), 4);
    assert!(loaded.vocab_size() > 500);
    assert!((loaded.default_temperature() - 0.6).abs() < 1e-6);
    assert_eq!(loaded.default_top_k(), 32);
    assert!((loaded.default_top_p() - 0.9).abs() < 1e-6);
    assert_eq!(loaded.token_bytes(105), b"<|turn>");
    assert!(loaded.is_special_token(105));
    assert!(!loaded.is_special_token(500));

    // Model ID override + stem fallback when meta omits model_id.
    let overridden = LoadedModel::load_metadata_and_tokenizer(&warp_file.0, Some("custom-id"))
        .expect("override loads");
    assert_eq!(overridden.model_id(), "custom-id");

    let no_id_meta = serde_json::to_vec(&json!({
        "chat_template": "{{ bos_token }}"
    }))
    .unwrap();
    let stem_warp = write_synthetic_warp("stem_fallback", &no_id_meta, &tok_json);
    let stem_loaded = LoadedModel::load_metadata_and_tokenizer(&stem_warp.0, None).unwrap();
    assert!(
        stem_loaded
            .model_id()
            .starts_with("warp_server_test_stem_fallback_")
    );

    // prepare_request: plain, json_object, tools with Auto / None, and cancellation.
    let mut input = PrepareInput {
        messages: vec![ChatMessage::user("hello")],
        tools: None,
        tool_choice: None,
        parallel_tool_calls: true,
        response_format: None,
        enable_thinking: Some(false),
        preserve_thinking: Some(false),
        reasoning_effort: None,
        reasoning_budget_tokens: None,
    };
    let prepared = loaded.prepare_request(&input, &|| false).unwrap();
    assert!(!prepared.prompt_tokens.is_empty());
    assert!(prepared.grammar.matcher.is_none());

    assert!(matches!(
        loaded.prepare_request(&input, &|| true),
        Err(TokenizerError::Cancelled)
    ));

    input.response_format = Some(ResponseFormat::JsonObject);
    let json_prep = loaded.prepare_request(&input, &|| false).unwrap();
    assert!(json_prep.grammar.matcher.is_some());

    input.response_format = None;
    input.tools = Some(vec![sample_tool("ping")]);
    let tools_auto = loaded.prepare_request(&input, &|| false).unwrap();
    assert!(tools_auto.grammar.matcher.is_some());
    assert!(tools_auto.grammar.lazy_tool_trigger);

    input.tool_choice = Some(ToolChoice::None);
    let tools_none = loaded.prepare_request(&input, &|| false).unwrap();
    assert!(tools_none.grammar.matcher.is_none());
    assert!(!tools_none.grammar.extra_logit_biases.is_empty());

    // Error paths in load_metadata_and_tokenizer.
    let bad_meta = write_synthetic_warp("bad_meta", b"{not json", &tok_json);
    assert_eq!(
        LoadedModel::load_metadata_and_tokenizer(&bad_meta.0, None)
            .err()
            .unwrap()
            .status(),
        sys::WARP_ERR_FORMAT
    );
    let missing_tpl = write_synthetic_warp("no_tpl", br#"{"model_id":"x"}"#, &tok_json);
    assert_eq!(
        LoadedModel::load_metadata_and_tokenizer(&missing_tpl.0, None)
            .err()
            .unwrap()
            .status(),
        sys::WARP_ERR_FORMAT
    );
    let bad_tpl = write_synthetic_warp(
        "bad_tpl",
        br#"{"model_id":"x","chat_template":"{% if %}"}"#,
        &tok_json,
    );
    assert_eq!(
        LoadedModel::load_metadata_and_tokenizer(&bad_tpl.0, None)
            .err()
            .unwrap()
            .status(),
        sys::WARP_ERR_FORMAT
    );
    let bad_tok = write_synthetic_warp("bad_tok", &meta_json, b"{not tokenizer");
    assert_eq!(
        LoadedModel::load_metadata_and_tokenizer(&bad_tok.0, None)
            .err()
            .unwrap()
            .status(),
        sys::WARP_ERR_FORMAT
    );

    // State helpers: map_warp_error, EventTopLogprobs, EventFields::from.
    assert_eq!(
        map_warp_error(WarpError::from_status(sys::WARP_REFUSED_CAPACITY)).status,
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        map_warp_error(WarpError::from_status(sys::WARP_ERR_NOT_FOUND)).status,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        map_warp_error(WarpError::from_status(sys::WARP_ERR_INVALID_ARG)).status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        map_warp_error(WarpError::from_status(sys::WARP_ERR_GRAMMAR)).status,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        map_warp_error(WarpError::from_status(sys::WARP_ERR_INTERNAL)).status,
        StatusCode::INTERNAL_SERVER_ERROR
    );

    assert!(EventTopLogprobs::None.as_slice(4).is_empty());
    let owned = EventTopLogprobs::Owned(vec![sys::warp_top_logprob_t {
        token_id: 10,
        logprob: -0.5,
    }]);
    assert_eq!(owned.as_slice(5).len(), 1);

    let raw_ev = sys::warp_event_t {
        token_id: 10,
        logprob: -0.25,
        status: sys::WARP_OK as u32,
        aux_u32: 7,
        flags: sys::WARP_EVENT_FLAG_FINISHED,
        top_logprobs_count: 1,
        event_kind: sys::WARP_EVENT_TOKEN as u8,
        reasoning_phase: sys::WARP_PHASE_ANSWER as u8,
        finish_reason: sys::WARP_FINISH_STOP as u8,
        ..Default::default()
    };
    let fields = EventFields::from(&raw_ev);
    assert_eq!(fields.token_id, 10);
    assert_eq!(fields.aux_u32, 7);
}

#[tokio::test]
async fn chat_route_reads_live_atomic_max_context_on_every_request() {
    let backend = MockBackend::new(StubModel::new("test-model"));
    let (app, state) = make_app(
        Arc::clone(&backend),
        SecurityConfig::default(),
        ServerRuntimeConfig::default(),
    );

    // Without live WarpRuntime attached, AppState reconfigure/refresh helpers return UNSUPPORTED.
    assert!(state.runtime().is_none());
    assert_eq!(
        state
            .reconfigure_model(&warp_ffi::WarpModelConfig::reconfigure("test-model"))
            .unwrap_err()
            .error
            .status(),
        sys::WARP_ERR_UNSUPPORTED
    );
    assert_eq!(
        state.refresh_model_limits().unwrap_err().status(),
        sys::WARP_ERR_UNSUPPORTED
    );

    let payload = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}]
    });

    // StubModel emits 4 prompt tokens; succeeds at 4096.
    let resp = app
        .clone()
        .oneshot(post_json_req("/v1/chat/completions", payload.clone()))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Shrinking live atomic max_context_tokens to 3 immediately rejects the next request.
    backend.model.max_context_tokens.store(3, Ordering::Release);
    let resp = app
        .clone()
        .oneshot(post_json_req("/v1/chat/completions", payload.clone()))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(val["error"]["code"], "context_length_exceeded");

    // Expanding live atomic max_context_tokens back to 8192 immediately admits again.
    backend
        .model
        .max_context_tokens
        .store(8192, Ordering::Release);
    let resp = app
        .oneshot(post_json_req("/v1/chat/completions", payload))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

async fn wait_for_submitted(
    held_txs: &Mutex<Vec<mpsc::UnboundedSender<MockEvent>>>,
    notify: &Notify,
    target: usize,
) {
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let notified = notify.notified();
            if held_txs.lock().expect("lock").len() >= target {
                return;
            }
            notified.await;
        }
    })
    .await
    .expect("timed out waiting for concurrent requests to enter backend");
}

#[tokio::test]
async fn admission_capacity_grows_on_live_max_batch_expansion() {
    let backend = MockBackend::new(StubModel::new("test-model"));
    backend.models_snapshot.lock().expect("lock")[0].max_batch = 1;

    let held_txs: Arc<Mutex<Vec<mpsc::UnboundedSender<MockEvent>>>> =
        Arc::new(Mutex::new(Vec::new()));
    let submitted_notify = Arc::new(Notify::new());
    let held_for_cb = Arc::clone(&held_txs);
    let notify_for_cb = Arc::clone(&submitted_notify);
    backend.set_submit_handler(move |_params, tx| {
        held_for_cb.lock().expect("lock").push(tx);
        notify_for_cb.notify_waiters();
    });

    let runtime_cfg = ServerRuntimeConfig {
        max_concurrency: 1,
        ..ServerRuntimeConfig::default()
    };
    let (app, state) = make_app(Arc::clone(&backend), SecurityConfig::default(), runtime_cfg);
    assert_eq!(state.admission_capacity(), 1);
    assert_eq!(state.admission_pipe_a.available_permits(), 1);

    let payload = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}]
    });

    // 1. At startup max_concurrency = 1, hold 1 request in-flight and verify a 2nd gets 503.
    let mut handles = vec![tokio::spawn(
        app.clone()
            .oneshot(post_json_req("/v1/chat/completions", payload.clone())),
    )];
    wait_for_submitted(&held_txs, &submitted_notify, 1).await;
    assert_eq!(state.admission_pipe_a.available_permits(), 0);

    let resp_busy = app
        .clone()
        .oneshot(post_json_req("/v1/chat/completions", payload.clone()))
        .await
        .unwrap();
    let (st, val) = read_json(resp_busy).await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(val["error"]["code"], "capacity_exceeded");

    // 2. Hot-expand live max_batch from 1 -> 4 while Request 1 is still in-flight.
    //    CAS must add exactly (4 - 1) = 3 permits so available_permits becomes 3 (not 4).
    backend.models_snapshot.lock().expect("lock")[0].max_batch = 4;
    state.sync_admission_capacity();
    assert_eq!(state.admission_capacity(), 4);
    assert_eq!(state.admission_pipe_a.available_permits(), 3);

    // 3. Admit 3 more concurrent requests alongside Request 1 -> all 4 execute concurrently!
    for _ in 0..3 {
        handles.push(tokio::spawn(
            app.clone()
                .oneshot(post_json_req("/v1/chat/completions", payload.clone())),
        ));
    }
    wait_for_submitted(&held_txs, &submitted_notify, 4).await;
    assert_eq!(state.admission_pipe_a.available_permits(), 0);

    // A 5th concurrent request while all 4 permits are held still fails fast with 503.
    let resp_fifth = app
        .clone()
        .oneshot(post_json_req("/v1/chat/completions", payload))
        .await
        .unwrap();
    let (st, val) = read_json(resp_fifth).await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(val["error"]["code"], "capacity_exceeded");

    // Release all 4 held requests and confirm every one completes 200 OK and returns its permit.
    for tx in held_txs.lock().expect("lock").drain(..) {
        let _ = tx.send(token_event(10, false, sys::WARP_FINISH_NONE));
        let _ = tx.send(token_event(106, true, sys::WARP_FINISH_STOP));
    }
    for h in handles {
        let resp = h.await.unwrap().unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(val["choices"][0]["message"]["content"], "Hello");
    }
    assert_eq!(state.admission_capacity(), 4);
    assert_eq!(state.admission_pipe_a.available_permits(), 4);

    // 4. Co-resident active models sum their max_batch while RAM-parked models are excluded.
    {
        let mut models = backend.models_snapshot.lock().expect("lock");
        models.push(ModelQueryEntry {
            model_id: "pplx-decider:4b".to_owned(),
            residency: sys::WARP_RESIDENCY_VRAM_ACTIVE as u32,
            max_batch: 2,
            max_context_tokens: 4096,
            ..Default::default()
        });
        models.push(ModelQueryEntry {
            model_id: "parked-model".to_owned(),
            residency: sys::WARP_RESIDENCY_RAM_PARKED as u32,
            max_batch: 8,
            max_context_tokens: 4096,
            ..Default::default()
        });
    }
    state.sync_admission_capacity();
    assert_eq!(state.admission_capacity(), 6);
    assert_eq!(state.admission_pipe_a.available_permits(), 6);

    // 5. Shrinking live max_batch never underflows or shrinks admission_capacity (C++ enforces shrink).
    {
        let mut models = backend.models_snapshot.lock().expect("lock");
        models.truncate(1);
        models[0].max_batch = 1;
    }
    state.sync_admission_capacity();
    assert_eq!(state.admission_capacity(), 6);
    assert_eq!(state.admission_pipe_a.available_permits(), 6);

    // 6. Transient models_query failure is a safe no-op.
    backend.fail_models_query.store(true, Ordering::Release);
    state.sync_admission_capacity();
    assert_eq!(state.admission_capacity(), 6);
    assert_eq!(state.admission_pipe_a.available_permits(), 6);
}
