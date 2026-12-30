use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use http::{Method, Request, StatusCode, header};
use http_body_util::BodyExt;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;
use warp_ffi::sys;
use warp_media_image::{AlphaPolicy, Qwen4Profile, ResizePolicy, compute_content_hash};
use warp_security::{ApiError, SecurityConfig};
use warp_server::{
    AppState, CancelHandle, EventFields, EventStreamRx, InferenceBackend, LoadedQwen4Model,
    MockEvent, ModelHandle, ModelQueryEntry, ServerRuntimeConfig, StagedMediaInput,
    StagedMediaPayload, SubmitParams, build_router,
};
use warp_tokenizer::qwen4::{
    TOKEN_ENDOFTEXT, TOKEN_IM_END, TOKEN_IMAGE_PAD, TOKEN_NUL_BYTE, TOKEN_THINK_CLOSE,
    TOKEN_THINK_OPEN, TOKEN_TOOL_CALL_CLOSE, TOKEN_TOOL_CALL_OPEN, TOKEN_VISION_END,
    TOKEN_VISION_START,
};

const QWEN4_MODEL_ID: &str = "qwen4:35b-a3b";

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

fn write_synthetic_qwen4_warp(tag: &str, meta_bytes: &[u8], tok_bytes: &[u8]) -> TempWarpGuard {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    const HEADER_SIZE: usize = 65_536;
    const ALIGN_4K: usize = 4_096;
    const ARCH_QWEN4EXP: u32 = 4;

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
    header[12..16].copy_from_slice(&ARCH_QWEN4EXP.to_le_bytes());
    header[24..28].copy_from_slice(&2u32.to_le_bytes());
    header[32..40].copy_from_slice(&offset.to_le_bytes());
    let crc = crc32c(&header);
    header[28..32].copy_from_slice(&crc.to_le_bytes());

    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "warp_qwen4_contract_{}_{}_{}.warp",
        tag,
        std::process::id(),
        id
    ));
    let mut full = Vec::with_capacity(offset as usize);
    full.extend_from_slice(&header);
    full.extend_from_slice(&payload);
    fs::write(&path, &full).expect("write synthetic qwen4 .warp");
    TempWarpGuard(path)
}

fn synthetic_tiktoken_bytes() -> Vec<u8> {
    let mut bytes_ordered: Vec<u8> = (1u8..=188u8).collect();
    bytes_ordered.push(0u8); // index 188 == TOKEN_NUL_BYTE
    bytes_ordered.extend(189u8..=255u8);
    assert_eq!(bytes_ordered[TOKEN_NUL_BYTE as usize], 0u8);

    let mut out = String::with_capacity(256 * 12);
    for (rank, byte) in bytes_ordered.into_iter().enumerate() {
        let b64 = STANDARD.encode([byte]);
        out.push_str(&format!("{b64} {rank}\n"));
    }
    out.into_bytes()
}

fn synthetic_qwen4_meta_json(with_vision: bool) -> Vec<u8> {
    let mut root = json!({
        "model_id": QWEN4_MODEL_ID,
        "tokenizer_format": "tiktoken",
        "chat_template": null,
        "text_config": {
            "hidden_size": 2048
        },
        "generation_config": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20
        },
        "capabilities": {
            "chat": true,
            "tools": true,
            "thinking": true,
            "structured_outputs": true,
            "vision": with_vision,
            "audio": false,
            "ple": true
        }
    });
    if with_vision {
        root["vision_config"] = json!({
            "vision_arch": "qwen_vit",
            "num_layers": 27,
            "hidden_size": 1152,
            "num_heads": 16,
            "head_dim": 72,
            "intermediate_size": 4304,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 2304,
            "shortest_edge": 65536,
            "longest_edge": 16777216
        });
    }
    serde_json::to_vec(&root).expect("serialize qwen4 meta")
}

fn load_synthetic_qwen4_model(tag: &str, with_vision: bool) -> Arc<LoadedQwen4Model> {
    let warp_file = write_synthetic_qwen4_warp(
        tag,
        &synthetic_qwen4_meta_json(with_vision),
        &synthetic_tiktoken_bytes(),
    );
    Arc::new(
        LoadedQwen4Model::load_metadata_and_tokenizer(&warp_file.0, None)
            .expect("LoadedQwen4Model loads from synthetic arch_id=4 .warp"),
    )
}

#[derive(Debug, Clone)]
struct RecordedSubmit {
    prompt_tokens: Vec<i32>,
    media_items: Vec<StagedMediaInput>,
    logit_biases: Vec<sys::warp_logit_bias_t>,
    has_grammar_matcher: bool,
    flags: u32,
    reasoning_effort: sys::warp_reasoning_effort_t,
    temperature: f32,
    top_k: i32,
    top_p: f32,
}

type SubmitHandler =
    Box<dyn Fn(&SubmitParams, mpsc::UnboundedSender<MockEvent>) + Send + Sync + 'static>;

struct Qwen4MockBackend {
    model: Arc<LoadedQwen4Model>,
    submit_count: AtomicUsize,
    recorded: Mutex<Vec<RecordedSubmit>>,
    on_submit: Mutex<Option<SubmitHandler>>,
    metrics: Mutex<sys::warp_engine_metrics_t>,
    models_snapshot: Mutex<Vec<ModelQueryEntry>>,
}

impl Qwen4MockBackend {
    fn new(model: Arc<LoadedQwen4Model>) -> Arc<Self> {
        let model_entry = ModelQueryEntry {
            model_id: model.model_id.clone(),
            residency: sys::WARP_RESIDENCY_VRAM_ACTIVE as u32,
            max_batch: 4,
            max_context_tokens: 1_048_576,
            vram_weights_bytes: 2_346_127_360,
            vram_gdn_bytes: 268_435_456,
            has_vision: model.vision_profile().is_some(),
            vision_mode: sys::WARP_VISION_MODE_ENCODER_REGION as u32,
            has_audio: false,
            pipeline: sys::WARP_PIPELINE_A as u32,
            ple_placement: sys::WARP_PLE_PLACEMENT_NVME_IOURING as u32,
            has_ple: true,
            host_ple_bytes: 20_971_520,
            ..Default::default()
        };
        let metrics = sys::warp_engine_metrics_t {
            gdn_snapshots_evacuated_total: 17,
            gdn_snapshots_restored_total: 13,
            gdn_snapshots_live: 5,
            gdn_snapshots_evicted_total: 3,
            gdn_snapshots_pinned_bytes: 335_544_320,
            ..Default::default()
        };
        Arc::new(Self {
            model,
            submit_count: AtomicUsize::new(0),
            recorded: Mutex::new(Vec::new()),
            on_submit: Mutex::new(None),
            metrics: Mutex::new(metrics),
            models_snapshot: Mutex::new(vec![model_entry]),
        })
    }

    fn set_submit_handler<F>(&self, f: F)
    where
        F: Fn(&SubmitParams, mpsc::UnboundedSender<MockEvent>) + Send + Sync + 'static,
    {
        *self.on_submit.lock().expect("lock") = Some(Box::new(f));
    }

    fn recorded(&self) -> Vec<RecordedSubmit> {
        self.recorded.lock().expect("lock").clone()
    }
}

struct SharedQwen4Backend(Arc<Qwen4MockBackend>);

impl InferenceBackend for SharedQwen4Backend {
    fn get_model(&self, model_id: &str) -> Option<Arc<dyn ModelHandle>> {
        if model_id == self.0.model.model_id {
            Some(Arc::clone(&self.0.model) as Arc<dyn ModelHandle>)
        } else {
            None
        }
    }

    fn models_query(&self) -> Result<Vec<ModelQueryEntry>, ApiError> {
        Ok(self.0.models_snapshot.lock().expect("lock").clone())
    }

    fn engine_metrics(&self) -> Result<sys::warp_engine_metrics_t, ApiError> {
        Ok(*self.0.metrics.lock().expect("lock"))
    }

    fn register_and_submit(
        &self,
        params: SubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError> {
        self.0.submit_count.fetch_add(1, Ordering::AcqRel);
        self.0.recorded.lock().expect("lock").push(RecordedSubmit {
            prompt_tokens: params.prompt_tokens.clone(),
            media_items: params.media_items.clone(),
            logit_biases: params.logit_biases.clone(),
            has_grammar_matcher: params.grammar_matcher.is_some(),
            flags: params.flags,
            reasoning_effort: params.reasoning_effort,
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
        });

        let (tx, rx) = mpsc::unbounded_channel();
        if let Some(handler) = self.0.on_submit.lock().expect("lock").as_ref() {
            handler(&params, tx);
        } else {
            let ok_tokens = self
                .0
                .model
                .tokenizer
                .encode_ordinary("ok")
                .expect("encode ok");
            for tok in ok_tokens {
                let _ = tx.send(make_token_event(
                    tok,
                    sys::WARP_PHASE_ANSWER,
                    false,
                    sys::WARP_FINISH_NONE,
                ));
            }
            let _ = tx.send(make_token_event(
                TOKEN_IM_END,
                sys::WARP_PHASE_ANSWER,
                true,
                sys::WARP_FINISH_STOP,
            ));
        }

        let cancel_handle = CancelHandle::Backend {
            backend: Arc::new(SharedQwen4Backend(Arc::clone(&self.0))),
            request_id: params.request_id,
            active: true,
        };
        Ok((EventStreamRx::Mock(rx), cancel_handle))
    }

    fn unregister_stream(&self, _request_id: u64) {}
    fn cancel(&self, _request_id: u64) {}
    fn answer_now(&self, _request_id: u64) -> Result<(), ApiError> {
        Ok(())
    }
}

fn make_token_event(
    token_id: i32,
    phase: sys::warp_reasoning_phase_t,
    finished: bool,
    finish_reason: sys::warp_finish_reason_t,
) -> MockEvent {
    MockEvent {
        event: EventFields {
            token_id,
            logprob: -0.2,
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
            reasoning_phase: phase as u8,
            finish_reason: finish_reason as u8,
        },
        top_logprobs: Vec::new(),
        classify_logits: Vec::new(),
        embed_floats: Vec::new(),
    }
}

fn make_app(backend: Arc<Qwen4MockBackend>) -> (axum::Router, Arc<AppState>) {
    let wrapped: Arc<dyn InferenceBackend> = Arc::new(SharedQwen4Backend(backend));
    let state = Arc::new(
        AppState::from_backend_for_test(wrapped, ServerRuntimeConfig::default()).expect("AppState"),
    );
    let router = build_router(Arc::clone(&state), Arc::new(SecurityConfig::default()));
    (router, state)
}

fn post_chat_req(body: Value) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(header::HOST, "127.0.0.1:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("build chat request")
}

async fn read_json(resp: axum::response::Response) -> (StatusCode, Value) {
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&bytes).unwrap_or_else(|err| {
        panic!(
            "expected JSON body (status {status}), got '{}': {err}",
            String::from_utf8_lossy(&bytes)
        )
    });
    (status, val)
}

async fn read_sse_events(resp: axum::response::Response) -> (StatusCode, Vec<String>) {
    let status = resp.status();
    let body = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .expect("utf8 SSE body");
    let data_frames = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: ").map(str::to_owned))
        .collect();
    (status, data_frames)
}

fn encode_solid_png(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    let img = RgbImage::from_pixel(width, height, Rgb(rgb));
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img)
        .write_to(&mut buf, ImageFormat::Png)
        .expect("encode solid png");
    buf.into_inner()
}

fn encode_solid_rgba_png(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
    let img = RgbaImage::from_pixel(width, height, Rgba(rgba));
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(img)
        .write_to(&mut buf, ImageFormat::Png)
        .expect("encode solid rgba png");
    buf.into_inner()
}

fn png_data_uri(bytes: &[u8]) -> String {
    format!("data:image/png;base64,{}", STANDARD.encode(bytes))
}

#[test]
fn qwen4_warp_metadata_allows_null_chat_template_and_parses_qwen_vit_profile() {
    let model = load_synthetic_qwen4_model("meta_profile", true);
    assert_eq!(model.model_id(), QWEN4_MODEL_ID);
    assert_eq!(model.hidden_size(), 2048);
    assert_eq!(model.default_top_k(), 20);
    assert!((model.default_temperature() - 1.0).abs() < 1e-6);
    assert!((model.default_top_p() - 0.95).abs() < 1e-6);
    assert_eq!(model.media_embed_arena_bytes(), 128 * 1024 * 1024);
    assert!(model.audio_profile().is_none());

    let profile = model.vision_profile().expect("qwen_vit profile loaded");
    assert_eq!(profile.alpha_policy, AlphaPolicy::DiscardRgb8);
    assert_eq!(*profile, Qwen4Profile::profile());
    assert!(matches!(
        profile.resize_policy,
        ResizePolicy::Qwen4SmartResize {
            factor: 32,
            min_pixels: 65_536,
            max_pixels: 16_777_216,
            max_aspect_ratio: 200
        }
    ));

    // Disabling vision hides the profile cleanly.
    model.update_vision_mode(sys::WARP_VISION_MODE_DISABLED as u32);
    assert!(model.vision_profile().is_none());
    model.update_vision_mode(sys::WARP_VISION_MODE_ENCODER_REGION as u32);
    assert!(model.vision_profile().is_some());

    // Negative: Qwen4 .warp with gemma4_vit vision_arch must be rejected.
    let bad_meta = serde_json::to_vec(&json!({
        "model_id": QWEN4_MODEL_ID,
        "chat_template": null,
        "capabilities": { "vision": true },
        "vision_config": {
            "vision_arch": "gemma4_vit",
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "max_soft_tokens": 280
        }
    }))
    .unwrap();
    let bad_warp =
        write_synthetic_qwen4_warp("bad_vis_arch", &bad_meta, &synthetic_tiktoken_bytes());
    let err = LoadedQwen4Model::load_metadata_and_tokenizer(&bad_warp.0, None)
        .err()
        .expect("mismatched vision_arch must fail");
    assert_eq!(err.status(), sys::WARP_ERR_FORMAT);
}

#[tokio::test]
async fn qwen4_thinking_controls_xhigh_off_preserve_thinking_and_conflict_400() {
    let model = load_synthetic_qwen4_model("thinking", false);
    let backend = Qwen4MockBackend::new(Arc::clone(&model));
    let (app, state) = make_app(Arc::clone(&backend));

    let tok_for_handler = model.tokenizer.clone();
    backend.set_submit_handler(move |params, tx| {
        if (params.flags & sys::WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT) != 0 {
            for id in tok_for_handler
                .encode_ordinary("plan with literal </think> inside")
                .unwrap()
            {
                let _ = tx.send(make_token_event(
                    id,
                    sys::WARP_PHASE_THOUGHT,
                    false,
                    sys::WARP_FINISH_NONE,
                ));
            }
            let _ = tx.send(make_token_event(
                TOKEN_THINK_CLOSE,
                sys::WARP_PHASE_THOUGHT,
                false,
                sys::WARP_FINISH_NONE,
            ));
            for id in tok_for_handler.encode_ordinary("\n\n").unwrap() {
                let _ = tx.send(make_token_event(
                    id,
                    sys::WARP_PHASE_ANSWER,
                    false,
                    sys::WARP_FINISH_NONE,
                ));
            }
        }
        for id in tok_for_handler
            .encode_ordinary("Answer with literal </think> and <tool_call> text")
            .unwrap()
        {
            let _ = tx.send(make_token_event(
                id,
                sys::WARP_PHASE_ANSWER,
                false,
                sys::WARP_FINISH_NONE,
            ));
        }
        // Alternate between <|im_end|> (248046) and <|endoftext|> (248044) to test multi-EOS.
        let eos = if params.reasoning_effort == sys::WARP_REASONING_EFFORT_XHIGH {
            TOKEN_ENDOFTEXT
        } else {
            TOKEN_IM_END
        };
        let _ = tx.send(make_token_event(
            eos,
            sys::WARP_PHASE_ANSWER,
            true,
            sys::WARP_FINISH_STOP,
        ));
    });

    // 1. Default omitted thinking -> Qwen4 defaults to High thinking ON + preserve_thinking=true.
    let multi_turn = json!([
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "reply 1", "reasoning_content": "kept_history_thought"},
        {"role": "user", "content": "turn 2"}
    ]);
    let resp = app
        .clone()
        .oneshot(post_chat_req(json!({
            "model": QWEN4_MODEL_ID,
            "messages": multi_turn
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "default qwen4 failed: {val}");
    assert_eq!(
        val["choices"][0]["message"]["reasoning"],
        "plan with literal </think> inside"
    );
    assert_eq!(
        val["choices"][0]["message"]["content"],
        "\n\nAnswer with literal </think> and <tool_call> text"
    );
    assert_eq!(val["choices"][0]["finish_reason"], "stop");

    let rec0 = backend.recorded()[0].clone();
    assert_eq!(rec0.reasoning_effort, sys::WARP_REASONING_EFFORT_HIGH);
    assert_ne!(rec0.flags & sys::WARP_REQ_FLAG_ENABLE_THINKING, 0);
    assert_ne!(rec0.flags & sys::WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT, 0);
    assert_eq!(rec0.prompt_tokens.last(), Some(&TOKEN_THINK_OPEN));
    assert!((rec0.temperature - 1.0).abs() < 1e-6);
    assert_eq!(rec0.top_k, 20);
    assert!((rec0.top_p - 0.95).abs() < 1e-6);
    let prompt0 = model.tokenizer.decode(&rec0.prompt_tokens, false).unwrap();
    assert!(prompt0.contains("Reasoning effort is set to high."));
    assert!(prompt0.contains("kept_history_thought"));

    // 1b. Explicit reasoning_effort: "high" and enable_thinking: true MUST match omitted default 1:1.
    for extra in [
        json!({"model": QWEN4_MODEL_ID, "messages": multi_turn, "reasoning_effort": "high"}),
        json!({"model": QWEN4_MODEL_ID, "messages": multi_turn, "enable_thinking": true}),
    ] {
        let resp = app.clone().oneshot(post_chat_req(extra)).await.unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(
            st,
            StatusCode::OK,
            "explicit high/enable_thinking failed: {val}"
        );
        let rec = backend.recorded().pop().expect("recorded submit");
        assert_eq!(rec.reasoning_effort, rec0.reasoning_effort);
        assert_eq!(rec.flags, rec0.flags);
        assert_eq!(rec.prompt_tokens, rec0.prompt_tokens);
    }

    // 1c. Explicit reasoning_effort: "low" -> WARP_REASONING_EFFORT_LOW + thinking enabled.
    let resp = app
        .clone()
        .oneshot(post_chat_req(json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "brief thought"}],
            "reasoning_effort": "low"
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "effort=low failed: {val}");
    let rec_low = backend.recorded().pop().expect("recorded low submit");
    assert_eq!(rec_low.reasoning_effort, sys::WARP_REASONING_EFFORT_LOW);
    assert_ne!(rec_low.flags & sys::WARP_REQ_FLAG_ENABLE_THINKING, 0);
    assert_ne!(rec_low.flags & sys::WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT, 0);

    // 2. reasoning_effort: "xhigh" + preserve_thinking: false (SSE streaming, multi-EOS 248044).
    let resp = app
        .clone()
        .oneshot(post_chat_req(json!({
            "model": QWEN4_MODEL_ID,
            "messages": multi_turn,
            "reasoning_effort": "xhigh",
            "preserve_thinking": false,
            "stream": true,
            "stream_options": {"include_usage": true}
        })))
        .await
        .unwrap();
    let (st, frames) = read_sse_events(resp).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(frames.last().map(String::as_str), Some("[DONE]"));

    let mut sse_reasoning = String::new();
    let mut sse_content = String::new();
    let mut saw_usage = false;
    for frame in &frames[..frames.len() - 1] {
        let chunk: Value = serde_json::from_str(frame).expect("valid SSE chunk JSON");
        if let Some(r) = chunk["choices"][0]["delta"]["reasoning"].as_str() {
            sse_reasoning.push_str(r);
        }
        if let Some(c) = chunk["choices"][0]["delta"]["content"].as_str() {
            sse_content.push_str(c);
        }
        if chunk["usage"].is_object() {
            saw_usage = true;
            assert!(
                chunk["usage"]["completion_tokens_details"]["reasoning_tokens"]
                    .as_u64()
                    .unwrap()
                    > 0
            );
        }
    }
    assert_eq!(sse_reasoning, "plan with literal </think> inside");
    assert_eq!(
        sse_content,
        "\n\nAnswer with literal </think> and <tool_call> text"
    );
    assert!(saw_usage);

    let rec1 = backend.recorded().pop().expect("recorded xhigh submit");
    assert_eq!(rec1.reasoning_effort, sys::WARP_REASONING_EFFORT_XHIGH);
    assert_ne!(rec1.flags & sys::WARP_REQ_FLAG_ENABLE_THINKING, 0);
    let prompt1 = model.tokenizer.decode(&rec1.prompt_tokens, false).unwrap();
    assert!(prompt1.contains("Reasoning effort is set to xhigh."));
    assert!(!prompt1.contains("kept_history_thought"));

    // 3. reasoning_effort: "off", "none", and enable_thinking: false -> empty <think></think>, ENABLE_THINKING unset, PROMPT_OPENS_THOUGHT unset.
    for body in [
        json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "direct answer"}],
            "reasoning_effort": "off"
        }),
        json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "direct answer"}],
            "reasoning_effort": "none"
        }),
        json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "direct answer"}],
            "enable_thinking": false
        }),
    ] {
        let resp = app
            .clone()
            .oneshot(post_chat_req(body.clone()))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::OK, "disabled thinking {body} failed: {val}");
        assert!(val["choices"][0]["message"]["reasoning"].is_null());
        assert_eq!(
            val["choices"][0]["message"]["content"],
            "Answer with literal </think> and <tool_call> text"
        );
        let rec = backend.recorded().pop().expect("recorded off submit");
        assert_eq!(rec.reasoning_effort, sys::WARP_REASONING_EFFORT_NONE);
        assert_eq!(rec.flags & sys::WARP_REQ_FLAG_ENABLE_THINKING, 0);
        assert_eq!(rec.flags & sys::WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT, 0);
        let prompt = model.tokenizer.decode(&rec.prompt_tokens, false).unwrap();
        assert!(prompt.contains("Reasoning effort is set to off."));
        assert!(prompt.ends_with("<think></think>"));
    }

    // 4. Conflict & unsupported effort validation -> HTTP 400 before backend submit!
    let submits_before_conflicts = backend.submit_count.load(Ordering::Acquire);
    for bad_req in [
        json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": false,
            "reasoning_effort": "high"
        }),
        json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": false,
            "reasoning_effort": "xhigh"
        }),
        json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": true,
            "reasoning_effort": "off"
        }),
        json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium"
        }),
    ] {
        let resp = app
            .clone()
            .oneshot(post_chat_req(bad_req.clone()))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "expected 400 for {bad_req}: {val}"
        );
        assert_eq!(val["error"]["type"], "invalid_request_error");
    }
    assert_eq!(
        backend.submit_count.load(Ordering::Acquire),
        submits_before_conflicts
    );

    state.shutdown().await;
}

#[derive(Default)]
struct SseToolCallSummary {
    reasoning: String,
    non_init_content: String,
    arg_chunks: Vec<String>,
    tool_name: String,
    finish_reason: String,
}

fn collect_sse_tool_call_summary(frames: &[String]) -> SseToolCallSummary {
    let mut summary = SseToolCallSummary::default();
    for (idx, frame) in frames.iter().enumerate() {
        let chunk: Value = serde_json::from_str(frame).expect("valid SSE chunk");
        let delta = &chunk["choices"][0]["delta"];
        if let Some(r) = delta["reasoning"].as_str() {
            summary.reasoning.push_str(r);
        }
        if idx > 0
            && let Some(c) = delta["content"].as_str()
        {
            summary.non_init_content.push_str(c);
        }
        if let Some(tcs) = delta["tool_calls"].as_array() {
            for tc in tcs {
                if let Some(n) = tc["function"]["name"].as_str() {
                    summary.tool_name = n.to_owned();
                }
                if let Some(a) = tc["function"]["arguments"].as_str()
                    && !a.is_empty()
                {
                    assert!(
                        !a.contains("</parameter>"),
                        "closing tag leaked in delta: {a}"
                    );
                    summary.arg_chunks.push(a.to_owned());
                }
            }
        }
        if let Some(fr) = chunk["choices"][0]["finish_reason"].as_str() {
            summary.finish_reason = fr.to_owned();
        }
    }
    summary
}

#[tokio::test]
async fn qwen4_xml_tool_calls_streaming_holdback_coercion_and_tool_choice_modes() {
    let model = load_synthetic_qwen4_model("xml_tools", false);
    let backend = Qwen4MockBackend::new(Arc::clone(&model));
    let (app, state) = make_app(Arc::clone(&backend));

    let tools = json!([{
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute Python snippet",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                    "strict": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "meta": {"type": "object", "properties": {"env": {"type": "string"}}}
                },
                "required": ["code", "timeout_s"]
            }
        }
    }]);

    let code_body = "    def f():\n        # literal <parameter=fake> stays inside code\n        return \"</think>\"  ";
    let xml_body = format!(
        "\n<function=run_python>\n\
         <parameter=code>\n{code_body}\n</parameter>\n\
         <parameter=timeout_s>\n30\n</parameter>\n\
         <parameter=strict>\ntrue\n</parameter>\n\
         <parameter=tags>\n[\"fast\", \"safe\"]\n</parameter>\n\
         <parameter=meta>\n{{\"env\": \"prod\"}}\n</parameter>\n\
         </function>\n"
    );

    let tok_for_handler = model.tokenizer.clone();
    let xml_for_handler = xml_body.clone();
    backend.set_submit_handler(move |params, tx| {
        if (params.flags & sys::WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT) != 0 {
            for id in tok_for_handler.encode_ordinary("need python").unwrap() {
                let _ = tx.send(make_token_event(
                    id,
                    sys::WARP_PHASE_THOUGHT,
                    false,
                    sys::WARP_FINISH_NONE,
                ));
            }
            let _ = tx.send(make_token_event(
                TOKEN_THINK_CLOSE,
                sys::WARP_PHASE_THOUGHT,
                false,
                sys::WARP_FINISH_NONE,
            ));
            // Interstitial whitespace between </think> and <tool_call> must be suppressed.
            for id in tok_for_handler.encode_ordinary("\n\n").unwrap() {
                let _ = tx.send(make_token_event(
                    id,
                    sys::WARP_PHASE_ANSWER,
                    false,
                    sys::WARP_FINISH_NONE,
                ));
            }
        }
        let _ = tx.send(make_token_event(
            TOKEN_TOOL_CALL_OPEN,
            sys::WARP_PHASE_ANSWER,
            false,
            sys::WARP_FINISH_NONE,
        ));
        for id in tok_for_handler.encode_ordinary(&xml_for_handler).unwrap() {
            let _ = tx.send(make_token_event(
                id,
                sys::WARP_PHASE_ANSWER,
                false,
                sys::WARP_FINISH_NONE,
            ));
        }
        let _ = tx.send(make_token_event(
            TOKEN_TOOL_CALL_CLOSE,
            sys::WARP_PHASE_ANSWER,
            false,
            sys::WARP_FINISH_NONE,
        ));
        let _ = tx.send(make_token_event(
            TOKEN_IM_END,
            sys::WARP_PHASE_ANSWER,
            true,
            sys::WARP_FINISH_STOP,
        ));
    });

    // 1. Streaming SSE with bounded holdback streaming: incremental arg chunks, zero tag leak, zero empty content delta.
    let resp = app
        .clone()
        .oneshot(post_chat_req(json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "run code"}],
            "tools": tools,
            "tool_choice": "auto",
            "stream": true
        })))
        .await
        .unwrap();
    let (st, frames) = read_sse_events(resp).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(frames.last().map(String::as_str), Some("[DONE]"));

    let summary = collect_sse_tool_call_summary(&frames[..frames.len() - 1]);
    assert_eq!(summary.reasoning, "need python");
    assert!(
        summary.non_init_content.is_empty(),
        "interstitial whitespace leaked as content: {:?}",
        summary.non_init_content
    );
    assert_eq!(summary.tool_name, "run_python");
    assert_eq!(summary.finish_reason, "tool_calls");
    // Bounded holdback streaming emits multiple incremental chunks for the string `code` parameter.
    assert!(
        summary.arg_chunks.len() > 5,
        "expected incremental holdback-streaming arg deltas, got {} chunks",
        summary.arg_chunks.len()
    );

    let sse_args_str: String = summary.arg_chunks.concat();
    let sse_args: Value = serde_json::from_str(&sse_args_str).expect("valid JSON tool arguments");
    assert_eq!(sse_args["code"], code_body);
    assert_eq!(sse_args["timeout_s"], json!(30));
    assert_eq!(sse_args["strict"], json!(true));
    assert_eq!(sse_args["tags"], json!(["fast", "safe"]));
    assert_eq!(sse_args["meta"], json!({"env": "prod"}));

    let rec_auto = &backend.recorded()[0];
    assert!(rec_auto.has_grammar_matcher);
    assert_ne!(rec_auto.flags & sys::WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT, 0);
    assert_ne!(
        rec_auto.flags & sys::WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER,
        0
    );

    // 2. Non-streaming with tool_choice="required" + reasoning_effort="off" (grammar_after_thought=false, lazy=false).
    let resp = app
        .clone()
        .oneshot(post_chat_req(json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "run code"}],
            "tools": tools,
            "tool_choice": "required",
            "reasoning_effort": "off"
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "non-streaming tool call failed: {val}");
    assert_eq!(val["choices"][0]["finish_reason"], "tool_calls");
    assert!(val["choices"][0]["message"]["content"].is_null());
    let non_stream_args_str =
        val["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .expect("arguments string");
    let non_stream_args: Value = serde_json::from_str(non_stream_args_str).unwrap();
    assert_eq!(non_stream_args, sse_args);

    let rec_req = &backend.recorded()[1];
    assert!(rec_req.has_grammar_matcher);
    assert_eq!(rec_req.flags & sys::WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT, 0);
    assert_eq!(
        rec_req.flags & sys::WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER,
        0
    );

    // 3. tool_choice Named -> immediate XML grammar (lazy=false), grammar_after_thought=true when thinking enabled.
    let resp = app
        .clone()
        .oneshot(post_chat_req(json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "run named tool"}],
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "run_python"}}
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "tool_choice=named failed: {val}");
    assert_eq!(val["choices"][0]["finish_reason"], "tool_calls");
    let rec_named = &backend.recorded()[2];
    assert!(rec_named.has_grammar_matcher);
    assert_ne!(
        rec_named.flags & sys::WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT,
        0
    );
    assert_eq!(
        rec_named.flags & sys::WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER,
        0
    );

    // 4. tool_choice="none" -> no matcher, -100.0 logit bias on TOKEN_TOOL_CALL_OPEN (248058).
    let tok_none = model.tokenizer.clone();
    backend.set_submit_handler(move |_params, tx| {
        for id in tok_none.encode_ordinary("plain text").unwrap() {
            let _ = tx.send(make_token_event(
                id,
                sys::WARP_PHASE_ANSWER,
                false,
                sys::WARP_FINISH_NONE,
            ));
        }
        let _ = tx.send(make_token_event(
            TOKEN_IM_END,
            sys::WARP_PHASE_ANSWER,
            true,
            sys::WARP_FINISH_STOP,
        ));
    });
    let resp = app
        .oneshot(post_chat_req(json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "no tools"}],
            "tools": tools,
            "tool_choice": "none",
            "reasoning_effort": "off"
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "tool_choice=none failed: {val}");
    assert_eq!(val["choices"][0]["message"]["content"], "plain text");

    let rec_none = &backend.recorded()[3];
    assert!(!rec_none.has_grammar_matcher);
    assert!(
        rec_none
            .logit_biases
            .iter()
            .any(|b| { b.token_id == TOKEN_TOOL_CALL_OPEN && (b.bias - (-100.0)).abs() < 1e-4 })
    );

    state.shutdown().await;
}

#[tokio::test]
async fn qwen4_multimodal_tool_reordering_4096x4096_and_aspect_ratio_red_control() {
    let model = load_synthetic_qwen4_model("multimodal", true);
    let backend = Qwen4MockBackend::new(Arc::clone(&model));
    let (app, state) = make_app(Arc::clone(&backend));

    // 1. Tool results arrive out-of-order (call_2 then call_1) with distinct images.
    //    Use semi-transparent RGBA for img_user to also verify AlphaPolicy::DiscardRgb8 keeps
    //    exact RGB bytes [200, 10, 10] without white compositing.
    //    Qwen4ChatEncoder MUST reorder tool results BEFORE image harvesting so staged images
    //    match [user_img, call_1_img, call_2_img] 1:1 with <|image_pad|> spans!
    let img_user = encode_solid_rgba_png(256, 256, [200, 10, 10, 128]); // red, semi-transparent RGBA
    let img_call1 = encode_solid_png(320, 256, [10, 200, 10]); // green (width 320, 80 tokens)
    let img_call2 = encode_solid_png(256, 320, [10, 10, 200]); // blue  (height 320, 80 tokens)

    let resp = app
        .clone()
        .oneshot(post_chat_req(json!({
            "model": QWEN4_MODEL_ID,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "inspect"},
                        {"type": "image_url", "image_url": {"url": png_data_uri(&img_user)}}
                    ]
                },
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "fetch", "arguments": "{\"slot\":1}"}},
                        {"id": "call_2", "type": "function", "function": {"name": "fetch", "arguments": "{\"slot\":2}"}}
                    ]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_2",
                    "content": [
                        {"type": "text", "text": "second_tool"},
                        {"type": "image_url", "image_url": {"url": png_data_uri(&img_call2)}}
                    ]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": [
                        {"type": "text", "text": "first_tool"},
                        {"type": "image_url", "image_url": {"url": png_data_uri(&img_call1)}}
                    ]
                }
            ],
            "reasoning_effort": "off"
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "tool-reorder multimodal failed: {val}");

    let rec0 = backend.recorded()[0].clone();
    assert_ne!(rec0.flags & sys::WARP_REQ_FLAG_MULTIMODAL_PAYLOAD, 0);
    assert_eq!(rec0.media_items.len(), 3);

    // Verify exact post-reorder image sequence: user (red 256x256), call_1 (green 320x256), call_2 (blue 256x320).
    let expected = [
        (256u32, 256u32, 64u32, [200u8, 10, 10]),
        (320, 256, 80, [10, 200, 10]),
        (256, 320, 80, [10, 10, 200]),
    ];
    for (item, (ew, eh, etok, ergb)) in rec0.media_items.iter().zip(expected) {
        let StagedMediaPayload::Image(img) = &item.payload else {
            panic!("expected Image payload");
        };
        assert_eq!(
            (img.meta.width, img.meta.height, img.meta.soft_tokens),
            (ew, eh, etok)
        );
        assert_eq!(&img.rgb8[0..3], &ergb);
        assert_eq!(
            img.meta.content_hash,
            compute_content_hash(ew, eh, &img.rgb8)
        );

        let start = item.span.token_offset as usize;
        let count = item.span.token_count as usize;
        assert_eq!(count, etok as usize);
        assert_eq!(rec0.prompt_tokens[start - 1], TOKEN_VISION_START);
        assert!(
            rec0.prompt_tokens[start..start + count]
                .iter()
                .all(|&t| t == TOKEN_IMAGE_PAD)
        );
        assert_eq!(rec0.prompt_tokens[start + count], TOKEN_VISION_END);
    }

    // Verify reordered tool text order in prompt: "first_tool" appears before "second_tool".
    let decoded_prompt = model.tokenizer.decode(&rec0.prompt_tokens, false).unwrap();
    let pos_first = decoded_prompt
        .find("first_tool")
        .expect("first_tool in prompt");
    let pos_second = decoded_prompt
        .find("second_tool")
        .expect("second_tool in prompt");
    assert!(
        pos_first < pos_second,
        "tool results were not reordered before encoding"
    );

    // 2. Max-resolution 4096x4096 (16,777,216 px = 48 MiB RGB8 = 16,384 soft tokens) accepted!
    let img_4096 = encode_solid_png(4096, 4096, [42, 84, 126]);
    let resp = app
        .clone()
        .oneshot(post_chat_req(json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": png_data_uri(&img_4096)}}
                ]
            }],
            "reasoning_effort": "off"
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "4096x4096 Qwen4 image must pass: {val}");

    let rec1 = &backend.recorded()[1];
    assert_eq!(rec1.media_items.len(), 1);
    let StagedMediaPayload::Image(big_img) = &rec1.media_items[0].payload else {
        panic!("expected Image payload");
    };
    assert_eq!(big_img.meta.width, 4096);
    assert_eq!(big_img.meta.height, 4096);
    assert_eq!(big_img.meta.soft_tokens, 16_384);
    assert_eq!(big_img.rgb8.len(), 48 * 1024 * 1024);
    assert_eq!(rec1.media_items[0].span.token_count, 16_384);

    // 3. Negative red controls: aspect ratio > 200 -> HTTP 400 invalid_image; audio -> HTTP 400 audio_not_supported.
    let bad_ratio = encode_solid_png(2010, 10, [1, 2, 3]);
    let resp = app
        .clone()
        .oneshot(post_chat_req(json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": png_data_uri(&bad_ratio)}}
                ]
            }],
            "reasoning_effort": "off"
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(
        st,
        StatusCode::BAD_REQUEST,
        "aspect ratio > 200 must return 400: {val}"
    );
    assert_eq!(val["error"]["code"], "invalid_image");

    let resp = app
        .oneshot(post_chat_req(json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
                ]
            }]
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(val["error"]["code"], "audio_not_supported");

    state.shutdown().await;
}

#[tokio::test]
async fn qwen4_prometheus_metrics_export_gdn_snapshots_and_ple_gauges() {
    let model = load_synthetic_qwen4_model("metrics", true);
    let backend = Qwen4MockBackend::new(Arc::clone(&model));
    let (app, state) = make_app(Arc::clone(&backend));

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
    let body = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .expect("utf8 metrics body");

    let lines: HashMap<&str, &str> = body
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .filter_map(|l| l.split_once(' '))
        .collect();

    assert_eq!(
        lines.get("warp_engine_gdn_snapshots_evacuated_total"),
        Some(&"17")
    );
    assert_eq!(
        lines.get("warp_engine_gdn_snapshots_restored_total"),
        Some(&"13")
    );
    assert_eq!(lines.get("warp_engine_gdn_snapshots_live"), Some(&"5"));
    assert_eq!(
        lines.get("warp_engine_gdn_snapshots_evicted_total"),
        Some(&"3")
    );
    assert_eq!(
        lines.get("warp_engine_gdn_snapshots_pinned_bytes"),
        Some(&"335544320")
    );
    assert_eq!(
        lines.get(r#"warp_model_vram_gdn_bytes{model="qwen4:35b-a3b"}"#),
        Some(&"268435456")
    );
    assert_eq!(
        lines.get(r#"warp_model_ple_placement{model="qwen4:35b-a3b"}"#),
        Some(&"1")
    );
    assert_eq!(
        lines.get(r#"warp_model_has_ple{model="qwen4:35b-a3b"}"#),
        Some(&"1")
    );
    assert_eq!(
        lines.get(r#"warp_model_host_ple_bytes{model="qwen4:35b-a3b"}"#),
        Some(&"20971520")
    );

    state.shutdown().await;
}
