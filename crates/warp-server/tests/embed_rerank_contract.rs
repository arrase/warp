use std::collections::HashMap;
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use http::{Method, Request, StatusCode, header};
use http_body_util::BodyExt;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use serde_json::{Map, Value, json};
use tokio::sync::{Notify, mpsc};
use tower::ServiceExt;
use warp_ffi::{MediaKind, sys};
use warp_media_audio::AudioProfile;
use warp_media_image::ImageProfile;
use warp_security::{ApiError, SecurityConfig};
use warp_server::{
    AppState, CancelHandle, ClassifySubmitParams, EmbedSubmitParams, EventFields, EventStreamRx,
    InferenceBackend, LoadedClassifyModel, LoadedEmbedModel, MAX_EMBED_DIM, MockEvent, ModelHandle,
    ModelLookupError, ModelQueryEntry, PrepareInput, PreparedPrompt, ServerRuntimeConfig,
    SubmitParams, build_router, encode_embedding_base64,
};
use warp_tokenizer::gemma4::{
    EmbeddingGemma2Encoder, Gemma4Tokenizer, TOKEN_BOS, TOKEN_CHANNEL_END, TOKEN_CHANNEL_START,
    TOKEN_EOS, TOKEN_ESCAPE_QUOTE, TOKEN_NEWLINE, TOKEN_TOOL_CALL_END, TOKEN_TOOL_CALL_START,
    TOKEN_TOOL_RESPONSE_START, TOKEN_TURN_END, TOKEN_TURN_START,
};
use warp_tokenizer::qwen35::{
    DeciderCapabilities, DeciderEncoder, DeciderMetadata, MARKER_TOKEN, MAX_OPTIONS,
    Qwen35Tokenizer, SEPARATOR_TOKEN,
};
use warp_tokenizer::{CompiledGrammar, TokenizerError};

const CHAT_MODEL_ID: &str = "gemma4:12b-it-qat";
const CLASSIFY_MODEL_ID: &str = "pplx-decider:4b";
const EMBED_MODEL_ID: &str = "embeddinggemma-2:latest";
const TEST_TEMPERATURE: f64 = 1.3302962111834522;
const BOI_ID: u32 = 255_999;
const BOA_ID: u32 = 256_000;
const IMG_ID: u32 = 258_880;
const AUD_ID: u32 = 258_881;
const EOI_ID: u32 = 258_882;
const EOA_ID: u32 = 258_883;

fn synthetic_gemma4_tokenizer() -> Arc<Gemma4Tokenizer> {
    let specials: &[(u32, &str)] = &[
        (0, "<pad>"),
        (TOKEN_EOS as u32, "<eos>"),
        (TOKEN_BOS as u32, "<bos>"),
        (3, "<unk>"),
        (46, "<|tool>"),
        (47, "<tool|>"),
        (TOKEN_TOOL_CALL_START as u32, "<|tool_call>"),
        (TOKEN_TOOL_CALL_END as u32, "<tool_call|>"),
        (TOKEN_TOOL_RESPONSE_START as u32, "<|tool_response>"),
        (51, "<tool_response|>"),
        (TOKEN_ESCAPE_QUOTE as u32, r#"<|"|>"#),
        (98, "<|think|>"),
        (TOKEN_CHANNEL_START as u32, "<|channel>"),
        (TOKEN_CHANNEL_END as u32, "<channel|>"),
        (TOKEN_TURN_START as u32, "<|turn>"),
        (TOKEN_TURN_END as u32, "<turn|>"),
        (BOI_ID, "<|image>"),
        (BOA_ID, "<|audio>"),
        (IMG_ID, "<|image|>"),
        (AUD_ID, "<|audio|>"),
        (EOI_ID, "<image|>"),
        (EOA_ID, "<audio|>"),
    ];

    let mut vocab = Map::new();
    let mut added_tokens = Vec::with_capacity(specials.len());
    for &(id, content) in specials {
        vocab.insert(content.to_owned(), Value::from(id));
        added_tokens.push(json!({
            "id": id,
            "content": content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    }
    vocab.insert("\n".to_owned(), Value::from(TOKEN_NEWLINE as u32));
    for byte in 0u8..=255 {
        vocab.insert(
            format!("<0x{byte:02X}>"),
            Value::from(238u32 + u32::from(byte)),
        );
    }
    let mut next_id = 500u32;
    for ch in ["\u{2581}", "\t", "\r"] {
        vocab.insert(ch.to_owned(), Value::from(next_id));
        next_id += 1;
    }
    for b in 0x21u8..=0x7Eu8 {
        vocab.insert((b as char).to_string(), Value::from(next_id));
        next_id += 1;
    }

    let bytes = serde_json::to_vec(&json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": {
            "type": "Replace",
            "pattern": { "String": " " },
            "content": "\u{2581}"
        },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": { "String": " " },
            "behavior": "MergedWithPrevious",
            "invert": false
        },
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
            "fuse_unk": true,
            "byte_fallback": true,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        }
    }))
    .expect("serialize synthetic Gemma4 tokenizer");
    Arc::new(Gemma4Tokenizer::from_json_bytes(&bytes).expect("build synthetic Gemma4Tokenizer"))
}

fn default_task_prompts() -> HashMap<String, String> {
    HashMap::from([
        (
            "Retrieval".to_owned(),
            "task: search result | query: ".to_owned(),
        ),
        (
            "Reranking".to_owned(),
            "task: search result | query: ".to_owned(),
        ),
        (
            "SearchQuery".to_owned(),
            "task: search result | query: ".to_owned(),
        ),
        ("Document".to_owned(), "title: none | text: ".to_owned()),
    ])
}

fn build_synthetic_embed_model(max_batch: u32) -> Arc<LoadedEmbedModel> {
    let tok = synthetic_gemma4_tokenizer();
    let prompts = default_task_prompts();
    let encoder = Arc::new(EmbeddingGemma2Encoder::from_tokenizer_and_meta(
        tok,
        prompts.clone(),
        2048,
    ));
    Arc::new(LoadedEmbedModel::from_parts(
        EMBED_MODEL_ID,
        encoder,
        max_batch,
        2048,
        512,
        768,
        Some(ImageProfile::gemma4_default()),
        Some(AudioProfile::embedding_gemma2()),
        prompts,
    ))
}

fn build_synthetic_classify_model() -> Arc<LoadedClassifyModel> {
    let mut vocab = Map::new();
    let mut n_shifted = 0u32;
    for b in 0u32..256 {
        let is_direct =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let ch = if is_direct {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n_shifted).unwrap();
            n_shifted += 1;
            c
        };
        vocab.insert(ch.to_string(), json!(b));
    }
    let mut next_id = 256u32;
    let mut added_tokens = Vec::new();
    let mut codes = Vec::with_capacity(MAX_OPTIONS);
    let mut token_ids = Vec::with_capacity(MAX_OPTIONS);
    for i in 0..MAX_OPTIONS {
        let code = format!("OPT{i:03}");
        let id = next_id;
        next_id += 1;
        added_tokens.push(json!({"id": id, "content": code, "special": false}));
        codes.push(code);
        token_ids.push(id as i32);
    }
    for (tok, special) in [
        (MARKER_TOKEN, false),
        (SEPARATOR_TOKEN, false),
        ("<|im_start|>", true),
        ("<|im_end|>", true),
    ] {
        let id = next_id;
        next_id += 1;
        added_tokens.push(json!({"id": id, "content": tok, "special": special}));
    }
    let tok_bytes = serde_json::to_vec(&json!({
        "added_tokens": added_tokens,
        "model": { "type": "BPE", "vocab": vocab, "merges": [] }
    }))
    .expect("serialize synthetic Qwen3.5 tokenizer");
    let tokenizer = Qwen35Tokenizer::from_json_bytes(&tok_bytes).expect("build Qwen35Tokenizer");
    let metadata = DeciderMetadata {
        readout_codes: codes,
        readout_token_ids: token_ids,
        temperature: TEST_TEMPERATURE,
        capabilities: DeciderCapabilities::default(),
    };
    let encoder = DeciderEncoder::from_parts(tokenizer, metadata).expect("build DeciderEncoder");
    Arc::new(LoadedClassifyModel::from_encoder(
        CLASSIFY_MODEL_ID,
        32_768,
        encoder,
    ))
}

struct StubChatModel {
    model_id: String,
}

impl ModelHandle for StubChatModel {
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn max_context_tokens(&self) -> u32 {
        4096
    }
    fn vocab_size(&self) -> usize {
        1024
    }
    fn default_temperature(&self) -> f32 {
        0.0
    }
    fn default_top_k(&self) -> i32 {
        1
    }
    fn default_top_p(&self) -> f32 {
        1.0
    }
    fn prepare_request(
        &self,
        _input: &PrepareInput,
        _is_cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedPrompt, TokenizerError> {
        Ok(PreparedPrompt {
            prompt_tokens: vec![TOKEN_BOS, 10, 11],
            enable_thinking: false,
            reasoning_effort: None,
            prompt_opens_thought: false,
            image_spans: Vec::new(),
            audio_spans: Vec::new(),
            grammar: CompiledGrammar {
                matcher: None,
                lazy_tool_trigger: false,
                grammar_after_thought: false,
                extra_logit_biases: Vec::new(),
            },
        })
    }
    fn token_bytes(&self, token_id: i32) -> &[u8] {
        match token_id {
            10 => b"ok",
            _ => b"",
        }
    }
    fn is_special_token(&self, token_id: i32) -> bool {
        token_id == TOKEN_TURN_END
    }
}

type EmbedHandler =
    Box<dyn Fn(&EmbedSubmitParams, mpsc::UnboundedSender<MockEvent>) + Send + Sync + 'static>;
type ClassifyHandler =
    Box<dyn Fn(&ClassifySubmitParams, mpsc::UnboundedSender<MockEvent>) + Send + Sync + 'static>;
type ChatHandler =
    Box<dyn Fn(&SubmitParams, mpsc::UnboundedSender<MockEvent>) + Send + Sync + 'static>;

struct FullMockBackend {
    chat_model: Arc<StubChatModel>,
    classify_model: Option<Arc<LoadedClassifyModel>>,
    embed_model: Arc<LoadedEmbedModel>,
    embed_submits: Mutex<Vec<EmbedSubmitParams>>,
    classify_submits: Mutex<Vec<ClassifySubmitParams>>,
    embed_handler: Mutex<Option<EmbedHandler>>,
    classify_handler: Mutex<Option<ClassifyHandler>>,
    chat_handler: Mutex<Option<ChatHandler>>,
    metrics: Mutex<sys::warp_engine_metrics_t>,
    models: Mutex<Vec<ModelQueryEntry>>,
    cancelled_ids: Mutex<Vec<u64>>,
    unregistered_embed_ids: Mutex<Vec<u64>>,
    next_call: AtomicU64,
}

impl FullMockBackend {
    fn new(include_classify: bool, embed_max_batch: u32) -> Arc<Self> {
        let embed_model = build_synthetic_embed_model(embed_max_batch);
        let classify_model = include_classify.then(build_synthetic_classify_model);
        let mut models = vec![
            ModelQueryEntry {
                model_id: CHAT_MODEL_ID.to_owned(),
                residency: sys::WARP_RESIDENCY_VRAM_ACTIVE as u32,
                max_batch: 4,
                max_context_tokens: 4096,
                pipeline: sys::WARP_PIPELINE_A as u32,
                ..Default::default()
            },
            ModelQueryEntry {
                model_id: EMBED_MODEL_ID.to_owned(),
                residency: sys::WARP_RESIDENCY_VRAM_ACTIVE as u32,
                max_batch: embed_max_batch,
                max_context_tokens: 2048,
                has_vision: true,
                has_audio: true,
                audio_mode: sys::WARP_AUDIO_MODE_VRAM as u32,
                vram_audio_bytes: 128 * 1024 * 1024,
                pinned_audio_bytes: 0,
                pipeline: sys::WARP_PIPELINE_B as u32,
                embedding_dim: 768,
                ..Default::default()
            },
        ];
        if classify_model.is_some() {
            models.push(ModelQueryEntry {
                model_id: CLASSIFY_MODEL_ID.to_owned(),
                residency: sys::WARP_RESIDENCY_VRAM_ACTIVE as u32,
                max_batch: 1,
                max_context_tokens: 32_768,
                pipeline: sys::WARP_PIPELINE_A as u32,
                ..Default::default()
            });
        }
        Arc::new(Self {
            chat_model: Arc::new(StubChatModel {
                model_id: CHAT_MODEL_ID.to_owned(),
            }),
            classify_model,
            embed_model,
            embed_submits: Mutex::new(Vec::new()),
            classify_submits: Mutex::new(Vec::new()),
            embed_handler: Mutex::new(None),
            classify_handler: Mutex::new(None),
            chat_handler: Mutex::new(None),
            metrics: Mutex::new(sys::warp_engine_metrics_t::default()),
            models: Mutex::new(models),
            cancelled_ids: Mutex::new(Vec::new()),
            unregistered_embed_ids: Mutex::new(Vec::new()),
            next_call: AtomicU64::new(0),
        })
    }

    fn set_embed_handler<F>(&self, f: F)
    where
        F: Fn(&EmbedSubmitParams, mpsc::UnboundedSender<MockEvent>) + Send + Sync + 'static,
    {
        *self.embed_handler.lock().unwrap() = Some(Box::new(f));
    }

    fn set_classify_handler<F>(&self, f: F)
    where
        F: Fn(&ClassifySubmitParams, mpsc::UnboundedSender<MockEvent>) + Send + Sync + 'static,
    {
        *self.classify_handler.lock().unwrap() = Some(Box::new(f));
    }

    fn set_chat_handler<F>(&self, f: F)
    where
        F: Fn(&SubmitParams, mpsc::UnboundedSender<MockEvent>) + Send + Sync + 'static,
    {
        *self.chat_handler.lock().unwrap() = Some(Box::new(f));
    }
}

/// Deterministic L2-normalized embedding vector derived from an item's token slice.
fn deterministic_embed_vec(tokens: &[i32], dim: usize) -> Vec<f32> {
    let mut hash = 0x811c_9dc5u32;
    for &t in tokens {
        hash ^= t as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    let mut vec = Vec::with_capacity(dim);
    let mut state = hash | 1;
    let mut norm_sq = 0.0f64;
    for i in 0..dim {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let val = ((state.wrapping_add(i as u32) as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        norm_sq += f64::from(val) * f64::from(val);
        vec.push(val);
    }
    let inv = (1.0 / norm_sq.sqrt()) as f32;
    for v in &mut vec {
        *v *= inv;
    }
    vec
}

fn make_embed_event(step_index: u32, floats: Vec<f32>, finished: bool) -> MockEvent {
    MockEvent {
        event: EventFields {
            token_id: -1,
            logprob: 0.0,
            step_index,
            status: sys::WARP_OK as u32,
            aux_u32: floats.len() as u32,
            flags: if finished {
                sys::WARP_EVENT_FLAG_FINISHED
            } else {
                sys::WARP_EVENT_FLAG_NONE
            },
            top_logprobs_count: 0,
            event_kind: sys::WARP_EVENT_EMBED as u8,
            reasoning_phase: sys::WARP_PHASE_ANSWER as u8,
            finish_reason: if finished {
                sys::WARP_FINISH_STOP as u8
            } else {
                sys::WARP_FINISH_NONE as u8
            },
        },
        top_logprobs: Vec::new(),
        classify_logits: Vec::new(),
        embed_floats: floats,
    }
}

fn make_classify_event(step_index: u32, logits: Vec<f32>, finished: bool) -> MockEvent {
    MockEvent {
        event: EventFields {
            token_id: -1,
            logprob: 0.0,
            step_index,
            status: sys::WARP_OK as u32,
            aux_u32: logits.len() as u32,
            flags: if finished {
                sys::WARP_EVENT_FLAG_FINISHED
            } else {
                sys::WARP_EVENT_FLAG_NONE
            },
            top_logprobs_count: 0,
            event_kind: sys::WARP_EVENT_CLASSIFY as u8,
            reasoning_phase: sys::WARP_PHASE_ANSWER as u8,
            finish_reason: if finished {
                sys::WARP_FINISH_STOP as u8
            } else {
                sys::WARP_FINISH_NONE as u8
            },
        },
        top_logprobs: Vec::new(),
        classify_logits: logits,
        embed_floats: Vec::new(),
    }
}

struct SharedFullMockBackend(Arc<FullMockBackend>);

impl InferenceBackend for SharedFullMockBackend {
    fn get_model(&self, model_id: &str) -> Option<Arc<dyn ModelHandle>> {
        if model_id == CHAT_MODEL_ID {
            Some(Arc::clone(&self.0.chat_model) as Arc<dyn ModelHandle>)
        } else {
            None
        }
    }

    fn get_chat_model(&self, model_id: &str) -> Result<Arc<dyn ModelHandle>, ModelLookupError> {
        if model_id == CHAT_MODEL_ID {
            Ok(Arc::clone(&self.0.chat_model) as Arc<dyn ModelHandle>)
        } else if model_id == EMBED_MODEL_ID
            || (model_id == CLASSIFY_MODEL_ID && self.0.classify_model.is_some())
        {
            Err(ModelLookupError::UnsupportedCapability)
        } else {
            Err(ModelLookupError::NotFound)
        }
    }

    fn get_classify_model(
        &self,
        model_id: &str,
    ) -> Result<Arc<LoadedClassifyModel>, ModelLookupError> {
        if model_id == CLASSIFY_MODEL_ID
            && let Some(m) = &self.0.classify_model
        {
            return Ok(Arc::clone(m));
        }
        if model_id == CHAT_MODEL_ID || model_id == EMBED_MODEL_ID {
            Err(ModelLookupError::UnsupportedCapability)
        } else {
            Err(ModelLookupError::NotFound)
        }
    }

    fn get_embed_model(&self, model_id: &str) -> Result<Arc<LoadedEmbedModel>, ModelLookupError> {
        if model_id == EMBED_MODEL_ID {
            Ok(Arc::clone(&self.0.embed_model))
        } else if model_id == CHAT_MODEL_ID
            || (model_id == CLASSIFY_MODEL_ID && self.0.classify_model.is_some())
        {
            Err(ModelLookupError::UnsupportedCapability)
        } else {
            Err(ModelLookupError::NotFound)
        }
    }

    fn find_default_classify_model(&self) -> Option<Arc<LoadedClassifyModel>> {
        self.0.classify_model.as_ref().map(Arc::clone)
    }

    fn find_default_embed_model(&self) -> Option<Arc<LoadedEmbedModel>> {
        Some(Arc::clone(&self.0.embed_model))
    }

    fn models_query(&self) -> Result<Vec<ModelQueryEntry>, ApiError> {
        Ok(self.0.models.lock().unwrap().clone())
    }

    fn engine_metrics(&self) -> Result<sys::warp_engine_metrics_t, ApiError> {
        Ok(*self.0.metrics.lock().unwrap())
    }

    fn register_and_submit(
        &self,
        params: SubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError> {
        let (tx, rx) = mpsc::unbounded_channel();
        if let Some(handler) = self.0.chat_handler.lock().unwrap().as_ref() {
            handler(&params, tx);
        } else {
            let _ = tx.send(MockEvent {
                event: EventFields {
                    token_id: 10,
                    logprob: -0.1,
                    step_index: 0,
                    status: sys::WARP_OK as u32,
                    aux_u32: 0,
                    flags: sys::WARP_EVENT_FLAG_FINISHED,
                    top_logprobs_count: 0,
                    event_kind: sys::WARP_EVENT_TOKEN as u8,
                    reasoning_phase: sys::WARP_PHASE_ANSWER as u8,
                    finish_reason: sys::WARP_FINISH_STOP as u8,
                },
                top_logprobs: Vec::new(),
                classify_logits: Vec::new(),
                embed_floats: Vec::new(),
            });
        }
        let cancel = CancelHandle::Backend {
            backend: Arc::new(SharedFullMockBackend(Arc::clone(&self.0))),
            request_id: params.request_id,
            active: true,
        };
        Ok((EventStreamRx::Mock(rx), cancel))
    }

    fn register_and_submit_classify(
        &self,
        params: ClassifySubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError> {
        self.0.classify_submits.lock().unwrap().push(params.clone());
        let (tx, rx) = mpsc::unbounded_channel();
        if let Some(handler) = self.0.classify_handler.lock().unwrap().as_ref() {
            handler(&params, tx);
        } else {
            let n = params.markers.len();
            for i in 0..n {
                let logits = vec![0.0f32, (n - i) as f32];
                let _ = tx.send(make_classify_event(i as u32, logits, i + 1 == n));
            }
        }
        let cancel = CancelHandle::Backend {
            backend: Arc::new(SharedFullMockBackend(Arc::clone(&self.0))),
            request_id: params.request_id,
            active: true,
        };
        Ok((EventStreamRx::Mock(rx), cancel))
    }

    fn register_and_submit_embed(
        &self,
        params: EmbedSubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError> {
        self.0.next_call.fetch_add(1, Ordering::Relaxed);
        self.0.embed_submits.lock().unwrap().push(params.clone());
        let (tx, rx) = mpsc::unbounded_channel();
        if let Some(handler) = self.0.embed_handler.lock().unwrap().as_ref() {
            handler(&params, tx);
        } else {
            let batch_size = params.seq_offsets.len() - 1;
            let dim = params.dimensions as usize;
            for b in 0..batch_size {
                let s = params.seq_offsets[b] as usize;
                let e = params.seq_offsets[b + 1] as usize;
                let vec = deterministic_embed_vec(&params.tokens[s..e], dim);
                let _ = tx.send(make_embed_event(b as u32, vec, b + 1 == batch_size));
            }
        }
        let cancel = CancelHandle::Backend {
            backend: Arc::new(SharedFullMockBackend(Arc::clone(&self.0))),
            request_id: params.request_id,
            active: true,
        };
        Ok((EventStreamRx::Mock(rx), cancel))
    }

    fn unregister_stream(&self, _request_id: u64) {}

    fn unregister_embed_stream(&self, request_id: u64) {
        self.0
            .unregistered_embed_ids
            .lock()
            .unwrap()
            .push(request_id);
    }

    fn cancel(&self, request_id: u64) {
        self.0.cancelled_ids.lock().unwrap().push(request_id);
    }

    fn answer_now(&self, _request_id: u64) -> Result<(), ApiError> {
        Ok(())
    }
}

fn make_app(
    backend: Arc<FullMockBackend>,
    max_concurrency: usize,
) -> (axum::Router, Arc<AppState>) {
    let cfg = ServerRuntimeConfig {
        max_concurrency,
        ..ServerRuntimeConfig::default()
    };
    let state = Arc::new(
        AppState::from_backend_for_test(Arc::new(SharedFullMockBackend(backend)), cfg)
            .expect("AppState"),
    );
    let router = build_router(Arc::clone(&state), Arc::new(SecurityConfig::default()));
    (router, state)
}

fn post_json_req(path: &str, body: Value) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(path)
        .header(header::HOST, "127.0.0.1:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap()
}

fn get_req(path: &str) -> Request<Body> {
    Request::builder()
        .method(Method::GET)
        .uri(path)
        .header(header::HOST, "127.0.0.1:8080")
        .body(Body::empty())
        .unwrap()
}

async fn read_json(resp: axum::response::Response) -> (StatusCode, Value) {
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&bytes).unwrap_or_else(|e| {
        panic!(
            "invalid JSON (status {status}): '{}' ({e})",
            String::from_utf8_lossy(&bytes)
        )
    });
    (status, val)
}

fn build_png_data_uri(width: u32, height: u32) -> String {
    let img = RgbImage::from_fn(width, height, |x, _| {
        if x < width / 2 {
            Rgb([220, 40, 40])
        } else {
            Rgb([40, 80, 220])
        }
    });
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img)
        .write_to(&mut buf, ImageFormat::Png)
        .unwrap();
    format!(
        "data:image/png;base64,{}",
        STANDARD.encode(buf.into_inner())
    )
}

fn build_wav_b64(sample_rate: u32, num_frames: usize) -> String {
    let data_bytes = num_frames * 2;
    let riff_len = 36u32 + data_bytes as u32;
    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    for i in 0..num_frames {
        let phase = 2.0 * std::f64::consts::PI * 440.0 * (i as f64) / f64::from(sample_rate);
        let sample = (phase.sin() * 12_000.0) as i16;
        out.extend_from_slice(&sample.to_le_bytes());
    }
    STANDARD.encode(out)
}

fn build_ogg_opus_b64() -> String {
    fn ogg_crc(data: &[u8]) -> u32 {
        let mut crc = 0u32;
        for &byte in data {
            crc ^= u32::from(byte) << 24;
            for _ in 0..8 {
                crc = if (crc & 0x8000_0000) != 0 {
                    (crc << 1) ^ 0x04C1_1DB7
                } else {
                    crc << 1
                };
            }
        }
        crc
    }
    fn page(flags: u8, granule: u64, seq: u32, payload: &[u8]) -> Vec<u8> {
        let mut p = Vec::with_capacity(28 + payload.len());
        p.extend_from_slice(b"OggS");
        p.push(0);
        p.push(flags);
        p.extend_from_slice(&granule.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes());
        p.extend_from_slice(&seq.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        p.push(1);
        p.push(payload.len() as u8);
        p.extend_from_slice(payload);
        let crc = ogg_crc(&p);
        p[22..26].copy_from_slice(&crc.to_le_bytes());
        p
    }
    let mut head = Vec::with_capacity(19);
    head.extend_from_slice(b"OpusHead");
    head.push(1);
    head.push(2);
    head.extend_from_slice(&312u16.to_le_bytes());
    head.extend_from_slice(&48_000u32.to_le_bytes());
    head.extend_from_slice(&0i16.to_le_bytes());
    head.push(0);
    let mut tags = Vec::new();
    tags.extend_from_slice(b"OpusTags");
    tags.extend_from_slice(&4u32.to_le_bytes());
    tags.extend_from_slice(b"warp");
    tags.extend_from_slice(&0u32.to_le_bytes());
    let mut out = page(0x02, 0, 0, &head);
    out.extend_from_slice(&page(0x00, 0, 1, &tags));
    out.extend_from_slice(&page(0x04, 960, 2, &[0xF8, 0xFF, 0xFE]));
    STANDARD.encode(out)
}

fn decode_b64_f32_le(b64: &str) -> Vec<f32> {
    let bytes = STANDARD.decode(b64).expect("valid base64");
    assert!(bytes.len().is_multiple_of(4));
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[tokio::test]
async fn embeddings_accepts_all_five_input_formats_mrl_base64_and_task_prompt_contract() {
    let backend = FullMockBackend::new(true, 64);
    let (app, state) = make_app(Arc::clone(&backend), 4);

    // 1. Single string across all 4 valid MRL dims (128, 256, 512, 768) in float & base64.
    for dim in [128u32, 256, 512, 768] {
        let resp_f = app
            .clone()
            .oneshot(post_json_req(
                "/v1/embeddings",
                json!({
                    "model": EMBED_MODEL_ID,
                    "input": "hello blackwell",
                    "dimensions": dim,
                    "encoding_format": "float",
                    "task_prompt": "Retrieval"
                }),
            ))
            .await
            .unwrap();
        let (st, val_f) = read_json(resp_f).await;
        assert_eq!(st, StatusCode::OK, "dim={dim}: {val_f}");
        assert_eq!(val_f["object"], "list");
        assert_eq!(val_f["model"], EMBED_MODEL_ID);
        assert_eq!(val_f["data"][0]["object"], "embedding");
        assert_eq!(val_f["data"][0]["index"], 0);
        let float_vec: Vec<f32> = val_f["data"][0]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(float_vec.len(), dim as usize);

        let resp_b = app
            .clone()
            .oneshot(post_json_req(
                "/v1/embeddings",
                json!({
                    "model": EMBED_MODEL_ID,
                    "input": "hello blackwell",
                    "dimensions": dim,
                    "encoding_format": "base64",
                    "task_prompt": "Retrieval"
                }),
            ))
            .await
            .unwrap();
        let (st, val_b) = read_json(resp_b).await;
        assert_eq!(st, StatusCode::OK);
        let b64_str = val_b["data"][0]["embedding"].as_str().expect("base64 str");
        let decoded = decode_b64_f32_le(b64_str);
        assert_eq!(decoded.len(), dim as usize);
        for (a, b) in float_vec.iter().zip(decoded.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "bit-exact IEEE-754 LE mismatch");
        }
    }

    // 2. string[] batch
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({
                "model": EMBED_MODEL_ID,
                "input": ["first doc", "second doc", "third doc"],
                "task_prompt": "Document"
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "{val}");
    assert_eq!(val["data"].as_array().unwrap().len(), 3);
    assert_eq!(val["data"][2]["index"], 2);
    assert_eq!(val["data"][0]["embedding"].as_array().unwrap().len(), 768);
    assert!(val["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
    assert_eq!(val["usage"]["prompt_tokens"], val["usage"]["total_tokens"]);

    // 3. int[] single pre-tokenized sequence & 4. int[][] batch of pre-tokenized sequences
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({
                "model": EMBED_MODEL_ID,
                "input": [TOKEN_BOS, 510, 511, TOKEN_EOS],
                "dimensions": 256
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "{val}");
    assert_eq!(val["data"].as_array().unwrap().len(), 1);
    assert_eq!(val["data"][0]["embedding"].as_array().unwrap().len(), 256);

    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({
                "model": EMBED_MODEL_ID,
                "input": [[TOKEN_BOS, 510, TOKEN_EOS], [TOKEN_BOS, 512, 513, TOKEN_EOS]],
                "dimensions": 128
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "{val}");
    assert_eq!(val["data"].as_array().unwrap().len(), 2);

    // 5. Multimodal: OpenAI content-part array + {"content": [...]} + mixed batch
    let img_uri = build_png_data_uri(96, 96);
    let wav_b64 = build_wav_b64(16_000, 3_200);

    // 5a. OpenAI content-part array with task_prompt (task_prompt MUST be ignored on multimodal!)
    backend.embed_submits.lock().unwrap().clear();
    let resp_mm_with_tp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({
                "model": EMBED_MODEL_ID,
                "task_prompt": "Retrieval",
                "input": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": img_uri}},
                    {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}
                ]
            }),
        ))
        .await
        .unwrap();
    let (st, val_mm) = read_json(resp_mm_with_tp).await;
    assert_eq!(st, StatusCode::OK, "{val_mm}");
    assert_eq!(val_mm["data"].as_array().unwrap().len(), 1);

    let resp_mm_no_tp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({
                "model": EMBED_MODEL_ID,
                "input": {
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": img_uri}},
                        {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}
                    ]
                }
            }),
        ))
        .await
        .unwrap();
    let (st, _) = read_json(resp_mm_no_tp).await;
    assert_eq!(st, StatusCode::OK);

    {
        let subs = backend.embed_submits.lock().unwrap();
        assert_eq!(subs.len(), 2);
        assert_eq!(
            subs[0].tokens, subs[1].tokens,
            "task_prompt must be ignored on multimodal items"
        );
        assert_eq!(subs[0].media_items.len(), 2);
        let kinds: Vec<MediaKind> = subs[0]
            .media_items
            .iter()
            .map(|(_, m)| m.as_write_spec_and_bytes().0.kind)
            .collect();
        assert_eq!(kinds, vec![MediaKind::ImageRgb8, MediaKind::AudioMel128]);
    }

    // 5b. Mixed batch: [plain string, {"content": [image]}]
    let resp_mixed = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({
                "model": EMBED_MODEL_ID,
                "input": [
                    "pure text item",
                    {"content": [{"type": "image_url", "image_url": {"url": img_uri}}]}
                ]
            }),
        ))
        .await
        .unwrap();
    let (st, val_mixed) = read_json(resp_mixed).await;
    assert_eq!(st, StatusCode::OK, "{val_mixed}");
    assert_eq!(val_mixed["data"].as_array().unwrap().len(), 2);

    state.shutdown().await;
}

#[tokio::test]
async fn embeddings_validation_ssrf_opus_and_modality_disabled_red_controls() {
    let backend = FullMockBackend::new(true, 64);
    let (app, state) = make_app(Arc::clone(&backend), 4);

    // Invalid dimensions
    for bad_dim in [0u32, 64, 384, 1024] {
        let resp = app
            .clone()
            .oneshot(post_json_req(
                "/v1/embeddings",
                json!({"model": EMBED_MODEL_ID, "input": "hi", "dimensions": bad_dim}),
            ))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "dim={bad_dim}: {val}");
        assert_eq!(val["error"]["code"], "invalid_dimensions");
    }

    // Invalid encoding_format
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({"model": EMBED_MODEL_ID, "input": "hi", "encoding_format": "int8"}),
        ))
        .await
        .unwrap();
    assert_eq!(read_json(resp).await.0, StatusCode::BAD_REQUEST);

    // Empty input / negative token ID
    for bad_input in [json!([]), json!([[]]), json!([-1, 5]), json!(12345)] {
        let resp = app
            .clone()
            .oneshot(post_json_req(
                "/v1/embeddings",
                json!({"model": EMBED_MODEL_ID, "input": bad_input}),
            ))
            .await
            .unwrap();
        assert_eq!(read_json(resp).await.0, StatusCode::BAD_REQUEST);
    }

    // SSRF remote & file:// URLs rejected for both image and audio
    for uri in [
        "http://127.0.0.1/a.png",
        "https://example.com/a.png",
        "file:///etc/passwd",
    ] {
        let resp = app
            .clone()
            .oneshot(post_json_req(
                "/v1/embeddings",
                json!({
                    "model": EMBED_MODEL_ID,
                    "input": [{"type": "image_url", "image_url": {"url": uri}}]
                }),
            ))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{val}");
        assert_eq!(val["error"]["code"], "unsupported_media_source");

        let resp = app
            .clone()
            .oneshot(post_json_req(
                "/v1/embeddings",
                json!({
                    "model": EMBED_MODEL_ID,
                    "input": [{"type": "input_audio", "input_audio": {"data": uri, "format": "wav"}}]
                }),
            ))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{val}");
        assert_eq!(val["error"]["code"], "unsupported_media_source");
    }

    // Opus codec rejected with unsupported_audio_codec
    let opus_b64 = build_ogg_opus_b64();
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({
                "model": EMBED_MODEL_ID,
                "input": [{"type": "input_audio", "input_audio": {"data": opus_b64, "format": "ogg"}}]
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{val}");
    assert_eq!(val["error"]["code"], "unsupported_audio_codec");

    // Unknown model -> 404; chat/classify model -> 400 unsupported_model_capability
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({"model": "nonexistent", "input": "hi"}),
        ))
        .await
        .unwrap();
    assert_eq!(read_json(resp).await.0, StatusCode::NOT_FOUND);

    for wrong_model in [CHAT_MODEL_ID, CLASSIFY_MODEL_ID] {
        let resp = app
            .clone()
            .oneshot(post_json_req(
                "/v1/embeddings",
                json!({"model": wrong_model, "input": "hi"}),
            ))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{val}");
        assert_eq!(val["error"]["code"], "unsupported_model_capability");
    }

    // Independent vision/audio DISABLED mode gates
    let img_uri = build_png_data_uri(48, 48);
    let wav_b64 = build_wav_b64(16_000, 3_200);

    backend.embed_model.update_media_modes(
        sys::WARP_VISION_MODE_DISABLED as u32,
        sys::WARP_AUDIO_MODE_VRAM as u32,
    );
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({"model": EMBED_MODEL_ID, "input": [{"type": "image_url", "image_url": {"url": img_uri}}]}),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{val}");
    assert_eq!(val["error"]["code"], "vision_not_supported");

    // Audio still works when only vision is disabled!
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({"model": EMBED_MODEL_ID, "input": [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}]}),
        ))
        .await
        .unwrap();
    assert_eq!(read_json(resp).await.0, StatusCode::OK);

    // Audio disabled rejects audio while image still works!
    backend.embed_model.update_media_modes(
        sys::WARP_VISION_MODE_VRAM as u32,
        sys::WARP_AUDIO_MODE_DISABLED as u32,
    );
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({"model": EMBED_MODEL_ID, "input": [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}]}),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{val}");
    assert_eq!(val["error"]["code"], "audio_not_supported");

    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({"model": EMBED_MODEL_ID, "input": [{"type": "image_url", "image_url": {"url": img_uri}}]}),
        ))
        .await
        .unwrap();
    assert_eq!(read_json(resp).await.0, StatusCode::OK);

    state.shutdown().await;
}

#[test]
fn gate_e2_base64_stack_buffer_throughput_and_exactness() {
    let batch: Vec<Vec<f32>> = (0..64)
        .map(|b| deterministic_embed_vec(&[TOKEN_BOS, 500 + b, TOKEN_EOS], MAX_EMBED_DIM))
        .collect();

    let mut scratch = [0u8; MAX_EMBED_DIM * 4];
    // Bit-exact verification across all 64 x 768 floats
    for vec in &batch {
        let encoded = encode_embedding_base64(vec, &mut scratch);
        let decoded = decode_b64_f32_le(&encoded);
        assert_eq!(decoded.len(), MAX_EMBED_DIM);
        for (orig, dec) in vec.iter().zip(decoded.iter()) {
            assert_eq!(orig.to_bits(), dec.to_bits());
        }
    }

    // Gate E2 micro-benchmark: 200 iterations of B=64 x 768d zero-extra-alloc base64 encoding
    let iters = 200usize;
    let t0 = Instant::now();
    let mut total_bytes = 0usize;
    for _ in 0..iters {
        for vec in &batch {
            let s = encode_embedding_base64(vec, &mut scratch);
            total_bytes += s.len();
        }
    }
    let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
    let us_per_batch = elapsed_us / iters as f64;
    assert!(total_bytes > 0);
    eprintln!(
        "[Gate E2] B=64 x 768d stack-buffer Base64: {us_per_batch:.1} us/batch ({:.2} us/vec)",
        us_per_batch / 64.0
    );
}

#[tokio::test]
async fn gate_e1_opportunistic_zero_wait_coalescer() {
    let backend = FullMockBackend::new(false, 64);
    let first_started = Arc::new(Notify::new());
    let release_first = Arc::new(Notify::new());
    let first_seen = Arc::new(AtomicBool::new(false));

    let first_started_cb = Arc::clone(&first_started);
    let release_first_cb = Arc::clone(&release_first);
    let first_seen_cb = Arc::clone(&first_seen);

    backend.set_embed_handler(move |params, tx| {
        let batch_size = params.seq_offsets.len() - 1;
        let dim = params.dimensions as usize;
        let tokens = params.tokens.clone();
        let seq_offsets = params.seq_offsets.clone();
        let is_first = !first_seen_cb.swap(true, Ordering::AcqRel);
        let first_started_t = Arc::clone(&first_started_cb);
        let release_first_t = Arc::clone(&release_first_cb);

        tokio::spawn(async move {
            if is_first {
                first_started_t.notify_one();
                release_first_t.notified().await;
            }
            for b in 0..batch_size {
                let s = seq_offsets[b] as usize;
                let e = seq_offsets[b + 1] as usize;
                let vec = deterministic_embed_vec(&tokens[s..e], dim);
                let _ = tx.send(make_embed_event(b as u32, vec, b + 1 == batch_size));
            }
        });
    });

    let (app, state) = make_app(Arc::clone(&backend), 4);

    // Request 0 enters idle Pipeline B immediately with 0 us wait (B=1).
    let app0 = app.clone();
    let h0 = tokio::spawn(async move {
        app0.oneshot(post_json_req(
            "/v1/embeddings",
            json!({"model": EMBED_MODEL_ID, "input": "item-0", "dimensions": 128}),
        ))
        .await
        .unwrap()
    });
    first_started.notified().await;

    // While Request 0 is executing on Pipeline B, fire 7 concurrent B=1 requests.
    let mut queued_handles = Vec::with_capacity(7);
    for i in 1..=7usize {
        let app_i = app.clone();
        queued_handles.push(tokio::spawn(async move {
            let resp = app_i
                .oneshot(post_json_req(
                    "/v1/embeddings",
                    json!({"model": EMBED_MODEL_ID, "input": format!("item-{i}"), "dimensions": 128}),
                ))
                .await
                .unwrap();
            (i, read_json(resp).await)
        }));
    }

    // Give spawned tasks a moment to enqueue behind in-flight Request 0.
    tokio::time::sleep(Duration::from_millis(20)).await;
    release_first.notify_one();

    let (st0, val0) = read_json(h0.await.unwrap()).await;
    assert_eq!(st0, StatusCode::OK, "{val0}");
    for h in queued_handles {
        let (i, (st, val)) = h.await.unwrap();
        assert_eq!(st, StatusCode::OK, "item-{i}: {val}");
        let expected_tokens = backend
            .embed_model
            .encoder
            .encode_text(&format!("item-{i}"), None)
            .unwrap();
        let expected_vec = deterministic_embed_vec(&expected_tokens, 128);
        let actual_vec: Vec<f32> = val["data"][0]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(
            actual_vec, expected_vec,
            "coalesced fan-out mismatch for item-{i}"
        );
    }

    {
        let submits = backend.embed_submits.lock().unwrap();
        let batch_sizes: Vec<usize> = submits.iter().map(|s| s.seq_offsets.len() - 1).collect();
        assert_eq!(
            batch_sizes[0], 1,
            "idle request must dispatch immediately B=1"
        );
        assert!(
            submits.len() <= 3,
            "expected coalesced batching (<= 3 GPU submits for 8 requests), got {batch_sizes:?}"
        );
        assert!(
            batch_sizes.iter().copied().max().unwrap_or(0) >= 2,
            "expected queued requests to coalesce into batch >= 2, got {batch_sizes:?}"
        );
    }

    state.shutdown().await;
}

#[tokio::test]
async fn rerank_dense_cross_encoder_non_saturating_margin_and_hybrid() {
    let backend = FullMockBackend::new(true, 64);

    // Deterministic dense vectors: query = [1, 0, ...], doc i has score linearly controlled
    // by first component so we know exact Stage 1 ranking!
    backend.set_embed_handler(|params, tx| {
        let batch_size = params.seq_offsets.len() - 1;
        let dim = params.dimensions as usize;
        for b in 0..batch_size {
            let mut vec = vec![0.0f32; dim];
            if b == 0 {
                // Query vector
                vec[0] = 1.0;
            } else {
                // Document b-1: higher index -> higher cosine similarity with query
                let cos = (b as f32) / (batch_size as f32);
                vec[0] = cos;
                vec[1] = (1.0 - cos * cos).max(0.0).sqrt();
            }
            let _ = tx.send(make_embed_event(b as u32, vec, b + 1 == batch_size));
        }
    });

    // Cross-encoder returns high-magnitude saturating logits so P(true) == 1.0 in f64 for ALL
    // top docs, verifying sorting strictly follows non-saturating `raw_margin = logit(1)-logit(0)`!
    backend.set_classify_handler(|params, tx| {
        let n = params.markers.len();
        for i in 0..n {
            // Give middle index highest margin (60.0), last index second (55.0), others descending.
            // With T = 1.3303, 55.0 / T = 41.34 > ln(2^53) = 36.74, so BOTH top docs literally
            // saturate to P(true) == 1.0_f64 and only non-saturating raw_margin distinguishes them.
            let margin = if i == 1 {
                60.0f32
            } else if i + 1 == n {
                55.0f32
            } else {
                25.0f32 + (i as f32) * 0.5
            };
            let _ = tx.send(make_classify_event(i as u32, vec![0.0, margin], i + 1 == n));
        }
    });

    let (app, state) = make_app(Arc::clone(&backend), 4);

    // 1. Dense rerank: verifies cosine order, top_n, return_documents default=false vs true, no raw_margin.
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/rerank",
            json!({
                "model": EMBED_MODEL_ID,
                "query": "blackwell green contexts",
                "documents": ["doc0", {"text": "doc1"}, "doc2", {"text": "doc3"}],
                "mode": "dense",
                "top_n": 2,
                "dimensions": 256
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "{val}");
    assert_eq!(val["mode"], "dense");
    let results = val["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["index"], 3);
    assert_eq!(results[1]["index"], 2);
    assert!(results[0].get("raw_margin").is_none());
    assert!(results[0].get("document").is_none());

    let resp_with_docs = app
        .clone()
        .oneshot(post_json_req(
            "/v1/rerank",
            json!({
                "model": EMBED_MODEL_ID,
                "query": "blackwell",
                "documents": ["doc0", "doc1", "doc2"],
                "mode": "dense",
                "return_documents": true
            }),
        ))
        .await
        .unwrap();
    let (st, val_docs) = read_json(resp_with_docs).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(val_docs["results"][0]["document"]["text"], "doc2");

    // 2. Cross-encoder rerank: verifies non-saturating raw_margin sorting even when P(true) == 1.0!
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/rerank",
            json!({
                "model": CLASSIFY_MODEL_ID,
                "query": "blackwell",
                "documents": ["doc0", "doc1", "doc2", "doc3"],
                "mode": "cross_encoder"
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "{val}");
    assert_eq!(val["mode"], "cross_encoder");
    let res = val["results"].as_array().unwrap();
    assert_eq!(res.len(), 4);
    // Index 1 had raw_margin=60.0, index 3 had raw_margin=55.0, index 2 had 26.0, index 0 had 25.0.
    assert_eq!(res[0]["index"], 1);
    assert_eq!(res[1]["index"], 3);
    assert_eq!(res[2]["index"], 2);
    assert_eq!(res[3]["index"], 0);
    assert!((res[0]["raw_margin"].as_f64().unwrap() - 60.0).abs() < 1e-4);
    assert!((res[1]["raw_margin"].as_f64().unwrap() - 55.0).abs() < 1e-4);
    // Both top docs saturate literally to 1.0 in f64, proving sorting uses raw_margin!
    assert_eq!(res[0]["relevance_score"].as_f64().unwrap(), 1.0_f64);
    assert_eq!(res[1]["relevance_score"].as_f64().unwrap(), 1.0_f64);

    // 3. Hybrid rerank: 12 docs, top_n = 2 -> Gate E3 default 3x overfetch = 6 candidates to Stage 2!
    backend.classify_submits.lock().unwrap().clear();
    let docs_12: Vec<String> = (0..12).map(|i| format!("document number {i}")).collect();
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/rerank",
            json!({
                "model": EMBED_MODEL_ID,
                "query": "blackwell",
                "documents": docs_12,
                "mode": "hybrid",
                "top_n": 2
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "{val}");
    assert_eq!(val["mode"], "hybrid");
    assert_eq!(val["results"].as_array().unwrap().len(), 2);
    assert!(val["results"][0]["raw_margin"].is_number());
    {
        let cls_subs = backend.classify_submits.lock().unwrap();
        assert_eq!(cls_subs.len(), 1);
        assert_eq!(
            cls_subs[0].markers.len(),
            6,
            "default 3x overfetch for top_n=2 must forward 6 candidates to Stage 2"
        );
    }

    // 3b. Custom pre_filter_k = 5 overrides default 4x!
    backend.classify_submits.lock().unwrap().clear();
    let resp = app
        .clone()
        .oneshot(post_json_req(
            "/v1/rerank",
            json!({
                "model": EMBED_MODEL_ID,
                "query": "blackwell",
                "documents": docs_12,
                "mode": "hybrid",
                "top_n": 2,
                "pre_filter_k": 5
            }),
        ))
        .await
        .unwrap();
    assert_eq!(read_json(resp).await.0, StatusCode::OK);
    assert_eq!(backend.classify_submits.lock().unwrap()[0].markers.len(), 5);

    // 4. mode="auto" resolution: classify -> cross_encoder; embed <= 8 docs -> dense; embed > 8 docs -> hybrid
    let resp_auto_cls = app
        .clone()
        .oneshot(post_json_req(
            "/v1/rerank",
            json!({"model": CLASSIFY_MODEL_ID, "query": "q", "documents": ["a", "b"]}),
        ))
        .await
        .unwrap();
    assert_eq!(read_json(resp_auto_cls).await.1["mode"], "cross_encoder");

    let resp_auto_small = app
        .clone()
        .oneshot(post_json_req(
            "/v1/rerank",
            json!({"model": EMBED_MODEL_ID, "query": "q", "documents": ["a", "b", "c"]}),
        ))
        .await
        .unwrap();
    assert_eq!(read_json(resp_auto_small).await.1["mode"], "dense");

    let resp_auto_large = app
        .clone()
        .oneshot(post_json_req(
            "/v1/rerank",
            json!({"model": EMBED_MODEL_ID, "query": "q", "documents": docs_12, "top_n": 3}),
        ))
        .await
        .unwrap();
    assert_eq!(read_json(resp_auto_large).await.1["mode"], "hybrid");

    // 5. Validation errors
    for bad in [
        json!({"model": EMBED_MODEL_ID, "query": "", "documents": ["a"]}),
        json!({"model": EMBED_MODEL_ID, "query": "q", "documents": []}),
        json!({"model": EMBED_MODEL_ID, "query": "q", "documents": ["a"], "top_n": 0}),
        json!({"model": EMBED_MODEL_ID, "query": "q", "documents": ["a"], "pre_filter_k": 0}),
        json!({"model": EMBED_MODEL_ID, "query": "q", "documents": ["a"], "mode": "bogus"}),
        json!({"model": EMBED_MODEL_ID, "query": "q", "documents": ["a"], "dimensions": 300}),
    ] {
        let resp = app
            .clone()
            .oneshot(post_json_req("/v1/rerank", bad))
            .await
            .unwrap();
        assert_eq!(read_json(resp).await.0, StatusCode::BAD_REQUEST);
    }

    state.shutdown().await;
}

#[tokio::test]
async fn isolated_admission_semaphores_pipe_a_saturation_never_starves_embeddings_or_rerank() {
    let backend = FullMockBackend::new(true, 64);
    let chat_started = Arc::new(Notify::new());
    let held_tx = Arc::new(Mutex::new(None::<mpsc::UnboundedSender<MockEvent>>));

    let chat_started_cb = Arc::clone(&chat_started);
    let held_tx_cb = Arc::clone(&held_tx);
    backend.set_chat_handler(move |_params, tx| {
        *held_tx_cb.lock().unwrap() = Some(tx);
        chat_started_cb.notify_one();
    });

    // max_concurrency = 1 so admission_pipe_a has strictly 1 permit!
    let (app, state) = make_app(Arc::clone(&backend), 1);
    assert_eq!(state.admission_pipe_a.available_permits(), 1);

    // Saturate Pipeline A with 1 held /v1/chat/completions request.
    let app_chat = app.clone();
    let chat_handle = tokio::spawn(async move {
        app_chat
            .oneshot(post_json_req(
                "/v1/chat/completions",
                json!({
                    "model": CHAT_MODEL_ID,
                    "messages": [{"role": "user", "content": "hold"}]
                }),
            ))
            .await
            .unwrap()
    });
    chat_started.notified().await;
    assert_eq!(state.admission_pipe_a.available_permits(), 0);

    // Verify a 2nd /v1/chat/completions immediately returns 503 capacity_exceeded.
    let resp_chat2 = app
        .clone()
        .oneshot(post_json_req(
            "/v1/chat/completions",
            json!({
                "model": CHAT_MODEL_ID,
                "messages": [{"role": "user", "content": "overflow"}]
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp_chat2).await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE, "{val}");
    assert_eq!(val["error"]["code"], "capacity_exceeded");

    // While Pipeline A is 100% saturated, /v1/embeddings and /v1/rerank (all 3 modes) MUST return 200 OK!
    let resp_emb = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({"model": EMBED_MODEL_ID, "input": "never starved"}),
        ))
        .await
        .unwrap();
    assert_eq!(read_json(resp_emb).await.0, StatusCode::OK);

    for (model, mode) in [
        (EMBED_MODEL_ID, "dense"),
        (CLASSIFY_MODEL_ID, "cross_encoder"),
        (EMBED_MODEL_ID, "hybrid"),
    ] {
        let resp_rr = app
            .clone()
            .oneshot(post_json_req(
                "/v1/rerank",
                json!({
                    "model": model,
                    "query": "never starved",
                    "documents": ["doc a", "doc b"],
                    "mode": mode
                }),
            ))
            .await
            .unwrap();
        let (st, val) = read_json(resp_rr).await;
        assert_eq!(st, StatusCode::OK, "mode={mode}: {val}");
    }

    // Complete held chat request cleanly.
    if let Some(tx) = held_tx.lock().unwrap().take() {
        let _ = tx.send(MockEvent {
            event: EventFields {
                token_id: 10,
                logprob: -0.1,
                step_index: 0,
                status: sys::WARP_OK as u32,
                aux_u32: 0,
                flags: sys::WARP_EVENT_FLAG_FINISHED,
                top_logprobs_count: 0,
                event_kind: sys::WARP_EVENT_TOKEN as u8,
                reasoning_phase: sys::WARP_PHASE_ANSWER as u8,
                finish_reason: sys::WARP_FINISH_STOP as u8,
            },
            top_logprobs: Vec::new(),
            classify_logits: Vec::new(),
            embed_floats: Vec::new(),
        });
    }
    assert_eq!(
        read_json(chat_handle.await.unwrap()).await.0,
        StatusCode::OK
    );
    assert_eq!(state.admission_pipe_a.available_permits(), 1);
    assert!(backend.cancelled_ids.lock().unwrap().is_empty());
    assert!(!backend.unregistered_embed_ids.lock().unwrap().is_empty());
    assert!(backend.next_call.load(Ordering::Relaxed) >= 3);

    state.shutdown().await;
}

#[tokio::test]
async fn metrics_endpoint_exports_all_phase20_embed_and_green_ctx_metrics() {
    let backend = FullMockBackend::new(true, 64);
    {
        let mut m = backend.metrics.lock().unwrap();
        m.embed_requests_total = 42;
        m.embed_items_total = 128;
        m.embed_graph_launches = 35;
        m.embed_eager_launches = 7;
        m.pipe_a_preempt_yields_total = 19;
        m.green_ctx_active = 1;
        m.green_ctx_p0_sms = 8;
        m.green_ctx_backfill_sms = 28;
    }

    let (app, state) = make_app(Arc::clone(&backend), 4);

    // Hit /v1/embeddings and /v1/rerank so HTTP route counters are populated.
    let _ = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({"model": EMBED_MODEL_ID, "input": "metrics test"}),
        ))
        .await
        .unwrap();
    let _ = app
        .clone()
        .oneshot(post_json_req(
            "/v1/rerank",
            json!({"model": EMBED_MODEL_ID, "query": "metrics", "documents": ["a", "b"], "mode": "dense"}),
        ))
        .await
        .unwrap();

    let resp = app.clone().oneshot(get_req("/metrics")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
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
        "warp_embed_requests_total 42",
        "warp_embed_items_total 128",
        "warp_embed_graph_launches_total 35",
        "warp_embed_eager_launches_total 7",
        "warp_pipe_a_preempt_yields_total 19",
        "warp_green_ctx_active 1",
        "warp_green_ctx_p0_sms 8",
        "warp_green_ctx_backfill_sms 28",
        "warp_model_audio_mode{model=\"embeddinggemma-2:latest\"} 1",
        "warp_model_pipeline{model=\"embeddinggemma-2:latest\"} 1",
        "warp_model_embedding_dim{model=\"embeddinggemma-2:latest\"} 768",
        "route=\"/v1/embeddings\"",
        "route=\"/v1/rerank\"",
    ] {
        assert!(
            body.contains(expected),
            "missing metric '{expected}' in /metrics:\n{body}"
        );
    }

    state.shutdown().await;
}

#[tokio::test]
async fn rerank_returns_404_when_companion_model_is_not_loaded() {
    // Only chat + embed loaded; no classify/cross-encoder companion model loaded.
    let backend = FullMockBackend::new(false, 64);
    let (app, state) = make_app(Arc::clone(&backend), 4);

    for mode in ["hybrid", "cross_encoder"] {
        let resp = app
            .clone()
            .oneshot(post_json_req(
                "/v1/rerank",
                json!({
                    "model": EMBED_MODEL_ID,
                    "query": "blackwell",
                    "documents": ["doc0", "doc1"],
                    "mode": mode
                }),
            ))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(
            st,
            StatusCode::NOT_FOUND,
            "mode={mode} without loaded companion must return 404, got {st}: {val}"
        );
    }

    // mode="auto" with > 8 docs gracefully stays on dense when no companion classify model is loaded.
    let docs_10: Vec<String> = (0..10).map(|i| format!("doc {i}")).collect();
    let resp_auto = app
        .clone()
        .oneshot(post_json_req(
            "/v1/rerank",
            json!({
                "model": EMBED_MODEL_ID,
                "query": "blackwell",
                "documents": docs_10
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp_auto).await;
    assert_eq!(st, StatusCode::OK, "{val}");
    assert_eq!(val["mode"], "dense");

    state.shutdown().await;
}

#[tokio::test]
async fn embeddings_respects_dynamic_update_limits_and_token_chunking() {
    let backend = FullMockBackend::new(false, 64);
    let (app, state) = make_app(Arc::clone(&backend), 4);

    // 1. Dynamically shrink max_context_tokens on LoadedEmbedModel -> encoder enforces new limit!
    backend.embed_model.update_limits(6, 64);
    let resp_too_long = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({
                "model": EMBED_MODEL_ID,
                "input": "this sentence definitely exceeds six tokens"
            }),
        ))
        .await
        .unwrap();
    assert_eq!(read_json(resp_too_long).await.0, StatusCode::BAD_REQUEST);

    // Restore max_context_tokens = 2048 -> same request succeeds!
    backend.embed_model.update_limits(2048, 64);
    let resp_ok = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({
                "model": EMBED_MODEL_ID,
                "input": "this sentence definitely exceeds six tokens"
            }),
        ))
        .await
        .unwrap();
    assert_eq!(read_json(resp_ok).await.0, StatusCode::OK);

    // 2. Multi-item batch whose combined tokens exceed 2048 splits into <= 2048-token chunks.
    backend.embed_submits.lock().unwrap().clear();
    let long_seq: Vec<i32> = std::iter::once(TOKEN_BOS)
        .chain(std::iter::repeat_n(510, 800))
        .chain(std::iter::once(TOKEN_EOS))
        .collect();
    let resp_chunked = app
        .clone()
        .oneshot(post_json_req(
            "/v1/embeddings",
            json!({
                "model": EMBED_MODEL_ID,
                "input": [&long_seq, &long_seq, &long_seq],
                "dimensions": 128
            }),
        ))
        .await
        .unwrap();
    let (st, val) = read_json(resp_chunked).await;
    assert_eq!(st, StatusCode::OK, "{val}");
    assert_eq!(val["data"].as_array().unwrap().len(), 3);
    {
        let subs = backend.embed_submits.lock().unwrap();
        assert_eq!(
            subs.len(),
            2,
            "3 x 802-token items (= 2406 > 2048) must split into 2 chunks"
        );
        assert!(subs.iter().all(|s| s.tokens.len() <= 2048));
    }

    state.shutdown().await;
}
