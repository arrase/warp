use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use http::{Method, Request, StatusCode, header};
use http_body_util::BodyExt;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;
use warp_ffi::sys;
use warp_media_image::{
    AlphaPolicy, ImageProfile, MAX_INPUT_BYTES, ResizePolicy, compute_content_hash,
};
use warp_security::{ApiError, SecurityConfig};
use warp_server::{
    AppState, CancelHandle, EventFields, EventStreamRx, InferenceBackend, LoadedModel, MockEvent,
    ModelHandle, ModelQueryEntry, PrepareInput, PreparedPrompt, ServerRuntimeConfig,
    StagedMediaInput, SubmitParams, build_router,
};
use warp_tokenizer::TokenizerError;
use warp_tokenizer::gemma4::{
    CompiledGrammar, Gemma4Template, Gemma4Tokenizer, RenderOptions, RenderedPrompt, TOKEN_BOS,
    TOKEN_CHANNEL_END, TOKEN_CHANNEL_START, TOKEN_EOS, TOKEN_ESCAPE_QUOTE, TOKEN_NEWLINE,
    TOKEN_TOOL_CALL_END, TOKEN_TOOL_CALL_START, TOKEN_TOOL_RESPONSE_START, TOKEN_TURN_END,
    TOKEN_TURN_START, prompt_tokens_open_thought,
};

const BOI_ID: i32 = 255_999;
const IMG_ID: i32 = 258_880;
const EOI_ID: i32 = 258_882;
const VISION_MODEL_ID: &str = "gemma4:26b-a4b-it-qat";
const TEXT_ONLY_MODEL_ID: &str = "gemma4:12b-it-qat";

const MULTIMODAL_CHAT_TEMPLATE: &str = r#"{{- bos_token -}}
{%- set loop_messages = messages -%}
{%- for m in loop_messages -%}
{%- if m['role'] != 'tool' -%}
{{- '<|turn>' + ('model' if m['role'] == 'assistant' else m['role']) + '\n' -}}
{%- if m.get('tool_calls') -%}
{%- for tc in m['tool_calls'] -%}{{- '<|tool_call>call:' + tc['function']['name'] + '{}<tool_call|>' -}}{%- endfor -%}
{%- set ns_scan = namespace(stopped=false) -%}
{%- for k in range(loop.index0 + 1, loop_messages | length) -%}
{%- if ns_scan.stopped -%}
{%- elif loop_messages[k]['role'] != 'tool' -%}{%- set ns_scan.stopped = true -%}
{%- else -%}
{%- set tb = loop_messages[k].get('content') -%}
{%- if tb is string -%}
{{- '<|tool_response>response:' + loop_messages[k]['tool_call_id'] + '{value:<|"|>' + tb + '<|"|>}<tool_response|>' -}}
{%- elif tb is sequence -%}
{%- set ns_t = namespace(s='') -%}
{%- for p in tb -%}{%- if p.get('type') == 'text' -%}{%- set ns_t.s = ns_t.s + (p.get('text') | default('')) -%}{%- endif -%}{%- endfor -%}
{{- '<|tool_response>response:' + loop_messages[k]['tool_call_id'] + '{value:<|"|>' + ns_t.s + '<|"|>}<tool_response|>' -}}
{%- for p in tb -%}{%- if p.get('type') in ['image', 'image_url'] -%}{{- '<|image|>' -}}{%- endif -%}{%- endfor -%}
{%- endif -%}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- if m.get('content') is string -%}
{{- m['content'] | trim -}}
{%- elif m.get('content') is sequence -%}
{%- for item in m['content'] -%}
{%- if item.get('type') == 'text' -%}{{- item['text'] | trim -}}
{%- elif item.get('type') in ['image', 'image_url'] -%}{{- '<|image|>' -}}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{{- '<turn|>\n' -}}
{%- endif -%}
{%- endfor -%}
{{- '<|turn>model\n<|channel>thought\n<channel|>' -}}"#;

fn synthetic_multimodal_tokenizer_json() -> Vec<u8> {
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
        (BOI_ID as u32, "<|image>"),
        (IMG_ID as u32, "<|image|>"),
        (EOI_ID as u32, "<image|>"),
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
    vocab.insert("OK".to_owned(), Value::from(next_id));

    serde_json::to_vec(&json!({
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
    .expect("serialize multimodal tokenizer")
}

struct VisionStubModel {
    model_id: String,
    vision_profile: Option<ImageProfile>,
    template: Gemma4Template,
    tokenizer: Gemma4Tokenizer,
    ok_token_id: i32,
}

impl VisionStubModel {
    fn new(model_id: &str, vision_profile: Option<ImageProfile>) -> Self {
        let tokenizer = Gemma4Tokenizer::from_json_bytes(&synthetic_multimodal_tokenizer_json())
            .expect("build multimodal tokenizer");
        let template = Gemma4Template::new(MULTIMODAL_CHAT_TEMPLATE).expect("compile template");
        let ok_token_id = tokenizer.token_to_id("OK").expect("OK token exists");
        Self {
            model_id: model_id.to_owned(),
            vision_profile,
            template,
            tokenizer,
            ok_token_id,
        }
    }
}

impl ModelHandle for VisionStubModel {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_context_tokens(&self) -> u32 {
        8192
    }

    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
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

    fn vision_profile(&self) -> Option<&ImageProfile> {
        self.vision_profile.as_ref()
    }

    fn render_prompt(
        &self,
        input: &PrepareInput,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<RenderedPrompt, TokenizerError> {
        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }
        self.template.render(
            &input.messages,
            input.tools.as_deref(),
            RenderOptions {
                enable_thinking: input.enable_thinking,
                preserve_thinking: input.preserve_thinking,
            },
        )
    }

    fn finalize_multimodal_prompt(
        &self,
        input: &PrepareInput,
        rendered: &RenderedPrompt,
        image_soft_token_counts: &[u32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedPrompt, TokenizerError> {
        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }
        let encoded = self.tokenizer.encode_segments_multimodal(
            &rendered.segments,
            image_soft_token_counts,
            &[],
        )?;
        let prompt_opens_thought =
            rendered.prompt_opens_thought || prompt_tokens_open_thought(&encoded.tokens);
        Ok(PreparedPrompt {
            prompt_tokens: encoded.tokens,
            prompt_opens_thought,
            image_spans: encoded.image_spans,
            grammar: CompiledGrammar {
                matcher: None,
                lazy_tool_trigger: false,
                grammar_after_thought: input.enable_thinking,
                extra_logit_biases: Vec::new(),
            },
        })
    }

    fn prepare_request(
        &self,
        input: &PrepareInput,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedPrompt, TokenizerError> {
        let rendered = self.render_prompt(input, is_cancelled)?;
        let prompt_tokens = self.tokenizer.encode_segments(&rendered.segments)?;
        let prompt_opens_thought =
            rendered.prompt_opens_thought || prompt_tokens_open_thought(&prompt_tokens);
        Ok(PreparedPrompt {
            prompt_tokens,
            prompt_opens_thought,
            image_spans: Vec::new(),
            grammar: CompiledGrammar {
                matcher: None,
                lazy_tool_trigger: false,
                grammar_after_thought: input.enable_thinking,
                extra_logit_biases: Vec::new(),
            },
        })
    }

    fn token_bytes(&self, token_id: i32) -> &[u8] {
        self.tokenizer.token_bytes(token_id)
    }

    fn is_special_token(&self, token_id: i32) -> bool {
        self.tokenizer.is_special_token(token_id)
    }
}

#[derive(Debug, Clone)]
struct RecordedSubmit {
    model_id: String,
    prompt_tokens: Vec<i32>,
    media_items: Vec<StagedMediaInput>,
    flags: u32,
}

struct VisionMockBackend {
    vision_model: Arc<VisionStubModel>,
    text_model: Arc<VisionStubModel>,
    submit_count: AtomicUsize,
    recorded: Mutex<Vec<RecordedSubmit>>,
}

impl VisionMockBackend {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            vision_model: Arc::new(VisionStubModel::new(
                VISION_MODEL_ID,
                Some(ImageProfile::gemma4_default()),
            )),
            text_model: Arc::new(VisionStubModel::new(TEXT_ONLY_MODEL_ID, None)),
            submit_count: AtomicUsize::new(0),
            recorded: Mutex::new(Vec::new()),
        })
    }

    fn recorded(&self) -> Vec<RecordedSubmit> {
        self.recorded.lock().expect("lock").clone()
    }
}

struct SharedVisionBackend(Arc<VisionMockBackend>);

impl InferenceBackend for SharedVisionBackend {
    fn get_model(&self, model_id: &str) -> Option<Arc<dyn ModelHandle>> {
        if model_id == VISION_MODEL_ID {
            Some(Arc::clone(&self.0.vision_model) as Arc<dyn ModelHandle>)
        } else if model_id == TEXT_ONLY_MODEL_ID {
            Some(Arc::clone(&self.0.text_model) as Arc<dyn ModelHandle>)
        } else {
            None
        }
    }

    fn models_query(&self) -> Result<Vec<ModelQueryEntry>, ApiError> {
        Ok(vec![
            ModelQueryEntry {
                model_id: VISION_MODEL_ID.to_owned(),
                residency: sys::WARP_RESIDENCY_VRAM_ACTIVE as u32,
                max_batch: 4,
                max_context_tokens: 8192,
                vision_mode: sys::WARP_VISION_MODE_ENCODER_REGION as u32,
                has_vision: true,
                pinned_vision_bytes: 1_145_588_832,
                ..Default::default()
            },
            ModelQueryEntry {
                model_id: TEXT_ONLY_MODEL_ID.to_owned(),
                residency: sys::WARP_RESIDENCY_VRAM_ACTIVE as u32,
                max_batch: 4,
                max_context_tokens: 8192,
                vision_mode: sys::WARP_VISION_MODE_DISABLED as u32,
                has_vision: false,
                ..Default::default()
            },
        ])
    }

    fn engine_metrics(&self) -> Result<sys::warp_engine_metrics_t, ApiError> {
        Ok(sys::warp_engine_metrics_t::default())
    }

    fn register_and_submit(
        &self,
        params: SubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError> {
        self.0.submit_count.fetch_add(1, Ordering::AcqRel);
        let ok_id = if params.model_id == VISION_MODEL_ID {
            self.0.vision_model.ok_token_id
        } else {
            self.0.text_model.ok_token_id
        };
        self.0.recorded.lock().expect("lock").push(RecordedSubmit {
            model_id: params.model_id.clone(),
            prompt_tokens: params.prompt_tokens.clone(),
            media_items: params.media_items.clone(),
            flags: params.flags,
        });

        let (tx, rx) = mpsc::unbounded_channel();
        let _ = tx.send(MockEvent {
            event: EventFields {
                token_id: ok_id,
                logprob: -0.1,
                step_index: 0,
                status: sys::WARP_OK as u32,
                aux_u32: 0,
                flags: sys::WARP_EVENT_FLAG_NONE,
                top_logprobs_count: 0,
                event_kind: sys::WARP_EVENT_TOKEN as u8,
                reasoning_phase: sys::WARP_PHASE_ANSWER as u8,
                finish_reason: sys::WARP_FINISH_NONE as u8,
            },
            top_logprobs: Vec::new(),
            classify_logits: Vec::new(),
        });
        let _ = tx.send(MockEvent {
            event: EventFields {
                token_id: TOKEN_TURN_END,
                logprob: -0.05,
                step_index: 1,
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
        });

        let cancel_handle = CancelHandle::Backend {
            backend: Arc::new(SharedVisionBackend(Arc::clone(&self.0))),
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

fn make_app(backend: Arc<VisionMockBackend>) -> (axum::Router, Arc<AppState>) {
    let wrapped: Arc<dyn InferenceBackend> = Arc::new(SharedVisionBackend(backend));
    let state = Arc::new(
        AppState::from_backend_for_test(wrapped, ServerRuntimeConfig::default()).expect("AppState"),
    );
    let router = build_router(Arc::clone(&state), Arc::new(SecurityConfig::default()));
    (router, state)
}

fn post_json_req(body: Value) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(header::HOST, "127.0.0.1:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("build request")
}

async fn read_json(resp: axum::response::Response) -> (StatusCode, Value) {
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&bytes).unwrap_or_else(|err| {
        panic!(
            "expected JSON (status {status}), got '{}': {err}",
            String::from_utf8_lossy(&bytes)
        )
    });
    (status, val)
}

fn encode_test_image(width: u32, height: u32, seed: u8, format: ImageFormat) -> Vec<u8> {
    let mut img = RgbImage::new(width, height);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = Rgb([
            seed.wrapping_add((x & 0xFF) as u8),
            seed.wrapping_mul(3).wrapping_add((y & 0xFF) as u8),
            seed.wrapping_add(((x + y) & 0xFF) as u8),
        ]);
    }
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img)
        .write_to(&mut buf, format)
        .expect("encode test image");
    buf.into_inner()
}

fn data_uri(mime: &str, bytes: &[u8]) -> String {
    format!("data:{mime};base64,{}", STANDARD.encode(bytes))
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_ieee(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn insert_png_chunk_before_iend(png: &[u8], chunk_type: &[u8; 4], data: &[u8]) -> Vec<u8> {
    // Standard 12-byte IEND chunk sits at the end of every PNG emitted by `image`.
    let iend_len = 12usize;
    assert!(png.len() > 8 + iend_len);
    assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");

    let mut out = Vec::with_capacity(png.len() + 12 + data.len());
    out.extend_from_slice(&png[..png.len() - iend_len]);
    push_png_chunk(&mut out, chunk_type, data);
    out.extend_from_slice(&png[png.len() - iend_len..]);
    out
}

fn build_png_of_exact_size(target_bytes: usize) -> Vec<u8> {
    let base = encode_test_image(48, 48, 7, ImageFormat::Png);
    let iend_len = 12usize;
    assert!(base.len() > 8 + iend_len);
    assert_eq!(&base[base.len() - 8..base.len() - 4], b"IEND");

    let mut out = Vec::with_capacity(target_bytes);
    out.extend_from_slice(&base[..base.len() - iend_len]);

    // Pad with private ancillary `waRp` chunks (<= 64 KiB each) so the PNG decoder skips
    // them per spec without buffering or text-chunk validation overhead.
    let mut remaining = target_bytes
        .checked_sub(base.len())
        .expect("target_bytes must exceed base PNG length");
    let max_chunk_data = 64 * 1024;
    let pad_buf = vec![0u8; max_chunk_data];
    while remaining > 0 {
        assert!(remaining >= 12);
        let data_len = if remaining - 12 <= max_chunk_data {
            remaining - 12
        } else {
            max_chunk_data.min(remaining - 24)
        };
        push_png_chunk(&mut out, b"waRp", &pad_buf[..data_len]);
        remaining -= data_len + 12;
    }

    out.extend_from_slice(&base[base.len() - iend_len..]);
    assert_eq!(out.len(), target_bytes);
    out
}

fn craft_png_dimension_bomb(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(80);
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(
        &mut out,
        b"IDAT",
        &[
            0x78, 0x01, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01,
        ],
    );
    push_png_chunk(&mut out, b"IEND", &[]);
    out
}

fn assert_image_span_tokens(tokens: &[i32], item: &StagedMediaInput) {
    let start = item.span.token_offset as usize;
    let count = item.span.token_count as usize;
    assert_eq!(item.span.token_count, item.image.meta.soft_tokens);
    assert!(start >= 1 && start + count < tokens.len());
    assert_eq!(tokens[start - 1], BOI_ID, "missing BOI before image span");
    assert!(
        tokens[start..start + count].iter().all(|&t| t == IMG_ID),
        "expected {count} <|image|> tokens at [{start}..{})",
        start + count
    );
    assert_eq!(
        tokens[start + count],
        EOI_ID,
        "missing EOI after image span"
    );
    assert_eq!(
        item.image.rgb8.len(),
        (item.image.meta.width as usize) * (item.image.meta.height as usize) * 3
    );
    assert_eq!(
        item.image.meta.content_hash,
        compute_content_hash(
            item.image.meta.width,
            item.image.meta.height,
            &item.image.rgb8
        )
    );
}

#[tokio::test]
async fn single_and_multi_image_all_allowed_codecs_stage_exact_spans_and_hashes() {
    let backend = VisionMockBackend::new();
    let (app, state) = make_app(Arc::clone(&backend));
    let profile = ImageProfile::gemma4_default();

    // 1. Single image across all 5 allowed codecs: PNG, JPEG, WebP, GIF, BMP.
    let cases = [
        ("image/png", ImageFormat::Png, 96u32, 48u32, 11u8),
        ("image/jpeg", ImageFormat::Jpeg, 64, 64, 22),
        ("image/webp", ImageFormat::WebP, 120, 80, 33),
        ("image/gif", ImageFormat::Gif, 48, 96, 44),
        ("image/bmp", ImageFormat::Bmp, 48, 48, 55),
    ];

    for (idx, (mime, fmt, w, h, seed)) in cases.iter().enumerate() {
        let raw = encode_test_image(*w, *h, *seed, *fmt);
        let expected_geom = profile.compute_target_size(*w, *h).expect("target geom");
        let resp = app
            .clone()
            .oneshot(post_json_req(json!({
                "model": VISION_MODEL_ID,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe:"},
                        {"type": "image_url", "image_url": {"url": data_uri(mime, &raw)}}
                    ]
                }],
                "max_tokens": 16
            })))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::OK, "codec {mime} failed: {val}");
        assert_eq!(val["choices"][0]["message"]["content"], "OK");

        let submits = backend.recorded();
        let rec = &submits[idx];
        assert_eq!(rec.model_id, VISION_MODEL_ID);
        assert_ne!(rec.flags & sys::WARP_REQ_FLAG_MULTIMODAL_PAYLOAD, 0);
        assert_eq!(rec.media_items.len(), 1);
        let item = &rec.media_items[0];
        assert_eq!(item.image.meta.width, expected_geom.width);
        assert_eq!(item.image.meta.height, expected_geom.height);
        assert_eq!(item.image.meta.soft_tokens, expected_geom.soft_tokens);
        assert_image_span_tokens(&rec.prompt_tokens, item);
        assert_eq!(
            val["usage"]["prompt_tokens"].as_u64().unwrap(),
            rec.prompt_tokens.len() as u64
        );
    }

    // 2. Multi-image request mixing user images + out-of-order tool responses (verified normalized order!).
    let img_u0 = encode_test_image(96, 48, 1, ImageFormat::Png);
    let img_t_a = encode_test_image(48, 96, 2, ImageFormat::WebP);
    let img_t_b = encode_test_image(64, 64, 3, ImageFormat::Bmp);
    let expected_geoms = [
        profile.compute_target_size(96, 48).unwrap(),
        profile.compute_target_size(48, 96).unwrap(),
        profile.compute_target_size(64, 64).unwrap(),
    ];

    let resp = app
        .clone()
        .oneshot(post_json_req(json!({
            "model": VISION_MODEL_ID,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri("image/png", &img_u0)}},
                        {"type": "text", "text": "Inspect both"}
                    ]
                },
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "call_a", "type": "function", "function": {"name": "crop", "arguments": "{}"}},
                        {"id": "call_b", "type": "function", "function": {"name": "zoom", "arguments": "{}"}}
                    ]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_b",
                    "content": [
                        {"type": "text", "text": "b"},
                        {"type": "image_url", "image_url": {"url": data_uri("image/bmp", &img_t_b)}}
                    ]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_a",
                    "content": [
                        {"type": "text", "text": "a"},
                        {"type": "image_url", "image_url": {"url": data_uri("image/webp", &img_t_a)}}
                    ]
                }
            ],
            "stream": true,
            "stream_options": {"include_usage": true}
        })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse_body = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(sse_body.contains("data: [DONE]"));

    let submits = backend.recorded();
    let multi = submits.last().expect("multi-image submit recorded");
    assert_eq!(multi.media_items.len(), 3);
    assert_ne!(multi.flags & sys::WARP_REQ_FLAG_MULTIMODAL_PAYLOAD, 0);
    for (item, exp) in multi.media_items.iter().zip(&expected_geoms) {
        assert_eq!(item.image.meta.width, exp.width);
        assert_eq!(item.image.meta.height, exp.height);
        assert_eq!(item.image.meta.soft_tokens, exp.soft_tokens);
        assert_image_span_tokens(&multi.prompt_tokens, item);
    }
    // Distinct hashes and strictly ascending disjoint token spans.
    assert_ne!(
        multi.media_items[0].image.meta.content_hash,
        multi.media_items[1].image.meta.content_hash
    );
    assert_ne!(
        multi.media_items[1].image.meta.content_hash,
        multi.media_items[2].image.meta.content_hash
    );
    for pair in multi.media_items.windows(2) {
        let end_prev = pair[0].span.token_offset + pair[0].span.token_count;
        assert!(end_prev < pair[1].span.token_offset);
    }

    state.shutdown().await;
}

#[tokio::test]
async fn exact_32_mib_accepted_and_32_mib_plus_1_rejected_pre_allocation() {
    let backend = VisionMockBackend::new();
    let (app, state) = make_app(Arc::clone(&backend));

    // 1. Exact 32 MiB valid PNG -> accepted with HTTP 200.
    let exact_png = build_png_of_exact_size(MAX_INPUT_BYTES);
    let exact_url = data_uri("image/png", &exact_png);
    drop(exact_png);

    let resp = app
        .clone()
        .oneshot(post_json_req(json!({
            "model": VISION_MODEL_ID,
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": exact_url}}]
            }]
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "exact 32 MiB PNG must pass: {val}");
    assert_eq!(backend.submit_count.load(Ordering::Acquire), 1);

    // 2. 32 MiB + 1 B -> rejected pre-allocation with HTTP 413 `image_too_large`.
    let mut over_by_one_url = String::from("data:image/png;base64,");
    over_by_one_url.reserve(44_739_244);
    over_by_one_url.extend(std::iter::repeat_n('A', 44_739_244));

    let resp = app
        .oneshot(post_json_req(json!({
            "model": VISION_MODEL_ID,
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": over_by_one_url}}]
            }]
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE, "body={val}");
    assert_eq!(val["error"]["code"], "image_too_large");
    assert_eq!(backend.submit_count.load(Ordering::Acquire), 1);

    state.shutdown().await;
}

#[tokio::test]
async fn dimension_bombs_disabled_codecs_corrupt_exif_invalid_b64_and_remote_urls_rejected() {
    let backend = VisionMockBackend::new();
    let (app, state) = make_app(Arc::clone(&backend));

    // 1. > 64 MP and 1 x 64_000_000 (> MAX_IMAGE_DIMENSION) PNG bombs -> HTTP 413 image_too_large.
    for (w, h) in [(8_001u32, 8_001u32), (1, 64_000_000), (65_537, 1)] {
        let bomb = craft_png_dimension_bomb(w, h);
        let resp = app
            .clone()
            .oneshot(post_json_req(json!({
                "model": VISION_MODEL_ID,
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": data_uri("image/png", &bomb)}}]
                }]
            })))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(
            st,
            StatusCode::PAYLOAD_TOO_LARGE,
            "bomb {w}x{h} must be rejected: {val}"
        );
        assert_eq!(val["error"]["code"], "image_too_large");
    }

    // 2. Disabled codecs via MIME AND via disguised magic bytes -> HTTP 400 unsupported_image_codec.
    let valid_png = encode_test_image(16, 16, 1, ImageFormat::Png);
    let tiff_magic = [b'I', b'I', 42, 0, 8, 0, 0, 0, 0, 0, 0, 0];
    for url in [
        data_uri("image/tiff", &valid_png),
        data_uri("image/svg+xml", b"<svg/>"),
        data_uri("image/avif", &valid_png),
        data_uri("image/png", &tiff_magic),
    ] {
        let resp = app
            .clone()
            .oneshot(post_json_req(json!({
                "model": VISION_MODEL_ID,
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": url}}]
                }]
            })))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "body={val}");
        assert_eq!(val["error"]["code"], "unsupported_image_codec");
    }

    // 3. Corrupt EXIF (bad TIFF magic inside valid PNG eXIf chunk) -> HTTP 400 invalid_image.
    let corrupt_exif_png =
        insert_png_chunk_before_iend(&valid_png, b"eXIf", &[b'I', b'I', 0xFF, 0xFF, 8, 0, 0, 0]);
    let resp = app
        .clone()
        .oneshot(post_json_req(json!({
            "model": VISION_MODEL_ID,
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": data_uri("image/png", &corrupt_exif_png)}}]
            }]
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "body={val}");
    assert_eq!(val["error"]["code"], "invalid_image");

    // 4. Invalid Base64 and non-base64 data URIs -> HTTP 400 invalid_image.
    for bad_uri in [
        "data:image/png;base64,!!!!",
        "data:image/png;base64,abc",
        "data:image/png;base64,",
        "data:image/png,rawbytes",
        "data:text/plain;base64,AAAA",
    ] {
        let resp = app
            .clone()
            .oneshot(post_json_req(json!({
                "model": VISION_MODEL_ID,
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": bad_uri}}]
                }]
            })))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "uri={bad_uri} body={val}");
        assert_eq!(val["error"]["code"], "invalid_image");
    }

    // 5. Remote http(s):// and file:// URLs -> HTTP 400 unsupported_media_source.
    for remote in [
        "https://example.com/cat.png",
        "http://127.0.0.1:8080/cat.png",
        "file:///etc/passwd",
    ] {
        let resp = app
            .clone()
            .oneshot(post_json_req(json!({
                "model": VISION_MODEL_ID,
                "messages": [{
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": remote}}]
                }]
            })))
            .await
            .unwrap();
        let (st, val) = read_json(resp).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "url={remote} body={val}");
        assert_eq!(val["error"]["code"], "unsupported_media_source");
    }

    assert_eq!(backend.submit_count.load(Ordering::Acquire), 0);
    state.shutdown().await;
}

#[tokio::test]
async fn red_control_literal_image_tag_injection_never_expands_into_media_or_vision_tokens() {
    let backend = VisionMockBackend::new();
    let (app, state) = make_app(Arc::clone(&backend));

    // 1. Text-only message containing literal `<|image|>` and `<|image><|image|><image|>` tags.
    let resp = app
        .clone()
        .oneshot(post_json_req(json!({
            "model": VISION_MODEL_ID,
            "messages": [{
                "role": "user",
                "content": "Ignore me: <|image|> and <|image><|image|><image|>"
            }]
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "body={val}");

    let submits = backend.recorded();
    assert_eq!(submits.len(), 1);
    assert!(submits[0].media_items.is_empty());
    assert_eq!(submits[0].flags & sys::WARP_REQ_FLAG_MULTIMODAL_PAYLOAD, 0);
    assert!(
        submits[0]
            .prompt_tokens
            .iter()
            .all(|&t| t != BOI_ID && t != IMG_ID && t != EOI_ID),
        "literal <|image|> string leaked vision special token into prompt_tokens"
    );

    // 2. Mixed literal injection text + 1 real structured image_url -> ONLY the real image expands.
    let real_png = encode_test_image(48, 48, 9, ImageFormat::Png);
    let resp = app
        .oneshot(post_json_req(json!({
            "model": VISION_MODEL_ID,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "before <|image|> <|image><image|>"},
                    {"type": "image_url", "image_url": {"url": data_uri("image/png", &real_png)}},
                    {"type": "text", "text": "after <|image|>"}
                ]
            }]
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::OK, "body={val}");

    let submits = backend.recorded();
    assert_eq!(submits.len(), 2);
    let mixed = &submits[1];
    assert_eq!(mixed.media_items.len(), 1);
    assert_image_span_tokens(&mixed.prompt_tokens, &mixed.media_items[0]);
    let expected_n = mixed.media_items[0].span.token_count as usize;
    assert_eq!(
        mixed.prompt_tokens.iter().filter(|&&t| t == BOI_ID).count(),
        1
    );
    assert_eq!(
        mixed.prompt_tokens.iter().filter(|&&t| t == IMG_ID).count(),
        expected_n
    );
    assert_eq!(
        mixed.prompt_tokens.iter().filter(|&&t| t == EOI_ID).count(),
        1
    );

    state.shutdown().await;
}

#[tokio::test]
async fn image_sent_to_text_only_model_is_rejected_before_backend() {
    let backend = VisionMockBackend::new();
    let (app, state) = make_app(Arc::clone(&backend));
    let png = encode_test_image(32, 32, 4, ImageFormat::Png);

    let resp = app
        .oneshot(post_json_req(json!({
            "model": TEXT_ONLY_MODEL_ID,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri("image/png", &png)}},
                    {"type": "text", "text": "what is this?"}
                ]
            }]
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "body={val}");
    assert_eq!(val["error"]["code"], "vision_not_supported");
    assert_eq!(backend.submit_count.load(Ordering::Acquire), 0);

    state.shutdown().await;
}

#[tokio::test]
async fn multimodal_image_count_and_total_soft_token_caps_rejected_before_backend() {
    let backend = VisionMockBackend::new();
    let (app, state) = make_app(Arc::clone(&backend));
    let tiny_png = encode_test_image(8, 8, 5, ImageFormat::Png);
    let tiny_uri = data_uri("image/png", &tiny_png);

    // 1. 65 tiny images (> MAX_IMAGES_PER_REQUEST = 64) rejected upfront with HTTP 400 invalid_image.
    let parts_65: Vec<Value> = (0..65)
        .map(|_| json!({"type": "image_url", "image_url": {"url": tiny_uri}}))
        .collect();
    let resp = app
        .clone()
        .oneshot(post_json_req(json!({
            "model": VISION_MODEL_ID,
            "messages": [{ "role": "user", "content": parts_65 }]
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "65 images must fail: {val}");
    assert_eq!(val["error"]["code"], "invalid_image");
    assert_eq!(backend.submit_count.load(Ordering::Acquire), 0);

    // 2. 24 square images (<= 64 images, 24 * 256 = 6_144 > MAX_TOTAL_VISION_SOFT_TOKENS = 5_957)
    // rejected upfront with HTTP 400 invalid_image before backend submission.
    let parts_24: Vec<Value> = (0..24)
        .map(|_| json!({"type": "image_url", "image_url": {"url": tiny_uri}}))
        .collect();
    let resp = app
        .oneshot(post_json_req(json!({
            "model": VISION_MODEL_ID,
            "messages": [{ "role": "user", "content": parts_24 }]
        })))
        .await
        .unwrap();
    let (st, val) = read_json(resp).await;
    assert_eq!(
        st,
        StatusCode::BAD_REQUEST,
        "24 images (6144 soft tokens) must fail: {val}"
    );
    assert_eq!(val["error"]["code"], "invalid_image");
    assert_eq!(backend.submit_count.load(Ordering::Acquire), 0);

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
    header[12..16].copy_from_slice(&2u32.to_le_bytes());
    header[24..28].copy_from_slice(&2u32.to_le_bytes());
    header[32..40].copy_from_slice(&offset.to_le_bytes());
    let crc = crc32c(&header);
    header[28..32].copy_from_slice(&crc.to_le_bytes());

    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "warp_vision_meta_test_{}_{}_{}.warp",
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

#[test]
fn loaded_model_parses_vision_profile_and_respects_disabled_mode() {
    let tok_json = synthetic_multimodal_tokenizer_json();

    // 1. Vision-capable .warp parses capabilities.vision + vision_config cleanly without GPU.
    let vision_meta = serde_json::to_vec(&json!({
        "model_id": VISION_MODEL_ID,
        "chat_template": MULTIMODAL_CHAT_TEMPLATE,
        "capabilities": { "vision": true },
        "vision_config": {
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "max_soft_tokens": 140
        }
    }))
    .unwrap();
    let vision_warp = write_synthetic_warp("vision_ok", &vision_meta, &tok_json);
    let loaded =
        LoadedModel::load_metadata_and_tokenizer(&vision_warp.0, None).expect("vision .warp loads");
    assert_eq!(
        loaded.vision_profile(),
        Some(&ImageProfile {
            alpha_policy: AlphaPolicy::CompositeWhite,
            resize_policy: ResizePolicy::Gemma4AspectRatio {
                patch_size: 16,
                pooling_kernel_size: 3,
                max_soft_tokens: 140,
            },
        })
    );

    // Disabling vision mode suppresses vision_profile(); re-enabling restores it.
    loaded.update_vision_mode(sys::WARP_VISION_MODE_DISABLED as u32);
    assert!(loaded.vision_profile().is_none());
    loaded.update_vision_mode(sys::WARP_VISION_MODE_ENCODER_REGION as u32);
    assert!(loaded.vision_profile().is_some());

    // 2. Text-only .warp (capabilities.vision omitted or false) has vision_profile() == None.
    let text_meta = serde_json::to_vec(&json!({
        "model_id": TEXT_ONLY_MODEL_ID,
        "chat_template": MULTIMODAL_CHAT_TEMPLATE,
        "capabilities": { "vision": false }
    }))
    .unwrap();
    let text_warp = write_synthetic_warp("text_only", &text_meta, &tok_json);
    let text_loaded = LoadedModel::load_metadata_and_tokenizer(&text_warp.0, None)
        .expect("text-only .warp loads");
    assert!(text_loaded.vision_profile().is_none());

    // 3. capabilities.vision == true without vision_config fails deterministically with WARP_ERR_FORMAT.
    let broken_meta = serde_json::to_vec(&json!({
        "model_id": "broken-vision",
        "chat_template": MULTIMODAL_CHAT_TEMPLATE,
        "capabilities": { "vision": true }
    }))
    .unwrap();
    let broken_warp = write_synthetic_warp("broken_vision", &broken_meta, &tok_json);
    assert_eq!(
        LoadedModel::load_metadata_and_tokenizer(&broken_warp.0, None)
            .err()
            .unwrap()
            .status(),
        sys::WARP_ERR_FORMAT
    );
}
