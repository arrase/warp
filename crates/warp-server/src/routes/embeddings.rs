use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::extract::rejection::BytesRejection;
use axum::response::{IntoResponse, Response};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use http::{HeaderName, HeaderValue, StatusCode, header};
use tokio::sync::{OwnedSemaphorePermit, oneshot};
use warp_ffi::sys;
use warp_security::{ApiError, map_body_or_json_rejection};
use warp_tokenizer::TokenizerError;
use warp_tokenizer::gemma4::{EMBED_VALID_DIMENSIONS, EmbedContentPart, InputAudioPart};

use crate::dto::{
    EmbeddingDataDto, EmbeddingRequest, EmbeddingResponse, EmbeddingUsageDto, EmbeddingVectorDto,
};
use crate::media;
use crate::state::{
    AppState, CancelHandle, EmbedSubmitParams, EventFields, LoadedEmbedModel, ModelLookupError,
    ReceivedEvent, StagedMediaInput, map_warp_error,
};

const ROUTE_EMBEDDINGS: &str = "/v1/embeddings";
const MAX_COALESCED_TOKENS: usize = 2048;
const MAX_EMBED_CHUNK_MEDIA_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_EMBED_DIM: usize = 768;
static HEADER_X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
static CONTENT_TYPE_JSON: HeaderValue = HeaderValue::from_static("application/json");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmbedEncodingFormat {
    Float,
    Base64,
}

#[derive(Debug, Clone)]
enum ParsedEmbedPart {
    Text(String),
    Image(String),
    Audio(InputAudioPart),
}

#[derive(Debug, Clone)]
enum ParsedEmbedItem {
    Text(String),
    Tokens(Vec<i32>),
    Multimodal(Vec<ParsedEmbedPart>),
}

impl ParsedEmbedItem {
    fn count_media(&self) -> (usize, usize) {
        match self {
            Self::Text(_) | Self::Tokens(_) => (0, 0),
            Self::Multimodal(parts) => {
                let mut imgs = 0usize;
                let mut auds = 0usize;
                for part in parts {
                    match part {
                        ParsedEmbedPart::Text(_) => {}
                        ParsedEmbedPart::Image(_) => imgs += 1,
                        ParsedEmbedPart::Audio(_) => auds += 1,
                    }
                }
                (imgs, auds)
            }
        }
    }

    fn approx_text_bytes(&self) -> usize {
        match self {
            Self::Text(s) => s.len(),
            Self::Tokens(ids) => ids.len() * 4,
            Self::Multimodal(parts) => parts
                .iter()
                .map(|p| match p {
                    ParsedEmbedPart::Text(s) => s.len(),
                    ParsedEmbedPart::Image(_) | ParsedEmbedPart::Audio(_) => 16,
                })
                .sum(),
        }
    }
}

struct EncodedEmbedItem {
    tokens: Vec<i32>,
    media_items: Vec<StagedMediaInput>,
}

struct PackedEmbedBatch {
    tokens: Vec<i32>,
    seq_offsets: Vec<u32>,
    media_items: Vec<(u32, StagedMediaInput)>,
    batch_size: usize,
}

// --- Opportunistic 0-Wait Batch Coalescer for Pipeline B (Gate E1) ---

#[derive(Debug, Clone, PartialEq, Eq)]
struct CoalescerKey {
    model_id: String,
    dimensions: u32,
}

type EmbedBatchReply = oneshot::Sender<Result<Vec<Vec<f32>>, ApiError>>;

struct PendingTextRequest {
    key: CoalescerKey,
    sequences: Vec<Vec<i32>>,
    total_tokens: usize,
    reply: EmbedBatchReply,
}

struct QueuedTextItem {
    sequences: Vec<Vec<i32>>,
    reply: EmbedBatchReply,
}

struct CoalescedBatch {
    key: CoalescerKey,
    requests: Vec<QueuedTextItem>,
}

struct CoalescerInner {
    in_flight: bool,
    queue: VecDeque<PendingTextRequest>,
}

/// Opportunistic 0-wait batch coalescer for pure-text Pipeline B requests.
///
/// When Pipeline B is idle, an arriving request dispatches immediately with 0 µs wait
/// (hitting the B=1 P0-Ultra CUDA Graph path). While Pipeline B is busy, concurrent
/// pure-text requests sharing `(model_id, dimensions)` coalesce into a single batched
/// `WARP_TASK_EMBED` submission up to `max_batch` items / `MAX_COALESCED_TOKENS` tokens.
pub struct EmbedCoalescer {
    inner: Mutex<CoalescerInner>,
}

impl Default for EmbedCoalescer {
    fn default() -> Self {
        Self::new()
    }
}

impl EmbedCoalescer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(CoalescerInner {
                in_flight: false,
                queue: VecDeque::new(),
            }),
        }
    }

    pub(crate) async fn execute_text_batch(
        state: &Arc<AppState>,
        model_id: &str,
        dimensions: u32,
        sequences: Vec<Vec<i32>>,
    ) -> Result<Vec<Vec<f32>>, ApiError> {
        let total_tokens: usize = sequences.iter().map(Vec::len).sum();
        let key = CoalescerKey {
            model_id: model_id.to_owned(),
            dimensions,
        };

        let dispatch = {
            let mut inner = state
                .embed_coalescer
                .inner
                .lock()
                .expect("embed_coalescer lock poisoned");
            if !inner.in_flight {
                inner.in_flight = true;
                Ok(sequences)
            } else {
                let (tx, rx) = oneshot::channel();
                inner.queue.push_back(PendingTextRequest {
                    key,
                    sequences,
                    total_tokens,
                    reply: tx,
                });
                Err(rx)
            }
        };

        let direct_sequences = match dispatch {
            Ok(seqs) => seqs,
            Err(rx) => {
                return rx.await.map_err(|_| {
                    ApiError::internal("embedding batcher dropped response channel")
                })?;
            }
        };

        // Pipeline B was idle: execute immediately on this task with 0 µs wait.
        let guard = CoalescerInFlightGuard::new(Arc::clone(state));
        let packed = pack_text_sequences(direct_sequences)?;
        let result = execute_embed_batch(state, model_id, dimensions, packed).await;
        guard.disarm_and_pump();
        result
    }

    fn pop_next_batch(state: &AppState, inner: &mut CoalescerInner) -> Option<CoalescedBatch> {
        while inner.queue.front().is_some_and(|req| req.reply.is_closed()) {
            inner.queue.pop_front();
        }
        let first = inner.queue.pop_front()?;
        let key = first.key;
        let max_batch = state
            .backend
            .get_embed_model(&key.model_id)
            .map_or(1, |m| m.max_batch().max(1) as usize);
        let mut acc_items = first.sequences.len();
        let mut acc_tokens = first.total_tokens;
        let mut requests = vec![QueuedTextItem {
            sequences: first.sequences,
            reply: first.reply,
        }];

        while let Some(front) = inner.queue.front() {
            if front.reply.is_closed() {
                inner.queue.pop_front();
                continue;
            }
            if front.key.model_id != key.model_id || front.key.dimensions != key.dimensions {
                break;
            }
            if acc_items + front.sequences.len() > max_batch
                || acc_tokens + front.total_tokens > MAX_COALESCED_TOKENS
            {
                break;
            }
            let next = inner.queue.pop_front().expect("checked front");
            acc_items += next.sequences.len();
            acc_tokens += next.total_tokens;
            requests.push(QueuedTextItem {
                sequences: next.sequences,
                reply: next.reply,
            });
        }

        Some(CoalescedBatch { key, requests })
    }

    fn on_batch_complete(state: &Arc<AppState>) {
        let next_batch = {
            let mut inner = state
                .embed_coalescer
                .inner
                .lock()
                .expect("embed_coalescer lock poisoned");
            let batch = Self::pop_next_batch(state, &mut inner);
            if batch.is_none() {
                inner.in_flight = false;
            }
            batch
        };

        let Some(batch) = next_batch else {
            return;
        };

        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let state_clone = Arc::clone(state);
            handle.spawn(async move {
                run_coalesced_batch(state_clone, batch).await;
            });
        } else {
            for item in batch.requests {
                let _ = item
                    .reply
                    .send(Err(ApiError::capacity_exceeded("server shutting down")));
            }
            let mut inner = state
                .embed_coalescer
                .inner
                .lock()
                .expect("embed_coalescer lock poisoned");
            while let Some(req) = inner.queue.pop_front() {
                let _ = req
                    .reply
                    .send(Err(ApiError::capacity_exceeded("server shutting down")));
            }
            inner.in_flight = false;
        }
    }
}

struct CoalescerInFlightGuard {
    state: Arc<AppState>,
    armed: bool,
}

impl CoalescerInFlightGuard {
    fn new(state: Arc<AppState>) -> Self {
        Self { state, armed: true }
    }

    fn disarm_and_pump(mut self) {
        self.armed = false;
        EmbedCoalescer::on_batch_complete(&self.state);
    }
}

impl Drop for CoalescerInFlightGuard {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            EmbedCoalescer::on_batch_complete(&self.state);
        }
    }
}

async fn run_coalesced_batch(state: Arc<AppState>, batch: CoalescedBatch) {
    let guard = CoalescerInFlightGuard::new(Arc::clone(&state));
    if batch.requests.iter().all(|item| item.reply.is_closed()) {
        guard.disarm_and_pump();
        return;
    }
    let total_items: usize = batch.requests.iter().map(|item| item.sequences.len()).sum();
    let mut flat_seqs = Vec::with_capacity(total_items);
    let mut item_counts = Vec::with_capacity(batch.requests.len());
    let mut replies = Vec::with_capacity(batch.requests.len());

    for item in batch.requests {
        item_counts.push(item.sequences.len());
        flat_seqs.extend(item.sequences);
        replies.push(item.reply);
    }

    let result = match pack_text_sequences(flat_seqs) {
        Ok(packed) => {
            execute_embed_batch(&state, &batch.key.model_id, batch.key.dimensions, packed).await
        }
        Err(err) => Err(err),
    };

    match result {
        Ok(all_vecs) => {
            let mut iter = all_vecs.into_iter();
            for (count, reply) in item_counts.into_iter().zip(replies) {
                let slice: Vec<Vec<f32>> = iter.by_ref().take(count).collect();
                let _ = reply.send(Ok(slice));
            }
        }
        Err(err) => {
            for reply in replies {
                let _ = reply.send(Err(err.clone()));
            }
        }
    }

    guard.disarm_and_pump();
}

// --- Zero-Allocation Stack-Buffer IEEE-754 LE Base64 Encoder (Gate E2) ---

/// Encodes an `f32` embedding vector as standard Base64 over little-endian IEEE-754 bytes,
/// reusing a caller-owned `[0u8; 768 * 4]` stack buffer to avoid per-vector heap byte copies.
#[must_use]
pub fn encode_embedding_base64(values: &[f32], scratch: &mut [u8; MAX_EMBED_DIM * 4]) -> String {
    let byte_len = values.len().saturating_mul(4);
    if byte_len <= scratch.len() {
        for (dst, &val) in scratch[..byte_len].chunks_exact_mut(4).zip(values.iter()) {
            dst.copy_from_slice(&val.to_le_bytes());
        }
        STANDARD.encode(&scratch[..byte_len])
    } else {
        let mut heap = Vec::with_capacity(byte_len);
        for &val in values {
            heap.extend_from_slice(&val.to_le_bytes());
        }
        STANDARD.encode(&heap)
    }
}

// --- Shared Text Embedding Helper (Reused by /v1/rerank) ---

pub(crate) struct EmbedTextBatchOutput {
    pub embeddings: Vec<Vec<f32>>,
    pub total_tokens: u32,
}

pub(crate) async fn embed_text_inputs(
    state: &Arc<AppState>,
    model: &Arc<LoadedEmbedModel>,
    model_id: &str,
    texts: Vec<(String, Option<String>)>,
    dimensions: u32,
) -> Result<EmbedTextBatchOutput, ApiError> {
    if texts.is_empty() {
        return Ok(EmbedTextBatchOutput {
            embeddings: Vec::new(),
            total_tokens: 0,
        });
    }

    let approx_bytes: usize = texts
        .iter()
        .map(|(t, p)| t.len() + p.as_ref().map_or(0, String::len))
        .sum::<usize>()
        .max(1);
    let max_context = model.max_context_tokens().max(1) as usize;
    let model_for_pool = Arc::clone(model);

    let encoded_seqs = state
        .tokenizer_pool
        .run(approx_bytes, false, move |is_cancelled| {
            let mut out = Vec::with_capacity(texts.len());
            for (text, prompt) in &texts {
                if is_cancelled() {
                    return Err(TokenizerError::Cancelled);
                }
                let tokens = model_for_pool
                    .encoder
                    .encode_text(text, prompt.as_deref())?;
                if tokens.is_empty() {
                    return Err(TokenizerError::BadRequest(
                        "input text produced zero tokens".into(),
                    ));
                }
                if tokens.len() > max_context {
                    return Err(TokenizerError::BadRequest(format!(
                        "input token count ({}) exceeds max_context_tokens ({max_context})",
                        tokens.len()
                    )));
                }
                out.push(tokens);
            }
            Ok(out)
        })
        .await
        .map_err(map_embed_tokenizer_error)?;

    let total_tokens_usize: usize = encoded_seqs.iter().map(Vec::len).sum();
    let total_tokens = u32::try_from(total_tokens_usize)
        .map_err(|_| ApiError::bad_request("total prompt tokens exceed u32::MAX"))?;

    let max_batch = model.max_batch().max(1) as usize;
    let mut all_embeddings = Vec::with_capacity(encoded_seqs.len());
    let mut iter = encoded_seqs.into_iter().peekable();
    while iter.peek().is_some() {
        let mut chunk = Vec::with_capacity(max_batch);
        let mut chunk_tokens = 0usize;
        while let Some(next) = iter.peek() {
            let next_tokens = next.len();
            if !chunk.is_empty()
                && (chunk.len() >= max_batch || chunk_tokens + next_tokens > MAX_COALESCED_TOKENS)
            {
                break;
            }
            chunk_tokens += next_tokens;
            chunk.push(iter.next().expect("peeked"));
        }
        let vecs = EmbedCoalescer::execute_text_batch(state, model_id, dimensions, chunk).await?;
        all_embeddings.extend(vecs);
    }

    Ok(EmbedTextBatchOutput {
        embeddings: all_embeddings,
        total_tokens,
    })
}

// --- HTTP Route Handler ---

pub async fn embeddings(
    State(state): State<Arc<AppState>>,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    match handle_embeddings(state.clone(), body).await {
        Ok(resp) => resp,
        Err(err) => {
            state
                .metrics
                .record_request(ROUTE_EMBEDDINGS, err.status.as_u16());
            err.into_response()
        }
    }
}

struct EmbedRequestGuard {
    state: Arc<AppState>,
    permit: Option<OwnedSemaphorePermit>,
    request_start: Instant,
    recorded: bool,
}

impl EmbedRequestGuard {
    fn new(state: Arc<AppState>, permit: OwnedSemaphorePermit, request_start: Instant) -> Self {
        state.metrics.inc_active_requests();
        Self {
            state,
            permit: Some(permit),
            request_start,
            recorded: false,
        }
    }

    fn finish(mut self) {
        self.state
            .metrics
            .record_e2e(self.request_start.elapsed().as_secs_f64());
        self.recorded = true;
        self.state.metrics.dec_active_requests();
        let _ = self.permit.take();
    }
}

impl Drop for EmbedRequestGuard {
    fn drop(&mut self) {
        if !self.recorded {
            self.recorded = true;
            self.state.metrics.dec_active_requests();
            let _ = self.permit.take();
        }
    }
}

struct EmbedBatchGuard {
    state: Arc<AppState>,
    request_id: u64,
    cancel_handle: Option<CancelHandle>,
    finished: bool,
}

impl EmbedBatchGuard {
    fn new(state: Arc<AppState>, request_id: u64, cancel_handle: CancelHandle) -> Self {
        Self {
            state,
            request_id,
            cancel_handle: Some(cancel_handle),
            finished: false,
        }
    }

    fn mark_finished(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        if let Some(handle) = self.cancel_handle.as_mut() {
            handle.disarm();
        }
        let _ = self.cancel_handle.take();
        self.state.backend.unregister_embed_stream(self.request_id);
    }
}

impl Drop for EmbedBatchGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            drop(self.cancel_handle.take());
            self.state.backend.unregister_embed_stream(self.request_id);
        }
    }
}

pub(crate) fn validate_embed_dimensions(
    dimensions: Option<u32>,
    model_dim: u32,
) -> Result<u32, ApiError> {
    let resolved = dimensions.unwrap_or(model_dim);
    if !EMBED_VALID_DIMENSIONS.contains(&resolved) || resolved > model_dim {
        return Err(ApiError::bad_request_param(
            format!(
                "invalid dimensions {resolved}: expected one of {:?} (<= {model_dim})",
                EMBED_VALID_DIMENSIONS
            ),
            "dimensions",
            "invalid_dimensions",
        ));
    }
    Ok(resolved)
}

fn parse_encoding_format(raw: Option<&str>) -> Result<EmbedEncodingFormat, ApiError> {
    match raw {
        None | Some("float") => Ok(EmbedEncodingFormat::Float),
        Some("base64") => Ok(EmbedEncodingFormat::Base64),
        Some(other) => Err(ApiError::bad_request_param(
            format!("unsupported encoding_format '{other}': expected 'float' or 'base64'"),
            "encoding_format",
            "invalid_value",
        )),
    }
}

async fn handle_embeddings(
    state: Arc<AppState>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, ApiError> {
    let request_start = Instant::now();
    let raw_bytes = body.map_err(map_body_or_json_rejection)?;
    let req: EmbeddingRequest = serde_json::from_slice(&raw_bytes).map_err(|err| {
        ApiError::bad_request_with_code(format!("Invalid JSON body: {err}"), "invalid_json")
    })?;
    drop(raw_bytes);

    if req.model.trim().is_empty() {
        return Err(ApiError::bad_request_param(
            "model must not be empty",
            "model",
            "invalid_model",
        ));
    }
    let encoding_format = parse_encoding_format(req.encoding_format.as_deref())?;
    let items = parse_embedding_input(&req.input)?;

    let model = state
        .backend
        .get_embed_model(&req.model)
        .map_err(|err| match err {
            ModelLookupError::NotFound => {
                ApiError::not_found(format!("Model '{}' not found", req.model))
            }
            ModelLookupError::UnsupportedCapability => ApiError::bad_request_param(
                format!("Model '{}' does not support /v1/embeddings", req.model),
                "model",
                "unsupported_model_capability",
            ),
        })?;

    let dimensions = validate_embed_dimensions(req.dimensions, model.embedding_dim)?;

    // Count media and pre-validate modalities & inline URIs BEFORE admission or decoding.
    let mut total_images = 0usize;
    let mut total_audios = 0usize;
    for item in &items {
        let (imgs, auds) = item.count_media();
        total_images += imgs;
        total_audios += auds;
    }

    let vision_profile = if total_images > 0 {
        let Some(profile) = model.vision_profile() else {
            return Err(ApiError::bad_request_param(
                "model does not support image inputs",
                "input",
                "vision_not_supported",
            ));
        };
        Some(profile)
    } else {
        None
    };

    let audio_profile = if total_audios > 0 {
        let Some(profile) = model.audio_profile() else {
            return Err(ApiError::audio_not_supported(
                "model does not support audio inputs",
            ));
        };
        Some(profile)
    } else {
        None
    };

    if total_images > 0 || total_audios > 0 {
        media::validate_media_item_count(total_images, total_audios)?;
    }

    let mut flat_image_urls = Vec::with_capacity(total_images);
    let mut flat_audio_inputs = Vec::with_capacity(total_audios);
    for item in &items {
        if let ParsedEmbedItem::Multimodal(parts) = item {
            for part in parts {
                match part {
                    ParsedEmbedPart::Text(_) => {}
                    ParsedEmbedPart::Image(url) => {
                        media::parse_inline_image_url(url)?;
                        flat_image_urls.push(url.clone());
                    }
                    ParsedEmbedPart::Audio(aud) => {
                        media::parse_inline_audio_input(&aud.data, aud.format.as_deref())?;
                        flat_audio_inputs.push(aud.clone());
                    }
                }
            }
        }
    }

    // Acquire isolated Pipeline B admission permit (independent of Pipeline A chat saturation).
    let permit = state
        .admission_pipe_b
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::capacity_exceeded("Server concurrency capacity exceeded"))?;
    let req_guard = EmbedRequestGuard::new(Arc::clone(&state), permit, request_start);

    let processed_media = if !flat_image_urls.is_empty() || !flat_audio_inputs.is_empty() {
        media::preprocess_inline_multimodal(
            &state.media_pool,
            flat_image_urls,
            flat_audio_inputs,
            vision_profile,
            audio_profile,
            model.hidden_size(),
        )
        .await?
    } else {
        media::ProcessedMultimodalInputs {
            images: Vec::new(),
            audios: Vec::new(),
        }
    };

    let image_soft_tokens: Vec<u32> = processed_media
        .images
        .iter()
        .map(|img| img.meta.soft_tokens)
        .collect();
    let audio_soft_tokens: Vec<u32> = processed_media
        .audios
        .iter()
        .map(|aud| aud.meta.soft_tokens)
        .collect();

    let prompt_bytes = req
        .task_prompt
        .as_ref()
        .map_or(0, |p| p.len().saturating_mul(items.len()));
    let approx_bytes: usize = items
        .iter()
        .map(ParsedEmbedItem::approx_text_bytes)
        .sum::<usize>()
        .saturating_add(prompt_bytes)
        .max(1);
    let max_context = model.max_context_tokens().max(1) as usize;
    let task_prompt = req.task_prompt;
    let model_for_pool = Arc::clone(&model);

    let encoded_without_payloads = state
        .tokenizer_pool
        .run(approx_bytes, false, move |is_cancelled| {
            encode_parsed_embed_items(
                &model_for_pool,
                &items,
                &image_soft_tokens,
                &audio_soft_tokens,
                task_prompt.as_deref(),
                max_context,
                is_cancelled,
            )
        })
        .await
        .map_err(map_embed_tokenizer_error)?;

    // Zero-copy B=1 pure-text P0-Ultra fast path: skip intermediate EncodedEmbedItem wrapping
    // and chunking so the single token Vec moves directly into PackedEmbedBatch.
    let (prompt_tokens, embeddings) = if processed_media.images.is_empty()
        && processed_media.audios.is_empty()
        && encoded_without_payloads.len() == 1
    {
        let seq = encoded_without_payloads
            .into_iter()
            .next()
            .expect("len == 1")
            .tokens;
        let prompt_tokens = u32::try_from(seq.len())
            .map_err(|_| ApiError::bad_request("total prompt tokens exceed u32::MAX"))?;
        let vecs =
            EmbedCoalescer::execute_text_batch(&state, &req.model, dimensions, vec![seq]).await?;
        (prompt_tokens, vecs)
    } else {
        // Attach decoded image/audio payloads to each item's sequence-local media spans.
        let mut img_iter = processed_media.images.into_iter();
        let mut aud_iter = processed_media.audios.into_iter();
        let mut encoded_items = Vec::with_capacity(encoded_without_payloads.len());
        let mut total_tokens_usize = 0usize;

        for raw_encoded in encoded_without_payloads {
            total_tokens_usize = total_tokens_usize.saturating_add(raw_encoded.tokens.len());
            let mut media_items =
                Vec::with_capacity(raw_encoded.image_spans.len() + raw_encoded.audio_spans.len());
            for span in raw_encoded.image_spans {
                let img = img_iter
                    .next()
                    .ok_or_else(|| ApiError::internal("decoded image count mismatch"))?;
                media_items.push(StagedMediaInput::image(img, span));
            }
            for span in raw_encoded.audio_spans {
                let aud = aud_iter
                    .next()
                    .ok_or_else(|| ApiError::internal("decoded audio count mismatch"))?;
                media_items.push(StagedMediaInput::audio(aud, span));
            }
            media_items.sort_unstable_by_key(|m| m.span.token_offset);
            encoded_items.push(EncodedEmbedItem {
                tokens: raw_encoded.tokens,
                media_items,
            });
        }

        let prompt_tokens = u32::try_from(total_tokens_usize)
            .map_err(|_| ApiError::bad_request("total prompt tokens exceed u32::MAX"))?;

        let max_batch = model.max_batch().max(1) as usize;
        let vecs =
            dispatch_encoded_embed_items(&state, &req.model, dimensions, max_batch, encoded_items)
                .await?;
        (prompt_tokens, vecs)
    };

    let mut b64_scratch = [0u8; MAX_EMBED_DIM * 4];
    let data: Vec<EmbeddingDataDto> = embeddings
        .into_iter()
        .enumerate()
        .map(|(index, vec)| {
            let embedding = match encoding_format {
                EmbedEncodingFormat::Float => EmbeddingVectorDto::Float(vec),
                EmbedEncodingFormat::Base64 => {
                    EmbeddingVectorDto::Base64(encode_embedding_base64(&vec, &mut b64_scratch))
                }
            };
            EmbeddingDataDto {
                object: "embedding",
                index,
                embedding,
            }
        })
        .collect();

    let (_, external_id) = state.allocate_embed_id();
    let per_item_estimate = match encoding_format {
        EmbedEncodingFormat::Float => 64usize.saturating_add((dimensions as usize) * 16),
        EmbedEncodingFormat::Base64 => 64usize.saturating_add((dimensions as usize) * 6),
    };
    let mut json_buf =
        Vec::with_capacity(256usize.saturating_add(data.len().saturating_mul(per_item_estimate)));
    let response = EmbeddingResponse {
        object: "list",
        data,
        model: req.model,
        usage: EmbeddingUsageDto {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    };
    serde_json::to_writer(&mut json_buf, &response)
        .map_err(|err| ApiError::internal(format!("failed to serialize embedding JSON: {err}")))?;

    req_guard.finish();
    state.metrics.record_request(ROUTE_EMBEDDINGS, 200);

    let mut http_resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, CONTENT_TYPE_JSON.clone())
        .body(Body::from(json_buf))
        .map_err(|err| ApiError::internal(format!("failed to build HTTP response: {err}")))?;
    if let Ok(val) = HeaderValue::from_str(&external_id) {
        http_resp
            .headers_mut()
            .insert(HEADER_X_REQUEST_ID.clone(), val);
    }
    Ok(http_resp)
}

struct EncodedItemSpans {
    tokens: Vec<i32>,
    image_spans: Vec<warp_tokenizer::gemma4::MediaTokenSpan>,
    audio_spans: Vec<warp_tokenizer::gemma4::MediaTokenSpan>,
}

fn encode_parsed_embed_items(
    model: &LoadedEmbedModel,
    items: &[ParsedEmbedItem],
    image_soft_tokens: &[u32],
    audio_soft_tokens: &[u32],
    task_prompt: Option<&str>,
    max_context: usize,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<Vec<EncodedItemSpans>, TokenizerError> {
    let mut img_cursor = 0usize;
    let mut aud_cursor = 0usize;
    let mut out = Vec::with_capacity(items.len());

    for item in items {
        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }
        let encoded = match item {
            ParsedEmbedItem::Text(text) => {
                let tokens = model.encoder.encode_text(text, task_prompt)?;
                EncodedItemSpans {
                    tokens,
                    image_spans: Vec::new(),
                    audio_spans: Vec::new(),
                }
            }
            ParsedEmbedItem::Tokens(ids) => {
                let tokens = model.encoder.encode_raw_tokens(ids)?;
                EncodedItemSpans {
                    tokens,
                    image_spans: Vec::new(),
                    audio_spans: Vec::new(),
                }
            }
            ParsedEmbedItem::Multimodal(parts) => {
                let mut embed_parts = Vec::with_capacity(parts.len());
                let mut has_media = false;
                for part in parts {
                    match part {
                        ParsedEmbedPart::Text(s) => {
                            embed_parts.push(EmbedContentPart::Text(s.as_str()));
                        }
                        ParsedEmbedPart::Image(_) => {
                            has_media = true;
                            let soft = *image_soft_tokens.get(img_cursor).ok_or_else(|| {
                                TokenizerError::BadRequest("image soft token count mismatch".into())
                            })?;
                            img_cursor += 1;
                            embed_parts.push(EmbedContentPart::Image { soft_tokens: soft });
                        }
                        ParsedEmbedPart::Audio(_) => {
                            has_media = true;
                            let soft = *audio_soft_tokens.get(aud_cursor).ok_or_else(|| {
                                TokenizerError::BadRequest("audio soft token count mismatch".into())
                            })?;
                            aud_cursor += 1;
                            embed_parts.push(EmbedContentPart::Audio { soft_tokens: soft });
                        }
                    }
                }
                // Upstream google/embeddinggemma-2 contract: task_prompt applies strictly to
                // pure-text items and is ignored on multimodal items containing image or audio.
                let effective_prompt = if has_media { None } else { task_prompt };
                let mm = model
                    .encoder
                    .encode_multimodal(&embed_parts, effective_prompt)?;
                EncodedItemSpans {
                    tokens: mm.tokens,
                    image_spans: mm.image_spans,
                    audio_spans: mm.audio_spans,
                }
            }
        };

        if encoded.tokens.is_empty() {
            return Err(TokenizerError::BadRequest(
                "input item produced zero tokens".into(),
            ));
        }
        if encoded.tokens.len() > max_context {
            return Err(TokenizerError::BadRequest(format!(
                "input token count ({}) exceeds max_context_tokens ({max_context})",
                encoded.tokens.len()
            )));
        }
        out.push(encoded);
    }

    Ok(out)
}

async fn dispatch_encoded_embed_items(
    state: &Arc<AppState>,
    model_id: &str,
    dimensions: u32,
    max_batch: usize,
    items: Vec<EncodedEmbedItem>,
) -> Result<Vec<Vec<f32>>, ApiError> {
    let mut results = Vec::with_capacity(items.len());
    let mut iter = items.into_iter().peekable();

    while iter.peek().is_some() {
        let mut chunk = Vec::with_capacity(max_batch);
        let mut chunk_media = 0usize;
        let mut chunk_media_bytes = 0usize;
        let mut chunk_tokens = 0usize;
        while let Some(next) = iter.peek() {
            let next_media = next.media_items.len();
            let next_media_bytes: usize = next
                .media_items
                .iter()
                .map(StagedMediaInput::byte_len)
                .sum();
            let next_tokens = next.tokens.len();
            if !chunk.is_empty()
                && (chunk.len() >= max_batch
                    || chunk_media + next_media > media::MAX_MEDIA_ITEMS_PER_REQUEST
                    || chunk_media_bytes + next_media_bytes > MAX_EMBED_CHUNK_MEDIA_BYTES
                    || chunk_tokens + next_tokens > MAX_COALESCED_TOKENS)
            {
                break;
            }
            chunk_media += next_media;
            chunk_media_bytes += next_media_bytes;
            chunk_tokens += next_tokens;
            chunk.push(iter.next().expect("peeked"));
        }

        if chunk_media == 0 {
            let seqs: Vec<Vec<i32>> = chunk.into_iter().map(|i| i.tokens).collect();
            let vecs =
                EmbedCoalescer::execute_text_batch(state, model_id, dimensions, seqs).await?;
            results.extend(vecs);
        } else {
            let packed = pack_multimodal_embed_items(chunk)?;
            let vecs = execute_embed_batch(state, model_id, dimensions, packed).await?;
            results.extend(vecs);
        }
    }

    Ok(results)
}

fn pack_text_sequences(mut sequences: Vec<Vec<i32>>) -> Result<PackedEmbedBatch, ApiError> {
    if sequences.len() == 1 {
        let tokens = sequences.pop().expect("len == 1");
        let off = u32::try_from(tokens.len())
            .map_err(|_| ApiError::bad_request("embed batch token count exceeds u32::MAX"))?;
        return Ok(PackedEmbedBatch {
            tokens,
            seq_offsets: vec![0u32, off],
            media_items: Vec::new(),
            batch_size: 1,
        });
    }

    let total_tokens: usize = sequences.iter().map(Vec::len).sum();
    let mut tokens = Vec::with_capacity(total_tokens);
    let mut seq_offsets = Vec::with_capacity(sequences.len() + 1);
    seq_offsets.push(0u32);

    for seq in &sequences {
        tokens.extend_from_slice(seq);
        let off = u32::try_from(tokens.len())
            .map_err(|_| ApiError::bad_request("embed batch token count exceeds u32::MAX"))?;
        seq_offsets.push(off);
    }

    Ok(PackedEmbedBatch {
        tokens,
        seq_offsets,
        media_items: Vec::new(),
        batch_size: sequences.len(),
    })
}

fn pack_multimodal_embed_items(items: Vec<EncodedEmbedItem>) -> Result<PackedEmbedBatch, ApiError> {
    let batch_size = items.len();
    let total_tokens: usize = items.iter().map(|i| i.tokens.len()).sum();
    let total_media: usize = items.iter().map(|i| i.media_items.len()).sum();
    let mut tokens = Vec::with_capacity(total_tokens);
    let mut seq_offsets = Vec::with_capacity(batch_size + 1);
    let mut media_items = Vec::with_capacity(total_media);
    seq_offsets.push(0u32);

    for (seq_idx, item) in items.into_iter().enumerate() {
        let seq_idx_u32 = u32::try_from(seq_idx)
            .map_err(|_| ApiError::bad_request("embed batch index exceeds u32::MAX"))?;
        tokens.extend_from_slice(&item.tokens);
        let off = u32::try_from(tokens.len())
            .map_err(|_| ApiError::bad_request("embed batch token count exceeds u32::MAX"))?;
        seq_offsets.push(off);
        for media_item in item.media_items {
            media_items.push((seq_idx_u32, media_item));
        }
    }

    Ok(PackedEmbedBatch {
        tokens,
        seq_offsets,
        media_items,
        batch_size,
    })
}

async fn execute_embed_batch(
    state: &Arc<AppState>,
    model_id: &str,
    dimensions: u32,
    batch: PackedEmbedBatch,
) -> Result<Vec<Vec<f32>>, ApiError> {
    let request_id = state.allocate_internal_request_id();
    let batch_size = batch.batch_size;
    let submit_params = EmbedSubmitParams {
        request_id,
        model_id: model_id.to_owned(),
        tokens: batch.tokens,
        seq_offsets: batch.seq_offsets,
        media_items: batch.media_items,
        dimensions,
    };

    let (mut rx, cancel_handle) = state.backend.register_and_submit_embed(submit_params)?;
    let mut guard = EmbedBatchGuard::new(Arc::clone(state), request_id, cancel_handle);

    let mut out: Vec<Option<Vec<f32>>> = vec![None; batch_size];
    let mut received_count = 0usize;
    let mut saw_terminal = false;

    while let Some(item) = rx.recv().await {
        let ev = item.event;
        let is_finished = (ev.flags & sys::WARP_EVENT_FLAG_FINISHED) != 0;
        if is_finished {
            guard.mark_finished();
        }

        if is_embed_error_event(&ev, is_finished) {
            return Err(embed_event_to_api_error(&ev));
        }

        if ev.event_kind == sys::WARP_EVENT_EMBED as u8 {
            decode_embed_event(&item, batch_size, dimensions, &mut out)?;
            received_count += 1;

            // Drop `item` immediately at loop iteration end so OutputSlabGuard returns to pool.
            if is_finished {
                saw_terminal = true;
                break;
            }
        } else if ev.event_kind == sys::WARP_EVENT_COMPLETE as u8 || is_finished {
            saw_terminal = true;
            break;
        }
    }

    if saw_terminal {
        guard.mark_finished();
    }

    if !saw_terminal || received_count != batch_size {
        return Err(ApiError::internal(format!(
            "embedding terminated unexpectedly (received {received_count}/{batch_size} items)"
        )));
    }

    out.into_iter()
        .map(|slot| slot.ok_or_else(|| ApiError::internal("missing embedding result")))
        .collect()
}

fn decode_embed_event(
    item: &ReceivedEvent,
    batch_size: usize,
    expected_dim: u32,
    out: &mut [Option<Vec<f32>>],
) -> Result<(), ApiError> {
    let ev = item.event;
    if ev.status != sys::WARP_OK as u32 {
        return Err(embed_event_to_api_error(&ev));
    }
    let idx = ev.step_index as usize;
    if idx >= batch_size {
        return Err(ApiError::internal(format!(
            "embed event step_index {idx} out of bounds (expected < {batch_size})"
        )));
    }
    if out[idx].is_some() {
        return Err(ApiError::internal(format!(
            "duplicate embed event for step_index {idx}"
        )));
    }
    let floats = item.as_embed_f32().map_err(map_warp_error)?;
    if floats.len() != expected_dim as usize {
        return Err(ApiError::internal(format!(
            "embed vector length mismatch: got {}, expected {expected_dim}",
            floats.len()
        )));
    }
    if ev.aux_u32 != 0 && ev.aux_u32 as usize != floats.len() {
        return Err(ApiError::internal(format!(
            "embed event aux_u32 ({}) does not match float count ({})",
            ev.aux_u32,
            floats.len()
        )));
    }
    out[idx] = Some(floats.to_vec());
    Ok(())
}

fn is_embed_error_event(ev: &EventFields, is_finished: bool) -> bool {
    let is_error_finish = ev.finish_reason == sys::WARP_FINISH_ERROR as u8
        || ev.finish_reason == sys::WARP_FINISH_CANCELLED as u8;
    ev.event_kind == sys::WARP_EVENT_ERROR as u8
        || (ev.event_kind == sys::WARP_EVENT_COMPLETE as u8 && is_error_finish)
        || (is_finished && is_error_finish)
}

fn embed_event_to_api_error(ev: &EventFields) -> ApiError {
    if ev.status != sys::WARP_OK as u32 {
        let status = sys::warp_status_t::from_u32(ev.status).unwrap_or(sys::WARP_ERR_INTERNAL);
        return map_warp_error(warp_ffi::WarpError::from_status(status));
    }
    if ev.finish_reason == sys::WARP_FINISH_CANCELLED as u8 {
        return map_warp_error(warp_ffi::WarpError::from_status(sys::WARP_ERR_CANCELLED));
    }
    ApiError::internal("embedding terminated with engine error")
}

fn map_embed_tokenizer_error(err: TokenizerError) -> ApiError {
    match err {
        TokenizerError::BadRequest(msg) => {
            ApiError::bad_request_param(msg, "input", "invalid_input")
        }
        TokenizerError::Tokenize(msg) => {
            ApiError::bad_request_param(msg, "input", "tokenization_error")
        }
        TokenizerError::TemplateFuelExceeded => {
            ApiError::bad_request_with_code("Template fuel exceeded", "template_fuel_exceeded")
        }
        TokenizerError::TemplateRender(msg) => {
            ApiError::bad_request_with_code(msg, "template_error")
        }
        TokenizerError::GrammarCompile(msg) => {
            ApiError::bad_request_with_code(msg, "invalid_grammar")
        }
        TokenizerError::PoolClosed | TokenizerError::Cancelled => {
            ApiError::internal("Tokenizer worker pool unavailable")
        }
    }
}

// --- Input Schema Parser (5 Formats: string, string[], int[], int[][], multimodal) ---

fn parse_embedding_input(value: &serde_json::Value) -> Result<Vec<ParsedEmbedItem>, ApiError> {
    match value {
        serde_json::Value::String(s) => Ok(vec![ParsedEmbedItem::Text(s.clone())]),
        serde_json::Value::Object(obj) => Ok(vec![parse_embed_object_item(obj)?]),
        serde_json::Value::Array(arr) => parse_embed_array(arr),
        _ => Err(ApiError::bad_request_param(
            "input must be a string, token array, multimodal object, or non-empty array of inputs",
            "input",
            "invalid_input",
        )),
    }
}

fn parse_embed_array(arr: &[serde_json::Value]) -> Result<Vec<ParsedEmbedItem>, ApiError> {
    if arr.is_empty() {
        return Err(ApiError::bad_request_param(
            "input array must not be empty",
            "input",
            "empty_input",
        ));
    }

    // 1. Single pre-tokenized sequence: int[]
    if arr.iter().all(|v| v.is_i64() || v.is_u64()) {
        return Ok(vec![ParsedEmbedItem::Tokens(parse_token_id_array(arr)?)]);
    }

    // 2. Batch of strings: string[]
    if arr.iter().all(serde_json::Value::is_string) {
        return Ok(arr
            .iter()
            .map(|v| ParsedEmbedItem::Text(v.as_str().expect("checked string").to_owned()))
            .collect());
    }

    // 3. Batch of pre-tokenized sequences: int[][]
    if arr.iter().all(|v| {
        v.as_array()
            .is_some_and(|sub| !sub.is_empty() && sub.iter().all(|el| el.is_i64() || el.is_u64()))
    }) {
        let mut items = Vec::with_capacity(arr.len());
        for sub in arr {
            let sub_arr = sub.as_array().expect("checked array");
            items.push(ParsedEmbedItem::Tokens(parse_token_id_array(sub_arr)?));
        }
        return Ok(items);
    }

    // 4. OpenAI-style single multimodal content array: [{"type": "text"|"image_url"|"input_audio", ...}, ...]
    if arr.iter().all(|v| {
        v.as_object()
            .is_some_and(|o| o.contains_key("type") && !o.contains_key("content"))
    }) {
        let parts = parse_embed_content_parts(arr)?;
        return Ok(vec![ParsedEmbedItem::Multimodal(parts)]);
    }

    // 5. Batch of multimodal or mixed items: [string | {"content": [...]} | [part, ...], ...]
    let mut items = Vec::with_capacity(arr.len());
    for elem in arr {
        match elem {
            serde_json::Value::String(s) => items.push(ParsedEmbedItem::Text(s.clone())),
            serde_json::Value::Object(obj) => items.push(parse_embed_object_item(obj)?),
            serde_json::Value::Array(sub) => {
                if sub.is_empty() {
                    return Err(ApiError::bad_request_param(
                        "nested input array must not be empty",
                        "input",
                        "empty_input",
                    ));
                }
                if sub.iter().all(|v| v.is_i64() || v.is_u64()) {
                    items.push(ParsedEmbedItem::Tokens(parse_token_id_array(sub)?));
                } else {
                    items.push(ParsedEmbedItem::Multimodal(parse_embed_content_parts(sub)?));
                }
            }
            _ => {
                return Err(ApiError::bad_request_param(
                    "unsupported element in input array",
                    "input",
                    "invalid_input",
                ));
            }
        }
    }
    Ok(items)
}

fn parse_token_id_array(arr: &[serde_json::Value]) -> Result<Vec<i32>, ApiError> {
    if arr.is_empty() {
        return Err(ApiError::bad_request_param(
            "token array must not be empty",
            "input",
            "empty_input",
        ));
    }
    let mut ids = Vec::with_capacity(arr.len());
    for val in arr {
        let id_i64 = val.as_i64().ok_or_else(|| {
            ApiError::bad_request_param(
                "token ids must be non-negative 32-bit integers",
                "input",
                "invalid_token_id",
            )
        })?;
        let id = i32::try_from(id_i64)
            .ok()
            .filter(|&v| v >= 0)
            .ok_or_else(|| {
                ApiError::bad_request_param(
                    format!("token id {id_i64} must be in 0..={}", i32::MAX),
                    "input",
                    "invalid_token_id",
                )
            })?;
        ids.push(id);
    }
    Ok(ids)
}

fn parse_embed_object_item(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<ParsedEmbedItem, ApiError> {
    if let Some(content) = obj.get("content") {
        return match content {
            serde_json::Value::String(s) => Ok(ParsedEmbedItem::Text(s.clone())),
            serde_json::Value::Array(parts) => Ok(ParsedEmbedItem::Multimodal(
                parse_embed_content_parts(parts)?,
            )),
            _ => Err(ApiError::bad_request_param(
                "multimodal item 'content' must be a string or content parts array",
                "input",
                "invalid_content_part",
            )),
        };
    }
    if obj.contains_key("type") {
        let part = parse_embed_part_object(obj)?;
        return Ok(ParsedEmbedItem::Multimodal(vec![part]));
    }
    Err(ApiError::bad_request_param(
        "input object must contain 'content' or a content part 'type'",
        "input",
        "invalid_input",
    ))
}

fn parse_embed_content_parts(
    parts: &[serde_json::Value],
) -> Result<Vec<ParsedEmbedPart>, ApiError> {
    if parts.is_empty() {
        return Err(ApiError::bad_request_param(
            "content parts array must not be empty",
            "input",
            "invalid_content_part",
        ));
    }
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let obj = part.as_object().ok_or_else(|| {
            ApiError::bad_request_param(
                "each content part must be a JSON object with a 'type' field",
                "input",
                "invalid_content_part",
            )
        })?;
        out.push(parse_embed_part_object(obj)?);
    }
    Ok(out)
}

fn parse_embed_part_object(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<ParsedEmbedPart, ApiError> {
    let kind = obj
        .get("type")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            ApiError::bad_request_param(
                "content part must include string 'type'",
                "input",
                "invalid_content_part",
            )
        })?;
    match kind {
        "text" => {
            let text = obj
                .get("text")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    ApiError::bad_request_param(
                        "text content part requires a 'text' string",
                        "input",
                        "invalid_content_part",
                    )
                })?;
            Ok(ParsedEmbedPart::Text(text.to_owned()))
        }
        "image_url" => {
            let url = obj
                .get("image_url")
                .and_then(|v| v.get("url"))
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    ApiError::bad_request_param(
                        "image_url content part requires a non-empty 'image_url.url' string",
                        "input",
                        "invalid_content_part",
                    )
                })?;
            Ok(ParsedEmbedPart::Image(url.to_owned()))
        }
        "input_audio" => {
            let aud = obj
                .get("input_audio")
                .and_then(serde_json::Value::as_object)
                .ok_or_else(|| {
                    ApiError::bad_request_param(
                        "input_audio content part requires an 'input_audio' object",
                        "input",
                        "invalid_content_part",
                    )
                })?;
            let data = aud
                .get("data")
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    ApiError::bad_request_param(
                        "input_audio content part requires a non-empty 'input_audio.data' string",
                        "input",
                        "invalid_content_part",
                    )
                })?;
            let format = match aud.get("format") {
                None | Some(serde_json::Value::Null) => None,
                Some(serde_json::Value::String(s)) => Some(s.clone()),
                Some(_) => {
                    return Err(ApiError::bad_request_param(
                        "input_audio.format must be a string",
                        "input",
                        "invalid_content_part",
                    ));
                }
            };
            Ok(ParsedEmbedPart::Audio(InputAudioPart {
                data: data.to_owned(),
                format,
            }))
        }
        other => Err(ApiError::bad_request_param(
            format!(
                "unsupported content part type '{other}': only 'text', 'image_url', and 'input_audio' are supported"
            ),
            "input",
            "unsupported_content_part",
        )),
    }
}
