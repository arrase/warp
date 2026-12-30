use std::collections::VecDeque;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::extract::rejection::BytesRejection;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_core::Stream;
use http::{HeaderName, HeaderValue, StatusCode, header};
use pin_project_lite::pin_project;
use tokio::sync::OwnedSemaphorePermit;
use warp_ffi::sys;
use warp_media_audio::AudioProfile;
use warp_media_image::ImageProfile;
use warp_parsers::{ChatStreamParser, ParsedDelta};
use warp_security::{ApiError, ErrorEnvelope, map_body_or_json_rejection};
use warp_tokenizer::{PromptSegment, RenderedPrompt, TokenizerError, ToolChoice};

use crate::dto::{
    ChatCompletionChoice, ChatCompletionChunk, ChatCompletionChunkChoice, ChatCompletionRequest,
    ChatCompletionResponse, ChunkDelta, LogprobsContent, ReasoningEffortDto, ResponseMessage,
    TokenLogprob, ToolCall, ToolCallDelta, ToolCallFunction, ToolCallFunctionDelta, TopLogprob,
    Usage,
};
use crate::media;
use crate::state::{
    AppState, CancelHandle, EventFields, EventStreamRx, EventTopLogprobs, ModelHandle,
    ModelLookupError, PrepareInput, PreparedPrompt, ReceivedEvent, StagedMediaInput, SubmitParams,
    map_warp_error, unix_timestamp_secs,
};

const ROUTE_CHAT_COMPLETIONS: &str = "/v1/chat/completions";
const SSE_KEEP_ALIVE_SECS: u64 = 10;
static HEADER_X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
static HEADER_X_ACCEL_BUFFERING: HeaderName = HeaderName::from_static("x-accel-buffering");

pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    match handle_chat_completions(state.clone(), body).await {
        Ok(resp) => resp,
        Err(err) => {
            state
                .metrics
                .record_request(ROUTE_CHAT_COMPLETIONS, err.status.as_u16());
            err.into_response()
        }
    }
}

fn resolve_media_profiles(
    model: &dyn ModelHandle,
    image_count: usize,
    audio_count: usize,
) -> Result<(Option<ImageProfile>, Option<AudioProfile>), ApiError> {
    let vision_profile = if image_count > 0 {
        let Some(&profile) = model.vision_profile() else {
            return Err(ApiError::bad_request_param(
                "model does not support image inputs",
                "messages",
                "vision_not_supported",
            ));
        };
        Some(profile)
    } else {
        None
    };

    let audio_profile = if audio_count > 0 {
        let Some(profile) = model.audio_profile() else {
            return Err(ApiError::audio_not_supported(
                "model does not support audio inputs",
            ));
        };
        Some(profile)
    } else {
        None
    };

    if image_count > 0 || audio_count > 0 {
        media::validate_media_item_count(image_count, audio_count)?;
    }

    Ok((vision_profile, audio_profile))
}

fn validate_logit_bias_ids(
    biases: &[sys::warp_logit_bias_t],
    vocab_size: usize,
) -> Result<(), ApiError> {
    for entry in biases {
        if entry.token_id < 0 || (entry.token_id as usize) >= vocab_size {
            return Err(ApiError::bad_request_param(
                format!(
                    "logit_bias token id {} out of range [0, {vocab_size})",
                    entry.token_id
                ),
                "logit_bias",
                "invalid_value",
            ));
        }
    }
    Ok(())
}

async fn handle_chat_completions(
    state: Arc<AppState>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, ApiError> {
    let request_start = Instant::now();
    let raw_bytes = body.map_err(map_body_or_json_rejection)?;
    let req: ChatCompletionRequest = serde_json::from_slice(&raw_bytes).map_err(|err| {
        ApiError::bad_request_with_code(format!("Invalid JSON body: {err}"), "invalid_json")
    })?;
    drop(raw_bytes);

    // 1. Validate DTO and look up model before admission or GPU work.
    let validated = req.validate()?;
    let image_count = req.count_image_parts();
    let audio_count = req.count_audio_parts();
    let model = state
        .backend
        .get_chat_model(&req.model)
        .map_err(|err| match err {
            ModelLookupError::NotFound => {
                ApiError::not_found(format!("Model '{}' not found", req.model))
            }
            ModelLookupError::UnsupportedCapability => ApiError::bad_request_param(
                format!(
                    "Model '{}' does not support /v1/chat/completions",
                    req.model
                ),
                "model",
                "unsupported_model_capability",
            ),
        })?;

    let (vision_profile, audio_profile) =
        resolve_media_profiles(model.as_ref(), image_count, audio_count)?;
    validate_logit_bias_ids(&validated.user_logit_biases, model.vocab_size())?;

    // 2. Admission permit (immediate 503 capacity_exceeded when full).
    let permit = state
        .admission_pipe_a
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::capacity_exceeded("Server concurrency capacity exceeded"))?;

    // 3. Render template, segmented anti-injection tokenization, and upfront grammar compile.
    let approx_bytes = req.approx_input_bytes();
    let force_pool = req.needs_grammar_compilation();
    let prepare_input = PrepareInput {
        messages: req.messages,
        tools: req.tools,
        tool_choice: req.tool_choice.as_ref().map(|c| c.to_tokenizer_choice()),
        parallel_tool_calls: validated.parallel_tool_calls,
        response_format: req
            .response_format
            .as_ref()
            .map(|f| f.to_tokenizer_format()),
        enable_thinking: validated.enable_thinking,
        preserve_thinking: validated.preserve_thinking,
        reasoning_effort: req.reasoning_effort,
        reasoning_budget_tokens: req.reasoning_budget_tokens,
    };
    let tools_enabled = prepare_input.tools.as_ref().is_some_and(|t| !t.is_empty())
        && !matches!(prepare_input.tool_choice, Some(ToolChoice::None));
    let tools_for_parser = tools_enabled.then(|| prepare_input.tools.clone()).flatten();

    let (prepared, media_items) = if vision_profile.is_none() && audio_profile.is_none() {
        let model_for_pool = Arc::clone(&model);
        let prepared = state
            .tokenizer_pool
            .run(approx_bytes, force_pool, move |is_cancelled| {
                model_for_pool.prepare_request(&prepare_input, is_cancelled)
            })
            .await
            .map_err(map_tokenizer_error)?;
        (prepared, Vec::new())
    } else {
        prepare_multimodal_request(
            &state,
            &model,
            prepare_input,
            vision_profile,
            audio_profile,
            approx_bytes,
            force_pool,
        )
        .await?
    };

    if prepared.prompt_tokens.is_empty() {
        return Err(ApiError::bad_request_with_code(
            "Rendered prompt produced zero tokens",
            "empty_prompt",
        ));
    }

    let max_context = model.max_context_tokens();
    let prompt_tokens_len = u32::try_from(prepared.prompt_tokens.len()).map_err(|_| {
        ApiError::bad_request_param(
            "Prompt exceeds maximum token count",
            "messages",
            "context_length_exceeded",
        )
    })?;
    if prompt_tokens_len > max_context {
        return Err(ApiError::bad_request_param(
            format!("Prompt token count ({prompt_tokens_len}) exceeds max_context ({max_context})"),
            "messages",
            "context_length_exceeded",
        ));
    }

    let max_new_tokens = validated
        .max_new_tokens
        .unwrap_or_else(|| max_context.saturating_sub(prompt_tokens_len).max(1));

    let mut flags = sys::WARP_REQ_FLAG_NONE;
    if prepared.enable_thinking {
        flags |= sys::WARP_REQ_FLAG_ENABLE_THINKING;
    }
    if prepared.prompt_opens_thought {
        flags |= sys::WARP_REQ_FLAG_PROMPT_OPENS_THOUGHT;
    }
    if prepared.grammar.matcher.is_some() && prepared.grammar.grammar_after_thought {
        flags |= sys::WARP_REQ_FLAG_GRAMMAR_AFTER_THOUGHT;
    }
    if prepared.grammar.matcher.is_some() && prepared.grammar.lazy_tool_trigger {
        flags |= sys::WARP_REQ_FLAG_GRAMMAR_LAZY_TOOL_TRIGGER;
    }
    if !media_items.is_empty() {
        flags |= sys::WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
    }

    let mut logit_biases = validated.user_logit_biases;
    for (token_id, bias) in prepared.grammar.extra_logit_biases {
        logit_biases.push(sys::warp_logit_bias_t { token_id, bias });
    }

    let temperature = req
        .temperature
        .unwrap_or_else(|| model.default_temperature());
    let top_k = req.top_k.unwrap_or_else(|| model.default_top_k());
    let top_p = req.top_p.unwrap_or_else(|| model.default_top_p());
    let min_p = req.min_p.unwrap_or(0.0);
    let reasoning_effort = prepared
        .reasoning_effort
        .map_or(sys::WARP_REASONING_EFFORT_NONE, ReasoningEffortDto::to_raw);

    // 4. Allocate ID and register in active_requests BEFORE submit so early answer-now never 404s.
    let (request_id, external_id) = state.allocate_request_id();
    let active_reg =
        ActiveRegistrationGuard::insert(Arc::clone(&state), external_id.clone(), request_id);

    let submit_params = SubmitParams {
        request_id,
        model_id: req.model.clone(),
        prompt_tokens: prepared.prompt_tokens,
        media_items,
        logit_biases,
        grammar_matcher: prepared.grammar.matcher,
        seed: req.seed.unwrap_or(0),
        max_new_tokens,
        flags,
        top_logprobs: validated.top_logprobs,
        temperature,
        top_k,
        top_p,
        min_p,
        reasoning_effort,
        reasoning_budget_tokens: req.reasoning_budget_tokens.unwrap_or(0),
        answer_room: req.answer_room.unwrap_or(0),
        soft_stop_tokens: req.soft_stop_tokens.unwrap_or(0),
        thinking_loop_tokens: req.thinking_loop_tokens.unwrap_or(0),
    };

    // 5 & 6. Acquire pinned staging lease, register reactor, and call warp_submit.
    let (rx, cancel_handle) = state.backend.register_and_submit(submit_params)?;

    state.metrics.inc_active_requests();
    let lifecycle = RequestLifecycleGuard {
        state: Arc::clone(&state),
        request_id,
        cancel_handle: Some(cancel_handle),
        active_reg: Some(active_reg),
        permit: Some(permit),
        request_start,
        first_token_at: None,
        finished: false,
    };

    let parser = model.create_stream_parser(
        prepared.prompt_opens_thought,
        tools_enabled,
        tools_for_parser.as_deref(),
    );
    let stop_matcher = StopMatcher::new(req.stop.map_or_else(Vec::new, |s| s.into_vec()));
    let created = unix_timestamp_secs();

    if validated.stream {
        state.metrics.record_request(ROUTE_CHAT_COMPLETIONS, 200);
        let stream = CancelOnDropStream::new(
            rx,
            lifecycle,
            model,
            req.model,
            external_id.clone(),
            created,
            prompt_tokens_len,
            validated.include_usage,
            validated.include_logprobs,
            stop_matcher,
            parser,
        );
        let sse = Sse::new(stream).keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(SSE_KEEP_ALIVE_SECS))
                .text("keep-alive"),
        );
        let mut resp = sse.into_response();
        let headers = resp.headers_mut();
        if let Ok(val) = HeaderValue::from_str(&external_id) {
            headers.insert(HEADER_X_REQUEST_ID.clone(), val);
        }
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        headers.insert(
            HEADER_X_ACCEL_BUFFERING.clone(),
            HeaderValue::from_static("no"),
        );
        Ok(resp)
    } else {
        let response = collect_non_streaming(
            rx,
            lifecycle,
            model,
            req.model,
            external_id.clone(),
            created,
            prompt_tokens_len,
            validated.include_logprobs,
            stop_matcher,
            parser,
        )
        .await?;
        state.metrics.record_request(ROUTE_CHAT_COMPLETIONS, 200);
        let mut resp = (StatusCode::OK, Json(response)).into_response();
        if let Ok(val) = HeaderValue::from_str(&external_id) {
            resp.headers_mut().insert(HEADER_X_REQUEST_ID.clone(), val);
        }
        Ok(resp)
    }
}

async fn prepare_multimodal_request(
    state: &AppState,
    model: &Arc<dyn ModelHandle>,
    mut prepare_input: PrepareInput,
    vision_profile: Option<ImageProfile>,
    audio_profile: Option<AudioProfile>,
    approx_bytes: usize,
    force_pool: bool,
) -> Result<(PreparedPrompt, Vec<StagedMediaInput>), ApiError> {
    // Move potentially large Base64 messages into render_input so they are freed immediately
    // after template rendering, before Base64 decoding allocates raw media buffers.
    let render_input = PrepareInput {
        messages: std::mem::take(&mut prepare_input.messages),
        tools: prepare_input.tools.clone(),
        tool_choice: prepare_input.tool_choice.clone(),
        parallel_tool_calls: prepare_input.parallel_tool_calls,
        response_format: None,
        enable_thinking: prepare_input.enable_thinking,
        preserve_thinking: prepare_input.preserve_thinking,
        reasoning_effort: prepare_input.reasoning_effort,
        reasoning_budget_tokens: prepare_input.reasoning_budget_tokens,
    };

    let model_for_render = Arc::clone(model);
    let mut rendered = state
        .tokenizer_pool
        .run(approx_bytes, false, move |is_cancelled| {
            model_for_render.render_prompt(&render_input, is_cancelled)
        })
        .await
        .map_err(map_tokenizer_error)?;

    let image_urls = std::mem::take(&mut rendered.image_urls);
    let audio_inputs = std::mem::take(&mut rendered.audio_inputs);
    let processed = media::preprocess_inline_multimodal(
        &state.media_pool,
        image_urls,
        audio_inputs,
        vision_profile,
        audio_profile,
        model.hidden_size(),
        model.media_embed_arena_bytes(),
    )
    .await?;

    let image_soft_counts: Vec<u32> = processed
        .images
        .iter()
        .map(|img| img.meta.soft_tokens)
        .collect();
    let audio_soft_counts: Vec<u32> = processed
        .audios
        .iter()
        .map(|aud| aud.meta.soft_tokens)
        .collect();
    let text_approx_bytes = rendered_text_approx_bytes(&rendered);

    let model_for_finalize = Arc::clone(model);
    let prepared = state
        .tokenizer_pool
        .run(text_approx_bytes, force_pool, move |is_cancelled| {
            model_for_finalize.finalize_multimodal_prompt(
                &prepare_input,
                &rendered,
                &image_soft_counts,
                &audio_soft_counts,
                is_cancelled,
            )
        })
        .await
        .map_err(map_tokenizer_error)?;

    if prepared.image_spans.len() != processed.images.len() {
        return Err(ApiError::internal(format!(
            "multimodal image span count mismatch: {} spans for {} images",
            prepared.image_spans.len(),
            processed.images.len()
        )));
    }
    if prepared.audio_spans.len() != processed.audios.len() {
        return Err(ApiError::internal(format!(
            "multimodal audio span count mismatch: {} spans for {} audio clips",
            prepared.audio_spans.len(),
            processed.audios.len()
        )));
    }

    let mut media_items = Vec::with_capacity(processed.images.len() + processed.audios.len());
    for (image, span) in processed
        .images
        .into_iter()
        .zip(prepared.image_spans.iter().copied())
    {
        media_items.push(StagedMediaInput::image(image, span));
    }
    for (audio, span) in processed
        .audios
        .into_iter()
        .zip(prepared.audio_spans.iter().copied())
    {
        media_items.push(StagedMediaInput::audio(audio, span));
    }
    media_items.sort_unstable_by_key(|item| item.span.token_offset);

    Ok((prepared, media_items))
}

fn rendered_text_approx_bytes(rendered: &RenderedPrompt) -> usize {
    rendered
        .segments
        .iter()
        .map(|seg| match seg {
            PromptSegment::Control(s) | PromptSegment::UserText(s) => s.len(),
            PromptSegment::ImageSlot(_) | PromptSegment::AudioSlot(_) => 0,
        })
        .sum::<usize>()
        .max(1)
}

struct ActiveRegistrationGuard {
    state: Arc<AppState>,
    external_id: String,
    active: bool,
}

impl ActiveRegistrationGuard {
    fn insert(state: Arc<AppState>, external_id: String, request_id: u64) -> Self {
        {
            let mut map = state
                .active_requests
                .write()
                .expect("active_requests lock poisoned");
            map.insert(external_id.clone(), request_id);
        }
        Self {
            state,
            external_id,
            active: true,
        }
    }

    fn remove_now(&mut self) {
        if self.active {
            self.active = false;
            let mut map = self
                .state
                .active_requests
                .write()
                .expect("active_requests lock poisoned");
            map.remove(&self.external_id);
        }
    }
}

impl Drop for ActiveRegistrationGuard {
    fn drop(&mut self) {
        self.remove_now();
    }
}

struct RequestLifecycleGuard {
    state: Arc<AppState>,
    request_id: u64,
    cancel_handle: Option<CancelHandle>,
    active_reg: Option<ActiveRegistrationGuard>,
    permit: Option<OwnedSemaphorePermit>,
    request_start: Instant,
    first_token_at: Option<Instant>,
    finished: bool,
}

impl RequestLifecycleGuard {
    fn observe_first_token(&mut self) {
        if self.first_token_at.is_none() {
            let now = Instant::now();
            self.first_token_at = Some(now);
            self.state
                .metrics
                .record_ttft(now.duration_since(self.request_start).as_secs_f64());
        }
    }

    fn trigger_cancel_early(&mut self) {
        if let Some(handle) = self.cancel_handle.as_mut() {
            handle.disarm();
        }
        self.state.backend.cancel(self.request_id);
    }

    fn mark_finished(&mut self, completion_tokens: u32) {
        if self.finished {
            return;
        }
        self.finished = true;
        if let Some(handle) = self.cancel_handle.as_mut() {
            handle.disarm();
        }
        let _ = self.cancel_handle.take();
        if let Some(mut reg) = self.active_reg.take() {
            reg.remove_now();
        }
        self.state.backend.unregister_stream(self.request_id);

        let now = Instant::now();
        self.state
            .metrics
            .record_e2e(now.duration_since(self.request_start).as_secs_f64());
        if completion_tokens > 1
            && let Some(first) = self.first_token_at
        {
            let decode_secs = now.duration_since(first).as_secs_f64();
            self.state
                .metrics
                .record_tpot(decode_secs / f64::from(completion_tokens - 1));
        }

        self.state.metrics.dec_active_requests();
        let _ = self.permit.take();
    }
}

impl Drop for RequestLifecycleGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            // Fire `warp_cancel` via `CancelHandle` drop first before releasing admission permit.
            drop(self.cancel_handle.take());
            if let Some(mut reg) = self.active_reg.take() {
                reg.remove_now();
            }
            self.state.backend.unregister_stream(self.request_id);
            self.state.metrics.dec_active_requests();
            let _ = self.permit.take();
        }
    }
}

struct StopMatcher {
    sequences: Vec<String>,
    max_len: usize,
    pending: String,
    matched: bool,
}

impl StopMatcher {
    fn new(sequences: Vec<String>) -> Self {
        let sequences: Vec<String> = sequences.into_iter().filter(|s| !s.is_empty()).collect();
        let max_len = sequences.iter().map(String::len).max().unwrap_or(0);
        Self {
            sequences,
            max_len,
            pending: String::new(),
            matched: false,
        }
    }

    fn push(&mut self, text: &str) -> String {
        if self.sequences.is_empty() {
            return text.to_owned();
        }
        if self.matched {
            return String::new();
        }
        self.pending.push_str(text);

        if let Some(pos) = self.find_earliest_match() {
            let emitted = self.pending[..pos].to_owned();
            self.pending.clear();
            self.matched = true;
            return emitted;
        }

        let split_at = self.longest_prefix_suffix_start();
        if split_at == 0 {
            return String::new();
        }
        if split_at == self.pending.len() {
            return std::mem::take(&mut self.pending);
        }
        let remainder = self.pending.split_off(split_at);
        std::mem::replace(&mut self.pending, remainder)
    }

    fn finish(&mut self) -> String {
        if self.matched || self.pending.is_empty() {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }

    fn find_earliest_match(&self) -> Option<usize> {
        self.sequences
            .iter()
            .filter_map(|seq| self.pending.find(seq.as_str()))
            .min()
    }

    fn longest_prefix_suffix_start(&self) -> usize {
        let max_keep = self.max_len.saturating_sub(1);
        if max_keep == 0 || self.pending.is_empty() {
            return self.pending.len();
        }
        let mut min_start = self.pending.len().saturating_sub(max_keep);
        while min_start < self.pending.len() && !self.pending.is_char_boundary(min_start) {
            min_start += 1;
        }
        for (offset, _) in self.pending[min_start..].char_indices() {
            let start = min_start + offset;
            let suffix = &self.pending[start..];
            if self.sequences.iter().any(|seq| seq.starts_with(suffix)) {
                return start;
            }
        }
        self.pending.len()
    }
}

#[derive(Default)]
struct TokenUsageCounters {
    completion_tokens: u32,
    reasoning_tokens: u32,
    cached_tokens: u32,
}

struct DecodedTokenStep {
    deltas: Vec<ParsedDelta>,
    token_logprob: Option<TokenLogprob>,
}

fn decode_token_event(
    item: &ReceivedEvent,
    is_finished: bool,
    include_logprobs: bool,
    model: &dyn ModelHandle,
    parser: &mut ChatStreamParser,
    usage: &mut TokenUsageCounters,
) -> DecodedTokenStep {
    let ev = item.event;
    record_token_usage(
        &ev,
        &mut usage.completion_tokens,
        &mut usage.reasoning_tokens,
        &mut usage.cached_tokens,
    );
    let raw_bytes = model.token_bytes(ev.token_id);
    let mut deltas = Vec::new();
    parser.push_token(ev.token_id, raw_bytes, &mut deltas);
    let token_logprob = maybe_build_token_logprob(
        include_logprobs,
        &ev,
        is_finished,
        raw_bytes,
        &item.top_logprobs,
        model,
        parser,
    );
    DecodedTokenStep {
        deltas,
        token_logprob,
    }
}

pin_project! {
    struct CancelOnDropStream {
        rx: EventStreamRx,
        lifecycle: RequestLifecycleGuard,
        model: Arc<dyn ModelHandle>,
        model_id: String,
        external_id: String,
        created: u64,
        prompt_tokens: u32,
        include_usage: bool,
        include_logprobs: bool,
        stop_matcher: StopMatcher,
        parser: ChatStreamParser,
        pending_frames: VecDeque<Event>,
        pending_logprobs: Vec<TokenLogprob>,
        usage: TokenUsageCounters,
        stream_done: bool,
    }
}

impl CancelOnDropStream {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rx: EventStreamRx,
        lifecycle: RequestLifecycleGuard,
        model: Arc<dyn ModelHandle>,
        model_id: String,
        external_id: String,
        created: u64,
        prompt_tokens: u32,
        include_usage: bool,
        include_logprobs: bool,
        stop_matcher: StopMatcher,
        parser: ChatStreamParser,
    ) -> Self {
        let mut pending_frames = VecDeque::with_capacity(4);
        let init_chunk = ChatCompletionChunk {
            id: external_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_id.clone(),
            choices: vec![ChatCompletionChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: Some("assistant"),
                    content: Some(String::new()),
                    reasoning: None,
                    tool_calls: None,
                },
                logprobs: None,
                finish_reason: None,
            }],
            usage: None,
        };
        pending_frames.push_back(chunk_to_sse_event(&init_chunk));

        Self {
            rx,
            lifecycle,
            model,
            model_id,
            external_id,
            created,
            prompt_tokens,
            include_usage,
            include_logprobs,
            stop_matcher,
            parser,
            pending_frames,
            pending_logprobs: Vec::new(),
            usage: TokenUsageCounters::default(),
            stream_done: false,
        }
    }

    fn process_event(&mut self, item: ReceivedEvent) {
        let ev = item.event;
        let kind = ev.event_kind;
        let is_finished = (ev.flags & sys::WARP_EVENT_FLAG_FINISHED) != 0;

        if is_terminal_error_event(&ev, is_finished) {
            self.finalize_error(event_to_api_error(&ev));
            return;
        }

        if kind == sys::WARP_EVENT_TOKEN as u8 {
            self.process_token_event(item, is_finished);
        } else if kind == sys::WARP_EVENT_COMPLETE as u8 || is_finished {
            self.finalize_stream(ev.finish_reason, false);
        }
    }

    fn process_token_event(&mut self, item: ReceivedEvent, is_finished: bool) {
        self.lifecycle.observe_first_token();
        let step = decode_token_event(
            &item,
            is_finished,
            self.include_logprobs,
            self.model.as_ref(),
            &mut self.parser,
            &mut self.usage,
        );

        let chunk_delta = build_chunk_delta(step.deltas, &mut self.stop_matcher);
        let emitted_any = !chunk_delta.is_empty();

        if self.stop_matcher.matched {
            self.finish_on_stop_sequence(chunk_delta, emitted_any, step.token_logprob);
            return;
        }

        if let Some(lp) = step.token_logprob {
            self.pending_logprobs.push(lp);
        }
        if emitted_any {
            let logprobs = take_logprobs_if_any(&mut self.pending_logprobs);
            self.push_delta_chunk(chunk_delta, logprobs, None);
        }
        if is_finished {
            self.finalize_stream(item.event.finish_reason, false);
        }
    }

    fn finish_on_stop_sequence(
        &mut self,
        chunk_delta: ChunkDelta,
        emitted_any: bool,
        token_logprob: Option<TokenLogprob>,
    ) {
        if emitted_any {
            if let Some(lp) = token_logprob {
                self.pending_logprobs.push(lp);
            }
            let logprobs = take_logprobs_if_any(&mut self.pending_logprobs);
            self.push_delta_chunk(chunk_delta, logprobs, None);
        } else {
            self.pending_logprobs.clear();
        }
        self.lifecycle.trigger_cancel_early();
        self.finalize_stream(sys::WARP_FINISH_STOP as u8, true);
    }

    fn finalize_error(&mut self, err: ApiError) {
        if self.stream_done {
            return;
        }
        self.stream_done = true;
        tracing::error!(
            request_id = %self.external_id,
            status = err.status.as_u16(),
            error_type = %err.body.error_type,
            code = ?err.body.code,
            error_message = %err.body.message,
            "streaming generation terminated with error"
        );
        self.lifecycle.mark_finished(self.usage.completion_tokens);
        self.pending_logprobs.clear();
        let json = serde_json::to_string(&ErrorEnvelope { error: err.body })
            .expect("ErrorEnvelope serialization is infallible");
        self.pending_frames.push_back(Event::default().data(json));
    }

    fn finalize_stream(&mut self, raw_finish: u8, stopped_by_sequence: bool) {
        if self.stream_done {
            return;
        }
        self.stream_done = true;

        if !stopped_by_sequence {
            let mut tail_deltas = Vec::new();
            self.parser.finish(&mut tail_deltas);
            let mut chunk_delta = build_chunk_delta(tail_deltas, &mut self.stop_matcher);
            let flushed_stop = self.stop_matcher.finish();
            if !flushed_stop.is_empty() {
                match &mut chunk_delta.content {
                    Some(existing) => existing.push_str(&flushed_stop),
                    None => chunk_delta.content = Some(flushed_stop),
                }
            }
            if !chunk_delta.is_empty() {
                let logprobs = take_logprobs_if_any(&mut self.pending_logprobs);
                self.push_delta_chunk(chunk_delta, logprobs, None);
            }
        }
        self.pending_logprobs.clear();

        let finish_str = resolve_finish_reason(
            raw_finish,
            stopped_by_sequence || self.stop_matcher.matched,
            self.parser.completed_tool_calls(),
        );

        // Remove from active_requests BEFORE emitting terminal frames so a client sending
        // `answer-now` right after `[DONE]` deterministically observes 404.
        self.lifecycle.mark_finished(self.usage.completion_tokens);

        self.push_delta_chunk(ChunkDelta::default(), None, Some(finish_str.to_owned()));

        if self.include_usage {
            let usage_chunk = ChatCompletionChunk {
                id: self.external_id.clone(),
                object: "chat.completion.chunk",
                created: self.created,
                model: self.model_id.clone(),
                choices: Vec::new(),
                usage: Some(Usage::new(
                    self.prompt_tokens,
                    self.usage.completion_tokens,
                    self.usage.cached_tokens,
                    self.usage.reasoning_tokens,
                )),
            };
            self.pending_frames
                .push_back(chunk_to_sse_event(&usage_chunk));
        }

        self.pending_frames
            .push_back(Event::default().data("[DONE]"));
    }

    fn push_delta_chunk(
        &mut self,
        delta: ChunkDelta,
        logprobs: Option<LogprobsContent>,
        finish_reason: Option<String>,
    ) {
        let chunk = ChatCompletionChunk {
            id: self.external_id.clone(),
            object: "chat.completion.chunk",
            created: self.created,
            model: self.model_id.clone(),
            choices: vec![ChatCompletionChunkChoice {
                index: 0,
                delta,
                logprobs,
                finish_reason,
            }],
            usage: None,
        };
        self.pending_frames.push_back(chunk_to_sse_event(&chunk));
    }
}

impl Stream for CancelOnDropStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if let Some(ev) = this.pending_frames.pop_front() {
                return Poll::Ready(Some(Ok(ev)));
            }
            if this.stream_done {
                return Poll::Ready(None);
            }
            match this.rx.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(item)) => {
                    this.process_event(item);
                }
                Poll::Ready(None) => {
                    this.finalize_error(ApiError::internal("generation terminated unexpectedly"));
                }
            }
        }
    }
}

struct NonStreamingCollector {
    model: Arc<dyn ModelHandle>,
    include_logprobs: bool,
    stop_matcher: StopMatcher,
    parser: ChatStreamParser,
    content: String,
    reasoning: String,
    raw_tool_calls: Vec<ToolCall>,
    collected_logprobs: Vec<TokenLogprob>,
    pending_logprobs: Vec<TokenLogprob>,
    usage: TokenUsageCounters,
    raw_finish: u8,
    stopped_by_sequence: bool,
    saw_terminal: bool,
}

impl NonStreamingCollector {
    fn new(
        model: Arc<dyn ModelHandle>,
        include_logprobs: bool,
        stop_matcher: StopMatcher,
        parser: ChatStreamParser,
    ) -> Self {
        Self {
            model,
            include_logprobs,
            stop_matcher,
            parser,
            content: String::new(),
            reasoning: String::new(),
            raw_tool_calls: Vec::new(),
            collected_logprobs: Vec::new(),
            pending_logprobs: Vec::new(),
            usage: TokenUsageCounters::default(),
            raw_finish: sys::WARP_FINISH_STOP as u8,
            stopped_by_sequence: false,
            saw_terminal: false,
        }
    }

    fn process_event(
        &mut self,
        item: ReceivedEvent,
        lifecycle: &mut RequestLifecycleGuard,
    ) -> Result<bool, ApiError> {
        let ev = item.event;
        let is_finished = (ev.flags & sys::WARP_EVENT_FLAG_FINISHED) != 0;

        if is_terminal_error_event(&ev, is_finished) {
            lifecycle.mark_finished(self.usage.completion_tokens);
            return Err(event_to_api_error(&ev));
        }

        if ev.event_kind == sys::WARP_EVENT_TOKEN as u8 {
            return Ok(self.process_token_event(item, is_finished, lifecycle));
        }
        if ev.event_kind == sys::WARP_EVENT_COMPLETE as u8 || is_finished {
            self.saw_terminal = true;
            self.raw_finish = ev.finish_reason;
            return Ok(true);
        }
        Ok(false)
    }

    fn process_token_event(
        &mut self,
        item: ReceivedEvent,
        is_finished: bool,
        lifecycle: &mut RequestLifecycleGuard,
    ) -> bool {
        lifecycle.observe_first_token();
        let step = decode_token_event(
            &item,
            is_finished,
            self.include_logprobs,
            self.model.as_ref(),
            &mut self.parser,
            &mut self.usage,
        );

        let emitted_any = accumulate_non_streaming_deltas(
            step.deltas,
            &mut self.stop_matcher,
            &mut self.content,
            &mut self.reasoning,
            &mut self.raw_tool_calls,
        );

        if self.stop_matcher.matched {
            self.commit_stop_sequence(emitted_any, step.token_logprob, lifecycle);
            return true;
        }

        if let Some(lp) = step.token_logprob {
            self.pending_logprobs.push(lp);
        }
        if emitted_any {
            self.collected_logprobs.append(&mut self.pending_logprobs);
        }

        if is_finished {
            self.saw_terminal = true;
            self.raw_finish = item.event.finish_reason;
            return true;
        }
        false
    }

    fn commit_stop_sequence(
        &mut self,
        emitted_any: bool,
        token_logprob: Option<TokenLogprob>,
        lifecycle: &mut RequestLifecycleGuard,
    ) {
        if emitted_any {
            if let Some(lp) = token_logprob {
                self.pending_logprobs.push(lp);
            }
            self.collected_logprobs.append(&mut self.pending_logprobs);
        } else {
            self.pending_logprobs.clear();
        }
        self.stopped_by_sequence = true;
        self.saw_terminal = true;
        self.raw_finish = sys::WARP_FINISH_STOP as u8;
        lifecycle.trigger_cancel_early();
    }

    fn flush_tail(&mut self) {
        if self.stopped_by_sequence {
            return;
        }
        let mut tail = Vec::new();
        self.parser.finish(&mut tail);
        let emitted_tail = accumulate_non_streaming_deltas(
            tail,
            &mut self.stop_matcher,
            &mut self.content,
            &mut self.reasoning,
            &mut self.raw_tool_calls,
        );
        let flushed = self.stop_matcher.finish();
        if !flushed.is_empty() {
            self.content.push_str(&flushed);
        }
        if emitted_tail || !flushed.is_empty() {
            self.collected_logprobs.append(&mut self.pending_logprobs);
        }
    }

    fn into_response(
        self,
        external_id: String,
        model_id: String,
        created: u64,
        prompt_tokens: u32,
        finish_reason: &'static str,
        completed_count: u32,
    ) -> ChatCompletionResponse {
        let tool_calls = filter_completed_tool_calls(self.raw_tool_calls, completed_count);
        let message_content = if self.content.is_empty() && tool_calls.is_some() {
            None
        } else {
            Some(self.content)
        };
        let message_reasoning = (!self.reasoning.is_empty()).then_some(self.reasoning);
        let logprobs = self.include_logprobs.then_some(LogprobsContent {
            content: self.collected_logprobs,
        });

        ChatCompletionResponse {
            id: external_id,
            object: "chat.completion",
            created,
            model: model_id,
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ResponseMessage {
                    role: "assistant",
                    content: message_content,
                    reasoning: message_reasoning,
                    tool_calls,
                },
                logprobs,
                finish_reason: finish_reason.to_owned(),
            }],
            usage: Usage::new(
                prompt_tokens,
                self.usage.completion_tokens,
                self.usage.cached_tokens,
                self.usage.reasoning_tokens,
            ),
        }
    }
}

fn filter_completed_tool_calls(
    raw_tool_calls: Vec<ToolCall>,
    completed_count: u32,
) -> Option<Vec<ToolCall>> {
    if completed_count == 0 {
        return None;
    }
    let valid: Vec<ToolCall> = raw_tool_calls
        .into_iter()
        .filter(|tc| {
            serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
                .is_ok_and(|v| v.is_object())
        })
        .take(completed_count as usize)
        .collect();
    (!valid.is_empty()).then_some(valid)
}

fn is_terminal_error_event(ev: &EventFields, is_finished: bool) -> bool {
    ev.event_kind == sys::WARP_EVENT_ERROR as u8
        || (ev.event_kind == sys::WARP_EVENT_COMPLETE as u8
            && is_error_finish_reason(ev.finish_reason))
        || (is_finished && is_error_finish_reason(ev.finish_reason))
}

fn record_token_usage(
    ev: &EventFields,
    completion_tokens: &mut u32,
    reasoning_tokens: &mut u32,
    cached_tokens: &mut u32,
) {
    if ev.token_id >= 0 {
        *completion_tokens = completion_tokens.saturating_add(1);
        if is_reasoning_phase(ev.reasoning_phase) {
            *reasoning_tokens = reasoning_tokens.saturating_add(1);
        }
    }
    if ev.aux_u32 > 0 {
        *cached_tokens = ev.aux_u32;
    }
}

fn maybe_build_token_logprob(
    include_logprobs: bool,
    ev: &EventFields,
    is_finished: bool,
    raw_bytes: &[u8],
    top_logprobs: &EventTopLogprobs,
    model: &dyn ModelHandle,
    parser: &ChatStreamParser,
) -> Option<TokenLogprob> {
    if include_logprobs && is_logprob_eligible(ev, is_finished, model, parser) {
        Some(build_token_logprob(ev, raw_bytes, top_logprobs, model))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
async fn collect_non_streaming(
    mut rx: EventStreamRx,
    mut lifecycle: RequestLifecycleGuard,
    model: Arc<dyn ModelHandle>,
    model_id: String,
    external_id: String,
    created: u64,
    prompt_tokens: u32,
    include_logprobs: bool,
    stop_matcher: StopMatcher,
    parser: ChatStreamParser,
) -> Result<ChatCompletionResponse, ApiError> {
    let mut collector = NonStreamingCollector::new(model, include_logprobs, stop_matcher, parser);

    while let Some(item) = rx.recv().await {
        if collector.process_event(item, &mut lifecycle)? {
            break;
        }
    }

    if !collector.saw_terminal {
        lifecycle.mark_finished(collector.usage.completion_tokens);
        return Err(ApiError::internal("generation terminated unexpectedly"));
    }

    collector.flush_tail();

    let completed_count = collector.parser.completed_tool_calls();
    let finish_reason = resolve_finish_reason(
        collector.raw_finish,
        collector.stopped_by_sequence || collector.stop_matcher.matched,
        completed_count,
    );
    lifecycle.mark_finished(collector.usage.completion_tokens);

    Ok(collector.into_response(
        external_id,
        model_id,
        created,
        prompt_tokens,
        finish_reason,
        completed_count,
    ))
}

fn accumulate_non_streaming_deltas(
    deltas: Vec<ParsedDelta>,
    stop_matcher: &mut StopMatcher,
    content: &mut String,
    reasoning: &mut String,
    tool_calls: &mut Vec<ToolCall>,
) -> bool {
    let mut emitted_any = false;
    for delta in deltas {
        match delta {
            ParsedDelta::Reasoning(text) => {
                if !text.is_empty() {
                    reasoning.push_str(&text);
                    emitted_any = true;
                }
            }
            ParsedDelta::Content(text) => {
                let emitted = stop_matcher.push(&text);
                if !emitted.is_empty() {
                    content.push_str(&emitted);
                    emitted_any = true;
                }
            }
            ParsedDelta::ToolCallStart { index, id, name } => {
                let pos = index as usize;
                if pos >= tool_calls.len() {
                    tool_calls.resize_with(pos + 1, || ToolCall {
                        id: String::new(),
                        kind: "function".to_owned(),
                        function: ToolCallFunction {
                            name: String::new(),
                            arguments: String::new(),
                        },
                    });
                }
                tool_calls[pos] = ToolCall {
                    id,
                    kind: "function".to_owned(),
                    function: ToolCallFunction {
                        name,
                        arguments: String::new(),
                    },
                };
                emitted_any = true;
            }
            ParsedDelta::ToolCallArgs { index, arguments } => {
                if let Some(tc) = tool_calls.get_mut(index as usize) {
                    tc.function.arguments.push_str(&arguments);
                }
                if !arguments.is_empty() {
                    emitted_any = true;
                }
            }
        }
    }
    emitted_any
}

fn build_chunk_delta(deltas: Vec<ParsedDelta>, stop_matcher: &mut StopMatcher) -> ChunkDelta {
    let mut out = ChunkDelta::default();
    let mut tool_calls: Vec<ToolCallDelta> = Vec::new();

    for delta in deltas {
        match delta {
            ParsedDelta::Reasoning(text) => match &mut out.reasoning {
                Some(existing) => existing.push_str(&text),
                None => out.reasoning = Some(text),
            },
            ParsedDelta::Content(text) => {
                let emitted = stop_matcher.push(&text);
                if !emitted.is_empty() {
                    match &mut out.content {
                        Some(existing) => existing.push_str(&emitted),
                        None => out.content = Some(emitted),
                    }
                }
            }
            ParsedDelta::ToolCallStart { index, id, name } => {
                tool_calls.push(ToolCallDelta {
                    index,
                    id: Some(id),
                    kind: Some("function"),
                    function: ToolCallFunctionDelta {
                        name: Some(name),
                        arguments: Some(String::new()),
                    },
                });
            }
            ParsedDelta::ToolCallArgs { index, arguments } => {
                if let Some(last) = tool_calls.last_mut()
                    && last.index == index
                {
                    match &mut last.function.arguments {
                        Some(existing) => existing.push_str(&arguments),
                        None => last.function.arguments = Some(arguments),
                    }
                } else {
                    tool_calls.push(ToolCallDelta {
                        index,
                        id: None,
                        kind: None,
                        function: ToolCallFunctionDelta {
                            name: None,
                            arguments: Some(arguments),
                        },
                    });
                }
            }
        }
    }

    if !tool_calls.is_empty() {
        out.tool_calls = Some(tool_calls);
    }
    out
}

fn build_token_logprob(
    ev: &EventFields,
    raw_bytes: &[u8],
    slab: &EventTopLogprobs,
    model: &dyn ModelHandle,
) -> TokenLogprob {
    let is_forced = (ev.flags & sys::WARP_EVENT_FLAG_FORCED) != 0;
    let logprob = sanitize_logprob(ev.logprob, is_forced);

    let top_logprobs = if is_forced || ev.top_logprobs_count == 0 {
        Vec::new()
    } else {
        slab.as_slice(usize::from(ev.top_logprobs_count))
            .iter()
            .filter(|entry| entry.token_id >= 0 && entry.logprob.is_finite())
            .map(|entry| {
                let entry_bytes = model.token_bytes(entry.token_id);
                TopLogprob {
                    token: String::from_utf8_lossy(entry_bytes).into_owned(),
                    logprob: entry.logprob,
                    bytes: entry_bytes.to_vec(),
                }
            })
            .collect()
    };

    TokenLogprob {
        token: String::from_utf8_lossy(raw_bytes).into_owned(),
        logprob,
        bytes: raw_bytes.to_vec(),
        top_logprobs,
    }
}

fn sanitize_logprob(lp: f32, is_forced: bool) -> f32 {
    if lp.is_finite() {
        lp
    } else if is_forced {
        0.0
    } else {
        -100.0
    }
}

fn take_logprobs_if_any(pending: &mut Vec<TokenLogprob>) -> Option<LogprobsContent> {
    if pending.is_empty() {
        None
    } else {
        Some(LogprobsContent {
            content: std::mem::take(pending),
        })
    }
}

fn chunk_to_sse_event(chunk: &ChatCompletionChunk) -> Event {
    let json =
        serde_json::to_string(chunk).expect("ChatCompletionChunk serialization is infallible");
    Event::default().data(json)
}

fn is_reasoning_phase(phase: u8) -> bool {
    phase == sys::WARP_PHASE_THOUGHT as u8
        || phase == sys::WARP_PHASE_WAITING_UTF8 as u8
        || phase == sys::WARP_PHASE_SOFT_STOP as u8
        || phase == sys::WARP_PHASE_FORCING as u8
}

fn resolve_finish_reason(
    raw_finish: u8,
    stopped_by_sequence: bool,
    completed_tool_calls: u32,
) -> &'static str {
    if stopped_by_sequence {
        return "stop";
    }
    let is_natural_stop = raw_finish == sys::WARP_FINISH_STOP as u8
        || raw_finish == sys::WARP_FINISH_GRAMMAR_STOP as u8;
    if completed_tool_calls > 0 && is_natural_stop {
        return "tool_calls";
    }
    if raw_finish == sys::WARP_FINISH_LENGTH as u8 {
        "length"
    } else {
        "stop"
    }
}

fn is_error_finish_reason(finish_reason: u8) -> bool {
    finish_reason == sys::WARP_FINISH_ERROR as u8
        || finish_reason == sys::WARP_FINISH_CANCELLED as u8
}

fn event_to_api_error(ev: &EventFields) -> ApiError {
    if ev.status != sys::WARP_OK as u32 {
        let status = sys::warp_status_t::from_u32(ev.status).unwrap_or(sys::WARP_ERR_INTERNAL);
        return map_warp_error(warp_ffi::WarpError::from_status(status));
    }
    if ev.finish_reason == sys::WARP_FINISH_CANCELLED as u8 {
        return map_warp_error(warp_ffi::WarpError::from_status(sys::WARP_ERR_CANCELLED));
    }
    ApiError::internal("generation terminated with engine error")
}

fn is_logprob_eligible(
    ev: &EventFields,
    is_finished: bool,
    model: &dyn ModelHandle,
    parser: &ChatStreamParser,
) -> bool {
    ev.token_id >= 0
        && !model.is_special_token(ev.token_id)
        && !parser.was_control_or_framing()
        && !(is_finished && ev.finish_reason == sys::WARP_FINISH_STOP as u8)
}

fn map_tokenizer_error(err: TokenizerError) -> ApiError {
    match err {
        TokenizerError::BadRequest(msg) => ApiError::bad_request_with_code(msg, "invalid_request"),
        TokenizerError::TemplateFuelExceeded => ApiError::bad_request_with_code(
            "Chat template exceeded execution fuel limit",
            "template_fuel_exceeded",
        ),
        TokenizerError::TemplateRender(msg) => {
            ApiError::bad_request_with_code(msg, "template_error")
        }
        TokenizerError::GrammarCompile(msg) => {
            ApiError::bad_request_with_code(msg, "invalid_grammar")
        }
        TokenizerError::Tokenize(msg) => ApiError::bad_request_with_code(msg, "tokenization_error"),
        TokenizerError::PoolClosed | TokenizerError::Cancelled => {
            ApiError::internal("Tokenizer worker pool unavailable")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::StopMatcher;

    #[test]
    fn stop_matcher_zero_holdback_when_no_prefix_matches_long_sequence() {
        let stop_seq = "THIS_IS_A_30_BYTE_STOP_SEQ_123".to_owned();
        assert_eq!(stop_seq.len(), 30);
        let mut matcher = StopMatcher::new(vec![stop_seq]);

        assert_eq!(matcher.push("Hello"), "Hello");
        assert!(matcher.pending.is_empty());
        assert_eq!(matcher.push(", world!"), ", world!");
        assert!(matcher.pending.is_empty());
        assert!(!matcher.matched);
        assert_eq!(matcher.finish(), "");
    }

    #[test]
    fn stop_matcher_detects_multi_token_split_sequence() {
        let mut matcher = StopMatcher::new(vec!["\nUser:".to_owned()]);

        assert_eq!(matcher.push("Hello"), "Hello");
        assert!(matcher.pending.is_empty());

        assert_eq!(matcher.push("\n"), "");
        assert_eq!(matcher.pending, "\n");
        assert!(!matcher.matched);

        assert_eq!(matcher.push("User:"), "");
        assert!(matcher.matched);
        assert_eq!(matcher.push(" ignored"), "");
        assert_eq!(matcher.finish(), "");
    }

    #[test]
    fn stop_matcher_respects_utf8_multibyte_boundaries() {
        let mut matcher = StopMatcher::new(vec!["😀STOP".to_owned(), "é!".to_owned()]);

        assert_eq!(matcher.push("café"), "caf");
        assert_eq!(matcher.pending, "é");
        assert_eq!(matcher.push(" ok "), "é ok ");
        assert!(matcher.pending.is_empty());

        assert_eq!(matcher.push("hi😀"), "hi");
        assert_eq!(matcher.pending, "😀");
        assert_eq!(matcher.push("STOP tail"), "");
        assert!(matcher.matched);
        assert_eq!(matcher.finish(), "");
    }

    #[test]
    fn stop_matcher_flushes_unmatched_prefix_on_finish() {
        let mut matcher = StopMatcher::new(vec!["\nUser:".to_owned()]);

        assert_eq!(matcher.push("Hello\nUs"), "Hello");
        assert_eq!(matcher.pending, "\nUs");
        assert!(!matcher.matched);
        assert_eq!(matcher.finish(), "\nUs");
        assert!(matcher.pending.is_empty());
    }
}
