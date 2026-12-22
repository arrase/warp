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
use warp_parsers::ParsedDelta;
use warp_parsers::gemma4::{Gemma4ParserConfig, Gemma4StreamParser};
use warp_security::{ApiError, ErrorEnvelope, map_body_or_json_rejection};
use warp_tokenizer::TokenizerError;

use crate::dto::{
    ChatCompletionChoice, ChatCompletionChunk, ChatCompletionChunkChoice, ChatCompletionRequest,
    ChatCompletionResponse, ChunkDelta, LogprobsContent, ReasoningEffortDto, ResponseMessage,
    TokenLogprob, ToolCall, ToolCallDelta, ToolCallFunction, ToolCallFunctionDelta, TopLogprob,
    Usage,
};
use crate::state::{
    AppState, CancelHandle, EventFields, EventStreamRx, EventTopLogprobs, ModelHandle,
    PrepareInput, ReceivedEvent, SubmitParams, map_warp_error, unix_timestamp_secs,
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

async fn handle_chat_completions(
    state: Arc<AppState>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, ApiError> {
    let request_start = Instant::now();
    let raw_bytes = body.map_err(map_body_or_json_rejection)?;
    let req: ChatCompletionRequest = serde_json::from_slice(&raw_bytes).map_err(|err| {
        ApiError::bad_request_with_code(format!("Invalid JSON body: {err}"), "invalid_json")
    })?;

    // 1. Validate DTO and look up model before admission or GPU work.
    let validated = req.validate()?;
    let model = state
        .backend
        .get_model(&req.model)
        .ok_or_else(|| ApiError::not_found(format!("Model '{}' not found", req.model)))?;

    let vocab_size = model.vocab_size();
    for entry in &validated.user_logit_biases {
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

    // 2. Admission permit (immediate 503 capacity_exceeded when full).
    let permit = state
        .admission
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
    };
    let tools_enabled = prepare_input.tools.as_ref().is_some_and(|t| !t.is_empty())
        && !matches!(
            prepare_input.tool_choice,
            Some(warp_tokenizer::gemma4::ToolChoice::None)
        );

    let model_for_pool = Arc::clone(&model);
    let prepared = state
        .tokenizer_pool
        .run(approx_bytes, force_pool, move |is_cancelled| {
            model_for_pool.prepare_request(&prepare_input, is_cancelled)
        })
        .await
        .map_err(map_tokenizer_error)?;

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
    if validated.enable_thinking {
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
    let reasoning_effort = req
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

    let parser = Gemma4StreamParser::new(Gemma4ParserConfig {
        prompt_opens_thought: prepared.prompt_opens_thought,
        tools_enabled,
    });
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
        parser: Gemma4StreamParser,
        pending_frames: VecDeque<Event>,
        pending_logprobs: Vec<TokenLogprob>,
        completion_tokens: u32,
        reasoning_tokens: u32,
        cached_tokens: u32,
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
        parser: Gemma4StreamParser,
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
            completion_tokens: 0,
            reasoning_tokens: 0,
            cached_tokens: 0,
            stream_done: false,
        }
    }

    fn process_event(&mut self, item: ReceivedEvent) {
        let ev = item.event;
        let kind = ev.event_kind;
        let is_finished = (ev.flags & sys::WARP_EVENT_FLAG_FINISHED) != 0;
        let finish_reason = ev.finish_reason;

        if kind == sys::WARP_EVENT_ERROR as u8
            || (kind == sys::WARP_EVENT_COMPLETE as u8 && is_error_finish_reason(finish_reason))
            || (is_finished && is_error_finish_reason(finish_reason))
        {
            self.finalize_error(event_to_api_error(&ev));
            return;
        }

        if kind == sys::WARP_EVENT_TOKEN as u8 {
            self.lifecycle.observe_first_token();
            if ev.token_id >= 0 {
                self.completion_tokens = self.completion_tokens.saturating_add(1);
                if is_reasoning_phase(ev.reasoning_phase) {
                    self.reasoning_tokens = self.reasoning_tokens.saturating_add(1);
                }
            }
            if ev.aux_u32 > 0 {
                self.cached_tokens = ev.aux_u32;
            }

            let raw_bytes = self.model.token_bytes(ev.token_id);
            let mut deltas = Vec::new();
            self.parser.push_token(ev.token_id, raw_bytes, &mut deltas);

            let token_logprob = if self.include_logprobs
                && is_logprob_eligible(&ev, is_finished, self.model.as_ref(), &self.parser)
            {
                Some(build_token_logprob(
                    &ev,
                    raw_bytes,
                    &item.top_logprobs,
                    self.model.as_ref(),
                ))
            } else {
                None
            };

            let chunk_delta = build_chunk_delta(deltas, &mut self.stop_matcher);
            let emitted_any = !chunk_delta.is_empty();

            if self.stop_matcher.matched {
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
                return;
            }

            if let Some(lp) = token_logprob {
                self.pending_logprobs.push(lp);
            }
            if emitted_any {
                let logprobs = take_logprobs_if_any(&mut self.pending_logprobs);
                self.push_delta_chunk(chunk_delta, logprobs, None);
            }

            if is_finished {
                self.finalize_stream(finish_reason, false);
            }
        } else if kind == sys::WARP_EVENT_COMPLETE as u8 || is_finished {
            self.finalize_stream(finish_reason, false);
        }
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
            message = %err.body.message,
            "streaming generation terminated with error"
        );
        self.lifecycle.mark_finished(self.completion_tokens);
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
        self.lifecycle.mark_finished(self.completion_tokens);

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
                    self.completion_tokens,
                    self.cached_tokens,
                    self.reasoning_tokens,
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
    mut stop_matcher: StopMatcher,
    mut parser: Gemma4StreamParser,
) -> Result<ChatCompletionResponse, ApiError> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut raw_tool_calls: Vec<ToolCall> = Vec::new();
    let mut collected_logprobs: Vec<TokenLogprob> = Vec::new();
    let mut pending_logprobs: Vec<TokenLogprob> = Vec::new();
    let mut completion_tokens = 0u32;
    let mut reasoning_tokens = 0u32;
    let mut cached_tokens = 0u32;
    let mut raw_finish = sys::WARP_FINISH_STOP as u8;
    let mut stopped_by_sequence = false;
    let mut saw_terminal = false;

    while let Some(item) = rx.recv().await {
        let ev = item.event;
        let is_finished = (ev.flags & sys::WARP_EVENT_FLAG_FINISHED) != 0;

        if ev.event_kind == sys::WARP_EVENT_ERROR as u8
            || (ev.event_kind == sys::WARP_EVENT_COMPLETE as u8
                && is_error_finish_reason(ev.finish_reason))
            || (is_finished && is_error_finish_reason(ev.finish_reason))
        {
            lifecycle.mark_finished(completion_tokens);
            return Err(event_to_api_error(&ev));
        }

        if ev.event_kind == sys::WARP_EVENT_TOKEN as u8 {
            lifecycle.observe_first_token();
            if ev.token_id >= 0 {
                completion_tokens = completion_tokens.saturating_add(1);
                if is_reasoning_phase(ev.reasoning_phase) {
                    reasoning_tokens = reasoning_tokens.saturating_add(1);
                }
            }
            if ev.aux_u32 > 0 {
                cached_tokens = ev.aux_u32;
            }

            let raw_bytes = model.token_bytes(ev.token_id);
            let mut deltas = Vec::new();
            parser.push_token(ev.token_id, raw_bytes, &mut deltas);

            let token_logprob = if include_logprobs
                && is_logprob_eligible(&ev, is_finished, model.as_ref(), &parser)
            {
                Some(build_token_logprob(
                    &ev,
                    raw_bytes,
                    &item.top_logprobs,
                    model.as_ref(),
                ))
            } else {
                None
            };

            let emitted_any = accumulate_non_streaming_deltas(
                deltas,
                &mut stop_matcher,
                &mut content,
                &mut reasoning,
                &mut raw_tool_calls,
            );

            if stop_matcher.matched {
                if emitted_any {
                    if let Some(lp) = token_logprob {
                        pending_logprobs.push(lp);
                    }
                    collected_logprobs.append(&mut pending_logprobs);
                } else {
                    pending_logprobs.clear();
                }
                stopped_by_sequence = true;
                saw_terminal = true;
                raw_finish = sys::WARP_FINISH_STOP as u8;
                lifecycle.trigger_cancel_early();
                break;
            }

            if let Some(lp) = token_logprob {
                pending_logprobs.push(lp);
            }
            if emitted_any {
                collected_logprobs.append(&mut pending_logprobs);
            }

            if is_finished {
                saw_terminal = true;
                raw_finish = ev.finish_reason;
                break;
            }
        } else if ev.event_kind == sys::WARP_EVENT_COMPLETE as u8 || is_finished {
            saw_terminal = true;
            raw_finish = ev.finish_reason;
            break;
        }
    }

    if !saw_terminal {
        lifecycle.mark_finished(completion_tokens);
        return Err(ApiError::internal("generation terminated unexpectedly"));
    }

    if !stopped_by_sequence {
        let mut tail = Vec::new();
        parser.finish(&mut tail);
        let emitted_tail = accumulate_non_streaming_deltas(
            tail,
            &mut stop_matcher,
            &mut content,
            &mut reasoning,
            &mut raw_tool_calls,
        );
        let flushed = stop_matcher.finish();
        if !flushed.is_empty() {
            content.push_str(&flushed);
        }
        if emitted_tail || !flushed.is_empty() {
            collected_logprobs.append(&mut pending_logprobs);
        }
    }

    let completed_count = parser.completed_tool_calls();
    let finish_reason = resolve_finish_reason(
        raw_finish,
        stopped_by_sequence || stop_matcher.matched,
        completed_count,
    );
    lifecycle.mark_finished(completion_tokens);

    // Exclude any incomplete/truncated tool calls from non-streaming message.tool_calls.
    let valid_tool_calls: Vec<ToolCall> = if completed_count == 0 {
        Vec::new()
    } else {
        raw_tool_calls
            .into_iter()
            .filter(|tc| {
                serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
                    .is_ok_and(|v| v.is_object())
            })
            .take(completed_count as usize)
            .collect()
    };

    let tool_calls = if valid_tool_calls.is_empty() {
        None
    } else {
        Some(valid_tool_calls)
    };
    let message_content = if content.is_empty() && tool_calls.is_some() {
        None
    } else {
        Some(content)
    };
    let message_reasoning = if reasoning.is_empty() {
        None
    } else {
        Some(reasoning)
    };
    let logprobs = if include_logprobs {
        Some(LogprobsContent {
            content: collected_logprobs,
        })
    } else {
        None
    };

    Ok(ChatCompletionResponse {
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
            completion_tokens,
            cached_tokens,
            reasoning_tokens,
        ),
    })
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
    parser: &Gemma4StreamParser,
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
