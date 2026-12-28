use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::extract::rejection::BytesRejection;
use axum::response::{IntoResponse, Response};
use http::{HeaderName, HeaderValue, StatusCode};
use tokio::sync::OwnedSemaphorePermit;
use warp_ffi::sys;
use warp_security::{ApiError, map_body_or_json_rejection};
use warp_tokenizer::TokenizerError;
use warp_tokenizer::qwen35::{
    ClassifyMode, ClassifyQuestion, ClassifyRequest, EncodedClassifyPlan, EncodedClassifyUnit,
    MAX_OPTIONS, calibrated_softmax, decode_choice, decode_score,
};

use crate::dto::{ClassifyResponse, ClassifyResultItemDto, ClassifyUsageDto, NoulProbabilitiesDto};
use crate::state::{
    AppState, CancelHandle, ClassifySubmitParams, EventFields, LoadedClassifyModel,
    ModelLookupError, ReceivedEvent, map_warp_error,
};

const ROUTE_CLASSIFY: &str = "/v1/classify";
static HEADER_X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");

pub async fn classify(
    State(state): State<Arc<AppState>>,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    match handle_classify(state.clone(), body).await {
        Ok(resp) => resp,
        Err(err) => {
            state
                .metrics
                .record_request(ROUTE_CLASSIFY, err.status.as_u16());
            err.into_response()
        }
    }
}

struct ParsedClassifyHttpRequest {
    model: String,
    mode: ClassifyMode,
    request: ClassifyRequest,
}

fn parse_classify_http_request(raw_bytes: &[u8]) -> Result<ParsedClassifyHttpRequest, ApiError> {
    let root: serde_json::Value = serde_json::from_slice(raw_bytes).map_err(|err| {
        ApiError::bad_request_with_code(format!("Invalid JSON body: {err}"), "invalid_json")
    })?;
    let obj = root.as_object().ok_or_else(|| {
        ApiError::bad_request_with_code(
            "Request body must be a JSON object with 'model', 'state', and 'questions'",
            "invalid_request",
        )
    })?;

    let model = obj
        .get("model")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            ApiError::bad_request_param(
                "model must be a non-empty string",
                "model",
                "invalid_model",
            )
        })?
        .to_owned();

    let mode = match obj.get("mode") {
        None | Some(serde_json::Value::Null) => ClassifyMode::Separate,
        Some(serde_json::Value::String(s)) if s == "separate" => ClassifyMode::Separate,
        Some(serde_json::Value::String(s)) if s == "isolated" => ClassifyMode::Isolated,
        Some(other) => {
            return Err(ApiError::bad_request_param(
                format!("unsupported mode {other}: expected 'separate' or 'isolated'"),
                "mode",
                "invalid_mode",
            ));
        }
    };

    let request = ClassifyRequest::from_json(&root).map_err(map_classify_tokenizer_error)?;
    for (key, question) in &request.questions {
        let count = question.option_count();
        if count == 0 || count > MAX_OPTIONS {
            return Err(ApiError::bad_request_param(
                format!("question {key:?}: {count} options; 1 to {MAX_OPTIONS} are supported"),
                "questions",
                "invalid_options",
            ));
        }
        if matches!(question, ClassifyQuestion::Score { .. }) && count < 2 {
            return Err(ApiError::bad_request_param(
                format!("question {key:?}: a score needs at least two ordered levels"),
                "questions",
                "invalid_options",
            ));
        }
    }

    Ok(ParsedClassifyHttpRequest {
        model,
        mode,
        request,
    })
}

struct ClassifyRequestGuard {
    state: Arc<AppState>,
    permit: Option<OwnedSemaphorePermit>,
    request_start: Instant,
    recorded: bool,
}

impl ClassifyRequestGuard {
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

impl Drop for ClassifyRequestGuard {
    fn drop(&mut self) {
        if !self.recorded {
            self.recorded = true;
            self.state.metrics.dec_active_requests();
            let _ = self.permit.take();
        }
    }
}

struct ClassifyBatchGuard {
    state: Arc<AppState>,
    request_id: u64,
    cancel_handle: Option<CancelHandle>,
    finished: bool,
}

impl ClassifyBatchGuard {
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
        self.state.backend.unregister_stream(self.request_id);
    }
}

impl Drop for ClassifyBatchGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            drop(self.cancel_handle.take());
            self.state.backend.unregister_stream(self.request_id);
        }
    }
}

struct PackedBatch {
    mode: ClassifyMode,
    tokens: Vec<i32>,
    seq_offsets: Vec<i32>,
    seg_lengths: Vec<i32>,
    markers: Vec<i32>,
    question_offset: usize,
    num_questions: usize,
}

fn build_classify_batches(
    plan: EncodedClassifyPlan,
    max_context_tokens: usize,
) -> Vec<PackedBatch> {
    if plan.total_tokens() <= max_context_tokens {
        let num_questions = plan.markers.len();
        return vec![PackedBatch {
            mode: plan.mode,
            tokens: plan.tokens,
            seq_offsets: plan.seq_offsets,
            seg_lengths: plan.seg_lengths,
            markers: plan.markers,
            question_offset: 0,
            num_questions,
        }];
    }

    let mode = plan.mode;
    let mut batches = Vec::new();
    let mut group: Vec<&EncodedClassifyUnit> = Vec::new();
    let mut group_tokens = 0usize;
    let mut question_offset = 0usize;

    for unit in &plan.units {
        let unit_tokens = unit.input_ids.len();
        if !group.is_empty() && group_tokens + unit_tokens > max_context_tokens {
            let batch = pack_unit_group(mode, &group, question_offset);
            question_offset += batch.num_questions;
            batches.push(batch);
            group.clear();
            group_tokens = 0;
        }
        group.push(unit);
        group_tokens += unit_tokens;
    }

    if !group.is_empty() {
        batches.push(pack_unit_group(mode, &group, question_offset));
    }

    batches
}

fn pack_unit_group(
    mode: ClassifyMode,
    units: &[&EncodedClassifyUnit],
    question_offset: usize,
) -> PackedBatch {
    let total_tokens: usize = units.iter().map(|u| u.input_ids.len()).sum();
    let num_questions: usize = units.iter().map(|u| u.keys.len()).sum();

    let mut tokens = Vec::with_capacity(total_tokens);
    let mut markers = Vec::with_capacity(num_questions);
    let mut seq_offsets = Vec::with_capacity(units.len() + 1);
    let mut seg_lengths = Vec::new();

    seq_offsets.push(0i32);
    let mut token_base = 0i32;
    let mut seg_acc = 0i32;

    for unit in units {
        tokens.extend_from_slice(&unit.input_ids);
        for &local_marker in &unit.marker_offsets {
            markers.push(token_base + local_marker);
        }
        token_base += i32::try_from(unit.input_ids.len()).expect("unit token len fits in i32");

        match mode {
            ClassifyMode::Separate => seq_offsets.push(token_base),
            ClassifyMode::Isolated => {
                seg_lengths.extend_from_slice(&unit.segments);
                seg_acc += i32::try_from(unit.segments.len()).expect("segment count fits in i32");
                seq_offsets.push(seg_acc);
            }
        }
    }

    PackedBatch {
        mode,
        tokens,
        seq_offsets,
        seg_lengths,
        markers,
        question_offset,
        num_questions,
    }
}

pub(crate) struct ClassifyExecutionOutput {
    pub items: Vec<ClassifyResultItemDto>,
    pub prompt_tokens: u32,
}

pub(crate) async fn execute_classify_request(
    state: &Arc<AppState>,
    model: &Arc<LoadedClassifyModel>,
    model_id: &str,
    mode: ClassifyMode,
    classify_req: ClassifyRequest,
    approx_bytes: usize,
    first_request_id: u64,
) -> Result<ClassifyExecutionOutput, ApiError> {
    let max_context = model.max_context_tokens().max(1) as usize;
    let classify_req = Arc::new(classify_req);
    let model_for_pool = Arc::clone(model);
    let req_for_pool = Arc::clone(&classify_req);

    let plan = state
        .tokenizer_pool
        .run(approx_bytes.max(1), false, move |is_cancelled| {
            if is_cancelled() {
                return Err(TokenizerError::Cancelled);
            }
            model_for_pool
                .encoder
                .plan(&req_for_pool, mode, Some(max_context))
        })
        .await
        .map_err(map_classify_tokenizer_error)?;

    let prompt_tokens = u32::try_from(plan.total_tokens())
        .map_err(|_| ApiError::bad_request("prompt token count exceeds u32::MAX"))?;

    let batches = build_classify_batches(plan, max_context);
    let mut decoded: Vec<Option<ClassifyResultItemDto>> = vec![None; classify_req.questions.len()];

    for (batch_idx, batch) in batches.into_iter().enumerate() {
        let batch_req_id = if batch_idx == 0 {
            first_request_id
        } else {
            state.allocate_internal_request_id()
        };
        execute_classify_batch(
            state,
            model,
            model_id,
            batch_req_id,
            batch,
            &classify_req.questions,
            &mut decoded,
        )
        .await?;
    }

    let items = decoded
        .into_iter()
        .map(|slot| slot.ok_or_else(|| ApiError::internal("missing classification result")))
        .collect::<Result<Vec<_>, _>>()?;

    Ok(ClassifyExecutionOutput {
        items,
        prompt_tokens,
    })
}

async fn handle_classify(
    state: Arc<AppState>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, ApiError> {
    let request_start = Instant::now();
    let raw_bytes = body.map_err(map_body_or_json_rejection)?;
    let approx_bytes = raw_bytes.len().max(1);

    // 1. Validate request DTO and look up classify model before admission or GPU work.
    let parsed = parse_classify_http_request(&raw_bytes)?;
    let model = state
        .backend
        .get_classify_model(&parsed.model)
        .map_err(|err| match err {
            ModelLookupError::NotFound => {
                ApiError::not_found(format!("Model '{}' not found", parsed.model))
            }
            ModelLookupError::UnsupportedCapability => ApiError::bad_request_param(
                format!("Model '{}' does not support /v1/classify", parsed.model),
                "model",
                "unsupported_model_capability",
            ),
        })?;

    // 2. Admission permit on isolated P0-System1 semaphore (immediate 503 when full).
    let permit = state
        .admission_p0_system1
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::capacity_exceeded("Server concurrency capacity exceeded"))?;
    let req_guard = ClassifyRequestGuard::new(Arc::clone(&state), permit, request_start);

    let question_keys: Vec<String> = parsed
        .request
        .questions
        .iter()
        .map(|(k, _)| k.clone())
        .collect();
    let num_questions = u32::try_from(question_keys.len())
        .map_err(|_| ApiError::bad_request("question count exceeds u32::MAX"))?;
    let (first_request_id, external_id) = state.allocate_classify_id();

    let output = execute_classify_request(
        &state,
        &model,
        &parsed.model,
        parsed.mode,
        parsed.request,
        approx_bytes,
        first_request_id,
    )
    .await?;

    let mut results = serde_json::Map::with_capacity(question_keys.len());
    for (key, item) in question_keys.into_iter().zip(output.items) {
        let value = serde_json::to_value(item)
            .map_err(|err| ApiError::internal(format!("failed to serialize result: {err}")))?;
        results.insert(key, value);
    }

    req_guard.finish();
    state.metrics.record_request(ROUTE_CLASSIFY, 200);

    let response = ClassifyResponse {
        id: external_id.clone(),
        model: parsed.model,
        mode: parsed.mode,
        results,
        usage: ClassifyUsageDto {
            prompt_tokens: output.prompt_tokens,
            questions: num_questions,
        },
    };
    let mut http_resp = (StatusCode::OK, Json(response)).into_response();
    if let Ok(val) = HeaderValue::from_str(&external_id) {
        http_resp
            .headers_mut()
            .insert(HEADER_X_REQUEST_ID.clone(), val);
    }
    Ok(http_resp)
}

async fn execute_classify_batch(
    state: &Arc<AppState>,
    model: &LoadedClassifyModel,
    model_id: &str,
    request_id: u64,
    batch: PackedBatch,
    questions: &[(String, ClassifyQuestion)],
    decoded: &mut [Option<ClassifyResultItemDto>],
) -> Result<(), ApiError> {
    let submit_params = ClassifySubmitParams {
        request_id,
        model_id: model_id.to_owned(),
        mode: batch.mode.to_ffi(),
        tokens: batch.tokens,
        seq_offsets: batch.seq_offsets,
        seg_lengths: batch.seg_lengths,
        markers: batch.markers,
    };

    let (mut rx, cancel_handle) = state.backend.register_and_submit_classify(submit_params)?;
    let mut guard = ClassifyBatchGuard::new(Arc::clone(state), request_id, cancel_handle);

    let temperature = model.encoder.temperature();
    let mut received_count = 0usize;
    let mut saw_terminal = false;

    while let Some(item) = rx.recv().await {
        let ev = item.event;
        let is_finished = (ev.flags & sys::WARP_EVENT_FLAG_FINISHED) != 0;
        if is_finished {
            guard.mark_finished();
        }

        if is_classify_error_event(&ev, is_finished) {
            return Err(classify_event_to_api_error(&ev));
        }

        if ev.event_kind == sys::WARP_EVENT_CLASSIFY as u8 {
            decode_classify_event(
                &item,
                batch.question_offset,
                batch.num_questions,
                questions,
                temperature,
                decoded,
            )?;
            received_count += 1;

            // Drop `item` at end of loop iteration so `OutputSlabGuard` returns to the pool immediately.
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

    if !saw_terminal || received_count != batch.num_questions {
        return Err(ApiError::internal(format!(
            "classification terminated unexpectedly (received {received_count}/{} questions)",
            batch.num_questions
        )));
    }

    Ok(())
}

fn decode_classify_event(
    item: &ReceivedEvent,
    question_offset: usize,
    num_questions: usize,
    questions: &[(String, ClassifyQuestion)],
    temperature: f64,
    decoded: &mut [Option<ClassifyResultItemDto>],
) -> Result<(), ApiError> {
    let ev = item.event;
    if ev.status != sys::WARP_OK as u32 {
        return Err(classify_event_to_api_error(&ev));
    }
    let local_idx = ev.step_index as usize;
    if local_idx >= num_questions {
        return Err(ApiError::internal(format!(
            "classify event step_index {local_idx} out of bounds (expected < {num_questions})"
        )));
    }
    let global_idx = question_offset + local_idx;
    if decoded[global_idx].is_some() {
        return Err(ApiError::internal(format!(
            "duplicate classify event for step_index {local_idx}"
        )));
    }

    let logits = item.as_classify_logits().map_err(map_warp_error)?;
    let question = &questions[global_idx].1;
    if ev.aux_u32 != 0 {
        let aux_classes = ev.aux_u32 as usize;
        let expected_opts = question.option_count();
        if aux_classes != logits.len() || aux_classes < expected_opts {
            return Err(ApiError::internal(format!(
                "classify event class count mismatch (aux_u32={aux_classes}, logits={}, options={expected_opts})",
                logits.len()
            )));
        }
    }
    let dto = decode_question_dto(question, logits, temperature)
        .map_err(|err| ApiError::internal(format!("failed to decode classify logits: {err}")))?;
    decoded[global_idx] = Some(dto);
    Ok(())
}

fn decode_question_dto(
    question: &ClassifyQuestion,
    logits: &[f32],
    temperature: f64,
) -> Result<ClassifyResultItemDto, TokenizerError> {
    match question {
        ClassifyQuestion::Choice { criteria, .. } => {
            let keys: Vec<String> = criteria.iter().map(|(k, _)| k.clone()).collect();
            let ans = decode_choice(&keys, logits, temperature)?;
            let mut probabilities = serde_json::Map::with_capacity(ans.probabilities.len());
            for (k, p) in ans.probabilities {
                let num = serde_json::Number::from_f64(p).ok_or_else(|| {
                    TokenizerError::BadRequest("non-finite probability value".into())
                })?;
                probabilities.insert(k, serde_json::Value::Number(num));
            }
            Ok(ClassifyResultItemDto::Choice {
                choice: ans.choice,
                probabilities,
                confidence: ans.confidence,
            })
        }
        ClassifyQuestion::Score { criteria, .. } => {
            let ans = decode_score(criteria, logits, temperature)?;
            let probabilities = ans.probabilities.into_iter().map(|(_, p)| p).collect();
            let legend = ans.legend.into_iter().map(|(_, desc)| desc).collect();
            Ok(ClassifyResultItemDto::Score {
                score: ans.score,
                probabilities,
                legend,
                confidence: ans.confidence,
            })
        }
        ClassifyQuestion::Noul { .. } => {
            let probs = calibrated_softmax(logits, 2, temperature)?;
            let margin = f64::from(logits[1]) - f64::from(logits[0]);
            Ok(ClassifyResultItemDto::Noul {
                noul: probs[1],
                margin,
                probabilities: NoulProbabilitiesDto {
                    false_prob: probs[0],
                    true_prob: probs[1],
                },
            })
        }
    }
}

fn is_classify_error_event(ev: &EventFields, is_finished: bool) -> bool {
    let is_error_finish = ev.finish_reason == sys::WARP_FINISH_ERROR as u8
        || ev.finish_reason == sys::WARP_FINISH_CANCELLED as u8;
    ev.event_kind == sys::WARP_EVENT_ERROR as u8
        || (ev.event_kind == sys::WARP_EVENT_COMPLETE as u8 && is_error_finish)
        || (is_finished && is_error_finish)
}

fn classify_event_to_api_error(ev: &EventFields) -> ApiError {
    if ev.status != sys::WARP_OK as u32 {
        let status = sys::warp_status_t::from_u32(ev.status).unwrap_or(sys::WARP_ERR_INTERNAL);
        return map_warp_error(warp_ffi::WarpError::from_status(status));
    }
    if ev.finish_reason == sys::WARP_FINISH_CANCELLED as u8 {
        return map_warp_error(warp_ffi::WarpError::from_status(sys::WARP_ERR_CANCELLED));
    }
    ApiError::internal("classification terminated with engine error")
}

fn map_classify_tokenizer_error(err: TokenizerError) -> ApiError {
    match err {
        TokenizerError::BadRequest(msg) => ApiError::bad_request_with_code(msg, "invalid_request"),
        TokenizerError::Tokenize(msg) => ApiError::bad_request_with_code(msg, "tokenization_error"),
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
