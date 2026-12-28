use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::extract::rejection::BytesRejection;
use axum::response::{IntoResponse, Response};
use http::{HeaderName, HeaderValue, StatusCode};
use warp_security::{ApiError, map_body_or_json_rejection};
use warp_tokenizer::gemma4::EMBED_VALID_DIMENSIONS;
use warp_tokenizer::qwen35::{ClassifyMode, ClassifyQuestion, ClassifyRequest, NoulCriteria};

use crate::dto::{
    ClassifyResultItemDto, RerankDocumentDto, RerankRequest, RerankResponse, RerankResultDto,
    RerankUsageDto,
};
use crate::routes::classify::execute_classify_request;
use crate::routes::embeddings::{embed_text_inputs, validate_embed_dimensions};
use crate::state::{AppState, LoadedClassifyModel, LoadedEmbedModel, ModelLookupError};

const ROUTE_RERANK: &str = "/v1/rerank";
const DEFAULT_RERANK_DENSE_DIM: u32 = 256;
const AUTO_HYBRID_DOC_THRESHOLD: usize = 8;
const HYBRID_DEFAULT_OVERFETCH_FACTOR: usize = 3;
const RERANK_QUERY_TASK_PROMPT: &str = "Reranking";
const RERANK_DOCUMENT_TASK_PROMPT: &str = "Document";
static HEADER_X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestedRerankMode {
    Auto,
    Dense,
    CrossEncoder,
    Hybrid,
}

enum ResolvedRerankPlan {
    Dense {
        embed: Arc<LoadedEmbedModel>,
        dimensions: u32,
    },
    CrossEncoder {
        classify: Arc<LoadedClassifyModel>,
    },
    Hybrid {
        embed: Arc<LoadedEmbedModel>,
        classify: Arc<LoadedClassifyModel>,
        dimensions: u32,
        pre_filter_k: usize,
    },
}

struct RerankActiveGuard {
    state: Arc<AppState>,
    request_start: Instant,
    recorded: bool,
}

impl RerankActiveGuard {
    fn new(state: Arc<AppState>, request_start: Instant) -> Self {
        state.metrics.inc_active_requests();
        Self {
            state,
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
    }
}

impl Drop for RerankActiveGuard {
    fn drop(&mut self) {
        if !self.recorded {
            self.recorded = true;
            self.state.metrics.dec_active_requests();
        }
    }
}

pub async fn rerank(
    State(state): State<Arc<AppState>>,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    match handle_rerank(state.clone(), body).await {
        Ok(resp) => resp,
        Err(err) => {
            state
                .metrics
                .record_request(ROUTE_RERANK, err.status.as_u16());
            err.into_response()
        }
    }
}

fn parse_rerank_mode(raw: Option<&str>) -> Result<RequestedRerankMode, ApiError> {
    match raw {
        None | Some("auto") => Ok(RequestedRerankMode::Auto),
        Some("dense") => Ok(RequestedRerankMode::Dense),
        Some("cross_encoder") => Ok(RequestedRerankMode::CrossEncoder),
        Some("hybrid") => Ok(RequestedRerankMode::Hybrid),
        Some(other) => Err(ApiError::bad_request_param(
            format!(
                "unsupported rerank mode '{other}': expected 'auto', 'dense', 'cross_encoder', or 'hybrid'"
            ),
            "mode",
            "invalid_mode",
        )),
    }
}

fn resolve_rerank_plan(
    state: &AppState,
    req: &RerankRequest,
    requested_mode: RequestedRerankMode,
    top_n: usize,
    doc_count: usize,
) -> Result<ResolvedRerankPlan, ApiError> {
    let embed_lookup = state.backend.get_embed_model(&req.model);
    let classify_lookup = state.backend.get_classify_model(&req.model);

    if matches!(embed_lookup, Err(ModelLookupError::NotFound))
        && matches!(classify_lookup, Err(ModelLookupError::NotFound))
    {
        return Err(ApiError::not_found(format!(
            "Model '{}' not found",
            req.model
        )));
    }

    let primary_embed = embed_lookup.ok();
    let primary_classify = classify_lookup.ok();

    let explicit_classify = match req.cross_encoder_model.as_deref() {
        Some(id) if !id.trim().is_empty() => Some(state.backend.get_classify_model(id).map_err(
            |err| match err {
                ModelLookupError::NotFound => {
                    ApiError::not_found(format!("Cross-encoder model '{id}' not found"))
                }
                ModelLookupError::UnsupportedCapability => ApiError::bad_request_param(
                    format!("Model '{id}' does not support cross-encoder reranking"),
                    "cross_encoder_model",
                    "unsupported_model_capability",
                ),
            },
        )?),
        Some(_) => {
            return Err(ApiError::bad_request_param(
                "cross_encoder_model must not be empty",
                "cross_encoder_model",
                "invalid_model",
            ));
        }
        None => None,
    };

    let explicit_embed = match req.embed_model.as_deref() {
        Some(id) if !id.trim().is_empty() => {
            Some(state.backend.get_embed_model(id).map_err(|err| match err {
                ModelLookupError::NotFound => {
                    ApiError::not_found(format!("Embedding model '{id}' not found"))
                }
                ModelLookupError::UnsupportedCapability => ApiError::bad_request_param(
                    format!("Model '{id}' does not support dense embeddings"),
                    "embed_model",
                    "unsupported_model_capability",
                ),
            })?)
        }
        Some(_) => {
            return Err(ApiError::bad_request_param(
                "embed_model must not be empty",
                "embed_model",
                "invalid_model",
            ));
        }
        None => None,
    };

    let default_dense_dim = |embed: &LoadedEmbedModel| -> Result<u32, ApiError> {
        let dim = req
            .dimensions
            .unwrap_or_else(|| DEFAULT_RERANK_DENSE_DIM.min(embed.embedding_dim));
        validate_embed_dimensions(Some(dim), embed.embedding_dim)
    };

    let resolve_pre_filter_k = || -> usize {
        req.pre_filter_k
            .unwrap_or_else(|| top_n.saturating_mul(HYBRID_DEFAULT_OVERFETCH_FACTOR))
            .clamp(top_n, doc_count)
    };

    match requested_mode {
        RequestedRerankMode::Dense => {
            let embed = primary_embed.or(explicit_embed).ok_or_else(|| {
                if state.backend.find_default_embed_model().is_none() {
                    ApiError::not_found("dense rerank requires a loaded embedding model")
                } else {
                    ApiError::bad_request_param(
                        format!("Model '{}' does not support dense reranking", req.model),
                        "model",
                        "unsupported_model_capability",
                    )
                }
            })?;
            let dimensions = default_dense_dim(&embed)?;
            Ok(ResolvedRerankPlan::Dense { embed, dimensions })
        }
        RequestedRerankMode::CrossEncoder => {
            if let Some(d) = req.dimensions
                && !EMBED_VALID_DIMENSIONS.contains(&d)
            {
                return Err(ApiError::bad_request_param(
                    format!(
                        "invalid dimensions {d}: expected one of {:?}",
                        EMBED_VALID_DIMENSIONS
                    ),
                    "dimensions",
                    "invalid_dimensions",
                ));
            }
            let classify = primary_classify.or(explicit_classify).ok_or_else(|| {
                if state.backend.find_default_classify_model().is_none() {
                    ApiError::not_found(
                        "cross_encoder rerank requires a loaded classify/cross-encoder model",
                    )
                } else {
                    ApiError::bad_request_param(
                        format!(
                            "Model '{}' does not support cross_encoder reranking",
                            req.model
                        ),
                        "model",
                        "unsupported_model_capability",
                    )
                }
            })?;
            Ok(ResolvedRerankPlan::CrossEncoder { classify })
        }
        RequestedRerankMode::Hybrid => {
            let embed = primary_embed
                .or(explicit_embed)
                .or_else(|| state.backend.find_default_embed_model())
                .ok_or_else(|| {
                    ApiError::not_found("hybrid rerank requires a loaded embedding model")
                })?;
            let classify = primary_classify
                .or(explicit_classify)
                .or_else(|| state.backend.find_default_classify_model())
                .ok_or_else(|| {
                    ApiError::not_found(
                        "hybrid rerank requires a loaded classify/cross-encoder model",
                    )
                })?;
            let dimensions = default_dense_dim(&embed)?;
            Ok(ResolvedRerankPlan::Hybrid {
                embed,
                classify,
                dimensions,
                pre_filter_k: resolve_pre_filter_k(),
            })
        }
        RequestedRerankMode::Auto => {
            if let Some(classify) = primary_classify {
                if let Some(d) = req.dimensions
                    && !EMBED_VALID_DIMENSIONS.contains(&d)
                {
                    return Err(ApiError::bad_request_param(
                        format!(
                            "invalid dimensions {d}: expected one of {:?}",
                            EMBED_VALID_DIMENSIONS
                        ),
                        "dimensions",
                        "invalid_dimensions",
                    ));
                }
                return Ok(ResolvedRerankPlan::CrossEncoder { classify });
            }
            let embed = primary_embed.ok_or_else(|| {
                ApiError::bad_request_param(
                    format!("Model '{}' does not support /v1/rerank", req.model),
                    "model",
                    "unsupported_model_capability",
                )
            })?;
            let dimensions = default_dense_dim(&embed)?;
            let co_classify =
                explicit_classify.or_else(|| state.backend.find_default_classify_model());
            if let Some(classify) = co_classify
                && doc_count > AUTO_HYBRID_DOC_THRESHOLD
            {
                return Ok(ResolvedRerankPlan::Hybrid {
                    embed,
                    classify,
                    dimensions,
                    pre_filter_k: resolve_pre_filter_k(),
                });
            }
            Ok(ResolvedRerankPlan::Dense { embed, dimensions })
        }
    }
}

async fn handle_rerank(
    state: Arc<AppState>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Response, ApiError> {
    let request_start = Instant::now();
    let raw_bytes = body.map_err(map_body_or_json_rejection)?;
    let req: RerankRequest = serde_json::from_slice(&raw_bytes).map_err(|err| {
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
    if req.query.trim().is_empty() {
        return Err(ApiError::bad_request_param(
            "query must not be empty",
            "query",
            "empty_query",
        ));
    }
    if req.documents.is_empty() {
        return Err(ApiError::bad_request_param(
            "documents must not be empty",
            "documents",
            "empty_documents",
        ));
    }
    if req.top_n == Some(0) {
        return Err(ApiError::bad_request_param(
            "top_n must be >= 1",
            "top_n",
            "invalid_value",
        ));
    }
    if req.pre_filter_k == Some(0) {
        return Err(ApiError::bad_request_param(
            "pre_filter_k must be >= 1",
            "pre_filter_k",
            "invalid_value",
        ));
    }

    let doc_count = req.documents.len();
    let top_n = req.top_n.unwrap_or(doc_count).clamp(1, doc_count);
    let return_documents = req.return_documents.unwrap_or(false);
    let requested_mode = parse_rerank_mode(req.mode.as_deref())?;
    let plan = resolve_rerank_plan(&state, &req, requested_mode, top_n, doc_count)?;

    let active_guard = RerankActiveGuard::new(Arc::clone(&state), request_start);
    let (first_req_id, external_id) = state.allocate_rerank_id();

    let docs: Vec<String> = req
        .documents
        .into_iter()
        .map(crate::dto::RerankDocumentInput::into_text)
        .collect();

    let (mode_str, scored, total_tokens) = match plan {
        ResolvedRerankPlan::Dense { embed, dimensions } => {
            let _permit_b = state
                .admission_pipe_b
                .clone()
                .try_acquire_owned()
                .map_err(|_| ApiError::capacity_exceeded("Server concurrency capacity exceeded"))?;
            let (mut ranked, tokens) =
                run_dense_stage(&state, &embed, &req.query, &docs, dimensions).await?;
            ranked.truncate(top_n);
            let results = ranked
                .into_iter()
                .map(|(index, score)| RerankResultDto {
                    index,
                    relevance_score: score,
                    raw_margin: None,
                    document: return_documents.then(|| RerankDocumentDto {
                        text: docs[index].clone(),
                    }),
                })
                .collect();
            ("dense", results, tokens)
        }
        ResolvedRerankPlan::CrossEncoder { classify } => {
            let _permit_p0 = state
                .admission_p0_system1
                .clone()
                .try_acquire_owned()
                .map_err(|_| ApiError::capacity_exceeded("Server concurrency capacity exceeded"))?;
            let indices: Vec<usize> = (0..doc_count).collect();
            let (mut ranked, tokens) = run_cross_encoder_stage(
                &state,
                &classify,
                &req.query,
                &docs,
                &indices,
                first_req_id,
            )
            .await?;
            ranked.truncate(top_n);
            let results = ranked
                .into_iter()
                .map(|item| RerankResultDto {
                    index: item.index,
                    relevance_score: item.relevance_score,
                    raw_margin: Some(item.raw_margin),
                    document: return_documents.then(|| RerankDocumentDto {
                        text: docs[item.index].clone(),
                    }),
                })
                .collect();
            ("cross_encoder", results, tokens)
        }
        ResolvedRerankPlan::Hybrid {
            embed,
            classify,
            dimensions,
            pre_filter_k,
        } => {
            // Stage 1: Dense retrieval on Pipeline B (isolated admission_pipe_b permit).
            let (stage1_ranked, stage1_tokens) = {
                let _permit_b =
                    state
                        .admission_pipe_b
                        .clone()
                        .try_acquire_owned()
                        .map_err(|_| {
                            ApiError::capacity_exceeded("Server concurrency capacity exceeded")
                        })?;
                run_dense_stage(&state, &embed, &req.query, &docs, dimensions).await?
            };
            let candidate_indices: Vec<usize> = stage1_ranked
                .into_iter()
                .take(pre_filter_k)
                .map(|(idx, _)| idx)
                .collect();

            // Stage 2: Cross-encoder on Pipeline A (isolated admission_p0_system1 permit).
            let (mut stage2_ranked, stage2_tokens) = {
                let _permit_p0 = state
                    .admission_p0_system1
                    .clone()
                    .try_acquire_owned()
                    .map_err(|_| {
                        ApiError::capacity_exceeded("Server concurrency capacity exceeded")
                    })?;
                run_cross_encoder_stage(
                    &state,
                    &classify,
                    &req.query,
                    &docs,
                    &candidate_indices,
                    first_req_id,
                )
                .await?
            };
            stage2_ranked.truncate(top_n);
            let results = stage2_ranked
                .into_iter()
                .map(|item| RerankResultDto {
                    index: item.index,
                    relevance_score: item.relevance_score,
                    raw_margin: Some(item.raw_margin),
                    document: return_documents.then(|| RerankDocumentDto {
                        text: docs[item.index].clone(),
                    }),
                })
                .collect();
            (
                "hybrid",
                results,
                stage1_tokens.saturating_add(stage2_tokens),
            )
        }
    };

    active_guard.finish();
    state.metrics.record_request(ROUTE_RERANK, 200);

    let response = RerankResponse {
        id: external_id.clone(),
        model: req.model,
        mode: mode_str,
        results: scored,
        usage: RerankUsageDto { total_tokens },
    };
    let mut http_resp = (StatusCode::OK, Json(response)).into_response();
    if let Ok(val) = HeaderValue::from_str(&external_id) {
        http_resp
            .headers_mut()
            .insert(HEADER_X_REQUEST_ID.clone(), val);
    }
    Ok(http_resp)
}

async fn run_dense_stage(
    state: &Arc<AppState>,
    embed: &Arc<LoadedEmbedModel>,
    query: &str,
    docs: &[String],
    dimensions: u32,
) -> Result<(Vec<(usize, f64)>, u32), ApiError> {
    let mut inputs = Vec::with_capacity(1 + docs.len());
    inputs.push((query.to_owned(), Some(RERANK_QUERY_TASK_PROMPT.to_owned())));
    for doc in docs {
        inputs.push((doc.clone(), Some(RERANK_DOCUMENT_TASK_PROMPT.to_owned())));
    }

    let output = embed_text_inputs(state, embed, &embed.model_id, inputs, dimensions).await?;
    if output.embeddings.len() != 1 + docs.len() {
        return Err(ApiError::internal(format!(
            "dense rerank expected {} embeddings, got {}",
            1 + docs.len(),
            output.embeddings.len()
        )));
    }

    let query_vec = &output.embeddings[0];
    let mut scored: Vec<(usize, f64)> = output.embeddings[1..]
        .iter()
        .enumerate()
        .map(|(idx, doc_vec)| (idx, cosine_similarity(query_vec, doc_vec)))
        .collect();

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Ok((scored, output.total_tokens))
}

struct CrossEncoderScore {
    index: usize,
    relevance_score: f64,
    raw_margin: f64,
}

async fn run_cross_encoder_stage(
    state: &Arc<AppState>,
    classify: &Arc<LoadedClassifyModel>,
    query: &str,
    docs: &[String],
    candidate_indices: &[usize],
    first_req_id: u64,
) -> Result<(Vec<CrossEncoderScore>, u32), ApiError> {
    let mut questions = Vec::with_capacity(candidate_indices.len());
    let mut approx_bytes = query.len() + 64;

    for (pos, &doc_idx) in candidate_indices.iter().enumerate() {
        let doc_text = &docs[doc_idx];
        approx_bytes = approx_bytes.saturating_add(doc_text.len() + 128);
        questions.push((
            format!("d{pos}"),
            ClassifyQuestion::Noul {
                criteria: NoulCriteria {
                    false_desc: Some(serde_json::Value::String(
                        "The document is not relevant to the query.".to_owned(),
                    )),
                    true_desc: Some(serde_json::Value::String(
                        "The document is relevant to the query.".to_owned(),
                    )),
                },
                instructions: Some(serde_json::Value::String(format!(
                    "Determine whether the following document is relevant to the query.\n\nDocument:\n{doc_text}"
                ))),
            },
        ));
    }

    let classify_req = ClassifyRequest {
        state: serde_json::Value::String(format!("Query:\n{query}")),
        questions,
    };

    let output = execute_classify_request(
        state,
        classify,
        &classify.model_id,
        ClassifyMode::Isolated,
        classify_req,
        approx_bytes,
        first_req_id,
    )
    .await?;

    if output.items.len() != candidate_indices.len() {
        return Err(ApiError::internal(format!(
            "cross-encoder returned {} items for {} candidates",
            output.items.len(),
            candidate_indices.len()
        )));
    }

    let mut scored = Vec::with_capacity(candidate_indices.len());
    for (&doc_idx, item) in candidate_indices.iter().zip(output.items) {
        let ClassifyResultItemDto::Noul { noul, margin, .. } = item else {
            return Err(ApiError::internal(
                "cross-encoder received non-noul classify result",
            ));
        };
        scored.push(CrossEncoderScore {
            index: doc_idx,
            relevance_score: noul,
            raw_margin: margin,
        });
    }

    // Sort strictly by non-saturating `raw_margin = logit(true) - logit(false)` descending
    // so tie-breaking never collapses when calibrated P(true) saturates near 1.0.
    scored.sort_by(|a, b| {
        b.raw_margin
            .total_cmp(&a.raw_margin)
            .then_with(|| a.index.cmp(&b.index))
    });

    Ok((scored, output.prompt_tokens))
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom > 0.0 && denom.is_finite() {
        dot / denom
    } else {
        0.0
    }
}
