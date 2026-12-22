use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{Path, State};
use axum::response::{IntoResponse, Response};
use http::{HeaderValue, StatusCode, header};
use warp_security::{ApiError, map_body_or_json_rejection};

use crate::dto::{AnswerNowResponse, HealthResponse, ModelObject, ModelsListResponse};
use crate::metrics::PROMETHEUS_CONTENT_TYPE;
use crate::state::AppState;

fn is_valid_empty_json_object_or_blank(bytes: &[u8]) -> bool {
    let trimmed = bytes.trim_ascii();
    if trimmed.is_empty() {
        return true;
    }
    trimmed
        .strip_prefix(b"{")
        .and_then(|rest| rest.strip_suffix(b"}"))
        .is_some_and(|inner| inner.trim_ascii().is_empty())
}

pub async fn health(State(state): State<Arc<AppState>>) -> Response {
    state.metrics.record_request("/health", 200);
    (StatusCode::OK, Json(HealthResponse { status: "ok" })).into_response()
}

pub async fn list_models(State(state): State<Arc<AppState>>) -> Response {
    match state.backend.models_query() {
        Ok(entries) => {
            let data = entries
                .into_iter()
                .map(|m| ModelObject {
                    id: m.model_id,
                    object: "model",
                    created: state.started_at_unix,
                    owned_by: "warp",
                })
                .collect();
            state.metrics.record_request("/v1/models", 200);
            (
                StatusCode::OK,
                Json(ModelsListResponse {
                    object: "list",
                    data,
                }),
            )
                .into_response()
        }
        Err(err) => {
            state
                .metrics
                .record_request("/v1/models", err.status.as_u16());
            err.into_response()
        }
    }
}

pub async fn answer_now(
    State(state): State<Arc<AppState>>,
    Path(external_id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    match body {
        Ok(bytes) => {
            if !is_valid_empty_json_object_or_blank(&bytes) {
                let err = ApiError::bad_request_with_code(
                    "Invalid JSON body for answer-now",
                    "invalid_json",
                );
                state
                    .metrics
                    .record_request("/v1/requests/{id}/answer-now", err.status.as_u16());
                return err.into_response();
            }
        }
        Err(rejection) => {
            let err = map_body_or_json_rejection(rejection);
            state
                .metrics
                .record_request("/v1/requests/{id}/answer-now", err.status.as_u16());
            return err.into_response();
        }
    }

    let req_id = {
        let map = state
            .active_requests
            .read()
            .expect("active_requests lock poisoned");
        map.get(&external_id).copied()
    };

    let Some(req_id) = req_id else {
        let err = ApiError::not_found(format!("Request '{external_id}' not found"));
        state
            .metrics
            .record_request("/v1/requests/{id}/answer-now", err.status.as_u16());
        return err.into_response();
    };

    match state.backend.answer_now(req_id) {
        Ok(()) => {
            state
                .metrics
                .record_request("/v1/requests/{id}/answer-now", 200);
            (
                StatusCode::OK,
                Json(AnswerNowResponse {
                    id: external_id,
                    status: "accepted",
                }),
            )
                .into_response()
        }
        Err(err) => {
            state
                .metrics
                .record_request("/v1/requests/{id}/answer-now", err.status.as_u16());
            err.into_response()
        }
    }
}

pub async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    let engine_metrics = match state.backend.engine_metrics() {
        Ok(m) => m,
        Err(err) => {
            state
                .metrics
                .record_request("/metrics", err.status.as_u16());
            return err.into_response();
        }
    };
    let models = match state.backend.models_query() {
        Ok(m) => m,
        Err(err) => {
            state
                .metrics
                .record_request("/metrics", err.status.as_u16());
            return err.into_response();
        }
    };

    let rendered = state.metrics.render(&engine_metrics, &models);
    state.metrics.record_request("/metrics", 200);
    (
        StatusCode::OK,
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static(PROMETHEUS_CONTENT_TYPE),
            ),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        rendered,
    )
        .into_response()
}

pub async fn not_found() -> Response {
    ApiError::not_found("Endpoint not found").into_response()
}
