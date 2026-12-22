use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::body::Body;
use axum::extract::rejection::{BytesRejection, FailedToBufferBody, JsonRejection};
use axum::extract::{DefaultBodyLimit, Request};
use axum::response::{IntoResponse, Response};
use http::{HeaderMap, Method, StatusCode, header};
use http_body_util::{LengthLimitError, Limited};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tower::{Layer, Service};

use crate::config::SecurityConfig;
use crate::error::ApiError;

#[derive(Debug, Clone)]
pub struct SecurityLayer {
    config: Arc<SecurityConfig>,
}

#[must_use]
pub fn security_layer(cfg: Arc<SecurityConfig>) -> SecurityLayer {
    SecurityLayer { config: cfg }
}

impl<S> Layer<S> for SecurityLayer {
    type Service = SecurityService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        SecurityService {
            inner,
            config: Arc::clone(&self.config),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SecurityService<S> {
    inner: S,
    config: Arc<SecurityConfig>,
}

impl<S> Service<Request> for SecurityService<S>
where
    S: Service<Request, Response = Response> + Send + 'static,
    S::Error: Send + 'static,
    S::Future: Send + 'static,
{
    type Response = Response;
    type Error = S::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, req: Request) -> Self::Future {
        match enforce_request_security(&self.config, req) {
            Ok(secured_req) => Box::pin(self.inner.call(secured_req)),
            Err(err) => Box::pin(std::future::ready(Ok(err.into_response()))),
        }
    }
}

fn enforce_request_security(cfg: &SecurityConfig, mut req: Request) -> Result<Request, ApiError> {
    check_fetch_metadata_and_origin(req.headers())?;

    if cfg.is_loopback() {
        check_loopback_host(req.headers())?;
    }

    if let Some(expected_sha256) = &cfg.api_key_sha256 {
        check_api_key(
            cfg.is_loopback(),
            req.method(),
            req.uri().path(),
            req.headers(),
            expected_sha256,
        )?;
    }

    check_content_type(req.method(), req.headers())?;
    check_content_length(req.headers(), cfg.max_body_bytes)?;

    // Disable Axum's 2 MiB default extractor limit and enforce `cfg.max_body_bytes`
    // uniformly for both extractors and streaming body readers via `Limited`.
    DefaultBodyLimit::disable().apply(&mut req);
    let max_body_bytes = cfg.max_body_bytes;
    Ok(req.map(|body| Body::new(Limited::new(body, max_body_bytes))))
}

fn check_fetch_metadata_and_origin(headers: &HeaderMap) -> Result<(), ApiError> {
    for value in headers.get_all("sec-fetch-site") {
        let Ok(raw) = value.to_str() else {
            return Err(ApiError::forbidden(
                "Malformed Sec-Fetch-Site header",
                "cross_site_forbidden",
            ));
        };
        if raw
            .split(',')
            .any(|part| part.trim().eq_ignore_ascii_case("cross-site"))
        {
            return Err(ApiError::forbidden(
                "Cross-site requests are forbidden",
                "cross_site_forbidden",
            ));
        }
    }

    for value in headers.get_all(header::ORIGIN) {
        let Ok(raw) = value.to_str() else {
            return Err(ApiError::forbidden(
                "Malformed Origin header",
                "origin_forbidden",
            ));
        };
        let is_forbidden = raw
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|s| !s.is_empty())
            .any(|token| {
                token.eq_ignore_ascii_case("null")
                    || token
                        .get(..7)
                        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("file://"))
            });
        if is_forbidden {
            return Err(ApiError::forbidden(
                "Origin is forbidden",
                "origin_forbidden",
            ));
        }
    }

    Ok(())
}

fn check_loopback_host(headers: &HeaderMap) -> Result<(), ApiError> {
    let mut values = headers.get_all(header::HOST).iter();
    let Some(host_value) = values.next() else {
        return Err(ApiError::forbidden("Missing Host header", "invalid_host"));
    };
    if values.next().is_some() {
        return Err(ApiError::forbidden("Duplicate Host header", "invalid_host"));
    }
    let Ok(host_raw) = host_value.to_str() else {
        return Err(ApiError::forbidden("Malformed Host header", "invalid_host"));
    };
    if !is_allowed_loopback_host(host_raw) {
        return Err(ApiError::forbidden(
            "Host header is not an allowed loopback address",
            "invalid_host",
        ));
    }
    Ok(())
}

fn is_allowed_loopback_host(raw: &str) -> bool {
    if raw.is_empty() {
        return false;
    }

    if let Some(after_open) = raw.strip_prefix('[') {
        let Some((addr, remainder)) = after_open.split_once(']') else {
            return false;
        };
        if addr != "::1" {
            return false;
        }
        return match remainder {
            "" => true,
            _ => remainder.strip_prefix(':').is_some_and(is_valid_port),
        };
    }

    let (hostname, port) = match raw.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (raw, None),
    };

    if let Some(port_str) = port
        && !is_valid_port(port_str)
    {
        return false;
    }

    hostname.eq_ignore_ascii_case("localhost")
        || hostname.eq_ignore_ascii_case("localhost.")
        || hostname == "127.0.0.1"
}

fn is_valid_port(port_str: &str) -> bool {
    !port_str.is_empty()
        && !port_str.starts_with('0')
        && port_str.bytes().all(|b| b.is_ascii_digit())
        && port_str.parse::<u16>().is_ok()
}

fn check_api_key(
    is_loopback: bool,
    method: &Method,
    path: &str,
    headers: &HeaderMap,
    expected_sha256: &[u8; 32],
) -> Result<(), ApiError> {
    if *method == Method::GET && (path == "/health" || (path == "/metrics" && is_loopback)) {
        return Ok(());
    }

    let Some(token) = extract_bearer_token(headers) else {
        return Err(ApiError::unauthorized(
            "Missing or invalid Authorization header",
        ));
    };

    let presented_sha256: [u8; 32] = Sha256::digest(token.as_bytes()).into();
    if !bool::from(presented_sha256.ct_eq(expected_sha256)) {
        return Err(ApiError::unauthorized("Invalid API key"));
    }

    Ok(())
}

fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
    let mut values = headers.get_all(header::AUTHORIZATION).iter();
    let value = values.next()?;
    if values.next().is_some() {
        return None;
    }
    let raw = value.to_str().ok()?;
    let (scheme, token) = raw.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() {
        return None;
    }
    Some(token)
}

fn check_content_type(method: &Method, headers: &HeaderMap) -> Result<(), ApiError> {
    if !matches!(*method, Method::POST | Method::PUT) {
        return Ok(());
    }

    let mut values = headers.get_all(header::CONTENT_TYPE).iter();
    let Some(value) = values.next() else {
        return Err(ApiError::unsupported_media_type(
            "Content-Type must be application/json",
        ));
    };
    if values.next().is_some() {
        return Err(ApiError::unsupported_media_type(
            "Duplicate Content-Type header",
        ));
    }
    let Ok(raw) = value.to_str() else {
        return Err(ApiError::unsupported_media_type(
            "Malformed Content-Type header",
        ));
    };

    let essence = raw
        .split_once(';')
        .map_or(raw, |(media_type, _)| media_type)
        .trim();
    if !essence.eq_ignore_ascii_case("application/json") {
        return Err(ApiError::unsupported_media_type(
            "Content-Type must be application/json",
        ));
    }

    Ok(())
}

fn check_content_length(headers: &HeaderMap, max_body_bytes: usize) -> Result<(), ApiError> {
    let mut values = headers.get_all(header::CONTENT_LENGTH).iter();
    let Some(value) = values.next() else {
        return Ok(());
    };
    if values.next().is_some() {
        return Err(ApiError::payload_too_large(
            "Duplicate Content-Length header",
        ));
    }
    let Ok(raw) = value.to_str() else {
        return Err(ApiError::payload_too_large(
            "Malformed Content-Length header",
        ));
    };

    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ApiError::payload_too_large(
            "Malformed Content-Length header",
        ));
    }

    let Ok(length) = trimmed.parse::<usize>() else {
        return Err(ApiError::payload_too_large(format!(
            "Request body exceeds maximum allowed size of {max_body_bytes} bytes"
        )));
    };

    if length > max_body_bytes {
        return Err(ApiError::payload_too_large(format!(
            "Request body exceeds maximum allowed size of {max_body_bytes} bytes"
        )));
    }

    Ok(())
}

#[derive(Debug)]
pub enum BodyOrJsonRejection {
    Json(JsonRejection),
    Bytes(BytesRejection),
    Body(axum::Error),
    LengthLimit,
}

impl From<JsonRejection> for BodyOrJsonRejection {
    fn from(value: JsonRejection) -> Self {
        Self::Json(value)
    }
}

impl From<BytesRejection> for BodyOrJsonRejection {
    fn from(value: BytesRejection) -> Self {
        Self::Bytes(value)
    }
}

impl From<FailedToBufferBody> for BodyOrJsonRejection {
    fn from(value: FailedToBufferBody) -> Self {
        Self::Bytes(BytesRejection::from(value))
    }
}

impl From<axum::Error> for BodyOrJsonRejection {
    fn from(value: axum::Error) -> Self {
        Self::Body(value)
    }
}

impl From<LengthLimitError> for BodyOrJsonRejection {
    fn from(_: LengthLimitError) -> Self {
        Self::LengthLimit
    }
}

#[must_use]
pub fn map_body_or_json_rejection(rejection: impl Into<BodyOrJsonRejection>) -> ApiError {
    match rejection.into() {
        BodyOrJsonRejection::LengthLimit => {
            ApiError::payload_too_large("Request body exceeds maximum allowed size")
        }
        BodyOrJsonRejection::Bytes(bytes_rejection) => map_bytes_rejection(&bytes_rejection),
        BodyOrJsonRejection::Json(json_rejection) => match json_rejection {
            JsonRejection::BytesRejection(bytes_rejection) => map_bytes_rejection(&bytes_rejection),
            JsonRejection::MissingJsonContentType(_) => {
                ApiError::unsupported_media_type("Content-Type must be application/json")
            }
            JsonRejection::JsonSyntaxError(err) => {
                ApiError::bad_request_with_code(err.body_text(), "invalid_json")
            }
            JsonRejection::JsonDataError(err) => {
                ApiError::bad_request_with_code(err.body_text(), "invalid_json")
            }
            other => {
                if other.status() == StatusCode::PAYLOAD_TOO_LARGE {
                    ApiError::payload_too_large("Request body exceeds maximum allowed size")
                } else {
                    ApiError::bad_request_with_code(other.body_text(), "invalid_json")
                }
            }
        },
        BodyOrJsonRejection::Body(err) => {
            if is_length_limit_error(&err) {
                ApiError::payload_too_large("Request body exceeds maximum allowed size")
            } else {
                ApiError::bad_request_with_code(
                    format!("Failed to read request body: {err}"),
                    "invalid_body",
                )
            }
        }
    }
}

fn map_bytes_rejection(rejection: &BytesRejection) -> ApiError {
    match rejection {
        BytesRejection::FailedToBufferBody(FailedToBufferBody::LengthLimitError(_)) => {
            ApiError::payload_too_large("Request body exceeds maximum allowed size")
        }
        other => {
            if other.status() == StatusCode::PAYLOAD_TOO_LARGE {
                ApiError::payload_too_large("Request body exceeds maximum allowed size")
            } else {
                ApiError::bad_request_with_code(other.body_text(), "invalid_body")
            }
        }
    }
}

fn is_length_limit_error(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(source) = current {
        if source.is::<LengthLimitError>() {
            return true;
        }
        current = source.source();
    }
    false
}

#[must_use]
pub fn sanitize_for_log(input: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(input.len().min(max_len));
    for ch in input.chars() {
        if ch.is_control() {
            continue;
        }
        if out.len() + ch.len_utf8() > max_len {
            break;
        }
        out.push(ch);
    }
    out
}
