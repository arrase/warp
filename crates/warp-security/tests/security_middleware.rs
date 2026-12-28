use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::Arc;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::Json;
use axum::extract::rejection::{BytesRejection, JsonRejection};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, head, options, post};
use http::{HeaderValue, Method, Request, StatusCode, header};
use http_body_util::{BodyExt, Full};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tower::ServiceExt;

use warp_security::{
    ApiError, ConfigError, DEFAULT_BIND_IP, DEFAULT_MAX_BODY_BYTES, DEFAULT_PORT, SecurityConfig,
    map_body_or_json_rejection, sanitize_for_log, security_layer,
};

fn build_test_router(cfg: Arc<SecurityConfig>) -> Router {
    Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route("/metrics", get(|| async { StatusCode::OK }))
        .route("/v1/models", get(|| async { StatusCode::OK }))
        .route("/v1/action", post(action_handler).put(action_handler))
        .route("/v1/resource", delete(|| async { StatusCode::OK }))
        .route("/v1/head", head(|| async { StatusCode::OK }))
        .route("/v1/options", options(|| async { StatusCode::OK }))
        .route("/v1/bytes", post(bytes_handler))
        .route("/v1/json", post(json_handler))
        .route("/v1/typed", post(typed_json_handler))
        .route("/v1/stream", post(raw_body_handler))
        .layer(security_layer(cfg))
}

async fn action_handler(payload: Result<Bytes, BytesRejection>) -> Result<StatusCode, ApiError> {
    let _ = payload.map_err(map_body_or_json_rejection)?;
    Ok(StatusCode::OK)
}

async fn bytes_handler(payload: Result<Bytes, BytesRejection>) -> Result<String, ApiError> {
    let bytes = payload.map_err(map_body_or_json_rejection)?;
    Ok(bytes.len().to_string())
}

async fn json_handler(
    payload: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let Json(value) = payload.map_err(map_body_or_json_rejection)?;
    Ok(Json(value))
}

#[derive(serde::Deserialize)]
struct TypedPayload {
    count: u32,
}

async fn typed_json_handler(
    payload: Result<Json<TypedPayload>, JsonRejection>,
) -> Result<String, ApiError> {
    let Json(value) = payload.map_err(map_body_or_json_rejection)?;
    Ok(value.count.to_string())
}

async fn raw_body_handler(body: Body) -> Result<String, ApiError> {
    let collected = body
        .collect()
        .await
        .map_err(map_body_or_json_rejection)?
        .to_bytes();
    Ok(collected.len().to_string())
}

fn panic_if_body_polled() -> Body {
    Body::new(
        Full::new(Bytes::from_static(b"{\"never\":\"read\"}"))
            .inspect_frame(|_| panic!("request body must not be read before security checks pass")),
    )
}

async fn assert_openai_error(
    response: Response,
    expected_status: StatusCode,
    expected_type: &str,
    expected_code: Option<&str>,
) -> Value {
    assert_eq!(response.status(), expected_status);
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        content_type.starts_with("application/json"),
        "expected application/json Content-Type, got {content_type:?}"
    );

    if expected_status == StatusCode::UNAUTHORIZED {
        assert_eq!(
            response.headers().get(header::WWW_AUTHENTICATE),
            Some(&HeaderValue::from_static("Bearer"))
        );
    }

    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("read response body")
        .to_bytes();
    let json: Value = serde_json::from_slice(&bytes).expect("valid JSON error response");

    let error_obj = json
        .get("error")
        .and_then(Value::as_object)
        .expect("top-level `error` object");
    assert_eq!(error_obj.len(), 4, "exact OpenAI error envelope keys");
    assert!(
        error_obj
            .get("message")
            .and_then(Value::as_str)
            .is_some_and(|m| !m.is_empty()),
        "non-empty error.message"
    );
    assert_eq!(
        error_obj.get("type").and_then(Value::as_str),
        Some(expected_type)
    );
    assert!(
        error_obj.contains_key("param"),
        "error.param key must be present"
    );
    assert_eq!(error_obj.get("code").and_then(Value::as_str), expected_code);

    json
}

#[test]
fn config_validation_rules() {
    let default_cfg = SecurityConfig::default();
    assert_eq!(default_cfg.bind_ip, DEFAULT_BIND_IP);
    assert_eq!(default_cfg.port, DEFAULT_PORT);
    assert_eq!(DEFAULT_MAX_BODY_BYTES, 96 * 1024 * 1024);
    assert_eq!(default_cfg.max_body_bytes, DEFAULT_MAX_BODY_BYTES);
    assert!(default_cfg.is_loopback());
    assert!(default_cfg.api_key_sha256.is_none());

    let v4_loopback = SecurityConfig::new(
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        8080,
        None,
        DEFAULT_MAX_BODY_BYTES,
    )
    .expect("127.0.0.1 without key allowed");
    assert!(v4_loopback.is_loopback());

    let v6_loopback = SecurityConfig::new(
        IpAddr::V6(Ipv6Addr::LOCALHOST),
        8080,
        None,
        DEFAULT_MAX_BODY_BYTES,
    )
    .expect("::1 without key allowed");
    assert!(v6_loopback.is_loopback());

    assert_eq!(
        SecurityConfig::new(
            IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            8080,
            None,
            DEFAULT_MAX_BODY_BYTES,
        ),
        Err(ConfigError::ApiKeyRequiredOutsideLoopback)
    );

    assert_eq!(
        SecurityConfig::new(
            IpAddr::V6(Ipv6Addr::UNSPECIFIED),
            8080,
            None,
            DEFAULT_MAX_BODY_BYTES,
        ),
        Err(ConfigError::ApiKeyRequiredOutsideLoopback)
    );

    assert_eq!(
        SecurityConfig::new(
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 5)),
            8080,
            None,
            DEFAULT_MAX_BODY_BYTES,
        ),
        Err(ConfigError::ApiKeyRequiredOutsideLoopback)
    );

    assert_eq!(
        SecurityConfig::new(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            8080,
            Some(""),
            DEFAULT_MAX_BODY_BYTES,
        ),
        Err(ConfigError::EmptyApiKey)
    );

    assert_eq!(
        SecurityConfig::new(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            8080,
            Some("  \t\r\n "),
            DEFAULT_MAX_BODY_BYTES,
        ),
        Err(ConfigError::EmptyApiKey)
    );

    assert_eq!(
        SecurityConfig::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080, None, 0),
        Err(ConfigError::InvalidBodyLimit)
    );

    let exposed = SecurityConfig::new(
        IpAddr::V4(Ipv4Addr::UNSPECIFIED),
        8080,
        Some(" \tsecret-token\r\n"),
        DEFAULT_MAX_BODY_BYTES,
    )
    .expect("0.0.0.0 with key allowed");
    assert!(!exposed.is_loopback());
    let expected_hash: [u8; 32] = Sha256::digest(b"secret-token").into();
    assert_eq!(exposed.api_key_sha256, Some(expected_hash));

    let debug_repr = format!("{exposed:?}");
    assert!(debug_repr.contains("api_key_configured: true"));
    assert!(!debug_repr.contains("secret-token"));
}

#[tokio::test]
async fn api_error_constructors_emit_openai_envelope() {
    let cases = [
        (
            ApiError::bad_request("bad req"),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            None,
            None,
        ),
        (
            ApiError::bad_request_with_code("bad code", "invalid_schema"),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            None,
            Some("invalid_schema"),
        ),
        (
            ApiError::bad_request_param("bad param", "top_logprobs", "invalid_value"),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("top_logprobs"),
            Some("invalid_value"),
        ),
        (
            ApiError::unauthorized("nope"),
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            None,
            Some("invalid_api_key"),
        ),
        (
            ApiError::forbidden("blocked", "invalid_host"),
            StatusCode::FORBIDDEN,
            "forbidden_error",
            None,
            Some("invalid_host"),
        ),
        (
            ApiError::not_found("missing"),
            StatusCode::NOT_FOUND,
            "not_found_error",
            None,
            Some("not_found"),
        ),
        (
            ApiError::payload_too_large("too big"),
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            None,
            Some("payload_too_large"),
        ),
        (
            ApiError::unsupported_media_type("wrong type"),
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            None,
            Some("unsupported_media_type"),
        ),
        (
            ApiError::invalid_image("corrupt png"),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            None,
            Some("invalid_image"),
        ),
        (
            ApiError::unsupported_image_codec("tiff disabled"),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            None,
            Some("unsupported_image_codec"),
        ),
        (
            ApiError::image_too_large("decoded image exceeds 32 MiB"),
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            None,
            Some("image_too_large"),
        ),
        (
            ApiError::invalid_audio("corrupt wav"),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            None,
            Some("invalid_audio"),
        ),
        (
            ApiError::unsupported_audio_codec("opus unsupported"),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            None,
            Some("unsupported_audio_codec"),
        ),
        (
            ApiError::audio_too_long("clip exceeds 30s"),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            None,
            Some("audio_too_long"),
        ),
        (
            ApiError::audio_too_large("encoded audio exceeds 32 MiB"),
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            None,
            Some("audio_too_large"),
        ),
        (
            ApiError::unsupported_media_source("remote URLs not enabled"),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            None,
            Some("unsupported_media_source"),
        ),
        (
            ApiError::capacity_exceeded("busy"),
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            None,
            Some("capacity_exceeded"),
        ),
        (
            ApiError::internal("boom"),
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            None,
            Some("internal_error"),
        ),
    ];

    for (err, status, error_type, param, code) in cases {
        let json = assert_openai_error(err.into_response(), status, error_type, code).await;
        assert_eq!(json["error"]["param"].as_str(), param);
    }
}

#[tokio::test]
async fn rejects_cross_site_fetch_metadata_on_all_methods() {
    let cfg = Arc::new(SecurityConfig::default());
    let app = build_test_router(cfg);

    for (method, uri, header_val) in [
        (Method::GET, "/health", "cross-site"),
        (Method::POST, "/v1/action", "CROSS-SITE"),
        (Method::DELETE, "/v1/resource", "  Cross-Site  "),
        (Method::GET, "/v1/models", "same-origin, cross-site"),
    ] {
        let mut builder = Request::builder()
            .method(method.clone())
            .uri(uri)
            .header(header::HOST, "localhost:8080")
            .header("sec-fetch-site", header_val);
        if method == Method::POST {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
        }
        let req = builder.body(panic_if_body_polled()).unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_openai_error(
            res,
            StatusCode::FORBIDDEN,
            "forbidden_error",
            Some("cross_site_forbidden"),
        )
        .await;
    }

    for allowed_val in ["same-origin", "same-site", "none"] {
        let req = Request::builder()
            .method(Method::GET)
            .uri("/health")
            .header(header::HOST, "localhost:8080")
            .header("sec-fetch-site", allowed_val)
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
    }
}

#[tokio::test]
async fn rejects_null_and_file_origins() {
    let cfg = Arc::new(SecurityConfig::default());
    let app = build_test_router(cfg);

    for origin in [
        "null",
        "NULL",
        "  null  ",
        "file:///etc/passwd",
        "FILE://C:/x",
        "File://localhost/tmp/exploit.html",
        "http://localhost:3000, null",
        "http://localhost:3000,null",
        "http://localhost:3000 file:///etc/passwd",
        "http://localhost:3000\tFILE://C:/x",
    ] {
        let req = Request::builder()
            .method(Method::GET)
            .uri("/health")
            .header(header::HOST, "localhost:8080")
            .header(header::ORIGIN, origin)
            .body(panic_if_body_polled())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_openai_error(
            res,
            StatusCode::FORBIDDEN,
            "forbidden_error",
            Some("origin_forbidden"),
        )
        .await;
    }

    let dup_origin_req = Request::builder()
        .method(Method::GET)
        .uri("/health")
        .header(header::HOST, "localhost:8080")
        .header(header::ORIGIN, "http://localhost:3000")
        .header(header::ORIGIN, "null")
        .body(panic_if_body_polled())
        .unwrap();
    let res = app.clone().oneshot(dup_origin_req).await.unwrap();
    assert_openai_error(
        res,
        StatusCode::FORBIDDEN,
        "forbidden_error",
        Some("origin_forbidden"),
    )
    .await;

    let ok_req = Request::builder()
        .method(Method::GET)
        .uri("/health")
        .header(header::HOST, "localhost:8080")
        .header(header::ORIGIN, "http://localhost:3000")
        .body(Body::empty())
        .unwrap();
    let res = app.oneshot(ok_req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
}

#[tokio::test]
async fn loopback_host_allowlist_blocks_dns_rebinding() {
    let cfg = Arc::new(SecurityConfig::default());
    let app = build_test_router(cfg);

    for bad_host in [
        "attacker.com",
        "attacker.com:8080",
        "localhost.evil.com",
        "127.0.0.1.nip.io",
        "192.168.1.1:8080",
        "127.0.0.2:8080",
        "0.0.0.0:8080",
        "localhost:badport",
        "localhost:0",
        "localhost:65536",
        "localhost:",
        "localhost:+8080",
        "localhost:08080",
        "localhost:8080 ",
        " localhost",
        "localhost/foo",
        "localhost..:8080",
        "[::1",
        "[::1]extra",
        "[::1]:",
        "[::1]:0",
        "[::1]:bad",
        "[::2]:8080",
        "::1",
        "",
    ] {
        let req = Request::builder()
            .method(Method::GET)
            .uri("/health")
            .header(header::HOST, bad_host)
            .body(panic_if_body_polled())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_openai_error(
            res,
            StatusCode::FORBIDDEN,
            "forbidden_error",
            Some("invalid_host"),
        )
        .await;
    }

    // Missing Host header
    let missing_host = Request::builder()
        .method(Method::GET)
        .uri("/health")
        .body(panic_if_body_polled())
        .unwrap();
    let res = app.clone().oneshot(missing_host).await.unwrap();
    assert_openai_error(
        res,
        StatusCode::FORBIDDEN,
        "forbidden_error",
        Some("invalid_host"),
    )
    .await;

    // Duplicate Host header
    let dup_host = Request::builder()
        .method(Method::GET)
        .uri("/health")
        .header(header::HOST, "localhost:8080")
        .header(header::HOST, "localhost:8080")
        .body(panic_if_body_polled())
        .unwrap();
    let res = app.clone().oneshot(dup_host).await.unwrap();
    assert_openai_error(
        res,
        StatusCode::FORBIDDEN,
        "forbidden_error",
        Some("invalid_host"),
    )
    .await;

    for good_host in [
        "localhost",
        "localhost.",
        "localhost.:8080",
        "LOCALHOST",
        "LOCALHOST:8080",
        "127.0.0.1",
        "127.0.0.1:8080",
        "[::1]",
        "[::1]:8080",
        "[::1]:1",
        "[::1]:65535",
    ] {
        let req = Request::builder()
            .method(Method::GET)
            .uri("/health")
            .header(header::HOST, good_host)
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(
            res.status(),
            StatusCode::OK,
            "expected host {good_host:?} to pass"
        );
    }
}

#[tokio::test]
async fn api_key_auth_scope_loopback() {
    let cfg = Arc::new(
        SecurityConfig::new(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            8080,
            Some("my-secret-key"),
            DEFAULT_MAX_BODY_BYTES,
        )
        .unwrap(),
    );
    let app = build_test_router(cfg);

    // /health and /metrics are open on loopback
    for open_uri in ["/health", "/metrics"] {
        let req = Request::builder()
            .method(Method::GET)
            .uri(open_uri)
            .header(header::HOST, "localhost:8080")
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
    }

    // Non-GET to /health must still require API key
    let post_health = Request::builder()
        .method(Method::POST)
        .uri("/health")
        .header(header::HOST, "localhost:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .body(panic_if_body_polled())
        .unwrap();
    assert_openai_error(
        app.clone().oneshot(post_health).await.unwrap(),
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        Some("invalid_api_key"),
    )
    .await;

    // /v1/models without key -> 401
    let no_key = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .header(header::HOST, "localhost:8080")
        .body(panic_if_body_polled())
        .unwrap();
    assert_openai_error(
        app.clone().oneshot(no_key).await.unwrap(),
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        Some("invalid_api_key"),
    )
    .await;

    // Wrong keys (shorter, longer, wrong scheme, empty bearer) -> 401
    for bad_auth in [
        "Bearer x",
        "Bearer a-much-longer-incorrect-api-key-value-1234567890",
        "Basic bXktc2VjcmV0LWtleQ==",
        "Bearer ",
        "my-secret-key",
    ] {
        let req = Request::builder()
            .method(Method::GET)
            .uri("/v1/models")
            .header(header::HOST, "localhost:8080")
            .header(header::AUTHORIZATION, bad_auth)
            .body(panic_if_body_polled())
            .unwrap();
        assert_openai_error(
            app.clone().oneshot(req).await.unwrap(),
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            Some("invalid_api_key"),
        )
        .await;
    }

    // Duplicate Authorization header -> 401
    let dup_auth = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .header(header::HOST, "localhost:8080")
        .header(header::AUTHORIZATION, "Bearer my-secret-key")
        .header(header::AUTHORIZATION, "Bearer my-secret-key")
        .body(panic_if_body_polled())
        .unwrap();
    assert_openai_error(
        app.clone().oneshot(dup_auth).await.unwrap(),
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        Some("invalid_api_key"),
    )
    .await;

    // Valid key (case-insensitive Bearer scheme) -> 200
    for good_auth in [
        "Bearer my-secret-key",
        "bearer my-secret-key",
        "BEARER my-secret-key",
    ] {
        let req = Request::builder()
            .method(Method::GET)
            .uri("/v1/models")
            .header(header::HOST, "localhost:8080")
            .header(header::AUTHORIZATION, good_auth)
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
    }
}

#[tokio::test]
async fn api_key_auth_scope_outside_loopback() {
    let cfg = Arc::new(
        SecurityConfig::new(
            IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            8080,
            Some("lan-secret"),
            DEFAULT_MAX_BODY_BYTES,
        )
        .unwrap(),
    );
    let app = build_test_router(cfg);

    // Non-loopback Host allowed; /health stays open
    let health_req = Request::builder()
        .method(Method::GET)
        .uri("/health")
        .header(header::HOST, "gpu-box.lan:8080")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        app.clone().oneshot(health_req).await.unwrap().status(),
        StatusCode::OK
    );

    // /metrics requires API key outside loopback
    let metrics_unauth = Request::builder()
        .method(Method::GET)
        .uri("/metrics")
        .header(header::HOST, "gpu-box.lan:8080")
        .body(panic_if_body_polled())
        .unwrap();
    assert_openai_error(
        app.clone().oneshot(metrics_unauth).await.unwrap(),
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        Some("invalid_api_key"),
    )
    .await;

    // /metrics with valid key -> 200
    let metrics_auth = Request::builder()
        .method(Method::GET)
        .uri("/metrics")
        .header(header::HOST, "gpu-box.lan:8080")
        .header(header::AUTHORIZATION, "Bearer lan-secret")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        app.clone().oneshot(metrics_auth).await.unwrap().status(),
        StatusCode::OK
    );

    // /v1/models with valid key -> 200
    let models_auth = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .header(header::HOST, "gpu-box.lan:8080")
        .header(header::AUTHORIZATION, "Bearer lan-secret")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        app.oneshot(models_auth).await.unwrap().status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn content_type_enforced_only_on_post_and_put() {
    let cfg = Arc::new(SecurityConfig::default());
    let app = build_test_router(cfg);

    for method in [Method::POST, Method::PUT] {
        // Missing Content-Type -> 415
        let missing_ct = Request::builder()
            .method(method.clone())
            .uri("/v1/action")
            .header(header::HOST, "localhost:8080")
            .body(panic_if_body_polled())
            .unwrap();
        assert_openai_error(
            app.clone().oneshot(missing_ct).await.unwrap(),
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            Some("unsupported_media_type"),
        )
        .await;

        // Disallowed Content-Types -> 415
        for bad_ct in [
            "text/plain",
            "application/x-www-form-urlencoded",
            "application/problem+json",
            "multipart/form-data; boundary=abc",
            "",
        ] {
            let req = Request::builder()
                .method(method.clone())
                .uri("/v1/action")
                .header(header::HOST, "localhost:8080")
                .header(header::CONTENT_TYPE, bad_ct)
                .body(panic_if_body_polled())
                .unwrap();
            assert_openai_error(
                app.clone().oneshot(req).await.unwrap(),
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "invalid_request_error",
                Some("unsupported_media_type"),
            )
            .await;
        }

        // Duplicate Content-Type -> 415
        let dup_ct = Request::builder()
            .method(method.clone())
            .uri("/v1/action")
            .header(header::HOST, "localhost:8080")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_TYPE, "application/json")
            .body(panic_if_body_polled())
            .unwrap();
        assert_openai_error(
            app.clone().oneshot(dup_ct).await.unwrap(),
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            Some("unsupported_media_type"),
        )
        .await;

        // Valid JSON Content-Types (including empty body for action endpoints) -> 200
        for good_ct in [
            "application/json",
            "Application/JSON; charset=utf-8",
            "application/json ; charset=utf-8",
        ] {
            let req = Request::builder()
                .method(method.clone())
                .uri("/v1/action")
                .header(header::HOST, "localhost:8080")
                .header(header::CONTENT_TYPE, good_ct)
                .body(Body::empty())
                .unwrap();
            let res = app.clone().oneshot(req).await.unwrap();
            assert_eq!(res.status(), StatusCode::OK);
        }
    }

    // Non-POST/PUT methods succeed without Content-Type
    for (method, uri) in [
        (Method::GET, "/v1/models"),
        (Method::DELETE, "/v1/resource"),
        (Method::HEAD, "/v1/head"),
        (Method::OPTIONS, "/v1/options"),
    ] {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .header(header::HOST, "localhost:8080")
            .body(Body::empty())
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
    }
}

#[tokio::test]
async fn body_limit_prereservation_and_chunked_enforcement() {
    let limit = 64usize;
    let cfg =
        Arc::new(SecurityConfig::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080, None, limit).unwrap());
    let app = build_test_router(cfg);

    // Content-Length > limit -> immediate 413 without polling body
    let oversized_cl = Request::builder()
        .method(Method::POST)
        .uri("/v1/bytes")
        .header(header::HOST, "localhost:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, "65")
        .body(panic_if_body_polled())
        .unwrap();
    assert_openai_error(
        app.clone().oneshot(oversized_cl).await.unwrap(),
        StatusCode::PAYLOAD_TOO_LARGE,
        "invalid_request_error",
        Some("payload_too_large"),
    )
    .await;

    // Malformed / duplicate Content-Length -> immediate 413 without polling body
    for bad_cl in [
        "abc",
        "-1",
        "+10",
        "10, 10",
        "999999999999999999999999999999",
    ] {
        let req = Request::builder()
            .method(Method::POST)
            .uri("/v1/bytes")
            .header(header::HOST, "localhost:8080")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_LENGTH, bad_cl)
            .body(panic_if_body_polled())
            .unwrap();
        assert_openai_error(
            app.clone().oneshot(req).await.unwrap(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            Some("payload_too_large"),
        )
        .await;
    }

    let dup_cl = Request::builder()
        .method(Method::POST)
        .uri("/v1/bytes")
        .header(header::HOST, "localhost:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, "10")
        .header(header::CONTENT_LENGTH, "10")
        .body(panic_if_body_polled())
        .unwrap();
    assert_openai_error(
        app.clone().oneshot(dup_cl).await.unwrap(),
        StatusCode::PAYLOAD_TOO_LARGE,
        "invalid_request_error",
        Some("payload_too_large"),
    )
    .await;

    // Oversized body WITHOUT Content-Length rejected via Limited across Bytes, Json, and raw Body
    let oversized_json = format!("{{\"data\":\"{}\"}}", "x".repeat(80));
    for uri in ["/v1/bytes", "/v1/json", "/v1/stream"] {
        let req = Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header(header::HOST, "localhost:8080")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(oversized_json.clone()))
            .unwrap();
        assert_openai_error(
            app.clone().oneshot(req).await.unwrap(),
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            Some("payload_too_large"),
        )
        .await;
    }

    // Valid body <= limit succeeds (including exact limit = 64 bytes)
    let exact_limit_json = format!("{{\"k\":\"{}\"}}", "a".repeat(limit - 8));
    assert_eq!(exact_limit_json.len(), limit);
    let ok_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/json")
        .header(header::HOST, "localhost:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, limit.to_string())
        .body(Body::from(exact_limit_json))
        .unwrap();
    let res = app.clone().oneshot(ok_req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // Invalid JSON syntax maps to clean JSON 400
    let bad_json_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/json")
        .header(header::HOST, "localhost:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from("{not-json"))
        .unwrap();
    assert_openai_error(
        app.clone().oneshot(bad_json_req).await.unwrap(),
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        Some("invalid_json"),
    )
    .await;

    // Invalid JSON schema/type (JsonDataError) maps to clean JSON 400
    let bad_schema_req = Request::builder()
        .method(Method::POST)
        .uri("/v1/typed")
        .header(header::HOST, "localhost:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(r#"{"count":"wrong-type"}"#))
        .unwrap();
    assert_openai_error(
        app.oneshot(bad_schema_req).await.unwrap(),
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        Some("invalid_json"),
    )
    .await;
}

#[tokio::test]
async fn real_http1_chunked_stream_exceeding_limit_returns_json_413() {
    let cfg = Arc::new(SecurityConfig::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0, None, 64).unwrap());
    let app = build_test_router(cfg);

    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let mut stream = TcpStream::connect(addr).await.unwrap();
    let chunk1 = format!("{{\"a\":\"{}\"", "x".repeat(40));
    let chunk2 = format!(",\"b\":\"{}\"}}", "y".repeat(40));
    let raw_req = format!(
        "POST /v1/json HTTP/1.1\r\n\
         Host: 127.0.0.1:{}\r\n\
         Content-Type: application/json\r\n\
         Transfer-Encoding: chunked\r\n\
         Connection: close\r\n\
         \r\n\
         {:x}\r\n{}\r\n\
         {:x}\r\n{}\r\n\
         0\r\n\r\n",
        addr.port(),
        chunk1.len(),
        chunk1,
        chunk2.len(),
        chunk2
    );
    stream.write_all(raw_req.as_bytes()).await.unwrap();

    let mut response_bytes = Vec::new();
    stream.read_to_end(&mut response_bytes).await.unwrap();
    server.abort();

    let response_text = String::from_utf8(response_bytes).unwrap();
    let (head, body) = response_text
        .split_once("\r\n\r\n")
        .expect("HTTP/1.1 header/body separator");
    assert!(
        head.starts_with("HTTP/1.1 413"),
        "expected HTTP 413 status line, got {head:?}"
    );
    let parsed: Value = serde_json::from_str(body).expect("JSON 413 body");
    assert_eq!(
        parsed,
        json!({
            "error": {
                "message": "Request body exceeds maximum allowed size",
                "type": "invalid_request_error",
                "param": null,
                "code": "payload_too_large"
            }
        })
    );
}

#[tokio::test]
async fn default_96mib_limit_overrides_axum_2mib_default() {
    let cfg = Arc::new(SecurityConfig::default());
    let app = build_test_router(cfg);

    let payload_len = 3 * 1024 * 1024;
    let payload = vec![b'a'; payload_len];
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/bytes")
        .header(header::HOST, "localhost:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, payload_len.to_string())
        .body(Body::from(payload))
        .unwrap();

    let res = app.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body.as_ref(), payload_len.to_string().as_bytes());

    let over_96mib = Request::builder()
        .method(Method::POST)
        .uri("/v1/bytes")
        .header(header::HOST, "localhost:8080")
        .header(header::CONTENT_TYPE, "application/json")
        .header(
            header::CONTENT_LENGTH,
            (96 * 1024 * 1024 + 1usize).to_string(),
        )
        .body(panic_if_body_polled())
        .unwrap();
    assert_openai_error(
        app.oneshot(over_96mib).await.unwrap(),
        StatusCode::PAYLOAD_TOO_LARGE,
        "invalid_request_error",
        Some("payload_too_large"),
    )
    .await;
}

#[test]
fn sanitize_for_log_strips_controls_and_respects_utf8_boundaries() {
    assert_eq!(
        sanitize_for_log("ok\r\ninjected\x00\x1b[31m\x7f!", 64),
        "okinjected[31m!"
    );
    // C1 control characters (e.g. U+0085 NEL, U+009B CSI) must also be stripped.
    assert_eq!(
        sanitize_for_log("a\u{0080}b\u{0085}c\u{009B}31md\u{009F}e", 64),
        "abc31mde"
    );
    assert_eq!(sanitize_for_log("abcdef", 0), "");
    assert_eq!(sanitize_for_log("abcdef", 3), "abc");

    // 2-byte UTF-8 ('é' = 2 bytes): "héllo" has bytes [h(1), é(2), l(1), l(1), o(1)]
    assert_eq!(sanitize_for_log("héllo", 2), "h");
    assert_eq!(sanitize_for_log("héllo", 3), "hé");
    assert_eq!(sanitize_for_log("héllo", 5), "héll");

    // 4-byte UTF-8 emoji ('🚀' = 4 bytes)
    assert_eq!(sanitize_for_log("🚀🔥", 3), "");
    assert_eq!(sanitize_for_log("🚀🔥", 4), "🚀");
    assert_eq!(sanitize_for_log("🚀🔥", 7), "🚀");
    assert_eq!(sanitize_for_log("🚀🔥", 8), "🚀🔥");
}
