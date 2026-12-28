use std::fmt;

use axum::Json;
use axum::response::{IntoResponse, Response};
use http::{HeaderValue, StatusCode, header};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorEnvelope {
    pub error: ErrorBody,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: StatusCode,
    pub body: ErrorBody,
}

impl ApiError {
    #[must_use]
    pub fn new(
        status: StatusCode,
        error_type: impl Into<String>,
        message: impl Into<String>,
        param: Option<String>,
        code: Option<String>,
    ) -> Self {
        Self {
            status,
            body: ErrorBody {
                message: message.into(),
                error_type: error_type.into(),
                param,
                code,
            },
        }
    }

    #[must_use]
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            None,
            None,
        )
    }

    #[must_use]
    pub fn bad_request_with_code(message: impl Into<String>, code: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            None,
            Some(code.into()),
        )
    }

    #[must_use]
    pub fn bad_request_param(
        message: impl Into<String>,
        param: impl Into<String>,
        code: impl Into<String>,
    ) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            Some(param.into()),
            Some(code.into()),
        )
    }

    #[must_use]
    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            message,
            None,
            Some("invalid_api_key".to_owned()),
        )
    }

    #[must_use]
    pub fn forbidden(message: impl Into<String>, code: impl Into<String>) -> Self {
        Self::new(
            StatusCode::FORBIDDEN,
            "forbidden_error",
            message,
            None,
            Some(code.into()),
        )
    }

    #[must_use]
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::NOT_FOUND,
            "not_found_error",
            message,
            None,
            Some("not_found".to_owned()),
        )
    }

    #[must_use]
    pub fn payload_too_large(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            message,
            None,
            Some("payload_too_large".to_owned()),
        )
    }

    #[must_use]
    pub fn unsupported_media_type(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            message,
            None,
            Some("unsupported_media_type".to_owned()),
        )
    }

    #[must_use]
    pub fn invalid_image(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            None,
            Some("invalid_image".to_owned()),
        )
    }

    #[must_use]
    pub fn unsupported_image_codec(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            None,
            Some("unsupported_image_codec".to_owned()),
        )
    }

    #[must_use]
    pub fn image_too_large(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            message,
            None,
            Some("image_too_large".to_owned()),
        )
    }

    #[must_use]
    pub fn invalid_audio(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            None,
            Some("invalid_audio".to_owned()),
        )
    }

    #[must_use]
    pub fn unsupported_audio_codec(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            None,
            Some("unsupported_audio_codec".to_owned()),
        )
    }

    #[must_use]
    pub fn audio_too_long(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            None,
            Some("audio_too_long".to_owned()),
        )
    }

    #[must_use]
    pub fn audio_too_large(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            message,
            None,
            Some("audio_too_large".to_owned()),
        )
    }

    #[must_use]
    pub fn audio_not_supported(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            None,
            Some("audio_not_supported".to_owned()),
        )
    }

    #[must_use]
    pub fn unsupported_media_source(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            None,
            Some("unsupported_media_source".to_owned()),
        )
    }

    #[must_use]
    pub fn capacity_exceeded(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            message,
            None,
            Some("capacity_exceeded".to_owned()),
        )
    }

    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            message,
            None,
            Some("internal_error".to_owned()),
        )
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({}): {}",
            self.status.as_u16(),
            self.body.error_type,
            self.body.message
        )
    }
}

impl std::error::Error for ApiError {}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let payload = Json(ErrorEnvelope { error: self.body });
        if self.status == StatusCode::UNAUTHORIZED {
            (
                self.status,
                [(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"))],
                payload,
            )
                .into_response()
        } else {
            (self.status, payload).into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use http::StatusCode;
    use http_body_util::BodyExt;

    use super::{ApiError, ErrorEnvelope, IntoResponse};

    #[tokio::test]
    async fn audio_api_error_constructors_emit_expected_status_and_json_body() {
        let cases = [
            (
                ApiError::unsupported_audio_codec("opus is not supported"),
                StatusCode::BAD_REQUEST,
                "unsupported_audio_codec",
                "opus is not supported",
            ),
            (
                ApiError::invalid_audio("corrupt wav header"),
                StatusCode::BAD_REQUEST,
                "invalid_audio",
                "corrupt wav header",
            ),
            (
                ApiError::audio_too_long("clip exceeds 30s limit"),
                StatusCode::BAD_REQUEST,
                "audio_too_long",
                "clip exceeds 30s limit",
            ),
            (
                ApiError::audio_too_large("input exceeds 32 MiB"),
                StatusCode::PAYLOAD_TOO_LARGE,
                "audio_too_large",
                "input exceeds 32 MiB",
            ),
            (
                ApiError::audio_not_supported("model does not support audio inputs"),
                StatusCode::BAD_REQUEST,
                "audio_not_supported",
                "model does not support audio inputs",
            ),
        ];

        for (err, expected_status, expected_code, expected_msg) in cases {
            let response = err.into_response();
            assert_eq!(response.status(), expected_status);
            let bytes = response
                .into_body()
                .collect()
                .await
                .expect("read response body")
                .to_bytes();
            let envelope: ErrorEnvelope =
                serde_json::from_slice(&bytes).expect("valid OpenAI error JSON");
            assert_eq!(envelope.error.error_type, "invalid_request_error");
            assert_eq!(envelope.error.message, expected_msg);
            assert_eq!(envelope.error.param, None);
            assert_eq!(envelope.error.code.as_deref(), Some(expected_code));
        }
    }
}
