#![forbid(unsafe_code)]

pub mod config;
pub mod error;
pub mod middleware;

pub use config::{
    ConfigError, DEFAULT_BIND_IP, DEFAULT_MAX_BODY_BYTES, DEFAULT_PORT, SecurityConfig,
};
pub use error::{ApiError, ErrorBody, ErrorEnvelope};
pub use middleware::{
    BodyOrJsonRejection, SecurityLayer, SecurityService, map_body_or_json_rejection,
    sanitize_for_log, security_layer,
};
