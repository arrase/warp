use std::fmt;
use std::net::{IpAddr, Ipv4Addr};

use sha2::{Digest, Sha256};
use thiserror::Error;

pub const DEFAULT_BIND_IP: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
pub const DEFAULT_PORT: u16 = 8080;
pub const DEFAULT_MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ConfigError {
    #[error("API key must not be empty or whitespace-only")]
    EmptyApiKey,
    #[error("--api-key is required when binding outside loopback")]
    ApiKeyRequiredOutsideLoopback,
    #[error("max_body_bytes must be greater than zero")]
    InvalidBodyLimit,
}

#[derive(Clone, PartialEq, Eq)]
pub struct SecurityConfig {
    pub bind_ip: IpAddr,
    pub port: u16,
    pub api_key_sha256: Option<[u8; 32]>,
    pub max_body_bytes: usize,
}

impl SecurityConfig {
    pub fn new(
        bind_ip: IpAddr,
        port: u16,
        api_key: Option<&str>,
        max_body_bytes: usize,
    ) -> Result<Self, ConfigError> {
        let api_key_sha256 = match api_key {
            Some(raw) => {
                let trimmed = raw.trim_ascii();
                if trimmed.is_empty() {
                    return Err(ConfigError::EmptyApiKey);
                }
                Some(Sha256::digest(trimmed.as_bytes()).into())
            }
            None => None,
        };

        if !bind_ip.is_loopback() && api_key_sha256.is_none() {
            return Err(ConfigError::ApiKeyRequiredOutsideLoopback);
        }

        if max_body_bytes == 0 {
            return Err(ConfigError::InvalidBodyLimit);
        }

        Ok(Self {
            bind_ip,
            port,
            api_key_sha256,
            max_body_bytes,
        })
    }

    #[must_use]
    pub fn is_loopback(&self) -> bool {
        self.bind_ip.is_loopback()
    }
}

impl Default for SecurityConfig {
    fn default() -> Self {
        Self {
            bind_ip: DEFAULT_BIND_IP,
            port: DEFAULT_PORT,
            api_key_sha256: None,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        }
    }
}

impl fmt::Debug for SecurityConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecurityConfig")
            .field("bind_ip", &self.bind_ip)
            .field("port", &self.port)
            .field("api_key_configured", &self.api_key_sha256.is_some())
            .field("max_body_bytes", &self.max_body_bytes)
            .finish()
    }
}
