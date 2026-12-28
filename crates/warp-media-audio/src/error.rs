use thiserror::Error;
use warp_media_pool::MediaPoolError;

#[derive(Debug, Error)]
pub enum AudioDspError {
    #[error("audio input is empty")]
    EmptyInput,

    #[error("audio input size {actual} bytes exceeds maximum {max} bytes")]
    InputTooLarge { actual: usize, max: usize },

    #[error(
        "audio duration {actual_samples_16k} samples @ 16 kHz exceeds maximum {max_samples_16k} samples"
    )]
    DurationExceeded {
        actual_samples_16k: u64,
        max_samples_16k: usize,
    },

    #[error("unsupported audio codec: {0}")]
    UnsupportedCodec(String),

    #[error("audio is too short: {samples_16k} samples @ 16 kHz (minimum {min_samples_16k})")]
    AudioTooShort {
        samples_16k: usize,
        min_samples_16k: usize,
    },

    #[error("audio contains non-finite floating-point sample")]
    NonFiniteSample,

    #[error("invalid audio format: {0}")]
    InvalidFormat(String),

    #[error("audio decode failed: {0}")]
    Decode(String),

    #[error("invalid audio profile: {0}")]
    InvalidProfile(String),

    #[error("output buffer length mismatch: expected {expected} bytes, got {actual}")]
    OutputBufferMismatch { expected: usize, actual: usize },

    #[error("media worker pool is closed")]
    PoolClosed,

    #[error("media task was cancelled")]
    Cancelled,

    #[error("media internal error: {0}")]
    Internal(String),
}

impl From<MediaPoolError> for AudioDspError {
    fn from(err: MediaPoolError) -> Self {
        match err {
            MediaPoolError::PoolClosed => Self::PoolClosed,
            MediaPoolError::Cancelled => Self::Cancelled,
            MediaPoolError::Internal(msg) => Self::Internal(msg),
        }
    }
}
