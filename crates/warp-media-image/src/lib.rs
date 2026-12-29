#![forbid(unsafe_code)]

mod bicubic;
mod decode;
mod profile;

use sha2::{Digest, Sha256};
use thiserror::Error;
use warp_media_pool::MediaPoolError;

pub use bicubic::resize_rgb8_bicubic_into;
pub use decode::{MAX_ALLOC_BYTES, MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS, MAX_INPUT_BYTES};
pub use profile::{
    AlphaPolicy, Gemma4Profile, ImageProfile, Qwen4Profile, ResizePolicy, TargetGeometry,
};

pub const WARP_MEDIA_IMAGE_RGB8: u32 = 1;

#[derive(Debug, Error)]
pub enum ImageDspError {
    #[error("image input is empty")]
    EmptyInput,

    #[error("image input size {actual} bytes exceeds maximum {max} bytes")]
    InputTooLarge { actual: usize, max: usize },

    #[error("unsupported image codec: {0}")]
    UnsupportedCodec(String),

    #[error("image dimensions {width}x{height} exceed maximum {max_pixels} pixels")]
    DimensionsOutOfBounds {
        width: u32,
        height: u32,
        max_pixels: u64,
    },

    #[error("corrupt EXIF metadata: {0}")]
    CorruptExif(String),

    #[error("image decode failed: {0}")]
    Decode(String),

    #[error("invalid image profile: {0}")]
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

impl From<MediaPoolError> for ImageDspError {
    fn from(err: MediaPoolError) -> Self {
        match err {
            MediaPoolError::PoolClosed => Self::PoolClosed,
            MediaPoolError::Cancelled => Self::Cancelled,
            MediaPoolError::Internal(msg) => Self::Internal(msg),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessedImageMeta {
    pub width: u32,
    pub height: u32,
    pub soft_tokens: u32,
    pub rgb8_bytes_len: usize,
    pub content_hash: [u8; 16],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessedImage {
    pub meta: ProcessedImageMeta,
    pub rgb8: Vec<u8>,
}

pub fn compute_content_hash(width: u32, height: u32, rgb8: &[u8]) -> [u8; 16] {
    let mut hasher = Sha256::new();
    hasher.update(WARP_MEDIA_IMAGE_RGB8.to_le_bytes());
    hasher.update(height.to_le_bytes());
    hasher.update(width.to_le_bytes());
    hasher.update(3u32.to_le_bytes());
    hasher.update(rgb8);
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

pub fn preprocess_image_into<B, E, F>(
    bytes: &[u8],
    profile: &ImageProfile,
    alloc_dst: F,
) -> Result<(ProcessedImageMeta, B), ImageDspError>
where
    B: AsMut<[u8]>,
    E: Into<ImageDspError>,
    F: FnOnce(TargetGeometry, usize) -> Result<B, E>,
{
    let decoded = decode::decode_to_rgb8(bytes, profile.alpha_policy)?;
    let target = profile.compute_target_size(decoded.width, decoded.height)?;
    let rgb8_bytes_len = (target.width as usize)
        .checked_mul(target.height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| ImageDspError::Internal("output RGB8 byte length overflow".to_owned()))?;

    let mut dst_buf = alloc_dst(target, rgb8_bytes_len).map_err(Into::into)?;
    let dst_slice = dst_buf.as_mut();
    if dst_slice.len() != rgb8_bytes_len {
        return Err(ImageDspError::OutputBufferMismatch {
            expected: rgb8_bytes_len,
            actual: dst_slice.len(),
        });
    }

    resize_rgb8_bicubic_into(
        &decoded.rgb8,
        decoded.width as usize,
        decoded.height as usize,
        target.width as usize,
        target.height as usize,
        dst_slice,
    )?;

    let content_hash = compute_content_hash(target.width, target.height, dst_slice);
    let meta = ProcessedImageMeta {
        width: target.width,
        height: target.height,
        soft_tokens: target.soft_tokens,
        rgb8_bytes_len,
        content_hash,
    };
    Ok((meta, dst_buf))
}

pub fn preprocess_image_to_vec(
    bytes: &[u8],
    profile: &ImageProfile,
) -> Result<ProcessedImage, ImageDspError> {
    let (meta, rgb8) = preprocess_image_into(bytes, profile, |_, len| {
        Ok::<_, ImageDspError>(vec![0u8; len])
    })?;
    Ok(ProcessedImage { meta, rgb8 })
}
