use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use http::StatusCode;
use rayon::prelude::*;
use warp_media_audio::AudioDspError;
use warp_media_image::{
    ImageDspError, ImageProfile, MAX_INPUT_BYTES, ProcessedImage, preprocess_image_to_vec,
};
use warp_media_pool::MediaPool;
use warp_security::ApiError;

const DATA_SCHEME_PREFIX: &str = "data:";
const CLIENT_CLOSED_REQUEST_STATUS: u16 = 499;

/// Maximum images permitted in a single multimodal chat request (matches engine `kMaxChunkBidirSpans`).
pub const MAX_IMAGES_PER_REQUEST: usize = 64;
/// Maximum total visual soft tokens across all images in a single request
/// (matches 32 MiB `vision_embed_arena` at BF16 `hidden=2816`: `32 * 1024 * 1024 / (2816 * 2)`).
pub const MAX_TOTAL_VISION_SOFT_TOKENS: usize = 5_957;

pub fn validate_image_count(count: usize) -> Result<(), ApiError> {
    if count > MAX_IMAGES_PER_REQUEST {
        return Err(ApiError::invalid_image(format!(
            "request contains {count} images, exceeding maximum {MAX_IMAGES_PER_REQUEST}"
        )));
    }
    Ok(())
}

pub fn validate_total_vision_soft_tokens(
    soft_token_counts: impl IntoIterator<Item = u32>,
) -> Result<(), ApiError> {
    let total: u64 = soft_token_counts.into_iter().map(u64::from).sum();
    if total > MAX_TOTAL_VISION_SOFT_TOKENS as u64 {
        return Err(ApiError::invalid_image(format!(
            "total visual soft tokens ({total}) exceeds maximum {MAX_TOTAL_VISION_SOFT_TOKENS}"
        )));
    }
    Ok(())
}

/// Validates an inline `data:image/<subtype>;base64,<payload>` URL without allocating
/// the decoded buffer, returning `(base64_payload, exact_decoded_len)`.
pub fn parse_inline_image_url(raw_url: &str) -> Result<(&str, usize), ApiError> {
    let url = raw_url.trim();
    if url.len() < DATA_SCHEME_PREFIX.len()
        || !url[..DATA_SCHEME_PREFIX.len()].eq_ignore_ascii_case(DATA_SCHEME_PREFIX)
    {
        return Err(ApiError::unsupported_media_source(
            "only inline data:image/...;base64,... URLs are supported",
        ));
    }

    let rest = &url[DATA_SCHEME_PREFIX.len()..];
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err(ApiError::invalid_image(
            "malformed data URI: missing ',' separator",
        ));
    };

    let Some((mime_and_params, encoding)) = meta.rsplit_once(';') else {
        return Err(ApiError::invalid_image(
            "data URI must use base64 encoding (data:image/...;base64,...)",
        ));
    };
    if !encoding.trim().eq_ignore_ascii_case("base64") {
        return Err(ApiError::invalid_image(
            "data URI must use base64 encoding (data:image/...;base64,...)",
        ));
    }

    let mime = mime_and_params
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    validate_image_mime(&mime)?;

    let decoded_len = exact_base64_decoded_len(payload)?;
    if decoded_len > MAX_INPUT_BYTES {
        return Err(ApiError::image_too_large(format!(
            "decoded image size {decoded_len} bytes exceeds maximum {MAX_INPUT_BYTES} bytes"
        )));
    }

    Ok((payload, decoded_len))
}

/// Resolves an inline `data:image/<subtype>;base64,<payload>` URL into raw encoded image bytes,
/// enforcing the `MAX_INPUT_BYTES` (`32 MiB`) decoded limit before allocation.
pub fn resolve_inline_image_url(raw_url: &str) -> Result<Vec<u8>, ApiError> {
    let (payload, decoded_len) = parse_inline_image_url(raw_url)?;
    let mut decoded = Vec::with_capacity(decoded_len);
    STANDARD
        .decode_vec(payload, &mut decoded)
        .map_err(|err| ApiError::invalid_image(format!("invalid base64 image payload: {err}")))?;
    if decoded.len() > MAX_INPUT_BYTES {
        return Err(ApiError::image_too_large(format!(
            "decoded image size {} bytes exceeds maximum {MAX_INPUT_BYTES} bytes",
            decoded.len()
        )));
    }
    Ok(decoded)
}

pub fn map_image_dsp_error(err: ImageDspError) -> ApiError {
    match err {
        ImageDspError::InputTooLarge { .. } | ImageDspError::DimensionsOutOfBounds { .. } => {
            ApiError::image_too_large(err.to_string())
        }
        ImageDspError::UnsupportedCodec(_) => ApiError::unsupported_image_codec(err.to_string()),
        ImageDspError::EmptyInput | ImageDspError::CorruptExif(_) | ImageDspError::Decode(_) => {
            ApiError::invalid_image(err.to_string())
        }
        ImageDspError::PoolClosed => {
            ApiError::capacity_exceeded("media processing pool is unavailable")
        }
        ImageDspError::Cancelled => ApiError::new(
            StatusCode::from_u16(CLIENT_CLOSED_REQUEST_STATUS).expect("valid HTTP status 499"),
            "request_cancelled",
            "media processing cancelled",
            None,
            Some("request_cancelled".to_owned()),
        ),
        ImageDspError::InvalidProfile(_)
        | ImageDspError::OutputBufferMismatch { .. }
        | ImageDspError::Internal(_) => ApiError::internal(err.to_string()),
    }
}

pub fn map_audio_dsp_error(err: AudioDspError) -> ApiError {
    match err {
        AudioDspError::UnsupportedCodec(_) => ApiError::unsupported_audio_codec(err.to_string()),
        AudioDspError::InputTooLarge { .. } => ApiError::audio_too_large(err.to_string()),
        AudioDspError::DurationExceeded { .. } => ApiError::audio_too_long(err.to_string()),
        AudioDspError::EmptyInput
        | AudioDspError::AudioTooShort { .. }
        | AudioDspError::NonFiniteSample
        | AudioDspError::InvalidFormat(_)
        | AudioDspError::Decode(_) => ApiError::invalid_audio(err.to_string()),
        AudioDspError::PoolClosed => {
            ApiError::capacity_exceeded("media processing pool is unavailable")
        }
        AudioDspError::Cancelled => ApiError::new(
            StatusCode::from_u16(CLIENT_CLOSED_REQUEST_STATUS).expect("valid HTTP 499 status"),
            "request_cancelled",
            "audio processing cancelled",
            None,
            Some("request_cancelled".to_owned()),
        ),
        AudioDspError::InvalidProfile(_)
        | AudioDspError::OutputBufferMismatch { .. }
        | AudioDspError::Internal(_) => ApiError::internal(err.to_string()),
    }
}

struct CancelFlagGuard(Arc<AtomicBool>);

impl Drop for CancelFlagGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Validates all inline image URLs upfront (zero allocation on oversized/remote/unsupported URIs),
/// then Base64-decodes and preprocesses every image on `pool` (parallel across multi-image
/// batches while preserving exact input order and cancellation).
pub async fn preprocess_inline_image_urls(
    pool: &MediaPool,
    image_urls: Vec<String>,
    profile: ImageProfile,
) -> Result<Vec<ProcessedImage>, ApiError> {
    if image_urls.is_empty() {
        return Ok(Vec::new());
    }
    validate_image_count(image_urls.len())?;

    for url in &image_urls {
        parse_inline_image_url(url)?;
    }

    let cancelled = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelFlagGuard(Arc::clone(&cancelled));

    let processed = pool
        .run(move |is_cancelled| {
            if is_cancelled() || cancelled.load(Ordering::Acquire) {
                return Err(ImageDspError::Cancelled);
            }
            Ok(decode_and_preprocess_batch(
                &image_urls,
                profile,
                &cancelled,
            ))
        })
        .await
        .map_err(map_image_dsp_error)??;

    validate_total_vision_soft_tokens(processed.iter().map(|img| img.meta.soft_tokens))?;
    Ok(processed)
}

fn decode_and_preprocess_batch(
    image_urls: &[String],
    profile: ImageProfile,
    cancelled: &AtomicBool,
) -> Result<Vec<ProcessedImage>, ApiError> {
    if image_urls.len() == 1 {
        return Ok(vec![decode_and_preprocess_one(
            &image_urls[0],
            profile,
            cancelled,
        )?]);
    }

    image_urls
        .par_iter()
        .map(|url| decode_and_preprocess_one(url, profile, cancelled))
        .collect()
}

fn decode_and_preprocess_one(
    url: &str,
    profile: ImageProfile,
    cancelled: &AtomicBool,
) -> Result<ProcessedImage, ApiError> {
    if cancelled.load(Ordering::Acquire) {
        return Err(map_image_dsp_error(ImageDspError::Cancelled));
    }
    let bytes = resolve_inline_image_url(url)?;
    if cancelled.load(Ordering::Acquire) {
        return Err(map_image_dsp_error(ImageDspError::Cancelled));
    }
    preprocess_image_to_vec(&bytes, &profile).map_err(map_image_dsp_error)
}

fn validate_image_mime(mime: &str) -> Result<(), ApiError> {
    match mime {
        "image/jpeg" | "image/jpg" | "image/png" | "image/bmp" | "image/gif" | "image/webp" => {
            Ok(())
        }
        other if other.starts_with("image/") => Err(ApiError::unsupported_image_codec(format!(
            "unsupported image MIME type '{other}'"
        ))),
        other => Err(ApiError::invalid_image(format!(
            "invalid data URI MIME type '{other}': expected image/*"
        ))),
    }
}

fn exact_base64_decoded_len(payload: &str) -> Result<usize, ApiError> {
    let bytes = payload.as_bytes();
    if bytes.is_empty() {
        return Err(ApiError::invalid_image("empty base64 image payload"));
    }

    // `base64::decoded_len_estimate` overestimates by at most 5 bytes due to rounding/padding;
    // reject obviously oversized inputs before any further inspection.
    if base64::decoded_len_estimate(bytes.len()) > MAX_INPUT_BYTES.saturating_add(6) {
        return Err(ApiError::image_too_large(format!(
            "decoded image exceeds maximum {MAX_INPUT_BYTES} bytes"
        )));
    }

    if !bytes.len().is_multiple_of(4) {
        return Err(ApiError::invalid_image(
            "invalid base64 image payload length",
        ));
    }

    let pad = if bytes.ends_with(b"==") {
        2
    } else if bytes.ends_with(b"=") {
        1
    } else {
        0
    };

    (bytes.len() / 4)
        .checked_mul(3)
        .and_then(|n| n.checked_sub(pad))
        .ok_or_else(|| ApiError::image_too_large("base64 image payload size overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_rejects_remote_and_file_uris() {
        for uri in [
            "https://example.com/a.png",
            "http://127.0.0.1/a.png",
            "file:///etc/passwd",
            "/tmp/a.png",
            "data",
        ] {
            let err = parse_inline_image_url(uri).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert_eq!(err.body.code.as_deref(), Some("unsupported_media_source"));
        }
    }

    #[test]
    fn parse_validates_mime_and_data_uri_structure() {
        for bad_codec in [
            "data:image/tiff;base64,AAAA",
            "data:image/svg+xml;base64,AAAA",
            "data:image/avif;base64,AAAA",
            "data:image/heic;base64,AAAA",
        ] {
            let err = parse_inline_image_url(bad_codec).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert_eq!(err.body.code.as_deref(), Some("unsupported_image_codec"));
        }

        for malformed in [
            "data:image/png;base64",
            "data:image/png,rawbytes",
            "data:image/png;utf8,AAAA",
            "data:text/plain;base64,AAAA",
            "data:;base64,AAAA",
            "data:image/png;base64,",
            "data:image/png;base64,abc",
        ] {
            let err = parse_inline_image_url(malformed).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert_eq!(err.body.code.as_deref(), Some("invalid_image"));
        }

        for ok_mime in [
            "data:image/png;base64,AAAA",
            "data:image/jpeg;base64,AAAA",
            "data:image/jpg;base64,AAAA",
            "data:image/bmp;base64,AAAA",
            "data:image/gif;base64,AAAA",
            "data:image/webp;base64,AAAA",
            "DATA:IMAGE/PNG;charset=utf-8;BASE64,AAAA",
        ] {
            let (_, len) = parse_inline_image_url(ok_mime).expect("allowed mime");
            assert_eq!(len, 3);
        }
    }

    #[test]
    fn exact_32_mib_boundary_enforced_pre_allocation() {
        // 32 MiB = 33_554_432 bytes -> 44_739_244 base64 chars with 1 trailing '='.
        let mut exact_32m = String::from("data:image/png;base64,");
        exact_32m.reserve(44_739_244);
        exact_32m.extend(std::iter::repeat_n('A', 44_739_243));
        exact_32m.push('=');
        let (_, len) = parse_inline_image_url(&exact_32m).expect("exact 32 MiB must pass");
        assert_eq!(len, MAX_INPUT_BYTES);

        // 32 MiB + 1 B = 33_554_433 bytes -> 44_739_244 base64 chars with 0 trailing '='.
        let mut over_by_one = String::from("data:image/png;base64,");
        over_by_one.reserve(44_739_244);
        over_by_one.extend(std::iter::repeat_n('A', 44_739_244));
        let err = parse_inline_image_url(&over_by_one).unwrap_err();
        assert_eq!(err.status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(err.body.code.as_deref(), Some("image_too_large"));
    }

    #[test]
    fn map_image_dsp_error_covers_all_variants() {
        assert_eq!(
            map_image_dsp_error(ImageDspError::InputTooLarge {
                actual: MAX_INPUT_BYTES + 1,
                max: MAX_INPUT_BYTES,
            })
            .status,
            StatusCode::PAYLOAD_TOO_LARGE
        );
        assert_eq!(
            map_image_dsp_error(ImageDspError::DimensionsOutOfBounds {
                width: 10000,
                height: 10000,
                max_pixels: 64_000_000,
            })
            .status,
            StatusCode::PAYLOAD_TOO_LARGE
        );
        assert_eq!(
            map_image_dsp_error(ImageDspError::UnsupportedCodec("Tiff".into()))
                .body
                .code
                .as_deref(),
            Some("unsupported_image_codec")
        );
        assert_eq!(
            map_image_dsp_error(ImageDspError::CorruptExif("bad".into()))
                .body
                .code
                .as_deref(),
            Some("invalid_image")
        );
        assert_eq!(
            map_image_dsp_error(ImageDspError::Cancelled)
                .status
                .as_u16(),
            499
        );
        assert_eq!(
            map_image_dsp_error(ImageDspError::PoolClosed).status,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[test]
    fn map_audio_dsp_error_covers_all_variants() {
        let cases = [
            (
                AudioDspError::UnsupportedCodec("opus".to_owned()),
                400,
                "unsupported_audio_codec",
            ),
            (
                AudioDspError::InputTooLarge {
                    actual: 33_554_433,
                    max: 33_554_432,
                },
                413,
                "audio_too_large",
            ),
            (
                AudioDspError::DurationExceeded {
                    actual_samples_16k: 480_001,
                    max_samples_16k: 480_000,
                },
                400,
                "audio_too_long",
            ),
            (AudioDspError::EmptyInput, 400, "invalid_audio"),
            (
                AudioDspError::AudioTooShort {
                    samples_16k: 100,
                    min_samples_16k: 201,
                },
                400,
                "invalid_audio",
            ),
            (AudioDspError::NonFiniteSample, 400, "invalid_audio"),
            (
                AudioDspError::InvalidFormat("zero channels".to_owned()),
                400,
                "invalid_audio",
            ),
            (
                AudioDspError::Decode("truncated header".to_owned()),
                400,
                "invalid_audio",
            ),
            (AudioDspError::PoolClosed, 503, "capacity_exceeded"),
            (AudioDspError::Cancelled, 499, "request_cancelled"),
            (
                AudioDspError::InvalidProfile("bad cap".to_owned()),
                500,
                "internal_error",
            ),
            (
                AudioDspError::OutputBufferMismatch {
                    expected: 64,
                    actual: 32,
                },
                500,
                "internal_error",
            ),
            (
                AudioDspError::Internal("worker panicked".to_owned()),
                500,
                "internal_error",
            ),
        ];

        assert_eq!(cases.len(), 13);
        for (err, expected_status, expected_code) in cases {
            let api_err = map_audio_dsp_error(err);
            assert_eq!(api_err.status.as_u16(), expected_status);
            assert_eq!(api_err.body.code.as_deref(), Some(expected_code));
        }

        let cancelled = map_audio_dsp_error(AudioDspError::Cancelled);
        assert_eq!(cancelled.body.error_type, "request_cancelled");
        assert_eq!(cancelled.body.message, "audio processing cancelled");
        assert_eq!(cancelled.body.param, None);
    }

    #[test]
    fn image_count_and_soft_token_caps_enforce_exact_boundaries() {
        assert!(validate_image_count(MAX_IMAGES_PER_REQUEST).is_ok());
        let err = validate_image_count(MAX_IMAGES_PER_REQUEST + 1).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.body.code.as_deref(), Some("invalid_image"));

        assert!(validate_total_vision_soft_tokens([MAX_TOTAL_VISION_SOFT_TOKENS as u32]).is_ok());
        let err = validate_total_vision_soft_tokens([MAX_TOTAL_VISION_SOFT_TOKENS as u32 + 1])
            .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.body.code.as_deref(), Some("invalid_image"));

        assert!(validate_total_vision_soft_tokens([256; 23]).is_ok());
        let err = validate_total_vision_soft_tokens([256; 24]).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.body.code.as_deref(), Some("invalid_image"));
    }
}
