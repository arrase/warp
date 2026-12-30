use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use http::StatusCode;
use rayon::prelude::*;
use warp_media_audio::{
    AudioDspError, AudioProfile, MAX_AUDIO_INPUT_BYTES, ProcessedAudio, preprocess_audio_to_vec,
};
use warp_media_image::{
    ImageDspError, ImageProfile, MAX_INPUT_BYTES, ProcessedImage, preprocess_image_to_vec,
};
use warp_media_pool::{MediaPool, MediaPoolError};
use warp_security::ApiError;
use warp_tokenizer::InputAudioPart;

const DATA_SCHEME_PREFIX: &str = "data:";
const CLIENT_CLOSED_REQUEST_STATUS: u16 = 499;

/// Default virtual size of the engine's `media_embed_arena` (32 MiB BF16 for Gemma 4 / EmbeddingGemma2).
pub const MEDIA_EMBED_ARENA_VA_BYTES: usize = 32 * 1024 * 1024;
/// Default virtual size of Qwen4's `media_embed_arena` (128 MiB BF16, supporting up to 32,768 tokens at E=2048).
pub const QWEN4_MEDIA_EMBED_ARENA_VA_BYTES: usize = 128 * 1024 * 1024;
/// Maximum combined media items (images + audio clips) permitted in a single multimodal chat
/// request (matches engine `kMaxMultimodalSpans`).
pub const MAX_MEDIA_ITEMS_PER_REQUEST: usize = 64;

/// Dynamic per-model maximum combined multimodal soft tokens (images + audio) that fit in
/// `media_embed_arena_bytes` of BF16 (`hidden_size * 2` bytes/token).
#[must_use]
pub const fn max_multimodal_soft_tokens_for_arena(
    hidden_size: u32,
    media_embed_arena_bytes: usize,
) -> usize {
    let bytes_per_token = (hidden_size as usize).saturating_mul(2);
    if bytes_per_token == 0 {
        return 0;
    }
    media_embed_arena_bytes / bytes_per_token
}

/// Dynamic per-model maximum combined multimodal soft tokens for the default 32 MiB BF16
/// `media_embed_arena`: `4,369` for `12b` (`E = 3840`), `5,957` for `26b` (`E = 2816`).
#[must_use]
pub const fn max_multimodal_soft_tokens(hidden_size: u32) -> usize {
    max_multimodal_soft_tokens_for_arena(hidden_size, MEDIA_EMBED_ARENA_VA_BYTES)
}

pub fn validate_media_item_count(image_count: usize, audio_count: usize) -> Result<(), ApiError> {
    let total = image_count.saturating_add(audio_count);
    if total > MAX_MEDIA_ITEMS_PER_REQUEST {
        let msg = format!(
            "request contains {total} media items ({image_count} images, {audio_count} audio clips), exceeding maximum {MAX_MEDIA_ITEMS_PER_REQUEST}"
        );
        return Err(media_limit_error(image_count > 0, audio_count > 0, msg));
    }
    Ok(())
}

pub fn validate_total_multimodal_soft_tokens(
    image_soft_tokens: &[u32],
    audio_soft_tokens: &[u32],
    hidden_size: u32,
    media_embed_arena_bytes: usize,
) -> Result<(), ApiError> {
    let max_tokens = max_multimodal_soft_tokens_for_arena(hidden_size, media_embed_arena_bytes);
    let total: u64 = image_soft_tokens
        .iter()
        .chain(audio_soft_tokens.iter())
        .copied()
        .map(u64::from)
        .sum();
    if total > max_tokens as u64 {
        let msg = format!(
            "total multimodal soft tokens ({total}) exceeds maximum {max_tokens} for hidden_size={hidden_size}"
        );
        return Err(media_limit_error(
            !image_soft_tokens.is_empty(),
            !audio_soft_tokens.is_empty(),
            msg,
        ));
    }
    Ok(())
}

fn media_limit_error(has_images: bool, has_audio: bool, msg: String) -> ApiError {
    match (has_images, has_audio) {
        (true, false) => ApiError::invalid_image(msg),
        (false, true) => ApiError::invalid_audio(msg),
        _ => ApiError::bad_request_with_code(msg, "invalid_media"),
    }
}

fn starts_with_ascii_ignore_case(haystack: &str, prefix: &str) -> bool {
    haystack
        .as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
}

fn has_remote_or_file_scheme(raw: &str) -> bool {
    starts_with_ascii_ignore_case(raw, "http://")
        || starts_with_ascii_ignore_case(raw, "https://")
        || starts_with_ascii_ignore_case(raw, "file://")
}

/// Validates an inline `data:image/<subtype>;base64,<payload>` URL without allocating
/// the decoded buffer, returning `(base64_payload, exact_decoded_len)`.
pub fn parse_inline_image_url(raw_url: &str) -> Result<(&str, usize), ApiError> {
    let url = raw_url.trim();
    if !starts_with_ascii_ignore_case(url, DATA_SCHEME_PREFIX) {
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

    let decoded_len = exact_base64_decoded_len(
        payload,
        MAX_INPUT_BYTES,
        "image",
        ApiError::invalid_image,
        ApiError::image_too_large,
    )?;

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

/// Validates an inline raw Base64 `input_audio` payload and optional format hint without
/// allocating the decoded buffer, returning `(base64_payload, exact_decoded_len)`.
pub fn parse_inline_audio_input<'a>(
    data: &'a str,
    format: Option<&str>,
) -> Result<(&'a str, usize), ApiError> {
    let payload = data.trim();
    if has_remote_or_file_scheme(payload) {
        return Err(ApiError::unsupported_media_source(
            "only inline base64 audio payloads are supported; http://, https://, and file:// URLs are not permitted",
        ));
    }
    if starts_with_ascii_ignore_case(payload, DATA_SCHEME_PREFIX) {
        return Err(ApiError::invalid_audio(
            "input_audio.data must be raw base64 without a data: URI prefix",
        ));
    }

    if let Some(fmt) = format {
        validate_audio_format_hint(fmt)?;
    }

    let decoded_len = exact_base64_decoded_len(
        payload,
        MAX_AUDIO_INPUT_BYTES,
        "audio",
        ApiError::invalid_audio,
        ApiError::audio_too_large,
    )?;

    Ok((payload, decoded_len))
}

/// Resolves an inline raw Base64 `input_audio` payload into raw encoded audio bytes,
/// enforcing the `MAX_AUDIO_INPUT_BYTES` (`32 MiB`) decoded limit before allocation.
pub fn resolve_inline_audio_input(data: &str, format: Option<&str>) -> Result<Vec<u8>, ApiError> {
    let (payload, decoded_len) = parse_inline_audio_input(data, format)?;
    let mut decoded = Vec::with_capacity(decoded_len);
    STANDARD
        .decode_vec(payload, &mut decoded)
        .map_err(|err| ApiError::invalid_audio(format!("invalid base64 audio payload: {err}")))?;
    if decoded.len() > MAX_AUDIO_INPUT_BYTES {
        return Err(ApiError::audio_too_large(format!(
            "decoded audio size {} bytes exceeds maximum {MAX_AUDIO_INPUT_BYTES} bytes",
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
        ImageDspError::EmptyInput
        | ImageDspError::CorruptExif(_)
        | ImageDspError::Decode(_)
        | ImageDspError::InvalidProfile(_) => ApiError::invalid_image(err.to_string()),
        ImageDspError::PoolClosed => {
            ApiError::capacity_exceeded("media processing pool is unavailable")
        }
        ImageDspError::Cancelled => request_cancelled_error("media processing cancelled"),
        ImageDspError::OutputBufferMismatch { .. } | ImageDspError::Internal(_) => {
            ApiError::internal(err.to_string())
        }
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
        AudioDspError::Cancelled => request_cancelled_error("audio processing cancelled"),
        AudioDspError::InvalidProfile(_)
        | AudioDspError::OutputBufferMismatch { .. }
        | AudioDspError::Internal(_) => ApiError::internal(err.to_string()),
    }
}

fn request_cancelled_error(message: &str) -> ApiError {
    ApiError::new(
        StatusCode::from_u16(CLIENT_CLOSED_REQUEST_STATUS).expect("valid HTTP 499 status"),
        "request_cancelled",
        message,
        None,
        Some("request_cancelled".to_owned()),
    )
}

fn map_media_pool_error(err: MediaPoolError) -> ApiError {
    match err {
        MediaPoolError::PoolClosed => {
            ApiError::capacity_exceeded("media processing pool is unavailable")
        }
        MediaPoolError::Cancelled => request_cancelled_error("media processing cancelled"),
        MediaPoolError::Internal(msg) => ApiError::internal(msg),
    }
}

enum MediaPoolRunError {
    Api(ApiError),
    Pool(MediaPoolError),
}

impl From<MediaPoolError> for MediaPoolRunError {
    fn from(err: MediaPoolError) -> Self {
        Self::Pool(err)
    }
}

impl MediaPoolRunError {
    fn into_api_error(self) -> ApiError {
        match self {
            Self::Api(err) => err,
            Self::Pool(err) => map_media_pool_error(err),
        }
    }
}

struct CancelFlagGuard(Arc<AtomicBool>);

impl Drop for CancelFlagGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[derive(Debug, Clone)]
pub struct ProcessedMultimodalInputs {
    pub images: Vec<ProcessedImage>,
    pub audios: Vec<ProcessedAudio>,
}

enum WorkItem {
    Audio(usize),
    Image(usize),
}

enum WorkOutcome {
    Audio(usize, ProcessedAudio),
    Image(usize, ProcessedImage),
    SiblingAborted,
}

/// Validates all inline image URLs and raw Base64 audio inputs upfront (zero allocation on
/// oversized/remote/unsupported items), then decodes and preprocesses every image and audio
/// clip concurrently on `pool` (Gate D winner: audio-first unified `par_iter` sharing one
/// `CancelFlagGuard` + sibling-abort flag, preserving exact per-modality order).
pub async fn preprocess_inline_multimodal(
    pool: &MediaPool,
    image_urls: Vec<String>,
    audio_inputs: Vec<InputAudioPart>,
    vision_profile: Option<ImageProfile>,
    audio_profile: Option<AudioProfile>,
    hidden_size: u32,
    media_embed_arena_bytes: usize,
) -> Result<ProcessedMultimodalInputs, ApiError> {
    if image_urls.is_empty() && audio_inputs.is_empty() {
        return Ok(ProcessedMultimodalInputs {
            images: Vec::new(),
            audios: Vec::new(),
        });
    }
    validate_media_item_count(image_urls.len(), audio_inputs.len())?;

    if !image_urls.is_empty() && vision_profile.is_none() {
        return Err(ApiError::bad_request_param(
            "model does not support image inputs",
            "messages",
            "vision_not_supported",
        ));
    }
    if !audio_inputs.is_empty() && audio_profile.is_none() {
        return Err(ApiError::audio_not_supported(
            "model does not support audio inputs",
        ));
    }

    for url in &image_urls {
        parse_inline_image_url(url)?;
    }
    for audio in &audio_inputs {
        parse_inline_audio_input(&audio.data, audio.format.as_deref())?;
    }

    let cancelled = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelFlagGuard(Arc::clone(&cancelled));

    let processed = pool
        .run(move |is_cancelled| {
            if is_cancelled() || cancelled.load(Ordering::Acquire) {
                return Err(MediaPoolRunError::Pool(MediaPoolError::Cancelled));
            }
            preprocess_multimodal_batch(
                &image_urls,
                &audio_inputs,
                vision_profile,
                audio_profile,
                &cancelled,
            )
            .map_err(MediaPoolRunError::Api)
        })
        .await
        .map_err(MediaPoolRunError::into_api_error)?;

    let img_counts: Vec<u32> = processed
        .images
        .iter()
        .map(|img| img.meta.soft_tokens)
        .collect();
    let aud_counts: Vec<u32> = processed
        .audios
        .iter()
        .map(|aud| aud.meta.soft_tokens)
        .collect();
    validate_total_multimodal_soft_tokens(
        &img_counts,
        &aud_counts,
        hidden_size,
        media_embed_arena_bytes,
    )?;

    Ok(processed)
}

/// Validates and preprocesses inline image URLs on `pool` (reusable helper seam).
pub async fn preprocess_inline_image_urls(
    pool: &MediaPool,
    image_urls: Vec<String>,
    profile: ImageProfile,
    hidden_size: u32,
    media_embed_arena_bytes: usize,
) -> Result<Vec<ProcessedImage>, ApiError> {
    let out = preprocess_inline_multimodal(
        pool,
        image_urls,
        Vec::new(),
        Some(profile),
        None,
        hidden_size,
        media_embed_arena_bytes,
    )
    .await?;
    Ok(out.images)
}

/// Validates and preprocesses inline raw Base64 audio inputs on `pool` (reusable helper seam
/// for `/v1/chat/completions` and Phase 25 `/v1/responses`).
pub async fn preprocess_inline_audio_inputs(
    pool: &MediaPool,
    audio_inputs: Vec<InputAudioPart>,
    profile: AudioProfile,
    hidden_size: u32,
    media_embed_arena_bytes: usize,
) -> Result<Vec<ProcessedAudio>, ApiError> {
    let out = preprocess_inline_multimodal(
        pool,
        Vec::new(),
        audio_inputs,
        None,
        Some(profile),
        hidden_size,
        media_embed_arena_bytes,
    )
    .await?;
    Ok(out.audios)
}

fn preprocess_multimodal_batch(
    image_urls: &[String],
    audio_inputs: &[InputAudioPart],
    vision_profile: Option<ImageProfile>,
    audio_profile: Option<AudioProfile>,
    cancelled: &AtomicBool,
) -> Result<ProcessedMultimodalInputs, ApiError> {
    let total = image_urls.len() + audio_inputs.len();
    let sibling_failed = AtomicBool::new(false);

    if total == 1 {
        if let Some(audio) = audio_inputs.first() {
            let profile = audio_profile.expect("audio profile validated");
            let processed =
                decode_and_preprocess_audio(audio, profile, cancelled, &sibling_failed)?
                    .ok_or_else(|| request_cancelled_error("audio processing cancelled"))?;
            return Ok(ProcessedMultimodalInputs {
                images: Vec::new(),
                audios: vec![processed],
            });
        }
        let profile = vision_profile.expect("vision profile validated");
        let processed =
            decode_and_preprocess_image(&image_urls[0], profile, cancelled, &sibling_failed)?
                .ok_or_else(|| request_cancelled_error("media processing cancelled"))?;
        return Ok(ProcessedMultimodalInputs {
            images: vec![processed],
            audios: Vec::new(),
        });
    }

    // Schedule longer audio clips ahead of images so worker threads overlap audio resampling
    // with image decode/bicubic resize without tail stragglers (Empirical A/B Gate D winner).
    let mut work = Vec::with_capacity(total);
    for idx in 0..audio_inputs.len() {
        work.push(WorkItem::Audio(idx));
    }
    for idx in 0..image_urls.len() {
        work.push(WorkItem::Image(idx));
    }

    let outcomes: Vec<Result<WorkOutcome, ApiError>> = work
        .par_iter()
        .map(|item| {
            if cancelled.load(Ordering::Acquire) {
                return Err(request_cancelled_error("media processing cancelled"));
            }
            if sibling_failed.load(Ordering::Acquire) {
                return Ok(WorkOutcome::SiblingAborted);
            }
            match *item {
                WorkItem::Audio(idx) => {
                    let profile = audio_profile.expect("audio profile validated");
                    match decode_and_preprocess_audio(
                        &audio_inputs[idx],
                        profile,
                        cancelled,
                        &sibling_failed,
                    ) {
                        Ok(Some(aud)) => Ok(WorkOutcome::Audio(idx, aud)),
                        Ok(None) => Ok(WorkOutcome::SiblingAborted),
                        Err(err) => {
                            sibling_failed.store(true, Ordering::Release);
                            Err(err)
                        }
                    }
                }
                WorkItem::Image(idx) => {
                    let profile = vision_profile.expect("vision profile validated");
                    match decode_and_preprocess_image(
                        &image_urls[idx],
                        profile,
                        cancelled,
                        &sibling_failed,
                    ) {
                        Ok(Some(img)) => Ok(WorkOutcome::Image(idx, img)),
                        Ok(None) => Ok(WorkOutcome::SiblingAborted),
                        Err(err) => {
                            sibling_failed.store(true, Ordering::Release);
                            Err(err)
                        }
                    }
                }
            }
        })
        .collect();

    if cancelled.load(Ordering::Acquire) {
        return Err(request_cancelled_error("media processing cancelled"));
    }

    let mut image_slots: Vec<Option<ProcessedImage>> = vec![None; image_urls.len()];
    let mut audio_slots: Vec<Option<ProcessedAudio>> = vec![None; audio_inputs.len()];

    for outcome in outcomes {
        match outcome? {
            WorkOutcome::Image(idx, img) => image_slots[idx] = Some(img),
            WorkOutcome::Audio(idx, aud) => audio_slots[idx] = Some(aud),
            WorkOutcome::SiblingAborted => {}
        }
    }

    let images = image_slots
        .into_iter()
        .map(|opt| {
            opt.ok_or_else(|| ApiError::internal("missing processed image slot after batch"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let audios = audio_slots
        .into_iter()
        .map(|opt| {
            opt.ok_or_else(|| ApiError::internal("missing processed audio slot after batch"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    Ok(ProcessedMultimodalInputs { images, audios })
}

fn decode_and_preprocess_image(
    url: &str,
    profile: ImageProfile,
    cancelled: &AtomicBool,
    sibling_failed: &AtomicBool,
) -> Result<Option<ProcessedImage>, ApiError> {
    if cancelled.load(Ordering::Acquire) {
        return Err(map_image_dsp_error(ImageDspError::Cancelled));
    }
    if sibling_failed.load(Ordering::Acquire) {
        return Ok(None);
    }
    let bytes = resolve_inline_image_url(url)?;
    if cancelled.load(Ordering::Acquire) {
        return Err(map_image_dsp_error(ImageDspError::Cancelled));
    }
    if sibling_failed.load(Ordering::Acquire) {
        return Ok(None);
    }
    preprocess_image_to_vec(&bytes, &profile)
        .map(Some)
        .map_err(map_image_dsp_error)
}

fn decode_and_preprocess_audio(
    input: &InputAudioPart,
    profile: AudioProfile,
    cancelled: &AtomicBool,
    sibling_failed: &AtomicBool,
) -> Result<Option<ProcessedAudio>, ApiError> {
    if cancelled.load(Ordering::Acquire) {
        return Err(map_audio_dsp_error(AudioDspError::Cancelled));
    }
    if sibling_failed.load(Ordering::Acquire) {
        return Ok(None);
    }
    let bytes = resolve_inline_audio_input(&input.data, input.format.as_deref())?;
    if cancelled.load(Ordering::Acquire) {
        return Err(map_audio_dsp_error(AudioDspError::Cancelled));
    }
    if sibling_failed.load(Ordering::Acquire) {
        return Ok(None);
    }
    preprocess_audio_to_vec(&bytes, &profile)
        .map(Some)
        .map_err(map_audio_dsp_error)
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

fn validate_audio_format_hint(raw_format: &str) -> Result<(), ApiError> {
    let fmt = raw_format.trim().to_ascii_lowercase();
    match fmt.as_str() {
        "wav" | "wave" | "mp3" | "mpeg" | "flac" | "ogg" | "oga" | "vorbis" | "m4a" | "mp4"
        | "aac" | "aac-lc" | "aac_lc" => Ok(()),
        "opus" | "ogg-opus" | "ogg_opus" | "webm-opus" | "webm_opus" | "he-aac" | "he_aac"
        | "heaac" | "he-aacv2" | "he_aacv2" | "heaacv2" | "aac+" | "aacp" | "eaac+" | "wma"
        | "alac" | "ac3" | "eac3" | "dts" | "amr" | "speex" | "webm" | "aiff" | "aif" => Err(
            ApiError::unsupported_audio_codec(format!("unsupported audio codec/format '{fmt}'")),
        ),
        "" => Err(ApiError::invalid_audio(
            "input_audio.format must not be empty when specified",
        )),
        other => Err(ApiError::invalid_audio(format!(
            "unrecognized input_audio.format '{other}'"
        ))),
    }
}

fn exact_base64_decoded_len(
    payload: &str,
    max_bytes: usize,
    media_label: &str,
    invalid_err: fn(String) -> ApiError,
    too_large_err: fn(String) -> ApiError,
) -> Result<usize, ApiError> {
    let bytes = payload.as_bytes();
    if bytes.is_empty() {
        return Err(invalid_err(format!("empty base64 {media_label} payload")));
    }

    // `base64::decoded_len_estimate` overestimates by at most 5 bytes due to rounding/padding;
    // reject obviously oversized inputs before any further inspection.
    if base64::decoded_len_estimate(bytes.len()) > max_bytes.saturating_add(6) {
        return Err(too_large_err(format!(
            "decoded {media_label} exceeds maximum {max_bytes} bytes"
        )));
    }

    if !bytes.len().is_multiple_of(4) {
        return Err(invalid_err(format!(
            "invalid base64 {media_label} payload length"
        )));
    }

    let pad = if bytes.ends_with(b"==") {
        2
    } else if bytes.ends_with(b"=") {
        1
    } else {
        0
    };

    let decoded_len = (bytes.len() / 4)
        .checked_mul(3)
        .and_then(|n| n.checked_sub(pad))
        .ok_or_else(|| too_large_err(format!("base64 {media_label} payload size overflow")))?;

    if decoded_len > max_bytes {
        return Err(too_large_err(format!(
            "decoded {media_label} size {decoded_len} bytes exceeds maximum {max_bytes} bytes"
        )));
    }

    Ok(decoded_len)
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
    fn parse_inline_audio_validates_raw_base64_schemes_and_format_hints() {
        for remote in [
            "http://example.com/a.wav",
            "https://example.com/a.mp3",
            "HTTP://127.0.0.1/a.wav",
            "file:///tmp/a.wav",
        ] {
            let err = parse_inline_audio_input(remote, Some("wav")).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert_eq!(err.body.code.as_deref(), Some("unsupported_media_source"));
        }

        for data_uri in [
            "data:audio/wav;base64,AAAA",
            "DATA:audio/mp3;base64,AAAA",
            "data:;base64,AAAA",
        ] {
            let err = parse_inline_audio_input(data_uri, Some("wav")).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert_eq!(err.body.code.as_deref(), Some("invalid_audio"));
        }

        for unsupported_fmt in ["opus", "OPUS", "he-aac", "he_aac", "heaac", "he-aacv2"] {
            let err = parse_inline_audio_input("AAAA", Some(unsupported_fmt)).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert_eq!(err.body.code.as_deref(), Some("unsupported_audio_codec"));
        }

        for bad_fmt in ["", "   ", "png", "txt", "bogus"] {
            let err = parse_inline_audio_input("AAAA", Some(bad_fmt)).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert_eq!(err.body.code.as_deref(), Some("invalid_audio"));
        }

        for ok_fmt in [
            None,
            Some("wav"),
            Some("MP3"),
            Some("flac"),
            Some("ogg"),
            Some("m4a"),
            Some("mp4"),
            Some("aac"),
            Some("aac-lc"),
        ] {
            let (payload, len) = parse_inline_audio_input("  AAAA  ", ok_fmt).expect("valid audio");
            assert_eq!(payload, "AAAA");
            assert_eq!(len, 3);
        }

        // Base64 payload starting with '/' is valid raw base64 and must not be treated as a path.
        let (_, len) = parse_inline_audio_input("/AAA", None).expect("leading slash base64");
        assert_eq!(len, 3);
    }

    #[test]
    fn multibyte_utf8_straddling_scheme_prefix_offsets_never_panics() {
        // UTF-8 byte boundaries:
        // - "ééé"   (6 B): offset 5 ("data:") is mid-char.
        // - "éééé"  (8 B): offsets 5 ("data:") and 7 ("http://", "file://") are mid-char.
        // - "ééééé" (10 B): offsets 5 and 7 are mid-char; length is not a multiple of 4.
        // - "aéééé" (9 B): offset 8 ("https://") is mid-char.
        // - "€€€"   (9 B): offsets 5, 7, and 8 are all mid-char.
        for s in ["ééé", "éééé", "ééééé", "aéééé", "€€€"] {
            assert!(!starts_with_ascii_ignore_case(s, DATA_SCHEME_PREFIX));
            assert!(!has_remote_or_file_scheme(s));
        }

        for img_uri in ["ééé", "€€€"] {
            let err = parse_inline_image_url(img_uri).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert_eq!(err.body.code.as_deref(), Some("unsupported_media_source"));
        }

        // "éééé" is 8 UTF-8 bytes (a multiple of 4), so O(1) pre-validation passes without
        // panicking on byte offsets 5/7, and base64 decoding rejects it with HTTP 400 invalid_audio.
        let (payload, len) =
            parse_inline_audio_input("éééé", Some("wav")).expect("8-byte pre-check passes");
        assert_eq!(payload, "éééé");
        assert_eq!(len, 6);
        let err = resolve_inline_audio_input("éééé", Some("wav")).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.body.code.as_deref(), Some("invalid_audio"));

        for audio_data in ["ééééé", "aéééé", "€€€"] {
            let err = parse_inline_audio_input(audio_data, Some("wav")).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
            assert_eq!(err.body.code.as_deref(), Some("invalid_audio"));
        }
    }

    #[test]
    fn exact_32_mib_boundary_enforced_pre_allocation_for_image_and_audio() {
        // 32 MiB = 33_554_432 bytes -> 44_739_244 base64 chars with 1 trailing '='.
        let mut exact_32m_b64 = String::with_capacity(44_739_244);
        exact_32m_b64.extend(std::iter::repeat_n('A', 44_739_243));
        exact_32m_b64.push('=');

        let exact_img_uri = format!("data:image/png;base64,{exact_32m_b64}");
        let (_, len) = parse_inline_image_url(&exact_img_uri).expect("exact 32 MiB image passes");
        assert_eq!(len, MAX_INPUT_BYTES);

        let (_, aud_len) =
            parse_inline_audio_input(&exact_32m_b64, Some("wav")).expect("exact 32 MiB audio");
        assert_eq!(aud_len, MAX_AUDIO_INPUT_BYTES);

        // 32 MiB + 1 B = 33_554_433 bytes -> 44_739_244 base64 chars with 0 trailing '='.
        let mut over_by_one_b64 = String::with_capacity(44_739_244);
        over_by_one_b64.extend(std::iter::repeat_n('A', 44_739_244));

        let over_img_uri = format!("data:image/png;base64,{over_by_one_b64}");
        let err = parse_inline_image_url(&over_img_uri).unwrap_err();
        assert_eq!(err.status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(err.body.code.as_deref(), Some("image_too_large"));

        let err = parse_inline_audio_input(&over_by_one_b64, Some("wav")).unwrap_err();
        assert_eq!(err.status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(err.body.code.as_deref(), Some("audio_too_large"));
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
            map_image_dsp_error(ImageDspError::InvalidProfile(
                "aspect ratio exceeds max_aspect_ratio=200".into()
            ))
            .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            map_image_dsp_error(ImageDspError::InvalidProfile(
                "aspect ratio exceeds max_aspect_ratio=200".into()
            ))
            .body
            .code
            .as_deref(),
            Some("invalid_image")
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
    fn dynamic_soft_token_and_combined_media_count_caps_enforce_exact_boundaries() {
        assert_eq!(max_multimodal_soft_tokens(3840), 4_369);
        assert_eq!(max_multimodal_soft_tokens(2816), 5_957);
        assert_eq!(max_multimodal_soft_tokens(0), 0);
        assert_eq!(
            max_multimodal_soft_tokens_for_arena(2048, QWEN4_MEDIA_EMBED_ARENA_VA_BYTES),
            32_768
        );

        assert!(validate_media_item_count(MAX_MEDIA_ITEMS_PER_REQUEST, 0).is_ok());
        assert!(validate_media_item_count(32, 32).is_ok());
        let err = validate_media_item_count(MAX_MEDIA_ITEMS_PER_REQUEST + 1, 0).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.body.code.as_deref(), Some("invalid_image"));

        let err = validate_media_item_count(0, MAX_MEDIA_ITEMS_PER_REQUEST + 1).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.body.code.as_deref(), Some("invalid_audio"));

        let err = validate_media_item_count(40, 25).unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.body.code.as_deref(), Some("invalid_media"));

        // 12b (E=3840, 32 MiB): 4,369 combined image + audio tokens allowed; 4,370 rejected.
        assert!(
            validate_total_multimodal_soft_tokens(
                &[280, 280],
                &[750, 750],
                3840,
                MEDIA_EMBED_ARENA_VA_BYTES
            )
            .is_ok()
        );
        assert!(
            validate_total_multimodal_soft_tokens(
                &[3619],
                &[750],
                3840,
                MEDIA_EMBED_ARENA_VA_BYTES
            )
            .is_ok()
        );
        let err = validate_total_multimodal_soft_tokens(
            &[3620],
            &[750],
            3840,
            MEDIA_EMBED_ARENA_VA_BYTES,
        )
        .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.body.code.as_deref(), Some("invalid_media"));

        // 26b (E=2816, 32 MiB): 5,957 allowed; 5,958 rejected.
        assert!(
            validate_total_multimodal_soft_tokens(&[5_957], &[], 2816, MEDIA_EMBED_ARENA_VA_BYTES)
                .is_ok()
        );
        let err =
            validate_total_multimodal_soft_tokens(&[5_958], &[], 2816, MEDIA_EMBED_ARENA_VA_BYTES)
                .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.body.code.as_deref(), Some("invalid_image"));

        // qwen4:35b-a3b (E=2048, 128 MiB): 16,384-token (4096x4096) and 32,768 allowed; 32,769 rejected.
        assert!(
            validate_total_multimodal_soft_tokens(
                &[16_384, 16_384],
                &[],
                2048,
                QWEN4_MEDIA_EMBED_ARENA_VA_BYTES
            )
            .is_ok()
        );
        let err = validate_total_multimodal_soft_tokens(
            &[32_769],
            &[],
            2048,
            QWEN4_MEDIA_EMBED_ARENA_VA_BYTES,
        )
        .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.body.code.as_deref(), Some("invalid_image"));
    }
}
