#![forbid(unsafe_code)]

mod decode;
mod error;
mod mel;
mod profile;
mod resample;

use sha2::{Digest, Sha256};

pub use decode::{DecodedMonoAudio, decode_to_mono_f32};
pub use error::AudioDspError;
pub use mel::{extract_mel128_into, extract_mel128_vec};
pub use profile::{
    AudioOutputKind, AudioProfile, DEFAULT_AUDIO_SEQ_LENGTH, DEFAULT_MAX_SAMPLES_16K,
    MAX_AUDIO_INPUT_BYTES, MAX_AUDIO_SAMPLE_RATE, MAX_CHAT_SAMPLES_16K, MEL_BINS, MEL_FFT_LENGTH,
    MEL_FLOOR, MEL_FRAME_LENGTH, MEL_HOP_LENGTH, MEL_PAD_LEFT, MEL_UNFOLD_SIZE,
    MIN_AUDIO_SAMPLE_RATE, PCM16K_SAMPLES_PER_TOKEN, TARGET_SAMPLE_RATE, WARP_MEDIA_AUDIO_MEL128,
    WARP_MEDIA_AUDIO_PCM16K, gcd_u32, max_source_frames_for_cap, mel128_frame_count,
    mel128_soft_tokens, pcm16k_soft_tokens, resampled_len,
};
pub use resample::{resample_to_16k_into, resample_to_16k_vec};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioTargetLayout {
    pub kind: AudioOutputKind,
    pub media_kind_id: u32,
    pub dim0: u32,
    pub dim1: u32,
    pub dim2: u32,
    pub byte_length: usize,
    pub soft_tokens: u32,
    pub num_samples_16k: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessedAudioMeta {
    pub kind: AudioOutputKind,
    pub media_kind_id: u32,
    pub orig_sample_rate: u32,
    pub orig_channels: u16,
    pub num_samples_16k: usize,
    pub dim0: u32,
    pub dim1: u32,
    pub dim2: u32,
    pub byte_length: usize,
    pub soft_tokens: u32,
    pub content_hash: [u8; 16],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessedAudio {
    pub meta: ProcessedAudioMeta,
    pub payload: Vec<u8>,
}

#[must_use]
pub fn compute_content_hash(
    media_kind_id: u32,
    dim0: u32,
    dim1: u32,
    dim2: u32,
    payload: &[u8],
) -> [u8; 16] {
    let mut hasher = Sha256::new();
    hasher.update(media_kind_id.to_le_bytes());
    hasher.update(dim0.to_le_bytes());
    hasher.update(dim1.to_le_bytes());
    hasher.update(dim2.to_le_bytes());
    hasher.update(payload);
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

pub fn preprocess_audio_into<B, E, F>(
    bytes: &[u8],
    profile: &AudioProfile,
    alloc_dst: F,
) -> Result<(ProcessedAudioMeta, B), AudioDspError>
where
    B: AsMut<[u8]>,
    E: Into<AudioDspError>,
    F: FnOnce(AudioTargetLayout, usize) -> Result<B, E>,
{
    profile.validate()?;
    let decoded = decode::decode_to_mono_f32(bytes, profile.max_samples_16k)?;
    let num_samples_16k = resampled_len(
        decoded.samples.len(),
        decoded.sample_rate,
        TARGET_SAMPLE_RATE,
    );

    if num_samples_16k == 0 {
        return Err(AudioDspError::EmptyInput);
    }
    if num_samples_16k > profile.max_samples_16k {
        return Err(AudioDspError::DurationExceeded {
            actual_samples_16k: num_samples_16k as u64,
            max_samples_16k: profile.max_samples_16k,
        });
    }

    let layout = compute_target_layout(profile, num_samples_16k)?;
    let mut dst_buf = alloc_dst(layout, layout.byte_length).map_err(Into::into)?;
    let dst_slice = dst_buf.as_mut();
    if dst_slice.len() != layout.byte_length {
        return Err(AudioDspError::OutputBufferMismatch {
            expected: layout.byte_length,
            actual: dst_slice.len(),
        });
    }

    match profile.output_kind {
        AudioOutputKind::Pcm16k => {
            resample::resample_to_16k_le_bytes_into(
                &decoded.samples,
                decoded.sample_rate,
                dst_slice,
            )?;
        }
        AudioOutputKind::Mel128 => {
            if decoded.sample_rate == TARGET_SAMPLE_RATE {
                mel::extract_mel128_le_bytes_into(&decoded.samples, dst_slice)?;
            } else {
                let mut samples_16k = vec![0.0_f32; num_samples_16k];
                resample::resample_to_16k_into(
                    &decoded.samples,
                    decoded.sample_rate,
                    &mut samples_16k,
                )?;
                mel::extract_mel128_le_bytes_into(&samples_16k, dst_slice)?;
            }
        }
    }

    let content_hash = compute_content_hash(
        layout.media_kind_id,
        layout.dim0,
        layout.dim1,
        layout.dim2,
        dst_slice,
    );

    let meta = ProcessedAudioMeta {
        kind: layout.kind,
        media_kind_id: layout.media_kind_id,
        orig_sample_rate: decoded.sample_rate,
        orig_channels: decoded.orig_channels,
        num_samples_16k,
        dim0: layout.dim0,
        dim1: layout.dim1,
        dim2: layout.dim2,
        byte_length: layout.byte_length,
        soft_tokens: layout.soft_tokens,
        content_hash,
    };

    Ok((meta, dst_buf))
}

pub fn preprocess_audio_to_vec(
    bytes: &[u8],
    profile: &AudioProfile,
) -> Result<ProcessedAudio, AudioDspError> {
    let (meta, payload) = preprocess_audio_into(bytes, profile, |_, len| {
        Ok::<_, AudioDspError>(vec![0u8; len])
    })?;
    Ok(ProcessedAudio { meta, payload })
}

fn compute_target_layout(
    profile: &AudioProfile,
    num_samples_16k: usize,
) -> Result<AudioTargetLayout, AudioDspError> {
    match profile.output_kind {
        AudioOutputKind::Pcm16k => {
            let dim0 = u32::try_from(num_samples_16k).map_err(|_| {
                AudioDspError::Internal("PCM16K sample count exceeds u32".to_owned())
            })?;
            let byte_length = num_samples_16k
                .checked_mul(4)
                .ok_or_else(|| AudioDspError::Internal("PCM16K byte length overflow".to_owned()))?;
            let soft_tokens = pcm16k_soft_tokens(num_samples_16k);
            Ok(AudioTargetLayout {
                kind: AudioOutputKind::Pcm16k,
                media_kind_id: WARP_MEDIA_AUDIO_PCM16K,
                dim0,
                dim1: 1,
                dim2: 4,
                byte_length,
                soft_tokens,
                num_samples_16k,
            })
        }
        AudioOutputKind::Mel128 => {
            let num_mel_frames = mel128_frame_count(num_samples_16k);
            if num_mel_frames == 0 {
                return Err(AudioDspError::AudioTooShort {
                    samples_16k: num_samples_16k,
                    min_samples_16k: MEL_PAD_LEFT + 1,
                });
            }
            let dim0 = u32::try_from(num_mel_frames).map_err(|_| {
                AudioDspError::Internal("MEL128 frame count exceeds u32".to_owned())
            })?;
            let byte_length = num_mel_frames
                .checked_mul(MEL_BINS)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| AudioDspError::Internal("MEL128 byte length overflow".to_owned()))?;
            let soft_tokens = mel128_soft_tokens(num_mel_frames, profile.max_soft_tokens);
            Ok(AudioTargetLayout {
                kind: AudioOutputKind::Mel128,
                media_kind_id: WARP_MEDIA_AUDIO_MEL128,
                dim0,
                dim1: MEL_BINS as u32,
                dim2: 4,
                byte_length,
                soft_tokens,
                num_samples_16k,
            })
        }
    }
}
