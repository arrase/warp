use crate::AudioDspError;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;
pub const MIN_AUDIO_SAMPLE_RATE: u32 = 1_000;
pub const MAX_AUDIO_SAMPLE_RATE: u32 = 384_000;
pub const MAX_AUDIO_INPUT_BYTES: usize = 32 * 1024 * 1024;
pub const DEFAULT_MAX_SAMPLES_16K: usize = 480_000;
pub const MAX_CHAT_SAMPLES_16K: usize = 1_920_000;
pub const PCM16K_SAMPLES_PER_TOKEN: usize = 640;

pub const MEL_FRAME_LENGTH: usize = 320;
pub const MEL_UNFOLD_SIZE: usize = 321;
pub const MEL_HOP_LENGTH: usize = 160;
pub const MEL_PAD_LEFT: usize = 160;
pub const MEL_FFT_LENGTH: usize = 512;
pub const MEL_BINS: usize = 128;
pub const MEL_FLOOR: f64 = 1e-3;
pub const DEFAULT_AUDIO_SEQ_LENGTH: u32 = 750;

pub const WARP_MEDIA_AUDIO_PCM16K: u32 = 2;
pub const WARP_MEDIA_AUDIO_MEL128: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioOutputKind {
    Pcm16k,
    Mel128,
}

impl AudioOutputKind {
    #[must_use]
    pub const fn media_kind_id(self) -> u32 {
        match self {
            Self::Pcm16k => WARP_MEDIA_AUDIO_PCM16K,
            Self::Mel128 => WARP_MEDIA_AUDIO_MEL128,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioProfile {
    pub output_kind: AudioOutputKind,
    pub max_samples_16k: usize,
    pub max_soft_tokens: u32,
}

impl AudioProfile {
    #[must_use]
    pub const fn gemma4_unified_chat() -> Self {
        Self {
            output_kind: AudioOutputKind::Pcm16k,
            max_samples_16k: DEFAULT_MAX_SAMPLES_16K,
            max_soft_tokens: pcm16k_soft_tokens(DEFAULT_MAX_SAMPLES_16K),
        }
    }

    pub fn gemma4_unified_chat_with_max_samples(
        max_samples_16k: usize,
    ) -> Result<Self, AudioDspError> {
        if !(1..=MAX_CHAT_SAMPLES_16K).contains(&max_samples_16k) {
            return Err(AudioDspError::InvalidProfile(format!(
                "max_samples_16k must be in 1..={MAX_CHAT_SAMPLES_16K}, got {max_samples_16k}"
            )));
        }
        Ok(Self {
            output_kind: AudioOutputKind::Pcm16k,
            max_samples_16k,
            max_soft_tokens: pcm16k_soft_tokens(max_samples_16k),
        })
    }

    #[must_use]
    pub const fn embedding_gemma2() -> Self {
        Self {
            output_kind: AudioOutputKind::Mel128,
            max_samples_16k: DEFAULT_MAX_SAMPLES_16K,
            max_soft_tokens: DEFAULT_AUDIO_SEQ_LENGTH,
        }
    }

    pub fn validate(&self) -> Result<(), AudioDspError> {
        if !(1..=MAX_CHAT_SAMPLES_16K).contains(&self.max_samples_16k) {
            return Err(AudioDspError::InvalidProfile(format!(
                "max_samples_16k must be in 1..={MAX_CHAT_SAMPLES_16K}, got {}",
                self.max_samples_16k
            )));
        }
        match self.output_kind {
            AudioOutputKind::Pcm16k => {
                let required_tokens = pcm16k_soft_tokens(self.max_samples_16k);
                if self.max_soft_tokens < required_tokens {
                    return Err(AudioDspError::InvalidProfile(format!(
                        "max_soft_tokens {} is smaller than required {} for {} PCM16K samples",
                        self.max_soft_tokens, required_tokens, self.max_samples_16k
                    )));
                }
            }
            AudioOutputKind::Mel128 => {
                if self.max_soft_tokens == 0 {
                    return Err(AudioDspError::InvalidProfile(
                        "max_soft_tokens must be positive".to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn validate_sample_rate(sample_rate: u32) -> Result<(), AudioDspError> {
    if !(MIN_AUDIO_SAMPLE_RATE..=MAX_AUDIO_SAMPLE_RATE).contains(&sample_rate) {
        return Err(AudioDspError::InvalidFormat(format!(
            "audio sample rate {sample_rate} Hz outside supported range {MIN_AUDIO_SAMPLE_RATE}..={MAX_AUDIO_SAMPLE_RATE} Hz"
        )));
    }
    Ok(())
}

#[must_use]
pub const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Exact source-frame ceiling equivalent to `ceil(src_frames * nf / of) <= max_samples_16k`.
#[must_use]
pub const fn max_source_frames_for_cap(orig_sr: u32, max_samples_16k: usize) -> u64 {
    ((max_samples_16k as u128 * orig_sr as u128) / (TARGET_SAMPLE_RATE as u128)) as u64
}

#[must_use]
pub const fn resampled_len(src_len: usize, orig_sr: u32, new_sr: u32) -> usize {
    if src_len == 0 || orig_sr == 0 || new_sr == 0 {
        return 0;
    }
    let g = gcd_u32(orig_sr, new_sr);
    let of = (orig_sr / g) as u128;
    let nf = (new_sr / g) as u128;
    ((src_len as u128) * nf).div_ceil(of) as usize
}

#[must_use]
pub(crate) const fn resampled_len_u64(src_len: u64, orig_sr: u32, new_sr: u32) -> u64 {
    if src_len == 0 || orig_sr == 0 || new_sr == 0 {
        return 0;
    }
    let g = gcd_u32(orig_sr, new_sr);
    let of = (orig_sr / g) as u128;
    let nf = (new_sr / g) as u128;
    let res = (src_len as u128).saturating_mul(nf).div_ceil(of);
    if res > u64::MAX as u128 {
        u64::MAX
    } else {
        res as u64
    }
}

#[must_use]
pub const fn pcm16k_soft_tokens(samples_16k: usize) -> u32 {
    let tokens = samples_16k.div_ceil(PCM16K_SAMPLES_PER_TOKEN);
    if tokens > u32::MAX as usize {
        u32::MAX
    } else {
        tokens as u32
    }
}

#[must_use]
pub const fn mel128_frame_count(samples_16k: usize) -> usize {
    let min_samples = MEL_UNFOLD_SIZE - MEL_PAD_LEFT;
    if samples_16k < min_samples {
        0
    } else {
        (samples_16k - min_samples) / MEL_HOP_LENGTH + 1
    }
}

#[must_use]
pub const fn mel128_soft_tokens(num_mel_frames: usize, max_soft_tokens: u32) -> u32 {
    if num_mel_frames == 0 {
        return 0;
    }
    let t1 = (num_mel_frames - 1) / 2 + 1;
    let t2 = (t1 - 1) / 2 + 1;
    if t2 > max_soft_tokens as usize {
        max_soft_tokens
    } else {
        t2 as u32
    }
}
