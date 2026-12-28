use std::io::Cursor;

use symphonia::core::audio::conv::FromSample;
use symphonia::core::audio::sample::Sample;
use symphonia::core::audio::{Audio, AudioBuffer, GenericAudioBufferRef};
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::well_known::profiles::CODEC_PROFILE_AAC_LC;
use symphonia::core::codecs::audio::well_known::{
    CODEC_ID_AAC, CODEC_ID_OPUS, CODEC_ID_PCM_ALAW, CODEC_ID_PCM_F32BE, CODEC_ID_PCM_F32LE,
    CODEC_ID_PCM_F64BE, CODEC_ID_PCM_F64LE, CODEC_ID_PCM_MULAW, CODEC_ID_PCM_S8,
    CODEC_ID_PCM_S16BE, CODEC_ID_PCM_S16LE, CODEC_ID_PCM_S24BE, CODEC_ID_PCM_S24LE,
    CODEC_ID_PCM_S32BE, CODEC_ID_PCM_S32LE, CODEC_ID_PCM_U8, CODEC_ID_PCM_U16BE,
    CODEC_ID_PCM_U16LE, CODEC_ID_PCM_U24BE, CODEC_ID_PCM_U24LE, CODEC_ID_PCM_U32BE,
    CODEC_ID_PCM_U32LE,
};
use symphonia::core::codecs::audio::{AudioCodecId, AudioCodecParameters, AudioDecoderOptions};
use symphonia::core::common::Limit;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::well_known::{
    FORMAT_ID_FLAC, FORMAT_ID_ISOMP4, FORMAT_ID_MP3, FORMAT_ID_OGG, FORMAT_ID_WAVE,
};
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{
    BitReaderLtr, FiniteBitStream, MediaSourceStream, MediaSourceStreamOptions, ReadBitsLtr,
};
use symphonia::core::meta::MetadataOptions;
use symphonia::default::{get_codecs, get_probe};

use crate::AudioDspError;
use crate::profile::{
    MAX_AUDIO_INPUT_BYTES, TARGET_SAMPLE_RATE, max_source_frames_for_cap, resampled_len_u64,
    validate_sample_rate,
};

const INITIAL_MONO_RESERVE_CAP: usize = 65_536;

const MPEG4_SAMPLE_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

#[derive(Debug, Clone)]
pub struct DecodedMonoAudio {
    pub sample_rate: u32,
    pub orig_channels: u16,
    pub samples: Vec<f32>,
}

struct DecodeStreamState {
    is_aac: bool,
    pcm_sample_bytes: Option<usize>,
    authoritative_num_frames: bool,
    declared_frames: Option<u64>,
    max_samples_16k: usize,
    expected_rate: Option<u32>,
    expected_channels: Option<usize>,
    max_src_frames: Option<u64>,
    first_packet_checked: bool,
}

impl DecodeStreamState {
    fn check_declared_duration(&self) -> Result<(), AudioDspError> {
        if self.authoritative_num_frames
            && let (Some(sr), Some(cap), Some(n_frames)) = (
                self.expected_rate,
                self.max_src_frames,
                self.declared_frames,
            )
            && n_frames > cap
        {
            return Err(AudioDspError::DurationExceeded {
                actual_samples_16k: resampled_len_u64(n_frames, sr, TARGET_SAMPLE_RATE),
                max_samples_16k: self.max_samples_16k,
            });
        }
        Ok(())
    }

    fn validate_packet_spec(
        &mut self,
        pkt_data_len: usize,
        pkt_rate: u32,
        pkt_channels: usize,
    ) -> Result<(), AudioDspError> {
        validate_sample_rate(pkt_rate)?;
        if pkt_channels == 0 {
            return Err(AudioDspError::InvalidFormat(
                "decoded packet has 0 channels".to_owned(),
            ));
        }
        self.validate_pcm_alignment(pkt_data_len, pkt_channels)?;
        self.validate_or_init_rate(pkt_rate)?;
        self.validate_or_init_channels(pkt_channels)?;
        self.first_packet_checked = true;
        Ok(())
    }

    fn validate_pcm_alignment(
        &self,
        pkt_data_len: usize,
        pkt_channels: usize,
    ) -> Result<(), AudioDspError> {
        if let Some(bps) = self.pcm_sample_bytes {
            let frame_bytes = bps.checked_mul(pkt_channels).ok_or_else(|| {
                AudioDspError::InvalidFormat("PCM frame byte size overflow".to_owned())
            })?;
            if !pkt_data_len.is_multiple_of(frame_bytes) {
                return Err(AudioDspError::Decode(
                    "truncated PCM audio frame".to_owned(),
                ));
            }
        }
        Ok(())
    }

    fn validate_or_init_rate(&mut self, pkt_rate: u32) -> Result<(), AudioDspError> {
        if let Some(exp_rate) = self.expected_rate {
            if pkt_rate == exp_rate {
                return Ok(());
            }
            if self.is_aac && !self.first_packet_checked {
                return Err(AudioDspError::UnsupportedCodec(format!(
                    "AAC sample rate mismatch (container {exp_rate} Hz vs decoded {pkt_rate} Hz)"
                )));
            }
            return Err(AudioDspError::Decode(format!(
                "mid-stream sample rate changed from {exp_rate} Hz to {pkt_rate} Hz"
            )));
        }

        self.expected_rate = Some(pkt_rate);
        self.max_src_frames = Some(max_source_frames_for_cap(pkt_rate, self.max_samples_16k));
        self.check_declared_duration()
    }

    fn validate_or_init_channels(&mut self, pkt_channels: usize) -> Result<(), AudioDspError> {
        if let Some(exp_ch) = self.expected_channels {
            if pkt_channels != exp_ch {
                return Err(AudioDspError::Decode(format!(
                    "mid-stream channel count changed from {exp_ch} to {pkt_channels}"
                )));
            }
        } else {
            self.expected_channels = Some(pkt_channels);
        }
        Ok(())
    }

    fn check_streaming_cap(
        &self,
        current_frames: usize,
        pkt_frames: usize,
        pkt_rate: u32,
    ) -> Result<(), AudioDspError> {
        let cap = self.max_src_frames.unwrap_or(0);
        let new_total = (current_frames as u64)
            .checked_add(pkt_frames as u64)
            .ok_or(AudioDspError::DurationExceeded {
                actual_samples_16k: u64::MAX,
                max_samples_16k: self.max_samples_16k,
            })?;
        if new_total > cap {
            return Err(AudioDspError::DurationExceeded {
                actual_samples_16k: resampled_len_u64(new_total, pkt_rate, TARGET_SAMPLE_RATE),
                max_samples_16k: self.max_samples_16k,
            });
        }
        Ok(())
    }
}

fn validate_eof_stream(
    format_id: symphonia::core::formats::FormatId,
    has_mp3_xing_lame: bool,
    declared_frames: Option<u64>,
    decoded_frames: usize,
    bytes: &[u8],
) -> Result<(), AudioDspError> {
    if format_id == FORMAT_ID_WAVE
        && let Some(expected) = declared_frames
        && (decoded_frames as u64) != expected
    {
        return Err(AudioDspError::Decode(format!(
            "truncated WAV audio stream (decoded {decoded_frames} of {expected} declared frames)"
        )));
    }
    if format_id == FORMAT_ID_MP3 {
        if has_mp3_xing_lame
            && let Some(expected) = declared_frames
            && (decoded_frames as u64) < expected
        {
            return Err(AudioDspError::Decode(format!(
                "truncated MP3 audio stream (decoded {decoded_frames} of {expected} declared frames)"
            )));
        }
        validate_mp3_frame_chain(bytes)?;
    }
    Ok(())
}

pub fn decode_to_mono_f32(
    bytes: &[u8],
    max_samples_16k: usize,
) -> Result<DecodedMonoAudio, AudioDspError> {
    if bytes.is_empty() {
        return Err(AudioDspError::EmptyInput);
    }
    if bytes.len() > MAX_AUDIO_INPUT_BYTES {
        return Err(AudioDspError::InputTooLarge {
            actual: bytes.len(),
            max: MAX_AUDIO_INPUT_BYTES,
        });
    }

    let mss = MediaSourceStream::new(
        Box::new(Cursor::new(bytes)),
        MediaSourceStreamOptions::default(),
    );
    let meta_opts = MetadataOptions::default()
        .limit_tag_bytes(Limit::Maximum(0))
        .limit_visual_bytes(Limit::Maximum(0));
    let mut format = get_probe()
        .probe(&Hint::new(), mss, FormatOptions::default(), meta_opts)
        .map_err(map_probe_error)?;

    let format_id = format.format_info().format;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| AudioDspError::InvalidFormat("no audio track found".to_owned()))?;
    let track_id = track.id;
    let declared_frames = track.num_frames;
    let has_mp3_xing_lame =
        format_id == FORMAT_ID_MP3 && (track.delay.is_some() || track.padding.is_some());
    let authoritative_num_frames = matches!(
        format_id,
        FORMAT_ID_WAVE | FORMAT_ID_FLAC | FORMAT_ID_ISOMP4 | FORMAT_ID_OGG
    ) || has_mp3_xing_lame;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(CodecParameters::audio)
        .ok_or_else(|| AudioDspError::InvalidFormat("missing audio codec parameters".to_owned()))?
        .clone();

    let expected_rate = validate_audio_codec_params(&audio_params)?;
    let mut state = DecodeStreamState {
        is_aac: audio_params.codec == CODEC_ID_AAC,
        pcm_sample_bytes: pcm_bytes_per_sample(audio_params.codec),
        authoritative_num_frames,
        declared_frames,
        max_samples_16k,
        expected_rate,
        expected_channels: audio_params.channels.as_ref().map(|c| c.count()),
        max_src_frames: expected_rate.map(|sr| max_source_frames_for_cap(sr, max_samples_16k)),
        first_packet_checked: false,
    };
    state.check_declared_duration()?;

    let mut decoder = get_codecs()
        .make_audio_decoder(&audio_params, &AudioDecoderOptions::default())
        .map_err(map_decoder_create_error)?;

    let initial_cap = declared_frames
        .map(|n| usize::try_from(n).unwrap_or(INITIAL_MONO_RESERVE_CAP))
        .unwrap_or(0)
        .min(INITIAL_MONO_RESERVE_CAP);
    let mut mono = Vec::with_capacity(initial_cap);
    let mut downmix_acc = Vec::new();

    while let Some(packet) = format.next_packet().map_err(map_stream_error)? {
        if packet.track_id != track_id {
            continue;
        }
        let pkt_data_len = packet.data.len();
        let decoded = decoder.decode(&packet).map_err(map_stream_error)?;
        let spec = decoded.spec();
        let pkt_rate = spec.rate();
        let pkt_channels = spec.channels().count();
        let pkt_frames = decoded.frames();

        state.validate_packet_spec(pkt_data_len, pkt_rate, pkt_channels)?;
        if pkt_frames == 0 {
            continue;
        }
        state.check_streaming_cap(mono.len(), pkt_frames, pkt_rate)?;
        downmix_planar(decoded, &mut downmix_acc, &mut mono)?;
    }

    validate_eof_stream(
        format_id,
        has_mp3_xing_lame,
        declared_frames,
        mono.len(),
        bytes,
    )?;

    if mono.is_empty() {
        return Err(AudioDspError::EmptyInput);
    }

    let sample_rate = state.expected_rate.ok_or(AudioDspError::EmptyInput)?;
    let orig_channels = u16::try_from(state.expected_channels.unwrap_or(1))
        .map_err(|_| AudioDspError::InvalidFormat("channel count exceeds u16 range".to_owned()))?;

    Ok(DecodedMonoAudio {
        sample_rate,
        orig_channels,
        samples: mono,
    })
}

fn pcm_bytes_per_sample(codec: AudioCodecId) -> Option<usize> {
    match codec {
        CODEC_ID_PCM_S8 | CODEC_ID_PCM_U8 | CODEC_ID_PCM_ALAW | CODEC_ID_PCM_MULAW => Some(1),
        CODEC_ID_PCM_S16LE | CODEC_ID_PCM_S16BE | CODEC_ID_PCM_U16LE | CODEC_ID_PCM_U16BE => {
            Some(2)
        }
        CODEC_ID_PCM_S24LE | CODEC_ID_PCM_S24BE | CODEC_ID_PCM_U24LE | CODEC_ID_PCM_U24BE => {
            Some(3)
        }
        CODEC_ID_PCM_S32LE | CODEC_ID_PCM_S32BE | CODEC_ID_PCM_U32LE | CODEC_ID_PCM_U32BE
        | CODEC_ID_PCM_F32LE | CODEC_ID_PCM_F32BE => Some(4),
        CODEC_ID_PCM_F64LE | CODEC_ID_PCM_F64BE => Some(8),
        _ => None,
    }
}

fn validate_audio_codec_params(
    params: &AudioCodecParameters,
) -> Result<Option<u32>, AudioDspError> {
    if params.codec == CODEC_ID_OPUS {
        return Err(AudioDspError::UnsupportedCodec(
            "opus codec is not supported".to_owned(),
        ));
    }

    if params.channels.as_ref().is_some_and(|ch| ch.count() == 0) {
        return Err(AudioDspError::InvalidFormat(
            "audio channel count is 0".to_owned(),
        ));
    }

    if params.codec == CODEC_ID_AAC {
        if let Some(profile) = params.profile
            && profile != CODEC_PROFILE_AAC_LC
        {
            return Err(AudioDspError::UnsupportedCodec(format!(
                "unsupported AAC profile {profile:?} (only AAC-LC is supported)"
            )));
        }
        if let Some(extra_data) = params.extra_data.as_deref() {
            let asc_rate = validate_aac_specific_config(extra_data)?;
            validate_sample_rate(asc_rate)?;
            if let Some(container_rate) = params.sample_rate {
                // ISO-BMFF mp4a version 0 stores sampleRate as 16.16 fixed-point (u16 integer part),
                // so rates > 65535 Hz (e.g. 88.2/96 kHz) wrap or write 0 in the container header.
                let is_isobmff_u16_overflow = asc_rate > u32::from(u16::MAX)
                    && (container_rate == 0 || container_rate == (asc_rate & 0xFFFF));
                if !is_isobmff_u16_overflow {
                    validate_sample_rate(container_rate)?;
                    if container_rate != asc_rate {
                        return Err(AudioDspError::UnsupportedCodec(format!(
                            "AAC sample rate mismatch (container {container_rate} Hz vs AudioSpecificConfig {asc_rate} Hz)"
                        )));
                    }
                }
            }
            return Ok(Some(asc_rate));
        }
    }

    if let Some(sr) = params.sample_rate {
        validate_sample_rate(sr)?;
    }

    Ok(params.sample_rate)
}

/// Strictly validates ISO/IEC 14496-3 `AudioSpecificConfig`, accepting only plain AAC-LC (`AOT=2`)
/// without HE-AAC SBR/PS extensions (`0x2B7` with `extAOT == 5`/`29`). Returns core sample rate.
pub(crate) fn validate_aac_specific_config(extra_data: &[u8]) -> Result<u32, AudioDspError> {
    if extra_data.len() < 2 {
        return Err(AudioDspError::InvalidFormat(
            "AAC AudioSpecificConfig must be at least 2 bytes".to_owned(),
        ));
    }

    let mut bs = BitReaderLtr::new(extra_data);
    let aot = read_mpeg4_aot(&mut bs)?;
    if aot != 2 {
        return Err(AudioDspError::UnsupportedCodec(format!(
            "unsupported AAC Audio Object Type {aot} (only AAC-LC AOT=2 is supported)"
        )));
    }

    let sample_rate = read_mpeg4_sample_rate(&mut bs)?;
    let channel_cfg = bs
        .read_bits_leq32(4)
        .map_err(|err| AudioDspError::InvalidFormat(format!("truncated AAC ASC: {err}")))?;
    if channel_cfg == 0 {
        return Err(AudioDspError::UnsupportedCodec(
            "AAC program configuration element (channel_cfg=0) is not supported".to_owned(),
        ));
    }
    if channel_cfg > 7 {
        return Err(AudioDspError::InvalidFormat(format!(
            "invalid AAC channel configuration {channel_cfg}"
        )));
    }

    // GASpecificConfig for AOT=2: frameLengthFlag (1) + dependsOnCoreCoder (1) + [delay (14)] + extensionFlag (1).
    let _frame_length_flag = bs
        .read_bool()
        .map_err(|err| AudioDspError::InvalidFormat(format!("truncated AAC ASC: {err}")))?;
    let depends_on_core = bs
        .read_bool()
        .map_err(|err| AudioDspError::InvalidFormat(format!("truncated AAC ASC: {err}")))?;
    if depends_on_core {
        bs.ignore_bits(14)
            .map_err(|err| AudioDspError::InvalidFormat(format!("truncated AAC ASC: {err}")))?;
    }
    let extension_flag = bs
        .read_bool()
        .map_err(|err| AudioDspError::InvalidFormat(format!("truncated AAC ASC: {err}")))?;
    if extension_flag {
        let extension_flag3 = bs
            .read_bool()
            .map_err(|err| AudioDspError::InvalidFormat(format!("truncated AAC ASC: {err}")))?;
        if extension_flag3 {
            return Err(AudioDspError::UnsupportedCodec(
                "AAC version 3 extensions are not supported".to_owned(),
            ));
        }
    }

    // Trailing backward-compatible SBR/PS sync extension (ISO/IEC 14496-3 Table 1.15).
    if bs.bits_left() >= 16 {
        let sync = bs
            .read_bits_leq32(11)
            .map_err(|err| AudioDspError::InvalidFormat(format!("truncated AAC ASC ext: {err}")))?;
        if sync == 0x2B7 {
            let ext_aot = read_mpeg4_aot(&mut bs)?;
            match ext_aot {
                5 => {
                    if bs.bits_left() >= 1
                        && bs.read_bool().map_err(|err| {
                            AudioDspError::InvalidFormat(format!("truncated AAC SBR ext: {err}"))
                        })?
                    {
                        return Err(AudioDspError::UnsupportedCodec(
                            "HE-AAC (SBR sync extension 0x2B7) is not supported".to_owned(),
                        ));
                    }
                }
                29 => {
                    if bs.bits_left() >= 1
                        && bs.read_bool().map_err(|err| {
                            AudioDspError::InvalidFormat(format!("truncated AAC PS ext: {err}"))
                        })?
                    {
                        return Err(AudioDspError::UnsupportedCodec(
                            "HE-AACv2 (PS sync extension 0x2B7) is not supported".to_owned(),
                        ));
                    }
                }
                other => {
                    return Err(AudioDspError::UnsupportedCodec(format!(
                        "unsupported AAC extension Audio Object Type {other}"
                    )));
                }
            }
        }
    }

    Ok(sample_rate)
}

fn read_mpeg4_aot(bs: &mut BitReaderLtr<'_>) -> Result<u32, AudioDspError> {
    let raw = bs
        .read_bits_leq32(5)
        .map_err(|err| AudioDspError::InvalidFormat(format!("truncated AAC AOT: {err}")))?;
    if raw == 31 {
        let ext = bs
            .read_bits_leq32(6)
            .map_err(|err| AudioDspError::InvalidFormat(format!("truncated AAC ext AOT: {err}")))?;
        Ok(32 + ext)
    } else {
        Ok(raw)
    }
}

fn read_mpeg4_sample_rate(bs: &mut BitReaderLtr<'_>) -> Result<u32, AudioDspError> {
    let idx = bs
        .read_bits_leq32(4)
        .map_err(|err| AudioDspError::InvalidFormat(format!("truncated AAC sample rate: {err}")))?;
    let sr = if idx == 0x0f {
        bs.read_bits_leq32(24).map_err(|err| {
            AudioDspError::InvalidFormat(format!("truncated AAC explicit sample rate: {err}"))
        })?
    } else {
        *MPEG4_SAMPLE_RATES.get(idx as usize).ok_or_else(|| {
            AudioDspError::InvalidFormat(format!("invalid AAC sample rate index {idx}"))
        })?
    };
    if sr == 0 {
        return Err(AudioDspError::InvalidFormat(
            "AAC AudioSpecificConfig declares 0 Hz sample rate".to_owned(),
        ));
    }
    Ok(sr)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MpegFrameInfo {
    version: u8,
    layer: u8,
    sample_rate: u32,
    channels: u8,
    total_len: usize,
}

fn parse_mpeg_frame_header(word: u32) -> Option<MpegFrameInfo> {
    if (word & 0xFFE0_0000) != 0xFFE0_0000 {
        return None;
    }
    let version = ((word >> 19) & 0x3) as u8;
    let layer = ((word >> 17) & 0x3) as u8;
    let bitrate_idx = ((word >> 12) & 0xF) as usize;
    let sr_idx = ((word >> 10) & 0x3) as usize;
    let padding = ((word >> 9) & 0x1) as usize;
    let ch_mode = ((word >> 6) & 0x3) as u8;
    let channels = if ch_mode == 3 { 1 } else { 2 };

    if version == 0b01 || layer == 0b00 || bitrate_idx == 0 || bitrate_idx == 0xF || sr_idx == 0b11
    {
        return None;
    }

    const BITRATES_V1_L1: [u32; 15] = [
        0, 32_000, 64_000, 96_000, 128_000, 160_000, 192_000, 224_000, 256_000, 288_000, 320_000,
        352_000, 384_000, 416_000, 448_000,
    ];
    const BITRATES_V1_L2: [u32; 15] = [
        0, 32_000, 48_000, 56_000, 64_000, 80_000, 96_000, 112_000, 128_000, 160_000, 192_000,
        224_000, 256_000, 320_000, 384_000,
    ];
    const BITRATES_V1_L3: [u32; 15] = [
        0, 32_000, 40_000, 48_000, 56_000, 64_000, 80_000, 96_000, 112_000, 128_000, 160_000,
        192_000, 224_000, 256_000, 320_000,
    ];
    const BITRATES_V2_L1: [u32; 15] = [
        0, 32_000, 48_000, 56_000, 64_000, 80_000, 96_000, 112_000, 128_000, 144_000, 160_000,
        176_000, 192_000, 224_000, 256_000,
    ];
    const BITRATES_V2_L23: [u32; 15] = [
        0, 8_000, 16_000, 24_000, 32_000, 40_000, 48_000, 56_000, 64_000, 80_000, 96_000, 112_000,
        128_000, 144_000, 160_000,
    ];

    let bitrate = match (version, layer) {
        (0b11, 0b11) => BITRATES_V1_L1[bitrate_idx],
        (0b11, 0b10) => BITRATES_V1_L2[bitrate_idx],
        (0b11, 0b01) => BITRATES_V1_L3[bitrate_idx],
        (_, 0b11) => BITRATES_V2_L1[bitrate_idx],
        _ => BITRATES_V2_L23[bitrate_idx],
    };

    if layer == 0b10 {
        if channels == 1 && matches!(bitrate, 224_000 | 256_000 | 320_000 | 384_000) {
            return None;
        }
        if channels != 1 && matches!(bitrate, 32_000 | 48_000 | 56_000 | 80_000) {
            return None;
        }
    }

    let sample_rate = match (version, sr_idx) {
        (0b11, 0) => 44_100,
        (0b11, 1) => 48_000,
        (0b11, 2) => 32_000,
        (0b10, 0) => 22_050,
        (0b10, 1) => 24_000,
        (0b10, 2) => 16_000,
        (0b00, 0) => 11_025,
        (0b00, 1) => 12_000,
        (0b00, 2) => 8_000,
        _ => return None,
    };

    let factor = match (version, layer) {
        (_, 0b11) => 12,
        (_, 0b10) => 144,
        (0b11, 0b01) => 144,
        (_, 0b01) => 72,
        _ => return None,
    };
    let slot_size = if layer == 0b11 { 4 } else { 1 };
    let total_len = ((factor * bitrate / sample_rate) as usize + padding) * slot_size;
    if total_len < 4 {
        return None;
    }

    Some(MpegFrameInfo {
        version,
        layer,
        sample_rate,
        channels,
        total_len,
    })
}

fn read_be_u32(bytes: &[u8], pos: usize) -> u32 {
    u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
}

fn find_first_mpeg_frame(bytes: &[u8], start: usize) -> Option<(usize, MpegFrameInfo)> {
    let mut first_valid = None;
    let limit = bytes.len().saturating_sub(3);
    for scan in start..limit {
        let Some(info) = parse_mpeg_frame_header(read_be_u32(bytes, scan)) else {
            continue;
        };
        if first_valid.is_none() {
            first_valid = Some((scan, info));
        }
        let next = scan + info.total_len;
        if next == bytes.len() {
            return Some((scan, info));
        }
        if next + 4 <= bytes.len() {
            if let Some(next_info) = parse_mpeg_frame_header(read_be_u32(bytes, next))
                && next_info.version == info.version
                && next_info.layer == info.layer
                && next_info.sample_rate == info.sample_rate
                && next_info.channels == info.channels
            {
                return Some((scan, info));
            }
        } else if next < bytes.len() {
            return Some((scan, info));
        }
    }
    first_valid
}

fn skip_leading_id3v2_tags(bytes: &[u8]) -> usize {
    let mut pos = 0usize;
    while pos + 10 <= bytes.len() && &bytes[pos..pos + 3] == b"ID3" {
        let sz = &bytes[pos + 6..pos + 10];
        if sz.iter().any(|&b| b >= 0x80) {
            break;
        }
        let tag_size = (usize::from(sz[0]) << 21)
            | (usize::from(sz[1]) << 14)
            | (usize::from(sz[2]) << 7)
            | usize::from(sz[3]);
        let footer = if bytes[pos + 5] & 0x10 != 0 { 10 } else { 0 };
        let Some(next_pos) = pos
            .checked_add(10)
            .and_then(|v| v.checked_add(tag_size))
            .and_then(|v| v.checked_add(footer))
        else {
            break;
        };
        if next_pos > bytes.len() {
            break;
        }
        pos = next_pos;
    }
    pos
}

fn is_mp3_trailing_tag(tail: &[u8]) -> bool {
    (tail.len() == 128 && tail.starts_with(b"TAG"))
        || tail.starts_with(b"APETAGEX")
        || tail.starts_with(b"LYRICSBEGIN")
        || tail.starts_with(b"3DI")
}

fn is_truncated_mpeg_sync(tail: &[u8]) -> bool {
    (tail.len() == 1 && tail[0] == 0xFF)
        || (tail.len() >= 2 && tail[0] == 0xFF && (tail[1] & 0xE0) == 0xE0)
}

fn find_next_matching_mpeg_sync(
    bytes: &[u8],
    start: usize,
    first_info: MpegFrameInfo,
) -> Option<usize> {
    let limit = bytes.len().saturating_sub(3);
    (start..limit).find(|&scan| {
        parse_mpeg_frame_header(read_be_u32(bytes, scan)).is_some_and(|cand| {
            cand.version == first_info.version
                && cand.layer == first_info.layer
                && cand.sample_rate == first_info.sample_rate
                && cand.channels == first_info.channels
        })
    })
}

/// Verifies that an MP3 bitstream's MPEG frame chain does not terminate mid-frame.
/// Symphonia 0.6.1's `MpaReader::next_packet` converts mid-frame `UnexpectedEof` into `Ok(None)`.
fn validate_mp3_frame_chain(bytes: &[u8]) -> Result<(), AudioDspError> {
    let start = skip_leading_id3v2_tags(bytes);
    let Some((mut pos, first_info)) = find_first_mpeg_frame(bytes, start) else {
        return Ok(());
    };
    let has_trailing_id3v1 =
        bytes.len() >= pos + 128 && &bytes[bytes.len() - 128..bytes.len() - 125] == b"TAG";

    while pos < bytes.len() {
        let tail = &bytes[pos..];
        if is_mp3_trailing_tag(tail) {
            break;
        }
        if tail.len() < 4 {
            if is_truncated_mpeg_sync(tail) {
                return Err(AudioDspError::Decode("truncated MP3 frame".to_owned()));
            }
            break;
        }

        if let Some(info) = parse_mpeg_frame_header(read_be_u32(bytes, pos)) {
            let end = pos + info.total_len;
            if end > bytes.len()
                || (has_trailing_id3v1 && end > bytes.len() - 128 && end != bytes.len())
            {
                return Err(AudioDspError::Decode("truncated MP3 frame".to_owned()));
            }
            pos = end;
        } else if let Some(sync_pos) = find_next_matching_mpeg_sync(bytes, pos + 1, first_info) {
            pos = sync_pos;
        } else {
            break;
        }
    }

    Ok(())
}

fn downmix_planar(
    decoded: GenericAudioBufferRef<'_>,
    acc_buf: &mut Vec<f64>,
    out: &mut Vec<f32>,
) -> Result<(), AudioDspError> {
    match decoded {
        GenericAudioBufferRef::U8(buf) => downmix_planar_typed::<u8, false>(buf, acc_buf, out),
        GenericAudioBufferRef::U16(buf) => downmix_planar_typed::<u16, false>(buf, acc_buf, out),
        GenericAudioBufferRef::U24(buf) => downmix_planar_typed::<_, false>(buf, acc_buf, out),
        GenericAudioBufferRef::U32(buf) => downmix_planar_typed::<u32, false>(buf, acc_buf, out),
        GenericAudioBufferRef::S8(buf) => downmix_planar_typed::<i8, false>(buf, acc_buf, out),
        GenericAudioBufferRef::S16(buf) => downmix_planar_typed::<i16, false>(buf, acc_buf, out),
        GenericAudioBufferRef::S24(buf) => downmix_planar_typed::<_, false>(buf, acc_buf, out),
        GenericAudioBufferRef::S32(buf) => downmix_planar_typed::<i32, false>(buf, acc_buf, out),
        GenericAudioBufferRef::F32(buf) => downmix_planar_f32(buf, acc_buf, out),
        GenericAudioBufferRef::F64(buf) => downmix_planar_typed::<f64, true>(buf, acc_buf, out),
    }
}

fn downmix_planar_f32(
    buf: &AudioBuffer<f32>,
    acc_buf: &mut Vec<f64>,
    out: &mut Vec<f32>,
) -> Result<(), AudioDspError> {
    if buf.num_planes() != 1 {
        return downmix_planar_typed::<f32, true>(buf, acc_buf, out);
    }
    let p0 = buf
        .plane(0)
        .ok_or_else(|| AudioDspError::Internal("missing plane 0".to_owned()))?;
    if p0.iter().any(|s| !s.is_finite()) {
        return Err(AudioDspError::NonFiniteSample);
    }
    out.extend_from_slice(p0);
    Ok(())
}

fn downmix_planar_typed<S, const CHECK_FINITE: bool>(
    buf: &AudioBuffer<S>,
    acc_buf: &mut Vec<f64>,
    out: &mut Vec<f32>,
) -> Result<(), AudioDspError>
where
    S: Sample,
    f32: FromSample<S>,
{
    let n_ch = buf.num_planes();
    let n_frames = buf.frames();
    out.reserve(n_frames);

    match n_ch {
        1 => {
            let p0 = buf
                .plane(0)
                .ok_or_else(|| AudioDspError::Internal("missing plane 0".to_owned()))?;
            for &s in p0 {
                let f = f32::from_sample(s);
                if CHECK_FINITE && !f.is_finite() {
                    return Err(AudioDspError::NonFiniteSample);
                }
                out.push(f);
            }
        }
        2 => {
            let (p0, p1) = buf
                .plane_pair(0, 1)
                .ok_or_else(|| AudioDspError::Internal("missing stereo planes".to_owned()))?;
            for (&a, &b) in p0.iter().zip(p1.iter()) {
                let fa = f32::from_sample(a);
                let fb = f32::from_sample(b);
                if CHECK_FINITE && (!fa.is_finite() || !fb.is_finite()) {
                    return Err(AudioDspError::NonFiniteSample);
                }
                out.push(((f64::from(fa) + f64::from(fb)) * 0.5_f64) as f32);
            }
        }
        _ => {
            acc_buf.clear();
            acc_buf.resize(n_frames, 0.0_f64);
            for plane in buf.iter_planes() {
                for (acc, &s) in acc_buf.iter_mut().zip(plane.iter()) {
                    let f = f32::from_sample(s);
                    if CHECK_FINITE && !f.is_finite() {
                        return Err(AudioDspError::NonFiniteSample);
                    }
                    *acc += f64::from(f);
                }
            }
            let denom = n_ch as f64;
            for &sum in acc_buf.iter() {
                out.push((sum / denom) as f32);
            }
        }
    }
    Ok(())
}

fn map_probe_error(err: SymphoniaError) -> AudioDspError {
    match err {
        SymphoniaError::Unsupported(msg) => {
            if msg.contains("no suitable format reader") {
                AudioDspError::InvalidFormat(msg.to_owned())
            } else {
                AudioDspError::UnsupportedCodec(msg.to_owned())
            }
        }
        SymphoniaError::DecodeError(msg) | SymphoniaError::LimitError(msg) => {
            AudioDspError::InvalidFormat(msg.to_owned())
        }
        SymphoniaError::IoError(io_err) => {
            AudioDspError::InvalidFormat(format!("I/O error while probing audio: {io_err}"))
        }
        SymphoniaError::ResetRequired => {
            AudioDspError::InvalidFormat("unexpected reset while probing audio".to_owned())
        }
        other => AudioDspError::InvalidFormat(other.to_string()),
    }
}

fn map_decoder_create_error(err: SymphoniaError) -> AudioDspError {
    match err {
        SymphoniaError::Unsupported(msg) => AudioDspError::UnsupportedCodec(msg.to_owned()),
        other => AudioDspError::Decode(other.to_string()),
    }
}

fn map_stream_error(err: SymphoniaError) -> AudioDspError {
    match err {
        SymphoniaError::Unsupported(msg) => AudioDspError::UnsupportedCodec(msg.to_owned()),
        SymphoniaError::ResetRequired => {
            AudioDspError::Decode("mid-stream format reset is not supported".to_owned())
        }
        SymphoniaError::DecodeError(msg) | SymphoniaError::LimitError(msg) => {
            AudioDspError::Decode(msg.to_owned())
        }
        SymphoniaError::IoError(io_err) => {
            AudioDspError::Decode(format!("truncated or unreadable audio stream: {io_err}"))
        }
        other => AudioDspError::Decode(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_bits(fields: &[(u32, u8)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cur = 0u8;
        let mut used = 0u8;
        for &(val, bits) in fields {
            for shift in (0..bits).rev() {
                cur = (cur << 1) | (((val >> shift) & 1) as u8);
                used += 1;
                if used == 8 {
                    out.push(cur);
                    cur = 0;
                    used = 0;
                }
            }
        }
        if used > 0 {
            out.push(cur << (8 - used));
        }
        out
    }

    #[test]
    fn validate_aac_specific_config_edge_cases() {
        // len < 2 -> InvalidFormat
        assert!(matches!(
            validate_aac_specific_config(&[]),
            Err(AudioDspError::InvalidFormat(_))
        ));
        assert!(matches!(
            validate_aac_specific_config(&[0x12]),
            Err(AudioDspError::InvalidFormat(_))
        ));

        // channel_cfg == 0 -> UnsupportedCodec (PCE)
        let ch0 = pack_bits(&[(2, 5), (3, 4), (0, 4), (0, 3)]);
        assert!(matches!(
            validate_aac_specific_config(&ch0),
            Err(AudioDspError::UnsupportedCodec(_))
        ));

        // channel_cfg > 7 -> InvalidFormat
        for bad_ch in [8u32, 15] {
            let asc = pack_bits(&[(2, 5), (3, 4), (bad_ch, 4), (0, 3)]);
            assert!(matches!(
                validate_aac_specific_config(&asc),
                Err(AudioDspError::InvalidFormat(_))
            ));
        }

        // sr_idx == 13 and 14 -> InvalidFormat
        for bad_idx in [13u32, 14] {
            let asc = pack_bits(&[(2, 5), (bad_idx, 4), (2, 4), (0, 3)]);
            assert!(matches!(
                validate_aac_specific_config(&asc),
                Err(AudioDspError::InvalidFormat(_))
            ));
        }

        // sr_idx == 15 valid explicit sample rate -> Ok(sr)
        let explicit_48k = pack_bits(&[(2, 5), (15, 4), (48_000, 24), (2, 4), (0, 3)]);
        assert_eq!(validate_aac_specific_config(&explicit_48k).unwrap(), 48_000);

        // sr_idx == 15 with 0 Hz -> InvalidFormat
        let explicit_0 = pack_bits(&[(2, 5), (15, 4), (0, 24), (2, 4), (0, 3)]);
        assert!(matches!(
            validate_aac_specific_config(&explicit_0),
            Err(AudioDspError::InvalidFormat(_))
        ));

        // sr_idx == 15 truncated -> InvalidFormat
        assert!(matches!(
            validate_aac_specific_config(&explicit_48k[..3]),
            Err(AudioDspError::InvalidFormat(_))
        ));

        // dependsOnCoreCoder == 1 valid (with 14-bit delay) vs truncated
        let dep_ok = pack_bits(&[(2, 5), (3, 4), (2, 4), (0, 1), (1, 1), (0x1234, 14), (0, 1)]);
        assert_eq!(validate_aac_specific_config(&dep_ok).unwrap(), 48_000);
        let dep_trunc = pack_bits(&[(2, 5), (3, 4), (2, 4), (0, 1), (1, 1), (0, 1)]);
        assert!(matches!(
            validate_aac_specific_config(&dep_trunc),
            Err(AudioDspError::InvalidFormat(_))
        ));

        // extensionFlag == 1 with extensionFlag3 == 1 -> UnsupportedCodec; extensionFlag3 == 0 -> Ok
        let ext3_on = pack_bits(&[(2, 5), (3, 4), (2, 4), (0, 2), (1, 1), (1, 1)]);
        assert!(matches!(
            validate_aac_specific_config(&ext3_on),
            Err(AudioDspError::UnsupportedCodec(_))
        ));
        let ext3_off = pack_bits(&[(2, 5), (3, 4), (2, 4), (0, 2), (1, 1), (0, 1)]);
        assert_eq!(validate_aac_specific_config(&ext3_off).unwrap(), 48_000);

        // 0x2B7 with extAOT == 5 && sbrPresentFlag == 0 -> accepted
        let sbr_off = pack_bits(&[
            (2, 5),
            (6, 4), // 24 kHz
            (2, 4),
            (0, 3),
            (0x2B7, 11),
            (5, 5),
            (0, 1),
        ]);
        assert_eq!(validate_aac_specific_config(&sbr_off).unwrap(), 24_000);

        // 0x2B7 with extAOT == 5 && sbrPresentFlag == 1 -> UnsupportedCodec
        let sbr_on = pack_bits(&[(2, 5), (6, 4), (2, 4), (0, 3), (0x2B7, 11), (5, 5), (1, 1)]);
        assert!(matches!(
            validate_aac_specific_config(&sbr_on),
            Err(AudioDspError::UnsupportedCodec(_))
        ));
    }

    #[test]
    fn validate_audio_codec_params_handles_isobmff_high_rate_overflow() {
        let asc_96k = pack_bits(&[(2, 5), (0, 4), (2, 4), (0, 3)]);
        let asc_88k = pack_bits(&[(2, 5), (1, 4), (2, 4), (0, 3)]);
        let asc_48k = pack_bits(&[(2, 5), (3, 4), (2, 4), (0, 3)]);
        let asc_24k = pack_bits(&[(2, 5), (6, 4), (2, 4), (0, 3)]);

        for (asc, expected_sr, container_sr) in [
            (&asc_96k, 96_000u32, 0u32),
            (&asc_96k, 96_000, 96_000 & 0xFFFF),
            (&asc_88k, 88_200, 0),
            (&asc_88k, 88_200, 88_200 & 0xFFFF),
        ] {
            let mut params = AudioCodecParameters::new();
            params
                .for_codec(CODEC_ID_AAC)
                .with_sample_rate(container_sr)
                .with_extra_data(asc.clone().into_boxed_slice());
            assert_eq!(
                validate_audio_codec_params(&params).unwrap(),
                Some(expected_sr)
            );
        }

        // 48 kHz AAC with container_rate == 0 still fails InvalidFormat.
        let mut zero_48k = AudioCodecParameters::new();
        zero_48k
            .for_codec(CODEC_ID_AAC)
            .with_sample_rate(0)
            .with_extra_data(asc_48k.into_boxed_slice());
        assert!(matches!(
            validate_audio_codec_params(&zero_48k),
            Err(AudioDspError::InvalidFormat(_))
        ));

        // Implicit HE-AAC (container 48 kHz vs ASC 24 kHz) still fails UnsupportedCodec.
        let mut implicit_he = AudioCodecParameters::new();
        implicit_he
            .for_codec(CODEC_ID_AAC)
            .with_sample_rate(48_000)
            .with_extra_data(asc_24k.into_boxed_slice());
        assert!(matches!(
            validate_audio_codec_params(&implicit_he),
            Err(AudioDspError::UnsupportedCodec(_))
        ));

        // Out-of-bounds explicit ASC rate (> MAX_AUDIO_SAMPLE_RATE) fails InvalidFormat.
        let asc_500k = pack_bits(&[(2, 5), (15, 4), (500_000, 24), (2, 4), (0, 3)]);
        let mut over_max = AudioCodecParameters::new();
        over_max
            .for_codec(CODEC_ID_AAC)
            .with_sample_rate(0)
            .with_extra_data(asc_500k.into_boxed_slice());
        assert!(matches!(
            validate_audio_codec_params(&over_max),
            Err(AudioDspError::InvalidFormat(_))
        ));

        // ResetRequired maps deterministically to AudioDspError::Decode.
        assert!(matches!(
            map_stream_error(SymphoniaError::ResetRequired),
            AudioDspError::Decode(_)
        ));
    }
}
