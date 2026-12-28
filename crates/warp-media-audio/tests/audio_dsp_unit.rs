use std::f64::consts::PI;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use warp_media_audio::{
    AudioDspError, AudioOutputKind, AudioProfile, DEFAULT_AUDIO_SEQ_LENGTH,
    DEFAULT_MAX_SAMPLES_16K, MAX_AUDIO_INPUT_BYTES, MAX_AUDIO_SAMPLE_RATE, MAX_CHAT_SAMPLES_16K,
    MEL_BINS, MEL_FLOOR, MEL_PAD_LEFT, MIN_AUDIO_SAMPLE_RATE, TARGET_SAMPLE_RATE,
    WARP_MEDIA_AUDIO_MEL128, WARP_MEDIA_AUDIO_PCM16K, compute_content_hash, decode_to_mono_f32,
    extract_mel128_vec, max_source_frames_for_cap, mel128_frame_count, mel128_soft_tokens,
    pcm16k_soft_tokens, preprocess_audio_into, preprocess_audio_to_vec, resample_to_16k_into,
    resample_to_16k_vec, resampled_len,
};
use warp_media_pool::{MediaPool, MediaPoolConfig};

fn build_wav(
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    data: &[u8],
) -> Vec<u8> {
    let block_align = channels.saturating_mul(bits_per_sample / 8);
    let byte_rate = sample_rate.saturating_mul(u32::from(block_align));
    let data_len = u32::try_from(data.len()).expect("wav data fits u32");
    let riff_len = 36u32.saturating_add(data_len);

    let mut out = Vec::with_capacity(44 + data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&audio_format.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(data);
    out
}

fn build_wav_pcm16(sample_rate: u32, channels: u16, interleaved: &[i16]) -> Vec<u8> {
    let mut data = Vec::with_capacity(interleaved.len() * 2);
    for &s in interleaved {
        data.extend_from_slice(&s.to_le_bytes());
    }
    build_wav(1, channels, sample_rate, 16, &data)
}

fn build_wav_f32(sample_rate: u32, channels: u16, interleaved: &[f32]) -> Vec<u8> {
    let mut data = Vec::with_capacity(interleaved.len() * 4);
    for &s in interleaved {
        data.extend_from_slice(&s.to_le_bytes());
    }
    build_wav(3, channels, sample_rate, 32, &data)
}

fn build_wav_f64(sample_rate: u32, channels: u16, interleaved: &[f64]) -> Vec<u8> {
    let mut data = Vec::with_capacity(interleaved.len() * 8);
    for &s in interleaved {
        data.extend_from_slice(&s.to_le_bytes());
    }
    build_wav(3, channels, sample_rate, 64, &data)
}

/// Builds one valid silent MPEG-1 Layer III frame (no CRC, no padding).
/// `bitrate_idx`: 1=32k, 9=128k, 14=320k. `sr_idx`: 0=44.1k, 1=48k, 2=32k.
fn build_mpeg1_l3_frame(bitrate_idx: u8, sr_idx: u8, mono: bool) -> Vec<u8> {
    const BITRATES: [u32; 15] = [
        0, 32_000, 40_000, 48_000, 56_000, 64_000, 80_000, 96_000, 112_000, 128_000, 160_000,
        192_000, 224_000, 256_000, 320_000,
    ];
    const RATES: [u32; 3] = [44_100, 48_000, 32_000];
    let bitrate = BITRATES[bitrate_idx as usize];
    let sr = RATES[sr_idx as usize];
    let frame_len = (144 * bitrate / sr) as usize;
    let mut frame = vec![0u8; frame_len];
    frame[0] = 0xFF;
    frame[1] = 0xFB; // MPEG-1, Layer 3, no CRC
    frame[2] = (bitrate_idx << 4) | (sr_idx << 2);
    frame[3] = if mono { 0xC4 } else { 0x04 };
    frame
}

fn build_id3v2_tag(frame_id: &[u8; 4], frame_body: &[u8]) -> Vec<u8> {
    let tag_size = (10 + frame_body.len()) as u32;
    let syncsafe = [
        ((tag_size >> 21) & 0x7F) as u8,
        ((tag_size >> 14) & 0x7F) as u8,
        ((tag_size >> 7) & 0x7F) as u8,
        (tag_size & 0x7F) as u8,
    ];
    let mut tag = Vec::with_capacity(10 + tag_size as usize);
    tag.extend_from_slice(b"ID3\x03\x00\x00");
    tag.extend_from_slice(&syncsafe);
    tag.extend_from_slice(frame_id);
    tag.extend_from_slice(&(frame_body.len() as u32).to_be_bytes());
    tag.extend_from_slice(&[0, 0]);
    tag.extend_from_slice(frame_body);
    tag
}

fn payload_as_f32(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn mp4_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let size = (8 + body.len()) as u32;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn mp4_full_box(fourcc: &[u8; 4], version: u8, flags: [u8; 3], body: &[u8]) -> Vec<u8> {
    let mut full_body = Vec::with_capacity(4 + body.len());
    full_body.push(version);
    full_body.extend_from_slice(&flags);
    full_body.extend_from_slice(body);
    mp4_box(fourcc, &full_body)
}

/// Builds a minimal valid ISO-BMFF MP4 container containing an `mp4a` audio track with the
/// given container sample rate and `AudioSpecificConfig` bytes inside `esds`.
fn build_synthetic_mp4_aac(container_sr: u32, channels: u16, asc: &[u8]) -> Vec<u8> {
    build_synthetic_mp4_aac_with_payload(
        container_sr,
        container_sr.max(1),
        channels,
        asc,
        &[0x01, 0x02, 0x03, 0x04],
    )
}

fn build_synthetic_mp4_aac_with_payload(
    mp4a_sr: u32,
    timescale: u32,
    channels: u16,
    asc: &[u8],
    frame_payload: &[u8],
) -> Vec<u8> {
    // Build esds descriptor payload (ES_Descriptor -> DecoderConfigDescriptor -> DecSpecificInfo).
    let mut dsi = vec![0x05u8, asc.len() as u8];
    dsi.extend_from_slice(asc);

    let mut dcd_body = vec![
        0x40, // objectTypeIndication: MPEG-4 Audio
        0x15, // streamType=5 (audio), upstream=0, reserved=1
        0x00, 0x00, 0x00, // bufferSizeDB
        0x00, 0x01, 0xF4, 0x00, // maxBitrate
        0x00, 0x01, 0xF4, 0x00, // avgBitrate
    ];
    dcd_body.extend_from_slice(&dsi);
    let mut dcd = vec![0x04u8, dcd_body.len() as u8];
    dcd.extend_from_slice(&dcd_body);

    let sl_cfg = [0x06u8, 0x01, 0x02];
    let mut es_body = vec![0x00, 0x01, 0x00]; // ES_ID=1, flags=0
    es_body.extend_from_slice(&dcd);
    es_body.extend_from_slice(&sl_cfg);
    let mut esds_payload = vec![0x03u8, es_body.len() as u8];
    esds_payload.extend_from_slice(&es_body);
    let esds = mp4_full_box(b"esds", 0, [0, 0, 0], &esds_payload);

    let mut mp4a_body = Vec::new();
    mp4a_body.extend_from_slice(&[0u8; 6]); // reserved
    mp4a_body.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    mp4a_body.extend_from_slice(&0u16.to_be_bytes()); // version 0
    mp4a_body.extend_from_slice(&0u16.to_be_bytes()); // revision
    mp4a_body.extend_from_slice(&0u32.to_be_bytes()); // vendor
    mp4a_body.extend_from_slice(&channels.to_be_bytes());
    mp4a_body.extend_from_slice(&16u16.to_be_bytes()); // sample_size
    mp4a_body.extend_from_slice(&0u32.to_be_bytes()); // compression_id + packet_size
    mp4a_body.extend_from_slice(&(mp4a_sr << 16).to_be_bytes()); // 16.16 fixed point
    mp4a_body.extend_from_slice(&esds);
    let mp4a = mp4_box(b"mp4a", &mp4a_body);

    let mut stsd_body = Vec::new();
    stsd_body.extend_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&mp4a);
    let stsd = mp4_full_box(b"stsd", 0, [0, 0, 0], &stsd_body);

    let stts = mp4_full_box(
        b"stts",
        0,
        [0, 0, 0],
        &[0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 4, 0], // 1 sample of 1024 ticks
    );
    let stsc = mp4_full_box(
        b"stsc",
        0,
        [0, 0, 0],
        &[0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
    );
    let mut stsz_body = Vec::with_capacity(8);
    stsz_body.extend_from_slice(&(frame_payload.len() as u32).to_be_bytes());
    stsz_body.extend_from_slice(&1u32.to_be_bytes());
    let stsz = mp4_full_box(b"stsz", 0, [0, 0, 0], &stsz_body);

    // Placeholder stco (4-byte offset patched after computing moov size).
    let ftyp = mp4_box(b"ftyp", b"M4A \x00\x00\x00\x00M4A isom");

    let build_moov = |mdat_data_offset: u32| -> Vec<u8> {
        let mut stco_body = Vec::new();
        stco_body.extend_from_slice(&1u32.to_be_bytes());
        stco_body.extend_from_slice(&mdat_data_offset.to_be_bytes());
        let stco = mp4_full_box(b"stco", 0, [0, 0, 0], &stco_body);

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd);
        stbl_body.extend_from_slice(&stts);
        stbl_body.extend_from_slice(&stsc);
        stbl_body.extend_from_slice(&stsz);
        stbl_body.extend_from_slice(&stco);
        let stbl = mp4_box(b"stbl", &stbl_body);

        let url = mp4_full_box(b"url ", 0, [0, 0, 1], &[]);
        let mut dref_body = Vec::new();
        dref_body.extend_from_slice(&1u32.to_be_bytes());
        dref_body.extend_from_slice(&url);
        let dref = mp4_full_box(b"dref", 0, [0, 0, 0], &dref_body);
        let dinf = mp4_box(b"dinf", &dref);
        let smhd = mp4_full_box(b"smhd", 0, [0, 0, 0], &[0, 0, 0, 0]);

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&smhd);
        minf_body.extend_from_slice(&dinf);
        minf_body.extend_from_slice(&stbl);
        let minf = mp4_box(b"minf", &minf_body);

        let mut mdhd_body = Vec::new();
        mdhd_body.extend_from_slice(&0u32.to_be_bytes()); // creation
        mdhd_body.extend_from_slice(&0u32.to_be_bytes()); // modification
        mdhd_body.extend_from_slice(&timescale.to_be_bytes()); // timescale
        mdhd_body.extend_from_slice(&1024u32.to_be_bytes()); // duration
        mdhd_body.extend_from_slice(&0x55C4u16.to_be_bytes()); // language
        mdhd_body.extend_from_slice(&0u16.to_be_bytes());
        let mdhd = mp4_full_box(b"mdhd", 0, [0, 0, 0], &mdhd_body);

        let mut hdlr_body = Vec::new();
        hdlr_body.extend_from_slice(&0u32.to_be_bytes());
        hdlr_body.extend_from_slice(b"soun");
        hdlr_body.extend_from_slice(&[0u8; 12]);
        hdlr_body.extend_from_slice(b"SoundHandler\0");
        let hdlr = mp4_full_box(b"hdlr", 0, [0, 0, 0], &hdlr_body);

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&mdhd);
        mdia_body.extend_from_slice(&hdlr);
        mdia_body.extend_from_slice(&minf);
        let mdia = mp4_box(b"mdia", &mdia_body);

        let mut tkhd_body = vec![0u8; 80];
        tkhd_body[8..12].copy_from_slice(&1u32.to_be_bytes()); // track_id = 1
        tkhd_body[16..20].copy_from_slice(&1024u32.to_be_bytes()); // duration
        let tkhd = mp4_full_box(b"tkhd", 0, [0, 0, 3], &tkhd_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&tkhd);
        trak_body.extend_from_slice(&mdia);
        let trak = mp4_box(b"trak", &trak_body);

        let mut mvhd_body = vec![0u8; 96];
        mvhd_body[8..12].copy_from_slice(&timescale.to_be_bytes()); // timescale
        mvhd_body[12..16].copy_from_slice(&1024u32.to_be_bytes()); // duration
        mvhd_body[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
        mvhd_body[20..22].copy_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
        mvhd_body[92..96].copy_from_slice(&2u32.to_be_bytes()); // next_track_id
        let mvhd = mp4_full_box(b"mvhd", 0, [0, 0, 0], &mvhd_body);

        let mut moov_body = Vec::new();
        moov_body.extend_from_slice(&mvhd);
        moov_body.extend_from_slice(&trak);
        mp4_box(b"moov", &moov_body)
    };

    let moov_probe = build_moov(0);
    let mdat_data_offset = (ftyp.len() + moov_probe.len() + 8) as u32;
    let moov = build_moov(mdat_data_offset);
    let mdat = mp4_box(b"mdat", frame_payload);

    let mut out = Vec::with_capacity(ftyp.len() + moov.len() + mdat.len());
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&moov);
    out.extend_from_slice(&mdat);
    out
}

fn ogg_crc32(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn build_ogg_page(flags: u8, granule: u64, serial: u32, seq: u32, payload: &[u8]) -> Vec<u8> {
    let mut page = Vec::with_capacity(28 + payload.len());
    page.extend_from_slice(b"OggS");
    page.push(0); // version
    page.push(flags);
    page.extend_from_slice(&granule.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&seq.to_le_bytes());
    page.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
    page.push(1); // 1 segment
    page.push(payload.len() as u8);
    page.extend_from_slice(payload);

    let crc = ogg_crc32(&page);
    page[22..26].copy_from_slice(&crc.to_le_bytes());
    page
}

fn build_minimal_ogg_opus() -> Vec<u8> {
    let mut opus_head = Vec::with_capacity(19);
    opus_head.extend_from_slice(b"OpusHead");
    opus_head.push(1); // version
    opus_head.push(2); // channels
    opus_head.extend_from_slice(&312u16.to_le_bytes()); // pre_skip
    opus_head.extend_from_slice(&48_000u32.to_le_bytes()); // input sample rate
    opus_head.extend_from_slice(&0i16.to_le_bytes()); // output gain
    opus_head.push(0); // channel mapping family

    let mut opus_tags = Vec::new();
    opus_tags.extend_from_slice(b"OpusTags");
    opus_tags.extend_from_slice(&4u32.to_le_bytes()); // vendor len
    opus_tags.extend_from_slice(b"warp");
    opus_tags.extend_from_slice(&0u32.to_le_bytes()); // comment list len

    let mut out = build_ogg_page(0x02, 0, 1, 0, &opus_head); // BOS
    out.extend_from_slice(&build_ogg_page(0x00, 0, 1, 1, &opus_tags)); // OpusTags header
    out.extend_from_slice(&build_ogg_page(0x04, 960, 1, 2, &[0xF8, 0xFF, 0xFE])); // EOS audio page
    out
}

#[test]
fn wav_pcm_bit_depths_and_channel_downmix_exactness() {
    // 8-bit unsigned PCM mono: [0, 64, 128, 192, 255] -> [-1.0, -0.5, 0.0, 0.5, 127/128].
    let wav_u8 = build_wav(1, 1, 16_000, 8, &[0, 64, 128, 192, 255]);
    let dec_u8 = decode_to_mono_f32(&wav_u8, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec_u8.sample_rate, 16_000);
    assert_eq!(dec_u8.orig_channels, 1);
    let expected_u8 = [-1.0_f32, -0.5, 0.0, 0.5, 127.0 / 128.0];
    assert_eq!(dec_u8.samples, expected_u8);

    // 16-bit signed PCM stereo downmix.
    let wav_s16 = build_wav_pcm16(16_000, 2, &[16_384, -16_384, 32_767, 0, -32_768, 0]);
    let dec_s16 = decode_to_mono_f32(&wav_s16, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec_s16.orig_channels, 2);
    assert!((dec_s16.samples[0] - 0.0).abs() < 1e-7);
    assert!((dec_s16.samples[1] - (32_767.0 / 32_768.0) * 0.5).abs() < 1e-7);
    assert!((dec_s16.samples[2] - (-0.5)).abs() < 1e-7);

    // 24-bit signed PCM mono: [+4194304 (+0.5), -8388608 (-1.0), 0 (0.0)].
    let mut data_s24 = Vec::new();
    for val in [4_194_304i32, -8_388_608i32, 0i32] {
        let le = val.to_le_bytes();
        data_s24.extend_from_slice(&le[..3]);
    }
    let wav_s24 = build_wav(1, 1, 16_000, 24, &data_s24);
    let dec_s24 = decode_to_mono_f32(&wav_s24, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec_s24.samples, vec![0.5_f32, -1.0_f32, 0.0_f32]);

    // 32-bit signed PCM mono: [+1073741824 (+0.5), -2147483648 (-1.0)].
    let mut data_s32 = Vec::new();
    for val in [1_073_741_824i32, i32::MIN] {
        data_s32.extend_from_slice(&val.to_le_bytes());
    }
    let wav_s32 = build_wav(1, 1, 16_000, 32, &data_s32);
    let dec_s32 = decode_to_mono_f32(&wav_s32, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec_s32.samples, vec![0.5_f32, -1.0_f32]);

    // 32-bit IEEE float 4-channel planar downmix.
    let wav_f32_4ch = build_wav_f32(16_000, 4, &[0.2, 0.4, 0.6, 0.8, -1.0, 1.0, 0.25, -0.25]);
    let dec_planar = decode_to_mono_f32(&wav_f32_4ch, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec_planar.orig_channels, 4);
    assert!((dec_planar.samples[0] - 0.5).abs() < 1e-6);
    assert!((dec_planar.samples[1] - 0.0).abs() < 1e-6);
}

#[test]
fn rejects_non_finite_float_wav_samples() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mono_wav = build_wav_f32(16_000, 1, &[0.1, bad, -0.2]);
        let err = decode_to_mono_f32(&mono_wav, DEFAULT_MAX_SAMPLES_16K).unwrap_err();
        assert!(matches!(err, AudioDspError::NonFiniteSample), "got {err:?}");

        let stereo_wav = build_wav_f32(16_000, 2, &[0.1, 0.2, 0.3, bad]);
        let err_st = decode_to_mono_f32(&stereo_wav, DEFAULT_MAX_SAMPLES_16K).unwrap_err();
        assert!(
            matches!(err_st, AudioDspError::NonFiniteSample),
            "got {err_st:?}"
        );
    }
}

#[test]
fn rejects_empty_oversized_zero_header_truncated_and_fraudulent_wavs() {
    // Empty input bytes.
    assert!(matches!(
        preprocess_audio_to_vec(&[], &AudioProfile::gemma4_unified_chat()),
        Err(AudioDspError::EmptyInput)
    ));

    // > 32 MiB input rejected before probing; exact 32 MiB passes size gate (reaches probe).
    let too_large = vec![0u8; MAX_AUDIO_INPUT_BYTES + 1];
    assert!(matches!(
        preprocess_audio_to_vec(&too_large, &AudioProfile::gemma4_unified_chat()),
        Err(AudioDspError::InputTooLarge {
            actual,
            max: MAX_AUDIO_INPUT_BYTES,
        }) if actual == MAX_AUDIO_INPUT_BYTES + 1
    ));
    let exact_max_bytes = vec![0u8; MAX_AUDIO_INPUT_BYTES];
    assert!(matches!(
        preprocess_audio_to_vec(&exact_max_bytes, &AudioProfile::gemma4_unified_chat()),
        Err(AudioDspError::InvalidFormat(_))
    ));

    // Empty WAV data chunk (0 frames).
    let empty_wav = build_wav_pcm16(16_000, 1, &[]);
    assert!(matches!(
        decode_to_mono_f32(&empty_wav, DEFAULT_MAX_SAMPLES_16K),
        Err(AudioDspError::EmptyInput)
    ));

    // 0 Hz sample rate WAV.
    let zero_sr = build_wav_pcm16(0, 1, &[100, 200]);
    assert!(matches!(
        decode_to_mono_f32(&zero_sr, DEFAULT_MAX_SAMPLES_16K),
        Err(AudioDspError::InvalidFormat(_))
    ));

    // 0-channel WAV.
    let zero_ch = build_wav(1, 0, 16_000, 16, &[0, 0, 0, 0]);
    assert!(matches!(
        decode_to_mono_f32(&zero_ch, DEFAULT_MAX_SAMPLES_16K),
        Err(AudioDspError::InvalidFormat(_) | AudioDspError::Decode(_))
    ));

    // Fraudulent huge n_frames header (claims 100M frames in a 60-byte file) -> DurationExceeded before alloc.
    let mut fraud = build_wav_pcm16(16_000, 1, &[0i16; 8]);
    let fake_data_bytes: u32 = 200_000_000;
    let fake_riff_bytes: u32 = 36 + fake_data_bytes;
    fraud[4..8].copy_from_slice(&fake_riff_bytes.to_le_bytes());
    fraud[40..44].copy_from_slice(&fake_data_bytes.to_le_bytes());
    assert!(matches!(
        decode_to_mono_f32(&fraud, DEFAULT_MAX_SAMPLES_16K),
        Err(AudioDspError::DurationExceeded {
            max_samples_16k: DEFAULT_MAX_SAMPLES_16K,
            ..
        })
    ));

    // Truncated data chunk (declares 2000 samples / 4000 bytes, file cut off after 100 bytes).
    let full = build_wav_pcm16(16_000, 1, &[1234i16; 2000]);
    let truncated = &full[..44 + 100];
    assert!(matches!(
        decode_to_mono_f32(truncated, DEFAULT_MAX_SAMPLES_16K),
        Err(AudioDspError::Decode(_))
    ));
}

#[test]
fn enforces_exact_30s_vs_30s_plus_1_ceiling_across_sample_rates() {
    for (sr, expected_cap) in [
        (8_000u32, 240_000usize),
        (16_000u32, 480_000usize),
        (44_100u32, 1_323_000usize),
        (48_000u32, 1_440_000usize),
    ] {
        assert_eq!(
            max_source_frames_for_cap(sr, DEFAULT_MAX_SAMPLES_16K),
            expected_cap as u64
        );
        assert_eq!(
            resampled_len(expected_cap, sr, TARGET_SAMPLE_RATE),
            DEFAULT_MAX_SAMPLES_16K
        );
        assert!(resampled_len(expected_cap + 1, sr, TARGET_SAMPLE_RATE) > DEFAULT_MAX_SAMPLES_16K);

        // Exact 30 s WAV succeeds.
        let ok_wav = build_wav(1, 1, sr, 8, &vec![128u8; expected_cap]);
        let dec = decode_to_mono_f32(&ok_wav, DEFAULT_MAX_SAMPLES_16K).unwrap();
        assert_eq!(dec.samples.len(), expected_cap);

        // 30 s + 1 sample rejected via header check.
        let over_wav = build_wav(1, 1, sr, 8, &vec![128u8; expected_cap + 1]);
        assert!(matches!(
            decode_to_mono_f32(&over_wav, DEFAULT_MAX_SAMPLES_16K),
            Err(AudioDspError::DurationExceeded {
                max_samples_16k: DEFAULT_MAX_SAMPLES_16K,
                ..
            })
        ));
    }

    // Streaming ceiling test (unknown WAV data size 0xFFFF_FFFF so declared num_frames is None,
    // forcing packet-by-packet enforcement to abort before copying past max_src_frames).
    let mut streaming_wav = build_wav(1, 1, 16_000, 8, &vec![128u8; 2_500]);
    streaming_wav[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    streaming_wav[40..44].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    let err = decode_to_mono_f32(&streaming_wav, 1_000).unwrap_err();
    assert!(
        matches!(
            err,
            AudioDspError::DurationExceeded {
                max_samples_16k: 1_000,
                ..
            }
        ),
        "expected streaming DurationExceeded, got {err:?}"
    );
}

#[test]
fn rejects_crafted_oversized_id3v2_header_without_oom() {
    // ID3v2.3 header claiming maximum syncsafe tag size (256 MiB - 1) followed by tiny garbage.
    // OOM protection (CVE-2026-15276) comes from symphonia-core's progressive
    // `safe_read_into_boxed_slice`, which reads in growing chunks and errors on EOF instead of
    // pre-allocating 256 MiB.
    let mut bomb = Vec::new();
    bomb.extend_from_slice(b"ID3");
    bomb.push(3); // v2.3
    bomb.push(0); // rev 0
    bomb.push(0); // flags
    bomb.extend_from_slice(&[0x7F, 0x7F, 0x7F, 0x7F]); // 268,435,455 bytes
    bomb.extend_from_slice(b"APIC\x0F\xFF\xFF\xFF\x00\x00image/png\x00\x03\x00");
    let err = decode_to_mono_f32(&bomb, DEFAULT_MAX_SAMPLES_16K).unwrap_err();
    assert!(
        matches!(
            err,
            AudioDspError::InvalidFormat(_) | AudioDspError::Decode(_)
        ),
        "expected clean rejection of oversized ID3v2 tag, got {err:?}"
    );

    // Valid ID3v2.3 tag with a 4 KiB APIC frame prepended to a valid WAV: symphonia parses the
    // tag via safe_read_into_boxed_slice while MetadataOptions limits drop retained tag/visual bytes.
    let mut framed_wav = build_id3v2_tag(b"APIC", &vec![b'X'; 4096]);
    framed_wav.extend_from_slice(&build_wav_pcm16(16_000, 1, &[16_384, -16_384]));
    let dec = decode_to_mono_f32(&framed_wav, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec.samples, vec![0.5_f32, -0.5_f32]);
}

#[test]
fn rejects_he_aac_in_isomp4_and_ogg_opus_as_unsupported_codec() {
    // 1) Explicit AOT = 5 (SBR): 00101 | 0110 (24kHz) | 0010 (2ch) | 0011 (ext 48kHz) | 00010 (AOT=2) | 000
    // Bytes: 00101_011 = 0x2B, 0_0010_001 = 0x11, 1_00010_00 = 0x88, 0_0000000 = 0x00
    let mp4_aot5 = build_synthetic_mp4_aac(48_000, 2, &[0x2B, 0x11, 0x88, 0x00]);
    let err5 = decode_to_mono_f32(&mp4_aot5, DEFAULT_MAX_SAMPLES_16K).unwrap_err();
    assert!(
        matches!(err5, AudioDspError::UnsupportedCodec(_)),
        "AOT=5 must return UnsupportedCodec, got {err5:?}"
    );

    // 2) Explicit AOT = 29 (PS): 11101 | 0110 (24kHz) | 0001 (1ch) | 0011 (ext 48kHz) | 00010 (AOT=2) | 000
    // Bytes: 11101_011 = 0xEB, 0_0001_001 = 0x09, 1_00010_00 = 0x88, 0x00
    let mp4_aot29 = build_synthetic_mp4_aac(48_000, 2, &[0xEB, 0x09, 0x88, 0x00]);
    let err29 = decode_to_mono_f32(&mp4_aot29, DEFAULT_MAX_SAMPLES_16K).unwrap_err();
    assert!(
        matches!(err29, AudioDspError::UnsupportedCodec(_)),
        "AOT=29 must return UnsupportedCodec, got {err29:?}"
    );

    // 3) Backward-compatible AOT = 2 (24kHz stereo: 0x13, 0x10) + 0x2B7 + extAOT=5 + sbrPresentFlag=1 (0x56, 0xE5, 0x98).
    let mp4_sbr_ext = build_synthetic_mp4_aac(24_000, 2, &[0x13, 0x10, 0x56, 0xE5, 0x98]);
    let err_sbr = decode_to_mono_f32(&mp4_sbr_ext, DEFAULT_MAX_SAMPLES_16K).unwrap_err();
    assert!(
        matches!(err_sbr, AudioDspError::UnsupportedCodec(_)),
        "AOT=2 + 0x2B7 SBR must return UnsupportedCodec, got {err_sbr:?}"
    );

    // 4) Backward-compatible AOT = 2 (24kHz mono: 0x13, 0x08) + 0x2B7 + extAOT=29 + psPresentFlag=1 (0x56, 0xFD, 0x98).
    let mp4_ps_ext = build_synthetic_mp4_aac(24_000, 1, &[0x13, 0x08, 0x56, 0xFD, 0x98]);
    let err_ps = decode_to_mono_f32(&mp4_ps_ext, DEFAULT_MAX_SAMPLES_16K).unwrap_err();
    assert!(
        matches!(err_ps, AudioDspError::UnsupportedCodec(_)),
        "AOT=2 + 0x2B7 PS must return UnsupportedCodec, got {err_ps:?}"
    );

    // 5) Implicit HE-AAC: container declares 48 kHz while ASC core is plain AOT=2 @ 24 kHz (0x13, 0x10).
    let mp4_implicit = build_synthetic_mp4_aac(48_000, 2, &[0x13, 0x10]);
    let err_imp = decode_to_mono_f32(&mp4_implicit, DEFAULT_MAX_SAMPLES_16K).unwrap_err();
    assert!(
        matches!(err_imp, AudioDspError::UnsupportedCodec(_)),
        "Implicit HE-AAC rate mismatch must return UnsupportedCodec, got {err_imp:?}"
    );

    // 6) Minimal Ogg Opus header -> UnsupportedCodec.
    let ogg_opus = build_minimal_ogg_opus();
    let err_opus = decode_to_mono_f32(&ogg_opus, DEFAULT_MAX_SAMPLES_16K).unwrap_err();
    assert!(
        matches!(err_opus, AudioDspError::UnsupportedCodec(_)),
        "Ogg Opus must return UnsupportedCodec, got {err_opus:?}"
    );
}

#[test]
fn bypass_16khz_is_bit_exact_and_sentinel_prefill_100pct_overwritten() {
    let samples: Vec<f32> = (0..1_600)
        .map(|i| (2.0 * PI * 440.0 * (i as f64) / 16_000.0).sin() as f32 * 0.75)
        .collect();
    let wav_16k = build_wav_f32(16_000, 1, &samples);

    // 16 kHz PCM16K bypass with 0xA5 sentinel pre-fill.
    let pcm_profile = AudioProfile::gemma4_unified_chat();
    let (meta_16k, buf_16k) = preprocess_audio_into(&wav_16k, &pcm_profile, |layout, byte_len| {
        assert_eq!(layout.kind, AudioOutputKind::Pcm16k);
        assert_eq!(layout.media_kind_id, WARP_MEDIA_AUDIO_PCM16K);
        assert_eq!(layout.dim0, 1_600);
        assert_eq!(layout.dim1, 1);
        assert_eq!(layout.dim2, 4);
        assert_eq!(byte_len, 1_600 * 4);
        Ok::<_, AudioDspError>(vec![0xA5u8; byte_len])
    })
    .unwrap();
    let out_f32 = payload_as_f32(&buf_16k);
    assert_eq!(out_f32.len(), samples.len());
    for (a, b) in out_f32.iter().zip(samples.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "16 kHz bypass must be bit-exact");
    }
    assert_eq!(meta_16k.soft_tokens, 3); // ceil(1600 / 640) = 3

    // Resampled 44.1 kHz PCM16K with 0xA5 sentinel pre-fill.
    let samples_44k: Vec<f32> = (0..4_410)
        .map(|i| (2.0 * PI * 300.0 * (i as f64) / 44_100.0).sin() as f32 * 0.5)
        .collect();
    let wav_44k = build_wav_f32(44_100, 1, &samples_44k);
    let sentinel_word = u32::from_le_bytes([0xA5; 4]);

    let (meta_44k_pcm, buf_44k_pcm) =
        preprocess_audio_into(&wav_44k, &pcm_profile, |_, byte_len| {
            Ok::<_, AudioDspError>(vec![0xA5u8; byte_len])
        })
        .unwrap();
    assert_eq!(meta_44k_pcm.num_samples_16k, 1_600);
    assert!(
        !buf_44k_pcm
            .chunks_exact(4)
            .any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == sentinel_word)
    );
    let vec_44k_pcm = preprocess_audio_to_vec(&wav_44k, &pcm_profile).unwrap();
    assert_eq!(meta_44k_pcm, vec_44k_pcm.meta);
    assert_eq!(buf_44k_pcm, vec_44k_pcm.payload);

    // MEL128 (both 16 kHz bypass and 44.1 kHz resampled) with 0xA5 sentinel pre-fill.
    let mel_profile = AudioProfile::embedding_gemma2();
    for wav in [&wav_16k, &wav_44k] {
        let (meta_mel, buf_mel) = preprocess_audio_into(wav, &mel_profile, |layout, byte_len| {
            assert_eq!(layout.kind, AudioOutputKind::Mel128);
            assert_eq!(layout.media_kind_id, WARP_MEDIA_AUDIO_MEL128);
            assert_eq!(layout.dim0, 9); // (1600 - 161) / 160 + 1 = 9
            assert_eq!(layout.dim1, MEL_BINS as u32);
            assert_eq!(layout.dim2, 4);
            assert_eq!(byte_len, 9 * MEL_BINS * 4);
            Ok::<_, AudioDspError>(vec![0xA5u8; byte_len])
        })
        .unwrap();
        assert!(
            !buf_mel
                .chunks_exact(4)
                .any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == sentinel_word)
        );
        let vec_mel = preprocess_audio_to_vec(wav, &mel_profile).unwrap();
        assert_eq!(meta_mel, vec_mel.meta);
        assert_eq!(buf_mel, vec_mel.payload);
    }

    // Parallel (> PAR_MIN_SAMPLES = 32,768 and >= PAR_CHUNK_FRAMES = 64) sentinel-prefilled
    // `preprocess_audio_into` coverage for both Polyphase (44.1 kHz) and OnTheFly (191_999 Hz)
    // `le_bytes` paths, verifying bit-exact parity with the `f32` APIs.
    for sr in [44_100u32, 191_999] {
        let src_len = (sr as usize) * 3;
        let sig: Vec<f32> = (0..src_len)
            .map(|i| (2.0 * PI * 300.0 * (i as f64) / f64::from(sr)).sin() as f32 * 0.5)
            .collect();
        let wav_3s = build_wav_f32(sr, 1, &sig);

        let expected_16k = resample_to_16k_vec(&sig, sr).unwrap();
        assert_eq!(expected_16k.len(), 48_000);
        let expected_pcm_bytes: Vec<u8> =
            expected_16k.iter().flat_map(|v| v.to_le_bytes()).collect();

        let (meta_pcm, buf_pcm) =
            preprocess_audio_into(&wav_3s, &pcm_profile, |layout, byte_len| {
                assert_eq!(layout.kind, AudioOutputKind::Pcm16k);
                assert_eq!(layout.dim0, 48_000);
                assert_eq!(byte_len, 48_000 * 4);
                Ok::<_, AudioDspError>(vec![0xA5u8; byte_len])
            })
            .unwrap();
        assert_eq!(meta_pcm.num_samples_16k, 48_000);
        assert!(
            !buf_pcm
                .chunks_exact(4)
                .any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == sentinel_word),
            "sentinel residue in parallel PCM16K le_bytes at {sr} Hz"
        );
        assert_eq!(
            buf_pcm, expected_pcm_bytes,
            "parallel PCM16K le_bytes must match f32 bit-for-bit at {sr} Hz"
        );

        let (expected_frames, expected_mel) = extract_mel128_vec(&expected_16k).unwrap();
        assert_eq!(expected_frames, 299);
        let expected_mel_bytes: Vec<u8> =
            expected_mel.iter().flat_map(|v| v.to_le_bytes()).collect();

        let (meta_mel, buf_mel) =
            preprocess_audio_into(&wav_3s, &mel_profile, |layout, byte_len| {
                assert_eq!(layout.kind, AudioOutputKind::Mel128);
                assert_eq!(layout.dim0, 299);
                assert_eq!(layout.dim1, MEL_BINS as u32);
                assert_eq!(byte_len, 299 * MEL_BINS * 4);
                Ok::<_, AudioDspError>(vec![0xA5u8; byte_len])
            })
            .unwrap();
        assert_eq!(meta_mel.dim0, 299);
        assert!(
            !buf_mel
                .chunks_exact(4)
                .any(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == sentinel_word),
            "sentinel residue in parallel MEL128 le_bytes at {sr} Hz"
        );
        assert_eq!(
            buf_mel, expected_mel_bytes,
            "parallel MEL128 le_bytes must match f32 bit-for-bit at {sr} Hz"
        );
    }

    // OutputBufferMismatch negative control.
    let err = preprocess_audio_into(&wav_16k, &pcm_profile, |_, len| {
        Ok::<_, AudioDspError>(vec![0u8; len - 4])
    })
    .unwrap_err();
    assert!(matches!(
        err,
        AudioDspError::OutputBufferMismatch {
            expected: 6_400,
            actual: 6_396,
        }
    ));
}

#[test]
fn exact_boundary_table_math_and_end_to_end() {
    // (samples_16k, expected_m_pcm, expected_t_mel, expected_m_mel)
    let table: [(usize, u32, usize, u32); 12] = [
        (0, 0, 0, 0),
        (1, 1, 0, 0),
        (160, 1, 0, 0),
        (161, 1, 1, 1),
        (320, 1, 1, 1),
        (321, 1, 2, 1),
        (640, 1, 3, 1),
        (641, 2, 4, 1), // M_pcm vs M_mel divergence
        (800, 2, 4, 1),
        (801, 2, 5, 2),
        (16_000, 25, 99, 25),
        (480_000, 750, 2_999, 750),
    ];

    let pcm_profile = AudioProfile::gemma4_unified_chat();
    let mel_profile = AudioProfile::embedding_gemma2();

    for (len, exp_m_pcm, exp_t_mel, exp_m_mel) in table {
        assert_eq!(pcm16k_soft_tokens(len), exp_m_pcm, "len={len}");
        assert_eq!(mel128_frame_count(len), exp_t_mel, "len={len}");
        assert_eq!(
            mel128_soft_tokens(exp_t_mel, DEFAULT_AUDIO_SEQ_LENGTH),
            exp_m_mel,
            "len={len}"
        );

        let wav = build_wav(1, 1, TARGET_SAMPLE_RATE, 8, &vec![128u8; len]);
        if len == 0 {
            assert!(matches!(
                preprocess_audio_to_vec(&wav, &pcm_profile),
                Err(AudioDspError::EmptyInput)
            ));
            assert!(matches!(
                preprocess_audio_to_vec(&wav, &mel_profile),
                Err(AudioDspError::EmptyInput)
            ));
            continue;
        }

        let pcm = preprocess_audio_to_vec(&wav, &pcm_profile).unwrap();
        assert_eq!(pcm.meta.num_samples_16k, len);
        assert_eq!(pcm.meta.soft_tokens, exp_m_pcm);
        assert_eq!(pcm.meta.dim0, len as u32);
        assert_eq!(pcm.meta.byte_length, len * 4);

        if len <= MEL_PAD_LEFT {
            let err = preprocess_audio_to_vec(&wav, &mel_profile).unwrap_err();
            assert!(
                matches!(
                    err,
                    AudioDspError::AudioTooShort {
                        samples_16k,
                        min_samples_16k: 161,
                    } if samples_16k == len
                ),
                "len={len}: expected AudioTooShort, got {err:?}"
            );
        } else {
            let mel = preprocess_audio_to_vec(&wav, &mel_profile).unwrap();
            assert_eq!(mel.meta.dim0 as usize, exp_t_mel);
            assert_eq!(mel.meta.dim1 as usize, MEL_BINS);
            assert_eq!(mel.meta.dim2, 4);
            assert_eq!(mel.meta.soft_tokens, exp_m_mel);
            assert_eq!(mel.meta.byte_length, exp_t_mel * MEL_BINS * 4);
        }
    }
}

#[test]
fn resampler_and_mel_invariants_and_gate_parity() {
    // 1) Resampler across all 9 edge rates: exact length, DC preservation, and ST vs PAR bit-exactness.
    let pool_1 = MediaPool::new(MediaPoolConfig {
        num_threads: 1,
        max_queued: 2,
    })
    .unwrap();
    let pool_4 = MediaPool::new(MediaPoolConfig {
        num_threads: 4,
        max_queued: 4,
    })
    .unwrap();

    for sr in [
        8_000u32, 11_025, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000,
    ] {
        // 3 s exercises the MediaPool Rayon parallel branch (>= 32,768 output samples).
        let n = (sr as usize) * 3;
        let dc = vec![1.0_f32; n];
        let out_len = resampled_len(n, sr, TARGET_SAMPLE_RATE);
        let mut out_1t = vec![0.0_f32; out_len];
        let mut out_4t = vec![0.0_f32; out_len];

        pool_1
            .install(|| resample_to_16k_into(&dc, sr, &mut out_1t))
            .unwrap();
        pool_4
            .install(|| resample_to_16k_into(&dc, sr, &mut out_4t))
            .unwrap();

        assert_eq!(
            out_1t, out_4t,
            "resample must be thread-count-invariant (bit-exact) at {sr} Hz"
        );

        // Interior of a DC=1.0 signal stays very close to 1.0 (Hann-windowed sinc DC gain).
        let mid = out_len / 2;
        assert!(
            (out_1t[mid] - 1.0).abs() < 2e-3,
            "DC gain drift at {sr} Hz: {}",
            out_1t[mid]
        );
    }

    // Tiny lengths (1, 7) across all 9 rates verify boundary-only prologue/epilogue path.
    for sr in [
        8_000u32, 11_025, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000,
    ] {
        for tiny_len in [1usize, 7] {
            let tiny = vec![0.5_f32; tiny_len];
            let res = resample_to_16k_vec(&tiny, sr).unwrap();
            assert_eq!(res.len(), resampled_len(tiny_len, sr, TARGET_SAMPLE_RATE));
            assert!(res.iter().all(|v| v.is_finite()));
        }
    }

    // Also test non-cached arbitrary rate (12 kHz -> 16 kHz).
    let sig_12k: Vec<f32> = (0..1_200).map(|i| ((i as f32) * 0.01).sin()).collect();
    let res_12k = resample_to_16k_vec(&sig_12k, 12_000).unwrap();
    assert_eq!(res_12k.len(), 1_600);
    assert!(matches!(
        resample_to_16k_into(&sig_12k, 0, &mut []),
        Err(AudioDspError::InvalidFormat(_))
    ));

    // 2) Mel128 invariants: silence -> ln(0.001), bin 0 always ln(0.001), frame 0 semicausal, Gate C parity.
    let expected_floor = (MEL_FLOOR).ln() as f32;
    let silence = vec![0.0_f32; 1_600];
    let (n_frames, mel_sil) = extract_mel128_vec(&silence).unwrap();
    assert_eq!(n_frames, 9);
    assert!(mel_sil.iter().all(|&v| v == expected_floor));

    let mut tone_a: Vec<f32> = (0..1_600)
        .map(|i| (2.0 * PI * 1000.0 * (i as f64) / 16_000.0).sin() as f32)
        .collect();
    let (_, mel_a) = extract_mel128_vec(&tone_a).unwrap();
    for frame in mel_a.chunks_exact(MEL_BINS) {
        assert_eq!(
            frame[0], expected_floor,
            "HTK linear-Hz bin 0 must be identically all-zero -> ln(0.001)"
        );
    }

    // Semicausal frame 0 only reads samples[0..160]; mutating sample 160 must leave frame 0 bit-exact.
    tone_a[160] = -0.99;
    let (_, mel_b) = extract_mel128_vec(&tone_a).unwrap();
    assert_eq!(&mel_a[..MEL_BINS], &mel_b[..MEL_BINS]);
    assert_ne!(
        &mel_a[MEL_BINS..2 * MEL_BINS],
        &mel_b[MEL_BINS..2 * MEL_BINS]
    );

    // Verify Mel128 thread-count-invariance across >= 64 frames (parallel frame-striping path).
    let long_tone: Vec<f32> = (0..32_000)
        .map(|i| (2.0 * PI * 1000.0 * (i as f64) / 16_000.0).sin() as f32)
        .collect();
    let (frames_1t, mel_1t) = pool_1.install(|| extract_mel128_vec(&long_tone)).unwrap();
    let (frames_4t, mel_4t) = pool_4.install(|| extract_mel128_vec(&long_tone)).unwrap();
    assert_eq!(frames_1t, 199);
    assert_eq!(frames_1t, frames_4t);
    assert_eq!(
        mel_1t, mel_4t,
        "Mel128 must be thread-count-invariant (bit-exact)"
    );
}

#[test]
fn profile_validation_and_domain_separated_content_hash() {
    assert!(AudioProfile::gemma4_unified_chat_with_max_samples(0).is_err());
    assert!(AudioProfile::gemma4_unified_chat_with_max_samples(MAX_CHAT_SAMPLES_16K + 1).is_err());
    let chat_max =
        AudioProfile::gemma4_unified_chat_with_max_samples(MAX_CHAT_SAMPLES_16K).unwrap();
    assert_eq!(chat_max.max_samples_16k, MAX_CHAT_SAMPLES_16K);
    assert_eq!(chat_max.max_soft_tokens, 3_000);

    let payload = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let h_pcm = compute_content_hash(WARP_MEDIA_AUDIO_PCM16K, 2, 1, 4, &payload);
    let h_mel = compute_content_hash(WARP_MEDIA_AUDIO_MEL128, 2, 1, 4, &payload);
    let h_dim = compute_content_hash(WARP_MEDIA_AUDIO_PCM16K, 1, 2, 4, &payload);
    assert_ne!(h_pcm, h_mel);
    assert_ne!(h_pcm, h_dim);

    assert!(matches!(
        AudioDspError::from(warp_media_pool::MediaPoolError::PoolClosed),
        AudioDspError::PoolClosed
    ));
    assert!(matches!(
        AudioDspError::from(warp_media_pool::MediaPoolError::Cancelled),
        AudioDspError::Cancelled
    ));
    assert!(matches!(
        AudioDspError::from(warp_media_pool::MediaPoolError::Internal("boom".to_owned())),
        AudioDspError::Internal(msg) if msg == "boom"
    ));
}

#[tokio::test]
async fn media_pool_concurrent_audio_dsp_is_bit_deterministic() {
    let pool = Arc::new(
        MediaPool::new(MediaPoolConfig {
            num_threads: 4,
            max_queued: 32,
        })
        .unwrap(),
    );

    let samples: Vec<i16> = (0..44_100)
        .map(|i| {
            let t = (i as f64) / 44_100.0;
            let s = (2.0 * PI * (220.0 + 440.0 * t) * t).sin() * 24_000.0;
            s as i16
        })
        .collect();
    let wav = Arc::new(build_wav_pcm16(44_100, 1, &samples));

    let expected_pcm = preprocess_audio_to_vec(&wav, &AudioProfile::gemma4_unified_chat()).unwrap();
    let expected_mel = preprocess_audio_to_vec(&wav, &AudioProfile::embedding_gemma2()).unwrap();

    let mut handles = Vec::new();
    for idx in 0..16 {
        let pool = Arc::clone(&pool);
        let wav = Arc::clone(&wav);
        let profile = if idx % 2 == 0 {
            AudioProfile::gemma4_unified_chat()
        } else {
            AudioProfile::embedding_gemma2()
        };
        handles.push(tokio::spawn(async move {
            let out = pool
                .run(move |_| preprocess_audio_to_vec(&wav, &profile))
                .await
                .unwrap();
            (idx % 2 == 0, out)
        }));
    }

    for handle in handles {
        let (is_pcm, out) = handle.await.unwrap();
        if is_pcm {
            assert_eq!(out, expected_pcm);
        } else {
            assert_eq!(out, expected_mel);
        }
    }
}

#[test]
fn rejects_4ghz_wav_dos_and_out_of_range_sample_rates() {
    // 45-byte WAV claiming sample_rate = 4_000_000_001 Hz -> immediate InvalidFormat (no OOM).
    let dos_wav = build_wav(1, 1, 4_000_000_001, 8, &[128u8]);
    assert_eq!(dos_wav.len(), 45);
    assert!(matches!(
        decode_to_mono_f32(&dos_wav, DEFAULT_MAX_SAMPLES_16K),
        Err(AudioDspError::InvalidFormat(_))
    ));
    assert!(matches!(
        preprocess_audio_to_vec(&dos_wav, &AudioProfile::gemma4_unified_chat()),
        Err(AudioDspError::InvalidFormat(_))
    ));

    // Boundary checks below MIN_AUDIO_SAMPLE_RATE and above MAX_AUDIO_SAMPLE_RATE.
    for bad_sr in [
        0u32,
        MIN_AUDIO_SAMPLE_RATE - 1,
        MAX_AUDIO_SAMPLE_RATE + 1,
        4_000_000_001,
    ] {
        let wav = build_wav(1, 1, bad_sr, 8, &[128u8; 4]);
        assert!(matches!(
            decode_to_mono_f32(&wav, DEFAULT_MAX_SAMPLES_16K),
            Err(AudioDspError::InvalidFormat(_))
        ));
        assert!(matches!(
            resample_to_16k_vec(&[0.0_f32; 4], bad_sr),
            Err(AudioDspError::InvalidFormat(_))
        ));
        assert!(matches!(
            resample_to_16k_into(&[0.0_f32; 4], bad_sr, &mut []),
            Err(AudioDspError::InvalidFormat(_))
        ));
    }

    // Valid inclusive bounds succeed.
    for ok_sr in [MIN_AUDIO_SAMPLE_RATE, MAX_AUDIO_SAMPLE_RATE] {
        let wav = build_wav(1, 1, ok_sr, 8, &[128u8; 64]);
        let dec = decode_to_mono_f32(&wav, DEFAULT_MAX_SAMPLES_16K).unwrap();
        assert_eq!(dec.sample_rate, ok_sr);
    }
}

#[test]
fn pathological_coprime_rate_191999hz_resamples_via_on_the_fly_fallback() {
    let sr = 191_999u32;
    let n = 19_200usize; // ~0.1 s
    let dc = vec![1.0_f32; n];
    let out_len = resampled_len(n, sr, TARGET_SAMPLE_RATE);

    let out_f32 = resample_to_16k_vec(&dc, sr).unwrap();
    assert_eq!(out_f32.len(), out_len);
    assert!(out_f32.iter().all(|v| v.is_finite()));
    assert!((out_f32[out_len / 2] - 1.0).abs() < 2e-3);

    // End-to-end PCM16K and MEL128 preprocessing at 191_999 Hz.
    let wav = build_wav_f32(sr, 1, &dc);
    let pcm = preprocess_audio_to_vec(&wav, &AudioProfile::gemma4_unified_chat()).unwrap();
    assert_eq!(pcm.meta.orig_sample_rate, sr);
    assert_eq!(pcm.meta.num_samples_16k, out_len);
    assert_eq!(payload_as_f32(&pcm.payload), out_f32);

    let mel = preprocess_audio_to_vec(&wav, &AudioProfile::embedding_gemma2()).unwrap();
    assert!(payload_as_f32(&mel.payload).iter().all(|v| v.is_finite()));
}

#[test]
fn rejects_wav_truncated_by_1_to_4_bytes_and_partial_streaming_frames() {
    // Mono s16 WAV (16 samples = 32 data bytes): truncated by 1 byte (partial frame) or 2 bytes (missing frame).
    let mono_s16 = build_wav_pcm16(16_000, 1, &[1000i16; 16]);
    for drop_bytes in [1usize, 2] {
        let err = decode_to_mono_f32(
            &mono_s16[..mono_s16.len() - drop_bytes],
            DEFAULT_MAX_SAMPLES_16K,
        )
        .unwrap_err();
        assert!(
            matches!(err, AudioDspError::Decode(_)),
            "mono s16 truncated by {drop_bytes} B must fail Decode, got {err:?}"
        );
    }

    // Stereo s16 WAV (16 frames = 64 data bytes): truncated by 1, 2, 3, or 4 bytes.
    let stereo_s16 = build_wav_pcm16(16_000, 2, &[1000i16; 32]);
    for drop_bytes in 1usize..=4 {
        let err = decode_to_mono_f32(
            &stereo_s16[..stereo_s16.len() - drop_bytes],
            DEFAULT_MAX_SAMPLES_16K,
        )
        .unwrap_err();
        assert!(
            matches!(err, AudioDspError::Decode(_)),
            "stereo s16 truncated by {drop_bytes} B must fail Decode, got {err:?}"
        );
    }

    // Streaming WAV (unknown data length 0xFFFF_FFFF) ending with a partial stereo s16 frame (17 bytes).
    let mut streaming_partial = build_wav(1, 2, 16_000, 16, &[0u8; 17]);
    streaming_partial[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    streaming_partial[40..44].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    let err = decode_to_mono_f32(&streaming_partial, DEFAULT_MAX_SAMPLES_16K).unwrap_err();
    assert!(
        matches!(err, AudioDspError::Decode(_)),
        "streaming WAV with partial trailing frame must fail Decode, got {err:?}"
    );
}

#[test]
fn mp3_valid_id3v2_truncated_midframe_and_vbr_non_xing_estimation() {
    // 1) Valid minimal 4-frame MPEG-1 Layer III (128 kbps, 44.1 kHz, mono).
    let frame = build_mpeg1_l3_frame(9, 0, true);
    let mut mp3 = Vec::new();
    for _ in 0..4 {
        mp3.extend_from_slice(&frame);
    }
    let dec = decode_to_mono_f32(&mp3, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec.sample_rate, 44_100);
    assert_eq!(dec.orig_channels, 1);
    assert_eq!(dec.samples.len(), 4 * 1_152);

    // 2) Valid minimal MP3 with ID3v2.3 header + trailing 128-byte ID3v1 TAG succeeds.
    let mut mp3_tagged = build_id3v2_tag(b"TIT2", b"\x00warp-test");
    mp3_tagged.extend_from_slice(&mp3);
    let mut id3v1 = [0u8; 128];
    id3v1[..3].copy_from_slice(b"TAG");
    mp3_tagged.extend_from_slice(&id3v1);
    let dec_tagged = decode_to_mono_f32(&mp3_tagged, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec_tagged.samples.len(), 4 * 1_152);

    // 3) Truncated MP3 mid-frame (1 byte short, half-frame short, and 1..3 bytes into last header) -> Decode.
    let cut_points = [
        mp3.len() - 1,
        mp3.len() - frame.len() / 2,
        3 * frame.len() + 3,
        3 * frame.len() + 2,
        3 * frame.len() + 1,
    ];
    for cut in cut_points {
        let err = decode_to_mono_f32(&mp3[..cut], DEFAULT_MAX_SAMPLES_16K).unwrap_err();
        assert!(
            matches!(err, AudioDspError::Decode(_)),
            "MP3 truncated to {cut}/{} bytes must fail Decode, got {err:?}",
            mp3.len()
        );
    }

    // 4) Non-Xing VBR MP3 where rough bitrate estimate overestimates duration > cap,
    //    while actual decoded duration fits <= cap (3C).
    //    17 frames @ 32 kbps (104 B each) + 3 frames @ 320 kbps (1044 B each) = 20 frames (23,040 src samples).
    //    Symphonia's 16-frame estimator sees avg 104 B/frame -> estimates ~47 frames (~19,645 @ 16k),
    //    whereas actual resampled length is 8,360 samples @ 16 kHz.
    let f_low = build_mpeg1_l3_frame(1, 0, true);
    let f_high = build_mpeg1_l3_frame(14, 0, true);
    let mut vbr_noxing = Vec::new();
    for _ in 0..17 {
        vbr_noxing.extend_from_slice(&f_low);
    }
    for _ in 0..3 {
        vbr_noxing.extend_from_slice(&f_high);
    }
    let actual_16k = resampled_len(20 * 1_152, 44_100, TARGET_SAMPLE_RATE);
    let dec_vbr = decode_to_mono_f32(&vbr_noxing, actual_16k).unwrap();
    assert_eq!(dec_vbr.samples.len(), 20 * 1_152);

    // With cap below actual decoded duration, streaming ceiling still rejects with DurationExceeded.
    assert!(matches!(
        decode_to_mono_f32(&vbr_noxing, actual_16k - 1_000),
        Err(AudioDspError::DurationExceeded { .. })
    ));
}

#[test]
fn rejects_mid_stream_sample_rate_and_channel_changes() {
    let f_44k_mono = build_mpeg1_l3_frame(9, 0, true);
    let f_48k_mono = build_mpeg1_l3_frame(9, 1, true);
    let f_44k_stereo = build_mpeg1_l3_frame(9, 0, false);

    // Mid-stream sample rate change: 44.1 kHz -> 48.0 kHz.
    let mut rate_switch = Vec::new();
    rate_switch.extend_from_slice(&f_44k_mono);
    rate_switch.extend_from_slice(&f_44k_mono);
    rate_switch.extend_from_slice(&f_48k_mono);
    assert!(matches!(
        decode_to_mono_f32(&rate_switch, DEFAULT_MAX_SAMPLES_16K),
        Err(AudioDspError::Decode(_))
    ));

    // Mid-stream channel count change: mono -> stereo.
    let mut ch_switch = Vec::new();
    ch_switch.extend_from_slice(&f_44k_mono);
    ch_switch.extend_from_slice(&f_44k_mono);
    ch_switch.extend_from_slice(&f_44k_stereo);
    assert!(matches!(
        decode_to_mono_f32(&ch_switch, DEFAULT_MAX_SAMPLES_16K),
        Err(AudioDspError::Decode(_))
    ));
}

#[test]
fn f64_wav_non_finite_rejected_and_extreme_f32_downmix_does_not_overflow() {
    // f64 IEEE float WAV with NaN, +Inf, -Inf, and finite f64 that overflows f32 -> NonFiniteSample.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300_f64] {
        let mono_f64 = build_wav_f64(16_000, 1, &[0.25, bad, -0.25]);
        assert!(matches!(
            decode_to_mono_f32(&mono_f64, DEFAULT_MAX_SAMPLES_16K),
            Err(AudioDspError::NonFiniteSample)
        ));

        let stereo_f64 = build_wav_f64(16_000, 2, &[0.1, 0.2, 0.3, bad]);
        assert!(matches!(
            decode_to_mono_f32(&stereo_f64, DEFAULT_MAX_SAMPLES_16K),
            Err(AudioDspError::NonFiniteSample)
        ));

        let quad_f64 = build_wav_f64(16_000, 4, &[0.1, 0.2, 0.3, bad]);
        assert!(matches!(
            decode_to_mono_f32(&quad_f64, DEFAULT_MAX_SAMPLES_16K),
            Err(AudioDspError::NonFiniteSample)
        ));
    }

    // Extreme finite f32 stereo/4ch values [3e38, 3e38] must NOT overflow during downmix.
    let stereo_extreme = build_wav_f32(16_000, 2, &[3e38_f32, 3e38_f32]);
    let dec_planar = decode_to_mono_f32(&stereo_extreme, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec_planar.samples, vec![3e38_f32]);

    let quad_extreme = build_wav_f32(16_000, 4, &[3e38_f32; 4]);
    let dec_q_planar = decode_to_mono_f32(&quad_extreme, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec_q_planar.samples, vec![3e38_f32]);

    // 4-channel f64 accumulation precision matches exact f64 mean bit-for-bit.
    let c = [1.0_f32, 1e-7_f32, 1e-7_f32, -1.0_f32];
    let quad_prec = build_wav_f32(16_000, 4, &c);
    let expected =
        ((f64::from(c[0]) + f64::from(c[1]) + f64::from(c[2]) + f64::from(c[3])) / 4.0_f64) as f32;
    let dec_prec = decode_to_mono_f32(&quad_prec, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec_prec.samples[0].to_bits(), expected.to_bits());
}

#[test]
fn synthetic_96khz_aac_lc_mp4_decodes_while_implicit_he_aac_rejected() {
    // AOT=2 (AAC-LC), sr_idx=0 (96 kHz), ch=2 (stereo), GA=000 -> [0x10, 0x10].
    // Canonical 6-byte silent stereo AAC-LC raw data block.
    let silent_stereo_aac = [0x21u8, 0x10, 0x04, 0x60, 0x8C, 0x1C];

    for mp4a_sr in [0u32, 96_000 & 0xFFFF] {
        let m4a_96k = build_synthetic_mp4_aac_with_payload(
            mp4a_sr,
            96_000,
            2,
            &[0x10, 0x10],
            &silent_stereo_aac,
        );
        let dec = decode_to_mono_f32(&m4a_96k, DEFAULT_MAX_SAMPLES_16K).unwrap();
        assert_eq!(dec.sample_rate, 96_000);
        assert_eq!(dec.orig_channels, 2);
        assert_eq!(dec.samples.len(), 1_024);
    }

    // Implicit HE-AAC (container 48 kHz vs ASC 24 kHz) still fails UnsupportedCodec.
    let mp4_implicit = build_synthetic_mp4_aac(48_000, 2, &[0x13, 0x10]);
    assert!(matches!(
        decode_to_mono_f32(&mp4_implicit, DEFAULT_MAX_SAMPLES_16K),
        Err(AudioDspError::UnsupportedCodec(_))
    ));
}

#[test]
fn profile_token_validation_and_soft_token_saturation() {
    // PCM16K profile with max_soft_tokens below required tokens must fail validate().
    let bad_pcm = AudioProfile {
        output_kind: AudioOutputKind::Pcm16k,
        max_samples_16k: 1_280, // requires 2 soft tokens
        max_soft_tokens: 1,
    };
    assert!(matches!(
        bad_pcm.validate(),
        Err(AudioDspError::InvalidProfile(_))
    ));
    let wav = build_wav(1, 1, 16_000, 8, &[128u8; 64]);
    assert!(matches!(
        preprocess_audio_to_vec(&wav, &bad_pcm),
        Err(AudioDspError::InvalidProfile(_))
    ));

    // Mel128 profile with max_soft_tokens == 0 fails validate().
    let bad_mel = AudioProfile {
        output_kind: AudioOutputKind::Mel128,
        max_samples_16k: 1_600,
        max_soft_tokens: 0,
    };
    assert!(matches!(
        bad_mel.validate(),
        Err(AudioDspError::InvalidProfile(_))
    ));

    // Huge usize inputs saturate cleanly without wrapping to small u32.
    assert_eq!(mel128_soft_tokens(usize::MAX, 750), 750);
    assert_eq!(pcm16k_soft_tokens(usize::MAX), u32::MAX);
}

#[test]
fn ffmpeg_interop_mp3_truncation_96khz_m4a_and_chained_ogg_reset() {
    if !Path::new("/usr/bin/ffmpeg").exists() {
        return;
    }

    let run_ffmpeg = |args: &[&str]| -> Vec<u8> {
        let out = Command::new("/usr/bin/ffmpeg")
            .args(["-v", "error"])
            .args(args)
            .output()
            .expect("spawn ffmpeg");
        assert!(
            out.status.success(),
            "ffmpeg failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    };

    let run_ffmpeg_file = |args: &[&str], ext: &str| -> Vec<u8> {
        let tmp = std::env::temp_dir().join(format!(
            "warp_audio_test_{}_{}.{ext}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let out = Command::new("/usr/bin/ffmpeg")
            .args(["-v", "error", "-y"])
            .args(args)
            .arg(&tmp)
            .output()
            .expect("spawn ffmpeg");
        assert!(
            out.status.success(),
            "ffmpeg failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        bytes
    };

    // Real CBR, VBR, and non-Xing MP3 files (plus MPEG-2 16 kHz, MPEG-2.5 8 kHz, and ID3v1+ID3v2):
    // written to seekable files so ffmpeg emits real Xing/Info/Lavc delay+padding headers.
    for (sr, extra) in [
        (44_100u32, &["-b:a", "128k"][..]),
        (44_100, &["-q:a", "4"][..]),
        (44_100, &["-b:a", "128k", "-write_xing", "0"][..]),
        (
            44_100,
            &[
                "-b:a",
                "128k",
                "-metadata",
                "title=warp",
                "-write_id3v1",
                "1",
            ][..],
        ),
        (16_000, &["-b:a", "64k"][..]),
        (8_000, &["-b:a", "32k"][..]),
    ] {
        let src_expr = format!("sine=frequency=440:sample_rate={sr}:duration=0.5");
        let mut args = vec!["-f", "lavfi", "-i", &src_expr, "-c:a", "libmp3lame"];
        args.extend_from_slice(extra);
        let mp3 = run_ffmpeg_file(&args, "mp3");

        let dec = decode_to_mono_f32(&mp3, DEFAULT_MAX_SAMPLES_16K).unwrap();
        assert_eq!(dec.sample_rate, sr);
        assert!(!dec.samples.is_empty());

        // Truncated by 1 byte -> Decode (skip ID3v1-tailed case where -1 B cuts inside ID3v1 metadata).
        let has_id3v1 = extra.contains(&"-write_id3v1");
        if !has_id3v1 {
            assert!(matches!(
                decode_to_mono_f32(&mp3[..mp3.len() - 1], DEFAULT_MAX_SAMPLES_16K),
                Err(AudioDspError::Decode(_))
            ));
        }
        // Truncated in half -> Decode.
        assert!(matches!(
            decode_to_mono_f32(&mp3[..mp3.len() / 2], DEFAULT_MAX_SAMPLES_16K),
            Err(AudioDspError::Decode(_))
        ));
    }

    // Exact frame-boundary truncation on a CBR Xing/LAME MP3 file (10 complete frames out of 21 declared):
    // MPEG frame chain is intact, so Xing/LAME `mono.len() < expected` must reject with Decode.
    let cbr_xing = run_ffmpeg_file(
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=0.5",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
        ],
        "mp3",
    );
    let mut pos = 0usize;
    if cbr_xing.len() >= 10 && &cbr_xing[..3] == b"ID3" {
        let sz = (usize::from(cbr_xing[6]) << 21)
            | (usize::from(cbr_xing[7]) << 14)
            | (usize::from(cbr_xing[8]) << 7)
            | usize::from(cbr_xing[9]);
        pos = 10 + sz;
    }
    // Step 10 exact CBR 128 kbps 44.1 kHz frames (1 Info frame + 9 audio frames).
    for _ in 0..10 {
        let pad = usize::from((cbr_xing[pos + 2] >> 1) & 1);
        pos += 417 + pad;
    }
    assert!(matches!(
        decode_to_mono_f32(&cbr_xing[..pos], DEFAULT_MAX_SAMPLES_16K),
        Err(AudioDspError::Decode(_))
    ));

    // Real ADTS AAC stream decodes cleanly via streaming duration cap.
    let adts = run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.2",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-f",
        "adts",
        "pipe:1",
    ]);
    let dec_adts = decode_to_mono_f32(&adts, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec_adts.sample_rate, 48_000);

    // Real 96 kHz AAC-LC M4A (ffmpeg writes mp4a sampleRate = 0).
    let m4a_bytes = run_ffmpeg_file(
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=96000:duration=0.1",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
        ],
        "m4a",
    );
    let dec_m4a = decode_to_mono_f32(&m4a_bytes, DEFAULT_MAX_SAMPLES_16K).unwrap();
    assert_eq!(dec_m4a.sample_rate, 96_000);

    // Chained Ogg Vorbis streams with differing sample rates (44.1 kHz + 48 kHz) -> ResetRequired -> Decode.
    let ogg1 = run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=0.1",
        "-c:a",
        "libvorbis",
        "-f",
        "ogg",
        "pipe:1",
    ]);
    let ogg2 = run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=0.1",
        "-c:a",
        "libvorbis",
        "-f",
        "ogg",
        "pipe:1",
    ]);
    let mut chained_ogg = Vec::with_capacity(ogg1.len() + ogg2.len());
    chained_ogg.extend_from_slice(&ogg1);
    chained_ogg.extend_from_slice(&ogg2);
    assert!(matches!(
        decode_to_mono_f32(&chained_ogg, DEFAULT_MAX_SAMPLES_16K),
        Err(AudioDspError::Decode(_))
    ));
}
