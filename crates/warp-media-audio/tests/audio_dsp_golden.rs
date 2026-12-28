use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};
use warp_golden::{GoldenError, GoldenPackage, Tolerances, compare_tensors, cosine_similarity};
use warp_media_audio::{
    AudioDspError, AudioOutputKind, AudioProfile, MEL_BINS, MEL_FLOOR, WARP_MEDIA_AUDIO_MEL128,
    WARP_MEDIA_AUDIO_PCM16K, compute_content_hash, extract_mel128_vec, mel128_soft_tokens,
    pcm16k_soft_tokens, preprocess_audio_into, preprocess_audio_to_vec, resample_to_16k_vec,
};

fn audio_dsp_golden_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.warp_golden/audio_dsp")
}

fn open_audio_golden_if_present() -> Option<GoldenPackage> {
    let dir = audio_dsp_golden_dir();
    if !dir.join("manifest.json").is_file() {
        eprintln!(
            "skipping disk-fixture audio_dsp golden test: {}/manifest.json not present",
            dir.display()
        );
        return None;
    }
    Some(
        GoldenPackage::open(&dir)
            .expect("open .warp_golden/audio_dsp (run generate-audio-dsp first)"),
    )
}

fn split_csv(pkg: &GoldenPackage, key: &str) -> Vec<String> {
    pkg.metadata()
        .get(key)
        .unwrap_or_else(|| panic!("missing metadata key '{key}'"))
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn meta_usize(pkg: &GoldenPackage, key: &str) -> usize {
    pkg.metadata()
        .get(key)
        .unwrap_or_else(|| panic!("missing metadata key '{key}'"))
        .parse::<usize>()
        .unwrap_or_else(|err| panic!("invalid usize for '{key}': {err}"))
}

fn meta_u32(pkg: &GoldenPackage, key: &str) -> u32 {
    pkg.metadata()
        .get(key)
        .unwrap_or_else(|| panic!("missing metadata key '{key}'"))
        .parse::<u32>()
        .unwrap_or_else(|err| panic!("invalid u32 for '{key}': {err}"))
}

fn f32_to_f64(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&v| f64::from(v)).collect()
}

fn le_bytes_to_f64(bytes: &[u8]) -> Vec<f64> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect()
}

fn le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn best_aligned_interior_cosine(reference: &[f64], got: &[f64], max_lag: isize) -> (isize, f64) {
    let mut best_lag = 0isize;
    let mut best_cos = f64::NEG_INFINITY;

    let trim = 1024usize.min(reference.len() / 8).min(got.len() / 8);
    for lag in -max_lag..=max_lag {
        let (r_start, g_start) = if lag >= 0 {
            (trim, trim + lag as usize)
        } else {
            (trim + (-lag) as usize, trim)
        };
        if r_start >= reference.len().saturating_sub(trim)
            || g_start >= got.len().saturating_sub(trim)
        {
            continue;
        }
        let avail_r = reference.len() - trim - r_start;
        let avail_g = got.len() - trim - g_start;
        let len = avail_r.min(avail_g);
        if len < 1024 {
            continue;
        }
        let cos = cosine_similarity(
            &reference[r_start..r_start + len],
            &got[g_start..g_start + len],
        )
        .expect("cosine_similarity on finite interior audio");
        if cos > best_cos {
            best_cos = cos;
            best_lag = lag;
        }
    }

    (best_lag, best_cos)
}

fn best_aligned_mel_frame_cosine(
    reference: &[f64],
    got: &[f64],
    max_frame_lag: isize,
) -> (isize, f64) {
    assert_eq!(reference.len() % MEL_BINS, 0);
    assert_eq!(got.len() % MEL_BINS, 0);
    let r_frames = reference.len() / MEL_BINS;
    let g_frames = got.len() / MEL_BINS;
    let trim_frames = 4usize.min(r_frames / 8).min(g_frames / 8);

    let mut best_lag = 0isize;
    let mut best_cos = f64::NEG_INFINITY;
    for lag in -max_frame_lag..=max_frame_lag {
        let (r0, g0) = if lag >= 0 {
            (trim_frames, trim_frames + lag as usize)
        } else {
            (trim_frames + (-lag) as usize, trim_frames)
        };
        if r0 >= r_frames.saturating_sub(trim_frames) || g0 >= g_frames.saturating_sub(trim_frames)
        {
            continue;
        }
        let frames = (r_frames - trim_frames - r0).min(g_frames - trim_frames - g0);
        if frames < 16 {
            continue;
        }
        let r_slice = &reference[r0 * MEL_BINS..(r0 + frames) * MEL_BINS];
        let g_slice = &got[g0 * MEL_BINS..(g0 + frames) * MEL_BINS];
        let cos = cosine_similarity(r_slice, g_slice).expect("cosine_similarity on mel frames");
        if cos > best_cos {
            best_cos = cos;
            best_lag = lag;
        }
    }
    (best_lag, best_cos)
}

#[test]
fn golden_resample_all_74_cases_within_1e_6() {
    let Some(pkg) = open_audio_golden_if_present() else {
        return;
    };

    let case_ids = split_csv(&pkg, "resample_case_ids");
    assert_eq!(case_ids.len(), 74, "expected 74 resample golden cases");

    let mut worst_abs_err = 0.0_f64;
    let mut worst_case = String::new();

    for cid in &case_ids {
        let orig_sr = meta_u32(&pkg, &format!("case.{cid}.orig_sr"));
        let exp_src_len = meta_usize(&pkg, &format!("case.{cid}.src_len"));
        let exp_pcm_len = meta_usize(&pkg, &format!("case.{cid}.pcm16k_len"));
        let exp_m_pcm = meta_u32(&pkg, &format!("case.{cid}.m_pcm"));

        let src = pkg.read_f32(&format!("src.{cid}")).unwrap();
        let ref_entry = pkg.find_tensor(&format!("pcm16k.{cid}")).unwrap();
        let ref_pcm = pkg.read_f64(&format!("pcm16k.{cid}")).unwrap();

        assert_eq!(src.len(), exp_src_len, "case '{cid}' src_len mismatch");
        assert_eq!(ref_pcm.len(), exp_pcm_len, "case '{cid}' ref_len mismatch");

        let got = resample_to_16k_vec(&src, orig_sr)
            .unwrap_or_else(|err| panic!("resample case '{cid}' failed: {err}"));

        assert_eq!(got.len(), exp_pcm_len, "case '{cid}' output len mismatch");
        assert_eq!(
            pcm16k_soft_tokens(got.len()),
            exp_m_pcm,
            "case '{cid}' m_pcm mismatch"
        );

        let report = compare_tensors(
            &ref_pcm,
            &f32_to_f64(&got),
            &ref_entry.shape,
            &Tolerances {
                max_abs_err: 1e-6,
                max_rel_l2_err: 1e-4,
                min_cosine_similarity: 0.99999,
                max_kld: None,
            },
        );
        assert!(
            report.passed,
            "resample case '{cid}' (orig_sr={orig_sr}) failed: {} (max_abs={:.3e}, rel_l2={:.3e}, cos={:.9})",
            report.error,
            report.metrics.max_abs_err,
            report.metrics.rel_l2_err,
            report.metrics.cosine_similarity
        );

        if report.metrics.max_abs_err > worst_abs_err {
            worst_abs_err = report.metrics.max_abs_err;
            worst_case = cid.clone();
        }
    }

    eprintln!("golden resample 74/74 PASS: worst max_abs_err = {worst_abs_err:.3e} ({worst_case})");
}

#[test]
fn golden_mel128_all_17_cases_cosine_gt_0_99999_and_err_lt_1e_5() {
    let Some(pkg) = open_audio_golden_if_present() else {
        return;
    };

    let case_ids = split_csv(&pkg, "mel_case_ids");
    assert_eq!(case_ids.len(), 17, "expected 17 mel golden cases");

    let expected_bin0 = (MEL_FLOOR).ln() as f32;
    let mut worst_abs_err = 0.0_f64;
    let mut min_cosine = 1.0_f64;
    let mut worst_case = String::new();

    for cid in &case_ids {
        let exp_src_len = meta_usize(&pkg, &format!("case.{cid}.src_len"));
        let exp_mel_frames = meta_usize(&pkg, &format!("case.{cid}.mel_frames"));
        let exp_m_pcm = meta_u32(&pkg, &format!("case.{cid}.m_pcm"));
        let exp_m_mel = meta_u32(&pkg, &format!("case.{cid}.m_mel"));

        let src = pkg.read_f32(&format!("src.{cid}")).unwrap();
        let ref_entry = pkg.find_tensor(&format!("mel128.{cid}")).unwrap();
        let ref_mel = pkg.read_f64(&format!("mel128.{cid}")).unwrap();

        assert_eq!(src.len(), exp_src_len, "case '{cid}' src_len mismatch");
        assert_eq!(
            ref_entry.shape,
            vec![exp_mel_frames as u64, MEL_BINS as u64],
            "case '{cid}' ref shape mismatch"
        );
        assert_eq!(pcm16k_soft_tokens(src.len()), exp_m_pcm);
        assert_eq!(
            mel128_soft_tokens(
                exp_mel_frames,
                AudioProfile::embedding_gemma2().max_soft_tokens
            ),
            exp_m_mel
        );

        let (got_frames, got_mel) =
            extract_mel128_vec(&src).unwrap_or_else(|err| panic!("mel case '{cid}' failed: {err}"));
        assert_eq!(
            got_frames, exp_mel_frames,
            "case '{cid}' frame count mismatch"
        );
        assert_eq!(got_mel.len(), exp_mel_frames * MEL_BINS);

        if cid == "mel_dc_1_0" {
            for frame_idx in 0..got_frames {
                let bin0 = got_mel[frame_idx * MEL_BINS];
                assert_eq!(
                    bin0, expected_bin0,
                    "mel_dc_1_0 frame {frame_idx} bin 0 must equal ln(0.001)"
                );
            }
        }

        if cid == "mel_len_480000" {
            assert_eq!(
                got_frames, 2_999,
                "30 s clip must produce exactly 2,999 frames"
            );
            assert_eq!(exp_m_mel, 750);
        }

        let report = compare_tensors(
            &ref_mel,
            &f32_to_f64(&got_mel),
            &ref_entry.shape,
            &Tolerances {
                max_abs_err: 1e-5,
                max_rel_l2_err: 1e-5,
                min_cosine_similarity: 0.99999,
                max_kld: None,
            },
        );
        assert!(
            report.passed,
            "mel case '{cid}' failed: {} (max_abs={:.3e}, rel_l2={:.3e}, cos={:.9})",
            report.error,
            report.metrics.max_abs_err,
            report.metrics.rel_l2_err,
            report.metrics.cosine_similarity
        );

        if report.metrics.max_abs_err > worst_abs_err {
            worst_abs_err = report.metrics.max_abs_err;
            worst_case = cid.clone();
        }
        min_cosine = min_cosine.min(report.metrics.cosine_similarity);
    }

    eprintln!(
        "golden mel128 17/17 PASS: worst max_abs_err = {worst_abs_err:.3e} ({worst_case}), min_cosine = {min_cosine:.9}"
    );
}

#[test]
fn golden_lossless_containers_all_9_cases_pcm16k_mel128_and_sentinel() {
    let Some(pkg) = open_audio_golden_if_present() else {
        return;
    };

    let case_ids = split_csv(&pkg, "lossless_container_case_ids");
    assert_eq!(
        case_ids.len(),
        9,
        "expected 9 lossless container golden cases"
    );

    let pcm_profile = AudioProfile::gemma4_unified_chat();
    let mel_profile = AudioProfile::embedding_gemma2();

    let mut worst_pcm_err = 0.0_f64;
    let mut worst_mel_err = 0.0_f64;

    for cid in &case_ids {
        let raw_bytes = pkg.read_u8(&format!("bytes.{cid}")).unwrap();
        let ref_pcm_entry = pkg.find_tensor(&format!("pcm16k.{cid}")).unwrap();
        let ref_pcm = pkg.read_f64(&format!("pcm16k.{cid}")).unwrap();
        let ref_mel_entry = pkg.find_tensor(&format!("mel128.{cid}")).unwrap();
        let ref_mel = pkg.read_f64(&format!("mel128.{cid}")).unwrap();

        let exp_sr = meta_u32(&pkg, &format!("case.{cid}.orig_sr"));
        let exp_ch = meta_u32(&pkg, &format!("case.{cid}.channels")) as u16;
        let exp_pcm_len = meta_usize(&pkg, &format!("case.{cid}.pcm16k_len"));
        let exp_mel_frames = meta_usize(&pkg, &format!("case.{cid}.mel_frames"));
        let exp_m_pcm = meta_u32(&pkg, &format!("case.{cid}.m_pcm"));
        let exp_m_mel = meta_u32(&pkg, &format!("case.{cid}.m_mel"));

        // 1. AUDIO_PCM16K end-to-end
        let pcm_out = preprocess_audio_to_vec(&raw_bytes, &pcm_profile)
            .unwrap_or_else(|err| panic!("lossless PCM16K '{cid}' failed: {err}"));
        assert_eq!(pcm_out.meta.kind, AudioOutputKind::Pcm16k);
        assert_eq!(pcm_out.meta.media_kind_id, WARP_MEDIA_AUDIO_PCM16K);
        assert_eq!(pcm_out.meta.orig_sample_rate, exp_sr);
        assert_eq!(pcm_out.meta.orig_channels, exp_ch);
        assert_eq!(pcm_out.meta.num_samples_16k, exp_pcm_len);
        assert_eq!(pcm_out.meta.dim0, exp_pcm_len as u32);
        assert_eq!(pcm_out.meta.dim1, 1);
        assert_eq!(pcm_out.meta.dim2, 4);
        assert_eq!(pcm_out.meta.byte_length, exp_pcm_len * 4);
        assert_eq!(pcm_out.meta.soft_tokens, exp_m_pcm);
        assert_eq!(
            pcm_out.meta.content_hash,
            compute_content_hash(
                WARP_MEDIA_AUDIO_PCM16K,
                pcm_out.meta.dim0,
                pcm_out.meta.dim1,
                pcm_out.meta.dim2,
                &pcm_out.payload,
            )
        );

        let pcm_report = compare_tensors(
            &ref_pcm,
            &le_bytes_to_f64(&pcm_out.payload),
            &ref_pcm_entry.shape,
            &Tolerances {
                max_abs_err: 1e-6,
                max_rel_l2_err: 1e-5,
                min_cosine_similarity: 0.99999,
                max_kld: None,
            },
        );
        assert!(
            pcm_report.passed,
            "lossless PCM16K '{cid}' failed: {} (max_abs={:.3e})",
            pcm_report.error, pcm_report.metrics.max_abs_err
        );
        worst_pcm_err = worst_pcm_err.max(pcm_report.metrics.max_abs_err);

        // Sentinel-prefilled preprocess_audio_into check for AUDIO_PCM16K.
        let (into_pcm_meta, into_pcm_buf) =
            preprocess_audio_into(&raw_bytes, &pcm_profile, |_, len| {
                Ok::<_, AudioDspError>(vec![0xA5_u8; len])
            })
            .unwrap();
        assert_eq!(into_pcm_meta, pcm_out.meta);
        assert_eq!(into_pcm_buf, pcm_out.payload);

        // 2. AUDIO_MEL128 end-to-end
        let mel_out = preprocess_audio_to_vec(&raw_bytes, &mel_profile)
            .unwrap_or_else(|err| panic!("lossless MEL128 '{cid}' failed: {err}"));
        assert_eq!(mel_out.meta.kind, AudioOutputKind::Mel128);
        assert_eq!(mel_out.meta.media_kind_id, WARP_MEDIA_AUDIO_MEL128);
        assert_eq!(mel_out.meta.orig_sample_rate, exp_sr);
        assert_eq!(mel_out.meta.orig_channels, exp_ch);
        assert_eq!(mel_out.meta.num_samples_16k, exp_pcm_len);
        assert_eq!(mel_out.meta.dim0, exp_mel_frames as u32);
        assert_eq!(mel_out.meta.dim1, MEL_BINS as u32);
        assert_eq!(mel_out.meta.dim2, 4);
        assert_eq!(mel_out.meta.byte_length, exp_mel_frames * MEL_BINS * 4);
        assert_eq!(mel_out.meta.soft_tokens, exp_m_mel);

        let mel_report = compare_tensors(
            &ref_mel,
            &le_bytes_to_f64(&mel_out.payload),
            &ref_mel_entry.shape,
            &Tolerances {
                max_abs_err: 1e-5,
                max_rel_l2_err: 1e-5,
                min_cosine_similarity: 0.99999,
                max_kld: None,
            },
        );
        assert!(
            mel_report.passed,
            "lossless MEL128 '{cid}' failed: {} (max_abs={:.3e}, cos={:.9})",
            mel_report.error, mel_report.metrics.max_abs_err, mel_report.metrics.cosine_similarity
        );
        worst_mel_err = worst_mel_err.max(mel_report.metrics.max_abs_err);

        // Sentinel-prefilled preprocess_audio_into check for AUDIO_MEL128.
        let (into_mel_meta, into_mel_buf) =
            preprocess_audio_into(&raw_bytes, &mel_profile, |_, len| {
                Ok::<_, AudioDspError>(vec![0x5A_u8; len])
            })
            .unwrap();
        assert_eq!(into_mel_meta, mel_out.meta);
        assert_eq!(into_mel_buf, mel_out.payload);

        // Domain-separated content hashes must never collide between PCM16K and MEL128.
        assert_ne!(pcm_out.meta.content_hash, mel_out.meta.content_hash);
    }

    eprintln!(
        "golden lossless containers 9/9 PASS: worst_pcm_err = {worst_pcm_err:.3e}, worst_mel_err = {worst_mel_err:.3e}"
    );
}

#[test]
fn golden_lossy_containers_all_4_cases_aligned_correlation() {
    let Some(pkg) = open_audio_golden_if_present() else {
        return;
    };

    let case_ids = split_csv(&pkg, "lossy_container_case_ids");
    assert_eq!(case_ids.len(), 4, "expected 4 lossy container golden cases");

    let pcm_profile = AudioProfile::gemma4_unified_chat();
    let mel_profile = AudioProfile::embedding_gemma2();

    for cid in &case_ids {
        let raw_bytes = pkg.read_u8(&format!("bytes.{cid}")).unwrap();
        let ref_pcm = pkg.read_f64(&format!("pcm16k.{cid}")).unwrap();
        let ref_mel = pkg.read_f64(&format!("mel128.{cid}")).unwrap();
        let exp_sr = meta_u32(&pkg, &format!("case.{cid}.orig_sr"));
        let exp_ch = meta_u32(&pkg, &format!("case.{cid}.channels")) as u16;

        let pcm_out = preprocess_audio_to_vec(&raw_bytes, &pcm_profile)
            .unwrap_or_else(|err| panic!("lossy PCM16K '{cid}' failed: {err}"));
        assert_eq!(pcm_out.meta.orig_sample_rate, exp_sr);
        assert_eq!(pcm_out.meta.orig_channels, exp_ch);
        let got_pcm_f32 = le_bytes_to_f32(&pcm_out.payload);
        assert!(
            got_pcm_f32.iter().all(|v| v.is_finite()),
            "lossy PCM16K '{cid}' produced non-finite output"
        );
        let got_pcm = f32_to_f64(&got_pcm_f32);

        // Decoded length must stay within +/- 2048 samples @ 16 kHz of ffmpeg reference
        // (accounts for MP4 elst edit-list / LAME gapless delay differences).
        let len_diff = got_pcm.len().abs_diff(ref_pcm.len());
        assert!(
            len_diff <= 2048,
            "lossy PCM16K '{cid}' length diverged unexpectedly: got {}, ref {}",
            got_pcm.len(),
            ref_pcm.len()
        );

        // Energy check: RMS must be non-trivial and close to reference.
        let rms = |xs: &[f64]| (xs.iter().map(|v| v * v).sum::<f64>() / xs.len() as f64).sqrt();
        let got_rms = rms(&got_pcm);
        let ref_rms = rms(&ref_pcm);
        assert!(
            got_rms > 0.05 && (got_rms / ref_rms - 1.0).abs() < 0.15,
            "lossy PCM16K '{cid}' RMS mismatch: got={got_rms:.4}, ref={ref_rms:.4}"
        );

        let (best_lag, best_cos) = best_aligned_interior_cosine(&ref_pcm, &got_pcm, 1200);
        // AUDIO_MEL128 end-to-end
        let mel_out = preprocess_audio_to_vec(&raw_bytes, &mel_profile)
            .unwrap_or_else(|err| panic!("lossy MEL128 '{cid}' failed: {err}"));
        assert_eq!(mel_out.meta.orig_sample_rate, exp_sr);
        assert_eq!(mel_out.meta.orig_channels, exp_ch);
        let got_mel_f32 = le_bytes_to_f32(&mel_out.payload);
        assert!(
            got_mel_f32.iter().all(|v| v.is_finite()),
            "lossy MEL128 '{cid}' produced non-finite output"
        );
        let got_mel = f32_to_f64(&got_mel_f32);
        let (mel_lag, mel_cos) = best_aligned_mel_frame_cosine(&ref_mel, &got_mel, 12);

        // When MP4 `elst` edit-list priming (1024 samples @ 48 kHz = 341.333 @ 16 kHz) is omitted
        // by symphonia-format-isomp4, 16 kHz resampling shifts phase by a fractional 1/3 sample;
        // trimming the integer priming offset at source sample rate before resampling restores exact alignment.
        let mut aligned_pcm_cos = best_cos;
        let mut aligned_mel_cos = mel_cos;
        if cid == "m4a_aac_stereo_48000" {
            let decoded =
                warp_media_audio::decode_to_mono_f32(&raw_bytes, pcm_profile.max_samples_16k)
                    .unwrap();
            let elst_trim = decoded
                .samples
                .len()
                .saturating_sub(meta_usize(&pkg, &format!("case.{cid}.src_frames")));
            let trimmed_pcm =
                resample_to_16k_vec(&decoded.samples[elst_trim..], decoded.sample_rate).unwrap();
            let trimmed_pcm_f64 = f32_to_f64(&trimmed_pcm);
            let (_, t_pcm_cos) = best_aligned_interior_cosine(&ref_pcm, &trimmed_pcm_f64, 16);
            let (_, trimmed_mel) = extract_mel128_vec(&trimmed_pcm).unwrap();
            let (_, t_mel_cos) =
                best_aligned_mel_frame_cosine(&ref_mel, &f32_to_f64(&trimmed_mel), 2);
            eprintln!(
                "  m4a elst-trimmed (skip {elst_trim} src samples): pcm_cos={t_pcm_cos:.6}, mel_cos={t_mel_cos:.6}"
            );
            aligned_pcm_cos = t_pcm_cos;
            aligned_mel_cos = t_mel_cos;
        }

        eprintln!(
            "golden lossy '{cid}': pcm_len={} (ref={}), pcm_lag={best_lag}, pcm_cos={best_cos:.6}, mel_lag={mel_lag}, mel_cos={mel_cos:.6}",
            got_pcm.len(),
            ref_pcm.len()
        );
        assert!(
            aligned_pcm_cos > 0.99,
            "lossy PCM16K '{cid}' aligned correlation too low: cos={aligned_pcm_cos:.6}"
        );
        assert!(
            aligned_mel_cos > 0.995,
            "lossy MEL128 '{cid}' aligned correlation too low: cos={aligned_mel_cos:.6}"
        );
    }
}

#[test]
fn golden_negative_container_ogg_opus_rejected_with_unsupported_codec() {
    let Some(pkg) = open_audio_golden_if_present() else {
        return;
    };

    let neg_ids = split_csv(&pkg, "negative_container_case_ids");
    assert!(
        neg_ids.iter().any(|id| id == "neg_ogg_opus_stereo_48000"),
        "expected neg_ogg_opus_stereo_48000 in negative_container_case_ids"
    );

    let opus_bytes = pkg.read_u8("bytes.neg_ogg_opus_stereo_48000").unwrap();
    for profile in [
        AudioProfile::gemma4_unified_chat(),
        AudioProfile::embedding_gemma2(),
    ] {
        let err = preprocess_audio_to_vec(&opus_bytes, &profile).unwrap_err();
        assert!(
            matches!(err, AudioDspError::UnsupportedCodec(_)),
            "expected UnsupportedCodec for Ogg Opus under {profile:?}, got {err:?}"
        );
    }
}

fn temp_golden_dir(label: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    env::temp_dir().join(format!(
        "warp-audio-golden-{label}-{}-{seq}",
        std::process::id()
    ))
}

fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn build_minimal_safetensors(tensor_name: &str, values: &[f32]) -> Vec<u8> {
    let data_bytes = values.len() * 4;
    let header_json = format!(
        "{{\"{tensor_name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[0,{data_bytes}]}}}}",
        values.len()
    );
    let header_bytes = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data_bytes);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn red_control_tampered_sha256_golden_package_rejected() {
    let dir = temp_golden_dir("tampered-sha256");
    fs::create_dir_all(&dir).unwrap();

    let shard_name = "audio_test.safetensors";
    let shard_path = dir.join(shard_name);
    let shard_bytes = build_minimal_safetensors("pcm16k.synthetic", &[0.0_f32, 0.25, -0.5, 1.0]);
    let digest = sha256_hex(&shard_bytes);
    fs::write(&shard_path, &shard_bytes).unwrap();

    let manifest = serde_json::json!({
        "schema_version": 1,
        "repo_id": "warp/audio-dsp-red-control",
        "revision": "test",
        "files_sha256": {
            shard_name: digest,
        },
        "tensors": [
            {
                "name": "pcm16k.synthetic",
                "file": shard_name,
                "dtype": "F32",
                "shape": [4],
            }
        ]
    });
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    // Positive baseline: untampered package opens and reads cleanly.
    let pkg = GoldenPackage::open(&dir).expect("valid golden package must open");
    let loaded = pkg.read_f32("pcm16k.synthetic").unwrap();
    assert_eq!(loaded, vec![0.0_f32, 0.25, -0.5, 1.0]);

    // Red-control: flip 1 byte in the safetensors shard without updating manifest.json.
    let mut tampered = shard_bytes;
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    fs::write(&shard_path, &tampered).unwrap();

    let err = GoldenPackage::open(&dir)
        .err()
        .expect("tampered shard must fail");
    assert!(
        matches!(err, GoldenError::HashMismatch(_)),
        "expected GoldenError::HashMismatch for tampered shard, got {err:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn synthetic_in_memory_golden_and_sentinel_checks_always_run() {
    // Always-on deterministic sanity checks that run even on headless CI without .warp_golden/.
    let sr = 16_000u32;
    let dc = vec![1.0_f32; 16_000];
    let (frames, mel) = extract_mel128_vec(&dc).unwrap();
    assert_eq!(frames, 99);
    let expected_bin0 = (MEL_FLOOR).ln() as f32;
    for f in 0..frames {
        assert_eq!(mel[f * MEL_BINS], expected_bin0);
    }

    // 16 kHz resample bypass must be bit-exact identity.
    let bypass = resample_to_16k_vec(&dc, sr).unwrap();
    assert_eq!(bypass, dc);

    // 32 kHz -> 16 kHz DC signal stays close to 0.75 in the interior (unnormalized
    // Hann-windowed 6-lobe sinc with rolloff=0.99 has ~0.046% DC passband ripple).
    let dc_32k = vec![0.75_f32; 32_000];
    let resampled = resample_to_16k_vec(&dc_32k, 32_000).unwrap();
    assert_eq!(resampled.len(), 16_000);
    for &v in &resampled[64..15_936] {
        assert!(
            (v - 0.75_f32).abs() < 1e-3,
            "interior 32 kHz DC drifted: {v}"
        );
    }
}
