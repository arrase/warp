#![forbid(unsafe_code)]

use std::env;
use std::f64::consts::PI;
use std::hint::black_box;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use warp_media_audio::{
    AudioDspError, AudioOutputKind, AudioProfile, ProcessedAudioMeta, preprocess_audio_into,
};
use warp_media_pool::MediaPool;
use warp_media_pool::bench::{
    BenchCaseJson, BenchStats, CliArgs, WARMUP_ITERS, build_result_doc, compute_stats,
    detect_git_sha, detect_host_cpu, format_bench_result_json, parse_args, print_usage,
    read_rss_peak_mib, write_json_output,
};

const SUITE_NAME: &str = "audio_dsp";
const METRIC_NAME: &str = "audio_dsp_latency";
const CLIP_DURATION_SECS: usize = 30;
const STAGING_ALIGN: usize = 64;
const STAGING_SLOT_BYTES: usize = 2 * 1024 * 1024; // > 1.83 MiB (30 s f32 PCM16K)

enum BenchInput {
    Single(Arc<Vec<u8>>),
    Batch(Vec<Vec<u8>>),
}

struct BenchFixture {
    id: &'static str,
    profile: AudioProfile,
    clip_duration_s: f64,
    input: BenchInput,
}

struct MeasuredCase {
    stats: BenchStats,
    rss_peak_mib: f64,
    clip_duration_s: f64,
    sample_metas: Vec<ProcessedAudioMeta>,
}

struct AlignedStagingBuf {
    backing: Vec<u8>,
    offset: usize,
}

impl AlignedStagingBuf {
    fn new(capacity_bytes: usize) -> Self {
        let backing = vec![0u8; capacity_bytes + STAGING_ALIGN];
        let addr = backing.as_ptr() as usize;
        let offset = (STAGING_ALIGN - (addr % STAGING_ALIGN)) % STAGING_ALIGN;
        Self { backing, offset }
    }

    fn slice_mut(&mut self, len: usize) -> Result<&mut [u8], AudioDspError> {
        let end = self.offset + len;
        if end > self.backing.len() {
            return Err(AudioDspError::OutputBufferMismatch {
                expected: len,
                actual: self.backing.len().saturating_sub(self.offset),
            });
        }
        Ok(&mut self.backing[self.offset..end])
    }
}

/// Synthesizes a deterministic speech-like multi-harmonic 16-bit PCM RIFF WAV in memory.
fn build_wav_s16le(sample_rate: u32, channels: u16, num_frames: usize, seed: u32) -> Vec<u8> {
    let ch = usize::from(channels);
    let data_bytes = num_frames * ch * 2;
    let block_align = channels * 2;
    let byte_rate = sample_rate * u32::from(block_align);
    let riff_size = 36u32 + (data_bytes as u32);

    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_bytes as u32).to_le_bytes());

    let inv_sr = 1.0 / f64::from(sample_rate);
    let seed_phase = f64::from(seed) * 0.37;
    let f1 = 2.0 * PI * 140.0 * inv_sr;
    let f2 = 2.0 * PI * 720.0 * inv_sr;
    let f3 = 2.0 * PI * 2400.0 * inv_sr;
    let env_w = 2.0 * PI * 4.0 * inv_sr;

    for i in 0..num_frames {
        let fi = i as f64;
        let env = 0.55 + 0.45 * (fi * env_w + seed_phase).sin();
        let base = 0.40 * (fi * f1 + seed_phase).sin()
            + 0.25 * (fi * f2 + seed_phase * 1.3).sin()
            + 0.15 * (fi * f3 + seed_phase * 1.7).sin();
        for c in 0..ch {
            let ch_scale = if c == 0 { 1.0 } else { 0.85 };
            let sample = (env * base * ch_scale).clamp(-0.95, 0.95);
            let q = (sample * 32767.0).round() as i16;
            out.extend_from_slice(&q.to_le_bytes());
        }
    }
    out
}

fn build_fixtures() -> Vec<BenchFixture> {
    let wav_44k1_stereo = Arc::new(build_wav_s16le(44_100, 2, 44_100 * CLIP_DURATION_SECS, 1));
    let wav_48k_stereo = Arc::new(build_wav_s16le(48_000, 2, 48_000 * CLIP_DURATION_SECS, 2));
    let wav_16k_mono = Arc::new(build_wav_s16le(16_000, 1, 16_000 * CLIP_DURATION_SECS, 3));
    let batch_48k: Vec<Vec<u8>> = (0..4u32)
        .map(|idx| build_wav_s16le(48_000, 2, 48_000 * CLIP_DURATION_SECS, 10 + idx))
        .collect();

    let pcm_profile = AudioProfile::gemma4_unified_chat();
    let mel_profile = AudioProfile::embedding_gemma2();
    let single_s = CLIP_DURATION_SECS as f64;

    vec![
        BenchFixture {
            id: "30s_wav_44k1_stereo_pcm16k",
            profile: pcm_profile,
            clip_duration_s: single_s,
            input: BenchInput::Single(Arc::clone(&wav_44k1_stereo)),
        },
        BenchFixture {
            id: "30s_wav_44k1_stereo_mel128",
            profile: mel_profile,
            clip_duration_s: single_s,
            input: BenchInput::Single(wav_44k1_stereo),
        },
        BenchFixture {
            id: "30s_wav_48k_stereo_pcm16k",
            profile: pcm_profile,
            clip_duration_s: single_s,
            input: BenchInput::Single(Arc::clone(&wav_48k_stereo)),
        },
        BenchFixture {
            id: "30s_wav_48k_stereo_mel128",
            profile: mel_profile,
            clip_duration_s: single_s,
            input: BenchInput::Single(wav_48k_stereo),
        },
        BenchFixture {
            id: "30s_wav_16k_mono_pcm16k_bypass",
            profile: pcm_profile,
            clip_duration_s: single_s,
            input: BenchInput::Single(Arc::clone(&wav_16k_mono)),
        },
        BenchFixture {
            id: "30s_wav_16k_mono_mel128",
            profile: mel_profile,
            clip_duration_s: single_s,
            input: BenchInput::Single(wav_16k_mono),
        },
        BenchFixture {
            id: "batch4x_30s_wav_48k_stereo_mel128",
            profile: mel_profile,
            clip_duration_s: single_s * 4.0,
            input: BenchInput::Batch(batch_48k),
        },
    ]
}

fn run_fixture_once(
    pool: &MediaPool,
    fixture: &BenchFixture,
    staging_slots: &mut [AlignedStagingBuf],
) -> Result<Vec<ProcessedAudioMeta>, AudioDspError> {
    let profile = fixture.profile;
    match &fixture.input {
        BenchInput::Single(bytes) => {
            let slot = &mut staging_slots[0];
            let (meta, buf) = pool
                .install(|| preprocess_audio_into(bytes, &profile, |_, len| slot.slice_mut(len)))?;
            black_box(buf);
            Ok(vec![meta])
        }
        BenchInput::Batch(batch) => {
            let active_slots = &mut staging_slots[..batch.len()];
            pool.install(|| {
                batch
                    .par_iter()
                    .zip(active_slots.par_iter_mut())
                    .map(|(bytes, slot)| {
                        let (meta, buf) =
                            preprocess_audio_into(bytes, &profile, |_, len| slot.slice_mut(len))?;
                        black_box(buf);
                        Ok(meta)
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
        }
    }
}

fn measure_fixture(
    pool: &MediaPool,
    fixture: &BenchFixture,
    staging_slots: &mut [AlignedStagingBuf],
    iters: usize,
) -> Result<MeasuredCase, String> {
    let mut last_metas = Vec::new();
    for _ in 0..WARMUP_ITERS {
        last_metas = run_fixture_once(pool, fixture, staging_slots)
            .map_err(|err| format!("warmup failed for '{}': {err}", fixture.id))?;
        black_box(&last_metas);
    }

    let mut samples_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        let metas = run_fixture_once(pool, fixture, staging_slots)
            .map_err(|err| format!("timed run failed for '{}': {err}", fixture.id))?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        black_box(&metas);
        samples_ms.push(elapsed_ms);
    }

    let stats = compute_stats(&samples_ms)?;
    let rss_peak_mib = read_rss_peak_mib();
    Ok(MeasuredCase {
        stats,
        rss_peak_mib,
        clip_duration_s: fixture.clip_duration_s,
        sample_metas: last_metas,
    })
}

fn build_telemetry(measured: &MeasuredCase) -> Option<serde_json::Value> {
    let first = measured.sample_metas.first()?;
    let samples_16k: usize = measured
        .sample_metas
        .iter()
        .map(|m| m.num_samples_16k)
        .sum();
    let mel_frames: u64 = measured
        .sample_metas
        .iter()
        .map(|m| match m.kind {
            AudioOutputKind::Mel128 => u64::from(m.dim0),
            AudioOutputKind::Pcm16k => 0,
        })
        .sum();
    let output_bytes: usize = measured.sample_metas.iter().map(|m| m.byte_length).sum();
    let rtf_p50 = (measured.stats.p50 / 1000.0) / measured.clip_duration_s;
    let rtf_p95 = (measured.stats.p95 / 1000.0) / measured.clip_duration_s;

    Some(serde_json::json!({
        "clip_duration_s": measured.clip_duration_s,
        "mel_frames": mel_frames,
        "output_bytes": output_bytes,
        "rtf_p50": rtf_p50,
        "rtf_p95": rtf_p95,
        "samples_16k": samples_16k,
        "source_channels": first.orig_channels,
        "source_sr": first.orig_sample_rate,
    }))
}

fn run_suite(args: CliArgs, fixtures: &[BenchFixture]) -> Result<(), String> {
    let pool = MediaPool::with_defaults()
        .map_err(|err| format!("failed to initialize MediaPool: {err}"))?;
    let (cpu_model, cpu_isa) = detect_host_cpu();

    let max_batch = fixtures
        .iter()
        .map(|f| match &f.input {
            BenchInput::Single(_) => 1,
            BenchInput::Batch(b) => b.len(),
        })
        .max()
        .unwrap_or(1);
    let mut staging_slots: Vec<AlignedStagingBuf> = (0..max_batch)
        .map(|_| AlignedStagingBuf::new(STAGING_SLOT_BYTES))
        .collect();

    let mut cases = Vec::with_capacity(fixtures.len());
    for fixture in fixtures {
        let measured = measure_fixture(&pool, fixture, &mut staging_slots, args.iters)?;
        cases.push(BenchCaseJson::l1_latency_ms(
            SUITE_NAME,
            METRIC_NAME,
            fixture.id,
            measured.stats,
            measured.rss_peak_mib,
            build_telemetry(&measured),
        ));
    }

    let doc = build_result_doc(args.gpu_slug, cpu_model, cpu_isa, detect_git_sha(), cases);
    let json = format_bench_result_json(&doc)?;
    write_json_output(args.output.as_deref(), &json)
}

fn run_main() -> Result<(), String> {
    let Some(args) = parse_args(env::args())? else {
        print_usage("bench_audio_dsp");
        return Ok(());
    };
    let fixtures = build_fixtures();
    run_suite(args, &fixtures)
}

fn main() -> ExitCode {
    match run_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    fn temp_output_path(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        env::temp_dir()
            .join(format!(
                "warp-bench-audio-dsp-{label}-{}-{id}",
                std::process::id()
            ))
            .join("nested")
            .join("result.json")
    }

    #[test]
    fn staging_buffer_alignment_and_bounds() {
        let mut buf = AlignedStagingBuf::new(256);
        let slice = buf.slice_mut(128).unwrap();
        assert_eq!(slice.as_ptr() as usize % STAGING_ALIGN, 0);
        assert!(buf.slice_mut(1024).is_err());
    }

    #[test]
    fn run_suite_writes_valid_schema_and_telemetry_and_handles_corrupt_input() {
        let out_path = temp_output_path("suite");
        let root_dir = out_path.parent().unwrap().parent().unwrap().to_path_buf();

        let wav_16k = Arc::new(build_wav_s16le(16_000, 1, 1_600, 1));
        let wav_48k = build_wav_s16le(48_000, 2, 4_800, 2);
        let fixtures = vec![
            BenchFixture {
                id: "small_16k_pcm",
                profile: AudioProfile::gemma4_unified_chat(),
                clip_duration_s: 0.1,
                input: BenchInput::Single(Arc::clone(&wav_16k)),
            },
            BenchFixture {
                id: "small_16k_mel",
                profile: AudioProfile::embedding_gemma2(),
                clip_duration_s: 0.1,
                input: BenchInput::Single(wav_16k),
            },
            BenchFixture {
                id: "small_batch_mel",
                profile: AudioProfile::embedding_gemma2(),
                clip_duration_s: 0.2,
                input: BenchInput::Batch(vec![wav_48k.clone(), wav_48k]),
            },
        ];

        run_suite(
            CliArgs {
                output: Some(out_path.clone()),
                gpu_slug: "rtx5060ti_16g".to_owned(),
                iters: 2,
            },
            &fixtures,
        )
        .unwrap();

        let written = fs::read_to_string(&out_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&written).unwrap();
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(parsed["gpu_slug"], "rtx5060ti_16g");
        assert_eq!(parsed["throttled"], false);
        let cases = parsed["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 3);

        assert_eq!(cases[0]["suite"], "audio_dsp");
        assert_eq!(cases[0]["metric"], "audio_dsp_latency");
        assert_eq!(cases[0]["unit"], "ms");
        assert_eq!(cases[0]["direction"], "lower_is_better");
        assert_eq!(cases[0]["level"], "L1");
        assert_eq!(cases[0]["vram_peak_mib"], 0.0);
        assert_eq!(cases[0]["telemetry"]["samples_16k"], 1600);
        assert_eq!(cases[0]["telemetry"]["mel_frames"], 0);
        assert_eq!(cases[0]["telemetry"]["source_sr"], 16000);
        assert_eq!(cases[0]["telemetry"]["source_channels"], 1);

        assert_eq!(cases[1]["telemetry"]["mel_frames"], 9);
        assert_eq!(cases[1]["telemetry"]["output_bytes"], 9 * 128 * 4);
        assert!(cases[1]["telemetry"]["rtf_p50"].as_f64().unwrap() > 0.0);

        assert_eq!(cases[2]["telemetry"]["samples_16k"], 3200);
        assert_eq!(cases[2]["telemetry"]["mel_frames"], 18);
        assert_eq!(cases[2]["telemetry"]["source_sr"], 48000);
        assert_eq!(cases[2]["telemetry"]["source_channels"], 2);

        let _ = fs::remove_dir_all(&root_dir);

        // Corrupt fixture fails deterministically during warmup.
        let corrupt = vec![BenchFixture {
            id: "corrupt_audio",
            profile: AudioProfile::gemma4_unified_chat(),
            clip_duration_s: 1.0,
            input: BenchInput::Single(Arc::new(b"not-valid-audio".to_vec())),
        }];
        let err = run_suite(
            CliArgs {
                output: None,
                gpu_slug: "cpu".to_owned(),
                iters: 1,
            },
            &corrupt,
        )
        .unwrap_err();
        assert!(err.contains("warmup failed"));
    }
}
