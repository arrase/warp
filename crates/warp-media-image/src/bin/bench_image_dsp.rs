#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::hint::black_box;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::Arc;
use std::time::Instant;

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{
    DynamicImage, ExtendedColorType, ImageEncoder, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage,
};
use rayon::prelude::*;
use serde::Serialize;
use warp_media_image::{
    Gemma4Profile, ImageDspError, ImageProfile, MediaPool, ProcessedImage, preprocess_image_to_vec,
};

const WARMUP_ITERS: usize = 5;
const DEFAULT_ITERS: usize = 30;
const SUITE_NAME: &str = "image_dsp";
const METRIC_NAME: &str = "image_dsp_latency";

// Valid EXIF APP1 payload (little-endian TIFF) setting Orientation = 6 (90 deg CW).
const EXIF_APP1_ORIENT_6: [u8; 32] = [
    b'E', b'x', b'i', b'f', 0x00, 0x00, b'I', b'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

struct CliArgs {
    output: Option<PathBuf>,
    gpu_slug: String,
    iters: usize,
}

enum BenchInput {
    Single(Arc<Vec<u8>>),
    Batch(Arc<Vec<Vec<u8>>>),
}

struct BenchFixture {
    id: &'static str,
    input: BenchInput,
}

#[derive(Debug, Clone, Copy)]
struct BenchStats {
    min: f64,
    p50: f64,
    p95: f64,
    p99: f64,
    iqr: f64,
}

struct MeasuredCase {
    stats: BenchStats,
    rss_peak_mib: f64,
    sample_output: Vec<ProcessedImage>,
}

#[derive(Serialize)]
struct BenchCaseJson {
    ddr_bw_pct: Option<f64>,
    direction: &'static str,
    id: String,
    iqr: f64,
    level: &'static str,
    mbu_pct: Option<f64>,
    metric: &'static str,
    mfu_pct: Option<f64>,
    min: f64,
    p50: f64,
    p95: f64,
    p99: f64,
    pinned_ram_peak_mib: f64,
    rss_peak_mib: f64,
    sla_limit: Option<f64>,
    suite: &'static str,
    telemetry: Option<serde_json::Value>,
    unit: &'static str,
    vram_peak_mib: f64,
}

#[derive(Serialize)]
struct BenchResultJson {
    build_type: &'static str,
    cases: Vec<BenchCaseJson>,
    clocks_event_reasons: u64,
    cpu_isa: String,
    cpu_model: String,
    cuda_version: &'static str,
    driver_version: &'static str,
    git_sha: String,
    gpu_name: &'static str,
    gpu_slug: String,
    model_id: Option<String>,
    model_sha256: Option<String>,
    prober_roofline: Option<serde_json::Value>,
    schema_version: u32,
    sm_count: u32,
    throttled: bool,
    vram_usable_mib: f64,
}

fn print_usage() {
    println!("Usage: bench_image_dsp [--output <path>] [--gpu-slug <slug>] [--iters <N>]");
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Option<CliArgs>, String> {
    let mut iter = args.into_iter();
    let _bin = iter.next();
    let mut parsed = CliArgs {
        output: None,
        gpu_slug: "cpu".to_owned(),
        iters: DEFAULT_ITERS,
    };

    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--help" | "-h" => return Ok(None),
            "--output" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--output requires a file path".to_owned())?;
                parsed.output = Some(PathBuf::from(val));
            }
            "--gpu-slug" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--gpu-slug requires a non-empty value".to_owned())?;
                if val.is_empty() {
                    return Err("--gpu-slug must not be empty".to_owned());
                }
                parsed.gpu_slug = val;
            }
            "--iters" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "--iters requires a positive integer".to_owned())?;
                let iters = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iters value '{raw}'"))?;
                if iters == 0 {
                    return Err("--iters must be >= 1".to_owned());
                }
                parsed.iters = iters;
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    Ok(Some(parsed))
}

fn build_rgb_image(width: u32, height: u32, seed: u32) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        let block = ((x >> 5) ^ (y >> 5)) & 1;
        let r = x
            .wrapping_mul(3)
            .wrapping_add(y.wrapping_mul(5))
            .wrapping_add(seed.wrapping_mul(17)) as u8;
        let g = ((x ^ y).wrapping_add(seed.wrapping_mul(29)) ^ (block * 0x55)) as u8;
        let b = x
            .wrapping_mul(7)
            .wrapping_sub(y.wrapping_mul(3))
            .wrapping_add(seed.wrapping_mul(43)) as u8;
        Rgb([r, g, b])
    })
}

fn build_rgba_image(width: u32, height: u32, seed: u32) -> RgbaImage {
    RgbaImage::from_fn(width, height, |x, y| {
        let r = x
            .wrapping_mul(5)
            .wrapping_add(y.wrapping_mul(3))
            .wrapping_add(seed) as u8;
        let g = (x.wrapping_mul(7) ^ y.wrapping_mul(11) ^ seed) as u8;
        let b = x.wrapping_add(y.wrapping_mul(13)).wrapping_add(seed) as u8;
        let a = ((x
            .wrapping_mul(3)
            .wrapping_add(y.wrapping_mul(7))
            .wrapping_add(seed)
            % 5)
            * 63) as u8;
        Rgba([r, g, b, a])
    })
}

fn encode_png_rgb(img: &RgbImage) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let encoder =
        PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Adaptive);
    encoder
        .write_image(
            img.as_raw(),
            img.width(),
            img.height(),
            ExtendedColorType::Rgb8,
        )
        .map_err(|err| format!("PNG RGB encode failed: {err}"))?;
    Ok(out)
}

fn encode_png_rgba(img: &RgbaImage) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let encoder =
        PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Adaptive);
    encoder
        .write_image(
            img.as_raw(),
            img.width(),
            img.height(),
            ExtendedColorType::Rgba8,
        )
        .map_err(|err| format!("PNG RGBA encode failed: {err}"))?;
    Ok(out)
}

fn encode_jpeg_exif6(img: &RgbImage) -> Result<Vec<u8>, String> {
    let mut raw_jpeg = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut raw_jpeg, 85);
    encoder
        .encode_image(img)
        .map_err(|err| format!("JPEG encode failed: {err}"))?;
    if raw_jpeg.len() < 2 || &raw_jpeg[..2] != b"\xFF\xD8" {
        return Err("JPEG encoder output missing SOI marker".to_owned());
    }

    let seg_len = (2 + EXIF_APP1_ORIENT_6.len()) as u16;
    let mut out = Vec::with_capacity(raw_jpeg.len() + 4 + EXIF_APP1_ORIENT_6.len());
    out.extend_from_slice(&raw_jpeg[..2]);
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.extend_from_slice(&EXIF_APP1_ORIENT_6);
    out.extend_from_slice(&raw_jpeg[2..]);
    Ok(out)
}

fn encode_webp_rgb(img: &RgbImage) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    DynamicImage::ImageRgb8(img.clone())
        .write_to(&mut Cursor::new(&mut out), ImageFormat::WebP)
        .map_err(|err| format!("WebP encode failed: {err}"))?;
    Ok(out)
}

fn build_fixtures() -> Result<Vec<BenchFixture>, String> {
    let img_1080p = build_rgb_image(1920, 1080, 2);
    let img_4k = build_rgb_image(3840, 2160, 3);
    let batch_1080p = (0..4u32)
        .map(|idx| encode_png_rgb(&build_rgb_image(1920, 1080, 10 + idx)))
        .collect::<Result<Vec<_>, _>>()?;

    Ok(vec![
        BenchFixture {
            id: "image_dsp_512x512_png_rgba",
            input: BenchInput::Single(Arc::new(encode_png_rgba(&build_rgba_image(512, 512, 1))?)),
        },
        BenchFixture {
            id: "image_dsp_1080p_png_rgb",
            input: BenchInput::Single(Arc::new(encode_png_rgb(&img_1080p)?)),
        },
        BenchFixture {
            id: "image_dsp_1080p_jpeg_exif6",
            input: BenchInput::Single(Arc::new(encode_jpeg_exif6(&img_1080p)?)),
        },
        BenchFixture {
            id: "image_dsp_4k_png_rgb",
            input: BenchInput::Single(Arc::new(encode_png_rgb(&img_4k)?)),
        },
        BenchFixture {
            id: "image_dsp_4k_webp_rgb",
            input: BenchInput::Single(Arc::new(encode_webp_rgb(&img_4k)?)),
        },
        BenchFixture {
            id: "image_dsp_16mp_png_rgb",
            input: BenchInput::Single(Arc::new(encode_png_rgb(&build_rgb_image(4000, 4000, 4))?)),
        },
        BenchFixture {
            id: "image_dsp_4x1080p_batch",
            input: BenchInput::Batch(Arc::new(batch_1080p)),
        },
    ])
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let pos = p * ((sorted.len() - 1) as f64);
    let lo = pos as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn compute_stats(samples: &[f64]) -> Result<BenchStats, String> {
    if samples.is_empty() || !samples.iter().all(|v| v.is_finite()) {
        return Err("compute_stats requires non-empty finite samples".to_owned());
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let p25 = percentile(&sorted, 0.25);
    let p75 = percentile(&sorted, 0.75);
    Ok(BenchStats {
        min: sorted[0],
        p50: percentile(&sorted, 0.50),
        p95: percentile(&sorted, 0.95),
        p99: percentile(&sorted, 0.99),
        iqr: p75 - p25,
    })
}

fn parse_vm_hwm_mib(status_text: &str) -> f64 {
    for line in status_text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:")
            && let Some(kib_token) = rest.split_whitespace().next()
            && let Ok(kib) = kib_token.parse::<u64>()
        {
            return (kib as f64) / 1024.0;
        }
    }
    0.0
}

fn read_rss_peak_mib() -> f64 {
    fs::read_to_string("/proc/self/status")
        .map(|text| parse_vm_hwm_mib(&text))
        .unwrap_or(0.0)
}

fn detect_cpu_isa_from_flags(flags_line: &str) -> &'static str {
    let mut has_avx2 = false;
    let mut has_avx_vnni = false;
    for flag in flags_line.split_whitespace() {
        if flag == "avx2" {
            has_avx2 = true;
        } else if flag == "avx_vnni" {
            has_avx_vnni = true;
        }
    }
    if has_avx2 && has_avx_vnni {
        "AVX2+VNNI"
    } else if has_avx2 {
        "AVX2"
    } else {
        "SSE2"
    }
}

fn detect_host_cpu() -> (String, String) {
    let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") else {
        return ("unknown".to_owned(), "SSE2".to_owned());
    };
    let mut model = None;
    let mut isa = None;
    for line in cpuinfo.lines() {
        if model.is_none()
            && line.starts_with("model name")
            && let Some((_, val)) = line.split_once(':')
        {
            model = Some(val.trim().to_owned());
        } else if isa.is_none()
            && line.starts_with("flags")
            && let Some((_, val)) = line.split_once(':')
        {
            isa = Some(detect_cpu_isa_from_flags(val).to_owned());
        }
        if model.is_some() && isa.is_some() {
            break;
        }
    }
    (
        model.unwrap_or_else(|| "unknown".to_owned()),
        isa.unwrap_or_else(|| "SSE2".to_owned()),
    )
}

fn detect_git_sha() -> String {
    Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_owned())
}

fn run_fixture_once(
    rt: &tokio::runtime::Runtime,
    pool: &MediaPool,
    input: &BenchInput,
    profile: ImageProfile,
) -> Result<Vec<ProcessedImage>, ImageDspError> {
    match input {
        BenchInput::Single(bytes) => {
            let bytes = Arc::clone(bytes);
            let img = rt.block_on(pool.run(move |_| preprocess_image_to_vec(&bytes, &profile)))?;
            Ok(vec![img])
        }
        BenchInput::Batch(batch) => {
            let batch = Arc::clone(batch);
            rt.block_on(pool.run(move |_| {
                batch
                    .par_iter()
                    .map(|bytes| preprocess_image_to_vec(bytes, &profile))
                    .collect::<Result<Vec<_>, _>>()
            }))
        }
    }
}

fn measure_fixture(
    rt: &tokio::runtime::Runtime,
    pool: &MediaPool,
    fixture: &BenchFixture,
    profile: ImageProfile,
    iters: usize,
) -> Result<MeasuredCase, String> {
    let mut last_output = Vec::new();
    for _ in 0..WARMUP_ITERS {
        last_output = run_fixture_once(rt, pool, &fixture.input, profile)
            .map_err(|err| format!("warmup failed for '{}': {err}", fixture.id))?;
        black_box(&last_output);
    }

    let mut samples_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        let output = run_fixture_once(rt, pool, &fixture.input, profile)
            .map_err(|err| format!("timed run failed for '{}': {err}", fixture.id))?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        black_box(&output);
        samples_ms.push(elapsed_ms);
    }

    let stats = compute_stats(&samples_ms)?;
    let rss_peak_mib = read_rss_peak_mib();
    Ok(MeasuredCase {
        stats,
        rss_peak_mib,
        sample_output: last_output,
    })
}

fn build_case_json(id: &str, measured: &MeasuredCase) -> BenchCaseJson {
    BenchCaseJson {
        ddr_bw_pct: None,
        direction: "lower_is_better",
        id: id.to_owned(),
        iqr: measured.stats.iqr,
        level: "L1",
        mbu_pct: None,
        metric: METRIC_NAME,
        mfu_pct: None,
        min: measured.stats.min,
        p50: measured.stats.p50,
        p95: measured.stats.p95,
        p99: measured.stats.p99,
        pinned_ram_peak_mib: 0.0,
        rss_peak_mib: measured.rss_peak_mib,
        sla_limit: None,
        suite: SUITE_NAME,
        telemetry: None,
        unit: "ms",
        vram_peak_mib: 0.0,
    }
}

fn format_bench_result_json(doc: &BenchResultJson) -> Result<String, String> {
    let root_value =
        serde_json::to_value(doc).map_err(|err| format!("JSON serialization failed: {err}"))?;
    let root_obj = root_value
        .as_object()
        .ok_or_else(|| "expected JSON object root".to_owned())?;

    let mut out = String::from("{\n");
    let total = root_obj.len();
    for (idx, (key, value)) in root_obj.iter().enumerate() {
        let comma = if idx + 1 < total { "," } else { "" };
        out.push_str("  ");
        out.push_str(
            &serde_json::to_string(key).map_err(|err| format!("JSON key format failed: {err}"))?,
        );
        out.push_str(": ");
        if key == "cases" {
            let cases = value
                .as_array()
                .ok_or_else(|| "expected JSON array for 'cases'".to_owned())?;
            if cases.is_empty() {
                out.push_str("[]");
            } else {
                out.push_str("[\n");
                for (c_idx, case) in cases.iter().enumerate() {
                    out.push_str("    ");
                    out.push_str(
                        &serde_json::to_string(case)
                            .map_err(|err| format!("JSON case format failed: {err}"))?,
                    );
                    if c_idx + 1 < cases.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                out.push_str("  ]");
            }
        } else {
            let pretty = serde_json::to_string_pretty(value)
                .map_err(|err| format!("JSON value format failed: {err}"))?;
            out.push_str(&pretty.replace('\n', "\n  "));
        }
        out.push_str(comma);
        out.push('\n');
    }
    out.push_str("}\n");
    Ok(out)
}

fn build_result_doc(
    gpu_slug: String,
    cpu_model: String,
    cpu_isa: String,
    cases: Vec<BenchCaseJson>,
) -> BenchResultJson {
    let build_type = if cfg!(debug_assertions) {
        "Debug"
    } else {
        "Release"
    };
    BenchResultJson {
        build_type,
        cases,
        clocks_event_reasons: 0,
        cpu_isa,
        cpu_model,
        cuda_version: "cpu-only",
        driver_version: "cpu-only",
        git_sha: detect_git_sha(),
        gpu_name: "cpu-only",
        gpu_slug,
        model_id: None,
        model_sha256: None,
        prober_roofline: None,
        schema_version: 1,
        sm_count: 0,
        throttled: false,
        vram_usable_mib: 0.0,
    }
}

fn write_json_output(path: Option<&Path>, json: &str) -> Result<(), String> {
    match path {
        Some(dst) => {
            if let Some(parent) = dst.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|err| {
                    format!("failed to create directory {}: {err}", parent.display())
                })?;
            }
            fs::write(dst, json).map_err(|err| format!("failed to write {}: {err}", dst.display()))
        }
        None => {
            print!("{json}");
            Ok(())
        }
    }
}

fn run_suite(args: CliArgs, fixtures: &[BenchFixture]) -> Result<(), String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .map_err(|err| format!("failed to build tokio runtime: {err}"))?;
    let pool = MediaPool::with_defaults()
        .map_err(|err| format!("failed to initialize MediaPool: {err}"))?;
    let (cpu_model, cpu_isa) = detect_host_cpu();

    let profile = Gemma4Profile::profile();
    let mut cases = Vec::with_capacity(fixtures.len());
    for fixture in fixtures {
        let measured = measure_fixture(&rt, &pool, fixture, profile, args.iters)?;
        if fixture.id == "image_dsp_1080p_jpeg_exif6" {
            let meta = measured.sample_output[0].meta;
            if meta.height <= meta.width {
                return Err(format!(
                    "EXIF-6 transpose check failed: got {}x{}",
                    meta.width, meta.height
                ));
            }
        }
        cases.push(build_case_json(fixture.id, &measured));
    }

    let doc = build_result_doc(args.gpu_slug, cpu_model, cpu_isa, cases);
    let json = format_bench_result_json(&doc)?;
    write_json_output(args.output.as_deref(), &json)
}

fn run_main() -> Result<(), String> {
    let Some(args) = parse_args(env::args())? else {
        print_usage();
        return Ok(());
    };
    let fixtures = build_fixtures()?;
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
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    fn temp_output_path(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        env::temp_dir()
            .join(format!(
                "warp-bench-image-dsp-{label}-{}-{id}",
                std::process::id()
            ))
            .join("nested")
            .join("result.json")
    }

    fn parse(raw: &[&str]) -> Result<Option<CliArgs>, String> {
        parse_args(raw.iter().map(|s| (*s).to_owned()))
    }

    #[test]
    fn cli_flag_parsing_valid_help_and_errors() {
        print_usage();

        let defaults = parse(&["bench_image_dsp"]).unwrap().unwrap();
        assert!(defaults.output.is_none());
        assert_eq!(defaults.gpu_slug, "cpu");
        assert_eq!(defaults.iters, DEFAULT_ITERS);

        assert!(parse(&["bench_image_dsp", "--help"]).unwrap().is_none());
        assert!(parse(&["bench_image_dsp", "-h"]).unwrap().is_none());

        let custom = parse(&[
            "bench_image_dsp",
            "--output",
            "/tmp/bench.json",
            "--gpu-slug",
            "rtx5060ti_16g",
            "--iters",
            "7",
        ])
        .unwrap()
        .unwrap();
        assert_eq!(custom.output, Some(PathBuf::from("/tmp/bench.json")));
        assert_eq!(custom.gpu_slug, "rtx5060ti_16g");
        assert_eq!(custom.iters, 7);

        for bad in [
            &["bench_image_dsp", "--output"][..],
            &["bench_image_dsp", "--gpu-slug"][..],
            &["bench_image_dsp", "--gpu-slug", ""][..],
            &["bench_image_dsp", "--iters"][..],
            &["bench_image_dsp", "--iters", "abc"][..],
            &["bench_image_dsp", "--iters", "0"][..],
            &["bench_image_dsp", "--unknown"][..],
        ] {
            assert!(
                parse(bad).is_err(),
                "expected CLI parse failure for {bad:?}"
            );
        }
    }

    #[test]
    fn stats_match_linear_interpolation_percentile_and_reject_invalid() {
        let stats = compute_stats(&[10.0, 20.0, 30.0, 40.0, 50.0]).unwrap();
        assert!((stats.min - 10.0).abs() < 1e-12);
        assert!((stats.p50 - 30.0).abs() < 1e-12);
        assert!((stats.p95 - 48.0).abs() < 1e-12);
        assert!((stats.p99 - 49.6).abs() < 1e-12);
        assert!((stats.iqr - 20.0).abs() < 1e-12);

        let single = compute_stats(&[4.25]).unwrap();
        assert!((single.min - 4.25).abs() < 1e-12);
        assert!((single.p99 - 4.25).abs() < 1e-12);
        assert!((single.iqr - 0.0).abs() < 1e-12);

        assert!(compute_stats(&[]).is_err());
        assert!(compute_stats(&[1.0, f64::NAN]).is_err());
        assert!(compute_stats(&[1.0, f64::INFINITY]).is_err());
    }

    #[test]
    fn parse_vm_hwm_and_host_detectors() {
        let status = "Name:\tbench\nVmHWM:\t  65536 kB\nVmRSS:\t 32768 kB\n";
        assert!((parse_vm_hwm_mib(status) - 64.0).abs() < 1e-9);
        assert!((parse_vm_hwm_mib("Name:\tbench\n") - 0.0).abs() < 1e-12);
        assert!(read_rss_peak_mib() >= 0.0);

        assert_eq!(
            detect_cpu_isa_from_flags("sse2 avx avx2 avx_vnni"),
            "AVX2+VNNI"
        );
        assert_eq!(detect_cpu_isa_from_flags("sse2 avx2"), "AVX2");
        assert_eq!(detect_cpu_isa_from_flags("sse2"), "SSE2");

        let (cpu_model, cpu_isa) = detect_host_cpu();
        assert!(!cpu_model.is_empty());
        assert!(matches!(cpu_isa.as_str(), "SSE2" | "AVX2" | "AVX2+VNNI"));
        assert!(!detect_git_sha().is_empty());
    }

    #[test]
    fn fixture_encoders_and_exif6_rotation_work_on_small_images() {
        let rgb = build_rgb_image(48, 24, 7);
        let rgba = build_rgba_image(32, 32, 3);
        let profile = Gemma4Profile::profile();

        let png_rgb = encode_png_rgb(&rgb).unwrap();
        let png_rgba = encode_png_rgba(&rgba).unwrap();
        let webp_rgb = encode_webp_rgb(&rgb).unwrap();
        let jpeg_exif6 = encode_jpeg_exif6(&rgb).unwrap();

        assert!(preprocess_image_to_vec(&png_rgb, &profile).is_ok());
        assert!(preprocess_image_to_vec(&png_rgba, &profile).is_ok());
        assert!(preprocess_image_to_vec(&webp_rgb, &profile).is_ok());
        let out = preprocess_image_to_vec(&jpeg_exif6, &profile).unwrap();
        assert!(out.meta.height > out.meta.width);
    }

    #[test]
    fn json_output_handles_empty_and_multi_case_and_stdout() {
        let empty_doc = build_result_doc(
            "cpu".to_owned(),
            "Test CPU".to_owned(),
            "SSE2".to_owned(),
            Vec::new(),
        );
        let empty_text = format_bench_result_json(&empty_doc).unwrap();
        let empty_parsed: serde_json::Value = serde_json::from_str(&empty_text).unwrap();
        assert_eq!(empty_parsed["cases"].as_array().unwrap().len(), 0);
        write_json_output(None, &empty_text).unwrap();

        let measured = MeasuredCase {
            stats: BenchStats {
                min: 1.0,
                p50: 2.0,
                p95: 3.0,
                p99: 3.5,
                iqr: 0.5,
            },
            rss_peak_mib: 42.5,
            sample_output: Vec::new(),
        };
        let doc = build_result_doc(
            "rtx5060ti_16g".to_owned(),
            "Test CPU".to_owned(),
            "AVX2+VNNI".to_owned(),
            vec![
                build_case_json("image_dsp_test_a", &measured),
                build_case_json("image_dsp_test_b", &measured),
            ],
        );
        let text = format_bench_result_json(&doc).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(parsed["gpu_slug"], "rtx5060ti_16g");
        assert_eq!(parsed["throttled"], false);
        assert_eq!(parsed["cases"].as_array().unwrap().len(), 2);
        let case = &parsed["cases"][0];
        assert_eq!(case["id"], "image_dsp_test_a");
        assert_eq!(case["level"], "L1");
        assert_eq!(case["suite"], "image_dsp");
        assert_eq!(case["direction"], "lower_is_better");
        assert_eq!(case["unit"], "ms");
        assert_eq!(case["vram_peak_mib"], 0.0);
        assert_eq!(case["rss_peak_mib"], 42.5);
    }

    #[test]
    fn run_suite_executes_single_batch_and_writes_json_file() {
        let out_path = temp_output_path("suite");
        let root_dir = out_path.parent().unwrap().parent().unwrap().to_path_buf();

        let small_rgb = build_rgb_image(32, 16, 1);
        let small_rgba = build_rgba_image(16, 16, 2);
        let fixtures = vec![
            BenchFixture {
                id: "image_dsp_small_rgba",
                input: BenchInput::Single(Arc::new(encode_png_rgba(&small_rgba).unwrap())),
            },
            BenchFixture {
                id: "image_dsp_1080p_jpeg_exif6",
                input: BenchInput::Single(Arc::new(encode_jpeg_exif6(&small_rgb).unwrap())),
            },
            BenchFixture {
                id: "image_dsp_small_batch",
                input: BenchInput::Batch(Arc::new(vec![
                    encode_png_rgb(&small_rgb).unwrap(),
                    encode_webp_rgb(&small_rgb).unwrap(),
                ])),
            },
        ];

        run_suite(
            CliArgs {
                output: Some(out_path.clone()),
                gpu_slug: "cpu".to_owned(),
                iters: 2,
            },
            &fixtures,
        )
        .unwrap();

        let written = fs::read_to_string(&out_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&written).unwrap();
        assert_eq!(parsed["cases"].as_array().unwrap().len(), 3);
        assert_eq!(parsed["cases"][1]["id"], "image_dsp_1080p_jpeg_exif6");
        let _ = fs::remove_dir_all(&root_dir);
    }

    #[test]
    fn run_suite_reports_exif6_transpose_failure_and_corrupt_input() {
        // Portrait input rotated 90 deg CW becomes landscape -> fails EXIF-6 height > width guard.
        let portrait = build_rgb_image(16, 32, 5);
        let bad_exif_fixture = vec![BenchFixture {
            id: "image_dsp_1080p_jpeg_exif6",
            input: BenchInput::Single(Arc::new(encode_jpeg_exif6(&portrait).unwrap())),
        }];
        let err = run_suite(
            CliArgs {
                output: None,
                gpu_slug: "cpu".to_owned(),
                iters: 1,
            },
            &bad_exif_fixture,
        )
        .unwrap_err();
        assert!(err.contains("EXIF-6 transpose check failed"));

        // Corrupt fixture fails during warmup.
        let corrupt = vec![BenchFixture {
            id: "image_dsp_corrupt",
            input: BenchInput::Single(Arc::new(b"not-valid-image".to_vec())),
        }];
        let warmup_err = run_suite(
            CliArgs {
                output: None,
                gpu_slug: "cpu".to_owned(),
                iters: 1,
            },
            &corrupt,
        )
        .unwrap_err();
        assert!(warmup_err.contains("warmup failed"));
    }
}
