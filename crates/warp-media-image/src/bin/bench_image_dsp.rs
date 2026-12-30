#![forbid(unsafe_code)]

use std::env;
use std::hint::black_box;
use std::io::Cursor;
use std::process::ExitCode;
use std::time::Instant;

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{
    DynamicImage, ExtendedColorType, ImageEncoder, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage,
};
use rayon::prelude::*;
use warp_media_image::{
    Gemma4Profile, ImageDspError, ImageProfile, ProcessedImage, Qwen4Profile,
    preprocess_image_to_vec,
};
use warp_media_pool::MediaPool;
use warp_media_pool::bench::{
    BenchCaseJson, BenchStats, CliArgs, WARMUP_ITERS, build_result_doc, compute_stats,
    detect_git_sha, detect_host_cpu, format_bench_result_json, parse_args, print_usage,
    read_rss_peak_mib, write_json_output,
};

const SUITE_NAME: &str = "image_dsp";
const METRIC_NAME: &str = "image_dsp_latency";

// Valid EXIF APP1 payload (little-endian TIFF) setting Orientation = 6 (90 deg CW).
const EXIF_APP1_ORIENT_6: [u8; 32] = [
    b'E', b'x', b'i', b'f', 0x00, 0x00, b'I', b'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0x00,
    0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

enum BenchInput {
    Single(Vec<u8>),
    Batch(Vec<Vec<u8>>),
}

struct BenchFixture {
    id: &'static str,
    profile: ImageProfile,
    input: BenchInput,
}

struct MeasuredCase {
    stats: BenchStats,
    rss_peak_mib: f64,
    sample_output: Vec<ProcessedImage>,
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
    let gemma4 = Gemma4Profile::profile();
    let qwen4 = Qwen4Profile::profile();
    let rgba_512 = encode_png_rgba(&build_rgba_image(512, 512, 1))?;
    let img_1080p = build_rgb_image(1920, 1080, 2);
    let png_1080p = encode_png_rgb(&img_1080p)?;
    let img_4k = build_rgb_image(3840, 2160, 3);
    let png_4k = encode_png_rgb(&img_4k)?;
    let batch_1080p = (0..4u32)
        .map(|idx| encode_png_rgb(&build_rgb_image(1920, 1080, 10 + idx)))
        .collect::<Result<Vec<_>, _>>()?;

    Ok(vec![
        BenchFixture {
            id: "image_dsp_512x512_png_rgba",
            profile: gemma4,
            input: BenchInput::Single(rgba_512.clone()),
        },
        BenchFixture {
            id: "image_dsp_1080p_png_rgb",
            profile: gemma4,
            input: BenchInput::Single(png_1080p.clone()),
        },
        BenchFixture {
            id: "image_dsp_1080p_jpeg_exif6",
            profile: gemma4,
            input: BenchInput::Single(encode_jpeg_exif6(&img_1080p)?),
        },
        BenchFixture {
            id: "image_dsp_4k_png_rgb",
            profile: gemma4,
            input: BenchInput::Single(png_4k.clone()),
        },
        BenchFixture {
            id: "image_dsp_4k_webp_rgb",
            profile: gemma4,
            input: BenchInput::Single(encode_webp_rgb(&img_4k)?),
        },
        BenchFixture {
            id: "image_dsp_16mp_png_rgb",
            profile: gemma4,
            input: BenchInput::Single(encode_png_rgb(&build_rgb_image(4000, 4000, 4))?),
        },
        BenchFixture {
            id: "image_dsp_4x1080p_batch",
            profile: gemma4,
            input: BenchInput::Batch(batch_1080p),
        },
        BenchFixture {
            id: "image_dsp_qwen4_512x512_png_rgba",
            profile: qwen4,
            input: BenchInput::Single(rgba_512),
        },
        BenchFixture {
            id: "image_dsp_qwen4_1080p_png_rgb",
            profile: qwen4,
            input: BenchInput::Single(png_1080p),
        },
        BenchFixture {
            id: "image_dsp_qwen4_4k_png_rgb",
            profile: qwen4,
            input: BenchInput::Single(png_4k),
        },
        BenchFixture {
            id: "image_dsp_qwen4_16mp_png_rgb",
            profile: qwen4,
            input: BenchInput::Single(encode_png_rgb(&build_rgb_image(4096, 4096, 5))?),
        },
    ])
}

fn run_fixture_once(
    pool: &MediaPool,
    input: &BenchInput,
    profile: ImageProfile,
) -> Result<Vec<ProcessedImage>, ImageDspError> {
    match input {
        BenchInput::Single(bytes) => {
            let img = pool.install(|| preprocess_image_to_vec(bytes, &profile))?;
            Ok(vec![img])
        }
        BenchInput::Batch(batch) => pool.install(|| {
            batch
                .par_iter()
                .map(|bytes| preprocess_image_to_vec(bytes, &profile))
                .collect::<Result<Vec<_>, _>>()
        }),
    }
}

fn measure_fixture(
    pool: &MediaPool,
    fixture: &BenchFixture,
    profile: ImageProfile,
    iters: usize,
) -> Result<MeasuredCase, String> {
    let mut last_output = Vec::new();
    for _ in 0..WARMUP_ITERS {
        last_output = run_fixture_once(pool, &fixture.input, profile)
            .map_err(|err| format!("warmup failed for '{}': {err}", fixture.id))?;
        black_box(&last_output);
    }

    let mut samples_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        let output = run_fixture_once(pool, &fixture.input, profile)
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

fn run_suite(args: CliArgs, fixtures: &[BenchFixture]) -> Result<(), String> {
    let pool = MediaPool::with_defaults()
        .map_err(|err| format!("failed to initialize MediaPool: {err}"))?;
    let (cpu_model, cpu_isa) = detect_host_cpu();

    let mut cases = Vec::with_capacity(fixtures.len());
    for fixture in fixtures {
        let measured = measure_fixture(&pool, fixture, fixture.profile, args.iters)?;
        if fixture.id == "image_dsp_1080p_jpeg_exif6" {
            let meta = measured.sample_output[0].meta;
            if meta.height <= meta.width {
                return Err(format!(
                    "EXIF-6 transpose check failed: got {}x{}",
                    meta.width, meta.height
                ));
            }
        }
        cases.push(BenchCaseJson::l1_latency_ms(
            SUITE_NAME,
            METRIC_NAME,
            fixture.id,
            measured.stats,
            measured.rss_peak_mib,
            None,
        ));
    }

    let doc = build_result_doc(args.gpu_slug, cpu_model, cpu_isa, detect_git_sha(), cases);
    let json = format_bench_result_json(&doc)?;
    write_json_output(args.output.as_deref(), &json)
}

fn run_main() -> Result<(), String> {
    let Some(args) = parse_args(env::args())? else {
        print_usage("bench_image_dsp");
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
    use std::fs;
    use std::path::PathBuf;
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
    fn run_suite_executes_single_batch_and_writes_json_file() {
        let out_path = temp_output_path("suite");
        let root_dir = out_path.parent().unwrap().parent().unwrap().to_path_buf();

        let gemma4 = Gemma4Profile::profile();
        let qwen4 = Qwen4Profile::profile();
        let small_rgb = build_rgb_image(32, 16, 1);
        let small_rgba = build_rgba_image(16, 16, 2);
        let fixtures = vec![
            BenchFixture {
                id: "image_dsp_small_rgba",
                profile: gemma4,
                input: BenchInput::Single(encode_png_rgba(&small_rgba).unwrap()),
            },
            BenchFixture {
                id: "image_dsp_1080p_jpeg_exif6",
                profile: gemma4,
                input: BenchInput::Single(encode_jpeg_exif6(&small_rgb).unwrap()),
            },
            BenchFixture {
                id: "image_dsp_small_batch",
                profile: gemma4,
                input: BenchInput::Batch(vec![
                    encode_png_rgb(&small_rgb).unwrap(),
                    encode_webp_rgb(&small_rgb).unwrap(),
                ]),
            },
            BenchFixture {
                id: "image_dsp_qwen4_small_rgba",
                profile: qwen4,
                input: BenchInput::Single(encode_png_rgba(&small_rgba).unwrap()),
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
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(parsed["throttled"], false);
        let cases = parsed["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 4);
        assert_eq!(cases[0]["suite"], "image_dsp");
        assert_eq!(cases[0]["metric"], "image_dsp_latency");
        assert_eq!(cases[0]["unit"], "ms");
        assert_eq!(cases[0]["direction"], "lower_is_better");
        assert_eq!(cases[0]["level"], "L1");
        assert_eq!(cases[0]["vram_peak_mib"], 0.0);
        assert_eq!(cases[1]["id"], "image_dsp_1080p_jpeg_exif6");
        assert_eq!(cases[3]["id"], "image_dsp_qwen4_small_rgba");
        let _ = fs::remove_dir_all(&root_dir);
    }

    #[test]
    fn run_suite_reports_exif6_transpose_failure_and_corrupt_input() {
        // Portrait input rotated 90 deg CW becomes landscape -> fails EXIF-6 height > width guard.
        let portrait = build_rgb_image(16, 32, 5);
        let bad_exif_fixture = vec![BenchFixture {
            id: "image_dsp_1080p_jpeg_exif6",
            profile: Gemma4Profile::profile(),
            input: BenchInput::Single(encode_jpeg_exif6(&portrait).unwrap()),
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
            profile: Gemma4Profile::profile(),
            input: BenchInput::Single(b"not-valid-image".to_vec()),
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
