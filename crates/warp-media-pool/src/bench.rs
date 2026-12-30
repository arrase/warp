use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

pub const WARMUP_ITERS: usize = 5;
pub const DEFAULT_ITERS: usize = 30;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliArgs {
    pub output: Option<PathBuf>,
    pub gpu_slug: String,
    pub iters: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenchStats {
    pub min: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub iqr: f64,
}

#[derive(Debug, Serialize)]
pub struct BenchCaseJson {
    pub ddr_bw_pct: Option<f64>,
    pub direction: &'static str,
    pub id: String,
    pub iqr: f64,
    pub level: &'static str,
    pub mbu_pct: Option<f64>,
    pub metric: &'static str,
    pub mfu_pct: Option<f64>,
    pub min: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub pinned_ram_peak_mib: f64,
    pub rss_peak_mib: f64,
    pub sla_limit: Option<f64>,
    pub suite: &'static str,
    pub telemetry: Option<serde_json::Value>,
    pub unit: &'static str,
    pub vram_peak_mib: f64,
}

impl BenchCaseJson {
    #[must_use]
    pub fn l1_latency_ms(
        suite: &'static str,
        metric: &'static str,
        id: impl Into<String>,
        stats: BenchStats,
        rss_peak_mib: f64,
        telemetry: Option<serde_json::Value>,
    ) -> Self {
        Self {
            ddr_bw_pct: None,
            direction: "lower_is_better",
            id: id.into(),
            iqr: stats.iqr,
            level: "L1",
            mbu_pct: None,
            metric,
            mfu_pct: None,
            min: stats.min,
            p50: stats.p50,
            p95: stats.p95,
            p99: stats.p99,
            pinned_ram_peak_mib: 0.0,
            rss_peak_mib,
            sla_limit: None,
            suite,
            telemetry,
            unit: "ms",
            vram_peak_mib: 0.0,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct BenchResultJson {
    pub build_type: &'static str,
    pub cases: Vec<BenchCaseJson>,
    pub clocks_event_reasons: u64,
    pub cpu_isa: String,
    pub cpu_model: String,
    pub cuda_version: &'static str,
    pub driver_version: &'static str,
    pub git_sha: String,
    pub gpu_name: &'static str,
    pub gpu_slug: String,
    pub model_id: Option<String>,
    pub model_sha256: Option<String>,
    pub prober_roofline: Option<serde_json::Value>,
    pub schema_version: u32,
    pub sm_count: u32,
    pub throttled: bool,
    pub vram_usable_mib: f64,
}

pub fn print_usage(bin_name: &str) {
    println!("Usage: {bin_name} [--output <path>] [--gpu-slug <slug>] [--iters <N>]");
}

pub fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Option<CliArgs>, String> {
    parse_args_with(args, |flag, _| Err(format!("unknown argument '{flag}'")))
}

pub fn parse_args_with<I>(
    args: I,
    mut on_unknown: impl FnMut(&str, &mut I::IntoIter) -> Result<(), String>,
) -> Result<Option<CliArgs>, String>
where
    I: IntoIterator<Item = String>,
{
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
            other => on_unknown(other, &mut iter)?,
        }
    }
    Ok(Some(parsed))
}

#[must_use]
pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    let pos = p * ((sorted.len() - 1) as f64);
    let lo = pos as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

pub fn compute_stats(samples: &[f64]) -> Result<BenchStats, String> {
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

#[must_use]
pub fn parse_vm_hwm_mib(status_text: &str) -> f64 {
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

#[must_use]
pub fn read_rss_peak_mib() -> f64 {
    fs::read_to_string("/proc/self/status")
        .map(|text| parse_vm_hwm_mib(&text))
        .unwrap_or(0.0)
}

#[must_use]
pub fn detect_cpu_isa_from_flags(flags_line: &str) -> &'static str {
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

#[must_use]
pub fn detect_host_cpu() -> (String, String) {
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

#[must_use]
pub fn detect_git_sha() -> String {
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

#[must_use]
pub fn build_result_doc(
    gpu_slug: String,
    cpu_model: String,
    cpu_isa: String,
    git_sha: String,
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
        git_sha,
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

pub fn format_bench_result_json(doc: &BenchResultJson) -> Result<String, String> {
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

pub fn write_json_output(path: Option<&Path>, json: &str) -> Result<(), String> {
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

#[cfg(test)]
mod tests {
    use std::env;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    fn parse(raw: &[&str]) -> Result<Option<CliArgs>, String> {
        parse_args(raw.iter().map(|s| (*s).to_owned()))
    }

    fn temp_output_path(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        env::temp_dir()
            .join(format!(
                "warp-media-pool-bench-{label}-{}-{id}",
                std::process::id()
            ))
            .join("nested")
            .join("result.json")
    }

    #[test]
    fn cli_flag_parsing_valid_help_and_errors() {
        print_usage("bench_dsp");

        let defaults = parse(&["bench_dsp"]).unwrap().unwrap();
        assert!(defaults.output.is_none());
        assert_eq!(defaults.gpu_slug, "cpu");
        assert_eq!(defaults.iters, DEFAULT_ITERS);

        assert!(parse(&["bench_dsp", "--help"]).unwrap().is_none());
        assert!(parse(&["bench_dsp", "-h"]).unwrap().is_none());

        let custom = parse(&[
            "bench_dsp",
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
            &["bench_dsp", "--output"][..],
            &["bench_dsp", "--gpu-slug"][..],
            &["bench_dsp", "--gpu-slug", ""][..],
            &["bench_dsp", "--iters"][..],
            &["bench_dsp", "--iters", "abc"][..],
            &["bench_dsp", "--iters", "0"][..],
            &["bench_dsp", "--unknown"][..],
        ] {
            assert!(
                parse(bad).is_err(),
                "expected CLI parse failure for {bad:?}"
            );
        }
    }

    #[test]
    fn compute_stats_interpolates_percentiles_and_rejects_invalid() {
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
        assert_eq!(parse_vm_hwm_mib("Name:\tbench\n"), 0.0);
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
    fn format_bench_result_json_emits_one_line_per_case_and_writes_output() {
        let empty_doc = build_result_doc(
            "cpu".to_owned(),
            "Test CPU".to_owned(),
            "SSE2".to_owned(),
            "deadbeef".to_owned(),
            Vec::new(),
        );
        let empty_text = format_bench_result_json(&empty_doc).unwrap();
        assert!(empty_text.contains("\"cases\": [],\n"));
        let empty_parsed: serde_json::Value = serde_json::from_str(&empty_text).unwrap();
        assert_eq!(empty_parsed["cases"].as_array().unwrap().len(), 0);
        write_json_output(None, &empty_text).unwrap();

        let stats = BenchStats {
            min: 1.0,
            p50: 2.0,
            p95: 3.0,
            p99: 3.5,
            iqr: 0.5,
        };
        let doc = build_result_doc(
            "rtx5060ti_16g".to_owned(),
            "Test CPU".to_owned(),
            "AVX2+VNNI".to_owned(),
            "deadbeef".to_owned(),
            vec![
                BenchCaseJson::l1_latency_ms(
                    "image_dsp",
                    "image_dsp_latency",
                    "case_a",
                    stats,
                    42.5,
                    None,
                ),
                BenchCaseJson::l1_latency_ms(
                    "audio_dsp",
                    "audio_dsp_latency",
                    "case_b",
                    stats,
                    48.0,
                    Some(serde_json::json!({"mel_frames": 9, "rtf_p50": 0.02})),
                ),
            ],
        );
        let text = format_bench_result_json(&doc).unwrap();

        let case_lines: Vec<&str> = text
            .lines()
            .filter(|line| line.starts_with("    {\"ddr_bw_pct\":"))
            .collect();
        assert_eq!(
            case_lines.len(),
            2,
            "expected exactly 1 line per case:\n{text}"
        );
        assert!(case_lines[0].ends_with("},"));
        assert!(case_lines[1].ends_with('}'));

        let out_path = temp_output_path("json");
        let root_dir = out_path.parent().unwrap().parent().unwrap().to_path_buf();
        write_json_output(Some(&out_path), &text).unwrap();
        let written = fs::read_to_string(&out_path).unwrap();
        assert_eq!(written, text);
        let _ = fs::remove_dir_all(&root_dir);

        let parsed: serde_json::Value = serde_json::from_str(&written).unwrap();
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(parsed["gpu_slug"], "rtx5060ti_16g");
        assert_eq!(parsed["git_sha"], "deadbeef");
        assert_eq!(parsed["throttled"], false);
        assert_eq!(parsed["cases"].as_array().unwrap().len(), 2);
        assert_eq!(parsed["cases"][0]["id"], "case_a");
        assert_eq!(parsed["cases"][0]["suite"], "image_dsp");
        assert_eq!(parsed["cases"][0]["rss_peak_mib"], 42.5);
        assert_eq!(parsed["cases"][1]["telemetry"]["mel_frames"], 9);
    }
}
