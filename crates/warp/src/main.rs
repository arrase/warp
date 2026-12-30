#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::net::IpAddr;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand, ValueEnum};
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;
use warp_ffi::{
    AudioMode, PlePlacement, VisionMode, WarpEngine, WarpEngineOptions, inspect_model_spec,
    prober_run, sys,
};
use warp_security::{DEFAULT_BIND_IP, DEFAULT_MAX_BODY_BYTES, DEFAULT_PORT, SecurityConfig};
use warp_server::{
    AppState, DEFAULT_MAX_CONCURRENCY, ModelLoadSpec, ServerRuntimeConfig, WarpRuntime,
    resolve_default_model_id, serve_with_shutdown,
};

#[derive(Debug, Parser)]
#[command(
    name = "warp",
    version,
    about = "Warp local inference server for NVIDIA Blackwell (sm_120)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start the OpenAI-compatible HTTP/SSE inference server
    Serve(ServeArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum KvCodecCliMode {
    Auto,
    Bf16,
    Int8,
    #[value(name = "nvfp4_fwht256", alias = "nvfp4-fwht256")]
    Nvfp4Fwht256,
}

impl KvCodecCliMode {
    const fn to_ffi(self) -> sys::warp_kv_codec_t {
        match self {
            Self::Auto => sys::WARP_KV_CODEC_AUTO,
            Self::Bf16 => sys::WARP_KV_CODEC_BF16,
            Self::Int8 => sys::WARP_KV_CODEC_INT8,
            Self::Nvfp4Fwht256 => sys::WARP_KV_CODEC_NVFP4_FWHT256,
        }
    }

    const fn to_mask(self) -> u32 {
        match self {
            Self::Auto => 0,
            Self::Bf16 => sys::WARP_KV_CODEC_MASK_BF16,
            Self::Int8 => sys::WARP_KV_CODEC_MASK_INT8,
            Self::Nvfp4Fwht256 => sys::WARP_KV_CODEC_MASK_NVFP4_FWHT256,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
            Self::Nvfp4Fwht256 => "nvfp4_fwht256",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum PlePlacementCliMode {
    Auto,
    #[value(name = "nvme_iouring", alias = "nvme-iouring")]
    NvmeIoUring,
    #[value(name = "host_ram", alias = "host-ram")]
    HostRam,
}

impl PlePlacementCliMode {
    const fn to_ffi(self) -> PlePlacement {
        match self {
            Self::Auto => PlePlacement::Auto,
            Self::NvmeIoUring => PlePlacement::NvmeIoUring,
            Self::HostRam => PlePlacement::HostRam,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::NvmeIoUring => "nvme_iouring",
            Self::HostRam => "host_ram",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SpeculativeCliMode {
    Auto,
    Enabled,
    #[value(name = "suffix_only", alias = "suffix-only")]
    SuffixOnly,
    Disabled,
}

impl SpeculativeCliMode {
    const fn to_ffi(self) -> sys::warp_speculative_mode_t {
        match self {
            Self::Auto => sys::WARP_SPECULATIVE_AUTO,
            Self::Enabled => sys::WARP_SPECULATIVE_ENABLED,
            Self::SuffixOnly => sys::WARP_SPECULATIVE_SUFFIX_ONLY,
            Self::Disabled => sys::WARP_SPECULATIVE_DISABLED,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum VisionCliMode {
    Auto,
    Vram,
    #[value(name = "encoder_region", alias = "encoder-region")]
    EncoderRegion,
    Disabled,
}

impl VisionCliMode {
    const fn to_ffi(self) -> VisionMode {
        match self {
            Self::Auto => VisionMode::Auto,
            Self::Vram => VisionMode::Vram,
            Self::EncoderRegion => VisionMode::EncoderRegion,
            Self::Disabled => VisionMode::Disabled,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum AudioCliMode {
    Auto,
    Vram,
    #[value(name = "encoder_region", alias = "encoder-region")]
    EncoderRegion,
    Disabled,
}

impl AudioCliMode {
    const fn to_ffi(self) -> AudioMode {
        match self {
            Self::Auto => AudioMode::Auto,
            Self::Vram => AudioMode::Vram,
            Self::EncoderRegion => AudioMode::EncoderRegion,
            Self::Disabled => AudioMode::Disabled,
        }
    }
}

fn parse_byte_size(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("byte size must not be empty".to_owned());
    }
    let lower = trimmed.to_ascii_lowercase();
    let (digits, mult) = if let Some(prefix) = lower.strip_suffix("gib") {
        (prefix, 1024u64 * 1024 * 1024)
    } else if let Some(prefix) = lower.strip_suffix("mib") {
        (prefix, 1024u64 * 1024)
    } else if let Some(prefix) = lower.strip_suffix("kib") {
        (prefix, 1024u64)
    } else {
        (lower.as_str(), 1u64)
    };
    let val: u64 = digits.trim().parse().map_err(|_| {
        format!("invalid byte size '{raw}' (expected integer bytes or KiB/MiB/GiB)")
    })?;
    val.checked_mul(mult)
        .ok_or_else(|| format!("byte size '{raw}' overflows u64"))
}

fn parse_usize_byte_size(raw: &str) -> Result<usize, String> {
    let bytes = parse_byte_size(raw)?;
    usize::try_from(bytes).map_err(|_| format!("byte size '{raw}' overflows usize"))
}

#[derive(Debug, Args)]
struct ServeArgs {
    /// IP address to bind the HTTP listener
    #[arg(long, default_value_t = DEFAULT_BIND_IP)]
    bind: IpAddr,

    /// TCP port to listen on
    #[arg(long, default_value_t = DEFAULT_PORT)]
    port: u16,

    /// Bearer API key (mandatory when binding outside loopback)
    #[arg(long, env = "WARP_API_KEY")]
    api_key: Option<String>,

    /// Directory containing <model-id>.warp files for --preload
    #[arg(long)]
    models_dir: Option<PathBuf>,

    /// Model ID to preload from --models-dir (repeatable)
    #[arg(long)]
    preload: Vec<String>,

    /// Explicit path to a .warp model file or Safetensors directory (repeatable)
    #[arg(long)]
    model: Vec<PathBuf>,

    /// Override model_id when loading a single --model
    #[arg(long)]
    model_id: Option<String>,

    /// Maximum concurrent batch size inside the scheduler (default: model-native auto)
    #[arg(long)]
    max_batch: Option<u32>,

    /// Maximum context length in tokens (default: model-native auto)
    #[arg(long)]
    max_context: Option<u32>,

    /// Maximum concurrent admitted HTTP requests
    #[arg(long, default_value_t = DEFAULT_MAX_CONCURRENCY)]
    max_concurrency: usize,

    /// Enable CUDA Green Contexts SM partitioning for Pipeline B (requires >= 64 SMs)
    #[arg(long, env = "WARP_ENABLE_GREEN_CTX")]
    enable_green_ctx: bool,

    /// Force tied BF16 LM head instead of MXFP8 LM head
    #[arg(long)]
    tied_bf16_lm_head: bool,

    /// Disable radix prefix KV cache
    #[arg(long)]
    disable_prefix_cache: bool,

    /// Disable CUDA Graphs for decode
    #[arg(long)]
    disable_cuda_graphs: bool,

    /// KV cache quantization codec (auto, bf16, int8, nvfp4_fwht256)
    #[arg(long, value_enum, default_value_t = KvCodecCliMode::Auto)]
    kv_codec: KvCodecCliMode,

    /// Speculative decoding mode (auto, enabled, suffix_only, disabled)
    #[arg(long, value_enum, default_value_t = SpeculativeCliMode::Auto)]
    speculative: SpeculativeCliMode,

    /// Maximum VRAM budget for elastic MoE experts in bytes (0 = auto; accepts KiB/MiB/GiB)
    #[arg(long, default_value = "0", value_parser = parse_byte_size)]
    moe_vram_budget: u64,

    /// Vision encoder placement mode (auto, vram, encoder_region, disabled)
    #[arg(long, value_enum, default_value_t = VisionCliMode::Auto)]
    vision_mode: VisionCliMode,

    /// Audio encoder placement mode (auto, vram, encoder_region, disabled)
    #[arg(long, value_enum, env = "WARP_AUDIO_MODE", default_value_t = AudioCliMode::Auto)]
    audio_mode: AudioCliMode,

    /// PLE embedding table placement mode (auto, nvme_iouring, host_ram)
    #[arg(long, value_enum, default_value_t = PlePlacementCliMode::Auto)]
    ple_placement: PlePlacementCliMode,

    /// Maximum HTTP request body size in bytes (default: 96MiB; accepts KiB/MiB/GiB)
    #[arg(long, default_value_t = DEFAULT_MAX_BODY_BYTES, value_parser = parse_usize_byte_size)]
    max_body_bytes: usize,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    init_tracing();

    match cli.command {
        Command::Serve(args) => match run_serve(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(msg) => {
                eprintln!("warp: {msg}");
                ExitCode::FAILURE
            }
        },
    }
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
}

fn run_serve(args: ServeArgs) -> Result<(), String> {
    // Validate security configuration BEFORE waking CUDA or allocating GPU resources.
    let security_cfg = Arc::new(
        SecurityConfig::new(
            args.bind,
            args.port,
            args.api_key.as_deref(),
            args.max_body_bytes,
        )
        .map_err(|err| err.to_string())?,
    );

    if args.max_concurrency == 0 {
        return Err("--max-concurrency must be greater than zero".to_owned());
    }

    let model_specs = resolve_model_specs(&args)?;
    let engine_flags = build_engine_flags(&args);

    let runtime_cfg = ServerRuntimeConfig {
        max_concurrency: args.max_concurrency,
        ..ServerRuntimeConfig::default()
    };

    let tokio_rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| format!("failed to create Tokio runtime: {err}"))?;

    tokio_rt.block_on(async move {
        let prober =
            prober_run(0, 0, true).map_err(|err| format!("hardware probe failed: {err}"))?;

        let engine = WarpEngine::create(&WarpEngineOptions {
            flags: engine_flags,
            preprobed_result: Some(prober),
            ..Default::default()
        })
        .map_err(|err| format!("failed to initialize WarpEngine: {err}"))?;

        let runtime = Arc::new(
            WarpRuntime::start(engine, &model_specs)
                .map_err(|err| format!("failed to start WarpRuntime: {err}"))?,
        );

        let state = Arc::new(
            AppState::from_runtime(runtime, prober, runtime_cfg)
                .map_err(|err| format!("failed to initialize server state: {err}"))?,
        );

        let listener = match TcpListener::bind((security_cfg.bind_ip, security_cfg.port)).await {
            Ok(listener) => listener,
            Err(err) => {
                state.shutdown().await;
                return Err(format!(
                    "failed to bind {}:{}: {err}",
                    security_cfg.bind_ip, security_cfg.port
                ));
            }
        };

        let local_addr = match listener.local_addr() {
            Ok(addr) => addr,
            Err(err) => {
                state.shutdown().await;
                return Err(format!("failed to read listener local address: {err}"));
            }
        };
        tracing::info!(
            addr = %local_addr,
            models = model_specs.len(),
            api_key_configured = security_cfg.api_key_sha256.is_some(),
            max_concurrency = runtime_cfg.max_concurrency,
            rayon_threads = runtime_cfg.rayon_threads,
            "warp server listening"
        );

        serve_with_shutdown(listener, state, security_cfg, shutdown_signal())
            .await
            .map_err(|err| format!("server exited with error: {err}"))
    })
}

fn validate_preload_id(preload_id: &str) -> Result<(&str, String), String> {
    let base_id = preload_id.strip_suffix(".warp").unwrap_or(preload_id);
    if base_id.is_empty()
        || base_id == "."
        || base_id == ".."
        || base_id.contains('/')
        || base_id.contains('\\')
        || base_id.contains("..")
        || preload_id.chars().any(char::is_control)
    {
        return Err(format!("invalid --preload model id: '{preload_id}'"));
    }

    let file_name = format!("{base_id}.warp");
    let components: Vec<Component<'_>> = Path::new(&file_name).components().collect();
    if !matches!(components.as_slice(), [Component::Normal(_)]) {
        return Err(format!("invalid --preload model id: '{preload_id}'"));
    }

    Ok((base_id, file_name))
}

fn build_engine_flags(args: &ServeArgs) -> u32 {
    if args.enable_green_ctx {
        sys::WARP_ENGINE_FLAG_ENABLE_GREEN_CTX
    } else {
        sys::WARP_ENGINE_FLAG_NONE
    }
}

fn build_model_flags(args: &ServeArgs) -> u32 {
    let mut flags = sys::WARP_MODEL_FLAG_NONE;
    if args.tied_bf16_lm_head {
        flags |= sys::WARP_MODEL_FLAG_FORCE_TIED_BF16_LM_HEAD;
    }
    if args.disable_prefix_cache {
        flags |= sys::WARP_MODEL_FLAG_DISABLE_PREFIX_CACHE;
    }
    if args.disable_cuda_graphs {
        flags |= sys::WARP_MODEL_FLAG_DISABLE_CUDA_GRAPHS;
    }
    flags
}

fn build_explicit_model_spec(
    path: &Path,
    args: &ServeArgs,
    flags: u32,
    seen_ids: &mut HashSet<String>,
) -> Result<ModelLoadSpec, String> {
    if path.is_dir() {
        if !path.join("config.json").is_file() {
            return Err(format!(
                "model directory missing config.json: {}",
                path.display()
            ));
        }
    } else if !path.is_file() {
        return Err(format!("model path not found: {}", path.display()));
    }

    let resolved_id = args
        .model_id
        .as_deref()
        .filter(|id| !id.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| resolve_default_model_id(path))
        .ok_or_else(|| {
            format!(
                "unable to determine model_id for model path: {}",
                path.display()
            )
        })?;
    if !seen_ids.insert(resolved_id.clone()) {
        return Err(format!("duplicate resolved model_id '{resolved_id}'"));
    }

    let model_id_override = args
        .model_id
        .clone()
        .or_else(|| path.is_dir().then_some(resolved_id));

    Ok(ModelLoadSpec {
        path: path.to_path_buf(),
        model_id_override,
        max_batch: args.max_batch.unwrap_or(0),
        max_context_tokens: args.max_context.unwrap_or(0),
        flags,
        kv_codec: args.kv_codec.to_ffi(),
        speculative: args.speculative.to_ffi(),
        moe_vram_budget_bytes: args.moe_vram_budget,
        vision_mode: args.vision_mode.to_ffi(),
        audio_mode: args.audio_mode.to_ffi(),
        ple_placement: args.ple_placement.to_ffi(),
    })
}

fn build_preload_model_spec(
    dir: &Path,
    preload_id: &str,
    args: &ServeArgs,
    flags: u32,
    seen_ids: &mut HashSet<String>,
) -> Result<ModelLoadSpec, String> {
    let (base_id, file_name) = validate_preload_id(preload_id)?;
    let path = dir.join(&file_name);
    if !path.is_file() {
        return Err(format!(
            "preloaded model '{}' not found at {}",
            preload_id,
            path.display()
        ));
    }
    let id_override = args
        .model_id
        .as_deref()
        .filter(|id| !id.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| base_id.to_owned());
    if !seen_ids.insert(id_override.clone()) {
        return Err(format!("duplicate resolved model_id '{id_override}'"));
    }
    Ok(ModelLoadSpec {
        path,
        model_id_override: Some(id_override),
        max_batch: args.max_batch.unwrap_or(0),
        max_context_tokens: args.max_context.unwrap_or(0),
        flags,
        kv_codec: args.kv_codec.to_ffi(),
        speculative: args.speculative.to_ffi(),
        moe_vram_budget_bytes: args.moe_vram_budget,
        vision_mode: args.vision_mode.to_ffi(),
        audio_mode: args.audio_mode.to_ffi(),
        ple_placement: args.ple_placement.to_ffi(),
    })
}

fn scope_multi_model_flags(
    specs: &mut [ModelLoadSpec],
    kv_codec: KvCodecCliMode,
    ple_placement: PlePlacementCliMode,
) -> Result<(), String> {
    if specs.len() <= 1
        || (kv_codec == KvCodecCliMode::Auto && ple_placement == PlePlacementCliMode::Auto)
    {
        return Ok(());
    }

    let codec_bit = kv_codec.to_mask();
    let mut codec_supported = 0usize;
    let mut ple_supported = 0usize;

    for spec in specs.iter_mut() {
        let inspected = inspect_model_spec(&spec.path).map_err(|err| {
            format!(
                "failed to inspect model capabilities for {}: {err}",
                spec.path.display()
            )
        })?;

        if codec_bit != 0 {
            if (inspected.kv_codec_mask & codec_bit) != 0 {
                codec_supported += 1;
            } else {
                spec.kv_codec = sys::WARP_KV_CODEC_AUTO;
            }
        }

        if ple_placement != PlePlacementCliMode::Auto {
            if inspected.ple_bytes > 0 {
                ple_supported += 1;
            } else {
                spec.ple_placement = PlePlacement::Auto;
            }
        }
    }

    if codec_bit != 0 && codec_supported == 0 {
        return Err(format!(
            "--kv-codec {} is not supported by any of the {} configured models",
            kv_codec.as_str(),
            specs.len()
        ));
    }
    if ple_placement != PlePlacementCliMode::Auto && ple_supported == 0 {
        return Err(format!(
            "--ple-placement {} is not supported by any of the {} configured models (no model has a PLE table)",
            ple_placement.as_str(),
            specs.len()
        ));
    }
    Ok(())
}

fn resolve_model_specs(args: &ServeArgs) -> Result<Vec<ModelLoadSpec>, String> {
    let total_models = args.model.len() + args.preload.len();
    if let Some(raw_id) = &args.model_id {
        if raw_id.trim().is_empty() {
            return Err("--model-id must not be empty or whitespace-only".to_owned());
        }
        if total_models != 1 {
            return Err(
                "--model-id can only be specified when loading exactly one model".to_owned(),
            );
        }
    }
    if !args.preload.is_empty() && args.models_dir.is_none() {
        return Err("--preload requires --models-dir".to_owned());
    }
    if let Some(dir) = &args.models_dir
        && !dir.is_dir()
    {
        return Err(format!(
            "--models-dir is not a directory: {}",
            dir.display()
        ));
    }

    let flags = build_model_flags(args);
    let mut specs = Vec::with_capacity(total_models);
    let mut seen_ids = HashSet::with_capacity(total_models);

    for path in &args.model {
        specs.push(build_explicit_model_spec(path, args, flags, &mut seen_ids)?);
    }

    if let Some(dir) = &args.models_dir {
        for preload_id in &args.preload {
            specs.push(build_preload_model_spec(
                dir,
                preload_id,
                args,
                flags,
                &mut seen_ids,
            )?);
        }
    }

    scope_multi_model_flags(&mut specs, args.kv_codec, args.ple_placement)?;

    Ok(specs)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                let _ = sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };

    tokio::select! {
        () = ctrl_c => tracing::info!("received SIGINT, shutting down"),
        () = terminate => tracing::info!("received SIGTERM, shutting down"),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use warp_ffi::{WarpModelConfig, budget_from_prober, evaluate_feasibility};

    use super::*;

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "warp_cli_test_{}_{}_{}",
                std::process::id(),
                label,
                id
            ));
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn parse_serve_args(argv: &[&str]) -> ServeArgs {
        let mut full = Vec::with_capacity(argv.len() + 2);
        full.push("warp");
        full.push("serve");
        full.extend_from_slice(argv);
        match Cli::try_parse_from(full)
            .expect("CLI parse succeeds")
            .command
        {
            Command::Serve(args) => args,
        }
    }

    #[test]
    fn resolve_model_specs_rejects_preload_path_traversal_and_invalid_ids() {
        let dir = TempDirGuard::new("traversal");
        let dir_str = dir.0.to_str().expect("utf8 path");

        for bad in [
            "/etc/passwd",
            "../../foo",
            "a/b",
            r"a\b",
            ".",
            "..",
            "",
            ".warp",
            "..warp",
            "...warp",
            "bad\0id",
            "bad\nid",
        ] {
            let args = parse_serve_args(&["--models-dir", dir_str, "--preload", bad]);
            let err = resolve_model_specs(&args).expect_err(&format!(
                "expected invalid --preload '{bad}' to be rejected"
            ));
            assert!(
                err.contains("invalid --preload model id"),
                "unexpected error for '{bad}': {err}"
            );
        }
    }

    #[test]
    fn resolve_model_specs_rejects_nonexistent_models_dir() {
        let missing = std::env::temp_dir().join(format!(
            "warp_nonexistent_models_dir_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&missing);
        let missing_str = missing.to_str().expect("utf8 path");

        let args_empty = parse_serve_args(&["--models-dir", missing_str]);
        let err_empty = resolve_model_specs(&args_empty).expect_err("missing dir must fail");
        assert!(err_empty.contains("not a directory"), "{err_empty}");

        let args_preload =
            parse_serve_args(&["--models-dir", missing_str, "--preload", "gemma4:12b"]);
        let err_preload = resolve_model_specs(&args_preload).expect_err("missing dir must fail");
        assert!(err_preload.contains("not a directory"), "{err_preload}");
    }

    #[test]
    fn resolve_model_specs_accepts_multiple_warp_and_safetensors_models() {
        let dir = TempDirGuard::new("multi");
        let dir_str = dir.0.to_str().expect("utf8 path");
        let m1 = dir.0.join("gemma4:12b-it-qat-mxfp8.warp");
        let m2 = dir.0.join("pplx-decider:4b.warp");
        fs::write(&m1, b"stub").expect("write m1");
        fs::write(&m2, b"stub").expect("write m2");

        let st_dir = dir.0.join("pplx-decider-bf16");
        fs::create_dir_all(&st_dir).expect("create safetensors dir");
        fs::write(st_dir.join("config.json"), br#"{"model_type":"qwen3_5"}"#)
            .expect("write config.json");

        let m1_str = m1.to_str().expect("utf8");
        let m2_str = m2.to_str().expect("utf8");
        let st_str = st_dir.to_str().expect("utf8");

        // Multi-model .warp + .warp via --model.
        let args = parse_serve_args(&["--model", m1_str, "--model", m2_str]);
        let specs = resolve_model_specs(&args).expect("multi --model .warp succeeds");
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].path, m1);
        assert_eq!(specs[1].path, m2);
        assert_eq!(specs[0].model_id_override, None);
        assert_eq!(specs[1].model_id_override, None);

        // Multi-model .warp + Safetensors directory.
        let args = parse_serve_args(&["--model", m1_str, "--model", st_str]);
        let specs = resolve_model_specs(&args).expect(".warp + Safetensors dir succeeds");
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].path, m1);
        assert_eq!(specs[1].path, st_dir);
        assert_eq!(
            specs[1].model_id_override.as_deref(),
            Some("pplx-decider-bf16")
        );

        // Multi-model via --preload + --preload and mixed --model + --preload.
        let args = parse_serve_args(&[
            "--models-dir",
            dir_str,
            "--preload",
            "gemma4:12b-it-qat-mxfp8",
            "--preload",
            "pplx-decider:4b",
        ]);
        let specs = resolve_model_specs(&args).expect("multi --preload succeeds");
        assert_eq!(specs.len(), 2);
        assert_eq!(
            specs[0].model_id_override.as_deref(),
            Some("gemma4:12b-it-qat-mxfp8")
        );
        assert_eq!(
            specs[1].model_id_override.as_deref(),
            Some("pplx-decider:4b")
        );

        let args = parse_serve_args(&[
            "--models-dir",
            dir_str,
            "--model",
            m1_str,
            "--preload",
            "pplx-decider:4b",
        ]);
        let specs = resolve_model_specs(&args).expect("mixed --model and --preload succeeds");
        assert_eq!(specs.len(), 2);
    }

    #[test]
    fn resolve_model_specs_rejects_model_id_with_multiple_models_and_duplicates() {
        let dir = TempDirGuard::new("dups");
        let dir_str = dir.0.to_str().expect("utf8 path");
        let m1 = dir.0.join("m1.warp");
        let m2 = dir.0.join("m2.warp");
        let sub = dir.0.join("alt");
        fs::create_dir_all(&sub).expect("create alt dir");
        let m1_dup = sub.join("m1.warp");
        fs::write(&m1, b"stub").expect("write m1");
        fs::write(&m2, b"stub").expect("write m2");
        fs::write(&m1_dup, b"stub").expect("write m1 dup");

        let empty_st_dir = dir.0.join("no_config_dir");
        fs::create_dir_all(&empty_st_dir).expect("create empty dir");

        let m1_str = m1.to_str().expect("utf8");
        let m2_str = m2.to_str().expect("utf8");
        let m1_dup_str = m1_dup.to_str().expect("utf8");
        let empty_st_str = empty_st_dir.to_str().expect("utf8");

        // --model-id with > 1 model must fail.
        let args = parse_serve_args(&["--model", m1_str, "--model", m2_str, "--model-id", "one"]);
        let err = resolve_model_specs(&args).expect_err("--model-id with 2 models must fail");
        assert!(err.contains("--model-id"), "{err}");

        // Duplicate resolved model_id via --model + --model must fail.
        let args = parse_serve_args(&["--model", m1_str, "--model", m1_dup_str]);
        let err = resolve_model_specs(&args).expect_err("duplicate --model id must fail");
        assert!(err.contains("duplicate") && err.contains("m1"), "{err}");

        // Duplicate resolved model_id via --model + --preload must fail.
        let args = parse_serve_args(&[
            "--models-dir",
            dir_str,
            "--model",
            m1_str,
            "--preload",
            "m1",
        ]);
        let err = resolve_model_specs(&args).expect_err("duplicate --model/--preload must fail");
        assert!(err.contains("duplicate") && err.contains("m1"), "{err}");

        // Directory without config.json must fail cleanly.
        let args = parse_serve_args(&["--model", empty_st_str]);
        let err = resolve_model_specs(&args).expect_err("dir without config.json must fail");
        assert!(err.contains("config.json"), "{err}");
    }

    #[test]
    fn resolve_model_specs_rejects_empty_or_whitespace_model_id() {
        let dir = TempDirGuard::new("blank_id");
        let m1 = dir.0.join("m1.warp");
        fs::write(&m1, b"stub").expect("write m1");
        let m1_str = m1.to_str().expect("utf8");

        for bad_id in ["", "   ", "\t\n"] {
            let args = parse_serve_args(&["--model", m1_str, "--model-id", bad_id]);
            let err =
                resolve_model_specs(&args).expect_err("blank/whitespace --model-id must fail");
            assert!(err.contains("--model-id"), "{err}");
        }
    }

    #[test]
    fn resolve_model_specs_accepts_valid_preload_with_and_without_suffix() {
        let dir = TempDirGuard::new("valid");
        let dir_str = dir.0.to_str().expect("utf8 path");
        let file = dir.0.join("gemma4:12b-it-qat.warp");
        fs::write(&file, b"stub").expect("write model");

        for preload in ["gemma4:12b-it-qat", "gemma4:12b-it-qat.warp"] {
            let args = parse_serve_args(&["--models-dir", dir_str, "--preload", preload]);
            let specs = resolve_model_specs(&args).expect("valid preload resolves");
            assert_eq!(specs.len(), 1);
            assert_eq!(specs[0].path, file);
            assert_eq!(
                specs[0].model_id_override.as_deref(),
                Some("gemma4:12b-it-qat")
            );
            assert_eq!(specs[0].kv_codec, sys::WARP_KV_CODEC_AUTO);
            assert_eq!(specs[0].speculative, sys::WARP_SPECULATIVE_AUTO);
            assert_eq!(specs[0].moe_vram_budget_bytes, 0);
            assert_eq!(specs[0].vision_mode, VisionMode::Auto);
            assert_eq!(specs[0].audio_mode, AudioMode::Auto);
            assert_eq!(specs[0].ple_placement, PlePlacement::Auto);
        }
    }

    #[test]
    fn serve_args_parses_speculative_modes_and_moe_vram_budget() {
        let dir = TempDirGuard::new("spec_moe");
        let file = dir.0.join("gemma4:26b.warp");
        fs::write(&file, b"stub").expect("write model");
        let file_str = file.to_str().expect("utf8");

        for (raw, expected) in [
            ("auto", sys::WARP_SPECULATIVE_AUTO),
            ("enabled", sys::WARP_SPECULATIVE_ENABLED),
            ("suffix_only", sys::WARP_SPECULATIVE_SUFFIX_ONLY),
            ("disabled", sys::WARP_SPECULATIVE_DISABLED),
        ] {
            let args = parse_serve_args(&["--model", file_str, "--speculative", raw]);
            let specs = resolve_model_specs(&args).expect("speculative mode resolves");
            assert_eq!(specs[0].speculative, expected);
        }

        assert!(
            Cli::try_parse_from([
                "warp",
                "serve",
                "--model",
                file_str,
                "--speculative",
                "bogus"
            ])
            .is_err()
        );

        for (raw, expected_bytes) in [
            ("0", 0u64),
            ("8589934592", 8_589_934_592u64),
            ("512MiB", 512u64 * 1024 * 1024),
            ("8GiB", 8u64 * 1024 * 1024 * 1024),
            ("4kib", 4096u64),
        ] {
            let args = parse_serve_args(&["--model", file_str, "--moe-vram-budget", raw]);
            let specs = resolve_model_specs(&args).expect("moe budget resolves");
            assert_eq!(specs[0].moe_vram_budget_bytes, expected_bytes);
        }

        for bad in ["", "-1", "8TB", "999999999999999999999GiB", "abc"] {
            assert!(
                parse_byte_size(bad).is_err(),
                "expected invalid byte size '{bad}' to fail"
            );
        }
    }

    #[test]
    fn serve_args_parses_vision_mode_and_max_body_bytes() {
        let dir = TempDirGuard::new("vision_cli");
        let file = dir.0.join("gemma4:26b.warp");
        fs::write(&file, b"stub").expect("write model");
        let file_str = file.to_str().expect("utf8");

        let default_args = parse_serve_args(&["--model", file_str]);
        assert_eq!(default_args.vision_mode, VisionCliMode::Auto);
        assert_eq!(default_args.max_body_bytes, DEFAULT_MAX_BODY_BYTES);

        for (raw, expected) in [
            ("auto", VisionMode::Auto),
            ("vram", VisionMode::Vram),
            ("encoder_region", VisionMode::EncoderRegion),
            ("encoder-region", VisionMode::EncoderRegion),
            ("disabled", VisionMode::Disabled),
        ] {
            let args = parse_serve_args(&["--model", file_str, "--vision-mode", raw]);
            let specs = resolve_model_specs(&args).expect("vision mode resolves");
            assert_eq!(specs[0].vision_mode, expected);
        }

        assert!(
            Cli::try_parse_from([
                "warp",
                "serve",
                "--model",
                file_str,
                "--vision-mode",
                "invalid"
            ])
            .is_err()
        );

        for (raw, expected_bytes) in [
            ("64MiB", 64usize * 1024 * 1024),
            ("128mib", 128usize * 1024 * 1024),
            ("1GiB", 1024usize * 1024 * 1024),
            ("4096", 4096usize),
        ] {
            let args = parse_serve_args(&["--model", file_str, "--max-body-bytes", raw]);
            assert_eq!(args.max_body_bytes, expected_bytes);
        }

        let zero_body = parse_serve_args(&["--model", file_str, "--max-body-bytes", "0"]);
        assert!(
            SecurityConfig::new(
                zero_body.bind,
                zero_body.port,
                zero_body.api_key.as_deref(),
                zero_body.max_body_bytes,
            )
            .is_err()
        );
    }

    #[test]
    fn serve_args_parses_audio_mode() {
        let dir = TempDirGuard::new("audio_cli");
        let file = dir.0.join("embeddinggemma-2.warp");
        fs::write(&file, b"stub").expect("write model");
        let file_str = file.to_str().expect("utf8");

        let default_args = parse_serve_args(&["--model", file_str]);
        assert_eq!(default_args.audio_mode, AudioCliMode::Auto);

        for (raw, expected) in [
            ("auto", AudioMode::Auto),
            ("vram", AudioMode::Vram),
            ("encoder_region", AudioMode::EncoderRegion),
            ("encoder-region", AudioMode::EncoderRegion),
            ("disabled", AudioMode::Disabled),
        ] {
            let args = parse_serve_args(&["--model", file_str, "--audio-mode", raw]);
            let specs = resolve_model_specs(&args).expect("audio mode resolves");
            assert_eq!(specs[0].audio_mode, expected);
        }

        assert!(
            Cli::try_parse_from([
                "warp",
                "serve",
                "--model",
                file_str,
                "--audio-mode",
                "invalid"
            ])
            .is_err()
        );
    }

    #[test]
    fn serve_args_defaults_to_auto_batch_context_and_supports_green_ctx_flag() {
        let dir = TempDirGuard::new("auto_defaults_green_ctx");
        let file = dir.0.join("embeddinggemma-2.warp");
        fs::write(&file, b"stub").expect("write model");
        let file_str = file.to_str().expect("utf8");

        let default_args = parse_serve_args(&["--model", file_str]);
        assert_eq!(default_args.max_batch, None);
        assert_eq!(default_args.max_context, None);
        assert!(!default_args.enable_green_ctx);
        assert_eq!(
            build_engine_flags(&default_args),
            sys::WARP_ENGINE_FLAG_NONE
        );
        let default_specs = resolve_model_specs(&default_args).expect("default specs resolve");
        assert_eq!(default_specs[0].max_batch, 0);
        assert_eq!(default_specs[0].max_context_tokens, 0);

        let explicit_args = parse_serve_args(&[
            "--model",
            file_str,
            "--max-batch",
            "16",
            "--max-context",
            "4096",
            "--enable-green-ctx",
        ]);
        assert_eq!(explicit_args.max_batch, Some(16));
        assert_eq!(explicit_args.max_context, Some(4096));
        assert!(explicit_args.enable_green_ctx);
        assert_eq!(
            build_engine_flags(&explicit_args),
            sys::WARP_ENGINE_FLAG_ENABLE_GREEN_CTX
        );
        let explicit_specs = resolve_model_specs(&explicit_args).expect("explicit specs resolve");
        assert_eq!(explicit_specs[0].max_batch, 16);
        assert_eq!(explicit_specs[0].max_context_tokens, 4096);
    }

    #[test]
    fn serve_args_parses_kv_codec_and_ple_placement() {
        let dir = TempDirGuard::new("kv_ple_cli");
        let file = dir.0.join("qwen4:35b-a3b.warp");
        fs::write(&file, b"stub").expect("write model");
        let file_str = file.to_str().expect("utf8");

        let default_args = parse_serve_args(&["--model", file_str]);
        assert_eq!(default_args.kv_codec, KvCodecCliMode::Auto);
        assert_eq!(default_args.ple_placement, PlePlacementCliMode::Auto);
        let default_specs = resolve_model_specs(&default_args).expect("default specs resolve");
        assert_eq!(default_specs[0].kv_codec, sys::WARP_KV_CODEC_AUTO);
        assert_eq!(default_specs[0].ple_placement, PlePlacement::Auto);

        for (raw, expected) in [
            ("auto", sys::WARP_KV_CODEC_AUTO),
            ("bf16", sys::WARP_KV_CODEC_BF16),
            ("int8", sys::WARP_KV_CODEC_INT8),
            ("nvfp4_fwht256", sys::WARP_KV_CODEC_NVFP4_FWHT256),
            ("nvfp4-fwht256", sys::WARP_KV_CODEC_NVFP4_FWHT256),
        ] {
            let args = parse_serve_args(&["--model", file_str, "--kv-codec", raw]);
            let specs = resolve_model_specs(&args).expect("kv_codec resolves");
            assert_eq!(specs[0].kv_codec, expected);
        }

        assert!(
            Cli::try_parse_from(["warp", "serve", "--model", file_str, "--kv-codec", "fp4"])
                .is_err()
        );

        for (raw, expected) in [
            ("auto", PlePlacement::Auto),
            ("nvme_iouring", PlePlacement::NvmeIoUring),
            ("nvme-iouring", PlePlacement::NvmeIoUring),
            ("host_ram", PlePlacement::HostRam),
            ("host-ram", PlePlacement::HostRam),
        ] {
            let args = parse_serve_args(&["--model", file_str, "--ple-placement", raw]);
            let specs = resolve_model_specs(&args).expect("ple_placement resolves");
            assert_eq!(specs[0].ple_placement, expected);
        }

        assert!(
            Cli::try_parse_from([
                "warp",
                "serve",
                "--model",
                file_str,
                "--ple-placement",
                "gpu_vram"
            ])
            .is_err()
        );
    }

    fn crc32c(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
            }
        }
        !crc
    }

    fn write_synthetic_warp(path: &Path, arch_id: u32, sections: &[(&str, &[u8])]) {
        const HEADER_SIZE: usize = 65_536;
        const ALIGN_4K: usize = 4_096;

        let mut header = vec![0u8; HEADER_SIZE];
        let mut payload = Vec::new();
        let mut offset = HEADER_SIZE as u64;

        for (idx, (name, data)) in sections.iter().enumerate() {
            let stored = data.len().div_ceil(ALIGN_4K) * ALIGN_4K;
            let off = 128 + idx * 128;
            header[off..off + name.len()].copy_from_slice(name.as_bytes());
            header[off + 48..off + 56].copy_from_slice(&offset.to_le_bytes());
            header[off + 56..off + 64].copy_from_slice(&(data.len() as u64).to_le_bytes());
            header[off + 64..off + 72].copy_from_slice(&(stored as u64).to_le_bytes());
            header[off + 72..off + 76].copy_from_slice(&(ALIGN_4K as u32).to_le_bytes());
            payload.extend_from_slice(data);
            payload.resize(payload.len() + (stored - data.len()), 0u8);
            offset += stored as u64;
        }

        header[0..8].copy_from_slice(b"WARPFILE");
        header[8..12].copy_from_slice(&1u32.to_le_bytes());
        header[12..16].copy_from_slice(&arch_id.to_le_bytes());
        header[24..28].copy_from_slice(&(sections.len() as u32).to_le_bytes());
        header[32..40].copy_from_slice(&offset.to_le_bytes());
        let crc = crc32c(&header);
        header[28..32].copy_from_slice(&crc.to_le_bytes());

        let mut full = Vec::with_capacity(offset as usize);
        full.extend_from_slice(&header);
        full.extend_from_slice(&payload);
        fs::write(path, &full).expect("write synthetic .warp");
    }

    #[test]
    fn resolve_model_specs_preserves_single_model_rejection_and_scopes_multi_model_flags() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        const ARCH_GEMMA4: u32 = 2;
        const ARCH_QWEN4EXP: u32 = 4;
        const ARCH_EMBEDDING_GEMMA2: u32 = 5;

        let dir = TempDirGuard::new("multi_model_kv_ple");
        let qwen4_path = dir.0.join("qwen4:35b-a3b.warp");
        let emb_path = dir.0.join("embeddinggemma-2:latest.warp");
        let gemma_path = dir.0.join("gemma4:12b-it-qat.warp");

        let qwen4_meta =
            br#"{"model_id":"qwen4:35b-a3b","arch":"qwen4_moe","capabilities":{"ple":true}}"#;
        let emb_meta = br#"{"model_id":"embeddinggemma-2:latest","pipeline":"B","capabilities":{"embed":true}}"#;
        let gemma_meta = br#"{"model_id":"gemma4:12b-it-qat","arch":"gemma4"}"#;

        write_synthetic_warp(
            &qwen4_path,
            ARCH_QWEN4EXP,
            &[("meta", qwen4_meta), ("ple", &[1u8; 64])],
        );
        write_synthetic_warp(&emb_path, ARCH_EMBEDDING_GEMMA2, &[("meta", emb_meta)]);
        write_synthetic_warp(&gemma_path, ARCH_GEMMA4, &[("meta", gemma_meta)]);

        let qwen4_str = qwen4_path.to_str().expect("utf8");
        let emb_str = emb_path.to_str().expect("utf8");
        let gemma_str = gemma_path.to_str().expect("utf8");

        // 1. Single-model incompatible flags MUST NOT be downgraded and fail feasibility loudly.
        let single_args = parse_serve_args(&[
            "--model",
            emb_str,
            "--kv-codec",
            "nvfp4_fwht256",
            "--ple-placement",
            "host_ram",
        ]);
        let single_specs = resolve_model_specs(&single_args).expect("single-model specs resolve");
        assert_eq!(single_specs.len(), 1);
        assert_eq!(single_specs[0].kv_codec, sys::WARP_KV_CODEC_NVFP4_FWHT256);
        assert_eq!(single_specs[0].ple_placement, PlePlacement::HostRam);

        let prober = sys::warp_prober_result_t {
            sm_count: 36,
            tier: sys::WARP_TIER_16G as u32,
            vram_total_bytes: 16 * GIB,
            vram_free_bytes: 15 * GIB,
            vram_usable_bytes: 15 * GIB,
            effective_host_total_bytes: 64 * GIB,
            effective_host_avail_bytes: 48 * GIB,
            max_pinned_ram_budget_bytes: 24 * GIB,
            rlimit_memlock_remaining_bytes: 16 * GIB,
            ..Default::default()
        };
        let budget = budget_from_prober(&prober).expect("budget_from_prober");
        let emb_spec = inspect_model_spec(&emb_path).expect("inspect emb");

        let bad_codec_cfg = WarpModelConfig {
            kv_codec: single_specs[0].kv_codec,
            ..Default::default()
        };
        let codec_feas = evaluate_feasibility(&emb_spec, &budget, Some(&bad_codec_cfg))
            .expect("evaluate_feasibility");
        assert_eq!(codec_feas.feasible, 0);
        assert_eq!(
            codec_feas.infeasible_reason,
            sys::WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC as u32
        );

        let bad_ple_cfg = WarpModelConfig {
            ple_placement: single_specs[0].ple_placement,
            ..Default::default()
        };
        let ple_feas = evaluate_feasibility(&emb_spec, &budget, Some(&bad_ple_cfg))
            .expect("evaluate_feasibility");
        assert_eq!(ple_feas.feasible, 0);
        assert_eq!(
            ple_feas.infeasible_reason,
            sys::WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT as u32
        );

        // 2. Multi-model qwen4 + embeddinggemma-2 forwards nvfp4_fwht256 & host_ram only to qwen4.
        let coexist_args = parse_serve_args(&[
            "--model",
            qwen4_str,
            "--model",
            emb_str,
            "--kv-codec",
            "nvfp4_fwht256",
            "--ple-placement",
            "host_ram",
        ]);
        let coexist_specs =
            resolve_model_specs(&coexist_args).expect("multi-model scoping succeeds");
        assert_eq!(coexist_specs.len(), 2);
        assert_eq!(coexist_specs[0].kv_codec, sys::WARP_KV_CODEC_NVFP4_FWHT256);
        assert_eq!(coexist_specs[0].ple_placement, PlePlacement::HostRam);
        assert_eq!(coexist_specs[1].kv_codec, sys::WARP_KV_CODEC_AUTO);
        assert_eq!(coexist_specs[1].ple_placement, PlePlacement::Auto);

        // 3. Multi-model --kv-codec bf16 forwards BF16 to embeddinggemma-2 and AUTO to qwen4.
        let bf16_args = parse_serve_args(&[
            "--model",
            qwen4_str,
            "--model",
            emb_str,
            "--kv-codec",
            "bf16",
        ]);
        let bf16_specs = resolve_model_specs(&bf16_args).expect("multi-model bf16 scoping");
        assert_eq!(bf16_specs[0].kv_codec, sys::WARP_KV_CODEC_AUTO);
        assert_eq!(bf16_specs[1].kv_codec, sys::WARP_KV_CODEC_BF16);

        // 4. Multi-model where ZERO models support the requested flag MUST fail loudly.
        let unsupported_codec = parse_serve_args(&[
            "--model",
            gemma_str,
            "--model",
            emb_str,
            "--kv-codec",
            "nvfp4_fwht256",
        ]);
        let codec_err = resolve_model_specs(&unsupported_codec)
            .expect_err("zero-support multi-model --kv-codec must fail");
        assert!(
            codec_err.contains("--kv-codec nvfp4_fwht256"),
            "{codec_err}"
        );

        let unsupported_ple = parse_serve_args(&[
            "--model",
            gemma_str,
            "--model",
            emb_str,
            "--ple-placement",
            "host_ram",
        ]);
        let ple_err = resolve_model_specs(&unsupported_ple)
            .expect_err("zero-support multi-model --ple-placement must fail");
        assert!(ple_err.contains("--ple-placement host_ram"), "{ple_err}");
    }
}
