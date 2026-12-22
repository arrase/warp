#![forbid(unsafe_code)]

use std::net::IpAddr;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand};
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;
use warp_ffi::{WarpEngine, WarpEngineOptions, prober_run, sys};
use warp_security::{DEFAULT_BIND_IP, DEFAULT_MAX_BODY_BYTES, DEFAULT_PORT, SecurityConfig};
use warp_server::{
    AppState, DEFAULT_MAX_CONCURRENCY, ModelLoadSpec, ServerRuntimeConfig, WarpRuntime,
    serve_with_shutdown,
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

    /// Explicit path to a .warp model file (repeatable)
    #[arg(long)]
    model: Vec<PathBuf>,

    /// Override model_id when loading a single --model
    #[arg(long)]
    model_id: Option<String>,

    /// Maximum concurrent batch size inside the scheduler
    #[arg(long, default_value_t = 4)]
    max_batch: u32,

    /// Maximum context length in tokens
    #[arg(long, default_value_t = 32768)]
    max_context: u32,

    /// Maximum concurrent admitted HTTP requests
    #[arg(long, default_value_t = DEFAULT_MAX_CONCURRENCY)]
    max_concurrency: usize,

    /// Force tied BF16 LM head instead of MXFP8 LM head
    #[arg(long)]
    tied_bf16_lm_head: bool,

    /// Disable radix prefix KV cache
    #[arg(long)]
    disable_prefix_cache: bool,

    /// Disable CUDA Graphs for decode
    #[arg(long)]
    disable_cuda_graphs: bool,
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
            DEFAULT_MAX_BODY_BYTES,
        )
        .map_err(|err| err.to_string())?,
    );

    if args.max_concurrency == 0 {
        return Err("--max-concurrency must be greater than zero".to_owned());
    }

    let model_specs = resolve_model_specs(&args)?;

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

fn resolve_model_specs(args: &ServeArgs) -> Result<Vec<ModelLoadSpec>, String> {
    let total_models = args.model.len() + args.preload.len();
    if total_models > 1 {
        return Err(
            "warp v0.1 supports at most one active model; multi-model residency is planned for Phase 13"
                .to_owned(),
        );
    }
    if args.model_id.is_some() && total_models != 1 {
        return Err("--model-id can only be specified when loading exactly one model".to_owned());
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

    let mut specs = Vec::with_capacity(total_models);

    for path in &args.model {
        if !path.is_file() {
            return Err(format!("model file not found: {}", path.display()));
        }
        specs.push(ModelLoadSpec {
            path: path.clone(),
            model_id_override: args.model_id.clone(),
            max_batch: args.max_batch,
            max_context_tokens: args.max_context,
            flags,
        });
    }

    if let Some(dir) = &args.models_dir {
        for preload_id in &args.preload {
            let (base_id, file_name) = validate_preload_id(preload_id)?;
            let path = dir.join(&file_name);
            if !path.is_file() {
                return Err(format!(
                    "preloaded model '{}' not found at {}",
                    preload_id,
                    path.display()
                ));
            }
            let id_override = args.model_id.clone().or_else(|| Some(base_id.to_owned()));
            specs.push(ModelLoadSpec {
                path,
                model_id_override: id_override,
                max_batch: args.max_batch,
                max_context_tokens: args.max_context,
                flags,
            });
        }
    }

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
    fn resolve_model_specs_rejects_multiple_models_before_gpu_init() {
        let dir = TempDirGuard::new("multi");
        let dir_str = dir.0.to_str().expect("utf8 path");
        let m1 = dir.0.join("m1.warp");
        let m2 = dir.0.join("m2.warp");
        fs::write(&m1, b"stub").expect("write m1");
        fs::write(&m2, b"stub").expect("write m2");
        let m1_str = m1.to_str().expect("utf8");
        let m2_str = m2.to_str().expect("utf8");

        for argv in [
            vec!["--model", m1_str, "--model", m2_str],
            vec![
                "--models-dir",
                dir_str,
                "--preload",
                "m1",
                "--preload",
                "m2",
            ],
            vec![
                "--models-dir",
                dir_str,
                "--model",
                m1_str,
                "--preload",
                "m2",
            ],
        ] {
            let args = parse_serve_args(&argv);
            let err = resolve_model_specs(&args).expect_err("multi-model must be rejected");
            assert!(err.contains("v0.1") && err.contains("Phase 13"), "{err}");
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
        }
    }
}
