#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use serde_json::json;
use warp_ffi::WarpFormatFile;
use warp_media_pool::bench::{
    BenchCaseJson, BenchStats, DEFAULT_ITERS, WARMUP_ITERS, build_result_doc, compute_stats,
    detect_git_sha, detect_host_cpu, format_bench_result_json, read_rss_peak_mib,
    write_json_output,
};
use warp_tokenizer::chat::{
    ChatMessage, ChatToolCall, ChatToolFunction, ContentPart, ImageUrlPart, MessageContent,
    ToolDefinition, ToolFunctionDefinition,
};
use warp_tokenizer::qwen4::{
    Qwen4ChatEncoder, Qwen4ReasoningEffort, Qwen4RenderOptions, Qwen4Tokenizer,
};

const SUITE_NAME: &str = "qwen4_tokenizer";
const METRIC_NAME: &str = "qwen4_tokenizer_latency";
const DEFAULT_HF_TIKTOKEN_REL: &str = ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8/tiktoken.model";

#[derive(Debug, Clone, PartialEq, Eq)]
struct BenchCliArgs {
    output: Option<PathBuf>,
    gpu_slug: String,
    iters: usize,
    tiktoken_path: Option<PathBuf>,
}

fn print_usage() {
    println!(
        "Usage: bench_qwen4_tokenizer [--output <path>] [--gpu-slug <slug>] [--iters <N>] [--tiktoken <path>]"
    );
}

fn parse_cli_args(args: impl IntoIterator<Item = String>) -> Result<Option<BenchCliArgs>, String> {
    let mut iter = args.into_iter();
    let _bin = iter.next();
    let mut parsed = BenchCliArgs {
        output: None,
        gpu_slug: "cpu".to_owned(),
        iters: DEFAULT_ITERS,
        tiktoken_path: None,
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
            "--tiktoken" => {
                let val = iter
                    .next()
                    .ok_or_else(|| "--tiktoken requires a file path".to_owned())?;
                parsed.tiktoken_path = Some(PathBuf::from(val));
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    Ok(Some(parsed))
}

fn load_tiktoken_bytes(explicit_path: Option<&Path>) -> Result<(Vec<u8>, String), String> {
    if let Some(path) = explicit_path {
        let bytes = fs::read(path)
            .map_err(|err| format!("failed to read tiktoken '{}': {err}", path.display()))?;
        return Ok((bytes, path.display().to_string()));
    }
    if let Some(env_path) = env::var_os("WARP_QWEN4_TIKTOKEN") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            let bytes =
                fs::read(&p).map_err(|err| format!("failed to read '{}': {err}", p.display()))?;
            return Ok((bytes, p.display().to_string()));
        }
    }
    let warp_path = PathBuf::from(".warp_golden/qwen4:35b-a3b.warp");
    if warp_path.is_file() {
        let file = WarpFormatFile::open(&warp_path)
            .map_err(|err| format!("failed to open '{}': {err}", warp_path.display()))?;
        let bytes = file
            .read_section("tokenizer")
            .map_err(|err| format!("failed to read tokenizer section: {err}"))?;
        return Ok((bytes, warp_path.display().to_string()));
    }
    if let Some(home) = env::var_os("HOME") {
        let hf_path = PathBuf::from(home).join(DEFAULT_HF_TIKTOKEN_REL);
        if hf_path.is_file() {
            let bytes = fs::read(&hf_path)
                .map_err(|err| format!("failed to read '{}': {err}", hf_path.display()))?;
            return Ok((bytes, hf_path.display().to_string()));
        }
    }
    Err(
        "could not locate Qwen4 tiktoken.model (pass --tiktoken <path> or set WARP_QWEN4_TIKTOKEN)"
            .to_owned(),
    )
}

fn repeat_to_bytes(seed: &str, target_bytes: usize) -> String {
    let mut out = String::with_capacity(target_bytes + seed.len());
    while out.len() < target_bytes {
        out.push_str(seed);
    }
    out
}

struct Corpora {
    prose: String,
    code: String,
    cjk: String,
    emoji_zwj: String,
    special_chat: String,
    prompt_128k: String,
    chat_messages: Vec<ChatMessage>,
    chat_tools: Vec<ToolDefinition>,
}

fn build_corpora() -> Corpora {
    let prose_unit = "It's been clear they're ready, we've verified she'll test I'm sure he'd agree; \
        Blackwell Tensor Cores deliver deterministic throughput across long-context attention blocks, \
        hybrid GDN recurrent states, and sparse top-k indexing without CPU synchronization stalls. \
        In production serving, prefix caching aligns KV, GDN, and PLE states atomically.\n";
    let code_unit = "pub fn compute_block_offsets(blocks: &[u32], stride: usize) -> Vec<usize> {\r\n\
        \tlet mut out = Vec::with_capacity(blocks.len());\n\
        \tfor (idx, &blk) in blocks.iter().enumerate() {\n\
        \t\tlet addr = (blk as usize).checked_mul(stride).expect(\"stride overflow\");\n\
        \t\tout.push(addr + idx * 16);\n\
        \t}\n\
        \tout\n\
    }\n";
    let cjk_unit = "你好世界 こんにちは世界 안녕하세요 人力资源测试 俱乐部 测试俱乐部 毛泽东 测试毛泽东 \
        深度学习推理引擎在长上下文多模态场景下需要兼顾吞吐量、延迟和显存利用率。\n";
    let emoji_unit =
        "👨‍👩‍👧‍👦 👋🏽 🇪🇸 #️⃣ cafe\u{0301} café e\u{0301}\u{0323} a\u{0308} o\u{0302}\u{0301} 각 🚀🔥⚡\n";
    let special_unit = "<|im_start|>user\nInspect <|vision_start|><|image_pad|><|vision_end|> and \
        run `<|fim_prefix|>def add(a, b):<|fim_suffix|>return a + b<|fim_middle|>`<|im_end|>\n\
        <|im_start|>assistant\n<think>Verify inputs and call tool.</think><tool_call>\n\
        <function=run_python>\n<parameter=code>\nprint(1 + 2)\n</parameter>\n</function>\n\
        </tool_call><|im_end|>\n";

    let prose = repeat_to_bytes(prose_unit, 64 * 1024);
    let code = repeat_to_bytes(code_unit, 64 * 1024);
    let cjk = repeat_to_bytes(cjk_unit, 64 * 1024);
    let emoji_zwj = repeat_to_bytes(emoji_unit, 32 * 1024);
    let special_chat = repeat_to_bytes(special_unit, 64 * 1024);

    let mut prompt_128k = String::with_capacity(560 * 1024);
    while prompt_128k.len() < 520 * 1024 {
        prompt_128k.push_str(prose_unit);
        prompt_128k.push_str(code_unit);
        prompt_128k.push_str(cjk_unit);
    }

    let chat_tools = vec![
        ToolDefinition {
            kind: "function".to_owned(),
            function: ToolFunctionDefinition {
                name: "run_python".to_owned(),
                description: Some("Execute a Python snippet and return stdout.".to_owned()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "timeout_s": {"type": "integer"},
                        "strict": {"type": "boolean"}
                    },
                    "required": ["code"]
                })),
            },
        },
        ToolDefinition {
            kind: "function".to_owned(),
            function: ToolFunctionDefinition {
                name: "fetch_chart".to_owned(),
                description: Some("Fetch a high-resolution chart image.".to_owned()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "symbol": {"type": "string"}
                    },
                    "required": ["symbol"]
                })),
            },
        },
    ];

    let chat_messages = vec![
        ChatMessage {
            role: "developer".to_owned(),
            content: Some(MessageContent::Text(
                "Analyze code and high-resolution charts accurately.".to_owned(),
            )),
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning: None,
            reasoning_content: None,
        },
        ChatMessage::user("Run a calculation and fetch NVDA's ultra-high-res chart."),
        ChatMessage {
            role: "assistant".to_owned(),
            content: Some(MessageContent::Text(String::new())),
            name: None,
            tool_call_id: None,
            tool_calls: Some(vec![
                ChatToolCall {
                    id: Some("call_1".to_owned()),
                    kind: "function".to_owned(),
                    function: ChatToolFunction {
                        name: "run_python".to_owned(),
                        arguments: json!({
                            "code": "    def fib(n):\n        return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
                            "timeout_s": 10,
                            "strict": true
                        }),
                    },
                },
                ChatToolCall {
                    id: Some("call_2".to_owned()),
                    kind: "function".to_owned(),
                    function: ChatToolFunction {
                        name: "fetch_chart".to_owned(),
                        arguments: json!({"symbol": "NVDA"}),
                    },
                },
            ]),
            reasoning: None,
            reasoning_content: Some("Invoke both tools in parallel.".to_owned()),
        },
        ChatMessage {
            role: "tool".to_owned(),
            content: Some(MessageContent::Parts(vec![
                ContentPart {
                    kind: "text".to_owned(),
                    text: Some("NVDA 4K chart:".to_owned()),
                    image_url: None,
                    input_audio: None,
                },
                ContentPart {
                    kind: "image_url".to_owned(),
                    text: None,
                    image_url: Some(ImageUrlPart {
                        url: "data:image/png;base64,NVDA4K".to_owned(),
                        detail: None,
                    }),
                    input_audio: None,
                },
            ])),
            name: None,
            tool_call_id: Some("call_2".to_owned()),
            tool_calls: None,
            reasoning: None,
            reasoning_content: None,
        },
        ChatMessage::tool("call_1", "stdout: 55"),
    ];

    Corpora {
        prose,
        code,
        cjk,
        emoji_zwj,
        special_chat,
        prompt_128k,
        chat_messages,
        chat_tools,
    }
}

fn measure_ms<T>(iters: usize, mut f: impl FnMut() -> T) -> Result<(BenchStats, T), String> {
    let mut last = None;
    for _ in 0..WARMUP_ITERS {
        last = Some(black_box(f()));
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        let out = black_box(f());
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        last = Some(out);
        samples.push(elapsed_ms);
    }
    let stats = compute_stats(&samples)?;
    Ok((stats, last.expect("at least one iteration executed")))
}

fn mb_per_sec(bytes: usize, ms: f64) -> f64 {
    if ms <= 0.0 {
        return 0.0;
    }
    (bytes as f64) / (1024.0 * 1024.0) / (ms / 1000.0)
}

fn run_suite_with_bytes(
    args: &BenchCliArgs,
    raw_bytes: &[u8],
    tok: &Qwen4Tokenizer,
    corpora: &Corpora,
    init_stats: BenchStats,
) -> Result<(), String> {
    let (cpu_model, cpu_isa) = detect_host_cpu();
    let encoder = Qwen4ChatEncoder::new();
    let mut cases = Vec::with_capacity(8);

    cases.push(BenchCaseJson::l1_latency_ms(
        SUITE_NAME,
        METRIC_NAME,
        "qwen4_tok_init",
        init_stats,
        read_rss_peak_mib(),
        Some(json!({
            "vocab_size": tok.vocab_size(),
            "raw_bytes": raw_bytes.len(),
        })),
    ));

    let ordinary_cases: [(&str, &str); 5] = [
        ("qwen4_tok_ordinary_prose", &corpora.prose),
        ("qwen4_tok_ordinary_code", &corpora.code),
        ("qwen4_tok_ordinary_cjk", &corpora.cjk),
        ("qwen4_tok_ordinary_emoji_zwj", &corpora.emoji_zwj),
        ("qwen4_tok_prompt_128k", &corpora.prompt_128k),
    ];

    for (id, text) in ordinary_cases {
        let (stats, tokens) = measure_ms(args.iters, || {
            tok.encode_ordinary(text)
                .expect("ordinary BPE encoding succeeds")
        })?;
        cases.push(BenchCaseJson::l1_latency_ms(
            SUITE_NAME,
            METRIC_NAME,
            id,
            stats,
            read_rss_peak_mib(),
            Some(json!({
                "bytes": text.len(),
                "tokens": tokens.len(),
                "mb_per_sec_p50": mb_per_sec(text.len(), stats.p50),
            })),
        ));
    }

    let (special_stats, special_tokens) = measure_ms(args.iters, || {
        tok.encode_special(&corpora.special_chat)
            .expect("special BPE encoding succeeds")
    })?;
    cases.push(BenchCaseJson::l1_latency_ms(
        SUITE_NAME,
        METRIC_NAME,
        "qwen4_tok_special_chat",
        special_stats,
        read_rss_peak_mib(),
        Some(json!({
            "bytes": corpora.special_chat.len(),
            "tokens": special_tokens.len(),
            "mb_per_sec_p50": mb_per_sec(corpora.special_chat.len(), special_stats.p50),
        })),
    ));

    let render_opts = Qwen4RenderOptions {
        add_generation_prompt: true,
        enable_thinking: None,
        reasoning_effort: Some(Qwen4ReasoningEffort::High),
        preserve_thinking: true,
    };
    let (chat_stats, encoded_mm) = measure_ms(args.iters, || {
        let rendered = encoder
            .render(
                &corpora.chat_messages,
                Some(&corpora.chat_tools),
                render_opts,
            )
            .expect("chat render succeeds");
        tok.encode_segments_multimodal(&rendered.segments, &[16_384])
            .expect("multimodal 16K image expansion succeeds")
    })?;
    let chat_telemetry = json!({
        "tokens": encoded_mm.tokens.len(),
        "image_tokens": 16_384,
        "image_spans": encoded_mm.image_spans.len(),
    });
    cases.push(BenchCaseJson::l1_latency_ms(
        SUITE_NAME,
        METRIC_NAME,
        "qwen4_chat_encoder_multiturn_tools_16k_img",
        chat_stats,
        read_rss_peak_mib(),
        Some(chat_telemetry),
    ));

    let doc = build_result_doc(
        args.gpu_slug.clone(),
        cpu_model,
        cpu_isa,
        detect_git_sha(),
        cases,
    );
    let json_text = format_bench_result_json(&doc)?;
    write_json_output(args.output.as_deref(), &json_text)
}

fn run_main() -> Result<(), String> {
    let Some(args) = parse_cli_args(env::args())? else {
        print_usage();
        return Ok(());
    };
    let (raw_bytes, _source) = load_tiktoken_bytes(args.tiktoken_path.as_deref())?;
    let init_iters = args.iters.min(5);
    let (init_stats, tok) = measure_ms(init_iters, || {
        Qwen4Tokenizer::from_tiktoken_bytes(&raw_bytes).expect("Qwen4 tiktoken.model loads cleanly")
    })?;
    let corpora = build_corpora();
    run_suite_with_bytes(&args, &raw_bytes, &tok, &corpora, init_stats)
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

    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;

    use super::*;

    fn synthetic_tiktoken_bytes() -> Vec<u8> {
        let mut lines = String::new();
        for b in 0u8..=255 {
            let b64 = BASE64_STANDARD.encode([b]);
            lines.push_str(&format!("{b64} {b}\r\n"));
        }
        for (rank, tok) in (256u32..).zip([
            "ab", "cd", "ef", "gh", "ij", "abcd", "efgh", "abcdefgh", "he", "ll", "lo", "hello",
            "the", "and", "fn", "let",
        ]) {
            let b64 = BASE64_STANDARD.encode(tok.as_bytes());
            lines.push_str(&format!("{b64} {rank}\n"));
        }
        lines.into_bytes()
    }

    fn temp_output_path(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        env::temp_dir()
            .join(format!(
                "warp-bench-qwen4-tok-{label}-{}-{id}",
                std::process::id()
            ))
            .join("result.json")
    }

    #[test]
    fn cli_parsing_supports_all_flags_and_rejects_invalid() {
        let parsed = parse_cli_args(
            [
                "bench_qwen4_tokenizer",
                "--output",
                "/tmp/out.json",
                "--gpu-slug",
                "rtx5060ti_16g",
                "--iters",
                "4",
                "--tiktoken",
                "/tmp/tiktoken.model",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap()
        .unwrap();
        assert_eq!(parsed.output, Some(PathBuf::from("/tmp/out.json")));
        assert_eq!(parsed.gpu_slug, "rtx5060ti_16g");
        assert_eq!(parsed.iters, 4);
        assert_eq!(
            parsed.tiktoken_path,
            Some(PathBuf::from("/tmp/tiktoken.model"))
        );
        assert!(
            parse_cli_args(
                ["bench_qwen4_tokenizer", "--help"]
                    .into_iter()
                    .map(str::to_owned)
            )
            .unwrap()
            .is_none()
        );
        assert!(
            parse_cli_args(
                ["bench_qwen4_tokenizer", "--iters", "0"]
                    .into_iter()
                    .map(str::to_owned)
            )
            .is_err()
        );
    }

    fn truncate_utf8(s: &mut String, max_bytes: usize) {
        let mut end = max_bytes.min(s.len());
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
    }

    #[test]
    fn synthetic_suite_emits_valid_bench_v1_json() {
        let raw = synthetic_tiktoken_bytes();
        let specials = vec![
            (272u32, "<|endoftext|>".to_owned()),
            (273, "<|im_start|>".to_owned()),
            (274, "<|im_end|>".to_owned()),
            (275, "<|vision_start|>".to_owned()),
            (276, "<|vision_end|>".to_owned()),
            (277, "<|image_pad|>".to_owned()),
            (278, "<tool_call>".to_owned()),
            (279, "</tool_call>".to_owned()),
            (280, "<think>".to_owned()),
            (281, "</think>".to_owned()),
        ];
        let tok = Qwen4Tokenizer::from_tiktoken_bytes_with_specials(&raw, &specials, 16)
            .expect("synthetic tiktoken builds");

        let mut corpora = build_corpora();
        truncate_utf8(&mut corpora.prose, 1024);
        truncate_utf8(&mut corpora.code, 1024);
        truncate_utf8(&mut corpora.cjk, 512);
        truncate_utf8(&mut corpora.emoji_zwj, 512);
        truncate_utf8(&mut corpora.special_chat, 1024);
        truncate_utf8(&mut corpora.prompt_128k, 2048);

        let out_path = temp_output_path("synth");
        let args = BenchCliArgs {
            output: Some(out_path.clone()),
            gpu_slug: "cpu".to_owned(),
            iters: 2,
            tiktoken_path: None,
        };
        let init_stats = BenchStats {
            min: 0.5,
            p50: 0.6,
            p95: 0.7,
            p99: 0.8,
            iqr: 0.1,
        };
        run_suite_with_bytes(&args, &raw, &tok, &corpora, init_stats).unwrap();

        let written = fs::read_to_string(&out_path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&written).unwrap();
        assert_eq!(parsed["schema_version"], 1);
        let cases = parsed["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 8);
        assert_eq!(cases[0]["suite"], SUITE_NAME);
        assert_eq!(cases[0]["metric"], METRIC_NAME);
        assert_eq!(cases[7]["telemetry"]["image_tokens"], 16_384);

        let _ = fs::remove_dir_all(out_path.parent().unwrap());
    }
}
