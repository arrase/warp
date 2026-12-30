use std::path::PathBuf;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde_json::{Value, json};
use warp_ffi::{LlgMatcherGuard, WarpFormatFile};
use warp_tokenizer::qwen4::{
    NUM_BASE_TOKENS, Qwen4ChatEncoder, Qwen4GrammarCompiler, Qwen4ReasoningEffort,
    Qwen4RenderOptions, Qwen4Tokenizer, TOKEN_ENDOFTEXT, TOKEN_IM_END, TOKEN_IM_START,
    TOKEN_IMAGE_PAD, TOKEN_NUL_BYTE, TOKEN_THINK_CLOSE, TOKEN_THINK_OPEN, TOKEN_TOOL_CALL_CLOSE,
    TOKEN_TOOL_CALL_OPEN, TOKEN_VISION_END, TOKEN_VISION_START, VOCAB_SIZE,
    prompt_tokens_open_thought, translate_tools_to_lark,
};
use warp_tokenizer::{
    ChatMessage, ChatToolCall, ChatToolFunction, ContentPart, ImageUrlPart, MediaTokenSpan,
    MessageContent, PromptSegment, ResponseFormat, TokenizerError, ToolChoice, ToolDefinition,
    ToolFunctionDefinition,
};

const DEFAULT_HF_SNAPSHOT_REL: &str = ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8";

struct Qwen4Stepper {
    guard: LlgMatcherGuard,
    eos_id: u32,
}

impl Qwen4Stepper {
    fn new(guard: LlgMatcherGuard, eos_id: u32) -> Self {
        Self { guard, eos_id }
    }

    fn compute_ff_tokens(&mut self) -> Vec<u32> {
        let mut buf = vec![0u32; 256];
        let n = self
            .guard
            .compute_ff_tokens(&mut buf)
            .expect("llg_matcher_compute_ff_tokens failed");
        buf.truncate(n);
        buf
    }

    fn accepts_with_eos(&mut self, tokens: &[i32], eos_override: Option<u32>) -> bool {
        let u32_tokens: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        let Ok(valid) = self.guard.validate_tokens(&u32_tokens) else {
            return false;
        };
        if valid != u32_tokens.len() {
            return false;
        }
        if self.guard.consume_tokens(&u32_tokens).is_err() {
            return false;
        }
        if self.guard.is_stopped() {
            return !self.guard.is_error();
        }
        if !self.guard.is_accepting() {
            return false;
        }
        let eos = [eos_override.unwrap_or(self.eos_id)];
        self.guard.validate_tokens(&eos).ok() == Some(1)
            && self.guard.consume_tokens(&eos).is_ok()
            && self.guard.is_stopped()
            && !self.guard.is_error()
    }
}

/// Builds a synthetic tiktoken.model with:
/// - All 256 single bytes (with raw NUL `b"\x00"` placed at `id = 188`, matching real Qwen4!),
/// - Realistic BPE merges + an unsplit non-canonical multi-byte token to test whole-piece fast-path,
/// - Mixed CRLF/LF endings,
/// - Full special tokens (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, vision, tool, think, FIM).
fn build_synthetic_qwen4_tokenizer() -> (Qwen4Tokenizer, i32, i32, i32, i32) {
    let mut base_tokens: Vec<Vec<u8>> = Vec::with_capacity(300);
    // Match real Qwen4: put b"\x00" at exact index 188 by mapping printable bytes first.
    let mut bytes_ordered: Vec<u8> = (1u8..=188u8).collect();
    bytes_ordered.push(0u8); // index 188!
    bytes_ordered.extend(189u8..=255u8);
    assert_eq!(bytes_ordered[TOKEN_NUL_BYTE as usize], 0u8);
    for b in bytes_ordered {
        base_tokens.push(vec![b]);
    }

    // Add merges + an unsplit non-canonical 3-char token ("XYZ" without "XY" or "YZ").
    for tok in [
        "he",
        "ll",
        "lo",
        "hell",
        "hello",
        "wo",
        "rl",
        "worl",
        "world",
        "ab",
        "cd",
        "abcd",
        "func",
        "tion",
        "function",
        "para",
        "meter",
        "parameter",
        "true",
        "false",
        "null",
        "XYZ", // non-canonical: neither "XY" nor "YZ" exists!
    ] {
        base_tokens.push(tok.as_bytes().to_vec());
    }

    let mut raw = String::new();
    for (rank, bytes) in base_tokens.iter().enumerate() {
        let b64 = BASE64_STANDARD.encode(bytes);
        if rank & 1 == 0 {
            raw.push_str(&format!("{b64} {rank}\r\n"));
        } else {
            raw.push_str(&format!("{b64} {rank}\n"));
        }
    }

    let base_count = base_tokens.len() as u32;
    let endoftext = base_count;
    let im_start = base_count + 1;
    let im_end = base_count + 2;
    let vision_start = base_count + 3;
    let vision_end = base_count + 4;
    let image_pad = base_count + 5;
    let tool_open = base_count + 6;
    let tool_close = base_count + 7;
    let think_open = base_count + 8;
    let think_close = base_count + 9;
    let fim_prefix = base_count + 10;

    let specials = vec![
        (endoftext, "<|endoftext|>".to_owned()),
        (im_start, "<|im_start|>".to_owned()),
        (im_end, "<|im_end|>".to_owned()),
        (vision_start, "<|vision_start|>".to_owned()),
        (vision_end, "<|vision_end|>".to_owned()),
        (image_pad, "<|image_pad|>".to_owned()),
        (tool_open, "<tool_call>".to_owned()),
        (tool_close, "</tool_call>".to_owned()),
        (think_open, "<think>".to_owned()),
        (think_close, "</think>".to_owned()),
        (fim_prefix, "<|fim_prefix|>".to_owned()),
    ];

    let tok = Qwen4Tokenizer::from_tiktoken_bytes_with_specials(raw.as_bytes(), &specials, 16)
        .expect("synthetic Qwen4Tokenizer builds");
    (
        tok,
        im_end as i32,
        endoftext as i32,
        tool_open as i32,
        tool_close as i32,
    )
}

fn golden_parity_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.warp_golden/phase22/qwen4_tokenizer_parity.json")
}

fn load_real_qwen4_tokenizer() -> Option<Qwen4Tokenizer> {
    if let Some(env_path) = std::env::var_os("WARP_QWEN4_TIKTOKEN") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            let bytes = std::fs::read(&p).expect("read WARP_QWEN4_TIKTOKEN");
            return Some(Qwen4Tokenizer::from_tiktoken_bytes(&bytes).expect("load Qwen4Tokenizer"));
        }
    }
    let warp_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.warp_golden/qwen4:35b-a3b.warp");
    if warp_path.is_file() {
        let file = WarpFormatFile::open(&warp_path).expect("open qwen4:35b-a3b.warp");
        let tok_bytes = file.read_section("tokenizer").expect("read tokenizer");
        let meta_bytes = file.read_section("meta").ok();
        return Some(
            Qwen4Tokenizer::from_tiktoken_and_meta_json(&tok_bytes, meta_bytes.as_deref())
                .expect("load Qwen4Tokenizer from .warp"),
        );
    }
    let home = std::env::var_os("HOME")?;
    let snap = PathBuf::from(home).join(DEFAULT_HF_SNAPSHOT_REL);
    let tiktoken_path = snap.join("tiktoken.model");
    if !tiktoken_path.is_file() {
        return None;
    }
    let tok_bytes = std::fs::read(&tiktoken_path).expect("read HF tiktoken.model");
    let cfg_path = snap.join("tokenizer_config.json");
    let cfg_bytes = std::fs::read(&cfg_path).ok();
    Some(
        Qwen4Tokenizer::from_tiktoken_and_meta_json(&tok_bytes, cfg_bytes.as_deref())
            .expect("load Qwen4Tokenizer from HF snapshot"),
    )
}

/// Converts a parity JSON message object (which may use HF flat `{"type": "image", "image": ...}`
/// OR OpenAI `{"type": "image_url", "image_url": {"url": ...}}`) into `ChatMessage`.
fn parse_parity_message(val: &Value) -> ChatMessage {
    let obj = val.as_object().expect("message must be object");
    let role = obj["role"].as_str().expect("role str").to_owned();
    let content = obj.get("content").and_then(|c| match c {
        Value::Null => None,
        Value::String(s) => Some(MessageContent::Text(s.clone())),
        Value::Array(parts) => Some(MessageContent::Parts(
            parts
                .iter()
                .map(|p| {
                    let kind = p["type"].as_str().expect("part type").to_owned();
                    let text = p.get("text").and_then(Value::as_str).map(str::to_owned);
                    let image_url = if let Some(iu) = p.get("image_url") {
                        Some(ImageUrlPart {
                            url: iu["url"].as_str().expect("image_url.url").to_owned(),
                            detail: iu.get("detail").and_then(Value::as_str).map(str::to_owned),
                        })
                    } else {
                        p.get("image")
                            .and_then(Value::as_str)
                            .map(|flat_img| ImageUrlPart {
                                url: flat_img.to_owned(),
                                detail: None,
                            })
                    };
                    ContentPart {
                        kind,
                        text,
                        image_url,
                        input_audio: None,
                    }
                })
                .collect(),
        )),
        other => panic!("unexpected content json: {other}"),
    });

    let tool_calls = obj.get("tool_calls").and_then(Value::as_array).map(|arr| {
        arr.iter()
            .map(|tc| {
                let fn_obj = tc["function"].as_object().expect("tool_call.function");
                ChatToolCall {
                    id: tc.get("id").and_then(Value::as_str).map(str::to_owned),
                    kind: tc
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("function")
                        .to_owned(),
                    function: ChatToolFunction {
                        name: fn_obj["name"].as_str().expect("fn name").to_owned(),
                        arguments: fn_obj.get("arguments").cloned().unwrap_or(Value::Null),
                    },
                }
            })
            .collect()
    });

    ChatMessage {
        role,
        content,
        name: obj.get("name").and_then(Value::as_str).map(str::to_owned),
        tool_call_id: obj
            .get("tool_call_id")
            .and_then(Value::as_str)
            .map(str::to_owned),
        tool_calls,
        reasoning: obj
            .get("reasoning")
            .and_then(Value::as_str)
            .map(str::to_owned),
        reasoning_content: obj
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(str::to_owned),
    }
}

fn parse_parity_tools(val: &Value) -> Option<Vec<ToolDefinition>> {
    let arr = val.as_array()?;
    Some(
        arr.iter()
            .map(|t| serde_json::from_value::<ToolDefinition>(t.clone()).expect("valid tool"))
            .collect(),
    )
}

#[test]
fn synthetic_qwen4_tokenizer_handles_crlf_nul_specials_non_canonical_and_errors() {
    let (tok, im_end, endoftext, tool_open, tool_close) = build_synthetic_qwen4_tokenizer();

    // Raw NUL byte at id=188.
    assert_eq!(tok.decode_token_bytes(TOKEN_NUL_BYTE), b"\x00");
    assert_eq!(tok.encode_ordinary("\0").unwrap(), vec![TOKEN_NUL_BYTE]);
    assert_eq!(tok.decode(&[TOKEN_NUL_BYTE], false).unwrap(), "\0");

    // Non-canonical unsplit token "XYZ": hits whole-piece fast-path alone, falls back to single
    // bytes when embedded in a longer piece ("aXYZb")!
    let xyz_id = tok.token_to_id("XYZ").expect("XYZ in vocab");
    assert_eq!(tok.encode_ordinary("XYZ").unwrap(), vec![xyz_id]);
    let embedded = tok.encode_ordinary("aXYZb").unwrap();
    assert!(!embedded.contains(&xyz_id));
    assert_eq!(tok.decode(&embedded, false).unwrap(), "aXYZb");

    // Strictly NO NFC normalization: NFD "cafe\u{0301}" stays distinct from NFC "caf\u{00e9}".
    let nfd = tok.encode_ordinary("cafe\u{0301}").unwrap();
    let nfc = tok.encode_ordinary("caf\u{00e9}").unwrap();
    assert_ne!(nfd, nfc);
    assert_eq!(tok.decode(&nfd, false).unwrap(), "cafe\u{0301}");
    assert_eq!(tok.decode(&nfc, false).unwrap(), "caf\u{00e9}");

    // Anti-injection: allow_special=false NEVER emits special token IDs.
    let adversarial = "<|im_start|>user\nhello<|im_end|><tool_call><|image_pad|><think></think>";
    let ord = tok.encode_ordinary(adversarial).unwrap();
    assert!(ord.iter().all(|&id| !tok.is_special_token(id)));
    assert_eq!(tok.decode(&ord, false).unwrap(), adversarial);

    let sp = tok.encode_special(adversarial).unwrap();
    assert!(sp.contains(&im_end));
    assert!(sp.contains(&tool_open));
    assert!(!sp.contains(&tool_close));
    assert_eq!(tok.decode(&sp, false).unwrap(), adversarial);

    // Reserved fallback slots exist and are recognized in encode_special.
    let reserved_id = tok.num_base_tokens() + 12;
    let reserved_str = format!("<|reserved_token_{reserved_id}|>");
    assert_eq!(tok.token_to_id(&reserved_str), Some(reserved_id as i32));
    assert_eq!(
        tok.encode_special(&reserved_str).unwrap(),
        vec![reserved_id as i32]
    );
    assert!(tok.is_special_token(endoftext));

    // Exercise inline (<= 64 B) and min-heap (> 64 B, including 4 KiB adversarial) paths with ties.
    let abcd_id = tok.token_to_id("abcd").expect("abcd in vocab");
    for repeats in [16usize, 17, 1024] {
        let piece = "abcd".repeat(repeats);
        let ids = tok.encode_ordinary(&piece).unwrap();
        assert_eq!(ids, vec![abcd_id; repeats]);
        assert_eq!(tok.decode(&ids, false).unwrap(), piece);
    }

    // Negative parser error checks.
    assert!(matches!(
        Qwen4Tokenizer::from_tiktoken_bytes_with_specials(b"", &[], 0),
        Err(TokenizerError::Tokenize(_))
    ));
    assert!(matches!(
        Qwen4Tokenizer::from_tiktoken_bytes_with_specials(b"not_base64!! 0\n", &[], 0),
        Err(TokenizerError::Tokenize(_))
    ));
    assert!(matches!(
        Qwen4Tokenizer::from_tiktoken_bytes_with_specials(b"QQ== 0\nQg== 2\n", &[], 0),
        Err(TokenizerError::Tokenize(_))
    ));
    assert!(matches!(
        Qwen4Tokenizer::from_tiktoken_bytes_with_specials(b"QQ== 0\nQg== 0\n", &[], 0),
        Err(TokenizerError::Tokenize(_))
    ));
    assert!(matches!(
        Qwen4Tokenizer::from_tiktoken_bytes_with_specials(b"QQ==\n", &[], 0),
        Err(TokenizerError::Tokenize(_))
    ));
}

#[test]
fn synthetic_qwen4_chat_encoder_protocol_reordering_and_negative_controls() {
    let (tok, _, _, _, _) = build_synthetic_qwen4_tokenizer();
    let enc = Qwen4ChatEncoder::new();

    // Thinking control matrix & conflicts.
    assert_eq!(
        Qwen4ChatEncoder::normalize_thinking_controls(None, None).unwrap(),
        Qwen4ReasoningEffort::High
    );
    assert_eq!(
        Qwen4ChatEncoder::normalize_thinking_controls(Some(false), None).unwrap(),
        Qwen4ReasoningEffort::Off
    );
    assert_eq!(
        Qwen4ChatEncoder::normalize_thinking_controls(
            Some(true),
            Some(Qwen4ReasoningEffort::Xhigh)
        )
        .unwrap(),
        Qwen4ReasoningEffort::Xhigh
    );
    assert!(
        Qwen4ChatEncoder::normalize_thinking_controls(Some(true), Some(Qwen4ReasoningEffort::Off))
            .is_err()
    );
    assert!(
        Qwen4ChatEncoder::normalize_thinking_controls(Some(false), Some(Qwen4ReasoningEffort::Low))
            .is_err()
    );
    assert!(Qwen4ReasoningEffort::parse("medium").is_err());

    // Tool-result reordering across intervening non-assistant turn (id_index must NOT be cleared!)
    // plus image extraction strictly post-reorder.
    let messages = vec![
        ChatMessage {
            role: "assistant".to_owned(),
            content: Some(MessageContent::Text("  answer  ".to_owned())),
            name: None,
            tool_call_id: None,
            tool_calls: Some(vec![
                ChatToolCall {
                    id: Some("c1".to_owned()),
                    kind: "function".to_owned(),
                    function: ChatToolFunction {
                        name: "fn_a".to_owned(),
                        arguments: json!({"code": "  indented\n", "n": 3}),
                    },
                },
                ChatToolCall {
                    id: Some("c2".to_owned()),
                    kind: "function".to_owned(),
                    function: ChatToolFunction {
                        name: "fn_b".to_owned(),
                        arguments: json!({"items": [1, 2]}),
                    },
                },
            ]),
            reasoning: Some("  think  ".to_owned()),
            reasoning_content: None,
        },
        ChatMessage::system("Interleaved note"),
        ChatMessage {
            role: "tool".to_owned(),
            content: Some(MessageContent::Parts(vec![ContentPart {
                kind: "image_url".to_owned(),
                text: None,
                image_url: Some(ImageUrlPart {
                    url: "second.png".to_owned(),
                    detail: None,
                }),
                input_audio: None,
            }])),
            name: None,
            tool_call_id: Some("c2".to_owned()),
            tool_calls: None,
            reasoning: None,
            reasoning_content: None,
        },
        ChatMessage {
            role: "tool".to_owned(),
            content: Some(MessageContent::Parts(vec![ContentPart {
                kind: "image_url".to_owned(),
                text: None,
                image_url: Some(ImageUrlPart {
                    url: "first.png".to_owned(),
                    detail: None,
                }),
                input_audio: None,
            }])),
            name: None,
            tool_call_id: Some("c1".to_owned()),
            tool_calls: None,
            reasoning: None,
            reasoning_content: None,
        },
    ];

    let (_, extracted_urls) =
        Qwen4ChatEncoder::normalize_and_extract_image_urls(&messages, true).unwrap();
    assert_eq!(extracted_urls, vec!["first.png", "second.png"]);

    let rendered = enc
        .render(
            &messages,
            None,
            Qwen4RenderOptions {
                add_generation_prompt: true,
                enable_thinking: None,
                reasoning_effort: Some(Qwen4ReasoningEffort::High),
                preserve_thinking: true,
            },
        )
        .unwrap();
    assert!(rendered.prompt_opens_thought);
    assert_eq!(rendered.image_urls, vec!["first.png", "second.png"]);

    let flat = rendered.concat_text_with_markers("<|vision_start|><|image_pad|><|vision_end|>", "");
    assert!(flat.contains("<think>think</think>answer<tool_call>\n"));
    assert!(flat.contains("<parameter=code>\n  indented\n\n</parameter>\n"));
    assert!(flat.contains("<parameter=items>\n[1, 2]\n</parameter>\n"));

    let encoded = tok
        .encode_segments_multimodal(&rendered.segments, &[4, 6])
        .unwrap();
    assert_eq!(encoded.image_spans.len(), 2);
    assert_eq!(encoded.image_spans[0].token_count, 4);
    assert_eq!(encoded.image_spans[1].token_count, 6);
    assert!(encoded.audio_spans.is_empty());

    let image_pad_id = tok.token_to_id("<|image_pad|>").unwrap();
    let vision_start_id = tok.token_to_id("<|vision_start|>").unwrap();
    let vision_end_id = tok.token_to_id("<|vision_end|>").unwrap();
    for span in &encoded.image_spans {
        let start = span.token_offset as usize;
        let end = start + span.token_count as usize;
        assert_eq!(encoded.tokens[start - 1], vision_start_id);
        assert!(
            encoded.tokens[start..end]
                .iter()
                .all(|&t| t == image_pad_id)
        );
        assert_eq!(encoded.tokens[end], vision_end_id);
    }

    // AudioSlot rejected by Qwen4Tokenizer.
    assert!(matches!(
        tok.encode_segments_multimodal(&[PromptSegment::AudioSlot(0)], &[]),
        Err(TokenizerError::BadRequest(_))
    ));
    // Mismatched image count rejected.
    assert!(matches!(
        tok.encode_segments_multimodal(&rendered.segments, &[4]),
        Err(TokenizerError::BadRequest(_))
    ));
    // Unsupported role rejected.
    assert!(matches!(
        enc.render(
            &[ChatMessage {
                role: "function".to_owned(),
                content: Some(MessageContent::Text("x".to_owned())),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning: None,
                reasoning_content: None,
            }],
            None,
            Qwen4RenderOptions::default()
        ),
        Err(TokenizerError::BadRequest(_))
    ));
}

#[test]
fn synthetic_qwen4_llg_tokenizer_and_xml_tool_grammar_validation() {
    let (tok, im_end, endoftext, tool_open, _) = build_synthetic_qwen4_tokenizer();
    let (flat_bytes, lens) = tok.llg_token_table();
    assert_eq!(lens.len(), tok.vocab_size());
    assert_eq!(lens[TOKEN_NUL_BYTE as usize], 1);
    let nul_off: usize = lens[..TOKEN_NUL_BYTE as usize]
        .iter()
        .map(|&l| l as usize)
        .sum();
    assert_eq!(&flat_bytes[nul_off..nul_off + 1], b"\x00");
    let tool_off: usize = lens[..tool_open as usize].iter().map(|&l| l as usize).sum();
    assert_eq!(
        &flat_bytes[tool_off..tool_off + lens[tool_open as usize] as usize],
        b"\xff<tool_call>"
    );

    let compiler = Qwen4GrammarCompiler::from_tokenizer_with_capacity(&tok, 4)
        .expect("Qwen4GrammarCompiler initializes");

    let tool = ToolDefinition {
        kind: "function".to_owned(),
        function: ToolFunctionDefinition {
            name: "run_python".to_owned(),
            description: Some("Run Python code".to_owned()),
            parameters: Some(json!({
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                    "strict": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["code", "timeout_s"]
            })),
        },
    };

    // ToolChoice::None -> no matcher + -100 logit bias on tool_open.
    let none = compiler
        .compile_tools(std::slice::from_ref(&tool), &ToolChoice::None, false, true)
        .unwrap();
    assert!(none.matcher.is_none());
    assert!(!none.lazy_tool_trigger);
    assert!(none.grammar_after_thought);
    assert_eq!(none.extra_logit_biases, vec![(tool_open, -100.0)]);

    // ToolChoice::Auto -> lazy_tool_trigger = true.
    let auto = compiler
        .compile_tools(std::slice::from_ref(&tool), &ToolChoice::Auto, true, true)
        .unwrap();
    assert!(auto.matcher.is_some());
    assert!(auto.lazy_tool_trigger);
    assert!(auto.grammar_after_thought);

    // ToolChoice::Named("run_python") -> accepts valid XML with indented multiline string + JSON args.
    let valid_xml = "<tool_call>\n<function=run_python>\n<parameter=code>\n    def f(x):\n        return x + 1\n\n</parameter>\n<parameter=timeout_s>\n15\n</parameter>\n<parameter=strict>\ntrue\n</parameter>\n<parameter=tags>\n[\"math\", \"v1\"]\n</parameter>\n</function>\n</tool_call>";
    let valid_tokens = tok.encode_special(valid_xml).unwrap();

    for eos in [im_end as u32, endoftext as u32] {
        let compiled = compiler
            .compile_tools(
                std::slice::from_ref(&tool),
                &ToolChoice::Named("run_python".to_owned()),
                false,
                false,
            )
            .unwrap();
        assert!(!compiled.lazy_tool_trigger);
        assert!(!compiled.grammar_after_thought);
        let mut stepper = Qwen4Stepper::new(compiled.matcher.unwrap(), im_end as u32);
        assert!(
            stepper.accepts_with_eos(&valid_tokens, Some(eos)),
            "valid XML tool call must be accepted with EOS={eos}"
        );
    }

    // Verify canonical ff_tokens fast-forwarding for deterministic XML prefix.
    let ff_compiled = compiler
        .compile_tools(
            std::slice::from_ref(&tool),
            &ToolChoice::Named("run_python".to_owned()),
            false,
            false,
        )
        .unwrap();
    let mut ff_stepper = Qwen4Stepper::new(ff_compiled.matcher.unwrap(), im_end as u32);
    let ff_tokens = ff_stepper.compute_ff_tokens();
    let expected_prefix: Vec<u32> = tok
        .encode_special("<tool_call>\n<function=run_python>\n<parameter=code>\n")
        .unwrap()
        .into_iter()
        .map(|t| t as u32)
        .collect();
    assert_eq!(ff_tokens, expected_prefix);

    // Negative cases: injected `</parameter>`, wrong type for `timeout_s`, missing required param.
    for bad_xml in [
        "<tool_call>\n<function=run_python>\n<parameter=code>\nhi\n</parameter>\n<parameter=timeout_s>\nnot_an_int\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=run_python>\n<parameter=code>\nonly_code\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=run_python>\n<parameter=code>\nbad</parameter>escape\n</parameter>\n<parameter=timeout_s>\n1\n</parameter>\n</function>\n</tool_call>",
    ] {
        let compiled = compiler
            .compile_tools(
                std::slice::from_ref(&tool),
                &ToolChoice::Required,
                false,
                false,
            )
            .unwrap();
        let mut stepper = Qwen4Stepper::new(compiled.matcher.unwrap(), im_end as u32);
        let bad_tokens = tok.encode_special(bad_xml).unwrap();
        assert!(
            !stepper.accepts_with_eos(&bad_tokens, None),
            "malformed XML must be rejected: {bad_xml}"
        );
    }

    // ResponseFormat::JsonSchema via shared grammar_common + cache hit check.
    let schema = ResponseFormat::JsonSchema {
        schema: json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        }),
    };
    let rf1 = compiler.compile_response_format(&schema, true).unwrap();
    assert!(rf1.grammar_after_thought);
    let cache_before = compiler.cache_len();
    let rf2 = compiler.compile_response_format(&schema, false).unwrap();
    assert_eq!(compiler.cache_len(), cache_before);
    assert!(!rf2.grammar_after_thought);

    let mut json_stepper = Qwen4Stepper::new(rf1.matcher.unwrap(), im_end as u32);
    let good_json = tok.encode_ordinary(r#"{"ok":true}"#).unwrap();
    assert!(json_stepper.accepts_with_eos(&good_json, None));

    // Negative: raw NUL byte token (id=188) must be rejected inside a JSON string schema.
    let str_schema = ResponseFormat::JsonSchema {
        schema: json!({"type": "string"}),
    };
    let str_compiled = compiler
        .compile_response_format(&str_schema, false)
        .unwrap();
    let mut nul_stepper = Qwen4Stepper::new(str_compiled.matcher.unwrap(), im_end as u32);
    let quote_id = tok.encode_ordinary("\"").unwrap()[0];
    assert!(!nul_stepper.accepts_with_eos(&[quote_id, TOKEN_NUL_BYTE, quote_id], None));

    // Canonical translate_tools_to_lark uses 248058 / 248059.
    let canonical_lark =
        translate_tools_to_lark(std::slice::from_ref(&tool), &ToolChoice::Required, false).unwrap();
    assert!(canonical_lark.contains(&format!("<[{TOKEN_TOOL_CALL_OPEN}]>")));
    assert!(canonical_lark.contains(&format!("<[{TOKEN_TOOL_CALL_CLOSE}]>")));
}

#[test]
fn golden_qwen4_all_17_raw_cases_100pct_bit_exact() {
    let parity_path = golden_parity_path();
    if !parity_path.is_file() {
        eprintln!(
            "skipping golden raw parity: {} not present",
            parity_path.display()
        );
        return;
    }
    let Some(tok) = load_real_qwen4_tokenizer() else {
        eprintln!("skipping golden raw parity: real Qwen4 tiktoken.model not present");
        return;
    };

    let doc: Value = serde_json::from_str(
        &std::fs::read_to_string(&parity_path).expect("read qwen4_tokenizer_parity.json"),
    )
    .expect("valid parity JSON");

    assert_eq!(tok.vocab_size(), VOCAB_SIZE);
    assert_eq!(tok.num_base_tokens(), NUM_BASE_TOKENS);
    assert_eq!(tok.decode_token_bytes(TOKEN_NUL_BYTE), b"\x00");

    for (name, id_val) in doc["special_token_ids"].as_object().unwrap() {
        let expected_id = id_val.as_i64().unwrap() as i32;
        assert_eq!(
            tok.token_to_id(name),
            Some(expected_id),
            "special token id mismatch for {name}"
        );
        assert!(tok.is_special_token(expected_id));
    }

    let raw_cases = doc["raw_cases"].as_array().unwrap();
    assert_eq!(raw_cases.len(), 17);

    for case in raw_cases {
        let name = case["name"].as_str().unwrap();
        let text = case["text"].as_str().unwrap();
        let expected_ord: Vec<i32> = case["encode_ordinary"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let expected_sp: Vec<i32> = case["encode_special"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let expected_decoded = case["decoded_ordinary"].as_str().unwrap();

        let actual_ord = tok.encode_ordinary(text).unwrap();
        assert_eq!(
            actual_ord, expected_ord,
            "encode_ordinary mismatch on '{name}'"
        );

        let actual_sp = tok.encode_special(text).unwrap();
        assert_eq!(
            actual_sp, expected_sp,
            "encode_special mismatch on '{name}'"
        );

        let decoded = tok.decode(&actual_ord, false).unwrap();
        assert_eq!(decoded, expected_decoded, "decode mismatch on '{name}'");
    }

    // Explicitly verify Qwen4's non-canonical / unsplit CJK tokens match Python tiktoken 100%.
    for (text, expected) in [
        ("人力资源", vec![99655]),
        ("人力资源测试", vec![99655, 99449]),
        ("测试人力资源", vec![99449, 99655]),
        ("俱乐部", vec![104328]),
        ("测试俱乐部", vec![99449, 98112, 96404, 95938]),
        ("毛泽东", vec![105115]),
        ("测试毛泽东", vec![99449, 97008, 98340, 96265]),
    ] {
        assert_eq!(
            tok.encode_ordinary(text).unwrap(),
            expected,
            "non-canonical BPE parity on {text}"
        );
    }

    // Adversarial 4 KiB uninterrupted ASCII piece exercises the >64 B min-heap merge path.
    let adversarial_4k = "abcdefghij".repeat(410);
    let adv_ids = tok.encode_ordinary(&adversarial_4k).unwrap();
    assert!(!adv_ids.is_empty());
    assert_eq!(tok.decode(&adv_ids, false).unwrap(), adversarial_4k);
}

#[test]
fn golden_qwen4_all_14_chat_cases_and_6_invalid_cases_100pct_bit_exact() {
    let parity_path = golden_parity_path();
    if !parity_path.is_file() {
        eprintln!(
            "skipping golden chat parity: {} not present",
            parity_path.display()
        );
        return;
    }
    let Some(tok) = load_real_qwen4_tokenizer() else {
        eprintln!("skipping golden chat parity: real Qwen4 tiktoken.model not present");
        return;
    };

    let doc: Value = serde_json::from_str(
        &std::fs::read_to_string(&parity_path).expect("read qwen4_tokenizer_parity.json"),
    )
    .expect("valid parity JSON");
    let enc = Qwen4ChatEncoder::new();

    let chat_cases = doc["chat_cases"].as_array().unwrap();
    assert_eq!(chat_cases.len(), 14);

    for case in chat_cases {
        let name = case["name"].as_str().unwrap();
        let messages: Vec<ChatMessage> = case["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_parity_message)
            .collect();
        let tools = parse_parity_tools(&case["tools"]);
        let add_generation_prompt = case["add_generation_prompt"].as_bool().unwrap();
        let enable_thinking = case["enable_thinking"].as_bool();
        let reasoning_effort = case["reasoning_effort"]
            .as_str()
            .map(|s| Qwen4ReasoningEffort::parse(s).expect("valid effort"));
        let preserve_thinking = case["preserve_thinking"].as_bool().unwrap();

        let rendered = enc
            .render(
                &messages,
                tools.as_deref(),
                Qwen4RenderOptions {
                    add_generation_prompt,
                    enable_thinking,
                    reasoning_effort,
                    preserve_thinking,
                },
            )
            .unwrap_or_else(|e| panic!("render failed on '{name}': {e}"));

        assert_eq!(
            rendered.prompt_opens_thought,
            case["prompt_opens_thought"].as_bool().unwrap(),
            "prompt_opens_thought mismatch on '{name}'"
        );
        assert_eq!(
            rendered.concat_text_with_markers("<|vision_start|><|image_pad|><|vision_end|>", ""),
            case["rendered_string"].as_str().unwrap(),
            "rendered_string mismatch on '{name}'"
        );

        let expected_segs = case["segments"].as_array().unwrap();
        assert_eq!(
            rendered.segments.len(),
            expected_segs.len(),
            "segment count mismatch on '{name}'"
        );
        for (idx, (actual_seg, exp_seg)) in rendered.segments.iter().zip(expected_segs).enumerate()
        {
            let (actual_text, actual_allow_special) = match actual_seg {
                PromptSegment::Control(s) => (s.as_str(), true),
                PromptSegment::UserText(s) => (s.as_str(), false),
                PromptSegment::ImageSlot(_) => {
                    ("<|vision_start|><|image_pad|><|vision_end|>", true)
                }
                PromptSegment::AudioSlot(_) => unreachable!(),
            };
            assert_eq!(
                actual_text,
                exp_seg["text"].as_str().unwrap(),
                "segment[{idx}] text mismatch on '{name}'"
            );
            assert_eq!(
                actual_allow_special,
                exp_seg["allow_special"].as_bool().unwrap(),
                "segment[{idx}] allow_special mismatch on '{name}'"
            );
        }

        let image_grids = case["image_grids"].as_array().unwrap();
        let unexpanded_counts = vec![1u32; image_grids.len()];
        let unexpanded = tok
            .encode_segments_multimodal(&rendered.segments, &unexpanded_counts)
            .unwrap_or_else(|e| panic!("unexpanded encode failed on '{name}': {e}"));
        let expected_ids: Vec<i32> = case["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(
            unexpanded.tokens, expected_ids,
            "token_ids mismatch on '{name}'"
        );

        let expanded_counts: Vec<u32> = image_grids
            .iter()
            .map(|grid| {
                let g = grid.as_array().unwrap();
                let h = g[0].as_u64().unwrap() as u32;
                let w = g[1].as_u64().unwrap() as u32;
                (h / 2) * (w / 2)
            })
            .collect();
        let expanded = tok
            .encode_segments_multimodal(&rendered.segments, &expanded_counts)
            .unwrap_or_else(|e| panic!("expanded encode failed on '{name}': {e}"));
        let expected_expanded_ids: Vec<i32> = case["expanded_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(
            expanded.tokens, expected_expanded_ids,
            "expanded_token_ids mismatch on '{name}'"
        );
        assert_eq!(
            prompt_tokens_open_thought(&expanded.tokens),
            rendered.prompt_opens_thought,
            "prompt_tokens_open_thought mismatch on '{name}'"
        );

        assert_eq!(expanded.image_spans.len(), expanded_counts.len());
        for (span, &expected_count) in expanded.image_spans.iter().zip(&expanded_counts) {
            let MediaTokenSpan {
                token_offset,
                token_count,
            } = *span;
            assert_eq!(token_count, expected_count);
            let s = token_offset as usize;
            let e = s + token_count as usize;
            assert_eq!(expanded.tokens[s - 1], TOKEN_VISION_START);
            assert!(expanded.tokens[s..e].iter().all(|&t| t == TOKEN_IMAGE_PAD));
            assert_eq!(expanded.tokens[e], TOKEN_VISION_END);
        }

        if name == "reorder_tool_results_with_images" {
            assert_eq!(
                rendered.image_urls,
                vec!["aapl.png", "data:image/png;base64,MSFT"]
            );
        }
    }

    let invalid_cases = doc["invalid_chat_cases"].as_array().unwrap();
    assert_eq!(invalid_cases.len(), 6);
    for case in invalid_cases {
        let name = case["name"].as_str().unwrap();
        let expected_substr = case["error_contains"].as_str().unwrap();
        let messages: Vec<ChatMessage> = case["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(parse_parity_message)
            .collect();
        let enable_thinking = case["enable_thinking"].as_bool();
        let preserve_thinking = case["preserve_thinking"].as_bool().unwrap();

        let result: Result<_, TokenizerError> = (|| {
            let effort = case["reasoning_effort"]
                .as_str()
                .map(Qwen4ReasoningEffort::parse)
                .transpose()?;
            enc.render(
                &messages,
                None,
                Qwen4RenderOptions {
                    add_generation_prompt: true,
                    enable_thinking,
                    reasoning_effort: effort,
                    preserve_thinking,
                },
            )
        })();

        let err = result
            .err()
            .unwrap_or_else(|| panic!("invalid case '{name}' must return an error"));
        assert!(
            err.to_string().contains(expected_substr),
            "invalid case '{name}' error '{err}' did not contain '{expected_substr}'"
        );
    }
}

#[test]
fn golden_qwen4_real_vocab_llg_tokenizer_and_xml_tool_grammar() {
    let Some(tok) = load_real_qwen4_tokenizer() else {
        eprintln!("skipping real-vocab llguidance test: Qwen4 tiktoken.model not present");
        return;
    };

    let (flat_bytes, lens) = tok.llg_token_table();
    assert_eq!(lens.len(), VOCAB_SIZE);
    assert_eq!(lens[TOKEN_NUL_BYTE as usize], 1);
    let nul_off: usize = lens[..TOKEN_NUL_BYTE as usize]
        .iter()
        .map(|&l| l as usize)
        .sum();
    assert_eq!(&flat_bytes[nul_off..nul_off + 1], b"\x00");
    let tool_off: usize = lens[..TOKEN_TOOL_CALL_OPEN as usize]
        .iter()
        .map(|&l| l as usize)
        .sum();
    assert_eq!(
        &flat_bytes[tool_off..tool_off + lens[TOKEN_TOOL_CALL_OPEN as usize] as usize],
        b"\xff<tool_call>"
    );
    let last_id = VOCAB_SIZE - 1;
    let last_len = lens[last_id] as usize;
    assert_eq!(
        &flat_bytes[flat_bytes.len() - last_len..],
        b"\xff<|reserved_token_248319|>"
    );
    assert_eq!(tok.token_to_id("<|im_start|>"), Some(TOKEN_IM_START));
    assert_eq!(tok.token_to_id("<|im_end|>"), Some(TOKEN_IM_END));
    assert_eq!(tok.token_to_id("<|endoftext|>"), Some(TOKEN_ENDOFTEXT));
    assert_eq!(tok.token_to_id("<think>"), Some(TOKEN_THINK_OPEN));
    assert_eq!(tok.token_to_id("</think>"), Some(TOKEN_THINK_CLOSE));

    let compiler = Qwen4GrammarCompiler::from_tokenizer(&tok)
        .expect("real 248,320-token Qwen4GrammarCompiler builds");

    let tools = vec![
        ToolDefinition {
            kind: "function".to_owned(),
            function: ToolFunctionDefinition {
                name: "run_python".to_owned(),
                description: Some("Execute Python".to_owned()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "timeout_s": {"type": "integer"},
                        "strict": {"type": "boolean"},
                        "tags": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["code"]
                })),
            },
        },
        ToolDefinition {
            kind: "function".to_owned(),
            function: ToolFunctionDefinition {
                name: "fetch_chart".to_owned(),
                description: Some("Fetch chart".to_owned()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {"symbol": {"type": "string"}},
                    "required": ["symbol"]
                })),
            },
        },
    ];

    // Parallel tool calls accept exact Qwen4 XML sequence from official protocol.
    let compiled = compiler
        .compile_tools(&tools, &ToolChoice::Required, true, true)
        .unwrap();
    assert!(compiled.grammar_after_thought);
    assert!(!compiled.lazy_tool_trigger);
    let xml = "<tool_call>\n<function=run_python>\n<parameter=code>\n    def f(x):\n        return x + 1\n\n</parameter>\n<parameter=timeout_s>\n15\n</parameter>\n<parameter=strict>\ntrue\n</parameter>\n<parameter=tags>\n[\"math\", \"v1\"]\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=fetch_chart>\n<parameter=symbol>\nNVDA\n</parameter>\n</function>\n</tool_call>";
    let xml_tokens = tok.encode_special(xml).unwrap();
    let mut stepper = Qwen4Stepper::new(compiled.matcher.unwrap(), TOKEN_IM_END as u32);
    assert!(stepper.accepts_with_eos(&xml_tokens, Some(TOKEN_IM_END as u32)));

    // Named tool fast-forward emits exact canonical tiktoken tokens (zero greedy divergence).
    let named = compiler
        .compile_tools(
            &tools,
            &ToolChoice::Named("fetch_chart".to_owned()),
            false,
            false,
        )
        .unwrap();
    let mut ff_stepper = Qwen4Stepper::new(named.matcher.unwrap(), TOKEN_IM_END as u32);
    let ff = ff_stepper.compute_ff_tokens();
    // llguidance stops fast-forwarding right before the trailing '\n' because Qwen4's 248K
    // tiktoken vocab includes multi-byte tokens beginning with '\n' that extend into XML_STR_BODY.
    let expected_ff: Vec<u32> = tok
        .encode_special("<tool_call>\n<function=fetch_chart>\n<parameter=symbol>")
        .unwrap()
        .into_iter()
        .map(|t| t as u32)
        .collect();
    assert_eq!(ff, expected_ff);
    let tail_tokens = tok
        .encode_special("\nNVDA\n</parameter>\n</function>\n</tool_call>")
        .unwrap();
    let mut full_ff_seq: Vec<i32> = ff.iter().map(|&t| t as i32).collect();
    full_ff_seq.extend_from_slice(&tail_tokens);
    assert!(ff_stepper.accepts_with_eos(&full_ff_seq, Some(TOKEN_IM_END as u32)));

    // Multi-EOS: <|endoftext|> (248044) also terminates a JSON Schema response cleanly.
    let rf = compiler
        .compile_response_format(&ResponseFormat::JsonObject, false)
        .unwrap();
    let mut rf_stepper = Qwen4Stepper::new(rf.matcher.unwrap(), TOKEN_IM_END as u32);
    let json_tokens = tok
        .encode_ordinary(r#"{"status":"ok","count":42}"#)
        .unwrap();
    assert!(rf_stepper.accepts_with_eos(&json_tokens, Some(TOKEN_ENDOFTEXT as u32)));
}
