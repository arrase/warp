use std::collections::BTreeMap;

use serde_json::{Value, json};
use warp_parsers::ParsedDelta;
use warp_parsers::gemma4::{
    Gemma4ParserConfig, Gemma4StreamParser, TOKEN_CHANNEL_END, TOKEN_CHANNEL_START,
    TOKEN_DOUBLE_NEWLINE, TOKEN_EOS, TOKEN_ESCAPE_QUOTE, TOKEN_NEWLINE, TOKEN_THOUGHT_WORD,
    TOKEN_TOOL_CALL_END, TOKEN_TOOL_CALL_START, TOKEN_TOOL_RESPONSE_START, TOKEN_TRIPLE_NEWLINE,
    TOKEN_TURN_END,
};
use warp_parsers::utf8::Utf8StreamDecoder;

const TXT: i32 = 2000;

#[derive(Debug, Default)]
struct CollectedOutput {
    reasoning: String,
    content: String,
    reasoning_chunks: Vec<String>,
    content_chunks: Vec<String>,
    tool_calls: BTreeMap<u32, (String, String, String)>,
}

fn collect_deltas(deltas: &[ParsedDelta]) -> CollectedOutput {
    let mut out = CollectedOutput::default();
    for delta in deltas {
        match delta {
            ParsedDelta::Reasoning(s) => {
                assert!(!s.is_empty(), "empty Reasoning delta must never be emitted");
                out.reasoning.push_str(s);
                out.reasoning_chunks.push(s.clone());
            }
            ParsedDelta::Content(s) => {
                assert!(!s.is_empty(), "empty Content delta must never be emitted");
                out.content.push_str(s);
                out.content_chunks.push(s.clone());
            }
            ParsedDelta::ToolCallStart { index, id, name } => {
                let prev = out
                    .tool_calls
                    .insert(*index, (id.clone(), name.clone(), String::new()));
                assert!(
                    prev.is_none(),
                    "duplicate ToolCallStart for index {index}: {prev:?}"
                );
            }
            ParsedDelta::ToolCallArgs { index, arguments } => {
                assert!(
                    !arguments.is_empty(),
                    "empty ToolCallArgs delta must never be emitted"
                );
                let entry = out
                    .tool_calls
                    .get_mut(index)
                    .expect("ToolCallArgs arrived before ToolCallStart");
                entry.2.push_str(arguments);
            }
        }
    }
    out
}

fn run_stream(
    cfg: Gemma4ParserConfig,
    tokens: &[(i32, &[u8])],
) -> (Gemma4StreamParser, Vec<ParsedDelta>, CollectedOutput) {
    let mut parser = Gemma4StreamParser::new(cfg);
    let mut deltas = Vec::new();
    for &(id, bytes) in tokens {
        parser.push_token(id, bytes, &mut deltas);
    }
    parser.finish(&mut deltas);
    let collected = collect_deltas(&deltas);
    (parser, deltas, collected)
}

#[test]
fn utf8_decoder_split_multibyte_and_invalid_matches_lossy() {
    let samples: &[&[u8]] = &[
        b"hello world",
        "caf\u{00e9} \u{20ac} \u{4e2d}\u{6587} \u{1f680}\u{1f600}".as_bytes(),
        &[0xF0, 0x9F, 0x98, 0x80, b'!', 0xC3, 0xA9],
        &[0xE2, 0x82, b'A', b'B'],
        &[0xF0, 0x9F, b'x'],
        &[0xF0, 0x80, b'a'],
        &[0x80, 0xFF, 0xC3, 0x28, 0xE2, 0x28, 0xA1],
        &[b'o', b'k', 0xF0, 0x9F, 0x98],
    ];

    for sample in samples {
        let expected = String::from_utf8_lossy(sample).into_owned();
        for chunk_size in [1usize, 2, 3, 5] {
            let mut dec = Utf8StreamDecoder::new();
            let mut actual = String::new();
            for chunk in sample.chunks(chunk_size) {
                dec.push_bytes(chunk, &mut actual);
            }
            dec.finish(&mut actual);
            assert_eq!(
                actual, expected,
                "mismatch for sample {sample:?} chunk_size={chunk_size}"
            );
        }
    }

    // Verify invalid byte emits U+FFFD immediately without waiting for finish().
    let mut dec = Utf8StreamDecoder::new();
    let mut out = String::new();
    dec.push_bytes(&[0xFF], &mut out);
    assert_eq!(out, "\u{FFFD}");
    assert!(dec.is_empty());
}

#[test]
fn normal_thinking_and_answer() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };
    let mut parser = Gemma4StreamParser::new(cfg);
    let mut deltas = Vec::new();

    assert!(!parser.in_thought());
    parser.push_token(TOKEN_CHANNEL_START, b"<|channel>", &mut deltas);
    parser.push_token(TOKEN_THOUGHT_WORD, b"thought", &mut deltas);
    assert!(!parser.in_thought());
    parser.push_token(TOKEN_NEWLINE, b"\n", &mut deltas);
    assert!(parser.in_thought());
    parser.push_token(TXT, b"2 + 2 = 4.", &mut deltas);
    parser.push_token(TOKEN_CHANNEL_END, b"<channel|>", &mut deltas);
    assert!(!parser.in_thought());
    parser.push_token(TXT, b"Four.", &mut deltas);
    parser.push_token(TOKEN_TURN_END, b"<turn|>", &mut deltas);
    parser.finish(&mut deltas);

    let out = collect_deltas(&deltas);
    assert_eq!(out.reasoning, "2 + 2 = 4.");
    assert_eq!(out.content, "Four.");
    assert_eq!(parser.completed_tool_calls(), 0);
    assert!(!parser.has_incomplete_tool_call());
}

#[test]
fn double_and_triple_newline_after_thought() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: false,
    };

    let (_, _, out2) = run_stream(
        cfg,
        &[
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TOKEN_THOUGHT_WORD, b"thought"),
            (TOKEN_DOUBLE_NEWLINE, b"\n\n"),
            (TXT, b"Step 1"),
            (TOKEN_CHANNEL_END, b"<channel|>"),
            (TXT, b"Done"),
        ],
    );
    assert_eq!(out2.reasoning, "\nStep 1");
    assert_eq!(out2.content, "Done");

    let (_, _, out3) = run_stream(
        cfg,
        &[
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TOKEN_THOUGHT_WORD, b"thought"),
            (TOKEN_TRIPLE_NEWLINE, b"\n\n\n"),
            (TXT, b"Step 1"),
            (TOKEN_CHANNEL_END, b"<channel|>"),
            (TXT, b"Done"),
        ],
    );
    assert_eq!(out3.reasoning, "\n\nStep 1");
    assert_eq!(out3.content, "Done");
}

#[test]
fn empty_thought_channel_emits_no_empty_reasoning() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: false,
    };

    let (_, deltas_nl, out_nl) = run_stream(
        cfg,
        &[
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TOKEN_THOUGHT_WORD, b"thought"),
            (TOKEN_NEWLINE, b"\n"),
            (TOKEN_CHANNEL_END, b"<channel|>"),
            (TXT, b"Four."),
        ],
    );
    assert_eq!(deltas_nl, vec![ParsedDelta::Content("Four.".to_string())]);
    assert!(out_nl.reasoning_chunks.is_empty());

    let (_, deltas_no_nl, out_no_nl) = run_stream(
        cfg,
        &[
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TOKEN_THOUGHT_WORD, b"thought"),
            (TOKEN_CHANNEL_END, b"<channel|>"),
            (TXT, b"Four."),
        ],
    );
    assert_eq!(
        deltas_no_nl,
        vec![ParsedDelta::Content("Four.".to_string())]
    );
    assert!(out_no_nl.reasoning_chunks.is_empty());
}

#[test]
fn direct_answer_without_thought_and_spontaneous_thought() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: false,
    };

    // Direct answer emits immediately on first token without stalling in reasoning.
    let mut parser = Gemma4StreamParser::new(cfg);
    let mut deltas = Vec::new();
    parser.push_token(TXT, b"Paris", &mut deltas);
    assert_eq!(deltas, vec![ParsedDelta::Content("Paris".to_string())]);
    assert!(!parser.in_thought());

    // Spontaneous thought channel opened mid-answer.
    parser.push_token(TOKEN_CHANNEL_START, b"<|channel>", &mut deltas);
    parser.push_token(TXT, b"tho", &mut deltas);
    parser.push_token(TXT, b"ught", &mut deltas);
    parser.push_token(TOKEN_NEWLINE, b"\n", &mut deltas);
    assert!(parser.in_thought());
    parser.push_token(TXT, b"Double checking.", &mut deltas);
    parser.push_token(TOKEN_CHANNEL_END, b"<channel|>", &mut deltas);
    assert!(!parser.in_thought());
    parser.push_token(TXT, b", France.", &mut deltas);
    parser.finish(&mut deltas);

    let out = collect_deltas(&deltas);
    assert_eq!(out.reasoning, "Double checking.");
    assert_eq!(out.content, "Paris, France.");
}

#[test]
fn non_thought_channel_flushes_literal_as_content() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: false,
    };

    let (parser, _, out) = run_stream(
        cfg,
        &[
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TXT, b"other"),
            (TOKEN_NEWLINE, b"\n"),
            (TXT, b"x"),
        ],
    );
    assert!(!parser.in_thought());
    assert!(out.reasoning.is_empty());
    assert_eq!(out.content, "<|channel>other\nx");

    // 3-token lookahead cap when prefix never reaches "thought\n".
    let (_, _, out_cap) = run_stream(
        cfg,
        &[
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TXT, b"t"),
            (TXT, b"h"),
            (TXT, b"o"),
            (TXT, b"ught\n"),
        ],
    );
    assert!(out_cap.reasoning.is_empty());
    assert_eq!(out_cap.content, "<|channel>thought\n");
}

#[test]
fn prompt_opens_thought_post_tool_continuation() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: true,
        tools_enabled: true,
    };
    let mut parser = Gemma4StreamParser::new(cfg);
    assert!(parser.in_thought());

    let mut deltas = Vec::new();
    parser.push_token(TXT, b"Tool returned 21C.", &mut deltas);
    parser.push_token(TOKEN_CHANNEL_END, b"<channel|>", &mut deltas);
    assert!(!parser.in_thought());
    parser.push_token(TXT, b"It is 21C in Madrid.", &mut deltas);
    parser.push_token(TOKEN_EOS, b"<eos>", &mut deltas);
    parser.finish(&mut deltas);

    let out = collect_deltas(&deltas);
    assert_eq!(out.reasoning, "Tool returned 21C.");
    assert_eq!(out.content, "It is 21C in Madrid.");

    // Immediate 101 on empty post-tool thought emits no empty Reasoning.
    let (_, deltas_empty, _) =
        run_stream(cfg, &[(TOKEN_CHANNEL_END, b"<channel|>"), (TXT, b"Answer")]);
    assert_eq!(
        deltas_empty,
        vec![ParsedDelta::Content("Answer".to_string())]
    );
}

#[test]
fn answer_now_forcing_sequence_into_content_and_tool_call() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    // Forcing sequence -> Content ff_tokens
    let (parser_c, _, out_c) = run_stream(
        cfg,
        &[
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TOKEN_THOUGHT_WORD, b"thought"),
            (TOKEN_NEWLINE, b"\n"),
            (TXT, b"```python\nx = 1"),
            (TXT, b"\n```\n"),
            (TOKEN_CHANNEL_END, b"<channel|>"),
            (TXT, b"Final answer."),
        ],
    );
    assert!(!parser_c.in_thought());
    assert_eq!(out_c.reasoning, "```python\nx = 1\n```\n");
    assert_eq!(out_c.content, "Final answer.");

    // Forcing sequence -> ToolCall ff_tokens
    let (parser_t, _, out_t) = run_stream(
        cfg,
        &[
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TOKEN_THOUGHT_WORD, b"thought"),
            (TOKEN_NEWLINE, b"\n"),
            (TXT, b"```rust\nfn f()"),
            (TXT, b"\n```\n"),
            (TOKEN_CHANNEL_END, b"<channel|>"),
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:lookup{id:7}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
            (TOKEN_TOOL_RESPONSE_START, b"<|tool_response>"),
        ],
    );
    assert!(!parser_t.in_thought());
    assert_eq!(out_t.reasoning, "```rust\nfn f()\n```\n");
    assert!(out_t.content.is_empty());
    assert_eq!(parser_t.completed_tool_calls(), 1);
    assert!(!parser_t.has_incomplete_tool_call());
    let (id, name, args) = &out_t.tool_calls[&0];
    assert_eq!(id, "call_0");
    assert_eq!(name, "lookup");
    assert_eq!(
        serde_json::from_str::<Value>(args).unwrap(),
        json!({"id": 7})
    );
}

#[test]
fn prose_tag_spoofing_emits_as_plain_text() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    // Prose tokens spelling control tags in Answer must never trigger transitions.
    let (parser, _, out) = run_stream(
        cfg,
        &[
            (TXT, b"Use "),
            (TXT, b"<|channel>thought\n"),
            (TXT, b"and "),
            (TXT, b"<channel|>"),
            (TXT, b" or "),
            (TXT, b"<|tool_call>call:evil{}"),
        ],
    );
    assert!(!parser.in_thought());
    assert_eq!(parser.completed_tool_calls(), 0);
    assert!(!parser.has_incomplete_tool_call());
    assert!(out.reasoning.is_empty());
    assert!(out.tool_calls.is_empty());
    assert_eq!(
        out.content,
        "Use <|channel>thought\nand <channel|> or <|tool_call>call:evil{}"
    );

    // Prose token spelling "<channel|>" inside InThought must stay in Reasoning.
    let (parser_t, _, out_t) = run_stream(
        Gemma4ParserConfig {
            prompt_opens_thought: true,
            tools_enabled: true,
        },
        &[
            (TXT, b"The token "),
            (TXT, b"<channel|>"),
            (TXT, b" ends thought."),
            (TOKEN_CHANNEL_END, b"<channel|>"),
            (TXT, b"Done."),
        ],
    );
    assert!(!parser_t.in_thought());
    assert_eq!(out_t.reasoning, "The token <channel|> ends thought.");
    assert_eq!(out_t.content, "Done.");
}

#[test]
fn single_tool_call_with_zero_token_delay_streaming() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };
    let mut parser = Gemma4StreamParser::new(cfg);
    let mut all_deltas = Vec::new();

    parser.push_token(TOKEN_TOOL_CALL_START, b"<|tool_call>", &mut all_deltas);
    parser.push_token(TXT, b"call:", &mut all_deltas);
    parser.push_token(TXT, b"get_weather", &mut all_deltas);
    parser.push_token(TXT, b"{", &mut all_deltas);

    assert_eq!(
        all_deltas,
        vec![
            ParsedDelta::ToolCallStart {
                index: 0,
                id: "call_0".to_string(),
                name: "get_weather".to_string(),
            },
            ParsedDelta::ToolCallArgs {
                index: 0,
                arguments: "{".to_string(),
            },
        ]
    );

    parser.push_token(TXT, b"city:", &mut all_deltas);

    // Verify 0-token delay inside <|"|>...<|"|>
    let mut step = Vec::new();
    parser.push_token(TOKEN_ESCAPE_QUOTE, b"<|\"|>", &mut step);
    assert_eq!(
        step,
        vec![ParsedDelta::ToolCallArgs {
            index: 0,
            arguments: "\"".to_string(),
        }]
    );
    all_deltas.append(&mut step);

    parser.push_token(TXT, b"San ", &mut step);
    assert_eq!(
        step,
        vec![ParsedDelta::ToolCallArgs {
            index: 0,
            arguments: "San ".to_string(),
        }]
    );
    all_deltas.append(&mut step);

    parser.push_token(TXT, b"\"Francisco\"", &mut step);
    assert_eq!(
        step,
        vec![ParsedDelta::ToolCallArgs {
            index: 0,
            arguments: "\\\"Francisco\\\"".to_string(),
        }]
    );
    all_deltas.append(&mut step);

    parser.push_token(TOKEN_ESCAPE_QUOTE, b"<|\"|>", &mut step);
    assert_eq!(
        step,
        vec![ParsedDelta::ToolCallArgs {
            index: 0,
            arguments: "\"".to_string(),
        }]
    );
    all_deltas.append(&mut step);

    parser.push_token(TXT, b"}", &mut all_deltas);
    parser.push_token(TOKEN_TOOL_CALL_END, b"<tool_call|>", &mut all_deltas);
    parser.finish(&mut all_deltas);

    let out = collect_deltas(&all_deltas);
    assert_eq!(parser.completed_tool_calls(), 1);
    assert!(!parser.has_incomplete_tool_call());
    let (_, name, args) = &out.tool_calls[&0];
    assert_eq!(name, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(args).unwrap(),
        json!({"city": "San \"Francisco\""})
    );
}

#[test]
fn empty_brace_no_brace_and_missing_end_tool_calls() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    // Empty object call:ping{}
    let (p1, _, out1) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:ping{"),
            (TXT, b"}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );
    assert_eq!(p1.completed_tool_calls(), 1);
    assert!(!p1.has_incomplete_tool_call());
    assert_eq!(out1.tool_calls[&0].1, "ping");
    assert_eq!(
        serde_json::from_str::<Value>(&out1.tool_calls[&0].2).unwrap(),
        json!({})
    );

    // No-brace call <|tool_call>call:ping<tool_call|>
    let (p2, _, out2) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:ping"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );
    assert_eq!(p2.completed_tool_calls(), 1);
    assert!(!p2.has_incomplete_tool_call());
    assert_eq!(out2.tool_calls[&0].1, "ping");
    assert_eq!(
        serde_json::from_str::<Value>(&out2.tool_calls[&0].2).unwrap(),
        json!({})
    );

    // Missing trailing <tool_call|> at EOS: <|tool_call>call:f{a:1}
    let (p3, _, out3) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:f{a:1}"),
            (TOKEN_EOS, b"<eos>"),
        ],
    );
    assert_eq!(p3.completed_tool_calls(), 1);
    assert!(!p3.has_incomplete_tool_call());
    assert_eq!(out3.tool_calls[&0].1, "f");
    assert_eq!(
        serde_json::from_str::<Value>(&out3.tool_calls[&0].2).unwrap(),
        json!({"a": 1})
    );
}

#[test]
fn parallel_back_to_back_tool_calls_same_function() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    let (parser, _, out) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:get_weather{city:"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"Madrid"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:get_weather{city:"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"Tokyo"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );

    assert_eq!(parser.completed_tool_calls(), 2);
    assert!(!parser.has_incomplete_tool_call());
    assert_eq!(out.tool_calls.len(), 2);

    let (id0, name0, args0) = &out.tool_calls[&0];
    let (id1, name1, args1) = &out.tool_calls[&1];
    assert_eq!(id0, "call_0");
    assert_eq!(id1, "call_1");
    assert_ne!(id0, id1);
    assert_eq!(name0, "get_weather");
    assert_eq!(name1, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(args0).unwrap(),
        json!({"city": "Madrid"})
    );
    assert_eq!(
        serde_json::from_str::<Value>(args1).unwrap(),
        json!({"city": "Tokyo"})
    );
}

#[test]
fn escaped_keys_out_of_order_and_whitespace() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    let (parser, _, out) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:query{ "),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"a b"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b" : 1 , z_key : "),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"first"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b" , "),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"a\"b\\c"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b" : false , a_key : null }"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );

    assert_eq!(parser.completed_tool_calls(), 1);
    assert!(!parser.has_incomplete_tool_call());
    let parsed: Value = serde_json::from_str(&out.tool_calls[&0].2).unwrap();
    assert_eq!(
        parsed,
        json!({
            "a b": 1,
            "z_key": "first",
            "a\"b\\c": false,
            "a_key": null,
        })
    );
}

#[test]
fn raw_string_escapes_special_chars_and_control_bytes() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };
    let raw_payload = b"quote\" back\\ nl\n cr\r tab\t bs\x08 ff\x0c nul\x00 us\x1f comma, brace} tag<|tool_call>";

    let (parser, _, out) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:write{body:"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, raw_payload),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );

    assert_eq!(parser.completed_tool_calls(), 1);
    assert!(!parser.has_incomplete_tool_call());
    let parsed: Value = serde_json::from_str(&out.tool_calls[&0].2).unwrap();
    assert_eq!(
        parsed,
        json!({
            "body": "quote\" back\\ nl\n cr\r tab\t bs\x08 ff\x0c nul\x00 us\x1f comma, brace} tag<|tool_call>"
        })
    );
}

#[test]
fn split_multibyte_utf8_in_reasoning_content_and_tool_args() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };
    let rocket = "\u{1f680}".as_bytes(); // 4 bytes: F0 9F 9A 80
    let e_acute = "\u{00e9}".as_bytes(); // 2 bytes: C3 A9

    let mut tokens: Vec<(i32, &[u8])> = vec![
        (TOKEN_CHANNEL_START, b"<|channel>"),
        (TOKEN_THOUGHT_WORD, b"thought"),
        (TOKEN_NEWLINE, b"\n"),
        (TXT, b"think "),
    ];
    for i in 0..rocket.len() {
        tokens.push((TXT, &rocket[i..i + 1]));
    }
    tokens.push((TOKEN_CHANNEL_END, b"<channel|>"));
    tokens.push((TXT, b"caf"));
    for i in 0..e_acute.len() {
        tokens.push((TXT, &e_acute[i..i + 1]));
    }
    tokens.push((TOKEN_TOOL_CALL_START, b"<|tool_call>"));
    tokens.push((TXT, b"call:emit{msg:"));
    tokens.push((TOKEN_ESCAPE_QUOTE, b"<|\"|>"));
    for i in 0..rocket.len() {
        tokens.push((TXT, &rocket[i..i + 1]));
    }
    tokens.push((TXT, b"-"));
    for i in 0..e_acute.len() {
        tokens.push((TXT, &e_acute[i..i + 1]));
    }
    tokens.push((TOKEN_ESCAPE_QUOTE, b"<|\"|>"));
    tokens.push((TXT, b"}"));
    tokens.push((TOKEN_TOOL_CALL_END, b"<tool_call|>"));

    let (parser, _, out) = run_stream(cfg, &tokens);
    assert_eq!(out.reasoning, "think \u{1f680}");
    assert_eq!(out.content, "caf\u{00e9}");
    assert_eq!(parser.completed_tool_calls(), 1);
    assert!(!parser.has_incomplete_tool_call());
    assert_eq!(
        serde_json::from_str::<Value>(&out.tool_calls[&0].2).unwrap(),
        json!({"msg": "\u{1f680}-\u{00e9}"})
    );
}

#[test]
fn nested_objects_arrays_primitives_and_scientific_numbers() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    let (parser, _, out) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:complex{obj:{empty:{},arr:[tr"),
            (TXT, b"ue,fal"),
            (TXT, b"se,nu"),
            (TXT, b"ll,0,-42,3.2"),
            (TXT, b"5,-2.5e"),
            (TXT, b"-3,1E+10,[],{k:"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"v"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"}]}}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );

    assert_eq!(parser.completed_tool_calls(), 1);
    assert!(!parser.has_incomplete_tool_call());
    let parsed: Value = serde_json::from_str(&out.tool_calls[&0].2).unwrap();
    assert_eq!(
        parsed,
        json!({
            "obj": {
                "empty": {},
                "arr": [true, false, null, 0, -42, 3.25, -2.5e-3, 1e10, [], {"k": "v"}]
            }
        })
    );
}

#[test]
fn unconstrained_standard_json_string_fallback() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };
    let emoji = "\u{1f600}".as_bytes(); // F0 9F 98 80

    let (parser, _, out) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:search{\"q\":\"hello \\\"world\\\" \\"),
            (TXT, b"n\\\\ "),
            (TXT, &emoji[0..2]),
            (TXT, &emoji[2..4]),
            (TXT, b"\",\"n\":2}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );

    assert_eq!(parser.completed_tool_calls(), 1);
    assert!(!parser.has_incomplete_tool_call());
    let parsed: Value = serde_json::from_str(&out.tool_calls[&0].2).unwrap();
    assert_eq!(
        parsed,
        json!({
            "q": "hello \"world\" \n\\ \u{1f600}",
            "n": 2
        })
    );
}

#[test]
fn tools_disabled_passes_tool_tokens_through_as_content() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: false,
    };

    let (parser, _, out) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:f{a:"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"hi"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );

    assert_eq!(parser.completed_tool_calls(), 0);
    assert!(!parser.has_incomplete_tool_call());
    assert!(out.tool_calls.is_empty());
    assert_eq!(
        out.content,
        "<|tool_call>call:f{a:<|\"|>hi<|\"|>}<tool_call|>"
    );
}

#[test]
fn non_call_tool_header_and_empty_function_name() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    // Non-call prefix flushes literal <|tool_call> + buffered bytes as Content.
    let (p1, _, out1) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"other"),
            (TXT, b" text"),
        ],
    );
    assert_eq!(p1.completed_tool_calls(), 0);
    assert!(!p1.has_incomplete_tool_call());
    assert!(out1.tool_calls.is_empty());
    assert_eq!(out1.content, "<|tool_call>other text");

    // Empty function name call:{a:1} discarded cleanly without ToolCallStart.
    let (p2, _, out2) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:{a:1}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
            (TXT, b"after"),
        ],
    );
    assert_eq!(p2.completed_tool_calls(), 0);
    assert!(!p2.has_incomplete_tool_call());
    assert!(out2.tool_calls.is_empty());
    assert_eq!(out2.content, "after");

    // Empty function name call: followed by <tool_call|> discarded cleanly.
    let (p3, _, out3) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
            (TXT, b"ok"),
        ],
    );
    assert_eq!(p3.completed_tool_calls(), 0);
    assert!(!p3.has_incomplete_tool_call());
    assert!(out3.tool_calls.is_empty());
    assert_eq!(out3.content, "ok");
}

#[test]
fn truncated_and_malformed_tool_calls_never_count_as_completed() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    // Truncated mid-primitive on finish() — partial "tru" must not be emitted.
    let (p1, _, out1) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:f{a:tru"),
        ],
    );
    assert_eq!(p1.completed_tool_calls(), 0);
    assert!(p1.has_incomplete_tool_call());
    assert_eq!(out1.tool_calls[&0].2, "{\"a\":");

    // Truncated mid-<|"|> string on finish().
    let (p2, _, _) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:f{a:"),
            (TOKEN_ESCAPE_QUOTE, b"<|\"|>"),
            (TXT, b"unclosed"),
        ],
    );
    assert_eq!(p2.completed_tool_calls(), 0);
    assert!(p2.has_incomplete_tool_call());

    // Truncated mid-ToolHeader on finish().
    let (p3, _, out3) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:get_wea"),
        ],
    );
    assert_eq!(p3.completed_tool_calls(), 0);
    assert!(p3.has_incomplete_tool_call());
    assert!(out3.tool_calls.is_empty());

    // Premature <tool_call|> before closing brace.
    let (p4, _, _) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:f{a:1"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );
    assert_eq!(p4.completed_tool_calls(), 0);
    assert!(p4.has_incomplete_tool_call());

    // Malformed primitive ("tru" followed by "}").
    let (p5, _, _) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:f{a:tru}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );
    assert_eq!(p5.completed_tool_calls(), 0);
    assert!(p5.has_incomplete_tool_call());
}

#[test]
fn max_nesting_depth_64_accepted_and_65_rejected() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    let build_nested = |depth: usize| -> String {
        let mut s = String::from("call:deep{");
        for _ in 1..depth {
            s.push_str("a:{");
        }
        s.push_str("v:1");
        for _ in 0..depth {
            s.push('}');
        }
        s
    };

    let nested_64 = build_nested(64);
    let (p64, _, out64) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, nested_64.as_bytes()),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );
    assert_eq!(p64.completed_tool_calls(), 1);
    assert!(!p64.has_incomplete_tool_call());
    assert!(serde_json::from_str::<Value>(&out64.tool_calls[&0].2).is_ok());

    let nested_65 = build_nested(65);
    let (p65, _, _) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, nested_65.as_bytes()),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );
    assert_eq!(p65.completed_tool_calls(), 0);
    assert!(p65.has_incomplete_tool_call());
}

#[test]
fn stop_tokens_swallowed_in_all_states() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    let (parser, _, out) = run_stream(
        cfg,
        &[
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TOKEN_THOUGHT_WORD, b"thought"),
            (TOKEN_NEWLINE, b"\n"),
            (TXT, b"thinking"),
            (TOKEN_EOS, b"<eos>"),
            (TOKEN_CHANNEL_END, b"<channel|>"),
            (TXT, b"hello"),
            (TOKEN_TOOL_RESPONSE_START, b"<|tool_response>"),
            (TOKEN_TURN_END, b"<turn|>"),
        ],
    );
    assert_eq!(out.reasoning, "thinking");
    assert_eq!(out.content, "hello");
    assert_eq!(parser.completed_tool_calls(), 0);
    assert!(!parser.has_incomplete_tool_call());
}

#[test]
fn unconstrained_json_string_invalid_and_split_unicode_escapes_emit_valid_json() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    // Windows path "C:\users\alice", short \u before quote/non-hex/newline/UTF-8,
    // valid split \u0041, and \u inside a JSON key must all parse as valid RFC 8259 JSON.
    let (parser, _, out) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:open{\"C:\\users\":\"C:\\users\\alice\","),
            (TXT, b"\"short\":\"\\u12\","),
            (TXT, b"\"badhex\":\"\\u12"),
            (TXT, b"3g\","),
            (TXT, b"\"nl\":\"\\u12\\n\","),
            (TXT, b"\"utf8\":\"\\u12\xC3\xA9\","),
            (TXT, b"\"valid\":\"\\u00"),
            (TXT, b"41\"}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );

    assert_eq!(parser.completed_tool_calls(), 1);
    assert!(!parser.has_incomplete_tool_call());
    let parsed: Value = serde_json::from_str(&out.tool_calls[&0].2)
        .expect("emitted tool call arguments must be valid RFC 8259 JSON");
    assert_eq!(
        parsed,
        json!({
            "C:\\users": "C:\\users\\alice",
            "short": "\\u12",
            "badhex": "\\u123g",
            "nl": "\\u12\n",
            "utf8": "\\u12\u{00e9}",
            "valid": "A"
        })
    );

    // EOF mid-\u12 flushes literal \\u12 and marks incomplete.
    let (p_eof, _, out_eof) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:f{\"p\":\"\\u12"),
        ],
    );
    assert_eq!(p_eof.completed_tool_calls(), 0);
    assert!(p_eof.has_incomplete_tool_call());
    assert_eq!(out_eof.tool_calls[&0].2, "{\"p\":\"\\\\u12");
}

#[test]
fn truncated_channel_header_suppresses_control_tag_leak() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: false,
    };

    // max_tokens=1 right after token 100 (<|channel>) must emit nothing on finish().
    let (_, deltas_empty, out_empty) = run_stream(cfg, &[(TOKEN_CHANNEL_START, b"<|channel>")]);
    assert!(deltas_empty.is_empty());
    assert!(out_empty.content.is_empty());
    assert!(out_empty.reasoning.is_empty());

    // Partial prefix "<|channel>tho" truncated at EOF must also emit nothing.
    let (_, deltas_prefix, out_prefix) =
        run_stream(cfg, &[(TOKEN_CHANNEL_START, b"<|channel>"), (TXT, b"tho")]);
    assert!(deltas_prefix.is_empty());
    assert!(out_prefix.content.is_empty());

    // Empty <|channel><channel|> must not leak "<|channel>" into content.
    let (_, deltas_closed, out_closed) = run_stream(
        cfg,
        &[
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TOKEN_CHANNEL_END, b"<channel|>"),
            (TXT, b"Answer"),
        ],
    );
    assert_eq!(
        deltas_closed,
        vec![ParsedDelta::Content("Answer".to_string())]
    );
    assert_eq!(out_closed.content, "Answer");
    assert!(out_closed.reasoning.is_empty());
}

#[test]
fn repeated_control_start_flushes_dangling_utf8_across_states() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    // Repeated <|tool_call> after dangling UTF-8 bytes in ToolHeader must flush U+FFFD
    // immediately so it never bleeds into a subsequent thought channel or answer.
    let (parser, _, out) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:foo\xF0\x9F"),
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:ok{a:1}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TOKEN_THOUGHT_WORD, b"thought"),
            (TOKEN_NEWLINE, b"\n"),
            (TXT, b"clean"),
            (TOKEN_CHANNEL_END, b"<channel|>"),
            (TXT, b"done"),
        ],
    );
    assert_eq!(parser.completed_tool_calls(), 1);
    assert!(!parser.has_incomplete_tool_call());
    assert_eq!(out.content, "<|tool_call>call:foo\u{FFFD}done");
    assert_eq!(out.reasoning, "clean");
    assert_eq!(
        serde_json::from_str::<Value>(&out.tool_calls[&0].2).unwrap(),
        json!({"a": 1})
    );

    // Repeated <|channel> flushes fallback cleanly and enters thought on the second tag.
    let (_, _, out_ch) = run_stream(
        cfg,
        &[
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TXT, b"tho"),
            (TOKEN_CHANNEL_START, b"<|channel>"),
            (TOKEN_THOUGHT_WORD, b"thought"),
            (TOKEN_NEWLINE, b"\n"),
            (TXT, b"ok"),
            (TOKEN_CHANNEL_END, b"<channel|>"),
        ],
    );
    assert_eq!(out_ch.content, "<|channel>tho");
    assert_eq!(out_ch.reasoning, "ok");
}

#[test]
fn tool_header_rejects_overlong_and_invalid_function_names() {
    let cfg = Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    };

    // Exact 256-byte header ("call:" + 251 'a's) succeeds.
    let max_name = "a".repeat(251);
    let max_header = format!("call:{max_name}{{}}");
    let (p_ok, _, out_ok) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, max_header.as_bytes()),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
        ],
    );
    assert_eq!(p_ok.completed_tool_calls(), 1);
    assert!(!p_ok.has_incomplete_tool_call());
    assert_eq!(out_ok.tool_calls[&0].1, max_name);

    // Overlong header (> 256 bytes without '{') transitions to ToolDiscard without unbounded buffering.
    let overlong_chunk = "x".repeat(64);
    let (p_long, _, out_long) = run_stream(
        cfg,
        &[
            (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
            (TXT, b"call:"),
            (TXT, overlong_chunk.as_bytes()),
            (TXT, overlong_chunk.as_bytes()),
            (TXT, overlong_chunk.as_bytes()),
            (TXT, overlong_chunk.as_bytes()),
            (TXT, b"more prose{}"),
            (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
            (TXT, b"recovered"),
        ],
    );
    assert_eq!(p_long.completed_tool_calls(), 0);
    assert!(p_long.has_incomplete_tool_call());
    assert!(out_long.tool_calls.is_empty());
    assert_eq!(out_long.content, "recovered");

    // Multi-line and invalid-byte function names transition cleanly to ToolDiscard.
    for bad_header in [
        b"call:foo\nbar{}".as_slice(),
        b"call:foo\rbar{}",
        b"call:foo}bar{}",
        b"call:foo[bar{}",
        b"call:foo]bar{}",
        b"call:foo,bar{}",
        b"call:foo\"bar{}",
        b"call:foo\x00bar{}",
        b"call:foo\x7fbar{}",
    ] {
        let (p_bad, _, out_bad) = run_stream(
            cfg,
            &[
                (TOKEN_TOOL_CALL_START, b"<|tool_call>"),
                (TXT, bad_header),
                (TOKEN_TOOL_CALL_END, b"<tool_call|>"),
                (TXT, b"after"),
            ],
        );
        assert_eq!(p_bad.completed_tool_calls(), 0, "bad_header={bad_header:?}");
        assert!(
            p_bad.has_incomplete_tool_call(),
            "bad_header={bad_header:?}"
        );
        assert!(out_bad.tool_calls.is_empty(), "bad_header={bad_header:?}");
        assert_eq!(out_bad.content, "after", "bad_header={bad_header:?}");
    }
}

#[test]
fn was_control_or_framing_classifies_framing_vs_output_tokens() {
    let mut parser = Gemma4StreamParser::new(Gemma4ParserConfig {
        prompt_opens_thought: false,
        tools_enabled: true,
    });
    let mut deltas = Vec::new();

    let steps: &[(i32, &[u8], bool)] = &[
        (TOKEN_CHANNEL_START, b"<|channel>", true),
        (TOKEN_THOUGHT_WORD, b"thought", true),
        (TOKEN_NEWLINE, b"\n", true),
        (TXT, b"reasoning", false),
        (TOKEN_CHANNEL_END, b"<channel|>", true),
        (TXT, b"answer", false),
        (TOKEN_TOOL_CALL_START, b"<|tool_call>", true),
        (TXT, b"call:f{a:", false),
        (TOKEN_ESCAPE_QUOTE, b"<|\"|>", true),
        (TXT, b"v", false),
        (TOKEN_ESCAPE_QUOTE, b"<|\"|>", true),
        (TXT, b"}", false),
        (TOKEN_TOOL_CALL_END, b"<tool_call|>", true),
        (TOKEN_TURN_END, b"<turn|>", true),
    ];

    for &(id, bytes, expect_framing) in steps {
        deltas.clear();
        parser.push_token(id, bytes, &mut deltas);
        assert_eq!(
            parser.was_control_or_framing(),
            expect_framing,
            "token id={id} bytes={:?}",
            String::from_utf8_lossy(bytes)
        );
    }
}
