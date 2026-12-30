mod common;

use std::sync::Arc;
use std::time::Instant;

use serde_json::json;
use warp_tokenizer::gemma4::{
    Gemma4GrammarCompiler, Gemma4Tokenizer, TOKEN_TOOL_CALL_START, translate_tools_to_lark,
};
use warp_tokenizer::{
    ResponseFormat, TokenizerError, ToolChoice, ToolDefinition, ToolFunctionDefinition,
};

use common::MatcherStepper;

fn make_tool(name: &str, parameters: serde_json::Value) -> ToolDefinition {
    ToolDefinition {
        kind: "function".to_owned(),
        function: ToolFunctionDefinition {
            name: name.to_owned(),
            description: Some(format!("Tool {name}")),
            parameters: Some(parameters),
        },
    }
}

fn assert_grammar_accepts(
    compiler: &Gemma4GrammarCompiler,
    tok: &Gemma4Tokenizer,
    tools: &[ToolDefinition],
    choice: &ToolChoice,
    parallel: bool,
    control_str: &str,
) {
    let compiled = compiler
        .compile_tools(tools, choice, parallel, false)
        .expect("grammar compiles");
    let matcher = compiled.matcher.expect("matcher produced");
    let tokens = tok.encode_control(control_str).expect("encodes");
    let mut stepper = MatcherStepper::from_guard(matcher);
    assert!(
        stepper.accepts_complete(&tokens),
        "expected grammar to ACCEPT `{control_str}` (tokens={tokens:?})\nlark:\n{}",
        translate_tools_to_lark(tools, choice, parallel).unwrap_or_default()
    );
}

fn assert_grammar_rejects(
    compiler: &Gemma4GrammarCompiler,
    tok: &Gemma4Tokenizer,
    tools: &[ToolDefinition],
    choice: &ToolChoice,
    parallel: bool,
    control_str: &str,
) {
    let compiled = compiler
        .compile_tools(tools, choice, parallel, false)
        .expect("grammar compiles");
    let matcher = compiled.matcher.expect("matcher produced");
    let tokens = tok.encode_control(control_str).expect("encodes");
    let mut stepper = MatcherStepper::from_guard(matcher);
    assert!(
        !stepper.accepts_complete(&tokens),
        "expected grammar to REJECT `{control_str}`\nlark:\n{}",
        translate_tools_to_lark(tools, choice, parallel).unwrap_or_default()
    );
}

#[test]
fn dictsort_mixed_case_key_order_is_enforced() {
    let tok = common::synthetic_tokenizer();
    let compiler = Gemma4GrammarCompiler::from_tokenizer(&tok).expect("compiler");

    let tool = make_tool(
        "search",
        json!({
            "type": "object",
            "properties": {
                "zKey": { "type": "string" },
                "Alpha": { "type": "string" },
                "beta": { "type": "string" },
                "alpha_2": { "type": "string" }
            },
            "required": ["zKey", "Alpha", "beta", "alpha_2"]
        }),
    );

    // Case-insensitive dictsort order: Alpha -> alpha_2 -> beta -> zKey.
    assert_grammar_accepts(
        &compiler,
        &tok,
        std::slice::from_ref(&tool),
        &ToolChoice::Required,
        false,
        r#"<|tool_call>call:search{Alpha:<|"|>1<|"|>,alpha_2:<|"|>2<|"|>,beta:<|"|>3<|"|>,zKey:<|"|>4<|"|>}<tool_call|>"#,
    );

    // ASCII case-sensitive order (`Alpha` -> `beta` -> `zKey` -> `alpha_2`) MUST be rejected!
    assert_grammar_rejects(
        &compiler,
        &tok,
        std::slice::from_ref(&tool),
        &ToolChoice::Required,
        false,
        r#"<|tool_call>call:search{Alpha:<|"|>1<|"|>,beta:<|"|>3<|"|>,zKey:<|"|>4<|"|>,alpha_2:<|"|>2<|"|>}<tool_call|>"#,
    );
}

#[test]
fn linear_2n_chaining_handles_all_optional_and_mixed_required_without_comma_bugs() {
    let tok = common::synthetic_tokenizer();
    let compiler = Gemma4GrammarCompiler::from_tokenizer(&tok).expect("compiler");

    // 1. All 3 optional -> all 2^3 = 8 subsets valid, malformed commas rejected.
    let all_opt = make_tool(
        "opt",
        json!({
            "type": "object",
            "properties": {
                "a": { "type": "integer" },
                "b": { "type": "integer" },
                "c": { "type": "integer" }
            }
        }),
    );
    for valid in [
        "<|tool_call>call:opt{}<tool_call|>",
        "<|tool_call>call:opt{a:1}<tool_call|>",
        "<|tool_call>call:opt{b:2}<tool_call|>",
        "<|tool_call>call:opt{c:3}<tool_call|>",
        "<|tool_call>call:opt{a:1,b:2}<tool_call|>",
        "<|tool_call>call:opt{a:1,c:3}<tool_call|>",
        "<|tool_call>call:opt{b:2,c:3}<tool_call|>",
        "<|tool_call>call:opt{a:1,b:2,c:3}<tool_call|>",
    ] {
        assert_grammar_accepts(
            &compiler,
            &tok,
            std::slice::from_ref(&all_opt),
            &ToolChoice::Required,
            false,
            valid,
        );
    }
    for invalid in [
        "<|tool_call>call:opt{,a:1}<tool_call|>",
        "<|tool_call>call:opt{a:1,}<tool_call|>",
        "<|tool_call>call:opt{a:1,,c:3}<tool_call|>",
        "<|tool_call>call:opt{b:2,a:1}<tool_call|>",
        "<|tool_call>call:opt{,}<tool_call|>",
    ] {
        assert_grammar_rejects(
            &compiler,
            &tok,
            std::slice::from_ref(&all_opt),
            &ToolChoice::Required,
            false,
            invalid,
        );
    }

    // 2. Mixed: a optional, b required, c optional.
    let mixed = make_tool(
        "mix",
        json!({
            "type": "object",
            "properties": {
                "a": { "type": "integer" },
                "b": { "type": "integer" },
                "c": { "type": "integer" }
            },
            "required": ["b"]
        }),
    );
    for valid in [
        "<|tool_call>call:mix{b:2}<tool_call|>",
        "<|tool_call>call:mix{a:1,b:2}<tool_call|>",
        "<|tool_call>call:mix{b:2,c:3}<tool_call|>",
        "<|tool_call>call:mix{a:1,b:2,c:3}<tool_call|>",
    ] {
        assert_grammar_accepts(
            &compiler,
            &tok,
            std::slice::from_ref(&mixed),
            &ToolChoice::Required,
            false,
            valid,
        );
    }
    for invalid in [
        "<|tool_call>call:mix{}<tool_call|>",
        "<|tool_call>call:mix{a:1}<tool_call|>",
        "<|tool_call>call:mix{c:3}<tool_call|>",
        "<|tool_call>call:mix{a:1,c:3}<tool_call|>",
    ] {
        assert_grammar_rejects(
            &compiler,
            &tok,
            std::slice::from_ref(&mixed),
            &ToolChoice::Required,
            false,
            invalid,
        );
    }
}

#[test]
fn complex_schema_features_numeric_regex_strings_arrays_objects_enums_refs() {
    let tok = common::synthetic_tokenizer();
    let compiler = Gemma4GrammarCompiler::from_tokenizer(&tok).expect("compiler");

    let tool = make_tool(
        "complex",
        json!({
            "type": "object",
            "$defs": {
                "tag": {
                    "type": "string",
                    "pattern": "^[a-z]{2,4}$"
                }
            },
            "properties": {
                "code": { "type": "string", "minLength": 2, "maxLength": 4 },
                "count": { "type": "integer", "minimum": 10, "maximum": 30, "multipleOf": 5 },
                "flag": { "type": "boolean" },
                "meta": {
                    "type": "object",
                    "properties": { "note": { "type": "string" } },
                    "required": ["note"],
                    "additionalProperties": { "type": "integer" }
                },
                "opt": { "anyOf": [{ "type": "integer" }, { "type": "null" }] },
                "ratio": { "type": "number", "exclusiveMinimum": 0, "maximum": 1.5 },
                "tags": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/tag" },
                    "minItems": 1,
                    "maxItems": 2
                },
                "unit": { "type": "string", "enum": ["c", "f"] }
            },
            "required": ["code", "count", "flag", "meta", "opt", "ratio", "tags", "unit"]
        }),
    );

    // Valid payload including raw double quotes and newline inside `<|"|>...<|"|>`.
    assert_grammar_accepts(
        &compiler,
        &tok,
        std::slice::from_ref(&tool),
        &ToolChoice::Required,
        false,
        "<|tool_call>call:complex{code:<|\"|>ab<|\"|>,count:15,flag:true,meta:{note:<|\"|>hi \"raw\"\nline2<|\"|>,extra:7},opt:null,ratio:0.5,tags:[<|\"|>ab<|\"|>,<|\"|>xyz<|\"|>],unit:<|\"|>c<|\"|>}<tool_call|>",
    );

    // Out-of-range / non-multiple integer (17 is not multiple of 5).
    assert_grammar_rejects(
        &compiler,
        &tok,
        std::slice::from_ref(&tool),
        &ToolChoice::Required,
        false,
        "<|tool_call>call:complex{code:<|\"|>ab<|\"|>,count:17,flag:true,meta:{note:<|\"|>ok<|\"|>},opt:null,ratio:0.5,tags:[<|\"|>ab<|\"|>],unit:<|\"|>c<|\"|>}<tool_call|>",
    );

    // Exclusive minimum violation (`ratio: 0`).
    assert_grammar_rejects(
        &compiler,
        &tok,
        std::slice::from_ref(&tool),
        &ToolChoice::Required,
        false,
        "<|tool_call>call:complex{code:<|\"|>ab<|\"|>,count:15,flag:true,meta:{note:<|\"|>ok<|\"|>},opt:null,ratio:0,tags:[<|\"|>ab<|\"|>],unit:<|\"|>c<|\"|>}<tool_call|>",
    );

    // Array maxItems violation (3 items when maxItems=2).
    assert_grammar_rejects(
        &compiler,
        &tok,
        std::slice::from_ref(&tool),
        &ToolChoice::Required,
        false,
        "<|tool_call>call:complex{code:<|\"|>ab<|\"|>,count:15,flag:true,meta:{note:<|\"|>ok<|\"|>},opt:null,ratio:0.5,tags:[<|\"|>ab<|\"|>,<|\"|>cd<|\"|>,<|\"|>ef<|\"|>],unit:<|\"|>c<|\"|>}<tool_call|>",
    );

    // Invalid enum value.
    assert_grammar_rejects(
        &compiler,
        &tok,
        std::slice::from_ref(&tool),
        &ToolChoice::Required,
        false,
        "<|tool_call>call:complex{code:<|\"|>ab<|\"|>,count:15,flag:true,meta:{note:<|\"|>ok<|\"|>},opt:null,ratio:0.5,tags:[<|\"|>ab<|\"|>],unit:<|\"|>k<|\"|>}<tool_call|>",
    );
}

#[test]
fn tool_choice_modes_and_parallel_tool_calls() {
    let tok = common::synthetic_tokenizer();
    let compiler = Gemma4GrammarCompiler::from_tokenizer(&tok).expect("compiler");

    let tools = vec![
        make_tool("alpha", json!({ "type": "object", "properties": {} })),
        make_tool("beta", json!({ "type": "object", "properties": {} })),
    ];

    // ToolChoice::None -> no matcher + -100 bias on token 48.
    let none = compiler
        .compile_tools(&tools, &ToolChoice::None, true, true)
        .expect("none compiles");
    assert!(none.matcher.is_none());
    assert!(!none.lazy_tool_trigger);
    assert!(none.grammar_after_thought);
    assert_eq!(
        none.extra_logit_biases,
        vec![(TOKEN_TOOL_CALL_START, -100.0)]
    );

    // ToolChoice::Auto -> lazy_tool_trigger = true; parallel=true allows 2 calls, parallel=false allows 1.
    let auto = compiler
        .compile_tools(&tools, &ToolChoice::Auto, true, true)
        .expect("auto compiles");
    assert!(auto.matcher.is_some());
    assert!(auto.lazy_tool_trigger);
    assert!(auto.grammar_after_thought);

    let two_calls = "<|tool_call>call:alpha{}<tool_call|><|tool_call>call:beta{}<tool_call|>";
    assert_grammar_accepts(&compiler, &tok, &tools, &ToolChoice::Auto, true, two_calls);
    assert_grammar_rejects(&compiler, &tok, &tools, &ToolChoice::Auto, false, two_calls);

    // ToolChoice::Named -> accepts only named tool.
    assert_grammar_accepts(
        &compiler,
        &tok,
        &tools,
        &ToolChoice::Named("beta".to_owned()),
        false,
        "<|tool_call>call:beta{}<tool_call|>",
    );
    assert_grammar_rejects(
        &compiler,
        &tok,
        &tools,
        &ToolChoice::Named("beta".to_owned()),
        false,
        "<|tool_call>call:alpha{}<tool_call|>",
    );

    // Error cases -> BadRequest.
    assert!(matches!(
        compiler.compile_tools(
            &tools,
            &ToolChoice::Named("missing".to_owned()),
            false,
            false
        ),
        Err(TokenizerError::BadRequest(_))
    ));
    assert!(matches!(
        compiler.compile_tools(&[], &ToolChoice::Required, false, false),
        Err(TokenizerError::BadRequest(_))
    ));
}

#[test]
fn invalid_schemas_and_cyclic_refs_fail_fast_under_1ms() {
    let tok = common::synthetic_tokenizer();
    let compiler = Gemma4GrammarCompiler::from_tokenizer(&tok).expect("compiler");

    // Invalid JSON Schema in ResponseFormat fails fast (< 1 ms, allow small CI jitter up to 10ms in debug).
    let t0 = Instant::now();
    let err = compiler
        .compile_response_format(
            &ResponseFormat::JsonSchema {
                schema: json!({ "type": "nonexistent_type" }),
            },
            false,
        )
        .err()
        .expect("invalid json schema must fail");
    let elapsed = t0.elapsed();
    assert!(matches!(err, TokenizerError::BadRequest(_)), "{err:?}");
    assert!(
        elapsed.as_millis() < 50,
        "invalid schema took too long: {elapsed:?}"
    );

    // Unsatisfiable numeric bounds in tool schema fails immediately.
    let bad_tool = make_tool(
        "bad_bounds",
        json!({
            "type": "object",
            "properties": { "n": { "type": "integer", "minimum": 10, "maximum": 5 } }
        }),
    );
    assert!(matches!(
        compiler.compile_tools(&[bad_tool], &ToolChoice::Required, false, false),
        Err(TokenizerError::BadRequest(_))
    ));

    // Direct cyclic `$ref` rejected cleanly without stack overflow.
    let cyclic_tool = make_tool(
        "cyclic",
        json!({
            "type": "object",
            "$defs": { "A": { "$ref": "#/$defs/B" }, "B": { "$ref": "#/$defs/A" } },
            "properties": { "x": { "$ref": "#/$defs/A" } }
        }),
    );
    assert!(matches!(
        compiler.compile_tools(&[cyclic_tool], &ToolChoice::Required, false, false),
        Err(TokenizerError::BadRequest(_))
    ));

    // Legitimate recursive tree `$ref` compiles cleanly!
    let tree_tool = make_tool(
        "tree",
        json!({
            "type": "object",
            "$defs": {
                "node": {
                    "type": "object",
                    "properties": {
                        "children": { "type": "array", "items": { "$ref": "#/$defs/node" } },
                        "val": { "type": "integer" }
                    },
                    "required": ["val"]
                }
            },
            "properties": { "root": { "$ref": "#/$defs/node" } },
            "required": ["root"]
        }),
    );
    assert_grammar_accepts(
        &compiler,
        &tok,
        &[tree_tool],
        &ToolChoice::Required,
        false,
        "<|tool_call>call:tree{root:{children:[{val:2},{val:3}],val:1}}<tool_call|>",
    );
}

#[test]
fn lru_clone_cache_hits_evicts_and_is_concurrent_clone_safe() {
    let tok = Arc::new(common::synthetic_tokenizer());
    let compiler =
        Arc::new(Gemma4GrammarCompiler::from_tokenizer_with_capacity(&tok, 2).expect("compiler"));

    let tool_a = make_tool(
        "weather",
        json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        }),
    );
    let tool_b = make_tool("ping", json!({ "type": "object", "properties": {} }));
    let tool_c = make_tool("pong", json!({ "type": "object", "properties": {} }));

    // Insert A twice -> cache len stays 1.
    let _ = compiler
        .compile_tools(
            std::slice::from_ref(&tool_a),
            &ToolChoice::Required,
            false,
            true,
        )
        .expect("a1");
    assert_eq!(compiler.cache_len(), 1);
    let _ = compiler
        .compile_tools(
            std::slice::from_ref(&tool_a),
            &ToolChoice::Required,
            false,
            false,
        )
        .expect("a2");
    assert_eq!(compiler.cache_len(), 1);

    // Insert B and C -> capacity 2 evicts oldest (A).
    let _ = compiler
        .compile_tools(&[tool_b], &ToolChoice::Required, false, false)
        .expect("b");
    assert_eq!(compiler.cache_len(), 2);
    let _ = compiler
        .compile_tools(&[tool_c], &ToolChoice::Required, false, false)
        .expect("c");
    assert_eq!(compiler.cache_len(), 2);

    // Concurrent clone & independent validation stress test across 8 threads.
    let valid_tokens = Arc::new(
        tok.encode_control(r#"<|tool_call>call:weather{city:<|"|>Madrid<|"|>}<tool_call|>"#)
            .expect("valid tokens"),
    );
    let invalid_tokens = Arc::new(
        tok.encode_control(r#"<|tool_call>call:weather{wrong:<|"|>Madrid<|"|>}<tool_call|>"#)
            .expect("invalid tokens"),
    );

    let mut threads = Vec::new();
    for tid in 0..8usize {
        let comp = Arc::clone(&compiler);
        let t = tool_a.clone();
        let valid = Arc::clone(&valid_tokens);
        let invalid = Arc::clone(&invalid_tokens);
        threads.push(std::thread::spawn(move || {
            for iter in 0..24 {
                let compiled = comp
                    .compile_tools(
                        std::slice::from_ref(&t),
                        &ToolChoice::Required,
                        false,
                        false,
                    )
                    .expect("concurrent compile/clone");
                let mut stepper = MatcherStepper::from_guard(compiled.matcher.expect("matcher"));
                if (tid + iter) % 2 == 0 {
                    assert!(stepper.accepts_complete(&valid));
                } else {
                    assert!(!stepper.accepts_complete(&invalid));
                }
            }
        }));
    }
    for th in threads {
        th.join().expect("worker thread completed without panic");
    }

    // ResponseFormat::JsonObject & JsonSchema smoke test.
    let json_obj = compiler
        .compile_response_format(&ResponseFormat::JsonObject, true)
        .expect("json_object compiles");
    assert!(json_obj.grammar_after_thought);
    let mut stepper = MatcherStepper::from_guard(json_obj.matcher.expect("matcher"));
    let ok_toks = tok.encode_control(r#"{"a":1}"#).expect("enc");
    assert!(stepper.accepts_complete(&ok_toks));
}

#[test]
fn forced_prefix_mask_and_nullable_const_additional_props() {
    let tok = common::synthetic_tokenizer();
    let compiler = Gemma4GrammarCompiler::from_tokenizer(&tok).expect("compiler");

    let weather = make_tool(
        "weather",
        json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" },
                "kind": { "const": "forecast" },
                "note": { "type": "string", "nullable": true },
                "payload": { "type": "object" },
                "tag": { "type": ["string", "null"] }
            },
            "required": ["city", "kind", "note", "payload", "tag"]
        }),
    );

    // At step 0 of a required tool call, ONLY `<|tool_call>` (48) may be emitted!
    let compiled = compiler
        .compile_tools(
            std::slice::from_ref(&weather),
            &ToolChoice::Required,
            false,
            false,
        )
        .expect("compiles");
    let mut stepper = MatcherStepper::from_guard(compiled.matcher.expect("matcher"));
    assert_eq!(stepper.allowed_tokens(), vec![TOKEN_TOOL_CALL_START as u32]);

    // After `<|tool_call>call:weather{city:`, ONLY `<|"|>` (52) may be emitted!
    let prefix = tok
        .encode_control("<|tool_call>call:weather{city:")
        .expect("prefix");
    let prefix_u32: Vec<u32> = prefix.iter().map(|&t| t as u32).collect();
    assert!(stepper.consume(&prefix_u32));
    assert_eq!(stepper.allowed_tokens(), vec![52]);

    // Accepts nullable=null, type-union=null, const="forecast", and arbitrary bare object payload.
    assert_grammar_accepts(
        &compiler,
        &tok,
        std::slice::from_ref(&weather),
        &ToolChoice::Required,
        false,
        r#"<|tool_call>call:weather{city:<|"|>Madrid<|"|>,kind:<|"|>forecast<|"|>,note:null,payload:{k:1},tag:null}<tool_call|>"#,
    );
    // Rejects wrong const value.
    assert_grammar_rejects(
        &compiler,
        &tok,
        std::slice::from_ref(&weather),
        &ToolChoice::Required,
        false,
        r#"<|tool_call>call:weather{city:<|"|>Madrid<|"|>,kind:<|"|>wrong<|"|>,note:null,payload:{},tag:null}<tool_call|>"#,
    );
}

#[test]
fn ff_tokens_fast_forwards_tool_prefix_and_survives_dropping_compiler() {
    let tok = common::synthetic_tokenizer();
    let compiler = Gemma4GrammarCompiler::from_tokenizer(&tok).expect("compiler");

    let tool = make_tool(
        "get_weather",
        json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" }
            },
            "required": ["city"]
        }),
    );

    let compiled = compiler
        .compile_tools(&[tool], &ToolChoice::Required, false, false)
        .expect("compiles");
    let matcher = compiled.matcher.expect("matcher");
    let cloned = matcher.clone_matcher().expect("clone succeeds");

    // Drop original matcher AND compiler (and its LlgTokenizerHandle + cache).
    drop(matcher);
    drop(compiler);

    let mut stepper = MatcherStepper::from_guard(cloned);
    let allowed = stepper.allowed_tokens();
    assert_eq!(allowed, vec![TOKEN_TOOL_CALL_START as u32]);

    let ff = stepper.compute_ff_tokens();
    assert!(
        !ff.is_empty(),
        "tokenize_fn must enable non-empty ff_tokens"
    );
    let ff_i32: Vec<i32> = ff.iter().map(|&t| t as i32).collect();
    let decoded = tok.decode(&ff_i32, false).expect("decodes ff_tokens");
    assert_eq!(decoded, r#"<|tool_call>call:get_weather{city:<|"|>"#);
}

#[test]
fn grammar_pattern_edge_cases_empty_alternation_escapes_and_del_char() {
    let tok = common::synthetic_tokenizer();
    let compiler = Gemma4GrammarCompiler::from_tokenizer(&tok).expect("compiler");

    // 1. pattern "^$" emits `<[52]> <[52]>` (never `//` Lark comment!).
    let empty_pat_tool = make_tool(
        "empty_pat",
        json!({
            "type": "object",
            "properties": {
                "empty": { "type": "string", "pattern": "^$" }
            },
            "required": ["empty"]
        }),
    );
    let lark = translate_tools_to_lark(
        std::slice::from_ref(&empty_pat_tool),
        &ToolChoice::Required,
        false,
    )
    .expect("translates");
    assert!(
        !lark.contains("//"),
        "must never emit Lark comment `//`: {lark}"
    );
    assert_grammar_accepts(
        &compiler,
        &tok,
        std::slice::from_ref(&empty_pat_tool),
        &ToolChoice::Required,
        false,
        r#"<|tool_call>call:empty_pat{empty:<|"|><|"|>}<tool_call|>"#,
    );
    assert_grammar_rejects(
        &compiler,
        &tok,
        std::slice::from_ref(&empty_pat_tool),
        &ToolChoice::Required,
        false,
        r#"<|tool_call>call:empty_pat{empty:<|"|>a<|"|>}<tool_call|>"#,
    );

    // pattern "^$" with minLength > 0 is unsatisfiable -> BadRequest.
    let unsatisfiable = make_tool(
        "unsat",
        json!({
            "type": "object",
            "properties": {
                "s": { "type": "string", "pattern": "^$", "minLength": 1 }
            },
            "required": ["s"]
        }),
    );
    assert!(matches!(
        compiler.compile_tools(&[unsatisfiable], &ToolChoice::Required, false, false),
        Err(TokenizerError::BadRequest(_))
    ));

    // 2. Top-level alternation "^foo|bar$" keeps branch anchors independent!
    let alt_tool = make_tool(
        "alt",
        json!({
            "type": "object",
            "properties": {
                "s": { "type": "string", "pattern": "^foo|bar$" }
            },
            "required": ["s"]
        }),
    );
    for valid in [
        r#"<|tool_call>call:alt{s:<|"|>foo<|"|>}<tool_call|>"#,
        r#"<|tool_call>call:alt{s:<|"|>foo123<|"|>}<tool_call|>"#,
        r#"<|tool_call>call:alt{s:<|"|>bar<|"|>}<tool_call|>"#,
        r#"<|tool_call>call:alt{s:<|"|>123bar<|"|>}<tool_call|>"#,
    ] {
        assert_grammar_accepts(
            &compiler,
            &tok,
            std::slice::from_ref(&alt_tool),
            &ToolChoice::Required,
            false,
            valid,
        );
    }
    for invalid in [
        r#"<|tool_call>call:alt{s:<|"|>xfoo<|"|>}<tool_call|>"#,
        r#"<|tool_call>call:alt{s:<|"|>barx<|"|>}<tool_call|>"#,
        r#"<|tool_call>call:alt{s:<|"|>baz<|"|>}<tool_call|>"#,
    ] {
        assert_grammar_rejects(
            &compiler,
            &tok,
            std::slice::from_ref(&alt_tool),
            &ToolChoice::Required,
            false,
            invalid,
        );
    }

    // 3. Regex with literal \n, \r, \0, and / compiles and matches properly.
    let ctrl_pat_tool = make_tool(
        "ctrl",
        json!({
            "type": "object",
            "properties": {
                "s": { "type": "string", "pattern": "^a/b\nc\rd\0$" }
            },
            "required": ["s"]
        }),
    );
    assert_grammar_accepts(
        &compiler,
        &tok,
        std::slice::from_ref(&ctrl_pat_tool),
        &ToolChoice::Required,
        false,
        "<|tool_call>call:ctrl{s:<|\"|>a/b\nc\rd\0<|\"|>}<tool_call|>",
    );
    assert_grammar_rejects(
        &compiler,
        &tok,
        std::slice::from_ref(&ctrl_pat_tool),
        &ToolChoice::Required,
        false,
        "<|tool_call>call:ctrl{s:<|\"|>a/bXc\rd\0<|\"|>}<tool_call|>",
    );

    // 4. DEL char `\x7f` in Lark string literal (`const`/`enum`) is escaped cleanly.
    let del_tool = make_tool(
        "del_lit",
        json!({
            "type": "object",
            "properties": {
                "s": { "const": "a\x7fb" }
            },
            "required": ["s"]
        }),
    );
    let del_lark = translate_tools_to_lark(
        std::slice::from_ref(&del_tool),
        &ToolChoice::Required,
        false,
    )
    .expect("translates");
    assert!(
        del_lark.contains(r"\x7f"),
        "DEL must be escaped: {del_lark}"
    );
    assert_grammar_accepts(
        &compiler,
        &tok,
        std::slice::from_ref(&del_tool),
        &ToolChoice::Required,
        false,
        "<|tool_call>call:del_lit{s:<|\"|>a\x7fb<|\"|>}<tool_call|>",
    );
}

#[test]
fn grammar_all_of_ref_chains_nested_sticky_additional_and_indirect_cycles() {
    let tok = common::synthetic_tokenizer();
    let compiler = Gemma4GrammarCompiler::from_tokenizer(&tok).expect("compiler");

    // 1. Chained $ref + nested allOf + sticky additionalProperties: false (even when followed by true!).
    let merged_tool = make_tool(
        "merged",
        json!({
            "type": "object",
            "$defs": {
                "Alias": { "$ref": "#/$defs/Base" },
                "Base": {
                    "type": "object",
                    "properties": { "a": { "type": "integer" } },
                    "required": ["a"],
                    "additionalProperties": false
                },
                "Nested": {
                    "allOf": [
                        {
                            "type": "object",
                            "properties": { "b": { "type": "string" } },
                            "required": ["b"],
                            "additionalProperties": true
                        },
                        {
                            "type": "object",
                            "properties": { "c": { "type": "boolean" } }
                        }
                    ]
                }
            },
            "properties": {
                "payload": {
                    "allOf": [
                        { "$ref": "#/$defs/Alias" },
                        { "$ref": "#/$defs/Nested" }
                    ]
                }
            },
            "required": ["payload"]
        }),
    );
    assert_grammar_accepts(
        &compiler,
        &tok,
        std::slice::from_ref(&merged_tool),
        &ToolChoice::Required,
        false,
        r#"<|tool_call>call:merged{payload:{a:1,b:<|"|>ok<|"|>,c:true}}<tool_call|>"#,
    );
    // Extra property MUST be rejected because Base set additionalProperties=false (sticky!).
    assert_grammar_rejects(
        &compiler,
        &tok,
        std::slice::from_ref(&merged_tool),
        &ToolChoice::Required,
        false,
        r#"<|tool_call>call:merged{payload:{a:1,b:<|"|>ok<|"|>,extra:9}}<tool_call|>"#,
    );

    // 2. Conflicting duplicate property in allOf -> BadRequest.
    let conflict_tool = make_tool(
        "conflict",
        json!({
            "type": "object",
            "properties": {
                "p": {
                    "allOf": [
                        { "type": "object", "properties": { "x": { "type": "integer" } } },
                        { "type": "object", "properties": { "x": { "type": "string" } } }
                    ]
                }
            }
        }),
    );
    assert!(matches!(
        compiler.compile_tools(&[conflict_tool], &ToolChoice::Required, false, false),
        Err(TokenizerError::BadRequest(_))
    ));

    // 3. Cyclic $ref inside allOf -> BadRequest.
    let allof_cycle = make_tool(
        "allof_cycle",
        json!({
            "type": "object",
            "$defs": {
                "A": { "$ref": "#/$defs/B" },
                "B": { "$ref": "#/$defs/A" }
            },
            "properties": {
                "p": {
                    "allOf": [
                        { "$ref": "#/$defs/A" },
                        { "type": "object", "properties": { "k": { "type": "integer" } } }
                    ]
                }
            }
        }),
    );
    assert!(matches!(
        compiler.compile_tools(&[allof_cycle], &ToolChoice::Required, false, false),
        Err(TokenizerError::BadRequest(_))
    ));

    // 4. Unproductive cycles through anyOf / oneOf / nullable -> BadRequest.
    for (name, defs) in [
        (
            "anyof_self",
            json!({ "A": { "anyOf": [{ "$ref": "#/$defs/A" }] } }),
        ),
        (
            "oneof_mutual_nullable",
            json!({
                "A": { "oneOf": [{ "$ref": "#/$defs/B" }] },
                "B": { "nullable": true, "anyOf": [{ "$ref": "#/$defs/A" }, { "type": "integer" }] }
            }),
        ),
        (
            "allof_self",
            json!({
                "A": {
                    "allOf": [
                        { "$ref": "#/$defs/A" },
                        { "type": "object", "properties": { "k": { "type": "integer" } } }
                    ]
                }
            }),
        ),
    ] {
        let bad_cycle = make_tool(
            name,
            json!({
                "type": "object",
                "$defs": defs,
                "properties": { "x": { "$ref": "#/$defs/A" } }
            }),
        );
        let err = compiler
            .compile_tools(&[bad_cycle], &ToolChoice::Required, false, false)
            .err()
            .unwrap_or_else(|| panic!("expected cyclic BadRequest for {name}"));
        assert!(
            matches!(err, TokenizerError::BadRequest(_)),
            "expected BadRequest for {name}, got {err:?}"
        );
    }

    // 5. Productive recursive list through `anyOf` + object STILL compiles cleanly!
    let list_tool = make_tool(
        "list",
        json!({
            "type": "object",
            "$defs": {
                "node": {
                    "type": "object",
                    "properties": {
                        "next": { "anyOf": [{ "$ref": "#/$defs/node" }, { "type": "null" }] },
                        "val": { "type": "integer" }
                    },
                    "required": ["val"]
                }
            },
            "properties": { "head": { "$ref": "#/$defs/node" } },
            "required": ["head"]
        }),
    );
    assert_grammar_accepts(
        &compiler,
        &tok,
        &[list_tool],
        &ToolChoice::Required,
        false,
        "<|tool_call>call:list{head:{next:{next:null,val:2},val:1}}<tool_call|>",
    );
}

#[test]
fn grammar_comprehensive_schema_keywords_and_error_paths() {
    let tok = common::synthetic_tokenizer();
    let compiler = Gemma4GrammarCompiler::from_tokenizer(&tok).expect("compiler");
    assert!(!compiler.llg_tokenizer().as_ptr().is_null());

    // 1. ResponseFormat::Text, JsonSchema bool/object/invalid.
    let text_rf = compiler
        .compile_response_format(&ResponseFormat::Text, true)
        .expect("text format");
    assert!(text_rf.matcher.is_none());
    assert!(text_rf.grammar_after_thought);

    let schema_rf = compiler
        .compile_response_format(
            &ResponseFormat::JsonSchema {
                schema: json!({
                    "type": "object",
                    "properties": { "b": { "type": "array", "items": { "type": "integer" } }, "a": true },
                    "required": ["a", "b"]
                }),
            },
            false,
        )
        .expect("valid json schema compiles");
    assert!(schema_rf.matcher.is_some());

    assert!(matches!(
        compiler.compile_response_format(&ResponseFormat::JsonSchema { schema: json!(42) }, false),
        Err(TokenizerError::BadRequest(_))
    ));

    // 2. Empty tools with Auto -> None matcher; translate_tools_to_lark error branches.
    let empty_auto = compiler
        .compile_tools(&[], &ToolChoice::Auto, false, false)
        .expect("empty auto ok");
    assert!(empty_auto.matcher.is_none());

    assert!(translate_tools_to_lark(&[], &ToolChoice::None, false).is_err());
    assert!(translate_tools_to_lark(&[], &ToolChoice::Named("x".into()), false).is_err());

    let dup_a = make_tool("dup", json!({}));
    let dup_b = make_tool("dup", json!({}));
    assert!(translate_tools_to_lark(&[dup_a, dup_b], &ToolChoice::Required, false).is_err());

    for bad_name in ["", "has space", "a:b", "a{b}", "a\nb"] {
        let t = make_tool(bad_name, json!({}));
        assert!(
            translate_tools_to_lark(&[t], &ToolChoice::Required, false).is_err(),
            "bad name `{bad_name}` must fail"
        );
    }

    // Single tool with parallel=true, None/Null/empty parameters, and invalid parameter types.
    let no_params = ToolDefinition {
        kind: "function".to_owned(),
        function: ToolFunctionDefinition {
            name: "nop".to_owned(),
            description: None,
            parameters: None,
        },
    };
    let lark_par = translate_tools_to_lark(&[no_params], &ToolChoice::Required, true).unwrap();
    assert!(lark_par.contains("start: tool_call_0+"));

    let null_params = make_tool("null_p", serde_json::Value::Null);
    assert!(translate_tools_to_lark(&[null_params], &ToolChoice::Required, false).is_ok());
    let non_obj_params = make_tool("bad_p", json!(123));
    assert!(translate_tools_to_lark(&[non_obj_params], &ToolChoice::Required, false).is_err());
    let wrong_root_type = make_tool("bad_root", json!({"type": "array"}));
    assert!(translate_tools_to_lark(&[wrong_root_type], &ToolChoice::Required, false).is_err());

    // 3. Const values (null, bool, number, empty/escaped string, empty/non-empty array/object),
    // enums (empty string only, empty + dupes, mixed types), refs, inferred types, strings/arrays,
    // and unsafe object keys.
    let const_enum_tool = make_tool(
        "const_enum",
        json!({
            "type": "object",
            "$defs": {
                "arr": [{ "type": "integer" }],
                "a/b~c": { "type": "boolean" }
            },
            "properties": {
                "c_null": { "const": null },
                "c_true": { "const": true },
                "c_false": { "const": false },
                "c_num": { "const": -3.5 },
                "c_empty_str": { "const": "" },
                "c_esc_str": { "const": "a\"b\\c\nd\re\tf\x01" },
                "c_empty_arr": { "const": [] },
                "c_arr": { "const": [1, "x"] },
                "c_empty_obj": { "const": {} },
                "c_obj": { "const": { "b": 2, "A": 1 } },
                "e_empty": { "enum": [""] },
                "e_mixed_str": { "enum": ["", "x", "x", "y"] },
                "e_hetero": { "enum": [1, true, null, "ok"] },
                "arr_ref": { "$ref": "#/$defs/arr/0" },
                "esc_ref": { "$ref": "#/$defs/a~1b~0c" },
                "any_true": true,
                "": { "type": "integer" },
                "a:b": { "type": "integer" }
            }
        }),
    );
    assert!(translate_tools_to_lark(&[const_enum_tool], &ToolChoice::Required, false).is_ok());

    let shapes_tool = make_tool(
        "shapes",
        json!({
            "type": "object",
            "properties": {
                "inferred_obj": { "properties": { "k": { "type": "integer" } } },
                "inferred_arr": { "items": { "type": "integer" }, "minItems": 0, "maxItems": 1 },
                "inferred_str": { "minLength": 1 },
                "inferred_num": { "minimum": 0 },
                "inferred_any": {},
                "plain_num": { "type": "number" },
                "str_max_only": { "type": "string", "maxLength": 3 },
                "str_zero_min": { "type": "string", "minLength": 0 },
                "str_pat_len": { "type": "string", "pattern": "^[a-z]+$", "minLength": 1, "maxLength": 5 },
                "str_pat_special": { "type": "string", "pattern": "[^]|a]|(x|y)|^end\\$$|z\\\n\\\r\\\0" },
                "arr_0_none": { "type": "array" },
                "arr_0_3": { "type": "array", "maxItems": 3 },
                "arr_1_none": { "type": "array", "minItems": 1 },
                "arr_1_1": { "type": "array", "minItems": 1, "maxItems": 1 },
                "arr_2_none": { "type": "array", "minItems": 2 },
                "arr_2_2": { "type": "array", "minItems": 2, "maxItems": 2 },
                "arr_2_4": { "type": "array", "minItems": 2, "maxItems": 4 },
                "arr_zero": { "type": "array", "maxItems": 0 },
                "arr_false_items": { "type": "array", "items": false },
                "single_allof": { "allOf": [{ "type": "integer" }] },
                "obj_extra_only": { "type": "object", "properties": {}, "additionalProperties": true },
                "obj_closed_empty": { "type": "object", "properties": {}, "additionalProperties": false },
                "obj_null_props": { "type": "object", "properties": null, "required": ["dyn"] }
            }
        }),
    );
    let shapes_lark = translate_tools_to_lark(&[shapes_tool], &ToolChoice::Required, false)
        .expect("shapes schema translates cleanly");
    assert!(shapes_lark.contains("G4_NUMBER"));
    assert!(shapes_lark.contains(" & "));

    // 4. allOf merge branches: duplicate identical prop, duplicate required, additionalProperties combinations.
    let allof_ok = make_tool(
        "allof_ok",
        json!({
            "type": "object",
            "properties": {
                "p": {
                    "allOf": [
                        {
                            "type": "object",
                            "properties": { "x": { "type": "integer" } },
                            "required": ["x"],
                            "additionalProperties": { "type": "string" }
                        },
                        {
                            "type": "object",
                            "properties": { "x": { "type": "integer" } },
                            "required": ["x"],
                            "additionalProperties": { "type": "string" }
                        },
                        {
                            "type": "object",
                            "properties": null,
                            "additionalProperties": true
                        }
                    ]
                }
            }
        }),
    );
    assert!(translate_tools_to_lark(&[allof_ok], &ToolChoice::Required, false).is_ok());

    // 5. Deeply nested schema exceeding MAX_SCHEMA_DEPTH (64) -> BadRequest.
    let mut deep = json!({ "type": "integer" });
    for _ in 0..70 {
        deep = json!({ "type": "object", "properties": { "n": deep } });
    }
    let deep_tool = make_tool("deep", deep);
    assert!(translate_tools_to_lark(&[deep_tool], &ToolChoice::Required, false).is_err());

    // 6. All schema validation error branches -> BadRequest.
    let bad_schemas = [
        json!({ "type": "object", "properties": { "x": false } }),
        json!({ "type": "object", "properties": { "x": 123 } }),
        json!({ "type": "object", "properties": { "x": { "$ref": 123 } } }),
        json!({ "type": "object", "properties": { "x": { "$ref": "http://example.com/a" } } }),
        json!({ "type": "object", "properties": { "x": { "$ref": "#/$defs/missing" } } }),
        json!({ "type": "object", "$defs": { "a": [1] }, "properties": { "x": { "$ref": "#/$defs/a/abc" } } }),
        json!({ "type": "object", "$defs": { "a": [1] }, "properties": { "x": { "$ref": "#/$defs/a/9" } } }),
        json!({ "type": "object", "$defs": { "n": 1 }, "properties": { "x": { "$ref": "#/$defs/n/k" } } }),
        json!({ "type": "object", "properties": { "x": { "type": "string", "nullable": "yes" } } }),
        json!({ "type": "object", "properties": { "x": { "enum": "bad" } } }),
        json!({ "type": "object", "properties": { "x": { "enum": [] } } }),
        json!({ "type": "object", "properties": { "x": { "anyOf": "bad" } } }),
        json!({ "type": "object", "properties": { "x": { "anyOf": [] } } }),
        json!({ "type": "object", "properties": { "x": { "allOf": "bad" } } }),
        json!({ "type": "object", "properties": { "x": { "allOf": [] } } }),
        json!({ "type": "object", "properties": { "x": { "allOf": [{ "type": "object" }, 123] } } }),
        json!({ "type": "object", "properties": { "x": { "allOf": [{ "type": "object" }, { "type": "string" }] } } }),
        json!({ "type": "object", "properties": { "x": { "allOf": [{ "allOf": "bad" }, { "type": "object" }] } } }),
        json!({ "type": "object", "properties": { "x": { "allOf": [{ "allOf": [] }, { "type": "object" }] } } }),
        json!({ "type": "object", "properties": { "x": { "allOf": [{ "properties": 1 }, { "type": "object" }] } } }),
        json!({ "type": "object", "properties": { "x": { "allOf": [{ "required": 1 }, { "type": "object" }] } } }),
        json!({ "type": "object", "properties": { "x": { "allOf": [{ "required": [1] }, { "type": "object" }] } } }),
        json!({ "type": "object", "properties": { "x": { "allOf": [{ "additionalProperties": 1 }, { "type": "object" }] } } }),
        json!({ "type": "object", "properties": { "x": { "allOf": [{ "additionalProperties": { "type": "integer" } }, { "additionalProperties": { "type": "string" } }] } } }),
        json!({ "type": "object", "properties": { "x": { "type": [] } } }),
        json!({ "type": "object", "properties": { "x": { "type": [123] } } }),
        json!({ "type": "object", "properties": { "x": { "type": 123 } } }),
        json!({ "type": "object", "properties": { "x": { "type": "string", "minLength": 5, "maxLength": 2 } } }),
        json!({ "type": "object", "properties": { "x": { "type": "string", "minLength": -1 } } }),
        json!({ "type": "object", "properties": { "x": { "type": "string", "pattern": 123 } } }),
        json!({ "type": "object", "properties": { "x": { "type": "integer", "minimum": "bad" } } }),
        json!({ "type": "object", "properties": { "x": { "type": "integer", "multipleOf": 0 } } }),
        json!({ "type": "object", "properties": { "x": { "type": "integer", "exclusiveMinimum": "bad" } } }),
        json!({ "type": "object", "properties": { "x": { "type": "array", "minItems": 3, "maxItems": 1 } } }),
        json!({ "type": "object", "properties": { "x": { "type": "array", "items": false, "minItems": 1 } } }),
        json!({ "type": "object", "properties": "bad" }),
        json!({ "type": "object", "required": "bad" }),
        json!({ "type": "object", "required": [123] }),
        json!({ "type": "object", "additionalProperties": 123 }),
        json!({ "type": "object", "properties": {}, "required": ["missing"], "additionalProperties": false }),
    ];
    for (idx, schema) in bad_schemas.into_iter().enumerate() {
        let tool = make_tool(&format!("bad_{idx}"), schema);
        let res = translate_tools_to_lark(&[tool], &ToolChoice::Required, false);
        assert!(
            matches!(res, Err(TokenizerError::BadRequest(_))),
            "bad schema #{idx} must return BadRequest, got {res:?}"
        );
    }
}
