use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::fmt::Write;
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};
use warp_ffi::{LlgMatcherGuard, LlgTokenizerHandle};

use crate::error::TokenizerError;
use crate::gemma4::template::ToolDefinition;
use crate::gemma4::tokenizer::{
    Gemma4Tokenizer, TOKEN_EOS, TOKEN_ESCAPE_QUOTE, TOKEN_TOOL_CALL_END, TOKEN_TOOL_CALL_START,
    TOKEN_TOOL_RESPONSE_START, TOKEN_TURN_END, UserTokenizeCtx,
};

pub const DEFAULT_MATCHER_CACHE_CAPACITY: usize = 64;

const TOOL_CHOICE_NONE_BIAS: f32 = -100.0;
const MAX_SCHEMA_DEPTH: usize = 64;
const CACHE_TAG_JSON_SCHEMA: u8 = 1;
const CACHE_TAG_LARK: u8 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    Required,
    None,
    Named(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { schema: serde_json::Value },
}

pub struct CompiledGrammar {
    pub matcher: Option<LlgMatcherGuard>,
    pub lazy_tool_trigger: bool,
    pub grammar_after_thought: bool,
    pub extra_logit_biases: Vec<(i32, f32)>,
}

struct LruMatcherCache {
    capacity: usize,
    entries: HashMap<[u8; 32], Arc<LlgMatcherGuard>>,
    order: VecDeque<[u8; 32]>,
}

impl LruMatcherCache {
    fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            entries: HashMap::with_capacity(capacity),
            order: VecDeque::with_capacity(capacity),
        }
    }

    fn get(&mut self, key: &[u8; 32]) -> Option<Arc<LlgMatcherGuard>> {
        let entry = self.entries.get(key).map(Arc::clone)?;
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(*key);
        Some(entry)
    }

    fn insert(&mut self, key: [u8; 32], matcher: Arc<LlgMatcherGuard>) {
        if self.entries.contains_key(&key) {
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
            self.order.push_back(key);
            self.entries.insert(key, matcher);
            return;
        }
        while self.entries.len() >= self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
        self.entries.insert(key, matcher);
        self.order.push_back(key);
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

pub struct Gemma4GrammarCompiler {
    llg_tokenizer: Arc<LlgTokenizerHandle>,
    cache: Mutex<LruMatcherCache>,
}

extern "C" fn gemma4_llg_tokenize_fn(
    user_data: *const c_void,
    bytes: *const u8,
    bytes_len: usize,
    output_tokens: *mut u32,
    output_tokens_len: usize,
) -> usize {
    if user_data.is_null() || bytes.is_null() || bytes_len == 0 {
        return 0;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `user_data` points to `Arc<UserTokenizeCtx>` kept alive by `LlgTokenizerHandle`
        // and every derived `LlgMatcherGuard`; `bytes` has `bytes_len` readable bytes.
        let ctx = unsafe { &*user_data.cast::<UserTokenizeCtx>() };
        let input_bytes = unsafe { std::slice::from_raw_parts(bytes, bytes_len) };
        let Ok(text) = std::str::from_utf8(input_bytes) else {
            return 0;
        };
        let Ok(tokens) = ctx.encode_u32(text) else {
            return 0;
        };
        let n = tokens.len();
        if !output_tokens.is_null() && output_tokens_len > 0 {
            let copy_len = n.min(output_tokens_len);
            // SAFETY: `output_tokens` has `output_tokens_len >= copy_len` writable `u32` slots
            // and does not overlap with `tokens`.
            unsafe {
                std::ptr::copy_nonoverlapping(tokens.as_ptr(), output_tokens, copy_len);
            }
        }
        n
    }))
    .unwrap_or(0)
}

impl Gemma4GrammarCompiler {
    pub fn from_tokenizer(tokenizer: &Gemma4Tokenizer) -> Result<Self, TokenizerError> {
        Self::from_tokenizer_with_capacity(tokenizer, DEFAULT_MATCHER_CACHE_CAPACITY)
    }

    pub fn from_tokenizer_with_capacity(
        tokenizer: &Gemma4Tokenizer,
        capacity: usize,
    ) -> Result<Self, TokenizerError> {
        let (lens, bytes) = tokenizer.llg_token_table();
        let owner = tokenizer.user_tokenize_ctx();
        let llg_tok = LlgTokenizerHandle::from_token_bytes_with_tokenize_fn(
            &lens,
            &bytes,
            TOKEN_TURN_END as u32,
            &[TOKEN_EOS as u32, TOKEN_TOOL_RESPONSE_START as u32],
            owner,
            gemma4_llg_tokenize_fn,
            true,
        )
        .map_err(TokenizerError::GrammarCompile)?;
        Ok(Self::from_llg_tokenizer(Arc::new(llg_tok), capacity))
    }

    pub fn from_llg_tokenizer(llg_tokenizer: Arc<LlgTokenizerHandle>, capacity: usize) -> Self {
        Self {
            llg_tokenizer,
            cache: Mutex::new(LruMatcherCache::new(capacity)),
        }
    }

    pub fn cache_len(&self) -> usize {
        self.cache
            .lock()
            .expect("grammar cache mutex poisoned")
            .len()
    }

    pub fn llg_tokenizer(&self) -> &Arc<LlgTokenizerHandle> {
        &self.llg_tokenizer
    }

    pub fn compile_response_format(
        &self,
        format: &ResponseFormat,
        enable_thinking: bool,
    ) -> Result<CompiledGrammar, TokenizerError> {
        let schema_str = match format {
            ResponseFormat::Text => {
                return Ok(CompiledGrammar {
                    matcher: None,
                    lazy_tool_trigger: false,
                    grammar_after_thought: enable_thinking,
                    extra_logit_biases: Vec::new(),
                });
            }
            ResponseFormat::JsonObject => r#"{"type":"object"}"#.to_owned(),
            ResponseFormat::JsonSchema { schema } => {
                if !schema.is_object() && !schema.is_boolean() {
                    return Err(TokenizerError::BadRequest(
                        "response_format json_schema must be a JSON object or boolean".into(),
                    ));
                }
                canonical_json_string(schema)?
            }
        };

        let matcher = self.compile_or_clone(CACHE_TAG_JSON_SCHEMA, &schema_str, |spec| {
            self.llg_tokenizer
                .new_json_schema_matcher(spec)
                .map_err(TokenizerError::BadRequest)
        })?;

        Ok(CompiledGrammar {
            matcher: Some(matcher),
            lazy_tool_trigger: false,
            grammar_after_thought: enable_thinking,
            extra_logit_biases: Vec::new(),
        })
    }

    pub fn compile_tools(
        &self,
        tools: &[ToolDefinition],
        tool_choice: &ToolChoice,
        parallel_tool_calls: bool,
        enable_thinking: bool,
    ) -> Result<CompiledGrammar, TokenizerError> {
        match tool_choice {
            ToolChoice::None => {
                return Ok(CompiledGrammar {
                    matcher: None,
                    lazy_tool_trigger: false,
                    grammar_after_thought: enable_thinking,
                    extra_logit_biases: vec![(TOKEN_TOOL_CALL_START, TOOL_CHOICE_NONE_BIAS)],
                });
            }
            ToolChoice::Auto if tools.is_empty() => {
                return Ok(CompiledGrammar {
                    matcher: None,
                    lazy_tool_trigger: false,
                    grammar_after_thought: enable_thinking,
                    extra_logit_biases: Vec::new(),
                });
            }
            _ => {}
        }

        let lark = translate_tools_to_lark(tools, tool_choice, parallel_tool_calls)?;
        let matcher = self.compile_or_clone(CACHE_TAG_LARK, &lark, |spec| {
            self.llg_tokenizer
                .new_lark_matcher(spec)
                .map_err(TokenizerError::BadRequest)
        })?;

        Ok(CompiledGrammar {
            matcher: Some(matcher),
            lazy_tool_trigger: matches!(tool_choice, ToolChoice::Auto),
            grammar_after_thought: enable_thinking,
            extra_logit_biases: Vec::new(),
        })
    }

    fn compile_or_clone<F>(
        &self,
        mode_tag: u8,
        spec: &str,
        compile_fn: F,
    ) -> Result<LlgMatcherGuard, TokenizerError>
    where
        F: FnOnce(&str) -> Result<LlgMatcherGuard, TokenizerError>,
    {
        let key = hash_spec(mode_tag, spec);
        let cached = self
            .cache
            .lock()
            .expect("grammar cache mutex poisoned")
            .get(&key);

        if let Some(template_matcher) = cached {
            return template_matcher
                .clone_matcher()
                .map_err(TokenizerError::GrammarCompile);
        }

        let compiled = Arc::new(compile_fn(spec)?);
        let cloned = compiled
            .clone_matcher()
            .map_err(TokenizerError::GrammarCompile)?;

        self.cache
            .lock()
            .expect("grammar cache mutex poisoned")
            .insert(key, compiled);

        Ok(cloned)
    }
}

fn hash_spec(mode_tag: u8, spec: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([mode_tag]);
    hasher.update(spec.as_bytes());
    hasher.finalize().into()
}

fn canonical_json_string(value: &serde_json::Value) -> Result<String, TokenizerError> {
    let sorted = sort_json(value);
    serde_json::to_string(&sorted)
        .map_err(|err| TokenizerError::BadRequest(format!("invalid JSON schema: {err}")))
}

fn sort_json(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let sorted: BTreeMap<&str, serde_json::Value> = map
                .iter()
                .map(|(k, v)| (k.as_str(), sort_json(v)))
                .collect();
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k.to_owned(), v);
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(sort_json).collect())
        }
        other => other.clone(),
    }
}

pub fn translate_tools_to_lark(
    tools: &[ToolDefinition],
    tool_choice: &ToolChoice,
    parallel_tool_calls: bool,
) -> Result<String, TokenizerError> {
    let selected: Vec<&ToolDefinition> = match tool_choice {
        ToolChoice::None => {
            return Err(TokenizerError::BadRequest(
                "cannot translate tools to Lark when tool_choice is 'none'".into(),
            ));
        }
        ToolChoice::Auto | ToolChoice::Required => {
            if tools.is_empty() {
                return Err(TokenizerError::BadRequest(
                    "tools list must be non-empty for required/auto tool grammar".into(),
                ));
            }
            tools.iter().collect()
        }
        ToolChoice::Named(target) => {
            if tools.is_empty() {
                return Err(TokenizerError::BadRequest(format!(
                    "unknown tool '{target}': tools list is empty"
                )));
            }
            let found = tools
                .iter()
                .find(|t| t.function.name == *target)
                .ok_or_else(|| {
                    TokenizerError::BadRequest(format!("unknown tool in tool_choice: '{target}'"))
                })?;
            vec![found]
        }
    };

    let mut seen_names = HashSet::with_capacity(selected.len());
    for tool in &selected {
        validate_tool_name(&tool.function.name)?;
        if !seen_names.insert(tool.function.name.as_str()) {
            return Err(TokenizerError::BadRequest(format!(
                "duplicate tool name: '{}'",
                tool.function.name
            )));
        }
    }

    let mut builder = LarkBuilder::new();
    let mut call_rules = Vec::with_capacity(selected.len());

    for (idx, tool) in selected.iter().enumerate() {
        let rule_name = format!("tool_call_{idx}");
        let body_expr = compile_tool_parameters(&mut builder, tool)?;
        let header = lark_string_literal(&format!("call:{}", tool.function.name));
        let rule_rhs =
            format!("<[{TOKEN_TOOL_CALL_START}]> {header} {body_expr} <[{TOKEN_TOOL_CALL_END}]>");
        builder.push_rule(rule_name.clone(), rule_rhs);
        call_rules.push(rule_name);
    }

    let start_rhs = if call_rules.len() == 1 {
        if parallel_tool_calls {
            format!("{}+", call_rules[0])
        } else {
            call_rules[0].clone()
        }
    } else {
        builder.push_rule("tool_call".to_owned(), call_rules.join(" | "));
        if parallel_tool_calls {
            "tool_call+".to_owned()
        } else {
            "tool_call".to_owned()
        }
    };

    Ok(builder.finish(start_rhs))
}

fn validate_tool_name(name: &str) -> Result<(), TokenizerError> {
    if name.is_empty() {
        return Err(TokenizerError::BadRequest(
            "tool function name must not be empty".into(),
        ));
    }
    if name.bytes().any(|b| {
        b.is_ascii_control()
            || b.is_ascii_whitespace()
            || matches!(b, b'{' | b'}' | b'<' | b'>' | b':' | b',' | b'"')
    }) {
        return Err(TokenizerError::BadRequest(format!(
            "tool function name contains invalid characters: '{name}'"
        )));
    }
    Ok(())
}

fn compile_tool_parameters(
    builder: &mut LarkBuilder,
    tool: &ToolDefinition,
) -> Result<String, TokenizerError> {
    let Some(params) = &tool.function.parameters else {
        return Ok(r#""{}""#.to_owned());
    };
    if params.is_null() {
        return Ok(r#""{}""#.to_owned());
    }
    let obj = params.as_object().ok_or_else(|| {
        TokenizerError::BadRequest(format!(
            "tool '{}' parameters must be a JSON Schema object",
            tool.function.name
        ))
    })?;
    if obj.is_empty() {
        return Ok(r#""{}""#.to_owned());
    }
    if let Some(ty) = obj.get("type")
        && ty.as_str() != Some("object")
    {
        return Err(TokenizerError::BadRequest(format!(
            "tool '{}' parameters root type must be 'object'",
            tool.function.name
        )));
    }

    let mut ctx = SchemaContext::new(params);
    builder.compile_object_schema(params, &mut ctx, 0)
}

struct SchemaContext<'a> {
    root: &'a serde_json::Value,
    ref_rules: HashMap<String, String>,
    unguarded_refs: HashSet<String>,
}

impl<'a> SchemaContext<'a> {
    fn new(root: &'a serde_json::Value) -> Self {
        Self {
            root,
            ref_rules: HashMap::new(),
            unguarded_refs: HashSet::new(),
        }
    }

    fn with_guarded_refs<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, TokenizerError>,
    ) -> Result<T, TokenizerError> {
        let saved = std::mem::take(&mut self.unguarded_refs);
        let res = f(self);
        self.unguarded_refs = saved;
        res
    }
}

struct LarkBuilder {
    rules: Vec<(String, String)>,
    terminals: Vec<(String, String)>,
    next_id: usize,
    has_str_body: bool,
    has_int_term: bool,
    has_num_term: bool,
    has_bool_term: bool,
    has_bare_key_term: bool,
    has_any_val: bool,
}

impl LarkBuilder {
    fn new() -> Self {
        Self {
            rules: Vec::new(),
            terminals: Vec::new(),
            next_id: 0,
            has_str_body: false,
            has_int_term: false,
            has_num_term: false,
            has_bool_term: false,
            has_bare_key_term: false,
            has_any_val: false,
        }
    }

    fn alloc_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn push_rule(&mut self, name: String, rhs: String) {
        self.rules.push((name, rhs));
    }

    fn push_terminal(&mut self, name: String, rhs: String) {
        self.terminals.push((name, rhs));
    }

    fn ensure_str_body(&mut self) -> &'static str {
        if !self.has_str_body {
            self.has_str_body = true;
            self.push_terminal("STR_BODY".to_owned(), "/(?s:.*)/".to_owned());
        }
        "STR_BODY"
    }

    fn ensure_int_term(&mut self) -> &'static str {
        if !self.has_int_term {
            self.has_int_term = true;
            self.push_terminal(
                "G4_INT".to_owned(),
                r#"%regex { "type": "integer" }"#.to_owned(),
            );
        }
        "G4_INT"
    }

    fn ensure_num_term(&mut self) -> &'static str {
        if !self.has_num_term {
            self.has_num_term = true;
            self.push_terminal(
                "G4_NUMBER".to_owned(),
                r#"%regex { "type": "number" }"#.to_owned(),
            );
        }
        "G4_NUMBER"
    }

    fn ensure_bool_term(&mut self) -> &'static str {
        if !self.has_bool_term {
            self.has_bool_term = true;
            self.push_terminal("G4_BOOL".to_owned(), r#""true" | "false""#.to_owned());
        }
        "G4_BOOL"
    }

    fn ensure_bare_key_term(&mut self) -> &'static str {
        if !self.has_bare_key_term {
            self.has_bare_key_term = true;
            self.push_terminal(
                "G4_BARE_KEY".to_owned(),
                "/[A-Za-z_][A-Za-z0-9_-]*/".to_owned(),
            );
        }
        "G4_BARE_KEY"
    }

    fn ensure_any_val(&mut self) -> &'static str {
        if !self.has_any_val {
            self.has_any_val = true;
            let str_body = self.ensure_str_body();
            let num = self.ensure_num_term();
            let bool_t = self.ensure_bool_term();
            let key_t = self.ensure_bare_key_term();
            self.push_rule(
                "g4_str".to_owned(),
                format!("<[{TOKEN_ESCAPE_QUOTE}]> {str_body} <[{TOKEN_ESCAPE_QUOTE}]>"),
            );
            self.push_rule(
                "g4_val".to_owned(),
                format!(r#"g4_str | {num} | {bool_t} | "null" | g4_arr | g4_obj"#),
            );
            self.push_rule(
                "g4_arr".to_owned(),
                r#""[" (g4_val ("," g4_val)*)? "]""#.to_owned(),
            );
            self.push_rule(
                "g4_obj".to_owned(),
                r#""{" (g4_kv ("," g4_kv)*)? "}""#.to_owned(),
            );
            self.push_rule(
                "g4_kv".to_owned(),
                format!(r#"({key_t} | g4_str) ":" g4_val"#),
            );
        }
        "g4_val"
    }

    fn finish(self, start_rhs: String) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "start: {start_rhs}");
        for (name, rhs) in self.rules {
            let _ = writeln!(out, "{name}: {rhs}");
        }
        for (name, rhs) in self.terminals {
            let _ = writeln!(out, "{name}: {rhs}");
        }
        out
    }

    fn compile_schema(
        &mut self,
        schema: &serde_json::Value,
        ctx: &mut SchemaContext<'_>,
        depth: usize,
    ) -> Result<String, TokenizerError> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(TokenizerError::BadRequest(format!(
                "JSON Schema nesting depth exceeds limit ({MAX_SCHEMA_DEPTH})"
            )));
        }

        match schema {
            serde_json::Value::Bool(true) => return Ok(self.ensure_any_val().to_owned()),
            serde_json::Value::Bool(false) => {
                return Err(TokenizerError::BadRequest(
                    "unsatisfiable boolean schema 'false'".into(),
                ));
            }
            serde_json::Value::Object(_) => {}
            _ => {
                return Err(TokenizerError::BadRequest(
                    "JSON Schema node must be an object or boolean".into(),
                ));
            }
        }

        let obj = schema.as_object().expect("checked object");

        if let Some(ref_val) = obj.get("$ref") {
            let ptr = ref_val.as_str().ok_or_else(|| {
                TokenizerError::BadRequest("$ref must be a JSON Pointer string".into())
            })?;
            return self.compile_ref(ptr, ctx, depth + 1);
        }

        let nullable = obj
            .get("nullable")
            .map(|v| {
                v.as_bool().ok_or_else(|| {
                    TokenizerError::BadRequest("'nullable' must be a boolean".into())
                })
            })
            .transpose()?
            .unwrap_or(false);

        let base_expr = self.compile_schema_inner(schema, obj, ctx, depth)?;

        if nullable {
            let id = self.alloc_id();
            let rule = format!("n_{id}");
            self.push_rule(rule.clone(), format!(r#"{base_expr} | "null""#));
            Ok(rule)
        } else {
            Ok(base_expr)
        }
    }

    fn compile_ref(
        &mut self,
        pointer: &str,
        ctx: &mut SchemaContext<'_>,
        depth: usize,
    ) -> Result<String, TokenizerError> {
        if ctx.unguarded_refs.contains(pointer) {
            return Err(TokenizerError::BadRequest(format!(
                "cyclic unguarded $ref detected: '{pointer}'"
            )));
        }
        if let Some(existing) = ctx.ref_rules.get(pointer) {
            return Ok(existing.clone());
        }

        let target = resolve_json_pointer(ctx.root, pointer)?;
        let rule_name = format!("ref_{}", self.alloc_id());
        ctx.ref_rules.insert(pointer.to_owned(), rule_name.clone());

        ctx.unguarded_refs.insert(pointer.to_owned());
        let body = self.compile_schema(target, ctx, depth)?;
        ctx.unguarded_refs.remove(pointer);

        self.push_rule(rule_name.clone(), body);
        Ok(rule_name)
    }

    fn compile_schema_inner(
        &mut self,
        schema: &serde_json::Value,
        obj: &serde_json::Map<String, serde_json::Value>,
        ctx: &mut SchemaContext<'_>,
        depth: usize,
    ) -> Result<String, TokenizerError> {
        if let Some(const_val) = obj.get("const") {
            return self.compile_const_value(const_val);
        }

        if let Some(enum_val) = obj.get("enum") {
            let items = enum_val.as_array().ok_or_else(|| {
                TokenizerError::BadRequest("'enum' must be a non-empty array".into())
            })?;
            return self.compile_enum(items);
        }

        if let Some(branches) = obj.get("anyOf").or_else(|| obj.get("oneOf")) {
            let arr = branches.as_array().ok_or_else(|| {
                TokenizerError::BadRequest("'anyOf'/'oneOf' must be a non-empty array".into())
            })?;
            if arr.is_empty() {
                return Err(TokenizerError::BadRequest(
                    "'anyOf'/'oneOf' must contain at least one branch".into(),
                ));
            }
            let mut compiled = Vec::with_capacity(arr.len());
            for branch in arr {
                compiled.push(self.compile_schema(branch, ctx, depth + 1)?);
            }
            let rule = format!("any_{}", self.alloc_id());
            self.push_rule(rule.clone(), compiled.join(" | "));
            return Ok(rule);
        }

        if let Some(all_of) = obj.get("allOf") {
            let arr = all_of.as_array().ok_or_else(|| {
                TokenizerError::BadRequest("'allOf' must be a non-empty array".into())
            })?;
            if arr.is_empty() {
                return Err(TokenizerError::BadRequest(
                    "'allOf' must contain at least one subschema".into(),
                ));
            }
            if arr.len() == 1 {
                return self.compile_schema(&arr[0], ctx, depth + 1);
            }
            let merged = merge_all_of_objects(arr, ctx.root, &ctx.unguarded_refs, depth)?;
            return self.compile_object_schema(&merged, ctx, depth + 1);
        }

        if let Some(ty) = obj.get("type") {
            return match ty {
                serde_json::Value::String(kind) => {
                    self.compile_typed(kind, schema, obj, ctx, depth)
                }
                serde_json::Value::Array(kinds) => {
                    if kinds.is_empty() {
                        return Err(TokenizerError::BadRequest(
                            "'type' array must not be empty".into(),
                        ));
                    }
                    let mut alts = Vec::with_capacity(kinds.len());
                    for item in kinds {
                        let kind = item.as_str().ok_or_else(|| {
                            TokenizerError::BadRequest(
                                "'type' array entries must be strings".into(),
                            )
                        })?;
                        alts.push(self.compile_typed(kind, schema, obj, ctx, depth)?);
                    }
                    let rule = format!("union_{}", self.alloc_id());
                    self.push_rule(rule.clone(), alts.join(" | "));
                    Ok(rule)
                }
                _ => Err(TokenizerError::BadRequest(
                    "'type' must be a string or array of strings".into(),
                )),
            };
        }

        // Infer type when omitted from structural keywords.
        if obj.contains_key("properties")
            || obj.contains_key("required")
            || obj.contains_key("additionalProperties")
        {
            return self.compile_object_schema(schema, ctx, depth);
        }
        if obj.contains_key("items") || obj.contains_key("minItems") || obj.contains_key("maxItems")
        {
            return self.compile_array_schema(obj, ctx, depth);
        }
        if obj.contains_key("minLength")
            || obj.contains_key("maxLength")
            || obj.contains_key("pattern")
        {
            return self.compile_string_schema(obj);
        }
        if obj.contains_key("minimum")
            || obj.contains_key("maximum")
            || obj.contains_key("exclusiveMinimum")
            || obj.contains_key("exclusiveMaximum")
            || obj.contains_key("multipleOf")
        {
            return self.compile_numeric_schema(obj, false);
        }

        Ok(self.ensure_any_val().to_owned())
    }

    fn compile_typed(
        &mut self,
        kind: &str,
        schema: &serde_json::Value,
        obj: &serde_json::Map<String, serde_json::Value>,
        ctx: &mut SchemaContext<'_>,
        depth: usize,
    ) -> Result<String, TokenizerError> {
        match kind {
            "string" => self.compile_string_schema(obj),
            "integer" => self.compile_numeric_schema(obj, true),
            "number" => self.compile_numeric_schema(obj, false),
            "boolean" => Ok(self.ensure_bool_term().to_owned()),
            "null" => Ok(r#""null""#.to_owned()),
            "array" => self.compile_array_schema(obj, ctx, depth),
            "object" => self.compile_object_schema(schema, ctx, depth),
            other => Err(TokenizerError::BadRequest(format!(
                "unsupported JSON Schema type: '{other}'"
            ))),
        }
    }

    fn compile_string_schema(
        &mut self,
        obj: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<String, TokenizerError> {
        let min_len = parse_optional_usize(obj, "minLength")?;
        let max_len = parse_optional_usize(obj, "maxLength")?;
        if let (Some(lo), Some(hi)) = (min_len, max_len)
            && lo > hi
        {
            return Err(TokenizerError::BadRequest(format!(
                "minLength ({lo}) exceeds maxLength ({hi})"
            )));
        }

        let pattern = obj
            .get("pattern")
            .map(|v| {
                v.as_str()
                    .ok_or_else(|| TokenizerError::BadRequest("'pattern' must be a string".into()))
            })
            .transpose()?;

        let len_rx = match (min_len, max_len) {
            (None | Some(0), None) => None,
            (Some(lo), None) => Some(format!("/(?s:.){{{lo},}}/")),
            (None, Some(hi)) => Some(format!("/(?s:.){{0,{hi}}}/")),
            (Some(lo), Some(hi)) => Some(format!("/(?s:.){{{lo},{hi}}}/")),
        };

        let pat_rx = match pattern {
            None => None,
            Some(pat) => match json_schema_pattern_to_lark_regex(pat) {
                None => {
                    if min_len.is_some_and(|lo| lo > 0) {
                        return Err(TokenizerError::BadRequest(
                            "pattern matches only empty string while minLength > 0".into(),
                        ));
                    }
                    let rule = format!("s_{}", self.alloc_id());
                    self.push_rule(
                        rule.clone(),
                        format!("<[{TOKEN_ESCAPE_QUOTE}]> <[{TOKEN_ESCAPE_QUOTE}]>"),
                    );
                    return Ok(rule);
                }
                Some(rx) => Some(rx),
            },
        };

        let term_name = match (pat_rx, len_rx) {
            (None, None) => self.ensure_str_body().to_owned(),
            (Some(p), None) => {
                let name = format!("STR_{}", self.alloc_id());
                self.push_terminal(name.clone(), p);
                name
            }
            (None, Some(l)) => {
                let name = format!("STR_{}", self.alloc_id());
                self.push_terminal(name.clone(), l);
                name
            }
            (Some(p), Some(l)) => {
                let name = format!("STR_{}", self.alloc_id());
                self.push_terminal(name.clone(), format!("{p} & {l}"));
                name
            }
        };

        let rule = format!("s_{}", self.alloc_id());
        self.push_rule(
            rule.clone(),
            format!("<[{TOKEN_ESCAPE_QUOTE}]> {term_name} <[{TOKEN_ESCAPE_QUOTE}]>"),
        );
        Ok(rule)
    }

    fn compile_numeric_schema(
        &mut self,
        obj: &serde_json::Map<String, serde_json::Value>,
        is_integer: bool,
    ) -> Result<String, TokenizerError> {
        let mut spec = serde_json::Map::new();
        spec.insert(
            "type".to_owned(),
            serde_json::Value::String(if is_integer { "integer" } else { "number" }.to_owned()),
        );

        let mut has_constraint = false;
        for key in ["minimum", "maximum", "multipleOf"] {
            if let Some(val) = obj.get(key) {
                if !val.is_number() {
                    return Err(TokenizerError::BadRequest(format!(
                        "'{key}' must be a JSON number"
                    )));
                }
                if key == "multipleOf" && val.as_f64().is_some_and(|n| n <= 0.0) {
                    return Err(TokenizerError::BadRequest(
                        "'multipleOf' must be strictly positive".into(),
                    ));
                }
                spec.insert(key.to_owned(), val.clone());
                has_constraint = true;
            }
        }
        for key in ["exclusiveMinimum", "exclusiveMaximum"] {
            if let Some(val) = obj.get(key) {
                if !val.is_number() && !val.is_boolean() {
                    return Err(TokenizerError::BadRequest(format!(
                        "'{key}' must be a JSON number or boolean"
                    )));
                }
                spec.insert(key.to_owned(), val.clone());
                has_constraint = true;
            }
        }

        if let (Some(lo), Some(hi)) = (
            obj.get("minimum").and_then(serde_json::Value::as_f64),
            obj.get("maximum").and_then(serde_json::Value::as_f64),
        ) && lo > hi
        {
            return Err(TokenizerError::BadRequest(format!(
                "minimum ({lo}) exceeds maximum ({hi})"
            )));
        }

        if !has_constraint {
            return Ok(if is_integer {
                self.ensure_int_term().to_owned()
            } else {
                self.ensure_num_term().to_owned()
            });
        }

        let json_spec = serde_json::to_string(&serde_json::Value::Object(spec))
            .map_err(|err| TokenizerError::BadRequest(err.to_string()))?;
        let term = format!("NUM_{}", self.alloc_id());
        self.push_terminal(term.clone(), format!("%regex {json_spec}"));
        Ok(term)
    }

    fn compile_array_schema(
        &mut self,
        obj: &serde_json::Map<String, serde_json::Value>,
        ctx: &mut SchemaContext<'_>,
        depth: usize,
    ) -> Result<String, TokenizerError> {
        let min_items = parse_optional_usize(obj, "minItems")?.unwrap_or(0);
        let max_items = parse_optional_usize(obj, "maxItems")?;
        if let Some(max) = max_items
            && min_items > max
        {
            return Err(TokenizerError::BadRequest(format!(
                "minItems ({min_items}) exceeds maxItems ({max})"
            )));
        }

        if matches!(obj.get("items"), Some(serde_json::Value::Bool(false))) {
            if min_items > 0 {
                return Err(TokenizerError::BadRequest(
                    "array with items=false and minItems > 0 is unsatisfiable".into(),
                ));
            }
            return Ok(r#""[]""#.to_owned());
        }

        if max_items == Some(0) {
            return Ok(r#""[]""#.to_owned());
        }

        let elem = match obj.get("items") {
            Some(item_schema) => ctx.with_guarded_refs(|guarded_ctx| {
                self.compile_schema(item_schema, guarded_ctx, depth + 1)
            })?,
            None => self.ensure_any_val().to_owned(),
        };

        let rhs = match (min_items, max_items) {
            (0, None) => format!(r#""[" ({elem} ("," {elem})*)? "]""#),
            (0, Some(1)) => format!(r#""[" ({elem})? "]""#),
            (0, Some(max)) => format!(r#""[" ({elem} ("," {elem}){{0,{}}})? "]""#, max - 1),
            (1, None) => format!(r#""[" {elem} ("," {elem})* "]""#),
            (1, Some(1)) => format!(r#""[" {elem} "]""#),
            (min, None) => format!(r#""[" {elem} ("," {elem}){{{},}} "]""#, min - 1),
            (min, Some(max)) if min == max => {
                format!(r#""[" {elem} ("," {elem}){{{}}} "]""#, min - 1)
            }
            (min, Some(max)) => {
                format!(r#""[" {elem} ("," {elem}){{{},{}}} "]""#, min - 1, max - 1)
            }
        };

        let rule = format!("arr_{}", self.alloc_id());
        self.push_rule(rule.clone(), rhs);
        Ok(rule)
    }

    fn compile_object_schema(
        &mut self,
        schema: &serde_json::Value,
        ctx: &mut SchemaContext<'_>,
        depth: usize,
    ) -> Result<String, TokenizerError> {
        let obj = schema.as_object().ok_or_else(|| {
            TokenizerError::BadRequest("object schema must be a JSON object".into())
        })?;

        let props_map = parse_object_properties(obj)?;
        let required_set = parse_required_keys(obj)?;
        let extra_val_expr = self.compile_additional_properties(
            obj,
            obj.contains_key("properties"),
            required_set.is_empty(),
            ctx,
            depth,
        )?;
        let all_keys = collect_sorted_object_keys(obj, props_map, &required_set)?;
        let entries =
            self.compile_property_entries(&all_keys, props_map, &required_set, ctx, depth)?;
        let extra_kv_rule = extra_val_expr.map(|val| self.push_extra_kv_rule(&val));

        if entries.is_empty() {
            return Ok(self.emit_empty_object_rule(extra_kv_rule));
        }

        // Fast path: all properties required and no additionalProperties -> flat single rule
        // (maximal llguidance ff_tokens fast-forwarding).
        if extra_kv_rule.is_none() && entries.iter().all(|e| e.required) {
            return Ok(self.emit_all_required_object_rule(&entries));
        }

        Ok(self.emit_object_automaton(&entries, extra_kv_rule.as_deref()))
    }

    fn compile_additional_properties(
        &mut self,
        obj: &serde_json::Map<String, serde_json::Value>,
        has_properties_field: bool,
        required_empty: bool,
        ctx: &mut SchemaContext<'_>,
        depth: usize,
    ) -> Result<Option<String>, TokenizerError> {
        match obj.get("additionalProperties") {
            Some(serde_json::Value::Bool(false)) => Ok(None),
            Some(serde_json::Value::Bool(true)) => Ok(Some(self.ensure_any_val().to_owned())),
            Some(extra_schema) if extra_schema.is_object() => ctx
                .with_guarded_refs(|guarded_ctx| {
                    self.compile_schema(extra_schema, guarded_ctx, depth + 1)
                })
                .map(Some),
            Some(_) => Err(TokenizerError::BadRequest(
                "'additionalProperties' must be a boolean or schema object".into(),
            )),
            None if !has_properties_field && required_empty => {
                Ok(Some(self.ensure_any_val().to_owned()))
            }
            None => Ok(None),
        }
    }

    fn compile_property_entries(
        &mut self,
        all_keys: &[&str],
        props_map: Option<&serde_json::Map<String, serde_json::Value>>,
        required_set: &HashSet<&str>,
        ctx: &mut SchemaContext<'_>,
        depth: usize,
    ) -> Result<Vec<PropEntry>, TokenizerError> {
        let mut entries = Vec::with_capacity(all_keys.len());
        for &key in all_keys {
            let val_expr = match props_map.and_then(|m| m.get(key)) {
                Some(prop_schema) => ctx.with_guarded_refs(|guarded_ctx| {
                    self.compile_schema(prop_schema, guarded_ctx, depth + 1)
                })?,
                None => self.ensure_any_val().to_owned(),
            };
            let key_expr = format_object_key_lark(key);
            entries.push(PropEntry {
                required: required_set.contains(key),
                kv_expr: format!("{key_expr} {val_expr}"),
            });
        }
        Ok(entries)
    }

    fn push_extra_kv_rule(&mut self, extra_val: &str) -> String {
        let key_t = self.ensure_bare_key_term();
        let str_body = self.ensure_str_body();
        let rule = format!("ext_kv_{}", self.alloc_id());
        self.push_rule(
            rule.clone(),
            format!(
                r#"({key_t} | <[{TOKEN_ESCAPE_QUOTE}]> {str_body} <[{TOKEN_ESCAPE_QUOTE}]>) ":" {extra_val}"#
            ),
        );
        rule
    }

    fn emit_empty_object_rule(&mut self, extra_kv_rule: Option<String>) -> String {
        match extra_kv_rule {
            None => r#""{}""#.to_owned(),
            Some(ext) => {
                let rule = format!("obj_{}", self.alloc_id());
                self.push_rule(rule.clone(), format!(r#""{{" ({ext} ("," {ext})*)? "}}""#));
                rule
            }
        }
    }

    fn emit_all_required_object_rule(&mut self, entries: &[PropEntry]) -> String {
        let joined = entries
            .iter()
            .map(|e| e.kv_expr.as_str())
            .collect::<Vec<_>>()
            .join(r#" "," "#);
        let rule = format!("obj_{}", self.alloc_id());
        self.push_rule(rule.clone(), format!(r#""{{" {joined} "}}""#));
        rule
    }

    fn emit_object_automaton(
        &mut self,
        entries: &[PropEntry],
        extra_kv_rule: Option<&str>,
    ) -> String {
        // Linear 2N automaton:
        // - `none_i`: at index `i`, no prior property emitted yet (no leading comma).
        // - `some_i`: at index `i`, >=1 prior property emitted (comma required before next property).
        // Only emit reachable states so llguidance sees zero dead rules.
        let n = entries.len();
        let base_id = self.alloc_id();
        let (need_none, need_some) = compute_object_reachability(entries);

        let mut next_none = self.emit_automaton_tail(
            need_none[n],
            extra_kv_rule,
            format!("o{base_id}_n{n}"),
            false,
        );
        let mut next_some = self.emit_automaton_tail(
            need_some[n],
            extra_kv_rule,
            format!("o{base_id}_c{n}"),
            true,
        );

        for i in (0..n).rev() {
            let entry = &entries[i];
            let cur_some = self.emit_automaton_step(
                need_some[i],
                format!("o{base_id}_c{i}"),
                entry,
                true,
                next_some.as_deref(),
                next_some.as_deref(),
            );
            let cur_none = self.emit_automaton_step(
                need_none[i],
                format!("o{base_id}_n{i}"),
                entry,
                false,
                next_some.as_deref(),
                next_none.as_deref(),
            );
            next_none = cur_none;
            next_some = cur_some;
        }

        let entry_rule = next_none.expect("o_n0 is always emitted");
        let obj_rule = format!("obj_{base_id}");
        self.push_rule(obj_rule.clone(), format!(r#""{{" {entry_rule} "}}""#));
        obj_rule
    }

    fn emit_automaton_tail(
        &mut self,
        needed: bool,
        extra_kv_rule: Option<&str>,
        name: String,
        leading_comma: bool,
    ) -> Option<String> {
        if !needed {
            return None;
        }
        let ext = extra_kv_rule?;
        let rhs = if leading_comma {
            format!(r#"("," {ext})*"#)
        } else {
            format!(r#"({ext} ("," {ext})*)?"#)
        };
        self.push_rule(name.clone(), rhs);
        Some(name)
    }

    fn emit_automaton_step(
        &mut self,
        needed: bool,
        name: String,
        entry: &PropEntry,
        leading_comma: bool,
        next_some: Option<&str>,
        skip_target: Option<&str>,
    ) -> Option<String> {
        if !needed {
            return None;
        }
        let prefix = if leading_comma { r#""," "# } else { "" };
        let with_prop = match next_some {
            Some(tail) => format!("{prefix}{} {tail}", entry.kv_expr),
            None => format!("{prefix}{}", entry.kv_expr),
        };
        let rhs = if entry.required {
            with_prop
        } else {
            match skip_target {
                Some(tail) => format!("{with_prop} | {tail}"),
                None => format!(r#"{with_prop} | """#),
            }
        };
        self.push_rule(name.clone(), rhs);
        Some(name)
    }

    fn compile_enum(&mut self, items: &[serde_json::Value]) -> Result<String, TokenizerError> {
        if items.is_empty() {
            return Err(TokenizerError::BadRequest(
                "'enum' must contain at least one value".into(),
            ));
        }

        // Fast path: all-string enum -> single uppercase terminal inside `<[52]> ... <[52]>`.
        if items.iter().all(serde_json::Value::is_string) {
            let mut has_empty = false;
            let mut non_empty = Vec::new();
            let mut seen = HashSet::new();
            for item in items {
                let s = item.as_str().expect("checked string");
                if !seen.insert(s) {
                    continue;
                }
                if s.is_empty() {
                    has_empty = true;
                } else {
                    non_empty.push(lark_string_literal(s));
                }
            }
            let rule = format!("enum_{}", self.alloc_id());
            let rhs = match (has_empty, non_empty.is_empty()) {
                (true, true) => format!("<[{TOKEN_ESCAPE_QUOTE}]> <[{TOKEN_ESCAPE_QUOTE}]>"),
                (false, false) => {
                    let term = format!("ENUM_STR_{}", self.alloc_id());
                    self.push_terminal(term.clone(), non_empty.join(" | "));
                    format!("<[{TOKEN_ESCAPE_QUOTE}]> {term} <[{TOKEN_ESCAPE_QUOTE}]>")
                }
                (true, false) => {
                    let term = format!("ENUM_STR_{}", self.alloc_id());
                    self.push_terminal(term.clone(), non_empty.join(" | "));
                    format!(
                        "<[{TOKEN_ESCAPE_QUOTE}]> <[{TOKEN_ESCAPE_QUOTE}]> | <[{TOKEN_ESCAPE_QUOTE}]> {term} <[{TOKEN_ESCAPE_QUOTE}]>"
                    )
                }
                (false, true) => unreachable!("items is non-empty"),
            };
            self.push_rule(rule.clone(), rhs);
            return Ok(rule);
        }

        let mut alts = Vec::with_capacity(items.len());
        for item in items {
            alts.push(self.compile_const_value(item)?);
        }
        let rule = format!("enum_{}", self.alloc_id());
        self.push_rule(rule.clone(), alts.join(" | "));
        Ok(rule)
    }

    fn compile_const_value(&mut self, value: &serde_json::Value) -> Result<String, TokenizerError> {
        match value {
            serde_json::Value::Null => Ok(r#""null""#.to_owned()),
            serde_json::Value::Bool(true) => Ok(r#""true""#.to_owned()),
            serde_json::Value::Bool(false) => Ok(r#""false""#.to_owned()),
            serde_json::Value::Number(n) => Ok(lark_string_literal(&n.to_string())),
            serde_json::Value::String(s) => {
                let rule = format!("cstr_{}", self.alloc_id());
                let rhs = if s.is_empty() {
                    format!("<[{TOKEN_ESCAPE_QUOTE}]> <[{TOKEN_ESCAPE_QUOTE}]>")
                } else {
                    format!(
                        "<[{TOKEN_ESCAPE_QUOTE}]> {} <[{TOKEN_ESCAPE_QUOTE}]>",
                        lark_string_literal(s)
                    )
                };
                self.push_rule(rule.clone(), rhs);
                Ok(rule)
            }
            serde_json::Value::Array(items) => {
                if items.is_empty() {
                    return Ok(r#""[]""#.to_owned());
                }
                let mut parts = Vec::with_capacity(items.len());
                for item in items {
                    parts.push(self.compile_const_value(item)?);
                }
                let rule = format!("carr_{}", self.alloc_id());
                self.push_rule(
                    rule.clone(),
                    format!(r#""[" {} "]""#, parts.join(r#" "," "#)),
                );
                Ok(rule)
            }
            serde_json::Value::Object(map) => {
                if map.is_empty() {
                    return Ok(r#""{}""#.to_owned());
                }
                let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
                keys.sort_by(|a, b| {
                    a.to_ascii_lowercase()
                        .cmp(&b.to_ascii_lowercase())
                        .then_with(|| a.cmp(b))
                });
                let mut parts = Vec::with_capacity(keys.len());
                for key in keys {
                    let val = self.compile_const_value(&map[key])?;
                    parts.push(format!("{} {val}", format_object_key_lark(key)));
                }
                let rule = format!("cobj_{}", self.alloc_id());
                self.push_rule(
                    rule.clone(),
                    format!(r#""{{" {} "}}""#, parts.join(r#" "," "#)),
                );
                Ok(rule)
            }
        }
    }
}

struct PropEntry {
    required: bool,
    kv_expr: String,
}

fn parse_object_properties(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<Option<&serde_json::Map<String, serde_json::Value>>, TokenizerError> {
    match obj.get("properties") {
        Some(serde_json::Value::Object(map)) => Ok(Some(map)),
        Some(serde_json::Value::Null) | None => Ok(None),
        Some(_) => Err(TokenizerError::BadRequest(
            "'properties' must be a JSON object".into(),
        )),
    }
}

fn parse_required_keys(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<HashSet<&str>, TokenizerError> {
    let mut required_set = HashSet::new();
    let Some(req_val) = obj.get("required") else {
        return Ok(required_set);
    };
    let arr = req_val.as_array().ok_or_else(|| {
        TokenizerError::BadRequest("'required' must be an array of strings".into())
    })?;
    for item in arr {
        let name = item.as_str().ok_or_else(|| {
            TokenizerError::BadRequest("'required' entries must be strings".into())
        })?;
        required_set.insert(name);
    }
    Ok(required_set)
}

fn collect_sorted_object_keys<'a>(
    obj: &serde_json::Map<String, serde_json::Value>,
    props_map: Option<&'a serde_json::Map<String, serde_json::Value>>,
    required_set: &HashSet<&'a str>,
) -> Result<Vec<&'a str>, TokenizerError> {
    let mut all_keys: Vec<&'a str> = Vec::new();
    if let Some(props) = props_map {
        all_keys.extend(props.keys().map(String::as_str));
    }
    let forbid_extra = matches!(
        obj.get("additionalProperties"),
        Some(serde_json::Value::Bool(false))
    );
    for &req_key in required_set {
        if props_map.is_none_or(|m| !m.contains_key(req_key)) {
            if forbid_extra {
                return Err(TokenizerError::BadRequest(format!(
                    "required property '{req_key}' is missing from properties while additionalProperties=false"
                )));
            }
            all_keys.push(req_key);
        }
    }

    // Case-insensitive dictsort ordering (matching minijinja `dictsort`).
    all_keys.sort_by(|a, b| {
        a.to_ascii_lowercase()
            .cmp(&b.to_ascii_lowercase())
            .then_with(|| a.cmp(b))
    });
    all_keys.dedup();
    Ok(all_keys)
}

fn compute_object_reachability(entries: &[PropEntry]) -> (Vec<bool>, Vec<bool>) {
    let n = entries.len();
    let mut need_none = vec![false; n + 1];
    let mut need_some = vec![false; n + 1];
    need_none[0] = true;

    for i in 0..n {
        if need_none[i] {
            need_some[i + 1] = true;
            if !entries[i].required {
                need_none[i + 1] = true;
            }
        }
        if need_some[i] {
            need_some[i + 1] = true;
        }
    }
    (need_none, need_some)
}

fn format_object_key_lark(key: &str) -> String {
    let is_safe_bare = !key.is_empty()
        && !key.starts_with('"')
        && !key.starts_with(char::is_whitespace)
        && !key.ends_with(char::is_whitespace)
        && !key.bytes().any(|b| {
            b.is_ascii_control() || matches!(b, b'{' | b'}' | b'[' | b']' | b',' | b':' | b'"')
        });

    if is_safe_bare {
        lark_string_literal(&format!("{key}:"))
    } else if key.is_empty() {
        format!(r#"<[{TOKEN_ESCAPE_QUOTE}]> <[{TOKEN_ESCAPE_QUOTE}]> ":""#)
    } else {
        format!(
            r#"<[{TOKEN_ESCAPE_QUOTE}]> {} <[{TOKEN_ESCAPE_QUOTE}]> ":""#,
            lark_string_literal(key)
        )
    }
}

fn lark_string_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str(r#"\""#),
            '\\' => out.push_str(r#"\\"#),
            '\n' => out.push_str(r#"\n"#),
            '\r' => out.push_str(r#"\r"#),
            '\t' => out.push_str(r#"\t"#),
            c if (c as u32) < 0x20 || c == '\x7f' => {
                let _ = write!(out, r#"\x{:02x}"#, c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_schema_pattern_to_lark_regex(pattern: &str) -> Option<String> {
    let branches = split_top_level_alternation(pattern);
    let converted: Vec<String> = branches
        .into_iter()
        .map(convert_pattern_branch_to_body)
        .collect();

    if converted.iter().all(String::is_empty) {
        return None;
    }

    let body = if converted.len() == 1 {
        converted.into_iter().next().expect("checked len == 1")
    } else {
        converted
            .into_iter()
            .map(|branch| format!("(?:{branch})"))
            .collect::<Vec<_>>()
            .join("|")
    };
    Some(format!("/{body}/"))
}

fn convert_pattern_branch_to_body(branch: &str) -> String {
    let mut s = branch;
    let anchored_start = if let Some(rest) = s.strip_prefix('^') {
        s = rest;
        true
    } else {
        false
    };
    let anchored_end = if s.ends_with('$') && !is_escaped_tail(s) {
        s = &s[..s.len() - 1];
        true
    } else {
        false
    };

    let escaped = escape_regex_for_lark(s);
    if anchored_start && anchored_end {
        return escaped;
    }
    if escaped.is_empty() {
        return "(?s:.*)".to_owned();
    }

    let mut body = String::with_capacity(escaped.len() + 20);
    if !anchored_start {
        body.push_str("(?s:.*)");
    }
    body.push('(');
    body.push_str(&escaped);
    body.push(')');
    if !anchored_end {
        body.push_str("(?s:.*)");
    }
    body
}

fn split_top_level_alternation(pattern: &str) -> Vec<&str> {
    let mut branches = Vec::new();
    let mut start = 0usize;
    let mut paren_depth = 0usize;
    let mut in_char_class = false;
    let mut char_class_state = 0u8;
    let mut escaped = false;

    for (idx, ch) in pattern.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if in_char_class {
            if ch == '^' && char_class_state == 0 {
                char_class_state = 1;
            } else if ch == ']' && char_class_state == 2 {
                in_char_class = false;
            } else {
                char_class_state = 2;
            }
            continue;
        }
        match ch {
            '[' => {
                in_char_class = true;
                char_class_state = 0;
            }
            '(' => paren_depth += 1,
            ')' => paren_depth = paren_depth.saturating_sub(1),
            '|' if paren_depth == 0 => {
                branches.push(&pattern[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    branches.push(&pattern[start..]);
    branches
}

fn is_escaped_tail(s: &str) -> bool {
    let before_last = &s[..s.len() - 1];
    let backslashes = before_last
        .bytes()
        .rev()
        .take_while(|&b| b == b'\\')
        .count();
    backslashes % 2 == 1
}

fn escape_regex_for_lark(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut escaped = false;
    for ch in s.chars() {
        if escaped {
            match ch {
                '\n' => out.push('n'),
                '\r' => out.push('r'),
                '\0' => out.push_str("x00"),
                _ => out.push(ch),
            }
            escaped = false;
        } else {
            match ch {
                '\\' => {
                    out.push('\\');
                    escaped = true;
                }
                '/' => out.push_str(r#"\/"#),
                '\n' => out.push_str(r#"\n"#),
                '\r' => out.push_str(r#"\r"#),
                '\0' => out.push_str(r#"\x00"#),
                _ => out.push(ch),
            }
        }
    }
    out
}

fn parse_optional_usize(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<Option<usize>, TokenizerError> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    let n = val.as_u64().ok_or_else(|| {
        TokenizerError::BadRequest(format!("'{key}' must be a non-negative integer"))
    })?;
    usize::try_from(n)
        .map(Some)
        .map_err(|_| TokenizerError::BadRequest(format!("'{key}' exceeds platform integer range")))
}

fn resolve_json_pointer<'a>(
    root: &'a serde_json::Value,
    pointer: &str,
) -> Result<&'a serde_json::Value, TokenizerError> {
    let Some(rest) = pointer.strip_prefix("#/") else {
        return Err(TokenizerError::BadRequest(format!(
            "unsupported $ref '{pointer}': only internal '#/...' JSON Pointers are supported"
        )));
    };
    let mut current = root;
    for segment in rest.split('/') {
        let decoded = segment.replace("~1", "/").replace("~0", "~");
        current = match current {
            serde_json::Value::Object(map) => map.get(&decoded).ok_or_else(|| {
                TokenizerError::BadRequest(format!("unresolvable $ref '{pointer}'"))
            })?,
            serde_json::Value::Array(arr) => {
                let idx: usize = decoded.parse().map_err(|_| {
                    TokenizerError::BadRequest(format!("invalid array index in $ref '{pointer}'"))
                })?;
                arr.get(idx).ok_or_else(|| {
                    TokenizerError::BadRequest(format!("out-of-bounds index in $ref '{pointer}'"))
                })?
            }
            _ => {
                return Err(TokenizerError::BadRequest(format!(
                    "unresolvable $ref '{pointer}'"
                )));
            }
        };
    }
    Ok(current)
}

struct AllOfMergeState {
    properties: serde_json::Map<String, serde_json::Value>,
    required: Vec<serde_json::Value>,
    additional: Option<serde_json::Value>,
}

fn merge_all_of_objects(
    branches: &[serde_json::Value],
    root: &serde_json::Value,
    outer_unguarded_refs: &HashSet<String>,
    depth: usize,
) -> Result<serde_json::Value, TokenizerError> {
    let mut state = AllOfMergeState {
        properties: serde_json::Map::new(),
        required: Vec::new(),
        additional: None,
    };
    let mut active_refs = outer_unguarded_refs.clone();

    for branch in branches {
        merge_all_of_branch(branch, root, &mut state, &mut active_refs, depth + 1)?;
    }

    let mut merged = serde_json::Map::new();
    merged.insert(
        "type".to_owned(),
        serde_json::Value::String("object".to_owned()),
    );
    merged.insert(
        "properties".to_owned(),
        serde_json::Value::Object(state.properties),
    );
    if !state.required.is_empty() {
        merged.insert(
            "required".to_owned(),
            serde_json::Value::Array(state.required),
        );
    }
    if let Some(ap) = state.additional {
        merged.insert("additionalProperties".to_owned(), ap);
    }
    Ok(serde_json::Value::Object(merged))
}

fn merge_all_of_branch(
    branch: &serde_json::Value,
    root: &serde_json::Value,
    state: &mut AllOfMergeState,
    active_refs: &mut HashSet<String>,
    depth: usize,
) -> Result<(), TokenizerError> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(TokenizerError::BadRequest(format!(
            "JSON Schema nesting depth exceeds limit ({MAX_SCHEMA_DEPTH})"
        )));
    }

    let mut resolved = branch;
    let mut pushed_refs: Vec<String> = Vec::new();
    while let Some(ref_val) = resolved.as_object().and_then(|m| m.get("$ref")) {
        let ptr = ref_val.as_str().ok_or_else(|| {
            TokenizerError::BadRequest("$ref must be a JSON Pointer string".into())
        })?;
        if !active_refs.insert(ptr.to_owned()) {
            return Err(TokenizerError::BadRequest(format!(
                "cyclic $ref detected in allOf: '{ptr}'"
            )));
        }
        pushed_refs.push(ptr.to_owned());
        resolved = resolve_json_pointer(root, ptr)?;
    }

    let result = merge_resolved_all_of_object(resolved, root, state, active_refs, depth);
    for ptr in pushed_refs {
        active_refs.remove(&ptr);
    }
    result
}

fn merge_resolved_all_of_object(
    resolved: &serde_json::Value,
    root: &serde_json::Value,
    state: &mut AllOfMergeState,
    active_refs: &mut HashSet<String>,
    depth: usize,
) -> Result<(), TokenizerError> {
    let obj = resolved.as_object().ok_or_else(|| {
        TokenizerError::BadRequest("allOf branches must be JSON Schema objects".into())
    })?;
    if let Some(ty) = obj.get("type")
        && ty.as_str() != Some("object")
    {
        return Err(TokenizerError::BadRequest(
            "multi-branch allOf is only supported for object schemas".into(),
        ));
    }

    merge_nested_all_of(obj, root, state, active_refs, depth)?;
    merge_all_of_properties(obj, &mut state.properties)?;
    merge_all_of_required(obj, &mut state.required)?;
    merge_all_of_additional(obj, &mut state.additional)?;
    Ok(())
}

fn merge_nested_all_of(
    obj: &serde_json::Map<String, serde_json::Value>,
    root: &serde_json::Value,
    state: &mut AllOfMergeState,
    active_refs: &mut HashSet<String>,
    depth: usize,
) -> Result<(), TokenizerError> {
    let Some(nested) = obj.get("allOf") else {
        return Ok(());
    };
    let nested_arr = nested
        .as_array()
        .ok_or_else(|| TokenizerError::BadRequest("'allOf' must be a non-empty array".into()))?;
    if nested_arr.is_empty() {
        return Err(TokenizerError::BadRequest(
            "'allOf' must contain at least one subschema".into(),
        ));
    }
    for sub in nested_arr {
        merge_all_of_branch(sub, root, state, active_refs, depth + 1)?;
    }
    Ok(())
}

fn merge_all_of_properties(
    obj: &serde_json::Map<String, serde_json::Value>,
    properties: &mut serde_json::Map<String, serde_json::Value>,
) -> Result<(), TokenizerError> {
    let Some(props_val) = obj.get("properties") else {
        return Ok(());
    };
    if props_val.is_null() {
        return Ok(());
    }
    let props = props_val
        .as_object()
        .ok_or_else(|| TokenizerError::BadRequest("'properties' must be a JSON object".into()))?;
    for (k, v) in props {
        match properties.get(k) {
            Some(existing) if existing != v => {
                return Err(TokenizerError::BadRequest(format!(
                    "conflicting duplicate property '{k}' in allOf"
                )));
            }
            Some(_) => {}
            None => {
                properties.insert(k.clone(), v.clone());
            }
        }
    }
    Ok(())
}

fn merge_all_of_required(
    obj: &serde_json::Map<String, serde_json::Value>,
    required: &mut Vec<serde_json::Value>,
) -> Result<(), TokenizerError> {
    let Some(req_val) = obj.get("required") else {
        return Ok(());
    };
    let req = req_val.as_array().ok_or_else(|| {
        TokenizerError::BadRequest("'required' must be an array of strings".into())
    })?;
    for r in req {
        if !r.is_string() {
            return Err(TokenizerError::BadRequest(
                "'required' entries must be strings".into(),
            ));
        }
        if !required.contains(r) {
            required.push(r.clone());
        }
    }
    Ok(())
}

fn merge_all_of_additional(
    obj: &serde_json::Map<String, serde_json::Value>,
    additional: &mut Option<serde_json::Value>,
) -> Result<(), TokenizerError> {
    let Some(ap) = obj.get("additionalProperties") else {
        return Ok(());
    };
    if !ap.is_boolean() && !ap.is_object() {
        return Err(TokenizerError::BadRequest(
            "'additionalProperties' must be a boolean or schema object".into(),
        ));
    }
    *additional = Some(merge_additional_properties(additional.take(), ap)?);
    Ok(())
}

fn merge_additional_properties(
    existing: Option<serde_json::Value>,
    incoming: &serde_json::Value,
) -> Result<serde_json::Value, TokenizerError> {
    match (existing, incoming) {
        (Some(serde_json::Value::Bool(false)), _) | (_, serde_json::Value::Bool(false)) => {
            Ok(serde_json::Value::Bool(false))
        }
        (None, ap) | (Some(serde_json::Value::Bool(true)), ap) => Ok(ap.clone()),
        (Some(prev), serde_json::Value::Bool(true)) => Ok(prev),
        (Some(prev), next) if prev == *next => Ok(prev),
        (Some(_), _) => Err(TokenizerError::BadRequest(
            "conflicting additionalProperties schemas in allOf".into(),
        )),
    }
}
