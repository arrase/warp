use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt::Write;
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};
use warp_ffi::{LlgMatcherGuard, LlgTokenizerHandle};

use crate::chat::ToolDefinition;
use crate::error::TokenizerError;

pub const DEFAULT_MATCHER_CACHE_CAPACITY: usize = 64;
pub const TOOL_CHOICE_NONE_BIAS: f32 = -100.0;
pub const CACHE_TAG_JSON_SCHEMA: u8 = 1;
pub const CACHE_TAG_LARK: u8 = 2;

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

pub struct LruMatcherCache {
    capacity: usize,
    entries: HashMap<[u8; 32], Arc<LlgMatcherGuard>>,
    order: VecDeque<[u8; 32]>,
}

impl LruMatcherCache {
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            entries: HashMap::with_capacity(capacity),
            order: VecDeque::with_capacity(capacity),
        }
    }

    pub fn get(&mut self, key: &[u8; 32]) -> Option<Arc<LlgMatcherGuard>> {
        let entry = self.entries.get(key).map(Arc::clone)?;
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(*key);
        Some(entry)
    }

    pub fn insert(&mut self, key: [u8; 32], matcher: Arc<LlgMatcherGuard>) {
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

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

pub fn hash_spec(mode_tag: u8, spec: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([mode_tag]);
    hasher.update(spec.as_bytes());
    hasher.finalize().into()
}

pub fn canonical_json_string(value: &serde_json::Value) -> Result<String, TokenizerError> {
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

pub fn validate_tool_name(name: &str) -> Result<(), TokenizerError> {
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

pub fn compile_or_clone_cached<F>(
    cache: &Mutex<LruMatcherCache>,
    mode_tag: u8,
    spec: &str,
    compile_fn: F,
) -> Result<LlgMatcherGuard, TokenizerError>
where
    F: FnOnce(&str) -> Result<LlgMatcherGuard, TokenizerError>,
{
    let key = hash_spec(mode_tag, spec);
    let cached = cache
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

    cache
        .lock()
        .expect("grammar cache mutex poisoned")
        .insert(key, compiled);

    Ok(cloned)
}

pub fn compile_response_format_shared(
    llg_tokenizer: &LlgTokenizerHandle,
    cache: &Mutex<LruMatcherCache>,
    format: &ResponseFormat,
    grammar_after_thought: bool,
) -> Result<CompiledGrammar, TokenizerError> {
    let schema_str = match format {
        ResponseFormat::Text => {
            return Ok(CompiledGrammar {
                matcher: None,
                lazy_tool_trigger: false,
                grammar_after_thought,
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

    let matcher = compile_or_clone_cached(cache, CACHE_TAG_JSON_SCHEMA, &schema_str, |spec| {
        llg_tokenizer
            .new_json_schema_matcher(spec)
            .map_err(TokenizerError::BadRequest)
    })?;

    Ok(CompiledGrammar {
        matcher: Some(matcher),
        lazy_tool_trigger: false,
        grammar_after_thought,
        extra_logit_biases: Vec::new(),
    })
}

pub(crate) fn select_and_validate_tools<'a>(
    tools: &'a [ToolDefinition],
    tool_choice: &ToolChoice,
) -> Result<Vec<&'a ToolDefinition>, TokenizerError> {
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
    Ok(selected)
}

pub(crate) fn lark_string_literal(s: &str) -> String {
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

pub(crate) fn parse_optional_usize(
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

#[derive(Default)]
pub(crate) struct LarkGrammarWriter {
    rules: Vec<(String, String)>,
    terminals: Vec<(String, String)>,
    next_id: usize,
}

impl LarkGrammarWriter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn alloc_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub(crate) fn push_rule(&mut self, name: String, rhs: String) {
        self.rules.push((name, rhs));
    }

    pub(crate) fn push_terminal(&mut self, name: String, rhs: String) {
        self.terminals.push((name, rhs));
    }

    pub(crate) fn finish_tool_calls(
        mut self,
        call_rules: &[String],
        parallel_tool_calls: bool,
    ) -> String {
        let start_rhs = if call_rules.len() == 1 {
            if parallel_tool_calls {
                format!("{}+", call_rules[0])
            } else {
                call_rules[0].clone()
            }
        } else {
            self.push_rule("tool_call".to_owned(), call_rules.join(" | "));
            if parallel_tool_calls {
                "tool_call+".to_owned()
            } else {
                "tool_call".to_owned()
            }
        };
        self.finish(start_rhs)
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
}

pub(crate) type ToolParamsObject<'a> = (
    &'a serde_json::Value,
    &'a serde_json::Map<String, serde_json::Value>,
);

pub(crate) fn validate_tool_parameters_object(
    tool: &ToolDefinition,
) -> Result<Option<ToolParamsObject<'_>>, TokenizerError> {
    let Some(params) = &tool.function.parameters else {
        return Ok(None);
    };
    if params.is_null() {
        return Ok(None);
    }
    let obj = params.as_object().ok_or_else(|| {
        TokenizerError::BadRequest(format!(
            "tool '{}' parameters must be a JSON Schema object",
            tool.function.name
        ))
    })?;
    if obj.is_empty() {
        return Ok(None);
    }
    if let Some(ty) = obj.get("type")
        && ty.as_str() != Some("object")
    {
        return Err(TokenizerError::BadRequest(format!(
            "tool '{}' parameters root type must be 'object'",
            tool.function.name
        )));
    }
    Ok(Some((params, obj)))
}

pub(crate) fn parse_object_properties(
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

pub(crate) fn parse_required_keys(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<(HashSet<&str>, Vec<&str>), TokenizerError> {
    let mut required_set = HashSet::new();
    let mut required_order = Vec::new();
    let Some(req_val) = obj.get("required") else {
        return Ok((required_set, required_order));
    };
    let arr = req_val.as_array().ok_or_else(|| {
        TokenizerError::BadRequest("'required' must be an array of strings".into())
    })?;
    for item in arr {
        let name = item.as_str().ok_or_else(|| {
            TokenizerError::BadRequest("'required' entries must be strings".into())
        })?;
        if required_set.insert(name) {
            required_order.push(name);
        }
    }
    Ok((required_set, required_order))
}

pub(crate) fn collect_object_keys_in_order<'a>(
    obj: &serde_json::Map<String, serde_json::Value>,
    props_map: Option<&'a serde_json::Map<String, serde_json::Value>>,
    required_order: &[&'a str],
) -> Result<Vec<&'a str>, TokenizerError> {
    let forbid_extra = matches!(
        obj.get("additionalProperties"),
        Some(serde_json::Value::Bool(false))
    );
    let mut keys: Vec<&'a str> = Vec::new();
    if let Some(props) = props_map {
        keys.extend(props.keys().map(String::as_str));
    }
    for &req_key in required_order {
        if props_map.is_none_or(|m| !m.contains_key(req_key)) {
            if forbid_extra {
                return Err(TokenizerError::BadRequest(format!(
                    "required property '{req_key}' is missing from properties while additionalProperties=false"
                )));
            }
            keys.push(req_key);
        }
    }
    Ok(keys)
}

pub(crate) enum StringLarkConstraint {
    EmptyOnly,
    Regexes {
        pat_rx: Option<String>,
        len_rx: Option<String>,
    },
}

pub(crate) fn parse_string_lark_constraint(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<StringLarkConstraint, TokenizerError> {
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
                return Ok(StringLarkConstraint::EmptyOnly);
            }
            Some(rx) => Some(rx),
        },
    };

    Ok(StringLarkConstraint::Regexes { pat_rx, len_rx })
}
