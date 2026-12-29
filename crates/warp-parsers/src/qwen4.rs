use std::borrow::Cow;
use std::collections::BTreeMap;

use serde_json::Value;

use crate::ParsedDelta;
use crate::gemma4::push_json_escaped;
use crate::utf8::Utf8StreamDecoder;

pub const TOKEN_ENDOFTEXT: i32 = 248_044;
pub const TOKEN_IM_END: i32 = 248_046;
pub const TOKEN_TOOL_CALL_OPEN: i32 = 248_058;
pub const TOKEN_TOOL_CALL_CLOSE: i32 = 248_059;
pub const TOKEN_THINK_OPEN: i32 = 248_068;
pub const TOKEN_THINK_CLOSE: i32 = 248_069;

const FUNC_OPEN_PREFIX: &str = "<function=";
const FUNC_CLOSE_TAG: &str = "</function>";
const PARAM_OPEN_PREFIX: &str = "<parameter=";
const PARAM_CLOSE_TAG: &str = "</parameter>";
const NL_PARAM_CLOSE_TAG: &str = "\n</parameter>";
const MAX_TAG_HEADER_BYTES: usize = 512;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Qwen4ToolStreamMode {
    #[default]
    HoldbackStreaming,
    ParameterBuffered,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Qwen4ParamType {
    String,
    Integer,
    Number,
    Boolean,
    Object,
    Array,
    Null,
    #[default]
    Any,
}

impl Qwen4ParamType {
    pub fn from_type_name(name: &str) -> Self {
        if name.eq_ignore_ascii_case("string") {
            Self::String
        } else if name.eq_ignore_ascii_case("integer") {
            Self::Integer
        } else if name.eq_ignore_ascii_case("number") {
            Self::Number
        } else if name.eq_ignore_ascii_case("boolean") {
            Self::Boolean
        } else if name.eq_ignore_ascii_case("object") {
            Self::Object
        } else if name.eq_ignore_ascii_case("array") {
            Self::Array
        } else if name.eq_ignore_ascii_case("null") {
            Self::Null
        } else {
            Self::Any
        }
    }

    pub fn from_json_schema(schema: &Value) -> Self {
        let Some(obj) = schema.as_object() else {
            return Self::Any;
        };

        if let Some(direct) = obj.get("type") {
            if let Some(s) = direct.as_str() {
                return Self::from_type_name(s);
            }
            if let Some(arr) = direct.as_array()
                && !arr.is_empty()
            {
                return arr
                    .iter()
                    .filter_map(Value::as_str)
                    .find(|s| !s.eq_ignore_ascii_case("null"))
                    .map_or(Self::Null, Self::from_type_name);
            }
        }

        for union_key in ["anyOf", "oneOf"] {
            if let Some(choices) = obj.get(union_key).and_then(Value::as_array) {
                return choices
                    .iter()
                    .map(Self::from_json_schema)
                    .find(|&kind| !matches!(kind, Self::Any | Self::Null))
                    .unwrap_or(Self::Any);
            }
        }

        if obj.contains_key("properties") {
            return Self::Object;
        }
        if obj.contains_key("items") {
            return Self::Array;
        }
        if let Some(values) = obj.get("enum").and_then(Value::as_array) {
            return infer_enum_param_type(values);
        }

        Self::Any
    }
}

pub type Qwen4ToolParamSchemas = BTreeMap<String, BTreeMap<String, Qwen4ParamType>>;

/// Extract parameter `name -> Qwen4ParamType` mappings from an OpenAI function
/// `parameters` JSON Schema object (`{"type": "object", "properties": {...}}`).
pub fn param_types_from_schema(parameters: &Value) -> BTreeMap<String, Qwen4ParamType> {
    let Some(props) = parameters.get("properties").and_then(Value::as_object) else {
        return BTreeMap::new();
    };
    props
        .iter()
        .map(|(name, prop_schema)| (name.clone(), Qwen4ParamType::from_json_schema(prop_schema)))
        .collect()
}

/// Build `Qwen4ToolParamSchemas` from `(function_name, parameters_schema)` pairs.
pub fn build_tool_param_schemas<'a>(
    tools: impl IntoIterator<Item = (&'a str, Option<&'a Value>)>,
) -> Qwen4ToolParamSchemas {
    let mut schemas = Qwen4ToolParamSchemas::new();
    for (name, params) in tools {
        if let Some(params_schema) = params {
            let props = param_types_from_schema(params_schema);
            if !props.is_empty() {
                schemas.insert(name.to_owned(), props);
            }
        }
    }
    schemas
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Qwen4ParserConfig {
    pub prompt_opens_thought: bool,
    pub tools_enabled: bool,
    pub tool_param_schemas: Qwen4ToolParamSchemas,
    pub stream_mode: Qwen4ToolStreamMode,
}

#[derive(Debug)]
struct BufferedParam {
    key: String,
    param_type: Qwen4ParamType,
    leading_nl_pending: bool,
    raw_value: String,
}

#[derive(Debug)]
enum ToolSubState {
    FunctionHeader {
        buf: String,
    },
    ExpectParamOrEnd {
        buf: String,
    },
    InParamValueStreaming {
        leading_nl_pending: bool,
        holdback: String,
    },
    InParamValueBuffered(BufferedParam),
    AfterFunctionClose,
    Discard,
}

#[derive(Debug, Default)]
struct ToolCallMeta {
    index: Option<u32>,
    name: String,
    param_count: u32,
}

#[derive(Debug)]
struct ToolCallState {
    meta: ToolCallMeta,
    sub_state: ToolSubState,
}

impl ToolCallState {
    fn new() -> Self {
        Self {
            meta: ToolCallMeta::default(),
            sub_state: ToolSubState::FunctionHeader { buf: String::new() },
        }
    }
}

enum SubStateAction {
    Wait,
    Transition(ToolSubState, Option<String>),
}

#[derive(Debug)]
enum ParserState {
    InThought,
    Answer,
    InterstitialWs { ws_buf: String },
    InToolCall(ToolCallState),
}

#[derive(Debug)]
pub struct Qwen4StreamParser {
    cfg: Qwen4ParserConfig,
    state: ParserState,
    utf8: Utf8StreamDecoder,
    next_call_index: u32,
    completed_tool_calls: u32,
    incomplete_tool_call: bool,
    last_token_was_framing: bool,
}

impl Qwen4StreamParser {
    pub fn new(cfg: Qwen4ParserConfig) -> Self {
        let state = if cfg.prompt_opens_thought {
            ParserState::InThought
        } else {
            ParserState::Answer
        };
        Self {
            cfg,
            state,
            utf8: Utf8StreamDecoder::new(),
            next_call_index: 0,
            completed_tool_calls: 0,
            incomplete_tool_call: false,
            last_token_was_framing: false,
        }
    }

    pub fn completed_tool_calls(&self) -> u32 {
        self.completed_tool_calls
    }

    pub fn has_incomplete_tool_call(&self) -> bool {
        self.incomplete_tool_call
    }

    pub fn in_thought(&self) -> bool {
        matches!(self.state, ParserState::InThought)
    }

    pub fn was_control_or_framing(&self) -> bool {
        self.last_token_was_framing
    }

    pub fn push_token(&mut self, token_id: i32, raw_bytes: &[u8], out: &mut Vec<ParsedDelta>) {
        self.last_token_was_framing = false;
        if is_stop_token(token_id) {
            self.last_token_was_framing = true;
            return;
        }

        match &mut self.state {
            ParserState::InThought => self.handle_thought_token(token_id, raw_bytes, out),
            ParserState::Answer => self.handle_answer_token(token_id, raw_bytes, out),
            ParserState::InterstitialWs { .. } => {
                self.handle_interstitial_ws_token(token_id, raw_bytes, out);
            }
            ParserState::InToolCall(_) => self.handle_tool_call_token(token_id, raw_bytes, out),
        }
    }

    pub fn finish(&mut self, out: &mut Vec<ParsedDelta>) {
        match std::mem::replace(&mut self.state, ParserState::Answer) {
            ParserState::InThought => {
                self.flush_utf8_reasoning(out);
                self.state = ParserState::InThought;
            }
            ParserState::Answer => {
                self.flush_utf8_content(out);
            }
            ParserState::InterstitialWs { ws_buf } => {
                if !self.utf8.is_empty() {
                    let mut combined = ws_buf;
                    self.utf8.finish(&mut combined);
                    if !combined.is_empty() {
                        out.push(ParsedDelta::Content(combined));
                    }
                }
            }
            ParserState::InToolCall(tc) => {
                self.utf8.clear();
                if !matches!(tc.sub_state, ToolSubState::AfterFunctionClose) {
                    self.incomplete_tool_call = true;
                }
            }
        }
    }

    fn handle_thought_token(
        &mut self,
        token_id: i32,
        raw_bytes: &[u8],
        out: &mut Vec<ParsedDelta>,
    ) {
        match token_id {
            TOKEN_THINK_CLOSE => {
                self.last_token_was_framing = true;
                self.flush_utf8_reasoning(out);
                self.state = ParserState::InterstitialWs {
                    ws_buf: String::new(),
                };
            }
            TOKEN_THINK_OPEN => {
                self.last_token_was_framing = true;
            }
            _ => {
                self.push_reasoning_bytes(raw_bytes, out);
            }
        }
    }

    fn handle_answer_token(&mut self, token_id: i32, raw_bytes: &[u8], out: &mut Vec<ParsedDelta>) {
        match token_id {
            TOKEN_THINK_OPEN => {
                self.last_token_was_framing = true;
                self.flush_utf8_content(out);
                self.state = ParserState::InThought;
            }
            TOKEN_THINK_CLOSE => {
                self.last_token_was_framing = true;
                self.flush_utf8_content(out);
                self.state = ParserState::InterstitialWs {
                    ws_buf: String::new(),
                };
            }
            TOKEN_TOOL_CALL_OPEN if self.cfg.tools_enabled => {
                self.last_token_was_framing = true;
                self.flush_utf8_content(out);
                self.state = ParserState::InToolCall(ToolCallState::new());
            }
            TOKEN_TOOL_CALL_CLOSE if self.cfg.tools_enabled => {
                self.last_token_was_framing = true;
                self.flush_utf8_content(out);
                self.state = ParserState::InterstitialWs {
                    ws_buf: String::new(),
                };
            }
            _ => {
                self.push_content_bytes(raw_bytes, out);
            }
        }
    }

    fn handle_interstitial_ws_token(
        &mut self,
        token_id: i32,
        raw_bytes: &[u8],
        out: &mut Vec<ParsedDelta>,
    ) {
        match token_id {
            TOKEN_THINK_OPEN => {
                self.last_token_was_framing = true;
                self.flush_interstitial_dangling_utf8(out);
                self.state = ParserState::InThought;
            }
            TOKEN_THINK_CLOSE => {
                self.last_token_was_framing = true;
                self.flush_interstitial_dangling_utf8(out);
                self.state = ParserState::InterstitialWs {
                    ws_buf: String::new(),
                };
            }
            TOKEN_TOOL_CALL_OPEN if self.cfg.tools_enabled => {
                self.last_token_was_framing = true;
                self.flush_interstitial_dangling_utf8(out);
                self.state = ParserState::InToolCall(ToolCallState::new());
            }
            TOKEN_TOOL_CALL_CLOSE if self.cfg.tools_enabled => {
                self.last_token_was_framing = true;
                self.flush_interstitial_dangling_utf8(out);
                self.state = ParserState::InterstitialWs {
                    ws_buf: String::new(),
                };
            }
            _ => {
                let mut decoded = String::new();
                self.utf8.push_bytes(raw_bytes, &mut decoded);
                if decoded.is_empty() {
                    self.last_token_was_framing = true;
                    return;
                }
                let ParserState::InterstitialWs { ws_buf } = &mut self.state else {
                    return;
                };
                if decoded.chars().all(char::is_whitespace) {
                    ws_buf.push_str(&decoded);
                    self.last_token_was_framing = true;
                } else {
                    let mut combined = std::mem::take(ws_buf);
                    combined.push_str(&decoded);
                    self.state = ParserState::Answer;
                    out.push(ParsedDelta::Content(combined));
                }
            }
        }
    }

    fn handle_tool_call_token(
        &mut self,
        token_id: i32,
        raw_bytes: &[u8],
        out: &mut Vec<ParsedDelta>,
    ) {
        let ParserState::InToolCall(mut tc) =
            std::mem::replace(&mut self.state, ParserState::Answer)
        else {
            return;
        };

        if let Some(next_state) = self.handle_tool_call_control(token_id, &tc) {
            self.state = next_state;
            return;
        }

        if matches!(
            tc.sub_state,
            ToolSubState::AfterFunctionClose | ToolSubState::Discard
        ) {
            self.last_token_was_framing = true;
            self.state = ParserState::InToolCall(tc);
            return;
        }

        let mut decoded = String::new();
        self.utf8.push_bytes(raw_bytes, &mut decoded);
        if decoded.is_empty() {
            if matches!(
                tc.sub_state,
                ToolSubState::FunctionHeader { .. } | ToolSubState::ExpectParamOrEnd { .. }
            ) {
                self.last_token_was_framing = true;
            }
            self.state = ParserState::InToolCall(tc);
            return;
        }

        let deltas_before = out.len();
        self.step_tool_call_text(&mut tc, &decoded, out);
        if out.len() == deltas_before
            && matches!(
                tc.sub_state,
                ToolSubState::FunctionHeader { .. }
                    | ToolSubState::ExpectParamOrEnd { .. }
                    | ToolSubState::AfterFunctionClose
                    | ToolSubState::Discard
            )
        {
            self.last_token_was_framing = true;
        }
        self.state = ParserState::InToolCall(tc);
    }

    fn handle_tool_call_control(
        &mut self,
        token_id: i32,
        tc: &ToolCallState,
    ) -> Option<ParserState> {
        let next = match token_id {
            TOKEN_TOOL_CALL_CLOSE | TOKEN_THINK_CLOSE => ParserState::InterstitialWs {
                ws_buf: String::new(),
            },
            TOKEN_TOOL_CALL_OPEN => ParserState::InToolCall(ToolCallState::new()),
            TOKEN_THINK_OPEN => ParserState::InThought,
            _ => return None,
        };
        self.last_token_was_framing = true;
        self.utf8.clear();
        if !matches!(tc.sub_state, ToolSubState::AfterFunctionClose) {
            self.incomplete_tool_call = true;
        }
        Some(next)
    }

    fn step_tool_call_text(
        &mut self,
        tc: &mut ToolCallState,
        text: &str,
        out: &mut Vec<ParsedDelta>,
    ) {
        let ToolCallState { meta, sub_state } = tc;
        let mut args_out = String::new();
        let mut chunk = Cow::Borrowed(text);

        loop {
            let action = match sub_state {
                ToolSubState::FunctionHeader { buf } => {
                    self.step_function_header(buf, &chunk, meta, &mut args_out, out)
                }
                ToolSubState::ExpectParamOrEnd { buf } => {
                    self.step_expect_param_or_end(buf, &chunk, meta, &mut args_out)
                }
                ToolSubState::InParamValueStreaming {
                    leading_nl_pending,
                    holdback,
                } => {
                    step_param_value_streaming(leading_nl_pending, holdback, &chunk, &mut args_out)
                }
                ToolSubState::InParamValueBuffered(param) => {
                    step_param_value_buffered(param, &chunk, &mut meta.param_count, &mut args_out)
                }
                ToolSubState::AfterFunctionClose | ToolSubState::Discard => SubStateAction::Wait,
            };

            match action {
                SubStateAction::Wait => break,
                SubStateAction::Transition(next_state, maybe_tail) => {
                    *sub_state = next_state;
                    match maybe_tail {
                        Some(tail) if !tail.is_empty() => chunk = Cow::Owned(tail),
                        _ => break,
                    }
                }
            }
        }

        if !args_out.is_empty()
            && let Some(call_index) = meta.index
        {
            out.push(ParsedDelta::ToolCallArgs {
                index: call_index,
                arguments: args_out,
            });
        }
    }

    fn step_function_header(
        &mut self,
        buf: &mut String,
        chunk: &str,
        meta: &mut ToolCallMeta,
        args_out: &mut String,
        out: &mut Vec<ParsedDelta>,
    ) -> SubStateAction {
        buf.push_str(chunk);
        strip_leading_xml_ws(buf);
        if buf.is_empty() {
            return SubStateAction::Wait;
        }
        if !buf.starts_with(FUNC_OPEN_PREFIX) {
            if FUNC_OPEN_PREFIX.starts_with(buf.as_str()) {
                return SubStateAction::Wait;
            }
            self.incomplete_tool_call = true;
            return SubStateAction::Transition(ToolSubState::Discard, None);
        }

        let after_prefix = &buf[FUNC_OPEN_PREFIX.len()..];
        let gt_rel = after_prefix.find('>');
        let name_slice = gt_rel.map_or(after_prefix, |pos| &after_prefix[..pos]);
        if name_slice.len() > MAX_TAG_HEADER_BYTES || name_slice.contains(['\n', '\r']) {
            self.incomplete_tool_call = true;
            return SubStateAction::Transition(ToolSubState::Discard, None);
        }
        let Some(gt_rel) = gt_rel else {
            return SubStateAction::Wait;
        };

        let parsed_name = name_slice.trim().to_owned();
        if parsed_name.is_empty() {
            self.incomplete_tool_call = true;
            return SubStateAction::Transition(ToolSubState::Discard, None);
        }

        let tail = buf[FUNC_OPEN_PREFIX.len() + gt_rel + 1..].to_owned();
        let call_index = self.alloc_call_index();
        meta.index = Some(call_index);
        meta.name = parsed_name.clone();
        out.push(ParsedDelta::ToolCallStart {
            index: call_index,
            id: format!("call_{call_index}"),
            name: parsed_name,
        });
        args_out.push('{');
        SubStateAction::Transition(
            ToolSubState::ExpectParamOrEnd { buf: String::new() },
            Some(tail),
        )
    }

    fn step_expect_param_or_end(
        &mut self,
        buf: &mut String,
        chunk: &str,
        meta: &mut ToolCallMeta,
        args_out: &mut String,
    ) -> SubStateAction {
        buf.push_str(chunk);
        strip_leading_xml_ws(buf);
        if buf.is_empty() {
            return SubStateAction::Wait;
        }
        if buf.starts_with(FUNC_CLOSE_TAG) {
            args_out.push('}');
            self.completed_tool_calls += 1;
            return SubStateAction::Transition(ToolSubState::AfterFunctionClose, None);
        }
        if let Some(after_prefix) = buf.strip_prefix(PARAM_OPEN_PREFIX) {
            let gt_rel = after_prefix.find('>');
            let key_slice = gt_rel.map_or(after_prefix, |pos| &after_prefix[..pos]);
            if key_slice.len() > MAX_TAG_HEADER_BYTES || key_slice.contains(['\n', '\r']) {
                self.incomplete_tool_call = true;
                return SubStateAction::Transition(ToolSubState::Discard, None);
            }
            let Some(gt_rel) = gt_rel else {
                return SubStateAction::Wait;
            };
            let key = key_slice.to_owned();
            if key.is_empty() {
                self.incomplete_tool_call = true;
                return SubStateAction::Transition(ToolSubState::Discard, None);
            }
            let tail = buf[PARAM_OPEN_PREFIX.len() + gt_rel + 1..].to_owned();
            let param_type = self.lookup_param_type(&meta.name, &key);
            let next_state = if self.cfg.stream_mode == Qwen4ToolStreamMode::HoldbackStreaming
                && param_type == Qwen4ParamType::String
            {
                append_json_key_prefix(args_out, &key, meta.param_count);
                args_out.push('"');
                meta.param_count += 1;
                ToolSubState::InParamValueStreaming {
                    leading_nl_pending: true,
                    holdback: String::new(),
                }
            } else {
                ToolSubState::InParamValueBuffered(BufferedParam {
                    key,
                    param_type,
                    leading_nl_pending: true,
                    raw_value: String::new(),
                })
            };
            return SubStateAction::Transition(next_state, Some(tail));
        }

        if FUNC_CLOSE_TAG.starts_with(buf.as_str()) || PARAM_OPEN_PREFIX.starts_with(buf.as_str()) {
            return SubStateAction::Wait;
        }
        self.incomplete_tool_call = true;
        SubStateAction::Transition(ToolSubState::Discard, None)
    }

    fn lookup_param_type(&self, func_name: &str, param_name: &str) -> Qwen4ParamType {
        self.cfg
            .tool_param_schemas
            .get(func_name)
            .and_then(|props| props.get(param_name))
            .copied()
            .unwrap_or(Qwen4ParamType::Any)
    }

    fn alloc_call_index(&mut self) -> u32 {
        let index = self.next_call_index;
        self.next_call_index += 1;
        index
    }

    fn push_content_bytes(&mut self, bytes: &[u8], out: &mut Vec<ParsedDelta>) {
        let mut text = String::new();
        self.utf8.push_bytes(bytes, &mut text);
        if !text.is_empty() {
            out.push(ParsedDelta::Content(text));
        }
    }

    fn flush_utf8_content(&mut self, out: &mut Vec<ParsedDelta>) {
        let mut text = String::new();
        self.utf8.finish(&mut text);
        if !text.is_empty() {
            out.push(ParsedDelta::Content(text));
        }
    }

    fn flush_interstitial_dangling_utf8(&mut self, out: &mut Vec<ParsedDelta>) {
        if self.utf8.is_empty() {
            return;
        }
        let mut combined = match &mut self.state {
            ParserState::InterstitialWs { ws_buf } => std::mem::take(ws_buf),
            _ => String::new(),
        };
        self.utf8.finish(&mut combined);
        if !combined.is_empty() {
            out.push(ParsedDelta::Content(combined));
        }
    }

    fn push_reasoning_bytes(&mut self, bytes: &[u8], out: &mut Vec<ParsedDelta>) {
        let mut text = String::new();
        self.utf8.push_bytes(bytes, &mut text);
        if !text.is_empty() {
            out.push(ParsedDelta::Reasoning(text));
        }
    }

    fn flush_utf8_reasoning(&mut self, out: &mut Vec<ParsedDelta>) {
        let mut text = String::new();
        self.utf8.finish(&mut text);
        if !text.is_empty() {
            out.push(ParsedDelta::Reasoning(text));
        }
    }
}

fn step_param_value_streaming(
    leading_nl_pending: &mut bool,
    holdback: &mut String,
    chunk: &str,
    args_out: &mut String,
) -> SubStateAction {
    let mut slice = chunk;
    if *leading_nl_pending && !slice.is_empty() {
        *leading_nl_pending = false;
        if let Some(rest) = slice.strip_prefix('\n') {
            slice = rest;
        }
    }
    if slice.is_empty() {
        return SubStateAction::Wait;
    }

    holdback.push_str(slice);
    if let Some(close_pos) = holdback.find(PARAM_CLOSE_TAG) {
        let before = &holdback[..close_pos];
        let trimmed = before.strip_suffix('\n').unwrap_or(before);
        push_json_escaped(args_out, trimmed);
        args_out.push('"');
        let tail = holdback[close_pos + PARAM_CLOSE_TAG.len()..].to_owned();
        return SubStateAction::Transition(
            ToolSubState::ExpectParamOrEnd { buf: String::new() },
            Some(tail),
        );
    }

    let keep = param_close_holdback_len(holdback);
    let safe_len = holdback.len() - keep;
    if safe_len > 0 {
        push_json_escaped(args_out, &holdback[..safe_len]);
        holdback.drain(..safe_len);
    }
    SubStateAction::Wait
}

fn step_param_value_buffered(
    param: &mut BufferedParam,
    chunk: &str,
    param_count: &mut u32,
    args_out: &mut String,
) -> SubStateAction {
    let mut slice = chunk;
    if param.leading_nl_pending && !slice.is_empty() {
        param.leading_nl_pending = false;
        if let Some(rest) = slice.strip_prefix('\n') {
            slice = rest;
        }
    }
    if slice.is_empty() {
        return SubStateAction::Wait;
    }

    let prev_len = param.raw_value.len();
    param.raw_value.push_str(slice);
    let search_start = prev_len.saturating_sub(PARAM_CLOSE_TAG.len() - 1);
    let Some(rel_pos) = find_ascii_subslice(
        &param.raw_value.as_bytes()[search_start..],
        PARAM_CLOSE_TAG.as_bytes(),
    ) else {
        return SubStateAction::Wait;
    };

    let close_pos = search_start + rel_pos;
    let before = &param.raw_value[..close_pos];
    let trimmed = before.strip_suffix('\n').unwrap_or(before);
    append_json_key_prefix(args_out, &param.key, *param_count);
    append_coerced_param_value(args_out, trimmed, param.param_type);
    *param_count += 1;
    let tail = param.raw_value[close_pos + PARAM_CLOSE_TAG.len()..].to_owned();
    SubStateAction::Transition(
        ToolSubState::ExpectParamOrEnd { buf: String::new() },
        Some(tail),
    )
}

fn infer_enum_param_type(values: &[Value]) -> Qwen4ParamType {
    let non_null: Vec<&Value> = values.iter().filter(|v| !v.is_null()).collect();
    if non_null.is_empty() {
        return Qwen4ParamType::Null;
    }
    if non_null.iter().all(|v| v.is_string()) {
        return Qwen4ParamType::String;
    }
    if non_null.iter().all(|v| v.is_boolean()) {
        return Qwen4ParamType::Boolean;
    }
    if non_null.iter().all(|v| v.is_i64() || v.is_u64()) {
        return Qwen4ParamType::Integer;
    }
    if non_null.iter().all(|v| v.is_number()) {
        return Qwen4ParamType::Number;
    }
    Qwen4ParamType::Any
}

fn is_stop_token(token_id: i32) -> bool {
    matches!(token_id, TOKEN_ENDOFTEXT | TOKEN_IM_END)
}

fn strip_leading_xml_ws(buf: &mut String) {
    let trim_len = buf.len() - buf.trim_start_matches([' ', '\t', '\r', '\n']).len();
    if trim_len > 0 {
        buf.drain(..trim_len);
    }
}

/// Returns the length in bytes (at most `len("\n</parameter>") - 1 = 12`) of the
/// longest non-empty suffix of `s` that is a strict prefix of `"\n</parameter>"`
/// or `"</parameter>"`.
fn param_close_holdback_len(s: &str) -> usize {
    let bytes = s.as_bytes();
    let max_check = bytes.len().min(NL_PARAM_CLOSE_TAG.len() - 1);
    for len in (1..=max_check).rev() {
        let suffix = &bytes[bytes.len() - len..];
        if NL_PARAM_CLOSE_TAG.as_bytes().starts_with(suffix)
            || (len < PARAM_CLOSE_TAG.len() && PARAM_CLOSE_TAG.as_bytes().starts_with(suffix))
        {
            return len;
        }
    }
    0
}

fn find_ascii_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn append_json_key_prefix(out: &mut String, key: &str, param_count: u32) {
    if param_count > 0 {
        out.push(',');
    }
    out.push('"');
    push_json_escaped(out, key);
    out.push_str("\":");
}

fn append_json_string(out: &mut String, s: &str) {
    out.push('"');
    push_json_escaped(out, s);
    out.push('"');
}

fn append_coerced_param_value(out: &mut String, raw: &str, param_type: Qwen4ParamType) {
    if param_type == Qwen4ParamType::String {
        append_json_string(out, raw);
        return;
    }

    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        append_json_string(out, raw);
        return;
    };

    match param_type {
        Qwen4ParamType::String => append_json_string(out, raw),
        Qwen4ParamType::Integer => {
            if val.is_i64() || val.is_u64() {
                out.push_str(&val.to_string());
            } else if let Some(f) = val.as_f64()
                && f.is_finite()
                && f.fract() == 0.0
                && (i64::MIN as f64..9_223_372_036_854_775_808.0).contains(&f)
            {
                out.push_str(&(f as i64).to_string());
            } else {
                append_json_string(out, raw);
            }
        }
        Qwen4ParamType::Number => {
            if val.is_number() {
                out.push_str(&val.to_string());
            } else {
                append_json_string(out, raw);
            }
        }
        Qwen4ParamType::Boolean => {
            if let Some(b) = val.as_bool() {
                out.push_str(if b { "true" } else { "false" });
            } else {
                append_json_string(out, raw);
            }
        }
        Qwen4ParamType::Object => {
            if val.is_object() {
                out.push_str(&val.to_string());
            } else {
                append_json_string(out, raw);
            }
        }
        Qwen4ParamType::Array => {
            if val.is_array() {
                out.push_str(&val.to_string());
            } else {
                append_json_string(out, raw);
            }
        }
        Qwen4ParamType::Null => {
            if val.is_null() {
                out.push_str("null");
            } else {
                append_json_string(out, raw);
            }
        }
        Qwen4ParamType::Any => {
            out.push_str(&val.to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const TXT: i32 = 1000;

    #[derive(Debug, Default, PartialEq, Eq)]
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
        cfg: Qwen4ParserConfig,
        tokens: &[(i32, &[u8])],
    ) -> (Qwen4StreamParser, Vec<ParsedDelta>, CollectedOutput) {
        let mut parser = Qwen4StreamParser::new(cfg);
        let mut deltas = Vec::new();
        for &(id, bytes) in tokens {
            parser.push_token(id, bytes, &mut deltas);
        }
        parser.finish(&mut deltas);
        let collected = collect_deltas(&deltas);
        (parser, deltas, collected)
    }

    fn split_text_tokens_byte_by_byte<'a>(tokens: &[(i32, &'a [u8])]) -> Vec<(i32, &'a [u8])> {
        let mut out = Vec::new();
        for &(id, bytes) in tokens {
            if id == TXT {
                for i in 0..bytes.len() {
                    out.push((TXT, &bytes[i..i + 1]));
                }
            } else {
                out.push((id, bytes));
            }
        }
        out
    }

    fn sample_schemas() -> Qwen4ToolParamSchemas {
        let run_python_schema = json!({
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "label": {"type": ["string", "null"]},
                "timeout_s": {"type": "integer"},
                "ratio": {"type": "number"},
                "strict": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "meta": {"type": "object", "properties": {"k": {"type": "string"}}},
                "empty_val": {"type": "null"}
            }
        });
        let lookup_schema = json!({
            "type": "object",
            "properties": {
                "zip_code": {"type": "string"},
                "count": {"anyOf": [{"type": "null"}, {"type": "integer"}]},
                "mode": {"enum": ["fast", "accurate"]}
            }
        });
        build_tool_param_schemas([
            ("run_python", Some(&run_python_schema)),
            ("lookup", Some(&lookup_schema)),
        ])
    }

    #[test]
    fn json_schema_param_type_inference() {
        assert_eq!(
            Qwen4ParamType::from_json_schema(&json!({"type": "string"})),
            Qwen4ParamType::String
        );
        assert_eq!(
            Qwen4ParamType::from_json_schema(&json!({"type": ["null", "integer"]})),
            Qwen4ParamType::Integer
        );
        assert_eq!(
            Qwen4ParamType::from_json_schema(&json!({"type": ["null"]})),
            Qwen4ParamType::Null
        );
        assert_eq!(
            Qwen4ParamType::from_json_schema(
                &json!({"anyOf": [{"type": "null"}, {"type": "boolean"}]})
            ),
            Qwen4ParamType::Boolean
        );
        assert_eq!(
            Qwen4ParamType::from_json_schema(&json!({"oneOf": [{"type": "number"}]})),
            Qwen4ParamType::Number
        );
        assert_eq!(
            Qwen4ParamType::from_json_schema(&json!({"properties": {"a": {"type": "string"}}})),
            Qwen4ParamType::Object
        );
        assert_eq!(
            Qwen4ParamType::from_json_schema(&json!({"items": {"type": "integer"}})),
            Qwen4ParamType::Array
        );
        assert_eq!(
            Qwen4ParamType::from_json_schema(&json!({"enum": ["a", "b", null]})),
            Qwen4ParamType::String
        );
        assert_eq!(
            Qwen4ParamType::from_json_schema(&json!({"enum": [true, false]})),
            Qwen4ParamType::Boolean
        );
        assert_eq!(
            Qwen4ParamType::from_json_schema(&json!({"enum": [1, 2, 3]})),
            Qwen4ParamType::Integer
        );
        assert_eq!(
            Qwen4ParamType::from_json_schema(&json!({"enum": [1, 2.5]})),
            Qwen4ParamType::Number
        );
        assert_eq!(
            Qwen4ParamType::from_json_schema(&json!({"enum": [null]})),
            Qwen4ParamType::Null
        );
        assert_eq!(
            Qwen4ParamType::from_json_schema(&json!({})),
            Qwen4ParamType::Any
        );
    }

    #[test]
    fn think_and_answer_with_prompt_opens_thought_true_and_false() {
        // prompt_opens_thought = true
        let cfg_open = Qwen4ParserConfig {
            prompt_opens_thought: true,
            tools_enabled: false,
            ..Default::default()
        };
        let mut p = Qwen4StreamParser::new(cfg_open);
        let mut deltas = Vec::new();
        assert!(p.in_thought());
        p.push_token(TXT, b"2 + 2 = 4.", &mut deltas);
        assert!(!p.was_control_or_framing());
        p.push_token(TOKEN_THINK_CLOSE, b"</think>", &mut deltas);
        assert!(p.was_control_or_framing());
        assert!(!p.in_thought());
        p.push_token(TXT, b"\n\n", &mut deltas);
        assert_eq!(deltas.len(), 1, "interstitial whitespace buffered");
        p.push_token(TXT, b"Four.", &mut deltas);
        p.push_token(TOKEN_IM_END, b"<|im_end|>", &mut deltas);
        p.finish(&mut deltas);
        let out = collect_deltas(&deltas);
        assert_eq!(out.reasoning, "2 + 2 = 4.");
        assert_eq!(out.content, "\n\nFour.");

        // prompt_opens_thought = false (thinking off, direct answer + spontaneous <think>)
        let cfg_closed = Qwen4ParserConfig {
            prompt_opens_thought: false,
            tools_enabled: false,
            ..Default::default()
        };
        let (p2, _, out2) = run_stream(
            cfg_closed,
            &[
                (TXT, b"Hello"),
                (TOKEN_THINK_OPEN, b"<think>"),
                (TXT, b"wait"),
                (TOKEN_THINK_CLOSE, b"</think>"),
                (TXT, b" world"),
                (TOKEN_ENDOFTEXT, b"<|endoftext|>"),
            ],
        );
        assert!(!p2.in_thought());
        assert_eq!(out2.reasoning, "wait");
        assert_eq!(out2.content, "Hello world");
    }

    #[test]
    fn literal_markup_in_ordinary_tokens_never_corrupts_state() {
        let cfg = Qwen4ParserConfig {
            prompt_opens_thought: true,
            tools_enabled: true,
            ..Default::default()
        };

        let (parser, _, out) = run_stream(
            cfg,
            &[
                (TXT, b"Inside thought: literal </think> and <tool_call>\n<function=evil>\n</function>\n</tool_call>"),
                (TOKEN_THINK_CLOSE, b"</think>"),
                (TXT, b"Answer with ```xml\n<tool_call>\n<function=fake>\n<parameter=fake>\n1\n</parameter>\n</function>\n</tool_call>\n``` and </think>."),
                (TOKEN_IM_END, b"<|im_end|>"),
            ],
        );

        assert!(!parser.in_thought());
        assert_eq!(parser.completed_tool_calls(), 0);
        assert!(!parser.has_incomplete_tool_call());
        assert!(out.tool_calls.is_empty());
        assert_eq!(
            out.reasoning,
            "Inside thought: literal </think> and <tool_call>\n<function=evil>\n</function>\n</tool_call>"
        );
        assert_eq!(
            out.content,
            "Answer with ```xml\n<tool_call>\n<function=fake>\n<parameter=fake>\n1\n</parameter>\n</function>\n</tool_call>\n``` and </think>."
        );
    }

    #[test]
    fn interstitial_whitespace_suppressed_before_tool_calls_and_eos() {
        let cfg = Qwen4ParserConfig {
            prompt_opens_thought: true,
            tools_enabled: true,
            ..Default::default()
        };

        let (parser, deltas, out) = run_stream(
            cfg,
            &[
                (TXT, b"Need to ping."),
                (TOKEN_THINK_CLOSE, b"</think>"),
                (TXT, b"\n"),
                (TXT, b"\n"),
                (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
                (TXT, b"\n<function=ping>\n</function>\n"),
                (TOKEN_TOOL_CALL_CLOSE, b"</tool_call>"),
                (TXT, b"\n\n"),
                (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
                (TXT, b"\n<function=pong>\n</function>\n"),
                (TOKEN_TOOL_CALL_CLOSE, b"</tool_call>"),
                (TXT, b"\n\n"),
                (TOKEN_IM_END, b"<|im_end|>"),
            ],
        );

        assert_eq!(parser.completed_tool_calls(), 2);
        assert!(!parser.has_incomplete_tool_call());
        assert!(
            out.content.is_empty(),
            "zero interstitial Content deltas must be emitted"
        );
        assert!(out.content_chunks.is_empty());
        assert!(
            !deltas.iter().any(|d| matches!(d, ParsedDelta::Content(_))),
            "no Content delta allowed before/between/after tool calls"
        );
        assert_eq!(out.reasoning, "Need to ping.");
        assert_eq!(out.tool_calls[&0].1, "ping");
        assert_eq!(out.tool_calls[&0].2, "{}");
        assert_eq!(out.tool_calls[&1].1, "pong");
        assert_eq!(out.tool_calls[&1].2, "{}");
    }

    #[test]
    fn preserves_multiline_indented_code_and_nested_parameter_markup() {
        let code = "    def foo():\n        return 1\n";
        let nested_xml = "  <parameter=fake>\n  still inside\n  </function>\n  end  ";
        let raw_body = format!(
            "\n<function=run_python>\n<parameter=code>\n{code}\n</parameter>\n<parameter=label>\n{nested_xml}\n</parameter>\n</function>\n"
        );
        let tokens: Vec<(i32, &[u8])> = vec![
            (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
            (TXT, raw_body.as_bytes()),
            (TOKEN_TOOL_CALL_CLOSE, b"</tool_call>"),
            (TOKEN_IM_END, b"<|im_end|>"),
        ];
        let byte_tokens = split_text_tokens_byte_by_byte(&tokens);

        for mode in [
            Qwen4ToolStreamMode::HoldbackStreaming,
            Qwen4ToolStreamMode::ParameterBuffered,
        ] {
            for stream in [&tokens, &byte_tokens] {
                let cfg = Qwen4ParserConfig {
                    prompt_opens_thought: false,
                    tools_enabled: true,
                    tool_param_schemas: sample_schemas(),
                    stream_mode: mode,
                };
                let (parser, _, out) = run_stream(cfg, stream);
                assert_eq!(parser.completed_tool_calls(), 1);
                assert!(!parser.has_incomplete_tool_call());
                let parsed: Value = serde_json::from_str(&out.tool_calls[&0].2).unwrap();
                assert_eq!(
                    parsed,
                    json!({
                        "code": code,
                        "label": nested_xml,
                    })
                );
            }
        }
    }

    #[test]
    fn schema_guided_typing_string_vs_primitives_objects_arrays_and_fallback() {
        let body = concat!(
            "\n<function=run_python>\n",
            "<parameter=code>\n123\n</parameter>\n",
            "<parameter=label>\ntrue\n</parameter>\n",
            "<parameter=timeout_s>\n42\n</parameter>\n",
            "<parameter=ratio>\n3.25\n</parameter>\n",
            "<parameter=strict>\ntrue\n</parameter>\n",
            "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n",
            "<parameter=meta>\n{\"k\": \"v\", \"n\": 1}\n</parameter>\n",
            "<parameter=empty_val>\nnull\n</parameter>\n",
            "</function>\n",
        );

        let lookup_body = concat!(
            "\n<function=lookup>\n",
            "<parameter=zip_code>\n00123\n</parameter>\n",
            "<parameter=count>\n10.0\n</parameter>\n",
            "<parameter=mode>\n123\n</parameter>\n",
            "</function>\n",
        );

        // Non-string schema falling back to string when unparseable or type-mismatched.
        let fallback_body = concat!(
            "\n<function=run_python>\n",
            "<parameter=timeout_s>\nnot_an_int\n</parameter>\n",
            "<parameter=strict>\n42\n</parameter>\n",
            "</function>\n",
        );

        let tokens: &[(i32, &[u8])] = &[
            (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
            (TXT, body.as_bytes()),
            (TOKEN_TOOL_CALL_CLOSE, b"</tool_call>"),
            (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
            (TXT, lookup_body.as_bytes()),
            (TOKEN_TOOL_CALL_CLOSE, b"</tool_call>"),
            (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
            (TXT, fallback_body.as_bytes()),
            (TOKEN_TOOL_CALL_CLOSE, b"</tool_call>"),
            (TOKEN_IM_END, b"<|im_end|>"),
        ];

        let cfg_stream = Qwen4ParserConfig {
            prompt_opens_thought: false,
            tools_enabled: true,
            tool_param_schemas: sample_schemas(),
            stream_mode: Qwen4ToolStreamMode::HoldbackStreaming,
        };
        let cfg_buf = Qwen4ParserConfig {
            stream_mode: Qwen4ToolStreamMode::ParameterBuffered,
            ..cfg_stream.clone()
        };

        let (p_s, _, out_s) = run_stream(cfg_stream, tokens);
        let (p_b, _, out_b) = run_stream(cfg_buf, tokens);

        assert_eq!(p_s.completed_tool_calls(), 3);
        assert_eq!(p_b.completed_tool_calls(), 3);
        assert_eq!(out_s, out_b);

        assert_eq!(
            serde_json::from_str::<Value>(&out_s.tool_calls[&0].2).unwrap(),
            json!({
                "code": "123",
                "label": "true",
                "timeout_s": 42,
                "ratio": 3.25,
                "strict": true,
                "tags": ["a", "b"],
                "meta": {"k": "v", "n": 1},
                "empty_val": null,
            })
        );
        assert_eq!(
            serde_json::from_str::<Value>(&out_s.tool_calls[&1].2).unwrap(),
            json!({
                "zip_code": "00123",
                "count": 10,
                "mode": "123",
            })
        );
        assert_eq!(
            serde_json::from_str::<Value>(&out_s.tool_calls[&2].2).unwrap(),
            json!({
                "timeout_s": "not_an_int",
                "strict": "42",
            })
        );
    }

    #[test]
    fn holdback_streaming_emits_string_args_incrementally_without_waiting_for_close() {
        let cfg = Qwen4ParserConfig {
            prompt_opens_thought: false,
            tools_enabled: true,
            tool_param_schemas: sample_schemas(),
            stream_mode: Qwen4ToolStreamMode::HoldbackStreaming,
        };
        let mut parser = Qwen4StreamParser::new(cfg);
        let mut step = Vec::new();
        let mut all = Vec::new();

        parser.push_token(TOKEN_TOOL_CALL_OPEN, b"<tool_call>", &mut step);
        assert!(step.is_empty());

        parser.push_token(TXT, b"\n<function=run_python>\n", &mut step);
        assert_eq!(
            step,
            vec![
                ParsedDelta::ToolCallStart {
                    index: 0,
                    id: "call_0".to_owned(),
                    name: "run_python".to_owned(),
                },
                ParsedDelta::ToolCallArgs {
                    index: 0,
                    arguments: "{".to_owned(),
                },
            ]
        );
        all.append(&mut step);

        parser.push_token(TXT, b"<parameter=code>\n", &mut step);
        assert_eq!(
            step,
            vec![ParsedDelta::ToolCallArgs {
                index: 0,
                arguments: "\"code\":\"".to_owned(),
            }]
        );
        all.append(&mut step);

        // Ordinary payload emits immediately before </parameter> arrives.
        parser.push_token(TXT, b"print(\"hi\")", &mut step);
        assert_eq!(
            step,
            vec![ParsedDelta::ToolCallArgs {
                index: 0,
                arguments: "print(\\\"hi\\\")".to_owned(),
            }]
        );
        all.append(&mut step);

        // False-alarm partial prefix "\n</param" is held back (<= 13 bytes), then flushed on mismatch.
        parser.push_token(TXT, b"\n</param", &mut step);
        assert!(step.is_empty(), "potential close tag prefix must be held");

        parser.push_token(TXT, b"_not_close", &mut step);
        assert_eq!(
            step,
            vec![ParsedDelta::ToolCallArgs {
                index: 0,
                arguments: "\\n</param_not_close".to_owned(),
            }]
        );
        all.append(&mut step);

        // Actual close strips trailing '\n' cleanly.
        parser.push_token(TXT, b"\n</parameter>\n</function>\n", &mut step);
        assert_eq!(
            step,
            vec![ParsedDelta::ToolCallArgs {
                index: 0,
                arguments: "\"}".to_owned(),
            }]
        );
        all.append(&mut step);

        parser.push_token(TOKEN_TOOL_CALL_CLOSE, b"</tool_call>", &mut all);
        parser.finish(&mut all);

        assert_eq!(parser.completed_tool_calls(), 1);
        let collected = collect_deltas(&all);
        assert_eq!(
            serde_json::from_str::<Value>(&collected.tool_calls[&0].2).unwrap(),
            json!({"code": "print(\"hi\")\n</param_not_close"})
        );
    }

    #[test]
    fn holdback_and_buffered_exact_equivalence_across_edge_values_and_byte_chunking() {
        let edge_cases: &[(&str, &str)] = &[
            ("empty_double_nl", "<parameter=code>\n\n</parameter>"),
            ("empty_single_nl", "<parameter=code>\n</parameter>"),
            ("empty_no_nl", "<parameter=code></parameter>"),
            ("single_nl_val", "<parameter=code>\n\n\n</parameter>"),
            ("double_nl_val", "<parameter=code>\n\n\n\n</parameter>"),
            ("no_leading_nl", "<parameter=code>abc\n</parameter>"),
            ("no_trailing_nl", "<parameter=code>\nabc</parameter>"),
            (
                "false_close_inline",
                "<parameter=code>\na\n</para\n</param_x\n</para</parameter>",
            ),
            (
                "utf8_emoji_and_cjk",
                "<parameter=code>\ncaf\u{00e9} \u{1f680} \u{4e2d}\u{6587}\n</parameter>",
            ),
        ];

        let expected: &[(&str, &str)] = &[
            ("empty_double_nl", ""),
            ("empty_single_nl", ""),
            ("empty_no_nl", ""),
            ("single_nl_val", "\n"),
            ("double_nl_val", "\n\n"),
            ("no_leading_nl", "abc"),
            ("no_trailing_nl", "abc"),
            ("false_close_inline", "a\n</para\n</param_x\n</para"),
            (
                "utf8_emoji_and_cjk",
                "caf\u{00e9} \u{1f680} \u{4e2d}\u{6587}",
            ),
        ];

        for ((case_name, param_xml), (_, exp_val)) in edge_cases.iter().zip(expected.iter()) {
            let full_body = format!("\n<function=run_python>\n{param_xml}\n</function>\n");
            let single_chunk = vec![
                (TOKEN_TOOL_CALL_OPEN, b"<tool_call>".as_slice()),
                (TXT, full_body.as_bytes()),
                (TOKEN_TOOL_CALL_CLOSE, b"</tool_call>".as_slice()),
            ];
            let byte_chunked = split_text_tokens_byte_by_byte(&single_chunk);

            let mut results = Vec::new();
            for mode in [
                Qwen4ToolStreamMode::HoldbackStreaming,
                Qwen4ToolStreamMode::ParameterBuffered,
            ] {
                for stream in [&single_chunk, &byte_chunked] {
                    let cfg = Qwen4ParserConfig {
                        prompt_opens_thought: false,
                        tools_enabled: true,
                        tool_param_schemas: sample_schemas(),
                        stream_mode: mode,
                    };
                    let (parser, _, out) = run_stream(cfg, stream);
                    assert_eq!(
                        parser.completed_tool_calls(),
                        1,
                        "case={case_name} mode={mode:?}"
                    );
                    assert!(!parser.has_incomplete_tool_call());
                    let parsed: Value = serde_json::from_str(&out.tool_calls[&0].2).unwrap();
                    assert_eq!(
                        parsed,
                        json!({"code": *exp_val}),
                        "case={case_name} mode={mode:?}"
                    );
                    results.push(out.tool_calls[&0].2.clone());
                }
            }
            assert!(
                results.windows(2).all(|w| w[0] == w[1]),
                "JSON stream mismatch between HoldbackStreaming and ParameterBuffered for '{case_name}': {results:?}"
            );
        }
    }

    #[test]
    fn split_multibyte_utf8_across_reasoning_content_and_tool_args() {
        let rocket = "\u{1f680}".as_bytes();
        let e_acute = "\u{00e9}".as_bytes();
        let mut tokens: Vec<(i32, &[u8])> = vec![(TXT, b"think ")];
        for i in 0..rocket.len() {
            tokens.push((TXT, &rocket[i..i + 1]));
        }
        tokens.push((TOKEN_THINK_CLOSE, b"</think>"));
        tokens.push((TXT, b"\n\n"));
        tokens.push((TXT, b"caf"));
        for i in 0..e_acute.len() {
            tokens.push((TXT, &e_acute[i..i + 1]));
        }
        tokens.push((TOKEN_TOOL_CALL_OPEN, b"<tool_call>"));
        tokens.push((TXT, b"\n<function=run_python>\n<parameter=code>\n"));
        for i in 0..rocket.len() {
            tokens.push((TXT, &rocket[i..i + 1]));
        }
        tokens.push((TXT, b"-"));
        for i in 0..e_acute.len() {
            tokens.push((TXT, &e_acute[i..i + 1]));
        }
        tokens.push((TXT, b"\n</parameter>\n</function>\n"));
        tokens.push((TOKEN_TOOL_CALL_CLOSE, b"</tool_call>"));

        let cfg = Qwen4ParserConfig {
            prompt_opens_thought: true,
            tools_enabled: true,
            tool_param_schemas: sample_schemas(),
            stream_mode: Qwen4ToolStreamMode::HoldbackStreaming,
        };
        let (parser, _, out) = run_stream(cfg, &tokens);
        assert_eq!(out.reasoning, "think \u{1f680}");
        assert_eq!(out.content, "\n\ncaf\u{00e9}");
        assert_eq!(parser.completed_tool_calls(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&out.tool_calls[&0].2).unwrap(),
            json!({"code": "\u{1f680}-\u{00e9}"})
        );
    }

    #[test]
    fn truncated_and_malformed_tool_calls_mark_incomplete() {
        let cfg = Qwen4ParserConfig {
            prompt_opens_thought: false,
            tools_enabled: true,
            tool_param_schemas: sample_schemas(),
            stream_mode: Qwen4ToolStreamMode::HoldbackStreaming,
        };

        // Truncated inside function header.
        let (p1, _, out1) = run_stream(
            cfg.clone(),
            &[
                (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
                (TXT, b"\n<function=get"),
            ],
        );
        assert_eq!(p1.completed_tool_calls(), 0);
        assert!(p1.has_incomplete_tool_call());
        assert!(out1.tool_calls.is_empty());

        // Truncated inside parameter value before </parameter>.
        let (p2, _, _) = run_stream(
            cfg.clone(),
            &[
                (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
                (TXT, b"\n<function=run_python>\n<parameter=code>\nprint(1)"),
            ],
        );
        assert_eq!(p2.completed_tool_calls(), 0);
        assert!(p2.has_incomplete_tool_call());

        // Premature </tool_call> before </function>.
        let (p3, _, out3) = run_stream(
            cfg.clone(),
            &[
                (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
                (
                    TXT,
                    b"\n<function=run_python>\n<parameter=code>\nx\n</parameter>\n",
                ),
                (TOKEN_TOOL_CALL_CLOSE, b"</tool_call>"),
                (TXT, b"recovered"),
            ],
        );
        assert_eq!(p3.completed_tool_calls(), 0);
        assert!(p3.has_incomplete_tool_call());
        assert_eq!(out3.content, "recovered");

        // Malformed body recovers cleanly on </tool_call> and accepts subsequent valid call.
        let (p4, _, out4) = run_stream(
            cfg.clone(),
            &[
                (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
                (TXT, b"\nnot_xml_at_all\n"),
                (TOKEN_TOOL_CALL_CLOSE, b"</tool_call>"),
                (TXT, b"\n"),
                (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
                (TXT, b"\n<function=ping>\n</function>\n"),
                (TOKEN_TOOL_CALL_CLOSE, b"</tool_call>"),
            ],
        );
        assert_eq!(p4.completed_tool_calls(), 1);
        assert!(p4.has_incomplete_tool_call());
        assert!(out4.content.is_empty());
        assert_eq!(out4.tool_calls[&0].1, "ping");
        assert_eq!(out4.tool_calls[&0].2, "{}");

        // Tools disabled passes <tool_call> through as plain Content.
        let cfg_disabled = Qwen4ParserConfig {
            prompt_opens_thought: false,
            tools_enabled: false,
            ..Default::default()
        };
        let (p5, _, out5) = run_stream(
            cfg_disabled,
            &[
                (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
                (TXT, b"\n<function=ping>\n</function>\n"),
                (TOKEN_TOOL_CALL_CLOSE, b"</tool_call>"),
            ],
        );
        assert_eq!(p5.completed_tool_calls(), 0);
        assert!(!p5.has_incomplete_tool_call());
        assert!(out5.tool_calls.is_empty());
        assert_eq!(
            out5.content,
            "<tool_call>\n<function=ping>\n</function>\n</tool_call>"
        );
    }

    #[test]
    fn untyped_any_params_parse_json_or_fallback_to_string() {
        let cfg = Qwen4ParserConfig {
            prompt_opens_thought: false,
            tools_enabled: true,
            tool_param_schemas: BTreeMap::new(),
            stream_mode: Qwen4ToolStreamMode::HoldbackStreaming,
        };
        let body = concat!(
            "\n<function=ad_hoc>\n",
            "<parameter=n>\n42\n</parameter>\n",
            "<parameter=flag>\nfalse\n</parameter>\n",
            "<parameter=arr>\n[1, 2]\n</parameter>\n",
            "<parameter=plain>\nhello world\n</parameter>\n",
            "</function>\n",
        );
        let (parser, _, out) = run_stream(
            cfg,
            &[
                (TOKEN_TOOL_CALL_OPEN, b"<tool_call>"),
                (TXT, body.as_bytes()),
                (TOKEN_TOOL_CALL_CLOSE, b"</tool_call>"),
            ],
        );
        assert_eq!(parser.completed_tool_calls(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&out.tool_calls[&0].2).unwrap(),
            json!({
                "n": 42,
                "flag": false,
                "arr": [1, 2],
                "plain": "hello world",
            })
        );
    }
}
