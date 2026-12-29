use crate::ParsedDelta;
use crate::utf8::Utf8StreamDecoder;

pub const TOKEN_EOS: i32 = 1;
pub const TOKEN_TOOL_CALL_START: i32 = 48;
pub const TOKEN_TOOL_CALL_END: i32 = 49;
pub const TOKEN_TOOL_RESPONSE_START: i32 = 50;
pub const TOKEN_ESCAPE_QUOTE: i32 = 52;
pub const TOKEN_CHANNEL_START: i32 = 100;
pub const TOKEN_CHANNEL_END: i32 = 101;
pub const TOKEN_TURN_END: i32 = 106;
pub const TOKEN_NEWLINE: i32 = 107;
pub const TOKEN_DOUBLE_NEWLINE: i32 = 108;
pub const TOKEN_TRIPLE_NEWLINE: i32 = 109;
pub const TOKEN_THOUGHT_WORD: i32 = 45518;

const THOUGHT_HEADER: &[u8] = b"thought\n";
const CALL_PREFIX: &[u8] = b"call:";
const MAX_CHANNEL_HEADER_TOKENS: u8 = 3;
const MAX_TOOL_HEADER_BYTES: usize = 256;
const MAX_NESTING_DEPTH: usize = 64;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Gemma4ParserConfig {
    pub prompt_opens_thought: bool,
    pub tools_enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContainerFrame {
    ObjectStart,
    ObjectKey,
    ObjectColon,
    ObjectValue,
    ObjectAfterValue,
    ArrayStart,
    ArrayValue,
    ArrayAfterValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonEscape {
    None,
    Backslash,
    Unicode { digits: [u8; 4], len: u8 },
}

impl JsonEscape {
    fn flush_literal(self, out: &mut String) {
        match self {
            Self::None => {}
            Self::Backslash => out.push_str("\\\\"),
            Self::Unicode { digits, len } => {
                out.push_str("\\\\u");
                for &d in &digits[..len as usize] {
                    out.push(d as char);
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyMode {
    Structural,
    RawString,
    RawKey,
    JsonString { escape: JsonEscape },
    JsonKey { escape: JsonEscape },
    BareKey,
    Primitive,
}

#[derive(Debug)]
struct ToolCallState {
    index: u32,
    stack: Vec<ContainerFrame>,
    mode: BodyMode,
    key_buf: String,
    bare_key_buf: Vec<u8>,
    prim_buf: Vec<u8>,
    utf8: Utf8StreamDecoder,
}

impl ToolCallState {
    fn new(index: u32) -> Self {
        Self {
            index,
            stack: vec![ContainerFrame::ObjectStart],
            mode: BodyMode::Structural,
            key_buf: String::new(),
            bare_key_buf: Vec::new(),
            prim_buf: Vec::new(),
            utf8: Utf8StreamDecoder::new(),
        }
    }

    fn finish_value(&mut self) -> bool {
        let Some(top) = self.stack.last_mut() else {
            return false;
        };
        match top {
            ContainerFrame::ObjectValue => {
                *top = ContainerFrame::ObjectAfterValue;
                true
            }
            ContainerFrame::ArrayStart | ContainerFrame::ArrayValue => {
                *top = ContainerFrame::ArrayAfterValue;
                true
            }
            _ => false,
        }
    }

    fn push_container(&mut self, child: ContainerFrame) -> bool {
        if self.stack.len() >= MAX_NESTING_DEPTH || !self.finish_value() {
            return false;
        }
        self.stack.push(child);
        true
    }
}

#[derive(Debug)]
enum ParserState {
    Initial,
    ChannelHeader { buf: Vec<u8>, tokens: u8 },
    InThought,
    Answer,
    ToolHeader { buf: Vec<u8> },
    ToolBody(ToolCallState),
    ToolAfterClose,
    ToolDiscard,
}

#[derive(Debug)]
pub struct Gemma4StreamParser {
    cfg: Gemma4ParserConfig,
    state: ParserState,
    utf8: Utf8StreamDecoder,
    next_call_index: u32,
    completed_tool_calls: u32,
    incomplete_tool_call: bool,
    last_token_was_framing: bool,
}

impl Gemma4StreamParser {
    pub fn new(cfg: Gemma4ParserConfig) -> Self {
        let state = if cfg.prompt_opens_thought {
            ParserState::InThought
        } else {
            ParserState::Initial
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
            ParserState::Initial | ParserState::Answer => {
                self.handle_answer_token(token_id, raw_bytes, out);
            }
            ParserState::ChannelHeader { .. } => {
                self.handle_channel_header_token(token_id, raw_bytes, out);
            }
            ParserState::InThought => {
                self.handle_thought_token(token_id, raw_bytes, out);
            }
            ParserState::ToolHeader { .. } => {
                self.handle_tool_header_token(token_id, raw_bytes, out);
            }
            ParserState::ToolBody(_) => {
                self.handle_tool_body_token(token_id, raw_bytes, out);
            }
            ParserState::ToolAfterClose => {
                self.handle_tool_after_close_token(token_id, raw_bytes, out);
            }
            ParserState::ToolDiscard => {
                self.last_token_was_framing = true;
                if token_id == TOKEN_TOOL_CALL_END {
                    self.state = ParserState::Answer;
                }
            }
        }
    }

    pub fn finish(&mut self, out: &mut Vec<ParsedDelta>) {
        match std::mem::replace(&mut self.state, ParserState::Answer) {
            ParserState::Initial | ParserState::Answer => {
                self.flush_utf8_content(out);
            }
            ParserState::InThought => {
                self.flush_utf8_reasoning(out);
                self.state = ParserState::InThought;
            }
            ParserState::ChannelHeader { buf, .. } => {
                if !THOUGHT_HEADER.starts_with(&buf) {
                    self.emit_channel_fallback(&buf, out);
                    self.flush_utf8_content(out);
                }
            }
            ParserState::ToolHeader { .. } => {
                self.incomplete_tool_call = true;
            }
            ParserState::ToolBody(body) => {
                flush_pending_json_escape(&body, out);
                self.incomplete_tool_call = true;
            }
            ParserState::ToolAfterClose | ParserState::ToolDiscard => {}
        }
    }

    fn handle_answer_token(&mut self, token_id: i32, raw_bytes: &[u8], out: &mut Vec<ParsedDelta>) {
        match token_id {
            TOKEN_CHANNEL_START => {
                self.last_token_was_framing = true;
                self.flush_utf8_content(out);
                self.state = ParserState::ChannelHeader {
                    buf: Vec::new(),
                    tokens: 0,
                };
            }
            TOKEN_CHANNEL_END => {
                self.last_token_was_framing = true;
                self.flush_utf8_content(out);
                self.state = ParserState::Answer;
            }
            TOKEN_TOOL_CALL_START if self.cfg.tools_enabled => {
                self.last_token_was_framing = true;
                self.flush_utf8_content(out);
                self.state = ParserState::ToolHeader { buf: Vec::new() };
            }
            TOKEN_TOOL_CALL_END if self.cfg.tools_enabled => {
                self.last_token_was_framing = true;
                self.flush_utf8_content(out);
                self.state = ParserState::Answer;
            }
            _ => {
                self.state = ParserState::Answer;
                self.push_content_bytes(raw_bytes, out);
            }
        }
    }

    fn handle_thought_token(
        &mut self,
        token_id: i32,
        raw_bytes: &[u8],
        out: &mut Vec<ParsedDelta>,
    ) {
        if token_id == TOKEN_CHANNEL_END {
            self.last_token_was_framing = true;
            self.flush_utf8_reasoning(out);
            self.state = ParserState::Answer;
            return;
        }
        self.push_reasoning_bytes(raw_bytes, out);
    }

    fn handle_channel_header_token(
        &mut self,
        token_id: i32,
        raw_bytes: &[u8],
        out: &mut Vec<ParsedDelta>,
    ) {
        let ParserState::ChannelHeader { buf, tokens } = &mut self.state else {
            return;
        };

        if token_id == TOKEN_CHANNEL_END {
            self.last_token_was_framing = true;
            let buffered = std::mem::take(buf);
            self.state = ParserState::Answer;
            if !buffered.is_empty() && buffered != b"thought" {
                self.emit_channel_fallback(&buffered, out);
            }
            return;
        }

        if token_id == TOKEN_CHANNEL_START {
            self.last_token_was_framing = true;
            let buffered = std::mem::take(buf);
            *tokens = 0;
            self.emit_channel_fallback(&buffered, out);
            self.flush_utf8_content(out);
            return;
        }

        if token_id == TOKEN_TOOL_CALL_START && self.cfg.tools_enabled {
            self.last_token_was_framing = true;
            let buffered = std::mem::take(buf);
            self.state = ParserState::Answer;
            self.emit_channel_fallback(&buffered, out);
            self.flush_utf8_content(out);
            self.state = ParserState::ToolHeader { buf: Vec::new() };
            return;
        }

        buf.extend_from_slice(raw_bytes);
        *tokens += 1;

        if buf.starts_with(THOUGHT_HEADER) {
            let trailing = buf[THOUGHT_HEADER.len()..].to_vec();
            self.state = ParserState::InThought;
            if trailing.is_empty() {
                self.last_token_was_framing = true;
            } else {
                self.push_reasoning_bytes(&trailing, out);
            }
            return;
        }

        if THOUGHT_HEADER.starts_with(buf) && *tokens < MAX_CHANNEL_HEADER_TOKENS {
            self.last_token_was_framing = true;
            return;
        }

        let buffered = std::mem::take(buf);
        self.state = ParserState::Answer;
        self.emit_channel_fallback(&buffered, out);
    }

    fn handle_tool_header_token(
        &mut self,
        token_id: i32,
        raw_bytes: &[u8],
        out: &mut Vec<ParsedDelta>,
    ) {
        let ParserState::ToolHeader { buf } = &mut self.state else {
            return;
        };

        if token_id == TOKEN_TOOL_CALL_END {
            self.last_token_was_framing = true;
            let buffered = std::mem::take(buf);
            self.state = ParserState::Answer;
            if let Some(rest) = buffered.strip_prefix(CALL_PREFIX) {
                let name = String::from_utf8_lossy(rest).trim().to_string();
                if !name.is_empty() {
                    let index = self.alloc_call_index();
                    out.push(ParsedDelta::ToolCallStart {
                        index,
                        id: format!("call_{index}"),
                        name,
                    });
                    out.push(ParsedDelta::ToolCallArgs {
                        index,
                        arguments: "{}".to_string(),
                    });
                    self.completed_tool_calls += 1;
                }
            } else {
                self.emit_tool_header_fallback(&buffered, out);
            }
            return;
        }

        if token_id == TOKEN_TOOL_CALL_START {
            self.last_token_was_framing = true;
            let buffered = std::mem::take(buf);
            self.emit_tool_header_fallback(&buffered, out);
            self.flush_utf8_content(out);
            return;
        }

        if token_id == TOKEN_CHANNEL_START {
            self.last_token_was_framing = true;
            let buffered = std::mem::take(buf);
            self.emit_tool_header_fallback(&buffered, out);
            self.flush_utf8_content(out);
            self.state = ParserState::ChannelHeader {
                buf: Vec::new(),
                tokens: 0,
            };
            return;
        }

        if token_id == TOKEN_ESCAPE_QUOTE || token_id == TOKEN_CHANNEL_END {
            self.last_token_was_framing = true;
            let buffered = std::mem::take(buf);
            if buffered.starts_with(CALL_PREFIX) {
                self.state = ParserState::ToolDiscard;
            } else {
                self.state = ParserState::Answer;
                self.emit_tool_header_fallback(&buffered, out);
            }
            return;
        }

        buf.extend_from_slice(raw_bytes);

        let check_len = buf.len().min(CALL_PREFIX.len());
        if buf[..check_len] != CALL_PREFIX[..check_len] {
            let buffered = std::mem::take(buf);
            self.state = ParserState::Answer;
            self.emit_tool_header_fallback(&buffered, out);
            return;
        }

        if buf.len() < CALL_PREFIX.len() {
            self.last_token_was_framing = true;
            return;
        }

        let after_prefix = &buf[CALL_PREFIX.len()..];
        let brace_rel = after_prefix.iter().position(|&b| b == b'{');
        let header_end = brace_rel.map_or(buf.len(), |rel| CALL_PREFIX.len() + rel);
        let name_bytes = &buf[CALL_PREFIX.len()..header_end];
        if header_end > MAX_TOOL_HEADER_BYTES
            || name_bytes.iter().copied().any(is_invalid_tool_name_byte)
        {
            self.last_token_was_framing = true;
            self.incomplete_tool_call = true;
            self.state = ParserState::ToolDiscard;
            return;
        }

        let Some(brace_rel) = brace_rel else {
            self.last_token_was_framing = true;
            return;
        };

        let brace_pos = CALL_PREFIX.len() + brace_rel;
        let name = String::from_utf8_lossy(&buf[CALL_PREFIX.len()..brace_pos])
            .trim()
            .to_string();
        let trailing = buf[brace_pos + 1..].to_vec();

        if name.is_empty() {
            self.last_token_was_framing = true;
            self.state = ParserState::ToolDiscard;
            return;
        }

        let index = self.alloc_call_index();
        out.push(ParsedDelta::ToolCallStart {
            index,
            id: format!("call_{index}"),
            name,
        });

        let mut args_out = String::from("{");
        let mut body = ToolCallState::new(index);
        let outcome = if trailing.is_empty() {
            BodyStep::Continue
        } else {
            process_body_bytes(&mut body, &trailing, &mut args_out)
        };

        if outcome != BodyStep::Malformed {
            emit_args(index, args_out, out);
        }
        self.apply_body_outcome(body, outcome);
    }

    fn handle_tool_body_token(
        &mut self,
        token_id: i32,
        raw_bytes: &[u8],
        out: &mut Vec<ParsedDelta>,
    ) {
        let ParserState::ToolBody(mut body) =
            std::mem::replace(&mut self.state, ParserState::Answer)
        else {
            return;
        };

        if token_id == TOKEN_TOOL_CALL_END {
            self.last_token_was_framing = true;
            flush_pending_json_escape(&body, out);
            self.incomplete_tool_call = true;
            self.state = ParserState::Answer;
            return;
        }

        if token_id == TOKEN_TOOL_CALL_START
            && !matches!(body.mode, BodyMode::RawString | BodyMode::RawKey)
        {
            self.last_token_was_framing = true;
            self.incomplete_tool_call = true;
            self.state = ParserState::ToolHeader { buf: Vec::new() };
            return;
        }

        let index = body.index;
        let mut args_out = String::new();
        let outcome = if token_id == TOKEN_ESCAPE_QUOTE {
            self.last_token_was_framing = true;
            process_escape_quote(&mut body, &mut args_out)
        } else {
            process_body_bytes(&mut body, raw_bytes, &mut args_out)
        };

        if outcome == BodyStep::Malformed {
            self.last_token_was_framing = true;
        } else {
            emit_args(index, args_out, out);
        }
        self.apply_body_outcome(body, outcome);
    }

    fn handle_tool_after_close_token(
        &mut self,
        token_id: i32,
        raw_bytes: &[u8],
        out: &mut Vec<ParsedDelta>,
    ) {
        self.last_token_was_framing = true;
        match token_id {
            TOKEN_TOOL_CALL_END => {
                self.state = ParserState::Answer;
            }
            TOKEN_TOOL_CALL_START => {
                self.state = ParserState::ToolHeader { buf: Vec::new() };
            }
            TOKEN_CHANNEL_START => {
                self.state = ParserState::ChannelHeader {
                    buf: Vec::new(),
                    tokens: 0,
                };
            }
            _ => {
                let _ = (raw_bytes, out);
            }
        }
    }

    fn apply_body_outcome(&mut self, body: ToolCallState, outcome: BodyStep) {
        match outcome {
            BodyStep::Continue => {
                self.state = ParserState::ToolBody(body);
            }
            BodyStep::Complete => {
                self.completed_tool_calls += 1;
                self.state = ParserState::ToolAfterClose;
            }
            BodyStep::Malformed => {
                self.incomplete_tool_call = true;
                self.state = ParserState::ToolDiscard;
            }
        }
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

    fn emit_channel_fallback(&mut self, buffered: &[u8], out: &mut Vec<ParsedDelta>) {
        let mut text = String::from("<|channel>");
        self.utf8.push_bytes(buffered, &mut text);
        out.push(ParsedDelta::Content(text));
    }

    fn emit_tool_header_fallback(&mut self, buffered: &[u8], out: &mut Vec<ParsedDelta>) {
        let mut text = String::from("<|tool_call>");
        self.utf8.push_bytes(buffered, &mut text);
        out.push(ParsedDelta::Content(text));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyStep {
    Continue,
    Complete,
    Malformed,
}

fn process_escape_quote(body: &mut ToolCallState, args_out: &mut String) -> BodyStep {
    match body.mode {
        BodyMode::RawString => {
            let mut decoded = String::new();
            body.utf8.finish(&mut decoded);
            push_json_escaped(args_out, &decoded);
            args_out.push('"');
            body.mode = BodyMode::Structural;
            if body.finish_value() {
                BodyStep::Continue
            } else {
                BodyStep::Malformed
            }
        }
        BodyMode::RawKey => {
            let mut decoded = String::new();
            body.utf8.finish(&mut decoded);
            push_json_escaped(&mut body.key_buf, &decoded);
            body.mode = BodyMode::Structural;
            if let Some(top) = body.stack.last_mut() {
                *top = ContainerFrame::ObjectColon;
                BodyStep::Continue
            } else {
                BodyStep::Malformed
            }
        }
        BodyMode::Structural => match body.stack.last().copied() {
            Some(ContainerFrame::ObjectStart | ContainerFrame::ObjectKey) => {
                body.key_buf.clear();
                body.utf8.clear();
                body.mode = BodyMode::RawKey;
                BodyStep::Continue
            }
            Some(
                ContainerFrame::ObjectValue
                | ContainerFrame::ArrayStart
                | ContainerFrame::ArrayValue,
            ) => {
                args_out.push('"');
                body.utf8.clear();
                body.mode = BodyMode::RawString;
                BodyStep::Continue
            }
            _ => BodyStep::Malformed,
        },
        _ => BodyStep::Malformed,
    }
}

fn process_body_bytes(body: &mut ToolCallState, bytes: &[u8], args_out: &mut String) -> BodyStep {
    match body.mode {
        BodyMode::RawString => {
            decode_raw_bytes(&mut body.utf8, bytes, args_out);
            return BodyStep::Continue;
        }
        BodyMode::RawKey => {
            decode_raw_bytes(&mut body.utf8, bytes, &mut body.key_buf);
            return BodyStep::Continue;
        }
        _ => {}
    }

    let mut i = 0;
    while i < bytes.len() {
        let (advance, step) = match body.mode {
            BodyMode::JsonString { escape } => {
                step_json_string_body(body, &bytes[i..], escape, args_out)
            }
            BodyMode::JsonKey { escape } => step_json_key_body(body, &bytes[i..], escape),
            BodyMode::BareKey => (1, step_bare_key_byte(body, bytes[i], args_out)),
            BodyMode::Primitive => step_primitive_byte(body, bytes[i], args_out),
            BodyMode::Structural => (1, step_structural(body, bytes[i], args_out)),
            BodyMode::RawString | BodyMode::RawKey => (0, BodyStep::Malformed),
        };
        i += advance;
        if step != BodyStep::Continue {
            return step;
        }
    }

    BodyStep::Continue
}

fn decode_raw_bytes(utf8: &mut Utf8StreamDecoder, bytes: &[u8], dst: &mut String) {
    let mut decoded = String::new();
    utf8.push_bytes(bytes, &mut decoded);
    push_json_escaped(dst, &decoded);
}

fn step_json_string_body(
    body: &mut ToolCallState,
    slice: &[u8],
    escape: JsonEscape,
    args_out: &mut String,
) -> (usize, BodyStep) {
    let (consumed, closed, new_escape) = step_json_string(&mut body.utf8, slice, escape, args_out);
    if !closed {
        body.mode = BodyMode::JsonString { escape: new_escape };
        return (consumed, BodyStep::Continue);
    }
    args_out.push('"');
    body.mode = BodyMode::Structural;
    let step = if body.finish_value() {
        BodyStep::Continue
    } else {
        BodyStep::Malformed
    };
    (consumed, step)
}

fn step_json_key_body(
    body: &mut ToolCallState,
    slice: &[u8],
    escape: JsonEscape,
) -> (usize, BodyStep) {
    let (consumed, closed, new_escape) =
        step_json_string(&mut body.utf8, slice, escape, &mut body.key_buf);
    if !closed {
        body.mode = BodyMode::JsonKey { escape: new_escape };
        return (consumed, BodyStep::Continue);
    }
    body.mode = BodyMode::Structural;
    let Some(top) = body.stack.last_mut() else {
        return (consumed, BodyStep::Malformed);
    };
    *top = ContainerFrame::ObjectColon;
    (consumed, BodyStep::Continue)
}

fn step_bare_key_byte(body: &mut ToolCallState, b: u8, args_out: &mut String) -> BodyStep {
    if b == b':' {
        return finish_bare_key(body, args_out);
    }
    if matches!(b, b'{' | b'}' | b'[' | b']' | b',') {
        return BodyStep::Malformed;
    }
    body.bare_key_buf.push(b);
    BodyStep::Continue
}

fn finish_bare_key(body: &mut ToolCallState, args_out: &mut String) -> BodyStep {
    while body
        .bare_key_buf
        .last()
        .is_some_and(u8::is_ascii_whitespace)
    {
        body.bare_key_buf.pop();
    }
    if body.bare_key_buf.is_empty() {
        return BodyStep::Malformed;
    }
    let key = String::from_utf8_lossy(&body.bare_key_buf);
    args_out.push('"');
    push_json_escaped(args_out, &key);
    args_out.push_str("\":");
    body.bare_key_buf.clear();
    body.mode = BodyMode::Structural;
    let Some(top) = body.stack.last_mut() else {
        return BodyStep::Malformed;
    };
    *top = ContainerFrame::ObjectValue;
    BodyStep::Continue
}

fn step_primitive_byte(
    body: &mut ToolCallState,
    b: u8,
    args_out: &mut String,
) -> (usize, BodyStep) {
    if b.is_ascii_whitespace() || matches!(b, b',' | b'}' | b']') {
        // Do not advance: re-process the delimiter in Structural mode.
        return (0, finish_primitive(body, args_out));
    }
    if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'+' | b'-') {
        body.prim_buf.push(b);
        return (1, BodyStep::Continue);
    }
    (0, BodyStep::Malformed)
}

fn finish_primitive(body: &mut ToolCallState, args_out: &mut String) -> BodyStep {
    if !is_valid_json_primitive(&body.prim_buf) {
        return BodyStep::Malformed;
    }
    if let Ok(prim) = std::str::from_utf8(&body.prim_buf) {
        args_out.push_str(prim);
    }
    body.prim_buf.clear();
    body.mode = BodyMode::Structural;
    if body.finish_value() {
        BodyStep::Continue
    } else {
        BodyStep::Malformed
    }
}

fn step_structural(body: &mut ToolCallState, b: u8, args_out: &mut String) -> BodyStep {
    if b.is_ascii_whitespace() {
        return BodyStep::Continue;
    }

    let Some(top) = body.stack.last().copied() else {
        return BodyStep::Complete;
    };

    match top {
        ContainerFrame::ObjectStart => match b {
            b'}' => pop_and_emit(body, '}', args_out),
            b'"' => {
                body.key_buf.clear();
                body.utf8.clear();
                body.mode = BodyMode::JsonKey {
                    escape: JsonEscape::None,
                };
                BodyStep::Continue
            }
            b':' | b',' | b'{' | b'[' | b']' => BodyStep::Malformed,
            _ => {
                body.bare_key_buf.clear();
                body.bare_key_buf.push(b);
                body.mode = BodyMode::BareKey;
                BodyStep::Continue
            }
        },
        ContainerFrame::ObjectKey => match b {
            b'"' => {
                body.key_buf.clear();
                body.utf8.clear();
                body.mode = BodyMode::JsonKey {
                    escape: JsonEscape::None,
                };
                BodyStep::Continue
            }
            b':' | b',' | b'{' | b'}' | b'[' | b']' => BodyStep::Malformed,
            _ => {
                body.bare_key_buf.clear();
                body.bare_key_buf.push(b);
                body.mode = BodyMode::BareKey;
                BodyStep::Continue
            }
        },
        ContainerFrame::ObjectColon => {
            if b != b':' {
                return BodyStep::Malformed;
            }
            args_out.push('"');
            args_out.push_str(&body.key_buf);
            args_out.push_str("\":");
            body.key_buf.clear();
            if let Some(frame) = body.stack.last_mut() {
                *frame = ContainerFrame::ObjectValue;
            }
            BodyStep::Continue
        }
        ContainerFrame::ObjectValue => start_value(body, b, args_out),
        ContainerFrame::ObjectAfterValue => match b {
            b',' => {
                args_out.push(',');
                if let Some(frame) = body.stack.last_mut() {
                    *frame = ContainerFrame::ObjectKey;
                }
                BodyStep::Continue
            }
            b'}' => pop_and_emit(body, '}', args_out),
            _ => BodyStep::Malformed,
        },
        ContainerFrame::ArrayStart => {
            if b == b']' {
                pop_and_emit(body, ']', args_out)
            } else {
                start_value(body, b, args_out)
            }
        }
        ContainerFrame::ArrayValue => start_value(body, b, args_out),
        ContainerFrame::ArrayAfterValue => match b {
            b',' => {
                args_out.push(',');
                if let Some(frame) = body.stack.last_mut() {
                    *frame = ContainerFrame::ArrayValue;
                }
                BodyStep::Continue
            }
            b']' => pop_and_emit(body, ']', args_out),
            _ => BodyStep::Malformed,
        },
    }
}

fn start_value(body: &mut ToolCallState, b: u8, args_out: &mut String) -> BodyStep {
    match b {
        b'{' => {
            if !body.push_container(ContainerFrame::ObjectStart) {
                return BodyStep::Malformed;
            }
            args_out.push('{');
            BodyStep::Continue
        }
        b'[' => {
            if !body.push_container(ContainerFrame::ArrayStart) {
                return BodyStep::Malformed;
            }
            args_out.push('[');
            BodyStep::Continue
        }
        b'"' => {
            args_out.push('"');
            body.utf8.clear();
            body.mode = BodyMode::JsonString {
                escape: JsonEscape::None,
            };
            BodyStep::Continue
        }
        b't' | b'f' | b'n' | b'-' | b'0'..=b'9' => {
            body.prim_buf.clear();
            body.prim_buf.push(b);
            body.mode = BodyMode::Primitive;
            BodyStep::Continue
        }
        _ => BodyStep::Malformed,
    }
}

fn pop_and_emit(body: &mut ToolCallState, closer: char, args_out: &mut String) -> BodyStep {
    args_out.push(closer);
    body.stack.pop();
    if body.stack.is_empty() {
        BodyStep::Complete
    } else {
        BodyStep::Continue
    }
}

fn flush_pending_json_escape(body: &ToolCallState, out: &mut Vec<ParsedDelta>) {
    if let BodyMode::JsonString { escape } = body.mode {
        let mut args_out = String::new();
        escape.flush_literal(&mut args_out);
        emit_args(body.index, args_out, out);
    }
}

fn step_json_string(
    utf8: &mut Utf8StreamDecoder,
    bytes: &[u8],
    mut escape: JsonEscape,
    out: &mut String,
) -> (usize, bool, JsonEscape) {
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] >= 0x80 {
            escape.flush_literal(out);
            escape = JsonEscape::None;
            i += consume_non_ascii_run(utf8, &bytes[i..], out);
            continue;
        }

        if !utf8.is_empty() {
            utf8.finish(out);
        }

        let b = bytes[i];
        i += 1;
        let (closed, next_escape) = step_json_ascii_byte(b, escape, out);
        if closed {
            return (i, true, JsonEscape::None);
        }
        escape = next_escape;
    }
    (i, false, escape)
}

fn consume_non_ascii_run(utf8: &mut Utf8StreamDecoder, bytes: &[u8], out: &mut String) -> usize {
    let mut len = 0;
    while len < bytes.len() && bytes[len] >= 0x80 {
        len += 1;
    }
    utf8.push_bytes(&bytes[..len], out);
    len
}

fn step_json_ascii_byte(b: u8, escape: JsonEscape, out: &mut String) -> (bool, JsonEscape) {
    match escape {
        JsonEscape::Unicode { digits, len } => step_unicode_escape_byte(b, digits, len, out),
        JsonEscape::Backslash => (false, step_backslash_escape_byte(b, out)),
        JsonEscape::None => step_plain_json_ascii_byte(b, out),
    }
}

fn step_unicode_escape_byte(
    b: u8,
    mut digits: [u8; 4],
    len: u8,
    out: &mut String,
) -> (bool, JsonEscape) {
    if b.is_ascii_hexdigit() {
        digits[len as usize] = b;
        if len == 3 {
            out.push_str("\\u");
            for d in digits {
                out.push(d as char);
            }
            return (false, JsonEscape::None);
        }
        return (
            false,
            JsonEscape::Unicode {
                digits,
                len: len + 1,
            },
        );
    }
    JsonEscape::Unicode { digits, len }.flush_literal(out);
    step_plain_json_ascii_byte(b, out)
}

fn step_backslash_escape_byte(b: u8, out: &mut String) -> JsonEscape {
    if b == b'u' {
        return JsonEscape::Unicode {
            digits: [0; 4],
            len: 0,
        };
    }
    if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
        out.push('\\');
        out.push(b as char);
    } else {
        out.push_str("\\\\");
        push_json_escaped_ascii(out, b);
    }
    JsonEscape::None
}

fn step_plain_json_ascii_byte(b: u8, out: &mut String) -> (bool, JsonEscape) {
    if b == b'\\' {
        (false, JsonEscape::Backslash)
    } else if b == b'"' {
        (true, JsonEscape::None)
    } else {
        push_json_escaped_ascii(out, b);
        (false, JsonEscape::None)
    }
}

fn is_invalid_tool_name_byte(b: u8) -> bool {
    b < 0x20 || b == 0x7F || matches!(b, b'}' | b'[' | b']' | b',' | b'"')
}

fn emit_args(index: u32, arguments: String, out: &mut Vec<ParsedDelta>) {
    if !arguments.is_empty() {
        out.push(ParsedDelta::ToolCallArgs { index, arguments });
    }
}

fn is_stop_token(token_id: i32) -> bool {
    matches!(
        token_id,
        TOKEN_EOS | TOKEN_TOOL_RESPONSE_START | TOKEN_TURN_END
    )
}

fn is_valid_json_primitive(bytes: &[u8]) -> bool {
    matches!(bytes, b"true" | b"false" | b"null") || is_valid_json_number(bytes)
}

fn is_valid_json_number(bytes: &[u8]) -> bool {
    let len = bytes.len();
    let mut i = 0;
    if i < len && bytes[i] == b'-' {
        i += 1;
    }
    if i >= len {
        return false;
    }
    if bytes[i] == b'0' {
        i += 1;
    } else if bytes[i].is_ascii_digit() {
        i += 1;
        while i < len && bytes[i].is_ascii_digit() {
            i += 1;
        }
    } else {
        return false;
    }
    if i < len && bytes[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < len && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return false;
        }
    }
    if i < len && matches!(bytes[i], b'e' | b'E') {
        i += 1;
        if i < len && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < len && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return false;
        }
    }
    i == len
}

pub(crate) fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        if ch.is_ascii() {
            push_json_escaped_ascii(out, ch as u8);
        } else {
            out.push(ch);
        }
    }
}

fn push_json_escaped_ascii(out: &mut String, b: u8) {
    match b {
        b'"' => out.push_str("\\\""),
        b'\\' => out.push_str("\\\\"),
        0x08 => out.push_str("\\b"),
        0x0c => out.push_str("\\f"),
        b'\n' => out.push_str("\\n"),
        b'\r' => out.push_str("\\r"),
        b'\t' => out.push_str("\\t"),
        0x00..=0x1f => {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            out.push_str("\\u00");
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        _ => out.push(b as char),
    }
}
