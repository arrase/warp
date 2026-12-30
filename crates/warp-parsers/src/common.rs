use crate::ParsedDelta;
use crate::utf8::Utf8StreamDecoder;

#[derive(Debug, Default)]
pub(crate) struct StreamParserCommon {
    pub(crate) utf8: Utf8StreamDecoder,
    next_call_index: u32,
    pub(crate) completed_tool_calls: u32,
    pub(crate) incomplete_tool_call: bool,
    pub(crate) last_token_was_framing: bool,
}

impl StreamParserCommon {
    pub(crate) fn begin_token(&mut self, is_stop: bool) -> bool {
        self.last_token_was_framing = is_stop;
        is_stop
    }

    pub(crate) fn alloc_call_index(&mut self) -> u32 {
        let index = self.next_call_index;
        self.next_call_index += 1;
        index
    }

    pub(crate) fn push_content_bytes(&mut self, bytes: &[u8], out: &mut Vec<ParsedDelta>) {
        self.push_delta_bytes(bytes, out, ParsedDelta::Content);
    }

    pub(crate) fn flush_utf8_content(&mut self, out: &mut Vec<ParsedDelta>) {
        self.flush_utf8_delta(out, ParsedDelta::Content);
    }

    pub(crate) fn push_reasoning_bytes(&mut self, bytes: &[u8], out: &mut Vec<ParsedDelta>) {
        self.push_delta_bytes(bytes, out, ParsedDelta::Reasoning);
    }

    pub(crate) fn flush_utf8_reasoning(&mut self, out: &mut Vec<ParsedDelta>) {
        self.flush_utf8_delta(out, ParsedDelta::Reasoning);
    }

    fn push_delta_bytes(
        &mut self,
        bytes: &[u8],
        out: &mut Vec<ParsedDelta>,
        wrap: fn(String) -> ParsedDelta,
    ) {
        let mut text = String::new();
        self.utf8.push_bytes(bytes, &mut text);
        if !text.is_empty() {
            out.push(wrap(text));
        }
    }

    fn flush_utf8_delta(&mut self, out: &mut Vec<ParsedDelta>, wrap: fn(String) -> ParsedDelta) {
        let mut text = String::new();
        self.utf8.finish(&mut text);
        if !text.is_empty() {
            out.push(wrap(text));
        }
    }
}

macro_rules! impl_stream_parser_common_accessors {
    ($parser:ty) => {
        impl $parser {
            pub fn completed_tool_calls(&self) -> u32 {
                self.common.completed_tool_calls
            }

            pub fn has_incomplete_tool_call(&self) -> bool {
                self.common.incomplete_tool_call
            }

            pub fn was_control_or_framing(&self) -> bool {
                self.common.last_token_was_framing
            }
        }
    };
}

pub(crate) use impl_stream_parser_common_accessors;

pub(crate) fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        if ch.is_ascii() {
            push_json_escaped_ascii(out, ch as u8);
        } else {
            out.push(ch);
        }
    }
}

pub(crate) fn push_json_escaped_ascii(out: &mut String, b: u8) {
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
