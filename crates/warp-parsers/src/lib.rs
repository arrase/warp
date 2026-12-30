mod common;
pub mod gemma4;
pub mod qwen4;
pub mod utf8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedDelta {
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: u32,
        id: String,
        name: String,
    },
    ToolCallArgs {
        index: u32,
        arguments: String,
    },
}

#[derive(Debug)]
pub enum ChatStreamParser {
    Gemma4(gemma4::Gemma4StreamParser),
    Qwen4(qwen4::Qwen4StreamParser),
}

impl ChatStreamParser {
    pub fn push_token(&mut self, token_id: i32, raw_bytes: &[u8], out: &mut Vec<ParsedDelta>) {
        match self {
            Self::Gemma4(parser) => parser.push_token(token_id, raw_bytes, out),
            Self::Qwen4(parser) => parser.push_token(token_id, raw_bytes, out),
        }
    }

    pub fn finish(&mut self, out: &mut Vec<ParsedDelta>) {
        match self {
            Self::Gemma4(parser) => parser.finish(out),
            Self::Qwen4(parser) => parser.finish(out),
        }
    }

    pub fn completed_tool_calls(&self) -> u32 {
        match self {
            Self::Gemma4(parser) => parser.completed_tool_calls(),
            Self::Qwen4(parser) => parser.completed_tool_calls(),
        }
    }

    pub fn has_incomplete_tool_call(&self) -> bool {
        match self {
            Self::Gemma4(parser) => parser.has_incomplete_tool_call(),
            Self::Qwen4(parser) => parser.has_incomplete_tool_call(),
        }
    }

    pub fn in_thought(&self) -> bool {
        match self {
            Self::Gemma4(parser) => parser.in_thought(),
            Self::Qwen4(parser) => parser.in_thought(),
        }
    }

    pub fn was_control_or_framing(&self) -> bool {
        match self {
            Self::Gemma4(parser) => parser.was_control_or_framing(),
            Self::Qwen4(parser) => parser.was_control_or_framing(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_stream_parser_forwards_gemma4_and_qwen4() {
        let mut gemma = ChatStreamParser::Gemma4(gemma4::Gemma4StreamParser::new(
            gemma4::Gemma4ParserConfig {
                prompt_opens_thought: true,
                tools_enabled: false,
            },
        ));
        let mut deltas = Vec::new();
        assert!(gemma.in_thought());
        gemma.push_token(2000, b"plan", &mut deltas);
        assert!(!gemma.was_control_or_framing());
        gemma.push_token(gemma4::TOKEN_CHANNEL_END, b"<channel|>", &mut deltas);
        assert!(gemma.was_control_or_framing());
        assert!(!gemma.in_thought());
        gemma.push_token(2000, b"done", &mut deltas);
        gemma.finish(&mut deltas);
        assert_eq!(gemma.completed_tool_calls(), 0);
        assert!(!gemma.has_incomplete_tool_call());
        assert_eq!(
            deltas,
            vec![
                ParsedDelta::Reasoning("plan".to_owned()),
                ParsedDelta::Content("done".to_owned()),
            ]
        );

        let mut qwen =
            ChatStreamParser::Qwen4(qwen4::Qwen4StreamParser::new(qwen4::Qwen4ParserConfig {
                prompt_opens_thought: true,
                tools_enabled: true,
                ..Default::default()
            }));
        deltas.clear();
        assert!(qwen.in_thought());
        qwen.push_token(100, b"think", &mut deltas);
        assert!(!qwen.was_control_or_framing());
        qwen.push_token(qwen4::TOKEN_THINK_CLOSE, b"</think>", &mut deltas);
        assert!(qwen.was_control_or_framing());
        assert!(!qwen.in_thought());
        qwen.push_token(100, b"\n\n", &mut deltas);
        qwen.push_token(qwen4::TOKEN_TOOL_CALL_OPEN, b"<tool_call>", &mut deltas);
        qwen.push_token(100, b"\n<function=ping>\n</function>\n", &mut deltas);
        qwen.push_token(qwen4::TOKEN_TOOL_CALL_CLOSE, b"</tool_call>", &mut deltas);
        qwen.finish(&mut deltas);
        assert_eq!(qwen.completed_tool_calls(), 1);
        assert!(!qwen.has_incomplete_tool_call());
        assert_eq!(
            deltas,
            vec![
                ParsedDelta::Reasoning("think".to_owned()),
                ParsedDelta::ToolCallStart {
                    index: 0,
                    id: "call_0".to_owned(),
                    name: "ping".to_owned(),
                },
                ParsedDelta::ToolCallArgs {
                    index: 0,
                    arguments: "{}".to_owned(),
                },
            ]
        );
    }
}
