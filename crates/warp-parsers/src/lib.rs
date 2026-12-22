pub mod gemma4;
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
