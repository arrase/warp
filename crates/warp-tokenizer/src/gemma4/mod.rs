pub mod embed;
pub mod grammar;
pub mod template;
pub mod tokenizer;

// Temporary compatibility re-exports for `warp-server` until Wave 4A migrates imports
// directly to `warp_tokenizer::*`.
pub use crate::chat::*;
pub use crate::grammar_common::*;

pub use embed::{EMBED_VALID_DIMENSIONS, EmbedContentPart, EmbeddingGemma2Encoder};
pub use grammar::{Gemma4GrammarCompiler, translate_tools_to_lark};
pub use template::{
    DEFAULT_TEMPLATE_FUEL, DEFAULT_TEMPLATE_RECURSION_LIMIT, Gemma4Template, RenderOptions,
    prompt_tokens_open_thought,
};
pub use tokenizer::{
    Gemma4Tokenizer, TOKEN_BOS, TOKEN_CHANNEL_END, TOKEN_CHANNEL_START, TOKEN_EOS,
    TOKEN_ESCAPE_QUOTE, TOKEN_NEWLINE, TOKEN_THOUGHT_WORD, TOKEN_TOOL_CALL_END,
    TOKEN_TOOL_CALL_START, TOKEN_TOOL_RESPONSE_START, TOKEN_TURN_END, TOKEN_TURN_START,
};
