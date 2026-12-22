use thiserror::Error;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("bad request: {0}")]
    BadRequest(String),

    #[error("chat template exceeded execution fuel limit")]
    TemplateFuelExceeded,

    #[error("chat template render failed: {0}")]
    TemplateRender(String),

    #[error("tokenization failed: {0}")]
    Tokenize(String),

    #[error("grammar compilation failed: {0}")]
    GrammarCompile(String),

    #[error("tokenizer worker pool is closed")]
    PoolClosed,

    #[error("tokenizer task was cancelled")]
    Cancelled,
}
