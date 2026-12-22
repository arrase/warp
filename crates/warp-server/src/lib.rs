#![forbid(unsafe_code)]

pub mod config;
pub mod dto;
pub mod metrics;
pub mod routes;
pub mod server;
pub mod state;

pub use config::{DEFAULT_MAX_CONCURRENCY, ServerRuntimeConfig};
pub use dto::{
    AnswerNowResponse, ChatCompletionChoice, ChatCompletionChunk, ChatCompletionChunkChoice,
    ChatCompletionRequest, ChatCompletionResponse, ChatTemplateKwargsDto, ChunkDelta,
    CompletionTokensDetails, HealthResponse, JsonSchemaFormatDto, LogprobsContent, ModelObject,
    ModelsListResponse, PromptTokensDetails, ReasoningEffortDto, ResponseFormatDto,
    ResponseMessage, StopSequences, StreamOptionsDto, TokenLogprob, ToolCall, ToolCallDelta,
    ToolCallFunction, ToolCallFunctionDelta, ToolChoiceDto, TopLogprob, Usage,
};
pub use metrics::{PROMETHEUS_CONTENT_TYPE, ServerMetrics};
pub use server::{NoDelayTcpListener, build_router, serve_with_shutdown};
pub use state::{
    AppState, CancelHandle, EventFields, EventStreamRx, EventTopLogprobs, InferenceBackend,
    LoadedModel, MockEvent, ModelHandle, ModelLoadSpec, ModelQueryEntry, PrepareInput,
    PreparedPrompt, ReceivedEvent, SubmitParams, WarpRuntime,
};
