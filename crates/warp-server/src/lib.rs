#![forbid(unsafe_code)]

pub mod config;
pub mod dto;
pub mod media;
pub mod metrics;
pub mod routes;
pub mod server;
pub mod state;

pub use config::{DEFAULT_MAX_CONCURRENCY, ServerRuntimeConfig};
pub use dto::{
    AnswerNowResponse, ChatCompletionChoice, ChatCompletionChunk, ChatCompletionChunkChoice,
    ChatCompletionRequest, ChatCompletionResponse, ChatTemplateKwargsDto, ChunkDelta,
    ClassifyResponse, ClassifyResultItemDto, ClassifyUsageDto, CompletionTokensDetails,
    EmbeddingDataDto, EmbeddingRequest, EmbeddingResponse, EmbeddingUsageDto, EmbeddingVectorDto,
    HealthResponse, JsonSchemaFormatDto, LogprobsContent, ModelObject, ModelsListResponse,
    NoulProbabilitiesDto, PromptTokensDetails, ReasoningEffortDto, RerankDocumentDto,
    RerankDocumentInput, RerankRequest, RerankResponse, RerankResultDto, RerankUsageDto,
    ResponseFormatDto, ResponseMessage, StopSequences, StreamOptionsDto, TokenLogprob, ToolCall,
    ToolCallDelta, ToolCallFunction, ToolCallFunctionDelta, ToolChoiceDto, TopLogprob, Usage,
};
pub use metrics::{PROMETHEUS_CONTENT_TYPE, ServerMetrics};
pub use routes::embeddings::{MAX_EMBED_DIM, encode_embedding_base64};
pub use server::{NoDelayTcpListener, build_router, serve_with_shutdown};
pub use state::{
    AppState, CancelHandle, ClassifySubmitParams, EmbedSubmitParams, EventFields, EventSlab,
    EventStreamRx, EventTopLogprobs, InferenceBackend, LoadedChatModel, LoadedClassifyModel,
    LoadedEmbedModel, LoadedModel, LoadedModelKind, LoadedQwen4Model, MockEvent, ModelHandle,
    ModelLoadSpec, ModelLookupError, ModelQueryEntry, PrepareInput, PreparedPrompt, ReceivedEvent,
    StagedMediaInput, StagedMediaPayload, SubmitParams, WarpRuntime, resolve_default_model_id,
};
