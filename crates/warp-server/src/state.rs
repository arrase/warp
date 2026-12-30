use std::collections::HashMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::sync::{Semaphore, mpsc};
use warp_ffi::{
    AudioMode, EmbedMediaItemWriteSpec, EventItem, EventReactor, LlgMatcherGuard,
    MediaItemWriteSpec, MediaKind, ModelLoadError, OutputSlabGuard, PlePlacement,
    RequestCancelGuard, StagingLease, VisionMode, WarpEngine, WarpError, WarpFormatFile,
    WarpModelConfig, WarpPipeline, WarpRequest, sys,
};
use warp_media_audio::{
    AudioOutputKind, AudioProfile, DEFAULT_AUDIO_SEQ_LENGTH, DEFAULT_MAX_SAMPLES_16K,
    MAX_CHAT_SAMPLES_16K, MEL_BINS, MEL_FFT_LENGTH, MEL_FRAME_LENGTH, MEL_HOP_LENGTH,
    PCM16K_SAMPLES_PER_TOKEN, ProcessedAudio, TARGET_SAMPLE_RATE,
};
use warp_media_image::{AlphaPolicy, ImageProfile, ProcessedImage, Qwen4Profile, ResizePolicy};
use warp_media_pool::MediaPool;
use warp_parsers::ChatStreamParser;
use warp_parsers::gemma4::{Gemma4ParserConfig, Gemma4StreamParser};
use warp_parsers::qwen4::{Qwen4ParserConfig, Qwen4StreamParser, build_tool_param_schemas};
use warp_security::ApiError;
use warp_tokenizer::gemma4::{
    self as gemma4_tok, EmbeddingGemma2Encoder, Gemma4GrammarCompiler, Gemma4Template,
    Gemma4Tokenizer, RenderOptions,
};
use warp_tokenizer::qwen4::{
    self as qwen4_tok, Qwen4ChatEncoder, Qwen4GrammarCompiler, Qwen4ReasoningEffort,
    Qwen4RenderOptions, Qwen4Tokenizer,
};
use warp_tokenizer::qwen35::{DEFAULT_MAX_LENGTH, DeciderEncoder};
use warp_tokenizer::{
    ChatMessage, CompiledGrammar, MediaTokenSpan, RenderedPrompt, ResponseFormat, TokenizerError,
    TokenizerPool, ToolChoice, ToolDefinition,
};

use crate::config::ServerRuntimeConfig;
use crate::dto::ReasoningEffortDto;
use crate::metrics::ServerMetrics;
use crate::routes::embeddings::EmbedCoalescer;

const MODELS_QUERY_CAPACITY: u32 = 16;
const DEFAULT_HIDDEN_SIZE: u32 = 2816;
const DEFAULT_QWEN4_HIDDEN_SIZE: u32 = 2048;
const DEFAULT_GEMMA4_TOP_K: i32 = 64;
const DEFAULT_QWEN4_TOP_K: i32 = 20;
const DEFAULT_EMBED_HIDDEN_SIZE: u32 = 512;
const DEFAULT_EMBED_DIM: u32 = 768;
const DEFAULT_EMBED_MAX_BATCH: u32 = 64;
const DEFAULT_EMBED_MAX_CONTEXT: u32 = 2048;
const MIN_P0_SYSTEM1_CONCURRENCY: usize = 32;
const MIN_PIPE_B_CONCURRENCY: usize = 64;
const WARP_ARCH_GEMMA4_UNIFIED: u32 = 1;
const WARP_ARCH_GEMMA4: u32 = 2;
const WARP_ARCH_QWEN3_5: u32 = 3;
const WARP_ARCH_QWEN4EXP: u32 = 4;
const WARP_ARCH_EMBEDDING_GEMMA2: u32 = 5;

#[derive(Debug, Clone)]
pub struct ModelLoadSpec {
    pub path: PathBuf,
    pub model_id_override: Option<String>,
    pub max_batch: u32,
    pub max_context_tokens: u32,
    pub flags: u32,
    pub kv_codec: sys::warp_kv_codec_t,
    pub speculative: sys::warp_speculative_mode_t,
    pub moe_vram_budget_bytes: u64,
    pub vision_mode: VisionMode,
    pub audio_mode: AudioMode,
    pub ple_placement: PlePlacement,
}

#[derive(Debug, Clone, Default)]
pub struct ModelQueryEntry {
    pub model_id: String,
    pub residency: u32,
    pub max_batch: u32,
    pub max_context_tokens: u32,
    pub in_flight_requests: u32,
    pub vram_weights_bytes: u64,
    pub vram_kv_bytes: u64,
    pub vram_kv_budget_bytes: u64,
    pub vram_gdn_bytes: u64,
    pub vram_graphs_bytes: u64,
    pub pinned_ram_bytes: u64,
    pub host_mlocked_bytes: u64,
    pub host_parked_bytes: u64,
    pub is_mlocked: bool,
    pub vram_moe_bytes: u64,
    pub moe_hot_experts: u32,
    pub moe_total_experts: u32,
    pub vision_mode: u32,
    pub has_vision: bool,
    pub has_audio: bool,
    pub vram_vision_bytes: u64,
    pub pinned_vision_bytes: u64,
    pub audio_mode: u32,
    pub vram_audio_bytes: u64,
    pub pinned_audio_bytes: u64,
    pub pipeline: u32,
    pub embedding_dim: u32,
    pub ple_placement: u32,
    pub has_ple: bool,
    pub host_ple_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct PrepareInput {
    pub messages: Vec<ChatMessage>,
    pub tools: Option<Vec<ToolDefinition>>,
    pub tool_choice: Option<ToolChoice>,
    pub parallel_tool_calls: bool,
    pub response_format: Option<ResponseFormat>,
    pub enable_thinking: Option<bool>,
    pub preserve_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffortDto>,
    pub reasoning_budget_tokens: Option<i32>,
}

pub struct PreparedPrompt {
    pub prompt_tokens: Vec<i32>,
    pub enable_thinking: bool,
    pub reasoning_effort: Option<ReasoningEffortDto>,
    pub prompt_opens_thought: bool,
    pub image_spans: Vec<MediaTokenSpan>,
    pub audio_spans: Vec<MediaTokenSpan>,
    pub grammar: CompiledGrammar,
}

#[derive(Debug, Clone)]
pub enum StagedMediaPayload {
    Image(ProcessedImage),
    Audio(ProcessedAudio),
}

#[derive(Debug, Clone)]
pub struct StagedMediaInput {
    pub payload: StagedMediaPayload,
    pub span: MediaTokenSpan,
}

impl StagedMediaInput {
    #[must_use]
    pub fn image(image: ProcessedImage, span: MediaTokenSpan) -> Self {
        Self {
            payload: StagedMediaPayload::Image(image),
            span,
        }
    }

    #[must_use]
    pub fn audio(audio: ProcessedAudio, span: MediaTokenSpan) -> Self {
        Self {
            payload: StagedMediaPayload::Audio(audio),
            span,
        }
    }

    #[must_use]
    pub fn byte_len(&self) -> usize {
        match &self.payload {
            StagedMediaPayload::Image(img) => img.rgb8.len(),
            StagedMediaPayload::Audio(aud) => aud.payload.len(),
        }
    }

    #[must_use]
    pub fn as_write_spec_and_bytes(&self) -> (MediaItemWriteSpec, &[u8]) {
        match &self.payload {
            StagedMediaPayload::Image(img) => (
                MediaItemWriteSpec {
                    kind: MediaKind::ImageRgb8,
                    token_offset: self.span.token_offset,
                    token_count: self.span.token_count,
                    dim0: img.meta.height,
                    dim1: img.meta.width,
                    dim2: 3,
                    byte_length: img.rgb8.len() as u64,
                    content_hash: img.meta.content_hash,
                },
                img.rgb8.as_slice(),
            ),
            StagedMediaPayload::Audio(aud) => (
                MediaItemWriteSpec {
                    kind: match aud.meta.kind {
                        AudioOutputKind::Pcm16k => MediaKind::AudioPcm16k,
                        AudioOutputKind::Mel128 => MediaKind::AudioMel128,
                    },
                    token_offset: self.span.token_offset,
                    token_count: self.span.token_count,
                    dim0: aud.meta.dim0,
                    dim1: aud.meta.dim1,
                    dim2: aud.meta.dim2,
                    byte_length: aud.payload.len() as u64,
                    content_hash: aud.meta.content_hash,
                },
                aud.payload.as_slice(),
            ),
        }
    }
}

pub struct SubmitParams {
    pub request_id: u64,
    pub model_id: String,
    pub prompt_tokens: Vec<i32>,
    pub media_items: Vec<StagedMediaInput>,
    pub logit_biases: Vec<sys::warp_logit_bias_t>,
    pub grammar_matcher: Option<LlgMatcherGuard>,
    pub seed: u64,
    pub max_new_tokens: u32,
    pub flags: u32,
    pub top_logprobs: u32,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub reasoning_effort: sys::warp_reasoning_effort_t,
    pub reasoning_budget_tokens: i32,
    pub answer_room: i32,
    pub soft_stop_tokens: i32,
    pub thinking_loop_tokens: i32,
}

#[derive(Debug, Clone)]
pub struct ClassifySubmitParams {
    pub request_id: u64,
    pub model_id: String,
    pub mode: sys::warp_classify_mode_t,
    pub tokens: Vec<i32>,
    pub seq_offsets: Vec<i32>,
    pub seg_lengths: Vec<i32>,
    pub markers: Vec<i32>,
}

#[derive(Debug, Clone)]
pub struct EmbedSubmitParams {
    pub request_id: u64,
    pub model_id: String,
    pub tokens: Vec<i32>,
    pub seq_offsets: Vec<u32>,
    pub media_items: Vec<(u32, StagedMediaInput)>,
    pub dimensions: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelLookupError {
    NotFound,
    UnsupportedCapability,
}

pub enum EventSlab {
    None,
    Slab(OutputSlabGuard),
    Owned(Vec<sys::warp_top_logprob_t>),
    ClassifyLogits(Vec<f32>),
    EmbedFloats(Vec<f32>),
}

pub type EventTopLogprobs = EventSlab;

impl EventSlab {
    #[must_use]
    pub fn as_slice(&self, count: usize) -> &[sys::warp_top_logprob_t] {
        match self {
            Self::None | Self::ClassifyLogits(_) | Self::EmbedFloats(_) => &[],
            Self::Slab(slab) => slab.as_top_logprobs(count),
            Self::Owned(entries) => &entries[..count.min(entries.len())],
        }
    }

    pub fn as_classify_logits(&self) -> Result<&[f32], WarpError> {
        match self {
            Self::Slab(slab) => slab.as_classify_logits(),
            Self::ClassifyLogits(logits) => Ok(logits.as_slice()),
            Self::None | Self::Owned(_) | Self::EmbedFloats(_) => Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "event slab does not contain classify logits",
            )),
        }
    }

    pub fn as_embed_f32(&self) -> Result<&[f32], WarpError> {
        match self {
            Self::Slab(slab) => slab.as_embed_f32(),
            Self::EmbedFloats(floats) => Ok(floats.as_slice()),
            Self::None | Self::Owned(_) | Self::ClassifyLogits(_) => Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "event slab does not contain embedding floats",
            )),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EventFields {
    pub token_id: i32,
    pub logprob: f32,
    pub step_index: u32,
    pub status: u32,
    pub aux_u32: u32,
    pub flags: u16,
    pub top_logprobs_count: u16,
    pub event_kind: u8,
    pub reasoning_phase: u8,
    pub finish_reason: u8,
}

impl From<&sys::warp_event_t> for EventFields {
    fn from(ev: &sys::warp_event_t) -> Self {
        Self {
            token_id: ev.token_id,
            logprob: ev.logprob,
            step_index: ev.step_index,
            status: ev.status,
            aux_u32: ev.aux_u32,
            flags: ev.flags,
            top_logprobs_count: ev.top_logprobs_count,
            event_kind: ev.event_kind,
            reasoning_phase: ev.reasoning_phase,
            finish_reason: ev.finish_reason,
        }
    }
}

pub struct ReceivedEvent {
    pub event: EventFields,
    pub top_logprobs: EventSlab,
}

impl ReceivedEvent {
    pub fn as_classify_logits(&self) -> Result<&[f32], WarpError> {
        self.top_logprobs.as_classify_logits()
    }

    pub fn as_embed_f32(&self) -> Result<&[f32], WarpError> {
        self.top_logprobs.as_embed_f32()
    }
}

pub struct MockEvent {
    pub event: EventFields,
    pub top_logprobs: Vec<sys::warp_top_logprob_t>,
    pub classify_logits: Vec<f32>,
    pub embed_floats: Vec<f32>,
}

pub enum EventStreamRx {
    Engine(mpsc::UnboundedReceiver<EventItem>),
    Mock(mpsc::UnboundedReceiver<MockEvent>),
}

impl EventStreamRx {
    pub fn poll_recv(&mut self, cx: &mut Context<'_>) -> Poll<Option<ReceivedEvent>> {
        match self {
            Self::Engine(rx) => rx.poll_recv(cx).map(|opt| {
                opt.map(|item| ReceivedEvent {
                    event: EventFields::from(&item.event),
                    top_logprobs: item.slab.map_or(EventSlab::None, EventSlab::Slab),
                })
            }),
            Self::Mock(rx) => rx.poll_recv(cx).map(|opt| {
                opt.map(|item| {
                    let slab = if !item.embed_floats.is_empty() {
                        EventSlab::EmbedFloats(item.embed_floats)
                    } else if !item.classify_logits.is_empty() {
                        EventSlab::ClassifyLogits(item.classify_logits)
                    } else if !item.top_logprobs.is_empty() {
                        EventSlab::Owned(item.top_logprobs)
                    } else {
                        EventSlab::None
                    };
                    ReceivedEvent {
                        event: item.event,
                        top_logprobs: slab,
                    }
                })
            }),
        }
    }

    pub async fn recv(&mut self) -> Option<ReceivedEvent> {
        std::future::poll_fn(|cx| self.poll_recv(cx)).await
    }
}

pub enum CancelHandle {
    Engine(RequestCancelGuard),
    Backend {
        backend: Arc<dyn InferenceBackend>,
        request_id: u64,
        active: bool,
    },
}

impl CancelHandle {
    pub fn disarm(&mut self) {
        match self {
            Self::Engine(guard) => guard.disarm(),
            Self::Backend { active, .. } => *active = false,
        }
    }
}

impl Drop for CancelHandle {
    fn drop(&mut self) {
        if let Self::Backend {
            backend,
            request_id,
            active,
        } = self
            && *active
        {
            *active = false;
            backend.cancel(*request_id);
        }
    }
}

pub trait ModelHandle: Send + Sync + 'static {
    fn model_id(&self) -> &str;
    fn max_context_tokens(&self) -> u32;
    fn vocab_size(&self) -> usize;
    fn default_temperature(&self) -> f32;
    fn default_top_k(&self) -> i32;
    fn default_top_p(&self) -> f32;
    fn vision_profile(&self) -> Option<&ImageProfile> {
        None
    }
    fn audio_profile(&self) -> Option<AudioProfile> {
        None
    }
    fn hidden_size(&self) -> u32 {
        DEFAULT_HIDDEN_SIZE
    }
    fn media_embed_arena_bytes(&self) -> usize {
        crate::media::MEDIA_EMBED_ARENA_VA_BYTES
    }
    fn create_stream_parser(
        &self,
        prompt_opens_thought: bool,
        tools_enabled: bool,
        tools: Option<&[ToolDefinition]>,
    ) -> ChatStreamParser {
        let _ = tools;
        ChatStreamParser::Gemma4(Gemma4StreamParser::new(Gemma4ParserConfig {
            prompt_opens_thought,
            tools_enabled,
        }))
    }
    fn prepare_request(
        &self,
        input: &PrepareInput,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedPrompt, TokenizerError>;
    fn render_prompt(
        &self,
        input: &PrepareInput,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<RenderedPrompt, TokenizerError> {
        let _ = (input, is_cancelled);
        Err(TokenizerError::BadRequest(
            "model does not support multimodal prompt rendering".into(),
        ))
    }
    fn finalize_multimodal_prompt(
        &self,
        input: &PrepareInput,
        rendered: &RenderedPrompt,
        image_soft_token_counts: &[u32],
        audio_soft_token_counts: &[u32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedPrompt, TokenizerError> {
        let _ = (
            input,
            rendered,
            image_soft_token_counts,
            audio_soft_token_counts,
            is_cancelled,
        );
        Err(TokenizerError::BadRequest(
            "model does not support multimodal prompt finalization".into(),
        ))
    }
    fn token_bytes(&self, token_id: i32) -> &[u8];
    fn is_special_token(&self, token_id: i32) -> bool;
}

pub trait InferenceBackend: Send + Sync + 'static {
    fn get_model(&self, model_id: &str) -> Option<Arc<dyn ModelHandle>>;
    fn get_chat_model(&self, model_id: &str) -> Result<Arc<dyn ModelHandle>, ModelLookupError> {
        self.get_model(model_id).ok_or(ModelLookupError::NotFound)
    }
    fn get_classify_model(
        &self,
        model_id: &str,
    ) -> Result<Arc<LoadedClassifyModel>, ModelLookupError> {
        if self.get_model(model_id).is_some() {
            Err(ModelLookupError::UnsupportedCapability)
        } else {
            Err(ModelLookupError::NotFound)
        }
    }
    fn get_embed_model(&self, model_id: &str) -> Result<Arc<LoadedEmbedModel>, ModelLookupError> {
        if self.get_model(model_id).is_some() {
            Err(ModelLookupError::UnsupportedCapability)
        } else {
            Err(ModelLookupError::NotFound)
        }
    }
    fn find_default_classify_model(&self) -> Option<Arc<LoadedClassifyModel>> {
        None
    }
    fn find_default_embed_model(&self) -> Option<Arc<LoadedEmbedModel>> {
        None
    }
    fn models_query(&self) -> Result<Vec<ModelQueryEntry>, ApiError>;
    fn engine_metrics(&self) -> Result<sys::warp_engine_metrics_t, ApiError>;
    fn register_and_submit(
        &self,
        params: SubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError>;
    fn register_and_submit_classify(
        &self,
        _params: ClassifySubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError> {
        Err(ApiError::bad_request_with_code(
            "Classify task is not supported by this backend",
            "unsupported_model_capability",
        ))
    }
    fn register_and_submit_embed(
        &self,
        _params: EmbedSubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError> {
        Err(ApiError::bad_request_with_code(
            "Embed task is not supported by this backend",
            "unsupported_model_capability",
        ))
    }
    fn unregister_stream(&self, request_id: u64);
    fn unregister_embed_stream(&self, request_id: u64) {
        self.unregister_stream(request_id);
    }
    fn cancel(&self, request_id: u64);
    fn answer_now(&self, request_id: u64) -> Result<(), ApiError>;
    fn shutdown_blocking(&self) {}
}

struct AtomicModelLimits {
    max_context_tokens: AtomicU32,
    max_batch: AtomicU32,
}

impl AtomicModelLimits {
    const fn new(max_context_tokens: u32, max_batch: u32) -> Self {
        Self {
            max_context_tokens: AtomicU32::new(max_context_tokens),
            max_batch: AtomicU32::new(max_batch),
        }
    }

    #[must_use]
    fn max_context_tokens(&self) -> u32 {
        self.max_context_tokens.load(Ordering::Acquire)
    }

    #[must_use]
    fn max_batch(&self) -> u32 {
        self.max_batch.load(Ordering::Acquire)
    }

    fn update(&self, max_context_tokens: u32, max_batch: u32) {
        if max_context_tokens > 0 {
            self.max_context_tokens
                .store(max_context_tokens, Ordering::Release);
        }
        if max_batch > 0 {
            self.max_batch.store(max_batch, Ordering::Release);
        }
    }
}

pub type LoadedChatModel = LoadedModel;

pub struct LoadedClassifyModel {
    pub model_id: String,
    limits: AtomicModelLimits,
    pub encoder: DeciderEncoder,
}

impl LoadedClassifyModel {
    #[must_use]
    pub fn from_encoder(
        model_id: impl Into<String>,
        max_context_tokens: u32,
        encoder: DeciderEncoder,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            limits: AtomicModelLimits::new(max_context_tokens, 1),
            encoder,
        }
    }

    #[must_use]
    pub fn max_context_tokens(&self) -> u32 {
        self.limits.max_context_tokens()
    }

    #[must_use]
    pub fn max_batch(&self) -> u32 {
        self.limits.max_batch()
    }

    pub fn update_limits(&self, max_context_tokens: u32, max_batch: u32) {
        self.limits.update(max_context_tokens, max_batch);
    }

    pub fn load_from_warp_file(
        path: &Path,
        model_id_override: Option<&str>,
    ) -> Result<Self, WarpError> {
        let format_file = WarpFormatFile::open(path)?;
        Self::load_from_format_file(path, &format_file, model_id_override)
    }

    fn load_from_format_file(
        path: &Path,
        format_file: &WarpFormatFile,
        model_id_override: Option<&str>,
    ) -> Result<Self, WarpError> {
        let meta_text = format_file.read_section_text("meta")?;
        let model_id = resolve_warp_model_id(path, &meta_text, model_id_override)?;
        let encoder = DeciderEncoder::from_warp_file(path).map_err(|err| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!("failed to load decider encoder from .warp: {err}"),
            )
        })?;
        Ok(Self::from_encoder(
            model_id,
            DEFAULT_MAX_LENGTH as u32,
            encoder,
        ))
    }

    pub fn load_from_safetensors_dir(
        dir: &Path,
        model_id_override: Option<&str>,
    ) -> Result<Self, WarpError> {
        let model_id = model_id_override
            .filter(|id| !id.trim().is_empty())
            .map(str::to_owned)
            .or_else(|| dir_basename_model_id(dir))
            .ok_or_else(|| {
                WarpError::with_detail(
                    sys::WARP_ERR_FORMAT,
                    "unable to determine model_id from Safetensors directory",
                )
            })?;
        let encoder = DeciderEncoder::from_safetensors_dir(dir).map_err(|err| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!("failed to load decider encoder from Safetensors directory: {err}"),
            )
        })?;
        Ok(Self::from_encoder(
            model_id,
            DEFAULT_MAX_LENGTH as u32,
            encoder,
        ))
    }
}

pub struct LoadedEmbedModel {
    pub model_id: String,
    pub encoder: Arc<EmbeddingGemma2Encoder>,
    limits: AtomicModelLimits,
    hidden_size: AtomicU32,
    pub embedding_dim: u32,
    pub image_profile: Option<ImageProfile>,
    vision_enabled: AtomicBool,
    pub audio_profile: Option<AudioProfile>,
    audio_enabled: AtomicBool,
    vision_mode: AtomicU32,
    audio_mode: AtomicU32,
    pub task_prompts: HashMap<String, String>,
}

impl LoadedEmbedModel {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        model_id: impl Into<String>,
        encoder: Arc<EmbeddingGemma2Encoder>,
        max_batch: u32,
        max_context_tokens: u32,
        hidden_size: u32,
        embedding_dim: u32,
        image_profile: Option<ImageProfile>,
        audio_profile: Option<AudioProfile>,
        task_prompts: HashMap<String, String>,
    ) -> Self {
        let has_vision = image_profile.is_some();
        let has_audio = audio_profile.is_some();
        Self {
            model_id: model_id.into(),
            encoder,
            limits: AtomicModelLimits::new(max_context_tokens.max(1), max_batch.max(1)),
            hidden_size: AtomicU32::new(hidden_size.max(1)),
            embedding_dim: embedding_dim.max(1),
            image_profile,
            vision_enabled: AtomicBool::new(has_vision),
            audio_profile,
            audio_enabled: AtomicBool::new(has_audio),
            vision_mode: AtomicU32::new(sys::WARP_VISION_MODE_AUTO as u32),
            audio_mode: AtomicU32::new(sys::WARP_AUDIO_MODE_AUTO as u32),
            task_prompts,
        }
    }

    #[must_use]
    pub fn max_context_tokens(&self) -> u32 {
        self.limits.max_context_tokens()
    }

    #[must_use]
    pub fn max_batch(&self) -> u32 {
        self.limits.max_batch()
    }

    #[must_use]
    pub fn hidden_size(&self) -> u32 {
        self.hidden_size.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn vision_mode(&self) -> u32 {
        self.vision_mode.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn audio_mode(&self) -> u32 {
        self.audio_mode.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn vision_profile(&self) -> Option<ImageProfile> {
        if self.vision_enabled.load(Ordering::Acquire) {
            self.image_profile
        } else {
            None
        }
    }

    #[must_use]
    pub fn audio_profile(&self) -> Option<AudioProfile> {
        if self.audio_enabled.load(Ordering::Acquire) {
            self.audio_profile
        } else {
            None
        }
    }

    pub fn update_limits(&self, max_context_tokens: u32, max_batch: u32) {
        self.limits.update(max_context_tokens, max_batch);
        if max_context_tokens > 0 {
            self.encoder.set_max_context_tokens(max_context_tokens);
        }
    }

    pub fn update_media_modes(&self, vision_mode: u32, audio_mode: u32) {
        self.vision_mode.store(vision_mode, Ordering::Release);
        let vision_active = vision_mode != sys::WARP_VISION_MODE_DISABLED as u32;
        self.vision_enabled.store(
            self.image_profile.is_some() && vision_active,
            Ordering::Release,
        );
        self.audio_mode.store(audio_mode, Ordering::Release);
        let audio_active = audio_mode != sys::WARP_AUDIO_MODE_DISABLED as u32;
        self.audio_enabled.store(
            self.audio_profile.is_some() && audio_active,
            Ordering::Release,
        );
    }

    pub fn sync_from_model_info(&self, info: &sys::warp_model_info_t) {
        self.update_limits(info.max_context_tokens, info.max_batch);
        self.vision_mode.store(info.vision_mode, Ordering::Release);
        self.audio_mode.store(info.audio_mode, Ordering::Release);
        let vision_ok = self.image_profile.is_some()
            && info.has_vision != 0
            && info.vision_mode != sys::WARP_VISION_MODE_DISABLED as u32;
        self.vision_enabled.store(vision_ok, Ordering::Release);
        let audio_ok = self.audio_profile.is_some()
            && info.has_audio != 0
            && info.audio_mode != sys::WARP_AUDIO_MODE_DISABLED as u32;
        self.audio_enabled.store(audio_ok, Ordering::Release);
        if info.hidden_size > 0 {
            self.hidden_size.store(info.hidden_size, Ordering::Release);
        }
    }

    pub fn load_from_warp_file(
        path: &Path,
        model_id_override: Option<&str>,
    ) -> Result<Self, WarpError> {
        let format_file = WarpFormatFile::open(path)?;
        Self::load_from_format_file(path, &format_file, model_id_override, 0)
    }

    fn load_from_format_file(
        path: &Path,
        format_file: &WarpFormatFile,
        model_id_override: Option<&str>,
        requested_max_context: u32,
    ) -> Result<Self, WarpError> {
        let meta_text = format_file.read_section_text("meta")?;
        let meta: serde_json::Value = serde_json::from_str(&meta_text).map_err(|err| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!("invalid .warp meta JSON: {err}"),
            )
        })?;
        let model_id = resolve_warp_model_id(path, &meta_text, model_id_override)?;

        let embedding_dim = parse_embed_meta_dim(&meta).unwrap_or(DEFAULT_EMBED_DIM);
        let hidden_size = parse_meta_hidden_size(&meta).unwrap_or(DEFAULT_EMBED_HIDDEN_SIZE);
        let max_context_tokens = if requested_max_context > 0 {
            requested_max_context
        } else {
            DEFAULT_EMBED_MAX_CONTEXT
        };

        let task_prompts = parse_embed_task_prompts(&meta)?;
        let image_profile = parse_optional_vision_profile(&meta)?;
        let audio_profile = parse_embed_audio_profile(&meta)?;

        let tokenizer_bytes = format_file.read_section("tokenizer")?;
        let tokenizer = Arc::new(Gemma4Tokenizer::from_json_bytes(&tokenizer_bytes).map_err(
            |err| {
                WarpError::with_detail(
                    sys::WARP_ERR_FORMAT,
                    format!("failed to load embedding tokenizer from .warp: {err}"),
                )
            },
        )?);
        let encoder = Arc::new(EmbeddingGemma2Encoder::from_tokenizer_and_meta(
            tokenizer,
            task_prompts.clone(),
            max_context_tokens,
        ));

        Ok(Self::from_parts(
            model_id,
            encoder,
            DEFAULT_EMBED_MAX_BATCH,
            max_context_tokens,
            hidden_size,
            embedding_dim,
            image_profile,
            audio_profile,
            task_prompts,
        ))
    }
}

#[derive(Clone)]
pub enum LoadedModelKind {
    Chat(Arc<LoadedChatModel>),
    Qwen4(Arc<LoadedQwen4Model>),
    Classify(Arc<LoadedClassifyModel>),
    Embed(Arc<LoadedEmbedModel>),
}

impl LoadedModelKind {
    pub fn update_limits(&self, max_context_tokens: u32, max_batch: u32) {
        match self {
            Self::Chat(m) => m.update_limits(max_context_tokens, max_batch),
            Self::Qwen4(m) => m.update_limits(max_context_tokens, max_batch),
            Self::Classify(m) => m.update_limits(max_context_tokens, max_batch),
            Self::Embed(m) => m.update_limits(max_context_tokens, max_batch),
        }
    }

    pub fn update_vision_mode(&self, vision_mode: u32) {
        match self {
            Self::Chat(m) => m.update_vision_mode(vision_mode),
            Self::Qwen4(m) => m.update_vision_mode(vision_mode),
            Self::Classify(_) => {}
            Self::Embed(m) => m.update_media_modes(vision_mode, m.audio_mode()),
        }
    }

    pub fn update_media_modes(&self, vision_mode: u32, audio_mode: u32) {
        match self {
            Self::Chat(m) => {
                m.update_vision_mode(vision_mode);
                m.update_audio_mode(audio_mode);
            }
            Self::Qwen4(m) => m.update_vision_mode(vision_mode),
            Self::Classify(_) => {}
            Self::Embed(m) => m.update_media_modes(vision_mode, audio_mode),
        }
    }

    pub fn sync_from_model_info(&self, info: &sys::warp_model_info_t) {
        match self {
            Self::Chat(m) => m.sync_from_model_info(info),
            Self::Qwen4(m) => m.sync_from_model_info(info),
            Self::Classify(m) => m.update_limits(info.max_context_tokens, info.max_batch),
            Self::Embed(m) => m.sync_from_model_info(info),
        }
    }
}

#[must_use]
pub fn resolve_default_model_id(path: &Path) -> Option<String> {
    if path.is_dir() {
        return dir_basename_model_id(path);
    }
    if path.is_file() {
        if let Ok(format_file) = WarpFormatFile::open(path)
            && let Ok(meta_text) = format_file.read_section_text("meta")
            && let Ok(meta) = serde_json::from_str::<serde_json::Value>(&meta_text)
            && let Some(id) = meta
                .get("model_id")
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.trim().is_empty())
        {
            return Some(id.to_owned());
        }
        return path
            .file_stem()
            .and_then(OsStr::to_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned);
    }
    None
}

fn dir_basename_model_id(path: &Path) -> Option<String> {
    path.file_name()
        .and_then(OsStr::to_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| {
            path.canonicalize()
                .ok()?
                .file_name()?
                .to_str()
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
        })
}

fn resolve_warp_model_id(
    path: &Path,
    meta_text: &str,
    model_id_override: Option<&str>,
) -> Result<String, WarpError> {
    let meta: serde_json::Value = serde_json::from_str(meta_text).map_err(|err| {
        WarpError::with_detail(
            sys::WARP_ERR_FORMAT,
            format!("invalid .warp meta JSON: {err}"),
        )
    })?;
    model_id_override
        .filter(|id| !id.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| {
            meta.get("model_id")?
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
        })
        .or_else(|| {
            path.file_stem()
                .and_then(OsStr::to_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
        })
        .ok_or_else(|| WarpError::with_detail(sys::WARP_ERR_FORMAT, "unable to determine model_id"))
}

pub struct LoadedModel {
    pub model_id: String,
    limits: AtomicModelLimits,
    hidden_size: AtomicU32,
    vision_profile: Option<ImageProfile>,
    vision_enabled: AtomicBool,
    audio_profile: Option<AudioProfile>,
    audio_enabled: AtomicBool,
    pub default_temperature: f32,
    pub default_top_k: i32,
    pub default_top_p: f32,
    // Drop grammar_compiler (holding LlgTokenizerHandle) before tokenizer.
    pub grammar_compiler: Gemma4GrammarCompiler,
    pub template: Gemma4Template,
    pub tokenizer: Gemma4Tokenizer,
}

struct ParsedWarpMeta {
    model_id: String,
    chat_template: String,
    hidden_size: u32,
    default_temperature: f32,
    default_top_k: i32,
    default_top_p: f32,
    vision_profile: Option<ImageProfile>,
    audio_profile: Option<AudioProfile>,
}

impl LoadedModel {
    pub fn load_metadata_and_tokenizer(
        path: &Path,
        model_id_override: Option<&str>,
    ) -> Result<Self, WarpError> {
        let format_file = WarpFormatFile::open(path)?;
        Self::load_from_format_file(path, &format_file, model_id_override)
    }

    fn load_from_format_file(
        path: &Path,
        format_file: &WarpFormatFile,
        model_id_override: Option<&str>,
    ) -> Result<Self, WarpError> {
        let meta_text = format_file.read_section_text("meta")?;
        let parsed = parse_warp_meta(path, &meta_text, model_id_override)?;
        let tokenizer_bytes = format_file.read_section("tokenizer")?;

        let tokenizer = Gemma4Tokenizer::from_json_bytes(&tokenizer_bytes).map_err(|err| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!("failed to load tokenizer from .warp: {err}"),
            )
        })?;
        let template = Gemma4Template::new(&parsed.chat_template).map_err(|err| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!("failed to compile chat_template from .warp: {err}"),
            )
        })?;
        let grammar_compiler =
            Gemma4GrammarCompiler::from_tokenizer(&tokenizer).map_err(|err| {
                WarpError::with_detail(
                    sys::WARP_ERR_GRAMMAR,
                    format!("failed to initialize llguidance tokenizer: {err}"),
                )
            })?;

        let has_vision = parsed.vision_profile.is_some();
        let has_audio = parsed.audio_profile.is_some();
        Ok(Self {
            model_id: parsed.model_id,
            limits: AtomicModelLimits::new(32768, 4),
            hidden_size: AtomicU32::new(parsed.hidden_size),
            vision_profile: parsed.vision_profile,
            vision_enabled: AtomicBool::new(has_vision),
            audio_profile: parsed.audio_profile,
            audio_enabled: AtomicBool::new(has_audio),
            default_temperature: parsed.default_temperature,
            default_top_k: parsed.default_top_k,
            default_top_p: parsed.default_top_p,
            grammar_compiler,
            template,
            tokenizer,
        })
    }

    #[must_use]
    pub fn max_context_tokens(&self) -> u32 {
        self.limits.max_context_tokens()
    }

    #[must_use]
    pub fn max_batch(&self) -> u32 {
        self.limits.max_batch()
    }

    pub fn update_limits(&self, max_context_tokens: u32, max_batch: u32) {
        self.limits.update(max_context_tokens, max_batch);
    }

    pub fn update_vision_mode(&self, vision_mode: u32) {
        let active = vision_mode != sys::WARP_VISION_MODE_DISABLED as u32;
        self.vision_enabled
            .store(self.vision_profile.is_some() && active, Ordering::Release);
        self.audio_enabled
            .store(self.audio_profile.is_some() && active, Ordering::Release);
    }

    pub fn update_audio_mode(&self, audio_mode: u32) {
        if audio_mode == sys::WARP_AUDIO_MODE_DISABLED as u32 {
            self.audio_enabled.store(false, Ordering::Release);
        }
    }

    pub fn sync_from_model_info(&self, info: &sys::warp_model_info_t) {
        self.update_limits(info.max_context_tokens, info.max_batch);
        let vision_ok = self.vision_profile.is_some()
            && info.has_vision != 0
            && info.vision_mode != sys::WARP_VISION_MODE_DISABLED as u32;
        self.vision_enabled.store(vision_ok, Ordering::Release);
        let audio_ok = self.audio_profile.is_some()
            && info.has_audio != 0
            && info.audio_mode != sys::WARP_AUDIO_MODE_DISABLED as u32;
        self.audio_enabled.store(audio_ok, Ordering::Release);
        if info.hidden_size > 0 {
            self.hidden_size.store(info.hidden_size, Ordering::Release);
        }
    }
}

impl ModelHandle for LoadedModel {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_context_tokens(&self) -> u32 {
        self.limits.max_context_tokens()
    }

    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    fn default_temperature(&self) -> f32 {
        self.default_temperature
    }

    fn default_top_k(&self) -> i32 {
        self.default_top_k
    }

    fn default_top_p(&self) -> f32 {
        self.default_top_p
    }

    fn vision_profile(&self) -> Option<&ImageProfile> {
        if self.vision_enabled.load(Ordering::Acquire) {
            self.vision_profile.as_ref()
        } else {
            None
        }
    }

    fn audio_profile(&self) -> Option<AudioProfile> {
        if self.audio_enabled.load(Ordering::Acquire) {
            self.audio_profile
        } else {
            None
        }
    }

    fn hidden_size(&self) -> u32 {
        self.hidden_size.load(Ordering::Acquire)
    }

    fn render_prompt(
        &self,
        input: &PrepareInput,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<RenderedPrompt, TokenizerError> {
        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let (enable_thinking, preserve_thinking) = resolve_gemma4_thinking(input);
        let template_tools = if matches!(input.tool_choice, Some(ToolChoice::None)) {
            None
        } else {
            input.tools.as_deref()
        };

        self.template.render(
            &input.messages,
            template_tools,
            RenderOptions {
                enable_thinking,
                preserve_thinking,
            },
        )
    }

    fn finalize_multimodal_prompt(
        &self,
        input: &PrepareInput,
        rendered: &RenderedPrompt,
        image_soft_token_counts: &[u32],
        audio_soft_token_counts: &[u32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedPrompt, TokenizerError> {
        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let (enable_thinking, _) = resolve_gemma4_thinking(input);
        let encoded = self.tokenizer.encode_segments_multimodal(
            &rendered.segments,
            image_soft_token_counts,
            audio_soft_token_counts,
        )?;
        let prompt_opens_thought = rendered.prompt_opens_thought
            || gemma4_tok::prompt_tokens_open_thought(&encoded.tokens);

        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let grammar = compile_request_grammar(&self.grammar_compiler, input, enable_thinking)?;

        Ok(PreparedPrompt {
            prompt_tokens: encoded.tokens,
            enable_thinking,
            reasoning_effort: input.reasoning_effort,
            prompt_opens_thought,
            image_spans: encoded.image_spans,
            audio_spans: encoded.audio_spans,
            grammar,
        })
    }

    fn prepare_request(
        &self,
        input: &PrepareInput,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedPrompt, TokenizerError> {
        let (enable_thinking, _) = resolve_gemma4_thinking(input);
        let rendered = self.render_prompt(input, is_cancelled)?;

        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let prompt_tokens = self.tokenizer.encode_segments(&rendered.segments)?;
        let prompt_opens_thought =
            rendered.prompt_opens_thought || gemma4_tok::prompt_tokens_open_thought(&prompt_tokens);

        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let grammar = compile_request_grammar(&self.grammar_compiler, input, enable_thinking)?;

        Ok(PreparedPrompt {
            prompt_tokens,
            enable_thinking,
            reasoning_effort: input.reasoning_effort,
            prompt_opens_thought,
            image_spans: Vec::new(),
            audio_spans: Vec::new(),
            grammar,
        })
    }

    fn token_bytes(&self, token_id: i32) -> &[u8] {
        self.tokenizer.token_bytes(token_id)
    }

    fn is_special_token(&self, token_id: i32) -> bool {
        self.tokenizer.is_special_token(token_id)
    }
}

fn resolve_gemma4_thinking(input: &PrepareInput) -> (bool, bool) {
    let enable_thinking = if let Some(explicit) = input.enable_thinking {
        explicit
    } else {
        match input.reasoning_effort {
            Some(
                ReasoningEffortDto::Low
                | ReasoningEffortDto::Medium
                | ReasoningEffortDto::High
                | ReasoningEffortDto::Xhigh,
            ) => true,
            Some(ReasoningEffortDto::None | ReasoningEffortDto::Off) => false,
            None => input.reasoning_budget_tokens.is_some_and(|b| b > 0),
        }
    };
    let preserve_thinking = input.preserve_thinking.unwrap_or(false);
    (enable_thinking, preserve_thinking)
}

fn compile_request_grammar(
    compiler: &Gemma4GrammarCompiler,
    input: &PrepareInput,
    enable_thinking: bool,
) -> Result<CompiledGrammar, TokenizerError> {
    if let Some(format) = &input.response_format
        && !matches!(format, ResponseFormat::Text)
    {
        return compiler.compile_response_format(format, enable_thinking);
    }

    let tools = input.tools.as_deref().unwrap_or(&[]);
    if let Some(choice) = &input.tool_choice {
        return compiler.compile_tools(tools, choice, input.parallel_tool_calls, enable_thinking);
    }

    if !tools.is_empty() {
        return compiler.compile_tools(
            tools,
            &ToolChoice::Auto,
            input.parallel_tool_calls,
            enable_thinking,
        );
    }

    Ok(CompiledGrammar {
        matcher: None,
        lazy_tool_trigger: false,
        grammar_after_thought: enable_thinking,
        extra_logit_biases: Vec::new(),
    })
}

pub struct LoadedQwen4Model {
    pub model_id: String,
    limits: AtomicModelLimits,
    hidden_size: AtomicU32,
    vision_profile: Option<ImageProfile>,
    vision_enabled: AtomicBool,
    pub default_temperature: f32,
    pub default_top_k: i32,
    pub default_top_p: f32,
    // Drop grammar_compiler (holding LlgTokenizerHandle) before tokenizer.
    pub grammar_compiler: Qwen4GrammarCompiler,
    pub encoder: Qwen4ChatEncoder,
    pub tokenizer: Qwen4Tokenizer,
}

impl LoadedQwen4Model {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        model_id: impl Into<String>,
        max_context_tokens: u32,
        max_batch: u32,
        hidden_size: u32,
        vision_profile: Option<ImageProfile>,
        default_temperature: f32,
        default_top_k: i32,
        default_top_p: f32,
        tokenizer: Qwen4Tokenizer,
        grammar_compiler: Qwen4GrammarCompiler,
    ) -> Self {
        let has_vision = vision_profile.is_some();
        Self {
            model_id: model_id.into(),
            limits: AtomicModelLimits::new(max_context_tokens.max(1), max_batch.max(1)),
            hidden_size: AtomicU32::new(hidden_size.max(1)),
            vision_profile,
            vision_enabled: AtomicBool::new(has_vision),
            default_temperature,
            default_top_k,
            default_top_p,
            grammar_compiler,
            encoder: Qwen4ChatEncoder::new(),
            tokenizer,
        }
    }

    pub fn load_metadata_and_tokenizer(
        path: &Path,
        model_id_override: Option<&str>,
    ) -> Result<Self, WarpError> {
        let format_file = WarpFormatFile::open(path)?;
        Self::load_from_format_file(path, &format_file, model_id_override)
    }

    fn load_from_format_file(
        path: &Path,
        format_file: &WarpFormatFile,
        model_id_override: Option<&str>,
    ) -> Result<Self, WarpError> {
        let meta_text = format_file.read_section_text("meta")?;
        let meta: serde_json::Value = serde_json::from_str(&meta_text).map_err(|err| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!("invalid .warp meta JSON: {err}"),
            )
        })?;
        let model_id = resolve_warp_model_id(path, &meta_text, model_id_override)?;
        let (default_temperature, default_top_k, default_top_p) =
            parse_generation_defaults(&meta, DEFAULT_QWEN4_TOP_K);
        let hidden_size = parse_meta_hidden_size(&meta).unwrap_or(DEFAULT_QWEN4_HIDDEN_SIZE);
        let vision_profile = parse_optional_vision_profile(&meta)?;
        if let Some(profile) = vision_profile
            && !matches!(profile.resize_policy, ResizePolicy::Qwen4SmartResize { .. })
        {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                "qwen4 .warp meta requires vision_config.vision_arch == \"qwen_vit\"",
            ));
        }

        let tokenizer_bytes = format_file.read_section("tokenizer")?;
        let tokenizer = Qwen4Tokenizer::from_tiktoken_and_meta_json(
            &tokenizer_bytes,
            Some(meta_text.as_bytes()),
        )
        .map_err(|err| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!("failed to load Qwen4 tiktoken tokenizer from .warp: {err}"),
            )
        })?;
        let grammar_compiler = Qwen4GrammarCompiler::from_tokenizer(&tokenizer).map_err(|err| {
            WarpError::with_detail(
                sys::WARP_ERR_GRAMMAR,
                format!("failed to initialize Qwen4 llguidance tokenizer: {err}"),
            )
        })?;

        Ok(Self::from_parts(
            model_id,
            1_048_576,
            4,
            hidden_size,
            vision_profile,
            default_temperature,
            default_top_k,
            default_top_p,
            tokenizer,
            grammar_compiler,
        ))
    }

    #[must_use]
    pub fn max_context_tokens(&self) -> u32 {
        self.limits.max_context_tokens()
    }

    #[must_use]
    pub fn max_batch(&self) -> u32 {
        self.limits.max_batch()
    }

    pub fn update_limits(&self, max_context_tokens: u32, max_batch: u32) {
        self.limits.update(max_context_tokens, max_batch);
    }

    pub fn update_vision_mode(&self, vision_mode: u32) {
        let active = vision_mode != sys::WARP_VISION_MODE_DISABLED as u32;
        self.vision_enabled
            .store(self.vision_profile.is_some() && active, Ordering::Release);
    }

    pub fn sync_from_model_info(&self, info: &sys::warp_model_info_t) {
        self.update_limits(info.max_context_tokens, info.max_batch);
        let vision_ok = self.vision_profile.is_some()
            && info.has_vision != 0
            && info.vision_mode != sys::WARP_VISION_MODE_DISABLED as u32;
        self.vision_enabled.store(vision_ok, Ordering::Release);
        if info.hidden_size > 0 {
            self.hidden_size.store(info.hidden_size, Ordering::Release);
        }
    }
}

impl ModelHandle for LoadedQwen4Model {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_context_tokens(&self) -> u32 {
        self.limits.max_context_tokens()
    }

    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    fn default_temperature(&self) -> f32 {
        self.default_temperature
    }

    fn default_top_k(&self) -> i32 {
        self.default_top_k
    }

    fn default_top_p(&self) -> f32 {
        self.default_top_p
    }

    fn vision_profile(&self) -> Option<&ImageProfile> {
        if self.vision_enabled.load(Ordering::Acquire) {
            self.vision_profile.as_ref()
        } else {
            None
        }
    }

    fn hidden_size(&self) -> u32 {
        self.hidden_size.load(Ordering::Acquire)
    }

    fn media_embed_arena_bytes(&self) -> usize {
        compute_qwen4_media_embed_arena_bytes(self.vision_profile.as_ref(), self.hidden_size())
    }

    fn create_stream_parser(
        &self,
        prompt_opens_thought: bool,
        tools_enabled: bool,
        tools: Option<&[ToolDefinition]>,
    ) -> ChatStreamParser {
        let tool_param_schemas = if tools_enabled {
            tools.map_or_else(Default::default, |defs| {
                build_tool_param_schemas(
                    defs.iter()
                        .map(|t| (t.function.name.as_str(), t.function.parameters.as_ref())),
                )
            })
        } else {
            Default::default()
        };
        ChatStreamParser::Qwen4(Qwen4StreamParser::new(Qwen4ParserConfig {
            prompt_opens_thought,
            tools_enabled,
            tool_param_schemas,
        }))
    }

    fn render_prompt(
        &self,
        input: &PrepareInput,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<RenderedPrompt, TokenizerError> {
        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let qwen_effort = map_qwen4_reasoning_effort(input.reasoning_effort)?;
        let template_tools = if matches!(input.tool_choice, Some(ToolChoice::None)) {
            None
        } else {
            input.tools.as_deref()
        };

        self.encoder.render(
            &input.messages,
            template_tools,
            Qwen4RenderOptions {
                add_generation_prompt: true,
                enable_thinking: input.enable_thinking,
                reasoning_effort: qwen_effort,
                preserve_thinking: input.preserve_thinking.unwrap_or(true),
            },
        )
    }

    fn finalize_multimodal_prompt(
        &self,
        input: &PrepareInput,
        rendered: &RenderedPrompt,
        image_soft_token_counts: &[u32],
        audio_soft_token_counts: &[u32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedPrompt, TokenizerError> {
        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }
        if !audio_soft_token_counts.is_empty() {
            return Err(TokenizerError::BadRequest(
                "audio slots are not supported by Qwen4Tokenizer".into(),
            ));
        }

        let effective_effort = resolve_qwen4_thinking(input)?;
        let encoded = self
            .tokenizer
            .encode_segments_multimodal(&rendered.segments, image_soft_token_counts)?;
        let prompt_opens_thought =
            rendered.prompt_opens_thought || qwen4_tok::prompt_tokens_open_thought(&encoded.tokens);

        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let grammar =
            compile_qwen4_request_grammar(&self.grammar_compiler, input, prompt_opens_thought)?;

        Ok(PreparedPrompt {
            prompt_tokens: encoded.tokens,
            enable_thinking: effective_effort != Qwen4ReasoningEffort::Off,
            reasoning_effort: qwen4_effort_to_dto(effective_effort),
            prompt_opens_thought,
            image_spans: encoded.image_spans,
            audio_spans: Vec::new(),
            grammar,
        })
    }

    fn prepare_request(
        &self,
        input: &PrepareInput,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedPrompt, TokenizerError> {
        let effective_effort = resolve_qwen4_thinking(input)?;
        let rendered = self.render_prompt(input, is_cancelled)?;

        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let prompt_tokens = self.tokenizer.encode_segments(&rendered.segments)?;
        let prompt_opens_thought =
            rendered.prompt_opens_thought || qwen4_tok::prompt_tokens_open_thought(&prompt_tokens);

        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let grammar =
            compile_qwen4_request_grammar(&self.grammar_compiler, input, prompt_opens_thought)?;

        Ok(PreparedPrompt {
            prompt_tokens,
            enable_thinking: effective_effort != Qwen4ReasoningEffort::Off,
            reasoning_effort: qwen4_effort_to_dto(effective_effort),
            prompt_opens_thought,
            image_spans: Vec::new(),
            audio_spans: Vec::new(),
            grammar,
        })
    }

    fn token_bytes(&self, token_id: i32) -> &[u8] {
        self.tokenizer.token_bytes(token_id)
    }

    fn is_special_token(&self, token_id: i32) -> bool {
        self.tokenizer.is_special_token(token_id)
    }
}

fn map_qwen4_reasoning_effort(
    effort: Option<ReasoningEffortDto>,
) -> Result<Option<Qwen4ReasoningEffort>, TokenizerError> {
    match effort {
        None => Ok(None),
        Some(ReasoningEffortDto::None | ReasoningEffortDto::Off) => {
            Ok(Some(Qwen4ReasoningEffort::Off))
        }
        Some(ReasoningEffortDto::Low) => Ok(Some(Qwen4ReasoningEffort::Low)),
        Some(ReasoningEffortDto::High) => Ok(Some(Qwen4ReasoningEffort::High)),
        Some(ReasoningEffortDto::Xhigh) => Ok(Some(Qwen4ReasoningEffort::Xhigh)),
        Some(ReasoningEffortDto::Medium) => Err(TokenizerError::BadRequest(
            "unsupported reasoning_effort value: 'medium', expected one of ('xhigh', 'high', 'low', 'off')"
                .into(),
        )),
    }
}

const fn qwen4_effort_to_dto(effort: Qwen4ReasoningEffort) -> Option<ReasoningEffortDto> {
    match effort {
        Qwen4ReasoningEffort::Off => None,
        Qwen4ReasoningEffort::Low => Some(ReasoningEffortDto::Low),
        Qwen4ReasoningEffort::High => Some(ReasoningEffortDto::High),
        Qwen4ReasoningEffort::Xhigh => Some(ReasoningEffortDto::Xhigh),
    }
}

fn resolve_qwen4_thinking(input: &PrepareInput) -> Result<Qwen4ReasoningEffort, TokenizerError> {
    let qwen_effort = map_qwen4_reasoning_effort(input.reasoning_effort)?;
    Qwen4ChatEncoder::normalize_thinking_controls(input.enable_thinking, qwen_effort)
}

fn compile_qwen4_request_grammar(
    compiler: &Qwen4GrammarCompiler,
    input: &PrepareInput,
    prompt_opens_thought: bool,
) -> Result<CompiledGrammar, TokenizerError> {
    if let Some(format) = &input.response_format
        && !matches!(format, ResponseFormat::Text)
    {
        return compiler.compile_response_format(format, prompt_opens_thought);
    }

    let tools = input.tools.as_deref().unwrap_or(&[]);
    if let Some(choice) = &input.tool_choice {
        return compiler.compile_tools(
            tools,
            choice,
            input.parallel_tool_calls,
            prompt_opens_thought,
        );
    }

    if !tools.is_empty() {
        return compiler.compile_tools(
            tools,
            &ToolChoice::Auto,
            input.parallel_tool_calls,
            prompt_opens_thought,
        );
    }

    Ok(CompiledGrammar {
        matcher: None,
        lazy_tool_trigger: false,
        grammar_after_thought: prompt_opens_thought,
        extra_logit_biases: Vec::new(),
    })
}

fn compute_qwen4_media_embed_arena_bytes(
    vision_profile: Option<&ImageProfile>,
    hidden_size: u32,
) -> usize {
    let max_tokens = match vision_profile {
        Some(ImageProfile {
            resize_policy:
                ResizePolicy::Qwen4SmartResize {
                    factor, max_pixels, ..
                },
            ..
        }) if *factor > 0 => {
            let factor_area = u64::from(*factor) * u64::from(*factor);
            (max_pixels / factor_area).max(1) as usize
        }
        _ => 0,
    };
    let single_image_bytes = max_tokens
        .saturating_mul(hidden_size as usize)
        .saturating_mul(2);
    let align_2m = 2 * 1024 * 1024;
    let rounded = single_image_bytes.div_ceil(align_2m) * align_2m;
    crate::media::QWEN4_MEDIA_EMBED_ARENA_VA_BYTES.max(rounded)
}

fn parse_generation_defaults(meta: &serde_json::Value, fallback_top_k: i32) -> (f32, i32, f32) {
    let gen_cfg = meta
        .get("generation_config")
        .and_then(serde_json::Value::as_object);

    let default_temperature = gen_cfg
        .and_then(|cfg| cfg.get("temperature"))
        .and_then(serde_json::Value::as_f64)
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(1.0);

    let default_top_k = gen_cfg
        .and_then(|cfg| cfg.get("top_k"))
        .and_then(serde_json::Value::as_i64)
        .and_then(|v| i32::try_from(v).ok())
        .filter(|&v| v >= 0)
        .unwrap_or(fallback_top_k);

    let default_top_p = gen_cfg
        .and_then(|cfg| cfg.get("top_p"))
        .and_then(serde_json::Value::as_f64)
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .unwrap_or(0.95);

    (default_temperature, default_top_k, default_top_p)
}

fn parse_warp_meta(
    path: &Path,
    meta_text: &str,
    model_id_override: Option<&str>,
) -> Result<ParsedWarpMeta, WarpError> {
    let meta: serde_json::Value = serde_json::from_str(meta_text).map_err(|err| {
        WarpError::with_detail(
            sys::WARP_ERR_FORMAT,
            format!("invalid .warp meta JSON: {err}"),
        )
    })?;

    let model_id = model_id_override
        .filter(|id| !id.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| meta.get("model_id")?.as_str().map(str::to_owned))
        .or_else(|| {
            path.file_stem()
                .and_then(std::ffi::OsStr::to_str)
                .map(str::to_owned)
        })
        .ok_or_else(|| {
            WarpError::with_detail(sys::WARP_ERR_FORMAT, "unable to determine model_id")
        })?;

    let chat_template = meta
        .get("chat_template")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            WarpError::with_detail(sys::WARP_ERR_FORMAT, ".warp meta missing chat_template")
        })?
        .to_owned();

    let (default_temperature, default_top_k, default_top_p) =
        parse_generation_defaults(&meta, DEFAULT_GEMMA4_TOP_K);

    let vision_profile = parse_optional_vision_profile(&meta)?;
    let audio_profile = parse_chat_audio_profile(&meta)?;

    let hidden_size = parse_meta_hidden_size(&meta).unwrap_or(DEFAULT_HIDDEN_SIZE);

    Ok(ParsedWarpMeta {
        model_id,
        chat_template,
        hidden_size,
        default_temperature,
        default_top_k,
        default_top_p,
        vision_profile,
        audio_profile,
    })
}

fn parse_optional_vision_profile(
    meta: &serde_json::Value,
) -> Result<Option<ImageProfile>, WarpError> {
    let has_vision = meta
        .get("capabilities")
        .and_then(|c| c.get("vision"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if !has_vision {
        return Ok(None);
    }
    let vc = meta
        .get("vision_config")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                ".warp meta has capabilities.vision=true without vision_config object",
            )
        })?;
    let vision_arch = match vc.get("vision_arch") {
        None | Some(serde_json::Value::Null) => "gemma4_vit",
        Some(serde_json::Value::String(s)) => s.as_str(),
        Some(_) => {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                ".warp meta vision_config.vision_arch must be a string",
            ));
        }
    };

    match vision_arch {
        "qwen_vit" => {
            let patch_size = read_positive_u32(vc, "vision_config", "patch_size")?;
            let spatial_merge_size = read_positive_u32(vc, "vision_config", "spatial_merge_size")?;
            let factor = patch_size.checked_mul(spatial_merge_size).ok_or_else(|| {
                WarpError::with_detail(
                    sys::WARP_ERR_FORMAT,
                    ".warp meta vision_config patch_size * spatial_merge_size overflow",
                )
            })?;
            let min_pixels = read_optional_positive_u64(vc, "vision_config", "shortest_edge")?
                .unwrap_or(Qwen4Profile::MIN_PIXELS);
            let max_pixels = read_optional_positive_u64(vc, "vision_config", "longest_edge")?
                .unwrap_or(Qwen4Profile::MAX_PIXELS);
            if min_pixels > max_pixels {
                return Err(WarpError::with_detail(
                    sys::WARP_ERR_FORMAT,
                    ".warp meta vision_config.shortest_edge exceeds longest_edge",
                ));
            }
            let max_aspect_ratio =
                read_optional_positive_u32(vc, "vision_config", "max_aspect_ratio")?
                    .unwrap_or(Qwen4Profile::MAX_ASPECT_RATIO);
            Ok(Some(ImageProfile {
                alpha_policy: AlphaPolicy::DiscardRgb8,
                resize_policy: ResizePolicy::Qwen4SmartResize {
                    factor,
                    min_pixels,
                    max_pixels,
                    max_aspect_ratio,
                },
            }))
        }
        "gemma4_vit" => {
            let patch_size = read_positive_u32(vc, "vision_config", "patch_size")?;
            let pooling_kernel_size =
                read_positive_u32(vc, "vision_config", "pooling_kernel_size")?;
            let max_soft_tokens = read_positive_u32(vc, "vision_config", "max_soft_tokens")?;
            Ok(Some(ImageProfile {
                alpha_policy: AlphaPolicy::CompositeWhite,
                resize_policy: ResizePolicy::Gemma4AspectRatio {
                    patch_size,
                    pooling_kernel_size,
                    max_soft_tokens,
                },
            }))
        }
        other => Err(WarpError::with_detail(
            sys::WARP_ERR_FORMAT,
            format!("unsupported .warp meta vision_config.vision_arch '{other}'"),
        )),
    }
}

fn parse_chat_audio_profile(meta: &serde_json::Value) -> Result<Option<AudioProfile>, WarpError> {
    let has_audio = meta
        .get("capabilities")
        .and_then(|c| c.get("audio"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if !has_audio {
        return Ok(None);
    }
    let ac = meta
        .get("audio_config")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                ".warp meta has capabilities.audio=true without audio_config object",
            )
        })?;
    let samples_per_token = read_positive_u32(ac, "audio_config", "audio_samples_per_token")?;
    if samples_per_token as usize != PCM16K_SAMPLES_PER_TOKEN {
        return Err(WarpError::with_detail(
            sys::WARP_ERR_FORMAT,
            format!(
                ".warp meta audio_config.audio_samples_per_token={samples_per_token} unsupported (expected {PCM16K_SAMPLES_PER_TOKEN})"
            ),
        ));
    }
    if ac.contains_key("sampling_rate") {
        let sr = read_positive_u32(ac, "audio_config", "sampling_rate")?;
        if sr != TARGET_SAMPLE_RATE {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!(
                    ".warp meta audio_config.sampling_rate={sr} unsupported (expected {TARGET_SAMPLE_RATE})"
                ),
            ));
        }
    }
    let max_samples_16k = if ac.contains_key("audio_seq_length") {
        let seq_len = read_positive_u32(ac, "audio_config", "audio_seq_length")?;
        (seq_len as usize)
            .saturating_mul(samples_per_token as usize)
            .clamp(1, MAX_CHAT_SAMPLES_16K)
    } else {
        DEFAULT_MAX_SAMPLES_16K
    };
    let profile =
        AudioProfile::gemma4_unified_chat_with_max_samples(max_samples_16k).map_err(|err| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!("invalid .warp meta audio_config: {err}"),
            )
        })?;
    Ok(Some(profile))
}

fn parse_embed_audio_profile(meta: &serde_json::Value) -> Result<Option<AudioProfile>, WarpError> {
    let has_audio = meta
        .get("capabilities")
        .and_then(|c| c.get("audio"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if !has_audio {
        return Ok(None);
    }
    let ac = meta
        .get("audio_config")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                ".warp meta has capabilities.audio=true without audio_config object",
            )
        })?;
    let kind = ac.get("kind").and_then(serde_json::Value::as_str);
    if kind != Some("mel128") {
        return Err(WarpError::with_detail(
            sys::WARP_ERR_FORMAT,
            format!(
                ".warp meta embedding_gemma2 audio_config.kind={kind:?} unsupported (expected \"mel128\")"
            ),
        ));
    }
    for (key, expected) in [
        ("sampling_rate", TARGET_SAMPLE_RATE),
        ("feature_size", MEL_BINS as u32),
        ("frame_length", MEL_FRAME_LENGTH as u32),
        ("hop_length", MEL_HOP_LENGTH as u32),
        ("fft_length", MEL_FFT_LENGTH as u32),
    ] {
        if ac.contains_key(key) {
            let actual = read_positive_u32(ac, "audio_config", key)?;
            if actual != expected {
                return Err(WarpError::with_detail(
                    sys::WARP_ERR_FORMAT,
                    format!(
                        ".warp meta audio_config.{key}={actual} unsupported (expected {expected})"
                    ),
                ));
            }
        }
    }
    let max_samples_16k = if ac.contains_key("max_samples_16k") {
        read_positive_u32(ac, "audio_config", "max_samples_16k")? as usize
    } else {
        DEFAULT_MAX_SAMPLES_16K
    };
    let max_soft_tokens = if ac.contains_key("max_soft_tokens") {
        read_positive_u32(ac, "audio_config", "max_soft_tokens")?
    } else {
        DEFAULT_AUDIO_SEQ_LENGTH
    };
    let profile = AudioProfile {
        output_kind: AudioOutputKind::Mel128,
        max_samples_16k,
        max_soft_tokens,
    };
    profile.validate().map_err(|err| {
        WarpError::with_detail(
            sys::WARP_ERR_FORMAT,
            format!("invalid .warp meta audio_config: {err}"),
        )
    })?;
    Ok(Some(profile))
}

fn parse_embed_meta_dim(meta: &serde_json::Value) -> Option<u32> {
    let candidates = [
        meta.get("capabilities")
            .and_then(|c| c.get("embedding_dim")),
        meta.get("hf_config")
            .and_then(|h| h.get("text_config"))
            .and_then(|t| t.get("embedding_dim")),
        meta.get("pooling_config")
            .and_then(|p| p.get("embedding_dimension")),
        meta.get("embedding_dim"),
    ];
    candidates.into_iter().flatten().find_map(|v| {
        v.as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
    })
}

fn parse_embed_task_prompts(
    meta: &serde_json::Value,
) -> Result<HashMap<String, String>, WarpError> {
    let Some(raw) = meta.get("task_prompts") else {
        return Ok(HashMap::new());
    };
    if raw.is_null() {
        return Ok(HashMap::new());
    }
    let obj = raw.as_object().ok_or_else(|| {
        WarpError::with_detail(
            sys::WARP_ERR_FORMAT,
            ".warp meta task_prompts must be a JSON object",
        )
    })?;
    let mut out = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        let prompt = v.as_str().ok_or_else(|| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!(".warp meta task_prompts['{k}'] must be a string"),
            )
        })?;
        out.insert(k.clone(), prompt.to_owned());
    }
    Ok(out)
}

fn parse_meta_hidden_size(meta: &serde_json::Value) -> Option<u32> {
    let candidates = [
        meta.get("text_config").and_then(|t| t.get("hidden_size")),
        meta.get("hf_config")
            .and_then(|h| h.get("text_config"))
            .and_then(|t| t.get("hidden_size")),
        meta.get("hf_config").and_then(|h| h.get("hidden_size")),
        meta.get("hidden_size"),
        meta.get("vision_config")
            .and_then(|v| v.get("out_hidden_size")),
        meta.get("vision_config")
            .and_then(|v| v.get("output_proj_dims")),
        meta.get("vision_config")
            .and_then(|v| v.get("vision_out_dim")),
    ];
    candidates.into_iter().flatten().find_map(|v| {
        v.as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
    })
}

fn read_positive_u32(
    obj: &serde_json::Map<String, serde_json::Value>,
    section: &str,
    key: &str,
) -> Result<u32, WarpError> {
    obj.get(key)
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!(".warp meta {section}.{key} must be a positive integer"),
            )
        })
}

fn read_optional_positive_u32(
    obj: &serde_json::Map<String, serde_json::Value>,
    section: &str,
    key: &str,
) -> Result<Option<u32>, WarpError> {
    match obj.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(_) => read_positive_u32(obj, section, key).map(Some),
    }
}

fn read_optional_positive_u64(
    obj: &serde_json::Map<String, serde_json::Value>,
    section: &str,
    key: &str,
) -> Result<Option<u64>, WarpError> {
    match obj.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => v.as_u64().filter(|&n| n > 0).map(Some).ok_or_else(|| {
            WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!(".warp meta {section}.{key} must be a positive integer"),
            )
        }),
    }
}

pub struct WarpRuntime {
    // CRITICAL DROP ORDER (Rust drops struct fields top-to-bottom):
    // 1. Stop AsyncFd reactors (Pipeline B then Pipeline A) before destroying WarpEngine.
    reactor_b: Option<EventReactor>,
    reactor: EventReactor,
    // 2. Destroy WarpEngine (runs warp_engine_destroy, freeing all C++ LlgMatcher*).
    engine: Arc<WarpEngine>,
    // 3. Drop loaded models (keeping LlgTokenizerHandle / _callback_owner alive strictly last).
    models: HashMap<String, LoadedModelKind>,
}

enum PreparedModel {
    Chat(Box<LoadedChatModel>),
    Qwen4(Box<LoadedQwen4Model>),
    Classify(Box<LoadedClassifyModel>),
    Embed(Box<LoadedEmbedModel>),
}

impl PreparedModel {
    fn model_id(&self) -> &str {
        match self {
            Self::Chat(m) => &m.model_id,
            Self::Qwen4(m) => &m.model_id,
            Self::Classify(m) => &m.model_id,
            Self::Embed(m) => &m.model_id,
        }
    }

    fn apply_load_result_and_wrap(
        self,
        load_result: &sys::warp_model_load_result_t,
    ) -> LoadedModelKind {
        match self {
            Self::Chat(m) => {
                m.update_limits(load_result.max_context_tokens, load_result.max_batch);
                m.update_vision_mode(load_result.vision_mode);
                m.update_audio_mode(load_result.audio_mode);
                LoadedModelKind::Chat(Arc::from(m))
            }
            Self::Qwen4(m) => {
                m.update_limits(load_result.max_context_tokens, load_result.max_batch);
                m.update_vision_mode(load_result.vision_mode);
                LoadedModelKind::Qwen4(Arc::from(m))
            }
            Self::Classify(m) => {
                m.update_limits(load_result.max_context_tokens, load_result.max_batch);
                LoadedModelKind::Classify(Arc::from(m))
            }
            Self::Embed(m) => {
                m.update_limits(load_result.max_context_tokens, load_result.max_batch);
                m.update_media_modes(load_result.vision_mode, load_result.audio_mode);
                LoadedModelKind::Embed(Arc::from(m))
            }
        }
    }
}

fn prepare_model_host_state(spec: &ModelLoadSpec) -> Result<PreparedModel, WarpError> {
    if spec.path.is_dir() {
        let classify = LoadedClassifyModel::load_from_safetensors_dir(
            &spec.path,
            spec.model_id_override.as_deref(),
        )?;
        return Ok(PreparedModel::Classify(Box::new(classify)));
    }
    if !spec.path.is_file() {
        return Err(WarpError::with_detail(
            sys::WARP_ERR_IO,
            format!("model path not found: {}", spec.path.display()),
        ));
    }

    let format_file = WarpFormatFile::open(&spec.path)?;
    let arch_id = format_file.header()?.arch_id;
    match arch_id {
        WARP_ARCH_GEMMA4_UNIFIED | WARP_ARCH_GEMMA4 => {
            let chat = LoadedModel::load_from_format_file(
                &spec.path,
                &format_file,
                spec.model_id_override.as_deref(),
            )?;
            chat.update_vision_mode(spec.vision_mode.to_raw() as u32);
            chat.update_audio_mode(spec.audio_mode.to_raw() as u32);
            Ok(PreparedModel::Chat(Box::new(chat)))
        }
        WARP_ARCH_QWEN4EXP => {
            let qwen4 = LoadedQwen4Model::load_from_format_file(
                &spec.path,
                &format_file,
                spec.model_id_override.as_deref(),
            )?;
            qwen4.update_vision_mode(spec.vision_mode.to_raw() as u32);
            Ok(PreparedModel::Qwen4(Box::new(qwen4)))
        }
        WARP_ARCH_QWEN3_5 => {
            let classify = LoadedClassifyModel::load_from_format_file(
                &spec.path,
                &format_file,
                spec.model_id_override.as_deref(),
            )?;
            Ok(PreparedModel::Classify(Box::new(classify)))
        }
        WARP_ARCH_EMBEDDING_GEMMA2 => {
            let embed = LoadedEmbedModel::load_from_format_file(
                &spec.path,
                &format_file,
                spec.model_id_override.as_deref(),
                spec.max_context_tokens,
            )?;
            embed.update_media_modes(
                spec.vision_mode.to_raw() as u32,
                spec.audio_mode.to_raw() as u32,
            );
            Ok(PreparedModel::Embed(Box::new(embed)))
        }
        other => Err(WarpError::with_detail(
            sys::WARP_ERR_UNSUPPORTED,
            format!("unsupported .warp arch_id {other}"),
        )),
    }
}

impl WarpRuntime {
    pub fn start(
        engine: Arc<WarpEngine>,
        model_specs: &[ModelLoadSpec],
    ) -> Result<Self, WarpError> {
        let mut models = HashMap::with_capacity(model_specs.len());

        for spec in model_specs {
            let prepared = prepare_model_host_state(spec)?;
            let model_id = prepared.model_id().to_owned();
            if models.contains_key(&model_id) {
                return Err(WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    format!("duplicate model_id '{model_id}'"),
                ));
            }

            let mut model_cfg = WarpModelConfig::new(model_id.clone(), spec.path.clone());
            model_cfg.flags = spec.flags;
            model_cfg.max_batch = spec.max_batch;
            model_cfg.max_context_tokens = spec.max_context_tokens;
            model_cfg.kv_codec = spec.kv_codec;
            model_cfg.speculative = spec.speculative;
            model_cfg.moe_vram_budget_bytes = spec.moe_vram_budget_bytes;
            model_cfg.vision_mode = spec.vision_mode;
            model_cfg.audio_mode = spec.audio_mode;
            model_cfg.ple_placement = spec.ple_placement;

            let load_result = engine.model_load(&model_cfg)?;
            models.insert(model_id, prepared.apply_load_result_and_wrap(&load_result));
        }

        let reactor = EventReactor::start(Arc::clone(&engine), WarpPipeline::A)?;
        let reactor_b = Some(EventReactor::start(Arc::clone(&engine), WarpPipeline::B)?);

        let runtime = Self {
            reactor_b,
            reactor,
            engine,
            models,
        };
        runtime.refresh_model_limits()?;
        Ok(runtime)
    }

    pub async fn shutdown(&self) {
        if let Some(reactor_b) = &self.reactor_b {
            reactor_b.shutdown().await;
        }
        self.reactor.shutdown().await;
    }

    #[must_use]
    pub fn engine(&self) -> &Arc<WarpEngine> {
        &self.engine
    }

    /// Invokes `warp_model_load` (hot in-place reconfiguration or `DRY_RUN`) and, on live
    /// non-dry-run success, synchronizes every loaded model's atomic limits via `models_query`.
    #[allow(clippy::result_large_err)]
    pub fn reconfigure_model(
        &self,
        cfg: &WarpModelConfig,
    ) -> Result<sys::warp_model_load_result_t, ModelLoadError> {
        let result = self.engine.model_load(cfg)?;
        if (cfg.flags & sys::WARP_MODEL_FLAG_DRY_RUN) == 0 {
            if let Some(model) = self.models.get(&cfg.model_id) {
                model.update_limits(result.max_context_tokens, result.max_batch);
                model.update_media_modes(result.vision_mode, result.audio_mode);
            }
            self.refresh_model_limits()
                .map_err(|error| ModelLoadError { error, result })?;
        }
        Ok(result)
    }

    /// Queries `warp_models_query` and updates every loaded model's live atomic
    /// `max_context_tokens` and `max_batch`.
    pub fn refresh_model_limits(&self) -> Result<(), WarpError> {
        let capacity = u32::try_from(self.models.len())
            .unwrap_or(MODELS_QUERY_CAPACITY)
            .max(MODELS_QUERY_CAPACITY);
        let raw_models = self.engine.models_query(capacity)?;
        for info in &raw_models {
            let id = c_buf_to_string(&info.model_id);
            if let Some(model) = self.models.get(&id) {
                model.sync_from_model_info(info);
            }
        }
        Ok(())
    }
}

impl InferenceBackend for WarpRuntime {
    fn get_model(&self, model_id: &str) -> Option<Arc<dyn ModelHandle>> {
        match self.models.get(model_id) {
            Some(LoadedModelKind::Chat(m)) => Some(Arc::clone(m) as Arc<dyn ModelHandle>),
            Some(LoadedModelKind::Qwen4(m)) => Some(Arc::clone(m) as Arc<dyn ModelHandle>),
            _ => None,
        }
    }

    fn get_chat_model(&self, model_id: &str) -> Result<Arc<dyn ModelHandle>, ModelLookupError> {
        match self.models.get(model_id) {
            Some(LoadedModelKind::Chat(m)) => Ok(Arc::clone(m) as Arc<dyn ModelHandle>),
            Some(LoadedModelKind::Qwen4(m)) => Ok(Arc::clone(m) as Arc<dyn ModelHandle>),
            Some(LoadedModelKind::Classify(_) | LoadedModelKind::Embed(_)) => {
                Err(ModelLookupError::UnsupportedCapability)
            }
            None => Err(ModelLookupError::NotFound),
        }
    }

    fn get_classify_model(
        &self,
        model_id: &str,
    ) -> Result<Arc<LoadedClassifyModel>, ModelLookupError> {
        match self.models.get(model_id) {
            Some(LoadedModelKind::Classify(m)) => Ok(Arc::clone(m)),
            Some(
                LoadedModelKind::Chat(_) | LoadedModelKind::Qwen4(_) | LoadedModelKind::Embed(_),
            ) => Err(ModelLookupError::UnsupportedCapability),
            None => Err(ModelLookupError::NotFound),
        }
    }

    fn get_embed_model(&self, model_id: &str) -> Result<Arc<LoadedEmbedModel>, ModelLookupError> {
        match self.models.get(model_id) {
            Some(LoadedModelKind::Embed(m)) => Ok(Arc::clone(m)),
            Some(
                LoadedModelKind::Chat(_) | LoadedModelKind::Qwen4(_) | LoadedModelKind::Classify(_),
            ) => Err(ModelLookupError::UnsupportedCapability),
            None => Err(ModelLookupError::NotFound),
        }
    }

    fn find_default_classify_model(&self) -> Option<Arc<LoadedClassifyModel>> {
        self.models
            .iter()
            .filter_map(|(id, kind)| match kind {
                LoadedModelKind::Classify(m) => Some((id.as_str(), m)),
                _ => None,
            })
            .min_by_key(|(id, _)| *id)
            .map(|(_, m)| Arc::clone(m))
    }

    fn find_default_embed_model(&self) -> Option<Arc<LoadedEmbedModel>> {
        self.models
            .iter()
            .filter_map(|(id, kind)| match kind {
                LoadedModelKind::Embed(m) => Some((id.as_str(), m)),
                _ => None,
            })
            .min_by_key(|(id, _)| *id)
            .map(|(_, m)| Arc::clone(m))
    }

    fn models_query(&self) -> Result<Vec<ModelQueryEntry>, ApiError> {
        let capacity = u32::try_from(self.models.len())
            .unwrap_or(MODELS_QUERY_CAPACITY)
            .max(MODELS_QUERY_CAPACITY);
        let raw_models = self.engine.models_query(capacity).map_err(map_warp_error)?;
        Ok(raw_models
            .iter()
            .map(|info| ModelQueryEntry {
                model_id: c_buf_to_string(&info.model_id),
                residency: info.residency,
                max_batch: info.max_batch,
                max_context_tokens: info.max_context_tokens,
                in_flight_requests: info.in_flight_requests,
                vram_weights_bytes: info.vram_weights_bytes,
                vram_kv_bytes: info.vram_kv_bytes,
                vram_kv_budget_bytes: info.vram_kv_budget_bytes,
                vram_gdn_bytes: info.vram_gdn_bytes,
                vram_graphs_bytes: info.vram_graphs_bytes,
                pinned_ram_bytes: info.pinned_ram_bytes,
                host_mlocked_bytes: info.host_mlocked_bytes,
                host_parked_bytes: info.host_parked_bytes,
                is_mlocked: info.is_mlocked != 0,
                vram_moe_bytes: info.vram_moe_bytes,
                moe_hot_experts: info.moe_hot_experts,
                moe_total_experts: info.moe_total_experts,
                vision_mode: info.vision_mode,
                has_vision: info.has_vision != 0,
                has_audio: info.has_audio != 0,
                vram_vision_bytes: info.vram_vision_bytes,
                pinned_vision_bytes: info.pinned_vision_bytes,
                audio_mode: info.audio_mode,
                vram_audio_bytes: info.vram_audio_bytes,
                pinned_audio_bytes: info.pinned_audio_bytes,
                pipeline: info.pipeline,
                embedding_dim: info.embedding_dim,
                ple_placement: info.ple_placement,
                has_ple: info.has_ple != 0,
                host_ple_bytes: info.host_ple_bytes,
            })
            .collect())
    }

    fn engine_metrics(&self) -> Result<sys::warp_engine_metrics_t, ApiError> {
        self.engine.metrics().map_err(map_warp_error)
    }

    fn register_and_submit(
        &self,
        params: SubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError> {
        let (staging_lease, mut raw_req) = if params.media_items.is_empty() {
            let byte_len = (params.prompt_tokens.len() as u64)
                .checked_mul(std::mem::size_of::<i32>() as u64)
                .ok_or_else(|| ApiError::bad_request("prompt token byte size overflow"))?;
            let mut lease = self
                .engine
                .staging_acquire(byte_len)
                .map_err(map_warp_error)?;
            lease
                .write_i32_slice(&params.prompt_tokens)
                .map_err(map_warp_error)?;
            // Pass empty slice so WarpEngine::submit uses the pinned lease pointer directly
            // (zero-copy staged prompt handoff).
            let req = WarpRequest::generate(params.request_id, &params.model_id, &[]);
            (lease, req)
        } else {
            let item_lens: Vec<usize> = params
                .media_items
                .iter()
                .map(StagedMediaInput::byte_len)
                .collect();
            let layout =
                StagingLease::multimodal_payload_layout(params.prompt_tokens.len(), &item_lens)
                    .ok_or_else(|| {
                        ApiError::bad_request("multimodal payload byte size overflow")
                    })?;
            let mut lease = self
                .engine
                .staging_acquire(layout.total_payload_bytes as u64)
                .map_err(map_warp_error)?;
            let items: Vec<(MediaItemWriteSpec, &[u8])> = params
                .media_items
                .iter()
                .map(StagedMediaInput::as_write_spec_and_bytes)
                .collect();
            lease
                .write_multimodal_payload(&params.prompt_tokens, &items)
                .map_err(map_warp_error)?;
            let req = WarpRequest::generate_multimodal(params.request_id, &params.model_id);
            (lease, req)
        };

        raw_req.logit_biases = &params.logit_biases;
        raw_req.seed = params.seed;
        raw_req.max_new_tokens = params.max_new_tokens;
        raw_req.flags |= params.flags;
        raw_req.top_logprobs = params.top_logprobs;
        raw_req.temperature = params.temperature;
        raw_req.top_k = params.top_k;
        raw_req.top_p = params.top_p;
        raw_req.min_p = params.min_p;
        raw_req.reasoning_effort = params.reasoning_effort;
        raw_req.reasoning_budget_tokens = params.reasoning_budget_tokens;
        raw_req.answer_room = params.answer_room;
        raw_req.soft_stop_tokens = params.soft_stop_tokens;
        raw_req.thinking_loop_tokens = params.thinking_loop_tokens;

        // Register reactor subscription BEFORE warp_submit so early events cannot be missed.
        let rx = self.reactor.register(params.request_id);

        if let Err(submit_err) =
            self.engine
                .submit(&raw_req, Some(staging_lease), params.grammar_matcher)
        {
            self.reactor.unregister(params.request_id);
            return Err(map_warp_error(submit_err.error));
        }

        let cancel_guard = RequestCancelGuard::new(Arc::clone(&self.engine), params.request_id);
        Ok((
            EventStreamRx::Engine(rx),
            CancelHandle::Engine(cancel_guard),
        ))
    }

    fn register_and_submit_classify(
        &self,
        params: ClassifySubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError> {
        let payload_bytes = StagingLease::classify_payload_size(
            params.mode,
            params.tokens.len(),
            params.seq_offsets.len(),
            params.seg_lengths.len(),
            params.markers.len(),
        )
        .ok_or_else(|| ApiError::bad_request("classify payload byte size overflow"))?;
        let total_tokens = u32::try_from(params.tokens.len())
            .map_err(|_| ApiError::bad_request("classify token count exceeds u32::MAX"))?;

        let mut staging_lease = self
            .engine
            .staging_acquire(payload_bytes as u64)
            .map_err(map_warp_error)?;
        staging_lease
            .write_classify_payload(
                params.mode,
                &params.tokens,
                &params.seq_offsets,
                &params.seg_lengths,
                &params.markers,
            )
            .map_err(map_warp_error)?;

        let raw_req = WarpRequest::classify(params.request_id, &params.model_id, total_tokens);

        // Register reactor subscription BEFORE warp_submit so early events cannot be missed.
        let rx = self.reactor.register(params.request_id);

        if let Err(submit_err) = self.engine.submit(&raw_req, Some(staging_lease), None) {
            self.reactor.unregister(params.request_id);
            return Err(map_warp_error(submit_err.error));
        }

        let cancel_guard = RequestCancelGuard::new(Arc::clone(&self.engine), params.request_id);
        Ok((
            EventStreamRx::Engine(rx),
            CancelHandle::Engine(cancel_guard),
        ))
    }

    fn register_and_submit_embed(
        &self,
        params: EmbedSubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError> {
        let Some(reactor_b) = self.reactor_b.as_ref() else {
            return Err(ApiError::internal(
                "Pipeline B event reactor is not initialized",
            ));
        };
        let batch_size = params
            .seq_offsets
            .len()
            .checked_sub(1)
            .filter(|&n| n > 0)
            .ok_or_else(|| ApiError::bad_request("embed batch must contain at least one item"))?;

        let item_lens: Vec<usize> = params
            .media_items
            .iter()
            .map(|(_, media)| media.byte_len())
            .collect();
        let layout =
            StagingLease::embed_batch_payload_layout(batch_size, params.tokens.len(), &item_lens)
                .ok_or_else(|| ApiError::bad_request("embed payload byte size overflow"))?;

        let mut staging_lease = self
            .engine
            .staging_acquire(layout.total_payload_bytes as u64)
            .map_err(map_warp_error)?;
        let items: Vec<(EmbedMediaItemWriteSpec, &[u8])> = params
            .media_items
            .iter()
            .map(|(seq_index, media)| {
                let (spec, bytes) = media.as_write_spec_and_bytes();
                (
                    EmbedMediaItemWriteSpec {
                        seq_index: *seq_index,
                        spec,
                    },
                    bytes,
                )
            })
            .collect();
        staging_lease
            .write_embed_batch_payload(&params.tokens, &params.seq_offsets, &items)
            .map_err(map_warp_error)?;

        let raw_req = WarpRequest::embed(params.request_id, &params.model_id, params.dimensions);

        // Register Pipeline B reactor subscription BEFORE warp_submit so early events cannot be missed.
        let rx = reactor_b.register(params.request_id);

        if let Err(submit_err) = self.engine.submit(&raw_req, Some(staging_lease), None) {
            reactor_b.unregister(params.request_id);
            return Err(map_warp_error(submit_err.error));
        }

        let cancel_guard = RequestCancelGuard::new(Arc::clone(&self.engine), params.request_id);
        Ok((
            EventStreamRx::Engine(rx),
            CancelHandle::Engine(cancel_guard),
        ))
    }

    fn unregister_stream(&self, request_id: u64) {
        self.reactor.unregister(request_id);
    }

    fn unregister_embed_stream(&self, request_id: u64) {
        if let Some(reactor_b) = &self.reactor_b {
            reactor_b.unregister(request_id);
        }
    }

    fn cancel(&self, request_id: u64) {
        let _ = self.engine.cancel(request_id);
    }

    fn answer_now(&self, request_id: u64) -> Result<(), ApiError> {
        self.engine.answer_now(request_id).map_err(map_warp_error)
    }

    fn shutdown_blocking(&self) {
        if let Some(reactor_b) = &self.reactor_b {
            reactor_b.shutdown_blocking();
        }
        self.reactor.shutdown_blocking();
    }
}

pub struct AppState {
    pub backend: Arc<dyn InferenceBackend>,
    runtime: Option<Arc<WarpRuntime>>,
    pub prober: sys::warp_prober_result_t,
    pub tokenizer_pool: Arc<TokenizerPool>,
    pub media_pool: Arc<MediaPool>,
    pub admission_pipe_a: Arc<Semaphore>,
    pub admission_p0_system1: Arc<Semaphore>,
    pub admission_pipe_b: Arc<Semaphore>,
    admission_capacity: AtomicUsize,
    admission_pipe_b_capacity: AtomicUsize,
    pub(crate) embed_coalescer: Arc<EmbedCoalescer>,
    pub active_requests: Arc<RwLock<HashMap<String, u64>>>,
    pub next_request_id: AtomicU64,
    pub metrics: Arc<ServerMetrics>,
    pub config: ServerRuntimeConfig,
    pub started_at_unix: u64,
}

impl AppState {
    fn new_inner(
        backend: Arc<dyn InferenceBackend>,
        runtime: Option<Arc<WarpRuntime>>,
        prober: sys::warp_prober_result_t,
        config: ServerRuntimeConfig,
        loaded_pipe_b_batch: usize,
    ) -> Result<Self, TokenizerError> {
        let tokenizer_pool = Arc::new(TokenizerPool::new(config.tokenizer_pool_config())?);
        let media_pool = Arc::new(MediaPool::with_defaults().map_err(|err| {
            TokenizerError::Tokenize(format!("failed to initialize media worker pool: {err}"))
        })?);
        let pipe_a_concurrency = config.max_concurrency.max(1);
        let p0_system1_concurrency = pipe_a_concurrency.max(MIN_P0_SYSTEM1_CONCURRENCY);
        let pipe_b_concurrency = pipe_a_concurrency
            .max(MIN_PIPE_B_CONCURRENCY)
            .max(loaded_pipe_b_batch);
        Ok(Self {
            backend,
            runtime,
            prober,
            tokenizer_pool,
            media_pool,
            admission_pipe_a: Arc::new(Semaphore::new(pipe_a_concurrency)),
            admission_p0_system1: Arc::new(Semaphore::new(p0_system1_concurrency)),
            admission_pipe_b: Arc::new(Semaphore::new(pipe_b_concurrency)),
            admission_capacity: AtomicUsize::new(pipe_a_concurrency),
            admission_pipe_b_capacity: AtomicUsize::new(pipe_b_concurrency),
            embed_coalescer: Arc::new(EmbedCoalescer::new()),
            active_requests: Arc::new(RwLock::new(HashMap::new())),
            next_request_id: AtomicU64::new(1),
            metrics: Arc::new(ServerMetrics::new()),
            config,
            started_at_unix: unix_timestamp_secs(),
        })
    }

    pub fn from_runtime(
        runtime: Arc<WarpRuntime>,
        prober: sys::warp_prober_result_t,
        config: ServerRuntimeConfig,
    ) -> Result<Self, TokenizerError> {
        let loaded_pipe_b_batch: usize = runtime
            .models
            .values()
            .filter_map(|kind| match kind {
                LoadedModelKind::Embed(m) => Some(m.max_batch() as usize),
                LoadedModelKind::Chat(_)
                | LoadedModelKind::Qwen4(_)
                | LoadedModelKind::Classify(_) => None,
            })
            .fold(0usize, usize::saturating_add);
        let backend: Arc<dyn InferenceBackend> = Arc::clone(&runtime) as Arc<dyn InferenceBackend>;
        Self::new_inner(backend, Some(runtime), prober, config, loaded_pipe_b_batch)
    }

    pub fn from_backend_for_test(
        backend: Arc<dyn InferenceBackend>,
        config: ServerRuntimeConfig,
    ) -> Result<Self, TokenizerError> {
        Self::new_inner(
            backend,
            None,
            sys::warp_prober_result_t::default(),
            config,
            0,
        )
    }

    #[must_use]
    pub fn runtime(&self) -> Option<&Arc<WarpRuntime>> {
        self.runtime.as_ref()
    }

    #[must_use]
    pub fn admission_capacity(&self) -> usize {
        self.admission_capacity.load(Ordering::Acquire)
    }

    /// Grows Pipeline A and Pipeline B admission permits monotonically when the sum of
    /// VRAM-active models' live `max_batch` exceeds current capacity. Shrinking below
    /// capacity is enforced synchronously by C++ `warp_submit()` (`WARP_REFUSED_CAPACITY` -> 503).
    pub fn sync_admission_capacity(&self) {
        let Ok(models) = self.backend.models_query() else {
            return;
        };
        let required_a = models
            .iter()
            .filter(|m| {
                m.residency == sys::WARP_RESIDENCY_VRAM_ACTIVE as u32
                    && m.pipeline == sys::WARP_PIPELINE_A as u32
            })
            .fold(0usize, |acc, m| acc.saturating_add(m.max_batch as usize))
            .max(1);
        grow_semaphore_monotonically(&self.admission_capacity, &self.admission_pipe_a, required_a);

        let required_b = models
            .iter()
            .filter(|m| {
                m.residency == sys::WARP_RESIDENCY_VRAM_ACTIVE as u32
                    && m.pipeline == sys::WARP_PIPELINE_B as u32
            })
            .fold(0usize, |acc, m| acc.saturating_add(m.max_batch as usize));
        grow_semaphore_monotonically(
            &self.admission_pipe_b_capacity,
            &self.admission_pipe_b,
            required_b,
        );
    }

    #[allow(clippy::result_large_err)]
    pub fn reconfigure_model(
        &self,
        cfg: &WarpModelConfig,
    ) -> Result<sys::warp_model_load_result_t, ModelLoadError> {
        let runtime = self.runtime.as_ref().ok_or_else(|| ModelLoadError {
            error: WarpError::with_detail(
                sys::WARP_ERR_UNSUPPORTED,
                "live WarpRuntime is not attached to AppState",
            ),
            result: sys::warp_model_load_result_t::default(),
        })?;
        let result = runtime.reconfigure_model(cfg)?;
        if (cfg.flags & sys::WARP_MODEL_FLAG_DRY_RUN) == 0 {
            self.sync_admission_capacity();
        }
        Ok(result)
    }

    pub fn refresh_model_limits(&self) -> Result<(), WarpError> {
        let runtime = self.runtime.as_ref().ok_or_else(|| {
            WarpError::with_detail(
                sys::WARP_ERR_UNSUPPORTED,
                "live WarpRuntime is not attached to AppState",
            )
        })?;
        runtime.refresh_model_limits()?;
        self.sync_admission_capacity();
        Ok(())
    }

    pub fn allocate_request_id(&self) -> (u64, String) {
        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        (id, format!("chatcmpl-{id:016x}"))
    }

    pub fn allocate_classify_id(&self) -> (u64, String) {
        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        (id, format!("cls-{id:016x}"))
    }

    pub fn allocate_embed_id(&self) -> (u64, String) {
        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        (id, format!("emb-{id:016x}"))
    }

    pub fn allocate_rerank_id(&self) -> (u64, String) {
        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        (id, format!("rerank-{id:016x}"))
    }

    pub fn allocate_internal_request_id(&self) -> u64 {
        self.next_request_id.fetch_add(1, Ordering::Relaxed)
    }

    pub async fn shutdown(&self) {
        self.media_pool.close();
        self.tokenizer_pool.close();
        if let Some(runtime) = &self.runtime {
            runtime.shutdown().await;
        } else {
            self.backend.shutdown_blocking();
        }
    }
}

fn grow_semaphore_monotonically(capacity: &AtomicUsize, sem: &Semaphore, required: usize) {
    let mut cur = capacity.load(Ordering::Acquire);
    while required > cur {
        match capacity.compare_exchange_weak(cur, required, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                sem.add_permits(required - cur);
                break;
            }
            Err(observed) => cur = observed,
        }
    }
}

pub fn map_warp_error(err: WarpError) -> ApiError {
    match err.status() {
        sys::WARP_REFUSED_CAPACITY | sys::WARP_ERR_BUSY => {
            ApiError::capacity_exceeded(err.message())
        }
        sys::WARP_ERR_NOT_FOUND => ApiError::not_found(err.message()),
        sys::WARP_ERR_INVALID_ARG | sys::WARP_ERR_GRAMMAR | sys::WARP_ERR_UNSUPPORTED => {
            ApiError::bad_request(err.message())
        }
        _ => ApiError::internal(err.message()),
    }
}

fn c_buf_to_string(buf: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .copied()
        .take_while(|&c| c != 0)
        .map(|c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[must_use]
pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Mutex;

    use serde_json::json;

    use super::*;

    fn minimal_tokenizer() -> Arc<Gemma4Tokenizer> {
        let bytes = serde_json::to_vec(&json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "a": 4},
                "merges": []
            }
        }))
        .unwrap();
        Arc::new(Gemma4Tokenizer::from_json_bytes(&bytes).unwrap())
    }

    fn dummy_embed_model(with_vision: bool, with_audio: bool) -> LoadedEmbedModel {
        let encoder = Arc::new(EmbeddingGemma2Encoder::from_tokenizer_and_meta(
            minimal_tokenizer(),
            HashMap::from([("SearchQuery".to_owned(), "q: ".to_owned())]),
            2048,
        ));
        let image = with_vision.then_some(ImageProfile {
            alpha_policy: AlphaPolicy::CompositeWhite,
            resize_policy: ResizePolicy::Gemma4AspectRatio {
                patch_size: 16,
                pooling_kernel_size: 3,
                max_soft_tokens: 280,
            },
        });
        let audio = with_audio.then_some(AudioProfile {
            output_kind: AudioOutputKind::Mel128,
            max_samples_16k: DEFAULT_MAX_SAMPLES_16K,
            max_soft_tokens: DEFAULT_AUDIO_SEQ_LENGTH,
        });
        LoadedEmbedModel::from_parts(
            "embed-test",
            encoder,
            32,
            1024,
            512,
            768,
            image,
            audio,
            HashMap::new(),
        )
    }

    struct StubBackend {
        models: Mutex<Result<Vec<ModelQueryEntry>, ApiError>>,
        shutdown_called: AtomicBool,
        unregistered: Mutex<Vec<u64>>,
    }

    impl StubBackend {
        fn new(models: Result<Vec<ModelQueryEntry>, ApiError>) -> Self {
            Self {
                models: Mutex::new(models),
                shutdown_called: AtomicBool::new(false),
                unregistered: Mutex::new(Vec::new()),
            }
        }
    }

    impl InferenceBackend for StubBackend {
        fn get_model(&self, _model_id: &str) -> Option<Arc<dyn ModelHandle>> {
            None
        }
        fn models_query(&self) -> Result<Vec<ModelQueryEntry>, ApiError> {
            self.models.lock().unwrap().clone()
        }
        fn engine_metrics(&self) -> Result<sys::warp_engine_metrics_t, ApiError> {
            Ok(sys::warp_engine_metrics_t::default())
        }
        fn register_and_submit(
            &self,
            _params: SubmitParams,
        ) -> Result<(EventStreamRx, CancelHandle), ApiError> {
            Err(ApiError::internal("stub"))
        }
        fn unregister_stream(&self, request_id: u64) {
            self.unregistered.lock().unwrap().push(request_id);
        }
        fn cancel(&self, _request_id: u64) {}
        fn answer_now(&self, _request_id: u64) -> Result<(), ApiError> {
            Ok(())
        }
        fn shutdown_blocking(&self) {
            self.shutdown_called.store(true, Ordering::Release);
        }
    }

    #[test]
    fn loaded_embed_model_limits_media_modes_and_sync() {
        let model = dummy_embed_model(true, true);
        assert_eq!(model.max_batch(), 32);
        assert_eq!(model.max_context_tokens(), 1024);
        assert_eq!(model.hidden_size(), 512);
        assert_eq!(model.vision_mode(), sys::WARP_VISION_MODE_AUTO as u32);
        assert_eq!(model.audio_mode(), sys::WARP_AUDIO_MODE_AUTO as u32);
        assert!(model.vision_profile().is_some());
        assert!(model.audio_profile().is_some());

        model.update_limits(512, 16);
        assert_eq!(model.max_context_tokens(), 512);
        assert_eq!(model.max_batch(), 16);
        assert_eq!(model.encoder.max_context_tokens(), 512);

        model.update_media_modes(
            sys::WARP_VISION_MODE_DISABLED as u32,
            sys::WARP_AUDIO_MODE_VRAM as u32,
        );
        assert!(model.vision_profile().is_none());
        assert!(model.audio_profile().is_some());

        let kind = LoadedModelKind::Embed(Arc::new(model));
        kind.update_vision_mode(sys::WARP_VISION_MODE_VRAM as u32);
        kind.update_media_modes(
            sys::WARP_VISION_MODE_VRAM as u32,
            sys::WARP_AUDIO_MODE_DISABLED as u32,
        );
        let LoadedModelKind::Embed(m) = &kind else {
            unreachable!()
        };
        assert!(m.vision_profile().is_some());
        assert!(m.audio_profile().is_none());

        let info = sys::warp_model_info_t {
            max_context_tokens: 2048,
            max_batch: 64,
            hidden_size: 768,
            has_vision: 1,
            has_audio: 1,
            vision_mode: sys::WARP_VISION_MODE_ENCODER_REGION as u32,
            audio_mode: sys::WARP_AUDIO_MODE_ENCODER_REGION as u32,
            ..Default::default()
        };
        kind.sync_from_model_info(&info);
        assert_eq!(m.max_context_tokens(), 2048);
        assert_eq!(m.max_batch(), 64);
        assert_eq!(m.hidden_size(), 768);
        assert!(m.vision_profile().is_some());
        assert!(m.audio_profile().is_some());

        let load_res = sys::warp_model_load_result_t {
            max_context_tokens: 768,
            max_batch: 8,
            vision_mode: sys::WARP_VISION_MODE_DISABLED as u32,
            audio_mode: sys::WARP_AUDIO_MODE_DISABLED as u32,
            ..Default::default()
        };
        let prepared = PreparedModel::Embed(Box::new(dummy_embed_model(true, true)));
        assert_eq!(prepared.model_id(), "embed-test");
        let LoadedModelKind::Embed(wrapped) = prepared.apply_load_result_and_wrap(&load_res) else {
            unreachable!()
        };
        assert_eq!(wrapped.max_context_tokens(), 768);
        assert_eq!(wrapped.max_batch(), 8);
        assert!(wrapped.vision_profile().is_none());
        assert!(wrapped.audio_profile().is_none());
    }

    #[test]
    fn embed_and_chat_meta_parsers_validate_valid_and_invalid_configs() {
        // Vision profile parsing
        assert!(parse_optional_vision_profile(&json!({})).unwrap().is_none());
        assert!(parse_optional_vision_profile(&json!({"capabilities": {"vision": true}})).is_err());
        let vis = parse_optional_vision_profile(&json!({
            "capabilities": {"vision": true},
            "vision_config": {"patch_size": 16, "pooling_kernel_size": 3, "max_soft_tokens": 280}
        }))
        .unwrap()
        .expect("valid vision profile");
        assert!(matches!(
            vis.resize_policy,
            ResizePolicy::Gemma4AspectRatio {
                patch_size: 16,
                pooling_kernel_size: 3,
                max_soft_tokens: 280
            }
        ));

        let qwen_vis = parse_optional_vision_profile(&json!({
            "capabilities": {"vision": true},
            "vision_config": {
                "vision_arch": "qwen_vit",
                "patch_size": 16,
                "spatial_merge_size": 2,
                "shortest_edge": 65536,
                "longest_edge": 16777216
            }
        }))
        .unwrap()
        .expect("valid qwen_vit vision profile");
        assert_eq!(qwen_vis.alpha_policy, AlphaPolicy::DiscardRgb8);
        assert!(matches!(
            qwen_vis.resize_policy,
            ResizePolicy::Qwen4SmartResize {
                factor: 32,
                min_pixels: 65_536,
                max_pixels: 16_777_216,
                max_aspect_ratio: 200
            }
        ));
        assert!(
            parse_optional_vision_profile(&json!({
                "capabilities": {"vision": true},
                "vision_config": {"vision_arch": "unknown_vit"}
            }))
            .is_err()
        );

        // Chat audio profile parsing
        assert!(parse_chat_audio_profile(&json!({})).unwrap().is_none());
        assert!(parse_chat_audio_profile(&json!({"capabilities": {"audio": true}})).is_err());
        assert!(
            parse_chat_audio_profile(&json!({
                "capabilities": {"audio": true},
                "audio_config": {"audio_samples_per_token": 123}
            }))
            .is_err()
        );
        assert!(
            parse_chat_audio_profile(&json!({
                "capabilities": {"audio": true},
                "audio_config": {"audio_samples_per_token": PCM16K_SAMPLES_PER_TOKEN, "sampling_rate": 8000}
            }))
            .is_err()
        );
        let chat_aud = parse_chat_audio_profile(&json!({
            "capabilities": {"audio": true},
            "audio_config": {
                "audio_samples_per_token": PCM16K_SAMPLES_PER_TOKEN,
                "sampling_rate": TARGET_SAMPLE_RATE,
                "audio_seq_length": 100
            }
        }))
        .unwrap()
        .expect("valid chat audio");
        assert_eq!(chat_aud.max_samples_16k, 100 * PCM16K_SAMPLES_PER_TOKEN);

        // Embed audio profile parsing
        assert!(parse_embed_audio_profile(&json!({})).unwrap().is_none());
        assert!(parse_embed_audio_profile(&json!({"capabilities": {"audio": true}})).is_err());
        assert!(
            parse_embed_audio_profile(&json!({
                "capabilities": {"audio": true},
                "audio_config": {"kind": "pcm16k"}
            }))
            .is_err()
        );
        assert!(
            parse_embed_audio_profile(&json!({
                "capabilities": {"audio": true},
                "audio_config": {"kind": "mel128", "sampling_rate": 48000}
            }))
            .is_err()
        );
        let emb_aud = parse_embed_audio_profile(&json!({
            "capabilities": {"audio": true},
            "audio_config": {
                "kind": "mel128",
                "sampling_rate": TARGET_SAMPLE_RATE,
                "feature_size": MEL_BINS,
                "frame_length": MEL_FRAME_LENGTH,
                "hop_length": MEL_HOP_LENGTH,
                "fft_length": MEL_FFT_LENGTH,
                "max_samples_16k": 160_000,
                "max_soft_tokens": 250
            }
        }))
        .unwrap()
        .expect("valid embed audio");
        assert_eq!(emb_aud.output_kind, AudioOutputKind::Mel128);
        assert_eq!(emb_aud.max_samples_16k, 160_000);
        assert_eq!(emb_aud.max_soft_tokens, 250);

        // Embed dim, hidden size, task prompts, model id
        assert_eq!(
            parse_embed_meta_dim(&json!({"embedding_dim": 768})),
            Some(768)
        );
        assert_eq!(
            parse_embed_meta_dim(&json!({"pooling_config": {"embedding_dimension": 512}})),
            Some(512)
        );
        assert_eq!(parse_embed_meta_dim(&json!({"embedding_dim": 0})), None);
        assert_eq!(
            parse_meta_hidden_size(&json!({"vision_config": {"vision_out_dim": 1152}})),
            Some(1152)
        );
        assert!(parse_embed_task_prompts(&json!({})).unwrap().is_empty());
        assert!(
            parse_embed_task_prompts(&json!({"task_prompts": null}))
                .unwrap()
                .is_empty()
        );
        assert!(parse_embed_task_prompts(&json!({"task_prompts": []})).is_err());
        assert!(parse_embed_task_prompts(&json!({"task_prompts": {"a": 1}})).is_err());
        let prompts = parse_embed_task_prompts(&json!({"task_prompts": {"Q": "q: "}})).unwrap();
        assert_eq!(prompts.get("Q").map(String::as_str), Some("q: "));

        let p = Path::new("/tmp/my-embed.warp");
        assert_eq!(
            resolve_warp_model_id(p, "{}", Some("override")).unwrap(),
            "override"
        );
        assert_eq!(
            resolve_warp_model_id(p, r#"{"model_id":"meta-id"}"#, None).unwrap(),
            "meta-id"
        );
        assert_eq!(resolve_warp_model_id(p, "{}", None).unwrap(), "my-embed");
        assert!(resolve_warp_model_id(p, "{bad", None).is_err());

        let parsed = parse_warp_meta(p, r#"{"chat_template":"{{ bos }}"}"#, None).unwrap();
        assert_eq!(parsed.model_id, "my-embed");
        assert_eq!(parsed.hidden_size, DEFAULT_HIDDEN_SIZE);
        assert!(parse_warp_meta(p, "{}", None).is_err());
    }

    #[tokio::test]
    async fn app_state_admission_sync_ids_slab_and_backend_defaults() {
        let entries = vec![
            ModelQueryEntry {
                model_id: "chat".to_owned(),
                residency: sys::WARP_RESIDENCY_VRAM_ACTIVE as u32,
                pipeline: sys::WARP_PIPELINE_A as u32,
                max_batch: 24,
                ..Default::default()
            },
            ModelQueryEntry {
                model_id: "embed".to_owned(),
                residency: sys::WARP_RESIDENCY_VRAM_ACTIVE as u32,
                pipeline: sys::WARP_PIPELINE_B as u32,
                max_batch: 96,
                ..Default::default()
            },
            ModelQueryEntry {
                model_id: "parked".to_owned(),
                residency: sys::WARP_RESIDENCY_RAM_PARKED as u32,
                pipeline: sys::WARP_PIPELINE_B as u32,
                max_batch: 500,
                ..Default::default()
            },
        ];
        let stub = Arc::new(StubBackend::new(Ok(entries)));
        let backend: Arc<dyn InferenceBackend> = stub.clone();
        assert!(matches!(
            backend.get_chat_model("x"),
            Err(ModelLookupError::NotFound)
        ));
        assert!(matches!(
            backend.get_classify_model("x"),
            Err(ModelLookupError::NotFound)
        ));
        assert!(matches!(
            backend.get_embed_model("x"),
            Err(ModelLookupError::NotFound)
        ));
        assert!(backend.find_default_classify_model().is_none());
        assert!(backend.find_default_embed_model().is_none());
        assert!(
            backend
                .register_and_submit_embed(EmbedSubmitParams {
                    request_id: 1,
                    model_id: "e".to_owned(),
                    tokens: vec![1],
                    seq_offsets: vec![0, 1],
                    media_items: Vec::new(),
                    dimensions: 128,
                })
                .is_err()
        );
        backend.unregister_embed_stream(42);
        assert_eq!(*stub.unregistered.lock().unwrap(), vec![42]);

        let cfg = ServerRuntimeConfig {
            max_concurrency: 4,
            ..Default::default()
        };
        let state = AppState::from_backend_for_test(backend, cfg).expect("build AppState");
        assert!(state.runtime().is_none());
        assert_eq!(state.admission_capacity(), 4);
        assert_eq!(
            state.admission_p0_system1.available_permits(),
            MIN_P0_SYSTEM1_CONCURRENCY
        );
        assert_eq!(
            state.admission_pipe_b.available_permits(),
            MIN_PIPE_B_CONCURRENCY
        );

        state.sync_admission_capacity();
        assert_eq!(state.admission_capacity(), 24);
        assert_eq!(state.admission_pipe_a.available_permits(), 24);
        assert_eq!(state.admission_pipe_b.available_permits(), 96);

        assert!(state.allocate_request_id().1.starts_with("chatcmpl-"));
        assert!(state.allocate_classify_id().1.starts_with("cls-"));
        assert!(state.allocate_embed_id().1.starts_with("emb-"));
        assert!(state.allocate_rerank_id().1.starts_with("rerank-"));
        assert!(state.allocate_internal_request_id() > 0);
        assert!(state.refresh_model_limits().is_err());
        assert!(
            state
                .reconfigure_model(&WarpModelConfig::new("m", PathBuf::from("/nonexistent")))
                .is_err()
        );

        // EventSlab and EventStreamRx::Mock variants
        assert!(EventSlab::None.as_slice(4).is_empty());
        assert!(EventSlab::None.as_classify_logits().is_err());
        assert!(EventSlab::None.as_embed_f32().is_err());
        assert_eq!(
            EventSlab::ClassifyLogits(vec![1.0])
                .as_classify_logits()
                .unwrap(),
            &[1.0]
        );
        assert_eq!(
            EventSlab::EmbedFloats(vec![0.5, -0.5])
                .as_embed_f32()
                .unwrap(),
            &[0.5, -0.5]
        );

        let (tx, rx) = mpsc::unbounded_channel();
        let mut stream = EventStreamRx::Mock(rx);
        let ev = EventFields::from(&sys::warp_event_t::default());
        tx.send(MockEvent {
            event: ev,
            top_logprobs: Vec::new(),
            classify_logits: Vec::new(),
            embed_floats: vec![0.25, 0.75],
        })
        .unwrap();
        let recv = stream.recv().await.expect("receive mock embed event");
        assert_eq!(recv.as_embed_f32().unwrap(), &[0.25, 0.75]);
        assert!(recv.as_classify_logits().is_err());

        // Error mapping, c_buf_to_string, and missing-path prepare_model_host_state
        assert_eq!(
            map_warp_error(WarpError::from_status(sys::WARP_REFUSED_CAPACITY)).status,
            http::StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            map_warp_error(WarpError::from_status(sys::WARP_ERR_NOT_FOUND)).status,
            http::StatusCode::NOT_FOUND
        );
        assert_eq!(
            map_warp_error(WarpError::from_status(sys::WARP_ERR_INVALID_ARG)).status,
            http::StatusCode::BAD_REQUEST
        );
        assert_eq!(
            map_warp_error(WarpError::from_status(sys::WARP_ERR_INTERNAL)).status,
            http::StatusCode::INTERNAL_SERVER_ERROR
        );
        let buf = [
            b'o' as std::ffi::c_char,
            b'k' as std::ffi::c_char,
            0,
            b'x' as std::ffi::c_char,
        ];
        assert_eq!(c_buf_to_string(&buf), "ok");
        assert!(unix_timestamp_secs() > 0);
        assert!(
            prepare_model_host_state(&ModelLoadSpec {
                path: PathBuf::from("/nonexistent/phase20.warp"),
                model_id_override: None,
                flags: 0,
                max_batch: 0,
                max_context_tokens: 0,
                kv_codec: sys::WARP_KV_CODEC_AUTO,
                speculative: sys::WARP_SPECULATIVE_AUTO,
                moe_vram_budget_bytes: 0,
                vision_mode: VisionMode::Auto,
                audio_mode: AudioMode::Auto,
                ple_placement: PlePlacement::Auto,
            })
            .is_err()
        );

        state.shutdown().await;
        assert!(stub.shutdown_called.load(Ordering::Acquire));
    }
}
