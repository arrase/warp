use std::collections::HashMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::sync::{Semaphore, mpsc};
use warp_ffi::{
    EventItem, EventReactor, LlgMatcherGuard, MediaItemWriteSpec, MediaKind, ModelLoadError,
    OutputSlabGuard, RequestCancelGuard, StagingLease, VisionMode, WarpEngine, WarpError,
    WarpFormatFile, WarpModelConfig, WarpPipeline, WarpRequest, sys,
};
use warp_media_audio::{
    AudioOutputKind, AudioProfile, DEFAULT_MAX_SAMPLES_16K, MAX_CHAT_SAMPLES_16K,
    PCM16K_SAMPLES_PER_TOKEN, ProcessedAudio, TARGET_SAMPLE_RATE,
};
use warp_media_image::{AlphaPolicy, ImageProfile, ProcessedImage, ResizePolicy};
use warp_media_pool::MediaPool;
use warp_security::ApiError;
use warp_tokenizer::gemma4::{
    ChatMessage, CompiledGrammar, Gemma4GrammarCompiler, Gemma4Template, Gemma4Tokenizer,
    MediaTokenSpan, RenderOptions, RenderedPrompt, ResponseFormat, ToolChoice, ToolDefinition,
    prompt_tokens_open_thought,
};
use warp_tokenizer::qwen35::{DEFAULT_MAX_LENGTH, DeciderEncoder};
use warp_tokenizer::{TokenizerError, TokenizerPool};

use crate::config::ServerRuntimeConfig;
use crate::metrics::ServerMetrics;

const MODELS_QUERY_CAPACITY: u32 = 16;
const DEFAULT_HIDDEN_SIZE: u32 = 2816;
const WARP_ARCH_GEMMA4_UNIFIED: u32 = 1;
const WARP_ARCH_GEMMA4: u32 = 2;
const WARP_ARCH_QWEN3_5: u32 = 3;

#[derive(Debug, Clone)]
pub struct ModelLoadSpec {
    pub path: PathBuf,
    pub model_id_override: Option<String>,
    pub max_batch: u32,
    pub max_context_tokens: u32,
    pub flags: u32,
    pub speculative: sys::warp_speculative_mode_t,
    pub moe_vram_budget_bytes: u64,
    pub vision_mode: VisionMode,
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
}

#[derive(Debug, Clone)]
pub struct PrepareInput {
    pub messages: Vec<ChatMessage>,
    pub tools: Option<Vec<ToolDefinition>>,
    pub tool_choice: Option<ToolChoice>,
    pub parallel_tool_calls: bool,
    pub response_format: Option<ResponseFormat>,
    pub enable_thinking: bool,
    pub preserve_thinking: bool,
}

pub struct PreparedPrompt {
    pub prompt_tokens: Vec<i32>,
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
}

pub type EventTopLogprobs = EventSlab;

impl EventSlab {
    #[must_use]
    pub fn as_slice(&self, count: usize) -> &[sys::warp_top_logprob_t] {
        match self {
            Self::None | Self::ClassifyLogits(_) => &[],
            Self::Slab(slab) => slab.as_top_logprobs(count),
            Self::Owned(entries) => &entries[..count.min(entries.len())],
        }
    }

    pub fn as_classify_logits(&self) -> Result<&[f32], WarpError> {
        match self {
            Self::Slab(slab) => slab.as_classify_logits(),
            Self::ClassifyLogits(logits) => Ok(logits.as_slice()),
            Self::None | Self::Owned(_) => Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "event slab does not contain classify logits",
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
}

pub struct MockEvent {
    pub event: EventFields,
    pub top_logprobs: Vec<sys::warp_top_logprob_t>,
    pub classify_logits: Vec<f32>,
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
                    let slab = if !item.classify_logits.is_empty() {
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
    fn unregister_stream(&self, request_id: u64);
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

#[derive(Clone)]
pub enum LoadedModelKind {
    Chat(Arc<LoadedChatModel>),
    Classify(Arc<LoadedClassifyModel>),
}

impl LoadedModelKind {
    pub fn update_limits(&self, max_context_tokens: u32, max_batch: u32) {
        match self {
            Self::Chat(m) => m.update_limits(max_context_tokens, max_batch),
            Self::Classify(m) => m.update_limits(max_context_tokens, max_batch),
        }
    }

    pub fn update_vision_mode(&self, vision_mode: u32) {
        if let Self::Chat(m) = self {
            m.update_vision_mode(vision_mode);
        }
    }

    pub fn sync_from_model_info(&self, info: &sys::warp_model_info_t) {
        match self {
            Self::Chat(m) => m.sync_from_model_info(info),
            Self::Classify(m) => m.update_limits(info.max_context_tokens, info.max_batch),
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

    pub fn sync_from_model_info(&self, info: &sys::warp_model_info_t) {
        self.update_limits(info.max_context_tokens, info.max_batch);
        let vision_ok = self.vision_profile.is_some()
            && info.has_vision != 0
            && info.vision_mode != sys::WARP_VISION_MODE_DISABLED as u32;
        self.vision_enabled.store(vision_ok, Ordering::Release);
        let audio_ok = self.audio_profile.is_some() && info.has_audio != 0;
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

        let template_tools = if matches!(input.tool_choice, Some(ToolChoice::None)) {
            None
        } else {
            input.tools.as_deref()
        };

        self.template.render(
            &input.messages,
            template_tools,
            RenderOptions {
                enable_thinking: input.enable_thinking,
                preserve_thinking: input.preserve_thinking,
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

        let encoded = self.tokenizer.encode_segments_multimodal(
            &rendered.segments,
            image_soft_token_counts,
            audio_soft_token_counts,
        )?;
        let prompt_opens_thought =
            rendered.prompt_opens_thought || prompt_tokens_open_thought(&encoded.tokens);

        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let grammar = compile_request_grammar(&self.grammar_compiler, input)?;

        Ok(PreparedPrompt {
            prompt_tokens: encoded.tokens,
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
        let rendered = self.render_prompt(input, is_cancelled)?;

        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let prompt_tokens = self.tokenizer.encode_segments(&rendered.segments)?;
        let prompt_opens_thought =
            rendered.prompt_opens_thought || prompt_tokens_open_thought(&prompt_tokens);

        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let grammar = compile_request_grammar(&self.grammar_compiler, input)?;

        Ok(PreparedPrompt {
            prompt_tokens,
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

fn compile_request_grammar(
    compiler: &Gemma4GrammarCompiler,
    input: &PrepareInput,
) -> Result<CompiledGrammar, TokenizerError> {
    if let Some(format) = &input.response_format
        && !matches!(format, ResponseFormat::Text)
    {
        return compiler.compile_response_format(format, input.enable_thinking);
    }

    let tools = input.tools.as_deref().unwrap_or(&[]);
    if let Some(choice) = &input.tool_choice {
        return compiler.compile_tools(
            tools,
            choice,
            input.parallel_tool_calls,
            input.enable_thinking,
        );
    }

    if !tools.is_empty() {
        return compiler.compile_tools(
            tools,
            &ToolChoice::Auto,
            input.parallel_tool_calls,
            input.enable_thinking,
        );
    }

    Ok(CompiledGrammar {
        matcher: None,
        lazy_tool_trigger: false,
        grammar_after_thought: input.enable_thinking,
        extra_logit_biases: Vec::new(),
    })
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
        .unwrap_or(64);

    let default_top_p = gen_cfg
        .and_then(|cfg| cfg.get("top_p"))
        .and_then(serde_json::Value::as_f64)
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .unwrap_or(0.95);

    let has_vision = meta
        .get("capabilities")
        .and_then(|c| c.get("vision"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);

    let vision_profile = if has_vision {
        let vc = meta
            .get("vision_config")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| {
                WarpError::with_detail(
                    sys::WARP_ERR_FORMAT,
                    ".warp meta has capabilities.vision=true without vision_config object",
                )
            })?;
        let patch_size = read_positive_u32(vc, "vision_config", "patch_size")?;
        let pooling_kernel_size = read_positive_u32(vc, "vision_config", "pooling_kernel_size")?;
        let max_soft_tokens = read_positive_u32(vc, "vision_config", "max_soft_tokens")?;
        Some(ImageProfile {
            alpha_policy: AlphaPolicy::CompositeWhite,
            resize_policy: ResizePolicy::Gemma4AspectRatio {
                patch_size,
                pooling_kernel_size,
                max_soft_tokens,
            },
        })
    } else {
        None
    };

    let has_audio = meta
        .get("capabilities")
        .and_then(|c| c.get("audio"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);

    let audio_profile = if has_audio {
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
        Some(profile)
    } else {
        None
    };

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

fn parse_meta_hidden_size(meta: &serde_json::Value) -> Option<u32> {
    let candidates = [
        meta.get("text_config").and_then(|t| t.get("hidden_size")),
        meta.get("hf_config")
            .and_then(|h| h.get("text_config"))
            .and_then(|t| t.get("hidden_size")),
        meta.get("hf_config").and_then(|h| h.get("hidden_size")),
        meta.get("hidden_size"),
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

pub struct WarpRuntime {
    // CRITICAL DROP ORDER (Rust drops struct fields top-to-bottom):
    // 1. Stop AsyncFd reactor before destroying WarpEngine.
    reactor: EventReactor,
    // 2. Destroy WarpEngine (runs warp_engine_destroy, freeing all C++ LlgMatcher*).
    engine: Arc<WarpEngine>,
    // 3. Drop loaded models (keeping LlgTokenizerHandle / _callback_owner alive strictly last).
    models: HashMap<String, LoadedModelKind>,
}

enum PreparedModel {
    Chat(Box<LoadedChatModel>),
    Classify(Box<LoadedClassifyModel>),
}

impl PreparedModel {
    fn model_id(&self) -> &str {
        match self {
            Self::Chat(m) => &m.model_id,
            Self::Classify(m) => &m.model_id,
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
                LoadedModelKind::Chat(Arc::from(m))
            }
            Self::Classify(m) => {
                m.update_limits(load_result.max_context_tokens, load_result.max_batch);
                LoadedModelKind::Classify(Arc::from(m))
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
            Ok(PreparedModel::Chat(Box::new(chat)))
        }
        WARP_ARCH_QWEN3_5 => {
            let classify = LoadedClassifyModel::load_from_format_file(
                &spec.path,
                &format_file,
                spec.model_id_override.as_deref(),
            )?;
            Ok(PreparedModel::Classify(Box::new(classify)))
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
            model_cfg.speculative = spec.speculative;
            model_cfg.moe_vram_budget_bytes = spec.moe_vram_budget_bytes;
            model_cfg.vision_mode = spec.vision_mode;

            let load_result = engine.model_load(&model_cfg)?;
            models.insert(model_id, prepared.apply_load_result_and_wrap(&load_result));
        }

        let reactor = EventReactor::start(Arc::clone(&engine), WarpPipeline::A)?;

        let runtime = Self {
            reactor,
            engine,
            models,
        };
        runtime.refresh_model_limits()?;
        Ok(runtime)
    }

    pub async fn shutdown(&self) {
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
                model.update_vision_mode(result.vision_mode);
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
            _ => None,
        }
    }

    fn get_chat_model(&self, model_id: &str) -> Result<Arc<dyn ModelHandle>, ModelLookupError> {
        match self.models.get(model_id) {
            Some(LoadedModelKind::Chat(m)) => Ok(Arc::clone(m) as Arc<dyn ModelHandle>),
            Some(LoadedModelKind::Classify(_)) => Err(ModelLookupError::UnsupportedCapability),
            None => Err(ModelLookupError::NotFound),
        }
    }

    fn get_classify_model(
        &self,
        model_id: &str,
    ) -> Result<Arc<LoadedClassifyModel>, ModelLookupError> {
        match self.models.get(model_id) {
            Some(LoadedModelKind::Classify(m)) => Ok(Arc::clone(m)),
            Some(LoadedModelKind::Chat(_)) => Err(ModelLookupError::UnsupportedCapability),
            None => Err(ModelLookupError::NotFound),
        }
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

    fn unregister_stream(&self, request_id: u64) {
        self.reactor.unregister(request_id);
    }

    fn cancel(&self, request_id: u64) {
        let _ = self.engine.cancel(request_id);
    }

    fn answer_now(&self, request_id: u64) -> Result<(), ApiError> {
        self.engine.answer_now(request_id).map_err(map_warp_error)
    }

    fn shutdown_blocking(&self) {
        self.reactor.shutdown_blocking();
    }
}

pub struct AppState {
    pub backend: Arc<dyn InferenceBackend>,
    runtime: Option<Arc<WarpRuntime>>,
    pub prober: sys::warp_prober_result_t,
    pub tokenizer_pool: Arc<TokenizerPool>,
    pub media_pool: Arc<MediaPool>,
    pub admission: Arc<Semaphore>,
    admission_capacity: AtomicUsize,
    pub active_requests: Arc<RwLock<HashMap<String, u64>>>,
    pub next_request_id: AtomicU64,
    pub metrics: Arc<ServerMetrics>,
    pub config: ServerRuntimeConfig,
    pub started_at_unix: u64,
}

impl AppState {
    pub fn from_runtime(
        runtime: Arc<WarpRuntime>,
        prober: sys::warp_prober_result_t,
        config: ServerRuntimeConfig,
    ) -> Result<Self, TokenizerError> {
        let tokenizer_pool = Arc::new(TokenizerPool::new(config.tokenizer_pool_config())?);
        let media_pool = Arc::new(MediaPool::with_defaults().map_err(|err| {
            TokenizerError::Tokenize(format!("failed to initialize media worker pool: {err}"))
        })?);
        let backend: Arc<dyn InferenceBackend> = Arc::clone(&runtime) as Arc<dyn InferenceBackend>;
        let initial_concurrency = config.max_concurrency.max(1);
        Ok(Self {
            backend,
            runtime: Some(runtime),
            prober,
            tokenizer_pool,
            media_pool,
            admission: Arc::new(Semaphore::new(initial_concurrency)),
            admission_capacity: AtomicUsize::new(initial_concurrency),
            active_requests: Arc::new(RwLock::new(HashMap::new())),
            next_request_id: AtomicU64::new(1),
            metrics: Arc::new(ServerMetrics::new()),
            config,
            started_at_unix: unix_timestamp_secs(),
        })
    }

    pub fn from_backend_for_test(
        backend: Arc<dyn InferenceBackend>,
        config: ServerRuntimeConfig,
    ) -> Result<Self, TokenizerError> {
        let tokenizer_pool = Arc::new(TokenizerPool::new(config.tokenizer_pool_config())?);
        let media_pool = Arc::new(MediaPool::with_defaults().map_err(|err| {
            TokenizerError::Tokenize(format!("failed to initialize media worker pool: {err}"))
        })?);
        let initial_concurrency = config.max_concurrency.max(1);
        Ok(Self {
            backend,
            runtime: None,
            prober: sys::warp_prober_result_t::default(),
            tokenizer_pool,
            media_pool,
            admission: Arc::new(Semaphore::new(initial_concurrency)),
            admission_capacity: AtomicUsize::new(initial_concurrency),
            active_requests: Arc::new(RwLock::new(HashMap::new())),
            next_request_id: AtomicU64::new(1),
            metrics: Arc::new(ServerMetrics::new()),
            config,
            started_at_unix: unix_timestamp_secs(),
        })
    }

    #[must_use]
    pub fn runtime(&self) -> Option<&Arc<WarpRuntime>> {
        self.runtime.as_ref()
    }

    #[must_use]
    pub fn admission_capacity(&self) -> usize {
        self.admission_capacity.load(Ordering::Acquire)
    }

    /// Grows `admission` permits monotonically when the sum of VRAM-active models'
    /// live `max_batch` exceeds `admission_capacity`. Shrinking below
    /// `admission_capacity` is enforced synchronously by C++ `warp_submit()`
    /// (`WARP_REFUSED_CAPACITY` -> HTTP 503).
    pub fn sync_admission_capacity(&self) {
        let Ok(models) = self.backend.models_query() else {
            return;
        };
        let required = models
            .iter()
            .filter(|m| m.residency == sys::WARP_RESIDENCY_VRAM_ACTIVE as u32)
            .fold(0usize, |acc, m| acc.saturating_add(m.max_batch as usize))
            .max(1);

        let mut cur = self.admission_capacity.load(Ordering::Acquire);
        while required > cur {
            match self.admission_capacity.compare_exchange_weak(
                cur,
                required,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.admission.add_permits(required - cur);
                    break;
                }
                Err(observed) => cur = observed,
            }
        }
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
