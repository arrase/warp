use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::sync::{Semaphore, mpsc};
use warp_ffi::{
    EventItem, EventReactor, LlgMatcherGuard, OutputSlabGuard, RequestCancelGuard, WarpEngine,
    WarpError, WarpFormatFile, WarpModelConfig, WarpPipeline, WarpRequest, sys,
};
use warp_security::ApiError;
use warp_tokenizer::gemma4::{
    ChatMessage, CompiledGrammar, Gemma4GrammarCompiler, Gemma4Template, Gemma4Tokenizer,
    RenderOptions, ResponseFormat, ToolChoice, ToolDefinition, prompt_tokens_open_thought,
};
use warp_tokenizer::{TokenizerError, TokenizerPool};

use crate::config::ServerRuntimeConfig;
use crate::metrics::ServerMetrics;

const MODELS_QUERY_CAPACITY: u32 = 16;

#[derive(Debug, Clone)]
pub struct ModelLoadSpec {
    pub path: PathBuf,
    pub model_id_override: Option<String>,
    pub max_batch: u32,
    pub max_context_tokens: u32,
    pub flags: u32,
}

#[derive(Debug, Clone)]
pub struct ModelQueryEntry {
    pub model_id: String,
    pub residency: u32,
    pub max_batch: u32,
    pub max_context_tokens: u32,
    pub in_flight_requests: u32,
    pub vram_weights_bytes: u64,
    pub vram_kv_bytes: u64,
    pub pinned_ram_bytes: u64,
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
    pub grammar: CompiledGrammar,
}

pub struct SubmitParams {
    pub request_id: u64,
    pub model_id: String,
    pub prompt_tokens: Vec<i32>,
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

pub enum EventTopLogprobs {
    None,
    Slab(OutputSlabGuard),
    Owned(Vec<sys::warp_top_logprob_t>),
}

impl EventTopLogprobs {
    #[must_use]
    pub fn as_slice(&self, count: usize) -> &[sys::warp_top_logprob_t] {
        match self {
            Self::None => &[],
            Self::Slab(slab) => slab.as_top_logprobs(count),
            Self::Owned(entries) => &entries[..count.min(entries.len())],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EventFields {
    pub token_id: i32,
    pub logprob: f32,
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
    pub top_logprobs: EventTopLogprobs,
}

pub struct MockEvent {
    pub event: EventFields,
    pub top_logprobs: Vec<sys::warp_top_logprob_t>,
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
                    top_logprobs: item
                        .slab
                        .map_or(EventTopLogprobs::None, EventTopLogprobs::Slab),
                })
            }),
            Self::Mock(rx) => rx.poll_recv(cx).map(|opt| {
                opt.map(|item| ReceivedEvent {
                    event: item.event,
                    top_logprobs: if item.top_logprobs.is_empty() {
                        EventTopLogprobs::None
                    } else {
                        EventTopLogprobs::Owned(item.top_logprobs)
                    },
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
    fn prepare_request(
        &self,
        input: &PrepareInput,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedPrompt, TokenizerError>;
    fn token_bytes(&self, token_id: i32) -> &[u8];
    fn is_special_token(&self, token_id: i32) -> bool;
}

pub trait InferenceBackend: Send + Sync + 'static {
    fn get_model(&self, model_id: &str) -> Option<Arc<dyn ModelHandle>>;
    fn models_query(&self) -> Result<Vec<ModelQueryEntry>, ApiError>;
    fn engine_metrics(&self) -> Result<sys::warp_engine_metrics_t, ApiError>;
    fn register_and_submit(
        &self,
        params: SubmitParams,
    ) -> Result<(EventStreamRx, CancelHandle), ApiError>;
    fn unregister_stream(&self, request_id: u64);
    fn cancel(&self, request_id: u64);
    fn answer_now(&self, request_id: u64) -> Result<(), ApiError>;
    fn shutdown_blocking(&self) {}
}

pub struct LoadedModel {
    pub model_id: String,
    pub max_context_tokens: u32,
    pub max_batch: u32,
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
    default_temperature: f32,
    default_top_k: i32,
    default_top_p: f32,
}

impl LoadedModel {
    pub fn load_metadata_and_tokenizer(
        path: &Path,
        model_id_override: Option<&str>,
    ) -> Result<Self, WarpError> {
        let format_file = WarpFormatFile::open(path)?;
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

        Ok(Self {
            model_id: parsed.model_id,
            max_context_tokens: 32768,
            max_batch: 4,
            default_temperature: parsed.default_temperature,
            default_top_k: parsed.default_top_k,
            default_top_p: parsed.default_top_p,
            grammar_compiler,
            template,
            tokenizer,
        })
    }
}

impl ModelHandle for LoadedModel {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn max_context_tokens(&self) -> u32 {
        self.max_context_tokens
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

    fn prepare_request(
        &self,
        input: &PrepareInput,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedPrompt, TokenizerError> {
        if is_cancelled() {
            return Err(TokenizerError::Cancelled);
        }

        let template_tools = if matches!(input.tool_choice, Some(ToolChoice::None)) {
            None
        } else {
            input.tools.as_deref()
        };

        let rendered = self.template.render(
            &input.messages,
            template_tools,
            RenderOptions {
                enable_thinking: input.enable_thinking,
                preserve_thinking: input.preserve_thinking,
            },
        )?;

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

    Ok(ParsedWarpMeta {
        model_id,
        chat_template,
        default_temperature,
        default_top_k,
        default_top_p,
    })
}

pub struct WarpRuntime {
    // CRITICAL DROP ORDER (Rust drops struct fields top-to-bottom):
    // 1. Stop AsyncFd reactor before destroying WarpEngine.
    reactor: EventReactor,
    // 2. Destroy WarpEngine (runs warp_engine_destroy, freeing all C++ LlgMatcher*).
    engine: Arc<WarpEngine>,
    // 3. Drop LoadedModels (keeping LlgTokenizerHandle / _callback_owner alive strictly last).
    models: HashMap<String, Arc<LoadedModel>>,
}

impl WarpRuntime {
    pub fn start(
        engine: Arc<WarpEngine>,
        model_specs: &[ModelLoadSpec],
    ) -> Result<Self, WarpError> {
        let mut models = HashMap::with_capacity(model_specs.len());

        for spec in model_specs {
            let mut loaded = LoadedModel::load_metadata_and_tokenizer(
                &spec.path,
                spec.model_id_override.as_deref(),
            )?;

            let mut model_cfg = WarpModelConfig::new(loaded.model_id.clone(), spec.path.clone());
            model_cfg.flags = spec.flags;
            model_cfg.max_batch = spec.max_batch;
            model_cfg.max_context_tokens = spec.max_context_tokens;

            let load_result = engine.model_load(&model_cfg)?;
            loaded.max_context_tokens = load_result.max_context_tokens;
            loaded.max_batch = load_result.max_batch;

            models.insert(loaded.model_id.clone(), Arc::new(loaded));
        }

        let reactor = EventReactor::start(Arc::clone(&engine), WarpPipeline::A)?;

        Ok(Self {
            reactor,
            engine,
            models,
        })
    }

    pub async fn shutdown(&self) {
        self.reactor.shutdown().await;
    }

    #[must_use]
    pub fn engine(&self) -> &Arc<WarpEngine> {
        &self.engine
    }
}

impl InferenceBackend for WarpRuntime {
    fn get_model(&self, model_id: &str) -> Option<Arc<dyn ModelHandle>> {
        self.models
            .get(model_id)
            .map(|m| Arc::clone(m) as Arc<dyn ModelHandle>)
    }

    fn models_query(&self) -> Result<Vec<ModelQueryEntry>, ApiError> {
        let raw_models = self
            .engine
            .models_query(MODELS_QUERY_CAPACITY)
            .map_err(map_warp_error)?;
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
                pinned_ram_bytes: info.pinned_ram_bytes,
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
        let byte_len = (params.prompt_tokens.len() as u64)
            .checked_mul(std::mem::size_of::<i32>() as u64)
            .ok_or_else(|| ApiError::bad_request("prompt token byte size overflow"))?;
        let mut staging_lease = self
            .engine
            .staging_acquire(byte_len)
            .map_err(map_warp_error)?;
        staging_lease
            .write_i32_slice(&params.prompt_tokens)
            .map_err(map_warp_error)?;

        // Pass empty slice so WarpEngine::submit uses the pinned lease pointer directly
        // (zero-copy staged prompt handoff).
        let mut raw_req = WarpRequest::generate(params.request_id, &params.model_id, &[]);
        raw_req.logit_biases = &params.logit_biases;
        raw_req.seed = params.seed;
        raw_req.max_new_tokens = params.max_new_tokens;
        raw_req.flags = params.flags;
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
    pub admission: Arc<Semaphore>,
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
        let backend: Arc<dyn InferenceBackend> = Arc::clone(&runtime) as Arc<dyn InferenceBackend>;
        Ok(Self {
            backend,
            runtime: Some(runtime),
            prober,
            tokenizer_pool,
            admission: Arc::new(Semaphore::new(config.max_concurrency.max(1))),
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
        Ok(Self {
            backend,
            runtime: None,
            prober: sys::warp_prober_result_t::default(),
            tokenizer_pool,
            admission: Arc::new(Semaphore::new(config.max_concurrency.max(1))),
            active_requests: Arc::new(RwLock::new(HashMap::new())),
            next_request_id: AtomicU64::new(1),
            metrics: Arc::new(ServerMetrics::new()),
            config,
            started_at_unix: unix_timestamp_secs(),
        })
    }

    pub fn allocate_request_id(&self) -> (u64, String) {
        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        (id, format!("chatcmpl-{id:016x}"))
    }

    pub async fn shutdown(&self) {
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
        sys::WARP_REFUSED_CAPACITY => ApiError::capacity_exceeded(err.message()),
        sys::WARP_ERR_NOT_FOUND => ApiError::not_found(err.message()),
        sys::WARP_ERR_INVALID_ARG | sys::WARP_ERR_GRAMMAR => ApiError::bad_request(err.message()),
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
