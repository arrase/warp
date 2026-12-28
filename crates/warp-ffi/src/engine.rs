use std::any::Any;
use std::collections::HashMap;
use std::ffi::{CString, c_int, c_void};
use std::mem::{align_of, size_of};
use std::num::NonZeroU64;
use std::ops::Range;
use std::os::fd::RawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::{WarpError, check_status};
use crate::llg::LlgMatcherGuard;
use crate::sys;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WarpPipeline {
    A,
    B,
}

impl WarpPipeline {
    pub const fn to_raw(self) -> sys::warp_pipeline_t {
        match self {
            Self::A => sys::WARP_PIPELINE_A,
            Self::B => sys::WARP_PIPELINE_B,
        }
    }

    pub(crate) const fn index(self) -> usize {
        match self {
            Self::A => 0,
            Self::B => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum VisionMode {
    #[default]
    Auto,
    Vram,
    EncoderRegion,
    Disabled,
}

impl VisionMode {
    pub const fn to_raw(self) -> sys::warp_vision_mode_t {
        match self {
            Self::Auto => sys::WARP_VISION_MODE_AUTO,
            Self::Vram => sys::WARP_VISION_MODE_VRAM,
            Self::EncoderRegion => sys::WARP_VISION_MODE_ENCODER_REGION,
            Self::Disabled => sys::WARP_VISION_MODE_DISABLED,
        }
    }

    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Auto),
            1 => Some(Self::Vram),
            2 => Some(Self::EncoderRegion),
            3 => Some(Self::Disabled),
            _ => None,
        }
    }
}

impl From<VisionMode> for sys::warp_vision_mode_t {
    fn from(mode: VisionMode) -> Self {
        mode.to_raw()
    }
}

impl From<sys::warp_vision_mode_t> for VisionMode {
    fn from(raw: sys::warp_vision_mode_t) -> Self {
        match raw {
            sys::WARP_VISION_MODE_AUTO => Self::Auto,
            sys::WARP_VISION_MODE_VRAM => Self::Vram,
            sys::WARP_VISION_MODE_ENCODER_REGION => Self::EncoderRegion,
            sys::WARP_VISION_MODE_DISABLED => Self::Disabled,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum AudioMode {
    #[default]
    Auto,
    Vram,
    EncoderRegion,
    Disabled,
}

impl AudioMode {
    pub const fn to_raw(self) -> sys::warp_audio_mode_t {
        match self {
            Self::Auto => sys::WARP_AUDIO_MODE_AUTO,
            Self::Vram => sys::WARP_AUDIO_MODE_VRAM,
            Self::EncoderRegion => sys::WARP_AUDIO_MODE_ENCODER_REGION,
            Self::Disabled => sys::WARP_AUDIO_MODE_DISABLED,
        }
    }

    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Auto),
            1 => Some(Self::Vram),
            2 => Some(Self::EncoderRegion),
            3 => Some(Self::Disabled),
            _ => None,
        }
    }
}

impl From<AudioMode> for sys::warp_audio_mode_t {
    fn from(mode: AudioMode) -> Self {
        mode.to_raw()
    }
}

impl From<sys::warp_audio_mode_t> for AudioMode {
    fn from(raw: sys::warp_audio_mode_t) -> Self {
        match raw {
            sys::WARP_AUDIO_MODE_AUTO => Self::Auto,
            sys::WARP_AUDIO_MODE_VRAM => Self::Vram,
            sys::WARP_AUDIO_MODE_ENCODER_REGION => Self::EncoderRegion,
            sys::WARP_AUDIO_MODE_DISABLED => Self::Disabled,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MediaKind {
    ImageRgb8,
    AudioPcm16k,
    AudioMel128,
}

impl MediaKind {
    pub const fn to_raw(self) -> sys::warp_media_kind_t {
        match self {
            Self::ImageRgb8 => sys::WARP_MEDIA_IMAGE_RGB8,
            Self::AudioPcm16k => sys::WARP_MEDIA_AUDIO_PCM16K,
            Self::AudioMel128 => sys::WARP_MEDIA_AUDIO_MEL128,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaItemWriteSpec {
    pub kind: MediaKind,
    pub token_offset: u32,
    pub token_count: u32,
    pub dim0: u32,
    pub dim1: u32,
    pub dim2: u32,
    pub byte_length: u64,
    pub content_hash: [u8; 16],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultimodalPayloadLayout {
    pub tokens_byte_offset: usize,
    pub items_byte_offset: usize,
    pub item_byte_offsets: Vec<usize>,
    pub total_payload_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedPayloadLayout {
    pub tokens_byte_offset: usize,
    pub seq_offsets_byte_offset: usize,
    pub items_byte_offset: usize,
    pub item_seq_indices_byte_offset: usize,
    pub item_byte_offsets: Vec<usize>,
    pub total_payload_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbedMediaItemWriteSpec {
    pub seq_index: u32,
    pub spec: MediaItemWriteSpec,
}

const MULTIMODAL_ITEM_ALIGN: usize = 64;

fn build_media_item_desc(
    spec: &MediaItemWriteSpec,
    byte_offset: usize,
) -> sys::warp_media_item_desc_t {
    let content_hash_lo = u64::from_le_bytes(
        spec.content_hash[0..8]
            .try_into()
            .expect("8-byte content_hash_lo"),
    );
    let content_hash_hi = u64::from_le_bytes(
        spec.content_hash[8..16]
            .try_into()
            .expect("8-byte content_hash_hi"),
    );
    sys::warp_media_item_desc_t {
        kind: spec.kind.to_raw() as u32,
        token_offset: spec.token_offset,
        token_count: spec.token_count,
        dim0: spec.dim0,
        dim1: spec.dim1,
        dim2: spec.dim2,
        byte_offset: byte_offset as u64,
        byte_length: spec.byte_length,
        content_hash_lo,
        content_hash_hi,
    }
}

fn align_up_checked(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

fn validate_media_item_dims(spec: &MediaItemWriteSpec) -> Result<(), WarpError> {
    match spec.kind {
        MediaKind::ImageRgb8 => {
            if spec.dim0 == 0 || spec.dim1 == 0 || spec.dim2 != 3 {
                return Err(WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    "IMAGE_RGB8 requires dim0 > 0, dim1 > 0, and dim2 == 3",
                ));
            }
        }
        MediaKind::AudioPcm16k => {
            if spec.dim0 == 0 || spec.dim1 != 1 || spec.dim2 != 4 {
                return Err(WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    "AUDIO_PCM16K requires dim0 > 0, dim1 == 1, and dim2 == 4",
                ));
            }
        }
        MediaKind::AudioMel128 => {
            if spec.dim0 == 0 || spec.dim1 != 128 || spec.dim2 != 4 {
                return Err(WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    "AUDIO_MEL128 requires dim0 > 0, dim1 == 128, and dim2 == 4",
                ));
            }
        }
    }
    let expected_bytes = u64::from(spec.dim0)
        .checked_mul(u64::from(spec.dim1))
        .and_then(|v| v.checked_mul(u64::from(spec.dim2)))
        .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;
    if spec.byte_length != expected_bytes {
        return Err(WarpError::with_detail(
            sys::WARP_ERR_INVALID_ARG,
            "media item byte_length must equal dim0 * dim1 * dim2",
        ));
    }
    Ok(())
}

pub fn prober_run(
    device_index: i32,
    desktop_reserve_bytes: u64,
    skip_benchmarks: bool,
) -> Result<sys::warp_prober_result_t, WarpError> {
    let opts = sys::warp_prober_options_t {
        device_index,
        desktop_reserve_bytes,
        flags: if skip_benchmarks {
            sys::WARP_PROBER_FLAG_SKIP_BENCHMARKS
        } else {
            sys::WARP_PROBER_FLAG_NONE
        },
        ..Default::default()
    };
    let mut out = sys::warp_prober_result_t::default();
    // SAFETY: `opts` and `out` are valid initialized C-ABI structs with matching `struct_size`.
    let status = unsafe { sys::warp_prober_run(&opts, &mut out) };
    check_status(status)?;
    Ok(out)
}

#[derive(Debug, Clone, Default)]
pub struct WarpEngineOptions {
    pub device_index: i32,
    pub flags: u32,
    pub spsc_ring_capacity: u32,
    pub staging_pool_bytes: u64,
    pub desktop_reserve_bytes: u64,
    pub preprobed_result: Option<sys::warp_prober_result_t>,
}

#[derive(Debug, Clone)]
pub struct WarpModelConfig {
    pub model_id: String,
    pub model_path: Option<PathBuf>,
    pub flags: u32,
    pub max_batch: u32,
    pub max_context_tokens: u32,
    pub max_chunk_tokens: u32,
    pub eval_lm_head_micro_batch: u32,
    pub target_residency: sys::warp_target_residency_t,
    pub kv_codec: sys::warp_kv_codec_t,
    pub speculative: sys::warp_speculative_mode_t,
    pub priority: sys::warp_model_priority_t,
    pub moe_vram_budget_bytes: u64,
    pub vision_mode: VisionMode,
    pub audio_mode: AudioMode,
}

impl Default for WarpModelConfig {
    fn default() -> Self {
        Self {
            model_id: String::new(),
            model_path: None,
            flags: sys::WARP_MODEL_FLAG_NONE,
            max_batch: 0,
            max_context_tokens: 0,
            max_chunk_tokens: 0,
            eval_lm_head_micro_batch: 0,
            target_residency: sys::WARP_TARGET_RESIDENCY_AUTO,
            kv_codec: sys::WARP_KV_CODEC_AUTO,
            speculative: sys::WARP_SPECULATIVE_AUTO,
            priority: sys::WARP_MODEL_PRIORITY_AUTO,
            moe_vram_budget_bytes: 0,
            vision_mode: VisionMode::Auto,
            audio_mode: AudioMode::Auto,
        }
    }
}

impl WarpModelConfig {
    pub fn new(model_id: impl Into<String>, model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_id: model_id.into(),
            model_path: Some(model_path.into()),
            ..Self::default()
        }
    }

    pub fn reconfigure(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            ..Self::default()
        }
    }
}

pub(crate) struct PreparedModelConfig {
    model_id: CString,
    model_path: Option<CString>,
    flags: u32,
    max_batch: u32,
    max_context_tokens: u32,
    max_chunk_tokens: u32,
    eval_lm_head_micro_batch: u32,
    target_residency: u32,
    kv_codec: u32,
    speculative: u32,
    priority: u32,
    moe_vram_budget_bytes: u64,
    vision_mode: u32,
    audio_mode: u32,
}

impl PreparedModelConfig {
    pub(crate) fn new(cfg: &WarpModelConfig) -> Result<Self, WarpError> {
        let model_id = CString::new(cfg.model_id.as_str()).map_err(|_| {
            WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "model_id contains NUL")
        })?;
        let model_path = match &cfg.model_path {
            Some(path) => Some(CString::new(path.as_os_str().as_bytes()).map_err(|_| {
                WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "model_path contains NUL")
            })?),
            None => None,
        };
        Ok(Self {
            model_id,
            model_path,
            flags: cfg.flags,
            max_batch: cfg.max_batch,
            max_context_tokens: cfg.max_context_tokens,
            max_chunk_tokens: cfg.max_chunk_tokens,
            eval_lm_head_micro_batch: cfg.eval_lm_head_micro_batch,
            target_residency: cfg.target_residency as u32,
            kv_codec: cfg.kv_codec as u32,
            speculative: cfg.speculative as u32,
            priority: cfg.priority as u32,
            moe_vram_budget_bytes: cfg.moe_vram_budget_bytes,
            vision_mode: cfg.vision_mode.to_raw() as u32,
            audio_mode: cfg.audio_mode.to_raw() as u32,
        })
    }

    pub(crate) fn to_raw(&self) -> sys::warp_model_config_t {
        sys::warp_model_config_t {
            flags: self.flags,
            model_id: self.model_id.as_ptr(),
            model_path: self.model_path.as_ref().map_or(ptr::null(), |p| p.as_ptr()),
            max_batch: self.max_batch,
            max_context_tokens: self.max_context_tokens,
            max_chunk_tokens: self.max_chunk_tokens,
            eval_lm_head_micro_batch: self.eval_lm_head_micro_batch,
            target_residency: self.target_residency,
            kv_codec: self.kv_codec,
            speculative: self.speculative,
            priority: self.priority,
            moe_vram_budget_bytes: self.moe_vram_budget_bytes,
            vision_mode: self.vision_mode,
            audio_mode: self.audio_mode,
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, thiserror::Error)]
#[error("{error}")]
pub struct ModelLoadError {
    #[source]
    pub error: WarpError,
    pub result: sys::warp_model_load_result_t,
}

impl From<ModelLoadError> for WarpError {
    fn from(value: ModelLoadError) -> Self {
        value.error
    }
}

#[derive(Debug, Clone)]
pub struct WarpRequest<'a> {
    pub task_kind: sys::warp_task_kind_t,
    pub request_id: u64,
    pub model_id: &'a str,
    pub prompt_tokens: &'a [i32],
    pub prompt_token_count: u32,
    pub logit_biases: &'a [sys::warp_logit_bias_t],
    pub seed: u64,
    pub max_new_tokens: u32,
    pub priority: sys::warp_priority_t,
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
    pub score_chunk_size: u32,
    pub score_lm_head_micro_batch: u32,
    pub embed_dimensions: u32,
}

impl<'a> WarpRequest<'a> {
    pub fn generate(request_id: u64, model_id: &'a str, prompt_tokens: &'a [i32]) -> Self {
        Self {
            task_kind: sys::WARP_TASK_GENERATE,
            request_id,
            model_id,
            prompt_tokens,
            prompt_token_count: u32::try_from(prompt_tokens.len()).unwrap_or(0),
            logit_biases: &[],
            seed: 0,
            max_new_tokens: 0,
            priority: sys::WARP_PRIORITY_P2,
            flags: sys::WARP_REQ_FLAG_NONE,
            top_logprobs: 0,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            reasoning_effort: sys::WARP_REASONING_EFFORT_NONE,
            reasoning_budget_tokens: 0,
            answer_room: 0,
            soft_stop_tokens: 0,
            thinking_loop_tokens: 0,
            score_chunk_size: 0,
            score_lm_head_micro_batch: 0,
            embed_dimensions: 0,
        }
    }

    pub fn generate_multimodal(request_id: u64, model_id: &'a str) -> Self {
        let mut req = Self::generate(request_id, model_id, &[]);
        req.flags = sys::WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
        req
    }

    pub fn classify(request_id: u64, model_id: &'a str, total_tokens: u32) -> Self {
        Self {
            task_kind: sys::WARP_TASK_CLASSIFY,
            request_id,
            model_id,
            prompt_tokens: &[],
            prompt_token_count: total_tokens,
            logit_biases: &[],
            seed: 0,
            max_new_tokens: 0,
            priority: sys::WARP_PRIORITY_P0_SYSTEM1,
            flags: sys::WARP_REQ_FLAG_NONE,
            top_logprobs: 0,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            reasoning_effort: sys::WARP_REASONING_EFFORT_NONE,
            reasoning_budget_tokens: 0,
            answer_room: 0,
            soft_stop_tokens: 0,
            thinking_loop_tokens: 0,
            score_chunk_size: 0,
            score_lm_head_micro_batch: 0,
            embed_dimensions: 0,
        }
    }

    pub fn embed(request_id: u64, model_id: &'a str, dimensions: u32) -> Self {
        Self {
            task_kind: sys::WARP_TASK_EMBED,
            request_id,
            model_id,
            prompt_tokens: &[],
            prompt_token_count: 0,
            logit_biases: &[],
            seed: 0,
            max_new_tokens: 0,
            priority: sys::WARP_PRIORITY_P0_ULTRA,
            flags: sys::WARP_REQ_FLAG_NONE,
            top_logprobs: 0,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            reasoning_effort: sys::WARP_REASONING_EFFORT_NONE,
            reasoning_budget_tokens: 0,
            answer_room: 0,
            soft_stop_tokens: 0,
            thinking_loop_tokens: 0,
            score_chunk_size: 0,
            score_lm_head_micro_batch: 0,
            embed_dimensions: dimensions,
        }
    }
}

#[derive(thiserror::Error)]
#[error("{error}")]
pub struct SubmitError {
    #[source]
    pub error: WarpError,
    pub staging_lease: Option<StagingLease>,
    pub grammar_matcher: Option<LlgMatcherGuard>,
}

impl std::fmt::Debug for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubmitError")
            .field("error", &self.error)
            .field("has_staging_lease", &self.staging_lease.is_some())
            .field("has_grammar_matcher", &self.grammar_matcher.is_some())
            .finish()
    }
}

impl From<SubmitError> for WarpError {
    fn from(value: SubmitError) -> Self {
        value.error
    }
}

pub struct WarpEngine {
    raw: NonNull<sys::warp_engine_t>,
    consumer_claimed: [AtomicBool; 2],
    // Dropped strictly AFTER `WarpEngine::drop` finishes `warp_engine_destroy`,
    // guaranteeing tokenizer callback owners outlive every C++ `LlgMatcher*`.
    callback_owners: Mutex<HashMap<usize, Arc<dyn Any + Send + Sync>>>,
}

// SAFETY: `warp_engine_t` synchronizes control, submission, pool, and metrics operations internally;
// `drain_events` is `unsafe` and single-consumer per pipeline (enforced by `consumer_claimed` in
// `EventReactor`); `warp_engine_destroy` runs only when the final `Arc<WarpEngine>` drops.
unsafe impl Send for WarpEngine {}
unsafe impl Sync for WarpEngine {}

impl WarpEngine {
    pub fn create(opts: &WarpEngineOptions) -> Result<Arc<Self>, WarpError> {
        let _ = crate::llg::llg_anchor_count();
        let preprobed_ptr = opts
            .preprobed_result
            .as_ref()
            .map_or(ptr::null(), ptr::from_ref);
        let raw_opts = sys::warp_engine_options_t {
            device_index: opts.device_index,
            flags: opts.flags,
            spsc_ring_capacity: opts.spsc_ring_capacity,
            staging_pool_bytes: opts.staging_pool_bytes,
            desktop_reserve_bytes: opts.desktop_reserve_bytes,
            preprobed_result: preprobed_ptr,
            ..Default::default()
        };
        let mut raw = ptr::null_mut();
        // SAFETY: `raw_opts` and optional `preprobed_result` stay alive through `warp_engine_create`.
        let status = unsafe { sys::warp_engine_create(&raw_opts, &mut raw) };
        check_status(status)?;
        let raw =
            NonNull::new(raw).ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INTERNAL))?;
        Ok(Arc::new(Self {
            raw,
            consumer_claimed: [AtomicBool::new(false), AtomicBool::new(false)],
            callback_owners: Mutex::new(HashMap::new()),
        }))
    }

    pub(crate) fn pin_callback_owner(&self, owner: Arc<dyn Any + Send + Sync>) {
        let key = Arc::as_ptr(&owner).cast::<()>() as usize;
        self.callback_owners
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(key)
            .or_insert(owner);
    }

    pub(crate) fn try_claim_consumer(&self, pipeline: WarpPipeline) -> bool {
        self.consumer_claimed[pipeline.index()]
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    pub(crate) fn release_consumer(&self, pipeline: WarpPipeline) {
        self.consumer_claimed[pipeline.index()].store(false, Ordering::Release);
    }

    pub fn as_ptr(&self) -> *mut sys::warp_engine_t {
        self.raw.as_ptr()
    }

    pub fn event_fd(&self, pipeline: WarpPipeline) -> Result<RawFd, WarpError> {
        let mut fd: c_int = -1;
        // SAFETY: `self.raw` is a live engine handle and `fd` is a valid out-pointer.
        let status =
            unsafe { sys::warp_engine_event_fd(self.raw.as_ptr(), pipeline.to_raw(), &mut fd) };
        check_status(status)?;
        Ok(fd)
    }

    #[allow(clippy::result_large_err)]
    pub fn model_load(
        &self,
        cfg: &WarpModelConfig,
    ) -> Result<sys::warp_model_load_result_t, ModelLoadError> {
        let mut result = sys::warp_model_load_result_t::default();
        let prepared =
            PreparedModelConfig::new(cfg).map_err(|error| ModelLoadError { error, result })?;
        let raw_cfg = prepared.to_raw();
        // SAFETY: `prepared`, `raw_cfg`, and `result` outlive the FFI call.
        let status = unsafe { sys::warp_model_load(self.raw.as_ptr(), &raw_cfg, &mut result) };
        if status == sys::WARP_OK {
            Ok(result)
        } else {
            Err(ModelLoadError {
                error: WarpError::from_status(status),
                result,
            })
        }
    }

    pub fn model_set_residency(
        &self,
        model_id: &str,
        residency: sys::warp_residency_t,
    ) -> Result<(), WarpError> {
        let c_id = CString::new(model_id).map_err(|_| {
            WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "model_id contains NUL")
        })?;
        // SAFETY: `self.raw` is live and `c_id` is NUL-terminated.
        let status =
            unsafe { sys::warp_model_set_residency(self.raw.as_ptr(), c_id.as_ptr(), residency) };
        check_status(status)
    }

    pub fn models_query(&self, capacity: u32) -> Result<Vec<sys::warp_model_info_t>, WarpError> {
        let mut out = vec![sys::warp_model_info_t::default(); capacity as usize];
        let mut count = 0u32;
        let ptr = if capacity == 0 {
            ptr::null_mut()
        } else {
            out.as_mut_ptr()
        };
        // SAFETY: `out` has `capacity` initialized `warp_model_info_t` entries with `struct_size` set.
        let status =
            unsafe { sys::warp_models_query(self.raw.as_ptr(), ptr, capacity, &mut count) };
        check_status(status)?;
        out.truncate((count as usize).min(out.len()));
        Ok(out)
    }

    pub fn staging_acquire(self: &Arc<Self>, size_bytes: u64) -> Result<StagingLease, WarpError> {
        let mut raw_lease = sys::warp_staging_lease_t::default();
        // SAFETY: `self.raw` is live and `raw_lease` has valid `struct_size`.
        let status =
            unsafe { sys::warp_staging_acquire(self.raw.as_ptr(), size_bytes, &mut raw_lease) };
        check_status(status)?;
        let handle = NonZeroU64::new(raw_lease.handle)
            .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INTERNAL))?;
        let data = NonNull::new(raw_lease.data.cast::<u8>())
            .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INTERNAL))?;
        Ok(StagingLease {
            engine: Arc::clone(self),
            handle: Some(handle),
            data,
            capacity_bytes: raw_lease.capacity_bytes,
            staged_token_count: 0,
            staged_multimodal: false,
            staged_tokens_byte_offset: 0,
        })
    }

    pub fn submit(
        &self,
        req: &WarpRequest<'_>,
        staging_lease: Option<StagingLease>,
        grammar_matcher: Option<LlgMatcherGuard>,
    ) -> Result<(), SubmitError> {
        if let Some(ref lease) = staging_lease
            && lease.engine.raw.as_ptr() != self.raw.as_ptr()
        {
            return Err(SubmitError {
                error: WarpError::from_status(sys::WARP_ERR_INVALID_HANDLE),
                staging_lease,
                grammar_matcher,
            });
        }

        let c_model_id = match CString::new(req.model_id) {
            Ok(cstr) => cstr,
            Err(_) => {
                return Err(SubmitError {
                    error: WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "model_id contains NUL",
                    ),
                    staging_lease,
                    grammar_matcher,
                });
            }
        };

        let is_multimodal = (req.flags & sys::WARP_REQ_FLAG_MULTIMODAL_PAYLOAD) != 0;
        if is_multimodal
            && (req.task_kind == sys::WARP_TASK_CLASSIFY || req.task_kind == sys::WARP_TASK_EMBED)
        {
            return Err(SubmitError {
                error: WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    "WARP_REQ_FLAG_MULTIMODAL_PAYLOAD cannot be combined with WARP_TASK_CLASSIFY or WARP_TASK_EMBED",
                ),
                staging_lease,
                grammar_matcher,
            });
        }
        if !is_multimodal && staging_lease.as_ref().is_some_and(|l| l.staged_multimodal) {
            return Err(SubmitError {
                error: WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    "multimodal-staged StagingLease requires WARP_REQ_FLAG_MULTIMODAL_PAYLOAD",
                ),
                staging_lease,
                grammar_matcher,
            });
        }

        let (prompt_ptr, prompt_count) = if is_multimodal {
            let Some(ref lease) = staging_lease else {
                return Err(SubmitError {
                    error: WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "WARP_REQ_FLAG_MULTIMODAL_PAYLOAD requires a multimodal-staged StagingLease",
                    ),
                    staging_lease,
                    grammar_matcher,
                });
            };
            if !lease.staged_multimodal || lease.staged_token_count == 0 {
                return Err(SubmitError {
                    error: WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "WARP_REQ_FLAG_MULTIMODAL_PAYLOAD requires a StagingLease prepared via prepare_multimodal_payload",
                    ),
                    staging_lease,
                    grammar_matcher,
                });
            }
            if (!req.prompt_tokens.is_empty()
                && req.prompt_tokens.len() != lease.staged_token_count as usize)
                || (req.prompt_token_count != 0
                    && req.prompt_token_count != lease.staged_token_count)
            {
                return Err(SubmitError {
                    error: WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "prompt_token_count does not match multimodal-staged token count",
                    ),
                    staging_lease,
                    grammar_matcher,
                });
            }
            // SAFETY: `prepare_multimodal_payload` verified `staged_tokens_byte_offset` +
            // `staged_token_count * 4 <= capacity_bytes` and 4-byte alignment.
            let tokens_ptr = unsafe {
                lease
                    .data
                    .as_ptr()
                    .add(lease.staged_tokens_byte_offset)
                    .cast::<i32>() as *const i32
            };
            (tokens_ptr, lease.staged_token_count)
        } else if req.task_kind == sys::WARP_TASK_CLASSIFY {
            let count = if req.prompt_token_count > 0 {
                req.prompt_token_count
            } else {
                staging_lease.as_ref().map_or(0, |l| l.staged_token_count)
            };
            (ptr::null(), count)
        } else if req.task_kind == sys::WARP_TASK_EMBED {
            if staging_lease.is_none() {
                return Err(SubmitError {
                    error: WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "WARP_TASK_EMBED requires a StagingLease",
                    ),
                    staging_lease,
                    grammar_matcher,
                });
            }
            (ptr::null(), 0)
        } else {
            match &staging_lease {
                Some(lease) if req.prompt_tokens.is_empty() && lease.staged_token_count > 0 => (
                    lease.data.as_ptr().cast::<i32>() as *const i32,
                    lease.staged_token_count,
                ),
                _ => {
                    let Ok(count) = u32::try_from(req.prompt_tokens.len()) else {
                        return Err(SubmitError {
                            error: WarpError::with_detail(
                                sys::WARP_ERR_INVALID_ARG,
                                "prompt_tokens length exceeds u32::MAX",
                            ),
                            staging_lease,
                            grammar_matcher,
                        });
                    };
                    (
                        if req.prompt_tokens.is_empty() {
                            ptr::null()
                        } else {
                            req.prompt_tokens.as_ptr()
                        },
                        count,
                    )
                }
            }
        };

        let Ok(logit_bias_count) = u32::try_from(req.logit_biases.len()) else {
            return Err(SubmitError {
                error: WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    "logit_biases length exceeds u32::MAX",
                ),
                staging_lease,
                grammar_matcher,
            });
        };

        let raw_req = sys::warp_request_t {
            task_kind: req.task_kind as u32,
            request_id: req.request_id,
            model_id: c_model_id.as_ptr(),
            prompt_tokens: prompt_ptr,
            logit_biases: if req.logit_biases.is_empty() {
                ptr::null()
            } else {
                req.logit_biases.as_ptr()
            },
            grammar_matcher: grammar_matcher
                .as_ref()
                .map_or(ptr::null_mut(), LlgMatcherGuard::as_mut_ptr),
            staging_lease_handle: staging_lease
                .as_ref()
                .map_or(0, |lease| lease.handle().get()),
            seed: req.seed,
            prompt_token_count: prompt_count,
            logit_bias_count,
            max_new_tokens: req.max_new_tokens,
            priority: req.priority as u32,
            flags: req.flags,
            top_logprobs: req.top_logprobs,
            temperature: req.temperature,
            top_k: req.top_k,
            top_p: req.top_p,
            min_p: req.min_p,
            reasoning_effort: req.reasoning_effort as u32,
            reasoning_budget_tokens: req.reasoning_budget_tokens,
            answer_room: req.answer_room,
            soft_stop_tokens: req.soft_stop_tokens,
            thinking_loop_tokens: req.thinking_loop_tokens,
            score_chunk_size: req.score_chunk_size,
            score_lm_head_micro_batch: req.score_lm_head_micro_batch,
            embed_dimensions: req.embed_dimensions,
            ..Default::default()
        };

        // SAFETY: All pointers in `raw_req` stay live during `warp_submit`. Ownership of
        // `staging_lease` and `grammar_matcher` transfers to C++ strictly when `WARP_OK`.
        unsafe { self.submit_raw(&raw_req, staging_lease, grammar_matcher) }
    }

    /// Low-level submission helper that enforces atomic RAII ownership transfer:
    /// `staging_lease` and `grammar_matcher` are disarmed ONLY when `warp_submit == WARP_OK`.
    ///
    /// # Safety
    /// All pointer fields in `req` must be valid for the duration of `warp_submit`, and
    /// `req.staging_lease_handle` / `req.grammar_matcher` must match `staging_lease` and
    /// `grammar_matcher` when provided.
    pub unsafe fn submit_raw(
        &self,
        req: &sys::warp_request_t,
        mut staging_lease: Option<StagingLease>,
        grammar_matcher: Option<LlgMatcherGuard>,
    ) -> Result<(), SubmitError> {
        let status = unsafe { sys::warp_submit(self.raw.as_ptr(), req) };
        if status == sys::WARP_OK {
            if let Some(ref mut lease) = staging_lease {
                lease.disarm();
            }
            if let Some(matcher) = grammar_matcher {
                let (_, owner) = matcher.into_raw_parts();
                if let Some(owner) = owner {
                    self.pin_callback_owner(owner);
                }
            }
            Ok(())
        } else {
            Err(SubmitError {
                error: WarpError::from_status(status),
                staging_lease,
                grammar_matcher,
            })
        }
    }

    /// Drains up to `out.len()` events from `pipeline`'s SPSC ring.
    ///
    /// # Safety
    /// The underlying C++ ring is single-consumer per pipeline. Callers must guarantee that no
    /// other consumer drains the same `pipeline` concurrently (e.g. by holding the exclusive
    /// consumer claim via `EventReactor`).
    pub unsafe fn drain_events(
        &self,
        pipeline: WarpPipeline,
        out: &mut [sys::warp_event_t],
    ) -> Result<usize, WarpError> {
        let capacity = u32::try_from(out.len()).unwrap_or(u32::MAX);
        let mut count = 0u32;
        let ptr = if capacity == 0 {
            ptr::null_mut()
        } else {
            out.as_mut_ptr()
        };
        // SAFETY: `out` holds `capacity` writable `warp_event_t` slots.
        let status = unsafe {
            sys::warp_drain_events(
                self.raw.as_ptr(),
                pipeline.to_raw(),
                ptr,
                capacity,
                &mut count,
            )
        };
        check_status(status)?;
        Ok(count as usize)
    }

    pub fn cancel(&self, request_id: u64) -> Result<(), WarpError> {
        // SAFETY: `self.raw` is a live engine handle.
        let status = unsafe { sys::warp_cancel(self.raw.as_ptr(), request_id) };
        check_status(status)
    }

    pub fn answer_now(&self, request_id: u64) -> Result<(), WarpError> {
        // SAFETY: `self.raw` is a live engine handle.
        let status = unsafe { sys::warp_answer_now(self.raw.as_ptr(), request_id) };
        check_status(status)
    }

    pub fn metrics(&self) -> Result<sys::warp_engine_metrics_t, WarpError> {
        let mut out = sys::warp_engine_metrics_t::default();
        // SAFETY: `self.raw` is live and `out` has valid `struct_size`.
        let status = unsafe { sys::warp_engine_metrics(self.raw.as_ptr(), &mut out) };
        check_status(status)?;
        Ok(out)
    }

    pub fn cache_clear(&self, model_id: Option<&str>) -> Result<(), WarpError> {
        let c_id = match model_id {
            Some(id) => Some(CString::new(id).map_err(|_| {
                WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "model_id contains NUL")
            })?),
            None => None,
        };
        let ptr = c_id.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        // SAFETY: `self.raw` is live and `ptr` is either NULL or a valid NUL-terminated string.
        let status = unsafe { sys::warp_cache_clear(self.raw.as_ptr(), ptr) };
        check_status(status)
    }
}

impl Drop for WarpEngine {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `warp_engine_create` and all dependent RAII guards
        // hold `Arc<WarpEngine>`, guaranteeing destruction runs after all leases/slabs/reactors.
        unsafe {
            let _ = sys::warp_engine_destroy(self.raw.as_ptr());
        }
    }
}

pub struct StagingLease {
    engine: Arc<WarpEngine>,
    handle: Option<NonZeroU64>,
    data: NonNull<u8>,
    capacity_bytes: u64,
    staged_token_count: u32,
    staged_multimodal: bool,
    staged_tokens_byte_offset: usize,
}

// SAFETY: A `StagingLease` uniquely owns a disjoint extent in pinned host staging memory.
unsafe impl Send for StagingLease {}

impl StagingLease {
    pub fn handle(&self) -> NonZeroU64 {
        self.handle.expect("StagingLease already transferred")
    }

    pub fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    pub fn staged_token_count(&self) -> u32 {
        self.staged_token_count
    }

    pub fn is_multimodal(&self) -> bool {
        self.staged_multimodal
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let len = usize::try_from(self.capacity_bytes).expect("lease capacity fits in usize");
        // SAFETY: `self.data` points to `capacity_bytes` exclusively owned writable bytes.
        unsafe { std::slice::from_raw_parts_mut(self.data.as_ptr(), len) }
    }

    /// Copies `tokens` into the beginning of this pinned lease and returns the pinned pointer
    /// inside the lease for zero-copy `warp_request_t::prompt_tokens` handoff.
    pub fn write_i32_slice(&mut self, tokens: &[i32]) -> Result<*const i32, WarpError> {
        let token_count = u32::try_from(tokens.len()).map_err(|_| {
            WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "token slice exceeds u32::MAX")
        })?;
        let byte_len = tokens
            .len()
            .checked_mul(size_of::<i32>())
            .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;
        if (byte_len as u64) > self.capacity_bytes {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "token slice exceeds staging lease capacity",
            ));
        }
        let base_ptr = self.data.as_ptr();
        if !(base_ptr as usize).is_multiple_of(align_of::<i32>()) {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INTERNAL,
                "staging lease base pointer is not 4-byte aligned",
            ));
        }
        if !tokens.is_empty() {
            // SAFETY: Destination has `byte_len <= capacity_bytes`, is 4-byte aligned, and does
            // not alias `tokens`.
            unsafe {
                ptr::copy_nonoverlapping(tokens.as_ptr().cast::<u8>(), base_ptr, byte_len);
            }
        }
        self.staged_token_count = token_count;
        self.staged_multimodal = false;
        self.staged_tokens_byte_offset = 0;
        Ok(base_ptr.cast::<i32>() as *const i32)
    }

    /// Computes exact checked byte offsets for a `WARP_MEDIA_PAYLOAD_MAGIC` staging envelope:
    /// - 32-byte `warp_media_payload_header_t` at offset 0
    /// - 4-byte-aligned `int32_t[token_count]` at `tokens_byte_offset`
    /// - 8-byte-aligned `warp_media_item_desc_t[item_count]` at `items_byte_offset`
    /// - 64-byte-aligned per-item media blobs at `item_byte_offsets[i]`
    pub fn multimodal_payload_layout(
        token_count: usize,
        item_byte_lengths: &[usize],
    ) -> Option<MultimodalPayloadLayout> {
        u32::try_from(token_count).ok()?;
        u32::try_from(item_byte_lengths.len()).ok()?;

        let header_bytes = size_of::<sys::warp_media_payload_header_t>();
        let tokens_byte_offset = align_up_checked(header_bytes, align_of::<i32>())?;
        let tokens_bytes = token_count.checked_mul(size_of::<i32>())?;
        let tokens_end = tokens_byte_offset.checked_add(tokens_bytes)?;
        let items_byte_offset =
            align_up_checked(tokens_end, align_of::<sys::warp_media_item_desc_t>())?;

        u32::try_from(tokens_byte_offset).ok()?;
        u32::try_from(items_byte_offset).ok()?;

        let items_bytes = item_byte_lengths
            .len()
            .checked_mul(size_of::<sys::warp_media_item_desc_t>())?;
        let mut cursor = items_byte_offset.checked_add(items_bytes)?;
        let mut item_byte_offsets = Vec::with_capacity(item_byte_lengths.len());
        for &byte_len in item_byte_lengths {
            let item_off = align_up_checked(cursor, MULTIMODAL_ITEM_ALIGN)?;
            cursor = item_off.checked_add(byte_len)?;
            item_byte_offsets.push(item_off);
        }

        Some(MultimodalPayloadLayout {
            tokens_byte_offset,
            items_byte_offset,
            item_byte_offsets,
            total_payload_bytes: cursor,
        })
    }

    /// Writes `warp_media_payload_header_t`, `tokens`, and `warp_media_item_desc_t[]` into this
    /// pinned lease (zeroing inter-section alignment padding) and returns the exact 64-byte-aligned
    /// `Range<usize>` byte slices inside `self.as_mut_slice()` for zero-copy item payload writes.
    ///
    /// Never overwrites the returned item byte ranges, so callers may either fill item bytes after
    /// calling this method or fill item bytes first using `multimodal_payload_layout()` and commit
    /// the header/descriptors (with finalized `content_hash`) afterward.
    pub fn prepare_multimodal_payload(
        &mut self,
        tokens: &[i32],
        items: &[MediaItemWriteSpec],
    ) -> Result<Vec<Range<usize>>, WarpError> {
        if tokens.is_empty() || items.is_empty() {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "multimodal payload requires non-empty tokens and items",
            ));
        }

        let mut item_lengths = Vec::with_capacity(items.len());
        let mut prev_span_end: usize = 0;
        for spec in items {
            if spec.token_count == 0 {
                return Err(WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    "media item token_count must be greater than zero",
                ));
            }
            let span_start = spec.token_offset as usize;
            if span_start < prev_span_end {
                return Err(WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    "media item token spans must be strictly ascending and disjoint",
                ));
            }
            let span_end = span_start
                .checked_add(spec.token_count as usize)
                .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;
            if span_end > tokens.len() {
                return Err(WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    "media item token span exceeds prompt token count",
                ));
            }
            prev_span_end = span_end;
            validate_media_item_dims(spec)?;
            let len = usize::try_from(spec.byte_length)
                .map_err(|_| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;
            item_lengths.push(len);
        }

        let layout =
            Self::multimodal_payload_layout(tokens.len(), &item_lengths).ok_or_else(|| {
                WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    "multimodal payload layout overflow",
                )
            })?;

        if (layout.total_payload_bytes as u64) > self.capacity_bytes {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "multimodal payload exceeds staging lease capacity",
            ));
        }

        let base_ptr = self.data.as_ptr();
        if !(base_ptr as usize).is_multiple_of(MULTIMODAL_ITEM_ALIGN) {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INTERNAL,
                "staging lease base pointer is not 64-byte aligned",
            ));
        }

        let header_bytes = size_of::<sys::warp_media_payload_header_t>();
        let tokens_bytes = std::mem::size_of_val(tokens);
        let tokens_end = layout.tokens_byte_offset + tokens_bytes;
        let desc_bytes = size_of::<sys::warp_media_item_desc_t>();
        let items_end = layout.items_byte_offset + items.len() * desc_bytes;

        let header = sys::warp_media_payload_header_t {
            struct_size: header_bytes as u32,
            magic: sys::WARP_MEDIA_PAYLOAD_MAGIC,
            token_count: tokens.len() as u32,
            item_count: items.len() as u32,
            tokens_byte_offset: layout.tokens_byte_offset as u32,
            items_byte_offset: layout.items_byte_offset as u32,
            total_payload_bytes: layout.total_payload_bytes as u64,
        };

        let mut ranges = Vec::with_capacity(items.len());
        // SAFETY: `layout.total_payload_bytes <= capacity_bytes`, `base_ptr` is 64-byte aligned,
        // all offsets satisfy their struct/element alignments, and source data does not alias this
        // exclusively owned staging lease.
        unsafe {
            ptr::copy_nonoverlapping(ptr::from_ref(&header).cast::<u8>(), base_ptr, header_bytes);
            ptr::copy_nonoverlapping(
                tokens.as_ptr().cast::<u8>(),
                base_ptr.add(layout.tokens_byte_offset),
                tokens_bytes,
            );
            if layout.items_byte_offset > tokens_end {
                ptr::write_bytes(
                    base_ptr.add(tokens_end),
                    0,
                    layout.items_byte_offset - tokens_end,
                );
            }
            let mut prev_end = items_end;
            for (idx, (spec, &item_off)) in items.iter().zip(&layout.item_byte_offsets).enumerate()
            {
                let desc = build_media_item_desc(spec, item_off);
                ptr::copy_nonoverlapping(
                    ptr::from_ref(&desc).cast::<u8>(),
                    base_ptr.add(layout.items_byte_offset + idx * desc_bytes),
                    desc_bytes,
                );
                if item_off > prev_end {
                    ptr::write_bytes(base_ptr.add(prev_end), 0, item_off - prev_end);
                }
                let item_len = item_lengths[idx];
                prev_end = item_off + item_len;
                ranges.push(item_off..prev_end);
            }
        }

        self.staged_token_count = tokens.len() as u32;
        self.staged_multimodal = true;
        self.staged_tokens_byte_offset = layout.tokens_byte_offset;
        Ok(ranges)
    }

    /// Convenience helper that stages `tokens` plus already-buffered `(spec, bytes)` media items
    /// into a `WARP_MEDIA_PAYLOAD_MAGIC` envelope and returns `total_payload_bytes`.
    pub fn write_multimodal_payload(
        &mut self,
        tokens: &[i32],
        items: &[(MediaItemWriteSpec, &[u8])],
    ) -> Result<usize, WarpError> {
        let mut specs = Vec::with_capacity(items.len());
        for (spec, data) in items {
            if (data.len() as u64) != spec.byte_length {
                return Err(WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    "media item data slice length does not match spec.byte_length",
                ));
            }
            specs.push(*spec);
        }
        let ranges = self.prepare_multimodal_payload(tokens, &specs)?;
        let total = ranges.last().map_or(0, |r| r.end);
        let slice = self.as_mut_slice();
        for (range, (_, data)) in ranges.into_iter().zip(items) {
            slice[range].copy_from_slice(data);
        }
        Ok(total)
    }

    /// Computes exact checked byte offsets for a `WARP_EMBED_PAYLOAD_MAGIC` staging envelope:
    /// - 48-byte `warp_embed_payload_header_t` at offset 0
    /// - 4-byte-aligned `int32_t[total_tokens]` at `tokens_byte_offset`
    /// - 4-byte-aligned `uint32_t[batch_size + 1]` at `seq_offsets_byte_offset`
    /// - When `!item_byte_lengths.is_empty()`:
    ///   - 8-byte-aligned `warp_media_item_desc_t[item_count]` at `items_byte_offset`
    ///   - 4-byte-aligned `uint32_t[item_count]` at `item_seq_indices_byte_offset`
    ///   - 64-byte-aligned per-item media blobs at `item_byte_offsets[i]`
    pub fn embed_batch_payload_layout(
        batch_size: usize,
        total_tokens: usize,
        item_byte_lengths: &[usize],
    ) -> Option<EmbedPayloadLayout> {
        if batch_size == 0 || total_tokens < batch_size {
            return None;
        }
        u32::try_from(batch_size).ok()?;
        u32::try_from(total_tokens).ok()?;
        u32::try_from(item_byte_lengths.len()).ok()?;

        let header_bytes = size_of::<sys::warp_embed_payload_header_t>();
        let tokens_byte_offset = align_up_checked(header_bytes, align_of::<i32>())?;
        let tokens_bytes = total_tokens.checked_mul(size_of::<i32>())?;
        let tokens_end = tokens_byte_offset.checked_add(tokens_bytes)?;
        let seq_offsets_byte_offset = align_up_checked(tokens_end, align_of::<u32>())?;
        let seq_offsets_len = batch_size.checked_add(1)?;
        let seq_offsets_bytes = seq_offsets_len.checked_mul(size_of::<u32>())?;
        let mut cursor = seq_offsets_byte_offset.checked_add(seq_offsets_bytes)?;

        u32::try_from(tokens_byte_offset).ok()?;
        u32::try_from(seq_offsets_byte_offset).ok()?;

        if item_byte_lengths.is_empty() {
            return Some(EmbedPayloadLayout {
                tokens_byte_offset,
                seq_offsets_byte_offset,
                items_byte_offset: 0,
                item_seq_indices_byte_offset: 0,
                item_byte_offsets: Vec::new(),
                total_payload_bytes: cursor,
            });
        }

        let items_byte_offset =
            align_up_checked(cursor, align_of::<sys::warp_media_item_desc_t>())?;
        u32::try_from(items_byte_offset).ok()?;
        let items_bytes = item_byte_lengths
            .len()
            .checked_mul(size_of::<sys::warp_media_item_desc_t>())?;
        let items_end = items_byte_offset.checked_add(items_bytes)?;
        let item_seq_indices_byte_offset = align_up_checked(items_end, align_of::<u32>())?;
        u32::try_from(item_seq_indices_byte_offset).ok()?;
        let seq_indices_bytes = item_byte_lengths.len().checked_mul(size_of::<u32>())?;
        cursor = item_seq_indices_byte_offset.checked_add(seq_indices_bytes)?;

        let mut item_byte_offsets = Vec::with_capacity(item_byte_lengths.len());
        for &byte_len in item_byte_lengths {
            let item_off = align_up_checked(cursor, MULTIMODAL_ITEM_ALIGN)?;
            cursor = item_off.checked_add(byte_len)?;
            item_byte_offsets.push(item_off);
        }

        Some(EmbedPayloadLayout {
            tokens_byte_offset,
            seq_offsets_byte_offset,
            items_byte_offset,
            item_seq_indices_byte_offset,
            item_byte_offsets,
            total_payload_bytes: cursor,
        })
    }

    /// Writes a 48-byte `warp_embed_payload_header_t`, packed token IDs, cumulative `seq_offsets`,
    /// and optional batched multimodal descriptors, item sequence indices, and 64-byte-aligned
    /// media blobs into this pinned staging lease (zeroing inter-section alignment padding).
    pub fn write_embed_batch_payload(
        &mut self,
        tokens: &[i32],
        seq_offsets: &[u32],
        items: &[(EmbedMediaItemWriteSpec, &[u8])],
    ) -> Result<(), WarpError> {
        if seq_offsets.len() < 2 {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "embed payload requires seq_offsets with length >= 2",
            ));
        }
        let batch_size = seq_offsets.len() - 1;
        let total_tokens = u32::try_from(tokens.len()).map_err(|_| {
            WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "tokens length exceeds u32::MAX")
        })?;
        if seq_offsets[0] != 0 || seq_offsets[batch_size] != total_tokens {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "embed seq_offsets must start at 0 and end at tokens.len()",
            ));
        }
        for pair in seq_offsets.windows(2) {
            if pair[1] <= pair[0] {
                return Err(WarpError::with_detail(
                    sys::WARP_ERR_INVALID_ARG,
                    "embed seq_offsets must be strictly increasing with non-empty sequences",
                ));
            }
        }

        let mut item_lengths = Vec::with_capacity(items.len());
        if !items.is_empty() {
            let mut prev_end_per_seq = vec![0u32; batch_size];
            for (item_spec, payload) in items {
                let seq_idx = item_spec.seq_index as usize;
                if seq_idx >= batch_size {
                    return Err(WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "embed media item seq_index out of batch range",
                    ));
                }
                let spec = &item_spec.spec;
                if spec.token_count == 0 {
                    return Err(WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "media item token_count must be greater than zero",
                    ));
                }
                let seq_len = seq_offsets[seq_idx + 1] - seq_offsets[seq_idx];
                let span_end = spec
                    .token_offset
                    .checked_add(spec.token_count)
                    .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;
                if span_end > seq_len {
                    return Err(WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "embed media item token span exceeds sequence length",
                    ));
                }
                if spec.token_offset < prev_end_per_seq[seq_idx] {
                    return Err(WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "embed media item spans within a sequence must be strictly ascending and disjoint",
                    ));
                }
                prev_end_per_seq[seq_idx] = span_end;
                validate_media_item_dims(spec)?;
                if (payload.len() as u64) != spec.byte_length {
                    return Err(WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "media item payload length does not match spec.byte_length",
                    ));
                }
                item_lengths.push(payload.len());
            }
        }

        let layout = Self::embed_batch_payload_layout(batch_size, tokens.len(), &item_lengths)
            .ok_or_else(|| {
                WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "embed payload layout overflow")
            })?;
        if (layout.total_payload_bytes as u64) > self.capacity_bytes {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "embed payload exceeds staging lease capacity",
            ));
        }

        let base_ptr = self.data.as_ptr();
        let required_align = if items.is_empty() {
            align_of::<sys::warp_embed_payload_header_t>()
        } else {
            MULTIMODAL_ITEM_ALIGN
        };
        if !(base_ptr as usize).is_multiple_of(required_align) {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INTERNAL,
                "staging lease base pointer is insufficiently aligned for embed payload",
            ));
        }

        let header_bytes = size_of::<sys::warp_embed_payload_header_t>();
        let tokens_bytes = std::mem::size_of_val(tokens);
        let seq_offsets_bytes = std::mem::size_of_val(seq_offsets);
        let tokens_end = layout.tokens_byte_offset + tokens_bytes;
        let seq_offsets_end = layout.seq_offsets_byte_offset + seq_offsets_bytes;
        let desc_bytes = size_of::<sys::warp_media_item_desc_t>();

        let header = sys::warp_embed_payload_header_t {
            struct_size: header_bytes as u32,
            magic: sys::WARP_EMBED_PAYLOAD_MAGIC,
            batch_size: batch_size as u32,
            total_tokens,
            item_count: items.len() as u32,
            tokens_byte_offset: layout.tokens_byte_offset as u32,
            seq_offsets_byte_offset: layout.seq_offsets_byte_offset as u32,
            items_byte_offset: layout.items_byte_offset as u32,
            item_seq_indices_byte_offset: layout.item_seq_indices_byte_offset as u32,
            reserved: 0,
            total_payload_bytes: layout.total_payload_bytes as u64,
        };

        // SAFETY: `layout.total_payload_bytes <= capacity_bytes`, `base_ptr` meets `required_align`,
        // every section offset satisfies its C-ABI alignment, and source slices do not alias this
        // exclusively owned staging lease.
        unsafe {
            ptr::copy_nonoverlapping(ptr::from_ref(&header).cast::<u8>(), base_ptr, header_bytes);
            if layout.tokens_byte_offset > header_bytes {
                ptr::write_bytes(
                    base_ptr.add(header_bytes),
                    0,
                    layout.tokens_byte_offset - header_bytes,
                );
            }
            ptr::copy_nonoverlapping(
                tokens.as_ptr().cast::<u8>(),
                base_ptr.add(layout.tokens_byte_offset),
                tokens_bytes,
            );
            if layout.seq_offsets_byte_offset > tokens_end {
                ptr::write_bytes(
                    base_ptr.add(tokens_end),
                    0,
                    layout.seq_offsets_byte_offset - tokens_end,
                );
            }
            ptr::copy_nonoverlapping(
                seq_offsets.as_ptr().cast::<u8>(),
                base_ptr.add(layout.seq_offsets_byte_offset),
                seq_offsets_bytes,
            );

            if !items.is_empty() {
                if layout.items_byte_offset > seq_offsets_end {
                    ptr::write_bytes(
                        base_ptr.add(seq_offsets_end),
                        0,
                        layout.items_byte_offset - seq_offsets_end,
                    );
                }
                let items_end = layout.items_byte_offset + items.len() * desc_bytes;
                if layout.item_seq_indices_byte_offset > items_end {
                    ptr::write_bytes(
                        base_ptr.add(items_end),
                        0,
                        layout.item_seq_indices_byte_offset - items_end,
                    );
                }
                let seq_indices_end =
                    layout.item_seq_indices_byte_offset + items.len() * size_of::<u32>();
                let mut prev_end = seq_indices_end;
                for (idx, ((item_spec, payload), &item_off)) in
                    items.iter().zip(&layout.item_byte_offsets).enumerate()
                {
                    let desc = build_media_item_desc(&item_spec.spec, item_off);
                    ptr::copy_nonoverlapping(
                        ptr::from_ref(&desc).cast::<u8>(),
                        base_ptr.add(layout.items_byte_offset + idx * desc_bytes),
                        desc_bytes,
                    );
                    ptr::copy_nonoverlapping(
                        ptr::from_ref(&item_spec.seq_index).cast::<u8>(),
                        base_ptr.add(layout.item_seq_indices_byte_offset + idx * size_of::<u32>()),
                        size_of::<u32>(),
                    );
                    if item_off > prev_end {
                        ptr::write_bytes(base_ptr.add(prev_end), 0, item_off - prev_end);
                    }
                    ptr::copy_nonoverlapping(
                        payload.as_ptr(),
                        base_ptr.add(item_off),
                        payload.len(),
                    );
                    prev_end = item_off + payload.len();
                }
            }
        }

        self.staged_token_count = 0;
        self.staged_multimodal = false;
        self.staged_tokens_byte_offset = 0;
        Ok(())
    }

    pub fn classify_payload_size(
        mode: sys::warp_classify_mode_t,
        token_count: usize,
        seq_offsets_len: usize,
        seg_lengths_len: usize,
        marker_count: usize,
    ) -> Option<usize> {
        let header_bytes = size_of::<sys::warp_classify_payload_header_t>();
        let tokens_bytes = token_count.checked_mul(size_of::<i32>())?;
        let seq_offsets_bytes = seq_offsets_len.checked_mul(size_of::<i32>())?;
        let seg_lengths_bytes = match mode {
            sys::WARP_CLASSIFY_MODE_SEPARATE => 0,
            sys::WARP_CLASSIFY_MODE_ISOLATED => seg_lengths_len.checked_mul(size_of::<i32>())?,
        };
        let markers_bytes = marker_count.checked_mul(size_of::<i32>())?;
        header_bytes
            .checked_add(tokens_bytes)?
            .checked_add(seq_offsets_bytes)?
            .checked_add(seg_lengths_bytes)?
            .checked_add(markers_bytes)
    }

    /// Writes a 48-byte `warp_classify_payload_header_t` followed by 4-byte-aligned arrays
    /// (`tokens`, `seq_offsets`, optional `seg_lengths`, `markers`) into this pinned staging lease.
    pub fn write_classify_payload(
        &mut self,
        mode: sys::warp_classify_mode_t,
        tokens: &[i32],
        seq_offsets: &[i32],
        seg_lengths: &[i32],
        markers: &[i32],
    ) -> Result<usize, WarpError> {
        if tokens.is_empty() || markers.is_empty() || seq_offsets.len() < 2 {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "classify payload requires non-empty tokens, markers, and seq_offsets (len >= 2)",
            ));
        }
        let num_segments = match mode {
            sys::WARP_CLASSIFY_MODE_SEPARATE => {
                if !seg_lengths.is_empty() {
                    return Err(WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "SEPARATE classify payload must have empty seg_lengths",
                    ));
                }
                0u32
            }
            sys::WARP_CLASSIFY_MODE_ISOLATED => {
                if seg_lengths.is_empty() {
                    return Err(WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "ISOLATED classify payload requires non-empty seg_lengths",
                    ));
                }
                u32::try_from(seg_lengths.len()).map_err(|_| {
                    WarpError::with_detail(
                        sys::WARP_ERR_INVALID_ARG,
                        "seg_lengths length exceeds u32::MAX",
                    )
                })?
            }
        };

        let total_tokens = u32::try_from(tokens.len()).map_err(|_| {
            WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "tokens length exceeds u32::MAX")
        })?;
        let num_questions = u32::try_from(markers.len()).map_err(|_| {
            WarpError::with_detail(sys::WARP_ERR_INVALID_ARG, "markers length exceeds u32::MAX")
        })?;
        let num_seqs_or_units = u32::try_from(seq_offsets.len() - 1).map_err(|_| {
            WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "seq_offsets count exceeds u32::MAX",
            )
        })?;

        let header_bytes = size_of::<sys::warp_classify_payload_header_t>();
        let tokens_bytes = tokens
            .len()
            .checked_mul(size_of::<i32>())
            .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;
        let seq_offsets_bytes = seq_offsets
            .len()
            .checked_mul(size_of::<i32>())
            .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;
        let seg_lengths_bytes = seg_lengths
            .len()
            .checked_mul(size_of::<i32>())
            .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;
        let markers_bytes = markers
            .len()
            .checked_mul(size_of::<i32>())
            .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;

        let tokens_off = header_bytes;
        let seq_offsets_off = tokens_off
            .checked_add(tokens_bytes)
            .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;
        let (seg_lengths_off, markers_off) = match mode {
            sys::WARP_CLASSIFY_MODE_SEPARATE => (
                0usize,
                seq_offsets_off
                    .checked_add(seq_offsets_bytes)
                    .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?,
            ),
            sys::WARP_CLASSIFY_MODE_ISOLATED => {
                let seg_off = seq_offsets_off
                    .checked_add(seq_offsets_bytes)
                    .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;
                let mark_off = seg_off
                    .checked_add(seg_lengths_bytes)
                    .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;
                (seg_off, mark_off)
            }
        };
        let total_bytes = markers_off
            .checked_add(markers_bytes)
            .ok_or_else(|| WarpError::from_status(sys::WARP_ERR_INVALID_ARG))?;

        let tokens_byte_offset = u32::try_from(tokens_off).map_err(|_| {
            WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "tokens_byte_offset exceeds u32::MAX",
            )
        })?;
        let seq_offsets_byte_offset = u32::try_from(seq_offsets_off).map_err(|_| {
            WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "seq_offsets_byte_offset exceeds u32::MAX",
            )
        })?;
        let seg_lengths_byte_offset = u32::try_from(seg_lengths_off).map_err(|_| {
            WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "seg_lengths_byte_offset exceeds u32::MAX",
            )
        })?;
        let markers_byte_offset = u32::try_from(markers_off).map_err(|_| {
            WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "markers_byte_offset exceeds u32::MAX",
            )
        })?;

        if (total_bytes as u64) > self.capacity_bytes {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "classify payload exceeds staging lease capacity",
            ));
        }
        let base_ptr = self.data.as_ptr();
        if !(base_ptr as usize).is_multiple_of(align_of::<sys::warp_classify_payload_header_t>()) {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INTERNAL,
                "staging lease base pointer is not 4-byte aligned",
            ));
        }

        let header = sys::warp_classify_payload_header_t {
            struct_size: header_bytes as u32,
            magic: sys::WARP_CLASSIFY_PAYLOAD_MAGIC,
            mode: mode as u32,
            total_tokens,
            num_questions,
            num_seqs_or_units,
            num_segments,
            tokens_byte_offset,
            seq_offsets_byte_offset,
            seg_lengths_byte_offset,
            markers_byte_offset,
            reserved: 0,
        };

        // SAFETY: `total_bytes <= capacity_bytes`, `base_ptr` is 4-byte aligned, every offset is a
        // multiple of 4, and source slices do not alias this exclusively owned staging lease.
        unsafe {
            ptr::copy_nonoverlapping(ptr::from_ref(&header).cast::<u8>(), base_ptr, header_bytes);
            ptr::copy_nonoverlapping(
                tokens.as_ptr().cast::<u8>(),
                base_ptr.add(tokens_off),
                tokens_bytes,
            );
            ptr::copy_nonoverlapping(
                seq_offsets.as_ptr().cast::<u8>(),
                base_ptr.add(seq_offsets_off),
                seq_offsets_bytes,
            );
            if mode == sys::WARP_CLASSIFY_MODE_ISOLATED {
                ptr::copy_nonoverlapping(
                    seg_lengths.as_ptr().cast::<u8>(),
                    base_ptr.add(seg_lengths_off),
                    seg_lengths_bytes,
                );
            }
            ptr::copy_nonoverlapping(
                markers.as_ptr().cast::<u8>(),
                base_ptr.add(markers_off),
                markers_bytes,
            );
        }

        self.staged_token_count = total_tokens;
        self.staged_multimodal = false;
        self.staged_tokens_byte_offset = 0;
        Ok(total_bytes)
    }

    pub(crate) fn disarm(&mut self) {
        self.handle = None;
    }
}

impl Drop for StagingLease {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            // SAFETY: `self.engine` is alive and `handle` was not transferred to C++.
            unsafe {
                let _ = sys::warp_staging_release(self.engine.as_ptr(), handle.get());
            }
        }
    }
}

pub struct OutputSlabGuard {
    engine: Arc<WarpEngine>,
    handle: Option<NonZeroU64>,
    data: *const c_void,
    bytes: u32,
    kind: u8,
}

// SAFETY: `OutputSlabGuard` owns a read-only output slab slot until `Drop` returns it via
// `OutputSlabPool::release` (lock-free MPSC return ring).
unsafe impl Send for OutputSlabGuard {}
unsafe impl Sync for OutputSlabGuard {}

impl OutputSlabGuard {
    /// Wraps an output slab handle from `event` in an RAII guard.
    ///
    /// # Safety
    /// `event` must come directly from `warp_drain_events` on `engine`, and ownership of
    /// `event.output_slab_handle` must be transferred into an `OutputSlabGuard` at most once.
    pub(crate) unsafe fn from_event(
        engine: Arc<WarpEngine>,
        event: &sys::warp_event_t,
    ) -> Option<Self> {
        let handle = NonZeroU64::new(event.output_slab_handle)?;
        Some(Self {
            engine,
            handle: Some(handle),
            data: event.output_slab_data,
            bytes: event.output_slab_bytes,
            kind: event.output_slab_kind,
        })
    }

    pub fn handle(&self) -> NonZeroU64 {
        self.handle.expect("OutputSlabGuard already released")
    }

    pub fn bytes(&self) -> u32 {
        self.bytes
    }

    pub fn kind(&self) -> u8 {
        self.kind
    }

    pub fn as_bytes(&self) -> &[u8] {
        if self.data.is_null() || self.bytes == 0 {
            return &[];
        }
        // SAFETY: `self.data` points to `self.bytes` initialized read-only slab bytes.
        unsafe { std::slice::from_raw_parts(self.data.cast::<u8>(), self.bytes as usize) }
    }

    pub fn as_top_logprobs(&self, count: usize) -> &[sys::warp_top_logprob_t] {
        if count == 0
            || self.data.is_null()
            || self.kind != sys::WARP_SLAB_TOP_LOGPROBS as u8
            || !(self.data as usize).is_multiple_of(align_of::<sys::warp_top_logprob_t>())
        {
            return &[];
        }
        let max_count = (self.bytes as usize) / size_of::<sys::warp_top_logprob_t>();
        let len = count.min(max_count);
        // SAFETY: `self.data` is aligned and holds at least `len` `warp_top_logprob_t` entries.
        unsafe { std::slice::from_raw_parts(self.data.cast::<sys::warp_top_logprob_t>(), len) }
    }

    pub fn as_classify_logits(&self) -> Result<&[f32], WarpError> {
        self.as_f32_slab(sys::WARP_SLAB_CLASSIFY, "WARP_SLAB_CLASSIFY", "classify")
    }

    pub fn as_embed_f32(&self) -> Result<&[f32], WarpError> {
        self.as_f32_slab(sys::WARP_SLAB_EMBED, "WARP_SLAB_EMBED", "embed")
    }

    fn as_f32_slab(
        &self,
        expected_kind: sys::warp_slab_kind_t,
        kind_name: &str,
        label: &str,
    ) -> Result<&[f32], WarpError> {
        if self.kind != expected_kind as u8 {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                format!("output slab kind is not {kind_name}"),
            ));
        }
        if self.data.is_null() {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INTERNAL,
                format!("{label} output slab pointer is null"),
            ));
        }
        if !(self.data as usize).is_multiple_of(align_of::<f32>()) {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INTERNAL,
                format!("{label} output slab pointer is not 4-byte aligned"),
            ));
        }
        if !(self.bytes as usize).is_multiple_of(size_of::<f32>()) {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                format!("{label} output slab byte length is not a multiple of 4"),
            ));
        }
        let len = (self.bytes as usize) / size_of::<f32>();
        // SAFETY: `self.data` is non-null, 4-byte aligned, and holds `len` initialized `f32` values.
        Ok(unsafe { std::slice::from_raw_parts(self.data.cast::<f32>(), len) })
    }
}

impl Drop for OutputSlabGuard {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            // SAFETY: `self.engine` is alive and `handle` is released exactly once.
            unsafe {
                let _ = sys::warp_output_release(self.engine.as_ptr(), handle.get());
            }
        }
    }
}

pub struct RequestCancelGuard {
    engine: Arc<WarpEngine>,
    request_id: u64,
    active: bool,
}

impl RequestCancelGuard {
    pub fn new(engine: Arc<WarpEngine>, request_id: u64) -> Self {
        Self {
            engine,
            request_id,
            active: true,
        }
    }

    pub fn request_id(&self) -> u64 {
        self.request_id
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for RequestCancelGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = self.engine.cancel(self.request_id);
        }
    }
}

#[cfg(test)]
impl WarpEngine {
    pub(crate) fn new_dangling_for_test(addr: usize) -> std::mem::ManuallyDrop<Arc<Self>> {
        let raw = NonNull::new(ptr::without_provenance_mut(addr)).expect("non-zero test address");
        std::mem::ManuallyDrop::new(Arc::new(Self {
            raw,
            consumer_claimed: [AtomicBool::new(false), AtomicBool::new(false)],
            callback_owners: Mutex::new(HashMap::new()),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consumer_claim_is_exclusive_per_pipeline() {
        let engine = WarpEngine::new_dangling_for_test(0x1000);
        assert!(engine.try_claim_consumer(WarpPipeline::A));
        assert!(!engine.try_claim_consumer(WarpPipeline::A));
        assert!(engine.try_claim_consumer(WarpPipeline::B));
        assert!(!engine.try_claim_consumer(WarpPipeline::B));

        engine.release_consumer(WarpPipeline::A);
        assert!(engine.try_claim_consumer(WarpPipeline::A));
        assert!(!engine.try_claim_consumer(WarpPipeline::B));

        engine.release_consumer(WarpPipeline::A);
        engine.release_consumer(WarpPipeline::B);
    }

    #[test]
    fn submit_rejects_staging_lease_from_different_engine() {
        let engine_a = WarpEngine::new_dangling_for_test(0x2000);
        let engine_b = WarpEngine::new_dangling_for_test(0x3000);

        let lease = StagingLease {
            engine: Arc::clone(&engine_a),
            handle: NonZeroU64::new(42),
            data: NonNull::dangling(),
            capacity_bytes: 64,
            staged_token_count: 0,
            staged_multimodal: false,
            staged_tokens_byte_offset: 0,
        };
        let req = WarpRequest::generate(1, "model", &[1, 2, 3]);

        let mut err = engine_b
            .submit(&req, Some(lease), None)
            .expect_err("cross-engine staging lease must be rejected");
        assert_eq!(err.error.status(), sys::WARP_ERR_INVALID_HANDLE);
        let mut returned_lease = err
            .staging_lease
            .take()
            .expect("failed submit must return staging_lease intact");
        assert_eq!(returned_lease.handle().get(), 42);
        // Disarm before drop so StagingLease::drop does not call C++ on the test handle.
        returned_lease.disarm();
    }

    #[test]
    fn pin_callback_owner_deduplicates_and_retains_arc() {
        let engine = WarpEngine::new_dangling_for_test(0x4000);
        let owner: Arc<dyn Any + Send + Sync> = Arc::new(42u32);
        assert_eq!(Arc::strong_count(&owner), 1);

        engine.pin_callback_owner(Arc::clone(&owner));
        engine.pin_callback_owner(Arc::clone(&owner));
        assert_eq!(Arc::strong_count(&owner), 2);
        assert_eq!(engine.callback_owners.lock().unwrap().len(), 1);
    }

    #[test]
    fn write_classify_payload_separate_and_isolated_layout() {
        let engine = WarpEngine::new_dangling_for_test(0x5000);
        let mut backing = vec![0xA5u32; 64];
        let mut lease = StagingLease {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(7),
            data: NonNull::new(backing.as_mut_ptr().cast::<u8>()).unwrap(),
            capacity_bytes: (backing.len() * size_of::<u32>()) as u64,
            staged_token_count: 0,
            staged_multimodal: false,
            staged_tokens_byte_offset: 0,
        };

        let tokens = [10, 20, 30, 40, 50];
        let cu_seqlens = [0, 3, 5];
        let markers = [2, 4];
        let written = lease
            .write_classify_payload(
                sys::WARP_CLASSIFY_MODE_SEPARATE,
                &tokens,
                &cu_seqlens,
                &[],
                &markers,
            )
            .expect("SEPARATE payload write succeeds");
        assert_eq!(
            written,
            StagingLease::classify_payload_size(
                sys::WARP_CLASSIFY_MODE_SEPARATE,
                tokens.len(),
                cu_seqlens.len(),
                0,
                markers.len(),
            )
            .unwrap()
        );
        assert_eq!(written, 48 + (5 + 3 + 2) * 4);
        assert_eq!(lease.staged_token_count(), 5);

        let hdr = unsafe {
            ptr::read(
                backing
                    .as_ptr()
                    .cast::<sys::warp_classify_payload_header_t>(),
            )
        };
        assert_eq!(hdr.struct_size, 48);
        assert_eq!(hdr.magic, sys::WARP_CLASSIFY_PAYLOAD_MAGIC);
        assert_eq!(hdr.mode, sys::WARP_CLASSIFY_MODE_SEPARATE as u32);
        assert_eq!(hdr.total_tokens, 5);
        assert_eq!(hdr.num_questions, 2);
        assert_eq!(hdr.num_seqs_or_units, 2);
        assert_eq!(hdr.num_segments, 0);
        assert_eq!(hdr.tokens_byte_offset, 48);
        assert_eq!(hdr.seq_offsets_byte_offset, 68);
        assert_eq!(hdr.seg_lengths_byte_offset, 0);
        assert_eq!(hdr.markers_byte_offset, 80);
        assert_eq!(hdr.reserved, 0);

        let raw_bytes =
            unsafe { std::slice::from_raw_parts(backing.as_ptr().cast::<u8>(), written) };
        let read_i32s = |off: u32, len: usize| -> Vec<i32> {
            (0..len)
                .map(|i| {
                    let s = off as usize + i * 4;
                    i32::from_ne_bytes(raw_bytes[s..s + 4].try_into().unwrap())
                })
                .collect()
        };
        assert_eq!(read_i32s(hdr.tokens_byte_offset, 5), tokens);
        assert_eq!(read_i32s(hdr.seq_offsets_byte_offset, 3), cu_seqlens);
        assert_eq!(read_i32s(hdr.markers_byte_offset, 2), markers);

        // ISOLATED mode with seg_lengths.
        let unit_seg_offsets = [0, 3];
        let seg_lengths = [2, 1, 2];
        let written_iso = lease
            .write_classify_payload(
                sys::WARP_CLASSIFY_MODE_ISOLATED,
                &tokens,
                &unit_seg_offsets,
                &seg_lengths,
                &markers,
            )
            .expect("ISOLATED payload write succeeds");
        assert_eq!(written_iso, 48 + (5 + 2 + 3 + 2) * 4);
        let hdr_iso = unsafe {
            ptr::read(
                backing
                    .as_ptr()
                    .cast::<sys::warp_classify_payload_header_t>(),
            )
        };
        assert_eq!(hdr_iso.mode, sys::WARP_CLASSIFY_MODE_ISOLATED as u32);
        assert_eq!(hdr_iso.num_seqs_or_units, 1);
        assert_eq!(hdr_iso.num_segments, 3);
        assert_eq!(hdr_iso.seg_lengths_byte_offset, 76);
        assert_eq!(hdr_iso.markers_byte_offset, 88);

        // Negative checks: bad seg_lengths & capacity overflow.
        assert!(
            lease
                .write_classify_payload(
                    sys::WARP_CLASSIFY_MODE_SEPARATE,
                    &tokens,
                    &cu_seqlens,
                    &[1],
                    &markers,
                )
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .write_classify_payload(
                    sys::WARP_CLASSIFY_MODE_ISOLATED,
                    &tokens,
                    &unit_seg_offsets,
                    &[],
                    &markers,
                )
                .unwrap_err()
                .is_invalid_arg()
        );
        let huge = vec![1i32; 128];
        assert!(
            lease
                .write_classify_payload(
                    sys::WARP_CLASSIFY_MODE_SEPARATE,
                    &huge,
                    &[0, 128],
                    &[],
                    &[127],
                )
                .unwrap_err()
                .is_invalid_arg()
        );

        lease.disarm();
    }

    #[test]
    fn output_slab_as_classify_logits_validates_contract() {
        let engine = WarpEngine::new_dangling_for_test(0x6000);
        let logits = [1.25f32, -0.5, 3.0];

        let mut ok_guard = OutputSlabGuard {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(1),
            data: logits.as_ptr().cast::<c_void>(),
            bytes: (logits.len() * size_of::<f32>()) as u32,
            kind: sys::WARP_SLAB_CLASSIFY as u8,
        };
        assert_eq!(ok_guard.as_classify_logits().unwrap(), &logits);
        ok_guard.handle = None;

        let mut bad_kind = OutputSlabGuard {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(2),
            data: logits.as_ptr().cast::<c_void>(),
            bytes: 12,
            kind: sys::WARP_SLAB_TOP_LOGPROBS as u8,
        };
        assert_eq!(
            bad_kind.as_classify_logits().unwrap_err().status(),
            sys::WARP_ERR_INVALID_ARG
        );
        bad_kind.handle = None;

        let mut null_ptr = OutputSlabGuard {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(3),
            data: ptr::null(),
            bytes: 12,
            kind: sys::WARP_SLAB_CLASSIFY as u8,
        };
        assert_eq!(
            null_ptr.as_classify_logits().unwrap_err().status(),
            sys::WARP_ERR_INTERNAL
        );
        null_ptr.handle = None;

        let mut unaligned = OutputSlabGuard {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(4),
            data: unsafe { logits.as_ptr().cast::<u8>().add(1).cast::<c_void>() },
            bytes: 8,
            kind: sys::WARP_SLAB_CLASSIFY as u8,
        };
        assert_eq!(
            unaligned.as_classify_logits().unwrap_err().status(),
            sys::WARP_ERR_INTERNAL
        );
        unaligned.handle = None;

        let mut bad_len = OutputSlabGuard {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(5),
            data: logits.as_ptr().cast::<c_void>(),
            bytes: 10,
            kind: sys::WARP_SLAB_CLASSIFY as u8,
        };
        assert_eq!(
            bad_len.as_classify_logits().unwrap_err().status(),
            sys::WARP_ERR_FORMAT
        );
        bad_len.handle = None;
    }

    #[repr(align(64))]
    #[derive(Clone, Copy)]
    struct Aligned64 {
        _bytes: [u8; 64],
    }

    #[test]
    fn multimodal_payload_layout_zero_copy_prepare_write_and_validation() {
        let engine = WarpEngine::new_dangling_for_test(0x7000);
        // Sentinel pre-fill with 0xA5 so any uninitialized padding gap is caught immediately.
        let mut backing = vec![
            Aligned64 {
                _bytes: [0xA5u8; 64]
            };
            16
        ];
        let mut lease = StagingLease {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(9),
            data: NonNull::new(backing.as_mut_ptr().cast::<u8>()).unwrap(),
            capacity_bytes: (backing.len() * 64) as u64,
            staged_token_count: 0,
            staged_multimodal: false,
            staged_tokens_byte_offset: 0,
        };

        // Odd token count (7) forces +4 bytes of alignment padding before 8-byte-aligned item descs.
        let tokens = [2, 105, 255_999, 258_880, 258_880, 258_882, 106];
        let hash0: [u8; 16] = [
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
            0x17, 0x18,
        ];
        let hash1: [u8; 16] = [
            0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80,
            0x90, 0xA0,
        ];
        let spec0 = MediaItemWriteSpec {
            kind: MediaKind::ImageRgb8,
            token_offset: 3,
            token_count: 2,
            dim0: 2,
            dim1: 3,
            dim2: 3,
            byte_length: 18,
            content_hash: hash0,
        };
        let spec1 = MediaItemWriteSpec {
            kind: MediaKind::ImageRgb8,
            token_offset: 5,
            token_count: 1,
            dim0: 1,
            dim1: 4,
            dim2: 3,
            byte_length: 12,
            content_hash: hash1,
        };

        let layout = StagingLease::multimodal_payload_layout(tokens.len(), &[18, 12])
            .expect("layout must succeed");
        assert_eq!(layout.tokens_byte_offset, 32);
        // 32 + 7 * 4 = 60 -> aligned to 8 = 64.
        assert_eq!(layout.items_byte_offset, 64);
        // 64 + 2 * 56 = 176 -> aligned to 64 = 192.
        // 192 + 18 = 210 -> aligned to 64 = 256.
        assert_eq!(layout.item_byte_offsets, vec![192, 256]);
        assert_eq!(layout.total_payload_bytes, 268);

        // Zero-copy flow: prepare_multimodal_payload returns exact 64-byte-aligned ranges.
        let ranges = lease
            .prepare_multimodal_payload(&tokens, &[spec0, spec1])
            .expect("prepare_multimodal_payload succeeds");
        assert_eq!(ranges, vec![192..210, 256..268]);
        assert!(lease.is_multimodal());
        assert_eq!(lease.staged_token_count(), 7);

        let img0_bytes: Vec<u8> = (0u8..18).collect();
        let img1_bytes: Vec<u8> = (100u8..112).collect();
        lease.as_mut_slice()[ranges[0].clone()].copy_from_slice(&img0_bytes);
        lease.as_mut_slice()[ranges[1].clone()].copy_from_slice(&img1_bytes);

        // Re-committing descriptors with updated hash preserves already-written zero-copy pixels.
        let updated_spec0 = MediaItemWriteSpec {
            content_hash: [0x5Au8; 16],
            ..spec0
        };
        let ranges_again = lease
            .prepare_multimodal_payload(&tokens, &[updated_spec0, spec1])
            .expect("re-commit succeeds");
        assert_eq!(ranges_again, ranges);
        assert_eq!(&lease.as_mut_slice()[192..210], img0_bytes.as_slice());
        assert_eq!(&lease.as_mut_slice()[256..268], img1_bytes.as_slice());

        // Convenience write_multimodal_payload writes header, tokens, descs, and pixels together.
        let written = lease
            .write_multimodal_payload(&tokens, &[(spec0, &img0_bytes), (spec1, &img1_bytes)])
            .expect("write_multimodal_payload succeeds");
        assert_eq!(written, 268);

        let raw_ptr = backing.as_ptr().cast::<u8>();
        let hdr = unsafe { ptr::read(raw_ptr.cast::<sys::warp_media_payload_header_t>()) };
        assert_eq!(hdr.struct_size, 32);
        assert_eq!(hdr.magic, sys::WARP_MEDIA_PAYLOAD_MAGIC);
        assert_eq!(hdr.token_count, 7);
        assert_eq!(hdr.item_count, 2);
        assert_eq!(hdr.tokens_byte_offset, 32);
        assert_eq!(hdr.items_byte_offset, 64);
        assert_eq!(hdr.total_payload_bytes, 268);

        let raw_slice = unsafe { std::slice::from_raw_parts(raw_ptr, written) };
        // Padding between tokens (60..64), descs (176..192), and items (210..256) must be zeroed.
        assert_eq!(&raw_slice[60..64], &[0u8; 4]);
        assert_eq!(&raw_slice[176..192], &[0u8; 16]);
        assert_eq!(&raw_slice[210..256], &[0u8; 46]);

        let desc0 = unsafe { ptr::read(raw_ptr.add(64).cast::<sys::warp_media_item_desc_t>()) };
        assert_eq!(desc0.kind, sys::WARP_MEDIA_IMAGE_RGB8 as u32);
        assert_eq!(desc0.token_offset, 3);
        assert_eq!(desc0.token_count, 2);
        assert_eq!((desc0.dim0, desc0.dim1, desc0.dim2), (2, 3, 3));
        assert_eq!(desc0.byte_offset, 192);
        assert_eq!(desc0.byte_length, 18);
        assert_eq!(desc0.content_hash_lo, 0x0807_0605_0403_0201);
        assert_eq!(desc0.content_hash_hi, 0x1817_1615_1413_1211);

        let desc1 =
            unsafe { ptr::read(raw_ptr.add(64 + 56).cast::<sys::warp_media_item_desc_t>()) };
        assert_eq!(desc1.token_offset, 5);
        assert_eq!(desc1.token_count, 1);
        assert_eq!(desc1.byte_offset, 256);
        assert_eq!(desc1.byte_length, 12);
        assert_eq!(desc1.content_hash_lo, 0x2010_FFEE_DDCC_BBAA);
        assert_eq!(desc1.content_hash_hi, 0xA090_8070_6050_4030);
        assert_eq!(&raw_slice[192..210], img0_bytes.as_slice());
        assert_eq!(&raw_slice[256..268], img1_bytes.as_slice());

        // Negative validation tests.
        assert!(
            lease
                .prepare_multimodal_payload(&[], &[spec0])
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .prepare_multimodal_payload(&tokens, &[])
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .prepare_multimodal_payload(
                    &tokens,
                    &[MediaItemWriteSpec {
                        token_offset: 6,
                        token_count: 2,
                        ..spec0
                    }],
                )
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .prepare_multimodal_payload(&tokens, &[MediaItemWriteSpec { dim2: 4, ..spec0 }],)
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .prepare_multimodal_payload(
                    &tokens,
                    &[MediaItemWriteSpec {
                        byte_length: 19,
                        ..spec0
                    }],
                )
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .write_multimodal_payload(&tokens, &[(spec0, &[0u8; 17])])
                .unwrap_err()
                .is_invalid_arg()
        );
        // Layout overflow check.
        assert!(StagingLease::multimodal_payload_layout(usize::MAX, &[1]).is_none());
        assert!(StagingLease::multimodal_payload_layout(4, &[usize::MAX]).is_none());

        // Switching the same lease back to plain i32 tokens clears `is_multimodal()`.
        lease.write_i32_slice(&tokens).expect("write_i32_slice ok");
        assert!(!lease.is_multimodal());

        lease.disarm();
    }

    #[test]
    fn prepare_multimodal_payload_rejects_overlapping_and_unsorted_spans() {
        let engine = WarpEngine::new_dangling_for_test(0x7001);
        let mut backing = vec![Aligned64 { _bytes: [0u8; 64] }; 8];
        let mut lease = StagingLease {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(10),
            data: NonNull::new(backing.as_mut_ptr().cast::<u8>()).unwrap(),
            capacity_bytes: (backing.len() * 64) as u64,
            staged_token_count: 0,
            staged_multimodal: false,
            staged_tokens_byte_offset: 0,
        };

        let tokens = [2, 105, 255_999, 258_880, 258_880, 258_882, 106];
        let make_spec = |token_offset: u32, token_count: u32| MediaItemWriteSpec {
            kind: MediaKind::ImageRgb8,
            token_offset,
            token_count,
            dim0: 1,
            dim1: 1,
            dim2: 3,
            byte_length: 3,
            content_hash: [0x22; 16],
        };

        // Overlapping: [3, 5) followed by [4, 5).
        let overlap_err = lease
            .prepare_multimodal_payload(&tokens, &[make_spec(3, 2), make_spec(4, 1)])
            .expect_err("overlapping token spans must be rejected");
        assert_eq!(overlap_err.status(), sys::WARP_ERR_INVALID_ARG);

        // Unsorted: [5, 6) followed by [3, 5).
        let unsorted_err = lease
            .prepare_multimodal_payload(&tokens, &[make_spec(5, 1), make_spec(3, 2)])
            .expect_err("unsorted token spans must be rejected");
        assert_eq!(unsorted_err.status(), sys::WARP_ERR_INVALID_ARG);

        // Identical span start: [2, 3) followed by [2, 3).
        let dup_err = lease
            .prepare_multimodal_payload(&tokens, &[make_spec(2, 1), make_spec(2, 1)])
            .expect_err("duplicate token spans must be rejected");
        assert_eq!(dup_err.status(), sys::WARP_ERR_INVALID_ARG);

        lease.disarm();
    }

    #[test]
    fn multimodal_audio_pcm16k_mel128_interleaved_and_validation() {
        let engine = WarpEngine::new_dangling_for_test(0x7002);
        let mut backing = vec![
            Aligned64 {
                _bytes: [0xA5u8; 64]
            };
            128
        ];
        let mut lease = StagingLease {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(12),
            data: NonNull::new(backing.as_mut_ptr().cast::<u8>()).unwrap(),
            capacity_bytes: (backing.len() * 64) as u64,
            staged_token_count: 0,
            staged_multimodal: false,
            staged_tokens_byte_offset: 0,
        };

        // 1. Standalone AUDIO_PCM16K zero-copy staging with sentinel pre-fill and re-commit.
        let tokens_pcm = [2, 105, 256_000, 258_881, 258_883, 106];
        let pcm_samples: [f32; 5] = [0.25, -0.5, 0.75, -1.0, 0.125];
        let pcm_bytes: Vec<u8> = pcm_samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let pcm_hash = [0x11u8; 16];
        let pcm_spec = MediaItemWriteSpec {
            kind: MediaKind::AudioPcm16k,
            token_offset: 3,
            token_count: 1,
            dim0: 5,
            dim1: 1,
            dim2: 4,
            byte_length: 20,
            content_hash: pcm_hash,
        };

        let ranges = lease
            .prepare_multimodal_payload(&tokens_pcm, &[pcm_spec])
            .expect("AUDIO_PCM16K prepare succeeds");
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].start % MULTIMODAL_ITEM_ALIGN, 0);
        assert_eq!(ranges[0].len(), 20);
        // Sentinel bytes inside item range must remain untouched until caller writes them.
        assert!(
            lease.as_mut_slice()[ranges[0].clone()]
                .iter()
                .all(|&b| b == 0xA5)
        );
        lease.as_mut_slice()[ranges[0].clone()].copy_from_slice(&pcm_bytes);

        let updated_pcm_spec = MediaItemWriteSpec {
            content_hash: [0x22u8; 16],
            ..pcm_spec
        };
        let ranges_recommit = lease
            .prepare_multimodal_payload(&tokens_pcm, &[updated_pcm_spec])
            .expect("AUDIO_PCM16K re-commit succeeds");
        assert_eq!(ranges_recommit, ranges);
        assert_eq!(
            &lease.as_mut_slice()[ranges[0].clone()],
            pcm_bytes.as_slice()
        );

        let raw_ptr = backing.as_ptr().cast::<u8>();
        let hdr = unsafe { ptr::read(raw_ptr.cast::<sys::warp_media_payload_header_t>()) };
        assert_eq!(hdr.magic, sys::WARP_MEDIA_PAYLOAD_MAGIC);
        assert_eq!(hdr.token_count, 6);
        assert_eq!(hdr.item_count, 1);
        let desc = unsafe {
            ptr::read(
                raw_ptr
                    .add(hdr.items_byte_offset as usize)
                    .cast::<sys::warp_media_item_desc_t>(),
            )
        };
        assert_eq!(desc.kind, sys::WARP_MEDIA_AUDIO_PCM16K as u32);
        assert_eq!((desc.dim0, desc.dim1, desc.dim2), (5, 1, 4));
        assert_eq!(desc.byte_offset, ranges[0].start as u64);
        assert_eq!(desc.byte_length, 20);
        assert_eq!(desc.content_hash_lo, u64::from_le_bytes([0x22; 8]));
        assert_eq!(desc.content_hash_hi, u64::from_le_bytes([0x22; 8]));

        // 2. Standalone AUDIO_MEL128 (2 frames * 128 bins * 4 bytes = 1024 bytes).
        backing.fill(Aligned64 { _bytes: [0xA5; 64] });
        let mel_frames = 2u32;
        let mel_byte_len = (mel_frames as usize) * 128 * 4;
        let mel_bytes: Vec<u8> = (0..mel_byte_len).map(|i| (i & 0xFF) as u8).collect();
        let mel_spec = MediaItemWriteSpec {
            kind: MediaKind::AudioMel128,
            token_offset: 3,
            token_count: 1,
            dim0: mel_frames,
            dim1: 128,
            dim2: 4,
            byte_length: mel_byte_len as u64,
            content_hash: [0x33; 16],
        };
        let written_mel = lease
            .write_multimodal_payload(&tokens_pcm, &[(mel_spec, &mel_bytes)])
            .expect("AUDIO_MEL128 write succeeds");
        let mel_hdr = unsafe { ptr::read(raw_ptr.cast::<sys::warp_media_payload_header_t>()) };
        assert_eq!(mel_hdr.total_payload_bytes as usize, written_mel);
        let mel_desc = unsafe {
            ptr::read(
                raw_ptr
                    .add(mel_hdr.items_byte_offset as usize)
                    .cast::<sys::warp_media_item_desc_t>(),
            )
        };
        assert_eq!(mel_desc.kind, sys::WARP_MEDIA_AUDIO_MEL128 as u32);
        assert_eq!((mel_desc.dim0, mel_desc.dim1, mel_desc.dim2), (2, 128, 4));
        assert_eq!(mel_desc.byte_offset as usize % MULTIMODAL_ITEM_ALIGN, 0);
        assert_eq!(mel_desc.byte_length, mel_byte_len as u64);
        let mel_slice = unsafe {
            std::slice::from_raw_parts(raw_ptr.add(mel_desc.byte_offset as usize), mel_byte_len)
        };
        assert_eq!(mel_slice, mel_bytes.as_slice());

        // 3. Interleaved ImageRgb8 + AudioPcm16k in ascending disjoint spans with 64B alignment.
        backing.fill(Aligned64 { _bytes: [0xA5; 64] });
        let mixed_tokens = [
            2, 105, 255_999, 258_880, 258_880, 258_882, 256_000, 258_881, 258_883, 106,
        ];
        let img_spec = MediaItemWriteSpec {
            kind: MediaKind::ImageRgb8,
            token_offset: 3,
            token_count: 2,
            dim0: 2,
            dim1: 3,
            dim2: 3,
            byte_length: 18,
            content_hash: [0x44; 16],
        };
        let mixed_pcm_spec = MediaItemWriteSpec {
            kind: MediaKind::AudioPcm16k,
            token_offset: 7,
            token_count: 1,
            dim0: 5,
            dim1: 1,
            dim2: 4,
            byte_length: 20,
            content_hash: [0x55; 16],
        };
        let mixed_ranges = lease
            .prepare_multimodal_payload(&mixed_tokens, &[img_spec, mixed_pcm_spec])
            .expect("interleaved ImageRgb8 + AudioPcm16k prepare succeeds");
        assert_eq!(mixed_ranges.len(), 2);
        assert_eq!(mixed_ranges[0].start % MULTIMODAL_ITEM_ALIGN, 0);
        assert_eq!(mixed_ranges[1].start % MULTIMODAL_ITEM_ALIGN, 0);
        assert!(mixed_ranges[1].start >= mixed_ranges[0].end);
        assert_eq!(mixed_ranges[0].len(), 18);
        assert_eq!(mixed_ranges[1].len(), 20);
        // Zeroed inter-item alignment padding (no 0xA5 sentinel leakage).
        let pad_between = &lease.as_mut_slice()[mixed_ranges[0].end..mixed_ranges[1].start];
        assert!(!pad_between.is_empty());
        assert!(pad_between.iter().all(|&b| b == 0));

        let img_data: Vec<u8> = (10u8..28).collect();
        lease.as_mut_slice()[mixed_ranges[0].clone()].copy_from_slice(&img_data);
        lease.as_mut_slice()[mixed_ranges[1].clone()].copy_from_slice(&pcm_bytes);
        // Re-commit preserves both item buffers zero-copy.
        let recom_mixed = lease
            .prepare_multimodal_payload(&mixed_tokens, &[img_spec, mixed_pcm_spec])
            .expect("mixed re-commit succeeds");
        assert_eq!(recom_mixed, mixed_ranges);
        assert_eq!(
            &lease.as_mut_slice()[mixed_ranges[0].clone()],
            img_data.as_slice()
        );
        assert_eq!(
            &lease.as_mut_slice()[mixed_ranges[1].clone()],
            pcm_bytes.as_slice()
        );

        let m_hdr = unsafe { ptr::read(raw_ptr.cast::<sys::warp_media_payload_header_t>()) };
        let m_desc0 = unsafe {
            ptr::read(
                raw_ptr
                    .add(m_hdr.items_byte_offset as usize)
                    .cast::<sys::warp_media_item_desc_t>(),
            )
        };
        let m_desc1 = unsafe {
            ptr::read(
                raw_ptr
                    .add(
                        m_hdr.items_byte_offset as usize + size_of::<sys::warp_media_item_desc_t>(),
                    )
                    .cast::<sys::warp_media_item_desc_t>(),
            )
        };
        assert_eq!(m_desc0.kind, sys::WARP_MEDIA_IMAGE_RGB8 as u32);
        assert_eq!(m_desc1.kind, sys::WARP_MEDIA_AUDIO_PCM16K as u32);

        // 4. Negative rejections for AUDIO_PCM16K, AUDIO_MEL128, and unsorted mixed spans.
        let invalid_specs = [
            MediaItemWriteSpec {
                dim0: 0,
                byte_length: 0,
                ..pcm_spec
            },
            MediaItemWriteSpec {
                dim1: 0,
                byte_length: 0,
                ..pcm_spec
            },
            MediaItemWriteSpec {
                dim1: 2,
                byte_length: 40,
                ..pcm_spec
            },
            MediaItemWriteSpec {
                dim2: 3,
                byte_length: 15,
                ..pcm_spec
            },
            MediaItemWriteSpec {
                byte_length: 24,
                ..pcm_spec
            },
            MediaItemWriteSpec {
                dim0: 0,
                byte_length: 0,
                ..mel_spec
            },
            MediaItemWriteSpec {
                dim1: 64,
                byte_length: 512,
                ..mel_spec
            },
            MediaItemWriteSpec {
                dim1: 127,
                byte_length: 2 * 127 * 4,
                ..mel_spec
            },
            MediaItemWriteSpec {
                dim2: 2,
                byte_length: 2 * 128 * 2,
                ..mel_spec
            },
            MediaItemWriteSpec {
                byte_length: (mel_byte_len + 4) as u64,
                ..mel_spec
            },
        ];
        for bad in invalid_specs {
            assert_eq!(
                lease
                    .prepare_multimodal_payload(&tokens_pcm, &[bad])
                    .unwrap_err()
                    .status(),
                sys::WARP_ERR_INVALID_ARG
            );
        }

        // Unsorted interleaved ImageRgb8 + AudioPcm16k spans must be rejected.
        assert_eq!(
            lease
                .prepare_multimodal_payload(&mixed_tokens, &[mixed_pcm_spec, img_spec])
                .unwrap_err()
                .status(),
            sys::WARP_ERR_INVALID_ARG
        );
        // Overlapping ImageRgb8 [3,5) + AudioPcm16k [4,5) must be rejected.
        let overlapping_pcm = MediaItemWriteSpec {
            token_offset: 4,
            ..mixed_pcm_spec
        };
        assert_eq!(
            lease
                .prepare_multimodal_payload(&mixed_tokens, &[img_spec, overlapping_pcm])
                .unwrap_err()
                .status(),
            sys::WARP_ERR_INVALID_ARG
        );
        // Slice length mismatch in write_multimodal_payload must be rejected.
        assert_eq!(
            lease
                .write_multimodal_payload(&tokens_pcm, &[(pcm_spec, &pcm_bytes[..16])])
                .unwrap_err()
                .status(),
            sys::WARP_ERR_INVALID_ARG
        );

        lease.disarm();
    }

    #[test]
    fn submit_validates_multimodal_flag_and_staging_lease_contract() {
        let engine = WarpEngine::new_dangling_for_test(0x8000);
        let mut backing = vec![Aligned64 { _bytes: [0u8; 64] }; 8];

        // 1. Flag set without a staging lease -> rejected before C++.
        let mm_req = WarpRequest::generate_multimodal(10, "gemma4:26b");
        let err = engine
            .submit(&mm_req, None, None)
            .expect_err("multimodal flag without lease must fail");
        assert!(err.error.is_invalid_arg());

        // 2. Flag set with a non-multimodal staging lease -> rejected & returns lease intact.
        let mut plain_lease = StagingLease {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(11),
            data: NonNull::new(backing.as_mut_ptr().cast::<u8>()).unwrap(),
            capacity_bytes: (backing.len() * 64) as u64,
            staged_token_count: 0,
            staged_multimodal: false,
            staged_tokens_byte_offset: 0,
        };
        plain_lease.write_i32_slice(&[2, 105, 106]).unwrap();
        let mut err = engine
            .submit(&mm_req, Some(plain_lease), None)
            .expect_err("multimodal flag with non-multimodal lease must fail");
        assert!(err.error.is_invalid_arg());
        let mut lease = err.staging_lease.take().expect("lease returned intact");

        // 3. Multimodal-staged lease submitted WITHOUT WARP_REQ_FLAG_MULTIMODAL_PAYLOAD -> rejected.
        let spec = MediaItemWriteSpec {
            kind: MediaKind::ImageRgb8,
            token_offset: 1,
            token_count: 1,
            dim0: 1,
            dim1: 1,
            dim2: 3,
            byte_length: 3,
            content_hash: [0x11; 16],
        };
        lease
            .write_multimodal_payload(&[2, 258_880, 106], &[(spec, &[1, 2, 3])])
            .unwrap();
        let text_req = WarpRequest::generate(11, "gemma4:26b", &[]);
        let mut err = engine
            .submit(&text_req, Some(lease), None)
            .expect_err("multimodal lease without multimodal flag must fail");
        assert!(err.error.is_invalid_arg());
        let lease = err.staging_lease.take().expect("lease returned intact");

        // 4. Multimodal flag combined with WARP_TASK_CLASSIFY -> rejected.
        let mut cls_req = WarpRequest::classify(12, "pplx", 3);
        cls_req.flags = sys::WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
        let mut err = engine
            .submit(&cls_req, Some(lease), None)
            .expect_err("multimodal flag on classify task must fail");
        assert!(err.error.is_invalid_arg());
        let mut lease = err.staging_lease.take().expect("lease returned intact");

        // 5. Mismatched prompt_token_count -> rejected.
        let mut bad_count_req = WarpRequest::generate_multimodal(13, "gemma4:26b");
        bad_count_req.prompt_token_count = 99;
        let mut err = engine
            .submit(&bad_count_req, Some(lease), None)
            .expect_err("mismatched prompt_token_count must fail");
        assert!(err.error.is_invalid_arg());
        lease = err.staging_lease.take().expect("lease returned intact");

        lease.disarm();
    }

    #[test]
    fn write_embed_batch_payload_text_only_multimodal_and_validation() {
        let engine = WarpEngine::new_dangling_for_test(0x9000);
        // Sentinel pre-fill with 0xA5 so any unzeroed padding gap is caught immediately.
        let mut backing = vec![
            Aligned64 {
                _bytes: [0xA5u8; 64]
            };
            32
        ];
        let mut lease = StagingLease {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(15),
            data: NonNull::new(backing.as_mut_ptr().cast::<u8>()).unwrap(),
            capacity_bytes: (backing.len() * 64) as u64,
            staged_token_count: 99,
            staged_multimodal: true,
            staged_tokens_byte_offset: 32,
        };

        // 1. Text-only batch of 2 sequences.
        let text_tokens = [2, 10, 20, 1, 2, 30, 1];
        let text_offsets = [0u32, 4, 7];
        lease
            .write_embed_batch_payload(&text_tokens, &text_offsets, &[])
            .expect("text-only embed payload write succeeds");
        assert_eq!(lease.staged_token_count(), 0);
        assert!(!lease.is_multimodal());

        let raw_ptr = backing.as_ptr().cast::<u8>();
        let hdr = unsafe { ptr::read(raw_ptr.cast::<sys::warp_embed_payload_header_t>()) };
        assert_eq!(hdr.struct_size, 48);
        assert_eq!(hdr.magic, sys::WARP_EMBED_PAYLOAD_MAGIC);
        assert_eq!(hdr.batch_size, 2);
        assert_eq!(hdr.total_tokens, 7);
        assert_eq!(hdr.item_count, 0);
        assert_eq!(hdr.tokens_byte_offset, 48);
        assert_eq!(hdr.seq_offsets_byte_offset, 48 + 7 * 4);
        assert_eq!(hdr.items_byte_offset, 0);
        assert_eq!(hdr.item_seq_indices_byte_offset, 0);
        assert_eq!(hdr.reserved, 0);
        assert_eq!(hdr.total_payload_bytes, (48 + 7 * 4 + 3 * 4) as u64);

        let raw_text =
            unsafe { std::slice::from_raw_parts(raw_ptr, hdr.total_payload_bytes as usize) };
        let read_i32s = |slice: &[u8], off: u32, len: usize| -> Vec<i32> {
            (0..len)
                .map(|i| {
                    let s = off as usize + i * 4;
                    i32::from_ne_bytes(slice[s..s + 4].try_into().unwrap())
                })
                .collect()
        };
        let read_u32s = |slice: &[u8], off: u32, len: usize| -> Vec<u32> {
            (0..len)
                .map(|i| {
                    let s = off as usize + i * 4;
                    u32::from_ne_bytes(slice[s..s + 4].try_into().unwrap())
                })
                .collect()
        };
        assert_eq!(read_i32s(raw_text, hdr.tokens_byte_offset, 7), text_tokens);
        assert_eq!(
            read_u32s(raw_text, hdr.seq_offsets_byte_offset, 3),
            text_offsets
        );

        // 2. Batched multimodal payload (seq 0: image, seq 1: audio mel128).
        // Total tokens = 9, seq_offsets len = 3 => 48 + 36 + 12 = 96 (aligned to 8).
        // Make total tokens = 10 => 48 + 40 + 12 = 100 -> +4 bytes zero padding to 104 for 8B items!
        backing.fill(Aligned64 { _bytes: [0xA5; 64] });
        let mm_tokens = [
            2, 255_999, 258_880, 258_880, 258_882, 1, 2, 256_000, 258_881, 1,
        ];
        let mm_offsets = [0u32, 6, 10];
        let img_bytes: Vec<u8> = (0u8..18).collect();
        let mel_bytes: Vec<u8> = (0..(128 * 4)).map(|i| (i & 0xFF) as u8).collect();
        let item0 = EmbedMediaItemWriteSpec {
            seq_index: 0,
            spec: MediaItemWriteSpec {
                kind: MediaKind::ImageRgb8,
                token_offset: 2,
                token_count: 2,
                dim0: 2,
                dim1: 3,
                dim2: 3,
                byte_length: 18,
                content_hash: [0x11; 16],
            },
        };
        let item1 = EmbedMediaItemWriteSpec {
            seq_index: 1,
            spec: MediaItemWriteSpec {
                kind: MediaKind::AudioMel128,
                token_offset: 2,
                token_count: 1,
                dim0: 1,
                dim1: 128,
                dim2: 4,
                byte_length: (128 * 4) as u64,
                content_hash: [0x22; 16],
            },
        };

        let expected_layout = StagingLease::embed_batch_payload_layout(
            2,
            mm_tokens.len(),
            &[img_bytes.len(), mel_bytes.len()],
        )
        .expect("layout must succeed");
        assert_eq!(expected_layout.tokens_byte_offset, 48);
        assert_eq!(expected_layout.seq_offsets_byte_offset, 88);
        // 88 + 12 = 100 -> aligned to 8 = 104.
        assert_eq!(expected_layout.items_byte_offset, 104);
        // 104 + 2 * 56 = 216.
        assert_eq!(expected_layout.item_seq_indices_byte_offset, 216);
        // 216 + 8 = 224 -> aligned to 64 = 256; 256 + 18 = 274 -> aligned to 64 = 320.
        assert_eq!(expected_layout.item_byte_offsets, vec![256, 320]);
        assert_eq!(expected_layout.total_payload_bytes, 320 + 512);

        lease
            .write_embed_batch_payload(
                &mm_tokens,
                &mm_offsets,
                &[(item0, &img_bytes), (item1, &mel_bytes)],
            )
            .expect("multimodal embed payload write succeeds");

        let m_hdr = unsafe { ptr::read(raw_ptr.cast::<sys::warp_embed_payload_header_t>()) };
        assert_eq!(m_hdr.struct_size, 48);
        assert_eq!(m_hdr.magic, sys::WARP_EMBED_PAYLOAD_MAGIC);
        assert_eq!(m_hdr.batch_size, 2);
        assert_eq!(m_hdr.total_tokens, 10);
        assert_eq!(m_hdr.item_count, 2);
        assert_eq!(m_hdr.tokens_byte_offset, 48);
        assert_eq!(m_hdr.seq_offsets_byte_offset, 88);
        assert_eq!(m_hdr.items_byte_offset, 104);
        assert_eq!(m_hdr.item_seq_indices_byte_offset, 216);
        assert_eq!(m_hdr.reserved, 0);
        assert_eq!(m_hdr.total_payload_bytes, (320 + 512) as u64);

        let raw_mm =
            unsafe { std::slice::from_raw_parts(raw_ptr, m_hdr.total_payload_bytes as usize) };
        // Inter-section alignment padding must be zeroed (no 0xA5 sentinel leakage).
        assert_eq!(&raw_mm[100..104], &[0u8; 4]);
        assert_eq!(&raw_mm[224..256], &[0u8; 32]);
        assert_eq!(&raw_mm[274..320], &[0u8; 46]);

        assert_eq!(
            read_u32s(raw_mm, m_hdr.item_seq_indices_byte_offset, 2),
            vec![0, 1]
        );
        let d0 = unsafe { ptr::read(raw_ptr.add(104).cast::<sys::warp_media_item_desc_t>()) };
        let d1 = unsafe { ptr::read(raw_ptr.add(104 + 56).cast::<sys::warp_media_item_desc_t>()) };
        assert_eq!(d0.kind, sys::WARP_MEDIA_IMAGE_RGB8 as u32);
        assert_eq!(d0.byte_offset, 256);
        assert_eq!(d0.byte_length, 18);
        assert_eq!(d1.kind, sys::WARP_MEDIA_AUDIO_MEL128 as u32);
        assert_eq!(d1.byte_offset, 320);
        assert_eq!(d1.byte_length, 512);
        assert_eq!(&raw_mm[256..274], img_bytes.as_slice());
        assert_eq!(&raw_mm[320..832], mel_bytes.as_slice());

        // 3. Negative checks.
        assert!(
            lease
                .write_embed_batch_payload(&mm_tokens, &[0], &[])
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .write_embed_batch_payload(&mm_tokens, &[1, 10], &[])
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .write_embed_batch_payload(&mm_tokens, &[0, 9], &[])
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .write_embed_batch_payload(&mm_tokens, &[0, 5, 5, 10], &[])
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .write_embed_batch_payload(&mm_tokens, &[0, 6, 4, 10], &[])
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .write_embed_batch_payload(
                    &mm_tokens,
                    &mm_offsets,
                    &[(
                        EmbedMediaItemWriteSpec {
                            seq_index: 2,
                            ..item0
                        },
                        &img_bytes
                    )],
                )
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .write_embed_batch_payload(
                    &mm_tokens,
                    &mm_offsets,
                    &[(
                        EmbedMediaItemWriteSpec {
                            seq_index: 0,
                            spec: MediaItemWriteSpec {
                                token_offset: 5,
                                token_count: 2,
                                ..item0.spec
                            },
                        },
                        &img_bytes,
                    )],
                )
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .write_embed_batch_payload(
                    &mm_tokens,
                    &mm_offsets,
                    &[(
                        EmbedMediaItemWriteSpec {
                            seq_index: 0,
                            spec: MediaItemWriteSpec {
                                token_count: 0,
                                ..item0.spec
                            },
                        },
                        &img_bytes,
                    )],
                )
                .unwrap_err()
                .is_invalid_arg()
        );
        assert!(
            lease
                .write_embed_batch_payload(&mm_tokens, &mm_offsets, &[(item0, &img_bytes[..17])],)
                .unwrap_err()
                .is_invalid_arg()
        );
        // Overlapping spans in same sequence rejected.
        let overlap_item = EmbedMediaItemWriteSpec {
            seq_index: 0,
            spec: MediaItemWriteSpec {
                token_offset: 3,
                token_count: 1,
                ..item0.spec
            },
        };
        assert!(
            lease
                .write_embed_batch_payload(
                    &mm_tokens,
                    &mm_offsets,
                    &[(item0, &img_bytes), (overlap_item, &img_bytes)],
                )
                .unwrap_err()
                .is_invalid_arg()
        );
        // Capacity overflow rejected.
        let big_tokens = vec![1i32; 1024];
        assert!(
            lease
                .write_embed_batch_payload(&big_tokens, &[0, 1024], &[])
                .unwrap_err()
                .is_invalid_arg()
        );

        lease.disarm();
    }

    #[test]
    fn output_slab_as_embed_f32_validates_contract() {
        let engine = WarpEngine::new_dangling_for_test(0x9001);
        let embeds = [0.5f32, -0.5, 0.5, 0.5];

        let mut ok_guard = OutputSlabGuard {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(1),
            data: embeds.as_ptr().cast::<c_void>(),
            bytes: (embeds.len() * size_of::<f32>()) as u32,
            kind: sys::WARP_SLAB_EMBED as u8,
        };
        assert_eq!(ok_guard.as_embed_f32().unwrap(), &embeds);
        ok_guard.handle = None;

        let mut bad_kind = OutputSlabGuard {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(2),
            data: embeds.as_ptr().cast::<c_void>(),
            bytes: 16,
            kind: sys::WARP_SLAB_CLASSIFY as u8,
        };
        assert_eq!(
            bad_kind.as_embed_f32().unwrap_err().status(),
            sys::WARP_ERR_INVALID_ARG
        );
        bad_kind.handle = None;

        let mut null_ptr = OutputSlabGuard {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(3),
            data: ptr::null(),
            bytes: 16,
            kind: sys::WARP_SLAB_EMBED as u8,
        };
        assert_eq!(
            null_ptr.as_embed_f32().unwrap_err().status(),
            sys::WARP_ERR_INTERNAL
        );
        null_ptr.handle = None;

        let mut unaligned = OutputSlabGuard {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(4),
            data: unsafe { embeds.as_ptr().cast::<u8>().add(1).cast::<c_void>() },
            bytes: 8,
            kind: sys::WARP_SLAB_EMBED as u8,
        };
        assert_eq!(
            unaligned.as_embed_f32().unwrap_err().status(),
            sys::WARP_ERR_INTERNAL
        );
        unaligned.handle = None;

        let mut bad_len = OutputSlabGuard {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(5),
            data: embeds.as_ptr().cast::<c_void>(),
            bytes: 10,
            kind: sys::WARP_SLAB_EMBED as u8,
        };
        assert_eq!(
            bad_len.as_embed_f32().unwrap_err().status(),
            sys::WARP_ERR_FORMAT
        );
        bad_len.handle = None;
    }

    #[test]
    fn submit_validates_embed_task_contract() {
        let engine = WarpEngine::new_dangling_for_test(0x9002);
        let mut backing = vec![Aligned64 { _bytes: [0u8; 64] }; 8];

        // 1. Embed task without a staging lease -> rejected before C++.
        let emb_req = WarpRequest::embed(20, "embed-model", 256);
        let err = engine
            .submit(&emb_req, None, None)
            .expect_err("embed task without staging lease must fail");
        assert!(err.error.is_invalid_arg());

        // 2. Embed task combined with WARP_REQ_FLAG_MULTIMODAL_PAYLOAD -> rejected.
        let mut lease = StagingLease {
            engine: Arc::clone(&engine),
            handle: NonZeroU64::new(21),
            data: NonNull::new(backing.as_mut_ptr().cast::<u8>()).unwrap(),
            capacity_bytes: (backing.len() * 64) as u64,
            staged_token_count: 0,
            staged_multimodal: false,
            staged_tokens_byte_offset: 0,
        };
        lease
            .write_embed_batch_payload(&[2, 10, 1], &[0, 3], &[])
            .unwrap();
        let mut bad_flag_req = WarpRequest::embed(21, "embed-model", 768);
        bad_flag_req.flags = sys::WARP_REQ_FLAG_MULTIMODAL_PAYLOAD;
        let mut err = engine
            .submit(&bad_flag_req, Some(lease), None)
            .expect_err("embed task with multimodal flag must fail");
        assert!(err.error.is_invalid_arg());
        let mut lease = err.staging_lease.take().expect("lease returned intact");
        lease.disarm();
    }
}
