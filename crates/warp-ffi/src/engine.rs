use std::any::Any;
use std::collections::HashMap;
use std::ffi::{CString, c_int, c_void};
use std::mem::{align_of, size_of};
use std::num::NonZeroU64;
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
        }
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

        let (prompt_ptr, prompt_count) = if req.task_kind == sys::WARP_TASK_CLASSIFY {
            let count = if req.prompt_token_count > 0 {
                req.prompt_token_count
            } else {
                staging_lease.as_ref().map_or(0, |l| l.staged_token_count)
            };
            (ptr::null(), count)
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
        Ok(base_ptr.cast::<i32>() as *const i32)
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
        if self.kind != sys::WARP_SLAB_CLASSIFY as u8 {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INVALID_ARG,
                "output slab kind is not WARP_SLAB_CLASSIFY",
            ));
        }
        if self.data.is_null() {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INTERNAL,
                "classify output slab pointer is null",
            ));
        }
        if !(self.data as usize).is_multiple_of(align_of::<f32>()) {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_INTERNAL,
                "classify output slab pointer is not 4-byte aligned",
            ));
        }
        if !(self.bytes as usize).is_multiple_of(size_of::<f32>()) {
            return Err(WarpError::with_detail(
                sys::WARP_ERR_FORMAT,
                "classify output slab byte length is not a multiple of 4",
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
}
