use std::any::Any;
use std::ffi::{CStr, CString, c_char, c_void};
use std::mem::size_of;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use llguidance::ffi;

#[repr(transparent)]
struct AnchorPtr(*const c_void);

// SAFETY: Static table holds immutable C function pointers used solely to anchor linker symbols.
unsafe impl Sync for AnchorPtr {}

/// Pins all 11 `llg_*` symbols imported by `libwarp_llg_controller.a` / `libwarp_core.a`
/// so GNU `ld` pulls them out of `libllguidance.rlib` before scanning C++ static archives
/// in both debug and `--release` (`--gc-sections`) builds.
#[used]
static LLG_FFI_ANCHORS: [AnchorPtr; 11] = [
    AnchorPtr(ffi::llg_free_matcher as *const c_void),
    AnchorPtr(ffi::llg_matcher_compute_ff_tokens as *const c_void),
    AnchorPtr(ffi::llg_matcher_compute_mask_into as *const c_void),
    AnchorPtr(ffi::llg_matcher_consume_token as *const c_void),
    AnchorPtr(ffi::llg_matcher_consume_tokens as *const c_void),
    AnchorPtr(ffi::llg_matcher_get_error as *const c_void),
    AnchorPtr(ffi::llg_matcher_get_mask_byte_size as *const c_void),
    AnchorPtr(ffi::llg_matcher_is_error as *const c_void),
    AnchorPtr(ffi::llg_matcher_is_stopped as *const c_void),
    AnchorPtr(ffi::llg_matcher_rollback as *const c_void),
    AnchorPtr(ffi::llg_matcher_validate_tokens as *const c_void),
];

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ffi::LlgTokenizer>();
    assert_send_sync::<ffi::LlgMatcher>();
};

fn read_error_buf(buf: &[c_char]) -> String {
    // SAFETY: `llg_new_tokenizer_v2` always NUL-terminates `error_string` when len > 0.
    let cstr = unsafe { CStr::from_ptr(buf.as_ptr()) };
    cstr.to_string_lossy().into_owned()
}

pub struct LlgTokenizerHandle {
    raw: NonNull<ffi::LlgTokenizer>,
    // Dropped strictly AFTER `Drop::drop` calls `llg_free_tokenizer`.
    _callback_owner: Option<Arc<dyn Any + Send + Sync>>,
}

// SAFETY: Verified at compile time above that `ffi::LlgTokenizer: Send + Sync`.
// `LlgTokenizer` wraps an immutable `Arc<ParserFactory>` safe for concurrent `llg_new_matcher`.
// `_callback_owner` is `Send + Sync + 'static`.
unsafe impl Send for LlgTokenizerHandle {}
unsafe impl Sync for LlgTokenizerHandle {}

fn validate_token_bytes_args(
    token_lens: &[u32],
    token_bytes: &[u8],
    tok_eos_extra: &[u32],
) -> Result<(u32, u32), String> {
    let vocab_size = u32::try_from(token_lens.len())
        .map_err(|_| "token_lens length exceeds u32::MAX".to_owned())?;
    let total_bytes = token_lens
        .iter()
        .try_fold(0u32, |acc, &len| acc.checked_add(len))
        .ok_or_else(|| "sum of token_lens overflows u32".to_owned())?;
    if (total_bytes as usize) != token_bytes.len() {
        return Err(format!(
            "token_lens sum ({total_bytes}) does not match token_bytes length ({})",
            token_bytes.len()
        ));
    }
    let extra_count = u32::try_from(tok_eos_extra.len())
        .map_err(|_| "tok_eos_extra length exceeds u32::MAX".to_owned())?;
    Ok((vocab_size, extra_count))
}

impl LlgTokenizerHandle {
    pub fn from_token_bytes(
        token_lens: &[u32],
        token_bytes: &[u8],
        tok_eos: u32,
        tok_eos_extra: &[u32],
    ) -> Result<Self, String> {
        let (vocab_size, extra_count) =
            validate_token_bytes_args(token_lens, token_bytes, tok_eos_extra)?;
        let init = ffi::LlgTokenizerInitV2 {
            struct_size: size_of::<ffi::LlgTokenizerInitV2>(),
            vocab_size,
            tok_eos,
            token_lens: token_lens.as_ptr(),
            token_bytes: token_bytes.as_ptr(),
            tokenizer_json: ptr::null(),
            tokenize_assumes_string: false,
            tokenize_fn: None,
            use_approximate_greedy_tokenize_fn: true,
            tokenize_user_data: ptr::null(),
            slices: ptr::null(),
            tok_eos_extra: if tok_eos_extra.is_empty() {
                ptr::null()
            } else {
                tok_eos_extra.as_ptr()
            },
            tok_eos_extra_count: extra_count,
        };
        // SAFETY: All pointers in `init` remain valid for the duration of `llg_new_tokenizer_v2`.
        unsafe { Self::from_init_v2(&init) }
    }

    pub fn from_token_bytes_with_tokenize_fn<T: Send + Sync + 'static>(
        token_lens: &[u32],
        token_bytes: &[u8],
        tok_eos: u32,
        tok_eos_extra: &[u32],
        owner: Arc<T>,
        tokenize_fn: extern "C" fn(*const c_void, *const u8, usize, *mut u32, usize) -> usize,
        tokenize_assumes_string: bool,
    ) -> Result<Self, String> {
        let (vocab_size, extra_count) =
            validate_token_bytes_args(token_lens, token_bytes, tok_eos_extra)?;
        let user_data = Arc::as_ptr(&owner).cast::<c_void>();
        let init = ffi::LlgTokenizerInitV2 {
            struct_size: size_of::<ffi::LlgTokenizerInitV2>(),
            vocab_size,
            tok_eos,
            token_lens: token_lens.as_ptr(),
            token_bytes: token_bytes.as_ptr(),
            tokenizer_json: ptr::null(),
            tokenize_assumes_string,
            tokenize_fn: Some(tokenize_fn),
            use_approximate_greedy_tokenize_fn: false,
            tokenize_user_data: user_data,
            slices: ptr::null(),
            tok_eos_extra: if tok_eos_extra.is_empty() {
                ptr::null()
            } else {
                tok_eos_extra.as_ptr()
            },
            tok_eos_extra_count: extra_count,
        };
        // SAFETY: All slice pointers outlive `llg_new_tokenizer_v2`, and `owner` stays alive
        // inside `_callback_owner` (cloned into every derived `LlgMatcherGuard`) until freed.
        let mut handle = unsafe { Self::from_init_v2(&init)? };
        handle._callback_owner = Some(owner);
        Ok(handle)
    }

    pub fn from_tokenizer_json(
        tokenizer_json: &[u8],
        vocab_size: u32,
        tok_eos: u32,
        tok_eos_extra: &[u32],
    ) -> Result<Self, String> {
        let c_json = CString::new(tokenizer_json)
            .map_err(|_| "tokenizer_json contains interior NUL byte".to_owned())?;
        let extra_count = u32::try_from(tok_eos_extra.len())
            .map_err(|_| "tok_eos_extra length exceeds u32::MAX".to_owned())?;
        let init = ffi::LlgTokenizerInitV2 {
            struct_size: size_of::<ffi::LlgTokenizerInitV2>(),
            vocab_size,
            tok_eos,
            token_lens: ptr::null(),
            token_bytes: ptr::null(),
            tokenizer_json: c_json.as_ptr(),
            tokenize_assumes_string: false,
            tokenize_fn: None,
            use_approximate_greedy_tokenize_fn: true,
            tokenize_user_data: ptr::null(),
            slices: ptr::null(),
            tok_eos_extra: if tok_eos_extra.is_empty() {
                ptr::null()
            } else {
                tok_eos_extra.as_ptr()
            },
            tok_eos_extra_count: extra_count,
        };
        // SAFETY: `c_json` and `tok_eos_extra` outlive the `llg_new_tokenizer_v2` call.
        unsafe { Self::from_init_v2(&init) }
    }

    /// # Safety
    /// All pointers inside `init` must satisfy `llg_new_tokenizer_v2`'s safety contract
    /// (and if `tokenize_fn` is set, it and `tokenize_user_data` must be thread-safe and
    /// outlive the returned `LlgTokenizerHandle`).
    pub unsafe fn from_init_v2(init: &ffi::LlgTokenizerInitV2) -> Result<Self, String> {
        let mut err_buf = [0 as c_char; 512];
        let ptr = unsafe { ffi::llg_new_tokenizer_v2(init, err_buf.as_mut_ptr(), err_buf.len()) };
        NonNull::new(ptr)
            .map(|raw| Self {
                raw,
                _callback_owner: None,
            })
            .ok_or_else(|| read_error_buf(&err_buf))
    }

    pub fn as_ptr(&self) -> *const ffi::LlgTokenizer {
        self.raw.as_ptr()
    }

    pub fn new_matcher(
        &self,
        constraint_type: &str,
        data: &str,
    ) -> Result<LlgMatcherGuard, String> {
        LlgMatcherGuard::new(self, constraint_type, data)
    }

    pub fn new_json_schema_matcher(&self, schema: &str) -> Result<LlgMatcherGuard, String> {
        LlgMatcherGuard::new(self, "json_schema", schema)
    }

    pub fn new_lark_matcher(&self, grammar: &str) -> Result<LlgMatcherGuard, String> {
        LlgMatcherGuard::new(self, "lark", grammar)
    }

    pub fn new_regex_matcher(&self, regex: &str) -> Result<LlgMatcherGuard, String> {
        LlgMatcherGuard::new(self, "regex", regex)
    }
}

impl Drop for LlgTokenizerHandle {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was allocated by `llg_new_tokenizer_v2` and is freed once here,
        // strictly before Rust drops `self._callback_owner`.
        unsafe { ffi::llg_free_tokenizer(self.raw.as_ptr()) };
    }
}

pub struct LlgMatcherGuard {
    raw: Option<NonNull<ffi::LlgMatcher>>,
    // Dropped strictly AFTER `Drop::drop` calls `llg_free_matcher`.
    _callback_owner: Option<Arc<dyn Any + Send + Sync>>,
}

// SAFETY: Verified at compile time above that `ffi::LlgMatcher: Send + Sync`.
// All `&self` methods (`clone_matcher`, `is_error`, `is_stopped`, `mask_byte_size`) are read-only
// and safe for concurrent calls (e.g., Gate C shared template matcher cloning).
unsafe impl Send for LlgMatcherGuard {}
unsafe impl Sync for LlgMatcherGuard {}

impl LlgMatcherGuard {
    pub fn new(
        tokenizer: &LlgTokenizerHandle,
        constraint_type: &str,
        data: &str,
    ) -> Result<Self, String> {
        let c_type = CString::new(constraint_type)
            .map_err(|_| "constraint_type contains interior NUL byte".to_owned())?;
        let c_data =
            CString::new(data).map_err(|_| "grammar data contains interior NUL byte".to_owned())?;

        let mut init: ffi::LlgConstraintInit = unsafe { std::mem::zeroed() };
        ffi::llg_constraint_init_set_defaults(&mut init, tokenizer.as_ptr());
        init.log_stderr_level = 0;

        // SAFETY: `init.tokenizer` is valid, and `c_type`/`c_data` are NUL-terminated.
        // `llg_new_matcher` always returns a non-null heap pointer even on error/panic.
        let ptr = unsafe { ffi::llg_new_matcher(&init, c_type.as_ptr(), c_data.as_ptr()) };
        Self::wrap_and_check(ptr, tokenizer._callback_owner.clone())
    }

    fn wrap_and_check(
        ptr: *mut ffi::LlgMatcher,
        callback_owner: Option<Arc<dyn Any + Send + Sync>>,
    ) -> Result<Self, String> {
        let raw = NonNull::new(ptr).expect("llg_new_matcher/llg_clone_matcher returned NULL");
        let mut guard = Self {
            raw: Some(raw),
            _callback_owner: callback_owner,
        };
        if guard.is_error() {
            let msg = guard
                .error_message()
                .unwrap_or_else(|| "unknown llguidance error".to_owned());
            return Err(msg);
        }
        Ok(guard)
    }

    pub fn clone_matcher(&self) -> Result<Self, String> {
        let ptr = ffi::llg_clone_matcher(self.as_ref());
        Self::wrap_and_check(ptr, self._callback_owner.clone())
    }

    pub fn is_error(&self) -> bool {
        ffi::llg_matcher_is_error(self.as_ref())
    }

    pub fn is_stopped(&self) -> bool {
        ffi::llg_matcher_is_stopped(self.as_ref())
    }

    pub fn is_accepting(&mut self) -> bool {
        ffi::llg_matcher_is_accepting(self.as_mut())
    }

    pub fn mask_byte_size(&self) -> usize {
        ffi::llg_matcher_get_mask_byte_size(self.as_ref())
    }

    pub fn compute_mask_into(&mut self, mask_dest: &mut [u32]) -> Result<(), String> {
        let byte_len = std::mem::size_of_val(mask_dest);
        // SAFETY: `mask_dest` is a valid mutable slice of `byte_len` bytes.
        let rc = unsafe {
            ffi::llg_matcher_compute_mask_into(self.as_mut(), mask_dest.as_mut_ptr(), byte_len)
        };
        if rc < 0 {
            return Err(self
                .error_message()
                .unwrap_or_else(|| "llg_matcher_compute_mask_into failed".to_owned()));
        }
        Ok(())
    }

    pub fn compute_ff_tokens(&mut self, output: &mut [u32]) -> Result<usize, String> {
        if output.is_empty() {
            return Ok(0);
        }
        // SAFETY: `output` is non-null and holds `output.len()` writable `u32` slots.
        let rc = unsafe {
            ffi::llg_matcher_compute_ff_tokens(self.as_mut(), output.as_mut_ptr(), output.len())
        };
        if rc < 0 {
            return Err(self
                .error_message()
                .unwrap_or_else(|| "llg_matcher_compute_ff_tokens failed".to_owned()));
        }
        Ok(rc as usize)
    }

    pub fn validate_tokens(&mut self, tokens: &[u32]) -> Result<usize, String> {
        // SAFETY: `tokens` points to `tokens.len()` valid `u32` elements.
        let rc = unsafe {
            ffi::llg_matcher_validate_tokens(self.as_mut(), tokens.as_ptr(), tokens.len())
        };
        if rc < 0 {
            return Err(self
                .error_message()
                .unwrap_or_else(|| "llg_matcher_validate_tokens failed".to_owned()));
        }
        Ok(rc as usize)
    }

    pub fn consume_tokens(&mut self, tokens: &[u32]) -> Result<(), String> {
        // SAFETY: `tokens` points to `tokens.len()` valid `u32` elements.
        let rc = unsafe {
            ffi::llg_matcher_consume_tokens(self.as_mut(), tokens.as_ptr(), tokens.len())
        };
        if rc < 0 || self.is_error() {
            return Err(self
                .error_message()
                .unwrap_or_else(|| "llg_matcher_consume_tokens failed".to_owned()));
        }
        Ok(())
    }

    pub fn error_message(&mut self) -> Option<String> {
        let err_ptr = ffi::llg_matcher_get_error(self.as_mut());
        if err_ptr.is_null() {
            None
        } else {
            // SAFETY: `llg_matcher_get_error` returns a valid NUL-terminated C string
            // tied to `self`'s lifetime.
            Some(
                unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned(),
            )
        }
    }

    pub(crate) fn as_mut_ptr(&self) -> *mut c_void {
        self.raw
            .expect("LlgMatcherGuard already consumed")
            .as_ptr()
            .cast::<c_void>()
    }

    /// Consumes this guard and returns `(raw_ptr, callback_owner)` for ownership transfer
    /// without dropping `_callback_owner`.
    pub(crate) fn into_raw_parts(mut self) -> (*mut c_void, Option<Arc<dyn Any + Send + Sync>>) {
        let ptr = self
            .raw
            .take()
            .expect("LlgMatcherGuard already consumed")
            .as_ptr()
            .cast::<c_void>();
        let owner = self._callback_owner.take();
        (ptr, owner)
    }

    /// Consumes this guard and returns the raw `*mut LlgMatcher` for ownership transfer.
    ///
    /// Dropping this guard releases its reference to any tokenizer callback owner; callers
    /// transferring `*mut LlgMatcher` to C++ `WarpEngine` should use `WarpEngine::submit`,
    /// which pins the callback owner on `WarpEngine` until `warp_engine_destroy` completes.
    pub fn into_raw(self) -> *mut c_void {
        self.into_raw_parts().0
    }

    fn as_ref(&self) -> &ffi::LlgMatcher {
        // SAFETY: `self.raw` is a live `LlgMatcher` owned exclusively by `self`.
        unsafe { self.raw.expect("LlgMatcherGuard already consumed").as_ref() }
    }

    fn as_mut(&mut self) -> &mut ffi::LlgMatcher {
        // SAFETY: `self.raw` is a live `LlgMatcher` owned exclusively by `self`.
        unsafe { self.raw.expect("LlgMatcherGuard already consumed").as_mut() }
    }
}

impl Drop for LlgMatcherGuard {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            // SAFETY: `raw` was allocated by `llg_new_matcher`/`llg_clone_matcher` and not
            // transferred; freed strictly before Rust drops `self._callback_owner`.
            unsafe { ffi::llg_free_matcher(raw.as_ptr()) };
        }
    }
}

/// Ensures the linker anchor table cannot be optimized away by whole-program dead-code elimination.
pub fn llg_anchor_count() -> usize {
    std::hint::black_box(&LLG_FFI_ANCHORS).len()
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use llguidance::ffi;

    use super::LlgTokenizerHandle;

    struct DropFlag(Arc<AtomicBool>);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    extern "C" fn test_byte_tokenize_fn(
        _user_data: *const c_void,
        bytes: *const u8,
        bytes_len: usize,
        output_tokens: *mut u32,
        output_tokens_len: usize,
    ) -> usize {
        if bytes.is_null() || bytes_len == 0 {
            return 0;
        }
        let slice = unsafe { std::slice::from_raw_parts(bytes, bytes_len) };
        if !output_tokens.is_null() && output_tokens_len >= slice.len() {
            let out = unsafe { std::slice::from_raw_parts_mut(output_tokens, slice.len()) };
            for (dst, &b) in out.iter_mut().zip(slice.iter()) {
                *dst = u32::from(b);
            }
        }
        slice.len()
    }

    #[test]
    fn from_token_bytes_rejects_sum_overflow_and_length_mismatch() {
        let overflow_err = LlgTokenizerHandle::from_token_bytes(&[u32::MAX, 1], &[], 0, &[])
            .err()
            .expect("u32 sum overflow must fail before FFI");
        assert!(overflow_err.contains("overflow"), "{overflow_err}");

        let short_err = LlgTokenizerHandle::from_token_bytes(&[2, 3], b"abcd", 0, &[])
            .err()
            .expect("truncated token_bytes must fail before FFI");
        assert!(short_err.contains("does not match"), "{short_err}");

        let long_err = LlgTokenizerHandle::from_token_bytes(&[2, 2], b"abcde", 0, &[])
            .err()
            .expect("oversized token_bytes must fail before FFI");
        assert!(long_err.contains("does not match"), "{long_err}");
    }

    #[test]
    fn into_raw_parts_moves_out_callback_owner_without_dropping() {
        let mut token_lens = vec![1u32; 256];
        let mut token_bytes: Vec<u8> = (0u8..=255u8).collect();
        let eos = b"\xff<eos>";
        token_lens.push(eos.len() as u32);
        token_bytes.extend_from_slice(eos);

        let dropped = Arc::new(AtomicBool::new(false));
        let owner = Arc::new(DropFlag(Arc::clone(&dropped)));
        let tok = LlgTokenizerHandle::from_token_bytes_with_tokenize_fn(
            &token_lens,
            &token_bytes,
            256,
            &[],
            owner,
            test_byte_tokenize_fn,
            false,
        )
        .expect("tokenizer builds");
        let matcher = tok.new_regex_matcher("a+").expect("regex matcher builds");
        drop(tok);

        let (raw_ptr, returned_owner) = matcher.into_raw_parts();
        assert!(!raw_ptr.is_null());
        assert!(returned_owner.is_some());
        assert!(
            !dropped.load(Ordering::SeqCst),
            "into_raw_parts must keep callback owner alive"
        );

        unsafe { ffi::llg_free_matcher(raw_ptr.cast::<ffi::LlgMatcher>()) };
        drop(returned_owner);
        assert!(
            dropped.load(Ordering::SeqCst),
            "callback owner must drop once returned Arc is released"
        );
    }
}
