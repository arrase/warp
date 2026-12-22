use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use warp_ffi::llg::llg_anchor_count;
use warp_ffi::{
    LlgTokenizerHandle, WarpEngine, WarpEngineOptions, WarpError, WarpFormatFile, prober_run,
    status_message, sys,
};

fn make_byte_tokenizer() -> LlgTokenizerHandle {
    let mut token_lens = vec![1u32; 256];
    let mut token_bytes: Vec<u8> = (0u8..=255u8).collect();
    let eos0 = b"\xff<eos>";
    let eos1 = b"\xff<eot>";
    token_lens.push(eos0.len() as u32);
    token_bytes.extend_from_slice(eos0);
    token_lens.push(eos1.len() as u32);
    token_bytes.extend_from_slice(eos1);
    LlgTokenizerHandle::from_token_bytes(&token_lens, &token_bytes, 256, &[257])
        .expect("byte-level multi-EOS tokenizer construction must succeed")
}

#[test]
fn c_abi_status_messages_and_event_layout() {
    assert_eq!(size_of::<sys::warp_event_t>(), 64);
    assert_eq!(align_of::<sys::warp_event_t>(), 64);
    assert_eq!(size_of::<sys::warp_format_header_info_t>(), 64);

    assert_eq!(status_message(sys::WARP_OK), "WARP_OK");
    assert_eq!(
        status_message(sys::WARP_ERR_STRUCT_SIZE),
        "WARP_ERR_STRUCT_SIZE"
    );
    assert_eq!(
        status_message(sys::WARP_REFUSED_CAPACITY),
        "WARP_REFUSED_CAPACITY"
    );
    assert_eq!(status_message(sys::WARP_ERR_GRAMMAR), "WARP_ERR_GRAMMAR");

    let cap_err = WarpError::from_status(sys::WARP_REFUSED_CAPACITY);
    assert!(cap_err.is_capacity_refused());
    assert!(!cap_err.is_not_found());
    assert!(WarpError::from_status(sys::WARP_ERR_NOT_FOUND).is_not_found());
    assert!(WarpError::from_status(sys::WARP_ERR_INVALID_ARG).is_invalid_arg());
    assert!(WarpError::from_status(sys::WARP_ERR_GRAMMAR).is_grammar_error());
}

#[test]
fn c_abi_struct_size_parity_without_gpu() {
    // 1. warp_prober_run validates both out->struct_size and opts->struct_size before CUDA.
    let bad_opts = sys::warp_prober_options_t {
        struct_size: size_of::<sys::warp_prober_options_t>() as u32 - 1,
        ..Default::default()
    };
    let mut good_res = sys::warp_prober_result_t::default();
    let st = unsafe { sys::warp_prober_run(&bad_opts, &mut good_res) };
    assert_eq!(st, sys::WARP_ERR_STRUCT_SIZE);

    let mut bad_res = sys::warp_prober_result_t {
        struct_size: size_of::<sys::warp_prober_result_t>() as u32 - 1,
        ..Default::default()
    };
    let good_opts = sys::warp_prober_options_t::default();
    let st = unsafe { sys::warp_prober_run(&good_opts, &mut bad_res) };
    assert_eq!(st, sys::WARP_ERR_STRUCT_SIZE);

    // Passing good struct_size with invalid device_index=-1 proves C accepted our exact sizeof
    // for both warp_prober_options_t and warp_prober_result_t without touching CUDA.
    let neg_dev_opts = sys::warp_prober_options_t {
        device_index: -1,
        ..Default::default()
    };
    let st = unsafe { sys::warp_prober_run(&neg_dev_opts, &mut good_res) };
    assert_eq!(st, sys::WARP_ERR_INVALID_ARG);

    // 2. warp_engine_create validates warp_engine_options_t and preprobed_result struct_size.
    let bad_eng_opts = sys::warp_engine_options_t {
        struct_size: size_of::<sys::warp_engine_options_t>() as u32 - 1,
        ..Default::default()
    };
    let mut eng: *mut sys::warp_engine_t = ptr::null_mut();
    let st = unsafe { sys::warp_engine_create(&bad_eng_opts, &mut eng) };
    assert_eq!(st, sys::WARP_ERR_STRUCT_SIZE);
    assert!(eng.is_null());

    let bad_preprobed_opts = sys::warp_engine_options_t {
        preprobed_result: &bad_res,
        ..Default::default()
    };
    let st = unsafe { sys::warp_engine_create(&bad_preprobed_opts, &mut eng) };
    assert_eq!(st, sys::WARP_ERR_STRUCT_SIZE);

    let invalid_eng_opts = sys::warp_engine_options_t {
        device_index: -1,
        preprobed_result: &good_res,
        ..Default::default()
    };
    let st = unsafe { sys::warp_engine_create(&invalid_eng_opts, &mut eng) };
    assert_eq!(st, sys::WARP_ERR_INVALID_ARG);

    // 3. Remaining C-ABI struct_size checks against NULL engine (validated before engine != NULL).
    let bad_model_cfg = sys::warp_model_config_t {
        struct_size: size_of::<sys::warp_model_config_t>() as u32 - 1,
        ..Default::default()
    };
    let mut good_load_res = sys::warp_model_load_result_t::default();
    assert_eq!(
        unsafe { sys::warp_model_load(ptr::null_mut(), &bad_model_cfg, &mut good_load_res) },
        sys::WARP_ERR_STRUCT_SIZE
    );
    let good_model_cfg = sys::warp_model_config_t::default();
    let mut bad_load_res = sys::warp_model_load_result_t {
        struct_size: size_of::<sys::warp_model_load_result_t>() as u32 - 1,
        ..Default::default()
    };
    assert_eq!(
        unsafe { sys::warp_model_load(ptr::null_mut(), &good_model_cfg, &mut bad_load_res) },
        sys::WARP_ERR_STRUCT_SIZE
    );
    assert_eq!(
        unsafe { sys::warp_model_load(ptr::null_mut(), &good_model_cfg, &mut good_load_res) },
        sys::WARP_ERR_INVALID_ARG
    );

    let mut bad_info = [sys::warp_model_info_t {
        struct_size: size_of::<sys::warp_model_info_t>() as u32 - 1,
        ..Default::default()
    }];
    let mut count = 0u32;
    assert_eq!(
        unsafe { sys::warp_models_query(ptr::null_mut(), bad_info.as_mut_ptr(), 1, &mut count) },
        sys::WARP_ERR_STRUCT_SIZE
    );
    let mut good_info = [sys::warp_model_info_t::default()];
    assert_eq!(
        unsafe { sys::warp_models_query(ptr::null_mut(), good_info.as_mut_ptr(), 1, &mut count) },
        sys::WARP_ERR_INVALID_ARG
    );

    let mut bad_lease = sys::warp_staging_lease_t {
        struct_size: size_of::<sys::warp_staging_lease_t>() as u32 - 1,
        ..Default::default()
    };
    assert_eq!(
        unsafe { sys::warp_staging_acquire(ptr::null_mut(), 64, &mut bad_lease) },
        sys::WARP_ERR_STRUCT_SIZE
    );
    let mut good_lease = sys::warp_staging_lease_t::default();
    assert_eq!(
        unsafe { sys::warp_staging_acquire(ptr::null_mut(), 64, &mut good_lease) },
        sys::WARP_ERR_INVALID_ARG
    );

    let bad_req = sys::warp_request_t {
        struct_size: size_of::<sys::warp_request_t>() as u32 - 1,
        ..Default::default()
    };
    assert_eq!(
        unsafe { sys::warp_submit(ptr::null_mut(), &bad_req) },
        sys::WARP_ERR_STRUCT_SIZE
    );
    let good_req = sys::warp_request_t::default();
    assert_eq!(
        unsafe { sys::warp_submit(ptr::null_mut(), &good_req) },
        sys::WARP_ERR_INVALID_ARG
    );

    let mut bad_metrics = sys::warp_engine_metrics_t {
        struct_size: size_of::<sys::warp_engine_metrics_t>() as u32 - 1,
        ..Default::default()
    };
    assert_eq!(
        unsafe { sys::warp_engine_metrics(ptr::null_mut(), &mut bad_metrics) },
        sys::WARP_ERR_STRUCT_SIZE
    );
    let mut good_metrics = sys::warp_engine_metrics_t::default();
    assert_eq!(
        unsafe { sys::warp_engine_metrics(ptr::null_mut(), &mut good_metrics) },
        sys::WARP_ERR_INVALID_ARG
    );
}

#[test]
fn warp_format_file_cpu_only_error_and_golden_read() {
    let err = WarpFormatFile::open(Path::new("/nonexistent/does_not_exist.warp"))
        .err()
        .expect("opening nonexistent .warp file must fail");
    assert!(
        err.status() == sys::WARP_ERR_IO || err.status() == sys::WARP_ERR_NOT_FOUND,
        "unexpected status: {err}"
    );

    let golden = Path::new("/home/arrase/Develop/warp/.warp_golden/gemma4:12b-it-qat-mxfp8.warp");
    if !golden.is_file() {
        return;
    }

    let file = WarpFormatFile::open(golden).expect("golden .warp must open CPU-only");
    let hdr = file.header().expect("header read must succeed");
    assert!(hdr.version >= 1);
    assert!(hdr.section_count > 0);
    assert!(hdr.file_size > 0);

    let meta_size = file.section_size("meta").expect("meta section must exist");
    assert!(meta_size > 0);
    let meta_text = file.read_section_text("meta").expect("meta must be UTF-8");
    assert_eq!(meta_text.len() as u64, meta_size);
    assert!(meta_text.starts_with('{'));

    let tok_bytes = file
        .read_section("tokenizer")
        .expect("tokenizer section must exist");
    assert!(!tok_bytes.is_empty());

    let missing = file
        .section_size("__nonexistent_section__")
        .expect_err("missing section must return WARP_ERR_NOT_FOUND");
    assert!(missing.is_not_found());
}

#[test]
fn llguidance_tokenizer_matcher_clone_and_error_guards() {
    assert_eq!(llg_anchor_count(), 11);

    let tok = make_byte_tokenizer();
    let schema = r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#;
    let matcher = tok
        .new_json_schema_matcher(schema)
        .expect("valid JSON schema must compile");
    assert!(!matcher.is_error());
    assert!(!matcher.is_stopped());
    assert!(matcher.mask_byte_size() >= 32);

    let cloned = matcher
        .clone_matcher()
        .expect("llg_clone_matcher must succeed");
    assert!(!cloned.is_error());
    assert!(!cloned.is_stopped());
    assert_eq!(cloned.mask_byte_size(), matcher.mask_byte_size());

    let err = tok
        .new_json_schema_matcher("{invalid json schema")
        .err()
        .expect("invalid JSON schema must return Err and free matcher cleanly");
    assert!(!err.is_empty());

    let lark_err = tok
        .new_lark_matcher("start: NONEXISTENT_RULE")
        .err()
        .expect("invalid Lark grammar must return Err");
    assert!(!lark_err.is_empty());

    // Verify Send + Sync concurrent matcher creation and template cloning (Gate C path).
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let c = matcher
                    .clone_matcher()
                    .expect("concurrent clone must succeed");
                assert!(!c.is_error());
                let m = tok
                    .new_json_schema_matcher(schema)
                    .expect("concurrent new_matcher must succeed");
                assert!(!m.is_error());
            });
        }
    });

    // Negative test: invalid tokenizer_json fails cleanly without null deref.
    let json_err = LlgTokenizerHandle::from_tokenizer_json(b"{not valid json", 0, 0, &[])
        .err()
        .expect("invalid tokenizer_json must fail");
    assert!(!json_err.is_empty());
}

#[test]
fn safe_wrappers_reject_invalid_args_before_cuda() {
    let prober_err = prober_run(-1, 0, true).expect_err("device_index=-1 must fail before CUDA");
    assert!(prober_err.is_invalid_arg());

    let eng_err = WarpEngine::create(&WarpEngineOptions {
        device_index: -1,
        ..Default::default()
    })
    .err()
    .expect("device_index=-1 must fail before CUDA");
    assert!(eng_err.is_invalid_arg());
}

struct TrackedByteOwner {
    calls: AtomicUsize,
    dropped: Arc<AtomicBool>,
}

impl Drop for TrackedByteOwner {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
    }
}

extern "C" fn byte_tokenize_fn(
    user_data: *const c_void,
    bytes: *const u8,
    bytes_len: usize,
    output_tokens: *mut u32,
    output_tokens_len: usize,
) -> usize {
    if user_data.is_null() || bytes.is_null() || bytes_len == 0 {
        return 0;
    }
    // SAFETY: `user_data` points to `TrackedByteOwner` kept alive by `_callback_owner`.
    let owner = unsafe { &*user_data.cast::<TrackedByteOwner>() };
    assert!(
        !owner.dropped.load(Ordering::SeqCst),
        "tokenize_fn invoked after owner was dropped"
    );
    owner.calls.fetch_add(1, Ordering::Relaxed);
    let slice = unsafe { std::slice::from_raw_parts(bytes, bytes_len) };
    if !output_tokens.is_null() && output_tokens_len > 0 {
        let n = slice.len().min(output_tokens_len);
        let out = unsafe { std::slice::from_raw_parts_mut(output_tokens, n) };
        for (dst, &b) in out.iter_mut().zip(&slice[..n]) {
            *dst = u32::from(b);
        }
    }
    slice.len()
}

#[test]
fn llg_tokenize_fn_enables_ff_tokens_and_keeps_owner_alive_past_tokenizer_drop() {
    let mut token_lens = vec![1u32; 256];
    let mut token_bytes: Vec<u8> = (0u8..=255u8).collect();
    let eos0 = b"\xff<eos>";
    token_lens.push(eos0.len() as u32);
    token_bytes.extend_from_slice(eos0);

    let dropped = Arc::new(AtomicBool::new(false));
    let owner = Arc::new(TrackedByteOwner {
        calls: AtomicUsize::new(0),
        dropped: Arc::clone(&dropped),
    });

    // Validation errors fail cleanly before FFI.
    assert!(
        LlgTokenizerHandle::from_token_bytes_with_tokenize_fn(
            &[u32::MAX, 1],
            &[],
            0,
            &[],
            Arc::clone(&owner),
            byte_tokenize_fn,
            false,
        )
        .is_err()
    );
    assert!(
        LlgTokenizerHandle::from_token_bytes_with_tokenize_fn(
            &[1, 2],
            b"ab",
            0,
            &[],
            Arc::clone(&owner),
            byte_tokenize_fn,
            false,
        )
        .is_err()
    );

    let tok = LlgTokenizerHandle::from_token_bytes_with_tokenize_fn(
        &token_lens,
        &token_bytes,
        256,
        &[],
        Arc::clone(&owner),
        byte_tokenize_fn,
        false,
    )
    .expect("tokenizer with tokenize_fn builds");

    let grammar = r#"start: "{\"answer\":" /[0-9]+/ "}""#;
    let matcher = tok.new_lark_matcher(grammar).expect("lark matcher builds");
    let mut cloned = matcher.clone_matcher().expect("clone succeeds");

    // Also verify json_schema matcher keeps callback owner alive.
    let schema = r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#;
    let json_matcher = tok
        .new_json_schema_matcher(schema)
        .expect("schema matcher builds");

    // Drop caller Arc, tokenizer, and original matchers; cloned matcher must still hold owner alive!
    drop(owner);
    drop(matcher);
    drop(json_matcher);
    drop(tok);
    assert!(
        !dropped.load(Ordering::SeqCst),
        "callback owner dropped while cloned LlgMatcherGuard is still alive"
    );

    let mut mask = vec![0u32; cloned.mask_byte_size() / 4];
    cloned
        .compute_mask_into(&mut mask)
        .expect("mask succeeds after dropping tokenizer");
    let mut ff = vec![0u32; 64];
    let n = cloned
        .compute_ff_tokens(&mut ff)
        .expect("ff_tokens succeeds after dropping tokenizer");
    assert!(n > 0, "tokenize_fn must enable non-empty ff_tokens");
    let forced_bytes: Vec<u8> = ff[..n].iter().map(|&t| t as u8).collect();
    assert_eq!(forced_bytes, br#"{"answer":"#);

    drop(cloned);
    assert!(
        dropped.load(Ordering::SeqCst),
        "callback owner must drop once last matcher guard drops"
    );
}
