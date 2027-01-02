use std::ffi::{OsStr, c_void};
use std::fs;
use std::mem::{align_of, offset_of, size_of};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use warp_ffi::llg::llg_anchor_count;
use warp_ffi::{
    AudioMode, EmbedMediaItemWriteSpec, LlgTokenizerHandle, MediaItemWriteSpec, MediaKind,
    ModelLoadError, PlePlacement, StagingLease, SubmitError, VisionMode, WarpEngine,
    WarpEngineOptions, WarpError, WarpFormatFile, WarpModelConfig, WarpPipeline, WarpRequest,
    budget_from_prober, evaluate_feasibility, inspect_model_spec, prober_run, status_message, sys,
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
    assert_eq!(size_of::<sys::warp_classify_payload_header_t>(), 48);
    assert_eq!(size_of::<sys::warp_media_payload_header_t>(), 32);
    assert_eq!(align_of::<sys::warp_media_payload_header_t>(), 8);
    assert_eq!(size_of::<sys::warp_media_item_desc_t>(), 56);
    assert_eq!(align_of::<sys::warp_media_item_desc_t>(), 8);
    assert_eq!(size_of::<sys::warp_embed_payload_header_t>(), 48);
    assert_eq!(align_of::<sys::warp_embed_payload_header_t>(), 8);
    assert_eq!(size_of::<sys::warp_request_t>(), 136);
    assert_eq!(align_of::<sys::warp_request_t>(), 8);
    assert_eq!(size_of::<sys::warp_event_t>(), 64);
    assert_eq!(align_of::<sys::warp_event_t>(), 64);
    assert_eq!(size_of::<sys::warp_format_header_info_t>(), 64);
    assert_eq!(size_of::<sys::warp_feasibility_t>(), 232);
    assert_eq!(align_of::<sys::warp_feasibility_t>(), 8);
    assert_eq!(size_of::<sys::warp_model_config_t>(), 80);
    assert_eq!(align_of::<sys::warp_model_config_t>(), 8);
    assert_eq!(size_of::<sys::warp_model_load_result_t>(), 352);
    assert_eq!(align_of::<sys::warp_model_load_result_t>(), 8);
    assert_eq!(size_of::<sys::warp_model_info_t>(), 392);
    assert_eq!(align_of::<sys::warp_model_info_t>(), 8);
    assert_eq!(size_of::<sys::warp_engine_metrics_t>(), 520);
    assert_eq!(align_of::<sys::warp_engine_metrics_t>(), 8);
    assert_eq!(sys::WARP_REASONING_EFFORT_XHIGH as u32, 4);
    assert_eq!(size_of::<sys::warp_feasibility_model_spec_t>(), 240);
    assert_eq!(align_of::<sys::warp_feasibility_model_spec_t>(), 8);
    assert_eq!(size_of::<sys::warp_feasibility_budget_t>(), 168);
    assert_eq!(align_of::<sys::warp_feasibility_budget_t>(), 8);

    assert_eq!(offset_of!(sys::warp_embed_payload_header_t, struct_size), 0);
    assert_eq!(offset_of!(sys::warp_embed_payload_header_t, magic), 4);
    assert_eq!(offset_of!(sys::warp_embed_payload_header_t, batch_size), 8);
    assert_eq!(
        offset_of!(sys::warp_embed_payload_header_t, total_tokens),
        12
    );
    assert_eq!(offset_of!(sys::warp_embed_payload_header_t, item_count), 16);
    assert_eq!(
        offset_of!(sys::warp_embed_payload_header_t, tokens_byte_offset),
        20
    );
    assert_eq!(
        offset_of!(sys::warp_embed_payload_header_t, seq_offsets_byte_offset),
        24
    );
    assert_eq!(
        offset_of!(sys::warp_embed_payload_header_t, items_byte_offset),
        28
    );
    assert_eq!(
        offset_of!(
            sys::warp_embed_payload_header_t,
            item_seq_indices_byte_offset
        ),
        32
    );
    assert_eq!(offset_of!(sys::warp_embed_payload_header_t, reserved), 36);
    assert_eq!(
        offset_of!(sys::warp_embed_payload_header_t, total_payload_bytes),
        40
    );
    assert_eq!(offset_of!(sys::warp_request_t, embed_dimensions), 132);

    assert_eq!(offset_of!(sys::warp_media_payload_header_t, struct_size), 0);
    assert_eq!(offset_of!(sys::warp_media_payload_header_t, magic), 4);
    assert_eq!(offset_of!(sys::warp_media_payload_header_t, token_count), 8);
    assert_eq!(offset_of!(sys::warp_media_payload_header_t, item_count), 12);
    assert_eq!(
        offset_of!(sys::warp_media_payload_header_t, tokens_byte_offset),
        16
    );
    assert_eq!(
        offset_of!(sys::warp_media_payload_header_t, items_byte_offset),
        20
    );
    assert_eq!(
        offset_of!(sys::warp_media_payload_header_t, total_payload_bytes),
        24
    );

    assert_eq!(offset_of!(sys::warp_media_item_desc_t, kind), 0);
    assert_eq!(offset_of!(sys::warp_media_item_desc_t, token_offset), 4);
    assert_eq!(offset_of!(sys::warp_media_item_desc_t, token_count), 8);
    assert_eq!(offset_of!(sys::warp_media_item_desc_t, dim0), 12);
    assert_eq!(offset_of!(sys::warp_media_item_desc_t, dim1), 16);
    assert_eq!(offset_of!(sys::warp_media_item_desc_t, dim2), 20);
    assert_eq!(offset_of!(sys::warp_media_item_desc_t, byte_offset), 24);
    assert_eq!(offset_of!(sys::warp_media_item_desc_t, byte_length), 32);
    assert_eq!(offset_of!(sys::warp_media_item_desc_t, content_hash_lo), 40);
    assert_eq!(offset_of!(sys::warp_media_item_desc_t, content_hash_hi), 48);

    assert_eq!(offset_of!(sys::warp_feasibility_t, vram_weights_bytes), 40);
    assert_eq!(offset_of!(sys::warp_feasibility_t, ram_deficit_bytes), 136);
    assert_eq!(
        offset_of!(sys::warp_feasibility_t, vram_moe_budget_bytes),
        144
    );
    assert_eq!(offset_of!(sys::warp_feasibility_t, vram_vision_bytes), 152);
    assert_eq!(
        offset_of!(sys::warp_feasibility_t, pinned_vision_bytes),
        160
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_t, recommended_vision_mode),
        168
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_t, recommended_audio_mode),
        172
    );
    assert_eq!(offset_of!(sys::warp_feasibility_t, vram_audio_bytes), 176);
    assert_eq!(offset_of!(sys::warp_feasibility_t, pinned_audio_bytes), 184);
    assert_eq!(
        offset_of!(sys::warp_feasibility_t, recommended_ple_placement),
        192
    );
    assert_eq!(offset_of!(sys::warp_feasibility_t, reserved_ple), 196);
    assert_eq!(offset_of!(sys::warp_feasibility_t, host_ple_bytes), 200);
    assert_eq!(
        offset_of!(sys::warp_feasibility_t, vram_gdn_slot_bytes),
        208
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_t, pinned_drafter_bytes),
        216
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_t, vram_drafter_slot_bytes),
        224
    );
    assert_eq!(offset_of!(sys::warp_model_config_t, target_residency), 40);
    assert_eq!(offset_of!(sys::warp_model_config_t, kv_codec), 44);
    assert_eq!(offset_of!(sys::warp_model_config_t, speculative), 48);
    assert_eq!(offset_of!(sys::warp_model_config_t, priority), 52);
    assert_eq!(
        offset_of!(sys::warp_model_config_t, moe_vram_budget_bytes),
        56
    );
    assert_eq!(offset_of!(sys::warp_model_config_t, vision_mode), 64);
    assert_eq!(offset_of!(sys::warp_model_config_t, audio_mode), 68);
    assert_eq!(offset_of!(sys::warp_model_config_t, ple_placement), 72);
    assert_eq!(offset_of!(sys::warp_model_config_t, reserved_ple), 76);
    assert_eq!(
        offset_of!(sys::warp_model_load_result_t, vram_weights_bytes),
        40
    );
    assert_eq!(offset_of!(sys::warp_model_load_result_t, feasibility), 64);
    assert_eq!(offset_of!(sys::warp_model_load_result_t, vision_mode), 296);
    assert_eq!(offset_of!(sys::warp_model_load_result_t, audio_mode), 300);
    assert_eq!(
        offset_of!(sys::warp_model_load_result_t, vram_vision_bytes),
        304
    );
    assert_eq!(
        offset_of!(sys::warp_model_load_result_t, pinned_vision_bytes),
        312
    );
    assert_eq!(
        offset_of!(sys::warp_model_load_result_t, vram_audio_bytes),
        320
    );
    assert_eq!(
        offset_of!(sys::warp_model_load_result_t, pinned_audio_bytes),
        328
    );
    assert_eq!(
        offset_of!(sys::warp_model_load_result_t, ple_placement),
        336
    );
    assert_eq!(offset_of!(sys::warp_model_load_result_t, reserved_ple), 340);
    assert_eq!(
        offset_of!(sys::warp_model_load_result_t, host_ple_bytes),
        344
    );
    assert_eq!(offset_of!(sys::warp_model_info_t, is_mlocked), 196);
    assert_eq!(offset_of!(sys::warp_model_info_t, vram_weights_bytes), 200);
    assert_eq!(offset_of!(sys::warp_model_info_t, host_parked_bytes), 296);
    assert_eq!(offset_of!(sys::warp_model_info_t, vram_moe_bytes), 304);
    assert_eq!(offset_of!(sys::warp_model_info_t, moe_hot_experts), 312);
    assert_eq!(offset_of!(sys::warp_model_info_t, moe_total_experts), 316);
    assert_eq!(offset_of!(sys::warp_model_info_t, vision_mode), 320);
    assert_eq!(offset_of!(sys::warp_model_info_t, has_vision), 324);
    assert_eq!(offset_of!(sys::warp_model_info_t, vram_vision_bytes), 328);
    assert_eq!(offset_of!(sys::warp_model_info_t, pinned_vision_bytes), 336);
    assert_eq!(offset_of!(sys::warp_model_info_t, has_audio), 344);
    assert_eq!(offset_of!(sys::warp_model_info_t, audio_mode), 348);
    assert_eq!(offset_of!(sys::warp_model_info_t, vram_audio_bytes), 352);
    assert_eq!(offset_of!(sys::warp_model_info_t, pinned_audio_bytes), 360);
    assert_eq!(offset_of!(sys::warp_model_info_t, pipeline), 368);
    assert_eq!(offset_of!(sys::warp_model_info_t, embedding_dim), 372);
    assert_eq!(offset_of!(sys::warp_model_info_t, ple_placement), 376);
    assert_eq!(offset_of!(sys::warp_model_info_t, has_ple), 380);
    assert_eq!(offset_of!(sys::warp_model_info_t, host_ple_bytes), 384);
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, vram_scratch_bytes),
        208
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, refused_capacity_total),
        288
    );
    assert_eq!(offset_of!(sys::warp_engine_metrics_t, vram_moe_bytes), 296);
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, spec_draft_tokens_total),
        304
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, spec_accepted_tokens_total),
        312
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, spec_verify_steps_total),
        320
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, spec_suffix_hits_total),
        328
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, spec_drafter_time_us),
        336
    );
    assert_eq!(offset_of!(sys::warp_engine_metrics_t, moe_gpu_time_us), 344);
    assert_eq!(offset_of!(sys::warp_engine_metrics_t, moe_cpu_time_us), 352);
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, moe_cold_experts_total),
        360
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, vision_images_total),
        368
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, vision_encode_time_us),
        376
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, encoder_borrow_count),
        384
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, encoder_borrow_time_us),
        392
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, audio_clips_total),
        400
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, audio_encode_time_us),
        408
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, embed_requests_total),
        416
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, embed_items_total),
        424
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, embed_graph_launches),
        432
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, embed_eager_launches),
        440
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, pipe_a_preempt_yields_total),
        448
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, green_ctx_active),
        456
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, green_ctx_p0_sms),
        464
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, green_ctx_backfill_sms),
        472
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, gdn_snapshots_evacuated_total),
        480
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, gdn_snapshots_restored_total),
        488
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, gdn_snapshots_live),
        496
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, gdn_snapshots_evicted_total),
        504
    );
    assert_eq!(
        offset_of!(sys::warp_engine_metrics_t, gdn_snapshots_pinned_bytes),
        512
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, vram_weights_bytes),
        104
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, host_ram_bytes),
        128
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, vram_experts_bytes),
        136
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, moe_layers),
        144
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, moe_num_experts),
        148
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, moe_blob_stride_bytes),
        152
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, vram_drafter_bytes),
        160
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, vision_bytes),
        168
    );
    assert_eq!(
        offset_of!(
            sys::warp_feasibility_model_spec_t,
            vision_encoder_borrow_pages
        ),
        176
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, media_flags),
        180
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, audio_bytes),
        184
    );
    assert_eq!(
        offset_of!(
            sys::warp_feasibility_model_spec_t,
            audio_encoder_borrow_pages
        ),
        192
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, embedding_dim),
        196
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, ple_bytes),
        200
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, ple_iouring_ram_bytes),
        208
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, qsa_indexer_head_dim),
        216
    );
    assert_eq!(
        offset_of!(
            sys::warp_feasibility_model_spec_t,
            qsa_indexer_compress_ratio
        ),
        220
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, pinned_drafter_bytes),
        224
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_model_spec_t, vram_drafter_slot_bytes),
        232
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_budget_t, vram_total_bytes),
        16
    );
    assert_eq!(
        offset_of!(
            sys::warp_feasibility_budget_t,
            persistent_scratch_used_bytes
        ),
        152
    );
    assert_eq!(
        offset_of!(sys::warp_feasibility_budget_t, effective_host_total_bytes),
        160
    );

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

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn crc32c_castagnoli(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    !crc
}

fn build_synthetic_warp_file(
    tag: &str,
    arch_id: u32,
    header_sha256: [u8; 32],
    sections: &[(&str, &[u8])],
) -> TempFileGuard {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    const HEADER_SIZE: usize = 65_536;
    const ALIGN_4K: usize = 4_096;

    let mut header = vec![0u8; HEADER_SIZE];
    let mut payload = Vec::new();
    let mut next_offset = HEADER_SIZE as u64;

    for (idx, (name, data)) in sections.iter().enumerate() {
        assert!(!data.is_empty());
        assert!(name.len() < 48);
        let stored_size = data.len().div_ceil(ALIGN_4K) * ALIGN_4K;
        let entry_off = 128 + idx * 128;
        header[entry_off..entry_off + name.len()].copy_from_slice(name.as_bytes());
        header[entry_off + 48..entry_off + 56].copy_from_slice(&next_offset.to_le_bytes());
        header[entry_off + 56..entry_off + 64].copy_from_slice(&(data.len() as u64).to_le_bytes());
        header[entry_off + 64..entry_off + 72].copy_from_slice(&(stored_size as u64).to_le_bytes());
        header[entry_off + 72..entry_off + 76].copy_from_slice(&(ALIGN_4K as u32).to_le_bytes());

        payload.extend_from_slice(data);
        payload.resize(payload.len() + (stored_size - data.len()), 0u8);
        next_offset += stored_size as u64;
    }

    let file_size = next_offset;
    header[0..8].copy_from_slice(b"WARPFILE");
    header[8..12].copy_from_slice(&1u32.to_le_bytes());
    header[12..16].copy_from_slice(&arch_id.to_le_bytes());
    header[24..28].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    header[32..40].copy_from_slice(&file_size.to_le_bytes());
    header[40..72].copy_from_slice(&header_sha256);

    let crc = crc32c_castagnoli(&header);
    header[28..32].copy_from_slice(&crc.to_le_bytes());

    let unique = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "warp_ffi_test_{}_{}_{}.warp",
        tag,
        std::process::id(),
        unique
    ));
    let mut full = Vec::with_capacity(file_size as usize);
    full.extend_from_slice(&header);
    full.extend_from_slice(&payload);
    fs::write(&path, &full).expect("write synthetic .warp file");
    TempFileGuard(path)
}

#[test]
fn warp_format_file_synthetic_v1_header_sections_and_errors() {
    assert_eq!(crc32c_castagnoli(b"123456789"), 0xE306_9283);

    let meta_json = br#"{"model_id":"synth-gemma4","chat_template":"{{ bos_token }}"}"#;
    let tok_json = br#"{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]}}"#;
    let raw_bin = b"\xFF\xFE\x00\x80invalid_utf8";
    let expected_sha = [0xA5u8; 32];

    let tmp = build_synthetic_warp_file(
        "format_ok",
        1,
        expected_sha,
        &[
            ("meta", meta_json),
            ("tokenizer", tok_json),
            ("binary", raw_bin),
        ],
    );

    let file = WarpFormatFile::open(&tmp.0).expect("synthetic .warp must open CPU-only");
    let hdr = file.header().expect("header read succeeds");
    assert_eq!(hdr.version, 1);
    assert_eq!(hdr.arch_id, 1);
    assert_eq!(hdr.section_count, 3);
    assert_eq!(hdr.file_size, 65_536 + 3 * 4_096);
    assert_ne!(hdr.header_crc32c, 0);
    assert_eq!(hdr.header_sha256, expected_sha);

    assert_eq!(file.section_size("meta").unwrap(), meta_json.len() as u64);
    assert_eq!(
        file.section_size("tokenizer").unwrap(),
        tok_json.len() as u64
    );
    assert_eq!(file.section_size("binary").unwrap(), raw_bin.len() as u64);

    assert_eq!(file.read_section("meta").unwrap(), meta_json);
    assert_eq!(
        file.read_section_text("meta").unwrap(),
        std::str::from_utf8(meta_json).unwrap()
    );
    assert_eq!(
        file.read_section_text("tokenizer").unwrap(),
        std::str::from_utf8(tok_json).unwrap()
    );
    assert_eq!(file.read_section("binary").unwrap(), raw_bin);

    // Non-UTF-8 section fails read_section_text with WARP_ERR_FORMAT.
    let utf8_err = file
        .read_section_text("binary")
        .expect_err("non-UTF-8 section must fail read_section_text");
    assert_eq!(utf8_err.status(), sys::WARP_ERR_FORMAT);
    assert!(utf8_err.message().contains("not UTF-8"));

    // Missing section returns WARP_ERR_NOT_FOUND across size/read/read_text.
    assert!(file.section_size("missing").unwrap_err().is_not_found());
    assert!(file.read_section("missing").unwrap_err().is_not_found());
    assert!(
        file.read_section_text("missing")
            .unwrap_err()
            .is_not_found()
    );

    // Interior NUL in section name or path fails with WARP_ERR_INVALID_ARG.
    assert!(file.section_size("a\0b").unwrap_err().is_invalid_arg());
    assert!(file.read_section("a\0b").unwrap_err().is_invalid_arg());
    let nul_path = Path::new(OsStr::from_bytes(b"/tmp/bad\0name.warp"));
    assert!(
        WarpFormatFile::open(nul_path)
            .err()
            .unwrap()
            .is_invalid_arg()
    );

    // Corrupted file fails with WARP_ERR_FORMAT or WARP_ERR_IO.
    let bad_path = TempFileGuard(
        std::env::temp_dir().join(format!("warp_ffi_corrupt_{}.warp", std::process::id())),
    );
    fs::write(&bad_path.0, b"NOT_A_WARP_FILE").expect("write corrupt file");
    let bad_err = WarpFormatFile::open(&bad_path.0)
        .err()
        .expect("corrupt file must fail");
    assert!(
        bad_err.status() == sys::WARP_ERR_FORMAT || bad_err.status() == sys::WARP_ERR_IO,
        "unexpected status: {bad_err}"
    );
}

#[test]
fn sys_status_conversions_defaults_error_helpers_and_cpu_constructors() {
    let all_statuses = [
        (0u32, sys::WARP_OK, "WARP_OK"),
        (1, sys::WARP_ERR_INVALID_ARG, "WARP_ERR_INVALID_ARG"),
        (2, sys::WARP_ERR_STRUCT_SIZE, "WARP_ERR_STRUCT_SIZE"),
        (3, sys::WARP_ERR_CUDA, "WARP_ERR_CUDA"),
        (4, sys::WARP_ERR_UNSUPPORTED_GPU, "WARP_ERR_UNSUPPORTED_GPU"),
        (5, sys::WARP_ERR_OUT_OF_MEMORY, "WARP_ERR_OUT_OF_MEMORY"),
        (6, sys::WARP_REFUSED_CAPACITY, "WARP_REFUSED_CAPACITY"),
        (7, sys::WARP_ERR_INTERNAL, "WARP_ERR_INTERNAL"),
        (8, sys::WARP_ERR_NOT_FOUND, "WARP_ERR_NOT_FOUND"),
        (9, sys::WARP_ERR_UNSUPPORTED, "WARP_ERR_UNSUPPORTED"),
        (10, sys::WARP_ERR_CANCELLED, "WARP_ERR_CANCELLED"),
        (11, sys::WARP_ERR_GRAMMAR, "WARP_ERR_GRAMMAR"),
        (12, sys::WARP_ERR_BUSY, "WARP_ERR_BUSY"),
        (13, sys::WARP_ERR_IO, "WARP_ERR_IO"),
        (14, sys::WARP_ERR_FORMAT, "WARP_ERR_FORMAT"),
        (15, sys::WARP_ERR_INVALID_HANDLE, "WARP_ERR_INVALID_HANDLE"),
    ];
    for (raw, expected, label) in all_statuses {
        assert_eq!(sys::warp_status_t::from_u32(raw), Some(expected));
        assert_eq!(status_message(expected), label);
        let err = WarpError::from_status(expected);
        assert_eq!(err.status(), expected);
        assert_eq!(err.message(), label);
        assert_eq!(err.to_string(), label);
    }
    assert_eq!(sys::warp_status_t::from_u32(16), None);
    assert_eq!(sys::warp_status_t::from_u32(u32::MAX), None);

    let detailed = WarpError::with_detail(sys::WARP_ERR_FORMAT, "bad header");
    assert_eq!(detailed.status(), sys::WARP_ERR_FORMAT);
    assert_eq!(detailed.message(), "WARP_ERR_FORMAT: bad header");

    // Exercise Default for every C-ABI struct in sys.rs.
    let ev = sys::warp_event_t::default();
    assert_eq!(ev.request_id, 0);
    assert!(ev.output_slab_data.is_null());
    let hdr = sys::warp_format_header_info_t::default();
    assert_eq!(
        hdr.struct_size as usize,
        size_of::<sys::warp_format_header_info_t>()
    );
    let prober_opts = sys::warp_prober_options_t::default();
    assert_eq!(
        prober_opts.struct_size as usize,
        size_of::<sys::warp_prober_options_t>()
    );
    let prober_res = sys::warp_prober_result_t::default();
    assert_eq!(
        prober_res.struct_size as usize,
        size_of::<sys::warp_prober_result_t>()
    );
    let eng_opts = sys::warp_engine_options_t::default();
    assert_eq!(
        eng_opts.struct_size as usize,
        size_of::<sys::warp_engine_options_t>()
    );
    let model_cfg = sys::warp_model_config_t::default();
    assert_eq!(
        model_cfg.struct_size as usize,
        size_of::<sys::warp_model_config_t>()
    );
    let load_res = sys::warp_model_load_result_t::default();
    assert_eq!(
        load_res.struct_size as usize,
        size_of::<sys::warp_model_load_result_t>()
    );
    let info = sys::warp_model_info_t::default();
    assert_eq!(
        info.struct_size as usize,
        size_of::<sys::warp_model_info_t>()
    );
    let lease = sys::warp_staging_lease_t::default();
    assert_eq!(
        lease.struct_size as usize,
        size_of::<sys::warp_staging_lease_t>()
    );
    let req = sys::warp_request_t::default();
    assert_eq!(req.struct_size as usize, size_of::<sys::warp_request_t>());
    let metrics = sys::warp_engine_metrics_t::default();
    assert_eq!(
        metrics.struct_size as usize,
        size_of::<sys::warp_engine_metrics_t>()
    );
    let feas = sys::warp_feasibility_t::default();
    assert_eq!(feas.feasible, 0);
    assert_eq!(feas.infeasible_reason, sys::WARP_INFEASIBLE_NONE as u32);
    let feas_spec = sys::warp_feasibility_model_spec_t::default();
    assert_eq!(
        feas_spec.struct_size as usize,
        size_of::<sys::warp_feasibility_model_spec_t>()
    );
    let feas_budget = sys::warp_feasibility_budget_t::default();
    assert_eq!(
        feas_budget.struct_size as usize,
        size_of::<sys::warp_feasibility_budget_t>()
    );
    let classify_hdr = sys::warp_classify_payload_header_t::default();
    assert_eq!(
        classify_hdr.struct_size as usize,
        size_of::<sys::warp_classify_payload_header_t>()
    );
    assert_eq!(classify_hdr.magic, sys::WARP_CLASSIFY_PAYLOAD_MAGIC);

    let media_hdr = sys::warp_media_payload_header_t::default();
    assert_eq!(
        media_hdr.struct_size as usize,
        size_of::<sys::warp_media_payload_header_t>()
    );
    assert_eq!(media_hdr.magic, sys::WARP_MEDIA_PAYLOAD_MAGIC);
    let embed_hdr = sys::warp_embed_payload_header_t::default();
    assert_eq!(
        embed_hdr.struct_size as usize,
        size_of::<sys::warp_embed_payload_header_t>()
    );
    assert_eq!(embed_hdr.magic, sys::WARP_EMBED_PAYLOAD_MAGIC);
    assert_eq!(sys::WARP_EMBED_PAYLOAD_MAGIC, 0x5745_4D42);
    assert_eq!(sys::WARP_ENGINE_FLAG_ENABLE_GREEN_CTX, 1 << 0);
    assert_eq!(sys::WARP_INFEASIBLE_UNSUPPORTED_AUDIO_MODE as u32, 9);
    assert_eq!(sys::WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT as u32, 10);
    assert_eq!(sys::WARP_TASK_EMBED as u32, 3);
    assert_eq!(sys::WARP_EVENT_EMBED as u32, 5);
    assert_eq!(sys::WARP_SLAB_EMBED as u32, 4);
    assert_eq!(sys::WARP_PIPELINE_B as u32, 1);

    let media_desc = sys::warp_media_item_desc_t::default();
    assert_eq!(media_desc.kind, 0);
    assert_eq!(MediaKind::ImageRgb8.to_raw(), sys::WARP_MEDIA_IMAGE_RGB8);
    assert_eq!(
        MediaKind::AudioPcm16k.to_raw(),
        sys::WARP_MEDIA_AUDIO_PCM16K
    );
    assert_eq!(
        MediaKind::AudioMel128.to_raw(),
        sys::WARP_MEDIA_AUDIO_MEL128
    );
    assert_eq!(sys::WARP_MEDIA_IMAGE_RGB8 as u32, 1);
    assert_eq!(sys::WARP_MEDIA_AUDIO_PCM16K as u32, 2);
    assert_eq!(sys::WARP_MEDIA_AUDIO_MEL128 as u32, 3);
    assert_eq!(sys::WARP_INFEASIBLE_UNSUPPORTED_VISION_MODE as u32, 8);
    assert_eq!(sys::WARP_REQ_FLAG_MULTIMODAL_PAYLOAD, 1 << 5);
    assert_eq!(sys::WARP_MEDIA_SPEC_NONE, 0);
    assert_eq!(sys::WARP_MEDIA_SPEC_ALWAYS_RESIDENT, 1 << 0);
    assert_eq!(sys::WARP_MEDIA_SPEC_HAS_AUDIO, 1 << 1);

    for (mode, raw) in [
        (VisionMode::Auto, sys::WARP_VISION_MODE_AUTO),
        (VisionMode::Vram, sys::WARP_VISION_MODE_VRAM),
        (
            VisionMode::EncoderRegion,
            sys::WARP_VISION_MODE_ENCODER_REGION,
        ),
        (VisionMode::Disabled, sys::WARP_VISION_MODE_DISABLED),
    ] {
        assert_eq!(mode.to_raw(), raw);
        assert_eq!(VisionMode::from(raw), mode);
        assert_eq!(VisionMode::from_raw(raw as u32), Some(mode));
    }
    assert_eq!(VisionMode::from_raw(4), None);

    for (mode, raw) in [
        (AudioMode::Auto, sys::WARP_AUDIO_MODE_AUTO),
        (AudioMode::Vram, sys::WARP_AUDIO_MODE_VRAM),
        (
            AudioMode::EncoderRegion,
            sys::WARP_AUDIO_MODE_ENCODER_REGION,
        ),
        (AudioMode::Disabled, sys::WARP_AUDIO_MODE_DISABLED),
    ] {
        assert_eq!(mode.to_raw(), raw);
        assert_eq!(sys::warp_audio_mode_t::from(mode), raw);
        assert_eq!(AudioMode::from(raw), mode);
        assert_eq!(AudioMode::from_raw(raw as u32), Some(mode));
    }
    assert_eq!(AudioMode::from_raw(4), None);

    for (mode, raw) in [
        (PlePlacement::Auto, sys::WARP_PLE_PLACEMENT_AUTO),
        (
            PlePlacement::NvmeIoUring,
            sys::WARP_PLE_PLACEMENT_NVME_IOURING,
        ),
        (PlePlacement::HostRam, sys::WARP_PLE_PLACEMENT_HOST_RAM),
    ] {
        assert_eq!(mode.to_raw(), raw);
        assert_eq!(sys::warp_ple_placement_t::from(mode), raw);
        assert_eq!(PlePlacement::from(raw), mode);
        assert_eq!(PlePlacement::from_raw(raw as u32), Some(mode));
    }
    assert_eq!(PlePlacement::from_raw(3), None);

    // Exercise CPU-only Rust wrapper builders and error conversions.
    assert_eq!(WarpPipeline::A.to_raw(), sys::WARP_PIPELINE_A);
    assert_eq!(WarpPipeline::B.to_raw(), sys::WARP_PIPELINE_B);

    let cfg = WarpModelConfig::new("demo-model", "/tmp/demo.warp");
    assert_eq!(cfg.model_id, "demo-model");
    assert_eq!(cfg.model_path, Some(PathBuf::from("/tmp/demo.warp")));
    assert_eq!(cfg.target_residency, sys::WARP_TARGET_RESIDENCY_AUTO);
    assert_eq!(cfg.kv_codec, sys::WARP_KV_CODEC_AUTO);
    assert_eq!(cfg.speculative, sys::WARP_SPECULATIVE_AUTO);
    assert_eq!(cfg.priority, sys::WARP_MODEL_PRIORITY_AUTO);
    assert_eq!(cfg.vision_mode, VisionMode::Auto);
    assert_eq!(cfg.audio_mode, AudioMode::Auto);
    assert_eq!(cfg.ple_placement, PlePlacement::Auto);

    let reconfig_cfg = WarpModelConfig::reconfigure("demo-model");
    assert_eq!(reconfig_cfg.model_id, "demo-model");
    assert_eq!(reconfig_cfg.model_path, None);
    assert_eq!(
        reconfig_cfg.target_residency,
        sys::WARP_TARGET_RESIDENCY_AUTO
    );
    assert_eq!(reconfig_cfg.kv_codec, sys::WARP_KV_CODEC_AUTO);
    assert_eq!(reconfig_cfg.speculative, sys::WARP_SPECULATIVE_AUTO);
    assert_eq!(reconfig_cfg.priority, sys::WARP_MODEL_PRIORITY_AUTO);
    assert_eq!(reconfig_cfg.vision_mode, VisionMode::Auto);
    assert_eq!(reconfig_cfg.audio_mode, AudioMode::Auto);
    assert_eq!(reconfig_cfg.ple_placement, PlePlacement::Auto);

    let default_cfg = WarpModelConfig::default();
    assert!(default_cfg.model_id.is_empty());
    assert_eq!(default_cfg.model_path, None);
    assert_eq!(
        default_cfg.target_residency,
        sys::WARP_TARGET_RESIDENCY_AUTO
    );
    assert_eq!(default_cfg.vision_mode, VisionMode::Auto);
    assert_eq!(default_cfg.audio_mode, AudioMode::Auto);
    assert_eq!(default_cfg.ple_placement, PlePlacement::Auto);

    let load_err = ModelLoadError {
        error: WarpError::from_status(sys::WARP_REFUSED_CAPACITY),
        result: sys::warp_model_load_result_t {
            feasible: 0,
            feasibility: sys::warp_feasibility_t {
                infeasible_reason: sys::WARP_INFEASIBLE_VRAM_BUDGET as u32,
                vram_deficit_bytes: 1_073_741_824,
                ..Default::default()
            },
            ..Default::default()
        },
    };
    assert_eq!(load_err.to_string(), "WARP_REFUSED_CAPACITY");
    assert_eq!(
        load_err.result.feasibility.infeasible_reason,
        sys::WARP_INFEASIBLE_VRAM_BUDGET as u32
    );
    let converted_load_err: WarpError = load_err.into();
    assert!(converted_load_err.is_capacity_refused());

    let gen_req = WarpRequest::generate(99, "demo-model", &[2, 10, 20]);
    assert_eq!(gen_req.request_id, 99);
    assert_eq!(gen_req.task_kind, sys::WARP_TASK_GENERATE);
    assert_eq!(gen_req.prompt_tokens, &[2, 10, 20]);

    let mm_req = WarpRequest::generate_multimodal(101, "gemma4:26b");
    assert_eq!(mm_req.request_id, 101);
    assert_eq!(mm_req.task_kind, sys::WARP_TASK_GENERATE);
    assert_eq!(mm_req.flags, sys::WARP_REQ_FLAG_MULTIMODAL_PAYLOAD);
    assert!(mm_req.prompt_tokens.is_empty());
    assert_eq!(mm_req.prompt_token_count, 0);

    let cls_req = WarpRequest::classify(100, "pplx-decider:4b", 77);
    assert_eq!(cls_req.request_id, 100);
    assert_eq!(cls_req.task_kind, sys::WARP_TASK_CLASSIFY);
    assert_eq!(cls_req.priority, sys::WARP_PRIORITY_P0_SYSTEM1);
    assert_eq!(cls_req.prompt_token_count, 77);
    assert!(cls_req.prompt_tokens.is_empty());
    assert_eq!(cls_req.embed_dimensions, 0);

    let emb_req = WarpRequest::embed(102, "embed-model", 256);
    assert_eq!(emb_req.request_id, 102);
    assert_eq!(emb_req.task_kind, sys::WARP_TASK_EMBED);
    assert_eq!(emb_req.priority, sys::WARP_PRIORITY_P0_ULTRA);
    assert_eq!(emb_req.flags, sys::WARP_REQ_FLAG_NONE);
    assert_eq!(emb_req.embed_dimensions, 256);
    assert!(emb_req.prompt_tokens.is_empty());
    assert_eq!(emb_req.prompt_token_count, 0);

    let submit_err = SubmitError {
        error: WarpError::from_status(sys::WARP_REFUSED_CAPACITY),
        staging_lease: None,
        grammar_matcher: None,
    };
    assert!(format!("{submit_err:?}").contains("WARP_REFUSED_CAPACITY"));
    assert_eq!(submit_err.to_string(), "WARP_REFUSED_CAPACITY");
    let converted: WarpError = submit_err.into();
    assert!(converted.is_capacity_refused());

    // prober_run(skip_benchmarks=false) and WarpEngine::create with preprobed_result=Some fail before CUDA on device_index=-1.
    assert!(prober_run(-1, 0, false).unwrap_err().is_invalid_arg());
    let pre_err = WarpEngine::create(&WarpEngineOptions {
        device_index: -1,
        preprobed_result: Some(prober_res),
        ..Default::default()
    })
    .err()
    .expect("device_index=-1 with preprobed_result fails before CUDA");
    assert!(pre_err.is_invalid_arg());
}

#[test]
fn llg_matcher_validate_consume_regex_and_error_guards() {
    let tok = make_byte_tokenizer();

    let mut matcher = tok
        .new_regex_matcher("hi[0-9]+")
        .expect("regex matcher compiles");
    assert!(!matcher.is_error());
    assert!(!matcher.is_accepting());
    assert_eq!(matcher.error_message(), None);

    // Empty output buffer returns Ok(0).
    assert_eq!(matcher.compute_ff_tokens(&mut []).unwrap(), 0);
    // Too-small mask buffer returns Err.
    assert!(matcher.compute_mask_into(&mut []).is_err());

    // validate_tokens + consume_tokens walk to accepting state.
    let valid_tokens: Vec<u32> = b"hi42".iter().map(|&b| u32::from(b)).collect();
    assert_eq!(matcher.validate_tokens(&valid_tokens).unwrap(), 4);
    matcher.consume_tokens(&valid_tokens).unwrap();
    assert!(matcher.is_accepting());

    // Direct new_matcher and NUL guards.
    let direct = tok
        .new_matcher("regex", "ok")
        .expect("direct new_matcher succeeds");
    assert!(!direct.is_error());
    assert!(tok.new_matcher("bad\0type", "ok").is_err());
    assert!(tok.new_matcher("regex", "bad\0data").is_err());
    assert!(LlgTokenizerHandle::from_tokenizer_json(b"{\"a\":\"\0\"}", 0, 0, &[]).is_err());

    // Consuming an invalid token triggers error path.
    let mut strict = tok.new_regex_matcher("a").expect("regex matcher compiles");
    assert!(strict.consume_tokens(&[u32::from(b'z')]).is_err());
}

#[test]
fn feasibility_cpu_only_c_abi_and_infeasible_breakdown() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    // 1. Struct-size & null-pointer validation before touching filesystem or CUDA.
    let mut bad_spec = sys::warp_feasibility_model_spec_t {
        struct_size: size_of::<sys::warp_feasibility_model_spec_t>() as u32 - 1,
        ..Default::default()
    };
    let mut out_feas = sys::warp_feasibility_t::default();
    let mut good_spec_default = sys::warp_feasibility_model_spec_t::default();
    let good_budget_default = sys::warp_feasibility_budget_t::default();
    assert_eq!(
        unsafe { sys::warp_feasibility_inspect_path(c"/tmp/x.warp".as_ptr(), &mut bad_spec) },
        sys::WARP_ERR_STRUCT_SIZE
    );
    assert_eq!(
        unsafe { sys::warp_feasibility_inspect_path(ptr::null(), &mut good_spec_default) },
        sys::WARP_ERR_INVALID_ARG
    );

    let mut bad_budget = sys::warp_feasibility_budget_t {
        struct_size: size_of::<sys::warp_feasibility_budget_t>() as u32 - 1,
        ..Default::default()
    };
    let good_prober = sys::warp_prober_result_t::default();
    assert_eq!(
        unsafe { sys::warp_feasibility_budget_from_prober(&good_prober, &mut bad_budget) },
        sys::WARP_ERR_STRUCT_SIZE
    );
    assert_eq!(
        unsafe {
            sys::warp_feasibility_evaluate(
                &bad_spec,
                &good_budget_default,
                ptr::null(),
                &mut out_feas,
            )
        },
        sys::WARP_ERR_STRUCT_SIZE
    );
    assert_eq!(
        unsafe {
            sys::warp_feasibility_evaluate(
                &good_spec_default,
                &bad_budget,
                ptr::null(),
                &mut out_feas,
            )
        },
        sys::WARP_ERR_STRUCT_SIZE
    );
    let bad_req_cfg = sys::warp_model_config_t {
        struct_size: size_of::<sys::warp_model_config_t>() as u32 - 1,
        ..Default::default()
    };
    assert_eq!(
        unsafe {
            sys::warp_feasibility_evaluate(
                &good_spec_default,
                &good_budget_default,
                &bad_req_cfg,
                &mut out_feas,
            )
        },
        sys::WARP_ERR_STRUCT_SIZE
    );

    // 2. inspect_model_spec error paths (NUL and missing file) + optional golden .warp.
    let nul_path = Path::new(OsStr::from_bytes(b"/tmp/bad\0spec.warp"));
    assert!(inspect_model_spec(nul_path).unwrap_err().is_invalid_arg());
    let missing_err = inspect_model_spec(Path::new("/nonexistent/does_not_exist.warp"))
        .expect_err("missing path must fail");
    assert!(
        missing_err.status() == sys::WARP_ERR_IO || missing_err.status() == sys::WARP_ERR_NOT_FOUND,
        "unexpected status: {missing_err}"
    );

    // 3. budget_from_prober on a synthetic 16 GiB workstation prober snapshot.
    let prober = sys::warp_prober_result_t {
        sm_count: 36,
        tier: sys::WARP_TIER_16G as u32,
        tier_default_profile: sys::WARP_PROFILE_HYBRID_ELASTIC as u32,
        vram_total_bytes: 16 * GIB,
        vram_free_bytes: 15 * GIB,
        vram_usable_bytes: 15 * GIB,
        desktop_reserve_bytes: 1024 * MIB,
        va_scratch_bytes: 512 * MIB,
        cuda_graphs_pool_bytes: 192 * MIB,
        cublaslt_workspaces_bytes: 32 * MIB,
        base_runtime_overhead_bytes: 736 * MIB,
        vram_budget_for_arenas_bytes: 15 * GIB - 736 * MIB,
        effective_host_total_bytes: 64 * GIB,
        effective_host_avail_bytes: 48 * GIB,
        max_pinned_ram_budget_bytes: 24 * GIB,
        rlimit_memlock_remaining_bytes: 16 * GIB,
        ..Default::default()
    };
    let budget = budget_from_prober(&prober).expect("budget_from_prober must succeed CPU-only");
    assert_eq!(budget.gpu_tier, sys::WARP_TIER_16G as u32);
    assert_eq!(budget.sm_count, 36);
    assert_eq!(budget.vram_usable_bytes, 15 * GIB);
    assert_eq!(budget.vram_budget_for_arenas_bytes, 15 * GIB - 736 * MIB);
    assert_eq!(budget.effective_host_total_bytes, 64 * GIB);

    // 4. evaluate_feasibility: feasible synthetic model spec.
    let mut synth_spec = sys::warp_feasibility_model_spec_t {
        arch_id: 1,
        pipeline_kind: sys::WARP_PIPELINE_A as u32,
        kv_codec_mask: sys::WARP_KV_CODEC_MASK_BF16,
        supported_speculative_mask: sys::WARP_SPEC_MASK_NONE,
        default_priority: sys::WARP_MODEL_PRIORITY_P1 as u32,
        native_context_tokens: 32_768,
        vocab_size: 32_768,
        hidden_size: 2_048,
        swa_layers: 16,
        global_layers: 4,
        swa_kv_heads: 4,
        swa_head_dim: 256,
        swa_window_size: 1_024,
        global_kv_heads: 2,
        global_head_dim: 512,
        global_k_eq_v: 1,
        default_max_batch: 4,
        vram_weights_bytes: 4 * GIB,
        ..Default::default()
    };

    let ok_feas = evaluate_feasibility(&synth_spec, &budget, None)
        .expect("evaluate_feasibility must succeed on valid synthetic spec");
    assert_eq!(ok_feas.feasible, 1);
    assert_eq!(ok_feas.infeasible_reason, sys::WARP_INFEASIBLE_NONE as u32);
    assert_eq!(ok_feas.vram_weights_bytes, 4 * GIB);
    assert!(ok_feas.vram_kv_budget_bytes > 0);
    assert_eq!(ok_feas.vram_deficit_bytes, 0);

    // 5. evaluate_feasibility: over-budget VRAM failure populates deficit breakdown.
    synth_spec.vram_weights_bytes = 24 * GIB;
    let oom_feas = evaluate_feasibility(&synth_spec, &budget, None)
        .expect("evaluate_feasibility returns Ok with feasible == 0 on budget deficit");
    assert_eq!(oom_feas.feasible, 0);
    assert_eq!(
        oom_feas.infeasible_reason,
        sys::WARP_INFEASIBLE_VRAM_BUDGET as u32
    );
    assert!(oom_feas.vram_deficit_bytes > 0);
    assert!(oom_feas.vram_total_required_bytes > oom_feas.vram_available_bytes);

    // 6. evaluate_feasibility: unsupported KV codec override on BF16-only spec.
    synth_spec.vram_weights_bytes = 4 * GIB;
    let bad_codec_cfg = WarpModelConfig {
        kv_codec: sys::WARP_KV_CODEC_INT8,
        ..Default::default()
    };
    let codec_feas = evaluate_feasibility(&synth_spec, &budget, Some(&bad_codec_cfg))
        .expect("evaluate_feasibility must evaluate explicit codec override");
    assert_eq!(codec_feas.feasible, 0);
    assert_eq!(
        codec_feas.infeasible_reason,
        sys::WARP_INFEASIBLE_UNSUPPORTED_KV_CODEC as u32
    );

    // 7. Optional CPU-only golden .warp inspection + evaluation when present on disk.
    let golden = Path::new("/home/arrase/Develop/warp/.warp_golden/gemma4:12b-it-qat-mxfp8.warp");
    if golden.is_file() {
        let inspected = inspect_model_spec(golden).expect("golden .warp inspection must succeed");
        assert!(inspected.vram_weights_bytes > 0);
        assert!(inspected.native_context_tokens > 0);
        assert_ne!(
            inspected.media_flags & sys::WARP_MEDIA_SPEC_ALWAYS_RESIDENT,
            0
        );
        assert_ne!(inspected.media_flags & sys::WARP_MEDIA_SPEC_HAS_AUDIO, 0);
        let golden_feas = evaluate_feasibility(&inspected, &budget, None)
            .expect("golden .warp feasibility evaluation must succeed");
        assert_eq!(golden_feas.feasible, 1);
        assert!(golden_feas.vram_kv_budget_bytes > 0);
    }
}

#[test]
fn multimodal_audio_and_interleaved_layout_contract() {
    let img_spec = MediaItemWriteSpec {
        kind: MediaKind::ImageRgb8,
        token_offset: 2,
        token_count: 2,
        dim0: 48,
        dim1: 96,
        dim2: 3,
        byte_length: 48 * 96 * 3,
        content_hash: [0x11; 16],
    };
    let pcm_spec = MediaItemWriteSpec {
        kind: MediaKind::AudioPcm16k,
        token_offset: 6,
        token_count: 1,
        dim0: 640,
        dim1: 1,
        dim2: 4,
        byte_length: 640 * 4,
        content_hash: [0x22; 16],
    };
    let mel_spec = MediaItemWriteSpec {
        kind: MediaKind::AudioMel128,
        token_offset: 9,
        token_count: 1,
        dim0: 4,
        dim1: 128,
        dim2: 4,
        byte_length: 4 * 128 * 4,
        content_hash: [0x33; 16],
    };

    assert_eq!(img_spec.kind.to_raw() as u32, 1);
    assert_eq!(pcm_spec.kind.to_raw() as u32, 2);
    assert_eq!(mel_spec.kind.to_raw() as u32, 3);

    // Odd token count (11) verifies 8-byte descriptor alignment + 64-byte item alignment across
    // interleaved ImageRgb8 + AudioPcm16k + AudioMel128 items.
    let lengths = [
        img_spec.byte_length as usize,
        pcm_spec.byte_length as usize,
        mel_spec.byte_length as usize,
    ];
    let layout = StagingLease::multimodal_payload_layout(11, &lengths)
        .expect("interleaved multimodal layout must succeed");
    assert_eq!(layout.tokens_byte_offset, 32);
    // 32 + 11 * 4 = 76 -> aligned to 8 = 80.
    assert_eq!(layout.items_byte_offset, 80);
    assert_eq!(layout.item_byte_offsets.len(), 3);
    for (idx, (&off, &len)) in layout.item_byte_offsets.iter().zip(&lengths).enumerate() {
        assert_eq!(
            off % 64,
            0,
            "item {idx} offset {off} must be 64-byte aligned"
        );
        if idx > 0 {
            let prev_end = layout.item_byte_offsets[idx - 1] + lengths[idx - 1];
            assert!(off >= prev_end, "item {idx} overlaps previous item");
        }
        assert!(off + len <= layout.total_payload_bytes);
    }
    assert_eq!(
        layout.total_payload_bytes,
        layout.item_byte_offsets[2] + lengths[2]
    );
}

#[test]
fn embed_batch_payload_layout_and_pipeline_b_contract() {
    // 1. Text-only embed batch layout: media offsets are zeroed.
    let text_layout = StagingLease::embed_batch_payload_layout(3, 19, &[])
        .expect("text-only embed layout must succeed");
    assert_eq!(text_layout.tokens_byte_offset, 48);
    assert_eq!(text_layout.seq_offsets_byte_offset, 48 + 19 * 4);
    assert_eq!(text_layout.items_byte_offset, 0);
    assert_eq!(text_layout.item_seq_indices_byte_offset, 0);
    assert!(text_layout.item_byte_offsets.is_empty());
    assert_eq!(text_layout.total_payload_bytes, 48 + 19 * 4 + 4 * 4);

    // 2. Batched multimodal embed layout: 8B descriptors + 4B seq_indices + 64B media blobs.
    let img_item = EmbedMediaItemWriteSpec {
        seq_index: 0,
        spec: MediaItemWriteSpec {
            kind: MediaKind::ImageRgb8,
            token_offset: 2,
            token_count: 9,
            dim0: 144,
            dim1: 144,
            dim2: 3,
            byte_length: 144 * 144 * 3,
            content_hash: [0x11; 16],
        },
    };
    let mel_item = EmbedMediaItemWriteSpec {
        seq_index: 1,
        spec: MediaItemWriteSpec {
            kind: MediaKind::AudioMel128,
            token_offset: 2,
            token_count: 20,
            dim0: 80,
            dim1: 128,
            dim2: 4,
            byte_length: 80 * 128 * 4,
            content_hash: [0x22; 16],
        },
    };
    let lengths = [
        img_item.spec.byte_length as usize,
        mel_item.spec.byte_length as usize,
    ];
    // batch_size = 2, total_tokens = 36 => 48 + 144 = 192; 192 + 12 = 204 -> aligned to 8 = 208.
    let mm_layout = StagingLease::embed_batch_payload_layout(2, 36, &lengths)
        .expect("multimodal embed layout must succeed");
    assert_eq!(mm_layout.tokens_byte_offset, 48);
    assert_eq!(mm_layout.seq_offsets_byte_offset, 192);
    assert_eq!(mm_layout.items_byte_offset, 208);
    assert_eq!(mm_layout.item_seq_indices_byte_offset, 208 + 2 * 56);
    assert_eq!(mm_layout.item_byte_offsets.len(), 2);
    for (idx, (&off, &len)) in mm_layout.item_byte_offsets.iter().zip(&lengths).enumerate() {
        assert_eq!(off % 64, 0, "embed item {idx} offset must be 64B aligned");
        if idx > 0 {
            assert!(off >= mm_layout.item_byte_offsets[idx - 1] + lengths[idx - 1]);
        }
        assert!(off + len <= mm_layout.total_payload_bytes);
    }
    assert_eq!(
        mm_layout.total_payload_bytes,
        mm_layout.item_byte_offsets[1] + lengths[1]
    );

    // 3. Invalid layout arguments return None.
    assert!(StagingLease::embed_batch_payload_layout(0, 4, &[]).is_none());
    assert!(StagingLease::embed_batch_payload_layout(4, 3, &[]).is_none());
    assert!(StagingLease::embed_batch_payload_layout(1, usize::MAX, &[]).is_none());
    assert!(StagingLease::embed_batch_payload_layout(1, 4, &[usize::MAX]).is_none());

    // 4. Pipeline B C-ABI checks on NULL engine (accepted pipeline enum, validated before CUDA).
    let mut fd = -1;
    assert_eq!(
        unsafe { sys::warp_engine_event_fd(ptr::null_mut(), sys::WARP_PIPELINE_B, &mut fd) },
        sys::WARP_ERR_INVALID_ARG
    );
    let mut ev_count = 0u32;
    assert_eq!(
        unsafe {
            sys::warp_drain_events(
                ptr::null_mut(),
                sys::WARP_PIPELINE_B,
                ptr::null_mut(),
                0,
                &mut ev_count,
            )
        },
        sys::WARP_ERR_INVALID_ARG
    );
}

#[test]
fn feasibility_ple_placement_and_qsa_c_abi_contract() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    // Locked PagePacked56Per4K table size (10.90 GiB) and Way8 + 4 KiB bounce host RAM (~81.0 MiB).
    const PLE_TABLE_BYTES: u64 = 11_703_119_872;
    const EXPECTED_IOURING_RAM_BYTES: u64 = 84_942_848;

    let make_prober =
        |host_total_gib: u64, host_avail_gib: u64, pinned_gib: u64| sys::warp_prober_result_t {
            sm_count: 36,
            tier: sys::WARP_TIER_16G as u32,
            tier_default_profile: sys::WARP_PROFILE_HYBRID_ELASTIC as u32,
            vram_total_bytes: 16 * GIB,
            vram_free_bytes: 15 * GIB,
            vram_usable_bytes: 15 * GIB,
            desktop_reserve_bytes: 1024 * MIB,
            va_scratch_bytes: 224 * MIB,
            cuda_graphs_pool_bytes: 476 * MIB,
            cublaslt_workspaces_bytes: 32 * MIB,
            base_runtime_overhead_bytes: 732 * MIB,
            vram_budget_for_arenas_bytes: 15 * GIB - 732 * MIB,
            effective_host_total_bytes: host_total_gib * GIB,
            effective_host_avail_bytes: host_avail_gib * GIB,
            max_pinned_ram_budget_bytes: pinned_gib * GIB,
            rlimit_memlock_remaining_bytes: host_avail_gib * GIB,
            ..Default::default()
        };

    let budget_32g = budget_from_prober(&make_prober(32, 24, 20)).expect("32 GiB budget");
    let budget_64g = budget_from_prober(&make_prober(64, 52, 24)).expect("64 GiB budget");
    assert_eq!(budget_32g.effective_host_total_bytes, 32 * GIB);
    assert_eq!(budget_64g.effective_host_total_bytes, 64 * GIB);

    let ple_spec = sys::warp_feasibility_model_spec_t {
        arch_id: 4,
        pipeline_kind: sys::WARP_PIPELINE_A as u32,
        kv_codec_mask: sys::WARP_KV_CODEC_MASK_INT8 | sys::WARP_KV_CODEC_MASK_NVFP4_FWHT256,
        supported_speculative_mask: sys::WARP_SPEC_MASK_NONE,
        default_priority: sys::WARP_MODEL_PRIORITY_P1 as u32,
        native_context_tokens: 1_048_576,
        vocab_size: 248_320,
        hidden_size: 2_048,
        global_layers: 10,
        global_kv_heads: 2,
        global_head_dim: 256,
        global_rotary_pairs: 32,
        gdn_layers: 30,
        gdn_v_heads: 32,
        gdn_k_heads: 16,
        gdn_head_dim: 128,
        gdn_conv_kernel: 4,
        default_max_batch: 1,
        vram_weights_bytes: 4_613_734_400,
        vram_experts_bytes: 18_119_393_280,
        moe_layers: 40,
        moe_num_experts: 256,
        moe_blob_stride_bytes: 1_769_472,
        ple_bytes: PLE_TABLE_BYTES,
        ple_iouring_ram_bytes: 0,
        qsa_indexer_head_dim: 128,
        qsa_indexer_compress_ratio: 4,
        ..Default::default()
    };

    // 1. 32 GiB host (< 60 GiB) AUTO -> NVME_IOURING (~81.0 MiB default from C++ compute_ple_iouring_host_ram_bytes()).
    let auto_cfg = WarpModelConfig {
        max_batch: 1,
        max_context_tokens: 32_768,
        ..Default::default()
    };
    let f32 = evaluate_feasibility(&ple_spec, &budget_32g, Some(&auto_cfg)).expect("32G eval");
    assert_eq!(f32.feasible, 1);
    assert_eq!(
        f32.recommended_ple_placement,
        sys::WARP_PLE_PLACEMENT_NVME_IOURING as u32
    );
    assert_eq!(f32.host_ple_bytes, EXPECTED_IOURING_RAM_BYTES);
    assert_eq!(f32.host_ram_bytes, EXPECTED_IOURING_RAM_BYTES);

    // 2. 64 GiB host (>= 60 GiB) AUTO -> HOST_RAM (10.90 GiB locked PagePacked56Per4K PLE RAM).
    let f64 = evaluate_feasibility(&ple_spec, &budget_64g, Some(&auto_cfg)).expect("64G eval");
    assert_eq!(f64.feasible, 1);
    assert_eq!(
        f64.recommended_ple_placement,
        sys::WARP_PLE_PLACEMENT_HOST_RAM as u32
    );
    assert_eq!(f64.host_ple_bytes, PLE_TABLE_BYTES);
    assert_eq!(f64.host_ram_bytes, PLE_TABLE_BYTES);

    // 3. Forced NVME_IOURING on 64 GiB host overrides AUTO to ~81.0 MiB default.
    let io_cfg = WarpModelConfig {
        ple_placement: PlePlacement::NvmeIoUring,
        ..auto_cfg.clone()
    };
    let f64_io = evaluate_feasibility(&ple_spec, &budget_64g, Some(&io_cfg)).expect("64G io");
    assert_eq!(f64_io.feasible, 1);
    assert_eq!(
        f64_io.recommended_ple_placement,
        sys::WARP_PLE_PLACEMENT_NVME_IOURING as u32
    );
    assert_eq!(f64_io.host_ple_bytes, EXPECTED_IOURING_RAM_BYTES);

    // 4. Forced HOST_RAM on 32 GiB host (24 GiB avail < 17.34 GiB MoE + 10.90 GiB PLE) -> OOM.
    let hr_cfg = WarpModelConfig {
        ple_placement: PlePlacement::HostRam,
        ..auto_cfg.clone()
    };
    let f32_hr = evaluate_feasibility(&ple_spec, &budget_32g, Some(&hr_cfg)).expect("32G hr");
    assert_eq!(f32_hr.feasible, 0);
    assert_eq!(
        f32_hr.infeasible_reason,
        sys::WARP_INFEASIBLE_HOST_RAM_BUDGET as u32
    );
    assert_eq!(f32_hr.host_ple_bytes, PLE_TABLE_BYTES);
    assert!(f32_hr.ram_deficit_bytes > 0);

    // 5. Non-PLE model rejects explicit NVME_IOURING / HOST_RAM.
    let mut non_ple = ple_spec;
    non_ple.ple_bytes = 0;
    non_ple.ple_iouring_ram_bytes = 0;
    for placement in [PlePlacement::NvmeIoUring, PlePlacement::HostRam] {
        let cfg = WarpModelConfig {
            ple_placement: placement,
            ..auto_cfg.clone()
        };
        let res = evaluate_feasibility(&non_ple, &budget_64g, Some(&cfg)).expect("non-PLE eval");
        assert_eq!(res.feasible, 0);
        assert_eq!(
            res.infeasible_reason,
            sys::WARP_INFEASIBLE_UNSUPPORTED_PLE_PLACEMENT as u32
        );
    }

    // 6. C-ABI rejects invalid ple_placement enum and nonzero reserved_ple.
    let mut out_feas = sys::warp_feasibility_t::default();
    let bad_ple_enum = sys::warp_model_config_t {
        ple_placement: 3,
        ..Default::default()
    };
    assert_eq!(
        unsafe {
            sys::warp_feasibility_evaluate(&ple_spec, &budget_64g, &bad_ple_enum, &mut out_feas)
        },
        sys::WARP_ERR_INVALID_ARG
    );
    let bad_reserved_ple = sys::warp_model_config_t {
        reserved_ple: 1,
        ..Default::default()
    };
    assert_eq!(
        unsafe {
            sys::warp_feasibility_evaluate(&ple_spec, &budget_64g, &bad_reserved_ple, &mut out_feas)
        },
        sys::WARP_ERR_INVALID_ARG
    );
    let mut load_res = sys::warp_model_load_result_t::default();
    assert_eq!(
        unsafe { sys::warp_model_load(ptr::null_mut(), &bad_ple_enum, &mut load_res) },
        sys::WARP_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { sys::warp_model_load(ptr::null_mut(), &bad_reserved_ple, &mut load_res) },
        sys::WARP_ERR_INVALID_ARG
    );

    // 7. DFlash 2 drafter fields round-trip across C-ABI and are charged strictly when ENABLED.
    const DFLASH2_VRAM_BYTES: u64 = 198 * MIB;
    const DFLASH2_PINNED_BYTES: u64 = 254_279_680;
    const DFLASH2_SLOT_BYTES: u64 = 10_813_440;
    let dflash_spec = sys::warp_feasibility_model_spec_t {
        supported_speculative_mask: sys::WARP_SPEC_MASK_ENABLED | sys::WARP_SPEC_MASK_SUFFIX_ONLY,
        vram_drafter_bytes: DFLASH2_VRAM_BYTES,
        pinned_drafter_bytes: DFLASH2_PINNED_BYTES,
        vram_drafter_slot_bytes: DFLASH2_SLOT_BYTES,
        ..ple_spec
    };
    let dflash_on_cfg = WarpModelConfig {
        speculative: sys::WARP_SPECULATIVE_ENABLED,
        max_batch: 2,
        max_context_tokens: 32_768,
        ..Default::default()
    };
    let dflash_off_cfg = WarpModelConfig {
        speculative: sys::WARP_SPECULATIVE_DISABLED,
        ..dflash_on_cfg.clone()
    };
    let dflash_park_cfg = WarpModelConfig {
        target_residency: sys::WARP_TARGET_RESIDENCY_RAM_PARKED,
        ..dflash_on_cfg.clone()
    };
    let dflash_park_off_cfg = WarpModelConfig {
        target_residency: sys::WARP_TARGET_RESIDENCY_RAM_PARKED,
        ..dflash_off_cfg.clone()
    };
    let f_on = evaluate_feasibility(&dflash_spec, &budget_64g, Some(&dflash_on_cfg))
        .expect("dflash2 enabled eval");
    let f_off = evaluate_feasibility(&dflash_spec, &budget_64g, Some(&dflash_off_cfg))
        .expect("dflash2 disabled eval");
    let f_park = evaluate_feasibility(&dflash_spec, &budget_64g, Some(&dflash_park_cfg))
        .expect("dflash2 parked eval");
    let f_park_off = evaluate_feasibility(&dflash_spec, &budget_64g, Some(&dflash_park_off_cfg))
        .expect("dflash2 parked disabled eval");
    assert_eq!(f_on.feasible, 1);
    assert_eq!(f_off.feasible, 1);
    assert_eq!(f_park.feasible, 1);
    assert_eq!(f_park_off.feasible, 1);
    assert_eq!(f_on.pinned_drafter_bytes, DFLASH2_PINNED_BYTES);
    assert_eq!(f_on.vram_drafter_slot_bytes, DFLASH2_SLOT_BYTES);
    assert_eq!(
        f_on.vram_weights_bytes,
        f_off.vram_weights_bytes + DFLASH2_VRAM_BYTES + 22 * MIB
    );
    assert_eq!(
        f_on.pinned_ram_bytes,
        f_off.pinned_ram_bytes + DFLASH2_PINNED_BYTES
    );
    assert_eq!(f_off.pinned_drafter_bytes, 0);
    assert_eq!(f_off.vram_drafter_slot_bytes, 0);
    assert_eq!(f_park.pinned_drafter_bytes, 0);
    assert_eq!(f_park.vram_drafter_slot_bytes, 0);
    assert_eq!(f_park.vram_weights_bytes, 0);
    assert_eq!(f_park.pinned_ram_bytes, f_park_off.pinned_ram_bytes);
    assert_eq!(f_park.host_mlocked_bytes, f_park_off.host_mlocked_bytes);
    assert_eq!(f_park.host_ram_bytes, f_park_off.host_ram_bytes);
}
