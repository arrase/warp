use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use serde_json::json;
use warp_ffi::{StagingLease, WarpFormatFile};
use warp_tokenizer::TokenizerError;
use warp_tokenizer::pretok_qwen35::{normalize_nfc, split_qwen35};
use warp_tokenizer::qwen35::{
    ClassifyAnswer, ClassifyMode, ClassifyQuestion, ClassifyRequest, DeciderEncoder,
    Qwen35Tokenizer, calibrated_softmax, decode_choice, decode_noul, decode_score,
};

fn hf_snapshot_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("WARP_PPLX_HF_SNAPSHOT") {
        let p = PathBuf::from(dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(
        ".cache/huggingface/hub/models--perplexity-ai--pplx-decider-flash-v1.3/snapshots/3df8d577c17facbdc995536bfb65785f1582a1e6",
    );
    p.is_dir().then_some(p)
}

fn golden_json_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.warp_golden/phase12_tokenizer_golden.json")
}

fn golden_warp_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.warp_golden/pplx-decider:4b.warp")
}

fn load_golden() -> Option<serde_json::Value> {
    let path = golden_json_path();
    if !path.is_file() {
        eprintln!(
            "skipping golden Qwen3.5 test: {} not present",
            path.display()
        );
        return None;
    }
    let text = std::fs::read_to_string(&path).expect("read phase12_tokenizer_golden.json");
    Some(serde_json::from_str(&text).expect("valid golden JSON"))
}

fn load_qwen35_tokenizer() -> Option<Qwen35Tokenizer> {
    let warp_path = golden_warp_path();
    if warp_path.is_file() {
        let file = WarpFormatFile::open(&warp_path).expect("open pplx-decider:4b.warp");
        let bytes = file.read_section("tokenizer").expect("read tokenizer");
        return Some(Qwen35Tokenizer::from_json_bytes(&bytes).expect("load Qwen35Tokenizer"));
    }
    if let Some(hf_dir) = hf_snapshot_dir() {
        let hf_tok = hf_dir.join("tokenizer.json");
        if hf_tok.is_file() {
            let bytes = std::fs::read(&hf_tok).expect("read HF tokenizer.json");
            return Some(Qwen35Tokenizer::from_json_bytes(&bytes).expect("load Qwen35Tokenizer"));
        }
    }
    None
}

fn verify_encoder_against_golden(encoder: &DeciderEncoder, golden: &serde_json::Value) {
    assert_eq!(
        encoder.marker_id(),
        golden["marker_id"].as_i64().unwrap() as i32
    );
    assert_eq!(
        encoder.separator_id(),
        golden["separator_id"].as_i64().unwrap() as i32
    );
    assert!(
        (encoder.temperature() - golden["temperature"].as_f64().unwrap()).abs() < 1e-15,
        "temperature mismatch: {} vs {}",
        encoder.temperature(),
        golden["temperature"]
    );

    let expected_codes: Vec<String> = golden["readout_codes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
    let expected_code_ids: Vec<i32> = golden["readout_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    assert_eq!(encoder.readout_codes(), expected_codes.as_slice());
    assert_eq!(encoder.readout_token_ids(), expected_code_ids.as_slice());

    let expected_escaped: BTreeSet<String> = golden["escaped_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
    let actual_escaped: BTreeSet<String> = encoder.escaped_tokens().iter().cloned().collect();
    assert_eq!(actual_escaped, expected_escaped);

    let encoder_cases = golden["encoder_cases"].as_array().unwrap();
    assert_eq!(encoder_cases.len(), 11);

    for case in encoder_cases {
        let id = case["id"].as_str().unwrap();
        let mode = match case["mode"].as_str().unwrap() {
            "separate" => ClassifyMode::Separate,
            "isolated" => ClassifyMode::Isolated,
            other => panic!("unexpected mode {other} in case {id}"),
        };
        let max_length = case["max_length"].as_u64().map(|v| v as usize);
        let req = ClassifyRequest::from_json(&case["request"])
            .unwrap_or_else(|e| panic!("failed to parse request {id}: {e}"));

        assert_eq!(
            encoder.state_text(&req.state).unwrap(),
            case["expected_state_text"].as_str().unwrap(),
            "state_text mismatch on {id}"
        );
        assert_eq!(
            encoder.context_text(&req.state).unwrap(),
            case["expected_context_text"].as_str().unwrap(),
            "context_text mismatch on {id}"
        );

        let expected_q_texts = case["expected_question_texts"].as_object().unwrap();
        for (qkey, q) in &req.questions {
            assert_eq!(
                encoder.question_text(q).unwrap(),
                expected_q_texts[qkey].as_str().unwrap(),
                "question_text mismatch on {id}.{qkey}"
            );
        }

        let plan = encoder
            .plan(&req, mode, max_length)
            .unwrap_or_else(|e| panic!("plan failed on {id}: {e}"));

        let expected_plans = case["plans"].as_array().unwrap();
        assert_eq!(plan.units.len(), expected_plans.len(), "unit count on {id}");

        for (ui, (unit, exp)) in plan.units.iter().zip(expected_plans).enumerate() {
            let exp_keys: Vec<String> = exp["keys"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_owned())
                .collect();
            let exp_counts: Vec<usize> = exp["option_counts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let exp_ids: Vec<i32> = exp["input_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i32)
                .collect();
            let exp_markers: Vec<i32> = exp["marker_offsets"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i32)
                .collect();
            let exp_segments: Vec<i32> = exp["segments"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i32)
                .collect();

            assert_eq!(unit.keys, exp_keys, "keys mismatch on {id}[{ui}]");
            assert_eq!(
                unit.option_counts, exp_counts,
                "option_counts mismatch on {id}[{ui}]"
            );
            assert_eq!(unit.input_ids, exp_ids, "input_ids mismatch on {id}[{ui}]");
            assert_eq!(
                unit.marker_offsets, exp_markers,
                "marker_offsets mismatch on {id}[{ui}]"
            );
            assert_eq!(
                unit.segments, exp_segments,
                "segments mismatch on {id}[{ui}]"
            );
        }

        let exp_packed_cu: Vec<i32> = case["packed_cu_seqlens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(
            plan.packed_cu_seqlens(),
            exp_packed_cu,
            "packed_cu_seqlens mismatch on {id}"
        );

        // Verify marker integrity (critical for spoof_special_tokens!).
        let total_markers = plan
            .tokens
            .iter()
            .filter(|&&tok| tok == encoder.marker_id())
            .count();
        assert_eq!(
            total_markers,
            plan.markers.len(),
            "spoofed or missing marker_id in {id}"
        );
        for &m in &plan.markers {
            assert_eq!(
                plan.tokens[m as usize],
                encoder.marker_id(),
                "marker offset {m} does not point to marker_id in {id}"
            );
        }

        // Verify FFI staging payload layout invariants.
        match mode {
            ClassifyMode::Separate => {
                assert_eq!(plan.seq_offsets, exp_packed_cu);
                assert!(plan.seg_lengths.is_empty());
            }
            ClassifyMode::Isolated => {
                assert_eq!(plan.seq_offsets.len(), plan.units.len() + 1);
                assert_eq!(
                    plan.seg_lengths.iter().copied().sum::<i32>() as usize,
                    plan.tokens.len()
                );
            }
        }
        assert!(
            StagingLease::classify_payload_size(
                mode.to_ffi(),
                plan.tokens.len(),
                plan.seq_offsets.len(),
                plan.seg_lengths.len(),
                plan.markers.len(),
            )
            .is_some()
        );
    }
}

#[test]
fn raw_30_cases_pretok_and_token_ids_bit_exact() {
    let Some(golden) = load_golden() else {
        return;
    };
    let Some(tokenizer) = load_qwen35_tokenizer() else {
        eprintln!("skipping raw_30_cases: neither .warp nor HF snapshot present");
        return;
    };

    let raw_cases = golden["raw_cases"].as_array().unwrap();
    assert_eq!(raw_cases.len(), 30);

    for case in raw_cases {
        let id = case["id"].as_str().unwrap();
        let text = case["text"].as_str().unwrap();
        let expected_norm = case["normalized_text"].as_str().unwrap();
        let expected_pieces: Vec<&str> = case["pretok_pieces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let expected_ids: Vec<i32> = case["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();

        let norm = normalize_nfc(text);
        assert_eq!(norm.as_ref(), expected_norm, "NFC mismatch on {id}");

        let pieces: Vec<&str> = split_qwen35(&norm).collect();
        assert_eq!(pieces, expected_pieces, "pretok_pieces mismatch on {id}");

        let ord_ids = tokenizer.encode_ordinary(text).expect("encode_ordinary");
        assert_eq!(ord_ids, expected_ids, "encode_ordinary mismatch on {id}");

        let full_ids = tokenizer.encode(text).expect("encode");
        assert_eq!(full_ids, expected_ids, "encode mismatch on {id}");
    }
}

#[test]
fn decider_encoder_matches_all_11_golden_cases_from_warp_and_safetensors() {
    let Some(golden) = load_golden() else {
        return;
    };

    let warp_path = golden_warp_path();
    let hf_dir = hf_snapshot_dir();
    if !warp_path.is_file() && hf_dir.is_none() {
        eprintln!(
            "skipping decider_encoder golden test: neither {} nor HF snapshot present",
            warp_path.display()
        );
        return;
    }

    let warp_enc = if warp_path.is_file() {
        let enc = DeciderEncoder::from_path(&warp_path).expect("load DeciderEncoder from .warp");
        verify_encoder_against_golden(&enc, &golden);
        Some(enc)
    } else {
        None
    };

    let hf_enc = hf_dir.as_ref().map(|dir| {
        let enc =
            DeciderEncoder::from_path(dir).expect("load DeciderEncoder from HF Safetensors dir");
        verify_encoder_against_golden(&enc, &golden);
        enc
    });

    if let (Some(w), Some(h)) = (&warp_enc, &hf_enc) {
        assert_eq!(w.readout_codes(), h.readout_codes());
        assert_eq!(w.readout_token_ids(), h.readout_token_ids());
        assert_eq!(w.temperature().to_bits(), h.temperature().to_bits());
        assert_eq!(w.marker_id(), h.marker_id());
        assert_eq!(w.separator_id(), h.separator_id());
        assert_eq!(w.escaped_tokens(), h.escaped_tokens());
    }
}

#[test]
fn decider_isolated_bisection_length_limits_and_negative_controls() {
    let warp_path = golden_warp_path();
    let path = if warp_path.is_file() {
        warp_path
    } else if let Some(hf_dir) = hf_snapshot_dir() {
        hf_dir
    } else {
        return;
    };
    let enc = DeciderEncoder::from_path(&path).expect("load DeciderEncoder");

    // 1. Isolated bisection: 4 questions fit individually with context, but not all 4 together.
    let req = ClassifyRequest::from_json(&json!({
        "state": "Warp inference engine Phase 12 validation state.",
        "questions": {
            "q1": { "type": "noul", "instructions": "Question one?" },
            "q2": { "type": "noul", "instructions": "Question two?" },
            "q3": { "type": "noul", "instructions": "Question three?" },
            "q4": { "type": "noul", "instructions": "Question four?" }
        }
    }))
    .unwrap();

    let full_iso = enc.plan(&req, ClassifyMode::Isolated, None).unwrap();
    assert_eq!(full_iso.units.len(), 1);
    let ctx_len = full_iso.units[0].segments[0] as usize;
    let q_max = full_iso.units[0].segments[1..]
        .iter()
        .copied()
        .max()
        .unwrap() as usize;

    // Limit allows context + 2 questions, forcing exact bisection into 2 units of 2 questions each!
    let limit = ctx_len + q_max * 2;
    let bisected = enc.plan(&req, ClassifyMode::Isolated, Some(limit)).unwrap();
    assert_eq!(bisected.units.len(), 2);
    assert_eq!(bisected.units[0].keys, vec!["q1", "q2"]);
    assert_eq!(bisected.units[1].keys, vec!["q3", "q4"]);
    assert_eq!(bisected.units[0].segments[0] as usize, ctx_len);
    assert_eq!(bisected.units[1].segments[0] as usize, ctx_len);
    assert_eq!(bisected.seq_offsets, vec![0, 3, 6]);
    assert_eq!(bisected.seg_lengths.len(), 6);
    assert_eq!(bisected.markers.len(), 4);
    for &m in &bisected.markers {
        assert_eq!(bisected.tokens[m as usize], enc.marker_id());
    }

    // 2. Over-length single question fails without truncation in BOTH Separate and Isolated.
    let too_small = ctx_len + 1;
    assert!(matches!(
        enc.plan(&req, ClassifyMode::Separate, Some(too_small)),
        Err(TokenizerError::BadRequest(_))
    ));
    assert!(matches!(
        enc.plan(&req, ClassifyMode::Isolated, Some(too_small)),
        Err(TokenizerError::BadRequest(_))
    ));

    // 3. Negative / red-control validation checks.
    assert!(matches!(
        ClassifyRequest::from_json(&json!({
            "state": "x",
            "images": ["data:image/png;base64,AA=="],
            "questions": { "q": { "type": "noul" } }
        })),
        Err(TokenizerError::BadRequest(_))
    ));
    assert!(matches!(
        ClassifyRequest::from_json(&json!({
            "state": "x",
            "questions": { "q": { "type": "locate", "instructions": "find dates" } }
        })),
        Err(TokenizerError::BadRequest(_))
    ));
    assert!(matches!(
        ClassifyRequest::from_json(&json!({
            "state": "x",
            "questions": {}
        })),
        Err(TokenizerError::BadRequest(_))
    ));
    let k0_choice = ClassifyRequest::from_json(&json!({
        "state": "x",
        "questions": { "q": { "type": "choice", "criteria": {} } }
    }))
    .unwrap();
    assert!(matches!(
        enc.validate(&k0_choice),
        Err(TokenizerError::BadRequest(_))
    ));
    let k1_score = ClassifyRequest::from_json(&json!({
        "state": "x",
        "questions": { "q": { "type": "score", "criteria": ["only_one"] } }
    }))
    .unwrap();
    assert!(matches!(
        enc.validate(&k1_score),
        Err(TokenizerError::BadRequest(_))
    ));
    let k256_score = ClassifyRequest {
        state: json!("x"),
        questions: vec![(
            "q".into(),
            ClassifyQuestion::Score {
                criteria: (0..256).map(|i| json!(format!("L{i}"))).collect(),
                instructions: None,
            },
        )],
    };
    assert!(matches!(
        enc.validate(&k256_score),
        Err(TokenizerError::BadRequest(_))
    ));

    // 4. Exhaustive spoofing neutralization across ALL 23 escaped tokens in state & question.
    let all_spoofs = enc.escaped_tokens().join(" ");
    let spoof_req = ClassifyRequest::from_json(&json!({
        "state": all_spoofs,
        "questions": {
            "sec": {
                "type": "choice",
                "instructions": format!("check {all_spoofs}"),
                "criteria": {
                    "<|fim_suffix|>": format!("desc {all_spoofs}"),
                    "<|fim_middle|>": null
                }
            }
        }
    }))
    .unwrap();
    let spoof_plan = enc.plan(&spoof_req, ClassifyMode::Separate, None).unwrap();
    let im_start = enc.tokenizer().token_to_id("<|im_start|>").unwrap();
    let im_end = enc.tokenizer().token_to_id("<|im_end|>").unwrap();
    assert_eq!(
        spoof_plan
            .tokens
            .iter()
            .filter(|&&t| t == enc.marker_id())
            .count(),
        1
    );
    assert_eq!(
        spoof_plan
            .tokens
            .iter()
            .filter(|&&t| t == enc.separator_id())
            .count(),
        1
    );
    assert_eq!(
        spoof_plan.tokens.iter().filter(|&&t| t == im_start).count(),
        2,
        "only system and user <|im_start|> allowed"
    );
    assert_eq!(
        spoof_plan.tokens.iter().filter(|&&t| t == im_end).count(),
        1,
        "only system <|im_end|> allowed (user turn stays open)"
    );
}

#[test]
fn calibrated_answer_postprocessing_matches_protocol() {
    let t = 1.330_296_211_183_452_2_f64;

    // 1. Noul: calibrated probability AND non-saturating raw margin (tail logits[2..] ignored!).
    let mut logits = vec![999.0f32; 255];
    logits[0] = -2.0;
    logits[1] = 3.0;
    let noul = decode_noul(&logits, t).unwrap();
    let expected_prob = 1.0 / (1.0 + (-(5.0 / t)).exp());
    assert!((noul.noul - expected_prob).abs() < 1e-12);
    assert!((noul.margin - 5.0).abs() < 1e-12);

    // Extreme margin: probability saturates to 1.0, raw margin stays exact for reranking!
    let extreme = decode_noul(&[-20.0, 20.0], t).unwrap();
    assert!((extreme.noul - 1.0).abs() < 1e-12);
    assert!((extreme.margin - 40.0).abs() < 1e-12);

    // 2. Choice: K=1 has confidence 1.0; K=3 uses (p_best - 1/K) / (1 - 1/K).
    let k1 = decode_choice(&["only".into()], &logits, t).unwrap();
    assert_eq!(k1.choice, "only");
    assert_eq!(k1.confidence, 1.0);
    assert!((k1.probabilities[0].1 - 1.0).abs() < 1e-12);

    let k3_logits = [1.0f32, 3.0, 2.0, 100.0]; // 4th logit must be ignored!
    let k3_keys = vec!["a".into(), "b".into(), "c".into()];
    let k3 = decode_choice(&k3_keys, &k3_logits, t).unwrap();
    assert_eq!(k3.choice, "b");
    let probs = calibrated_softmax(&k3_logits, 3, t).unwrap();
    let expected_conf = (probs[1] - 1.0 / 3.0) / (1.0 - 1.0 / 3.0);
    assert!((k3.confidence - expected_conf).abs() < 1e-12);

    // 3. Score: K=5 expected score and confidence formula from protocol.py.
    let score_descs = vec![
        json!("Poor"),
        json!("Weak"),
        json!("Acceptable"),
        json!("Strong"),
        json!("Exemplary"),
    ];
    let score_logits = [0.0f32, 0.5, 1.0, 4.0, 2.0, 500.0];
    let score = decode_score(&score_descs, &score_logits, t).unwrap();
    let s_probs = calibrated_softmax(&score_logits, 5, t).unwrap();
    let exp_score: f64 = s_probs
        .iter()
        .enumerate()
        .map(|(i, &p)| (i as f64) * p)
        .sum();
    let exp_dist: f64 = s_probs
        .iter()
        .enumerate()
        .map(|(i, &p)| p * ((i as f64) - 3.0).abs())
        .sum();
    // For K=5, midpoint=2.0, baseline = (2+1+0+1+2)/5 = 1.2
    let exp_conf = (1.0 - exp_dist / 1.2).max(0.0);
    assert!((score.score - exp_score).abs() < 1e-12);
    assert!((score.confidence - exp_conf).abs() < 1e-12);
    assert_eq!(score.legend.len(), 5);
    assert_eq!(score.legend[3], ("3".into(), json!("Strong")));

    // Verify decode_answer wrapper matches.
    let q = ClassifyQuestion::Noul {
        criteria: Default::default(),
        instructions: None,
    };
    let ans = warp_tokenizer::qwen35::decode_answer(&q, &logits, t).unwrap();
    assert_eq!(ans, ClassifyAnswer::Noul(noul));

    // Negative checks: NaN/Inf logits and invalid temperature rejected.
    assert!(decode_noul(&[f32::NAN, 1.0], t).is_err());
    assert!(decode_noul(&[0.0, f32::INFINITY], t).is_err());
    assert!(decode_noul(&[0.0, 1.0], 0.0).is_err());
    assert!(decode_noul(&[0.0, 1.0], -1.0).is_err());
}

#[test]
fn pretok_qwen35_1mib_adversarial_linear_time() {
    let one_mib = 1_048_576usize;
    let adv_spaces_x = format!("{}x", " ".repeat(one_mib));
    let adv_spaces_nl = format!("{}\n", " ".repeat(one_mib));
    let adv_spaces_punct = format!("{}!", " ".repeat(one_mib));
    let adv_punct_run = "!@#$%^&*()-=_+[]{}|;:',.<>?/".repeat(one_mib / 28 + 1);

    // Warm up OnceLock table before timing.
    let _ = split_qwen35("warmup").count();

    let budget_ms = if cfg!(debug_assertions) { 100.0 } else { 15.0 };

    let cases: [(&str, &str, usize); 4] = [
        ("1 MiB spaces+x", &adv_spaces_x, 2),
        ("1 MiB spaces+nl", &adv_spaces_nl, 1),
        ("1 MiB spaces+!", &adv_spaces_punct, 2),
        ("1 MiB punct run", &adv_punct_run, 1),
    ];

    for (label, input, expected_pieces) in cases {
        let t0 = Instant::now();
        let norm = normalize_nfc(input);
        let pieces: Vec<&str> = split_qwen35(&norm).collect();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(pieces.len(), expected_pieces, "piece count on {label}");
        assert_eq!(
            pieces.iter().map(|s| s.len()).sum::<usize>(),
            input.len(),
            "byte coverage on {label}"
        );
        assert!(
            elapsed_ms < budget_ms,
            "{label} took {elapsed_ms:.2} ms (budget < {budget_ms:.1} ms)"
        );
    }
}
