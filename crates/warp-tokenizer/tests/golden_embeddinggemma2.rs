use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;
use warp_ffi::WarpFormatFile;
use warp_tokenizer::MediaTokenSpan;
use warp_tokenizer::gemma4::{EmbedContentPart, EmbeddingGemma2Encoder, Gemma4Tokenizer};

fn read_safetensors_i32(path: &Path, tensor_name: &str) -> Vec<i32> {
    let bytes = fs::read(path).expect("read safetensors file");
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let header: Value =
        serde_json::from_slice(&bytes[8..8 + header_len]).expect("parse safetensors header");
    let entry = &header[tensor_name];
    assert_eq!(entry["dtype"].as_str(), Some("I32"));
    let start = entry["data_offsets"][0].as_u64().unwrap() as usize;
    let end = entry["data_offsets"][1].as_u64().unwrap() as usize;
    let data = &bytes[8 + header_len + start..8 + header_len + end];
    assert_eq!(data.len() % 4, 0);
    data.chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn golden_embeddinggemma2_exact_token_id_parity() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let warp_path = repo_root.join(".warp_golden/embeddinggemma-2.warp");
    let golden_dir = repo_root.join(".warp_golden/embeddinggemma2");
    if !warp_path.is_file() || !golden_dir.is_dir() {
        return;
    }

    let file = WarpFormatFile::open(&warp_path).expect("open golden embeddinggemma-2.warp");
    let meta_text = file.read_section_text("meta").expect("read meta section");
    let meta: Value = serde_json::from_str(&meta_text).expect("parse meta JSON");
    let tok_bytes = file
        .read_section("tokenizer")
        .expect("read tokenizer section");

    let task_prompts: HashMap<String, String> = meta["task_prompts"]
        .as_object()
        .expect("meta.task_prompts object")
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_owned()))
        .collect();
    let max_ctx = meta["hf_config"]["text_config"]["max_position_embeddings"]
        .as_u64()
        .unwrap_or(2048) as u32;

    let tok = Arc::new(
        Gemma4Tokenizer::from_json_bytes(&tok_bytes).expect("build golden Gemma4Tokenizer"),
    );
    let encoder = EmbeddingGemma2Encoder::from_tokenizer_and_meta(tok, task_prompts, max_ctx);

    // 1. Text cases with SearchQuery / Document presets.
    let text_st = golden_dir.join("text.safetensors");
    let expected_query = read_safetensors_i32(&text_st, "text.text_query.input_ids");
    let got_query = encoder
        .encode_text(
            "What is Blackwell sm_120 memory bandwidth?",
            Some("SearchQuery"),
        )
        .expect("encode golden text_query");
    assert_eq!(got_query, expected_query);

    let expected_doc = read_safetensors_i32(&text_st, "text.text_doc.input_ids");
    let got_doc = encoder
        .encode_text(
            "NVIDIA Blackwell sm_120 GPUs such as the RTX 5060 Ti pair 36 streaming multiprocessors with 16 GB of GDDR7 memory delivering 448 GB/s of peak memory bandwidth.",
            Some("Document"),
        )
        .expect("encode golden text_doc");
    assert_eq!(got_doc, expected_doc);

    // 2. Vision cases (task_prompt ignored).
    let vis_st = golden_dir.join("vision.safetensors");
    for (key, soft_tokens) in [
        ("vision.vis_smooth_lowvar.input_ids", 9u32),
        ("vision.vis_textured.input_ids", 35u32),
    ] {
        let expected = read_safetensors_i32(&vis_st, key);
        let encoded = encoder
            .encode_multimodal(
                &[EmbedContentPart::Image { soft_tokens }],
                Some("SearchQuery"),
            )
            .expect("encode golden vision");
        assert_eq!(encoded.tokens, expected);
        assert_eq!(
            encoded.image_spans,
            vec![MediaTokenSpan {
                token_offset: 2,
                token_count: soft_tokens,
            }]
        );
        assert!(encoded.audio_spans.is_empty());
    }

    // 3. Audio cases (task_prompt ignored).
    let aud_st = golden_dir.join("audio.safetensors");
    for (key, soft_tokens) in [
        ("audio.aud_short_44k.input_ids", 20u32),
        ("audio.aud_medium_48k.input_ids", 100u32),
        ("audio.aud_long_30s.input_ids", 750u32),
        ("audio.aud_silence.input_ids", 13u32),
    ] {
        let expected = read_safetensors_i32(&aud_st, key);
        let encoded = encoder
            .encode_multimodal(&[EmbedContentPart::Audio { soft_tokens }], Some("Document"))
            .expect("encode golden audio");
        assert_eq!(encoded.tokens, expected);
        assert!(encoded.image_spans.is_empty());
        assert_eq!(
            encoded.audio_spans,
            vec![MediaTokenSpan {
                token_offset: 2,
                token_count: soft_tokens,
            }]
        );
    }

    // 4. Trimodal E2E case (task_prompt ignored, exact media_spans parity).
    let e2e_st = golden_dir.join("e2e.safetensors");
    let expected_tri = read_safetensors_i32(&e2e_st, "e2e.e2e_trimodal.input_ids");
    let expected_spans = read_safetensors_i32(&e2e_st, "e2e.e2e_trimodal.media_spans");
    let encoded_tri = encoder
        .encode_multimodal(
            &[
                EmbedContentPart::Text("Visual inspection of the scene "),
                EmbedContentPart::Image { soft_tokens: 20 },
                EmbedContentPart::Text(" combined with the acoustic signature "),
                EmbedContentPart::Audio { soft_tokens: 25 },
                EmbedContentPart::Text(" summarizes this multimodal sample."),
            ],
            Some("SearchQuery"),
        )
        .expect("encode golden trimodal");
    assert_eq!(encoded_tri.tokens, expected_tri);
    assert_eq!(
        encoded_tri.image_spans,
        vec![MediaTokenSpan {
            token_offset: expected_spans[1] as u32,
            token_count: expected_spans[2] as u32,
        }]
    );
    assert_eq!(
        encoded_tri.audio_spans,
        vec![MediaTokenSpan {
            token_offset: expected_spans[4] as u32,
            token_count: expected_spans[5] as u32,
        }]
    );

    // 5. All retrieval fixture queries & documents.
    let fixture_path = golden_dir.join("retrieval_fixture.json");
    if fixture_path.is_file() {
        let fixture: Value =
            serde_json::from_str(&fs::read_to_string(&fixture_path).expect("read fixture"))
                .expect("parse fixture");
        for q in fixture["text_retrieval"]["queries"].as_array().unwrap() {
            let expected: Vec<i32> = q["input_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i32)
                .collect();
            let got = encoder
                .encode_text(
                    q["raw_text"].as_str().unwrap(),
                    Some(q["task"].as_str().unwrap()),
                )
                .expect("encode retrieval query");
            assert_eq!(got, expected);
        }
        for d in fixture["text_retrieval"]["documents"].as_array().unwrap() {
            let expected: Vec<i32> = d["input_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i32)
                .collect();
            let got = encoder
                .encode_text(d["raw_text"].as_str().unwrap(), Some("Document"))
                .expect("encode retrieval doc");
            assert_eq!(got, expected);
        }
    }
}
