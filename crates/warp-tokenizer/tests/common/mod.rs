#![allow(dead_code)]

use serde_json::{Map, Value, json};
use warp_ffi::LlgMatcherGuard;
use warp_tokenizer::gemma4::{
    Gemma4Tokenizer, TOKEN_BOS, TOKEN_CHANNEL_END, TOKEN_CHANNEL_START, TOKEN_EOS,
    TOKEN_ESCAPE_QUOTE, TOKEN_NEWLINE, TOKEN_TOOL_CALL_END, TOKEN_TOOL_CALL_START,
    TOKEN_TOOL_RESPONSE_START, TOKEN_TURN_END, TOKEN_TURN_START,
};

pub struct MatcherStepper {
    guard: LlgMatcherGuard,
}

impl MatcherStepper {
    pub fn from_guard(guard: LlgMatcherGuard) -> Self {
        Self { guard }
    }

    pub fn validate(&mut self, tokens: &[u32]) -> i32 {
        self.guard
            .validate_tokens(tokens)
            .map(|n| n as i32)
            .unwrap_or(-1)
    }

    pub fn consume(&mut self, tokens: &[u32]) -> bool {
        self.guard.consume_tokens(tokens).is_ok()
    }

    pub fn compute_ff_tokens(&mut self) -> Vec<u32> {
        let mut buf = vec![0u32; 256];
        let n = self
            .guard
            .compute_ff_tokens(&mut buf)
            .expect("llg_matcher_compute_ff_tokens failed");
        buf.truncate(n);
        buf
    }

    pub fn allowed_tokens(&mut self) -> Vec<u32> {
        let byte_len = self.guard.mask_byte_size();
        let mut words = vec![0u32; byte_len / 4];
        self.guard
            .compute_mask_into(&mut words)
            .expect("llg_matcher_compute_mask_into failed");
        let mut allowed = Vec::new();
        for (wi, &word) in words.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let tz = bits.trailing_zeros();
                allowed.push((wi as u32) * 32 + tz);
                bits &= bits - 1;
            }
        }
        allowed
    }

    pub fn is_accepting(&mut self) -> bool {
        self.guard.is_accepting()
    }

    pub fn is_stopped(&self) -> bool {
        self.guard.is_stopped()
    }

    pub fn is_error(&self) -> bool {
        self.guard.is_error()
    }

    pub fn accepts_complete(&mut self, tokens: &[i32]) -> bool {
        let u32_tokens: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        let valid = self.validate(&u32_tokens);
        if valid != u32_tokens.len() as i32 {
            return false;
        }
        if !self.consume(&u32_tokens) {
            return false;
        }
        if self.is_stopped() {
            return !self.is_error();
        }
        if !self.is_accepting() {
            return false;
        }
        let eos = [TOKEN_TURN_END as u32];
        self.validate(&eos) == 1 && self.consume(&eos) && self.is_stopped() && !self.is_error()
    }
}

/// Builds a synthetic Gemma 4-compatible BPE `tokenizer.json` with exact Gemma 4 special-token IDs,
/// Replace(' ' -> '▁') normalizer, Split(' ', MergedWithPrevious) pre-tokenizer, ByteFallback,
/// and common BPE merges (never merging into any special token).
pub fn synthetic_gemma4_tokenizer_json() -> Vec<u8> {
    let specials: &[(u32, &str)] = &[
        (0, "<pad>"),
        (TOKEN_EOS as u32, "<eos>"),
        (TOKEN_BOS as u32, "<bos>"),
        (3, "<unk>"),
        (4, "<mask>"),
        (46, "<|tool>"),
        (47, "<tool|>"),
        (TOKEN_TOOL_CALL_START as u32, "<|tool_call>"),
        (TOKEN_TOOL_CALL_END as u32, "<tool_call|>"),
        (TOKEN_TOOL_RESPONSE_START as u32, "<|tool_response>"),
        (51, "<tool_response|>"),
        (TOKEN_ESCAPE_QUOTE as u32, r#"<|"|>"#),
        (98, "<|think|>"),
        (TOKEN_CHANNEL_START as u32, "<|channel>"),
        (TOKEN_CHANNEL_END as u32, "<channel|>"),
        (TOKEN_TURN_START as u32, "<|turn>"),
        (TOKEN_TURN_END as u32, "<turn|>"),
    ];

    let mut vocab = Map::new();
    let mut id_to_piece: Vec<Option<String>> = vec![None; 600];

    for &(id, text) in specials {
        id_to_piece[id as usize] = Some(text.to_owned());
    }
    id_to_piece[TOKEN_NEWLINE as usize] = Some("\n".to_owned());

    // Place 256 byte-fallback tokens at IDs 238..=493 (matching real Gemma 4!).
    for byte in 0u8..=255 {
        let id = 238usize + byte as usize;
        id_to_piece[id] = Some(format!("<0x{byte:02X}>"));
    }

    // Fill unused low IDs with single-char tokens (ASCII printable + metaspace + \t + \r).
    let mut single_chars: Vec<String> =
        vec!["\u{2581}".to_owned(), "\t".to_owned(), "\r".to_owned()];
    for b in 0x21u8..=0x7Eu8 {
        single_chars.push((b as char).to_string());
    }

    let mut cursor = 5usize;
    for ch in single_chars {
        while cursor < id_to_piece.len() && id_to_piece[cursor].is_some() {
            cursor += 1;
        }
        if cursor >= id_to_piece.len() {
            id_to_piece.push(Some(ch));
            cursor += 1;
        } else {
            id_to_piece[cursor] = Some(ch);
            cursor += 1;
        }
    }

    // Fill remaining gaps in 0..=493 with `<unusedN>`.
    for (idx, slot) in id_to_piece.iter_mut().enumerate().take(494) {
        if slot.is_none() {
            *slot = Some(format!("<unused{idx}>"));
        }
    }

    // Add realistic BPE merged words starting at ID 500 (never forming any special token).
    let merges_spec: &[(&str, &str)] = &[
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        ("c", "a"),
        ("ca", "l"),
        ("cal", "l"),
        ("call", ":"),
        ("c", "i"),
        ("ci", "t"),
        ("cit", "y"),
        ("u", "n"),
        ("un", "i"),
        ("uni", "t"),
        ("unit", "s"),
        ("\u{2581}", "w"),
        ("\u{2581}w", "o"),
        ("\u{2581}wo", "r"),
        ("\u{2581}wor", "l"),
        ("\u{2581}worl", "d"),
        ("t", "r"),
        ("tr", "u"),
        ("tru", "e"),
        ("f", "a"),
        ("fa", "l"),
        ("fal", "s"),
        ("fals", "e"),
        ("n", "u"),
        ("nu", "l"),
        ("nul", "l"),
    ];

    let mut merges_json = Vec::with_capacity(merges_spec.len());
    for (next_merge_id, &(a, b)) in (494usize..).zip(merges_spec.iter()) {
        let joined = format!("{a}{b}");
        if next_merge_id >= id_to_piece.len() {
            id_to_piece.push(Some(joined));
        } else {
            id_to_piece[next_merge_id] = Some(joined);
        }
        merges_json.push(json!([a, b]));
    }

    // Compact trailing Nones and populate vocab map.
    while id_to_piece.last().is_some_and(Option::is_none) {
        id_to_piece.pop();
    }
    for (id, slot) in id_to_piece.into_iter().enumerate() {
        let piece = slot.unwrap_or_else(|| format!("<unused{id}>"));
        vocab.insert(piece, Value::from(id as u64));
    }

    let added_tokens: Vec<Value> = specials
        .iter()
        .map(|&(id, content)| {
            json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();

    let doc = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": {
            "type": "Replace",
            "pattern": { "String": " " },
            "content": "\u{2581}"
        },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": { "String": " " },
            "behavior": "MergedWithPrevious",
            "invert": false
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{ "Sequence": { "id": "A", "type_id": 0 } }],
            "pair": [
                { "Sequence": { "id": "A", "type_id": 0 } },
                { "Sequence": { "id": "B", "type_id": 1 } }
            ],
            "special_tokens": {}
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                { "type": "Replace", "pattern": { "String": "\u{2581}" }, "content": " " },
                { "type": "ByteFallback" },
                { "type": "Fuse" }
            ]
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "<unk>",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": true,
            "byte_fallback": true,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merges_json
        }
    });

    serde_json::to_vec(&doc).expect("synthetic tokenizer JSON serializes cleanly")
}

pub fn synthetic_tokenizer() -> Gemma4Tokenizer {
    let bytes = synthetic_gemma4_tokenizer_json();
    Gemma4Tokenizer::from_json_bytes(&bytes).expect("synthetic tokenizer loads")
}

/// Extends `synthetic_gemma4_tokenizer_json()` with exact Gemma 4 vision and audio special token
/// IDs (`<|image>` = 255999, `<|audio>` = 256000, `<|image|>` = 258880, `<|audio|>` = 258881,
/// `<image|>` = 258882, `<audio|>` = 258883).
pub fn synthetic_multimodal_gemma4_tokenizer_json() -> Vec<u8> {
    let mut doc: Value = serde_json::from_slice(&synthetic_gemma4_tokenizer_json())
        .expect("synthetic tokenizer JSON parses");
    let media_specials: &[(u32, &str)] = &[
        (255_999, "<|image>"),
        (256_000, "<|audio>"),
        (258_880, "<|image|>"),
        (258_881, "<|audio|>"),
        (258_882, "<image|>"),
        (258_883, "<audio|>"),
    ];
    {
        let vocab = doc["model"]["vocab"].as_object_mut().expect("vocab map");
        for &(id, content) in media_specials {
            vocab.insert(content.to_owned(), Value::from(id as u64));
        }
    }
    {
        let added = doc["added_tokens"]
            .as_array_mut()
            .expect("added_tokens array");
        for &(id, content) in media_specials {
            added.push(json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
        }
    }
    serde_json::to_vec(&doc).expect("multimodal synthetic tokenizer serializes")
}

pub fn synthetic_multimodal_tokenizer() -> Gemma4Tokenizer {
    let bytes = synthetic_multimodal_gemma4_tokenizer_json();
    Gemma4Tokenizer::from_json_bytes(&bytes).expect("synthetic multimodal tokenizer loads")
}
