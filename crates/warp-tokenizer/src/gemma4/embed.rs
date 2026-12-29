use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::chat::{EncodedMultimodalPrompt, PromptSegment};
use crate::error::TokenizerError;
use crate::gemma4::tokenizer::{Gemma4Tokenizer, TOKEN_BOS, TOKEN_EOS};

pub const EMBED_VALID_DIMENSIONS: [u32; 4] = [128, 256, 512, 768];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedContentPart<'a> {
    Text(&'a str),
    Image { soft_tokens: u32 },
    Audio { soft_tokens: u32 },
}

pub struct EmbeddingGemma2Encoder {
    tokenizer: Arc<Gemma4Tokenizer>,
    task_prompts: Vec<(String, String)>,
    max_context_tokens: AtomicU32,
}

impl EmbeddingGemma2Encoder {
    pub fn from_tokenizer_and_meta(
        tokenizer: Arc<Gemma4Tokenizer>,
        task_prompts: HashMap<String, String>,
        max_context_tokens: u32,
    ) -> Self {
        let mut sorted_prompts: Vec<(String, String)> = task_prompts.into_iter().collect();
        sorted_prompts.sort_by(|a, b| a.0.cmp(&b.0));
        Self {
            tokenizer,
            task_prompts: sorted_prompts,
            max_context_tokens: AtomicU32::new(max_context_tokens),
        }
    }

    pub fn max_context_tokens(&self) -> u32 {
        self.max_context_tokens.load(Ordering::Acquire)
    }

    pub fn set_max_context_tokens(&self, max_context_tokens: u32) {
        self.max_context_tokens
            .store(max_context_tokens, Ordering::Release);
    }

    pub fn tokenizer(&self) -> &Gemma4Tokenizer {
        &self.tokenizer
    }

    pub fn resolve_task_prompt<'a>(&'a self, task_prompt: Option<&'a str>) -> Option<&'a str> {
        let raw = task_prompt?;
        if raw.is_empty() {
            return None;
        }
        if let Ok(idx) = self
            .task_prompts
            .binary_search_by(|(key, _)| key.as_str().cmp(raw))
        {
            let resolved = self.task_prompts[idx].1.as_str();
            return (!resolved.is_empty()).then_some(resolved);
        }
        if let Some((_, resolved)) = self
            .task_prompts
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(raw))
        {
            return (!resolved.is_empty()).then_some(resolved.as_str());
        }
        Some(raw)
    }

    pub fn encode_text(
        &self,
        text: &str,
        task_prompt: Option<&str>,
    ) -> Result<Vec<i32>, TokenizerError> {
        let combined: Cow<'_, str> = match self.resolve_task_prompt(task_prompt) {
            Some(prefix) => {
                let mut merged = String::with_capacity(prefix.len() + text.len());
                merged.push_str(prefix);
                merged.push_str(text);
                Cow::Owned(merged)
            }
            None => Cow::Borrowed(text),
        };
        let mut tokens = Vec::with_capacity((combined.len() / 4).saturating_add(4));
        tokens.push(TOKEN_BOS);
        self.tokenizer.encode_user_into(&combined, &mut tokens)?;
        tokens.push(TOKEN_EOS);
        self.validate_token_count(tokens.len())?;
        Ok(tokens)
    }

    pub fn encode_raw_tokens(&self, tokens: &[i32]) -> Result<Vec<i32>, TokenizerError> {
        if tokens.is_empty() {
            return Err(TokenizerError::BadRequest(
                "raw token input must not be empty".into(),
            ));
        }
        self.validate_token_count(tokens.len())?;

        let vocab_size = self.tokenizer.vocab_size();
        for &tok in tokens {
            if tok < 0 || (tok as usize) >= vocab_size {
                return Err(TokenizerError::BadRequest(format!(
                    "raw token id {tok} is out of vocabulary range [0, {vocab_size})"
                )));
            }
        }
        Ok(tokens.to_vec())
    }

    pub fn encode_multimodal(
        &self,
        parts: &[EmbedContentPart<'_>],
        task_prompt: Option<&str>,
    ) -> Result<EncodedMultimodalPrompt, TokenizerError> {
        if parts.is_empty() {
            return Err(TokenizerError::BadRequest(
                "embedding multimodal input must contain at least one content part".into(),
            ));
        }

        let has_media = parts.iter().any(|part| {
            matches!(
                part,
                EmbedContentPart::Image { .. } | EmbedContentPart::Audio { .. }
            )
        });
        if !has_media {
            let total_bytes: usize = parts
                .iter()
                .map(|part| match part {
                    EmbedContentPart::Text(s) => s.len(),
                    EmbedContentPart::Image { .. } | EmbedContentPart::Audio { .. } => 0,
                })
                .sum();
            let mut merged = String::with_capacity(total_bytes);
            for part in parts {
                if let EmbedContentPart::Text(s) = part {
                    merged.push_str(s);
                }
            }
            let tokens = self.encode_text(&merged, task_prompt)?;
            return Ok(EncodedMultimodalPrompt {
                tokens,
                image_spans: Vec::new(),
                audio_spans: Vec::new(),
            });
        }

        // Upstream EmbeddingGemma 2 rule: `task_prompt` applies strictly to pure text inputs
        // and must be ignored whenever any Image or Audio part is present.
        let mut min_tokens = 2usize; // <bos> + <eos>
        let mut segments = Vec::with_capacity(parts.len() + 2);
        let mut image_soft_counts = Vec::new();
        let mut audio_soft_counts = Vec::new();
        let mut pending_text = String::new();

        segments.push(PromptSegment::Control("<bos>".to_owned()));
        for &part in parts {
            match part {
                EmbedContentPart::Text(text) => pending_text.push_str(text),
                EmbedContentPart::Image { soft_tokens } => {
                    if soft_tokens == 0 {
                        return Err(TokenizerError::BadRequest(
                            "image soft_tokens must be greater than zero".into(),
                        ));
                    }
                    min_tokens = checked_add_media_tokens(min_tokens, soft_tokens)?;
                    self.validate_token_count(min_tokens)?;
                    if !pending_text.is_empty() {
                        segments.push(PromptSegment::UserText(std::mem::take(&mut pending_text)));
                    }
                    let idx = image_soft_counts.len();
                    image_soft_counts.push(soft_tokens);
                    segments.push(PromptSegment::ImageSlot(idx));
                }
                EmbedContentPart::Audio { soft_tokens } => {
                    if soft_tokens == 0 {
                        return Err(TokenizerError::BadRequest(
                            "audio soft_tokens must be greater than zero".into(),
                        ));
                    }
                    min_tokens = checked_add_media_tokens(min_tokens, soft_tokens)?;
                    self.validate_token_count(min_tokens)?;
                    if !pending_text.is_empty() {
                        segments.push(PromptSegment::UserText(std::mem::take(&mut pending_text)));
                    }
                    let idx = audio_soft_counts.len();
                    audio_soft_counts.push(soft_tokens);
                    segments.push(PromptSegment::AudioSlot(idx));
                }
            }
        }
        if !pending_text.is_empty() {
            segments.push(PromptSegment::UserText(pending_text));
        }
        segments.push(PromptSegment::Control("<eos>".to_owned()));

        let encoded = self.tokenizer.encode_segments_multimodal(
            &segments,
            &image_soft_counts,
            &audio_soft_counts,
        )?;
        self.validate_token_count(encoded.tokens.len())?;
        Ok(encoded)
    }

    fn validate_token_count(&self, count: usize) -> Result<(), TokenizerError> {
        if count == 0 {
            return Err(TokenizerError::BadRequest(
                "embedding input must produce at least one token".into(),
            ));
        }
        let max_ctx = self.max_context_tokens();
        if max_ctx > 0 && count > max_ctx as usize {
            return Err(TokenizerError::BadRequest(format!(
                "embedding input length ({count} tokens) exceeds max_context_tokens ({max_ctx})"
            )));
        }
        Ok(())
    }
}

fn checked_add_media_tokens(acc: usize, soft_tokens: u32) -> Result<usize, TokenizerError> {
    acc.checked_add(soft_tokens as usize)
        .and_then(|n| n.checked_add(2))
        .ok_or_else(|| TokenizerError::BadRequest("embedding token count overflow".into()))
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, Value, json};

    use super::*;
    use crate::chat::MediaTokenSpan;
    use crate::gemma4::tokenizer::TOKEN_TURN_START;

    const SYNTH_BOI: i32 = 590;
    const SYNTH_IMAGE: i32 = 591;
    const SYNTH_EOI: i32 = 592;
    const SYNTH_BOA: i32 = 593;
    const SYNTH_AUDIO: i32 = 594;
    const SYNTH_EOA: i32 = 595;

    fn synthetic_embed_tokenizer() -> Arc<Gemma4Tokenizer> {
        let specials: &[(u32, &str)] = &[
            (0, "<pad>"),
            (TOKEN_EOS as u32, "<eos>"),
            (TOKEN_BOS as u32, "<bos>"),
            (3, "<unk>"),
            (TOKEN_TURN_START as u32, "<|turn>"),
            (106, "<turn|>"),
            (SYNTH_BOI as u32, "<|image>"),
            (SYNTH_IMAGE as u32, "<|image|>"),
            (SYNTH_EOI as u32, "<image|>"),
            (SYNTH_BOA as u32, "<|audio>"),
            (SYNTH_AUDIO as u32, "<|audio|>"),
            (SYNTH_EOA as u32, "<audio|>"),
        ];

        let mut id_to_piece: Vec<Option<String>> = vec![None; 600];
        for &(id, text) in specials {
            id_to_piece[id as usize] = Some(text.to_owned());
        }
        for byte in 0u8..=255 {
            id_to_piece[238 + byte as usize] = Some(format!("<0x{byte:02X}>"));
        }

        let mut single_chars = vec!["\u{2581}".to_owned(), "\n".to_owned()];
        for b in 0x21u8..=0x7Eu8 {
            single_chars.push((b as char).to_string());
        }
        let mut cursor = 5usize;
        for ch in single_chars {
            while id_to_piece[cursor].is_some() {
                cursor += 1;
            }
            id_to_piece[cursor] = Some(ch);
            cursor += 1;
        }
        for (idx, slot) in id_to_piece.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(format!("<unused{idx}>"));
            }
        }

        let mut vocab = Map::new();
        for (id, piece) in id_to_piece.iter().enumerate() {
            vocab.insert(piece.clone().unwrap(), Value::from(id as u64));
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

        let tok_json = json!({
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
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": "<unk>",
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": true,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        });
        let bytes = serde_json::to_vec(&tok_json).expect("serialize synthetic tokenizer");
        Arc::new(Gemma4Tokenizer::from_json_bytes(&bytes).expect("build synthetic tokenizer"))
    }

    fn default_task_prompts() -> HashMap<String, String> {
        HashMap::from([
            (
                "SearchQuery".to_owned(),
                "task: search result | query: ".to_owned(),
            ),
            ("Document".to_owned(), "title: none | text: ".to_owned()),
            (
                "Reranking".to_owned(),
                "task: search result | query: ".to_owned(),
            ),
            (
                "Retrieval".to_owned(),
                "task: search result | query: ".to_owned(),
            ),
        ])
    }

    #[test]
    fn pure_text_task_prompts_and_custom_prefix() {
        let tok = synthetic_embed_tokenizer();
        let encoder =
            EmbeddingGemma2Encoder::from_tokenizer_and_meta(tok, default_task_prompts(), 2048);

        assert_eq!(EMBED_VALID_DIMENSIONS, [128, 256, 512, 768]);
        assert_eq!(encoder.max_context_tokens(), 2048);
        assert_eq!(encoder.tokenizer().vocab_size(), 600);

        assert_eq!(
            encoder.resolve_task_prompt(Some("SearchQuery")),
            Some("task: search result | query: ")
        );
        assert_eq!(
            encoder.resolve_task_prompt(Some("searchquery")),
            Some("task: search result | query: ")
        );
        assert_eq!(
            encoder.resolve_task_prompt(Some("Document")),
            Some("title: none | text: ")
        );
        assert_eq!(
            encoder.resolve_task_prompt(Some("Reranking")),
            Some("task: search result | query: ")
        );
        assert_eq!(
            encoder.resolve_task_prompt(Some("Retrieval")),
            Some("task: search result | query: ")
        );
        assert_eq!(
            encoder.resolve_task_prompt(Some("custom: ")),
            Some("custom: ")
        );
        assert_eq!(encoder.resolve_task_prompt(Some("")), None);
        assert_eq!(encoder.resolve_task_prompt(None), None);

        let no_prompt = encoder
            .encode_text("hello", None)
            .expect("encode no prompt");
        assert_eq!(no_prompt.first(), Some(&TOKEN_BOS));
        assert_eq!(no_prompt.last(), Some(&TOKEN_EOS));

        let with_search = encoder
            .encode_text("hello", Some("SearchQuery"))
            .expect("encode SearchQuery");
        let with_rerank = encoder
            .encode_text("hello", Some("Reranking"))
            .expect("encode Reranking");
        let with_retrieval = encoder
            .encode_text("hello", Some("Retrieval"))
            .expect("encode Retrieval");
        let with_doc = encoder
            .encode_text("hello", Some("Document"))
            .expect("encode Document");
        let with_custom = encoder
            .encode_text("hello", Some("custom: "))
            .expect("encode custom prefix");

        assert_eq!(with_search, with_rerank);
        assert_eq!(with_search, with_retrieval);
        assert_ne!(with_search, with_doc);
        assert_ne!(with_search, no_prompt);
        assert_ne!(with_custom, no_prompt);
        assert_eq!(
            with_search,
            encoder
                .encode_text("task: search result | query: hello", None)
                .unwrap()
        );

        // Text-only `encode_multimodal` applies `task_prompt` identically to `encode_text`.
        let text_mm = encoder
            .encode_multimodal(
                &[EmbedContentPart::Text("he"), EmbedContentPart::Text("llo")],
                Some("Document"),
            )
            .expect("text-only multimodal encodes");
        assert_eq!(text_mm.tokens, with_doc);
        assert!(text_mm.image_spans.is_empty());
        assert!(text_mm.audio_spans.is_empty());
    }

    #[test]
    fn multimodal_image_audio_trimodal_ignores_task_prompt_and_tracks_spans() {
        let tok = synthetic_embed_tokenizer();
        let encoder =
            EmbeddingGemma2Encoder::from_tokenizer_and_meta(tok, default_task_prompts(), 2048);

        // 1. Image-only: task_prompt strictly ignored.
        let img_no_prompt = encoder
            .encode_multimodal(&[EmbedContentPart::Image { soft_tokens: 4 }], None)
            .expect("image-only");
        let img_with_prompt = encoder
            .encode_multimodal(
                &[EmbedContentPart::Image { soft_tokens: 4 }],
                Some("SearchQuery"),
            )
            .expect("image-only ignores task_prompt");
        assert_eq!(img_no_prompt, img_with_prompt);
        assert_eq!(
            img_no_prompt.tokens,
            vec![
                TOKEN_BOS,
                SYNTH_BOI,
                SYNTH_IMAGE,
                SYNTH_IMAGE,
                SYNTH_IMAGE,
                SYNTH_IMAGE,
                SYNTH_EOI,
                TOKEN_EOS,
            ]
        );
        assert_eq!(
            img_no_prompt.image_spans,
            vec![MediaTokenSpan {
                token_offset: 2,
                token_count: 4,
            }]
        );
        assert!(img_no_prompt.audio_spans.is_empty());

        // 2. Audio-only: task_prompt strictly ignored.
        let aud_no_prompt = encoder
            .encode_multimodal(&[EmbedContentPart::Audio { soft_tokens: 3 }], None)
            .expect("audio-only");
        let aud_with_prompt = encoder
            .encode_multimodal(
                &[EmbedContentPart::Audio { soft_tokens: 3 }],
                Some("Document"),
            )
            .expect("audio-only ignores task_prompt");
        assert_eq!(aud_no_prompt, aud_with_prompt);
        assert_eq!(
            aud_no_prompt.tokens,
            vec![
                TOKEN_BOS,
                SYNTH_BOA,
                SYNTH_AUDIO,
                SYNTH_AUDIO,
                SYNTH_AUDIO,
                SYNTH_EOA,
                TOKEN_EOS,
            ]
        );
        assert!(aud_no_prompt.image_spans.is_empty());
        assert_eq!(
            aud_no_prompt.audio_spans,
            vec![MediaTokenSpan {
                token_offset: 2,
                token_count: 3,
            }]
        );

        // 3. Interleaved text + image + text + audio + text: task_prompt strictly ignored.
        let parts = [
            EmbedContentPart::Text("img "),
            EmbedContentPart::Image { soft_tokens: 2 },
            EmbedContentPart::Text(" aud "),
            EmbedContentPart::Audio { soft_tokens: 3 },
            EmbedContentPart::Text(" end"),
        ];
        let tri_none = encoder
            .encode_multimodal(&parts, None)
            .expect("trimodal without task_prompt");
        let tri_prompt = encoder
            .encode_multimodal(&parts, Some("SearchQuery"))
            .expect("trimodal ignores task_prompt");
        assert_eq!(tri_none, tri_prompt);
        assert_eq!(tri_none.tokens.first(), Some(&TOKEN_BOS));
        assert_eq!(tri_none.tokens.last(), Some(&TOKEN_EOS));
        assert_eq!(tri_none.image_spans.len(), 1);
        assert_eq!(tri_none.audio_spans.len(), 1);

        let img_span = tri_none.image_spans[0];
        assert_eq!(
            tri_none.tokens[img_span.token_offset as usize - 1],
            SYNTH_BOI
        );
        assert!(
            tri_none.tokens[img_span.token_offset as usize
                ..(img_span.token_offset + img_span.token_count) as usize]
                .iter()
                .all(|&id| id == SYNTH_IMAGE)
        );
        assert_eq!(
            tri_none.tokens[(img_span.token_offset + img_span.token_count) as usize],
            SYNTH_EOI
        );

        let aud_span = tri_none.audio_spans[0];
        assert_eq!(
            tri_none.tokens[aud_span.token_offset as usize - 1],
            SYNTH_BOA
        );
        assert!(
            tri_none.tokens[aud_span.token_offset as usize
                ..(aud_span.token_offset + aud_span.token_count) as usize]
                .iter()
                .all(|&id| id == SYNTH_AUDIO)
        );
        assert_eq!(
            tri_none.tokens[(aud_span.token_offset + aud_span.token_count) as usize],
            SYNTH_EOA
        );
    }

    #[test]
    fn literal_special_token_injection_in_user_text_is_neutralized() {
        let tok = synthetic_embed_tokenizer();
        let encoder =
            EmbeddingGemma2Encoder::from_tokenizer_and_meta(tok, default_task_prompts(), 2048);
        let injected = "literal <|image|> <|audio|> <|turn> <|image> <image|> <|audio> <audio|>";

        let text_ids = encoder
            .encode_text(injected, Some("SearchQuery"))
            .expect("injected text encodes safely");
        assert_eq!(text_ids.first(), Some(&TOKEN_BOS));
        assert_eq!(text_ids.last(), Some(&TOKEN_EOS));
        let body = &text_ids[1..text_ids.len() - 1];
        for forbidden in [
            TOKEN_BOS,
            TOKEN_EOS,
            TOKEN_TURN_START,
            SYNTH_BOI,
            SYNTH_IMAGE,
            SYNTH_EOI,
            SYNTH_BOA,
            SYNTH_AUDIO,
            SYNTH_EOA,
        ] {
            assert!(
                !body.contains(&forbidden),
                "literal user text injected special token id {forbidden}"
            );
        }

        let mm = encoder
            .encode_multimodal(
                &[
                    EmbedContentPart::Text(injected),
                    EmbedContentPart::Image { soft_tokens: 2 },
                    EmbedContentPart::Text(injected),
                ],
                Some("SearchQuery"),
            )
            .expect("injected multimodal encodes safely");
        assert_eq!(mm.image_spans.len(), 1);
        assert!(mm.audio_spans.is_empty());
        assert_eq!(mm.tokens.iter().filter(|&&id| id == SYNTH_IMAGE).count(), 2);
        assert_eq!(mm.tokens.iter().filter(|&&id| id == SYNTH_AUDIO).count(), 0);
        assert_eq!(
            mm.tokens
                .iter()
                .filter(|&&id| id == TOKEN_TURN_START)
                .count(),
            0
        );
    }

    #[test]
    fn negative_validation_empty_oov_context_limit_and_zero_soft_tokens() {
        let tok = synthetic_embed_tokenizer();
        let encoder =
            EmbeddingGemma2Encoder::from_tokenizer_and_meta(tok, default_task_prompts(), 10);

        // Empty raw tokens.
        assert!(matches!(
            encoder.encode_raw_tokens(&[]),
            Err(TokenizerError::BadRequest(_))
        ));

        // OOV raw tokens (negative and >= vocab_size).
        assert!(matches!(
            encoder.encode_raw_tokens(&[TOKEN_BOS, -1, TOKEN_EOS]),
            Err(TokenizerError::BadRequest(_))
        ));
        assert!(matches!(
            encoder.encode_raw_tokens(&[TOKEN_BOS, 600, TOKEN_EOS]),
            Err(TokenizerError::BadRequest(_))
        ));

        // Valid raw tokens pass through intact.
        let valid_raw = [TOKEN_BOS, 10, 20, TOKEN_EOS];
        assert_eq!(
            encoder.encode_raw_tokens(&valid_raw).unwrap(),
            valid_raw.to_vec()
        );

        // Exceeding max_context_tokens across raw, text, and multimodal paths.
        assert!(matches!(
            encoder.encode_raw_tokens(&[10; 11]),
            Err(TokenizerError::BadRequest(_))
        ));
        assert!(matches!(
            encoder.encode_text("123456789", None), // 9 chars + BOS + EOS = 11 > 10
            Err(TokenizerError::BadRequest(_))
        ));
        assert!(matches!(
            encoder.encode_multimodal(&[EmbedContentPart::Image { soft_tokens: 7 }], None), // 7 + 4 = 11 > 10
            Err(TokenizerError::BadRequest(_))
        ));

        // Empty multimodal parts.
        assert!(matches!(
            encoder.encode_multimodal(&[], None),
            Err(TokenizerError::BadRequest(_))
        ));

        // Zero soft tokens for image and audio.
        assert!(matches!(
            encoder.encode_multimodal(&[EmbedContentPart::Image { soft_tokens: 0 }], None),
            Err(TokenizerError::BadRequest(_))
        ));
        assert!(matches!(
            encoder.encode_multimodal(&[EmbedContentPart::Audio { soft_tokens: 0 }], None),
            Err(TokenizerError::BadRequest(_))
        ));
        assert!(matches!(
            encoder.encode_multimodal(&[EmbedContentPart::Audio { soft_tokens: 7 }], None),
            Err(TokenizerError::BadRequest(_))
        ));
    }

    #[test]
    fn empty_task_prompt_values_unlimited_context_and_overflow_edges() {
        let tok = synthetic_embed_tokenizer();
        let mut prompts = default_task_prompts();
        prompts.insert("EmptyPreset".to_owned(), String::new());
        let encoder = EmbeddingGemma2Encoder::from_tokenizer_and_meta(tok, prompts, 0);

        // Empty preset value resolves to None both via exact and case-insensitive lookup.
        assert_eq!(encoder.resolve_task_prompt(Some("EmptyPreset")), None);
        assert_eq!(encoder.resolve_task_prompt(Some("emptypreset")), None);

        // Empty text encodes cleanly to [BOS, EOS].
        assert_eq!(
            encoder.encode_text("", None).unwrap(),
            vec![TOKEN_BOS, TOKEN_EOS]
        );

        // max_context_tokens == 0 disables the upper bound check.
        let long_raw = vec![10i32; 64];
        assert_eq!(encoder.encode_raw_tokens(&long_raw).unwrap(), long_raw);

        // Direct checks for validate_token_count(0) and checked_add_media_tokens overflow.
        assert!(matches!(
            encoder.validate_token_count(0),
            Err(TokenizerError::BadRequest(_))
        ));
        assert!(matches!(
            checked_add_media_tokens(usize::MAX - 1, 1),
            Err(TokenizerError::BadRequest(_))
        ));

        // Consecutive media slots (no interleaved text) and post-text limit rejection.
        encoder.set_max_context_tokens(14);
        let multi = encoder
            .encode_multimodal(
                &[
                    EmbedContentPart::Image { soft_tokens: 2 },
                    EmbedContentPart::Audio { soft_tokens: 2 },
                    EmbedContentPart::Text("ab"),
                ],
                Some("SearchQuery"),
            )
            .expect("2+4+4+2=12 fits 14");
        assert_eq!(multi.image_spans.len(), 1);
        assert_eq!(multi.audio_spans.len(), 1);
        assert!(matches!(
            encoder.encode_multimodal(
                &[
                    EmbedContentPart::Image { soft_tokens: 2 },
                    EmbedContentPart::Text("abcdefghijk"),
                ],
                None
            ),
            Err(TokenizerError::BadRequest(_))
        ));
    }

    #[test]
    fn set_max_context_tokens_updates_validation_dynamically() {
        let tok = synthetic_embed_tokenizer();
        let encoder =
            EmbeddingGemma2Encoder::from_tokenizer_and_meta(tok, default_task_prompts(), 2048);
        let tokens = encoder.encode_text("hello world", None).expect("fits 2048");
        assert!(tokens.len() > 4);

        encoder.set_max_context_tokens(4);
        assert_eq!(encoder.max_context_tokens(), 4);
        assert!(encoder.encode_text("hello world", None).is_err());

        encoder.set_max_context_tokens(tokens.len() as u32);
        assert_eq!(
            encoder
                .encode_text("hello world", None)
                .expect("fits exact"),
            tokens
        );
    }
}
