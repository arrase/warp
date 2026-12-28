use std::sync::Arc;

use tokenizers::{
    Model, Normalizer, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, Tokenizer,
};

use crate::error::TokenizerError;

pub const TOKEN_EOS: i32 = 1;
pub const TOKEN_BOS: i32 = 2;
pub const TOKEN_TOOL_CALL_START: i32 = 48;
pub const TOKEN_TOOL_CALL_END: i32 = 49;
pub const TOKEN_TOOL_RESPONSE_START: i32 = 50;
pub const TOKEN_ESCAPE_QUOTE: i32 = 52;
pub const TOKEN_CHANNEL_START: i32 = 100;
pub const TOKEN_CHANNEL_END: i32 = 101;
pub const TOKEN_TURN_START: i32 = 105;
pub const TOKEN_TURN_END: i32 = 106;
pub const TOKEN_NEWLINE: i32 = 107;
pub const TOKEN_THOUGHT_WORD: i32 = 45518;

const METASPACE: char = '\u{2581}';
const LLG_SPECIAL_TOKEN_MARKER: u8 = 0xFF;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptSegment {
    Control(String),
    UserText(String),
    ImageSlot(usize),
    AudioSlot(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaTokenSpan {
    pub token_offset: u32,
    pub token_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedMultimodalPrompt {
    pub tokens: Vec<i32>,
    pub image_spans: Vec<MediaTokenSpan>,
    pub audio_spans: Vec<MediaTokenSpan>,
}

pub(crate) struct UserTokenizeCtx {
    control_tok: Arc<Tokenizer>,
}

impl UserTokenizeCtx {
    pub(crate) fn encode_u32(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut out = Vec::new();
        self.encode_u32_into(text, &mut out)?;
        Ok(out)
    }

    fn encode_u32_into(&self, text: &str, out: &mut Vec<u32>) -> Result<(), TokenizerError> {
        if text.is_empty() {
            return Ok(());
        }
        let mut pre = PreTokenizedString::from(text);
        if let Some(normalizer) = self.control_tok.get_normalizer() {
            pre.normalize(|ns| normalizer.normalize(ns))
                .map_err(|err| TokenizerError::Tokenize(err.to_string()))?;
        }
        if let Some(pre_tokenizer) = self.control_tok.get_pre_tokenizer() {
            pre_tokenizer
                .pre_tokenize(&mut pre)
                .map_err(|err| TokenizerError::Tokenize(err.to_string()))?;
        }

        let model = self.control_tok.get_model();
        for (split, _, _) in pre.get_splits(OffsetReferential::Original, OffsetType::None) {
            if split.is_empty() {
                continue;
            }
            let tokens = model
                .tokenize(split)
                .map_err(|err| TokenizerError::Tokenize(err.to_string()))?;
            out.reserve(tokens.len());
            for token in tokens {
                out.push(token.id);
            }
        }
        Ok(())
    }

    fn encode_i32_into(&self, text: &str, out: &mut Vec<i32>) -> Result<(), TokenizerError> {
        if text.is_empty() {
            return Ok(());
        }
        let mut pre = PreTokenizedString::from(text);
        if let Some(normalizer) = self.control_tok.get_normalizer() {
            pre.normalize(|ns| normalizer.normalize(ns))
                .map_err(|err| TokenizerError::Tokenize(err.to_string()))?;
        }
        if let Some(pre_tokenizer) = self.control_tok.get_pre_tokenizer() {
            pre_tokenizer
                .pre_tokenize(&mut pre)
                .map_err(|err| TokenizerError::Tokenize(err.to_string()))?;
        }

        let model = self.control_tok.get_model();
        for (split, _, _) in pre.get_splits(OffsetReferential::Original, OffsetType::None) {
            if split.is_empty() {
                continue;
            }
            let tokens = model
                .tokenize(split)
                .map_err(|err| TokenizerError::Tokenize(err.to_string()))?;
            out.reserve(tokens.len());
            for token in tokens {
                let id = i32::try_from(token.id).map_err(|_| {
                    TokenizerError::Tokenize(format!("token id {} overflows i32", token.id))
                })?;
                out.push(id);
            }
        }
        Ok(())
    }
}

pub struct Gemma4Tokenizer {
    user_ctx: Arc<UserTokenizeCtx>,
    vocab_bytes: Vec<Box<[u8]>>,
    special_flags: Vec<bool>,
}

impl Gemma4Tokenizer {
    pub fn from_json_bytes(tokenizer_json: &[u8]) -> Result<Self, TokenizerError> {
        let control_tok = Tokenizer::from_bytes(tokenizer_json)
            .map_err(|err| TokenizerError::Tokenize(format!("invalid tokenizer.json: {err}")))?;

        let vocab_tables = build_vocab_tables(&control_tok)?;
        let user_ctx = Arc::new(UserTokenizeCtx {
            control_tok: Arc::new(control_tok),
        });

        Ok(Self {
            user_ctx,
            vocab_bytes: vocab_tables.bytes,
            special_flags: vocab_tables.special_flags,
        })
    }

    pub(crate) fn user_tokenize_ctx(&self) -> Arc<UserTokenizeCtx> {
        Arc::clone(&self.user_ctx)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_bytes.len()
    }

    pub fn token_bytes(&self, token_id: i32) -> &[u8] {
        usize::try_from(token_id)
            .ok()
            .and_then(|id| self.vocab_bytes.get(id))
            .map_or(&[], Box::as_ref)
    }

    pub fn is_special_token(&self, token_id: i32) -> bool {
        usize::try_from(token_id)
            .ok()
            .and_then(|id| self.special_flags.get(id))
            .copied()
            .unwrap_or(false)
    }

    pub fn token_to_id(&self, token: &str) -> Option<i32> {
        self.user_ctx
            .control_tok
            .token_to_id(token)
            .and_then(|id| i32::try_from(id).ok())
    }

    pub fn encode_segments(&self, segments: &[PromptSegment]) -> Result<Vec<i32>, TokenizerError> {
        let approx_bytes: usize = segments
            .iter()
            .map(|seg| match seg {
                PromptSegment::Control(s) | PromptSegment::UserText(s) => s.len(),
                PromptSegment::ImageSlot(_) | PromptSegment::AudioSlot(_) => 0,
            })
            .sum();
        let mut out = Vec::with_capacity((approx_bytes / 4).max(16));

        for segment in segments {
            match segment {
                PromptSegment::Control(text) => self.encode_control_into(text, &mut out)?,
                PromptSegment::UserText(text) => self.encode_user_into(text, &mut out)?,
                PromptSegment::ImageSlot(_) => {
                    return Err(TokenizerError::BadRequest(
                        "PromptSegment::ImageSlot requires encode_segments_multimodal".into(),
                    ));
                }
                PromptSegment::AudioSlot(_) => {
                    return Err(TokenizerError::BadRequest(
                        "PromptSegment::AudioSlot requires encode_segments_multimodal".into(),
                    ));
                }
            }
        }

        Ok(out)
    }

    pub fn encode_segments_multimodal(
        &self,
        segments: &[PromptSegment],
        image_soft_token_counts: &[u32],
        audio_soft_token_counts: &[u32],
    ) -> Result<EncodedMultimodalPrompt, TokenizerError> {
        let has_image_slots = segments
            .iter()
            .any(|seg| matches!(seg, PromptSegment::ImageSlot(_)));
        let image_tokens = if has_image_slots {
            Some(self.resolve_media_tokens("<|image>", "<|image|>", "<image|>")?)
        } else {
            None
        };

        let has_audio_slots = segments
            .iter()
            .any(|seg| matches!(seg, PromptSegment::AudioSlot(_)));
        let audio_tokens = if has_audio_slots {
            Some(self.resolve_media_tokens("<|audio>", "<|audio|>", "<audio|>")?)
        } else {
            None
        };

        let approx_text_bytes: usize = segments
            .iter()
            .map(|seg| match seg {
                PromptSegment::Control(s) | PromptSegment::UserText(s) => s.len(),
                PromptSegment::ImageSlot(_) | PromptSegment::AudioSlot(_) => 0,
            })
            .sum();
        let total_media_tokens: usize = image_soft_token_counts
            .iter()
            .chain(audio_soft_token_counts.iter())
            .map(|&n| (n as usize).saturating_add(2))
            .sum();
        let mut tokens = Vec::with_capacity(
            (approx_text_bytes / 4)
                .max(16)
                .saturating_add(total_media_tokens),
        );
        let mut image_spans = Vec::with_capacity(image_soft_token_counts.len());
        let mut audio_spans = Vec::with_capacity(audio_soft_token_counts.len());

        for segment in segments {
            match segment {
                PromptSegment::Control(text) => self.encode_control_into(text, &mut tokens)?,
                PromptSegment::UserText(text) => self.encode_user_into(text, &mut tokens)?,
                PromptSegment::ImageSlot(idx) => {
                    let ids =
                        image_tokens.expect("image tokens resolved when ImageSlot is present");
                    push_media_slot(
                        "image",
                        *idx,
                        image_soft_token_counts,
                        ids,
                        &mut tokens,
                        &mut image_spans,
                    )?;
                }
                PromptSegment::AudioSlot(idx) => {
                    let ids =
                        audio_tokens.expect("audio tokens resolved when AudioSlot is present");
                    push_media_slot(
                        "audio",
                        *idx,
                        audio_soft_token_counts,
                        ids,
                        &mut tokens,
                        &mut audio_spans,
                    )?;
                }
            }
        }

        if image_spans.len() != image_soft_token_counts.len() {
            return Err(TokenizerError::BadRequest(format!(
                "image slot count ({}) does not match image_soft_token_counts length ({})",
                image_spans.len(),
                image_soft_token_counts.len(),
            )));
        }
        if audio_spans.len() != audio_soft_token_counts.len() {
            return Err(TokenizerError::BadRequest(format!(
                "audio slot count ({}) does not match audio_soft_token_counts length ({})",
                audio_spans.len(),
                audio_soft_token_counts.len(),
            )));
        }

        Ok(EncodedMultimodalPrompt {
            tokens,
            image_spans,
            audio_spans,
        })
    }

    fn resolve_media_tokens(
        &self,
        start_tok: &str,
        pad_tok: &str,
        end_tok: &str,
    ) -> Result<(i32, i32, i32), TokenizerError> {
        let start = self.token_to_id(start_tok).ok_or_else(|| {
            TokenizerError::Tokenize(format!("tokenizer missing '{start_tok}' special token"))
        })?;
        let pad = self.token_to_id(pad_tok).ok_or_else(|| {
            TokenizerError::Tokenize(format!("tokenizer missing '{pad_tok}' special token"))
        })?;
        let end = self.token_to_id(end_tok).ok_or_else(|| {
            TokenizerError::Tokenize(format!("tokenizer missing '{end_tok}' special token"))
        })?;
        Ok((start, pad, end))
    }

    pub fn encode_control(&self, text: &str) -> Result<Vec<i32>, TokenizerError> {
        let mut out = Vec::new();
        self.encode_control_into(text, &mut out)?;
        Ok(out)
    }

    pub fn encode_user_text(&self, text: &str) -> Result<Vec<i32>, TokenizerError> {
        let mut out = Vec::new();
        self.encode_user_into(text, &mut out)?;
        Ok(out)
    }

    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        let raw_ids: Vec<u32> = ids
            .iter()
            .map(|&id| {
                u32::try_from(id).map_err(|_| {
                    TokenizerError::Tokenize(format!("negative token id cannot be decoded: {id}"))
                })
            })
            .collect::<Result<_, _>>()?;
        self.user_ctx
            .control_tok
            .decode(&raw_ids, skip_special_tokens)
            .map_err(|err| TokenizerError::Tokenize(err.to_string()))
    }

    pub fn llg_token_table(&self) -> (Vec<u32>, Vec<u8>) {
        let mut lens = Vec::with_capacity(self.vocab_bytes.len());
        let total_bytes: usize = self
            .vocab_bytes
            .iter()
            .zip(&self.special_flags)
            .map(|(bytes, &is_special)| bytes.len() + usize::from(is_special))
            .sum();
        let mut flat = Vec::with_capacity(total_bytes);

        for (bytes, &is_special) in self.vocab_bytes.iter().zip(&self.special_flags) {
            if is_special {
                flat.push(LLG_SPECIAL_TOKEN_MARKER);
            }
            flat.extend_from_slice(bytes);
            let len = bytes.len() + usize::from(is_special);
            lens.push(u32::try_from(len).expect("token byte length fits in u32"));
        }

        (lens, flat)
    }

    fn encode_control_into(&self, text: &str, out: &mut Vec<i32>) -> Result<(), TokenizerError> {
        if text.is_empty() {
            return Ok(());
        }
        let encoding = self
            .user_ctx
            .control_tok
            .encode_fast(text, false)
            .map_err(|err| TokenizerError::Tokenize(err.to_string()))?;
        push_u32_ids(encoding.get_ids(), out)
    }

    pub(crate) fn encode_user_into(
        &self,
        text: &str,
        out: &mut Vec<i32>,
    ) -> Result<(), TokenizerError> {
        self.user_ctx.encode_i32_into(text, out)
    }
}

fn push_media_slot(
    kind: &str,
    idx: usize,
    counts: &[u32],
    media_tokens: (i32, i32, i32),
    tokens: &mut Vec<i32>,
    spans: &mut Vec<MediaTokenSpan>,
) -> Result<(), TokenizerError> {
    if idx != spans.len() || idx >= counts.len() {
        return Err(TokenizerError::BadRequest(format!(
            "unexpected {kind} slot {idx} for {} {kind} soft token counts (expected slot {})",
            counts.len(),
            spans.len(),
        )));
    }
    let count = counts[idx];
    if count == 0 {
        return Err(TokenizerError::BadRequest(format!(
            "{kind} soft token count must be greater than zero"
        )));
    }
    let (start_id, pad_id, end_id) = media_tokens;
    tokens.push(start_id);
    let token_offset = u32::try_from(tokens.len())
        .map_err(|_| TokenizerError::Tokenize("prompt token count overflows u32".into()))?;
    token_offset
        .checked_add(count)
        .ok_or_else(|| TokenizerError::Tokenize(format!("{kind} token span overflows u32")))?;
    tokens.extend(std::iter::repeat_n(pad_id, count as usize));
    tokens.push(end_id);
    spans.push(MediaTokenSpan {
        token_offset,
        token_count: count,
    });
    Ok(())
}

fn push_u32_ids(ids: &[u32], out: &mut Vec<i32>) -> Result<(), TokenizerError> {
    out.reserve(ids.len());
    for &raw in ids {
        let id = i32::try_from(raw)
            .map_err(|_| TokenizerError::Tokenize(format!("token id {raw} overflows i32")))?;
        out.push(id);
    }
    Ok(())
}

struct VocabTables {
    bytes: Vec<Box<[u8]>>,
    special_flags: Vec<bool>,
}

fn build_vocab_tables(tokenizer: &Tokenizer) -> Result<VocabTables, TokenizerError> {
    let model_vocab = tokenizer.get_model().get_vocab();
    let added = tokenizer.get_added_tokens_decoder();

    let max_model_id = model_vocab.values().copied().max();
    let max_added_id = added.keys().copied().max();
    let vocab_size = match (max_model_id, max_added_id) {
        (Some(a), Some(b)) => (a.max(b) as usize) + 1,
        (Some(a), None) | (None, Some(a)) => (a as usize) + 1,
        (None, None) => {
            return Err(TokenizerError::Tokenize(
                "tokenizer vocabulary is empty".into(),
            ));
        }
    };

    let mut bytes: Vec<Box<[u8]>> = vec![Box::from([]); vocab_size];
    let mut special_flags = vec![false; vocab_size];
    let mut populated = vec![false; vocab_size];

    for (&id, info) in &added {
        let idx = id as usize;
        bytes[idx] = info.content.as_bytes().into();
        special_flags[idx] = info.special;
        populated[idx] = true;
    }

    for (piece, id) in model_vocab {
        let idx = id as usize;
        if populated[idx] {
            continue;
        }
        bytes[idx] = decode_vocab_piece(&piece);
        populated[idx] = true;
    }

    Ok(VocabTables {
        bytes,
        special_flags,
    })
}

fn decode_vocab_piece(piece: &str) -> Box<[u8]> {
    if let Some(byte) = parse_byte_fallback_token(piece) {
        return Box::from([byte]);
    }
    if piece.contains(METASPACE) {
        piece
            .replace(METASPACE, " ")
            .into_bytes()
            .into_boxed_slice()
    } else {
        piece.as_bytes().into()
    }
}

fn parse_byte_fallback_token(piece: &str) -> Option<u8> {
    let bytes = piece.as_bytes();
    if bytes.len() != 6
        || bytes[0] != b'<'
        || bytes[1] != b'0'
        || bytes[2] != b'x'
        || bytes[5] != b'>'
    {
        return None;
    }
    let hi = hex_nibble(bytes[3])?;
    let lo = hex_nibble(bytes[4])?;
    Some((hi << 4) | lo)
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}
