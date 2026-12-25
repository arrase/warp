//! Qwen3.5 ByteLevel BPE tokenizer backed by linear `O(N)` [`crate::pretok_qwen35`].
//!
//! Loads HF `tokenizer.json` directly into `tokenizers::models::bpe::BPE` and `added_tokens`,
//! completely bypassing HF's `fancy-regex` `Split` pre-tokenizer.

use std::collections::HashMap;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use serde::Deserialize;
use tokenizers::Model;
use tokenizers::models::bpe::BPE;

use crate::error::TokenizerError;
use crate::pretok_qwen35::{normalize_nfc, split_qwen35};

/// Standard GPT-2 ByteLevel `bytes_to_unicode()` lookup table.
const BYTE_TO_CHAR: [char; 256] = {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    let mut b = 0usize;
    while b < 256 {
        let is_direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if is_direct {
            table[b] = b as u8 as char;
        } else {
            table[b] = match char::from_u32(256 + n) {
                Some(c) => c,
                None => unreachable!(),
            };
            n += 1;
        }
        b += 1;
    }
    table
};

#[derive(Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
struct RawTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    model: BPE,
}

#[derive(Debug, Clone)]
pub struct AddedTokenInfo {
    pub id: i32,
    pub content: String,
    pub special: bool,
}

pub struct Qwen35Tokenizer {
    bpe: BPE,
    single_byte_ids: [Option<i32>; 256],
    added_tokens: Vec<AddedTokenInfo>,
    added_by_content: HashMap<String, i32>,
    added_matcher: Option<AhoCorasick>,
    added_pattern_ids: Vec<i32>,
    added_all_start_with_lt: bool,
    vocab_size: usize,
}

impl Qwen35Tokenizer {
    pub fn from_json_bytes(tokenizer_json: &[u8]) -> Result<Self, TokenizerError> {
        let raw: RawTokenizerJson = serde_json::from_slice(tokenizer_json).map_err(|err| {
            TokenizerError::Tokenize(format!("invalid Qwen3.5 tokenizer.json: {err}"))
        })?;

        let mut single_byte_ids = [None; 256];
        let mut char_buf = [0u8; 4];
        for (byte, slot) in single_byte_ids.iter_mut().enumerate() {
            let mapped = BYTE_TO_CHAR[byte].encode_utf8(&mut char_buf);
            if let Some(id) = raw.model.token_to_id(mapped) {
                *slot = Some(i32::try_from(id).map_err(|_| {
                    TokenizerError::Tokenize(format!("vocab token id {id} overflows i32"))
                })?);
            }
        }

        let mut max_id = raw.model.get_vocab_size().saturating_sub(1);
        let mut added_tokens = Vec::with_capacity(raw.added_tokens.len());
        let mut added_by_content = HashMap::with_capacity(raw.added_tokens.len());
        let mut patterns = Vec::with_capacity(raw.added_tokens.len());
        let mut added_pattern_ids = Vec::with_capacity(raw.added_tokens.len());
        let mut added_all_start_with_lt = true;

        for entry in raw.added_tokens {
            let id = i32::try_from(entry.id).map_err(|_| {
                TokenizerError::Tokenize(format!("added token id {} overflows i32", entry.id))
            })?;
            max_id = max_id.max(entry.id as usize);
            if !entry.content.is_empty() {
                if !entry.content.starts_with('<') {
                    added_all_start_with_lt = false;
                }
                added_by_content.insert(entry.content.clone(), id);
                patterns.push(entry.content.clone());
                added_pattern_ids.push(id);
            }
            added_tokens.push(AddedTokenInfo {
                id,
                content: entry.content,
                special: entry.special,
            });
        }

        let added_matcher = if patterns.is_empty() {
            None
        } else {
            Some(
                AhoCorasickBuilder::new()
                    .match_kind(MatchKind::LeftmostLongest)
                    .build(&patterns)
                    .map_err(|err| {
                        TokenizerError::Tokenize(format!(
                            "failed to compile added-token matcher: {err}"
                        ))
                    })?,
            )
        };

        Ok(Self {
            bpe: raw.model,
            single_byte_ids,
            added_tokens,
            added_by_content,
            added_matcher,
            added_pattern_ids,
            added_all_start_with_lt,
            vocab_size: max_id + 1,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn added_tokens(&self) -> &[AddedTokenInfo] {
        &self.added_tokens
    }

    pub fn special_token_strings(&self) -> Vec<&str> {
        self.added_tokens
            .iter()
            .filter(|tok| tok.special && !tok.content.is_empty())
            .map(|tok| tok.content.as_str())
            .collect()
    }

    pub fn token_to_id(&self, token: &str) -> Option<i32> {
        if let Some(&id) = self.added_by_content.get(token) {
            return Some(id);
        }
        if let Some(id) = self.bpe.token_to_id(token) {
            return i32::try_from(id).ok();
        }
        let mut encoded = String::with_capacity(token.len() * 2);
        encode_byte_level_into(token.as_bytes(), &mut encoded);
        self.bpe
            .token_to_id(&encoded)
            .and_then(|id| i32::try_from(id).ok())
    }

    /// Encodes `text` matching HF `tokenizer.encode(text, add_special_tokens=False)`:
    /// extracts `added_tokens` (LeftmostLongest) before running linear `NFC` -> `split_qwen35` ->
    /// GPT-2 `ByteLevel` -> `BPE` on the intervening text spans.
    pub fn encode(&self, text: &str) -> Result<Vec<i32>, TokenizerError> {
        let mut out = Vec::with_capacity((text.len() / 4).max(16));
        self.encode_into(text, &mut out)?;
        Ok(out)
    }

    pub fn encode_into(&self, text: &str, out: &mut Vec<i32>) -> Result<(), TokenizerError> {
        if text.is_empty() {
            return Ok(());
        }
        let Some(ref matcher) = self.added_matcher else {
            return self.encode_ordinary_into(text, out);
        };
        if self.added_all_start_with_lt && !text.as_bytes().contains(&b'<') {
            return self.encode_ordinary_into(text, out);
        }

        let mut byte_buf = String::with_capacity(64);
        let mut cursor = 0usize;
        for m in matcher.find_iter(text) {
            if m.start() > cursor {
                self.encode_ordinary_with_buf(&text[cursor..m.start()], out, &mut byte_buf)?;
            }
            out.push(self.added_pattern_ids[m.pattern().as_usize()]);
            cursor = m.end();
        }
        if cursor < text.len() {
            self.encode_ordinary_with_buf(&text[cursor..], out, &mut byte_buf)?;
        }
        Ok(())
    }

    /// Encodes `text` purely via `NFC` -> `split_qwen35` -> `ByteLevel` -> `BPE`, ignoring
    /// `added_tokens` (used for raw pre-tokenization/BPE parity and anti-injection paths).
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<i32>, TokenizerError> {
        let mut out = Vec::with_capacity((text.len() / 4).max(16));
        self.encode_ordinary_into(text, &mut out)?;
        Ok(out)
    }

    pub fn encode_ordinary_into(
        &self,
        text: &str,
        out: &mut Vec<i32>,
    ) -> Result<(), TokenizerError> {
        let mut byte_buf = String::with_capacity(64);
        self.encode_ordinary_with_buf(text, out, &mut byte_buf)
    }

    fn encode_ordinary_with_buf(
        &self,
        text: &str,
        out: &mut Vec<i32>,
        byte_buf: &mut String,
    ) -> Result<(), TokenizerError> {
        if text.is_empty() {
            return Ok(());
        }
        let normalized = normalize_nfc(text);
        for piece in split_qwen35(&normalized) {
            let bytes = piece.as_bytes();
            if bytes.len() == 1
                && let Some(id) = self.single_byte_ids[bytes[0] as usize]
            {
                out.push(id);
                continue;
            }
            byte_buf.clear();
            encode_byte_level_into(bytes, byte_buf);
            let tokens = self
                .bpe
                .tokenize(byte_buf)
                .map_err(|err| TokenizerError::Tokenize(err.to_string()))?;
            out.reserve(tokens.len());
            for tok in tokens {
                let id = i32::try_from(tok.id).map_err(|_| {
                    TokenizerError::Tokenize(format!("BPE token id {} overflows i32", tok.id))
                })?;
                out.push(id);
            }
        }
        Ok(())
    }
}

#[inline]
fn encode_byte_level_into(bytes: &[u8], out: &mut String) {
    out.reserve(bytes.len() * 2);
    for &b in bytes {
        out.push(BYTE_TO_CHAR[b as usize]);
    }
}
