//! Pure-Rust range-based `tiktoken.model` BPE tokenizer for Qwen4 (`vocab_size = 248,320`).
//!
//! Combines [`crate::pretok_qwen35::split_qwen35`] (strictly **without** `normalize_nfc`,
//! matching Qwen4's `"normalizer": null` contract) with OpenAI `tiktoken`'s exact whole-piece
//! fast-path over a deterministic fixed-seed `AHashMap<Box<[u8]>, u32>` + dual-path byte-pair
//! merge (`<= 64 B` stack scratch, `> 64 B` doubly-linked list + min-heap with exact
//! `(lowest rank, leftmost start)` tie-breaking).
//!
//! Note on `github/rust-gems` `bpe` crate (Gate E1): Qwen4's `tiktoken.model` contains 112
//! non-canonical/unsplit vocabulary entries (e.g., id `104328` `"俱乐部"` and `105115` `"毛泽东"`
//! have zero valid 2-way splits, and `99655` `"人力资源"` has `rank("人力") = 108583 > 99655`).
//! `bpe::BytePairEncoding::from_dictionary` panics unconditionally on its canonicality assertion
//! for such entries, whereas OpenAI `tiktoken`'s whole-piece lookup + pairwise merge reproduces
//! Qwen4's official Python tokenizer with 100% bit-exact parity.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ffi::c_void;
use std::sync::Arc;

use ahash::{AHashMap, RandomState};
use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use warp_ffi::LlgTokenizerHandle;

use crate::chat::{EncodedMultimodalPrompt, PromptSegment, push_media_slot};
use crate::error::TokenizerError;
use crate::pretok_qwen35::split_qwen35;

pub const NUM_BASE_TOKENS: usize = 248_044;
pub const NUM_RESERVED_SPECIAL_TOKENS: usize = 276;
pub const VOCAB_SIZE: usize = NUM_BASE_TOKENS + NUM_RESERVED_SPECIAL_TOKENS;

pub const TOKEN_NUL_BYTE: i32 = 188;
pub const TOKEN_ENDOFTEXT: i32 = 248_044;
pub const TOKEN_IM_START: i32 = 248_045;
pub const TOKEN_IM_END: i32 = 248_046;
pub const TOKEN_VISION_START: i32 = 248_053;
pub const TOKEN_VISION_END: i32 = 248_054;
pub const TOKEN_VISION_PAD: i32 = 248_055;
pub const TOKEN_IMAGE_PAD: i32 = 248_056;
pub const TOKEN_VIDEO_PAD: i32 = 248_057;
pub const TOKEN_TOOL_CALL_OPEN: i32 = 248_058;
pub const TOKEN_TOOL_CALL_CLOSE: i32 = 248_059;
pub const TOKEN_FIM_PREFIX: i32 = 248_060;
pub const TOKEN_FIM_MIDDLE: i32 = 248_061;
pub const TOKEN_FIM_SUFFIX: i32 = 248_062;
pub const TOKEN_FIM_PAD: i32 = 248_063;
pub const TOKEN_REPO_NAME: i32 = 248_064;
pub const TOKEN_FILE_SEP: i32 = 248_065;
pub const TOKEN_TOOL_RESPONSE_OPEN: i32 = 248_066;
pub const TOKEN_TOOL_RESPONSE_CLOSE: i32 = 248_067;
pub const TOKEN_THINK_OPEN: i32 = 248_068;
pub const TOKEN_THINK_CLOSE: i32 = 248_069;
pub const TOKEN_AUDIO_START: i32 = 248_070;
pub const TOKEN_AUDIO_END: i32 = 248_071;
pub const TOKEN_AUDIO_PAD: i32 = 248_076;

const LLG_SPECIAL_TOKEN_MARKER: u8 = 0xFF;
const SMALL_PIECE_LIMIT: usize = 64;
const RANK_HASH_SEEDS: [u64; 4] = [
    0x243f_6a88_85a3_08d3,
    0x1319_8a2e_0370_7344,
    0xa409_3822_299f_31d0,
    0x082e_fa98_ec4e_6c89,
];

/// Canonical 33 named special/FIM tokens from Qwen4's `tokenizer_config.json` (`248044..=248076`).
pub const DEFAULT_QWEN4_SPECIALS: &[(u32, &str)] = &[
    (248_044, "<|endoftext|>"),
    (248_045, "<|im_start|>"),
    (248_046, "<|im_end|>"),
    (248_047, "<|object_ref_start|>"),
    (248_048, "<|object_ref_end|>"),
    (248_049, "<|box_start|>"),
    (248_050, "<|box_end|>"),
    (248_051, "<|quad_start|>"),
    (248_052, "<|quad_end|>"),
    (248_053, "<|vision_start|>"),
    (248_054, "<|vision_end|>"),
    (248_055, "<|vision_pad|>"),
    (248_056, "<|image_pad|>"),
    (248_057, "<|video_pad|>"),
    (248_058, "<tool_call>"),
    (248_059, "</tool_call>"),
    (248_060, "<|fim_prefix|>"),
    (248_061, "<|fim_middle|>"),
    (248_062, "<|fim_suffix|>"),
    (248_063, "<|fim_pad|>"),
    (248_064, "<|repo_name|>"),
    (248_065, "<|file_sep|>"),
    (248_066, "<tool_response>"),
    (248_067, "</tool_response>"),
    (248_068, "<think>"),
    (248_069, "</think>"),
    (248_070, "<|audio_start|>"),
    (248_071, "<|audio_end|>"),
    (248_072, "<tts_pad>"),
    (248_073, "<tts_text_bos>"),
    (248_074, "<tts_text_eod>"),
    (248_075, "<tts_text_bos_single>"),
    (248_076, "<|audio_pad|>"),
];

struct Qwen4TokenizerInner {
    vocab_bytes: Vec<u8>,
    token_offsets: Vec<u32>,
    is_special: Vec<bool>,
    num_base_tokens: usize,
    vocab_size: usize,
    single_byte_ranks: [u32; 256],
    ranks: AHashMap<Box<[u8]>, u32>,
    special_by_str: AHashMap<String, i32>,
    special_matcher: Option<AhoCorasick>,
    special_pattern_ids: Vec<i32>,
    all_specials_start_with_lt: bool,
}

impl Qwen4TokenizerInner {
    #[inline]
    fn token_bytes_u32(&self, id: u32) -> &[u8] {
        let idx = id as usize;
        if idx >= self.vocab_size {
            return &[];
        }
        let start = self.token_offsets[idx] as usize;
        let end = self.token_offsets[idx + 1] as usize;
        &self.vocab_bytes[start..end]
    }

    #[inline]
    fn lookup_rank(&self, bytes: &[u8]) -> Option<u32> {
        if bytes.len() == 1 {
            return Some(self.single_byte_ranks[bytes[0] as usize]);
        }
        self.ranks.get(bytes).copied()
    }

    fn encode_piece_u32_into(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if piece.len() == 1 {
            out.push(self.single_byte_ranks[piece[0] as usize]);
            return;
        }
        if let Some(&rank) = self.ranks.get(piece) {
            out.push(rank);
            return;
        }
        if piece.len() <= SMALL_PIECE_LIMIT {
            self.bpe_merge_small_u32(piece, out);
        } else {
            self.bpe_merge_large_u32(piece, out);
        }
    }

    fn bpe_merge_small_u32(&self, piece: &[u8], out: &mut Vec<u32>) {
        let n = piece.len();
        let mut parts: [(u16, u32); SMALL_PIECE_LIMIT + 1] = [(0, u32::MAX); SMALL_PIECE_LIMIT + 1];
        let mut len = n + 1;

        for (i, (slot, pair)) in parts.iter_mut().zip(piece.windows(2)).enumerate() {
            let r = self.ranks.get(pair).copied().unwrap_or(u32::MAX);
            *slot = (i as u16, r);
        }
        parts[n - 1] = ((n - 1) as u16, u32::MAX);
        parts[n] = (n as u16, u32::MAX);

        loop {
            let mut best_rank = u32::MAX;
            let mut best_idx = 0usize;
            for (i, &(_, r)) in parts.iter().enumerate().take(len - 2) {
                if r < best_rank {
                    best_rank = r;
                    best_idx = i;
                }
            }
            if best_rank == u32::MAX {
                break;
            }

            parts.copy_within((best_idx + 2)..len, best_idx + 1);
            len -= 1;

            if best_idx + 2 < len {
                let s = parts[best_idx].0 as usize;
                let e = parts[best_idx + 2].0 as usize;
                parts[best_idx].1 = self.ranks.get(&piece[s..e]).copied().unwrap_or(u32::MAX);
            } else {
                parts[best_idx].1 = u32::MAX;
            }

            if best_idx > 0 {
                let s = parts[best_idx - 1].0 as usize;
                let e = parts[best_idx + 1].0 as usize;
                parts[best_idx - 1].1 = self.ranks.get(&piece[s..e]).copied().unwrap_or(u32::MAX);
            }
        }

        for pair in parts[..len].windows(2) {
            let s = pair[0].0 as usize;
            let e = pair[1].0 as usize;
            out.push(
                self.lookup_rank(&piece[s..e])
                    .expect("merged BPE piece exists in vocabulary"),
            );
        }
    }

    fn bpe_merge_large_u32(&self, piece: &[u8], out: &mut Vec<u32>) {
        struct Node {
            start: usize,
            end: usize,
            prev: usize,
            next: usize,
            alive: bool,
        }

        let n = piece.len();
        let mut nodes: Vec<Node> = (0..n)
            .map(|i| Node {
                start: i,
                end: i + 1,
                prev: if i == 0 { usize::MAX } else { i - 1 },
                next: if i + 1 == n { usize::MAX } else { i + 1 },
                alive: true,
            })
            .collect();

        // Min-heap ordered by `(rank, left_start, right, merged_end)` for exact OpenAI tiktoken
        // `(lowest rank, leftmost start)` tie-breaking.
        let mut heap: BinaryHeap<Reverse<(u32, usize, usize, usize)>> =
            BinaryHeap::with_capacity(n);
        for (i, pair) in piece.windows(2).enumerate() {
            if let Some(&r) = self.ranks.get(pair) {
                heap.push(Reverse((r, i, i + 1, i + 2)));
            }
        }

        while let Some(Reverse((_, left, right, merged_end))) = heap.pop() {
            if !nodes[left].alive || nodes[left].next != right || nodes[right].end != merged_end {
                continue;
            }
            nodes[left].end = merged_end;
            let next_after = nodes[right].next;
            nodes[left].next = next_after;
            nodes[right].alive = false;
            if next_after != usize::MAX {
                nodes[next_after].prev = left;
            }

            let prev = nodes[left].prev;
            if prev != usize::MAX {
                let s = nodes[prev].start;
                let e = nodes[left].end;
                if let Some(&r) = self.ranks.get(&piece[s..e]) {
                    heap.push(Reverse((r, prev, left, e)));
                }
            }
            if next_after != usize::MAX {
                let s = nodes[left].start;
                let e = nodes[next_after].end;
                if let Some(&r) = self.ranks.get(&piece[s..e]) {
                    heap.push(Reverse((r, left, next_after, e)));
                }
            }
        }

        let mut cur = 0usize;
        while cur != usize::MAX {
            let s = nodes[cur].start;
            let e = nodes[cur].end;
            out.push(
                self.lookup_rank(&piece[s..e])
                    .expect("merged BPE piece exists in vocabulary"),
            );
            cur = nodes[cur].next;
        }
    }

    fn encode_ordinary_u32_into(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        // Strictly NO Unicode NFC normalization: Qwen4's tokenizer has `"normalizer": null`.
        for piece in split_qwen35(text) {
            self.encode_piece_u32_into(piece.as_bytes(), out);
        }
    }

    fn encode_ordinary_bytes_u32_into(&self, bytes: &[u8], out: &mut Vec<u32>) {
        if bytes.is_empty() {
            return;
        }
        match std::str::from_utf8(bytes) {
            Ok(text) => self.encode_ordinary_u32_into(text, out),
            Err(_) => {
                for chunk in bytes.utf8_chunks() {
                    if !chunk.valid().is_empty() {
                        self.encode_ordinary_u32_into(chunk.valid(), out);
                    }
                    if !chunk.invalid().is_empty() {
                        self.encode_piece_u32_into(chunk.invalid(), out);
                    }
                }
            }
        }
    }
}

extern "C" fn qwen4_llg_tokenize_fn(
    user_data: *const c_void,
    bytes: *const u8,
    bytes_len: usize,
    output_tokens: *mut u32,
    output_tokens_len: usize,
) -> usize {
    if user_data.is_null() || bytes.is_null() || bytes_len == 0 {
        return 0;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `user_data` points to `Arc<Qwen4TokenizerInner>` kept alive by
        // `LlgTokenizerHandle` and every derived `LlgMatcherGuard`; `bytes` has `bytes_len`
        // readable bytes.
        let inner = unsafe { &*user_data.cast::<Qwen4TokenizerInner>() };
        let input_bytes = unsafe { std::slice::from_raw_parts(bytes, bytes_len) };
        let mut out = Vec::with_capacity((input_bytes.len() / 4).max(8));
        inner.encode_ordinary_bytes_u32_into(input_bytes, &mut out);
        let n = out.len();
        if !output_tokens.is_null() && output_tokens_len > 0 {
            let copy_len = n.min(output_tokens_len);
            // SAFETY: `output_tokens` has `output_tokens_len >= copy_len` writable `u32` slots
            // and does not overlap with `out`.
            unsafe {
                std::ptr::copy_nonoverlapping(out.as_ptr(), output_tokens, copy_len);
            }
        }
        n
    }))
    .unwrap_or(0)
}

#[derive(Clone)]
pub struct Qwen4Tokenizer {
    inner: Arc<Qwen4TokenizerInner>,
}

impl Qwen4Tokenizer {
    /// Parses a full Qwen4 `tiktoken.model` (`248,044` base tokens) and merges all `276`
    /// canonical special/reserved tokens (`248,044..=248,319`, `vocab_size = 248,320`).
    pub fn from_tiktoken_bytes(tiktoken_bytes: &[u8]) -> Result<Self, TokenizerError> {
        let specials: Vec<(u32, String)> = DEFAULT_QWEN4_SPECIALS
            .iter()
            .map(|&(id, s)| (id, s.to_owned()))
            .collect();
        let tok = Self::from_tiktoken_bytes_with_specials(
            tiktoken_bytes,
            &specials,
            NUM_RESERVED_SPECIAL_TOKENS,
        )?;
        if tok.vocab_size() != VOCAB_SIZE {
            return Err(TokenizerError::Tokenize(format!(
                "unexpected Qwen4 vocabulary size: {} (expected {VOCAB_SIZE})",
                tok.vocab_size()
            )));
        }
        Ok(tok)
    }

    /// Parses `tiktoken.model` alongside optional `tokenizer_config.json` or `.warp` `meta` JSON
    /// (reading `added_tokens_decoder` or `tokenizer_config.added_tokens_decoder` when present,
    /// and falling back to [`DEFAULT_QWEN4_SPECIALS`] otherwise).
    pub fn from_tiktoken_and_meta_json(
        tiktoken_bytes: &[u8],
        meta_or_config_json: Option<&[u8]>,
    ) -> Result<Self, TokenizerError> {
        let parsed_specials = match meta_or_config_json {
            Some(bytes) if !bytes.is_empty() => parse_added_tokens_from_json(bytes)?,
            _ => None,
        };
        let specials: Vec<(u32, String)> = match parsed_specials {
            Some(list) if !list.is_empty() => list,
            _ => DEFAULT_QWEN4_SPECIALS
                .iter()
                .map(|&(id, s)| (id, s.to_owned()))
                .collect(),
        };
        Self::from_tiktoken_bytes_with_specials(
            tiktoken_bytes,
            &specials,
            NUM_RESERVED_SPECIAL_TOKENS,
        )
    }

    /// General constructor parsing `<base64> <rank>` lines and filling
    /// `num_reserved_special_tokens` slots starting at `num_base_tokens` using `added_tokens`
    /// overrides and `<|reserved_token_{id}|>` defaults.
    pub fn from_tiktoken_bytes_with_specials(
        tiktoken_bytes: &[u8],
        added_tokens: &[(u32, String)],
        num_reserved_special_tokens: usize,
    ) -> Result<Self, TokenizerError> {
        let text = std::str::from_utf8(tiktoken_bytes).map_err(|err| {
            TokenizerError::Tokenize(format!("tiktoken.model is not valid UTF-8: {err}"))
        })?;

        let (base_entries, single_byte_ranks) = parse_tiktoken_base_entries(text)?;
        let num_base_tokens = base_entries.len();

        let mut known_specials: AHashMap<usize, String> =
            AHashMap::with_capacity(added_tokens.len());
        let mut max_added_id = 0usize;
        for (id, content) in added_tokens {
            let idx = *id as usize;
            if idx < num_base_tokens {
                return Err(TokenizerError::Tokenize(format!(
                    "special token id {id} collides with base vocab range [0, {num_base_tokens})"
                )));
            }
            if content.is_empty() {
                return Err(TokenizerError::Tokenize(format!(
                    "special token id {id} has empty content"
                )));
            }
            max_added_id = max_added_id.max(idx + 1);
            known_specials.insert(idx, content.clone());
        }

        let vocab_size = (num_base_tokens + num_reserved_special_tokens).max(max_added_id);
        let _ = i32::try_from(vocab_size).map_err(|_| {
            TokenizerError::Tokenize(format!("vocabulary size {vocab_size} overflows i32"))
        })?;

        let estimated_bytes: usize =
            base_entries.iter().map(Vec::len).sum::<usize>() + num_reserved_special_tokens * 24;
        let mut vocab_bytes = Vec::with_capacity(estimated_bytes);
        let mut token_offsets = Vec::with_capacity(vocab_size + 1);
        let mut is_special = vec![false; vocab_size];

        let mut ranks: AHashMap<Box<[u8]>, u32> = AHashMap::with_capacity_and_hasher(
            num_base_tokens,
            RandomState::with_seeds(
                RANK_HASH_SEEDS[0],
                RANK_HASH_SEEDS[1],
                RANK_HASH_SEEDS[2],
                RANK_HASH_SEEDS[3],
            ),
        );
        token_offsets.push(0u32);
        for (rank, raw) in base_entries.into_iter().enumerate() {
            vocab_bytes.extend_from_slice(&raw);
            let off = u32::try_from(vocab_bytes.len()).map_err(|_| {
                TokenizerError::Tokenize("vocabulary byte arena exceeds u32".into())
            })?;
            token_offsets.push(off);
            ranks.insert(raw.into_boxed_slice(), rank as u32);
        }

        let mut special_by_str: AHashMap<String, i32> =
            AHashMap::with_capacity(vocab_size - num_base_tokens);
        let mut patterns: Vec<String> = Vec::with_capacity(vocab_size - num_base_tokens);
        let mut special_pattern_ids: Vec<i32> = Vec::with_capacity(vocab_size - num_base_tokens);
        let mut all_specials_start_with_lt = true;

        let reserved_end = num_base_tokens + num_reserved_special_tokens;
        for (offset, special_flag) in is_special[num_base_tokens..].iter_mut().enumerate() {
            let id = num_base_tokens + offset;
            let content = if let Some(named) = known_specials.get(&id) {
                Some(named.clone())
            } else if id < reserved_end {
                Some(format!("<|reserved_token_{id}|>"))
            } else {
                None
            };

            if let Some(content) = content {
                let id_i32 = id as i32;
                if special_by_str.insert(content.clone(), id_i32).is_some() {
                    return Err(TokenizerError::Tokenize(format!(
                        "duplicate special token string '{content}'"
                    )));
                }
                if !content.starts_with('<') {
                    all_specials_start_with_lt = false;
                }
                vocab_bytes.extend_from_slice(content.as_bytes());
                *special_flag = true;
                patterns.push(content);
                special_pattern_ids.push(id_i32);
            }
            let off = u32::try_from(vocab_bytes.len()).map_err(|_| {
                TokenizerError::Tokenize("vocabulary byte arena exceeds u32".into())
            })?;
            token_offsets.push(off);
        }

        let special_matcher = if patterns.is_empty() {
            None
        } else {
            Some(
                AhoCorasickBuilder::new()
                    .match_kind(MatchKind::LeftmostLongest)
                    .build(&patterns)
                    .map_err(|err| {
                        TokenizerError::Tokenize(format!(
                            "failed to compile Qwen4 special-token matcher: {err}"
                        ))
                    })?,
            )
        };

        Ok(Self {
            inner: Arc::new(Qwen4TokenizerInner {
                vocab_bytes,
                token_offsets,
                is_special,
                num_base_tokens,
                vocab_size,
                single_byte_ranks,
                ranks,
                special_by_str,
                special_matcher,
                special_pattern_ids,
                all_specials_start_with_lt,
            }),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    pub fn num_base_tokens(&self) -> usize {
        self.inner.num_base_tokens
    }

    pub fn is_special_token(&self, token_id: i32) -> bool {
        usize::try_from(token_id)
            .ok()
            .and_then(|id| self.inner.is_special.get(id))
            .copied()
            .unwrap_or(false)
    }

    pub fn token_to_id(&self, token: &str) -> Option<i32> {
        if let Some(&id) = self.inner.special_by_str.get(token) {
            return Some(id);
        }
        self.inner.lookup_rank(token.as_bytes()).map(|r| r as i32)
    }

    /// Raw bytes for `token_id` (including `b"\x00"` for `TOKEN_NUL_BYTE = 188`).
    pub fn decode_token_bytes(&self, token_id: i32) -> &[u8] {
        u32::try_from(token_id)
            .map(|id| self.inner.token_bytes_u32(id))
            .unwrap_or(&[])
    }

    /// Alias of [`Self::decode_token_bytes`] matching `Gemma4Tokenizer::token_bytes`.
    pub fn token_bytes(&self, token_id: i32) -> &[u8] {
        self.decode_token_bytes(token_id)
    }

    pub fn decode_bytes(
        &self,
        ids: &[i32],
        skip_special_tokens: bool,
    ) -> Result<Vec<u8>, TokenizerError> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let idx = usize::try_from(id).map_err(|_| {
                TokenizerError::Tokenize(format!("negative token id cannot be decoded: {id}"))
            })?;
            if idx >= self.inner.vocab_size {
                return Err(TokenizerError::Tokenize(format!(
                    "token id {id} out of vocabulary range [0, {})",
                    self.inner.vocab_size
                )));
            }
            if skip_special_tokens && self.inner.is_special[idx] {
                continue;
            }
            out.extend_from_slice(self.inner.token_bytes_u32(idx as u32));
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> Result<String, TokenizerError> {
        let bytes = self.decode_bytes(ids, skip_special_tokens)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Encodes `text` with `allow_special = false`: NEVER scans for special tokens; splits via
    /// [`split_qwen35`] without NFC normalization and runs exact byte-BPE per piece.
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
        if text.is_empty() {
            return Ok(());
        }
        let mut scratch = Vec::with_capacity((text.len() / 4).max(16));
        self.inner.encode_ordinary_u32_into(text, &mut scratch);
        out.reserve(scratch.len());
        out.extend(scratch.into_iter().map(|id| id as i32));
        Ok(())
    }

    /// Encodes `text` with `allow_special = true`: splits first via `aho-corasick`
    /// (`LeftmostLongest`) across all special/reserved tokens so BPE merges never cross control
    /// boundaries, then runs [`Self::encode_ordinary_into`] on each intervening slice.
    pub fn encode_special(&self, text: &str) -> Result<Vec<i32>, TokenizerError> {
        let mut out = Vec::with_capacity((text.len() / 4).max(16));
        self.encode_special_into(text, &mut out)?;
        Ok(out)
    }

    pub fn encode_special_into(
        &self,
        text: &str,
        out: &mut Vec<i32>,
    ) -> Result<(), TokenizerError> {
        if text.is_empty() {
            return Ok(());
        }
        let Some(ref matcher) = self.inner.special_matcher else {
            return self.encode_ordinary_into(text, out);
        };
        if self.inner.all_specials_start_with_lt && !text.as_bytes().contains(&b'<') {
            return self.encode_ordinary_into(text, out);
        }

        let mut scratch = Vec::with_capacity(64);
        let mut cursor = 0usize;
        for m in matcher.find_iter(text) {
            if m.start() > cursor {
                scratch.clear();
                self.inner
                    .encode_ordinary_u32_into(&text[cursor..m.start()], &mut scratch);
                out.extend(scratch.iter().map(|&id| id as i32));
            }
            out.push(self.inner.special_pattern_ids[m.pattern().as_usize()]);
            cursor = m.end();
        }
        if cursor < text.len() {
            scratch.clear();
            self.inner
                .encode_ordinary_u32_into(&text[cursor..], &mut scratch);
            out.extend(scratch.iter().map(|&id| id as i32));
        }
        Ok(())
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
                PromptSegment::Control(text) => self.encode_special_into(text, &mut out)?,
                PromptSegment::UserText(text) => self.encode_ordinary_into(text, &mut out)?,
                PromptSegment::ImageSlot(_) => {
                    return Err(TokenizerError::BadRequest(
                        "PromptSegment::ImageSlot requires encode_segments_multimodal".into(),
                    ));
                }
                PromptSegment::AudioSlot(_) => {
                    return Err(TokenizerError::BadRequest(
                        "audio slots are not supported by Qwen4Tokenizer".into(),
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Encodes rendered segments in token space, expanding each `PromptSegment::ImageSlot(idx)`
    /// directly to `[<|vision_start|>, <|image_pad|> × N, <|vision_end|>]` and recording the
    /// exact `MediaTokenSpan` over the `N` `<|image_pad|>` tokens.
    pub fn encode_segments_multimodal(
        &self,
        segments: &[PromptSegment],
        image_token_counts: &[u32],
    ) -> Result<EncodedMultimodalPrompt, TokenizerError> {
        let has_image_slots = segments
            .iter()
            .any(|seg| matches!(seg, PromptSegment::ImageSlot(_)));
        let image_tokens = if has_image_slots {
            let start = self.token_to_id("<|vision_start|>").ok_or_else(|| {
                TokenizerError::Tokenize(
                    "tokenizer missing '<|vision_start|>' special token".into(),
                )
            })?;
            let pad = self.token_to_id("<|image_pad|>").ok_or_else(|| {
                TokenizerError::Tokenize("tokenizer missing '<|image_pad|>' special token".into())
            })?;
            let end = self.token_to_id("<|vision_end|>").ok_or_else(|| {
                TokenizerError::Tokenize("tokenizer missing '<|vision_end|>' special token".into())
            })?;
            Some((start, pad, end))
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
        let total_media_tokens: usize = image_token_counts
            .iter()
            .map(|&n| (n as usize).saturating_add(2))
            .sum();
        let mut tokens = Vec::with_capacity(
            (approx_text_bytes / 4)
                .max(16)
                .saturating_add(total_media_tokens),
        );
        let mut image_spans = Vec::with_capacity(image_token_counts.len());

        for segment in segments {
            match segment {
                PromptSegment::Control(text) => self.encode_special_into(text, &mut tokens)?,
                PromptSegment::UserText(text) => self.encode_ordinary_into(text, &mut tokens)?,
                PromptSegment::ImageSlot(idx) => {
                    let ids = image_tokens.expect("vision tokens resolved when ImageSlot present");
                    push_media_slot(
                        "image",
                        *idx,
                        image_token_counts,
                        ids,
                        &mut tokens,
                        &mut image_spans,
                    )?;
                }
                PromptSegment::AudioSlot(_) => {
                    return Err(TokenizerError::BadRequest(
                        "audio slots are not supported by Qwen4Tokenizer".into(),
                    ));
                }
            }
        }

        if image_spans.len() != image_token_counts.len() {
            return Err(TokenizerError::BadRequest(format!(
                "image slot count ({}) does not match image_token_counts length ({})",
                image_spans.len(),
                image_token_counts.len(),
            )));
        }

        Ok(EncodedMultimodalPrompt {
            tokens,
            image_spans,
            audio_spans: Vec::new(),
        })
    }

    /// Builds `(token_bytes, token_lens)` for `LlgTokenizerInitV2`:
    /// - Full `vocab_size` (`248,320`), `len = 0` for unassigned gaps.
    /// - `0xFF` special-token prefix ONLY for special tokens (`248044..=248319`).
    /// - Raw ordinary bytes for `0..=248043` (including `b"\x00"` at `id = 188`).
    pub fn llg_token_table(&self) -> (Vec<u8>, Vec<u32>) {
        let vocab_size = self.inner.vocab_size;
        let special_count = self.inner.is_special.iter().filter(|&&f| f).count();
        let mut flat = Vec::with_capacity(self.inner.vocab_bytes.len() + special_count);
        let mut lens = Vec::with_capacity(vocab_size);

        for (id, &is_special) in self.inner.is_special.iter().enumerate() {
            let bytes = self.inner.token_bytes_u32(id as u32);
            if bytes.is_empty() {
                lens.push(0);
                continue;
            }
            if is_special {
                flat.push(LLG_SPECIAL_TOKEN_MARKER);
                flat.extend_from_slice(bytes);
                lens.push(u32::try_from(bytes.len() + 1).expect("token byte length fits u32"));
            } else {
                flat.extend_from_slice(bytes);
                lens.push(u32::try_from(bytes.len()).expect("token byte length fits u32"));
            }
        }

        (flat, lens)
    }

    /// Builds an `LlgTokenizerHandle` with multi-EOS `[<|im_end|>, <|endoftext|>]` (`[248046,
    /// 248044]`), `use_approximate_greedy_tokenize_fn = false`, and an exact `tiktoken`
    /// `tokenize_fn` callback (preserving canonical BPE tokenization for `ff_tokens` and `PLE`
    /// n-gram hash alignment).
    pub fn build_llg_tokenizer(&self) -> Result<LlgTokenizerHandle, TokenizerError> {
        let im_end = self.token_to_id("<|im_end|>").ok_or_else(|| {
            TokenizerError::GrammarCompile("tokenizer missing '<|im_end|>' EOS token".into())
        })? as u32;
        let endoftext = self.token_to_id("<|endoftext|>").ok_or_else(|| {
            TokenizerError::GrammarCompile("tokenizer missing '<|endoftext|>' EOS token".into())
        })? as u32;

        let (token_bytes, token_lens) = self.llg_token_table();
        let extra_eos = if endoftext == im_end {
            Vec::new()
        } else {
            vec![endoftext]
        };
        LlgTokenizerHandle::from_token_bytes_with_tokenize_fn(
            &token_lens,
            &token_bytes,
            im_end,
            &extra_eos,
            Arc::clone(&self.inner),
            qwen4_llg_tokenize_fn,
            false,
        )
        .map_err(TokenizerError::GrammarCompile)
    }
}

fn parse_tiktoken_base_entries(text: &str) -> Result<(Vec<Vec<u8>>, [u32; 256]), TokenizerError> {
    let mut entries: Vec<Option<Vec<u8>>> = Vec::with_capacity(NUM_BASE_TOKENS);
    let mut single_byte_ranks: [Option<u32>; 256] = [None; 256];
    let mut count = 0usize;

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_ascii_whitespace();
        let Some(b64_part) = parts.next() else {
            continue;
        };
        let Some(rank_part) = parts.next() else {
            return Err(TokenizerError::Tokenize(format!(
                "malformed tiktoken line {} (expected '<base64> <rank>')",
                line_idx + 1
            )));
        };
        if parts.next().is_some() {
            return Err(TokenizerError::Tokenize(format!(
                "unexpected extra fields on tiktoken line {}",
                line_idx + 1
            )));
        }

        let rank: u32 = rank_part.parse().map_err(|_| {
            TokenizerError::Tokenize(format!(
                "invalid rank '{rank_part}' on tiktoken line {}",
                line_idx + 1
            ))
        })?;
        let raw_bytes = BASE64_STANDARD.decode(b64_part).map_err(|err| {
            TokenizerError::Tokenize(format!(
                "invalid base64 on tiktoken line {}: {err}",
                line_idx + 1
            ))
        })?;
        if raw_bytes.is_empty() {
            return Err(TokenizerError::Tokenize(format!(
                "empty decoded token on tiktoken line {}",
                line_idx + 1
            )));
        }

        let idx = rank as usize;
        if idx >= entries.len() {
            entries.resize_with(idx + 1, || None);
        }
        if entries[idx].is_some() {
            return Err(TokenizerError::Tokenize(format!(
                "duplicate rank {rank} in tiktoken.model"
            )));
        }
        if raw_bytes.len() == 1 {
            single_byte_ranks[raw_bytes[0] as usize] = Some(rank);
        }
        entries[idx] = Some(raw_bytes);
        count += 1;
    }

    if count == 0 {
        return Err(TokenizerError::Tokenize(
            "tiktoken.model contains no entries".into(),
        ));
    }
    if count != entries.len() {
        return Err(TokenizerError::Tokenize(
            "tiktoken.model base ranks must be contiguous starting at 0".into(),
        ));
    }

    let mut dense = Vec::with_capacity(count);
    for (idx, slot) in entries.into_iter().enumerate() {
        let bytes = slot.ok_or_else(|| {
            TokenizerError::Tokenize(format!("missing base rank {idx} in tiktoken.model"))
        })?;
        dense.push(bytes);
    }

    let mut resolved_single = [0u32; 256];
    for (b, slot) in single_byte_ranks.into_iter().enumerate() {
        resolved_single[b] = slot.ok_or_else(|| {
            TokenizerError::Tokenize(format!(
                "tiktoken.model missing single-byte token 0x{b:02X}"
            ))
        })?;
    }

    Ok((dense, resolved_single))
}

fn parse_added_tokens_from_json(
    json_bytes: &[u8],
) -> Result<Option<Vec<(u32, String)>>, TokenizerError> {
    let doc: serde_json::Value = serde_json::from_slice(json_bytes).map_err(|err| {
        TokenizerError::Tokenize(format!("invalid Qwen4 tokenizer metadata JSON: {err}"))
    })?;
    let Some(obj) = doc.as_object() else {
        return Err(TokenizerError::Tokenize(
            "Qwen4 tokenizer metadata JSON root must be an object".into(),
        ));
    };

    let decoder_val = obj.get("added_tokens_decoder").or_else(|| {
        obj.get("tokenizer_config")
            .and_then(serde_json::Value::as_object)
            .and_then(|tc| tc.get("added_tokens_decoder"))
    });

    let Some(decoder_val) = decoder_val else {
        return Ok(None);
    };
    if decoder_val.is_null() {
        return Ok(None);
    }
    let decoder = decoder_val.as_object().ok_or_else(|| {
        TokenizerError::Tokenize("'added_tokens_decoder' must be a JSON object".into())
    })?;

    let mut out = Vec::with_capacity(decoder.len());
    for (id_str, item) in decoder {
        let id: u32 = id_str.parse().map_err(|_| {
            TokenizerError::Tokenize(format!(
                "invalid token id '{id_str}' in added_tokens_decoder"
            ))
        })?;
        let content = item
            .as_object()
            .and_then(|m| m.get("content"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                TokenizerError::Tokenize(format!(
                    "added_tokens_decoder[{id_str}] missing string 'content'"
                ))
            })?;
        out.push((id, content.to_owned()));
    }
    out.sort_unstable_by_key(|&(id, _)| id);
    Ok(Some(out))
}
