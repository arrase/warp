//! Standalone linear `O(N)` Qwen3.5 pre-tokenizer (`NFC` normalization + exact regex split).
//!
//! Empirically selected via Phase 12 Gate D (`7.35x–10.34x` faster than lookahead-eliminated
//! `regex-automata` DFA across English prose, code, JSON, CJK/Devanagari/Thai `\p{M}`, and
//! 1 MiB adversarial inputs with 100% bit-exact parity). Reusable directly by both
//! `pplx-decider:4b` (Phase 12) and `qwen4:35b-a3b` (Phase 22).

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

use regex_syntax::hir::{Class, HirKind};
use unicode_normalization_alignments::{IsNormalized, UnicodeNormalization, is_nfc_quick};

/// Step 1 of Qwen3.5 pre-tokenization: Unicode NFC normalization.
///
/// Fast-paths pure ASCII and already-NFC inputs with zero allocations.
pub fn normalize_nfc(input: &str) -> Cow<'_, str> {
    if input.is_ascii() {
        return Cow::Borrowed(input);
    }
    match is_nfc_quick(input.chars()) {
        IsNormalized::Yes => Cow::Borrowed(input),
        IsNormalized::No => {
            let mut out = String::with_capacity(input.len());
            for (ch, _) in input.nfc() {
                out.push(ch);
            }
            Cow::Owned(out)
        }
        IsNormalized::Maybe => {
            let mut out = String::with_capacity(input.len());
            for (ch, _) in input.nfc() {
                out.push(ch);
            }
            if out == input {
                Cow::Borrowed(input)
            } else {
                Cow::Owned(out)
            }
        }
    }
}

const CLS_OTHER: u8 = 0;
const CLS_LETTER: u8 = 1;
const CLS_MARK: u8 = 2;
const CLS_NUMBER: u8 = 3;
const CLS_WS: u8 = 4;
const CLS_NL: u8 = 5;

const ASCII_CLASS: [u8; 128] = {
    let mut table = [CLS_OTHER; 128];
    let mut i = 0usize;
    while i < 128 {
        table[i] = match i as u8 {
            b'A'..=b'Z' | b'a'..=b'z' => CLS_LETTER,
            b'0'..=b'9' => CLS_NUMBER,
            b'\r' | b'\n' => CLS_NL,
            b'\t' | 0x0B | 0x0C | b' ' => CLS_WS,
            _ => CLS_OTHER,
        };
        i += 1;
    }
    table
};

/// Compact 2-level O(1) lookup table for all Unicode scalar values `0x0000..=0x10FFFF`.
/// Built once from `regex-syntax`'s Unicode 16.0.0 tables so `\p{L}`, `\p{M}`, `\p{N}`,
/// and `\s` are bit-identical to HF `tokenizers` (`fancy-regex`) across all 1,114,112 scalars.
struct UnicodeClassTable {
    index: Box<[u16; 4352]>,
    leaves: Box<[[u8; 256]]>,
}

impl UnicodeClassTable {
    fn build() -> Self {
        let mut flat = vec![CLS_OTHER; 0x11_0000];
        let mut fill = |pattern: &str, tag: u8| {
            let hir = regex_syntax::parse(pattern).expect("valid Unicode class pattern");
            let HirKind::Class(Class::Unicode(class)) = hir.into_kind() else {
                panic!("expected Unicode class for {pattern}");
            };
            for range in class.iter() {
                flat[(range.start() as usize)..=(range.end() as usize)].fill(tag);
            }
        };
        fill(r"\p{L}", CLS_LETTER);
        fill(r"\p{M}", CLS_MARK);
        fill(r"\p{N}", CLS_NUMBER);
        fill(r"\s", CLS_WS);
        flat[b'\r' as usize] = CLS_NL;
        flat[b'\n' as usize] = CLS_NL;

        let mut dedup: HashMap<[u8; 256], u16> = HashMap::new();
        let mut leaves: Vec<[u8; 256]> = Vec::new();
        let mut index = Box::new([0u16; 4352]);
        for (page_idx, chunk) in flat.chunks_exact(256).enumerate() {
            let page: [u8; 256] = chunk.try_into().expect("256-byte page");
            let leaf_id = *dedup.entry(page).or_insert_with(|| {
                let id = u16::try_from(leaves.len()).expect("distinct Unicode pages fit in u16");
                leaves.push(page);
                id
            });
            index[page_idx] = leaf_id;
        }
        Self {
            index,
            leaves: leaves.into_boxed_slice(),
        }
    }

    #[inline(always)]
    fn classify(&self, cp: u32) -> u8 {
        let page = self.index[(cp >> 8) as usize] as usize;
        self.leaves[page][(cp & 0xFF) as usize]
    }
}

static UNICODE_TABLE: OnceLock<UnicodeClassTable> = OnceLock::new();

#[inline(always)]
fn unicode_table() -> &'static UnicodeClassTable {
    UNICODE_TABLE.get_or_init(UnicodeClassTable::build)
}

#[inline(always)]
fn decode_non_ascii(bytes: &[u8], pos: usize) -> (u32, usize) {
    let b0 = bytes[pos];
    if b0 < 0xE0 {
        let cp = ((u32::from(b0 & 0x1F)) << 6) | u32::from(bytes[pos + 1] & 0x3F);
        (cp, pos + 2)
    } else if b0 < 0xF0 {
        let cp = ((u32::from(b0 & 0x0F)) << 12)
            | ((u32::from(bytes[pos + 1] & 0x3F)) << 6)
            | u32::from(bytes[pos + 2] & 0x3F);
        (cp, pos + 3)
    } else {
        let cp = ((u32::from(b0 & 0x07)) << 18)
            | ((u32::from(bytes[pos + 1] & 0x3F)) << 12)
            | ((u32::from(bytes[pos + 2] & 0x3F)) << 6)
            | u32::from(bytes[pos + 3] & 0x3F);
        (cp, pos + 4)
    }
}

#[inline(always)]
fn classify_at(bytes: &[u8], pos: usize, table: &UnicodeClassTable) -> (u8, usize) {
    let b = bytes[pos];
    if b < 0x80 {
        (ASCII_CLASS[b as usize], pos + 1)
    } else {
        let (cp, next) = decode_non_ascii(bytes, pos);
        (table.classify(cp), next)
    }
}

#[inline(always)]
const fn is_letter_or_mark(cls: u8) -> bool {
    cls == CLS_LETTER || cls == CLS_MARK
}

/// Checks Branch 1: `(?i:'s|'t|'re|'ve|'m|'ll|'d)` (including Unicode case-fold U+017F `'ſ'`).
#[inline(always)]
fn match_contraction(bytes: &[u8], start: usize) -> Option<usize> {
    let rem = bytes.len() - start;
    if rem < 2 || bytes[start] != b'\'' {
        return None;
    }
    let b1 = bytes[start + 1];
    match b1 | 0x20 {
        b's' | b't' | b'm' | b'd' if b1.is_ascii_alphabetic() => Some(start + 2),
        b'r' | b'v' if b1.is_ascii_alphabetic() && rem >= 3 => {
            let b2 = bytes[start + 2];
            if b2 == b'e' || b2 == b'E' {
                Some(start + 3)
            } else {
                None
            }
        }
        b'l' if b1.is_ascii_alphabetic() && rem >= 3 => {
            let b2 = bytes[start + 2];
            if b2 == b'l' || b2 == b'L' {
                Some(start + 3)
            } else {
                None
            }
        }
        // Unicode simple case folding: U+017F ('ſ') folds to 's' under `(?i:s)`.
        _ if b1 == 0xC5 && rem >= 3 && bytes[start + 2] == 0xBF => Some(start + 3),
        _ => None,
    }
}

#[inline(always)]
fn consume_letters_and_marks(bytes: &[u8], mut pos: usize, table: &UnicodeClassTable) -> usize {
    let len = bytes.len();
    while pos < len {
        let b = bytes[pos];
        if b < 0x80 {
            if ASCII_CLASS[b as usize] == CLS_LETTER {
                pos += 1;
            } else {
                break;
            }
        } else {
            let (cp, next) = decode_non_ascii(bytes, pos);
            if is_letter_or_mark(table.classify(cp)) {
                pos = next;
            } else {
                break;
            }
        }
    }
    pos
}

#[inline(always)]
fn consume_other_and_newlines(bytes: &[u8], mut pos: usize, table: &UnicodeClassTable) -> usize {
    let len = bytes.len();
    while pos < len {
        let b = bytes[pos];
        if b < 0x80 {
            if ASCII_CLASS[b as usize] == CLS_OTHER {
                pos += 1;
            } else {
                break;
            }
        } else {
            let (cp, next) = decode_non_ascii(bytes, pos);
            if table.classify(cp) == CLS_OTHER {
                pos = next;
            } else {
                break;
            }
        }
    }
    while pos < len && (bytes[pos] == b'\r' || bytes[pos] == b'\n') {
        pos += 1;
    }
    pos
}

#[inline(always)]
fn consume_ws_branches(
    bytes: &[u8],
    start: usize,
    cls0: u8,
    next0: usize,
    table: &UnicodeClassTable,
) -> usize {
    let len = bytes.len();
    let mut pos = next0;
    let mut last_ws_start = start;
    let mut last_nl_end = if cls0 == CLS_NL { next0 } else { 0 };

    while pos < len {
        let b = bytes[pos];
        if b < 0x80 {
            let cls = ASCII_CLASS[b as usize];
            if cls == CLS_WS {
                last_ws_start = pos;
                pos += 1;
            } else if cls == CLS_NL {
                last_ws_start = pos;
                pos += 1;
                last_nl_end = pos;
            } else {
                break;
            }
        } else {
            let (cp, next) = decode_non_ascii(bytes, pos);
            if table.classify(cp) == CLS_WS {
                last_ws_start = pos;
                pos = next;
            } else {
                break;
            }
        }
    }

    if last_nl_end > 0 {
        last_nl_end
    } else if pos == len {
        pos
    } else if last_ws_start > start {
        last_ws_start
    } else {
        pos
    }
}

#[inline]
fn next_piece_end(bytes: &[u8], start: usize, table: &UnicodeClassTable) -> usize {
    if bytes[start] == b'\''
        && let Some(end) = match_contraction(bytes, start)
    {
        return end;
    }

    let len = bytes.len();
    let (cls0, next0) = classify_at(bytes, start, table);

    match cls0 {
        CLS_LETTER | CLS_MARK => consume_letters_and_marks(bytes, next0, table),
        CLS_NUMBER => next0,
        CLS_OTHER => {
            if next0 < len {
                let (cls1, next1) = classify_at(bytes, next0, table);
                if is_letter_or_mark(cls1) {
                    return consume_letters_and_marks(bytes, next1, table);
                }
            }
            consume_other_and_newlines(bytes, next0, table)
        }
        CLS_WS => {
            if next0 < len {
                let (cls1, next1) = classify_at(bytes, next0, table);
                if is_letter_or_mark(cls1) {
                    return consume_letters_and_marks(bytes, next1, table);
                }
                if bytes[start] == b' ' && cls1 == CLS_OTHER {
                    return consume_other_and_newlines(bytes, next1, table);
                }
            }
            consume_ws_branches(bytes, start, cls0, next0, table)
        }
        _ => consume_ws_branches(bytes, start, cls0, next0, table),
    }
}

/// Zero-allocation linear `O(N)` iterator yielding Qwen3.5 pre-tokenization slices.
pub struct SplitQwen35<'a> {
    text: &'a str,
    pos: usize,
    table: &'static UnicodeClassTable,
}

impl<'a> Iterator for SplitQwen35<'a> {
    type Item = &'a str;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let bytes = self.text.as_bytes();
        if self.pos >= bytes.len() {
            return None;
        }
        let start = self.pos;
        let end = next_piece_end(bytes, start, self.table);
        self.pos = end;
        Some(&self.text[start..end])
    }
}

/// Step 2 of Qwen3.5 pre-tokenization: splits an NFC-normalized string according to
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// in strict linear `O(N)` time with zero backtracking and zero heap allocations.
pub fn split_qwen35(text: &str) -> SplitQwen35<'_> {
    SplitQwen35 {
        text,
        pos: 0,
        table: unicode_table(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_nfc_borrows_ascii_and_already_nfc() {
        let ascii = "Hello, Qwen3.5! 12345";
        assert!(matches!(normalize_nfc(ascii), Cow::Borrowed(_)));

        let nfc = "café naïve Å 한글";
        assert!(matches!(normalize_nfc(nfc), Cow::Borrowed(_)));

        let nfd = "cafe\u{0301}";
        let out = normalize_nfc(nfd);
        assert!(matches!(out, Cow::Owned(_)));
        assert_eq!(out.as_ref(), "café");
    }

    #[test]
    fn split_qwen35_core_edge_cases() {
        let pieces: Vec<&str> = split_qwen35("   foo\r\n  \t!123's '\u{017F}").collect();
        assert_eq!(
            pieces,
            vec![
                "  ", " foo", "\r\n", "  ", "\t", "!", "1", "2", "3", "'s", " '", "\u{017F}"
            ]
        );
    }
}
