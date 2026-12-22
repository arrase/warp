/// Incremental UTF-8 decoder for BPE byte-fallback token streams.
///
/// Emits all complete valid UTF-8 codepoints immediately, buffers up to 3 trailing
/// incomplete lead/continuation bytes across token boundaries, and replaces ill-formed
/// maximal subparts with `U+FFFD` immediately without stalling.
#[derive(Debug, Default, Clone)]
pub struct Utf8StreamDecoder {
    pending: [u8; 4],
    len: usize,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn push_bytes(&mut self, mut bytes: &[u8], out: &mut String) {
        while self.len > 0 && !bytes.is_empty() {
            let old_len = self.len;
            let take = (4 - old_len).min(bytes.len());
            let total = old_len + take;
            let mut buf = [0u8; 4];
            buf[..old_len].copy_from_slice(&self.pending[..old_len]);
            buf[old_len..total].copy_from_slice(&bytes[..take]);

            match std::str::from_utf8(&buf[..total]) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.len = 0;
                    bytes = &bytes[take..];
                }
                Err(err) if err.valid_up_to() > 0 => {
                    let valid_up_to = err.valid_up_to();
                    if let Ok(valid) = std::str::from_utf8(&buf[..valid_up_to]) {
                        out.push_str(valid);
                    }
                    self.len = 0;
                    bytes = &bytes[valid_up_to - old_len..];
                }
                Err(err) => match err.error_len() {
                    Some(bad_len) => {
                        out.push('\u{FFFD}');
                        if bad_len < old_len {
                            let rem = old_len - bad_len;
                            self.pending[..rem].copy_from_slice(&buf[bad_len..old_len]);
                            self.len = rem;
                        } else {
                            self.len = 0;
                            bytes = &bytes[bad_len - old_len..];
                        }
                    }
                    None => {
                        self.pending[..total].copy_from_slice(&buf[..total]);
                        self.len = total;
                        return;
                    }
                },
            }
        }

        while !bytes.is_empty() {
            match std::str::from_utf8(bytes) {
                Ok(valid) => {
                    out.push_str(valid);
                    return;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0
                        && let Ok(valid) = std::str::from_utf8(&bytes[..valid_up_to])
                    {
                        out.push_str(valid);
                    }
                    bytes = &bytes[valid_up_to..];
                    match err.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            bytes = &bytes[bad_len..];
                        }
                        None => {
                            let rem = bytes.len();
                            self.pending[..rem].copy_from_slice(bytes);
                            self.len = rem;
                            return;
                        }
                    }
                }
            }
        }
    }

    pub fn finish(&mut self, out: &mut String) {
        if self.len > 0 {
            out.push('\u{FFFD}');
            self.len = 0;
        }
    }
}
