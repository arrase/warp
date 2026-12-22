use warp_tokenizer::{DEFAULT_INLINE_THRESHOLD_BYTES, TokenizerPoolConfig};

pub const DEFAULT_MAX_CONCURRENCY: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServerRuntimeConfig {
    pub rayon_threads: usize,
    pub inline_threshold_bytes: usize,
    pub max_concurrency: usize,
}

impl Default for ServerRuntimeConfig {
    fn default() -> Self {
        let pool_defaults = TokenizerPoolConfig::default();
        Self {
            rayon_threads: pool_defaults.num_threads,
            inline_threshold_bytes: DEFAULT_INLINE_THRESHOLD_BYTES,
            max_concurrency: DEFAULT_MAX_CONCURRENCY,
        }
    }
}

impl ServerRuntimeConfig {
    #[must_use]
    pub fn tokenizer_pool_config(&self) -> TokenizerPoolConfig {
        let num_threads = self.rayon_threads.max(1);
        let max_queued = (num_threads * 4).max(self.max_concurrency.max(1));
        TokenizerPoolConfig {
            num_threads,
            max_queued,
            inline_threshold_bytes: self.inline_threshold_bytes,
        }
    }
}
