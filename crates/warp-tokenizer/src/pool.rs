use std::sync::Arc;

use rayon::{ThreadPool, ThreadPoolBuilder};
use tokio::sync::{Semaphore, oneshot};

use crate::error::TokenizerError;

pub const DEFAULT_INLINE_THRESHOLD_BYTES: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenizerPoolConfig {
    pub num_threads: usize,
    pub max_queued: usize,
    pub inline_threshold_bytes: usize,
}

impl Default for TokenizerPoolConfig {
    fn default() -> Self {
        let cores = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(2);
        let num_threads = (cores / 4).clamp(2, 4);
        Self {
            num_threads,
            max_queued: num_threads * 4,
            inline_threshold_bytes: DEFAULT_INLINE_THRESHOLD_BYTES,
        }
    }
}

pub struct TokenizerPool {
    pool: ThreadPool,
    semaphore: Arc<Semaphore>,
    num_threads: usize,
    max_queued: usize,
    inline_threshold_bytes: usize,
}

impl TokenizerPool {
    pub fn new(config: TokenizerPoolConfig) -> Result<Self, TokenizerError> {
        let num_threads = config.num_threads.max(1);
        let max_queued = config.max_queued.max(num_threads);

        let pool = ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(|idx| format!("warp-tok-{idx}"))
            .build()
            .map_err(|err| {
                TokenizerError::Tokenize(format!("failed to build tokenizer thread pool: {err}"))
            })?;

        Ok(Self {
            pool,
            semaphore: Arc::new(Semaphore::new(max_queued)),
            num_threads,
            max_queued,
            inline_threshold_bytes: config.inline_threshold_bytes,
        })
    }

    pub fn with_defaults() -> Result<Self, TokenizerError> {
        Self::new(TokenizerPoolConfig::default())
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn max_queued(&self) -> usize {
        self.max_queued
    }

    pub fn inline_threshold_bytes(&self) -> usize {
        self.inline_threshold_bytes
    }

    pub fn close(&self) {
        self.semaphore.close();
    }

    pub async fn run<T, F>(
        &self,
        approx_bytes: usize,
        force_pool: bool,
        f: F,
    ) -> Result<T, TokenizerError>
    where
        T: Send + 'static,
        F: FnOnce(&dyn Fn() -> bool) -> Result<T, TokenizerError> + Send + 'static,
    {
        if self.semaphore.is_closed() {
            return Err(TokenizerError::PoolClosed);
        }

        if !force_pool && approx_bytes <= self.inline_threshold_bytes {
            let never_cancelled = || false;
            return f(&never_cancelled);
        }

        let permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| TokenizerError::PoolClosed)?;

        let (tx, rx) = oneshot::channel();
        self.pool.spawn(move || {
            let _permit = permit;
            if tx.is_closed() {
                return;
            }
            let result = {
                let is_cancelled = || tx.is_closed();
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&is_cancelled))) {
                    Ok(res) => res,
                    Err(_) => Err(TokenizerError::Tokenize(
                        "tokenizer worker panicked".to_owned(),
                    )),
                }
            };
            let _ = tx.send(result);
        });

        rx.await.map_err(|_| TokenizerError::Cancelled)?
    }
}
