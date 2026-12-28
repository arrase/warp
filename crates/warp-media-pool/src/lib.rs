#![forbid(unsafe_code)]

pub mod bench;

use std::sync::Arc;

use rayon::{ThreadPool, ThreadPoolBuilder};
use thiserror::Error;
use tokio::sync::{Semaphore, oneshot};

#[derive(Debug, Error)]
pub enum MediaPoolError {
    #[error("media worker pool is closed")]
    PoolClosed,

    #[error("media task was cancelled")]
    Cancelled,

    #[error("media pool error: {0}")]
    Internal(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaPoolConfig {
    pub num_threads: usize,
    pub max_queued: usize,
}

impl Default for MediaPoolConfig {
    fn default() -> Self {
        let cores = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(2);
        let num_threads = (cores / 4).clamp(2, 4);
        Self {
            num_threads,
            max_queued: num_threads * 4,
        }
    }
}

pub struct MediaPool {
    pool: ThreadPool,
    semaphore: Arc<Semaphore>,
    num_threads: usize,
    max_queued: usize,
}

impl MediaPool {
    pub fn new(config: MediaPoolConfig) -> Result<Self, MediaPoolError> {
        let num_threads = config.num_threads.max(1);
        let max_queued = config.max_queued.max(num_threads);

        let pool = ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(|idx| format!("warp-media-{idx}"))
            .build()
            .map_err(|err| {
                MediaPoolError::Internal(format!("failed to build media thread pool: {err}"))
            })?;

        Ok(Self {
            pool,
            semaphore: Arc::new(Semaphore::new(max_queued)),
            num_threads,
            max_queued,
        })
    }

    pub fn with_defaults() -> Result<Self, MediaPoolError> {
        Self::new(MediaPoolConfig::default())
    }

    #[must_use]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    #[must_use]
    pub fn max_queued(&self) -> usize {
        self.max_queued
    }

    pub fn close(&self) {
        self.semaphore.close();
    }

    pub fn install<OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce() -> R + Send,
        R: Send,
    {
        self.pool.install(op)
    }

    pub async fn run<T, E, F>(&self, f: F) -> Result<T, E>
    where
        T: Send + 'static,
        E: From<MediaPoolError> + Send + 'static,
        F: FnOnce(&dyn Fn() -> bool) -> Result<T, E> + Send + 'static,
    {
        if self.semaphore.is_closed() {
            return Err(MediaPoolError::PoolClosed.into());
        }

        let permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| MediaPoolError::PoolClosed)?;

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
                    Err(_) => {
                        Err(MediaPoolError::Internal("media worker panicked".to_owned()).into())
                    }
                }
            };
            let _ = tx.send(result);
        });

        rx.await.map_err(|_| MediaPoolError::Cancelled)?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn media_pool_runs_on_dedicated_threads_and_handles_close_and_panic() {
        let pool = MediaPool::new(MediaPoolConfig {
            num_threads: 2,
            max_queued: 4,
        })
        .unwrap();
        assert_eq!(pool.num_threads(), 2);
        assert_eq!(pool.max_queued(), 4);

        let thread_name: String = pool
            .run::<_, MediaPoolError, _>(|_| {
                Ok(std::thread::current().name().unwrap_or("").to_owned())
            })
            .await
            .unwrap();
        assert!(
            thread_name.starts_with("warp-media-"),
            "expected warp-media-* worker thread, got '{thread_name}'"
        );

        let installed = pool.install(|| std::thread::current().name().unwrap_or("").to_owned());
        assert!(installed.starts_with("warp-media-"));

        pool.close();
        let closed_err = pool
            .run::<(), MediaPoolError, _>(|_| Ok(()))
            .await
            .unwrap_err();
        assert!(matches!(closed_err, MediaPoolError::PoolClosed));

        let default_pool = MediaPool::with_defaults().unwrap();
        assert!(default_pool.num_threads() >= 1);
        let panic_err = default_pool
            .run::<(), MediaPoolError, _>(|_| panic!("intentional worker panic"))
            .await
            .unwrap_err();
        assert!(matches!(panic_err, MediaPoolError::Internal(_)));
    }
}
