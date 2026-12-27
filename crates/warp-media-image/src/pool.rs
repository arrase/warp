use std::sync::Arc;

use rayon::{ThreadPool, ThreadPoolBuilder};
use tokio::sync::{Semaphore, oneshot};

use crate::{ImageDspError, ImageProfile, ProcessedImage, preprocess_image_to_vec};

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
    pub fn new(config: MediaPoolConfig) -> Result<Self, ImageDspError> {
        let num_threads = config.num_threads.max(1);
        let max_queued = config.max_queued.max(num_threads);

        let pool = ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(|idx| format!("warp-media-{idx}"))
            .build()
            .map_err(|err| {
                ImageDspError::Internal(format!("failed to build media thread pool: {err}"))
            })?;

        Ok(Self {
            pool,
            semaphore: Arc::new(Semaphore::new(max_queued)),
            num_threads,
            max_queued,
        })
    }

    pub fn with_defaults() -> Result<Self, ImageDspError> {
        Self::new(MediaPoolConfig::default())
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn max_queued(&self) -> usize {
        self.max_queued
    }

    pub fn close(&self) {
        self.semaphore.close();
    }

    pub async fn run<T, F>(&self, f: F) -> Result<T, ImageDspError>
    where
        T: Send + 'static,
        F: FnOnce(&dyn Fn() -> bool) -> Result<T, ImageDspError> + Send + 'static,
    {
        if self.semaphore.is_closed() {
            return Err(ImageDspError::PoolClosed);
        }

        let permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| ImageDspError::PoolClosed)?;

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
                    Err(_) => Err(ImageDspError::Internal("media worker panicked".to_owned())),
                }
            };
            let _ = tx.send(result);
        });

        rx.await.map_err(|_| ImageDspError::Cancelled)?
    }

    pub async fn preprocess_to_vec(
        &self,
        bytes: Vec<u8>,
        profile: ImageProfile,
    ) -> Result<ProcessedImage, ImageDspError> {
        self.run(move |is_cancelled| {
            if is_cancelled() {
                return Err(ImageDspError::Cancelled);
            }
            preprocess_image_to_vec(&bytes, &profile)
        })
        .await
    }
}
