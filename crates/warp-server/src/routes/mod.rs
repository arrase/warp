use std::sync::Arc;
use std::time::Instant;

use tokio::sync::OwnedSemaphorePermit;

use crate::state::{AppState, CancelHandle};

pub mod chat;
pub mod classify;
pub mod embeddings;
pub mod ops;
pub mod rerank;

pub(crate) struct ActiveRequestGuard {
    state: Arc<AppState>,
    permit: Option<OwnedSemaphorePermit>,
    request_start: Instant,
    recorded: bool,
}

impl ActiveRequestGuard {
    pub(crate) fn new(
        state: Arc<AppState>,
        permit: Option<OwnedSemaphorePermit>,
        request_start: Instant,
    ) -> Self {
        state.metrics.inc_active_requests();
        Self {
            state,
            permit,
            request_start,
            recorded: false,
        }
    }

    pub(crate) fn finish(mut self) {
        self.state
            .metrics
            .record_e2e(self.request_start.elapsed().as_secs_f64());
        self.recorded = true;
        self.state.metrics.dec_active_requests();
        let _ = self.permit.take();
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        if !self.recorded {
            self.recorded = true;
            self.state.metrics.dec_active_requests();
            let _ = self.permit.take();
        }
    }
}

pub(crate) struct StreamBatchGuard {
    state: Arc<AppState>,
    request_id: u64,
    cancel_handle: Option<CancelHandle>,
    embed_pipeline: bool,
    finished: bool,
}

impl StreamBatchGuard {
    pub(crate) fn new(
        state: Arc<AppState>,
        request_id: u64,
        cancel_handle: CancelHandle,
        embed_pipeline: bool,
    ) -> Self {
        Self {
            state,
            request_id,
            cancel_handle: Some(cancel_handle),
            embed_pipeline,
            finished: false,
        }
    }

    fn unregister(&self) {
        if self.embed_pipeline {
            self.state.backend.unregister_embed_stream(self.request_id);
        } else {
            self.state.backend.unregister_stream(self.request_id);
        }
    }

    pub(crate) fn mark_finished(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        if let Some(handle) = self.cancel_handle.as_mut() {
            handle.disarm();
        }
        let _ = self.cancel_handle.take();
        self.unregister();
    }
}

impl Drop for StreamBatchGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            drop(self.cancel_handle.take());
            self.unregister();
        }
    }
}
