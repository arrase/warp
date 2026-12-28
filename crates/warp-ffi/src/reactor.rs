use std::collections::HashMap;
use std::io;
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use tokio::io::Interest;
use tokio::io::unix::AsyncFd;
use tokio::sync::{Notify, mpsc};

use crate::engine::{OutputSlabGuard, WarpEngine, WarpPipeline};
use crate::error::WarpError;
use crate::sys;

const DRAIN_BATCH_CAPACITY: usize = 256;

pub struct EventItem {
    pub event: sys::warp_event_t,
    pub slab: Option<OutputSlabGuard>,
}

// SAFETY: `warp_event_t::output_slab_data` points into the read-only slab exclusively owned
// by `self.slab`, which travels alongside `self.event` and releases the slab on `Drop`.
unsafe impl Send for EventItem {}

type SubscriberMap = Arc<Mutex<HashMap<u64, mpsc::UnboundedSender<EventItem>>>>;

struct ReactorTask {
    shutdown_flag: Arc<AtomicBool>,
    shutdown_notify: Arc<Notify>,
    handle: tokio::task::JoinHandle<()>,
}

pub struct EventReactor {
    pipeline: WarpPipeline,
    subscribers: SubscriberMap,
    task: Mutex<Option<ReactorTask>>,
}

impl EventReactor {
    pub fn start(engine: Arc<WarpEngine>, pipeline: WarpPipeline) -> Result<Self, WarpError> {
        let claim = PendingClaim::acquire(engine, pipeline)?;
        let raw_fd = claim.engine().event_fd(pipeline)?;
        let dup_fd = dup_cloexec(raw_fd)?;
        let subscribers: SubscriberMap = Arc::new(Mutex::new(HashMap::new()));
        let task = start_async_fd(claim, dup_fd, Arc::clone(&subscribers))?;

        Ok(Self {
            pipeline,
            subscribers,
            task: Mutex::new(Some(task)),
        })
    }

    pub fn pipeline(&self) -> WarpPipeline {
        self.pipeline
    }

    pub fn register(&self, request_id: u64) -> mpsc::UnboundedReceiver<EventItem> {
        let (tx, rx) = mpsc::unbounded_channel();
        let mut map = self.subscribers.lock().expect("reactor registry poisoned");
        map.insert(request_id, tx);
        rx
    }

    pub fn unregister(&self, request_id: u64) {
        let mut map = self.subscribers.lock().expect("reactor registry poisoned");
        map.remove(&request_id);
    }

    pub fn active_subscribers(&self) -> usize {
        self.subscribers
            .lock()
            .expect("reactor registry poisoned")
            .len()
    }

    pub async fn shutdown(&self) {
        let task = self.task.lock().expect("reactor task lock poisoned").take();
        if let Some(task) = task {
            task.shutdown_flag.store(true, Ordering::Release);
            task.shutdown_notify.notify_one();
            let _ = task.handle.await;
        }
        self.subscribers
            .lock()
            .expect("reactor registry poisoned")
            .clear();
    }

    pub fn shutdown_blocking(&self) {
        let task = self.task.lock().expect("reactor task lock poisoned").take();
        if let Some(task) = task {
            task.shutdown_flag.store(true, Ordering::Release);
            task.shutdown_notify.notify_one();
            task.handle.abort();
        }
        self.subscribers
            .lock()
            .expect("reactor registry poisoned")
            .clear();
    }
}

impl Drop for EventReactor {
    fn drop(&mut self) {
        self.shutdown_blocking();
    }
}

fn dup_cloexec(raw_fd: i32) -> Result<OwnedFd, WarpError> {
    // SAFETY: `raw_fd` is a valid open file descriptor borrowed from `WarpEngine`.
    let fd = unsafe { libc::fcntl(raw_fd, libc::F_DUPFD_CLOEXEC, 0) };
    if fd < 0 {
        return Err(WarpError::with_detail(
            sys::WARP_ERR_IO,
            format!(
                "fcntl(F_DUPFD_CLOEXEC) failed: {}",
                io::Error::last_os_error()
            ),
        ));
    }
    // SAFETY: `fd` is a newly created descriptor exclusively owned by this `OwnedFd`.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

fn dispatch_batch(
    engine: &Arc<WarpEngine>,
    subscribers: &SubscriberMap,
    events: &[sys::warp_event_t],
) {
    if events.is_empty() {
        return;
    }
    let mut map = subscribers.lock().expect("reactor registry poisoned");
    for &event in events {
        // SAFETY: `event` came directly from `warp_drain_events` on `engine` and ownership of its
        // slab handle is transferred into `OutputSlabGuard` exactly once here.
        let slab = unsafe { OutputSlabGuard::from_event(Arc::clone(engine), &event) };
        let item = EventItem { event, slab };
        let req_id = event.request_id;
        let is_finished = (event.flags & sys::WARP_EVENT_FLAG_FINISHED) != 0;

        if let Some(tx) = map.get(&req_id)
            && (tx.send(item).is_err() || is_finished)
        {
            map.remove(&req_id);
        }
        // If no subscriber exists, `item` drops here and releases its `OutputSlabGuard`.
    }
}

/// Drains `warp_drain_events` until `out_count == 0`, which arms C++'s Dekker `consumer_armed_`
/// after clearing any stale eventfd counter internally.
///
/// # Safety
/// Caller must hold the exclusive SPSC consumer claim for `pipeline` on `engine`.
unsafe fn drain_until_empty(
    engine: &Arc<WarpEngine>,
    pipeline: WarpPipeline,
    subscribers: &SubscriberMap,
    batch: &mut [sys::warp_event_t],
) -> Result<(), WarpError> {
    loop {
        // SAFETY: Caller holds the exclusive consumer claim for `pipeline`.
        let count = unsafe { engine.drain_events(pipeline, batch) }?;
        if count == 0 {
            return Ok(());
        }
        dispatch_batch(engine, subscribers, &batch[..count]);
    }
}

struct EventBatch(Vec<sys::warp_event_t>);

// SAFETY: `EventBatch` is a scratch buffer reused across drains; every drained event is wrapped
// in `EventItem` + `OutputSlabGuard` immediately, so no live raw pointers are carried across awaits.
unsafe impl Send for EventBatch {}

impl EventBatch {
    fn new() -> Self {
        Self(vec![sys::warp_event_t::default(); DRAIN_BATCH_CAPACITY])
    }

    fn as_mut_slice(&mut self) -> &mut [sys::warp_event_t] {
        &mut self.0
    }
}

struct PendingClaim {
    engine: Option<Arc<WarpEngine>>,
    pipeline: WarpPipeline,
}

impl PendingClaim {
    fn acquire(engine: Arc<WarpEngine>, pipeline: WarpPipeline) -> Result<Self, WarpError> {
        if !engine.try_claim_consumer(pipeline) {
            return Err(WarpError::from_status(sys::WARP_ERR_BUSY));
        }
        Ok(Self {
            engine: Some(engine),
            pipeline,
        })
    }

    fn engine(&self) -> &Arc<WarpEngine> {
        self.engine
            .as_ref()
            .expect("PendingClaim already transferred")
    }

    fn into_parts(mut self) -> (Arc<WarpEngine>, WarpPipeline) {
        let engine = self
            .engine
            .take()
            .expect("PendingClaim already transferred");
        (engine, self.pipeline)
    }
}

impl Drop for PendingClaim {
    fn drop(&mut self) {
        if let Some(engine) = self.engine.take() {
            engine.release_consumer(self.pipeline);
        }
    }
}

struct AsyncFdState {
    // Field order is load-bearing: `async_fd` (and its dup'd fd) must drop before `engine`.
    async_fd: AsyncFd<OwnedFd>,
    engine: Arc<WarpEngine>,
    pipeline: WarpPipeline,
}

impl Drop for AsyncFdState {
    fn drop(&mut self) {
        self.engine.release_consumer(self.pipeline);
    }
}

fn start_async_fd(
    claim: PendingClaim,
    dup_fd: OwnedFd,
    subscribers: SubscriberMap,
) -> Result<ReactorTask, WarpError> {
    // SAFETY: `dup_fd` is a valid, exclusively owned `OwnedFd` created via `F_DUPFD_CLOEXEC`,
    // so its raw fd remains open and refers to the same eventfd for the entire lifetime of `AsyncFd`.
    let async_fd =
        unsafe { AsyncFd::register_with_interest(dup_fd, Interest::READABLE) }.map_err(|err| {
            WarpError::with_detail(
                sys::WARP_ERR_IO,
                format!("AsyncFd::register_with_interest failed: {err}"),
            )
        })?;

    let (engine, pipeline) = claim.into_parts();
    let state = AsyncFdState {
        async_fd,
        engine,
        pipeline,
    };
    let mut batch = EventBatch::new();
    // Mandatory initial drain-to-empty BEFORE the first `readable().await` to arm Dekker.
    // SAFETY: `state` owns the exclusive consumer claim for `pipeline`.
    unsafe { drain_until_empty(&state.engine, pipeline, &subscribers, batch.as_mut_slice()) }?;

    let shutdown_flag = Arc::new(AtomicBool::new(false));
    let shutdown_notify = Arc::new(Notify::new());
    let flag_task = Arc::clone(&shutdown_flag);
    let notify_task = Arc::clone(&shutdown_notify);

    let handle = tokio::spawn(async move {
        let state = state;
        loop {
            if flag_task.load(Ordering::Acquire) {
                break;
            }
            let ready = tokio::select! {
                biased;
                () = notify_task.notified() => break,
                res = state.async_fd.readable() => res,
            };
            let mut guard = match ready {
                Ok(guard) => guard,
                Err(_) => break,
            };

            let outcome = guard.try_io(|_| {
                loop {
                    // SAFETY: `state` owns the exclusive consumer claim for `pipeline`.
                    let Ok(count) =
                        (unsafe { state.engine.drain_events(pipeline, batch.as_mut_slice()) })
                    else {
                        return Ok(false);
                    };
                    if count == 0 {
                        // C++ already drained the eventfd and armed Dekker; clear Tokio readiness.
                        return Err(io::Error::from(io::ErrorKind::WouldBlock));
                    }
                    dispatch_batch(&state.engine, &subscribers, &batch.as_mut_slice()[..count]);
                    if flag_task.load(Ordering::Acquire) {
                        return Ok(false);
                    }
                }
            });

            match outcome {
                Ok(Ok(true)) | Err(_) => {}
                Ok(Ok(false)) | Ok(Err(_)) => break,
            }
        }
    });

    Ok(ReactorTask {
        shutdown_flag,
        shutdown_notify,
        handle,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_eventfd() -> OwnedFd {
        // SAFETY: Standard Linux `eventfd(2)` call with non-blocking and close-on-exec flags.
        let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        assert!(fd >= 0, "eventfd() failed: {}", io::Error::last_os_error());
        // SAFETY: `fd` is newly created and exclusively owned by this `OwnedFd`.
        unsafe { OwnedFd::from_raw_fd(fd) }
    }

    #[test]
    fn start_returns_busy_when_pipeline_consumer_already_claimed() {
        let engine = WarpEngine::new_dangling_for_test(0x4000);
        assert!(engine.try_claim_consumer(WarpPipeline::A));

        let err = EventReactor::start(Arc::clone(&engine), WarpPipeline::A)
            .err()
            .expect("second consumer on same pipeline must fail with WARP_ERR_BUSY");
        assert_eq!(err.status(), sys::WARP_ERR_BUSY);

        // Existing claim remains held until explicitly released.
        assert!(!engine.try_claim_consumer(WarpPipeline::A));
        engine.release_consumer(WarpPipeline::A);
    }

    #[test]
    fn pending_claim_releases_consumer_on_drop() {
        let engine = WarpEngine::new_dangling_for_test(0x5000);

        {
            let _claim = PendingClaim::acquire(Arc::clone(&engine), WarpPipeline::A)
                .expect("initial claim succeeds");
            assert!(!engine.try_claim_consumer(WarpPipeline::A));
        }
        // Dropping PendingClaim simulates an early error path before spawn.
        assert!(engine.try_claim_consumer(WarpPipeline::A));
        engine.release_consumer(WarpPipeline::A);
    }

    #[tokio::test]
    async fn async_fd_state_releases_consumer_on_drop() {
        let engine = WarpEngine::new_dangling_for_test(0x6000);
        let claim =
            PendingClaim::acquire(Arc::clone(&engine), WarpPipeline::A).expect("claim A succeeds");
        let (eng, pipeline) = claim.into_parts();
        let fd = create_test_eventfd();
        // SAFETY: `fd` is a newly created valid `OwnedFd`.
        let async_fd = unsafe { AsyncFd::register_with_interest(fd, Interest::READABLE) }
            .expect("AsyncFd registration");
        {
            let _state = AsyncFdState {
                async_fd,
                engine: eng,
                pipeline,
            };
            assert!(!engine.try_claim_consumer(WarpPipeline::A));
        }
        assert!(engine.try_claim_consumer(WarpPipeline::A));
        engine.release_consumer(WarpPipeline::A);
    }

    #[tokio::test]
    async fn shutdown_clears_subscribers_and_closes_receivers() {
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let shutdown_notify = Arc::new(Notify::new());
        let notify_task = Arc::clone(&shutdown_notify);
        let handle = tokio::spawn(async move {
            notify_task.notified().await;
        });
        let reactor = EventReactor {
            pipeline: WarpPipeline::B,
            subscribers: Arc::new(Mutex::new(HashMap::new())),
            task: Mutex::new(Some(ReactorTask {
                shutdown_flag,
                shutdown_notify,
                handle,
            })),
        };

        let mut rx = reactor.register(77);
        assert_eq!(reactor.active_subscribers(), 1);
        reactor.shutdown().await;
        assert_eq!(reactor.active_subscribers(), 0);
        assert!(
            rx.recv().await.is_none(),
            "shutdown must drop registered senders so waiters terminate cleanly"
        );

        let mut rx_blocking = reactor.register(78);
        assert_eq!(reactor.active_subscribers(), 1);
        reactor.shutdown_blocking();
        assert_eq!(reactor.active_subscribers(), 0);
        assert!(rx_blocking.recv().await.is_none());
    }
}
