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

fn drain_until_empty_with(
    engine: &Arc<WarpEngine>,
    subscribers: &SubscriberMap,
    batch: &mut [sys::warp_event_t],
    mut drain_once: impl FnMut(&mut [sys::warp_event_t]) -> Result<usize, WarpError>,
) -> Result<(), WarpError> {
    loop {
        let count = drain_once(batch)?;
        if count == 0 {
            return Ok(());
        }
        dispatch_batch(engine, subscribers, &batch[..count]);
    }
}

fn drain_ready_batches(
    engine: &Arc<WarpEngine>,
    subscribers: &SubscriberMap,
    batch: &mut [sys::warp_event_t],
    shutdown_flag: &AtomicBool,
    mut drain_once: impl FnMut(&mut [sys::warp_event_t]) -> Result<usize, WarpError>,
) -> io::Result<bool> {
    loop {
        let Ok(count) = drain_once(batch) else {
            return Ok(false);
        };
        if count == 0 {
            // C++ already drained the eventfd and armed Dekker; clear Tokio readiness.
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        dispatch_batch(engine, subscribers, &batch[..count]);
        if shutdown_flag.load(Ordering::Acquire) {
            return Ok(false);
        }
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
    drain_until_empty_with(engine, subscribers, batch, |buf| {
        // SAFETY: Caller holds the exclusive consumer claim for `pipeline`.
        unsafe { engine.drain_events(pipeline, buf) }
    })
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
                drain_ready_batches(
                    &state.engine,
                    &subscribers,
                    batch.as_mut_slice(),
                    &flag_task,
                    |buf| {
                        // SAFETY: `state` owns the exclusive consumer claim for `pipeline`.
                        unsafe { state.engine.drain_events(pipeline, buf) }
                    },
                )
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

    #[tokio::test]
    async fn reactor_pipeline_unregister_and_blocking_shutdown_abort_task() {
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let shutdown_notify = Arc::new(Notify::new());
        let handle = tokio::spawn(std::future::pending::<()>());
        let reactor = EventReactor {
            pipeline: WarpPipeline::A,
            subscribers: Arc::new(Mutex::new(HashMap::new())),
            task: Mutex::new(Some(ReactorTask {
                shutdown_flag: Arc::clone(&shutdown_flag),
                shutdown_notify,
                handle,
            })),
        };

        assert_eq!(reactor.pipeline(), WarpPipeline::A);
        let _rx1 = reactor.register(1);
        let mut rx2 = reactor.register(2);
        assert_eq!(reactor.active_subscribers(), 2);
        reactor.unregister(1);
        assert_eq!(reactor.active_subscribers(), 1);

        reactor.shutdown_blocking();
        assert!(shutdown_flag.load(Ordering::Acquire));
        assert_eq!(reactor.active_subscribers(), 0);
        assert!(rx2.recv().await.is_none());
    }

    #[test]
    fn dup_cloexec_duplicates_with_cloexec_and_rejects_bad_fd() {
        use std::os::fd::AsRawFd;

        let orig = create_test_eventfd();
        let dup = dup_cloexec(orig.as_raw_fd()).expect("dup valid eventfd");
        // SAFETY: `dup` is a valid owned file descriptor.
        let flags = unsafe { libc::fcntl(dup.as_raw_fd(), libc::F_GETFD) };
        assert!(flags >= 0 && (flags & libc::FD_CLOEXEC) != 0);

        let err = dup_cloexec(-1).expect_err("negative fd must fail");
        assert_eq!(err.status(), sys::WARP_ERR_IO);
    }

    #[test]
    fn dispatch_batch_routes_finishes_and_prunes_closed_subscribers() {
        let engine = WarpEngine::new_dangling_for_test(0x7000);
        let subscribers: SubscriberMap = Arc::new(Mutex::new(HashMap::new()));
        let (tx_live, mut rx_live) = mpsc::unbounded_channel();
        let (tx_closed, rx_closed) = mpsc::unbounded_channel();
        drop(rx_closed);
        {
            let mut map = subscribers.lock().unwrap();
            map.insert(10, tx_live);
            map.insert(20, tx_closed);
        }

        // Empty slice is a no-op.
        dispatch_batch(&engine, &subscribers, &[]);
        assert_eq!(subscribers.lock().unwrap().len(), 2);

        let ev_stream = sys::warp_event_t {
            request_id: 10,
            token_id: 42,
            ..Default::default()
        };
        let ev_closed = sys::warp_event_t {
            request_id: 20,
            token_id: 99,
            ..Default::default()
        };
        let ev_unknown = sys::warp_event_t {
            request_id: 999,
            token_id: 7,
            ..Default::default()
        };
        dispatch_batch(&engine, &subscribers, &[ev_stream, ev_closed, ev_unknown]);

        let got = rx_live.try_recv().expect("live subscriber receives event");
        assert_eq!(got.event.token_id, 42);
        assert!(got.slab.is_none());
        // Closed subscriber pruned; live subscriber remains.
        assert_eq!(subscribers.lock().unwrap().len(), 1);

        let ev_finish = sys::warp_event_t {
            request_id: 10,
            token_id: 43,
            flags: sys::WARP_EVENT_FLAG_FINISHED,
            ..Default::default()
        };
        dispatch_batch(&engine, &subscribers, &[ev_finish]);
        assert_eq!(rx_live.try_recv().unwrap().event.token_id, 43);
        assert!(subscribers.lock().unwrap().is_empty());
    }

    #[test]
    fn drain_until_empty_and_ready_batches_drain_all_then_wouldblock() {
        let engine = WarpEngine::new_dangling_for_test(0x8000);
        let subscribers: SubscriberMap = Arc::new(Mutex::new(HashMap::new()));
        let (tx, mut rx) = mpsc::unbounded_channel();
        subscribers.lock().unwrap().insert(5, tx);
        let mut batch = EventBatch::new();
        assert_eq!(batch.as_mut_slice().len(), DRAIN_BATCH_CAPACITY);

        // Multi-batch drain_until_empty_with consumes two batches then stops at 0.
        let mut step = 0usize;
        drain_until_empty_with(&engine, &subscribers, batch.as_mut_slice(), |buf| {
            step += 1;
            match step {
                1 => {
                    buf[0] = sys::warp_event_t {
                        request_id: 5,
                        token_id: 1,
                        ..Default::default()
                    };
                    Ok(1)
                }
                2 => {
                    buf[0] = sys::warp_event_t {
                        request_id: 5,
                        token_id: 2,
                        ..Default::default()
                    };
                    Ok(1)
                }
                _ => Ok(0),
            }
        })
        .expect("drain_until_empty_with succeeds");
        assert_eq!(rx.try_recv().unwrap().event.token_id, 1);
        assert_eq!(rx.try_recv().unwrap().event.token_id, 2);

        // Error propagation in drain_until_empty_with.
        let err = drain_until_empty_with(&engine, &subscribers, batch.as_mut_slice(), |_| {
            Err(WarpError::from_status(sys::WARP_ERR_IO))
        })
        .expect_err("drain error propagates");
        assert_eq!(err.status(), sys::WARP_ERR_IO);

        // drain_ready_batches drains two batches and returns WouldBlock on 0.
        let shutdown_flag = AtomicBool::new(false);
        let mut ready_step = 0usize;
        let res = drain_ready_batches(
            &engine,
            &subscribers,
            batch.as_mut_slice(),
            &shutdown_flag,
            |buf| {
                ready_step += 1;
                if ready_step <= 2 {
                    buf[0] = sys::warp_event_t {
                        request_id: 5,
                        token_id: 10 + ready_step as i32,
                        ..Default::default()
                    };
                    Ok(1)
                } else {
                    Ok(0)
                }
            },
        );
        assert_eq!(res.unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert_eq!(rx.try_recv().unwrap().event.token_id, 11);
        assert_eq!(rx.try_recv().unwrap().event.token_id, 12);

        // Shutdown flag terminates drain_ready_batches after dispatching current batch.
        shutdown_flag.store(true, Ordering::Release);
        let stop_res = drain_ready_batches(
            &engine,
            &subscribers,
            batch.as_mut_slice(),
            &shutdown_flag,
            |buf| {
                buf[0] = sys::warp_event_t {
                    request_id: 5,
                    token_id: 99,
                    flags: sys::WARP_EVENT_FLAG_FINISHED,
                    ..Default::default()
                };
                Ok(1)
            },
        );
        assert!(matches!(stop_res, Ok(false)));
        assert_eq!(rx.try_recv().unwrap().event.token_id, 99);

        // Drain error returns Ok(false) cleanly.
        let err_res = drain_ready_batches(
            &engine,
            &subscribers,
            batch.as_mut_slice(),
            &shutdown_flag,
            |_| Err(WarpError::from_status(sys::WARP_ERR_INTERNAL)),
        );
        assert!(matches!(err_res, Ok(false)));
    }
}
