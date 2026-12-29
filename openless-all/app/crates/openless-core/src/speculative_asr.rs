//! Voxt-inspired speculative ASR for HTTP batch-upload ASR providers (when
//! Stable / record-first mode is NOT enabled):
//!
//! 1. **Incremental speech chunking (`pieces`)**: once a recording exceeds
//!    `PIECES_AFTER_BYTES` (20 s at 16 kHz mono PCM16), quiet pauses are cut
//!    and transcribed in the background while the user keeps speaking, so Stop
//!    only has to transcribe the remaining short tail.
//! 2. **Pause-triggered speculative Final (`pause_final`)**: whenever the user
//!    pauses after speaking for `PAUSE_FINAL_SILENCE_MS` (650 ms), a background
//!    Final runs on the pending un-finalized audio. If the user presses Stop
//!    without speaking again, Stop reuses that in-flight/completed Final; if
//!    the user resumes speaking, it is cancelled immediately.
//!
//! Safety guarantees:
//! - Never silently drops speech: empty ASR results on speech-bearing segments
//!   mark speculative state broken so Stop falls back to full PCM recognition,
//!   and low-energy segments are never skipped by advancing `committed_bytes`.
//! - Never invokes external callbacks (`partials.publish`) or spawns tasks while
//!   holding internal locks.
//! - Cooperative cancellation interrupts in-flight `start()` / `finish()` via
//!   `tokio::select!` and forwards `session.cancel()` to the underlying session.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::{oneshot, Notify};

use crate::asr_echo::{find_quiet_pause_cut, AudioSpeechTracker};
use crate::errors::{BackendError, BackendErrorCode};
use crate::ports::{
    PreparedTranscription, TextStreamChunk, TextStreamSink, TranscriptMetadata, TranscriptOutput,
    TranscriptionSession,
};
use crate::silence_auto_stop::pcm_contains_speech;
use crate::types::NotificationPayload;
use crate::TaskSpawner;

/// 16 kHz mono PCM16 = 32,000 bytes/sec.
const BYTES_PER_SEC: usize = 32_000;
/// Start incremental piece cutting after 20 seconds of buffered audio.
pub(crate) const DEFAULT_PIECES_AFTER_BYTES: usize = 20 * BYTES_PER_SEC;
/// Minimum audio span before cutting an incremental piece (15 seconds).
pub(crate) const DEFAULT_PIECE_MIN_BYTES: usize = 15 * BYTES_PER_SEC;
/// Minimum silence duration after speech before starting a speculative pause Final.
pub(crate) const DEFAULT_PAUSE_FINAL_SILENCE_MS: u64 = 650;
/// Minimum speech audio bytes before starting a speculative pause Final (0.4 s).
pub(crate) const DEFAULT_PAUSE_FINAL_MIN_BYTES: usize = (BYTES_PER_SEC * 4) / 10;
/// Minimum new audio between pause-cut scans (1 second).
const PIECE_SCAN_STEP_BYTES: usize = BYTES_PER_SEC;
/// Hard cap on total live worker tasks (including cancelled ones still unwinding).
const MAX_IN_FLIGHT_WORKERS: usize = 2;

#[derive(Debug, Clone, Copy)]
pub(crate) struct SpeculativeAsrTuning {
    pub pieces_after_bytes: usize,
    pub piece_min_bytes: usize,
    pub pause_final_silence_ms: u64,
    pub pause_final_min_bytes: usize,
    pub piece_scan_step_bytes: usize,
}

impl Default for SpeculativeAsrTuning {
    fn default() -> Self {
        Self {
            pieces_after_bytes: DEFAULT_PIECES_AFTER_BYTES,
            piece_min_bytes: DEFAULT_PIECE_MIN_BYTES,
            pause_final_silence_ms: DEFAULT_PAUSE_FINAL_SILENCE_MS,
            pause_final_min_bytes: DEFAULT_PAUSE_FINAL_MIN_BYTES,
            piece_scan_step_bytes: PIECE_SCAN_STEP_BYTES,
        }
    }
}

struct DiscardedSink;
impl TextStreamSink for DiscardedSink {
    fn publish(&self, _chunk: TextStreamChunk) -> Result<(), BackendError> {
        Ok(())
    }
}

struct ChunkResult {
    output: TranscriptOutput,
    label: Option<crate::auxiliary::AsrCallLabel>,
    metadata: TranscriptMetadata,
    notifications: Vec<NotificationPayload>,
}

struct JobCancelHandle {
    cancelled: AtomicBool,
    notify: Notify,
    session: Mutex<Option<Arc<dyn TranscriptionSession>>>,
}

impl JobCancelHandle {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            cancelled: AtomicBool::new(false),
            notify: Notify::new(),
            session: Mutex::new(None),
        })
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Race-free cancellation waiter: creates the `Notified` future BEFORE
    /// checking `is_cancelled()` so a concurrent `notify_waiters()` can never be
    /// missed between check and await.
    async fn cancelled(&self) {
        loop {
            let notified = self.notify.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }

    fn attach_session(&self, session: Arc<dyn TranscriptionSession>) -> bool {
        let mut slot = self.session.lock().expect("chunk cancel lock poisoned");
        if self.is_cancelled() {
            return false;
        }
        *slot = Some(session);
        true
    }

    fn take_attached_session(&self) -> Option<Arc<dyn TranscriptionSession>> {
        self.session
            .lock()
            .expect("chunk cancel lock poisoned")
            .take()
    }

    async fn cancel_attached_now(&self) {
        if let Some(session) = self.take_attached_session() {
            let _ = session.cancel().await;
        }
    }

    fn cancel(&self, spawner: &Arc<dyn TaskSpawner>) {
        self.cancelled.store(true, Ordering::Release);
        self.notify.notify_waiters();
        if let Some(session) = self.take_attached_session() {
            spawner.spawn(Box::pin(async move {
                let _ = session.cancel().await;
            }));
        }
    }
}

struct InFlightPiece {
    end_bytes: usize,
    done: oneshot::Receiver<Result<ChunkResult, BackendError>>,
    cancel: Arc<JobCancelHandle>,
}

struct InFlightPauseFinal {
    start_bytes: usize,
    end_bytes: usize,
    done: oneshot::Receiver<Result<ChunkResult, BackendError>>,
    cancel: Arc<JobCancelHandle>,
}

struct SpeculativeState {
    committed_bytes: usize,
    committed_texts: Vec<String>,
    accepted_label: Option<crate::auxiliary::AsrCallLabel>,
    accepted_metadata: TranscriptMetadata,
    accepted_notifications: Vec<NotificationPayload>,
    last_piece_scan_bytes: usize,
    active_piece: Option<InFlightPiece>,
    pause_final: Option<InFlightPauseFinal>,
    /// All live worker cancel handles (including pieces/pause-finals currently
    /// being awaited inside `try_finish()` and the Stop tail job) so `cancel()`
    /// can always abort every in-flight ASR request.
    active_handles: Vec<Arc<JobCancelHandle>>,
    broken: bool,
    stopped: bool,
}

impl SpeculativeState {
    fn record_accepted(&mut self, chunk: &mut ChunkResult) {
        if let Some(label) = chunk.label.take() {
            self.accepted_label = Some(label);
        }
        if chunk.metadata.language.is_some() || chunk.metadata.confidence.is_some() {
            self.accepted_metadata = chunk.metadata.clone();
        }
        self.accepted_notifications.append(&mut chunk.notifications);
    }
}

/// Actions prepared while holding internal state locks, to be executed AFTER all
/// locks are released (eliminating callback re-entrancy and lock contention).
pub(crate) struct SpeculativeActions {
    preview_text: Option<String>,
    spawn_job: Option<(
        Vec<u8>,
        oneshot::Sender<Result<ChunkResult, BackendError>>,
        Arc<JobCancelHandle>,
    )>,
    cancel_handles: Vec<Arc<JobCancelHandle>>,
}

impl SpeculativeActions {
    pub(crate) fn is_empty(&self) -> bool {
        self.preview_text.is_none() && self.spawn_job.is_none() && self.cancel_handles.is_empty()
    }
}

pub(crate) struct SpeculativeAsrCoordinator {
    prepared: Arc<dyn PreparedTranscription>,
    partials: Arc<dyn TextStreamSink>,
    spawner: Arc<dyn TaskSpawner>,
    tuning: SpeculativeAsrTuning,
    live_workers: Arc<AtomicUsize>,
    cancelled: AtomicBool,
    cancel_notify: Notify,
    state: Arc<Mutex<SpeculativeState>>,
}

impl SpeculativeAsrCoordinator {
    pub(crate) fn new(
        prepared: Arc<dyn PreparedTranscription>,
        partials: Arc<dyn TextStreamSink>,
        spawner: Arc<dyn TaskSpawner>,
        tuning: SpeculativeAsrTuning,
    ) -> Self {
        Self {
            prepared,
            partials,
            spawner,
            tuning,
            live_workers: Arc::new(AtomicUsize::new(0)),
            cancelled: AtomicBool::new(false),
            cancel_notify: Notify::new(),
            state: Arc::new(Mutex::new(SpeculativeState {
                committed_bytes: 0,
                committed_texts: Vec::new(),
                accepted_label: None,
                accepted_metadata: TranscriptMetadata::default(),
                accepted_notifications: Vec::new(),
                last_piece_scan_bytes: 0,
                active_piece: None,
                pause_final: None,
                active_handles: Vec::new(),
                broken: false,
                stopped: false,
            })),
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    async fn cancelled(&self) {
        loop {
            let notified = self.cancel_notify.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }

    fn register_handle(state: &mut SpeculativeState, handle: &Arc<JobCancelHandle>) {
        state.active_handles.push(Arc::clone(handle));
    }

    fn unregister_handle(state: &Arc<Mutex<SpeculativeState>>, handle: &Arc<JobCancelHandle>) {
        if let Ok(mut st) = state.lock() {
            st.active_handles.retain(|h| !Arc::ptr_eq(h, handle));
        }
    }

    /// Inspects buffered PCM and plans actions without invoking callbacks or
    /// spawning tasks. Call [`execute_actions`] AFTER releasing outer locks.
    pub(crate) fn plan_on_pcm_buffered(
        &self,
        full_pcm: &[u8],
        tracker: &AudioSpeechTracker,
    ) -> SpeculativeActions {
        let mut actions = SpeculativeActions {
            preview_text: None,
            spawn_job: None,
            cancel_handles: Vec::new(),
        };
        let total = full_pcm.len();
        let silent_ms = tracker.silent_ms_since_speech();
        let has_speech = tracker.has_speech();

        let mut st = self.state.lock().expect("speculative asr lock poisoned");
        if st.stopped || st.broken {
            return actions;
        }

        // Reap a finished piece without blocking.
        if let Some(active) = st.active_piece.as_mut() {
            match active.done.try_recv() {
                Ok(Ok(mut chunk)) => {
                    let end = active.end_bytes;
                    st.active_piece = None;
                    let trimmed = chunk.output.text.trim();
                    if trimmed.is_empty() {
                        // Speech-bearing piece produced empty text: refuse to drop it;
                        // mark broken so Stop runs full PCM transcription.
                        log::warn!(
                            "[speculative-asr] piece returned empty text for speech-bearing audio; falling back to full finish"
                        );
                        st.broken = true;
                        if let Some(paused) = st.pause_final.take() {
                            actions.cancel_handles.push(paused.cancel);
                        }
                        return actions;
                    }
                    st.committed_bytes = end;
                    st.committed_texts.push(trimmed.to_string());
                    st.record_accepted(&mut chunk);
                    actions.preview_text = Some(join_segments(&st.committed_texts));
                }
                Ok(Err(error)) => {
                    log::warn!(
                        "[speculative-asr] incremental piece failed; falling back to full finish: {error}"
                    );
                    st.active_piece = None;
                    st.broken = true;
                    if let Some(paused) = st.pause_final.take() {
                        actions.cancel_handles.push(paused.cancel);
                    }
                    return actions;
                }
                Err(oneshot::error::TryRecvError::Empty) => {}
                Err(oneshot::error::TryRecvError::Closed) => {
                    st.active_piece = None;
                    st.broken = true;
                    return actions;
                }
            }
        }

        // If the user resumed speaking, drop any pending speculative pause Final.
        if silent_ms == 0 {
            if let Some(paused) = st.pause_final.take() {
                actions.cancel_handles.push(paused.cancel);
            }
        }

        // Enforce hard cap on total concurrent workers (including cancelling ones).
        if self.live_workers.load(Ordering::Acquire) >= MAX_IN_FLIGHT_WORKERS {
            return actions;
        }

        // 1. Check whether to claim a new incremental piece at a quiet pause.
        if st.active_piece.is_none()
            && total >= self.tuning.pieces_after_bytes
            && total.saturating_sub(st.committed_bytes) >= self.tuning.piece_min_bytes
            && total.saturating_sub(st.last_piece_scan_bytes) >= self.tuning.piece_scan_step_bytes
        {
            st.last_piece_scan_bytes = total;
            let pending = &full_pcm[st.committed_bytes..];
            if let Some(rel_cut) = find_quiet_pause_cut(pending) {
                let piece_pcm = &pending[..rel_cut];
                // Only cut a piece when it clearly contains speech; never advance
                // committed_bytes over quiet audio without transcribing it.
                if pcm_contains_speech(piece_pcm) {
                    let end_bytes = st.committed_bytes + rel_cut;
                    if let Some(paused) = st.pause_final.take() {
                        actions.cancel_handles.push(paused.cancel);
                    }
                    let (tx, rx) = oneshot::channel();
                    let cancel = JobCancelHandle::new();
                    Self::register_handle(&mut st, &cancel);
                    st.active_piece = Some(InFlightPiece {
                        end_bytes,
                        done: rx,
                        cancel: Arc::clone(&cancel),
                    });
                    actions.spawn_job = Some((piece_pcm.to_vec(), tx, cancel));
                    return actions;
                }
            }
        }

        // 2. Check whether to start a speculative pause Final.
        if st.active_piece.is_none()
            && st.pause_final.is_none()
            && has_speech
            && silent_ms >= self.tuning.pause_final_silence_ms
            && total.saturating_sub(st.committed_bytes) >= self.tuning.pause_final_min_bytes
        {
            let start_bytes = st.committed_bytes;
            let pending = &full_pcm[start_bytes..];
            if pcm_contains_speech(pending) {
                let (tx, rx) = oneshot::channel();
                let cancel = JobCancelHandle::new();
                Self::register_handle(&mut st, &cancel);
                st.pause_final = Some(InFlightPauseFinal {
                    start_bytes,
                    end_bytes: total,
                    done: rx,
                    cancel: Arc::clone(&cancel),
                });
                actions.spawn_job = Some((pending.to_vec(), tx, cancel));
            }
        }

        actions
    }

    /// Executes actions planned by [`plan_on_pcm_buffered`] WITHOUT holding any
    /// `BufferedTranscriptionInner` or `SpeculativeState` lock.
    pub(crate) fn execute_actions(&self, actions: SpeculativeActions) {
        for handle in actions.cancel_handles {
            handle.cancel(&self.spawner);
        }
        if let Some(preview) = actions.preview_text {
            let _ = self.partials.publish(TextStreamChunk {
                text: preview,
                offset: 0,
            });
        }
        if let Some((pcm, tx, cancel)) = actions.spawn_job {
            self.spawn_chunk_job(pcm, tx, cancel);
        }
    }

    /// Convenience helper for callers that do not hold outer locks (e.g. unit tests).
    #[cfg(test)]
    pub(crate) fn on_pcm_buffered(&self, full_pcm: &[u8], tracker: &AudioSpeechTracker) {
        let actions = self.plan_on_pcm_buffered(full_pcm, tracker);
        self.execute_actions(actions);
    }

    fn spawn_chunk_job(
        &self,
        pcm: Vec<u8>,
        tx: oneshot::Sender<Result<ChunkResult, BackendError>>,
        cancel: Arc<JobCancelHandle>,
    ) {
        let prepared = Arc::clone(&self.prepared);
        let live_workers = Arc::clone(&self.live_workers);
        let state = Arc::clone(&self.state);
        live_workers.fetch_add(1, Ordering::AcqRel);
        self.spawner.spawn(Box::pin(async move {
            struct WorkerGuard {
                live_workers: Arc<AtomicUsize>,
                state: Arc<Mutex<SpeculativeState>>,
                cancel: Arc<JobCancelHandle>,
            }
            impl Drop for WorkerGuard {
                fn drop(&mut self) {
                    SpeculativeAsrCoordinator::unregister_handle(&self.state, &self.cancel);
                    self.live_workers.fetch_sub(1, Ordering::AcqRel);
                }
            }
            let _guard = WorkerGuard {
                live_workers,
                state,
                cancel: Arc::clone(&cancel),
            };
            let result = run_single_chunk(prepared, pcm, cancel).await;
            let _ = tx.send(result);
        }));
    }

    pub(crate) fn has_reusable_work(&self) -> bool {
        let st = self.state.lock().expect("speculative asr lock poisoned");
        !st.broken
            && !self.is_cancelled()
            && (st.committed_bytes > 0 || st.active_piece.is_some() || st.pause_final.is_some())
    }

    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.cancel_notify.notify_waiters();
        let handles = {
            let mut st = self.state.lock().expect("speculative asr lock poisoned");
            st.stopped = true;
            let mut handles = std::mem::take(&mut st.active_handles);
            if let Some(active) = st.active_piece.take() {
                if !handles.iter().any(|h| Arc::ptr_eq(h, &active.cancel)) {
                    handles.push(active.cancel);
                }
            }
            if let Some(paused) = st.pause_final.take() {
                if !handles.iter().any(|h| Arc::ptr_eq(h, &paused.cancel)) {
                    handles.push(paused.cancel);
                }
            }
            handles
        };
        for handle in handles {
            handle.cancel(&self.spawner);
        }
    }

    pub(crate) fn last_label(&self) -> Option<crate::auxiliary::AsrCallLabel> {
        self.state
            .lock()
            .expect("speculative asr lock poisoned")
            .accepted_label
            .clone()
    }

    pub(crate) fn last_metadata(&self) -> TranscriptMetadata {
        self.state
            .lock()
            .expect("speculative asr lock poisoned")
            .accepted_metadata
            .clone()
    }

    pub(crate) fn take_notifications(&self) -> Vec<NotificationPayload> {
        let mut st = self.state.lock().expect("speculative asr lock poisoned");
        std::mem::take(&mut st.accepted_notifications)
    }

    /// Attempts to satisfy `finish()` from committed incremental pieces and/or
    /// an in-flight pause-triggered Final. Returns `Ok(Some(output))` only when
    /// the entire recording is safely covered without gaps; otherwise returns
    /// `Ok(None)` so Stop runs full PCM transcription.
    pub(crate) async fn try_finish(
        &self,
        full_pcm: &[u8],
    ) -> Result<Option<TranscriptOutput>, BackendError> {
        let cancelled_err = || {
            BackendError::new(
                BackendErrorCode::Cancelled,
                "speculative transcription cancelled",
            )
        };
        let (active_piece, pause_final, broken) = {
            let mut st = self.state.lock().expect("speculative asr lock poisoned");
            st.stopped = true;
            (st.active_piece.take(), st.pause_final.take(), st.broken)
        };

        if self.is_cancelled() {
            if let Some(active) = active_piece {
                active.cancel.cancel(&self.spawner);
            }
            if let Some(paused) = pause_final {
                paused.cancel.cancel(&self.spawner);
            }
            return Err(cancelled_err());
        }

        if broken {
            if let Some(active) = active_piece {
                active.cancel.cancel(&self.spawner);
            }
            if let Some(paused) = pause_final {
                paused.cancel.cancel(&self.spawner);
            }
            return Ok(None);
        }

        // Wait for any claimed in-flight piece so its boundary is accounted for,
        // while staying cooperatively cancellable via `self.cancelled()`.
        if let Some(active) = active_piece {
            let awaited = tokio::select! {
                biased;
                _ = self.cancelled() => {
                    active.cancel.cancel(&self.spawner);
                    if let Some(paused) = pause_final {
                        paused.cancel.cancel(&self.spawner);
                    }
                    return Err(cancelled_err());
                }
                res = active.done => res,
            };
            match awaited {
                Ok(Ok(mut chunk)) => {
                    let trimmed = chunk.output.text.trim();
                    if trimmed.is_empty() {
                        log::warn!(
                            "[speculative-asr] active piece returned empty text at Stop; falling back to full finish"
                        );
                        if let Some(paused) = pause_final {
                            paused.cancel.cancel(&self.spawner);
                        }
                        return Ok(None);
                    }
                    let mut st = self.state.lock().expect("speculative asr lock poisoned");
                    st.committed_bytes = active.end_bytes;
                    st.committed_texts.push(trimmed.to_string());
                    st.record_accepted(&mut chunk);
                }
                Ok(Err(error)) => {
                    log::warn!(
                        "[speculative-asr] active piece failed at Stop; falling back to full finish: {error}"
                    );
                    if let Some(paused) = pause_final {
                        paused.cancel.cancel(&self.spawner);
                    }
                    if self.is_cancelled() {
                        return Err(cancelled_err());
                    }
                    return Ok(None);
                }
                Err(_) => {
                    if let Some(paused) = pause_final {
                        paused.cancel.cancel(&self.spawner);
                    }
                    if self.is_cancelled() {
                        return Err(cancelled_err());
                    }
                    return Ok(None);
                }
            }
        }

        let (committed_bytes, mut texts) = {
            let st = self.state.lock().expect("speculative asr lock poisoned");
            (st.committed_bytes, st.committed_texts.clone())
        };

        // Case A: A pause-triggered speculative Final matches `committed_bytes`
        // and no new speech (including soft/whispered resumed speech) occurred
        // after its end. Ambient mic noise floor does not invalidate reuse.
        if let Some(paused) = pause_final {
            let since = if paused.end_bytes <= full_pcm.len() {
                &full_pcm[paused.end_bytes..]
            } else {
                &[]
            };
            let reusable =
                paused.start_bytes == committed_bytes && !pcm_has_possible_soft_speech(since);
            if reusable {
                let awaited = tokio::select! {
                    biased;
                    _ = self.cancelled() => {
                        paused.cancel.cancel(&self.spawner);
                        return Err(cancelled_err());
                    }
                    res = paused.done => res,
                };
                match awaited {
                    Ok(Ok(mut chunk)) => {
                        let trimmed = chunk.output.text.trim();
                        if trimmed.is_empty() {
                            log::warn!(
                                "[speculative-asr] pause-final returned empty text; falling back to full finish"
                            );
                            return Ok(None);
                        }
                        texts.push(trimmed.to_string());
                        if let Ok(mut st) = self.state.lock() {
                            st.record_accepted(&mut chunk);
                        }
                        log::info!(
                            "[speculative-asr] reused pause-final (pieces={} tail_silence_ms={})",
                            texts.len(),
                            crate::long_recording::duration_ms(since.len() as u64)
                        );
                        return Ok(Some(TranscriptOutput {
                            text: join_segments(&texts),
                            duration_ms: crate::long_recording::duration_ms(full_pcm.len() as u64),
                        }));
                    }
                    Ok(Err(error)) => {
                        if self.is_cancelled() {
                            return Err(cancelled_err());
                        }
                        log::warn!(
                            "[speculative-asr] pause-final failed; falling back to tail/full finish: {error}"
                        );
                    }
                    Err(_) => {
                        if self.is_cancelled() {
                            return Err(cancelled_err());
                        }
                    }
                }
            } else {
                paused.cancel.cancel(&self.spawner);
            }
        }

        // Case B: Incremental pieces committed earlier audio; transcribe any non-trivial tail.
        if committed_bytes == 0 || committed_bytes > full_pcm.len() {
            return Ok(None);
        }

        let tail = &full_pcm[committed_bytes..];
        let tail_has_speech = pcm_contains_speech(tail);
        let tail_has_nonzero_audio = tail.len() >= 1_600 && tail.iter().any(|&b| b != 0);
        if tail_has_speech || (tail.len() >= 3_200 && tail_has_nonzero_audio) {
            let cancel = JobCancelHandle::new();
            {
                let mut st = self.state.lock().expect("speculative asr lock poisoned");
                if self.is_cancelled() {
                    return Err(cancelled_err());
                }
                Self::register_handle(&mut st, &cancel);
            }
            struct TailHandleGuard {
                state: Arc<Mutex<SpeculativeState>>,
                cancel: Arc<JobCancelHandle>,
            }
            impl Drop for TailHandleGuard {
                fn drop(&mut self) {
                    SpeculativeAsrCoordinator::unregister_handle(&self.state, &self.cancel);
                }
            }
            let _tail_guard = TailHandleGuard {
                state: Arc::clone(&self.state),
                cancel: Arc::clone(&cancel),
            };
            let tail_result = tokio::select! {
                biased;
                _ = self.cancelled() => {
                    cancel.cancel(&self.spawner);
                    return Err(cancelled_err());
                }
                res = run_single_chunk(Arc::clone(&self.prepared), tail.to_vec(), Arc::clone(&cancel)) => res,
            };
            match tail_result {
                Ok(mut chunk) => {
                    let trimmed = chunk.output.text.trim();
                    if trimmed.is_empty() && tail_has_speech {
                        log::warn!(
                            "[speculative-asr] tail returned empty for speech-bearing audio; falling back to full finish"
                        );
                        return Ok(None);
                    }
                    if !trimmed.is_empty() {
                        texts.push(trimmed.to_string());
                    }
                    if let Ok(mut st) = self.state.lock() {
                        st.record_accepted(&mut chunk);
                    }
                }
                Err(error) => {
                    if self.is_cancelled() || error.code == BackendErrorCode::Cancelled {
                        return Err(cancelled_err());
                    }
                    log::warn!(
                        "[speculative-asr] tail finish failed; falling back to full finish: {error}"
                    );
                    return Ok(None);
                }
            }
        }

        if self.is_cancelled() {
            return Err(cancelled_err());
        }

        log::info!(
            "[speculative-asr] completed incremental pieces (pieces={} tail_ms={})",
            texts.len(),
            crate::long_recording::duration_ms(tail.len() as u64)
        );
        Ok(Some(TranscriptOutput {
            text: join_segments(&texts),
            duration_ms: crate::long_recording::duration_ms(full_pcm.len() as u64),
        }))
    }
}

async fn run_single_chunk(
    prepared: Arc<dyn PreparedTranscription>,
    pcm: Vec<u8>,
    cancel: Arc<JobCancelHandle>,
) -> Result<ChunkResult, BackendError> {
    let cancelled_err = || {
        BackendError::new(
            BackendErrorCode::Cancelled,
            "speculative chunk cancelled",
        )
    };
    let session = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(cancelled_err()),
        res = prepared.start(Arc::new(DiscardedSink)) => res?,
    };
    if !cancel.attach_session(Arc::clone(&session)) {
        let _ = session.cancel().await;
        return Err(cancelled_err());
    }
    for chunk in pcm.chunks(64 * 1024) {
        if cancel.is_cancelled() {
            cancel.cancel_attached_now().await;
            return Err(cancelled_err());
        }
        session.consume_pcm_chunk(chunk);
    }
    let output = tokio::select! {
        biased;
        _ = cancel.cancelled() => {
            cancel.cancel_attached_now().await;
            return Err(cancelled_err());
        }
        res = session.finish() => res?,
    };
    if cancel.is_cancelled() {
        cancel.cancel_attached_now().await;
        return Err(cancelled_err());
    }
    // Clear attached session once finished so a late cancel does not call
    // `session.cancel()` on an already completed session.
    let _ = cancel.take_attached_session();
    Ok(ChunkResult {
        output,
        label: session.asr_call_label(),
        metadata: session.transcript_metadata(),
        notifications: session.take_progress_notifications(),
    })
}

/// Returns true when 16 kHz mono PCM contains either normal speech or soft/
/// whispered speech well below the main VAD threshold (RMS >= 0.0015 ~= -56 dBFS),
/// or > 1.5s of sustained non-zero audio, while still tolerating typical ambient
/// microphone noise floors (~-75..-62 dBFS) during a short post-pause hold.
fn pcm_has_possible_soft_speech(pcm: &[u8]) -> bool {
    if pcm_contains_speech(pcm) {
        return true;
    }
    const BLOCK_BYTES: usize = 320; // 10 ms @ 16 kHz 16-bit mono
    const SOFT_SPEECH_RMS: f32 = 0.0015;
    const LONG_NONZERO_TAIL_BYTES: usize = 48_000; // 1.5 s
    let mut consecutive = 0u32;
    if pcm.chunks(BLOCK_BYTES).any(|block| {
        if crate::external_audio::pcm_i16_le_rms(block) >= SOFT_SPEECH_RMS {
            consecutive += 1;
        } else {
            consecutive = 0;
        }
        consecutive >= 3
    }) {
        return true;
    }
    pcm.len() >= LONG_NONZERO_TAIL_BYTES && pcm.iter().any(|&b| b != 0)
}

/// Joins recognized piece texts with appropriate spacing (no ASCII space
/// between adjacent CJK characters, single space between Latin/ASCII words and
/// trailing English sentence/clause punctuation).
pub(crate) fn join_segments(segments: &[String]) -> String {
    let mut out = String::new();
    for seg in segments {
        let trimmed = seg.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !out.is_empty() {
            let last = out.chars().next_back();
            let first = trimmed.chars().next();
            if needs_space_between(last, first) {
                out.push(' ');
            }
        }
        out.push_str(trimmed);
    }
    out
}

fn needs_space_between(left: Option<char>, right: Option<char>) -> bool {
    let (Some(l), Some(r)) = (left, right) else {
        return false;
    };
    let left_ascii = l.is_ascii_alphanumeric() || matches!(l, '.' | '!' | '?' | ',' | ';' | ':');
    let right_ascii = r.is_ascii_alphanumeric();
    left_ascii && right_ascii
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::future::BoxFuture;
    use std::sync::atomic::AtomicUsize;

    struct TokioSpawner;
    impl TaskSpawner for TokioSpawner {
        fn spawn(&self, task: BoxFuture<'static, ()>) {
            tokio::spawn(task);
        }
    }

    struct FakePrepared {
        calls: Arc<AtomicUsize>,
        cancel_calls: Arc<AtomicUsize>,
        responses: Arc<Mutex<Vec<String>>>,
        block_finish: Option<Arc<Notify>>,
    }

    struct FakeSession {
        reply: String,
        received: Mutex<usize>,
        cancel_calls: Arc<AtomicUsize>,
        block_finish: Option<Arc<Notify>>,
    }

    impl crate::ports::AudioConsumer for FakeSession {
        fn consume_pcm_chunk(&self, pcm: &[u8]) {
            *self.received.lock().unwrap() += pcm.len();
        }
    }

    impl TranscriptionSession for FakeSession {
        fn finish(&self) -> BoxFuture<'static, Result<TranscriptOutput, BackendError>> {
            let text = self.reply.clone();
            let bytes = *self.received.lock().unwrap() as u64;
            let block = self.block_finish.clone();
            Box::pin(async move {
                if let Some(gate) = block {
                    gate.notified().await;
                }
                Ok(TranscriptOutput {
                    text,
                    duration_ms: crate::long_recording::duration_ms(bytes),
                })
            })
        }

        fn cancel(&self) -> BoxFuture<'static, Result<(), BackendError>> {
            self.cancel_calls.fetch_add(1, Ordering::AcqRel);
            Box::pin(async { Ok(()) })
        }
    }

    impl PreparedTranscription for FakePrepared {
        fn start(
            &self,
            _partials: Arc<dyn TextStreamSink>,
        ) -> BoxFuture<'static, Result<Arc<dyn TranscriptionSession>, BackendError>> {
            self.calls.fetch_add(1, Ordering::AcqRel);
            let reply = self.responses.lock().unwrap().remove(0);
            let cancel_calls = Arc::clone(&self.cancel_calls);
            let block_finish = self.block_finish.clone();
            Box::pin(async move {
                Ok(Arc::new(FakeSession {
                    reply,
                    received: Mutex::new(0),
                    cancel_calls,
                    block_finish,
                }) as Arc<dyn TranscriptionSession>)
            })
        }
    }

    fn tone(ms: usize, amplitude: f64) -> Vec<u8> {
        (0..ms * 16)
            .flat_map(|i| {
                let phase = i as f64 * 2.0 * std::f64::consts::PI * 220.0 / 16_000.0;
                ((phase.sin() * amplitude) as i16).to_le_bytes()
            })
            .collect()
    }

    #[test]
    fn join_segments_inserts_space_after_english_punctuation_but_not_cjk() {
        assert_eq!(
            join_segments(&["Hello.".into(), "World".into()]),
            "Hello. World"
        );
        assert_eq!(join_segments(&["第一段。".into(), "第二段。".into()]), "第一段。第二段。");
    }

    #[tokio::test]
    async fn pause_final_is_reused_when_stop_follows_silence() {
        let calls = Arc::new(AtomicUsize::new(0));
        let prepared = Arc::new(FakePrepared {
            calls: Arc::clone(&calls),
            cancel_calls: Arc::new(AtomicUsize::new(0)),
            responses: Arc::new(Mutex::new(vec!["你好世界".into()])),
            block_finish: None,
        });
        let coord = SpeculativeAsrCoordinator::new(
            prepared,
            Arc::new(DiscardedSink),
            Arc::new(TokioSpawner),
            SpeculativeAsrTuning::default(),
        );
        let mut tracker = AudioSpeechTracker::default();
        let mut full_pcm = Vec::new();
        let speech = tone(800, 8_000.0);
        tracker.push(&speech);
        full_pcm.extend_from_slice(&speech);
        coord.on_pcm_buffered(&full_pcm, &tracker);
        assert_eq!(calls.load(Ordering::Acquire), 0);

        let pause = tone(700, 10.0);
        tracker.push(&pause);
        full_pcm.extend_from_slice(&pause);
        coord.on_pcm_buffered(&full_pcm, &tracker);

        let result = coord
            .try_finish(&full_pcm)
            .await
            .unwrap()
            .expect("pause final should be reused");
        assert_eq!(result.text, "你好世界");
        assert_eq!(calls.load(Ordering::Acquire), 1);
    }

    #[tokio::test]
    async fn pause_final_is_cancelled_when_user_resumes_speaking() {
        let calls = Arc::new(AtomicUsize::new(0));
        let cancel_calls = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(Notify::new());
        let prepared = Arc::new(FakePrepared {
            calls: Arc::clone(&calls),
            cancel_calls: Arc::clone(&cancel_calls),
            responses: Arc::new(Mutex::new(vec!["早先的片段".into()])),
            block_finish: Some(Arc::clone(&gate)),
        });
        let coord = SpeculativeAsrCoordinator::new(
            prepared,
            Arc::new(DiscardedSink),
            Arc::new(TokioSpawner),
            SpeculativeAsrTuning::default(),
        );
        let mut tracker = AudioSpeechTracker::default();
        let mut full_pcm = Vec::new();
        let speech = tone(600, 8_000.0);
        tracker.push(&speech);
        full_pcm.extend_from_slice(&speech);
        let pause = tone(700, 10.0);
        tracker.push(&pause);
        full_pcm.extend_from_slice(&pause);
        coord.on_pcm_buffered(&full_pcm, &tracker);

        tokio::task::yield_now().await;
        // User resumes speaking -> pause final must be cancelled & downstream session cancelled.
        let resumed = tone(400, 8_000.0);
        tracker.push(&resumed);
        full_pcm.extend_from_slice(&resumed);
        coord.on_pcm_buffered(&full_pcm, &tracker);
        tokio::task::yield_now().await;

        assert!(cancel_calls.load(Ordering::Acquire) >= 1);
        let result = coord.try_finish(&full_pcm).await.unwrap();
        assert!(result.is_none(), "resumed speech must invalidate pause final");
    }

    #[tokio::test]
    async fn empty_piece_for_speech_bearing_audio_forces_full_fallback() {
        let calls = Arc::new(AtomicUsize::new(0));
        let prepared = Arc::new(FakePrepared {
            calls: Arc::clone(&calls),
            cancel_calls: Arc::new(AtomicUsize::new(0)),
            responses: Arc::new(Mutex::new(vec!["".into()])),
            block_finish: None,
        });
        let tuning = SpeculativeAsrTuning {
            pieces_after_bytes: 2 * BYTES_PER_SEC,
            piece_min_bytes: 2 * BYTES_PER_SEC,
            pause_final_silence_ms: 2_000,
            pause_final_min_bytes: BYTES_PER_SEC,
            piece_scan_step_bytes: BYTES_PER_SEC / 2,
        };
        let coord = SpeculativeAsrCoordinator::new(
            prepared,
            Arc::new(DiscardedSink),
            Arc::new(TokioSpawner),
            tuning,
        );
        let mut tracker = AudioSpeechTracker::default();
        let mut full_pcm = Vec::new();
        for chunk in [
            tone(1_200, 8_000.0),
            tone(300, 10.0),
            tone(1_000, 8_000.0),
        ] {
            tracker.push(&chunk);
            full_pcm.extend_from_slice(&chunk);
            coord.on_pcm_buffered(&full_pcm, &tracker);
        }
        let result = coord.try_finish(&full_pcm).await.unwrap();
        assert!(
            result.is_none(),
            "empty piece on speech-bearing audio must fall back to full recognition"
        );
    }

    #[tokio::test]
    async fn incremental_pieces_transcribe_prefix_and_only_tail_at_stop() {
        let calls = Arc::new(AtomicUsize::new(0));
        let prepared = Arc::new(FakePrepared {
            calls: Arc::clone(&calls),
            cancel_calls: Arc::new(AtomicUsize::new(0)),
            responses: Arc::new(Mutex::new(vec!["第一段。".into(), "第二段。".into()])),
            block_finish: None,
        });
        let tuning = SpeculativeAsrTuning {
            pieces_after_bytes: 2 * BYTES_PER_SEC,
            piece_min_bytes: 2 * BYTES_PER_SEC,
            pause_final_silence_ms: 2_000,
            pause_final_min_bytes: BYTES_PER_SEC,
            piece_scan_step_bytes: BYTES_PER_SEC / 2,
        };
        let coord = SpeculativeAsrCoordinator::new(
            prepared,
            Arc::new(DiscardedSink),
            Arc::new(TokioSpawner),
            tuning,
        );
        let mut tracker = AudioSpeechTracker::default();
        let mut full_pcm = Vec::new();

        for chunk in [
            tone(1_200, 8_000.0),
            tone(300, 10.0),
            tone(1_000, 8_000.0),
        ] {
            tracker.push(&chunk);
            full_pcm.extend_from_slice(&chunk);
            coord.on_pcm_buffered(&full_pcm, &tracker);
        }

        let result = coord
            .try_finish(&full_pcm)
            .await
            .unwrap()
            .expect("incremental pieces should satisfy finish");
        assert_eq!(result.text, "第一段。第二段。");
        assert_eq!(calls.load(Ordering::Acquire), 2);
    }

    #[tokio::test]
    async fn cancel_during_speculative_try_finish_aborts_pause_final() {
        let gate = Arc::new(Notify::new());
        let cancel_calls = Arc::new(AtomicUsize::new(0));
        let prepared = Arc::new(FakePrepared {
            calls: Arc::new(AtomicUsize::new(0)),
            cancel_calls: Arc::clone(&cancel_calls),
            responses: Arc::new(Mutex::new(vec!["你好世界。".into()])),
            block_finish: Some(Arc::clone(&gate)),
        });
        let tuning = SpeculativeAsrTuning {
            pause_final_silence_ms: 400,
            pause_final_min_bytes: BYTES_PER_SEC,
            pieces_after_bytes: 60 * BYTES_PER_SEC,
            piece_min_bytes: 60 * BYTES_PER_SEC,
            piece_scan_step_bytes: BYTES_PER_SEC,
        };
        let coord = Arc::new(SpeculativeAsrCoordinator::new(
            prepared,
            Arc::new(DiscardedSink),
            Arc::new(TokioSpawner),
            tuning,
        ));
        let mut tracker = AudioSpeechTracker::default();
        let mut full_pcm = Vec::new();
        for chunk in [tone(1_200, 8_000.0), tone(500, 10.0)] {
            tracker.push(&chunk);
            full_pcm.extend_from_slice(&chunk);
            coord.on_pcm_buffered(&full_pcm, &tracker);
        }
        tokio::task::yield_now().await;

        let coord_cancel = Arc::clone(&coord);
        tokio::spawn(async move {
            tokio::task::yield_now().await;
            coord_cancel.cancel();
        });

        let err = coord
            .try_finish(&full_pcm)
            .await
            .expect_err("cancel during try_finish must return Cancelled");
        assert_eq!(err.code, BackendErrorCode::Cancelled);
        tokio::task::yield_now().await;
        assert!(cancel_calls.load(Ordering::Acquire) >= 1);
    }

    #[tokio::test]
    async fn quiet_resumed_speech_invalidates_pause_final() {
        let calls = Arc::new(AtomicUsize::new(0));
        let cancel_calls = Arc::new(AtomicUsize::new(0));
        let prepared = Arc::new(FakePrepared {
            calls: Arc::clone(&calls),
            cancel_calls: Arc::clone(&cancel_calls),
            responses: Arc::new(Mutex::new(vec!["今天下午三点开会。".into()])),
            block_finish: None,
        });
        let tuning = SpeculativeAsrTuning {
            pause_final_silence_ms: 400,
            pause_final_min_bytes: BYTES_PER_SEC,
            pieces_after_bytes: 60 * BYTES_PER_SEC,
            piece_min_bytes: 60 * BYTES_PER_SEC,
            piece_scan_step_bytes: BYTES_PER_SEC,
        };
        let coord = SpeculativeAsrCoordinator::new(
            prepared,
            Arc::new(DiscardedSink),
            Arc::new(TokioSpawner),
            tuning,
        );
        let mut tracker = AudioSpeechTracker::default();
        let mut full_pcm = Vec::new();
        for chunk in [tone(1_200, 8_000.0), tone(500, 10.0)] {
            tracker.push(&chunk);
            full_pcm.extend_from_slice(&chunk);
            coord.on_pcm_buffered(&full_pcm, &tracker);
        }
        // User whispers after the pause (non-zero PCM below VAD threshold for >=100ms).
        let quiet_tail = tone(400, 80.0);
        assert!(!pcm_contains_speech(&quiet_tail));
        full_pcm.extend_from_slice(&quiet_tail);

        let result = coord.try_finish(&full_pcm).await.unwrap();
        assert!(
            result.is_none(),
            "non-zero quiet resumed audio after pause must not be silently dropped by stale pause-final"
        );
    }

    #[tokio::test]
    async fn job_cancel_handle_pre_cancelled_never_misses_notification() {
        let handle = JobCancelHandle::new();
        let spawner: Arc<dyn TaskSpawner> = Arc::new(TokioSpawner);
        handle.cancel(&spawner);
        // Must complete immediately without hanging even though cancel happened before awaiting.
        tokio::time::timeout(std::time::Duration::from_millis(100), handle.cancelled())
            .await
            .expect("pre-cancelled handle must wake immediately");
    }
}
