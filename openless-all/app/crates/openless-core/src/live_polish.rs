//! Voxt-inspired live polishing while the user speaks (`livepolish`), with
//! `RecleanSentences` tail recleaning at Stop.
//!
//! Safety guarantees:
//! - Single lock guards `context`, `epoch`, and `in_flight`/`completed` state.
//! - Every cached/in-flight polish is bound to a `ContextFingerprint` covering
//!   LLM route, style pack, `prior_turns`, cursor/window context, and hotwords;
//!   when `before_polish` refreshes `prior_turns` or style changes mid-session,
//!   stale results are discarded automatically.
//! - Respects `polish_skip_max_chars`, caps total speculative requests per
//!   session (`MAX_LIVE_POLISH_REQUESTS`), and skips speculative re-uploads
//!   when a window screenshot PNG is attached.
//! - Cooperative cancellation (`cancel_notify` + `active_sub_session`) works
//!   both before and during `resolve_at_stop()` so cancelling a session never
//!   blocks the FIFO delivery queue.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::{oneshot, Notify};

use crate::dictation_context::{DictationContext, DictationOutputTarget};
use crate::errors::BackendError;
use crate::ports::{PolishOutput, TextPolisher, TextStreamChunk, TextStreamSink};
use crate::types::SessionId;
use crate::TaskSpawner;

/// Minimum characters in a complete sentence prefix before starting live polish.
pub(crate) const DEFAULT_MIN_LIVE_POLISH_CHARS: usize = 12;
/// Minimum additional characters before triggering the next live polish pass.
pub(crate) const DEFAULT_MIN_STEP_CHARS: usize = 16;
/// Number of trailing already-polished sentences re-sent with the Stop tail so
/// cross-sentence self-corrections still work.
pub(crate) const DEFAULT_RECLEAN_SENTENCES: usize = 2;
/// Hard cap on speculative background polish calls per dictation session.
pub(crate) const DEFAULT_MAX_LIVE_POLISH_REQUESTS: usize = 6;

#[derive(Debug, Clone, Copy)]
pub(crate) struct LivePolishTuning {
    pub min_chars: usize,
    pub min_step_chars: usize,
    pub reclean_sentences: usize,
    pub max_requests: usize,
}

impl Default for LivePolishTuning {
    fn default() -> Self {
        Self {
            min_chars: DEFAULT_MIN_LIVE_POLISH_CHARS,
            min_step_chars: DEFAULT_MIN_STEP_CHARS,
            reclean_sentences: DEFAULT_RECLEAN_SENTENCES,
            max_requests: DEFAULT_MAX_LIVE_POLISH_REQUESTS,
        }
    }
}

struct DiscardedSink;
impl TextStreamSink for DiscardedSink {
    fn publish(&self, _chunk: TextStreamChunk) -> Result<(), BackendError> {
        Ok(())
    }
}

/// Fingerprint of the effective LLM polish context. Any change (e.g. refreshed
/// `prior_turns` from `before_polish`, switched style pack, revoked document/
/// window consent, changed LLM route) invalidates cached live-polish work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ContextFingerprint(u64);

impl ContextFingerprint {
    fn of(ctx: &DictationContext) -> Self {
        let mut h = DefaultHasher::new();
        ctx.llm.provider_id.hash(&mut h);
        ctx.llm.provider_type.hash(&mut h);
        ctx.llm.model.hash(&mut h);
        format!("{:?}", ctx.polish.mode).hash(&mut h);
        ctx.polish.style_pack_id.hash(&mut h);
        ctx.polish.style_system_prompt.hash(&mut h);
        ctx.polish.hotwords.hash(&mut h);
        ctx.polish.working_languages.hash(&mut h);
        ctx.polish.front_app.hash(&mut h);
        ctx.polish.input_scene_prefix.hash(&mut h);
        ctx.request_cursor_context().hash(&mut h);
        if let Some(win) = ctx.request_window_context() {
            win.title.hash(&mut h);
            win.domain.hash(&mut h);
            win.visible_text.hash(&mut h);
        }
        ctx.polish.window_context_text_limit.hash(&mut h);
        ctx.request_window_screenshot().is_some().hash(&mut h);
        ctx.active_prior_turns().len().hash(&mut h);
        for turn in ctx.active_prior_turns() {
            turn.raw_text.hash(&mut h);
            turn.polished_text.hash(&mut h);
        }
        format!("{:?}", ctx.polish.polish_request_overrides).hash(&mut h);
        Self(h.finish())
    }
}

#[derive(Debug, Clone)]
struct LivePolishEntry {
    src: String,
    epoch: u64,
    fingerprint: ContextFingerprint,
    output: PolishOutput,
}

struct InFlightPolish {
    sub_session_id: SessionId,
    src: String,
    epoch: u64,
    fingerprint: ContextFingerprint,
    done: oneshot::Receiver<Result<PolishOutput, BackendError>>,
    cancelled: Arc<AtomicBool>,
}

struct LivePolishState {
    context: Arc<DictationContext>,
    epoch: u64,
    requests_made: usize,
    completed: Option<LivePolishEntry>,
    in_flight: Option<InFlightPolish>,
    /// Tracks whichever `sub_session_id` is currently executing (even after
    /// `resolve_at_stop` pops `in_flight` to await it) so `cancel()` can always
    /// reach the active polisher call.
    active_sub_session: Option<(SessionId, Arc<AtomicBool>)>,
    broken: bool,
    closed: bool,
}

/// Resolution produced at Stop when comparing `final_text` against cached live
/// polish results.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LivePolishResolution {
    /// Cached live-polished text already covers 100% of `final_text`.
    Complete(PolishOutput),
    /// `kept_prefix` is finalized; only `tail_input` (last `reclean_sentences`
    /// of cached output + unpolished transcript remainder) needs polishing, then
    /// joined back with `separator`.
    PolishTail {
        kept_prefix: String,
        separator: String,
        tail_input: String,
    },
    /// No reusable prefix; run standard full polish on `final_text`.
    FullPolish,
    /// Session was cancelled before or while awaiting live polish; callers MUST
    /// abort immediately instead of starting a fresh full LLM request.
    Cancelled,
}

pub(crate) struct LivePolishCoordinator {
    polisher: Arc<dyn TextPolisher>,
    spawner: Arc<dyn TaskSpawner>,
    tuning: LivePolishTuning,
    cancelled: AtomicBool,
    cancel_notify: Arc<Notify>,
    state: Arc<Mutex<LivePolishState>>,
}

impl LivePolishCoordinator {
    pub(crate) fn new(
        polisher: Arc<dyn TextPolisher>,
        spawner: Arc<dyn TaskSpawner>,
        context: Arc<DictationContext>,
        tuning: LivePolishTuning,
    ) -> Self {
        Self {
            polisher,
            spawner,
            tuning,
            cancelled: AtomicBool::new(false),
            cancel_notify: Arc::new(Notify::new()),
            state: Arc::new(Mutex::new(LivePolishState {
                context,
                epoch: 0,
                requests_made: 0,
                completed: None,
                in_flight: None,
                active_sub_session: None,
                broken: false,
                closed: false,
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

    pub(crate) fn eligible(context: &DictationContext) -> bool {
        context.uses_llm_polisher()
            && !context.polish.translation_active
            && !context.polish.edit_plan_input
            && !context.polish.direct_system_prompt
            && !context.polish.selection_input
            && !context.polish.has_materials
            && !context.polish.polish_strategy.enabled
            && context.deferred_llm_error.is_none()
            && context.request_window_screenshot().is_none()
            && context.output_target != DictationOutputTarget::Qa
    }

    /// Invalidates cached live polish results (e.g., when style pack changes mid-recording).
    pub(crate) fn update_context(&self, next_context: Arc<DictationContext>) {
        let to_cancel = {
            let mut st = self.state.lock().expect("live polish lock poisoned");
            st.context = next_context;
            st.epoch = st.epoch.wrapping_add(1);
            st.completed = None;
            st.in_flight.take();
            st.active_sub_session.take()
        };
        if let Some((sub_id, cancelled)) = to_cancel {
            cancelled.store(true, Ordering::Release);
            let polisher = Arc::clone(&self.polisher);
            self.spawner.spawn(Box::pin(async move {
                let _ = polisher.cancel(sub_id).await;
            }));
        }
    }

    /// Feeds the latest live partial transcript while recording. Never blocks.
    pub(crate) fn on_partial_transcript(&self, live_text: &str) {
        let Some(sentence_prefix) = complete_sentence_prefix(live_text) else {
            return;
        };
        let sentence_chars = sentence_prefix.chars().count();
        if sentence_chars < self.tuning.min_chars {
            return;
        }

        let job = {
            let mut st = self.state.lock().expect("live polish lock poisoned");
            if st.closed || st.broken || !Self::eligible(&st.context) {
                return;
            }
            if st.context.skips_polish_for_short_text(sentence_prefix) {
                return;
            }
            // Reap any finished in-flight request without blocking.
            if let Some(flight) = st.in_flight.as_mut() {
                match flight.done.try_recv() {
                    Ok(Ok(output)) => {
                        let src = flight.src.clone();
                        let epoch = flight.epoch;
                        let fingerprint = flight.fingerprint;
                        st.in_flight = None;
                        st.active_sub_session = None;
                        if epoch == st.epoch && !output.text.trim().is_empty() {
                            st.completed = Some(LivePolishEntry {
                                src,
                                epoch,
                                fingerprint,
                                output,
                            });
                        }
                    }
                    Ok(Err(error)) => {
                        log::warn!(
                            "[live-polish] background polish failed; disabling live polish for session: {error}"
                        );
                        st.in_flight = None;
                        st.active_sub_session = None;
                        st.broken = true;
                        return;
                    }
                    Err(oneshot::error::TryRecvError::Empty) => {
                        return;
                    }
                    Err(oneshot::error::TryRecvError::Closed) => {
                        st.in_flight = None;
                        st.active_sub_session = None;
                        st.broken = true;
                        return;
                    }
                }
            }

            if st.requests_made >= self.tuning.max_requests {
                return;
            }

            let covered_chars = st
                .completed
                .as_ref()
                .map_or(0, |entry| entry.src.chars().count());
            if st
                .completed
                .as_ref()
                .is_some_and(|entry| entry.src == sentence_prefix)
            {
                return;
            }
            if covered_chars > 0
                && sentence_chars.saturating_sub(covered_chars) < self.tuning.min_step_chars
            {
                return;
            }

            let sub_session_id = SessionId::new();
            let (tx, rx) = oneshot::channel();
            let cancelled = Arc::new(AtomicBool::new(false));
            let src = sentence_prefix.to_string();
            let epoch = st.epoch;
            let fingerprint = ContextFingerprint::of(&st.context);
            let context = Arc::clone(&st.context);
            st.requests_made += 1;
            st.active_sub_session = Some((sub_session_id, Arc::clone(&cancelled)));
            st.in_flight = Some(InFlightPolish {
                sub_session_id,
                src: src.clone(),
                epoch,
                fingerprint,
                done: rx,
                cancelled: Arc::clone(&cancelled),
            });
            Some((sub_session_id, src, tx, cancelled, context))
        };

        if let Some((sub_session_id, src, tx, cancelled, context)) = job {
            let polisher = Arc::clone(&self.polisher);
            self.spawner.spawn(Box::pin(async move {
                if cancelled.load(Ordering::Acquire) {
                    return;
                }
                let result = polisher
                    .polish(sub_session_id, context, src, Arc::new(DiscardedSink))
                    .await;
                if !cancelled.load(Ordering::Acquire) {
                    let _ = tx.send(result);
                }
            }));
        }
    }

    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        let to_cancel = {
            let mut st = self.state.lock().expect("live polish lock poisoned");
            st.closed = true;
            st.in_flight.take();
            st.active_sub_session.take()
        };
        self.cancel_notify.notify_waiters();
        if let Some((sub_id, cancelled)) = to_cancel {
            cancelled.store(true, Ordering::Release);
            let polisher = Arc::clone(&self.polisher);
            self.spawner.spawn(Box::pin(async move {
                let _ = polisher.cancel(sub_id).await;
            }));
        }
    }

    /// Resolves how `finish_inner` should polish `final_text` given live-polished
    /// work already completed or in flight, validating against `final_context`
    /// (including `before_polish`-refreshed `prior_turns`) and honoring cancellation.
    pub(crate) async fn resolve_at_stop(
        &self,
        final_text: &str,
        final_context: &DictationContext,
    ) -> LivePolishResolution {
        if self.is_cancelled() {
            return LivePolishResolution::Cancelled;
        }
        let final_trimmed = final_text.trim();
        if final_trimmed.is_empty() || !Self::eligible(final_context) {
            let to_cancel = {
                let mut st = self.state.lock().expect("live polish lock poisoned");
                st.closed = true;
                st.in_flight.take();
                st.active_sub_session.take()
            };
            if let Some((sub_id, cancelled)) = to_cancel {
                cancelled.store(true, Ordering::Release);
                let _ = self.polisher.cancel(sub_id).await;
            }
            return if self.is_cancelled() {
                LivePolishResolution::Cancelled
            } else {
                LivePolishResolution::FullPolish
            };
        }
        let final_fp = ContextFingerprint::of(final_context);

        let (mut completed, in_flight, broken, closed, current_epoch) = {
            let mut st = self.state.lock().expect("live polish lock poisoned");
            let was_closed = st.closed;
            st.closed = true;
            (
                st.completed.take(),
                st.in_flight.take(),
                st.broken,
                was_closed,
                st.epoch,
            )
        };

        if self.is_cancelled() {
            if let Some(flight) = in_flight {
                flight.cancelled.store(true, Ordering::Release);
                let _ = self.polisher.cancel(flight.sub_session_id).await;
            }
            return LivePolishResolution::Cancelled;
        }

        if broken || closed {
            if let Some(flight) = in_flight {
                flight.cancelled.store(true, Ordering::Release);
                let _ = self.polisher.cancel(flight.sub_session_id).await;
            }
            return LivePolishResolution::FullPolish;
        }

        // If an in-flight polish matches current epoch, fingerprint, and prefix,
        // await it cooperatively with `self.cancelled()` so cancellation never blocks.
        if let Some(flight) = in_flight {
            if flight.epoch == current_epoch
                && flight.fingerprint == final_fp
                && matches_sentence_prefix(final_trimmed, &flight.src)
            {
                let awaited = tokio::select! {
                    biased;
                    _ = self.cancelled() => None,
                    res = flight.done => Some(res),
                };
                {
                    let mut st = self.state.lock().expect("live polish lock poisoned");
                    if st
                        .active_sub_session
                        .as_ref()
                        .is_some_and(|(id, _)| *id == flight.sub_session_id)
                    {
                        st.active_sub_session = None;
                    }
                }
                match awaited {
                    Some(Ok(Ok(output))) if !output.text.trim().is_empty() => {
                        completed = Some(LivePolishEntry {
                            src: flight.src,
                            epoch: flight.epoch,
                            fingerprint: flight.fingerprint,
                            output,
                        });
                    }
                    None => {
                        flight.cancelled.store(true, Ordering::Release);
                        let _ = self.polisher.cancel(flight.sub_session_id).await;
                        return LivePolishResolution::Cancelled;
                    }
                    _ => {}
                }
            } else {
                flight.cancelled.store(true, Ordering::Release);
                {
                    let mut st = self.state.lock().expect("live polish lock poisoned");
                    if st
                        .active_sub_session
                        .as_ref()
                        .is_some_and(|(id, _)| *id == flight.sub_session_id)
                    {
                        st.active_sub_session = None;
                    }
                }
                let _ = self.polisher.cancel(flight.sub_session_id).await;
            }
        }

        if self.is_cancelled() {
            return LivePolishResolution::Cancelled;
        }

        let Some(entry) = completed else {
            return LivePolishResolution::FullPolish;
        };
        if entry.epoch != current_epoch || entry.fingerprint != final_fp {
            return LivePolishResolution::FullPolish;
        }

        let Some(remainder) = strip_sentence_prefix(final_trimmed, &entry.src) else {
            return LivePolishResolution::FullPolish;
        };

        if remainder.is_empty() {
            log::info!(
                "[live-polish] exact hit at Stop (chars={}): skipping post-stop LLM call",
                final_trimmed.chars().count()
            );
            return LivePolishResolution::Complete(entry.output);
        }

        let (kept_prefix, separator, reclean_tail) =
            split_trailing_sentences(&entry.output.text, self.tuning.reclean_sentences);
        if kept_prefix.is_empty() {
            return LivePolishResolution::FullPolish;
        }

        let tail_input = join_polish_fragments(&reclean_tail, remainder);
        log::info!(
            "[live-polish] prefix hit at Stop (kept_chars={} reclean_tail_chars={} new_tail_chars={})",
            kept_prefix.chars().count(),
            reclean_tail.chars().count(),
            remainder.chars().count()
        );
        LivePolishResolution::PolishTail {
            kept_prefix,
            separator,
            tail_input,
        }
    }
}

/// Joins `kept_prefix` and newly polished `tail`, preserving an explicit boundary
/// `separator` (such as `\n\n` or list indentation) when non-empty.
pub(crate) fn join_with_separator(left: &str, separator: &str, right: &str) -> String {
    let left = left.trim_end();
    let right = right.trim_start();
    if left.is_empty() {
        return right.to_string();
    }
    if right.is_empty() {
        return left.to_string();
    }
    if !separator.is_empty() {
        format!("{left}{separator}{right}")
    } else {
        join_polish_fragments(left, right)
    }
}

/// Joins `kept_prefix` and newly polished `tail` with appropriate spacing.
pub(crate) fn join_polish_fragments(left: &str, right: &str) -> String {
    let left = left.trim_end();
    let right = right.trim_start();
    if left.is_empty() {
        return right.to_string();
    }
    if right.is_empty() {
        return left.to_string();
    }
    let last = left.chars().next_back();
    let first = right.chars().next();
    let needs_space = match (last, first) {
        (Some(l), Some(r)) => {
            let l_ascii =
                l.is_ascii_alphanumeric() || matches!(l, '.' | '!' | '?' | ',' | ';' | ':');
            let r_ascii = r.is_ascii_alphanumeric();
            l_ascii && r_ascii
        }
        _ => false,
    };
    if needs_space {
        format!("{left} {right}")
    } else {
        format!("{left}{right}")
    }
}

/// Returns the longest trimmed prefix of `text` that ends at a sentence boundary.
pub(crate) fn complete_sentence_prefix(text: &str) -> Option<&str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let ends = sentence_end_offsets(trimmed);
    let last = *ends.last()?;
    let prefix = trimmed[..last].trim();
    (!prefix.is_empty()).then_some(prefix)
}

fn matches_sentence_prefix(final_trimmed: &str, src: &str) -> bool {
    strip_sentence_prefix(final_trimmed, src).is_some()
}

fn strip_sentence_prefix<'a>(final_trimmed: &'a str, src: &str) -> Option<&'a str> {
    let rest = final_trimmed.strip_prefix(src)?;
    if rest.is_empty() {
        return Some("");
    }
    let src_ends_cjk_or_punct = src
        .chars()
        .next_back()
        .is_some_and(|ch| !ch.is_ascii_alphanumeric());
    if src_ends_cjk_or_punct || rest.starts_with(char::is_whitespace) {
        Some(rest.trim())
    } else {
        None
    }
}

/// Splits `polished` into `(kept_prefix, boundary_whitespace, trailing_reclean_sentences)`
/// where the trailing part contains the last `reclean_count` sentences and
/// `boundary_whitespace` preserves paragraph breaks / indentation.
pub(crate) fn split_trailing_sentences(
    polished: &str,
    reclean_count: usize,
) -> (String, String, String) {
    let trimmed = polished.trim();
    if trimmed.is_empty() || reclean_count == 0 {
        return (trimmed.to_string(), String::new(), String::new());
    }
    let ends = sentence_end_offsets(trimmed);
    let mut boundaries = Vec::with_capacity(ends.len() + 1);
    boundaries.push(0);
    for &end in &ends {
        if end < trimmed.len() {
            boundaries.push(end);
        }
    }
    if boundaries.len() <= reclean_count {
        return (String::new(), String::new(), trimmed.to_string());
    }
    let split_at = boundaries[boundaries.len() - reclean_count];
    let left_raw = &trimmed[..split_at];
    let right_raw = &trimmed[split_at..];
    let left_trimmed = left_raw.trim_end();
    let right_trimmed = right_raw.trim_start();
    let ws_left = &left_raw[left_trimmed.len()..];
    let ws_right = &right_raw[..right_raw.len() - right_trimmed.len()];
    let separator = format!("{ws_left}{ws_right}");
    (
        left_trimmed.to_string(),
        separator,
        right_trimmed.to_string(),
    )
}

fn sentence_end_offsets(text: &str) -> Vec<usize> {
    let mut offsets = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut i = 0;
    while i < chars.len() {
        let (byte_idx, ch) = chars[i];
        let is_cjk_end = matches!(ch, '。' | '！' | '？' | '\n' | '…');
        let is_ascii_end = matches!(ch, '!' | '?')
            || (ch == '.'
                && chars.get(i + 1).is_none_or(|(_, next)| {
                    next.is_whitespace() || matches!(next, '"' | '\'' | ')' | '”')
                })
                && !is_decimal_or_abbrev(text, byte_idx));
        if is_cjk_end || is_ascii_end {
            let mut j = i + 1;
            while j < chars.len()
                && matches!(
                    chars[j].1,
                    '。' | '！' | '？' | '!' | '?' | '.' | '…' | '"' | '”' | '\'' | '）' | ')'
                )
            {
                j += 1;
            }
            let end_byte = chars.get(j).map_or(text.len(), |(b, _)| *b);
            offsets.push(end_byte);
            i = j;
            continue;
        }
        i += 1;
    }
    offsets
}

fn is_decimal_or_abbrev(text: &str, dot_byte: usize) -> bool {
    let before = &text[..dot_byte];
    let word = before.split_whitespace().next_back().unwrap_or("");
    if word.chars().all(|c| c.is_ascii_digit()) && !word.is_empty() {
        if text[dot_byte + 1..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
        {
            return true;
        }
    }
    matches!(
        word.to_ascii_lowercase().as_str(),
        "mr" | "mrs" | "ms" | "dr" | "prof" | "sr" | "jr" | "vs" | "etc" | "e.g" | "i.e"
    )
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

    struct FakePolisher {
        calls: Arc<AtomicUsize>,
        cancel_calls: Arc<AtomicUsize>,
        gate: Option<Arc<Notify>>,
    }

    impl TextPolisher for FakePolisher {
        fn polish(
            &self,
            _session_id: SessionId,
            _context: Arc<DictationContext>,
            raw_text: String,
            _partials: Arc<dyn TextStreamSink>,
        ) -> BoxFuture<'static, Result<PolishOutput, BackendError>> {
            self.calls.fetch_add(1, Ordering::AcqRel);
            let gate = self.gate.clone();
            Box::pin(async move {
                if let Some(gate) = gate {
                    gate.notified().await;
                }
                Ok(PolishOutput::text(format!("[P]{raw_text}")))
            })
        }

        fn cancel(&self, _session_id: SessionId) -> BoxFuture<'static, Result<(), BackendError>> {
            self.cancel_calls.fetch_add(1, Ordering::AcqRel);
            Box::pin(async { Ok(()) })
        }
    }

    fn polish_enabled_context() -> Arc<DictationContext> {
        let mut ctx = DictationContext::default();
        ctx.polish.mode = crate::types::PolishMode::Structured;
        Arc::new(ctx)
    }

    #[test]
    fn split_trailing_sentences_preserves_paragraph_newline_separator() {
        let text = "第一段完成。\n\n第二段定在周二。第三段确认。";
        let (kept, sep, tail) = split_trailing_sentences(text, 2);
        assert_eq!(kept, "第一段完成。");
        assert_eq!(sep, "\n\n");
        assert_eq!(tail, "第二段定在周二。第三段确认。");
        assert_eq!(
            join_with_separator(&kept, &sep, "第二段改为周四。"),
            "第一段完成。\n\n第二段改为周四。"
        );
    }

    #[test]
    fn complete_sentence_prefix_skips_incomplete_tail_and_decimals() {
        assert_eq!(
            complete_sentence_prefix("版本 2.0.5 发布了。正在说下一半"),
            Some("版本 2.0.5 发布了。")
        );
        assert_eq!(complete_sentence_prefix("还没有句号的话"), None);
    }

    #[tokio::test]
    async fn live_polish_respects_polish_skip_max_chars() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut ctx = (*polish_enabled_context()).clone();
        ctx.polish.polish_skip_max_chars = 30;
        let ctx = Arc::new(ctx);
        let coord = LivePolishCoordinator::new(
            Arc::new(FakePolisher {
                calls: Arc::clone(&calls),
                cancel_calls: Arc::new(AtomicUsize::new(0)),
                gate: None,
            }),
            Arc::new(TokioSpawner),
            Arc::clone(&ctx),
            LivePolishTuning::default(),
        );
        coord.on_partial_transcript("今天下午三点开会讨论项目进度安排。");
        tokio::task::yield_now().await;
        assert_eq!(
            calls.load(Ordering::Acquire),
            0,
            "short text below polish_skip_max_chars must not trigger live polish"
        );
    }

    #[tokio::test]
    async fn live_polish_invalidates_cache_when_before_polish_refreshes_prior_turns() {
        let calls = Arc::new(AtomicUsize::new(0));
        let ctx_start = polish_enabled_context();
        let coord = LivePolishCoordinator::new(
            Arc::new(FakePolisher {
                calls: Arc::clone(&calls),
                cancel_calls: Arc::new(AtomicUsize::new(0)),
                gate: None,
            }),
            Arc::new(TokioSpawner),
            Arc::clone(&ctx_start),
            LivePolishTuning::default(),
        );
        let text = "接下来介绍它的第二个创新点。";
        coord.on_partial_transcript(text);

        let mut refreshed = (*ctx_start).clone();
        refreshed.polish.prior_turns.push(
            crate::dictation_context::PolishHistoryTurn {
                raw_text: "我们命名项目为 Surfel-CPD".into(),
                polished_text: "我们把项目命名为 Surfel-CPD。".into(),
            },
        );
        let res = coord.resolve_at_stop(text, &refreshed).await;
        assert_eq!(
            res,
            LivePolishResolution::FullPolish,
            "refreshed prior_turns must invalidate cached live polish"
        );
    }

    #[tokio::test]
    async fn live_polish_cancel_unblocks_in_flight_resolve_at_stop() {
        let calls = Arc::new(AtomicUsize::new(0));
        let cancel_calls = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(Notify::new());
        let ctx = polish_enabled_context();
        let coord = Arc::new(LivePolishCoordinator::new(
            Arc::new(FakePolisher {
                calls: Arc::clone(&calls),
                cancel_calls: Arc::clone(&cancel_calls),
                gate: Some(Arc::clone(&gate)),
            }),
            Arc::new(TokioSpawner),
            Arc::clone(&ctx),
            LivePolishTuning::default(),
        ));
        let text = "今天下午三点开会讨论项目进度安排。";
        coord.on_partial_transcript(text);
        tokio::task::yield_now().await;

        let coord_cancel = Arc::clone(&coord);
        tokio::spawn(async move {
            tokio::task::yield_now().await;
            coord_cancel.cancel();
        });

        let res = coord.resolve_at_stop(text, &ctx).await;
        assert_eq!(res, LivePolishResolution::Cancelled);
        assert!(cancel_calls.load(Ordering::Acquire) >= 1);
    }

    #[tokio::test]
    async fn live_polish_pre_cancelled_before_resolve_returns_cancelled() {
        let ctx = polish_enabled_context();
        let coord = LivePolishCoordinator::new(
            Arc::new(FakePolisher {
                calls: Arc::new(AtomicUsize::new(0)),
                cancel_calls: Arc::new(AtomicUsize::new(0)),
                gate: None,
            }),
            Arc::new(TokioSpawner),
            Arc::clone(&ctx),
            LivePolishTuning::default(),
        );
        coord.cancel();
        let res = coord
            .resolve_at_stop("今天下午三点开会讨论项目进度安排。", &ctx)
            .await;
        assert_eq!(res, LivePolishResolution::Cancelled);
    }

    #[tokio::test]
    async fn live_polish_exact_hit_reuses_result_without_extra_call() {
        let calls = Arc::new(AtomicUsize::new(0));
        let ctx = polish_enabled_context();
        let coord = LivePolishCoordinator::new(
            Arc::new(FakePolisher {
                calls: Arc::clone(&calls),
                cancel_calls: Arc::new(AtomicUsize::new(0)),
                gate: None,
            }),
            Arc::new(TokioSpawner),
            Arc::clone(&ctx),
            LivePolishTuning::default(),
        );
        let text = "今天下午三点开会讨论项目进度安排。";
        coord.on_partial_transcript(text);
        let res = coord.resolve_at_stop(text, &ctx).await;
        match res {
            LivePolishResolution::Complete(output) => {
                assert_eq!(output.text, format!("[P]{text}"));
            }
            other => panic!("expected Complete, got {other:?}"),
        }
        assert_eq!(calls.load(Ordering::Acquire), 1);
    }

    #[tokio::test]
    async fn live_polish_prefix_hit_recleans_trailing_sentences_with_new_tail() {
        let calls = Arc::new(AtomicUsize::new(0));
        let ctx = polish_enabled_context();
        let coord = LivePolishCoordinator::new(
            Arc::new(FakePolisher {
                calls: Arc::clone(&calls),
                cancel_calls: Arc::new(AtomicUsize::new(0)),
                gate: None,
            }),
            Arc::new(TokioSpawner),
            Arc::clone(&ctx),
            LivePolishTuning {
                min_chars: 6,
                min_step_chars: 6,
                reclean_sentences: 1,
                max_requests: 6,
            },
        );
        let prefix = "第一句已经说完了。第二句定在周二。";
        coord.on_partial_transcript(prefix);
        let full = "第一句已经说完了。第二句定在周二。不对，改成周四。";
        let res = coord.resolve_at_stop(full, &ctx).await;
        match res {
            LivePolishResolution::PolishTail {
                kept_prefix,
                tail_input,
                ..
            } => {
                assert_eq!(kept_prefix, "[P]第一句已经说完了。");
                assert_eq!(tail_input, "第二句定在周二。不对，改成周四。");
            }
            other => panic!("expected PolishTail, got {other:?}"),
        }
    }
}
