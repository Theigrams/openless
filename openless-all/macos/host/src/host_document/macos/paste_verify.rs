//! Voxt-inspired macOS post-paste Accessibility verification.
//!
//! Safety guarantees:
//! - Runs `host_document::evaluate_gate` BEFORE ever reading `AXValue` so
//!   password fields, Secure Input, password managers, and terminals are never
//!   read.
//! - Only reads `AXValue` when `AXNumberOfCharacters` is explicitly present and
//!   bounded (`<= 200_000` UTF-16 units).
//! - Requires strong content evidence (`char_count` or `value_digest` change)
//!   to confirm insertion early; selection-only changes return `Unknown` so the
//!   clipboard is never restored prematurely.
//! - Returns `Unknown` whenever post-paste AX reads fail or focus confirmation
//!   is unavailable, preventing false `Unchanged` fallback notices.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

use openless_desktop_host::insertion::clipboard_delivery::PasteVerification;

use super::{
    copy_attr, copy_element_attr, copy_index_attr, copy_selected_range, copy_string_attr,
    evaluate_gate, AXUIElementCreateApplication, AXUIElementSetMessagingTimeout, CFEqual,
    CFRelease, CFTypeRef, GateInputs, SendableElement,
};

const PASTE_AX_TIMEOUT_SECS: f32 = 0.25;
const VERIFY_POLL_INTERVAL: Duration = Duration::from_millis(25);
pub(crate) const DEFAULT_VERIFY_TIMEOUT: Duration = Duration::from_millis(650);
const MAX_DIGEST_UTF16_LEN: usize = 200_000;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct FieldReading {
    char_count: Option<usize>,
    value_digest: Option<u64>,
    selection: Option<(isize, isize)>,
}

impl FieldReading {
    fn is_readable(&self) -> bool {
        self.char_count.is_some() || self.value_digest.is_some()
    }

    /// Strong evidence that text content actually changed (not just caret/selection movement).
    fn content_changed_from(&self, before: &Self) -> bool {
        if let (Some(a), Some(b)) = (before.char_count, self.char_count) {
            if a != b {
                return true;
            }
        }
        if let (Some(a), Some(b)) = (before.value_digest, self.value_digest) {
            if a != b {
                return true;
            }
        }
        false
    }

    fn selection_changed_from(&self, before: &Self) -> bool {
        matches!((before.selection, self.selection), (Some(a), Some(b)) if a != b)
    }
}

pub(crate) struct PasteFieldSnapshot {
    pid: i32,
    element: SendableElement,
    is_secure_field: bool,
    is_native_text_role: bool,
    is_web_editable: bool,
    before: FieldReading,
}

impl PasteFieldSnapshot {
    /// Captures the currently focused AX element of the frontmost app before `⌘V`.
    /// Evaluates the security gate BEFORE reading any field value.
    pub(crate) fn capture_frontmost() -> Option<Self> {
        unsafe {
            let pid = crate::selection::current_front_app_pid()?;
            let bundle_id = crate::selection::bundle_id_for_pid(pid);
            let secure_input = crate::unicode_keystroke::is_secure_input_enabled();

            let app = AXUIElementCreateApplication(pid);
            if app.is_null() {
                return None;
            }
            AXUIElementSetMessagingTimeout(app, PASTE_AX_TIMEOUT_SECS);
            let focused = copy_element_attr(app, b"AXFocusedUIElement\0");
            CFRelease(app as CFTypeRef);
            let focused = focused?;
            AXUIElementSetMessagingTimeout(focused, PASTE_AX_TIMEOUT_SECS);
            let element = SendableElement::retained(focused);
            CFRelease(focused as CFTypeRef);

            let role = copy_string_attr(element.as_ref(), b"AXRole\0");
            let subrole = copy_string_attr(element.as_ref(), b"AXSubrole\0");

            let gate_inputs = GateInputs {
                secure_input,
                bundle_id,
                role: role.clone(),
                subrole: subrole.clone(),
            };
            let gate_block = evaluate_gate(&gate_inputs);
            // Determine secure-field status independently of BlockedApp so a
            // password field inside a password manager (e.g. 1Password) still
            // skips simulated Cmd+V even when BlockedApp short-circuits AX read.
            let is_secure_field = super::super::is_secure_field_inputs(&gate_inputs);
            // Never read AXValue when any security gate blocks this element/app.
            if gate_block.is_some() {
                return Some(Self {
                    pid,
                    element,
                    is_secure_field,
                    is_native_text_role: false,
                    is_web_editable: false,
                    before: FieldReading::default(),
                });
            }

            let is_native_text_role = matches!(
                role.as_deref(),
                Some("AXTextField" | "AXTextArea" | "AXComboBox" | "AXSearchField")
            );
            let has_editable_ancestor = copy_attr(element.as_ref(), b"AXEditableAncestor\0")
                .map(|v| {
                    CFRelease(v);
                    true
                })
                .unwrap_or(false);
            let is_web_editable = role.as_deref() == Some("AXWebArea") || has_editable_ancestor;
            let before = if is_native_text_role && !is_web_editable {
                read_field(element.as_ref())
            } else {
                FieldReading::default()
            };

            Some(Self {
                pid,
                element,
                is_secure_field: false,
                is_native_text_role,
                is_web_editable,
                before,
            })
        }
    }

    pub(crate) fn is_secure_field(&self) -> bool {
        self.is_secure_field
    }

    /// Polls the captured element after `⌘V` up to `timeout`.
    pub(crate) fn verify_after_paste(&self, timeout: Duration) -> PasteVerification {
        if self.is_web_editable || !self.is_native_text_role || !self.before.is_readable() {
            return PasteVerification::Unknown;
        }
        let deadline = Instant::now() + timeout;
        let mut successful_reads = 0usize;
        let mut saw_selection_change = false;
        loop {
            std::thread::sleep(VERIFY_POLL_INTERVAL);
            let after = unsafe { read_field(self.element.as_ref()) };
            if after.is_readable() {
                successful_reads += 1;
            }
            if after.content_changed_from(&self.before) {
                log::debug!("[insertion] post-paste AX verification confirmed content change");
                return PasteVerification::Confirmed;
            }
            if after.selection_changed_from(&self.before) {
                saw_selection_change = true;
            }
            if Instant::now() >= deadline {
                break;
            }
        }

        // If selection moved (weak evidence) or AX reads failed or focus could not
        // be confirmed on the exact same element, treat as Unknown rather than Unchanged.
        if saw_selection_change || successful_reads == 0 {
            return PasteVerification::Unknown;
        }
        if unsafe { focus_is_same_element(self.pid, &self.element) } != Some(true) {
            return PasteVerification::Unknown;
        }

        log::warn!(
            "[insertion] post-paste AX verification saw no change on native text field ({} reads); preserving clipboard",
            successful_reads
        );
        PasteVerification::Unchanged
    }
}

unsafe fn read_field(element: crate::ax::AxUiElementRef) -> FieldReading {
    let char_count = copy_index_attr(element, b"AXNumberOfCharacters\0");
    // Refuse unbounded AXValue reads when AXNumberOfCharacters is absent or huge.
    let value_digest = if char_count.is_some_and(|n| n <= MAX_DIGEST_UTF16_LEN) {
        copy_string_attr(element, b"AXValue\0").map(|val| {
            let mut hasher = DefaultHasher::new();
            val.hash(&mut hasher);
            hasher.finish()
        })
    } else {
        None
    };
    let selection = copy_selected_range(element).map(|r| (r.location, r.length));
    FieldReading {
        char_count,
        value_digest,
        selection,
    }
}

/// Returns `Some(true)` only when we confirmed the frontmost app's focused element
/// is still identical to `original`; `Some(false)` if focus moved; `None` if AX failed.
unsafe fn focus_is_same_element(pid: i32, original: &SendableElement) -> Option<bool> {
    if crate::selection::current_front_app_pid() != Some(pid) {
        return Some(false);
    }
    let app = AXUIElementCreateApplication(pid);
    if app.is_null() {
        return None;
    }
    AXUIElementSetMessagingTimeout(app, PASTE_AX_TIMEOUT_SECS);
    let current = copy_element_attr(app, b"AXFocusedUIElement\0");
    CFRelease(app as CFTypeRef);
    let current = current?;
    let same = CFEqual(current as CFTypeRef, original.as_ref() as CFTypeRef) != 0;
    CFRelease(current as CFTypeRef);
    Some(same)
}
