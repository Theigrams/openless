//! Voxt-inspired ASR dictionary echo guard and streaming speech-activity tracker.
//!
//! When hotword hints are injected into ASR requests, silent or trailing-noise
//! segments can cause models to hallucinate dictionary terms at the end of the
//! transcript. This module detects isolated trailing sentences composed solely
//! of dictionary terms (preserving natural speech that happens to end with a
//! term) and tracks streaming speech/silence state over 16 kHz mono PCM16.

use std::collections::HashSet;

use crate::silence_auto_stop::{MIN_SPEECH_BLOCKS, SPEECH_LEVEL_THRESHOLD};

const LIST_MARKS: &str = ",，、;；/ \t\n\u{3000}";
const SENTENCE_ENDS: &str = "。.!！?？\n…";
const PCM_BLOCK_BYTES: usize = 320; // 10 ms at 16 kHz mono PCM16
const LEVEL_RMS_GAIN: f32 = 4.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EchoTail {
    /// Byte offset into the original text where the echoed tail begins.
    pub cut_byte: usize,
    /// Matched dictionary terms in original text order.
    pub matched_terms: Vec<String>,
    /// True when at least two distinct dictionary terms appear in the exact
    /// order they were passed in `terms` (a high-confidence prompt echo).
    pub certain: bool,
}

fn fold_char(ch: char) -> char {
    let code = ch as u32;
    let halfwidth = if (0xFF01..=0xFF5E).contains(&code) {
        char::from_u32(code - 0xFEE0).unwrap_or(ch)
    } else {
        ch
    };
    halfwidth.to_lowercase().next().unwrap_or(halfwidth)
}

fn is_latin_word(ch: char) -> bool {
    (ch as u32) < 0x2E80 && (ch.is_alphabetic() || ch.is_numeric())
}

fn skip_back(chars: &[char], mut i: usize, set: &str) -> usize {
    while i > 0 && set.contains(chars[i - 1]) {
        i -= 1;
    }
    i
}

fn match_back(folded: &[char], end: usize, key: &[char]) -> Option<usize> {
    if key.is_empty() {
        return None;
    }
    let mut i = end;
    for k in (0..key.len()).rev() {
        while i > 0 && folded[i - 1].is_whitespace() && k + 1 < key.len() {
            i -= 1;
        }
        if i == 0 || folded[i - 1] != key[k] {
            return None;
        }
        i -= 1;
    }
    if i > 0 && is_latin_word(key[0]) && is_latin_word(folded[i - 1]) {
        return None;
    }
    Some(i)
}

/// Detects an echoed dictionary tail at the end of an ASR transcript.
///
/// Speech that naturally ends with a term (e.g. `"我们用 OpenLess。"`) does not
/// match because the term is not an isolated trailing sentence.
pub(crate) fn detect_echo_tail(text: &str, terms: &[String]) -> Option<EchoTail> {
    if text.trim().is_empty() || terms.is_empty() {
        return None;
    }

    let mut chars = Vec::new();
    let mut byte_offsets = Vec::new();
    for (byte_idx, ch) in text.char_indices() {
        chars.push(ch);
        byte_offsets.push(byte_idx);
    }
    let folded: Vec<char> = chars.iter().copied().map(fold_char).collect();
    let keys: Vec<Vec<char>> = terms
        .iter()
        .map(|term| {
            term.chars()
                .filter(|ch| !ch.is_whitespace())
                .map(fold_char)
                .collect()
        })
        .collect();

    let sep_marks = format!("{LIST_MARKS}{SENTENCE_ENDS}");
    let mut pos = skip_back(&chars, chars.len(), &sep_marks);

    let mut indices = Vec::new();
    let mut valid_cut: Option<usize> = None;
    let mut valid_count = 0usize;

    loop {
        let mut best: Option<(usize, usize)> = None;
        for (idx, key) in keys.iter().enumerate() {
            if let Some(start) = match_back(&folded, pos, key) {
                let better = match best {
                    None => true,
                    Some((prev_idx, _)) => key.len() > keys[prev_idx].len(),
                };
                if better {
                    best = Some((idx, start));
                }
            }
        }
        let Some((best_idx, best_start)) = best else {
            break;
        };
        indices.push(best_idx);
        let c = skip_back(&chars, best_start, " \t\u{3000}");
        if c == 0 || SENTENCE_ENDS.contains(chars[c - 1]) {
            valid_cut = Some(c);
            valid_count = indices.len();
        }
        let next = skip_back(&chars, best_start, &sep_marks);
        if next == best_start {
            break;
        }
        pos = next;
    }

    let cut_char = valid_cut?;
    if valid_count == 0 {
        return None;
    }
    indices.truncate(valid_count);

    let mut certain = indices.len() >= 2;
    let mut found = vec![String::new(); indices.len()];
    for (i, &term_idx) in indices.iter().enumerate() {
        found[indices.len() - 1 - i] = terms[term_idx].clone();
        // Reading backwards from the tail, dictionary order means strictly decreasing indices.
        if i > 0 && term_idx >= indices[i - 1] {
            certain = false;
        }
    }

    let cut_byte = if cut_char == 0 {
        0
    } else if cut_char < byte_offsets.len() {
        byte_offsets[cut_char]
    } else {
        text.len()
    };

    Some(EchoTail {
        cut_byte,
        matched_terms: found,
        certain,
    })
}

/// Strips high-confidence echoed dictionary tails from an ASR transcript.
///
/// Without a second plain (no-hotwords) ASR verification pass, this guard stays
/// conservative to never delete real user enumerations:
/// - When `audio_is_silent` is true (real non-zero mic audio with zero detected
///   speech blocks), any isolated dictionary-term sentence is stripped.
/// - When speech was detected, never wipes the entire transcript (`cut_byte > 0`)
///   and requires at least 3 distinct dictionary terms echoed in exact dictionary
///   order after a completed sentence.
///
/// Returns `(cleaned_text, dropped_term_count)`.
pub(crate) fn strip_hotword_echo(
    text: &str,
    terms: &[String],
    audio_is_silent: bool,
) -> (String, usize) {
    let Some(tail) = detect_echo_tail(text, terms) else {
        return (text.to_string(), 0);
    };
    let should_strip = if audio_is_silent {
        true
    } else {
        tail.certain && tail.cut_byte > 0 && tail.matched_terms.len() >= 3
    };
    if should_strip {
        let kept = text[..tail.cut_byte].trim_end().to_string();
        let dropped = tail.matched_terms.len();
        (kept, dropped)
    } else {
        (text.to_string(), 0)
    }
}

/// Counts non-filler spoken tokens (each CJK char = 1, each Latin/digit word = 1).
#[allow(dead_code)]
pub(crate) fn spoken_tokens(text: &str) -> usize {
    let fillers: HashSet<&'static str> = [
        "嗯", "呃", "啊", "额", "唔", "哦", "噢", "呣", "um", "uh", "hmm", "mm", "ah", "er", "eh",
    ]
    .into_iter()
    .collect();
    let mut count = 0usize;
    let mut word = String::new();
    let flush = |word: &mut String, count: &mut usize| {
        if !word.is_empty() && !fillers.contains(word.to_lowercase().as_str()) {
            *count += 1;
        }
        word.clear();
    };
    for ch in text.chars() {
        if !is_latin_word(ch) && (ch.is_alphabetic() || ch.is_numeric()) {
            flush(&mut word, &mut count);
            let mut buf = [0u8; 4];
            if !fillers.contains(ch.encode_utf8(&mut buf) as &str) {
                count += 1;
            }
        } else if is_latin_word(ch) {
            word.push(ch);
        } else {
            flush(&mut word, &mut count);
        }
    }
    flush(&mut word, &mut count);
    count
}

/// Streaming speech/silence tracker over 16 kHz mono PCM16.
///
/// Tracks whether real speech occurred, how many consecutive silent bytes have
/// elapsed since the last speech block (for pause-triggered speculative Final),
/// and locates low-energy pause boundaries for incremental speech chunking.
#[derive(Debug, Default)]
pub(crate) struct AudioSpeechTracker {
    remainder: Vec<u8>,
    consecutive_speech_blocks: u32,
    has_speech: bool,
    has_nonzero_audio: bool,
    total_bytes: u64,
    silent_bytes_since_speech: u64,
}

impl AudioSpeechTracker {
    pub(crate) fn push(&mut self, pcm: &[u8]) {
        if pcm.is_empty() {
            return;
        }
        self.total_bytes = self.total_bytes.saturating_add(pcm.len() as u64);
        if !self.has_nonzero_audio && pcm.iter().any(|&b| b != 0) {
            self.has_nonzero_audio = true;
        }
        self.remainder.extend_from_slice(pcm);
        let full_blocks = self.remainder.len() / PCM_BLOCK_BYTES;
        for idx in 0..full_blocks {
            let start = idx * PCM_BLOCK_BYTES;
            let block = &self.remainder[start..start + PCM_BLOCK_BYTES];
            let level = crate::external_audio::pcm_i16_le_rms(block) * LEVEL_RMS_GAIN;
            if level >= SPEECH_LEVEL_THRESHOLD {
                self.consecutive_speech_blocks += 1;
                if self.consecutive_speech_blocks >= MIN_SPEECH_BLOCKS {
                    self.has_speech = true;
                    self.silent_bytes_since_speech = 0;
                }
            } else {
                self.consecutive_speech_blocks = 0;
                if self.has_speech {
                    self.silent_bytes_since_speech = self
                        .silent_bytes_since_speech
                        .saturating_add(PCM_BLOCK_BYTES as u64);
                }
            }
        }
        let consumed = full_blocks * PCM_BLOCK_BYTES;
        if consumed > 0 {
            self.remainder.drain(..consumed);
        }
    }

    pub(crate) fn has_speech(&self) -> bool {
        self.has_speech
    }

    /// True when real non-zero audio arrived (not an all-zero synthetic test buffer),
    /// is at least 100 ms long, and contained zero speech blocks.
    pub(crate) fn is_silent_real_audio(&self) -> bool {
        self.has_nonzero_audio && self.total_bytes >= 3_200 && !self.has_speech
    }

    pub(crate) fn silent_ms_since_speech(&self) -> u64 {
        crate::long_recording::duration_ms(self.silent_bytes_since_speech)
    }

    #[allow(dead_code)]
    pub(crate) fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
}

/// Finds the byte offset of the quietest 100 ms window inside the second half of
/// `pcm` (16 kHz mono PCM16) if its RMS stays below the speech threshold.
/// Returns an even byte offset suitable for splitting PCM cleanly at a pause.
pub(crate) fn find_quiet_pause_cut(pcm: &[u8]) -> Option<usize> {
    const WINDOW_BYTES: usize = 3_200; // 100 ms at 16 kHz mono PCM16
    const STEP_BYTES: usize = 640; // 20 ms step
    if pcm.len() < WINDOW_BYTES * 4 {
        return None;
    }
    let search_start = (pcm.len() / 2) & !1;
    let search_end = pcm.len().saturating_sub(WINDOW_BYTES);
    let mut best: Option<(usize, f32)> = None;
    let mut offset = search_start;
    while offset <= search_end {
        let rms = crate::external_audio::pcm_i16_le_rms(&pcm[offset..offset + WINDOW_BYTES]);
        if rms * LEVEL_RMS_GAIN < SPEECH_LEVEL_THRESHOLD {
            let center = (offset + WINDOW_BYTES / 2) & !1;
            if best.is_none_or(|(_, best_rms)| rms < best_rms) {
                best = Some((center, rms));
            }
        }
        offset += STEP_BYTES;
    }
    best.map(|(cut, _)| cut)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(ms: usize, amplitude: f64) -> Vec<u8> {
        (0..ms * 16)
            .flat_map(|i| {
                let phase = i as f64 * 2.0 * std::f64::consts::PI * 220.0 / 16_000.0;
                ((phase.sin() * amplitude) as i16).to_le_bytes()
            })
            .collect()
    }

    #[test]
    fn strips_high_confidence_three_term_echo_after_speech_and_preserves_short_enumerations() {
        let terms = vec!["OpenLess".into(), "SGLang".into(), "Voxt".into()];
        let (cleaned, dropped) =
            strip_hotword_echo("今天天气不错。OpenLess, SGLang, Voxt。", &terms, false);
        assert_eq!(cleaned, "今天天气不错。");
        assert_eq!(dropped, 3);

        // Real user speech listing 2 dictionary terms must NOT be deleted.
        let (kept_whole, dropped_whole) = strip_hotword_echo("OpenLess，SGLang。", &terms, false);
        assert_eq!(kept_whole, "OpenLess，SGLang。");
        assert_eq!(dropped_whole, 0);

        let (kept_two, dropped_two) =
            strip_hotword_echo("今天测试两个项目。OpenLess，SGLang。", &terms, false);
        assert_eq!(kept_two, "今天测试两个项目。OpenLess，SGLang。");
        assert_eq!(dropped_two, 0);
    }

    #[test]
    fn preserves_natural_sentence_ending_with_dictionary_term() {
        let terms = vec!["OpenLess".into(), "Voxt".into()];
        let (cleaned, dropped) = strip_hotword_echo("我们正在用 OpenLess。", &terms, false);
        assert_eq!(cleaned, "我们正在用 OpenLess。");
        assert_eq!(dropped, 0);
    }

    #[test]
    fn single_term_sentence_kept_when_speech_present_but_dropped_when_silent() {
        let terms = vec!["OpenLess".into()];
        let (kept, dropped) = strip_hotword_echo("OpenLess。", &terms, false);
        assert_eq!(kept, "OpenLess。");
        assert_eq!(dropped, 0);

        let (stripped, dropped_silent) = strip_hotword_echo("OpenLess。", &terms, true);
        assert_eq!(stripped, "");
        assert_eq!(dropped_silent, 1);
    }

    #[test]
    fn speech_tracker_distinguishes_silence_and_pause_duration() {
        let mut tracker = AudioSpeechTracker::default();
        tracker.push(&tone(300, 30.0)); // low background hum, non-zero but below speech threshold
        assert!(!tracker.has_speech());
        assert!(tracker.is_silent_real_audio());

        tracker.push(&tone(200, 8_000.0)); // speech
        assert!(tracker.has_speech());
        assert!(!tracker.is_silent_real_audio());
        assert_eq!(tracker.silent_ms_since_speech(), 0);

        tracker.push(&tone(600, 20.0)); // trailing pause
        assert!(tracker.silent_ms_since_speech() >= 580);
    }

    #[test]
    fn find_quiet_pause_cut_locates_pause_in_second_half() {
        let mut pcm = tone(1_500, 8_000.0);
        let pause_start = pcm.len();
        pcm.extend(tone(400, 10.0));
        let pause_end = pcm.len();
        pcm.extend(tone(400, 8_000.0));

        let cut = find_quiet_pause_cut(&pcm).expect("pause cut should be found");
        assert!(cut >= pause_start && cut <= pause_end);
        assert_eq!(cut % 2, 0);
    }
}
