//! Incremental detokenisation and stop detection.
//!
//! A stop is a **token sequence** or a **string**.  Both have to survive a stop
//! that is split across token boundaries, and neither may leak into the text the
//! client sees, so this module works on raw bytes and holds back the tail that
//! could still turn into a stop:
//!
//! * every emitted token's bytes are appended to a buffer;
//! * a stop is a **suffix** of the buffer (bytes, not characters — a stop string
//!   is complete UTF-8, so a byte-level suffix match cannot fire on a partial
//!   character);
//! * what is handed to the client is the buffer up to the last point that is
//!   both a UTF-8 boundary and not a prefix of any stop.
//!
//! The holdback is what makes streaming safe: with `stop = ["\n\n"]`, the token
//! that carries the first `\n` is not sent until the next token shows whether a
//! second `\n` follows.

use std::sync::Arc;

use tenyak_tokenizer::Tokenizer;

/// What ends a request.
#[derive(Clone, Debug, Default)]
pub struct StopSpec {
    /// Token-id sequences that end the response.
    pub token_seqs: Vec<Vec<u32>>,
    /// Strings that end the response.
    pub texts: Vec<String>,
    /// Keep the stop itself in the output instead of trimming it.
    pub include_stop: bool,
}

impl StopSpec {
    pub fn is_empty(&self) -> bool {
        self.token_seqs.is_empty() && self.texts.is_empty()
    }
}

/// Which kind of stop fired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopKind {
    TokenSeq,
    Text,
}

/// A stop that fired: what kind, and how many bytes of the buffer it covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StopHit {
    pub kind: StopKind,
    /// Bytes at the end of the buffer that belong to the stop.
    pub bytes: usize,
}

/// Turns tokens into text, one token at a time, with stop detection.
pub struct StreamDecoder {
    tok: Arc<Tokenizer>,
    stops: StopSpec,
    tokens: Vec<u32>,
    bytes: Vec<u8>,
    /// How many bytes have been handed out as deltas.
    emitted: usize,
    hit: Option<StopHit>,
    /// Whether string stops are active in the current segment.  Reasoning
    /// segments detokenise and stream normally but only token stops can end
    /// them.
    text_stops_enabled: bool,
}

impl StreamDecoder {
    pub fn new(tok: Arc<Tokenizer>, stops: StopSpec) -> Self {
        StreamDecoder {
            tok,
            stops,
            tokens: Vec::new(),
            bytes: Vec::new(),
            emitted: 0,
            hit: None,
            text_stops_enabled: true,
        }
    }

    /// Enable or disable string-stop matching for the current segment.
    pub fn set_text_stops(&mut self, enabled: bool) {
        self.text_stops_enabled = enabled;
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn stop(&self) -> Option<StopHit> {
        self.hit
    }

    /// The stop string that fired, when one did (Anthropic's `stop_sequence`).
    pub fn stop_text(&self) -> Option<&str> {
        let hit = self.hit.filter(|h| h.kind == StopKind::Text)?;
        self.stops
            .texts
            .iter()
            .find(|t| t.len() == hit.bytes && self.bytes.ends_with(t.as_bytes()))
            .map(String::as_str)
    }

    /// Feed one token.
    ///
    /// Returns the text that became safe to send — possibly empty, while a stop
    /// is still possible — and the stop that fired, if one did.  After a stop
    /// the decoder is finished and further pushes are ignored.
    pub fn push(&mut self, token: u32) -> (String, Option<StopHit>) {
        if self.hit.is_some() {
            return (String::new(), self.hit);
        }
        self.tokens.push(token);
        let tb = self.tok.decode_bytes(&[token]);
        self.bytes.extend_from_slice(&tb);

        // ---- did a stop fire? ------------------------------------------
        if let Some(hit) = self.find_stop() {
            self.hit = Some(hit);
            // Everything up to the stop is deliverable; the stop itself is not,
            // unless the caller asked to keep it.
            let keep = if self.stops.include_stop {
                self.bytes.len()
            } else {
                self.bytes.len() - hit.bytes
            };
            let delta = self.take_delta(keep);
            return (delta, self.hit);
        }

        // ---- otherwise hand out what is safe ---------------------------
        // what was handed out is final: only the rest needs scanning
        let complete = self.emitted + utf8_prefix_len(&self.bytes[self.emitted..]);
        let hold = self.holdback(complete);
        let end = complete - hold;
        let delta = self.take_delta(end);
        (delta, None)
    }

    /// The bytes that were held back from the stream, as lossy text.
    ///
    /// Streaming never emits an incomplete UTF-8 sequence or a possible stop
    /// prefix; a complete response has no reason to withhold either, so this
    /// hands the remainder over (invalid bytes become U+FFFD).  Call it once,
    /// when the response is over.
    pub fn take_tail(&mut self) -> String {
        let end = self.text_end();
        if end <= self.emitted {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.bytes[self.emitted..end]).into_owned();
        self.emitted = end;
        s
    }

    /// Flush any held-back tail and reset buffered bytes/tokens for the next
    /// message segment (so stop strings do not match across segment boundaries).
    pub fn flush_segment(&mut self) -> String {
        let tail = self.take_tail();
        if self.hit.is_none() {
            self.tokens.clear();
            self.bytes.clear();
            self.emitted = 0;
        }
        tail
    }

    /// Flush the current segment and set string-stop matching for the next
    /// one (reasoning segments must disable it).  Token stops stay active.
    pub fn flush_segment_for(&mut self, text_stops_enabled: bool) -> String {
        let tail = self.flush_segment();
        if self.hit.is_none() {
            self.text_stops_enabled = text_stops_enabled;
        }
        tail
    }

    fn text_end(&self) -> usize {
        match self.hit {
            Some(hit) if !self.stops.include_stop => self.bytes.len() - hit.bytes,
            _ => self.bytes.len(),
        }
    }

    /// The whole text generated so far, with a fired stop trimmed (or kept).
    pub fn text(&self) -> String {
        let end = self.text_end().min(self.bytes.len());
        String::from_utf8_lossy(&self.bytes[..end]).into_owned()
    }

    fn take_delta(&mut self, end: usize) -> String {
        if end <= self.emitted {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.bytes[self.emitted..end]).into_owned();
        self.emitted = end;
        s
    }

    fn find_stop(&self) -> Option<StopHit> {
        // Token sequences: a suffix of the token list.
        let mut best: Option<StopHit> = None;
        for seq in &self.stops.token_seqs {
            if seq.is_empty() || seq.len() > self.tokens.len() {
                continue;
            }
            if self.tokens[self.tokens.len() - seq.len()..] == seq[..] {
                let bytes = self.tok.decode_bytes(seq).len();
                // A longer match wins; on a tie, the token sequence wins
                // because it is the more precise statement of intent.
                if best.is_none_or(|b| bytes > b.bytes) {
                    best = Some(StopHit {
                        kind: StopKind::TokenSeq,
                        bytes,
                    });
                }
            }
        }
        // Strings: a suffix of the raw bytes, only while active in this phase.
        if self.text_stops_enabled {
            for text in &self.stops.texts {
                let t = text.as_bytes();
                if t.is_empty() || t.len() > self.bytes.len() {
                    continue;
                }
                if self.bytes[self.bytes.len() - t.len()..] == *t {
                    let hit = StopHit {
                        kind: StopKind::Text,
                        bytes: t.len(),
                    };
                    if best.is_none_or(|b| hit.bytes > b.bytes) {
                        best = Some(hit);
                    }
                }
            }
        }
        best
    }

    /// How many bytes at the end of the *complete* prefix could still grow into
    /// a stop, and so must not be sent yet.
    fn holdback(&self, complete: usize) -> usize {
        let mut hold = 0usize;
        let buf = &self.bytes[..complete];
        if self.text_stops_enabled {
            for text in &self.stops.texts {
                let t = text.as_bytes();
                let max = t.len().saturating_sub(1).min(buf.len());
                for k in (1..=max).rev() {
                    if buf[buf.len() - k..] == t[..k] {
                        hold = hold.max(k);
                        break;
                    }
                }
            }
        }
        // A token-sequence stop can also be under way: hold back the bytes of
        // the tokens that form a proper prefix of it.
        for seq in &self.stops.token_seqs {
            if seq.len() < 2 || seq.len() > self.tokens.len() + 1 {
                continue;
            }
            let k = seq.len() - 1;
            if self.tokens[self.tokens.len() - k..] == seq[..k] {
                let bytes = self.tok.decode_bytes(&seq[..k]).len();
                hold = hold.max(bytes.min(buf.len()));
            }
        }
        hold
    }
}

/// The length of the longest prefix of `bytes` that will not change as more
/// bytes arrive: everything but an incomplete UTF-8 sequence at the end.  An
/// invalid sequence is final (`from_utf8_lossy` writes it as U+FFFD), so it
/// does not hold back what follows it.
pub fn utf8_prefix_len(bytes: &[u8]) -> usize {
    let mut i = 0usize;
    loop {
        match std::str::from_utf8(&bytes[i..]) {
            Ok(_) => return bytes.len(),
            Err(e) => match e.error_len() {
                // a sequence cut off by the end: wait for the rest
                None => return i + e.valid_up_to(),
                Some(n) => i += e.valid_up_to() + n,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok() -> Arc<Tokenizer> {
        // The real tokenizer, from the checkpoint's own files.
        crate::test_tok::qwen4()
    }

    fn spec(texts: &[&str]) -> StopSpec {
        StopSpec {
            token_seqs: Vec::new(),
            texts: texts.iter().map(|s| s.to_string()).collect(),
            include_stop: false,
        }
    }

    #[test]
    fn a_stop_spanning_a_token_boundary_is_caught() {
        let t = tok();
        // "STOP" tokenizes to more than one token on this vocabulary.
        let ids = t.encode("hello STOP world");
        let stop_at = ids.len() - t.encode(" world").len();
        let stop_ids = &ids[..stop_at];
        assert!(stop_ids.len() >= 2, "expected STOP to span tokens");
        let stop_text = t.decode(stop_ids);
        assert!(stop_text.ends_with("STOP"));

        let mut d = StreamDecoder::new(t.clone(), spec(&["STOP"]));
        let mut sent = String::new();
        let mut hit = None;
        for &id in &ids[..stop_at] {
            let (delta, h) = d.push(id);
            sent.push_str(&delta);
            if h.is_some() {
                hit = h;
                break;
            }
        }
        assert!(hit.is_some(), "the stop was not detected");
        assert_eq!(hit.unwrap().kind, StopKind::Text);
        assert_eq!(d.text(), "hello ");
        assert_eq!(sent, "hello ", "the stop must not leak into the stream");
        assert_eq!(d.stop_text(), Some("STOP"));
    }

    #[test]
    fn a_partial_stop_is_held_back_then_released() {
        let t = tok();
        let ids = t.encode("a\n\nb");
        let mut d = StreamDecoder::new(t.clone(), spec(&["\n\n"]));
        let mut deltas = Vec::new();
        let mut hit = None;
        for &id in &ids {
            let (delta, h) = d.push(id);
            deltas.push(delta);
            if h.is_some() {
                hit = h;
                break;
            }
        }
        assert!(hit.is_some(), "the stop was not detected");
        assert_eq!(d.text(), "a");
        // No delta may contain a lone "\n": it is held back until the second
        // newline either arrives or does not.
        for d in deltas.iter() {
            assert!(!d.ends_with('\n') || d.is_empty(), "leaked a held-back newline: {d:?}");
        }
    }

    #[test]
    fn a_token_sequence_stop_is_caught() {
        let t = tok();
        let ids = t.encode("hello STOP world");
        let stop_at = ids.len() - t.encode(" world").len();
        // The stop sequence is the tail of the prompt that renders " STOP"; the
        // pre-tokenizer attaches the leading space, so it has to come from the
        // encoded string rather than from `encode("STOP")`.
        let n = t.encode(" STOP").len();
        let stop_ids = ids[stop_at - n..stop_at].to_vec();
        assert_eq!(t.decode(&stop_ids), " STOP");
        let mut d = StreamDecoder::new(
            t.clone(),
            StopSpec {
                token_seqs: vec![stop_ids.clone()],
                texts: Vec::new(),
                include_stop: false,
            },
        );
        let mut hit = None;
        for &id in &ids[..stop_at] {
            let (_, h) = d.push(id);
            if h.is_some() {
                hit = h;
            }
        }
        assert!(hit.is_some());
        assert_eq!(hit.unwrap().kind, StopKind::TokenSeq);
        assert_eq!(d.text(), "hello");
    }

    #[test]
    fn include_stop_keeps_it() {
        let t = tok();
        let ids = t.encode("hi STOP");
        let mut d = StreamDecoder::new(
            t.clone(),
            StopSpec {
                token_seqs: Vec::new(),
                texts: vec!["STOP".into()],
                include_stop: true,
            },
        );
        for &id in &ids {
            d.push(id);
        }
        assert_eq!(d.text(), "hi STOP");
    }

    #[test]
    fn disabled_text_stops_stream_text_but_token_stops_still_fire() {
        let t = tok();
        let ids = t.encode("hello STOP world");
        let stop_at = ids.len() - t.encode(" world").len();
        let mut d = StreamDecoder::new(t.clone(), spec(&["STOP"]));
        d.set_text_stops(false);
        let mut sent = String::new();
        for &id in &ids[..stop_at] {
            let (delta, hit) = d.push(id);
            assert!(hit.is_none(), "text stop fired while disabled");
            sent.push_str(&delta);
        }
        let prefix = t.decode(&ids[..stop_at]);
        assert_eq!(sent, prefix);
        assert_eq!(d.text(), prefix);

        let n = t.encode(" STOP").len();
        let stop_ids = ids[stop_at - n..stop_at].to_vec();
        let mut d = StreamDecoder::new(
            t.clone(),
            StopSpec {
                token_seqs: vec![stop_ids],
                texts: vec!["STOP".into()],
                include_stop: false,
            },
        );
        d.set_text_stops(false);
        let mut hit = None;
        for &id in &ids[..stop_at] {
            let (_, h) = d.push(id);
            if h.is_some() {
                hit = h;
                break;
            }
        }
        assert_eq!(hit.map(|h| h.kind), Some(StopKind::TokenSeq));
    }

    #[test]
    fn utf8_prefix_stops_before_a_split_character() {
        // "é" is 0xC3 0xA9; the buffer ends after the lead byte
        assert_eq!(utf8_prefix_len(b"ab\xC3"), 2);
        assert_eq!(utf8_prefix_len(b"ab\xC3\xA9"), 4);
        assert_eq!(utf8_prefix_len(b"abc"), 3);
        assert_eq!(utf8_prefix_len(b""), 0);
        // an invalid sequence does not hold back what follows (it used to
        // stop a stream's text for good)
        assert_eq!(utf8_prefix_len(b"a\xC3Ab"), 4);
        assert_eq!(utf8_prefix_len(b"\xFFab\xE2\x82"), 3);
        assert_eq!(utf8_prefix_len(b"\x80\x80"), 2);
    }
}
