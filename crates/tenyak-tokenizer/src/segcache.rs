//! Token ids of chat segments seen before.
//!
//! A multi-turn client resends the whole conversation on every request, and
//! the protocol tokenizes it segment by segment, so all but the new turn is
//! work already done.  A segment's ids depend only on its text and on whether
//! control tokens are recognised in it, and the prompt is the plain
//! concatenation, so a hit is exact.  The key is the full text, never a hash.
//!
//! The cache belongs to one [`crate::Tokenizer`], so it cannot serve another
//! vocabulary's ids.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::chat::Segment;

/// Segments shorter than this (bytes) are cheaper to encode than to look up
/// and are not kept.
const MIN_LEN: usize = 64;

#[derive(Default)]
struct Maps {
    ordinary: HashMap<Box<str>, Arc<[u32]>>,
    special: HashMap<Box<str>, Arc<[u32]>>,
    /// Sum over the entries of the text's bytes plus four per id.
    bytes: usize,
}

impl Maps {
    fn of(&mut self, allow_special: bool) -> &mut HashMap<Box<str>, Arc<[u32]>> {
        if allow_special {
            &mut self.special
        } else {
            &mut self.ordinary
        }
    }
}

pub(crate) struct SegmentCache {
    maps: Mutex<Maps>,
    cap_bytes: usize,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl SegmentCache {
    pub(crate) fn new(cap_bytes: usize) -> Self {
        SegmentCache {
            maps: Mutex::default(),
            cap_bytes,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Maps> {
        // Nothing that holds the lock can leave an entry half written.
        self.maps.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The ids of every segment, encoding the ones not held with `encode`.
    pub(crate) fn encode(
        &self,
        segments: &[Segment],
        encode: impl Fn(&str, bool) -> Vec<u32>,
    ) -> Vec<Arc<[u32]>> {
        // One lookup pass, then encode outside the lock, then one insert pass:
        // concurrent requests never wait on each other's BPE.
        let found: Vec<Option<Arc<[u32]>>> = {
            let mut maps = self.lock();
            segments
                .iter()
                .map(|s| {
                    // short segments are never inserted: skip the probe
                    if s.text.len() < MIN_LEN {
                        None
                    } else {
                        maps.of(s.allow_special).get(s.text.as_str()).cloned()
                    }
                })
                .collect()
        };
        let (mut hits, mut misses) = (0u64, 0u64);
        let mut new = Vec::new();
        let ids: Vec<Arc<[u32]>> = segments
            .iter()
            .zip(found)
            .map(|(s, held)| match held {
                Some(ids) => {
                    hits += 1;
                    ids
                }
                None => {
                    let ids: Arc<[u32]> = encode(&s.text, s.allow_special).into();
                    if s.text.len() >= MIN_LEN {
                        misses += 1;
                        new.push((s, ids.clone()));
                    }
                    ids
                }
            })
            .collect();
        self.hits.fetch_add(hits, Ordering::Relaxed);
        self.misses.fetch_add(misses, Ordering::Relaxed);
        if !new.is_empty() {
            let mut maps = self.lock();
            for (s, ids) in new {
                self.insert(&mut maps, &s.text, s.allow_special, ids);
            }
        }
        ids
    }

    fn insert(&self, maps: &mut Maps, text: &str, allow_special: bool, ids: Arc<[u32]>) {
        let size = text.len() + 4 * ids.len();
        // One pasted file must not push everything else out.
        if size > self.cap_bytes / 4 || maps.of(allow_special).contains_key(text) {
            return;
        }
        // Full: start over.  A working set past the cap costs about what no
        // cache costs, and this needs no bookkeeping per hit.
        if maps.bytes + size > self.cap_bytes {
            maps.ordinary.clear();
            maps.special.clear();
            maps.bytes = 0;
        }
        maps.of(allow_special).insert(text.into(), ids);
        maps.bytes += size;
    }

    /// `(hits, misses)` over all lookups of cacheable segments.
    pub(crate) fn stats(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(text: &str, allow_special: bool) -> Segment {
        Segment {
            text: text.to_string(),
            allow_special,
            trainable: false,
            tag: String::new(),
        }
    }

    /// Stand-in tokenizer whose output depends on both arguments.
    fn encode(text: &str, allow_special: bool) -> Vec<u32> {
        let mut ids: Vec<u32> = text.bytes().map(u32::from).collect();
        ids.push(u32::from(allow_special));
        ids
    }

    fn check(cache: &SegmentCache, segments: &[Segment]) {
        let got = cache.encode(segments, encode);
        for (s, ids) in segments.iter().zip(&got) {
            assert_eq!(ids.to_vec(), encode(&s.text, s.allow_special));
        }
    }

    #[test]
    fn the_two_modes_do_not_share_entries() {
        let cache = SegmentCache::new(1 << 20);
        let text = "x".repeat(100);
        let segments = [seg(&text, false), seg(&text, true)];
        check(&cache, &segments);
        check(&cache, &segments);
        assert_eq!(cache.stats(), (2, 2));
    }

    #[test]
    fn short_segments_are_not_kept() {
        let cache = SegmentCache::new(1 << 20);
        let segments = [seg("short", false)];
        check(&cache, &segments);
        check(&cache, &segments);
        assert_eq!(cache.stats(), (0, 0));
        assert_eq!(cache.lock().bytes, 0);
    }

    #[test]
    fn a_duplicate_is_counted_once() {
        let cache = SegmentCache::new(1 << 20);
        let text = "d".repeat(100);
        check(&cache, &[seg(&text, false), seg(&text, false)]);
        assert_eq!(cache.lock().bytes, 100 + 4 * 101);
    }

    #[test]
    fn a_full_cache_starts_over_and_stays_exact() {
        // each entry is 100 + 4 * 101 = 504 bytes: four fit under 2.1 KiB
        let cache = SegmentCache::new(2100);
        let texts: Vec<String> = (b'a'..b'k').map(|c| String::from(c as char).repeat(100)).collect();
        let segments: Vec<Segment> = texts.iter().map(|t| seg(t, false)).collect();
        for s in &segments {
            check(&cache, std::slice::from_ref(s));
            assert!(cache.lock().bytes <= 2100);
        }
        let held = cache.lock().ordinary.len();
        assert!(held < segments.len(), "nothing was ever cleared: {held}");
        check(&cache, &segments);
    }

    #[test]
    fn an_oversized_segment_is_never_held() {
        let cache = SegmentCache::new(2000);
        let big = "b".repeat(200); // 200 + 804 bytes > 2000 / 4
        check(&cache, &[seg(&big, false)]);
        assert_eq!(cache.lock().bytes, 0);
    }

    /// Negative control for every comparison above: the cache really serves
    /// what it holds.
    #[test]
    fn a_wrong_entry_shows() {
        let cache = SegmentCache::new(1 << 20);
        let text = "p".repeat(100);
        let segments = [seg(&text, false)];
        check(&cache, &segments);
        cache.lock().ordinary.insert(text.as_str().into(), Arc::from([1u32]));
        assert_eq!(cache.encode(&segments, encode)[0].to_vec(), vec![1]);
    }

    /// The reference conversations, replayed turn by turn through one cached
    /// tokenizer, must give the uncached ids and boundaries.  A missing
    /// vocabulary or fixture fails the test (nothing here returns early).
    #[test]
    fn cached_conversations_match_uncached() {
        use crate::{chat_request_from_json, ChatOptions, Message, Tokenizer};
        use std::path::Path;

        let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let dir = crate_dir.join("../../refdata/tokenizer-ref");
        let vocab = dir.join("tiktoken.model");
        assert!(
            vocab.is_file(),
            "missing fixture {}: see docs/DEVELOPING.md (\"Where data lives\")",
            vocab.display()
        );
        let load = || {
            Tokenizer::load_as(&dir, crate::ChatFormat::Qwen4)
                .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        };
        let (plain, cached, tiny) =
            (load(), load().with_segment_cache(1 << 20), load().with_segment_cache(4096));
        let fixture_path = crate_dir.join("tests/fixtures/reference.json");
        let fixture = std::fs::read(&fixture_path)
            .unwrap_or_else(|e| panic!("missing fixture {}: {e}", fixture_path.display()));
        let fixture: serde_json::Value = serde_json::from_slice(&fixture).expect("json");

        let compare = |tok: &Tokenizer, messages: &[Message], opts: &ChatOptions, name: &str| {
            let want = plain.apply_chat_template_with_boundaries(messages, opts);
            let got = tok.apply_chat_template_with_boundaries(messages, opts);
            match (want, got) {
                (Ok(want), Ok(got)) => assert_eq!(got, want, "{name}, {} messages", messages.len()),
                (Err(_), Err(_)) => {}
                (want, got) => panic!("{name}: {want:?} vs {got:?}"),
            }
        };
        for chat in fixture["chats"].as_array().expect("chats") {
            let name = chat["name"].as_str().expect("name");
            let (messages, opts) = chat_request_from_json(chat).expect("fixture parses");
            for n in 1..=messages.len() {
                if n == messages.len() || messages[n - 1].role == "user" {
                    compare(&cached, &messages[..n], &opts, name);
                    compare(&tiny, &messages[..n], &opts, name);
                }
            }
        }

        // A growing conversation: turn two must hit what turn one encoded.
        let long = |c: &str| c.repeat(60);
        let messages = [
            Message::new("system", long("You are careful. ")),
            Message::new("user", long("first question ")),
            Message::new("assistant", long("first answer ")),
            Message::new("user", long("second question ")),
        ];
        let opts = ChatOptions::new();
        let cached = load().with_segment_cache(1 << 20);
        compare(&cached, &messages[..2], &opts, "grown");
        let (hits, _) = cached.segment_cache_stats().expect("cache on");
        compare(&cached, &messages, &opts, "grown");
        assert!(cached.segment_cache_stats().expect("cache on").0 > hits, "turn two hit nothing");

        // Negative control: a wrong entry must change the prompt.
        let text = long("first question ");
        let cache = cached.seg_cache.as_ref().expect("cache on");
        let held = cache.lock().ordinary.insert(text.as_str().into(), Arc::from([1u32]));
        assert!(held.is_some(), "the user turn was not cached under its own text");
        assert_ne!(
            cached.apply_chat_template_with_boundaries(&messages, &opts).expect("renders"),
            plain.apply_chat_template_with_boundaries(&messages, &opts).expect("renders"),
        );
    }
}
