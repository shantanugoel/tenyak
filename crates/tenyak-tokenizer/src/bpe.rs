//! Byte-level BPE, implemented directly on top of the `tiktoken.model` ranks.
//!
//! This mirrors `tiktoken`'s `CoreBPE`:
//!
//! 1. split the text with the GPT-4/Qwen pre-tokenizer regex,
//! 2. for every piece, merge adjacent byte spans, always taking the pair with
//!    the lowest rank (leftmost first on ties),
//! 3. special tokens are recognised as literal strings and never merged.
//!
//! The vocabulary is stored as raw byte strings, exactly like tiktoken's
//! `mergeable_ranks`, so no GPT-2 byte<->unicode mapping is involved.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use fancy_regex::Regex;

/// The pre-tokenizer regex used by Qwen3/Qwen4 (identical to the one the
/// reference tokenizer passes to `tiktoken.Encoding`).
pub const PAT_STR: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pre-tokenizer regex used by o200k / Inkling-2-Mini.
pub const O200K_PAT_STR: &str = r#"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#;

/// A mergeable BPE vocabulary plus the reserved special tokens.
pub struct CoreBpe {
    /// mergeable token bytes -> rank
    encoder: HashMap<Vec<u8>, u32>,
    /// all token bytes, concatenated; token `i` is `data[offsets[i]..offsets[i+1]]`
    data: Vec<u8>,
    offsets: Vec<u32>,
    /// special token content -> id
    specials: HashMap<String, u32>,
    /// special tokens in id order
    special_list: Vec<(String, u32)>,
    /// Fast mask of leading bytes of all special tokens.
    special_first_bytes: [bool; 256],
    /// Special tokens grouped by their first byte, so scanning text for
    /// control tokens is linear instead of `O(#specials * len)`.
    specials_by_first: HashMap<u8, Vec<usize>>,
    regex: Regex,
}

impl CoreBpe {
    /// Build a `CoreBpe` from mergeable ranks (index == id) and special tokens
    /// using the default [`PAT_STR`] pre-tokenizer regex.
    pub fn new(mergeable: Vec<Vec<u8>>, specials: Vec<(String, u32)>) -> Result<Self, String> {
        Self::with_pattern(mergeable, specials, PAT_STR)
    }

    /// Build a `CoreBpe` from mergeable ranks (index == id), special tokens,
    /// and an explicit pre-tokenizer regex pattern.
    pub fn with_pattern(
        mergeable: Vec<Vec<u8>>,
        specials: Vec<(String, u32)>,
        pattern: &str,
    ) -> Result<Self, String> {
        Self::with_pattern_at(mergeable, specials, pattern, 0)
    }

    /// Like [`Self::with_pattern`], with mergeable rank `i` at token id
    /// `base_id + i` (Mistral's Tekken puts its special tokens first, ids
    /// `0..base_id`, and the mergeable ranks after them).
    pub fn with_pattern_at(
        mergeable: Vec<Vec<u8>>,
        specials: Vec<(String, u32)>,
        pattern: &str,
        base_id: u32,
    ) -> Result<Self, String> {
        if mergeable.is_empty() {
            return Err("empty vocabulary".to_string());
        }
        for b in 0u16..=255 {
            let one = [b as u8];
            if !mergeable.iter().any(|t| t.as_slice() == one.as_slice()) {
                return Err(format!("byte {b} is missing from the vocabulary"));
            }
        }

        let mut encoder: HashMap<Vec<u8>, u32> = HashMap::with_capacity(mergeable.len() * 2);
        for (rank, token) in mergeable.iter().enumerate() {
            let id = base_id
                .checked_add(rank as u32)
                .ok_or_else(|| format!("token id overflows u32 at rank {rank}"))?;
            if encoder.insert(token.clone(), id).is_some() {
                return Err(format!("duplicate token at rank {rank}"));
            }
        }

        let mut special_map: HashMap<String, u32> = HashMap::with_capacity(specials.len());
        let mut special_ids: HashMap<u32, String> = HashMap::with_capacity(specials.len());
        let mut special_list: Vec<(String, u32)> = Vec::with_capacity(specials.len());
        for (content, id) in specials {
            if content.is_empty() {
                return Err("empty special token".to_string());
            }
            if special_map.insert(content.clone(), id).is_some() {
                return Err(format!("duplicate special token {content:?}"));
            }
            special_ids.insert(id, content.clone());
            special_list.push((content, id));
        }
        special_list.sort_by_key(|(_, id)| *id);

        // Index the special tokens by their first byte. Because a valid UTF-8
        // leading byte never appears as a continuation byte, matching on raw
        // bytes always lands on a valid UTF-8 char boundary in the input.
        let mut special_first_bytes = [false; 256];
        let mut specials_by_first: HashMap<u8, Vec<usize>> = HashMap::new();
        for (idx, (content, _)) in special_list.iter().enumerate() {
            let first = content.as_bytes()[0];
            special_first_bytes[first as usize] = true;
            specials_by_first.entry(first).or_default().push(idx);
        }

        // Build the decoder up to the largest declared id. A mergeable token
        // keeps its bytes over a special at the same id (older layouts split
        // overlapping specials out of `mergeable` first); gaps are empty.
        let last_base = base_id
            .checked_add(mergeable.len() as u32 - 1)
            .ok_or_else(|| "token id overflows u32".to_string())?;
        let max_special = special_ids.keys().copied().max();
        let total = last_base.max(max_special.unwrap_or(0)) as usize + 1;
        let mut data: Vec<u8> = Vec::with_capacity(mergeable.len() * 4);
        // `offsets[i]` is the start of token `i`; the last entry is the end of
        // the last token.
        let mut offsets: Vec<u32> = Vec::with_capacity(total + 1);
        offsets.push(0);
        for id in 0..total as u32 {
            let bytes: &[u8] = if id >= base_id && ((id - base_id) as usize) < mergeable.len() {
                &mergeable[(id - base_id) as usize]
            } else if let Some(s) = special_ids.get(&id) {
                s.as_bytes()
            } else {
                b""
            };
            data.extend_from_slice(bytes);
            offsets.push(data.len() as u32);
        }

        let regex = Regex::new(pattern).map_err(|e| format!("invalid pre-tokenizer regex: {e}"))?;

        Ok(CoreBpe {
            encoder,
            data,
            offsets,
            specials: special_map,
            special_list,
            special_first_bytes,
            specials_by_first,
            regex,
        })
    }

    /// Number of tokens in the whole vocabulary (mergeable + special).
    pub fn vocab_size(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Number of mergeable (non-special) tokens.
    pub fn num_base_tokens(&self) -> usize {
        self.encoder.len()
    }

    /// The raw bytes of a token id.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        let id = id as usize;
        if id + 1 >= self.offsets.len() {
            return None;
        }
        Some(&self.data[self.offsets[id] as usize..self.offsets[id + 1] as usize])
    }

    /// The id of a special token, given its literal content.
    pub fn special_id(&self, content: &str) -> Option<u32> {
        self.specials.get(content).copied()
    }

    /// All special tokens as `(content, id)` pairs, sorted by id.
    pub fn special_tokens(&self) -> Vec<(&str, u32)> {
        self.special_list
            .iter()
            .map(|(s, id)| (s.as_str(), *id))
            .collect()
    }

    /// Encode text without recognising special tokens.
    ///
    /// Equivalent to `tiktoken.Encoding.encode(text, disallowed_special=())`
    /// and to `encode_ordinary`.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut start = 0usize;
        for mat in self.regex.find_iter(text) {
            let mat = match mat {
                Ok(m) => m,
                // fancy-regex only errors on pathological backtracking; treat the
                // remainder as ordinary text instead of losing it.
                Err(_) => break,
            };
            let piece = &text[start..mat.end()];
            if !piece.is_empty() {
                out.extend(self.encode_bytes(piece.as_bytes()));
            }
            start = mat.end();
        }
        if start < text.len() {
            out.extend(self.encode_bytes(&text.as_bytes()[start..]));
        }
        out
    }

    /// Encode text, recognising special tokens as single ids.
    ///
    /// Equivalent to `tiktoken.Encoding.encode(text, allowed_special="all")`.
    ///
    /// The text is scanned once for control tokens; the pieces in between are
    /// encoded independently, exactly like tiktoken does.
    pub fn encode_with_specials(&self, text: &str) -> Vec<u32> {
        let bytes = text.as_bytes();
        // Fast path: skip the scan entirely when no special token's first byte appears.
        if !bytes.iter().any(|&b| self.special_first_bytes[b as usize]) {
            return self.encode_ordinary(text);
        }

        // Single pass: collect every control token occurrence.
        let mut matches: Vec<(usize, usize, u32)> = Vec::new();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let Some(rel) = bytes[pos..]
                .iter()
                .position(|&b| self.special_first_bytes[b as usize])
            else {
                break;
            };
            let start = pos + rel;
            let first = bytes[start];
            if let Some(candidates) = self.specials_by_first.get(&first) {
                // tiktoken picks the control token that ends first (leftmost-shortest).
                let mut best: Option<(usize, u32)> = None;
                for &idx in candidates {
                    let (content, id) = &self.special_list[idx];
                    if text[start..].starts_with(content.as_str()) {
                        let end = start + content.len();
                        if best.is_none() || end < best.unwrap().0 {
                            best = Some((end, *id));
                        }
                    }
                }
                if let Some((end, id)) = best {
                    matches.push((start, end, id));
                    pos = end;
                    continue;
                }
            }
            pos = start + 1;
        }

        if matches.is_empty() {
            return self.encode_ordinary(text);
        }

        let mut out = Vec::new();
        let mut start = 0usize;
        for (s, e, id) in matches {
            if s > start {
                out.extend(self.encode_ordinary(&text[start..s]));
            }
            out.push(id);
            start = e;
        }
        if start < text.len() {
            out.extend(self.encode_ordinary(&text[start..]));
        }
        out
    }

    /// Encode one protocol segment.
    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Vec<u32> {
        if allow_special {
            self.encode_with_specials(text)
        } else {
            self.encode_ordinary(text)
        }
    }

    /// Decode ids back to bytes. Unknown ids are skipped.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            if let Some(bytes) = self.token_bytes(id) {
                out.extend_from_slice(bytes);
            }
        }
        out
    }

    /// Decode ids back to text (invalid UTF-8 becomes U+FFFD, like Python's
    /// `bytes.decode("utf-8", "replace")`).
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// Byte-level BPE of a single pre-tokenized piece.
    fn encode_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        if bytes.is_empty() {
            return Vec::new();
        }
        // Fast path: the whole piece is a token.
        if let Some(&id) = self.encoder.get(bytes) {
            return vec![id];
        }

        let n = bytes.len();
        // Part `i` spans `bytes[start[i]..end[i]]`.
        let start: Vec<u32> = (0..n as u32).collect();
        let mut end: Vec<u32> = (1..=n as u32).collect();
        let mut prev: Vec<i32> = (-1..(n as i32 - 1)).collect();
        let mut next: Vec<i32> = (1..=n as i32).collect();
        next[n - 1] = -1;
        let mut alive: Vec<bool> = vec![true; n];
        // Version per part; bumped whenever the pair starting at that part
        // changes, so stale heap entries can be detected.
        let mut version: Vec<u32> = vec![0; n];

        // Heap entries: (rank, left part index, version).
        let mut heap: BinaryHeap<Reverse<(u32, u32, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some(&rank) = self.encoder.get(&bytes[i..i + 2]) {
                heap.push(Reverse((rank, i as u32, 0)));
            }
        }

        while let Some(Reverse((_rank, idx, ver))) = heap.pop() {
            let i = idx as usize;
            if !alive[i] || version[i] != ver {
                continue;
            }
            let j = next[i];
            if j < 0 {
                continue;
            }
            let j = j as usize;

            // Merge part `i` and part `j` into one.
            end[i] = end[j];
            alive[j] = false;
            let k = next[j];
            next[i] = k;
            if k >= 0 {
                prev[k as usize] = i as i32;
            }

            // The pair (prev(i), i) changed.
            if prev[i] >= 0 {
                let p = prev[i] as usize;
                version[p] += 1;
                if let Some(&r) = self.encoder.get(&bytes[start[p] as usize..end[i] as usize]) {
                    heap.push(Reverse((r, p as u32, version[p])));
                }
            }
            // The pair (i, next(i)) changed.
            version[i] += 1;
            if k >= 0 {
                if let Some(&r) = self.encoder.get(&bytes[start[i] as usize..end[k as usize] as usize]) {
                    heap.push(Reverse((r, i as u32, version[i])));
                }
            }
        }

        let mut out = Vec::with_capacity(n);
        let mut i: i32 = 0;
        while i >= 0 {
            let iu = i as usize;
            let span = &bytes[start[iu] as usize..end[iu] as usize];
            let id = self
                .encoder
                .get(span)
                .copied()
                .expect("every byte span is in the vocabulary");
            out.push(id);
            i = next[iu];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_vocab_is_loadable() {
        // A tiny synthetic vocabulary is not enough for CoreBpe::new (it
        // requires all 256 bytes), so only the regex is exercised here.
        let re = Regex::new(PAT_STR).unwrap();
        assert!(re.is_match("hello").unwrap());
        let o200k = Regex::new(O200K_PAT_STR).unwrap();
        assert!(o200k.is_match("can't").unwrap());
    }

    #[test]
    fn generalized_special_tokens_and_tiebreak() {
        let base: Vec<Vec<u8>> = (0u16..=255).map(|b| vec![b as u8]).collect();
        let specials = vec![
            ("<|end|>".to_string(), 256),
            ("[BOS]".to_string(), 257),
            ("§sep§".to_string(), 258),
            ("[B".to_string(), 259),
        ];
        let bpe = CoreBpe::with_pattern(base, specials, O200K_PAT_STR).unwrap();
        assert_eq!(bpe.vocab_size(), 260);
        assert_eq!(bpe.num_base_tokens(), 256);

        // No special first bytes: fast path matches ordinary.
        assert_eq!(bpe.encode_with_specials("hello world"), bpe.encode_ordinary("hello world"));

        // Non-'<' special tokens and UTF-8 multi-byte first bytes work.
        let ids = bpe.encode_with_specials("a§sep§b<|end|>");
        assert_eq!(ids, vec![b'a' as u32, 258, b'b' as u32, 256]);

        // Leftmost-shortest tie-break: "[B" ends before "[BOS]".
        let tie = bpe.encode_with_specials("[BOS]");
        assert_eq!(tie, vec![259, b'O' as u32, b'S' as u32, b']' as u32]);

        // Ordinary mode ignores all special tokens.
        assert_eq!(bpe.encode_ordinary("<|end|>"), b"<|end|>".iter().map(|&b| b as u32).collect::<Vec<_>>());
    }
}
