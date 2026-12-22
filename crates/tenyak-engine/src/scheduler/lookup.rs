//! Prompt-lookup drafting (#61): draft the tokens that followed the last
//! time this context's latest few tokens occurred.
//!
//! An agent turn that edits or rewrites a file mostly *copies* it: the model
//! quotes the `read_file` result back inside a `str_replace` or `write_file`
//! call.  A point-mass draft taken from the request's own history costs a host
//! table lookup, and verifying up to 15 of its tokens in one 16-row forward
//! (single-stream: the model drafters stop at 7) is what pays.  Verification
//! stays exact: a draft row is accepted only if the request's own `pick`
//! returns that token, so the committed tokens are the plain decode's whatever
//! is drafted; only speed depends on this file.
//!
//! One [`Lookup`] per request, on the host, independent of the prefix cache
//! (which keeps `fed` only for some requests).  History is the prompt as
//! admitted (cached prefix included) plus the generated tokens.  The index is
//! a hash of every 4-gram -> its latest position, with a chain to the previous
//! one with the same hash; it is built on the first proposal and extended
//! incrementally by [`Lookup::sync`], so there is no hook in the commit paths.

use std::sync::OnceLock;

/// Tokens hashed for the index; also the least a match can be.
const NGRAM: usize = 4;
/// Candidates examined per proposal (newest first).
const CHAIN: usize = 16;
/// A match is extended backwards this far at most.
pub(super) const MAX_MATCH: usize = 64;
/// Buckets of the table: a power of two, at most this many (2 MiB): chains
/// absorb the load, so it never has to grow (and rehash) mid-decode.
const MAX_BUCKETS: usize = 1 << 19;
const MIN_BUCKETS: usize = 1 << 12;

/// Decay of the acceptance statistics per observation.
const DECAY: f32 = 0.9;

/// Prompt lookup's configuration (`TENYAK_LOOKUP*`, see `docs/CONFIG.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LookupCfg {
    /// Draft from the request's own history where it repeats.
    pub on: bool,
    /// The shortest match (in tokens, at least 4) that proposes a draft.
    pub min: usize,
    /// The longest lookup draft (clamped to the engine's logits rows and the
    /// verify width: `ROW_INVARIANT_MAX_T` = 16 rows in all).
    pub k: usize,
    /// A match this long is used without weighing it against the model's draft.
    pub strong: usize,
    /// One sequence alone verifies its whole proposal instead of the width
    /// the planner picks (verification: it makes the check reach 16-row
    /// verifies on a model whose lookup acceptance is low).
    pub full_width: bool,
}

impl LookupCfg {
    /// Lookup off, with the sizes the request's drafts have when it is on: a match of 6 tokens
    /// proposes up to 15, which fills the verify window with its input row (the best of the grid
    /// in `docs/research/README.md`, "Prompt lookup inside the 16-row verify").
    pub const OFF: Self = Self { on: false, min: 6, k: crate::ROW_INVARIANT_MAX_T - 1, strong: 16, full_width: false };

    /// [`Self::OFF`], switched by `TENYAK_LOOKUP` or, when that is unset, by the model's default.
    pub fn from_env(arch: tenyak_model::ModelArch) -> Self {
        Self::resolve(arch, std::env::var("TENYAK_LOOKUP").ok().as_deref())
    }

    pub(super) fn resolve(arch: tenyak_model::ModelArch, value: Option<&str>) -> Self {
        let default = arch.caps().prompt_lookup == tenyak_model::PromptLookup::Default;
        Self { on: value.map_or(default, |v| v != "0"), ..Self::OFF }
    }
}

/// Experimental opt-in: stitch a history continuation onto a DFlash2 draft
/// (`TENYAK_LOOKUP_STITCH=1`; requires `TENYAK_LOOKUP` and DFlash2).
pub(super) fn stitch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TENYAK_LOOKUP_STITCH").as_deref() == Ok("1"))
}

const _: () = assert!(LookupCfg::OFF.min >= NGRAM);

#[derive(Clone)]
pub(crate) struct Proposal {
    pub toks: Vec<u32>,
    /// How many tokens before the draft equal the context's suffix (<= `MAX_MATCH`).
    pub match_len: usize,
}

#[derive(Clone)]
pub(crate) struct Lookup {
    hist: Vec<u32>,
    /// Positions `< indexed` are in the index.
    indexed: usize,
    /// `generated[..synced_gen]` is already in `hist`.
    synced_gen: usize,
    /// hash bucket -> latest start position + 1 (0: empty).
    head: Vec<u32>,
    /// position -> previous position with the same bucket + 1.
    prev: Vec<u32>,
    mask: usize,
    /// Decayed counts: lookup tokens accepted, and drafts tried
    /// (`min(accepted + 1, drafted)` per step: the number of rows that could
    /// have been rejected), so `acc / tried` is the per-token acceptance of a
    /// truncated geometric run without the bias of averaging per-step ratios.
    acc: f32,
    tried: f32,
    /// EMA of the tokens accepted per model-drafted step (no chain to ask).
    pub(super) model_ema: f32,
    /// Steps left in which no lookup is tried.
    cooldown: u32,
    /// Lookup steps in a row that accepted nothing.
    misses: u32,
}

fn hash(w: &[u32]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &t in w {
        h = (h ^ t).wrapping_mul(0x0100_0193);
        h ^= h >> 15;
    }
    h.wrapping_mul(0x9e37_79b1)
}

impl Lookup {
    /// `prompt`: every token fed or to be fed before the first generated one.
    /// `synced_gen`: how many of the request's generated tokens `prompt`
    /// already holds (a request resumed after a preemption is re-admitted with
    /// its output but the last in its prompt).
    pub fn new(prompt: Vec<u32>, synced_gen: usize) -> Self {
        let buckets = (prompt.len() * 2).next_power_of_two().clamp(MIN_BUCKETS, MAX_BUCKETS);
        Self {
            hist: prompt,
            indexed: 0,
            synced_gen,
            head: Vec::new(),
            prev: Vec::new(),
            mask: buckets - 1,
            acc: 4.0,
            tried: 5.0,
            model_ema: 1.0,
            cooldown: 0,
            misses: 0,
        }
    }

    /// Append the generated tokens not yet in the history.
    pub fn sync(&mut self, generated: &[u32]) {
        if generated.len() > self.synced_gen {
            self.hist.extend_from_slice(&generated[self.synced_gen..]);
            self.synced_gen = generated.len();
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.hist.len()
    }

    fn index(&mut self) {
        if self.head.is_empty() {
            self.head = vec![0; self.mask + 1];
        }
        let n = self.hist.len();
        // a 4-gram is indexed once a token follows it
        let upto = n.saturating_sub(NGRAM);
        if self.prev.len() < n {
            self.prev.resize(n, 0);
        }
        while self.indexed < upto {
            let p = self.indexed;
            let b = hash(&self.hist[p..p + NGRAM]) as usize & self.mask;
            self.prev[p] = self.head[b];
            self.head[b] = p as u32 + 1;
            self.indexed += 1;
        }
    }

    /// The longest earlier occurrence (newest on ties) of the context's last
    /// tokens, and up to `max` tokens that followed it; `None` below `min_match`
    /// (at least [`NGRAM`]).  A draft that reaches the end of the history
    /// continues with itself, so a periodic text proposes its period over and
    /// over.
    pub fn propose(&mut self, max: usize, min_match: usize) -> Option<Proposal> {
        let n = self.hist.len();
        if max == 0 || n <= NGRAM {
            return None;
        }
        let min_match = min_match.max(NGRAM);
        self.index();
        let b = hash(&self.hist[n - NGRAM..]) as usize & self.mask;
        let mut cand = self.head[b];
        let (mut best_len, mut best_pos) = (0usize, 0usize);
        let mut tried = 0;
        while cand != 0 && tried < CHAIN {
            let p = cand as usize - 1;
            // the 4-gram at p equals the suffix, and so does as much before it
            let mut l = 0;
            while l < MAX_MATCH && l < p + NGRAM && self.hist[p + NGRAM - 1 - l] == self.hist[n - 1 - l] {
                l += 1;
            }
            if l >= NGRAM && l > best_len {
                best_len = l;
                best_pos = p;
            }
            cand = self.prev[p];
            tried += 1;
        }
        if best_len < min_match {
            return None;
        }
        let start = best_pos + NGRAM;
        let mut toks: Vec<u32> = Vec::with_capacity(max);
        for i in 0..max {
            let idx = start + i;
            toks.push(if idx < n { self.hist[idx] } else { toks[idx - n] });
        }
        Some(Proposal { toks, match_len: best_len })
    }

    /// Search the synthetic suffix of `history + drafts` in the history and
    /// return only the continuation tokens after the match.  The match may
    /// extend backward across the proposal/context boundary; a synthetic query
    /// matching the current history end has no continuation and is rejected.
    /// Equal longest matches that disagree on the next token are ambiguous and
    /// decline the extension.  Never mutates the persistent index with the
    /// draft tokens.
    pub fn propose_stitched(&mut self, drafts: &[u32], max_ext: usize, min_match: usize) -> Option<Proposal> {
        let n = self.hist.len();
        let total = n.checked_add(drafts.len())?;
        if max_ext == 0 || drafts.is_empty() || total < NGRAM {
            return None;
        }
        self.index();
        let token_at = |i: usize| if i < n { self.hist[i] } else { drafts[i - n] };
        let mut query = [0u32; NGRAM];
        for (i, slot) in query.iter_mut().enumerate() {
            *slot = token_at(total - NGRAM + i);
        }
        let b = hash(&query) as usize & self.mask;
        let mut cand = self.head[b];
        let (mut best_len, mut best_pos, mut best_next) = (0usize, None, None);
        let mut ambiguous = false;
        let mut tried = 0;
        while cand != 0 && tried < CHAIN {
            let p = cand as usize - 1;
            if p + NGRAM < n && self.hist[p..p + NGRAM] == query {
                let mut l = 0;
                while l < MAX_MATCH
                    && l < p + NGRAM
                    && self.hist[p + NGRAM - 1 - l] == token_at(total - 1 - l)
                {
                    l += 1;
                }
                let next = self.hist[p + NGRAM];
                if l > best_len {
                    best_len = l;
                    best_pos = Some(p);
                    best_next = Some(next);
                    ambiguous = false;
                } else if l == best_len && l > 0 && best_next != Some(next) {
                    ambiguous = true;
                }
            }
            cand = self.prev[p];
            tried += 1;
        }
        if ambiguous || best_len < min_match.max(NGRAM) {
            return None;
        }
        let p = best_pos?;
        let start = p + NGRAM;
        let avail = n.saturating_sub(start);
        let take = max_ext.min(avail);
        if take == 0 {
            return None;
        }
        Some(Proposal {
            toks: self.hist[start..start + take].to_vec(),
            match_len: best_len,
        })
    }

    /// Per-token acceptance of lookup drafts so far, in `[0.05, 0.99]`.
    pub fn q(&self) -> f32 {
        (self.acc / self.tried).clamp(0.05, 0.99)
    }

    /// Whether lookup is paused after repeated misses; counts the pause down.
    pub fn cooling(&mut self) -> bool {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            true
        } else {
            false
        }
    }

    /// Record a step that used a lookup draft of `drafted` tokens, `accepted`
    /// of which the trunk took.
    pub fn note_lookup(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        self.acc = self.acc * DECAY + accepted as f32;
        self.tried = self.tried * DECAY + (accepted + 1).min(drafted) as f32;
        if accepted == 0 {
            self.misses += 1;
            if self.misses >= 2 {
                self.cooldown = 8;
                self.misses = 0;
            }
        } else {
            self.misses = 0;
        }
    }

    /// Record a step that used the model's draft (`accepted` tokens).
    pub fn note_model(&mut self, accepted: usize) {
        self.model_ema += 0.2 * (accepted as f32 - self.model_ema);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_draft_needs_six_matching_tokens_and_fills_the_verify_window() {
        let cfg = LookupCfg::OFF;
        let base: Vec<u32> = (100..130).collect();
        // `base`, then its first `n` tokens again
        let repeat = |n: usize| {
            let mut h = base.clone();
            h.push(999);
            h.extend_from_slice(&base[..n]);
            h
        };
        assert!(Lookup::new(repeat(5), 0).propose(cfg.k, cfg.min).is_none());
        let p = Lookup::new(repeat(6), 0).propose(cfg.k, cfg.min).expect("a match of 6");
        assert_eq!(p.match_len, 6);
        assert_eq!(p.toks.len() + 1, crate::ROW_INVARIANT_MAX_T);
        assert_eq!(p.toks, base[6..21]);
    }

    /// A reference: every occurrence of the suffix's last `NGRAM` tokens, the
    /// longest backward match, newest on ties (no chain limit).
    fn brute(hist: &[u32], max: usize, min_match: usize) -> Option<(Vec<u32>, usize)> {
        let n = hist.len();
        if n <= NGRAM {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for p in 0..n - NGRAM {
            if hist[p..p + NGRAM] != hist[n - NGRAM..] {
                continue;
            }
            let mut l = 0;
            while l < MAX_MATCH && l < p + NGRAM && hist[p + NGRAM - 1 - l] == hist[n - 1 - l] {
                l += 1;
            }
            if best.is_none_or(|(bl, _)| l >= bl) {
                best = Some((l, p));
            }
        }
        let (l, p) = best?;
        if l < min_match.max(NGRAM) {
            return None;
        }
        let mut toks: Vec<u32> = Vec::new();
        for i in 0..max {
            let idx = p + NGRAM + i;
            toks.push(if idx < n { hist[idx] } else { toks[idx - n] });
        }
        Some((toks, l))
    }

    fn rng(seed: &mut u64) -> u32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    #[test]
    fn it_finds_the_newest_longest_match() {
        // 7 8 9 1 2 3 4 5 | 0 0 | 6 9 1 2 3 4 | 7 7 | 9 1 2 3 4  -> the suffix 9 1 2 3 4
        let h: Vec<u32> = vec![7, 8, 9, 1, 2, 3, 4, 5, 0, 0, 6, 9, 1, 2, 3, 4, 8, 7, 7, 9, 1, 2, 3, 4];
        let mut lk = Lookup::new(h.clone(), 0);
        let p = lk.propose(3, 4).unwrap();
        // the longest match extends back through `6 9 1 2 3 4`? no: `7 7` vs `8 7 7`,
        // the candidates are 9 1 2 3 4 (match 5 + the token before: 7 vs 6 / 8 -> 5)
        let (toks, l) = brute(&h, 3, 4).unwrap();
        assert_eq!((p.toks, p.match_len), (toks, l));
    }

    #[test]
    fn it_respects_min_match_and_the_end_of_history() {
        let h: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4];
        let mut lk = Lookup::new(h.clone(), 0);
        let p = lk.propose(2, 4).unwrap();
        assert_eq!(p.toks, vec![5, 6]);
        assert_eq!(p.match_len, 4);
        assert!(lk.propose(2, 5).is_none(), "a 4-token match is under min_match 5");
        // nothing earlier: no draft
        let mut lk = Lookup::new(vec![1, 2, 3, 4, 5, 6, 7, 8], 0);
        assert!(lk.propose(4, 4).is_none());
        // too short
        let mut lk = Lookup::new(vec![1, 2, 3, 4], 0);
        assert!(lk.propose(4, 4).is_none());
        assert!(Lookup::new(vec![], 0).propose(4, 4).is_none());
    }

    #[test]
    fn a_periodic_text_proposes_its_period() {
        // ... a b c a b c a b c a b c : the match sits one period back and the
        // draft runs past the end of the history, continuing the period
        let h: Vec<u32> = (0..12).map(|i| 10 + i % 3).collect();
        let mut lk = Lookup::new(h, 0);
        let p = lk.propose(7, 4).unwrap();
        assert_eq!(p.toks, vec![10, 11, 12, 10, 11, 12, 10]);
        assert_eq!(p.match_len, MAX_MATCH.min(9));
    }

    #[test]
    fn incremental_sync_equals_a_rebuild() {
        let mut seed = 7u64;
        // a small alphabet so that matches are everywhere
        let all: Vec<u32> = (0..10_000).map(|_| rng(&mut seed) % 6).collect();
        let prompt = 3000;
        let mut inc = Lookup::new(all[..prompt].to_vec(), 0);
        let mut gen: Vec<u32> = Vec::new();
        let mut checked = 0;
        let mut i = prompt;
        while i < all.len() {
            let step = 1 + (rng(&mut seed) % 5) as usize;
            let end = (i + step).min(all.len());
            gen.extend_from_slice(&all[i..end]);
            i = end;
            inc.sync(&gen);
            let want = (rng(&mut seed) % 3) as usize;
            let a = inc.propose(15, 4 + want).map(|p| (p.toks, p.match_len));
            if i % 7 == 0 || a.is_some() && checked < 200 {
                let mut fresh = Lookup::new(all[..i].to_vec(), 0);
                let b = fresh.propose(15, 4 + want).map(|p| (p.toks, p.match_len));
                assert_eq!(a, b, "at {i}");
                checked += 1;
            }
        }
        assert!(checked > 100);
    }

    #[test]
    fn it_agrees_with_a_brute_force_scan_when_chains_are_short() {
        let mut seed = 99u64;
        // a large alphabet: chains stay under CHAIN, so the answers must be equal
        let h: Vec<u32> = (0..4000).map(|_| rng(&mut seed) % 40).collect();
        for cut in [300usize, 1000, 2500, 4000] {
            let mut lk = Lookup::new(h[..cut].to_vec(), 0);
            let got = lk.propose(15, 4).map(|p| (p.toks, p.match_len));
            let want = brute(&h[..cut], 15, 4);
            assert_eq!(got, want, "cut {cut}");
        }
    }

    #[test]
    fn hash_collisions_do_not_make_false_matches() {
        // a table of 4096 buckets and 20k distinct 4-grams: every chain is long
        let mut seed = 5u64;
        let h: Vec<u32> = (0..20_000).map(|_| rng(&mut seed) % 1_000_000).collect();
        let mut lk = Lookup::new(h.clone(), 0);
        assert!(lk.propose(15, 4).is_none() || brute(&h, 15, 4).is_some());
        // plant a real repeat and find it despite the collisions
        let mut h2 = h;
        let tail: Vec<u32> = h2[5000..5012].to_vec();
        h2.extend_from_slice(&tail[..8]);
        let mut lk = Lookup::new(h2.clone(), 0);
        let p = lk.propose(4, 6).expect("the planted repeat");
        assert_eq!(p.toks, tail[8..12].to_vec());
        assert!(p.match_len >= 8);
    }

    #[test]
    fn stitching_extends_a_model_tail_with_history_continuation() {
        // source occurrence: [1,2,3,4] followed by [5,6,7,92,93]
        let hist: Vec<u32> = vec![90, 91, 1, 2, 3, 4, 5, 6, 7, 92, 93];
        let drafts = vec![9, 1, 2, 3, 4];
        let mut lk = Lookup::new(hist.clone(), 0);
        let n = lk.len();
        let p = lk.propose_stitched(&drafts, 3, 4).expect("matched tail");
        assert_eq!(p.toks, vec![5, 6, 7]);
        assert_eq!(p.match_len, 4);
        assert_eq!(lk.len(), n, "draft tokens must not enter the persistent index");
        assert!(lk.propose_stitched(&drafts, 3, 6).is_none(), "min match still applies");
        let mut fresh = Lookup::new(hist, 0);
        assert_eq!(fresh.propose_stitched(&drafts, 3, 4).map(|x| x.toks), Some(vec![5, 6, 7]));
    }

    #[test]
    fn stitching_uses_recent_context_for_a_short_proposal() {
        // history ends in [7,8]; with draft [9,10] the synthetic tail is
        // [7,8,9,10], which occurred at the start followed by [11,12,...].
        let hist: Vec<u32> = vec![7, 8, 9, 10, 11, 12, 1, 2, 7, 8];
        let mut lk = Lookup::new(hist, 0);
        let p = lk.propose_stitched(&[9, 10], 2, 4).expect("context+draft match");
        assert_eq!(p.toks, vec![11, 12]);
        assert_eq!(p.match_len, 4);
    }

    #[test]
    fn stitching_declines_ambiguous_or_unterminated_matches() {
        // equal backward matches [1,2,3,4] followed by conflicting 7 vs 8
        let hist: Vec<u32> = vec![90, 1, 2, 3, 4, 7, 91, 1, 2, 3, 4, 8, 92, 93];
        let mut lk = Lookup::new(hist, 0);
        assert!(lk.propose_stitched(&[1, 2, 3, 4], 4, 4).is_none());
        // a strictly longer unambiguous match overrides an earlier shorter ambiguous tie
        let resolved: Vec<u32> = vec![
            50, 1, 2, 3, 4, 9, // older length-5 match [50,1,2,3,4] -> 9
            60, 1, 2, 3, 4, 7, // newer length-4 match -> 7
            70, 1, 2, 3, 4, 8, // newest length-4 match -> 8 (ties with above at len 4)
            92, 93,
        ];
        let mut lk = Lookup::new(resolved, 0);
        let p = lk.propose_stitched(&[50, 1, 2, 3, 4], 3, 4).expect("longer match breaks tie");
        assert_eq!(p.match_len, 5);
        assert_eq!(p.toks[0], 9);
        // degenerate inputs: empty drafts, zero max_ext, or total < NGRAM
        assert!(lk.propose_stitched(&[], 4, 4).is_none());
        assert!(lk.propose_stitched(&[50, 1, 2, 3, 4], 0, 4).is_none());
        let mut tiny = Lookup::new(vec![1], 0);
        assert!(tiny.propose_stitched(&[2, 3], 4, 4).is_none());
        // identical next tokens are not ambiguous
        let same: Vec<u32> = vec![90, 1, 2, 3, 4, 7, 91, 1, 2, 3, 4, 7, 92, 93];
        let mut lk = Lookup::new(same, 0);
        let p = lk.propose_stitched(&[1, 2, 3, 4], 4, 4).expect("identical extension");
        assert_eq!(p.toks[0], 7);
        // a match at the end of history has no continuation to return
        let mut lk = Lookup::new(vec![9, 1, 2, 3, 4], 0);
        assert!(lk.propose_stitched(&[1, 2, 3, 4], 4, 4).is_none());
        let mut lk = Lookup::new(vec![1, 2, 3, 4], 0);
        assert!(lk.propose_stitched(&[1, 2, 3, 4], 4, 4).is_none());
    }

    #[test]
    fn stitching_follows_incremental_sync_and_resume() {
        let mut lk = Lookup::new(vec![1, 2, 3, 4, 9, 9], 0);
        let first = lk.propose_stitched(&[1, 2, 3, 4], 4, 4).expect("initial extension").toks;
        assert_eq!(first, vec![9, 9]);
        lk.sync(&[9, 9, 5]);
        let after = lk.propose_stitched(&[1, 2, 3, 4], 4, 4).expect("synced extension").toks;
        let mut fresh = Lookup::new(vec![1, 2, 3, 4, 9, 9, 9, 9, 5], 0);
        let want = fresh.propose_stitched(&[1, 2, 3, 4], 4, 4).expect("fresh extension").toks;
        assert_eq!(after, want);
        // A resumed request whose prompt already holds its first generated token
        // must index that token only once after sync.
        let mut resumed = Lookup::new(vec![1, 2, 3, 4, 9, 9, 9, 9], 2);
        resumed.sync(&[9, 9, 5]);
        assert_eq!(resumed.len(), 9);
        assert_eq!(resumed.len(), fresh.len());
    }

    #[test]
    fn stitching_does_not_periodically_wrap_past_the_history() {
        let hist: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
        let mut lk = Lookup::new(hist, 0);
        let p = lk.propose_stitched(&[2, 3, 4, 5], 10, 4).expect("tail match");
        assert_eq!(p.toks, vec![6], "only real history continuation");
    }

    #[test]
    fn a_resumed_request_does_not_count_its_output_twice() {
        // the prompt of a resumed request already holds generated[..n-1]
        let mut lk = Lookup::new(vec![1, 2, 3, 4, 9, 9], 2);
        lk.sync(&[9, 9, 5]); // generated: 9 9 5, of which the first two are in the prompt
        assert_eq!(lk.len(), 7);
        lk.sync(&[9, 9, 5]);
        assert_eq!(lk.len(), 7);
        lk.sync(&[9, 9, 5, 6]);
        assert_eq!(lk.len(), 8);
    }

    #[test]
    fn acceptance_is_an_unbiased_per_token_rate_and_misses_cool_it_down() {
        let mut lk = Lookup::new(vec![], 0);
        // a stream whose true per-token acceptance is 0.9: geometric runs, drafts of 15
        let mut seed = 3u64;
        for _ in 0..2000 {
            let mut a = 0;
            while a < 15 && (rng(&mut seed) % 1000) < 900 {
                a += 1;
            }
            lk.note_lookup(15, a);
        }
        assert!((lk.q() - 0.9).abs() < 0.05, "q {}", lk.q());
        let mut lk = Lookup::new(vec![], 0);
        assert!(!lk.cooling());
        lk.note_lookup(8, 0);
        assert!(!lk.cooling());
        lk.note_lookup(8, 0);
        assert!(lk.cooling(), "two misses in a row pause lookup");
        for _ in 0..7 {
            assert!(lk.cooling());
        }
        assert!(!lk.cooling());
        lk.note_model(3);
        assert!(lk.model_ema > 1.0);
    }

    /// A 1M-token history indexes in milliseconds and ~10 MiB (the gate runs
    /// unit tests in release; the bounds are loose so a debug run passes too).
    #[test]
    fn building_the_index_of_a_million_tokens() {
        let mut seed = 1u64;
        let h: Vec<u32> = (0..1_048_576).map(|_| rng(&mut seed) % 50_000).collect();
        let t = std::time::Instant::now();
        let mut lk = Lookup::new(h, 0);
        let _ = lk.propose(15, 6);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let mib = (lk.hist.len() * 4 + lk.prev.len() * 4 + lk.head.len() * 4) as f64 / 1048576.0;
        eprintln!("index of 1M tokens: {ms:.1} ms, {mib:.1} MiB");
        assert!(mib < 16.0, "{mib} MiB");
        assert!(ms < 2000.0, "{ms} ms");
    }
}
