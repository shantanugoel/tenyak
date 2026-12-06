//! Prefix cache, phase 1: a finished request's state stays in its slot, and a
//! new request whose prompt starts with the tokens that slot was fed resumes
//! from there instead of prefilling them again.
//!
//! # What can be reused
//!
//! Qwen4-35B-A3B is a hybrid, and its per-sequence state comes in two kinds:
//!
//! * **positional**: the QSA KV rows and pooled indexer keys (the trunk's and
//!   the MTP head's).  Row `p` is written at position `p` and read only while
//!   the sequence is longer than `p`, so cutting a sequence back to a length
//!   `r` only resets the length: the rows at or past `r` are overwritten
//!   before anything reads them (speculative rollback relies on the same).
//! * **running**: the DeltaNet recurrence and conv histories, the PLE conv,
//!   the indexer tail and group counters, `kv_len`, and on the host the
//!   n-gram context.  These are valid only at exactly the length they were
//!   computed at, ~61.6 MiB per slot whatever the length.
//!
//! So a slot can be resumed at its **live end** (its state as it is) and at
//! the positions where the running part was copied aside, its **snapshots**.
//! A new prompt resumes at
//!
//! ```text
//! r = max cache point p  with  p <= min(LCP, prompt_len - 1, first image row)
//! ```
//!
//! where LCP is the common prefix of the prompt and the tokens the slot was
//! fed (prompt plus every generated token but the last, which is never fed).
//! At least one prompt token is always fed, so the request gets its first
//! logits from a forward as usual.  An image or video placeholder ends the
//! match: different images share one placeholder id, so a token match past
//! one would reuse another image's state.
//!
//! # Cache points
//!
//! * the live end, free: a multi-turn chat re-renders the previous turn
//!   identically (with `preserve_thinking`, the default), so the next prompt
//!   extends the slot exactly;
//! * the end of the prompt, free (taken after the prompt's last call, before
//!   the first decode step): a next turn that renders the reply differently
//!   still matches up to here;
//! * `prompt_len - 4` for prompts of at least [`TAIL_MIN_PROMPT`] tokens: the
//!   last 4 prompt rows go in their own call (about one decode step).  This is
//!   what a regenerated or edited last message reuses.
//!
//! Each slot keeps at most [`PrefixConfig::checkpoints`] snapshots, the
//! oldest evicted first; resuming at `r` drops the slot's snapshots past `r`.
//!
//! A snapshot holds [`crate::state::StatePool`]'s running pieces, the MTP
//! head's (indexer tail, groups, `kv_len`, last row's outputs and row count),
//! the DFlash2 context ring when the drafter is on, and the n-gram context.
//!
//! # Exactness
//!
//! A hit that resumes at `r` computes exactly what a cold run of the same
//! prompt computes when its prefill is split at the same call boundaries up
//! to `r` (the slot's state at `r` is the state those calls left).  It is not
//! bit-identical to a cold run that prefills the prompt in other chunks:
//! different chunking already changes the numerics, the same class of
//! difference as `--prefill-chunk`.  `prefixcheck` holds this.
//!
//! The MTP head's row `r - 1` was computed from the token the old sequence
//! had at `r`.  When the new prompt has another token there, that one head
//! row is stale: drafts read it through the head's attention, which can cost
//! acceptance, never output (every committed token is the trunk's).
//!
//! Phase 1 reuses a slot only for a request admitted into that same slot;
//! matching, the snapshot list and the resume point are per slot so that
//! copies between slots and more cache points can be added on top.

use std::os::raw::c_void;

use tenyak_cuda::DeviceBuf;

use crate::forward::Engine;
use crate::state::copy_device_to_device;

/// Snapshots per slot when the caller does not say (~0.25 GiB per slot on
/// Qwen4-35B-A3B): two turns' worth of prompt-tail and prompt-end points.
pub const DEFAULT_CHECKPOINTS: usize = 4;
/// Prompts at least this long get a snapshot [`TAIL`] tokens before their end.
pub const TAIL_MIN_PROMPT: usize = 2048;
/// How far before the end of a long prompt its tail snapshot is taken.
pub const TAIL: usize = 4;

/// Prefix-cache settings.
#[derive(Clone, Copy, Debug)]
pub struct PrefixConfig {
    /// Snapshots kept per slot, besides the live end (0: live end only).
    pub checkpoints: usize,
    /// Prompts at least this long get a snapshot `tail` tokens before their end.
    pub tail_min_prompt: usize,
    pub tail: usize,
}

impl Default for PrefixConfig {
    fn default() -> Self {
        Self { checkpoints: DEFAULT_CHECKPOINTS, tail_min_prompt: TAIL_MIN_PROMPT, tail: TAIL }
    }
}

/// Where a cached state was taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CachePoint {
    /// The slot's state as its last request left it.
    LiveEnd,
    /// `prompt_len - tail` of a long prompt.
    PromptTail,
    /// The end of a prompt, before its first decode step.
    PromptEnd,
}

impl CachePoint {
    pub fn as_str(self) -> &'static str {
        match self {
            CachePoint::LiveEnd => "live end",
            CachePoint::PromptTail => "prompt tail",
            CachePoint::PromptEnd => "prompt end",
        }
    }
}

/// Deliberately wrong resumes, for the negative controls of `prefixcheck`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    /// Resume from a snapshot without copying it back (the slot keeps its
    /// live-end state).
    SkipRestore,
    /// Restore a snapshot except its DeltaNet recurrent states.
    SkipRecurrent,
    /// Restore another snapshot of the slot than the one at the resume point.
    WrongSnapshot,
}

/// What admission decided for one request.
#[derive(Clone, Debug)]
pub struct Admission {
    pub slot: usize,
    pub prompt_len: usize,
    /// Prompt tokens whose state was reused: the resume point (0 on a miss).
    pub cached: usize,
    /// Longest common prefix of the prompt and the slot's tokens, before the
    /// cache-point rule.
    pub lcp: usize,
    /// Where the reused state came from; `None` on a miss.
    pub source: Option<CachePoint>,
    /// Whether the MTP head is in step with the trunk at the resume point.
    pub head: bool,
    /// The head's row `cached - 1` was computed from another token than the
    /// prompt's (see the module docs).
    pub head_stale: bool,
}

/// Running totals, for `/health`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PrefixStats {
    pub hits: u64,
    pub misses: u64,
    /// Prompt tokens reused, over all hits.
    pub cached_tokens: u64,
    /// Prompt tokens admitted, over all requests.
    pub prompt_tokens: u64,
    /// Snapshots taken.
    pub snapshots: u64,
}

/// One saved state.
struct Snap {
    pos: usize,
    kind: CachePoint,
    /// Segment of the slot's snapshot buffer.
    seg: usize,
    /// Age, for eviction.
    stamp: u64,
    /// The token the MTP head's last row consumed, when the head was in step.
    head_next: Option<u32>,
    mtp_rows: usize,
    ngram_ctx: Vec<u64>,
}

/// What a slot holds.
#[derive(Default)]
struct Entry {
    /// The tokens the trunk was fed in this slot, in order; its live-end state
    /// is the state after exactly these.
    tokens: Vec<u32>,
    /// `tokens` describes the slot's state (false: nothing to reuse).
    valid: bool,
    busy: bool,
    /// The request that last used the slot.
    owner: u64,
    /// The token the head's last row consumed at the live end, when the
    /// request kept its head in step.
    head_next: Option<u32>,
    last_used: u64,
    snaps: Vec<Snap>,
    /// A step failed while the slot was busy: do not trust it when released.
    tainted: bool,
    /// Where the slot's prefill calls ended (only with `record_calls`).
    calls: Vec<usize>,
}

/// A snapshot a call made due, taken once the head has been synced.
pub(crate) struct Owed {
    pub slot: usize,
    pub id: u64,
    pub pos: usize,
    pub kind: CachePoint,
    pub head_next: Option<u32>,
}

/// What a slot holds, for checks.
#[derive(Clone, Debug)]
pub struct EntryInfo {
    pub tokens: Vec<u32>,
    pub valid: bool,
    /// `(position, kind)` of each snapshot, by position.
    pub snapshots: Vec<(usize, CachePoint)>,
    /// Ends of the prefill calls of the requests that built `tokens`
    /// (with [`PrefixCache::set_record`]).
    pub calls: Vec<usize>,
}

pub struct PrefixCache {
    cfg: PrefixConfig,
    /// Bytes of one snapshot segment (256-aligned).
    seg: usize,
    /// Per slot, `checkpoints` segments.
    bufs: Vec<DeviceBuf>,
    entries: Vec<Entry>,
    clock: u64,
    stats: PrefixStats,
    owed: Vec<Owed>,
    fault: Fault,
    record_calls: bool,
    log: bool,
}

/// The best resume point in one slot holding `tokens`, with snapshots at
/// `snaps` (positions), for `prompt` with resume points capped at `limit`.
/// Returns the common prefix length and, if a point is usable, `(r, None)` for
/// the live end or `(r, Some(i))` for `snaps[i]`.  The live end wins a tie (it
/// needs no copy).
pub(crate) fn best_resume(
    tokens: &[u32],
    snaps: &[usize],
    prompt: &[u32],
    limit: usize,
) -> (usize, Option<(usize, Option<usize>)>) {
    let lcp = tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    let cap = lcp.min(limit);
    let mut best: Option<(usize, Option<usize>)> = None;
    if !tokens.is_empty() && tokens.len() <= cap {
        best = Some((tokens.len(), None));
    }
    for (i, &p) in snaps.iter().enumerate() {
        if p > 0 && p <= cap && best.is_none_or(|(r, _)| p > r) {
            best = Some((p, Some(i)));
        }
    }
    (lcp, best)
}

/// Bytes of one snapshot for a pool `state` of a model with `cfg`, with or
/// without an MTP head and the DFlash2 drafter (what
/// [`Engine::prefix_snapshot_bytes`] gives for a built engine; for `memplan`).
pub fn snapshot_bytes(state: &crate::state::StatePool, cfg: &tenyak_model::TextConfig, mtp: bool, dflash: bool) -> usize {
    let ratio = cfg.indexer_compress_ratio;
    let head = ratio * cfg.indexer_head_dim * 2 + ratio * 4 + 12 + (cfg.hc_count + 1) * cfg.hidden_size * 2;
    state.snapshot_bytes(0) + if mtp { head } else { 0 } + if dflash { crate::dflash::RING_BYTES } else { 0 }
}

/// The highest position a prompt may resume at: one token must be fed, and
/// the match stops at the first image or video placeholder.
pub(crate) fn resume_limit(engine: &Engine, prompt: &[u32]) -> usize {
    let first_image = prompt.iter().position(|&t| engine.is_vision_placeholder(t)).unwrap_or(prompt.len());
    prompt.len().saturating_sub(1).min(first_image)
}

impl PrefixCache {
    /// Allocate `cfg.checkpoints` snapshot segments per slot of `engine`
    /// (call after the DFlash2 drafter, if any, is enabled: its ring is part
    /// of a snapshot).
    pub fn new(engine: &Engine, cfg: PrefixConfig) -> Result<Self, String> {
        let seg = engine.prefix_snapshot_bytes().next_multiple_of(256);
        let slots = engine.state.slots;
        let mut bufs = Vec::new();
        if cfg.checkpoints > 0 {
            for s in 0..slots {
                let b = DeviceBuf::new(cfg.checkpoints * seg)
                    .map_err(|e| format!("prefix cache: {} snapshots of {seg} bytes for slot {s}: cuda {e}", cfg.checkpoints))?;
                bufs.push(b);
            }
        }
        Ok(Self {
            cfg,
            seg,
            bufs,
            entries: (0..slots).map(|_| Entry::default()).collect(),
            clock: 0,
            stats: PrefixStats::default(),
            owed: Vec::new(),
            fault: Fault::None,
            record_calls: false,
            log: false,
        })
    }

    pub fn config(&self) -> PrefixConfig {
        self.cfg
    }
    /// Bytes of one snapshot.
    pub fn snapshot_bytes(&self) -> usize {
        self.seg
    }
    /// Device bytes of the snapshot pool.
    pub fn device_bytes(&self) -> usize {
        self.bufs.iter().map(|b| b.bytes()).sum()
    }
    pub fn stats(&self) -> PrefixStats {
        self.stats
    }
    /// Snapshots held, and the pool's capacity (`checkpoints` per slot).
    pub fn snapshots_held(&self) -> (usize, usize) {
        let held = self.entries.iter().map(|e| e.snaps.len()).sum();
        (held, self.cfg.checkpoints * self.entries.len())
    }
    /// Verification only: resume wrongly on purpose (see [`Fault`]).
    pub fn set_fault(&mut self, f: Fault) {
        self.fault = f;
    }
    /// Verification: keep every admission (see
    /// [`crate::Scheduler::take_admissions`]) and the end of every prefill
    /// call per slot (see [`EntryInfo::calls`]).
    pub fn set_record(&mut self, on: bool) {
        self.record_calls = on;
    }
    pub(crate) fn recording(&self) -> bool {
        self.record_calls
    }
    /// Print one line per admission to stderr.
    pub fn set_log(&mut self, on: bool) {
        self.log = on;
    }

    /// What `slot` holds.
    pub fn entry(&self, slot: usize) -> Option<EntryInfo> {
        let e = self.entries.get(slot)?;
        let mut snapshots: Vec<(usize, CachePoint)> = e.snaps.iter().map(|s| (s.pos, s.kind)).collect();
        snapshots.sort_by_key(|s| s.0);
        Some(EntryInfo { tokens: e.tokens.clone(), valid: e.valid, snapshots, calls: e.calls.clone() })
    }

    /// Positions where `prompt` (to be resumed at `cached`) should end a call
    /// and take a snapshot.
    pub(crate) fn cache_points(&self, prompt: &[u32], cached: usize, limit_image: usize) -> Vec<(usize, CachePoint)> {
        let n = prompt.len();
        let mut v = Vec::new();
        if self.cfg.checkpoints == 0 {
            return v;
        }
        if n >= self.cfg.tail_min_prompt && n > self.cfg.tail {
            let p = n - self.cfg.tail;
            if p > cached && p <= limit_image {
                v.push((p, CachePoint::PromptTail));
            }
        }
        if n > cached && n <= limit_image {
            v.push((n, CachePoint::PromptEnd));
        }
        v
    }

    /// Admit a request: choose a free slot of `engine` (the one with the best
    /// resume point, else the least recently used), bind it, and bring its
    /// state to the resume point.
    ///
    /// Without `allow_hit` the request is admitted as a miss whose slot is
    /// cleared completely (a cold reference run, for checks).
    pub(crate) fn admit(&mut self, engine: &mut Engine, id: u64, prompt: &[u32], allow_hit: bool) -> Result<Admission, String> {
        let limit = resume_limit(engine, prompt);
        let mut best: Option<(usize, usize, usize, Option<usize>)> = None; // (r, slot, lcp, snap)
        let mut lru: Option<usize> = None;
        let mut best_lcp = 0usize;
        for s in 0..engine.state.slots {
            if engine.state.in_use[s] {
                continue;
            }
            let e = &self.entries[s];
            if lru.is_none_or(|l| e.last_used < self.entries[l].last_used) {
                lru = Some(s);
            }
            if !e.valid || e.busy || !allow_hit {
                continue;
            }
            let pos: Vec<usize> = e.snaps.iter().map(|x| x.pos).collect();
            let (lcp, point) = best_resume(&e.tokens, &pos, prompt, limit);
            best_lcp = best_lcp.max(lcp);
            if let Some((r, snap)) = point {
                if best.is_none_or(|b| r > b.0) {
                    best = Some((r, s, lcp, snap));
                }
            }
        }
        self.clock += 1;
        self.stats.prompt_tokens += prompt.len() as u64;
        let Some((r, slot, lcp, snap)) = best else {
            let slot = lru.ok_or("no free sequence slot")?;
            let reset = if allow_hit { crate::forward::SlotReset::State } else { crate::forward::SlotReset::All };
            engine.claim_sequence(slot, reset)?;
            self.begin(slot, id, 0);
            self.stats.misses += 1;
            return Ok(Admission {
                slot,
                prompt_len: prompt.len(),
                cached: 0,
                lcp: best_lcp,
                source: None,
                head: false,
                head_stale: false,
            });
        };
        engine.claim_sequence(slot, crate::forward::SlotReset::Keep)?;
        let (source, head_next) = match snap {
            None => (CachePoint::LiveEnd, self.entries[slot].head_next),
            Some(i) => {
                self.restore(engine, slot, i)?;
                let s = &self.entries[slot].snaps[i];
                (s.kind, s.head_next)
            }
        };
        let head_rows = engine.mtp.as_ref().map(|m| m.rows[slot]);
        let head = head_next.is_some() && head_rows == Some(r);
        let head_stale = head && head_next != prompt.get(r).copied();
        self.begin(slot, id, r);
        self.stats.hits += 1;
        self.stats.cached_tokens += r as u64;
        Ok(Admission { slot, prompt_len: prompt.len(), cached: r, lcp, source: Some(source), head, head_stale })
    }

    /// Mark `slot` busy for request `id`, resumed at `r`: its tokens and
    /// snapshots past `r` no longer describe it.
    fn begin(&mut self, slot: usize, id: u64, r: usize) {
        let clock = self.clock;
        let e = &mut self.entries[slot];
        e.tokens.truncate(r);
        e.snaps.retain(|s| s.pos <= r);
        if r == 0 {
            e.calls.clear();
        } else {
            e.calls.retain(|&c| c <= r);
        }
        e.busy = true;
        e.valid = false;
        e.owner = id;
        e.head_next = None;
        e.last_used = clock;
        e.tainted = false;
    }

    /// Copy snapshot `i` of `slot` back and set the host state to its position.
    fn restore(&mut self, engine: &mut Engine, slot: usize, i: usize) -> Result<(), String> {
        let (pos, seg) = (self.entries[slot].snaps[i].pos, self.entries[slot].snaps[i].seg);
        let n_linear = engine.state.n_linear;
        match self.fault {
            Fault::SkipRestore => {}
            Fault::SkipRecurrent => engine.prefix_restore(slot, &self.bufs[slot], seg * self.seg, n_linear)?,
            Fault::WrongSnapshot => {
                let other = self.entries[slot].snaps.iter().find(|s| s.pos != pos).map(|s| s.seg);
                if let Some(o) = other {
                    engine.prefix_restore(slot, &self.bufs[slot], o * self.seg, 0)?;
                }
            }
            Fault::None => engine.prefix_restore(slot, &self.bufs[slot], seg * self.seg, 0)?,
        }
        let s = &self.entries[slot].snaps[i];
        engine.state.seq_len[slot] = pos;
        engine.state.ngram_ctx[slot] = s.ngram_ctx.clone();
        if let Some(m) = engine.mtp.as_mut() {
            m.rows[slot] = s.mtp_rows;
        }
        engine.prefix_cut(slot, pos);
        Ok(())
    }

    /// A call made a snapshot due (see [`Owed`]).
    pub(crate) fn owe(&mut self, o: Owed) {
        if self.cfg.checkpoints > 0 {
            self.owed.push(o);
        }
    }

    /// Take the snapshots the last calls made due.  Must run after the head
    /// sync those calls owed and before the next forward of their slots.
    pub(crate) fn take_owed(&mut self, engine: &Engine) {
        for o in std::mem::take(&mut self.owed) {
            let e = &self.entries[o.slot];
            if e.owner != o.id || e.tainted || engine.state.seq_len[o.slot] != o.pos {
                continue;
            }
            if let Err(err) = self.save(engine, o) {
                eprintln!("[tenyak] prefix cache: snapshot failed ({err}); the slot starts cold next time");
            }
        }
    }

    fn save(&mut self, engine: &Engine, o: Owed) -> Result<(), String> {
        self.clock += 1;
        let clock = self.clock;
        let cap = self.cfg.checkpoints;
        let e = &mut self.entries[o.slot];
        // a snapshot at the same position is replaced; otherwise a free
        // segment, else the oldest snapshot's
        let seg = if let Some(i) = e.snaps.iter().position(|s| s.pos == o.pos) {
            e.snaps.swap_remove(i).seg
        } else if e.snaps.len() < cap {
            (0..cap).find(|g| !e.snaps.iter().any(|s| s.seg == *g)).expect("a free segment")
        } else {
            let i = (0..e.snaps.len()).min_by_key(|&i| e.snaps[i].stamp).expect("a snapshot");
            e.snaps.swap_remove(i).seg
        };
        engine.prefix_save(o.slot, &self.bufs[o.slot], seg * self.seg)?;
        let mtp_rows = engine.mtp.as_ref().map_or(0, |m| m.rows[o.slot]);
        let head_next = o.head_next.filter(|_| engine.mtp.is_some() && mtp_rows == o.pos);
        e.snaps.push(Snap {
            pos: o.pos,
            kind: o.kind,
            seg,
            stamp: clock,
            head_next,
            mtp_rows,
            ngram_ctx: engine.state.ngram_ctx[o.slot].clone(),
        });
        self.stats.snapshots += 1;
        Ok(())
    }

    /// Request `id` left `slot`: it was fed `fed`, and its head's last row
    /// consumed `head_next` if the head was kept in step.  The slot becomes
    /// reusable when `fed` agrees with the engine's length for it.
    pub(crate) fn release(&mut self, engine: &Engine, slot: usize, id: u64, fed: Vec<u32>, head_next: Option<u32>, calls: Vec<usize>) {
        self.clock += 1;
        let clock = self.clock;
        let e = &mut self.entries[slot];
        if e.owner != id {
            return;
        }
        let ok = !e.tainted && fed.len() == engine.state.seq_len[slot];
        if !ok && !e.tainted {
            eprintln!(
                "[tenyak] prefix cache: slot {slot} was fed {} tokens but holds {}; not reused",
                fed.len(),
                engine.state.seq_len[slot]
            );
        }
        e.busy = false;
        e.valid = ok;
        e.tokens = if ok { fed } else { Vec::new() };
        if !ok {
            e.snaps.clear();
        }
        e.head_next = head_next;
        e.last_used = clock;
        e.tainted = false;
        if self.record_calls {
            e.calls.extend(calls);
        }
    }

    /// The head sync owed for `slot` failed: its live end has no usable head.
    pub(crate) fn head_lost(&mut self, slot: usize, id: u64) {
        let e = &mut self.entries[slot];
        if e.owner == id {
            e.head_next = None;
        }
    }

    /// Whether `slot` was released by request `id` and not taken since.
    pub(crate) fn released_by(&self, slot: usize, id: u64) -> bool {
        let e = &self.entries[slot];
        e.owner == id && !e.busy
    }

    /// A step failed: nothing in any slot can be trusted any more.
    pub(crate) fn invalidate_all(&mut self) {
        self.owed.clear();
        for e in &mut self.entries {
            if e.busy {
                e.tainted = true;
            }
            e.valid = false;
            e.tokens.clear();
            e.snaps.clear();
            e.head_next = None;
        }
    }

    /// One line describing an admission, for the log.
    pub fn describe(a: &Admission, id: u64) -> String {
        match a.source {
            None => format!(
                "[tenyak] prefix: request {id} -> slot {}, prompt {} tokens, miss (longest match {})",
                a.slot, a.prompt_len, a.lcp
            ),
            Some(src) => format!(
                "[tenyak] prefix: request {id} -> slot {}, prompt {} tokens, reused {} ({}{}{})",
                a.slot,
                a.prompt_len,
                a.cached,
                src.as_str(),
                if a.lcp > a.cached { format!(", match {}", a.lcp) } else { String::new() },
                if a.head_stale { ", head row stale" } else { "" }
            ),
        }
    }

    pub(crate) fn logging(&self) -> bool {
        self.log
    }
}

impl Engine {
    /// The device pieces a prefix-cache snapshot holds for `slot`, in order:
    /// the trunk's running state (DeltaNet recurrences first), the MTP head's,
    /// and the DFlash2 context ring.
    fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        let mut v = self.state.pieces(slot);
        if let Some(m) = self.mtp.as_ref() {
            v.extend(m.prefix_pieces(slot));
        }
        if let Some(d) = self.dflash.as_ref() {
            v.push(d.ring(slot));
        }
        v
    }

    /// Bytes of one prefix-cache snapshot.
    pub fn prefix_snapshot_bytes(&self) -> usize {
        self.prefix_pieces(0).iter().map(|p| p.1).sum()
    }

    /// Copy `slot`'s snapshot pieces into `buf` at `off`.
    pub(crate) fn prefix_save(&self, slot: usize, buf: &DeviceBuf, off: usize) -> Result<(), String> {
        let pieces = self.prefix_pieces(slot);
        let total: usize = pieces.iter().map(|p| p.1).sum();
        if buf.bytes() < off + total {
            return Err(format!("snapshot of {total} bytes at {off} does not fit {}", buf.bytes()));
        }
        let mut at = off;
        for (src, n) in pieces {
            copy_device_to_device(&self.stream, unsafe { buf.as_ptr().add(at) }, src, n)?;
            at += n;
        }
        Ok(())
    }

    /// Copy a snapshot from `buf` at `off` back over `slot`, except its first
    /// `skip` pieces (a negative control).
    pub(crate) fn prefix_restore(&self, slot: usize, buf: &DeviceBuf, off: usize, skip: usize) -> Result<(), String> {
        let mut at = off;
        for (i, (dst, n)) in self.prefix_pieces(slot).into_iter().enumerate() {
            if i >= skip {
                copy_device_to_device(&self.stream, dst, unsafe { buf.as_ptr().add(at) }, n)?;
            }
            at += n;
        }
        Ok(())
    }

    /// The host-side bookkeeping of cutting `slot` back to `pos`.
    pub(crate) fn prefix_cut(&mut self, slot: usize, pos: usize) {
        self.mrope_spans[slot].retain(|sp| sp.end <= pos);
        self.last_rows[slot] = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_resume_point_is_the_deepest_usable_cache_point() {
        let slot: Vec<u32> = (0..20).collect();
        // the prompt extends the slot: the live end
        let p: Vec<u32> = (0..30).collect();
        assert_eq!(best_resume(&slot, &[8, 16], &p, 29), (20, Some((20, None))));
        // the same prompt again: the live end is past prompt_len - 1, so the
        // deepest snapshot below it
        let p: Vec<u32> = (0..20).collect();
        assert_eq!(best_resume(&slot, &[8, 16], &p, 19), (20, Some((16, Some(1)))));
        // divergence at 12: only the snapshot at 8 is usable
        let mut p: Vec<u32> = (0..30).collect();
        p[12] = 999;
        assert_eq!(best_resume(&slot, &[16, 8], &p, 29), (12, Some((8, Some(1)))));
        // a snapshot exactly at the divergence is usable (its state covers
        // the common tokens only)
        assert_eq!(best_resume(&slot, &[12], &p, 29), (12, Some((12, Some(0)))));
        // nothing in common: a miss
        let p: Vec<u32> = (100..130).collect();
        assert_eq!(best_resume(&slot, &[8], &p, 29), (0, None));
        // an empty slot never matches
        assert_eq!(best_resume(&[], &[], &p, 29), (0, None));
    }

    #[test]
    fn an_image_placeholder_ends_the_match() {
        // the old prompt and the new one carry the same placeholder id at
        // 10..14 (different images): the limit is the first placeholder row
        let ph = 7777u32;
        let mut slot: Vec<u32> = (0..30).collect();
        let mut p: Vec<u32> = (0..40).collect();
        for i in 10..14 {
            slot[i] = ph;
            p[i] = ph;
        }
        let first_image = p.iter().position(|&t| t == ph).unwrap();
        let limit = (p.len() - 1).min(first_image);
        assert_eq!(limit, 10);
        // the live end (30) and a snapshot at 20 lie past the image: not used
        assert_eq!(best_resume(&slot, &[20], &p, limit), (30, None));
        // a snapshot at the placeholder's start is (it holds no image row)
        assert_eq!(best_resume(&slot, &[20, 10, 4], &p, limit), (30, Some((10, Some(1)))));
    }

    #[test]
    fn the_live_end_wins_a_tie() {
        let slot: Vec<u32> = (0..16).collect();
        let p: Vec<u32> = (0..32).collect();
        assert_eq!(best_resume(&slot, &[16], &p, 31), (16, Some((16, None))));
    }
}
