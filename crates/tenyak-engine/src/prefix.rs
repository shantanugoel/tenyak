//! Prefix cache: a request whose prompt starts with tokens some slot was fed
//! resumes from that slot's state instead of prefilling them again, in the
//! slot itself or in another one the state is copied to.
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
//! And because the per-slot layout is contiguous, another slot can be given
//! the same state at `r` by copying the positional rows `[0, r)` (20.6 KiB a
//! token: 165 MB for 8k, well under a millisecond) and restoring a snapshot
//! taken at `r` ([`Engine::copy_prefix`]).
//!
//! A new prompt resumes at
//!
//! ```text
//! r = max cache point p  with  p <= min(LCP, prompt_len - 1, first image row)
//! ```
//!
//! over every slot, idle or busy, where LCP is the common prefix of the
//! prompt and the tokens that slot was fed.  An idle slot offers its live end
//! and the snapshots it holds; a busy one only its snapshots: its rows below
//! its committed length do not change while it decodes (speculative rollback
//! only rewinds rows past it), so they can be copied between two of its
//! steps.  At least one prompt token is always fed, so the request gets its
//! first logits from a forward as usual.  An image or video placeholder ends
//! the match: different images share one placeholder id.
//!
//! # Cache points
//!
//! * the live end, free: a multi-turn chat re-renders the previous turn
//!   identically (with `preserve_thinking`, the default), so the next prompt
//!   extends the slot exactly;
//! * the end of the prompt, free (taken after the prompt's last call, before
//!   the first decode step): a next turn that renders the reply differently
//!   still matches up to here;
//! * message boundaries the chat encoder passes with the request
//!   ([`crate::Scheduler::submit_with`]'s `cache_points`): the end of the
//!   system + tools block, which every conversation of an agent client
//!   shares, and the start of the last user message, which a regenerated or
//!   edited message reuses.  Boundaries in between are taken only
//!   [`PrefixConfig::min_spacing`] apart.  Each one ends a prefill call,
//!   which costs ~0.25 s on a miss (an extra read of every expert, and the
//!   MTP head fill of the call before it moving ahead of the first token;
//!   `docs/BENCH.md`), so a boundary is a cache point only when it is at
//!   least [`PrefixConfig::min_split`] tokens past the previous one or the
//!   resume point: a hit there then saves more than the split cost;
//! * `prompt_len - 4` for prompts of at least [`TAIL_MIN_PROMPT`] tokens: the
//!   last 4 prompt rows go in their own call (50-200 ms on a miss).  This is
//!   what a regenerated message reuses when no boundary is near the end.
//!
//! # The snapshot pool
//!
//! One pool of `checkpoints * slots` snapshots for all slots, the least
//! recently used evicted first.  A snapshot belongs to the slots whose rows
//! `[0, pos)` it was taken against (its *holders*): the slot that took it,
//! and every slot those rows were copied to.  It is usable only through a
//! holder.  When a slot is overwritten from position `p` on (a request
//! resumes there at `p`, or a miss at 0, or a copy at 0), it stops holding
//! its snapshots past `p`; a snapshot no slot holds is freed.  Holding is
//! tracked per slot rather than by a hash of the tokens because two slots
//! that prefilled the same tokens in different calls hold different bits.
//!
//! A snapshot holds [`crate::state::StatePool`]'s running pieces, the MTP
//! head's (indexer tail, groups, `kv_len`, last row's outputs and row count),
//! the DFlash2 context ring when the drafter is on, and the n-gram context.
//!
//! # Where a hit goes
//!
//! A resume at a live end stays in that slot.  A snapshot hit goes to the
//! free slot that loses the fewest cached tokens: a holder loses what it held
//! past `r`, any other slot everything it held (ties: a holder, then the
//! least recently used).  So the next turn of a conversation stays in place,
//! and a new conversation that shares only the system prompt with an idle
//! one is copied to an empty slot rather than overwriting that conversation.
//! With a prefix store ([`crate::prefixstore`]) a slot that is not a holder
//! loses nothing (it is stored first), so among those an empty one, then the
//! least recently used, is taken; a hit from the store goes to that slot too.
//!
//! # Exactness
//!
//! A hit that resumes at `r` computes exactly what a cold run of the same
//! prompt computes when its prefill is split at the same call boundaries up
//! to `r` (the state at `r` is the state those calls left, copied bit for
//! bit).  It is not bit-identical to a cold run that prefills the prompt in
//! other chunks: different chunking already changes the numerics, the same
//! class of difference as `--prefill-chunk`.  `prefixcheck` holds this.
//!
//! The MTP head's row `r - 1` was computed from the token the old sequence
//! had at `r`.  When the new prompt has another token there, that one head
//! row is stale: drafts read it through the head's attention, which can cost
//! acceptance, never output (every committed token is the trunk's).  At a
//! message boundary both sequences have `<|im_start|>` there.

use std::os::raw::c_void;
use std::path::PathBuf;

use tenyak_cuda::DeviceBuf;

use crate::forward::{Engine, SlotReset};
use crate::prefixdisk::{RestoreError, DEFAULT_TTL_SECS};
use crate::prefixstore::{NewPoint, Part, PointSource, Store, StoreStats};
use crate::state::copy_device_to_device;

/// Snapshots in the pool per slot when the caller does not say (~0.25 GiB
/// per slot on Qwen4-35B-A3B).
pub const DEFAULT_CHECKPOINTS: usize = 4;
/// Prompts at least this long get a snapshot [`TAIL`] tokens before their end.
pub const TAIL_MIN_PROMPT: usize = 2048;
/// How far before the end of a long prompt its tail snapshot is taken.
pub const TAIL: usize = 4;
/// Message boundaries between the first and the last are cache points only
/// this far apart (llama.cpp's `--checkpoint-min-step` default).
pub const MIN_SPACING: usize = 8192;
/// A message boundary is a cache point only this far past the previous one:
/// at ~6.5k tokens/s a hit then saves more than the ~0.25 s split costs a
/// miss (`docs/BENCH.md`).
pub const MIN_SPLIT: usize = 2048;

/// Prefix-cache settings.
#[derive(Clone, Debug)]
pub struct PrefixConfig {
    /// Snapshots in the pool per slot (it holds `checkpoints * slots`; 0:
    /// live ends only).
    pub checkpoints: usize,
    /// Prompts at least this long get a snapshot `tail` tokens before their
    /// end, unless a message boundary is a cache point within `tail` +
    /// `min_split` of it.
    pub tail_min_prompt: usize,
    pub tail: usize,
    /// Message boundaries between the first and the last one a request
    /// passes are cache points only at least this far past the previous one.
    pub min_spacing: usize,
    /// A message boundary is a cache point only at least this far past the
    /// previous cache point (or the resume point).
    pub min_split: usize,
    /// Bytes of the prefix store RAM arena (`--prefix-cache-gb`): idle slots
    /// about to lose their cached state are copied there first, and admission
    /// resumes from it too ([`crate::prefixstore`]).  0: no RAM arena (unless
    /// `store_dir` is set, in which case slots spill directly to disk).
    pub store_bytes: usize,
    /// Directory for the O_DIRECT disk spill tier (`--prefix-store-dir`).
    /// `None`: disk tier disabled.
    pub store_dir: Option<PathBuf>,
    /// Byte budget for the disk spill tier (`--prefix-store-gb`).
    pub store_disk_bytes: u64,
    /// Time-to-live in seconds for disk entries (`--prefix-store-ttl`, default
    /// 7 days; 0 disables expiry).
    pub store_ttl_secs: u64,
}

impl Default for PrefixConfig {
    fn default() -> Self {
        Self {
            checkpoints: DEFAULT_CHECKPOINTS,
            tail_min_prompt: TAIL_MIN_PROMPT,
            tail: TAIL,
            min_spacing: MIN_SPACING,
            min_split: MIN_SPLIT,
            store_bytes: 0,
            store_dir: None,
            store_disk_bytes: 0,
            store_ttl_secs: DEFAULT_TTL_SECS,
        }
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
    /// A message boundary the chat encoder passed.
    Message,
}

impl CachePoint {
    pub fn as_str(self) -> &'static str {
        match self {
            CachePoint::LiveEnd => "live end",
            CachePoint::PromptTail => "prompt tail",
            CachePoint::PromptEnd => "prompt end",
            CachePoint::Message => "message boundary",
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
    /// A copy between slots that leaves out the trunk's KV rows (the target's
    /// are filled with NaN, so what they held before cannot pass for them).
    SkipKvRows,
    /// A copy that leaves out the trunk's pooled indexer keys (NaN-filled).
    SkipIndexerKeys,
    /// A copy that leaves out the MTP head's KV rows (NaN-filled).
    SkipHeadRows,
    /// A resume from the prefix store that copies the rows but not the
    /// point's running state (the slot keeps what it had).  The three
    /// faults above apply to store resumes too.
    SkipStoreState,
}

impl Fault {
    fn copy(self) -> RowCopy {
        RowCopy {
            kv: self != Fault::SkipKvRows,
            idx: self != Fault::SkipIndexerKeys,
            head: self != Fault::SkipHeadRows,
        }
    }
}

/// Verification only: inject a failure into [`Engine::copy_prefix`] /
/// `copy_prefix_parts`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CopyFault {
    #[default]
    None,
    /// The `call`-th call after arming (1-based) fails, `after` ranges into
    /// it; the knob then disarms itself.  `call == 0` never fires.
    Nth { call: u32, after: usize },
    /// Every call fails `after` ranges into it, until the knob is set again.
    Always { after: usize },
}

/// Verification only: inject a failure into [`Engine::prefix_restore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RestoreFault {
    #[default]
    None,
    /// The `call`-th call after arming (1-based) fails, `after` pieces into
    /// it; the knob then disarms itself.  `call == 0` never fires.
    Nth { call: u32, after: usize },
    /// Every call fails `after` pieces into it, until the knob is set again.
    Always { after: usize },
}

/// Which positional ranges [`Engine::copy_prefix_parts`] copies; the ones
/// left out are filled with NaN in the target (negative controls).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowCopy {
    kv: bool,
    idx: bool,
    head: bool,
}

/// What admission decided for one request.
#[derive(Clone, Debug)]
pub struct Admission {
    pub slot: usize,
    pub prompt_len: usize,
    /// Prompt tokens whose state was reused: the resume point (0 on a miss).
    pub cached: usize,
    /// Longest common prefix of the prompt and any slot's tokens, before the
    /// cache-point rule.
    pub lcp: usize,
    /// Where the reused state came from; `None` on a miss.
    pub source: Option<CachePoint>,
    /// The slot the state was copied from (`slot` itself unless `copied`).
    pub from: usize,
    /// The rows `[0, cached)` were copied from another slot.
    pub copied: bool,
    /// That slot was busy (prefilling or decoding) at the time.
    pub from_busy: bool,
    /// The state came from the prefix store (`from` is then `slot`).
    pub store: bool,
    /// The state came from the O_DIRECT disk spill tier (`store` is also true).
    pub from_disk: bool,
    /// Whether the MTP head is in step with the trunk at the resume point.
    pub head: bool,
    /// The head's row `cached - 1` was computed from another token than the
    /// prompt's (see the module docs).
    pub head_stale: bool,
    /// Cached tokens the slot this request took held past the resume point
    /// (all of them on a miss) and lost: not kept by the prefix store.
    pub lost: usize,
    /// Ends of the prefill calls that built the reused state, up to
    /// `cached` (only with [`PrefixCache::set_record`]): the splits of the
    /// cold run that computes exactly the same.
    pub splits: Vec<usize>,
}

/// Running totals, for `/health` and `/metrics`.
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
    /// Hits whose state was copied from another slot, and the tokens they
    /// reused (included in `hits` / `cached_tokens`).
    pub copies: u64,
    pub copied_tokens: u64,
    /// Requests that waited for a running prefill to reach a cache point
    /// they share, rather than prefilling it themselves.
    pub waits: u64,
    /// Admissions (and pooled-KV evictions) that discarded cached state a
    /// slot held past the resume point, or all of it on a miss, without the
    /// prefix store keeping it, and the tokens that went with them.  A
    /// conversation whose slot another one takes loses its deep reuse
    /// points this way; with a prefix store that keeps them it stays 0.
    pub discards: u64,
    pub lost_tokens: u64,
    /// Hits resumed from the prefix store, and the tokens they reused
    /// (included in `hits` / `cached_tokens`).
    pub store_hits: u64,
    pub store_tokens: u64,
}

/// One saved state.
struct Snap {
    /// Stable identity (list indices move when snapshots are freed).
    uid: u64,
    pos: usize,
    kind: CachePoint,
    /// Pool segment.
    seg: usize,
    /// Last taken or used, for eviction.
    stamp: u64,
    /// The token the MTP head's last row consumed, when the head was in step.
    head_next: Option<u32>,
    mtp_rows: usize,
    ngram_ctx: Vec<u64>,
    /// Per slot: whether that slot's rows `[0, pos)` are the ones this
    /// snapshot was taken against.
    holders: Vec<bool>,
}

/// What a slot holds.
#[derive(Default)]
struct Entry {
    /// The tokens the trunk was fed in this slot, in order; its live-end
    /// state is the state after exactly these.  While the slot is busy: the
    /// committed tokens up to its latest snapshot.
    tokens: Vec<u32>,
    /// Idle and `tokens` describes the live-end state.
    valid: bool,
    busy: bool,
    /// The request that last used the slot.
    owner: u64,
    /// The token the head's last row consumed at the live end, when the
    /// request kept its head in step.
    head_next: Option<u32>,
    last_used: u64,
    /// A step failed while the slot was busy: do not trust it when released.
    tainted: bool,
    /// Where the prefill calls that built `tokens` ended (only with
    /// `record_calls`).
    calls: Vec<usize>,
    /// `(entry, r)`: the rows `[0, r)` were restored from that prefix-store
    /// entry and not overwritten since.
    origin: Option<(u64, usize)>,
}

/// A snapshot a call made due, taken once the head has been synced.
pub(crate) struct Owed {
    pub slot: usize,
    pub id: u64,
    pub pos: usize,
    pub kind: CachePoint,
    pub head_next: Option<u32>,
    /// The tokens fed up to `pos`.
    pub tokens: Vec<u32>,
    /// The call ends so far (with `record_calls`).
    pub calls: Vec<usize>,
    /// `(slot, request)` of the sequences forked from `slot` at or after
    /// `pos` before the snapshot was taken (`n > 1`): their rows `[0, pos)`
    /// are `slot`'s, so they hold it too.
    pub also: Vec<(usize, u64)>,
}

/// What a slot holds, for checks.
#[derive(Clone, Debug)]
pub struct EntryInfo {
    pub tokens: Vec<u32>,
    pub valid: bool,
    /// `(position, kind)` of each snapshot the slot holds, by position.
    pub snapshots: Vec<(usize, CachePoint)>,
    /// Ends of the prefill calls of the requests that built `tokens`
    /// (with [`PrefixCache::set_record`]).
    pub calls: Vec<usize>,
}

/// Where a resume point is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Point {
    /// An idle slot's live end.
    Live(usize),
    /// A snapshot (index into the pool's list).
    Snap(usize),
    /// A prefix-store entry's point (`uid`, `pos`, `on_disk`).
    Store { uid: u64, pos: usize, on_disk: bool },
}

pub struct PrefixCache {
    cfg: PrefixConfig,
    /// The prefix store, with `cfg.store_bytes` / `cfg.store_dir`.
    /// Declared BEFORE `bufs` so `DiskTier::drop` flushes and joins the
    /// writer thread before the snapshot pool `bufs` are freed.
    store: Option<Store>,
    /// Bytes of one snapshot segment (256-aligned).
    seg: usize,
    /// The pool: one buffer per segment.
    bufs: Vec<DeviceBuf>,
    /// Segments not in use.
    free: Vec<usize>,
    snaps: Vec<Snap>,
    entries: Vec<Entry>,
    clock: u64,
    stats: PrefixStats,
    owed: Vec<Owed>,
    fault: Fault,
    record_calls: bool,
    log: bool,
    prefer_busy: bool,
}

/// Verification only (`schedcheck --invariants`): break exactly one
/// prefix-cache invariant on purpose, so the checker has something to catch.
/// Every variant mutates host-side metadata alone -- never a `DeviceBuf`, never
/// a raw pointer, never a CUDA call -- and [`PrefixCache::restore_for_test`]
/// puts the exact prior value back.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixCorrupt {
    /// `prefix/entries-per-slot`: one entry too few.
    EntriesPerSlot,
    /// `prefix/snap-pool-conserved`: a pool segment that is neither held nor free.
    SnapPoolConserved,
    /// `prefix/snap-has-holder`: a snapshot no slot holds.
    SnapHasHolder,
    /// `prefix/snap-holders-sized`: a snapshot with one holder flag too many.
    SnapHoldersSized,
    /// `prefix/snap-within-tokens`: a snapshot past the tokens of a slot that
    /// holds it.
    SnapWithinTokens,
    /// `prefix/entry-flags`: a valid slot marked tainted.
    EntryFlags,
    /// `prefix/busy-is-in-use`: an idle slot marked busy.
    BusyIsInUse,
    /// `prefix/valid-is-idle`: a slot in use marked valid and idle.
    ValidIsIdle,
    /// `prefix/valid-length`: a valid slot whose tokens disagree with `seq_len`.
    ValidLength,
    /// `prefix/owed-well-formed`: an owed snapshot that carries the wrong
    /// number of tokens.
    OwedWellFormed,
}

/// What [`PrefixCache::corrupt_for_test`] replaced, for
/// [`PrefixCache::restore_for_test`].  Dropping it leaves the corruption in
/// place.
#[doc(hidden)]
#[must_use = "hand this to PrefixCache::restore_for_test, or the corruption stays"]
pub struct PrefixUndo(PrefixUndoInner);

enum PrefixUndoInner {
    EntriesPopped(Entry),
    FreePopped(usize),
    Holders(usize, Vec<bool>),
    SnapPos(usize, usize),
    Tainted(usize, bool),
    BusyOwner(usize, bool, u64),
    ValidBusyTainted(usize, bool, bool, bool),
    TokensPopped(usize),
    OwedPopped,
}

/// The best resume point in one slot holding `tokens`, with snapshots at
/// `snaps` (positions), for `prompt` with resume points capped at `limit`;
/// the live end counts only with `live`.  Returns the common prefix length
/// and, if a point is usable, `(r, None)` for the live end or `(r, Some(i))`
/// for `snaps[i]`.  The live end wins a tie (it needs no copy).
pub(crate) fn best_resume(
    tokens: &[u32],
    snaps: &[usize],
    prompt: &[u32],
    limit: usize,
    live: bool,
) -> (usize, Option<(usize, Option<usize>)>) {
    let lcp = tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    let cap = lcp.min(limit);
    let mut best: Option<(usize, Option<usize>)> = None;
    if live && !tokens.is_empty() && tokens.len() <= cap {
        best = Some((tokens.len(), None));
    }
    for (i, &p) in snaps.iter().enumerate() {
        if p > 0 && p <= cap && best.is_none_or(|(r, _)| p > r) {
            best = Some((p, Some(i)));
        }
    }
    (lcp, best)
}

/// The cache points of a prompt of `n` tokens resumed at `cached`, given the
/// message boundaries `msg` (any order) and the first image row `limit_image`
/// (see the module docs).  Returns `(position, kind)` sorted by position.
pub(crate) fn plan_cache_points(
    cfg: &PrefixConfig,
    n: usize,
    cached: usize,
    limit_image: usize,
    msg: &[usize],
) -> Vec<(usize, CachePoint)> {
    let mut v = Vec::new();
    if cfg.checkpoints == 0 {
        return v;
    }
    let mut m: Vec<usize> = msg.iter().copied().filter(|&c| c > cached && c < n && c <= limit_image).collect();
    m.sort_unstable();
    m.dedup();
    // with no cache point behind the request yet, the first boundary counts
    // like the last one (llama.cpp's rule); between them, the spacing
    let first_free = cached == 0;
    let mut prev = cached;
    for (k, &c) in m.iter().enumerate() {
        let edge = (k == 0 && first_free) || k + 1 == m.len();
        let spaced = c - prev >= cfg.min_spacing;
        if (edge || spaced) && c - prev >= cfg.min_split {
            v.push((c, CachePoint::Message));
            prev = c;
        }
    }
    if n >= cfg.tail_min_prompt && n > cfg.tail {
        let p = n - cfg.tail;
        // a boundary close before the end already serves a regenerate
        let near = v.last().is_some_and(|&(c, _)| p - c.min(p) < cfg.min_split);
        if p > cached && p <= limit_image && !near && v.last().is_none_or(|&(c, _)| c < p) {
            v.push((p, CachePoint::PromptTail));
        }
    }
    if n > cached && n <= limit_image {
        v.push((n, CachePoint::PromptEnd));
    }
    v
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
    /// Allocate a pool of `cfg.checkpoints * slots` snapshots for `engine`
    /// (call after the DFlash2 drafter, if any, is enabled: its ring is part
    /// of a snapshot).
    pub fn new(engine: &Engine, cfg: PrefixConfig) -> Result<Self, String> {
        let seg = engine.prefix_snapshot_bytes().next_multiple_of(256);
        let slots = engine.state.slots;
        let n = cfg.checkpoints * slots;
        let mut bufs = Vec::with_capacity(n);
        for i in 0..n {
            let b = DeviceBuf::new(seg).map_err(|e| format!("prefix cache: snapshot {i} of {n} ({seg} bytes): cuda {e}"))?;
            bufs.push(b);
        }
        let store = if cfg.store_bytes > 0 || cfg.store_dir.is_some() {
            Some(Store::new(
                cfg.store_bytes,
                cfg.store_dir.clone(),
                cfg.store_disk_bytes,
                cfg.store_ttl_secs,
                engine,
            )?)
        } else {
            None
        };
        let clock = store.as_ref().map_or(0, Store::max_disk_uid);
        Ok(Self {
            cfg,
            seg,
            bufs,
            free: (0..n).rev().collect(),
            snaps: Vec::new(),
            entries: (0..slots).map(|_| Entry::default()).collect(),
            clock,
            stats: PrefixStats::default(),
            owed: Vec::new(),
            fault: Fault::None,
            record_calls: false,
            log: false,
            prefer_busy: false,
            store,
        })
    }

    pub fn config(&self) -> PrefixConfig {
        self.cfg.clone()
    }
    /// Drain any completed background disk spills and kick off pending ones.
    pub fn poll_disk(&mut self, engine: &Engine) {
        if let Some(st) = self.store.as_mut() {
            st.poll_disk(engine, None);
        }
    }
    /// Block until all in-flight asynchronous disk spills finish.
    pub fn flush_disk(&mut self) {
        if let Some(st) = self.store.as_mut() {
            st.flush_disk();
        }
    }
    /// Verification/diagnostics: paths of all currently indexed on-disk entries.
    #[doc(hidden)]
    pub fn disk_entry_paths(&self) -> Vec<(u64, PathBuf)> {
        let Some(st) = self.store.as_ref() else { return Vec::new() };
        st.disk_entries().iter().map(|e| (e.uid, e.path.clone())).collect()
    }
    /// Verification/diagnostics: fingerprint of the disk tier (when enabled).
    #[doc(hidden)]
    pub fn disk_fingerprint(&self) -> Option<[u8; 32]> {
        self.store.as_ref().and_then(Store::disk_fingerprint)
    }
    /// Bytes of one snapshot.
    pub fn snapshot_bytes(&self) -> usize {
        self.seg
    }
    /// Device bytes of the snapshot pool.
    pub fn device_bytes(&self) -> usize {
        self.bufs.iter().map(|b| b.bytes()).sum()
    }
    /// The prefix store's counters and occupancy, when it is on.
    pub fn store_stats(&self) -> Option<StoreStats> {
        self.store.as_ref().map(|s| s.stats())
    }
    /// What the prefix store holds: `(tokens, (position, kind) of each
    /// point)` per entry, most recently used first (for checks and logs).
    pub fn store_entries(&self) -> Vec<(Vec<u32>, Vec<(usize, CachePoint)>)> {
        let Some(st) = self.store.as_ref() else { return Vec::new() };
        let mut v: Vec<&crate::prefixstore::StoreEntry> = st.entries.iter().collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.stamp));
        v.iter()
            .map(|e| {
                let mut p: Vec<(usize, CachePoint)> = e.points.iter().map(|p| (p.pos, p.kind)).collect();
                p.sort_by_key(|x| x.0);
                (e.tokens.clone(), p)
            })
            .collect()
    }
    pub fn stats(&self) -> PrefixStats {
        self.stats
    }
    /// Snapshots held, and the pool's capacity (`checkpoints * slots`).
    pub fn snapshots_held(&self) -> (usize, usize) {
        (self.snaps.len(), self.bufs.len())
    }
    /// Verification only: resume wrongly on purpose (see [`Fault`]).
    pub fn set_fault(&mut self, f: Fault) {
        self.fault = f;
    }
    /// Verification only: inject a failure into the prefix store's copies
    /// (see [`crate::prefixstore::StoreFault`]).  No-op when the store is off.
    #[doc(hidden)]
    pub fn set_store_fault(&mut self, f: crate::prefixstore::StoreFault) {
        if let Some(st) = self.store.as_ref() {
            st.set_fault(f);
        }
    }
    /// Verification: copy a snapshot hit from a busy holder when there is
    /// one (by default an idle holder is preferred; either gives the same
    /// bits).
    pub fn set_prefer_busy(&mut self, on: bool) {
        self.prefer_busy = on;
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
    pub(crate) fn logging(&self) -> bool {
        self.log
    }

    /// What `slot` holds.
    pub fn entry(&self, slot: usize) -> Option<EntryInfo> {
        let e = self.entries.get(slot)?;
        let mut snapshots: Vec<(usize, CachePoint)> =
            self.snaps.iter().filter(|s| s.holders[slot]).map(|s| (s.pos, s.kind)).collect();
        snapshots.sort_by_key(|s| s.0);
        Some(EntryInfo { tokens: e.tokens.clone(), valid: e.valid, snapshots, calls: e.calls.clone() })
    }

    /// Positions where `prompt` (to be resumed at `cached`) should end a call
    /// and take a snapshot, given the encoder's message boundaries `msg`.
    pub(crate) fn cache_points(&self, prompt: &[u32], cached: usize, limit_image: usize, msg: &[usize]) -> Vec<(usize, CachePoint)> {
        plan_cache_points(&self.cfg, prompt.len(), cached, limit_image, msg)
    }

    /// The deepest resume point for `prompt` over every slot, and the longest
    /// common prefix with any slot.
    fn best_point(&self, engine: &Engine, prompt: &[u32], limit: usize) -> (usize, Option<(usize, Point)>) {
        let mut best: Option<(usize, Point)> = None;
        let mut best_lcp = 0usize;
        for (s, e) in self.entries.iter().enumerate() {
            if e.tainted || !(e.valid || e.busy) {
                continue;
            }
            let held: Vec<usize> = (0..self.snaps.len()).filter(|&i| self.snaps[i].holders[s]).collect();
            let pos: Vec<usize> = held.iter().map(|&i| self.snaps[i].pos).collect();
            let live = e.valid && !e.busy && !engine.state.in_use[s];
            let (lcp, point) = best_resume(&e.tokens, &pos, prompt, limit, live);
            best_lcp = best_lcp.max(lcp);
            let Some((r, which)) = point else { continue };
            let p = match which {
                None => Point::Live(s),
                Some(k) => Point::Snap(held[k]),
            };
            let better = match best {
                None => true,
                Some((br, bp)) => {
                    r > br
                        || (r == br
                            && match (bp, p) {
                                (Point::Live(_), _) => false,
                                (Point::Snap(_), Point::Live(_)) => true,
                                // the same position from two lineages: one a
                                // free slot holds can resume in place
                                (Point::Snap(a), Point::Snap(b)) => !self.free_holder(engine, a) && self.free_holder(engine, b),
                                // (store points are compared after the slots)
                                (Point::Store { .. }, _) | (_, Point::Store { .. }) => false,
                            })
                }
            };
            if better {
                best = Some((r, p));
            }
        }
        // the prefix store: L1 RAM entries first, then L2 disk entries
        // (slots win ties over L1, and L1 wins ties over L2)
        if let Some(st) = self.store.as_ref() {
            for e in &st.entries {
                let pos: Vec<usize> = e.points.iter().map(|p| p.pos).collect();
                let (lcp, point) = best_resume(&e.tokens, &pos, prompt, limit, false);
                best_lcp = best_lcp.max(lcp);
                if let Some((r, Some(k))) = point {
                    if best.is_none_or(|(br, _)| r > br) {
                        best = Some((r, Point::Store { uid: e.uid, pos: e.points[k].pos, on_disk: false }));
                    }
                }
            }
            for e in st.disk_entries() {
                let pos: Vec<usize> = e.points.iter().map(|p| p.pos).collect();
                let (lcp, point) = best_resume(&e.tokens, &pos, prompt, limit, false);
                best_lcp = best_lcp.max(lcp);
                if let Some((r, Some(k))) = point {
                    if best.is_none_or(|(br, _)| r > br) {
                        best = Some((r, Point::Store { uid: e.uid, pos: e.points[k].pos, on_disk: true }));
                    }
                }
            }
        }
        (best_lcp, best)
    }

    fn free_holder(&self, engine: &Engine, i: usize) -> bool {
        self.snaps[i].holders.iter().enumerate().any(|(s, &h)| h && !engine.state.in_use[s])
    }

    /// The free slot (of `free`) a new sequence that reuses nothing should
    /// take: an empty one, else the least recently used (a miss's rule).
    pub(crate) fn victim(&self, free: &[usize]) -> Option<usize> {
        free.iter().copied().min_by_key(|&s| (self.entries[s].valid, self.entries[s].last_used))
    }

    /// The resume point `prompt` would get if it were admitted now.
    pub(crate) fn peek(&self, engine: &Engine, prompt: &[u32]) -> usize {
        let limit = resume_limit(engine, prompt);
        self.best_point(engine, prompt, limit).1.map_or(0, |b| b.0)
    }

    /// A request is about to wait for a running prefill (see
    /// [`PrefixStats::waits`]).
    pub(crate) fn note_wait(&mut self) {
        self.stats.waits += 1;
    }

    /// Admit a request: choose a free slot of `engine`, bind it, and bring
    /// its state to the resume point (see the module docs).
    ///
    /// Without `allow_hit` the request is admitted as a miss; with `clear`
    /// its slot is cleared completely (a cold reference run, for checks).
    pub(crate) fn admit(&mut self, engine: &mut Engine, id: u64, prompt: &[u32], allow_hit: bool, clear: bool) -> Result<Admission, String> {
        if let Some(st) = self.store.as_mut() {
            st.poll_disk(engine, None);
        }
        let limit = resume_limit(engine, prompt);
        let (lcp, best) = if allow_hit { self.best_point(engine, prompt, limit) } else { (0, None) };
        self.clock += 1;
        self.stats.prompt_tokens += prompt.len() as u64;
        let slots = engine.state.slots;
        let free: Vec<usize> = (0..slots).filter(|&s| !engine.state.in_use[s]).collect();
        if free.is_empty() {
            return Err("no free sequence slot".into());
        }
        let held_len = |e: &Entry| if e.valid { e.tokens.len() } else { 0 };
        let store_on = self.store.is_some();
        let Some((r, point)) = best else {
            // a miss: an empty slot, else the least recently used
            let slot = *free.iter().min_by_key(|&&s| (self.entries[s].valid, self.entries[s].last_used)).expect("a free slot");
            let lost = held_len(&self.entries[slot]);
            let stored = self.spill(engine, slot, None);
            let lost = self.note_lost(lost, stored);
            let reset = if clear { SlotReset::All } else { SlotReset::State };
            engine.claim_sequence(slot, reset)?;
            self.unhold(slot, 0);
            self.entries[slot].calls.clear();
            self.begin(slot, id, 0);
            self.stats.misses += 1;
            return Ok(Admission {
                slot,
                prompt_len: prompt.len(),
                cached: 0,
                lcp,
                source: None,
                from: slot,
                copied: false,
                from_busy: false,
                store: false,
                from_disk: false,
                head: false,
                head_stale: false,
                splits: Vec::new(),
                lost,
            });
        };
        // cached tokens the slot this request takes loses (see `note_lost`)
        let mut lost_tokens = 0usize;
        let mut from_disk = false;
        let (slot, from, source, head_next) = match point {
            Point::Live(s) => {
                engine.claim_sequence(s, SlotReset::Keep)?;
                (s, s, CachePoint::LiveEnd, self.entries[s].head_next)
            }
            Point::Snap(i) => {
                // the free slot that loses the fewest cached tokens
                let (uid, holders, head_rows) = {
                    let sn = &self.snaps[i];
                    (sn.uid, sn.holders.clone(), sn.mtp_rows.min(r))
                };
                let slot = *free
                    .iter()
                    .min_by_key(|&&x| {
                        let e = &self.entries[x];
                        // (with a store, another slot's state is stored, not
                        // lost: the least recently used one then)
                        let lost = if holders[x] {
                            held_len(e).saturating_sub(r)
                        } else if store_on {
                            0
                        } else {
                            held_len(e)
                        };
                        (lost, !holders[x], store_on && e.valid, e.last_used)
                    })
                    .expect("a free slot");
                // copy from a holder: an idle one unless told otherwise (all
                // hold the same bits)
                let from = if holders[slot] {
                    slot
                } else {
                    let busy = self.prefer_busy;
                    (0..slots)
                        .filter(|&s| holders[s])
                        .min_by_key(|&s| (engine.state.in_use[s] != busy, s))
                        .expect("a snapshot has a holder")
                };
                // What the slot held past `r` is about to go, whether the
                // resume is in place or a copy comes in: the store takes it
                // first.  (It used to be spilled only for a copy, so a
                // conversation's deeper state was lost even with a store
                // when the slot itself held the snapshot.)
                let held = held_len(&self.entries[slot]);
                let lost = if from == slot { held.saturating_sub(r) } else { held };
                let stored = if lost > 0 || from != slot { self.spill(engine, slot, None) } else { true };
                lost_tokens = self.note_lost(lost, stored);
                engine.claim_sequence(slot, SlotReset::Keep)?;
                let (kind, head_next) = match self.resume_snap(engine, slot, from, r, head_rows, uid, prompt) {
                    Ok(got) => got,
                    Err(e) => {
                        self.forget(slot);
                        engine.free_sequence(slot);
                        return Err(e);
                    }
                };
                (slot, from, kind, head_next)
            }
            Point::Store { uid, pos, on_disk } => {
                // a free slot: an empty one, else the least recently used
                // (it is stored itself first)
                let slot = *free.iter().min_by_key(|&&x| (self.entries[x].valid, self.entries[x].last_used)).expect("a free slot");
                let lost = held_len(&self.entries[slot]);
                let stored = self.spill(engine, slot, Some(uid));
                lost_tokens = self.note_lost(lost, stored);
                engine.claim_sequence(slot, SlotReset::Keep)?;
                let fault = self.fault;
                let what = fault.copy();
                let skip = move |p: Part| match p {
                    Part::Kv => !what.kv,
                    Part::Idx => !what.idx,
                    Part::Head => !what.head,
                };
                let clock = self.clock;
                let st = self.store.as_mut().expect("a store");
                let got = st.restore(engine, slot, uid, pos, on_disk, clock, &skip, fault == Fault::SkipStoreState);
                let got = match got {
                    Ok(g) => g,
                    Err(RestoreError::Corrupt(msg)) => {
                        // A torn/corrupt/expired disk file was already dropped and
                        // unlinked: reset the slot and fall back cleanly to a cold miss.
                        eprintln!("[tenyak] prefix disk: entry {uid} dropped ({msg}); falling back to cold prefill");
                        engine.free_sequence(slot);
                        let reset = if clear { SlotReset::All } else { SlotReset::State };
                        engine.claim_sequence(slot, reset)?;
                        self.unhold(slot, 0);
                        self.entries[slot].calls.clear();
                        self.begin(slot, id, 0);
                        self.stats.misses += 1;
                        return Ok(Admission {
                            slot,
                            prompt_len: prompt.len(),
                            cached: 0,
                            lcp,
                            source: None,
                            from: slot,
                            copied: false,
                            from_busy: false,
                            store: false,
                            from_disk: false,
                            head: false,
                            head_stale: false,
                            splits: Vec::new(),
                            lost: lost_tokens,
                        });
                    }
                    Err(RestoreError::Fatal(e)) => {
                        self.forget(slot);
                        engine.free_sequence(slot);
                        return Err(e);
                    }
                };
                self.unhold(slot, 0);
                let e = &mut self.entries[slot];
                e.tokens = prompt[..r].to_vec();
                e.calls = got.calls;
                // Disk restores stay out of L1 superseded/take_points bookkeeping.
                e.origin = (!got.from_disk).then_some((uid, r));
                from_disk = got.from_disk;
                self.stats.store_hits += 1;
                self.stats.store_tokens += r as u64;
                (slot, slot, got.kind, got.head_next)
            }
        };
        let store = matches!(point, Point::Store { .. });
        let from_busy = from != slot && engine.state.in_use[from] && self.entries[from].busy;
        let head_rows = engine.mtp.as_ref().map(|m| m.rows[slot]);
        let head = head_next.is_some() && head_rows == Some(r);
        let head_stale = head && head_next != prompt.get(r).copied();
        let splits = if self.record_calls {
            self.entries[slot].calls.iter().copied().filter(|&c| c <= r).collect()
        } else {
            Vec::new()
        };
        self.begin(slot, id, r);
        self.stats.hits += 1;
        self.stats.cached_tokens += r as u64;
        Ok(Admission {
            slot,
            prompt_len: prompt.len(),
            cached: r,
            lcp,
            source: Some(source),
            from,
            copied: from != slot,
            from_busy,
            store,
            from_disk,
            head,
            head_stale,
            splits,
            lost: lost_tokens,
        })
    }

    /// Copy positional rows (when `from != slot`) and restore snapshot `uid`
    /// into already-claimed `slot`.  Caller must call [`Self::forget`] and
    /// [`Engine::free_sequence`] on error.
    #[allow(clippy::too_many_arguments)]
    fn resume_snap(
        &mut self,
        engine: &mut Engine,
        slot: usize,
        from: usize,
        r: usize,
        head_rows: usize,
        uid: u64,
        prompt: &[u32],
    ) -> Result<(CachePoint, Option<u32>), String> {
        if from != slot {
            engine.copy_prefix_parts(from, slot, r, head_rows, self.fault.copy())?;
            // the slot now holds `from`'s rows [0, r), and with them
            // the snapshots taken against them (and where those rows
            // came from in the prefix store)
            self.unhold(slot, 0);
            self.entries[slot].origin = self.entries[from].origin.map(|(u, o)| (u, o.min(r)));
            for s in self.snaps.iter_mut() {
                if s.holders[from] && s.pos <= r {
                    s.holders[slot] = true;
                }
            }
            // (the prompt agrees with every holder's tokens up to r)
            let tokens = prompt[..r].to_vec();
            let calls: Vec<usize> = self.entries[from].calls.iter().copied().filter(|&c| c <= r).collect();
            let e = &mut self.entries[slot];
            e.tokens = tokens;
            e.calls = calls;
        }
        let i = self.snaps.iter().position(|s| s.uid == uid).expect("the snapshot a hit restores is held");
        self.restore(engine, slot, i)?;
        if from != slot {
            self.stats.copies += 1;
            self.stats.copied_tokens += r as u64;
        }
        let s = &self.snaps[i];
        Ok((s.kind, s.head_next))
    }

    /// `lost` cached tokens of a slot are gone unless the store kept them
    /// (`stored`): count what was not kept, for `/health`, `/metrics` and
    /// the log, and return it (`Admission::lost`).
    fn note_lost(&mut self, lost: usize, stored: bool) -> usize {
        let lost = if stored { 0 } else { lost };
        if lost > 0 {
            self.stats.discards += 1;
            self.stats.lost_tokens += lost as u64;
        }
        lost
    }

    /// The pooled KV cache is about to evict idle `slot`: store what it
    /// holds first, then forget it ([`PrefixCache::forget`]), counting what
    /// the store did not keep.
    pub(crate) fn evict(&mut self, engine: &Engine, slot: usize) {
        let lost = if self.entries[slot].valid { self.entries[slot].tokens.len() } else { 0 };
        let stored = self.spill(engine, slot, None);
        self.note_lost(lost, stored);
        self.forget(slot);
    }

    /// `slot` no longer holds the rows of its snapshots past `p`: drop it
    /// from their holders, and free the snapshots nobody holds any more.
    fn unhold(&mut self, slot: usize, p: usize) {
        let o = &mut self.entries[slot].origin;
        *o = o.filter(|_| p > 0).map(|(u, r)| (u, r.min(p)));
        for s in self.snaps.iter_mut() {
            if s.pos > p {
                s.holders[slot] = false;
            }
        }
        let free = &mut self.free;
        self.snaps.retain(|s| {
            let keep = s.holders.iter().any(|&h| h);
            if !keep {
                free.push(s.seg);
            }
            keep
        });
    }

    /// `slot` is about to lose everything it holds (another request takes
    /// it from position 0, or the pooled KV cache releases its pages): copy
    /// its rows, its live end and the snapshots it holds into the prefix
    /// store first ([`crate::prefixstore`]).  `protect`: an entry that must
    /// survive (the one a hit is about to restore from).  Does nothing
    /// without a store, or when the slot holds no idle, valid state.
    /// Returns whether the state was stored.
    pub(crate) fn spill(&mut self, engine: &Engine, slot: usize, protect: Option<u64>) -> bool {
        if self.store.is_none() {
            return false;
        }
        let e = &self.entries[slot];
        let len = e.tokens.len();
        if !e.valid || e.busy || e.tainted || len == 0 || engine.state.in_use[slot] || engine.state.seq_len[slot] != len {
            return false;
        }
        if engine.state.paged && engine.kv_rows(slot) < len {
            return false;
        }
        let mtp_rows = engine.mtp.as_ref().map_or(0, |m| m.rows[slot]);
        let head_rows = mtp_rows.min(len);
        // the live end and its rows must fit without evicting `protect`:
        // checked before anything is taken out of the entry it came from, so
        // a save that could only fail leaves that entry and every other one
        // exactly as they were
        self.store.as_mut().expect("a store").poll_disk(engine, protect);
        if !self.store.as_ref().expect("a store").can_save(engine, len, head_rows, protect) {
            self.store.as_mut().expect("a store").note_skipped();
            if self.log {
                eprintln!("[tenyak] prefix store: slot {slot} ({len} tokens) does not fit the store; not stored");
            }
            return false;
        }
        let e = &self.entries[slot];
        let (tokens, calls, head_next, origin) = (e.tokens.clone(), e.calls.clone(), e.head_next, e.origin);
        self.clock += 1;
        let clock = self.clock;
        let live = NewPoint {
            pos: len,
            kind: CachePoint::LiveEnd,
            mtp_rows,
            head_next,
            ngram_ctx: engine.state.ngram_ctx[slot].clone(),
            stamp: clock,
            from: PointSource::Slot(slot),
        };
        let st = self.store.as_mut().expect("a store");
        // the entry the rows came from: its points up to where they agree
        // are taken over (it is dropped when none is left); its message
        // boundaries are kept (a system prompt others share, an edit point),
        // an earlier turn's live end, prompt end and tail are not
        let mut others: Vec<NewPoint> = Vec::new();
        if let Some((u, r)) = origin.filter(|o| Some(o.0) != protect) {
            for p in st.take_points(u, r.min(len - 1), head_rows) {
                if p.kind == CachePoint::Message {
                    others.push(Store::moved(p));
                } else {
                    st.discard(Store::moved(p));
                }
            }
        }
        for sn in self.snaps.iter().filter(|s| s.holders[slot] && s.pos < len && s.mtp_rows.min(s.pos) <= head_rows) {
            if !others.iter().any(|o| o.pos == sn.pos) {
                others.push(NewPoint {
                    pos: sn.pos,
                    kind: sn.kind,
                    mtp_rows: sn.mtp_rows,
                    head_next: sn.head_next,
                    ngram_ctx: sn.ngram_ctx.clone(),
                    stamp: sn.stamp,
                    from: PointSource::Pool(self.bufs[sn.seg].as_ptr()),
                });
            }
        }
        // the live end and the most recently used `checkpoints` others
        others.sort_by_key(|p| std::cmp::Reverse(p.stamp));
        for p in others.drain(self.cfg.checkpoints.min(others.len())..) {
            st.discard(p);
        }
        let n = others.len() + 1;
        let mut points = vec![live];
        points.extend(others);
        let calls = if self.record_calls { calls } else { Vec::new() };
        match st.save(engine, slot, clock, tokens, calls, head_rows, points, protect, clock) {
            Ok(true) => {
                if self.log {
                    let s = st.stats();
                    eprintln!(
                        "[tenyak] prefix store: slot {slot} stored ({len} tokens, {n} resume points); {} entries, {:.0} of {:.0} MiB",
                        s.entries,
                        s.used_bytes as f64 / 1048576.0,
                        s.budget_bytes as f64 / 1048576.0
                    );
                }
                true
            }
            Ok(false) => {
                if self.log {
                    eprintln!("[tenyak] prefix store: slot {slot} ({len} tokens) does not fit the store; not stored");
                }
                false
            }
            Err(err) => {
                eprintln!("[tenyak] prefix store: storing slot {slot} failed ({err})");
                false
            }
        }
    }

    /// Mark `slot` busy for request `id`, resumed at `r`: its tokens and
    /// snapshots past `r` no longer describe it.
    fn begin(&mut self, slot: usize, id: u64, r: usize) {
        self.unhold(slot, r);
        let clock = self.clock;
        let e = &mut self.entries[slot];
        e.tokens.truncate(r);
        e.calls.retain(|&c| c <= r);
        e.busy = true;
        e.valid = false;
        e.owner = id;
        e.head_next = None;
        e.last_used = clock;
        e.tainted = false;
    }

    /// Copy snapshot `i` into `slot` and set the host state to its position.
    fn restore(&mut self, engine: &mut Engine, slot: usize, i: usize) -> Result<(), String> {
        self.snaps[i].stamp = self.clock;
        let (pos, seg) = (self.snaps[i].pos, self.snaps[i].seg);
        let n_linear = engine.state.n_linear;
        match self.fault {
            Fault::SkipRestore => {}
            Fault::SkipRecurrent => engine.prefix_restore(slot, &self.bufs[seg], 0, n_linear)?,
            Fault::WrongSnapshot => {
                let other = self.snaps.iter().find(|s| s.pos != pos && s.holders[slot]).or_else(|| self.snaps.iter().find(|s| s.pos != pos));
                if let Some(o) = other {
                    engine.prefix_restore(slot, &self.bufs[o.seg], 0, 0)?;
                }
            }
            _ => engine.prefix_restore(slot, &self.bufs[seg], 0, 0)?,
        }
        let s = &self.snaps[i];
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
        if !self.bufs.is_empty() {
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
        // (a slot never holds a snapshot at a cache point past its resume
        // point; drop one anyway rather than hold two)
        for s in self.snaps.iter_mut() {
            if s.pos == o.pos {
                s.holders[o.slot] = false;
            }
        }
        self.unhold(o.slot, usize::MAX);
        let seg = match self.free.pop() {
            Some(g) => g,
            None => {
                let i = (0..self.snaps.len()).min_by_key(|&i| self.snaps[i].stamp).ok_or("an empty pool")?;
                self.snaps.swap_remove(i).seg
            }
        };
        if let Err(e) = engine.prefix_save(o.slot, &self.bufs[seg], 0) {
            self.free.push(seg);
            return Err(e);
        }
        let mtp_rows = engine.mtp.as_ref().map_or(0, |m| m.rows[o.slot]);
        let head_next = o.head_next.filter(|_| engine.mtp.is_some() && mtp_rows == o.pos);
        let mut holders = vec![false; self.entries.len()];
        holders[o.slot] = true;
        for &(c, id) in &o.also {
            let e = &self.entries[c];
            if e.owner == id && !e.tainted && engine.state.seq_len[c] >= o.pos {
                holders[c] = true;
            }
        }
        self.snaps.push(Snap {
            uid: self.clock,
            pos: o.pos,
            kind: o.kind,
            seg,
            stamp: self.clock,
            head_next,
            mtp_rows,
            ngram_ctx: engine.state.ngram_ctx[o.slot].clone(),
            holders,
        });
        let e = &mut self.entries[o.slot];
        e.tokens = o.tokens;
        if self.record_calls {
            e.calls = o.calls;
        }
        self.stats.snapshots += 1;
        Ok(())
    }

    /// Request `id` left `slot`: it was fed `fed`, and its head's last row
    /// consumed `head_next` if the head was kept in step; `calls` are the
    /// call ends of the whole history (with `record_calls`).  The slot
    /// becomes reusable when `fed` agrees with the engine's length for it.
    pub(crate) fn release(&mut self, engine: &Engine, slot: usize, id: u64, fed: Vec<u32>, head_next: Option<u32>, calls: Vec<usize>) {
        self.clock += 1;
        let clock = self.clock;
        if self.entries[slot].owner != id {
            return;
        }
        let tainted = self.entries[slot].tainted;
        let ok = !tainted && fed.len() == engine.state.seq_len[slot];
        if !ok && !tainted {
            eprintln!(
                "[tenyak] prefix cache: slot {slot} was fed {} tokens but holds {}; not reused",
                fed.len(),
                engine.state.seq_len[slot]
            );
        }
        if !ok {
            self.unhold(slot, 0);
        }
        let record = self.record_calls;
        let e = &mut self.entries[slot];
        e.busy = false;
        e.valid = ok;
        e.tokens = if ok { fed } else { Vec::new() };
        e.head_next = head_next;
        e.last_used = clock;
        e.tainted = false;
        if record {
            e.calls = calls;
        }
    }

    /// Request `id` starts in `dst` as a fork of the sequence `src` ran at
    /// `pos` (`n > 1`, see [`crate::Scheduler::submit_n`]): `dst`'s rows
    /// `[0, pos)` were just copied from `src` (`Some`), or are already the
    /// same ones (`None`: `dst` held another sequence of the same fork).  The
    /// slot then holds the snapshots at or before `pos` its rows were taken
    /// against, including any `src` still owes; nothing is counted as a
    /// hit or a miss (the request was admitted once).
    pub(crate) fn fork(&mut self, src: Option<usize>, dst: usize, id: u64, prompt: &[u32], pos: usize, calls: &[usize]) {
        self.clock += 1;
        if let Some(src) = src {
            self.unhold(dst, 0);
            for s in self.snaps.iter_mut() {
                if s.holders[src] && s.pos <= pos {
                    s.holders[dst] = true;
                }
            }
            for o in self.owed.iter_mut() {
                if o.slot == src && o.pos <= pos {
                    o.also.push((dst, id));
                }
            }
        }
        self.begin(dst, id, pos);
        let record = self.record_calls;
        let e = &mut self.entries[dst];
        e.tokens = prompt[..pos].to_vec();
        if record {
            e.calls = calls.iter().copied().filter(|&c| c <= pos).collect();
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
        self.entries.get(slot).is_some_and(|e| e.owner == id && !e.busy)
    }

    /// `slot`'s KV pages are gone (the pooled KV cache evicted an idle slot
    /// or preempted the request in it): forget what it held, its live end
    /// and its holding of snapshots (a snapshot nobody else holds is
    /// freed), and any snapshot still owed for it.
    pub(crate) fn forget(&mut self, slot: usize) {
        self.owed.retain(|o| o.slot != slot);
        for o in self.owed.iter_mut() {
            o.also.retain(|&(s, _)| s != slot);
        }
        self.unhold(slot, 0);
        let e = &mut self.entries[slot];
        e.tokens.clear();
        e.calls.clear();
        e.valid = false;
        e.busy = false;
        e.owner = u64::MAX;
        e.head_next = None;
    }

    /// The slots whose rows `prompt`'s best resume point needs (the slot of
    /// a live end, or the holders of a snapshot): the pooled KV cache evicts
    /// them last when it makes room for that prompt.
    pub(crate) fn sources(&self, engine: &Engine, prompt: &[u32]) -> Vec<usize> {
        let limit = resume_limit(engine, prompt);
        match self.best_point(engine, prompt, limit).1 {
            None => Vec::new(),
            Some((_, Point::Live(s))) => vec![s],
            Some((_, Point::Snap(i))) => (0..engine.state.slots).filter(|&s| self.snaps[i].holders[s]).collect(),
            Some((_, Point::Store { .. })) => Vec::new(),
        }
    }

    /// When `slot` was last used (the clock of its last admission or release).
    pub(crate) fn last_used(&self, slot: usize) -> u64 {
        self.entries[slot].last_used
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
            e.head_next = None;
        }
        for s in self.snaps.drain(..) {
            self.free.push(s.seg);
        }
        if let Some(st) = self.store.as_mut() {
            st.clear();
        }
    }

    /// Check the prefix cache (and, if enabled, prefix store) invariants at a quiescent point.
    pub fn check_invariants(&self, engine: &Engine) -> Result<(), String> {
        let slots = self.entries.len();

        // 1. entries-per-slot
        if slots != engine.state.slots {
            return Err(format!(
                "prefix/entries-per-slot: {slots} entries for {} slots",
                engine.state.slots
            ));
        }

        // 2. snap-pool-conserved
        let cap = self.bufs.len();
        if self.snaps.len() + self.free.len() != cap {
            return Err(format!(
                "prefix/snap-pool-conserved: pool: {} snapshots + {} free != {cap} segments",
                self.snaps.len(), self.free.len()
            ));
        }
        let mut seen = vec![false; cap];
        for s in &self.snaps {
            if s.seg >= cap {
                return Err(format!(
                    "prefix/snap-pool-conserved: snapshot at {} names segment {} out of range ({cap} segments)",
                    s.pos, s.seg
                ));
            }
            if seen[s.seg] {
                return Err(format!("prefix/snap-pool-conserved: segment {} is used twice", s.seg));
            }
            seen[s.seg] = true;
        }
        for &seg in &self.free {
            if seg >= cap {
                return Err(format!(
                    "prefix/snap-pool-conserved: free list names segment {seg} out of range ({cap} segments)"
                ));
            }
            if seen[seg] {
                return Err(format!("prefix/snap-pool-conserved: segment {seg} is used twice"));
            }
            seen[seg] = true;
        }

        // 3. snap-has-holder
        for s in &self.snaps {
            if !s.holders.iter().any(|&h| h) {
                return Err(format!(
                    "prefix/snap-has-holder: snapshot at {} (segment {}) has no holder",
                    s.pos, s.seg
                ));
            }
        }

        // 4. snap-holders-sized (checked before indexing entries[x] in snap-within-tokens)
        for s in &self.snaps {
            if s.holders.len() != slots {
                return Err(format!(
                    "prefix/snap-holders-sized: snapshot at {} has {} holder flags for {slots} slots",
                    s.pos, s.holders.len()
                ));
            }
        }

        // 5. snap-within-tokens (verify-then-keep: report, never weaken)
        for s in &self.snaps {
            for (x, &held) in s.holders.iter().enumerate() {
                if held && s.pos > self.entries[x].tokens.len() {
                    return Err(format!(
                        "prefix/snap-within-tokens: slot {x} holds a snapshot at {} but its entry has {} tokens",
                        s.pos, self.entries[x].tokens.len()
                    ));
                }
            }
        }

        // 6. entry-flags (deliberately excludes `e.calls`)
        for (s, e) in self.entries.iter().enumerate() {
            let ok = !(e.valid && e.busy)
                && (!e.valid || !e.tainted)
                && (!e.busy || e.owner != u64::MAX)
                && (e.valid || e.busy || e.tokens.is_empty());
            if !ok {
                return Err(format!(
                    "prefix/entry-flags: slot {s}: valid {} busy {} tainted {} owner {} tokens {}",
                    e.valid, e.busy, e.tainted, e.owner, e.tokens.len()
                ));
            }
        }

        // 7. busy-is-in-use
        for (s, e) in self.entries.iter().enumerate() {
            if e.busy && engine.state.in_use.get(s).copied() != Some(true) {
                return Err(format!(
                    "prefix/busy-is-in-use: slot {s} is marked busy for request {} but the engine slot is free",
                    e.owner
                ));
            }
        }

        // 8. valid-is-idle
        for (s, e) in self.entries.iter().enumerate() {
            if e.valid && engine.state.in_use.get(s).copied() != Some(false) {
                return Err(format!(
                    "prefix/valid-is-idle: slot {s} is marked valid (idle, cached) but the engine slot is in use"
                ));
            }
        }

        // 9. valid-length
        for (s, e) in self.entries.iter().enumerate() {
            if e.valid {
                match engine.state.seq_len.get(s).copied() {
                    Some(len) if len == e.tokens.len() => {}
                    Some(len) => {
                        return Err(format!(
                            "prefix/valid-length: slot {s} is valid with {} tokens but seq_len {len}",
                            e.tokens.len()
                        ));
                    }
                    None => {
                        return Err(format!(
                            "prefix/valid-length: slot {s} is valid with {} tokens but engine has no seq_len entry",
                            e.tokens.len()
                        ));
                    }
                }
            }
        }

        // 10. owed-well-formed (verify-then-keep: report, never weaken)
        for o in &self.owed {
            if o.slot >= slots {
                return Err(format!(
                    "prefix/owed-well-formed: owed snapshot for slot {} is out of range ({slots} slots)",
                    o.slot
                ));
            }
            for &(s, _) in &o.also {
                if s >= slots {
                    return Err(format!(
                        "prefix/owed-well-formed: owed snapshot for slot {} names fork slot {s} out of range ({slots} slots)",
                        o.slot
                    ));
                }
            }
            if o.tokens.len() != o.pos {
                return Err(format!(
                    "prefix/owed-well-formed: owed snapshot for slot {} at {} carries {} tokens",
                    o.slot, o.pos, o.tokens.len()
                ));
            }
        }

        // Delegate to Store
        if let Some(st) = self.store.as_ref() {
            st.check_invariants(engine)?;
        }

        Ok(())
    }

    /// Verification only: break one prefix-cache invariant (see
    /// [`PrefixCorrupt`]) and hand back the token that undoes it.  Fails
    /// without touching anything when the state it needs is not there.
    ///
    /// Every arm first refuses unless the invariant it is about to break
    /// currently holds, so a second call made without the first undo returns
    /// `Err` instead of capturing an already-corrupted value in its token.
    #[doc(hidden)]
    pub fn corrupt_for_test(&mut self, engine: &Engine, c: PrefixCorrupt) -> Result<PrefixUndo, String> {
        let slots = self.entries.len();
        match c {
            PrefixCorrupt::EntriesPerSlot => {
                // the invariant itself: one entry per engine slot
                if slots != engine.state.slots {
                    return Err(format!("prefix/entries-per-slot: {slots} entries for {} slots", engine.state.slots));
                }
                match self.entries.pop() {
                    Some(e) => Ok(PrefixUndo(PrefixUndoInner::EntriesPopped(e))),
                    None => Err("prefix/entries-per-slot: there are no entries".into()),
                }
            }
            PrefixCorrupt::SnapPoolConserved => {
                // the invariant itself: every pool segment is held or free
                if self.snaps.len() + self.free.len() != self.bufs.len() {
                    return Err(format!(
                        "prefix/snap-pool-conserved: the pool already holds {} snapshots + {} free for {} segments",
                        self.snaps.len(),
                        self.free.len(),
                        self.bufs.len()
                    ));
                }
                match self.free.pop() {
                    Some(seg) => Ok(PrefixUndo(PrefixUndoInner::FreePopped(seg))),
                    None => Err("prefix/snap-pool-conserved: the free list is empty".into()),
                }
            }
            PrefixCorrupt::SnapHasHolder => {
                // the invariant itself: every snapshot has a holder
                if self.snaps.iter().any(|s| !s.holders.iter().any(|&h| h)) {
                    return Err("prefix/snap-has-holder: a snapshot already has no holder".into());
                }
                let Some(s) = self.snaps.first() else {
                    return Err("prefix/snap-has-holder: no snapshot is held".into());
                };
                let old = s.holders.clone();
                for h in self.snaps[0].holders.iter_mut() {
                    *h = false;
                }
                Ok(PrefixUndo(PrefixUndoInner::Holders(0, old)))
            }
            PrefixCorrupt::SnapHoldersSized => {
                // the invariant itself: every snapshot has one flag per slot
                if self.snaps.iter().any(|s| s.holders.len() != slots) {
                    return Err(format!("prefix/snap-holders-sized: a snapshot already has a holder count other than {slots}"));
                }
                let Some(s) = self.snaps.first() else {
                    return Err("prefix/snap-holders-sized: no snapshot is held".into());
                };
                if !s.holders.iter().any(|&h| h) {
                    return Err("prefix/snap-holders-sized: the snapshot has no holder, so snap-has-holder would fire first".into());
                }
                let old = s.holders.clone();
                self.snaps[0].holders.push(false);
                Ok(PrefixUndo(PrefixUndoInner::Holders(0, old)))
            }
            PrefixCorrupt::SnapWithinTokens => {
                // the invariant itself: a slot's snapshot is within its tokens
                for s in &self.snaps {
                    for (x, &held) in s.holders.iter().enumerate() {
                        if held && x < self.entries.len() && s.pos > self.entries[x].tokens.len() {
                            return Err(format!(
                                "prefix/snap-within-tokens: slot {x} already holds a snapshot at {} with {} tokens",
                                s.pos,
                                self.entries[x].tokens.len()
                            ));
                        }
                    }
                }
                let mut found: Option<(usize, usize)> = None;
                'scan: for (i, s) in self.snaps.iter().enumerate() {
                    for (x, &held) in s.holders.iter().enumerate() {
                        if held && x < self.entries.len() {
                            found = Some((i, x));
                            break 'scan;
                        }
                    }
                }
                let Some((i, x)) = found else {
                    return Err("prefix/snap-within-tokens: no snapshot has a holder".into());
                };
                let old = self.snaps[i].pos;
                self.snaps[i].pos = self.entries[x].tokens.len() + 1;
                Ok(PrefixUndo(PrefixUndoInner::SnapPos(i, old)))
            }
            PrefixCorrupt::EntryFlags => {
                // the invariant itself (the same predicate the checker uses)
                for (s, e) in self.entries.iter().enumerate() {
                    let ok = !(e.valid && e.busy)
                        && (!e.valid || !e.tainted)
                        && (!e.busy || e.owner != u64::MAX)
                        && (e.valid || e.busy || e.tokens.is_empty());
                    if !ok {
                        return Err(format!(
                            "prefix/entry-flags: slot {s} is already misflagged (valid {} busy {} tainted {})",
                            e.valid, e.busy, e.tainted
                        ));
                    }
                }
                let s = (0..slots)
                    .find(|&s| self.entries[s].valid && !self.entries[s].tainted)
                    .ok_or("prefix/entry-flags: no valid, untainted slot")?;
                let old = std::mem::replace(&mut self.entries[s].tainted, true);
                Ok(PrefixUndo(PrefixUndoInner::Tainted(s, old)))
            }
            PrefixCorrupt::BusyIsInUse => {
                // the invariant itself: a busy entry's engine slot is in use
                for (s, e) in self.entries.iter().enumerate() {
                    if e.busy && engine.state.in_use.get(s).copied() != Some(true) {
                        return Err(format!("prefix/busy-is-in-use: slot {s} is already busy with a free engine slot"));
                    }
                }
                let s = (0..slots)
                    .find(|&s| {
                        let e = &self.entries[s];
                        !e.valid && !e.busy && engine.state.in_use.get(s).copied() == Some(false)
                    })
                    .ok_or("prefix/busy-is-in-use: no idle slot with a free entry")?;
                let e = &mut self.entries[s];
                let old = (e.busy, e.owner);
                e.busy = true;
                e.owner = 0;
                Ok(PrefixUndo(PrefixUndoInner::BusyOwner(s, old.0, old.1)))
            }
            PrefixCorrupt::ValidIsIdle => {
                // the invariant itself: a valid entry's engine slot is idle
                for (s, e) in self.entries.iter().enumerate() {
                    if e.valid && engine.state.in_use.get(s).copied() != Some(false) {
                        return Err(format!("prefix/valid-is-idle: slot {s} is already valid with the engine slot in use"));
                    }
                }
                let s = (0..slots)
                    .find(|&s| {
                        let e = &self.entries[s];
                        e.busy && engine.state.in_use.get(s).copied() == Some(true)
                    })
                    .ok_or("prefix/valid-is-idle: no slot is busy and in use")?;
                let e = &mut self.entries[s];
                let old = (e.valid, e.busy, e.tainted);
                e.valid = true;
                e.busy = false;
                e.tainted = false;
                Ok(PrefixUndo(PrefixUndoInner::ValidBusyTainted(s, old.0, old.1, old.2)))
            }
            PrefixCorrupt::ValidLength => {
                // the invariant itself: a valid entry's tokens are the slot's seq_len
                for (s, e) in self.entries.iter().enumerate() {
                    if e.valid && engine.state.seq_len.get(s).copied() != Some(e.tokens.len()) {
                        return Err(format!(
                            "prefix/valid-length: slot {s} is already valid with {} tokens",
                            e.tokens.len()
                        ));
                    }
                }
                let s = (0..slots)
                    .find(|&s| {
                        let e = &self.entries[s];
                        e.valid && engine.state.in_use.get(s).copied() == Some(false)
                    })
                    .ok_or("prefix/valid-length: no valid idle slot")?;
                // one token more than the slot was fed, so valid-length fires
                // while every snapshot it holds stays within its tokens
                self.entries[s].tokens.push(99);
                Ok(PrefixUndo(PrefixUndoInner::TokensPopped(s)))
            }
            PrefixCorrupt::OwedWellFormed => {
                // the invariant itself: every owed snapshot is well formed
                for o in &self.owed {
                    let ok = o.slot < slots
                        && o.also.iter().all(|&(s, _)| s < slots)
                        && o.tokens.len() == o.pos;
                    if !ok {
                        return Err(format!("prefix/owed-well-formed: the owed snapshot for slot {} is already malformed", o.slot));
                    }
                }
                self.owed.push(Owed {
                    slot: 0,
                    id: u64::MAX,
                    pos: 5,
                    kind: CachePoint::LiveEnd,
                    head_next: None,
                    tokens: Vec::new(),
                    calls: Vec::new(),
                    also: Vec::new(),
                });
                Ok(PrefixUndo(PrefixUndoInner::OwedPopped))
            }
        }
    }

    /// Verification only: undo [`PrefixCache::corrupt_for_test`], putting back
    /// the exact value it replaced.
    #[doc(hidden)]
    pub fn restore_for_test(&mut self, undo: PrefixUndo) {
        match undo.0 {
            PrefixUndoInner::EntriesPopped(e) => self.entries.push(e),
            PrefixUndoInner::FreePopped(seg) => self.free.push(seg),
            PrefixUndoInner::Holders(i, v) => {
                if let Some(s) = self.snaps.get_mut(i) {
                    s.holders = v;
                }
            }
            PrefixUndoInner::SnapPos(i, v) => {
                if let Some(s) = self.snaps.get_mut(i) {
                    s.pos = v;
                }
            }
            PrefixUndoInner::Tainted(s, v) => {
                if let Some(e) = self.entries.get_mut(s) {
                    e.tainted = v;
                }
            }
            PrefixUndoInner::BusyOwner(s, busy, owner) => {
                if let Some(e) = self.entries.get_mut(s) {
                    e.busy = busy;
                    e.owner = owner;
                }
            }
            PrefixUndoInner::ValidBusyTainted(s, valid, busy, tainted) => {
                if let Some(e) = self.entries.get_mut(s) {
                    e.valid = valid;
                    e.busy = busy;
                    e.tainted = tainted;
                }
            }
            PrefixUndoInner::TokensPopped(s) => {
                if let Some(e) = self.entries.get_mut(s) {
                    e.tokens.pop();
                }
            }
            PrefixUndoInner::OwedPopped => {
                self.owed.pop();
            }
        }
    }

    /// Verification only: break one prefix-store invariant (see
    /// [`crate::prefixstore::StoreCorrupt`]) on this cache's store.
    #[doc(hidden)]
    pub fn store_corrupt_for_test(&mut self, engine: &Engine, c: crate::prefixstore::StoreCorrupt) -> Result<crate::prefixstore::StoreUndo, String> {
        match self.store.as_mut() {
            Some(st) => st.corrupt_for_test(engine, c),
            None => Err("no prefix store is enabled".into()),
        }
    }

    /// Verification only: undo [`PrefixCache::store_corrupt_for_test`].
    #[doc(hidden)]
    pub fn store_restore_for_test(&mut self, undo: crate::prefixstore::StoreUndo) {
        if let Some(st) = self.store.as_mut() {
            st.restore_for_test(undo);
        }
    }

    /// One line describing an admission, for the log.
    pub fn describe(a: &Admission, id: u64) -> String {
        let mut line = match a.source {
            None => format!(
                "[tenyak] prefix: request {id} -> slot {}, prompt {} tokens, miss (longest match {})",
                a.slot, a.prompt_len, a.lcp
            ),
            Some(src) => format!(
                "[tenyak] prefix: request {id} -> slot {}, prompt {} tokens, reused {} ({}{}{}{}{})",
                a.slot,
                a.prompt_len,
                a.cached,
                src.as_str(),
                if a.from_disk {
                    ", from the prefix store (disk)"
                } else if a.store {
                    ", from the prefix store"
                } else {
                    ""
                },
                if a.copied { format!(", copied from {} slot {}", if a.from_busy { "busy" } else { "idle" }, a.from) } else { String::new() },
                if a.lcp > a.cached { format!(", match {}", a.lcp) } else { String::new() },
                if a.head_stale { ", head row stale" } else { "" }
            ),
        };
        if a.lost > 0 {
            line.push_str(&format!(
                "; the slot's {} other cached tokens are gone (--prefix-cache-gb keeps them)",
                a.lost
            ));
        }
        line
    }
}

impl Engine {
    /// The device pieces a prefix-cache snapshot holds for `slot`, in order:
    /// the trunk's running state (DeltaNet recurrences first), the MTP head's,
    /// and the DFlash2 context ring.
    pub(crate) fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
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
        let armed = self.check_restore_fault();
        let pieces = self.prefix_pieces(slot);
        let total = pieces.len().saturating_sub(skip);
        if armed == Some(0) {
            return Err(format!("prefix restore: injected failure after 0 of {total} pieces"));
        }
        let mut at = off;
        let mut k = 0usize;
        for (i, (dst, n)) in pieces.into_iter().enumerate() {
            if i >= skip {
                copy_device_to_device(&self.stream, dst, unsafe { buf.as_ptr().add(at) }, n)?;
                k += 1;
                if armed.is_some_and(|after| k >= after) {
                    return Err(format!("prefix restore: injected failure after {k} of {total} pieces"));
                }
            }
            at += n;
        }
        if armed.is_some() {
            return Err(format!("prefix restore: injected failure after {k} of {total} pieces"));
        }
        Ok(())
    }

    /// Verification only: inject a failure into [`Engine::copy_prefix`] /
    /// `copy_prefix_parts`.  Resets the call counter; `Nth { call: 0, .. }`
    /// never fires and is mapped to `None`.
    #[doc(hidden)]
    pub fn set_copy_fault(&self, f: CopyFault) {
        let f = match f {
            CopyFault::Nth { call: 0, .. } => CopyFault::None,
            other => other,
        };
        self.copy_fault.set(f);
        self.copy_fault_calls.set(0);
    }

    /// Verification only: inject a failure into [`Engine::prefix_restore`].
    /// Resets the call counter; `Nth { call: 0, .. }` never fires and is
    /// mapped to `None`.
    #[doc(hidden)]
    pub fn set_restore_fault(&self, f: RestoreFault) {
        let f = match f {
            RestoreFault::Nth { call: 0, .. } => RestoreFault::None,
            other => other,
        };
        self.restore_fault.set(f);
        self.restore_fault_calls.set(0);
    }

    /// Verification only: number of snapshot pieces [`Engine::prefix_pieces`]
    /// returns.  The count depends on the engine's layers and the MTP head,
    /// never on the slot (every per-slot piece is one range).
    #[doc(hidden)]
    pub fn prefix_piece_count(&self) -> usize {
        self.prefix_pieces(0).len()
    }

    fn check_copy_fault(&self) -> Option<usize> {
        match self.copy_fault.get() {
            CopyFault::None => None,
            CopyFault::Always { after } => Some(after),
            CopyFault::Nth { call, after } => {
                let n = self.copy_fault_calls.get().saturating_add(1);
                self.copy_fault_calls.set(n);
                if n == call {
                    self.copy_fault.set(CopyFault::None);
                    Some(after)
                } else {
                    None
                }
            }
        }
    }

    fn check_restore_fault(&self) -> Option<usize> {
        match self.restore_fault.get() {
            RestoreFault::None => None,
            RestoreFault::Always { after } => Some(after),
            RestoreFault::Nth { call, after } => {
                let n = self.restore_fault_calls.get().saturating_add(1);
                self.restore_fault_calls.set(n);
                if n == call {
                    self.restore_fault.set(RestoreFault::None);
                    Some(after)
                } else {
                    None
                }
            }
        }
    }

    /// The host-side bookkeeping of cutting `slot` back to `pos`.
    pub(crate) fn prefix_cut(&mut self, slot: usize, pos: usize) {
        self.mrope_spans[slot].retain(|sp| sp.end <= pos);
        self.last_rows[slot] = 0;
    }

    /// Copy the positional state of `src`'s first `r` positions into `dst`:
    /// the KV rows `[0, r)` of every QSA layer, the pooled indexer keys of the
    /// `r / ratio` complete groups, and the MTP head's KV rows and pooled
    /// keys for its first `head_rows` rows (`head_rows <= r`; the head's
    /// count, see [`crate::mtp::MtpHead::rows`]).  With a snapshot taken in
    /// `src` at `r` restored over `dst` (or [`Engine::copy_running`] when
    /// `src` is at exactly `r`), `dst` then holds `src`'s state at `r` bit for
    /// bit.  `src` may be busy: its rows below its committed length do not
    /// change while it decodes.  The copies go on the engine's stream, so
    /// they are ordered with every forward.  `dst` drops any image
    /// positions (the caller resumes at or before the first image row).
    ///
    /// This and [`Engine::copy_running`] are what the prefix cache does on a
    /// hit in another slot, and what forking a prefilled sequence into more
    /// slots needs ([`Engine::fork_sequence`]).
    pub fn copy_prefix(&mut self, src: usize, dst: usize, r: usize, head_rows: usize) -> Result<(), String> {
        self.copy_prefix_parts(src, dst, r, head_rows, RowCopy { kv: true, idx: true, head: true })
    }

    /// [`Engine::copy_prefix`] of only the parts `what` selects; the others
    /// are filled with NaN in `dst` (negative controls).
    pub(crate) fn copy_prefix_parts(&mut self, src: usize, dst: usize, r: usize, head_rows: usize, what: RowCopy) -> Result<(), String> {
        let slots = self.state.slots;
        if src >= slots || dst >= slots || src == dst {
            return Err(format!("copy_prefix: slots {src} -> {dst} of {slots}"));
        }
        if r > self.state.max_len || head_rows > r {
            return Err(format!("copy_prefix: {r} rows ({head_rows} head rows) of max_len {}", self.state.max_len));
        }
        // a pooled KV cache: the rows must be backed on both sides
        if self.state.paged {
            if self.kv_rows(src) < r {
                return Err(format!("copy_prefix: slot {src} has only {} of {r} rows backed", self.kv_rows(src)));
            }
            self.kv_ensure(dst, r)?;
        }
        let mut ranges: Vec<(*mut c_void, *mut c_void, usize, bool)> = Vec::new();
        let kv = self.state.positional(src, r, false).into_iter().zip(self.state.positional(dst, r, false));
        ranges.extend(kv.map(|(s, d)| (d.0, s.0, s.1, what.kv)));
        let idx = self.state.pooled_keys(src, r).into_iter().zip(self.state.pooled_keys(dst, r));
        ranges.extend(idx.map(|(s, d)| (d.0, s.0, s.1, what.idx)));
        if let Some(m) = self.mtp.as_ref() {
            let h = m.state.positional(src, head_rows, true, true).into_iter().zip(m.state.positional(dst, head_rows, true, true));
            ranges.extend(h.map(|(s, d)| (d.0, s.0, s.1, what.head)));
        }
        let armed = self.check_copy_fault();
        // only the injected path needs the count: an unset knob costs one `Cell` read
        let total = if armed.is_some() { ranges.iter().filter(|r| r.2 > 0).count() } else { 0 };
        if armed == Some(0) {
            return Err(format!("copy_prefix: injected failure after 0 of {total} ranges"));
        }
        let mut k = 0usize;
        for (d, s, n, copy) in ranges {
            if n == 0 {
                continue;
            }
            if copy {
                copy_device_to_device(&self.stream, d, s, n)?;
            } else {
                self.stream.sync().map_err(|e| format!("copy_prefix: sync: cuda {e}"))?;
                tenyak_cuda::memset(d, 0xFF, n).map_err(|e| format!("copy_prefix: poison: cuda {e}"))?;
                tenyak_cuda::device_sync().map_err(|e| format!("copy_prefix: sync: cuda {e}"))?;
            }
            k += 1;
            if armed.is_some_and(|after| k >= after) {
                return Err(format!("copy_prefix: injected failure after {k} of {total} ranges"));
            }
        }
        if armed.is_some() {
            return Err(format!("copy_prefix: injected failure after {k} of {total} ranges"));
        }
        self.mrope_spans[dst].clear();
        self.last_rows[dst] = 0;
        Ok(())
    }

    /// Copy `src`'s running state (everything a prefix-cache snapshot holds:
    /// the DeltaNet and conv states, PLE conv, indexer tails and counters,
    /// the MTP head's bookkeeping, the DFlash2 ring) and its host-side length,
    /// n-gram context and head row count into `dst`.  With
    /// [`Engine::copy_prefix`] of `src`'s whole length, `dst` continues
    /// exactly where `src` is.
    pub fn copy_running(&mut self, src: usize, dst: usize) -> Result<(), String> {
        let slots = self.state.slots;
        if src >= slots || dst >= slots || src == dst {
            return Err(format!("copy_running: slots {src} -> {dst} of {slots}"));
        }
        for ((s, n), (d, _)) in self.prefix_pieces(src).into_iter().zip(self.prefix_pieces(dst)) {
            copy_device_to_device(&self.stream, d, s, n)?;
        }
        self.state.seq_len[dst] = self.state.seq_len[src];
        self.state.ngram_ctx[dst] = self.state.ngram_ctx[src].clone();
        if let Some(m) = self.mtp.as_mut() {
            m.rows[dst] = m.rows[src];
        }
        Ok(())
    }

    /// Start a sequence in the free slot `dst` that is a copy of the sequence
    /// in `src` as it stands (between two steps): `n > 1` prefills a prompt
    /// once and forks it.  The MTP head is in step in `dst` exactly when it is
    /// in `src`; a head fill `src` still owes for its last call is owed by
    /// `dst` too.  A sequence with images is refused (their rotary rows live
    /// in a per-slot pool).
    pub fn fork_sequence(&mut self, src: usize, dst: usize) -> Result<(), String> {
        if !self.state.in_use.get(src).copied().unwrap_or(false) {
            return Err(format!("fork_sequence: slot {src} holds no sequence"));
        }
        if !self.mrope_spans[src].is_empty() {
            return Err("fork_sequence: the sequence has images".into());
        }
        self.claim_sequence(dst, SlotReset::Keep)?;
        let len = self.state.seq_len[src];
        let head = self.mtp.as_ref().map_or(0, |m| m.rows[src].min(len));
        let r = self.copy_prefix(src, dst, len, head).and_then(|_| self.copy_running(src, dst));
        if r.is_err() {
            self.free_sequence(dst);
        }
        // a head fill `src` owes reads the last forward's rows of `src`
        self.last_rows[dst] = self.last_rows[src];
        self.last_off[dst] = self.last_off[src];
        r
    }

    /// Verification: FNV-1a hashes of `slot`'s state, `(part, hash)`: the
    /// trunk's KV rows and pooled keys below its length, the MTP head's
    /// below its row count, and the running pieces.  Two slots that should
    /// hold the same state must agree on every part.  Synchronises.
    pub fn slot_digest(&self, slot: usize) -> Result<Vec<(&'static str, u64)>, String> {
        let len = self.state.seq_len[slot];
        let mut parts: Vec<(&'static str, Vec<(*mut c_void, usize)>)> = vec![
            ("trunk kv", self.state.positional(slot, len, false)),
            ("trunk pooled keys", self.state.pooled_keys(slot, len)),
        ];
        if let Some(m) = self.mtp.as_ref() {
            let h = m.rows[slot].min(len);
            parts.push(("head kv", m.state.positional(slot, h, true, false)));
            parts.push(("head pooled keys", m.state.positional(slot, h, false, true)));
        }
        parts.push(("running", self.prefix_pieces(slot)));
        self.stream.sync().map_err(|e| format!("slot_digest: sync: cuda {e}"))?;
        let mut out = Vec::new();
        let mut host: Vec<u8> = Vec::new();
        for (name, ranges) in parts {
            let mut h = 0xcbf29ce484222325u64;
            for (p, n) in ranges {
                host.resize(n, 0);
                let rc = unsafe { tenyak_cuda::device_to_host(host.as_mut_ptr() as *mut c_void, p as *const c_void, n) };
                if rc != 0 {
                    return Err(format!("slot_digest: copy: cuda {rc}"));
                }
                for &b in &host {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
            }
            out.push((name, h));
        }
        Ok(out)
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
        assert_eq!(best_resume(&slot, &[8, 16], &p, 29, true), (20, Some((20, None))));
        // the same prompt again: the live end is past prompt_len - 1, so the
        // deepest snapshot below it
        let p: Vec<u32> = (0..20).collect();
        assert_eq!(best_resume(&slot, &[8, 16], &p, 19, true), (20, Some((16, Some(1)))));
        // divergence at 12: only the snapshot at 8 is usable
        let mut p: Vec<u32> = (0..30).collect();
        p[12] = 999;
        assert_eq!(best_resume(&slot, &[16, 8], &p, 29, true), (12, Some((8, Some(1)))));
        // a snapshot exactly at the divergence is usable (its state covers
        // the common tokens only)
        assert_eq!(best_resume(&slot, &[12], &p, 29, true), (12, Some((12, Some(0)))));
        // nothing in common: a miss
        let p: Vec<u32> = (100..130).collect();
        assert_eq!(best_resume(&slot, &[8], &p, 29, true), (0, None));
        // an empty slot never matches
        assert_eq!(best_resume(&[], &[], &p, 29, true), (0, None));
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
        assert_eq!(best_resume(&slot, &[20], &p, limit, true), (30, None));
        // a snapshot at the placeholder's start is (it holds no image row)
        assert_eq!(best_resume(&slot, &[20, 10, 4], &p, limit, true), (30, Some((10, Some(1)))));
    }

    #[test]
    fn the_live_end_wins_a_tie() {
        let slot: Vec<u32> = (0..16).collect();
        let p: Vec<u32> = (0..32).collect();
        assert_eq!(best_resume(&slot, &[16], &p, 31, true), (16, Some((16, None))));
    }

    #[test]
    fn message_boundaries_are_kept_few() {
        let cfg = PrefixConfig {
            checkpoints: 4,
            tail_min_prompt: 2048,
            tail: 4,
            min_spacing: 8192,
            min_split: 2048,
            store_bytes: 0,
            ..PrefixConfig::default()
        };
        let pts = |n, cached, msg: &[usize]| plan_cache_points(&cfg, n, cached, n, msg);
        use CachePoint::*;
        // a 5k system prompt and a short last message: the system end, the
        // last message (no tail: it is near), the end
        assert_eq!(pts(9000, 0, &[5000, 8990]), vec![(5000, Message), (8990, Message), (9000, PromptEnd)]);
        // a system prompt below min_split is not worth a split
        assert_eq!(pts(9000, 0, &[1000, 8990]), vec![(8990, Message), (9000, PromptEnd)]);
        // boundaries in between need the spacing
        assert_eq!(
            pts(40000, 0, &[3000, 6000, 12000, 21000, 39990]),
            vec![(3000, Message), (12000, Message), (21000, Message), (39990, Message), (40000, PromptEnd)]
        );
        // resumed past the system end: the next turn's last message is close
        // to where it resumed, so only the tail and the end
        assert_eq!(pts(9300, 9000, &[5000, 9100]), vec![(9296, PromptTail), (9300, PromptEnd)]);
        // a long last message keeps the tail too
        assert_eq!(pts(20000, 0, &[4000, 10000]), vec![(4000, Message), (10000, Message), (19996, PromptTail), (20000, PromptEnd)]);
        // nothing past the first image
        assert_eq!(plan_cache_points(&cfg, 9000, 0, 4500, &[3000, 5000]), vec![(3000, Message)]);
        // no pool: no cache points
        let off = PrefixConfig { checkpoints: 0, ..cfg };
        assert!(plan_cache_points(&off, 9000, 0, 9000, &[5000]).is_empty());
    }
}
