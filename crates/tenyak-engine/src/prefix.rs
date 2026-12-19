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
//! steps.  A decoding request keeps snapshots of its own live end
//! ([`CachePoint::Reply`]), so a next turn that arrives while it is still
//! generating resumes near the end of what it has generated so far.  At least one prompt token is always fed, so the request gets its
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
//!   `docs/bench/qwen4-35b-a3b.md`), so a boundary is a cache point only when it is at
//!   least [`PrefixConfig::min_split`] tokens past the previous one or the
//!   resume point: a hit there then saves more than the split cost;
//! * `prompt_len - 4` for prompts of at least [`TAIL_MIN_PROMPT`] tokens: the
//!   last 4 prompt rows go in their own call (50-200 ms on a miss).  This is
//!   what a regenerated message reuses when no boundary is near the end;
//! * with [`PrefixConfig::reply_every`] `K` > 0, a decoding request's
//!   committed length every `K` tokens (a *reply* snapshot).  It is owed by
//!   `Scheduler::flush_sync`, between steps, where every decoding sequence's
//!   drafter state is settled (rolled back and head-synced), so it holds what
//!   a finished request's live end would.  A slot keeps its newest
//!   [`REPLY_KEEP`] (the older ones are dropped when it takes a new one), so
//!   it costs at most 2 pool segments per decoding slot whatever the reply
//!   length.  None is taken for a request with images, or once its reply
//!   holds a vision placeholder (nothing past one can ever match).  A released
//!   slot keeps its replies: what a next turn resumes from when a stop
//!   string or a cancel left the engine having fed tokens the client never
//!   kept.
//!
//! # The snapshot pool
//!
//! One pool of `checkpoints * slots` snapshots for all slots.  A full pool
//! evicts by [`EvictPolicy::Fair`]: tier 2 (last) a slot's deepest snapshot
//! and its deepest that is not a reply, tier 1 one that two or more slots hold
//! (the system block every conversation of an agent client copied), tier 0 the
//! rest, least recently used first within a tier.  One long prompt owes
//! ~10-13 snapshots in a prefill, all newer than any other slot's, and plain
//! LRU ([`EvictPolicy::Lru`]) spent them on the other slots' prompt ends, which
//! is what a next turn resumes from when it does not extend the live end
//! exactly (issue #59).  A snapshot belongs to the slots whose rows
//! `[0, pos)` it was taken against (its *holders*): the slot that took it,
//! and every slot those rows were copied to.  It is usable only through a
//! holder.  When a slot is overwritten from position `p` on (a request
//! resumes there at `p`, or a miss at 0, or a copy at 0), it stops holding
//! its snapshots past `p`; a snapshot no slot holds is freed.  Holding is
//! tracked per slot rather than by a hash of the tokens because two slots
//! that prefilled the same tokens in different calls hold different bits.
//!
//! A snapshot holds [`crate::state::Qwen4StatePool`]'s running pieces, the MTP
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

use crate::forward::Engine;
use crate::runner::SlotReset;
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
/// miss (`docs/bench/qwen4-35b-a3b.md`).
pub const MIN_SPLIT: usize = 2048;
/// `tenyak-serve`'s default for [`PrefixConfig::reply_every`] (the library's
/// is 0: off).
pub const REPLY_EVERY: usize = 64;
/// Reply snapshots a slot keeps: when it takes a new one it drops its holding
/// of all but the newest `REPLY_KEEP - 1` older ones.
pub const REPLY_KEEP: usize = 2;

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
    /// A decoding request takes a snapshot of its live end (a *reply*
    /// snapshot) every this many committed tokens, so a next turn that
    /// arrives while the reply is still generating resumes near its end
    /// instead of at the end of the prompt (`--prefix-reply-every`; 0: off,
    /// the library's default; `tenyak-serve` passes [`REPLY_EVERY`]).
    pub reply_every: usize,
    /// `--prefix-store-trust-build` (development only): restore disk entries
    /// written by another kernel build or numerics epoch, and tag what this
    /// process writes so no normal run ever restores it.
    pub trust_build: bool,
    /// `--prefix-store-prune`: delete this model's stale disk entries, under
    /// the exclusive directory lock; refused while another tenyak process has
    /// the directory open.  Off: stale entries are kept, outside the budget.
    pub prune: bool,
    /// A check control: open the disk tier as if this were another build.
    #[doc(hidden)]
    pub identity_tweak: Option<IdentityTweak>,
}

/// A check control that makes a disk tier open as if it were another build
/// (`prefixcheck --faults`, issue #99).  Never set in production.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdentityTweak {
    /// Another `NUMERICS_EPOCH`.
    Epoch(u32),
    /// Another `KERNEL_ID`.
    Kernel([u8; 32]),
    /// A reader whose cuBLASLt pick table is empty.
    NoPicks,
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
            reply_every: 0,
            trust_build: false,
            prune: false,
            identity_tweak: None,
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
    /// A decoding request's committed length, every
    /// [`PrefixConfig::reply_every`] tokens (see the module docs).
    Reply,
}

impl CachePoint {
    pub fn as_str(self) -> &'static str {
        match self {
            CachePoint::LiveEnd => "live end",
            CachePoint::PromptTail => "prompt tail",
            CachePoint::PromptEnd => "prompt end",
            CachePoint::Message => "message boundary",
            CachePoint::Reply => "reply",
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
    /// A copy that leaves out the drafter's aux bank rows (NaN-filled).
    SkipAuxRows,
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
            aux: self != Fault::SkipAuxRows,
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
    aux: bool,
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
    /// Pool segments reclaimed by evicting a snapshot (the pool was full),
    /// and the sum of their positions (how deep the evicted reuse was).
    pub evictions: u64,
    pub evicted_depth: u64,
    /// Evictions that had to take a protected snapshot (a slot's deepest
    /// one: the pool is too small for the floor, or the policy is `Lru`).
    pub evicted_protected: u64,
    /// Reply snapshots taken, and hits that resumed from one (included in
    /// `hits`).
    pub reply_snapshots: u64,
    pub reply_hits: u64,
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
    aux_rows: usize,
    point_meta: Vec<u8>,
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
    /// The position of the current owner's last reply snapshot (0: none);
    /// `usize::MAX`: no more are owed for it (see [`PrefixCache::reply_stop`]).
    reply_at: usize,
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

/// Which snapshot a full pool evicts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EvictPolicy {
    /// Tiered: a snapshot that is some slot's deepest one (or its deepest
    /// that is not a reply) goes last, then one several slots share, then
    /// the rest; least recently used first within a tier.  One long prompt
    /// owes ~10-13 snapshots in a row, all newer than anything the other
    /// slots hold, and plain LRU would spend them on those slots' deepest
    /// state.
    #[default]
    Fair,
    /// The least recently used snapshot, whatever it is (the behaviour
    /// before the tiers; for the bench's "before" arm and the negative
    /// control of `prefixcheck`).
    Lru,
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
    /// Bytes of one snapshot segment (256-aligned; 0 when no recurrent snapshot state exists).
    seg: usize,
    /// The pool: one buffer per segment (`None` when `seg == 0`).
    bufs: Vec<Option<DeviceBuf>>,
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
    policy: EvictPolicy,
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

/// The snapshot to evict from a full pool, and whether it was protected (a
/// slot's deepest, or its deepest that is not a reply: tier 2).
/// `snaps[i] = (pos, is_reply, stamp, holders)`.  `Lru` takes the least
/// recently used one (the first of equals); `Fair` takes the lowest
/// `(tier, stamp, index)` with tier 0 = one slot's, 1 = shared by 2 or more
/// slots, 2 = protected.  Tier 2 holds at most two snapshots per slot, so it
/// is reached only when the pool is that small.
pub(crate) fn evict_victim(policy: EvictPolicy, snaps: &[(usize, bool, u64, &[bool])]) -> Option<(usize, bool)> {
    let slots = snaps.iter().map(|s| s.3.len()).max().unwrap_or(0);
    let mut protected = vec![false; snaps.len()];
    for s in 0..slots {
        let held = |i: usize| snaps[i].3.get(s).copied().unwrap_or(false);
        // (positions of one slot's snapshots are distinct)
        if let Some(i) = (0..snaps.len()).filter(|&i| held(i)).max_by_key(|&i| snaps[i].0) {
            protected[i] = true;
        }
        if let Some(i) = (0..snaps.len()).filter(|&i| held(i) && !snaps[i].1).max_by_key(|&i| snaps[i].0) {
            protected[i] = true;
        }
    }
    let tier = |i: usize| -> u8 {
        if protected[i] {
            2
        } else if snaps[i].3.iter().filter(|&&h| h).count() >= 2 {
            1
        } else {
            0
        }
    };
    let i = match policy {
        EvictPolicy::Lru => (0..snaps.len()).min_by_key(|&i| snaps[i].2)?,
        EvictPolicy::Fair => (0..snaps.len()).min_by_key(|&i| (tier(i), snaps[i].2, i))?,
    };
    Some((i, tier(i) == 2))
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

/// Bytes of one snapshot for a state `plan` of a model with `cfg`, with or
/// without an MTP head and the DFlash2 drafter (what
/// [`Engine::prefix_snapshot_bytes`] gives for a built engine; for `memplan`).
pub fn snapshot_bytes(plan: &crate::state::Qwen4StatePlan, cfg: &tenyak_model::TextConfig, mtp: bool, dflash: bool) -> usize {
    let ratio = cfg.indexer_compress_ratio;
    let head = ratio * cfg.indexer_head_dim * 2 + ratio * 4 + 12 + (cfg.hc_count + 1) * cfg.hidden_size * 2;
    plan.snapshot_bytes() + if mtp { head } else { 0 } + if dflash { crate::arch::qwen4::dflash::RING_BYTES } else { 0 }
}

/// The highest position a prompt may resume at: one token must be fed, and
/// the match stops at the first image or video placeholder.
pub(crate) fn resume_limit(engine: &Engine, prompt: &[u32]) -> usize {
    let first_image = prompt.iter().position(|&t| engine.is_vision_placeholder(t)).unwrap_or(prompt.len());
    prompt.len().saturating_sub(1).min(first_image)
}

impl PrefixCache {
    /// The rows [`Self::new`] allocates, in allocation order: one 256-rounded
    /// segment per checkpoint slot, and none at all when a snapshot is empty.
    pub(crate) fn specs(n: usize, seg: usize) -> tenyak_cuda::bufspec::BufTable {
        let rows: Vec<tenyak_cuda::bufspec::BufRow> = if seg == 0 {
            Vec::new()
        } else {
            (0..n).map(|i| tenyak_cuda::bufspec::BufRow::device_at("snapshot", i, seg)).collect()
        };
        tenyak_cuda::bufspec::BufTable::from_rows("prefix cache", rows)
    }

    /// Allocate a pool of `cfg.checkpoints * slots` snapshots for `engine`
    /// (call after the DFlash2 drafter, if any, is enabled: its ring is part
    /// of a snapshot).  This direct form prepares its own effective prefix
    /// config from a copy of the engine's plan (the scheduler uses
    /// [`Self::new_prepared`] after recording the preparation on the engine).
    pub fn new(engine: &Engine, cfg: PrefixConfig) -> Result<Self, String> {
        let mut plan = engine.memory_plan().clone();
        let before = plan.auto_offs.len();
        let eff = Engine::prepare_prefix_on_plan(
            &mut plan,
            engine.prefix_snapshot_bytes() as u64,
            cfg.store_disk_bytes,
            engine.rt.store.pending_warm_bytes(),
            engine.kv_used() as u64,
            crate::memguard::mem_available(),
            crate::memguard::skip_requested(),
            &cfg,
        )?;
        for a in plan.auto_offs.iter().skip(before) {
            eprintln!("{}", a.line());
        }
        Self::new_prepared(engine, eff)
    }

    /// Allocate the prefix cache with an already prepared effective config.
    pub(crate) fn new_prepared(engine: &Engine, cfg: PrefixConfig) -> Result<Self, String> {
        let raw_snap = engine.prefix_snapshot_bytes();
        let seg = if raw_snap == 0 { 0 } else { raw_snap.next_multiple_of(256) };
        let slots = engine.slots();
        let n = cfg.checkpoints * slots;
        let table = Self::specs(n, seg);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let _scope = tenyak_cuda::memledger::scope("prefix cache");
        let mut bufs = Vec::with_capacity(n);
        for i in 0..n {
            if seg == 0 {
                bufs.push(None);
            } else {
                let b = cur.alloc_device("snapshot", Some(i)).map_err(|e| match e {
                    tenyak_cuda::bufspec::BufAllocError::Cuda { row, code } => format!(
                        "prefix cache: snapshot {i} of {n} ({} bytes): cuda {code}",
                        row.spec.bytes
                    ),
                    other => other.to_string(),
                })?;
                bufs.push(Some(b));
            }
        }
        cur.finish().map_err(|e| e.to_string())?;
        let store = if cfg.store_bytes > 0 || cfg.store_dir.is_some() {
            Some(Store::new(
                cfg.store_bytes,
                cfg.store_dir.clone(),
                cfg.store_disk_bytes,
                cfg.store_ttl_secs,
                engine,
                crate::prefixdisk::DiskOpts {
                    trust_build: cfg.trust_build,
                    prune: cfg.prune,
                    tweak: cfg.identity_tweak,
                },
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
            policy: EvictPolicy::default(),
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
        self.bufs.iter().flatten().map(|b| b.bytes()).sum()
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
    /// Which snapshot a full pool evicts (see [`EvictPolicy`]; `Fair` by
    /// default).  Not part of [`PrefixConfig`]: the server does not expose it.
    pub fn set_evict_policy(&mut self, p: EvictPolicy) {
        self.policy = p;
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
            let live = e.valid && !e.busy && !engine.is_slot_in_use(s);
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
        self.snaps[i]
            .holders
            .iter()
            .enumerate()
            .any(|(s, &h)| h && !engine.is_slot_in_use(s))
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
        let slots = engine.slots();
        let free: Vec<usize> = (0..slots).filter(|&s| !engine.is_slot_in_use(s)).collect();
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
                let (uid, holders, aux_rows) = {
                    let sn = &self.snaps[i];
                    (sn.uid, sn.holders.clone(), sn.aux_rows.min(r))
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
                        .min_by_key(|&s| (engine.is_slot_in_use(s) != busy, s))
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
                let (kind, head_next) = match self.resume_snap(engine, slot, from, r, aux_rows, uid, prompt) {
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
                    Part::Aux => !what.aux,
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
        let from_busy = from != slot && engine.is_slot_in_use(from) && self.entries[from].busy;
        let aux_rows = engine.drafter_caps().needs_post_sync.then(|| engine.aux_rows(slot));
        let head = head_next.is_some() && aux_rows == Some(r);
        let head_stale = head && head_next != prompt.get(r).copied();
        let splits = if self.record_calls {
            self.entries[slot].calls.iter().copied().filter(|&c| c <= r).collect()
        } else {
            Vec::new()
        };
        self.begin(slot, id, r);
        self.stats.hits += 1;
        self.stats.cached_tokens += r as u64;
        if source == CachePoint::Reply {
            self.stats.reply_hits += 1;
        }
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
        aux_rows: usize,
        uid: u64,
        prompt: &[u32],
    ) -> Result<(CachePoint, Option<u32>), String> {
        if from != slot {
            engine.copy_prefix_parts(from, slot, r, aux_rows, self.fault.copy())?;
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
        if !e.valid || e.busy || e.tainted || len == 0 || engine.is_slot_in_use(slot) || engine.seq_len(slot) != len {
            return false;
        }
        if engine.is_paged() && engine.kv_rows(slot) < len {
            return false;
        }
        let aux_rows = engine.aux_rows(slot);
        let aux_rows = aux_rows.min(len);
        // the live end and its rows must fit without evicting `protect`:
        // checked before anything is taken out of the entry it came from, so
        // a save that could only fail leaves that entry and every other one
        // exactly as they were
        self.store.as_mut().expect("a store").poll_disk(engine, protect);
        if !self.store.as_ref().expect("a store").can_save(engine, len, aux_rows, protect) {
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
            aux_rows,
            head_next,
            point_meta: engine.capture_point_meta(slot),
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
            for p in st.take_points(u, r.min(len - 1), aux_rows) {
                if p.kind == CachePoint::Message {
                    others.push(Store::moved(p));
                } else {
                    st.discard(Store::moved(p));
                }
            }
        }
        for sn in self.snaps.iter().filter(|s| s.holders[slot] && s.pos < len && s.aux_rows.min(s.pos) <= aux_rows) {
            if !others.iter().any(|o| o.pos == sn.pos) {
                others.push(NewPoint {
                    pos: sn.pos,
                    kind: sn.kind,
                    aux_rows: sn.aux_rows,
                    head_next: sn.head_next,
                    point_meta: sn.point_meta.clone(),
                    stamp: sn.stamp,
                    from: PointSource::Pool(
                        self.bufs[sn.seg]
                            .as_ref()
                            .map_or(std::ptr::null_mut(), |b| b.as_ptr()),
                    ),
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
        match st.save(engine, slot, clock, tokens, calls, aux_rows, points, protect, clock) {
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
        e.reply_at = 0;
    }

    /// Copy snapshot `i` into `slot` and set the host state to its position.
    fn restore(&mut self, engine: &mut Engine, slot: usize, i: usize) -> Result<(), String> {
        self.snaps[i].stamp = self.clock;
        let (pos, seg) = (self.snaps[i].pos, self.snaps[i].seg);
        let skip_rec = engine.prefix_skip_recurrent_pieces();
        match self.fault {
            Fault::SkipRestore => {}
            Fault::SkipRecurrent => engine.prefix_restore_opt_at(slot, pos, self.bufs[seg].as_ref(), 0, skip_rec)?,
            Fault::WrongSnapshot => {
                let other = self.snaps.iter().find(|s| s.pos != pos && s.holders[slot]).or_else(|| self.snaps.iter().find(|s| s.pos != pos));
                if let Some(o) = other {
                    engine.prefix_restore_opt_at(slot, pos, self.bufs[o.seg].as_ref(), 0, 0)?;
                }
            }
            _ => engine.prefix_restore_opt_at(slot, pos, self.bufs[seg].as_ref(), 0, 0)?,
        }
        let s = &self.snaps[i];
        engine.set_seq_len(slot, pos);
        engine.restore_point_meta(slot, &s.point_meta);
        engine.set_aux_rows(slot, s.aux_rows);
        engine.prefix_cut(slot, pos);
        Ok(())
    }

    /// Whether request `id` in `slot`, decoding at committed length `pos` of
    /// a prompt of `prompt_len`, is due a reply snapshot: `Some(from)`, the
    /// start of the reply span no snapshot covers yet.
    pub(crate) fn reply_due(&self, slot: usize, id: u64, pos: usize, prompt_len: usize) -> Option<usize> {
        let e = self.entries.get(slot)?;
        let from = prompt_len.max(e.reply_at);
        (self.cfg.reply_every > 0
            && !self.bufs.is_empty()
            && e.owner == id
            && e.busy
            && !e.tainted
            && pos >= from.saturating_add(self.cfg.reply_every))
        .then_some(from)
    }

    /// No more reply snapshots for the current owner of `slot` (its reply
    /// holds a vision placeholder, which ends every match).
    pub(crate) fn reply_stop(&mut self, slot: usize) {
        self.entries[slot].reply_at = usize::MAX;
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
            if e.owner != o.id || e.tainted || engine.seq_len(o.slot) != o.pos {
                continue;
            }
            let (slot, kind) = (o.slot, o.kind);
            if let Err(err) = self.save(engine, o) {
                eprintln!("[tenyak] prefix cache: snapshot failed ({err}); the slot starts cold next time");
                if kind == CachePoint::Reply {
                    // no retry on every step
                    self.entries[slot].reply_at = usize::MAX;
                }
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
        if o.kind == CachePoint::Reply {
            // rolling: the slot keeps its newest `REPLY_KEEP - 1` replies
            // (every one it holds, copied ones too: only its own holding is
            // dropped, so a snapshot another slot holds is never freed)
            let mut mine: Vec<(usize, usize)> = (0..self.snaps.len())
                .filter(|&i| self.snaps[i].kind == CachePoint::Reply && self.snaps[i].holders[o.slot])
                .map(|i| (self.snaps[i].pos, i))
                .collect();
            mine.sort_unstable();
            let n = mine.len().saturating_sub(REPLY_KEEP - 1);
            for &(_, i) in &mine[..n] {
                self.snaps[i].holders[o.slot] = false;
            }
        }
        self.unhold(o.slot, usize::MAX);
        let seg = match self.free.pop() {
            Some(g) => g,
            None => {
                let view: Vec<(usize, bool, u64, &[bool])> =
                    self.snaps.iter().map(|s| (s.pos, s.kind == CachePoint::Reply, s.stamp, s.holders.as_slice())).collect();
                let (i, protected) = evict_victim(self.policy, &view).ok_or("an empty pool")?;
                let gone = self.snaps.swap_remove(i);
                self.stats.evictions += 1;
                self.stats.evicted_depth += gone.pos as u64;
                self.stats.evicted_protected += u64::from(protected);
                gone.seg
            }
        };
        if let Err(e) = engine.prefix_save_opt(o.slot, self.bufs[seg].as_ref(), 0) {
            self.free.push(seg);
            return Err(e);
        }
        let aux_rows = engine.aux_rows(o.slot);
        let head_next = o.head_next.filter(|_| engine.drafter_caps().needs_post_sync && aux_rows == o.pos);
        let mut holders = vec![false; self.entries.len()];
        holders[o.slot] = true;
        for &(c, id) in &o.also {
            let e = &self.entries[c];
            if e.owner == id && !e.tainted && engine.seq_len(c) >= o.pos {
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
            aux_rows,
            point_meta: engine.capture_point_meta(o.slot),
            holders,
        });
        let e = &mut self.entries[o.slot];
        e.tokens = o.tokens;
        if self.record_calls {
            e.calls = o.calls;
        }
        if o.kind == CachePoint::Reply {
            e.reply_at = o.pos;
            self.stats.reply_snapshots += 1;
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
        let ok = !tainted && fed.len() == engine.seq_len(slot);
        if !ok && !tainted {
            eprintln!(
                "[tenyak] prefix cache: slot {slot} was fed {} tokens but holds {}; not reused",
                fed.len(),
                engine.seq_len(slot)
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
        e.reply_at = 0;
    }

    /// The slots whose rows `prompt`'s best resume point needs (the slot of
    /// a live end, or the holders of a snapshot): the pooled KV cache evicts
    /// them last when it makes room for that prompt.
    pub(crate) fn sources(&self, engine: &Engine, prompt: &[u32]) -> Vec<usize> {
        let limit = resume_limit(engine, prompt);
        match self.best_point(engine, prompt, limit).1 {
            None => Vec::new(),
            Some((_, Point::Live(s))) => vec![s],
            Some((_, Point::Snap(i))) => (0..engine.slots()).filter(|&s| self.snaps[i].holders[s]).collect(),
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
            e.reply_at = 0;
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
        if slots != engine.slots() {
            return Err(format!(
                "prefix/entries-per-slot: {slots} entries for {} slots",
                engine.slots()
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
            if e.busy && (s >= slots || !engine.is_slot_in_use(s)) {
                return Err(format!(
                    "prefix/busy-is-in-use: slot {s} is marked busy for request {} but the engine slot is free",
                    e.owner
                ));
            }
        }

        // 8. valid-is-idle
        for (s, e) in self.entries.iter().enumerate() {
            if e.valid && (s >= slots || engine.is_slot_in_use(s)) {
                return Err(format!(
                    "prefix/valid-is-idle: slot {s} is marked valid (idle, cached) but the engine slot is in use"
                ));
            }
        }

        // 9. valid-length
        for (s, e) in self.entries.iter().enumerate() {
            if e.valid {
                if s < engine.slots() {
                    let len = engine.seq_len(s);
                    if len != e.tokens.len() {
                        return Err(format!(
                            "prefix/valid-length: slot {s} is valid with {} tokens but seq_len {len}",
                            e.tokens.len()
                        ));
                    }
                } else {
                    return Err(format!(
                        "prefix/valid-length: slot {s} is valid with {} tokens but engine has no seq_len entry",
                        e.tokens.len()
                    ));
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
                if slots != engine.slots() {
                    return Err(format!("prefix/entries-per-slot: {slots} entries for {} slots", engine.slots()));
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
                    if e.busy && (s >= engine.slots() || !engine.is_slot_in_use(s)) {
                        return Err(format!("prefix/busy-is-in-use: slot {s} is already busy with a free engine slot"));
                    }
                }
                let s = (0..slots)
                    .find(|&s| {
                        let e = &self.entries[s];
                        !e.valid && !e.busy && s < engine.slots() && !engine.is_slot_in_use(s)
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
                    if e.valid && (s >= engine.slots() || engine.is_slot_in_use(s)) {
                        return Err(format!("prefix/valid-is-idle: slot {s} is already valid with the engine slot in use"));
                    }
                }
                let s = (0..slots)
                    .find(|&s| {
                        let e = &self.entries[s];
                        e.busy && s < engine.slots() && engine.is_slot_in_use(s)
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
                    if e.valid && (s >= engine.slots() || engine.seq_len(s) != e.tokens.len()) {
                        return Err(format!(
                            "prefix/valid-length: slot {s} is already valid with {} tokens",
                            e.tokens.len()
                        ));
                    }
                }
                let s = (0..slots)
                    .find(|&s| {
                        let e = &self.entries[s];
                        e.valid && s < engine.slots() && !engine.is_slot_in_use(s)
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
    /// Prepare a prefix config against the retained plan: mandatory
    /// snapshots/ring check against LATE_MARGIN; requested RAM is dropped as
    /// a whole to 0 when its 8 GiB floor fails (never shrunk), keeping
    /// snapshots and the configured disk tier.
    pub(crate) fn prepare_prefix_on_plan(
        plan: &mut crate::memplan::MemoryPlan,
        raw_snapshot_bytes: u64,
        disk_budget: u64,
        pending_warm: u64,
        mapped_pool: u64,
        available: Option<u64>,
        skip: bool,
        cfg: &PrefixConfig,
    ) -> Result<PrefixConfig, String> {
        let effective_ram = plan
            .prepare_prefix(
                cfg.checkpoints,
                cfg.store_bytes as u64,
                cfg.store_dir.is_some(),
                disk_budget,
                raw_snapshot_bytes,
                available,
                skip,
                pending_warm,
                mapped_pool,
            )
            .map_err(|e| e.to_string())?;
        let mut eff = cfg.clone();
        eff.store_bytes = effective_ram as usize;
        Ok(eff)
    }

    fn require_sequence_fork(&self, operation: &str) -> Result<(), String> {
        let caps = self.model_cfg().caps();
        if !caps.supports_sequence_fork() {
            return Err(format!("{} does not support {operation} yet", caps.name));
        }
        Ok(())
    }

    /// [`Self::prepare_prefix_on_plan`] on this engine's retained plan, logging
    /// any new downgrade lines and updating its effective peak.
    pub(crate) fn prepare_prefix_config(&mut self, cfg: &PrefixConfig) -> Result<PrefixConfig, String> {
        self.require_sequence_fork("the prefix cache")?;
        let pending_warm = self.rt.store.pending_warm_bytes();
        let mapped = self.kv_used() as u64;
        let available = crate::memguard::mem_available();
        let skip = crate::memguard::skip_requested();
        let raw_snapshot_bytes = self.prefix_snapshot_bytes() as u64;
        let eff = Self::prepare_prefix_on_plan(
            &mut self.rt.memory_plan,
            raw_snapshot_bytes,
            cfg.store_disk_bytes,
            pending_warm,
            mapped,
            available,
            skip,
            cfg,
        )?;
        self.rt.memory_plan.log_pending_auto_offs();
        Ok(eff)
    }

    /// The device pieces a prefix-cache snapshot holds for `slot` at the
    /// slot's live end.
    pub(crate) fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        self.prefix_pieces_at(slot, self.seq_len(slot))
    }

    /// The device pieces a snapshot of a state at `pos` restores into `slot`.
    /// A pool whose running state keeps two parity banks (NemoChonk's GDP)
    /// selects the bank `pos` points at here.
    pub(crate) fn prefix_pieces_at(&self, slot: usize, pos: usize) -> Vec<(*mut c_void, usize)> {
        self.runner.prefix_pieces_at(slot, pos)
    }

    /// Bytes of one prefix-cache snapshot.
    pub fn prefix_snapshot_bytes(&self) -> usize {
        self.runner.prefix_snapshot_bytes()
    }

    /// Architecture-specific number of recurrent pieces to skip for `Fault::SkipRecurrent`.
    pub fn prefix_skip_recurrent_pieces(&self) -> usize {
        self.runner.prefix_skip_recurrent_pieces()
    }

    /// Copy `slot`'s snapshot pieces into `buf` at `off`.
    pub(crate) fn prefix_save(&self, slot: usize, buf: &DeviceBuf, off: usize) -> Result<(), String> {
        self.prefix_save_opt(slot, Some(buf), off)
    }

    pub(crate) fn prefix_save_opt(&self, slot: usize, buf: Option<&DeviceBuf>, off: usize) -> Result<(), String> {
        self.require_sequence_fork("prefix snapshots")?;
        let pieces = self.prefix_pieces_at(slot, self.seq_len(slot));
        let total: usize = pieces.iter().map(|p| p.1).sum();
        if total == 0 {
            return Ok(());
        }
        let buf = buf.ok_or("prefix_save: missing snapshot buffer")?;
        if buf.bytes() < off + total {
            return Err(format!("snapshot of {total} bytes at {off} does not fit {}", buf.bytes()));
        }
        let mut at = off;
        for (src, n) in pieces {
            copy_device_to_device(&self.rt.stream, unsafe { buf.as_ptr().add(at) }, src, n)?;
            at += n;
        }
        Ok(())
    }

    /// Copy a snapshot of a state at `pos` from `buf` at `off` back over
    /// `slot`, except its first `skip` pieces (a negative control).
    pub(crate) fn prefix_restore_opt_at(&self, slot: usize, pos: usize, buf: Option<&DeviceBuf>, off: usize, skip: usize) -> Result<(), String> {
        self.require_sequence_fork("prefix snapshots")?;
        let armed = self.check_restore_fault();
        let pieces = self.prefix_pieces_at(slot, pos);
        let total_bytes: usize = pieces.iter().map(|p| p.1).sum();
        if total_bytes == 0 {
            return Ok(());
        }
        let buf = buf.ok_or("prefix_restore: missing snapshot buffer")?;
        let total = pieces.len().saturating_sub(skip);
        if armed == Some(0) {
            return Err(format!("prefix restore: injected failure after 0 of {total} pieces"));
        }
        let mut at = off;
        let mut k = 0usize;
        for (i, (dst, n)) in pieces.into_iter().enumerate() {
            if i >= skip {
                copy_device_to_device(&self.rt.stream, dst, unsafe { buf.as_ptr().add(at) }, n)?;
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
    /// `copy_prefix_parts`.
    #[doc(hidden)]
    pub fn set_copy_fault(&self, f: CopyFault) {
        let f = match f {
            CopyFault::Nth { call: 0, .. } => CopyFault::None,
            other => other,
        };
        self.rt.copy_fault.set(f);
        self.rt.copy_fault_calls.set(0);
    }

    /// Verification only: inject a failure into [`Engine::prefix_restore`].
    #[doc(hidden)]
    pub fn set_restore_fault(&self, f: RestoreFault) {
        let f = match f {
            RestoreFault::Nth { call: 0, .. } => RestoreFault::None,
            other => other,
        };
        self.rt.restore_fault.set(f);
        self.rt.restore_fault_calls.set(0);
    }

    /// Verification only: number of snapshot pieces [`Engine::prefix_pieces`]
    /// returns.
    #[doc(hidden)]
    pub fn prefix_piece_count(&self) -> usize {
        self.prefix_pieces(0).len()
    }

    fn check_copy_fault(&self) -> Option<usize> {
        match self.rt.copy_fault.get() {
            CopyFault::None => None,
            CopyFault::Always { after } => Some(after),
            CopyFault::Nth { call, after } => {
                let n = self.rt.copy_fault_calls.get().saturating_add(1);
                self.rt.copy_fault_calls.set(n);
                if n == call {
                    self.rt.copy_fault.set(CopyFault::None);
                    Some(after)
                } else {
                    None
                }
            }
        }
    }

    fn check_restore_fault(&self) -> Option<usize> {
        match self.rt.restore_fault.get() {
            RestoreFault::None => None,
            RestoreFault::Always { after } => Some(after),
            RestoreFault::Nth { call, after } => {
                let n = self.rt.restore_fault_calls.get().saturating_add(1);
                self.rt.restore_fault_calls.set(n);
                if n == call {
                    self.rt.restore_fault.set(RestoreFault::None);
                    Some(after)
                } else {
                    None
                }
            }
        }
    }

    /// The host-side bookkeeping of cutting `slot` back to `pos`.
    pub(crate) fn prefix_cut(&mut self, slot: usize, pos: usize) {
        self.runner.retain_mrope(slot, pos);
        self.rt.last_rows[slot] = 0;
    }

    pub fn copy_prefix(&mut self, src: usize, dst: usize, r: usize, aux_rows: usize) -> Result<(), String> {
        self.copy_prefix_parts(src, dst, r, aux_rows, RowCopy { kv: true, idx: true, aux: true })
    }

    pub(crate) fn copy_prefix_parts(&mut self, src: usize, dst: usize, r: usize, aux_rows: usize, what: RowCopy) -> Result<(), String> {
        self.require_sequence_fork("copying sequence state")?;
        let slots = self.slots();
        let max_len = self.max_len();
        if src >= slots || dst >= slots || src == dst {
            return Err(format!("copy_prefix: slots {src} -> {dst} of {slots}"));
        }
        if r > max_len || aux_rows > r {
            return Err(format!("copy_prefix: {r} rows ({aux_rows} aux rows) of max_len {max_len}"));
        }
        if self.is_paged() {
            if self.kv_rows(src) < r {
                return Err(format!("copy_prefix: slot {src} has only {} of {r} rows backed", self.kv_rows(src)));
            }
            self.kv_ensure(dst, r)?;
        }
        let ranges = self
            .runner
            .prefix_copy_ranges(src, dst, r, aux_rows, what.kv, what.idx, what.aux);
        let armed = self.check_copy_fault();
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
                copy_device_to_device(&self.rt.stream, d, s, n)?;
            } else {
                self.rt.stream.sync().map_err(|e| format!("copy_prefix: sync: cuda {e}"))?;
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
        self.runner.clear_mrope(dst);
        self.rt.last_rows[dst] = 0;
        Ok(())
    }

    pub fn copy_running(&mut self, src: usize, dst: usize) -> Result<(), String> {
        let slots = self.slots();
        if src >= slots || dst >= slots || src == dst {
            return Err(format!("copy_running: slots {src} -> {dst} of {slots}"));
        }
        let len = self.seq_len(src);
        for ((s, n), (d, _)) in self
            .prefix_pieces_at(src, len)
            .into_iter()
            .zip(self.prefix_pieces_at(dst, len))
        {
            if n > 0 {
                copy_device_to_device(&self.rt.stream, d, s, n)?;
            }
        }
        let meta = self.capture_point_meta(src);
        self.set_seq_len(dst, len);
        self.restore_point_meta(dst, &meta);
        self.runner.copy_slot_meta(src, dst);
        Ok(())
    }

    pub fn fork_sequence(&mut self, src: usize, dst: usize) -> Result<(), String> {
        self.require_sequence_fork("sequence forks")?;
        if src >= self.slots() || !self.is_slot_in_use(src) {
            return Err(format!("fork_sequence: slot {src} holds no sequence"));
        }
        if self.runner.has_mrope(src) {
            return Err("fork_sequence: the sequence has images".into());
        }
        self.claim_sequence(dst, SlotReset::Keep)?;
        let len = self.seq_len(src);
        let aux = self.aux_rows(src).min(len);
        let r = self.copy_prefix(src, dst, len, aux).and_then(|_| self.copy_running(src, dst));
        if r.is_err() {
            self.free_sequence(dst);
        }
        self.rt.last_rows[dst] = self.rt.last_rows[src];
        self.rt.last_off[dst] = self.rt.last_off[src];
        r
    }

    pub fn slot_digest(&self, slot: usize) -> Result<Vec<(&'static str, u64)>, String> {
        let len = self.seq_len(slot);
        self.rt.stream.sync().map_err(|e| format!("slot_digest: sync: cuda {e}"))?;
        let parts = self.runner.prefix_digest_parts(slot, len);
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

    // ---- the eviction policy (host side only) ----

    /// One snapshot of the model pool: `(pos, is_reply, stamp, holders)`.
    type Sn = (usize, bool, u64, Vec<bool>);

    fn held(slots: usize, by: &[usize]) -> Vec<bool> {
        (0..slots).map(|s| by.contains(&s)).collect()
    }

    fn victim(policy: EvictPolicy, pool: &[Sn]) -> Option<(usize, bool)> {
        let view: Vec<(usize, bool, u64, &[bool])> = pool.iter().map(|s| (s.0, s.1, s.2, s.3.as_slice())).collect();
        evict_victim(policy, &view)
    }

    /// Evict `n` snapshots one after the other, as `n` saves to a full pool do
    /// (each save then adds its own, so the evictions are of what was there
    /// first); returns `(pos, stamp)` of each victim and how many were protected.
    fn evict_n(policy: EvictPolicy, mut pool: Vec<Sn>, n: usize) -> (Vec<(usize, u64)>, usize) {
        let (mut out, mut prot) = (Vec::new(), 0);
        for _ in 0..n {
            let (i, p) = victim(policy, &pool).expect("a victim");
            let s = pool.swap_remove(i);
            out.push((s.0, s.2));
            prot += usize::from(p);
        }
        (out, prot)
    }

    #[test]
    fn lru_is_the_least_recently_used_snapshot() {
        // random pools: always the first minimum of the stamps, never a
        // different one because of what is protected
        let mut x = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..200 {
            let n = 1 + (next() % 12) as usize;
            let pool: Vec<Sn> = (0..n)
                .map(|_| {
                    let by: Vec<usize> = (0..4).filter(|_| next() % 3 == 0).collect();
                    ((next() % 1000) as usize + 1, next() % 5 == 0, next() % 6, held(4, &by))
                })
                .collect();
            let want = (0..n).min_by_key(|&i| pool[i].2).unwrap();
            assert_eq!(victim(EvictPolicy::Lru, &pool).unwrap().0, want);
        }
        assert_eq!(victim(EvictPolicy::Lru, &[]), None);
        assert_eq!(victim(EvictPolicy::Fair, &[]), None);
    }

    /// 3 slots hold [shared sys, boundary, end]; the 4th (a long prompt) holds
    /// sys and `own` snapshots of its own, all newer.  Stamps: sys `sys_stamp`.
    fn long_prompt_pool(sys_stamp: u64, own: usize) -> Vec<Sn> {
        let mut v: Vec<Sn> = vec![(6000, false, sys_stamp, held(4, &[0, 1, 2, 3]))];
        for s in 0..3usize {
            v.push((10_000 + s, false, 3 + 2 * s as u64, held(4, &[s])));
            v.push((12_000 + s, false, 4 + 2 * s as u64, held(4, &[s])));
        }
        for k in 0..own {
            v.push((14_000 + 2000 * k, false, 21 + k as u64, held(4, &[3])));
        }
        v
    }

    #[test]
    fn a_long_prompt_does_not_evict_the_other_slots_deepest() {
        // slot 3's save wave: its own boundaries are the newest; under Fair
        // the three shallow boundaries go, then slot 3's own oldest ones,
        // and no slot loses its deepest snapshot or the shared one
        let (gone, prot) = evict_n(EvictPolicy::Fair, long_prompt_pool(20, 10), 8);
        assert_eq!(prot, 0);
        let deepest = [12_000usize, 12_001, 12_002];
        let sys = 6000usize;
        for (pos, _) in &gone {
            assert!(!deepest.contains(pos) && *pos != sys, "evicted {pos}");
        }
        // the first three are the shallow boundaries (oldest of tier 0)
        let first: Vec<usize> = gone[..3].iter().map(|g| g.0).collect();
        assert_eq!(first, vec![10_000, 10_001, 10_002]);
        // and the next ones are slot 3's own, oldest first (its deepest is protected)
        assert_eq!(gone[3].0, 14_000);
        // under Lru the three prompt ends go first
        let (gone, prot) = evict_n(EvictPolicy::Lru, long_prompt_pool(20, 10), 6);
        assert_eq!(prot, 3, "Lru evicted {:?}", gone);
    }

    #[test]
    fn a_shared_snapshot_outlives_a_long_prompts_newer_private_ones() {
        // the system block, restamped by slot 3's admission after the others'
        // snapshots were taken, is still older than slot 3's own ones
        let pool = long_prompt_pool(20, 10);
        let (gone, prot) = evict_n(EvictPolicy::Fair, pool.clone(), 3 + 9);
        assert_eq!(prot, 0);
        assert!(gone.iter().all(|g| g.0 != 6000), "the shared snapshot was evicted: {gone:?}");
        // the order: 3 shallow, then slot 3's own 9 older ones
        assert_eq!(gone.iter().filter(|g| g.0 >= 14_000).count(), 9);
        // under Lru the shared one goes before slot 3's own oldest
        let (gone, _) = evict_n(EvictPolicy::Lru, pool, 7);
        assert_eq!(gone.last().unwrap().0, 6000, "{gone:?}");
    }

    #[test]
    fn when_every_snapshot_is_protected_it_falls_back_to_the_oldest() {
        // checkpoints = 1: one snapshot per slot, each its slot's deepest
        let pool: Vec<Sn> = (0..4).map(|s| (100 + s, false, 10 - s as u64, held(4, &[s]))).collect();
        let (i, protected) = victim(EvictPolicy::Fair, &pool).unwrap();
        assert_eq!((i, protected), (3, true));
        assert_eq!(victim(EvictPolicy::Lru, &pool).unwrap(), (3, true));
    }

    #[test]
    fn a_slot_with_a_reply_protects_it_and_its_prompt_end() {
        // slot 0: end@80, reply@90, reply@100; slot 1: end@50
        let pool: Vec<Sn> = vec![
            (80, false, 1, held(2, &[0])),
            (90, true, 2, held(2, &[0])),
            (100, true, 3, held(2, &[0])),
            (50, false, 4, held(2, &[1])),
        ];
        // the older reply is the only unprotected one, though it is not the oldest
        assert_eq!(victim(EvictPolicy::Fair, &pool).unwrap(), (1, false));
        // without it: everything is protected, the oldest goes and is flagged
        let two: Vec<Sn> = vec![pool[0].clone(), pool[2].clone(), pool[3].clone()];
        assert_eq!(victim(EvictPolicy::Fair, &two).unwrap(), (0, true));
    }

    #[test]
    fn a_shared_snapshot_that_is_one_slots_deepest_is_protected() {
        // sys@6000 is held by slots 0 and 1 and is slot 1's deepest; slot 0
        // also holds b@9000 (its deepest) and c@7000 (private, newer)
        let pool: Vec<Sn> = vec![
            (6000, false, 1, held(2, &[0, 1])),
            (9000, false, 2, held(2, &[0])),
            (7000, false, 3, held(2, &[0])),
        ];
        assert_eq!(victim(EvictPolicy::Fair, &pool).unwrap(), (2, false));
        // tier 1 (shared, not anyone's deepest) goes after tier 0 but before tier 2
        let pool: Vec<Sn> = vec![
            (6000, false, 1, held(3, &[0, 1])),
            (9000, false, 2, held(3, &[0])),
            (8000, false, 3, held(3, &[1])),
            (7000, false, 4, held(3, &[2])),
            (7500, false, 5, held(3, &[2])),
        ];
        let (gone, prot) = evict_n(EvictPolicy::Fair, pool, 2);
        assert_eq!((gone[0].0, gone[1].0, prot), (7000, 6000, 0));
    }
}

#[cfg(test)]
mod bufspec_c4_tests {
    //! CPU only: the prefix cache's snapshot pool.
    use super::*;

    /// `checkpoints * slots` 256-rounded segments, one row each, and no row at
    /// all when a snapshot is empty.
    #[test]
    fn bufspec_prefix_cache_table() {
        for (n, seg) in [(0usize, 4096usize), (1, 4096), (4, 4096), (8, 1 << 20), (4, 0)] {
            let ctx = format!("n={n} seg={seg}");
            let table = PrefixCache::specs(n, seg);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            if seg == 0 {
                assert!(table.is_empty(), "{ctx}");
                assert_eq!(table.total(tenyak_cuda::bufspec::BufBacking::Device).unwrap(), 0, "{ctx}");
                continue;
            }
            assert_eq!(table.rows().len(), n, "{ctx}");
            for (i, row) in table.rows().iter().enumerate() {
                assert_eq!(row.key(), ("snapshot", Some(i)), "{ctx}");
                assert_eq!(row.spec.bytes, seg, "{ctx}");
            }
            assert_eq!(table.total(tenyak_cuda::bufspec::BufBacking::Device).unwrap(), n * seg, "{ctx}");
        }
    }
}
