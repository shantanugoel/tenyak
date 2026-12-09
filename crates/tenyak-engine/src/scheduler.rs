//! Continuous batching over the engine's slots.
//!
//! One [`Scheduler::step`] is one batched forward call that mixes
//!
//! * **decoding** sequences — one row each, every live slot advances one token;
//! * **prefilling** sequences — as many rows as the remaining row budget allows,
//!   so a long prompt is consumed in chunks and never blocks the decoders.
//!
//! The point on this model: a decode step is bound by reading weights, not by
//! arithmetic, so every extra row in the batch is nearly free until the batch is
//! large enough to touch most of the 256 experts per layer.  The scheduler keeps
//! the batch as full as the row budget allows.
//!
//! Slots are a fixed pool: a request is bound to a slot when it is admitted and
//! keeps it until it finishes, which is what lets the stateful kernels (DeltaNet
//! recurrence, conv history, QSA KV cache, PLE n-gram context) stay per-slot.
//!
//! ## What a request may ask for
//!
//! [`Scheduler::submit`] is the original greedy, EOS-or-length request and is
//! unchanged.  [`Scheduler::submit_with`] adds, without forking the planner:
//!
//! * a per-request [`RequestHooks`] that chooses the token from each logits row
//!   (so a sampler, a stop-string matcher and a streaming callback live outside
//!   the engine) and that is told when the request ends and why;
//! * images, which are spliced over the prompt's placeholder rows;
//! * the prompt's message boundaries, which the prefix cache may end a
//!   prefill call at and snapshot (see [`crate::prefix`]).
//!
//! [`Scheduler::submit_n`] queues one prompt with `n` choices: the first
//! prefills it, and the others start from copies of its state at the end of
//! the prompt (see "Forking" below).
//!
//! ## Forking (`n > 1`)
//!
//! The first choice (the *parent*) is an ordinary request.  When its last
//! prefill call has run, the logits row of the prompt's last position is kept
//! and each other choice that finds a free slot gets a copy of the parent's
//! state there ([`Engine::fork_sequence`]: the KV rows and pooled indexer
//! keys of the trunk and the MTP head, the recurrent state, the DFlash2
//! ring) and samples its first token from that row with its own hooks; the
//! MTP head fill the call owed runs for every copy with its own token.  The
//! choices then decode as independent sequences.
//!
//! Choices that find no free slot wait.  Their state is the parent's at the
//! end of the prompt, which no slot keeps (every choice moves on), so the
//! running part of it is saved once, after the head fill, into a buffer of
//! the group's own (not the prefix cache's pool, so nothing evicts it), and
//! the logits row is kept on the host.  A waiting choice goes before any
//! queued request when a slot frees: its positional rows `[0, prompt_len)`
//! are in every slot a choice of the same request ran in (a finished one's
//! slot keeps them until another request claims it, which it cannot while
//! choices wait), so it resumes in such a slot in place, or copies the rows
//! from one, and restores the saved state over them.  The buffer is freed
//! when the last choice has started.  So `n` may exceed the slot count.
//!
//! A forked choice computes exactly what a single request for the same
//! prompt computes when its prefill calls end where the parent's did
//! (`forkcheck`).  A prompt with images is not forked (their rotary rows
//! live in a per-slot pool): each choice is then queued as its own request.
//!
//! ## The pooled KV cache
//!
//! With [`Engine::with_kv_cache`] (`--kv-cache-gb`) the slots' KV pages come
//! out of one budget (see [`crate::kvpool`]), so a free slot is not enough to
//! start a request:
//!
//! * **Growth first.**  Each step first backs the rows every decoding
//!   sequence may write in it (its next `SPEC_MAX_K + 1`), keeping the
//!   budget reserved for prefills, releasing idle slots' pages if it must.
//!   A prefill's prompt is reserved whole at admission but mapped call by
//!   call: each prefill call maps the next call's pages while its kernels
//!   run, so the mapping is off the critical path.
//! * **Admission.**  A queued request is admitted only when its whole prompt
//!   and its first decode step fit (so a resumed request is not admitted
//!   just to be preempted again), after releasing idle slots' pages, least recently used first and
//!   the slots its prompt could resume from last; otherwise it waits at the
//!   head of the queue.  A prompt larger than the whole budget is refused at
//!   submit.
//! * **Preemption.**  When the running sequences cannot all grow, the
//!   youngest (highest request id; never one with images, or one still
//!   prefilling whose hooks want prompt logits) is queued again at the head
//!   of the queue and its pages released.  It is admitted again when it fits,
//!   prefills its prompt and the tokens it had generated but the last (vLLM's
//!   recompute preemption), and decodes on from its last token with the same
//!   hooks, which see nothing of it.  Output after the resume is computed
//!   from prefilled rather than decoded rows, so it is not bit-identical to an
//!   uninterrupted run.  A sequence that cannot grow even alone ends with
//!   `Length`.
//! * **Release.**  A finished request's pages are released at once without
//!   the prefix cache (unless waiting `n > 1` choices need its rows), but
//!   for the first page of each buffer and layer, which the free slot keeps
//!   for its next request (a fresh sequence's pages cost ~45 µs a MiB to
//!   map, on the critical path) until the room is needed; with the prefix
//!   cache, the slot keeps them all as cached state until the room is
//!   needed, and releasing them drops the slot's prefix-cache entry.
//!
//! Images are the one place where the batching has to give way: the engine
//! matches an image to the `image_token_id` rows of a *whole call*, in order, so
//! a chunk that carries placeholders cannot share a call with a sequence that
//! carries none.  A step therefore runs at most two calls — a text call and an
//! image call — and a placeholder run is never split across two calls.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::forward::{Engine, ImageInput};
use crate::prefix::{Admission, CachePoint, Owed, PrefixCache, PrefixConfig};

struct Live {
    id: u64,
    slot: usize,
    /// Prompt tokens not yet fed to the model.
    remaining: Vec<u32>,
    /// Tokens generated so far, including the first one sampled from the prompt.
    generated: Vec<u32>,
    max_new_tokens: usize,
    /// Set once the sequence has produced its last token.
    finished: bool,
    /// Why it finished, once it has.
    finish: Option<FinishReason>,
    /// Per-request sampling and observation, when the caller supplied any.
    hooks: Option<Box<dyn RequestHooks>>,
    /// Images whose placeholder rows have not been fed yet, in prompt order.
    images: VecDeque<ImageInput>,
    /// `(start offset in the prompt, length)` of the placeholder run of each
    /// pending image, in the same order.
    runs: VecDeque<(usize, usize)>,
    prompt_len: usize,
    /// Whether the MTP head has seen every row of this sequence, so a
    /// speculative step may draft from it.  The head is filled after every
    /// call (before the next forward overwrites the trunk's hidden states),
    /// image rows included.
    head_synced: bool,
    /// Running share of this sequence's tokens (prompt and output) whose id
    /// is at or past `DRAFT_PREFIX`; see [`Scheduler::draft_cols`].
    hi_share: f32,
    /// Admitted through the prefix cache: `fed` is kept and the slot is
    /// handed back to the cache when the request ends.
    via_cache: bool,
    /// Every token fed to the trunk for this sequence, from position 0
    /// (only with `via_cache`).
    fed: Vec<u32>,
    /// Prompt positions where a prefill call must end, and the cache point
    /// to snapshot there (`None`: a forced split, see
    /// [`Scheduler::submit_split`]).  Sorted.
    cuts: Vec<(usize, Option<CachePoint>)>,
    /// Ends of the prefill calls of this sequence's history: the calls that
    /// built the state it resumed, then its own (with
    /// `PrefixCache::set_record`).
    calls: Vec<usize>,
    /// The hooks want the logits of the prompt rows.
    prompt_logits: bool,
    /// Prompt tokens reused from the prefix cache at admission.
    cached: usize,
    /// Pooled KV cache only (else empty): the prompt as submitted and its
    /// message boundaries, to queue the request again if it is preempted.
    prompt: Vec<u32>,
    cache_points: Vec<usize>,
    /// The prompt carried images: never preempted (their embeddings are
    /// not kept).
    has_images: bool,
    /// Admitted again after a preemption: the prompt was the original one
    /// plus the tokens generated before it but the last, which is the next
    /// input, so the prompt's end is not sampled.
    resumed: bool,
}

/// A choice of an `n > 1` request that has not started yet (see the module
/// docs, "Forking").
struct ForkChild {
    id: u64,
    max_new_tokens: usize,
    hooks: Option<Box<dyn RequestHooks>>,
}

/// The choices after the first of one `n > 1` request.
struct ForkGroup {
    /// The first choice, which prefills the prompt.
    parent: u64,
    /// Choices not started yet, in order.
    waiting: VecDeque<ForkChild>,
    /// Set once the parent's prompt has been consumed.
    point: Option<ForkPoint>,
    /// The prompt and its message boundaries, for a choice that has to
    /// prefill it after all (no saved state: see [`Scheduler::fork_fallback`]).
    tokens: Vec<u32>,
    cache_points: Vec<usize>,
    /// Choices of this group that have already been started (a choice leaves
    /// `waiting` and enters `live` in `Scheduler::started`).
    started: Vec<u64>,
}

/// The parent's state at the end of its prompt.
struct ForkPoint {
    /// The prompt's length.
    pos: usize,
    /// The logits row of the prompt's last position, as the forward made it.
    row: Vec<f32>,
    parent_slot: usize,
    /// The parent's bookkeeping there, which every choice starts from.
    hi_share: f32,
    via_cache: bool,
    fed: Vec<u32>,
    calls: Vec<usize>,
    cached: usize,
    ngram_ctx: Vec<u64>,
    /// Slots whose positional rows `[0, pos)` are this prompt's: the
    /// parent's, and every slot a choice was started in, until another
    /// request claims it.
    row_slots: Vec<usize>,
    /// The running state at `pos` is to be saved at the next head fill.
    snap_due: bool,
    /// The saved running state (only while choices wait for a slot).
    snap: Option<ForkSnap>,
}

struct ForkSnap {
    buf: tenyak_cuda::DeviceBuf,
    /// The MTP head's row count when it was taken (`pos` when the head is in
    /// step).
    mtp_rows: usize,
}

/// Deliberately wrong forks, for `forkcheck`'s negative controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForkFault {
    None,
    /// A choice forked at once gets the parent's KV rows but not its running
    /// state (it keeps what its slot held).
    SkipRunning,
    /// A choice that waited for a slot gets the rows but not the saved
    /// running state.
    SkipRestore,
}

/// How one choice of an `n > 1` request was started (see
/// [`Scheduler::set_fork_record`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForkInfo {
    pub id: u64,
    /// The first choice's request id.
    pub parent: u64,
    pub slot: usize,
    /// The slot its positional rows came from (`slot` itself when they were
    /// already there).
    pub from: usize,
    /// It waited for a slot and was restored from the saved state.
    pub deferred: bool,
    /// The prompt length it was forked at.
    pub pos: usize,
}

/// A draft over the first `DRAFT_PREFIX` token ids reads a quarter of the
/// 1 GB `lm_head` (1.3-1.8 ms of a ~48 ms speculative step).  English and code
/// almost never use the ids past it (~2% of tokens); Chinese uses them for
/// ~80%.  A sequence drafts over the prefix while its share of such tokens is
/// below `DRAFT_PREFIX_MAX_SHARE` — a draft can only lose acceptance, never
/// change what is committed.
const DRAFT_PREFIX: usize = 65536;
const DRAFT_PREFIX_MAX_SHARE: f32 = 0.05;
/// The same threshold when several sequences draft together.  Their drafts
/// share one lm_head GEMM, so one sequence over the full vocabulary makes
/// every draft read the whole 1 GB head (4.6 ms instead of 1.2 ms for a
/// 4-sequence DFlash draft); that only pays when a sizeable share of its
/// tokens lie past the prefix.
const DRAFT_PREFIX_MAX_SHARE_MULTI: f32 = 0.25;
/// The Qwen4 tokenizer's special tokens (`<|im_start|>`, `<|im_end|>`, ...)
/// start here.  They sit past `DRAFT_PREFIX` but say nothing about the text's
/// script (a chat prompt is ~10-15% template tokens), so they are not counted.
const SPECIAL_FIRST: u32 = 248044;
/// Weight of one token in the running share (an EMA over ~64 tokens).
const HI_SHARE_ALPHA: f32 = 1.0 / 64.0;

impl Live {
    fn note_tokens(&mut self, toks: &[u32]) {
        for &t in toks {
            if t >= SPECIAL_FIRST {
                continue;
            }
            let hi = if (t as usize) >= DRAFT_PREFIX { 1.0 } else { 0.0 };
            self.hi_share += HI_SHARE_ALPHA * (hi - self.hi_share);
        }
    }

    fn is_prefilling(&self) -> bool {
        !self.remaining.is_empty()
    }

    /// Choose this sequence's next token from `row`, record it, and finish
    /// the sequence if it ends here.  Returns the token and whether the
    /// sequence is now finished.
    fn commit(&mut self, row: &mut [f32], eos: u32) -> (u32, bool) {
        let tok = match self.hooks.as_mut() {
            Some(h) => h.sample(row),
            None => greedy_row(row),
        };
        self.generated.push(tok);
        self.note_tokens(&[tok]);
        let mut reason = None;
        if let Some(h) = self.hooks.as_mut() {
            if h.on_token(tok) {
                reason = Some(FinishReason::Stopped);
            }
        }
        if reason.is_none() {
            if tok == eos {
                reason = Some(FinishReason::Eos);
            } else if self.generated.len() >= self.max_new_tokens {
                reason = Some(FinishReason::Length);
            }
        }
        if let Some(r) = reason {
            self.finished = true;
            self.finish = Some(r);
        }
        (tok, self.finished)
    }

    /// The draft vocabulary for this sequence (see `DRAFT_PREFIX`), drafting
    /// alone or (`multi`) together with other sequences.
    fn draft_cols(&self, vocab: usize, multi: bool) -> usize {
        let max_share = if multi { DRAFT_PREFIX_MAX_SHARE_MULTI } else { DRAFT_PREFIX_MAX_SHARE };
        match tenyak_engine_draft_env() {
            Some(n) => n.min(vocab),
            None if self.hi_share < max_share => DRAFT_PREFIX.min(vocab),
            None => vocab,
        }
    }
}

/// Most rows a multi-sequence speculative verify uses (`TENYAK_SPEC_ROWS`
/// lowers it).  Up to 16 rows every kernel computes each row exactly as it
/// would alone (the HC small path, the skinny GEMMs, the fused MoE and the
/// DeltaNet replay are all row-invariant there; `rowinv` checks it), so a
/// verify of several sequences commits exactly what plain decoding of each
/// would.  The engine must keep this many logits rows.
pub const SPEC_MAX_ROWS: usize = 16;

fn spec_multi_rows() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("TENYAK_SPEC_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(SPEC_MAX_ROWS).min(SPEC_MAX_ROWS)
    })
}

/// `TENYAK_SPEC_MULTI=0` keeps speculation to the one-stream case.
fn spec_multi_on() -> bool {
    static R: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *R.get_or_init(|| std::env::var("TENYAK_SPEC_MULTI").as_deref() != Ok("0") && crate::mtp::spec_replay())
}

/// The decode cost model the multi-sequence planner uses, in ms:
/// `A + B * E[distinct experts per layer]` for a `t`-row step, with each row
/// routing to 8 of 256 experts (`TENYAK_SPEC_COST=A,B`, default 22.9,1.08 —
/// measured on GB10: a step reads the dense weights once and then each
/// distinct expert once).
fn step_cost(t: usize) -> f64 {
    static AB: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
    let (a, b) = *AB.get_or_init(|| {
        std::env::var("TENYAK_SPEC_COST")
            .ok()
            .and_then(|v| {
                let mut p = v.split(',').map(|x| x.trim().parse::<f64>());
                Some((p.next()?.ok()?, p.next()?.ok()?))
            })
            .unwrap_or((22.9, 1.08))
    });
    a + b * 256.0 * (1.0 - (31.0f64 / 32.0).powi(t as i32))
}

/// The most drafts per sequence the MTP head makes in a multi-sequence step
/// of `n` sequences (`TENYAK_SPEC_MTP_K`; default 2 for two sequences, else
/// 1).  A second draft is one more head layer call (~3 ms for all of them):
/// with two sequences it pays (63.8 -> 64.8 tok/s), with four it does not
/// (81.5 -> 80.7), the verify being full already.
fn spec_mtp_multi_k(n: usize) -> usize {
    static K: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let k = *K.get_or_init(|| std::env::var("TENYAK_SPEC_MTP_K").ok().and_then(|v| v.parse().ok()));
    k.unwrap_or(if n <= 2 { 2 } else { 1 }).clamp(1, SPEC_MAX_K)
}

/// A sequence's head drafts deeper only while its chain so far is at least
/// this likely to be accepted.
const MTP_CHAIN_MIN: f64 = 0.3;

/// `TENYAK_SPEC_CALIB` (default 1): scales a draft's predicted acceptance
/// before the planner weighs it.
fn spec_calib() -> f64 {
    static C: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("TENYAK_SPEC_CALIB").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0))
}

/// Decide how many draft rows each of `n` sequences verifies.
///
/// `chains[i]` holds sequence `i`'s drafts' cumulative acceptance
/// probabilities (non-increasing: draft `j` is only committed if drafts
/// `0..j` are).  Every sequence verifies at least its own next token.  The
/// planner adds draft rows best-first while one more row raises the
/// expected tokens per millisecond under [`step_cost`], up to `cap` rows in
/// all.  Returns the draft count per sequence.
fn plan_rows(chains: &[Vec<f64>], cap: usize) -> Vec<usize> {
    let n = chains.len();
    let mut ks = vec![0usize; n];
    let mut rows = n;
    let mut expect = n as f64;
    while rows < cap {
        let best = (0..n)
            .filter(|&i| ks[i] < chains[i].len())
            .max_by(|&a, &b| chains[a][ks[a]].total_cmp(&chains[b][ks[b]]));
        let Some(i) = best else { break };
        let p = chains[i][ks[i]];
        if (expect + p) / step_cost(rows + 1) <= expect / step_cost(rows) {
            break;
        }
        expect += p;
        ks[i] += 1;
        rows += 1;
    }
    ks
}

/// Why the scheduler stopped a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// The sampled token is the model's end-of-sequence token.
    Eos,
    /// `max_new_tokens` was reached.
    Length,
    /// [`RequestHooks::on_token`] asked to stop.
    Stopped,
    /// [`Scheduler::cancel`] was called.
    Cancelled,
    /// A dry run consumed the prompt; nothing was sampled.
    DryRun,
}

/// Per-request sampling and observation.
///
/// The scheduler owns the batch and the slots; everything a request needs that
/// is not the model lives behind this trait, so the engine crate stays free of
/// sampling policy, stop strings and streaming.
pub trait RequestHooks {
    /// Choose the next token from one logits row, `vocab_size` wide.
    ///
    /// The row is the scheduler's own buffer and may be modified in place — a
    /// sampler that applies penalties can avoid copying a megabyte.
    fn sample(&mut self, row: &mut [f32]) -> u32;

    /// A token was emitted.  Returning `true` finishes the request now, with
    /// [`FinishReason::Stopped`].
    fn on_token(&mut self, token: u32) -> bool;

    /// The request is being reaped and its slot is about to be freed.  Called
    /// exactly once, whatever ended the request.
    fn on_finish(&mut self, tokens: &[u32], reason: FinishReason);

    /// The request got a slot; the first `cached_tokens` prompt tokens were
    /// reused from the prefix cache (0 without one, or on a miss).
    fn on_admit(&mut self, _cached_tokens: usize) {}

    /// A speculative step verified `drafted` (> 0) draft tokens for this
    /// request and accepted the first `accepted` of them.  Called after the
    /// step's tokens went through [`RequestHooks::on_token`].
    fn on_spec(&mut self, _drafted: usize, _accepted: usize) {}

    /// Whether the request wants the logits of its prompt rows (prompt
    /// logprobs).  Asked once, at submit.  Such a request never resumes from
    /// the prefix cache: every prompt row is computed, so every one has
    /// logits.
    fn wants_prompt_logits(&self) -> bool {
        false
    }

    /// Logits of prompt positions `first .. first + n` as bf16 bits,
    /// `[n, vocab]` row-major: row `i` is the distribution of the token at
    /// position `first + i + 1`.  Called after each prefill call, in order,
    /// for every prompt position but the last (whose row is the one sampled),
    /// and only when [`RequestHooks::wants_prompt_logits`] said so.
    fn on_prompt_logits(&mut self, _first: usize, _rows: &[u16], _vocab: usize) {}
}

/// Speculative-decoding totals over every request (see
/// [`Scheduler::spec_counts`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecCounts {
    /// Draft proposals: one per sequence per speculative step that verified
    /// at least one draft token.
    pub drafts: u64,
    /// Draft tokens verified.
    pub draft_tokens: u64,
    /// Draft tokens accepted.
    pub accepted: u64,
}

/// What one [`Scheduler::step`] did.
#[derive(Debug, Default)]
pub struct StepReport {
    /// Rows in the batched call(s) (prefill rows + decode rows).
    pub rows: usize,
    /// Sequences that advanced a decode token this step.
    pub decoding: usize,
    /// Sequences that consumed prefill rows this step.
    pub prefilling: usize,
    /// `(request id, token)` for every token emitted this step, in batch order.
    pub emitted: Vec<(u64, u32)>,
    /// Request ids that finished this step.
    pub finished: Vec<u64>,
}

struct Pending {
    id: u64,
    tokens: Vec<u32>,
    max_new_tokens: usize,
    images: Vec<ImageInput>,
    /// `(start offset in the prompt, length)` of each image's placeholder run.
    runs: VecDeque<(usize, usize)>,
    hooks: Option<Box<dyn RequestHooks>>,
    /// Forced ends of prefill calls; non-empty only from `submit_split`,
    /// which also keeps the request from resuming from the prefix cache.
    splits: Vec<usize>,
    cold: bool,
    /// Message boundaries from the chat encoder (see
    /// [`Scheduler::submit_with`]).
    cache_points: Vec<usize>,
    /// Already counted as waiting for a running prefill.
    waited: bool,
    /// The hooks want prompt logits: no prefix-cache hit.
    prompt_logits: bool,
    /// A preempted request queued again: the tokens it had generated
    /// (`tokens` is its prompt plus all of them but the last).
    resume: Option<Vec<u32>>,
}

pub struct Scheduler {
    /// The prefix cache, when enabled ([`Scheduler::enable_prefix_cache`]).
    /// Declared BEFORE `engine` so `PrefixCache` (and its `DiskTier` writer
    /// thread) flushes and joins before `Engine` frees device buffers/stream.
    prefix: Option<PrefixCache>,
    engine: Engine,
    /// Maximum rows one step may feed.  Must not exceed the engine's
    /// `max_tokens`, and must leave room for one row per live slot.
    row_budget: usize,
    /// Longest prefill chunk a single sequence may contribute to a step that
    /// also carries decoding sequences.  A step with no decoder gives its whole
    /// budget to prefill: every call reads all 256 experts of every layer
    /// (~60 GB) whatever its row count, so a lone prompt fed 512 rows at a time
    /// re-read the expert weights 4x as often as the 2048-row budget allowed.
    /// The cap only exists to bound decoders' inter-token latency.
    prefill_chunk: usize,
    pending: VecDeque<Pending>,
    live: Vec<Live>,
    /// Generated tokens of every request that has finished, in completion order.
    finished: Vec<(u64, Vec<u32>)>,
    next_id: u64,
    /// When set, a step still plans and runs its batch but does not sample: a
    /// sequence is finished as soon as its prompt is consumed.  This exercises
    /// the whole admission / chunking / batching path on a model that is stopped
    /// early (`TENYAK_MAX_LAYERS`) and therefore produces no logits.
    dry_run: bool,
    /// Draft length of a speculative step (0 = off).  See [`Scheduler::step`].
    spec_k: usize,
    /// Speculative steps run and drafts accepted, for reporting.
    spec_steps: u64,
    spec_accepted: u64,
    /// A head fill owed by the last call: `(request id, slot, the call's
    /// tokens, the token after them)`.  It runs at the start of the next step
    /// — the hidden states it reads stay in the engine's workspace until the
    /// next forward — so a prompt's fill (~90 ms at 8k) is not part of its
    /// time to first token.
    pending_sync: Vec<(u64, usize, Vec<u32>, u32)>,
    /// Draft rows verified by multi-sequence steps, for reporting.
    spec_rows: u64,
    /// Per-sequence draft totals (see [`SpecCounts`]).
    spec_counts: SpecCounts,
    /// Admissions, kept for checks (`PrefixCache::set_record`).
    admissions: Vec<(u64, Admission)>,
    /// Host buffer for prompt logits (see [`RequestHooks::on_prompt_logits`]).
    prompt_rows: Vec<u16>,
    /// Verification only: let requests that want prompt logits resume from
    /// the prefix cache (the bug the refusal prevents).
    prompt_logits_hits: bool,
    /// The choices after the first of `n > 1` requests that have not all
    /// started (see the module docs, "Forking").
    groups: Vec<ForkGroup>,
    fork_fault: ForkFault,
    /// Verification: see [`Scheduler::set_fork_copy`].
    fork_copy: bool,
    /// Forks, kept for checks ([`Scheduler::set_fork_record`]).
    fork_log: Option<Vec<ForkInfo>>,
    /// Decode-only steps run between steps that carry prefill rows, while
    /// both kinds of sequence are live (`TENYAK_DECODE_STEPS`; 0: off), and
    /// how many have run since the last prefill step.
    decode_steps: usize,
    decode_streak: usize,
    /// The pooled KV cache: what made room (see [`KvCounts`]).
    kv_counts: KvCounts,
}

/// What the scheduler did to fit the pooled KV cache's budget (see the
/// module docs, "The pooled KV cache").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvCounts {
    /// Idle slots whose pages (and prefix-cache state) were released to
    /// make room.
    pub evictions: u64,
    /// Running requests queued again to make room for others to grow.
    pub preemptions: u64,
    /// Requests ended (`Length`) because the budget cannot hold them even
    /// alone.
    pub unfit: u64,
}

fn tenyak_engine_draft_env() -> Option<usize> {
    crate::mtp::draft_vocab_env()
}

/// Longest draft a speculative step may use; the engine must keep
/// `SPEC_MAX_K + 1` logits rows for it.
pub const SPEC_MAX_K: usize = 7;

/// The default draft length: `TENYAK_SPEC_K` (0 turns speculative decoding
/// off), else 2 — tuned for the Dec 7 (`1207`) Qwen4-35B-A3B MTP head, where
/// `k = 2` beats `k = 1` on both prose (+2% BF16, +11% FP8) and code (+12%
/// BF16, +24% FP8) while multi-sequence steps still use `spec_mtp_multi_k(n)`.
pub fn default_spec_k() -> usize {
    std::env::var("TENYAK_SPEC_K")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .min(SPEC_MAX_K)
}

/// Decode-only steps between steps that carry prefill rows, while both kinds
/// of sequence are live: `TENYAK_DECODE_STEPS` (default 2, 0 turns it off).
/// A step with prefill rows costs ~0.3-0.4 s whatever it verifies (it reads
/// every expert), a step of decoders alone ~0.06-0.13 s for ~2 tokens each.
/// Raise it (with `--prefill-chunk`) to favour decode over time to first
/// token; see `docs/BENCH.md`.
pub fn default_decode_steps() -> usize {
    std::env::var("TENYAK_DECODE_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .min(64)
}

impl Scheduler {
    /// `row_budget` is how many rows one step may use; `prefill_chunk` caps how
    /// much of a single prompt is consumed per step.
    pub fn new(mut engine: Engine, row_budget: usize, prefill_chunk: usize) -> Result<Self, String> {
        let max_tokens = engine.ws.max_tokens;
        // the pooled KV cache: a slot maps ahead only within what admission
        // reserved for it (see `kv_grow`)
        for s in 0..engine.state.slots {
            engine.set_kv_ahead(s, 0);
        }
        let slots = engine.state.slots;
        if row_budget > max_tokens {
            return Err(format!(
                "row_budget {row_budget} exceeds the engine's max_tokens {max_tokens}"
            ));
        }
        if row_budget < slots {
            return Err(format!(
                "row_budget {row_budget} is below the slot count {slots}: a full batch would not fit"
            ));
        }
        if prefill_chunk == 0 || prefill_chunk > row_budget {
            return Err(format!(
                "prefill_chunk {prefill_chunk} must be in 1..={row_budget}"
            ));
        }
        if engine.ws.logits_rows < slots {
            return Err(format!(
                "engine keeps {} logits rows but there are {slots} slots",
                engine.ws.logits_rows
            ));
        }
        Ok(Self {
            engine,
            row_budget,
            prefill_chunk,
            pending: VecDeque::new(),
            live: Vec::new(),
            finished: Vec::new(),
            next_id: 0,
            dry_run: false,
            spec_k: 0,
            spec_steps: 0,
            spec_accepted: 0,
            pending_sync: Vec::new(),
            spec_rows: 0,
            spec_counts: SpecCounts::default(),
            prefix: None,
            admissions: Vec::new(),
            prompt_rows: Vec::new(),
            prompt_logits_hits: false,
            groups: Vec::new(),
            fork_fault: ForkFault::None,
            fork_copy: false,
            fork_log: None,
            decode_steps: default_decode_steps(),
            decode_streak: 0,
            kv_counts: KvCounts::default(),
        })
        .map(|mut sc| {
            sc.set_speculative(default_spec_k());
            sc
        })
    }

    /// Speculative decoding with the checkpoint's MTP head: while exactly one
    /// sequence is live, decoding and nothing is queued, a step drafts `k`
    /// tokens with the head and verifies them in one `k + 1`-row forward.
    /// While several are live and all decoding (and nothing can be admitted),
    /// a step drafts for all of them and verifies them in one forward, each
    /// with the draft rows [`plan_rows`] gives it (`multi_spec_step`).
    /// The committed tokens are the ones the request's sampler picks row by
    /// row (see [`Engine::speculative_step_with`]), so the output is what
    /// plain decoding would produce.  `k = 0` turns it off; it is also off
    /// when the checkpoint has no head or the engine keeps too few logits
    /// rows.
    ///
    /// With the DFlash2 drafter enabled ([`Engine::enable_dflash`]) the step
    /// drafts with it instead, up to its block length (any `k > 0` turns it
    /// on), and the MTP head is not kept in sync at all.
    pub fn set_speculative(&mut self, k: usize) {
        if let Some(df) = self.engine.dflash.as_ref() {
            let b = df.block.min(self.engine.ws.logits_rows);
            self.spec_k = if k > 0 && b >= 2 { b - 1 } else { 0 };
            return;
        }
        let ok = self.engine.mtp.is_some() && self.engine.ws.logits_rows > k;
        self.spec_k = if ok { k.min(SPEC_MAX_K) } else { 0 };
    }
    /// Whether speculative steps draft with DFlash2 (else the MTP head).
    fn dflash(&self) -> bool {
        self.engine.dflash.is_some()
    }
    pub fn speculative(&self) -> usize {
        self.spec_k
    }
    /// `(speculative steps, drafts accepted)` so far.
    pub fn spec_stats(&self) -> (u64, u64) {
        (self.spec_steps, self.spec_accepted)
    }
    /// Draft rows verified by multi-sequence steps so far.
    pub fn spec_rows(&self) -> u64 {
        self.spec_rows
    }
    /// Draft proposals, draft tokens and accepted tokens so far, summed over
    /// requests (what [`RequestHooks::on_spec`] reports per request).
    pub fn spec_counts(&self) -> SpecCounts {
        self.spec_counts
    }

    /// Turn the prefix cache on (see [`crate::prefix`]): a finished request's
    /// state stays in its slot, and a request whose prompt starts with what
    /// some slot was fed resumes from that state, copied into its own slot
    /// when it is another one.  Allocates a pool of `cfg.checkpoints` snapshots
    /// per slot.  Call before submitting anything, and after the DFlash2
    /// drafter (if any) is enabled.  A dry run does not use it.
    pub fn enable_prefix_cache(&mut self, cfg: PrefixConfig) -> Result<(), String> {
        if !self.is_idle() {
            return Err("enable the prefix cache before submitting requests".into());
        }
        self.prefix = Some(PrefixCache::new(&self.engine, cfg)?);
        self.engine.spec_settle = true;
        Ok(())
    }
    pub fn prefix_cache(&self) -> Option<&PrefixCache> {
        self.prefix.as_ref()
    }
    pub fn prefix_cache_mut(&mut self) -> Option<&mut PrefixCache> {
        self.prefix.as_mut()
    }
    /// Drain completed asynchronous disk spills in the prefix store (if on)
    /// and start any pending L1->L2 spill.
    pub fn poll_prefix_disk(&mut self) {
        if let Some(pc) = self.prefix.as_mut() {
            pc.poll_disk(&self.engine);
        }
    }
    /// Block until all in-flight asynchronous disk spills finish.
    pub fn flush_prefix_disk(&mut self) {
        if let Some(pc) = self.prefix.as_mut() {
            pc.flush_disk();
        }
    }
    /// The admissions since the last call, with `PrefixCache::set_record`.
    pub fn take_admissions(&mut self) -> Vec<(u64, Admission)> {
        std::mem::take(&mut self.admissions)
    }

    /// Verification only: let a request that wants prompt logits take a
    /// prefix-cache hit, so the rows it skipped get none (a negative control
    /// for the refusal; see `logprobcheck`).
    pub fn set_prompt_logits_hits(&mut self, allow: bool) {
        self.prompt_logits_hits = allow;
    }

    /// Verification only: fork wrongly on purpose (see [`ForkFault`]).
    pub fn set_fork_fault(&mut self, f: ForkFault) {
        self.fork_fault = f;
    }
    /// Verification: a choice that waited for a slot copies its rows from
    /// another slot of its request even when the slot it gets still holds
    /// them (the path a slot freed by another request takes).
    pub fn set_fork_copy(&mut self, on: bool) {
        self.fork_copy = on;
    }
    /// Verification: keep how every choice of an `n > 1` request after the
    /// first was started ([`Scheduler::take_forks`]).
    pub fn set_fork_record(&mut self, on: bool) {
        self.fork_log = on.then(Vec::new);
    }
    /// The forks since the last call, with [`Scheduler::set_fork_record`].
    pub fn take_forks(&mut self) -> Vec<ForkInfo> {
        self.fork_log.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Plan and run batches without sampling; see [`Scheduler::dry_run`].
    pub fn set_dry_run(&mut self, on: bool) {
        self.dry_run = on;
    }
    pub fn dry_run(&self) -> bool {
        self.dry_run
    }

    /// Give the engine back (its slots are freed as requests finish; a
    /// scheduler that is not idle leaves live slots behind).
    pub fn into_engine(self) -> Engine {
        self.engine
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }
    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    /// Queue a prompt.  Returns the request id.
    ///
    /// Greedy sampling, stopping at the model's EOS token or `max_new_tokens`.
    /// This is the path the checks use; [`Scheduler::submit_with`] is the one a
    /// server uses.
    pub fn submit(&mut self, tokens: Vec<u32>, max_new_tokens: usize) -> u64 {
        self.submit_with(tokens, max_new_tokens, Vec::new(), None, Vec::new(), None)
            .expect("submit without images cannot fail")
    }

    /// Queue a prompt with per-request hooks and images.
    ///
    /// `images` must be in the order the images appear in the prompt, and the
    /// prompt must carry one contiguous run of `image_token_id` placeholders per
    /// image, as long as that image's merged token count — the engine splices
    /// the merged embeddings over those rows in order and rejects a mismatch.
    /// `image_token_id` comes from the checkpoint's `config.json`.
    ///
    /// `cache_points` are prompt positions where a message starts, from the
    /// chat encoder: the end of the system + tools block first, then the
    /// start of each user message.  With the prefix cache on, the scheduler
    /// ends a prefill call at some of them and snapshots the state there, so
    /// a later prompt that shares the text up to one resumes from it (see
    /// [`crate::prefix`] for which ones).  Ignored without the cache.
    ///
    /// Fails before anything reaches the GPU if the engine has no vision tower,
    /// if the placeholder runs do not line up with `images`, or if one image's
    /// placeholders could never fit in `row_budget`.
    pub fn submit_with(
        &mut self,
        tokens: Vec<u32>,
        max_new_tokens: usize,
        images: Vec<ImageInput>,
        image_token_id: Option<u64>,
        cache_points: Vec<usize>,
        hooks: Option<Box<dyn RequestHooks>>,
    ) -> Result<u64, String> {
        let id = self.next_id;
        let mut runs: VecDeque<(usize, usize)> = VecDeque::new();
        if !images.is_empty() {
            if self.engine.vision().is_none() {
                return Err(
                    "a request carries images but the engine has no vision tower: \
                     call Engine::enable_vision before submitting"
                        .into(),
                );
            }
            let Some(image_token) = image_token_id else {
                return Err(
                    "a request carries images but no image_token_id was given; \
                     read it from the checkpoint's config.json"
                        .into(),
                );
            };
            // A video arrives as one image per frame pair whose placeholder
            // rows carry `video_token_id`; both kinds are vision rows.
            let ids = [Some(image_token), self.engine.video_token_id()];
            runs = placeholder_runs(&tokens, &images, &ids);
            if runs.len() != images.len() {
                return Err(format!(
                    "the prompt has {} runs of image/video placeholders but {} images were given",
                    runs.len(),
                    images.len()
                ));
            }
            if let Some(&(s, l)) = runs.iter().max_by_key(|r| r.1) {
                if l > self.row_budget {
                    return Err(format!(
                        "the image at prompt offset {s} expands to {l} placeholder tokens, \
                         more than the row budget {}",
                        self.row_budget
                    ));
                }
            }
        }
        if let Some(budget) = self.engine.kv_budget() {
            let need = self.engine.kv_fresh(tokens.len());
            if need > budget {
                return Err(format!(
                    "a prompt of {} tokens needs {:.1} MiB of KV cache; the whole budget is {:.1} MiB (--kv-cache-gb)",
                    tokens.len(),
                    need as f64 / 1048576.0,
                    budget as f64 / 1048576.0
                ));
            }
        }
        self.next_id += 1;
        let prompt_logits = hooks.as_ref().is_some_and(|h| h.wants_prompt_logits());
        self.pending.push_back(Pending {
            id,
            tokens,
            max_new_tokens,
            images,
            runs,
            hooks,
            splits: Vec::new(),
            cold: false,
            cache_points,
            waited: false,
            prompt_logits,
            resume: None,
        });
        Ok(id)
    }

    /// Queue a prompt with `hooks.len()` choices (`n`), each with its own
    /// hooks and its own request id, returned in order.  The first choice
    /// prefills the prompt; every other one starts from a copy of its state
    /// at the end of the prompt and samples its first token from the same
    /// logits row (see the module docs, "Forking").  Each choice ends on its
    /// own and is cancelled on its own.  A prompt with images is queued as
    /// `n` independent requests instead.  The prompt logits, if the first
    /// choice's hooks want them, are computed once, for it.
    pub fn submit_n(
        &mut self,
        tokens: Vec<u32>,
        max_new_tokens: usize,
        images: Vec<ImageInput>,
        image_token_id: Option<u64>,
        cache_points: Vec<usize>,
        hooks: Vec<Option<Box<dyn RequestHooks>>>,
    ) -> Result<Vec<u64>, String> {
        let n = hooks.len();
        if n == 0 {
            return Err("submit_n: no choices".into());
        }
        let mut hooks = hooks.into_iter();
        if n == 1 || !images.is_empty() {
            // (every choice validates alike: the first error queues nothing)
            let mut ids = Vec::with_capacity(n);
            for h in hooks {
                ids.push(self.submit_with(tokens.clone(), max_new_tokens, images.clone(), image_token_id, cache_points.clone(), h)?);
            }
            return Ok(ids);
        }
        let first = hooks.next().expect("n >= 1");
        let parent = self.submit_with(tokens.clone(), max_new_tokens, Vec::new(), None, cache_points.clone(), first)?;
        let mut ids = vec![parent];
        let mut waiting = VecDeque::with_capacity(n - 1);
        for h in hooks {
            let id = self.next_id;
            self.next_id += 1;
            ids.push(id);
            waiting.push_back(ForkChild { id, max_new_tokens, hooks: h });
        }
        self.groups.push(ForkGroup { parent, waiting, point: None, tokens, cache_points, started: Vec::new() });
        Ok(ids)
    }

    /// Verification: queue a prompt whose prefill calls end at each of
    /// `splits` (on top of the usual chunking), and which never resumes from
    /// the prefix cache (its slot is cleared completely).  This is the cold
    /// reference a prefix-cache hit is compared with: the same prompt, the
    /// same call boundaries up to the resume point.
    pub fn submit_split(
        &mut self,
        tokens: Vec<u32>,
        max_new_tokens: usize,
        images: Vec<ImageInput>,
        image_token_id: Option<u64>,
        splits: Vec<usize>,
        hooks: Option<Box<dyn RequestHooks>>,
    ) -> Result<u64, String> {
        let id = self.submit_with(tokens, max_new_tokens, images, image_token_id, Vec::new(), hooks)?;
        if let Some(p) = self.pending.back_mut() {
            p.splits = splits;
            p.cold = true;
        }
        Ok(id)
    }

    /// Drop a queued or running request.  Returns whether it was still active.
    ///
    /// A queued request is dropped immediately; a running one is marked finished
    /// and its slot is freed by the next [`Scheduler::step`], which also calls
    /// [`RequestHooks::on_finish`] with [`FinishReason::Cancelled`].
    pub fn cancel(&mut self, id: u64) -> bool {
        // a choice of an `n > 1` request that has not started: like a queued
        // request (its hooks are dropped).  Cancelling the first choice
        // before its prompt is consumed ends the others at the next step.
        for gi in 0..self.groups.len() {
            if let Some(k) = self.groups[gi].waiting.iter().position(|c| c.id == id) {
                self.groups[gi].waiting.remove(k);
                if self.groups[gi].waiting.is_empty() {
                    // Drop the group (and any saved `ForkSnap` buffer) at once,
                    // rather than holding 61.6+ MiB until the next step.
                    self.groups.remove(gi);
                }
                self.finished.push((id, Vec::new()));
                return true;
            }
        }
        if let Some(pos) = self.pending.iter().position(|p| p.id == id) {
            self.pending.remove(pos);
            self.finished.push((id, Vec::new()));
            return true;
        }
        if let Some(seq) = self.live.iter_mut().find(|l| l.id == id) {
            seq.finished = true;
            seq.finish = Some(FinishReason::Cancelled);
            return true;
        }
        false
    }

    pub fn is_idle(&self) -> bool {
        self.pending.is_empty() && self.live.is_empty() && self.groups.is_empty()
    }

    /// Tokens generated so far for `id`, if it is live.
    pub fn output(&self, id: u64) -> Option<&[u32]> {
        self.live.iter().find(|l| l.id == id).map(|l| &l.generated[..])
    }

    /// Whether `id` is still queued or running.
    pub fn is_active(&self, id: u64) -> bool {
        self.pending.iter().any(|p| p.id == id)
            || self.live.iter().any(|l| l.id == id)
            || self.groups.iter().any(|g| g.waiting.iter().any(|c| c.id == id))
    }

    /// How many requests (choices) are queued or running.
    pub fn active(&self) -> usize {
        self.pending.len() + self.live.len() + self.groups.iter().map(|g| g.waiting.len()).sum::<usize>()
    }

    /// How many requests are queued, waiting for a slot.  An `n > 1`
    /// request counts once: the choices after the first that wait for their
    /// fork (before or after the prompt is consumed) are not counted.
    pub fn waiting(&self) -> usize {
        self.pending.len()
    }

    /// Choices of `n > 1` requests that have not started yet (not in
    /// [`Scheduler::waiting`]).
    pub fn waiting_choices(&self) -> usize {
        self.groups.iter().map(|g| g.waiting.len()).sum()
    }

    /// How many requests (choices) hold a slot (prefilling or decoding).
    pub fn running(&self) -> usize {
        self.live.len()
    }

    /// What the scheduler did to fit the pooled KV cache's budget.
    pub fn kv_counts(&self) -> KvCounts {
        self.kv_counts
    }

    /// Pooled KV cache: bytes backed for the slots of running requests (the
    /// rest of [`Engine::kv_used`] is idle slots' cached state, which is
    /// released when the room is needed).
    pub fn kv_running_bytes(&self) -> usize {
        self.live.iter().map(|l| self.engine.kv_slot_bytes(l.slot)).sum()
    }

    /// Positions in use by the running requests' sequences: the KV rows they
    /// hold, out of `slots * max_len`.
    pub fn kv_tokens(&self) -> usize {
        self.live.iter().map(|l| self.engine.state.seq_len[l.slot]).sum()
    }

    /// Run one batched step.  Returns an empty report when there is nothing to
    /// do (no queued or live sequences).
    pub fn step(&mut self) -> Result<StepReport, String> {
        let r = self.step_inner();
        if r.is_err() {
            // the slots' states can no longer be trusted
            if let Some(pc) = self.prefix.as_mut() {
                pc.invalidate_all();
            }
        }
        r
    }

    fn step_inner(&mut self) -> Result<StepReport, String> {
        let mut report = StepReport::default();
        self.flush_sync();
        if !self.groups.is_empty() {
            self.end_orphans(&mut report);
            // choices waiting for their fork go before any queued request
            self.admit_forks(&mut report)?;
        }
        if self.pending.is_empty() && self.live.is_empty() {
            return Ok(report);
        }
        // the pooled KV cache: running requests grow first, then admission
        // takes what is left
        if self.engine.kv_budget().is_some() {
            self.kv_grow()?;
        }

        // ---- admit: fill free slots from the queue ----------------------
        // A request whose prompt shares a cache point that a running prefill
        // is about to reach waits for it (and then copies the state) rather
        // than prefilling the same tokens alongside it.
        let mut next = 0usize;
        while self.live.len() < self.engine.state.slots && next < self.pending.len() {
            if next < 4 * self.engine.state.slots && self.should_wait(next) {
                if let Some(p) = self.pending.get_mut(next) {
                    if !p.waited {
                        p.waited = true;
                        if let Some(pc) = self.prefix.as_mut() {
                            pc.note_wait();
                        }
                    }
                }
                next += 1;
                continue;
            }
            let Some(p) = self.pending.remove(next) else {
                break;
            };
            if p.tokens.is_empty() {
                // nothing to prefill: the request is vacuous, drop it
                report.finished.push(p.id);
                self.finished.push((p.id, Vec::new()));
                if let Some(mut h) = p.hooks {
                    h.on_finish(&[], FinishReason::Length);
                }
                continue;
            }
            if p.tokens.len() >= self.engine.state.max_len {
                return Err(format!(
                    "request {}: prompt of {} tokens does not leave room in max_len {}",
                    p.id,
                    p.tokens.len(),
                    self.engine.state.max_len
                ));
            }
            // The pooled KV cache: admit only a prompt that fits with its
            // first decode step (otherwise a resumed request would be admitted
            // only to be preempted again at its next step), making room from
            // idle slots' cached state (the slots this prompt could resume
            // from last); otherwise it waits at the head of the queue.
            if let Some(budget) = self.engine.kv_budget() {
                if self.engine.kv_fresh(p.tokens.len()) > budget {
                    // a preempted request that has outgrown the whole budget
                    self.kv_unfit_pending(p, &mut report);
                    continue;
                }
                let need = self.engine.kv_fresh(p.tokens.len() + SPEC_MAX_K + 1).min(budget);
                let protect = match self.prefix.as_ref() {
                    Some(pc) if !self.dry_run && !p.cold => pc.sources(&self.engine, &p.tokens),
                    _ => Vec::new(),
                };
                if !self.kv_room(need, &protect)? && !self.kv_room(need, &[])? {
                    self.pending.insert(next, p);
                    break;
                }
            }
            let mut head_synced = self.spec_k > 0 && !self.engine.dflash.is_some();
            // `Engine::new` skips the MTP head when `TENYAK_DFLASH` is set
            // (`tenyak_model::mtp_head_wanted`).  `set_speculative` already
            // forces `spec_k = 0` when there is neither a head nor a drafter,
            // so `head_synced` cannot be true with the head absent and this
            // guard never fires.  The real consequence of `TENYAK_DFLASH` being
            // set without a drafter actually enabled is that speculation is
            // silently lost, not that anything panics -- so a caller that sets
            // the variable and never calls `enable_dflash_from_env` gets plain
            // decoding and no diagnostic.  Kept as a belt-and-braces check in
            // case that coupling in `set_speculative` ever changes.
            if head_synced && self.engine.mtp.is_none() {
                return Err(
                    "MTP speculation requested but the head was not built: TENYAK_DFLASH is set, \
                     so Engine::new skipped it, yet no drafter is enabled. Call \
                     Engine::enable_dflash_from_env(), or set TENYAK_MTP=1 to build the head anyway."
                        .to_string(),
                );
            }
            let mut tokens = p.tokens;
            let mut fed = Vec::new();
            let mut calls = Vec::new();
            let mut cuts: Vec<(usize, Option<CachePoint>)> = p.splits.iter().map(|&c| (c, None)).collect();
            let via_cache = self.prefix.is_some() && !self.dry_run;
            let (slot, cached) = match self.prefix.as_mut().filter(|_| via_cache) {
                Some(pc) => {
                    let hit = !p.cold && (!p.prompt_logits || self.prompt_logits_hits);
                    let a = pc.admit(&mut self.engine, p.id, &tokens, hit, p.cold)?;
                    if pc.logging() {
                        eprintln!("{}", PrefixCache::describe(&a, p.id));
                    }
                    if a.source.is_some() {
                        head_synced &= a.head;
                    }
                    let first_image = tokens.iter().position(|&t| self.engine.is_vision_placeholder(t)).unwrap_or(tokens.len());
                    cuts.extend(pc.cache_points(&tokens, a.cached, first_image, &p.cache_points).into_iter().map(|(c, k)| (c, Some(k))));
                    let (slot, r) = (a.slot, a.cached);
                    if pc.recording() {
                        calls = a.splits.clone();
                        self.admissions.push((p.id, a));
                    }
                    fed = tokens[..r].to_vec();
                    tokens.drain(..r);
                    (slot, r)
                }
                None => (self.engine.new_sequence()?, 0),
            };
            self.slot_taken(slot, None);
            if self.engine.kv_budget().is_some() {
                // keep only the pages this prompt needs; the rest of it is
                // reserved (`kv_reserved`) and backed call by call, each
                // call mapping the next one's pages while it runs
                let end = cached + tokens.len();
                if let Err(e) = self.engine.kv_release(slot, Some(end)) {
                    // the slot was claimed and bound: give both back
                    if let Some(pc) = self.prefix.as_mut().filter(|_| via_cache) {
                        pc.forget(slot);
                    }
                    self.engine.free_sequence(slot);
                    return Err(e);
                }
                self.engine.set_kv_ahead(slot, end);
            }
            cuts.retain(|&(c, _)| c > cached && c < cached + tokens.len() + 1);
            cuts.sort_by_key(|c| c.0);
            cuts.dedup_by_key(|c| c.0);
            let mut hooks = p.hooks;
            if p.resume.is_none() {
                if let Some(h) = hooks.as_mut() {
                    h.on_admit(cached);
                }
            }
            let pooled = self.engine.kv_budget().is_some();
            let resumed = p.resume.as_ref().is_some_and(|g| !g.is_empty());
            let has_images = !p.runs.is_empty();
            let generated = p.resume.unwrap_or_default();
            let (prompt, cache_points) = if pooled {
                let n = cached + tokens.len() + 1 - generated.len().max(1);
                let mut full = fed.clone();
                full.extend_from_slice(&tokens);
                full.truncate(n);
                (full, p.cache_points)
            } else {
                (Vec::new(), Vec::new())
            };
            self.live.push(Live {
                id: p.id,
                slot,
                prompt_len: cached + tokens.len(),
                remaining: tokens,
                generated,
                max_new_tokens: p.max_new_tokens,
                finished: false,
                finish: None,
                hooks,
                images: p.images.into(),
                runs: p.runs,
                head_synced,
                hi_share: 0.0,
                via_cache,
                fed,
                cuts,
                calls,
                prompt_logits: p.prompt_logits,
                cached,
                prompt,
                cache_points,
                has_images,
                resumed,
            });
            if let Some(l) = self.live.last_mut() {
                if cached > 0 {
                    let prompt = std::mem::take(&mut l.fed);
                    l.note_tokens(&prompt);
                    l.fed = prompt;
                }
                let prompt = std::mem::take(&mut l.remaining);
                l.note_tokens(&prompt);
                l.remaining = prompt;
            }
        }

        // ---- speculative step: one sequence, decoding, nothing queued -----
        if self.spec_k > 0 && !self.dry_run && self.pending.is_empty() && self.live.len() == 1 && self.can_spec(0) {
            self.spec_step(0, &mut report)?;
            self.reap(&mut report);
            return Ok(report);
        }

        // ---- speculative step over several decoding sequences -----------
        // Nothing can be admitted (the queue is empty or every slot is
        // taken) and nobody is prefilling: one verify carries every
        // sequence, each with as many draft rows as the planner gives it.
        if self.spec_k > 0
            && !self.dry_run
            && self.live.len() >= 2
            && self.live.len() < spec_multi_rows().min(self.engine.ws.logits_rows)
            && spec_multi_on()
            && (self.pending.is_empty() || self.live.len() == self.engine.state.slots)
            && self.live.iter().all(|s| !s.finished && !s.is_prefilling())
        {
            let all: Vec<usize> = (0..self.live.len()).collect();
            self.multi_spec_step(&all, &mut report)?;
            self.reap(&mut report);
            return Ok(report);
        }

        // ---- decode-only steps while a prefill is in flight ---------------
        // A step that carries prefill rows costs ~0.3-0.4 s whatever it
        // verifies (it reads every expert), so a decoder in it advances one
        // token; a step of decoders alone costs ~0.06-0.13 s and, with
        // speculation, commits ~2 tokens each.  So while both kinds are live,
        // `decode_steps` steps of the decoders alone run between steps that
        // carry prefill (`TENYAK_DECODE_STEPS`, default 2, 0 turns it off),
        // and those prefill steps carry no decoder rows at all: every token a
        // decoder commits is then computed in a call of at most 16 rows (up
        // to 16 decoders), the row-invariant range, whether or not
        // speculation is on, so a plain and a speculative run commit the same
        // tokens for every decoder.  A prefilling request's own tokens may
        // still differ between the two: its chunks are capped while a decoder
        // is live, and a decoder that finishes sooner under speculation
        // raises that cap at another offset (the dependence on arrival timing
        // a plain run already has).
        let mut prefill_only = false;
        if self.decode_steps > 0 {
            let (mut dec, mut pre) = (0usize, 0usize);
            for s in &self.live {
                if s.finished {
                    continue;
                }
                if s.is_prefilling() {
                    pre += 1;
                } else {
                    dec += 1;
                }
            }
            if dec > 0 && pre > 0 {
                if self.decode_streak < self.decode_steps {
                    self.decode_streak += 1;
                    let idx: Vec<usize> = (0..self.live.len()).filter(|&i| !self.live[i].finished && !self.live[i].is_prefilling()).collect();
                    let speculative = self.spec_k > 0 && !self.dry_run && if idx.len() == 1 {
                        self.can_spec(idx[0])
                    } else {
                        idx.len() < spec_multi_rows().min(self.engine.ws.logits_rows) && spec_multi_on()
                    };
                    if speculative && idx.len() == 1 {
                        self.spec_step(idx[0], &mut report)?;
                    } else if speculative {
                        self.multi_spec_step(&idx, &mut report)?;
                    } else {
                        self.decode_batch(&mut report)?;
                    }
                    self.reap(&mut report);
                    return Ok(report);
                }
                self.decode_streak = 0;
                prefill_only = true;
            }
        }

        // ---- build the batch -------------------------------------------
        // Decoders first: they need exactly one row each and must not be
        // starved by a long prefill.  Whatever budget is left goes to prefill.
        let mut text_tokens: Vec<u32> = Vec::new();
        let mut text_slots: Vec<usize> = Vec::new();
        // (index into `live`, rows contributed, is the last row of this group
        //  the one to sample from)
        let mut text_plan: Vec<(usize, usize, bool)> = Vec::new();
        let mut img_tokens: Vec<u32> = Vec::new();
        let mut img_slots: Vec<usize> = Vec::new();
        let mut img_plan: Vec<(usize, usize, bool)> = Vec::new();
        let mut img_images: Vec<ImageInput> = Vec::new();

        let mut budget = self.row_budget;
        // A prefill chunk is capped while any sequence is decoding, whether
        // or not this step carries its row (a decode-only step does not).
        let live_decoders = self.live.iter().filter(|s| !s.finished && !s.is_prefilling()).count();
        for (i, seq) in self.live.iter_mut().enumerate() {
            if prefill_only || seq.finished || seq.is_prefilling() {
                continue;
            }
            // a decoding sequence: its next input is the token it just produced
            let next = *seq.generated.last().expect("decoder has a token");
            if seq.via_cache {
                seq.fed.push(next);
                if self.prefix.as_ref().is_some_and(|p| p.recording()) {
                    seq.calls.push(seq.fed.len());
                }
            }
            text_tokens.push(next);
            text_slots.push(seq.slot);
            text_plan.push((i, 1, true));
            budget -= 1;
        }
        let chunk_cap = if live_decoders > 0 { self.prefill_chunk } else { self.row_budget };

        for (i, seq) in self.live.iter_mut().enumerate() {
            if seq.finished || !seq.is_prefilling() {
                continue;
            }
            if budget == 0 {
                break;
            }
            let off = seq.prompt_len - seq.remaining.len();
            // A prompt that still carries placeholder rows is not chunked below
            // the size of its largest run, so that no image is ever split
            // across two calls.
            let want = if seq.runs.is_empty() {
                seq.remaining.len().min(chunk_cap).min(budget)
            } else {
                seq.remaining.len().min(budget)
            };
            let mut take = adjust_for_runs(&seq.runs, off, want, budget);
            if take == 0 {
                // this step's leftover budget cannot hold the next run yet
                continue;
            }
            // end the call at the next cache point (or forced split), unless
            // that would split a placeholder run
            if let Some(&(c, _)) = seq.cuts.iter().find(|(c, _)| *c > off) {
                if c < off + take && !seq.runs.iter().any(|&(s, l)| s < c && s + l > c) {
                    take = c - off;
                }
            }
            let mut chunk_images: Vec<ImageInput> = Vec::new();
            while let Some(&(s, l)) = seq.runs.front() {
                if s >= off + take {
                    break;
                }
                debug_assert!(s >= off && s + l <= off + take);
                seq.runs.pop_front();
                if let Some(img) = seq.images.pop_front() {
                    chunk_images.push(img);
                }
            }
            let chunk: Vec<u32> = seq.remaining.drain(..take).collect();
            if seq.via_cache {
                seq.fed.extend_from_slice(&chunk);
                if self.prefix.as_ref().is_some_and(|p| p.recording()) {
                    seq.calls.push(off + take);
                }
            }
            // Sample only once the whole prompt has been consumed, and only if
            // the request asked for any tokens at all (and was not preempted:
            // its next input is then the last token it generated).
            let last = seq.remaining.is_empty() && seq.max_new_tokens > 0 && !seq.resumed;
            if chunk_images.is_empty() {
                text_tokens.extend_from_slice(&chunk);
                text_slots.extend(std::iter::repeat_n(seq.slot, take));
                text_plan.push((i, take, last));
            } else {
                img_tokens.extend_from_slice(&chunk);
                img_slots.extend(std::iter::repeat_n(seq.slot, take));
                img_images.extend(chunk_images);
                img_plan.push((i, take, last));
            }
            budget -= take;
        }

        if text_plan.is_empty() && img_plan.is_empty() {
            // everything live is finished but not yet reaped
            self.reap(&mut report);
            return Ok(report);
        }

        if !text_plan.is_empty() {
            self.run_call(&text_tokens, &text_slots, &text_plan, &[], &mut report)?;
            report.rows += text_tokens.len();
        }
        if !img_plan.is_empty() {
            // the image call overwrites the hidden states the head fill reads
            self.flush_sync();
            self.run_call(&img_tokens, &img_slots, &img_plan, &img_images, &mut report)?;
            report.rows += img_tokens.len();
        }

        self.reap(&mut report);
        Ok(report)
    }

    /// Whether `pending[i]` should wait for a running prefill: some live
    /// sequence is still prefilling towards a cache point its prompt shares
    /// with this one, deeper than anything this one could resume at now.
    fn should_wait(&self, i: usize) -> bool {
        let Some(pc) = self.prefix.as_ref() else {
            return false;
        };
        let p = &self.pending[i];
        if self.dry_run || p.cold || p.tokens.is_empty() || (p.prompt_logits && !self.prompt_logits_hits) {
            return false;
        }
        let limit = crate::prefix::resume_limit(&self.engine, &p.tokens);
        let mut deepest = 0usize;
        for l in self.live.iter().filter(|l| l.via_cache && !l.finished && l.is_prefilling()) {
            let done = l.prompt_len - l.remaining.len();
            for &(c, kind) in &l.cuts {
                if kind.is_none() || c <= done || c > limit || c <= deepest {
                    continue;
                }
                // the prompts agree up to c (l was fed `fed`, the rest is in `remaining`)
                let fed = l.fed.len().min(done);
                if p.tokens[..fed] == l.fed[..fed] && p.tokens[fed..c] == l.remaining[..c - fed] {
                    deepest = c;
                }
            }
        }
        deepest > 0 && deepest > pc.peek(&self.engine, &p.tokens)
    }

    // ---- the pooled KV cache (see the module docs) -------------------------

    /// Make `need` bytes of the KV budget free, releasing idle slots' pages
    /// (their prefix-cache state goes with them): least recently used first,
    /// slots whose rows waiting `n > 1` choices need last, never `protect`.
    /// Releases nothing and returns `false` when even all of them would not
    /// make enough room.
    fn kv_room(&mut self, need: usize, protect: &[usize]) -> Result<bool, String> {
        // what prefilling sequences were promised but have not mapped yet
        let need = need + self.kv_reserved();
        let free = self.engine.kv_free();
        if free >= need {
            return Ok(true);
        }
        let st = &self.engine.state;
        let mut idle: Vec<usize> = (0..st.slots)
            .filter(|&s| !st.in_use[s] && !protect.contains(&s) && self.engine.kv_slot_bytes(s) > 0)
            .collect();
        let avail = free + idle.iter().map(|&s| self.engine.kv_slot_bytes(s)).sum::<usize>();
        if avail < need {
            return Ok(false);
        }
        idle.sort_by_key(|&s| {
            let rows_wanted = self.groups.iter().any(|g| g.point.as_ref().is_some_and(|p| p.row_slots.contains(&s)));
            (rows_wanted, self.prefix.as_ref().map_or(0, |pc| pc.last_used(s)))
        });
        for s in idle {
            if self.engine.kv_free() >= need {
                break;
            }
            self.kv_evict(s)?;
        }
        Ok(self.engine.kv_free() >= need)
    }

    /// Budget promised to prefilling sequences and not yet backed: a prompt
    /// is reserved whole at admission and mapped call by call.
    fn kv_reserved(&self) -> usize {
        let max_len = self.engine.state.max_len;
        self.live
            .iter()
            .filter(|l| !l.finished && l.is_prefilling())
            .map(|l| self.engine.kv_need(l.slot, l.prompt_len.min(max_len)))
            .sum()
    }

    /// Release idle `slot`'s pages and everything that relied on its rows.
    fn kv_evict(&mut self, slot: usize) -> Result<(), String> {
        if let Some(pc) = self.prefix.as_mut() {
            // with a prefix store, its state is copied there first
            pc.evict(&self.engine, slot);
        }
        self.slot_taken(slot, None);
        self.engine.kv_release(slot, None)?;
        self.kv_counts.evictions += 1;
        Ok(())
    }

    /// Back the rows every decoding sequence may write in this step (its
    /// next `SPEC_MAX_K + 1`, a verify's, plus the slack) while keeping what
    /// prefilling sequences have reserved ([`Scheduler::kv_reserved`]: their
    /// whole prompt, mapped by the calls themselves, each call the next
    /// one's pages while it runs).  When the budget is short after releasing
    /// idle slots, the youngest running request is preempted (queued again
    /// at the head of the queue, its pages and reservation released), until
    /// the rest fit; a request alone that cannot grow ends with `Length`, and
    /// so does a running prefill whose reservation can no longer be backed.
    fn kv_grow(&mut self) -> Result<(), String> {
        let max_len = self.engine.state.max_len;
        for l in &self.live {
            let ahead = if !l.finished && l.is_prefilling() { l.prompt_len.min(max_len) } else { 0 };
            self.engine.set_kv_ahead(l.slot, ahead);
        }
        loop {
            let wants: Vec<(usize, usize)> = self
                .live
                .iter()
                .filter(|l| !l.finished && !l.is_prefilling())
                .map(|l| (l.slot, (self.engine.state.seq_len[l.slot] + SPEC_MAX_K + 1).min(max_len)))
                .collect();
            let need: usize = wants.iter().map(|&(s, e)| self.engine.kv_need(s, e)).sum();
            if self.kv_room(need, &[])? {
                for (s, e) in wants {
                    self.engine.kv_ensure(s, e)?;
                }
                return Ok(());
            }
            let alive = self.live.iter().filter(|l| !l.finished).count();
            let victim = (0..self.live.len())
                .filter(|&i| {
                    let l = &self.live[i];
                    !l.finished && !l.has_images && !(l.prompt_logits && l.is_prefilling())
                })
                .max_by_key(|&i| self.live[i].id);
            match victim {
                Some(i) if alive >= 2 => self.preempt(i)?,
                _ => {
                    // nothing left to give up: whoever cannot grow (or finish mapping its
                    // prompt after a budget shrink) ends here
                    let mut ended = 0;
                    for l in self.live.iter_mut().filter(|l| !l.finished && !l.is_prefilling()) {
                        let end = (self.engine.state.seq_len[l.slot] + SPEC_MAX_K + 1).min(max_len);
                        if self.engine.kv_need(l.slot, end) > 0 {
                            eprintln!(
                                "[tenyak] KV cache: request {} cannot grow past {} tokens within the budget; it ends here (length)",
                                l.id, self.engine.state.seq_len[l.slot]
                            );
                            l.finished = true;
                            l.finish = Some(FinishReason::Length);
                            self.kv_counts.unfit += 1;
                            ended += 1;
                        }
                    }
                    if ended == 0 {
                        // Only reservations are short: every decoder already
                        // has its rows, so `need` is 0 and `kv_room` failed
                        // on `kv_reserved()` alone -- a budget lowered under a
                        // running prefill, whose prompt is mapped call by call
                        // and was never `kv_ensure`d.  Left alone it reaches
                        // the forward's `kv_ensure` and fails the whole step
                        // (after `step_inner` has already drained a chunk of
                        // `remaining`), so end it here with `Length`, the way
                        // `admit_forks` -> `kv_unfit_pending` ends a queued
                        // one and the arm above ends a decoder: `step_inner`
                        // then skips it without draining anything and `reap`
                        // frees its slot and fires `on_finish`.
                        for l in self.live.iter_mut().filter(|l| !l.finished && l.is_prefilling()) {
                            let end = l.prompt_len.min(max_len);
                            if self.engine.kv_need(l.slot, end) > 0 {
                                eprintln!(
                                    "[tenyak] KV cache: request {} cannot map the rest of its {} token prompt within the budget; it ends here (length)",
                                    l.id, l.prompt_len
                                );
                                l.finished = true;
                                l.finish = Some(FinishReason::Length);
                                self.kv_counts.unfit += 1;
                                ended += 1;
                            }
                        }
                        if ended == 0 {
                            // nothing at all has anything left to map
                            return Ok(());
                        }
                    }
                }
            }
        }
    }

    /// Queue `live[i]` again at the head of the queue and release its slot
    /// and pages: it is admitted again when there is room, prefills its
    /// prompt and the tokens it had generated (recomputing their KV), and
    /// carries on decoding from its last token with the same hooks.  The
    /// tokens it already emitted stand; the rest is not bit-identical to an
    /// uninterrupted run (prefill rounds differently from decode).
    fn preempt(&mut self, i: usize) -> Result<(), String> {
        let seq = self.live.remove(i);
        let slot = seq.slot;
        if let Some(pc) = self.prefix.as_mut() {
            pc.forget(slot);
        }
        self.engine.free_sequence(slot);
        self.slot_taken(slot, None);
        self.engine.kv_release(slot, None)?;
        self.pending_sync.retain(|p| p.0 != seq.id);
        let n = seq.generated.len();
        let mut tokens = seq.prompt;
        if n > 1 {
            tokens.extend_from_slice(&seq.generated[..n - 1]);
        }
        self.kv_counts.preemptions += 1;
        eprintln!(
            "[tenyak] KV cache: request {} preempted at {} tokens ({n} generated); it resumes when there is room",
            seq.id,
            tokens.len() + usize::from(n > 0)
        );
        self.pending.push_front(Pending {
            id: seq.id,
            tokens,
            max_new_tokens: seq.max_new_tokens,
            images: Vec::new(),
            runs: VecDeque::new(),
            hooks: seq.hooks,
            splits: Vec::new(),
            cold: false,
            cache_points: seq.cache_points,
            waited: false,
            prompt_logits: false,
            resume: Some(seq.generated),
        });
        Ok(())
    }

    /// A queued request the whole budget cannot hold (a preempted one that
    /// grew past it) ends with `Length` and what it had generated.
    fn kv_unfit_pending(&mut self, p: Pending, report: &mut StepReport) {
        self.kv_counts.unfit += 1;
        let generated = p.resume.unwrap_or_default();
        eprintln!(
            "[tenyak] KV cache: request {} ({} tokens) no longer fits the budget; it ends here (length)",
            p.id,
            p.tokens.len()
        );
        report.finished.push(p.id);
        if let Some(mut h) = p.hooks {
            h.on_finish(&generated, FinishReason::Length);
        }
        self.finished.push((p.id, generated));
        if !self.groups.is_empty() {
            self.end_children(p.id, FinishReason::Length, report);
        }
    }

    /// One forward call and the sampling that follows it.
    fn run_call(
        &mut self,
        tokens: &[u32],
        slots: &[usize],
        plan: &[(usize, usize, bool)],
        images: &[ImageInput],
        report: &mut StepReport,
    ) -> Result<(), String> {
        let mut logits = self.engine.forward_batch_with_images(tokens, slots, images)?;
        // Keep every sequence's MTP head in step with the trunk (the fill
        // runs before the next forward).  Image rows go through the head too:
        // their embeddings are read from this forward's spliced input, so
        // speculation carries on after an image.
        let mut sync_after: Vec<(usize, usize, usize)> = Vec::new();
        let mut off = 0usize;
        for &(i, rows, _) in plan {
            if self.live[i].head_synced {
                sync_after.push((i, off, rows));
            }
            off += rows;
        }

        if self.dry_run {
            // no sampling: a sequence is done once its prompt is consumed
            for &(i, _, _) in plan {
                if self.live[i].remaining.is_empty() {
                    self.live[i].finished = true;
                    self.live[i].finish = Some(FinishReason::DryRun);
                }
            }
            return Ok(());
        }
        if logits.is_empty() {
            return Err(
                "forward produced no logits; the model was stopped early (TENYAK_MAX_LAYERS)? \
                 use set_dry_run(true) to exercise the scheduler without sampling"
                    .into(),
            );
        }

        let vocab = self.engine.cfg.vocab_size;
        let eos = self.engine.eos() as u32;
        // Prompt logits for the requests that want them: every row of this
        // call that predicts a prompt token, before anything else runs.
        let mut off = 0usize;
        for &(i, rows, _) in plan {
            let seq = &mut self.live[i];
            if let Some(h) = seq.hooks.as_mut().filter(|_| seq.prompt_logits) {
                let start = self.engine.state.seq_len[seq.slot] - rows;
                let end = (start + rows).min(seq.prompt_len.saturating_sub(1));
                let mut p = start;
                while p < end {
                    let n = (end - p).min(crate::forward::EXTRA_LOGITS_ROWS);
                    let idx: Vec<usize> = (off + p - start..off + p - start + n).collect();
                    self.engine.logits_of_rows(&idx, &mut self.prompt_rows)?;
                    h.on_prompt_logits(p, &self.prompt_rows, vocab);
                    p += n;
                }
            }
            off += rows;
        }
        // `n > 1`: the parents whose prompt ends with this call fork once it
        // has run; their row is kept before their own sampler touches it
        let fork_due: Vec<u64> = self.groups.iter().filter(|g| g.point.is_none()).map(|g| g.parent).collect();
        let mut forks: Vec<(usize, Vec<f32>, f32, usize, usize)> = Vec::new();
        let mut call_off = 0usize;
        for (k, &(i, rows, sample)) in plan.iter().enumerate() {
            let off_k = call_off;
            call_off += rows;
            if rows == 1 {
                report.decoding += 1;
            } else {
                report.prefilling += 1;
            }
            if !sample {
                // prompt fully consumed but no tokens requested: done
                let seq = &mut self.live[i];
                if seq.remaining.is_empty() && seq.max_new_tokens == 0 {
                    seq.finished = true;
                    seq.finish = Some(FinishReason::Length);
                }
                continue;
            }
            let row = &mut logits[k * vocab..(k + 1) * vocab];
            let seq = &mut self.live[i];
            if seq.generated.is_empty() && fork_due.contains(&seq.id) {
                forks.push((i, row.to_vec(), seq.hi_share, off_k, rows));
            }
            let (tok, _) = seq.commit(row, eos);
            report.emitted.push((seq.id, tok));
        }
        for (i, off, rows) in sync_after {
            let seq = &mut self.live[i];
            // A finished sequence's head is synced too when its slot goes
            // back to the prefix cache: its live end may be resumed.
            if !seq.finished || seq.via_cache {
                // the token after this call's rows: the next prompt token, or
                // the one just sampled
                let next = match seq.remaining.first() {
                    Some(&t) => Some(t),
                    None => seq.generated.last().copied(),
                };
                match next {
                    Some(next) => self.pending_sync.push((seq.id, seq.slot, tokens[off..off + rows].to_vec(), next)),
                    None => seq.head_synced = false,
                }
            }
        }
        // snapshots at the cache points these calls ended on (taken once the
        // head fill above has run)
        if let Some(pc) = self.prefix.as_mut() {
            for &(i, _, _) in plan {
                let seq = &mut self.live[i];
                if !seq.via_cache {
                    continue;
                }
                let pos = self.engine.state.seq_len[seq.slot];
                if let Some(&(_, Some(kind))) = seq.cuts.iter().find(|c| c.0 == pos) {
                    let head_next = if seq.head_synced {
                        seq.remaining.first().or(seq.generated.last()).copied()
                    } else {
                        None
                    };
                    let calls = if pc.recording() { seq.calls.clone() } else { Vec::new() };
                    pc.owe(Owed { slot: seq.slot, id: seq.id, pos, kind, head_next, tokens: seq.fed.clone(), calls, also: Vec::new() });
                }
                seq.cuts.retain(|c| c.0 > pos);
            }
        }
        for (i, row, hi_share, off, rows) in forks {
            self.fork_now(i, row, hi_share, &tokens[off..off + rows], report)?;
        }
        Ok(())
    }

    // ---- forking (`n > 1`, see the module docs) ---------------------------

    /// `live[i]`, a parent, has just consumed its prompt in a call whose
    /// rows for it were `call` and whose last logits row was `row`: start
    /// every waiting choice that finds a free slot as a copy of it, and have
    /// the state saved for the rest.
    fn fork_now(&mut self, i: usize, row: Vec<f32>, hi_share: f32, call: &[u32], report: &mut StepReport) -> Result<(), String> {
        let (pid, pslot, head_synced, via_cache, cached) = {
            let p = &self.live[i];
            (p.id, p.slot, p.head_synced, p.via_cache, p.cached)
        };
        let Some(gi) = self.groups.iter().position(|g| g.parent == pid) else {
            return Ok(());
        };
        let pos = self.engine.state.seq_len[pslot];
        let p = &self.live[i];
        self.groups[gi].point = Some(ForkPoint {
            pos,
            row,
            parent_slot: pslot,
            hi_share,
            via_cache,
            fed: if via_cache { p.fed.clone() } else { Vec::new() },
            calls: p.calls.clone(),
            cached,
            ngram_ctx: self.engine.state.ngram_ctx[pslot].clone(),
            row_slots: vec![pslot],
            snap_due: false,
            snap: None,
        });
        while !self.groups[gi].waiting.is_empty() {
            let Some(dst) = self.fork_slot(&[]) else { break };
            // the pooled KV cache: a choice that does not fit with its first
            // decode step waits (matching ordinary admission and `kv_grow`)
            let need = self.engine.kv_need(dst, (pos + SPEC_MAX_K + 1).min(self.engine.state.max_len));
            if need > 0 && !self.kv_room(need, &[pslot, dst])? {
                break;
            }
            if let Some(pc) = self.prefix.as_mut() {
                pc.evict(&self.engine, dst);
            }
            if self.fork_fault == ForkFault::SkipRunning {
                self.engine.claim_sequence(dst, crate::forward::SlotReset::Keep)?;
                let head = self.engine.mtp.as_ref().map_or(0, |m| m.rows[pslot].min(pos));
                if let Err(e) = self.engine.copy_prefix(pslot, dst, pos, head) {
                    self.engine.free_sequence(dst);
                    return Err(e);
                }
                let e = &mut self.engine;
                e.state.seq_len[dst] = pos;
                e.state.ngram_ctx[dst] = e.state.ngram_ctx[pslot].clone();
                if let Some(m) = e.mtp.as_mut() {
                    m.rows[dst] = m.rows[pslot];
                }
                e.last_rows[dst] = e.last_rows[pslot];
                e.last_off[dst] = e.last_off[pslot];
            } else {
                self.engine.fork_sequence(pslot, dst)?;
            }
            // Pop only after the fallible fork work has succeeded, so an error
            // neither drops `child` nor leaves `self.groups[gi]` empty.
            let child = self.groups[gi].waiting.pop_front().expect("a waiting choice");
            self.started(gi, child, dst, pslot, false, Some(call), head_synced, report);
        }
        if !self.groups[gi].waiting.is_empty() {
            // saved once the head fill this call owes has run (the next
            // flush), so a waiting choice starts with the head in step
            if let Some(pt) = self.groups[gi].point.as_mut() {
                pt.snap_due = true;
            }
        } else {
            self.groups.remove(gi);
        }
        Ok(())
    }

    /// A free slot for a choice: one of `prefer` (its rows are already
    /// there), else an empty one, else the least recently used.
    fn fork_slot(&self, prefer: &[usize]) -> Option<usize> {
        let free: Vec<usize> = (0..self.engine.state.slots).filter(|&s| !self.engine.state.in_use[s]).collect();
        if let Some(&s) = free.iter().find(|s| prefer.contains(s)) {
            return Some(s);
        }
        match self.prefix.as_ref() {
            Some(pc) => pc.victim(&free),
            None => free.first().copied(),
        }
    }

    /// `slot` was claimed for a request (by group `by`, if it is a choice):
    /// any other group's rows there are gone.
    fn slot_taken(&mut self, slot: usize, by: Option<usize>) {
        for (k, g) in self.groups.iter_mut().enumerate() {
            if let Some(pt) = g.point.as_mut() {
                if by == Some(k) {
                    if !pt.row_slots.contains(&slot) {
                        pt.row_slots.push(slot);
                    }
                } else {
                    pt.row_slots.retain(|&s| s != slot);
                }
            }
        }
    }

    /// Choice `child` of group `gi` now holds the fork point's state in
    /// `slot` (rows from `from`): make it a live sequence and sample its
    /// first token from the kept row.  `call`: the parent's rows of the call
    /// that ended the prompt, whose head fill the choice owes too (a choice
    /// forked at once); `None` for one restored later, whose head is in step
    /// as the snapshot left it.
    #[allow(clippy::too_many_arguments)]
    fn started(
        &mut self,
        gi: usize,
        child: ForkChild,
        slot: usize,
        from: usize,
        deferred: bool,
        call: Option<&[u32]>,
        head_synced: bool,
        report: &mut StepReport,
    ) {
        self.slot_taken(slot, Some(gi));
        let eos = self.engine.eos() as u32;
        let g = &self.groups[gi];
        let pt = g.point.as_ref().expect("a fork point");
        if let Some(pc) = self.prefix.as_mut().filter(|_| pt.via_cache) {
            pc.fork((from != slot).then_some(from), slot, child.id, &pt.fed, pt.pos, &pt.calls);
        }
        if let Some(log) = self.fork_log.as_mut() {
            log.push(ForkInfo { id: child.id, parent: g.parent, slot, from, deferred, pos: pt.pos });
        }
        let mut l = Live {
            id: child.id,
            slot,
            remaining: Vec::new(),
            generated: Vec::new(),
            max_new_tokens: child.max_new_tokens,
            finished: false,
            finish: None,
            hooks: child.hooks,
            images: VecDeque::new(),
            runs: VecDeque::new(),
            prompt_len: pt.pos,
            head_synced,
            hi_share: pt.hi_share,
            via_cache: pt.via_cache,
            fed: pt.fed.clone(),
            cuts: Vec::new(),
            calls: pt.calls.clone(),
            prompt_logits: false,
            cached: pt.cached,
            prompt: if self.engine.kv_budget().is_some() { g.tokens.clone() } else { Vec::new() },
            cache_points: if self.engine.kv_budget().is_some() { g.cache_points.clone() } else { Vec::new() },
            has_images: false,
            resumed: false,
        };
        if let Some(h) = l.hooks.as_mut() {
            h.on_admit(pt.cached);
        }
        let mut row = pt.row.clone();
        let (tok, done) = l.commit(&mut row, eos);
        report.emitted.push((l.id, tok));
        if let Some(call) = call {
            if l.head_synced && (!done || l.via_cache) {
                self.pending_sync.push((l.id, slot, call.to_vec(), tok));
            }
        }
        self.groups[gi].started.push(l.id);
        self.live.push(l);
    }

    /// Start the choices that wait for a slot, from the saved state.
    fn admit_forks(&mut self, report: &mut StepReport) -> Result<(), String> {
        let mut gi = 0;
        while gi < self.groups.len() {
            let ready = self.groups[gi].point.as_ref().is_some_and(|p| !p.snap_due);
            if !ready {
                gi += 1;
                continue;
            }
            while !self.groups[gi].waiting.is_empty() {
                let pt = self.groups[gi].point.as_ref().expect("ready");
                if pt.snap.is_none() || pt.row_slots.is_empty() {
                    let why = if pt.snap.is_none() { "the state at the end of the prompt could not be saved" } else { "no slot holds the prompt's rows" };
                    self.fork_fallback(gi, why);
                    break;
                }
                let prefer = pt.row_slots.clone();
                let Some(dst) = self.fork_slot(&prefer) else { break };
                let other = prefer.iter().copied().find(|&s| s != dst);
                let src = match other {
                    Some(o) if self.fork_copy || !prefer.contains(&dst) => o,
                    _ => dst,
                };
                let (pos, mtp_rows) = (pt.pos, pt.snap.as_ref().map_or(0, |s| s.mtp_rows));
                let end = (pos + SPEC_MAX_K + 1).min(self.engine.state.max_len);
                // The pooled KV cache.  A prompt the whole budget can no
                // longer hold (`set_kv_budget` lowered under the group) can
                // never be forked: queue the choices as requests of their
                // own, so ordinary admission ends them through
                // `kv_unfit_pending` instead of waiting here forever.
                if let Some(budget) = self.engine.kv_budget() {
                    if self.engine.kv_fresh(pos) > budget {
                        self.fork_fallback(gi, "the prompt no longer fits the KV budget");
                        break;
                    }
                }
                // Ordinary admission caps its headroom check with
                // `.min(budget)`, so it admits a prompt whose `pos` fits while
                // `pos + SPEC_MAX_K + 1` does not.  Asking for the unclamped
                // need here would then never be satisfiable: with `pending`
                // and `live` both empty, `kv_room` breaks and `is_idle()`
                // never becomes true.  So require only what the choice needs
                // to *start* in that case; `kv_grow` still decides whether it
                // can go on to decode.
                let target = match self.engine.kv_budget() {
                    Some(b) if self.engine.kv_fresh(end) > b => pos,
                    _ => end,
                };
                let need = self.engine.kv_need(dst, target);
                if need > 0 {
                    // every slot holding this prompt's rows is worth keeping,
                    // but only `src` (the rows the copy reads) and `dst` must
                    // survive: a third idle slot of the group can be evicted.
                    let mut protect = prefer.clone();
                    protect.push(dst);
                    if !self.kv_room(need, &protect)? && !self.kv_room(need, &[src, dst])? {
                        break;
                    }
                }
                if src != dst {
                    if let Some(pc) = self.prefix.as_mut() {
                        pc.evict(&self.engine, dst);
                    }
                }
                self.engine.claim_sequence(dst, crate::forward::SlotReset::Keep)?;
                let r = self.restore_fork(gi, src, dst);
                if let Err(e) = r {
                    self.engine.free_sequence(dst);
                    return Err(e);
                }
                let head = self.spec_k > 0 && self.engine.dflash.is_none() && self.engine.mtp.is_some() && mtp_rows == pos;
                let child = self.groups[gi].waiting.pop_front().expect("a waiting choice");
                self.started(gi, child, dst, src, true, None, head, report);
            }
            if self.groups[gi].waiting.is_empty() {
                // the saved state is freed with the group
                self.groups.remove(gi);
            } else {
                gi += 1;
            }
        }
        Ok(())
    }

    /// Give the claimed slot `dst` group `gi`'s state at its fork point:
    /// the positional rows from `src` (unless `src == dst`), the saved
    /// running state, and the host bookkeeping.
    fn restore_fork(&mut self, gi: usize, src: usize, dst: usize) -> Result<(), String> {
        let pt = self.groups[gi].point.as_ref().expect("a fork point");
        let snap = pt.snap.as_ref().expect("a saved state");
        let pos = pt.pos;
        if src != dst {
            self.engine.copy_prefix(src, dst, pos, snap.mtp_rows.min(pos))?;
        }
        if self.fork_fault != ForkFault::SkipRestore {
            self.engine.prefix_restore(dst, &snap.buf, 0, 0)?;
        }
        let e = &mut self.engine;
        e.state.seq_len[dst] = pos;
        e.state.ngram_ctx[dst] = pt.ngram_ctx.clone();
        if let Some(m) = e.mtp.as_mut() {
            m.rows[dst] = snap.mtp_rows;
        }
        e.prefix_cut(dst, pos);
        Ok(())
    }

    /// The waiting choices of group `gi` cannot be restored: queue them as
    /// requests of their own, ahead of the queue (each prefills the prompt,
    /// or resumes it from the prefix cache).  Never expected; logged.
    fn fork_fallback(&mut self, gi: usize, why: &str) {
        let g = &mut self.groups[gi];
        eprintln!("[tenyak] n > 1: {} choices of request {} prefill the prompt themselves ({why})", g.waiting.len(), g.parent);
        for c in g.waiting.drain(..).rev() {
            self.pending.push_front(Pending {
                id: c.id,
                tokens: g.tokens.clone(),
                max_new_tokens: c.max_new_tokens,
                images: Vec::new(),
                runs: VecDeque::new(),
                hooks: c.hooks,
                splits: Vec::new(),
                cold: false,
                cache_points: g.cache_points.clone(),
                waited: false,
                prompt_logits: false,
                resume: None,
            });
        }
    }

    /// Save the running state of the groups whose choices wait for a slot
    /// (after the head fill of the call that ended their prompt).
    fn save_fork_points(&mut self) {
        for g in &mut self.groups {
            let Some(pt) = g.point.as_mut() else { continue };
            if !pt.snap_due {
                continue;
            }
            pt.snap_due = false;
            if g.waiting.is_empty() {
                continue;
            }
            let bytes = self.engine.prefix_snapshot_bytes();
            let saved = tenyak_cuda::DeviceBuf::new(bytes)
                .map_err(|e| format!("{bytes} bytes: cuda {e}"))
                .and_then(|buf| self.engine.prefix_save(pt.parent_slot, &buf, 0).map(|_| buf));
            match saved {
                Ok(buf) => {
                    let mtp_rows = self.engine.mtp.as_ref().map_or(0, |m| m.rows[pt.parent_slot]);
                    pt.snap = Some(ForkSnap { buf, mtp_rows });
                }
                Err(e) => eprintln!("[tenyak] n > 1: saving the state at the end of request {}'s prompt failed ({e})", g.parent),
            }
        }
    }

    /// The choices whose first choice ended before its prompt was consumed
    /// (cancelled, `max_new_tokens` 0, a dry run) end with it: `reason`,
    /// no tokens.  `parent` gone with no reason given: cancelled while
    /// queued.
    fn end_children(&mut self, parent: u64, reason: FinishReason, report: &mut StepReport) {
        let Some(gi) = self.groups.iter().position(|g| g.parent == parent && g.point.is_none()) else {
            return;
        };
        let g = self.groups.remove(gi);
        for mut c in g.waiting {
            report.finished.push(c.id);
            if let Some(h) = c.hooks.as_mut() {
                h.on_finish(&[], reason);
            }
            self.finished.push((c.id, Vec::new()));
        }
    }

    /// Groups whose first choice is gone without having forked.
    fn end_orphans(&mut self, report: &mut StepReport) {
        let orphans: Vec<u64> = self
            .groups
            .iter()
            .filter(|g| g.point.is_none())
            .map(|g| g.parent)
            .filter(|&p| !self.pending.iter().any(|q| q.id == p) && !self.live.iter().any(|l| l.id == p))
            .collect();
        for p in orphans {
            self.end_children(p, FinishReason::Cancelled, report);
        }
    }

    /// Run the head fill the last call left owed (see `pending_sync`).  Must
    /// run before the next forward.
    fn flush_sync(&mut self) {
        let owed = std::mem::take(&mut self.pending_sync);
        let mut items: Vec<(usize, &[u32], u32)> = Vec::with_capacity(owed.len());
        let mut ids: Vec<(u64, usize)> = Vec::with_capacity(owed.len());
        for (id, slot, toks, next) in &owed {
            let ok = match self.live.iter().find(|l| l.id == *id) {
                Some(seq) => (!seq.finished || seq.via_cache) && seq.head_synced,
                // reaped, its slot back in the prefix cache and not taken since
                None => self.prefix.as_ref().is_some_and(|p| p.released_by(*slot, *id)),
            };
            if ok {
                items.push((*slot, toks, *next));
                ids.push((*id, *slot));
            }
        }
        if !items.is_empty() {
            if let Err(e) = self.engine.mtp_sync_multi(&items) {
                let list: Vec<u64> = ids.iter().map(|x| x.0).collect();
                eprintln!("[tenyak] MTP head sync failed ({e}); speculative decoding off for requests {list:?}");
                for seq in self.live.iter_mut().filter(|l| list.contains(&l.id)) {
                    seq.head_synced = false;
                }
                if let Some(pc) = self.prefix.as_mut() {
                    for &(id, slot) in &ids {
                        pc.head_lost(slot, id);
                    }
                }
            }
        }
        if let Some(pc) = self.prefix.as_mut() {
            pc.take_owed(&self.engine);
        }
        if !self.groups.is_empty() {
            self.save_fork_points();
        }
    }

    /// Whether `live[i]` may take a speculative step now: it is decoding, its
    /// head (or the drafter) is in step, and it has room for a draft and the
    /// token after it.
    fn can_spec(&self, i: usize) -> bool {
        let seq = &self.live[i];
        let left = seq.max_new_tokens.saturating_sub(seq.generated.len());
        let room = self.engine.state.max_len - self.engine.state.seq_len[seq.slot];
        let ready = seq.head_synced || self.dflash();
        !seq.finished && !seq.is_prefilling() && ready && left >= 2 && room > self.spec_k + 1
    }

    /// A step of the decoding sequences alone: one row each, no prefill rows.
    fn decode_batch(&mut self, report: &mut StepReport) -> Result<(), String> {
        let mut tokens: Vec<u32> = Vec::new();
        let mut slots: Vec<usize> = Vec::new();
        let mut plan: Vec<(usize, usize, bool)> = Vec::new();
        for (i, seq) in self.live.iter_mut().enumerate() {
            if seq.finished || seq.is_prefilling() {
                continue;
            }
            let next = *seq.generated.last().expect("decoder has a token");
            if seq.via_cache {
                seq.fed.push(next);
                if self.prefix.as_ref().is_some_and(|p| p.recording()) {
                    seq.calls.push(seq.fed.len());
                }
            }
            tokens.push(next);
            slots.push(seq.slot);
            plan.push((i, 1, true));
        }
        if plan.is_empty() {
            return Ok(());
        }
        self.run_call(&tokens, &slots, &plan, &[], report)?;
        report.rows += tokens.len();
        Ok(())
    }

    /// One speculative step for `live[0]` (see [`Scheduler::set_speculative`]).
    fn spec_step(&mut self, i: usize, report: &mut StepReport) -> Result<(), String> {
        let eos = self.engine.eos() as u32;
        let left = {
            let seq = &self.live[i];
            seq.max_new_tokens - seq.generated.len()
        };
        let k = self.spec_k.min(left - 1);
        let vocab = self.engine.cfg.vocab_size;
        let cols = self.live[i].draft_cols(vocab, false);
        let seq = &mut self.live[i];
        let token = *seq.generated.last().expect("decoder has a token");
        let slot = seq.slot;
        let mut emitted: Vec<u32> = Vec::with_capacity(k + 1);
        let dflash = self.engine.dflash.is_some();
        let pick = |_: usize, row: &mut [f32]| {
            let (tok, done) = seq.commit(row, eos);
            emitted.push(tok);
            (tok, done)
        };
        let step = if dflash {
            self.engine.dflash_step_with(slot, token, k, cols, pick)?
        } else {
            self.engine.speculative_step_with(slot, token, k, cols, pick)?
        };
        self.spec_steps += 1;
        self.spec_accepted += step.accepted as u64;
        let drafted = step.verified_rows - 1;
        if drafted > 0 {
            self.spec_counts.drafts += 1;
            self.spec_counts.draft_tokens += drafted as u64;
            self.spec_counts.accepted += step.accepted as u64;
            if let Some(h) = self.live[i].hooks.as_mut() {
                h.on_spec(drafted, step.accepted);
            }
        }
        report.decoding += 1;
        report.rows += step.verified_rows;
        if self.live[i].via_cache {
            // fed: the step's token and the accepted drafts (the settled state)
            let seq = &mut self.live[i];
            let l0 = seq.fed.len();
            seq.fed.push(token);
            seq.fed.extend_from_slice(&emitted[..emitted.len().saturating_sub(1)]);
            if self.prefix.as_ref().is_some_and(|p| p.recording()) {
                // a verify computes each row as a one-row call would
                seq.calls.extend(l0 + 1..=seq.fed.len());
            }
        }
        let id = self.live[i].id;
        for t in emitted {
            report.emitted.push((id, t));
        }
        Ok(())
    }

    /// One speculative step over the sequences `idx` (all decoding): draft
    /// for each, let [`plan_rows`] decide how many draft rows each verifies,
    /// and verify them all in one batched forward
    /// ([`Engine::spec_verify_multi`]).
    fn multi_spec_step(&mut self, idx: &[usize], report: &mut StepReport) -> Result<(), String> {
        let eos = self.engine.eos() as u32;
        let vocab = self.engine.cfg.vocab_size;
        let dflash = self.dflash();
        let n = idx.len();
        let cap = spec_multi_rows().min(self.engine.ws.logits_rows).max(n);
        // the longest draft each sequence may verify
        let kcap = if dflash { self.spec_k } else { spec_mtp_multi_k(n) };
        let kmax: Vec<usize> = idx
            .iter()
            .map(|&i| {
                let seq = &self.live[i];
                let left = seq.max_new_tokens.saturating_sub(seq.generated.len());
                let room = self.engine.state.max_len - self.engine.state.seq_len[seq.slot];
                let ready = dflash || seq.head_synced;
                if !ready || left < 2 || room < 3 {
                    0
                } else {
                    kcap.min(left - 1).min(room - 2)
                }
            })
            .collect();

        // ---- draft ---------------------------------------------------------
        let calib = spec_calib();
        let mut drafts: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut chains: Vec<Vec<f64>> = vec![Vec::new(); n];
        if dflash {
            // every ready sequence's block in one drafter forward
            let ready: Vec<usize> = (0..n).filter(|&j| kmax[j] > 0).collect();
            if !ready.is_empty() {
                let q: Vec<(usize, u32)> = ready
                    .iter()
                    .map(|&j| (self.live[idx[j]].slot, *self.live[idx[j]].generated.last().expect("decoder has a token")))
                    .collect();
                let cols = ready.iter().map(|&j| self.live[idx[j]].draft_cols(vocab, true)).max().unwrap_or(vocab);
                let t_draft = std::time::Instant::now();
                let out = self.engine.dflash_draft_multi(&q, cols)?;
                self.engine.note_draft_time(t_draft.elapsed().as_secs_f64());
                for (&j, (mut d, conf)) in ready.iter().zip(out) {
                    d.truncate(kmax[j]);
                    let mut c = 1.0f64;
                    chains[j] = conf[..d.len()]
                        .iter()
                        .map(|&p| {
                            c *= (p as f64 * calib).min(1.0);
                            c
                        })
                        .collect();
                    drafts[j] = d;
                }
            }
        } else {
            // the head's first draft for every ready sequence, in one GEMM
            let ready: Vec<usize> = (0..n).filter(|&j| kmax[j] > 0).collect();
            if !ready.is_empty() {
                let slots: Vec<usize> = ready.iter().map(|&j| self.live[idx[j]].slot).collect();
                let cols = ready.iter().map(|&j| self.live[idx[j]].draft_cols(vocab, true)).max().unwrap_or(vocab);
                let t_draft = std::time::Instant::now();
                let d1 = self.engine.mtp_draft1_multi(&slots, cols)?;
                for (&j, (tok, p)) in ready.iter().zip(d1) {
                    drafts[j] = vec![tok];
                    chains[j] = vec![(p as f64 * calib).min(1.0)];
                }
                // Deeper drafts chain through the head one row per slot at a
                // time, all slots in one layer call, while some sequence's
                // next draft could still make the plan.
                for depth in 1..kcap {
                    let rows_now: usize = n + chains.iter().map(|c| c.len()).sum::<usize>();
                    let next: Vec<usize> = ready
                        .iter()
                        .copied()
                        .filter(|&j| kmax[j] > depth && chains[j].len() == depth && chains[j][depth - 1] >= MTP_CHAIN_MIN)
                        .collect();
                    if next.is_empty() || rows_now >= cap {
                        break;
                    }
                    let q: Vec<(usize, u32)> = next.iter().map(|&j| (self.live[idx[j]].slot, drafts[j][depth - 1])).collect();
                    let dn = self.engine.mtp_draft_next_multi(&q, cols)?;
                    for (&j, (tok, p)) in next.iter().zip(dn) {
                        let prev = chains[j][depth - 1];
                        drafts[j].push(tok);
                        chains[j].push(prev * (p as f64 * calib).min(1.0));
                    }
                }
                self.engine.note_draft_time(t_draft.elapsed().as_secs_f64());
            }
        }

        // ---- plan and verify -----------------------------------------------
        let ks = plan_rows(&chains, cap);
        let seqs: Vec<crate::mtp::SpecSeq> = idx
            .iter()
            .enumerate()
            .map(|(j, &i)| {
                let seq = &self.live[i];
                let mut d = std::mem::take(&mut drafts[j]);
                d.truncate(ks[j]);
                crate::mtp::SpecSeq {
                    slot: seq.slot,
                    token: *seq.generated.last().expect("decoder has a token"),
                    drafts: d,
                    sync_head: seq.head_synced && !dflash,
                }
            })
            .collect();
        let live = &mut self.live;
        let mut emitted: Vec<Vec<u32>> = vec![Vec::new(); n];
        let steps = self.engine.spec_verify_multi(&seqs, |j, row| {
            let (tok, done) = live[idx[j]].commit(row, eos);
            emitted[j].push(tok);
            (tok, done)
        })?;
        let drafted: usize = seqs.iter().map(|q| q.drafts.len()).sum();
        let accepted: usize = steps.iter().map(|s| s.accepted).sum();
        if spec_trace() {
            let ks: Vec<usize> = seqs.iter().map(|q| q.drafts.len()).collect();
            let acc: Vec<usize> = steps.iter().map(|s| s.accepted).collect();
            let p: Vec<String> = chains.iter().map(|c| c.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join("/")).collect();
            eprintln!("[spec] rows {} drafts {ks:?} accepted {acc:?} p {p:?}", n + drafted);
        }
        self.spec_steps += 1;
        self.spec_accepted += accepted as u64;
        self.spec_rows += drafted as u64;
        report.decoding += n;
        report.rows += n + drafted;
        for (j, toks) in emitted.into_iter().enumerate() {
            let i = idx[j];
            let seq = &mut self.live[i];
            let drafted = seqs[j].drafts.len();
            if drafted > 0 {
                self.spec_counts.drafts += 1;
                self.spec_counts.draft_tokens += drafted as u64;
                self.spec_counts.accepted += steps[j].accepted as u64;
                if let Some(h) = seq.hooks.as_mut() {
                    h.on_spec(drafted, steps[j].accepted);
                }
            }
            if seq.via_cache {
                let l0 = seq.fed.len();
                seq.fed.push(seqs[j].token);
                seq.fed.extend_from_slice(&toks[..toks.len().saturating_sub(1)]);
                if self.prefix.as_ref().is_some_and(|p| p.recording()) {
                    seq.calls.extend(l0 + 1..=seq.fed.len());
                }
            }
            let id = seq.id;
            report.emitted.extend(toks.into_iter().map(|t| (id, t)));
        }
        Ok(())
    }

    /// Free the slots of finished sequences.
    fn reap(&mut self, report: &mut StepReport) {
        let mut i = 0;
        while i < self.live.len() {
            if self.live[i].finished {
                let mut seq = self.live.swap_remove(i);
                match self.prefix.as_mut().filter(|_| seq.via_cache) {
                    Some(pc) => {
                        // the token the head's last row consumed (see run_call)
                        let head_next = if seq.head_synced {
                            seq.remaining.first().or(seq.generated.last()).copied()
                        } else {
                            None
                        };
                        let fed = std::mem::take(&mut seq.fed);
                        let calls = std::mem::take(&mut seq.calls);
                        pc.release(&self.engine, seq.slot, seq.id, fed, head_next, calls);
                        self.engine.release_sequence(seq.slot);
                    }
                    None => {
                        self.engine.free_sequence(seq.slot);
                        // the pooled KV cache: nothing will resume from the
                        // slot, unless choices of an `n > 1` request wait
                        // for its rows; it keeps its first pages for the
                        // next request (released when the room is needed)
                        let rows_wanted = self.groups.iter().any(|g| g.point.as_ref().is_some_and(|p| p.row_slots.contains(&seq.slot)));
                        if !rows_wanted {
                            if let Err(e) = self.engine.kv_release(seq.slot, Some(0)) {
                                eprintln!("[tenyak] KV cache: releasing slot {}: {e}", seq.slot);
                            }
                        }
                    }
                }
                report.finished.push(seq.id);
                let reason = seq.finish.unwrap_or(FinishReason::Length);
                if let Some(h) = seq.hooks.as_mut() {
                    h.on_finish(&seq.generated, reason);
                }
                self.finished.push((seq.id, seq.generated));
                if !self.groups.is_empty() {
                    self.end_children(seq.id, reason, report);
                }
            } else {
                i += 1;
            }
        }
    }

    /// Step until every request is done.  Returns each request's generated
    /// tokens, ordered by request id.
    pub fn run_to_idle(&mut self) -> Result<Vec<(u64, Vec<u32>)>, String> {
        let mut guard = 0usize;
        while !self.is_idle() {
            self.step()?;
            guard += 1;
            if guard > 1_000_000 {
                return Err("scheduler did not converge".into());
            }
        }
        let mut done: Vec<(u64, Vec<u32>)> = std::mem::take(&mut self.finished);
        done.sort_by_key(|(id, _)| *id);
        Ok(done)
    }

    /// Generated tokens of every request that finished since the last call.
    pub fn take_finished(&mut self) -> Vec<(u64, Vec<u32>)> {
        let mut done = std::mem::take(&mut self.finished);
        done.sort_by_key(|(id, _)| *id);
        done
    }

    /// Check the engine, scheduler, prefix cache, and prefix store invariants
    /// at a quiescent point (between `step()` calls, never mid-operation).
    /// Returns the first violation as `"<owner>/<invariant-id>: <detail>"`.
    pub fn check_invariants(&self) -> Result<(), String> {
        self.engine.check_invariants()?;

        let slots = self.engine.state.slots;

        // 1. in-use-has-live
        for l in &self.live {
            if l.slot >= slots {
                return Err(format!(
                    "scheduler/in-use-has-live: slot {} is held by request {} but is out of range ({slots} slots)",
                    l.slot, l.id
                ));
            }
            if !self.engine.state.in_use[l.slot] {
                return Err(format!(
                    "scheduler/in-use-has-live: slot {} is held by request {} but in_use is false",
                    l.slot, l.id
                ));
            }
        }
        for s in 0..slots {
            if self.engine.state.in_use[s] && !self.live.iter().any(|l| l.slot == s) {
                return Err(format!(
                    "scheduler/in-use-has-live: slot {s} is in use but no live request holds it"
                ));
            }
        }

        // 2. live-slots-unique
        let mut slot_owner: Vec<Option<u64>> = vec![None; slots];
        for l in &self.live {
            if let Some(prev) = slot_owner[l.slot] {
                return Err(format!(
                    "scheduler/live-slots-unique: slot {} is held by requests {prev} and {}",
                    l.slot, l.id
                ));
            }
            slot_owner[l.slot] = Some(l.id);
        }

        // 3. ids-unique (pending ∪ live; waiting choices are covered by group-children-distinct)
        let mut pending_ids: BTreeSet<u64> = BTreeSet::new();
        for p in &self.pending {
            if !pending_ids.insert(p.id) {
                return Err(format!("scheduler/ids-unique: request id {} is queued twice", p.id));
            }
        }
        let mut live_ids: BTreeSet<u64> = BTreeSet::new();
        for l in &self.live {
            if pending_ids.contains(&l.id) {
                return Err(format!("scheduler/ids-unique: request id {} is queued and live", l.id));
            }
            if !live_ids.insert(l.id) {
                return Err(format!("scheduler/ids-unique: request id {} is live twice", l.id));
            }
        }

        // 4. ids-issued
        for p in &self.pending {
            if p.id >= self.next_id {
                return Err(format!(
                    "scheduler/ids-issued: request id {} was never issued (next_id {})",
                    p.id, self.next_id
                ));
            }
        }
        for l in &self.live {
            if l.id >= self.next_id {
                return Err(format!(
                    "scheduler/ids-issued: request id {} was never issued (next_id {})",
                    l.id, self.next_id
                ));
            }
        }
        for g in &self.groups {
            if g.parent >= self.next_id {
                return Err(format!(
                    "scheduler/ids-issued: request id {} was never issued (next_id {})",
                    g.parent, self.next_id
                ));
            }
            for c in &g.waiting {
                if c.id >= self.next_id {
                    return Err(format!(
                        "scheduler/ids-issued: request id {} was never issued (next_id {})",
                        c.id, self.next_id
                    ));
                }
            }
            for &id in &g.started {
                if id >= self.next_id {
                    return Err(format!(
                        "scheduler/ids-issued: request id {id} was never issued (next_id {})",
                        self.next_id
                    ));
                }
            }
        }

        // 5. group-snap-owned (MUST precede group-non-empty)
        for g in &self.groups {
            if let Some(p) = g.point.as_ref() {
                if let Some(snap) = p.snap.as_ref() {
                    if g.waiting.is_empty() {
                        return Err(format!(
                            "scheduler/group-snap-owned: group of request {} holds a saved state ({} bytes) with no waiting choice",
                            g.parent,
                            snap.buf.bytes()
                        ));
                    }
                }
            }
        }

        // 6. group-snap-due-owned (MUST precede group-non-empty)
        for g in &self.groups {
            if let Some(p) = g.point.as_ref() {
                if p.snap_due && g.waiting.is_empty() {
                    return Err(format!(
                        "scheduler/group-snap-due-owned: group of request {} owes a save with no waiting choice",
                        g.parent
                    ));
                }
            }
        }

        // 7. group-non-empty
        for g in &self.groups {
            if g.waiting.is_empty() {
                return Err(format!(
                    "scheduler/group-non-empty: group of request {} has no waiting choice",
                    g.parent
                ));
            }
        }

        // 8. group-children-distinct
        let mut child_group: BTreeMap<u64, u64> = BTreeMap::new();
        for g in &self.groups {
            for c in &g.waiting {
                if c.id == g.parent {
                    return Err(format!(
                        "scheduler/group-children-distinct: choice {} of request {} is also its own parent",
                        c.id, g.parent
                    ));
                }
                if pending_ids.contains(&c.id) {
                    return Err(format!(
                        "scheduler/group-children-distinct: choice {} of request {} is also queued",
                        c.id, g.parent
                    ));
                }
                if live_ids.contains(&c.id) {
                    return Err(format!(
                        "scheduler/group-children-distinct: choice {} of request {} is also live",
                        c.id, g.parent
                    ));
                }
                if let Some(&other) = child_group.get(&c.id) {
                    return Err(format!(
                        "scheduler/group-children-distinct: choice {} of request {} is also in group of request {other}",
                        c.id, g.parent
                    ));
                }
                child_group.insert(c.id, g.parent);
            }
        }

        // 9. group-rows-not-stolen
        let mut row_slot_group: Vec<Option<u64>> = vec![None; slots];
        for g in &self.groups {
            let Some(p) = g.point.as_ref() else { continue };
            let mut seen_in_group: BTreeSet<usize> = BTreeSet::new();
            for &s in &p.row_slots {
                if s >= slots {
                    return Err(format!(
                        "scheduler/group-rows-not-stolen: slot {s} is listed as holding request {}'s rows but is out of range ({slots} slots)",
                        g.parent
                    ));
                }
                if !seen_in_group.insert(s) {
                    return Err(format!(
                        "scheduler/group-rows-not-stolen: slot {s} is listed twice in request {}'s row_slots",
                        g.parent
                    ));
                }
                if let Some(p1) = row_slot_group[s] {
                    return Err(format!(
                        "scheduler/group-rows-not-stolen: slot {s} is listed as holding the rows of requests {p1} and {}",
                        g.parent
                    ));
                }
                row_slot_group[s] = Some(g.parent);
                if let Some(l) = self.live.iter().find(|l| l.slot == s) {
                    if l.id != g.parent && !g.started.contains(&l.id) {
                        return Err(format!(
                            "scheduler/group-rows-not-stolen: slot {s} holds request {}, which is neither request {} nor one of its started choices, but is still listed as holding its rows",
                            l.id, g.parent
                        ));
                    }
                }
            }
        }

        // 10. pending-sync-owned
        for (id, slot, _, _) in &self.pending_sync {
            let (id, slot) = (*id, *slot);
            let live_ok = self.live.iter().any(|l| l.id == id && l.slot == slot);
            let rel_ok = slot < slots && self.prefix.as_ref().is_some_and(|pc| pc.released_by(slot, id));
            if !live_ok && !rel_ok {
                return Err(format!(
                    "scheduler/pending-sync-owned: pending head fill for request {id} names slot {slot}, which is neither live in that slot nor released by it"
                ));
            }
        }

        // 11. kv-budget
        if let Some(b) = self.engine.kv_budget() {
            if !self.engine.kv_budget_shrunk() {
                let used = self.engine.kv_used();
                let reserved = self.kv_reserved();
                if used.saturating_add(reserved) > b {
                    return Err(format!(
                        "scheduler/kv-budget: KV budget {b} is below {used} mapped + {reserved} reserved"
                    ));
                }
            }
        }

        // 12. waiting-accounting
        let (w, c, r, a) = (self.waiting(), self.waiting_choices(), self.running(), self.active());
        if w + c + r != a {
            return Err(format!(
                "scheduler/waiting-accounting: waiting {w} + waiting_choices {c} + running {r} != active {a}"
            ));
        }

        // Delegate to PrefixCache (which delegates to Store)
        if let Some(pc) = self.prefix.as_ref() {
            pc.check_invariants(&self.engine)?;
        }

        Ok(())
    }
}

/// Verification only (`schedcheck --invariants`): break exactly one scheduler
/// invariant on purpose, so the checker has something to catch.  Every variant
/// mutates host-side metadata alone -- never a `DeviceBuf`, never a raw
/// pointer, never a CUDA call -- and [`Scheduler::restore_for_test`] puts the
/// exact prior value back.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedulerCorrupt {
    /// `scheduler/in-use-has-live`: a slot marked in use that no request holds.
    InUseHasLive,
    /// `scheduler/live-slots-unique`: two live requests on one slot.
    LiveSlotsUnique,
    /// `scheduler/ids-unique`: one request id queued twice.
    IdsUnique,
    /// `scheduler/ids-issued`: a queued request with an id that was never issued.
    IdsIssued,
    /// `scheduler/group-snap-owned`: a saved fork state with no waiting choice.
    GroupSnapOwned,
    /// `scheduler/group-snap-due-owned`: a fork group owing a save with no
    /// waiting choice.
    GroupSnapDueOwned,
    /// `scheduler/group-non-empty`: a fork group with no waiting choice.
    GroupNonEmpty,
    /// `scheduler/group-children-distinct`: a choice that is its own parent.
    GroupChildrenDistinct,
    /// `scheduler/group-rows-not-stolen`: a slot holding the group's rows run
    /// by a choice the group no longer lists as started.
    GroupRowsNotStolen,
    /// `scheduler/pending-sync-owned`: an owed head fill for a request that
    /// neither holds the slot nor was released by it.
    PendingSyncOwned,
    /// `scheduler/kv-budget`: a budget below what is mapped plus reserved, set
    /// directly so `kv_budget_shrunk` stays false.
    KvBudget,
}

/// What [`Scheduler::corrupt_for_test`] replaced, for
/// [`Scheduler::restore_for_test`].  Dropping it leaves the corruption in
/// place.
#[doc(hidden)]
#[must_use = "hand this to Scheduler::restore_for_test, or the corruption stays"]
pub struct SchedulerUndo(SchedulerUndoInner);

enum SchedulerUndoInner {
    InUse(usize, bool),
    LiveSlot { index: usize, slot: usize, in_use: bool },
    PendingId(usize, u64),
    GroupWaiting(usize, VecDeque<ForkChild>),
    ChildId(usize, usize, u64),
    GroupStarted(usize, Vec<u64>),
    PendingSyncPop,
    Budget(Option<usize>),
}

impl Scheduler {
    /// Verification only: break one scheduler invariant (see
    /// [`SchedulerCorrupt`]) and hand back the token that undoes it.  Fails
    /// without touching anything when the state it needs is not there.
    ///
    /// Every arm first refuses unless the invariant it is about to break
    /// currently holds, so a second call made without the first undo returns
    /// `Err` instead of capturing an already-corrupted value in its token.
    #[doc(hidden)]
    pub fn corrupt_for_test(&mut self, c: SchedulerCorrupt) -> Result<SchedulerUndo, String> {
        // the ids already queued and already live: a waiting choice may be
        // neither (group-children-distinct), and no id may be queued twice
        let queued: BTreeSet<u64> = self.pending.iter().map(|p| p.id).collect();
        let live: BTreeSet<u64> = self.live.iter().map(|l| l.id).collect();
        match c {
            SchedulerCorrupt::InUseHasLive => {
                let slots = self.engine.state.slots;
                // the invariant itself: every slot in use is held by a live request
                if (0..slots).any(|s| {
                    self.engine.state.in_use.get(s).copied() == Some(true) && !self.live.iter().any(|l| l.slot == s)
                }) {
                    return Err("scheduler/in-use-has-live: a slot is already in use with no live request".into());
                }
                // an idle slot whose seq_len keeps kvpool/kv-rows-in-range passing
                let pick = (0..slots).find(|&s| {
                    !self.engine.state.in_use[s]
                        && !self.live.iter().any(|l| l.slot == s)
                        && self.engine.state.seq_len[s] <= self.engine.kv_rows(s)
                });
                let Some(s) = pick else {
                    return Err("scheduler/in-use-has-live: no idle slot with its rows backed".into());
                };
                let old = std::mem::replace(&mut self.engine.state.in_use[s], true);
                Ok(SchedulerUndo(SchedulerUndoInner::InUse(s, old)))
            }
            SchedulerCorrupt::LiveSlotsUnique => {
                if self.live.len() < 2 {
                    return Err(format!(
                        "scheduler/live-slots-unique: needs 2 live requests, there are {}",
                        self.live.len()
                    ));
                }
                let old_slot = self.live[1].slot;
                if old_slot == self.live[0].slot {
                    return Err("scheduler/live-slots-unique: the two live requests already share a slot".into());
                }
                let old_in_use = std::mem::replace(&mut self.engine.state.in_use[old_slot], false);
                self.live[1].slot = self.live[0].slot;
                Ok(SchedulerUndo(SchedulerUndoInner::LiveSlot { index: 1, slot: old_slot, in_use: old_in_use }))
            }
            SchedulerCorrupt::IdsUnique => {
                if self.pending.len() < 2 {
                    return Err(format!("scheduler/ids-unique: needs 2 queued requests, there are {}", self.pending.len()));
                }
                // the invariant itself: no id is queued twice or both queued and live
                if queued.len() != self.pending.len() || self.pending.iter().any(|p| live.contains(&p.id)) {
                    return Err("scheduler/ids-unique: an id is already queued twice or queued and live".into());
                }
                let old = self.pending[1].id;
                self.pending[1].id = self.pending[0].id;
                Ok(SchedulerUndo(SchedulerUndoInner::PendingId(1, old)))
            }
            SchedulerCorrupt::IdsIssued => {
                let Some(p) = self.pending.front_mut() else {
                    return Err("scheduler/ids-issued: nothing is queued".into());
                };
                if p.id >= self.next_id {
                    return Err(format!(
                        "scheduler/ids-issued: request id {} was already never issued (next_id {})",
                        p.id, self.next_id
                    ));
                }
                let old = std::mem::replace(&mut p.id, self.next_id);
                Ok(SchedulerUndo(SchedulerUndoInner::PendingId(0, old)))
            }
            SchedulerCorrupt::GroupSnapOwned => {
                // the invariant itself: a group holding a saved state has a waiting choice
                if self
                    .groups
                    .iter()
                    .any(|g| g.point.as_ref().is_some_and(|p| p.snap.is_some()) && g.waiting.is_empty())
                {
                    return Err("scheduler/group-snap-owned: a group already holds a saved state with no waiting choice".into());
                }
                let gi = self
                    .groups
                    .iter()
                    .position(|g| g.point.as_ref().is_some_and(|p| p.snap.is_some()) && !g.waiting.is_empty())
                    .ok_or("scheduler/group-snap-owned: no group holds a saved state with a waiting choice")?;
                let taken = std::mem::take(&mut self.groups[gi].waiting);
                Ok(SchedulerUndo(SchedulerUndoInner::GroupWaiting(gi, taken)))
            }
            SchedulerCorrupt::GroupSnapDueOwned => {
                // the invariant itself: a group owing a save has a waiting choice
                if self
                    .groups
                    .iter()
                    .any(|g| g.point.as_ref().is_some_and(|p| p.snap_due && p.snap.is_none()) && g.waiting.is_empty())
                {
                    return Err("scheduler/group-snap-due-owned: a group already owes a save with no waiting choice".into());
                }
                let gi = self
                    .groups
                    .iter()
                    .position(|g| {
                        g.point.as_ref().is_some_and(|p| p.snap_due && p.snap.is_none()) && !g.waiting.is_empty()
                    })
                    .ok_or("scheduler/group-snap-due-owned: no group owes a save it has not made with a waiting choice")?;
                let taken = std::mem::take(&mut self.groups[gi].waiting);
                Ok(SchedulerUndo(SchedulerUndoInner::GroupWaiting(gi, taken)))
            }
            SchedulerCorrupt::GroupNonEmpty => {
                // the invariant itself: every group has a waiting choice
                if self.groups.iter().any(|g| g.waiting.is_empty()) {
                    return Err("scheduler/group-non-empty: a group already has no waiting choice".into());
                }
                let gi = self
                    .groups
                    .iter()
                    .position(|g| g.point.is_none() && !g.waiting.is_empty())
                    .ok_or("scheduler/group-non-empty: no group without a fork point has a waiting choice")?;
                let taken = std::mem::take(&mut self.groups[gi].waiting);
                Ok(SchedulerUndo(SchedulerUndoInner::GroupWaiting(gi, taken)))
            }
            SchedulerCorrupt::GroupChildrenDistinct => {
                // the invariant itself: no choice is its own parent, queued, live
                // or in another group
                let mut seen: BTreeMap<u64, u64> = BTreeMap::new();
                for g in &self.groups {
                    for c in &g.waiting {
                        if c.id == g.parent || queued.contains(&c.id) || live.contains(&c.id) || seen.insert(c.id, g.parent).is_some()
                        {
                            return Err("scheduler/group-children-distinct: a choice is already its own parent, queued, live or in another group".into());
                        }
                    }
                }
                let gi = self
                    .groups
                    .iter()
                    .position(|g| !g.waiting.is_empty())
                    .ok_or("scheduler/group-children-distinct: no group has a waiting choice")?;
                let parent = self.groups[gi].parent;
                let old = self.groups[gi].waiting[0].id;
                self.groups[gi].waiting[0].id = parent;
                Ok(SchedulerUndo(SchedulerUndoInner::ChildId(gi, 0, old)))
            }
            SchedulerCorrupt::GroupRowsNotStolen => {
                // the invariant itself: a request holding one of a group's row
                // slots is its parent or one of its started choices
                for g in &self.groups {
                    let Some(p) = g.point.as_ref() else { continue };
                    for &s in &p.row_slots {
                        if let Some(l) = self.live.iter().find(|l| l.slot == s) {
                            if l.id != g.parent && !g.started.contains(&l.id) {
                                return Err(format!(
                                    "scheduler/group-rows-not-stolen: slot {s} already holds request {}, which request {} no longer lists as started",
                                    l.id, g.parent
                                ));
                            }
                        }
                    }
                }
                let mut found: Option<(usize, u64)> = None;
                'scan: for (gi, g) in self.groups.iter().enumerate() {
                    let Some(p) = g.point.as_ref() else { continue };
                    for &s in &p.row_slots {
                        if let Some(l) = self.live.iter().find(|l| l.slot == s) {
                            if l.id != g.parent && g.started.contains(&l.id) {
                                found = Some((gi, l.id));
                                break 'scan;
                            }
                        }
                    }
                }
                let Some((gi, id)) = found else {
                    return Err("scheduler/group-rows-not-stolen: no started choice holds one of its group's row slots".into());
                };
                let old = self.groups[gi].started.clone();
                self.groups[gi].started.retain(|&x| x != id);
                Ok(SchedulerUndo(SchedulerUndoInner::GroupStarted(gi, old)))
            }
            SchedulerCorrupt::PendingSyncOwned => {
                let slots = self.engine.state.slots;
                // the invariant itself: every owed head fill names a slot that
                // is live in it or was released by it
                for &(id, slot, _, _) in &self.pending_sync {
                    let live_ok = self.live.iter().any(|l| l.id == id && l.slot == slot);
                    let rel_ok = slot < slots && self.prefix.as_ref().is_some_and(|pc| pc.released_by(slot, id));
                    if !live_ok && !rel_ok {
                        return Err(format!(
                            "scheduler/pending-sync-owned: request {id} is already owed a head fill in slot {slot}, which neither holds it nor released it"
                        ));
                    }
                }
                // a request id that can never have been issued, in a slot that
                // never released it
                let pick = (0..slots).find(|&s| !self.prefix.as_ref().is_some_and(|pc| pc.released_by(s, u64::MAX)));
                let Some(slot) = pick else {
                    return Err("scheduler/pending-sync-owned: every slot was released by u64::MAX".into());
                };
                self.pending_sync.push((u64::MAX, slot, Vec::new(), 0));
                Ok(SchedulerUndo(SchedulerUndoInner::PendingSyncPop))
            }
            SchedulerCorrupt::KvBudget => {
                if self.engine.kv_budget().is_none() {
                    return Err("scheduler/kv-budget: the KV cache is not pooled".into());
                }
                if self.engine.kv_budget_shrunk() {
                    return Err("scheduler/kv-budget: kv_budget_shrunk is already set, so the check is off".into());
                }
                let reserved = self.kv_reserved();
                if reserved == 0 {
                    return Err("scheduler/kv-budget: nothing is reserved, so no budget is below mapped + reserved".into());
                }
                let used = self.engine.kv_used();
                // the invariant itself: the budget covers what is mapped plus reserved
                if !self.engine.kv_budget().is_some_and(|b| used.saturating_add(reserved) <= b) {
                    return Err(format!(
                        "scheduler/kv-budget: the budget {:?} is already below {used} mapped + {reserved} reserved",
                        self.engine.kv_budget()
                    ));
                }
                let old = self.engine.kv_budget.replace(used);
                Ok(SchedulerUndo(SchedulerUndoInner::Budget(old)))
            }
        }
    }

    /// Verification only: undo [`Scheduler::corrupt_for_test`], putting back
    /// the exact value it replaced.
    #[doc(hidden)]
    pub fn restore_for_test(&mut self, undo: SchedulerUndo) {
        match undo.0 {
            SchedulerUndoInner::InUse(s, v) => {
                if let Some(slot) = self.engine.state.in_use.get_mut(s) {
                    *slot = v;
                }
            }
            SchedulerUndoInner::LiveSlot { index, slot, in_use } => {
                if let Some(l) = self.live.get_mut(index) {
                    l.slot = slot;
                }
                if let Some(u) = self.engine.state.in_use.get_mut(slot) {
                    *u = in_use;
                }
            }
            SchedulerUndoInner::PendingId(i, v) => {
                if let Some(p) = self.pending.get_mut(i) {
                    p.id = v;
                }
            }
            SchedulerUndoInner::GroupWaiting(gi, w) => {
                if let Some(g) = self.groups.get_mut(gi) {
                    g.waiting = w;
                }
            }
            SchedulerUndoInner::ChildId(gi, k, v) => {
                if let Some(c) = self.groups.get_mut(gi).and_then(|g| g.waiting.get_mut(k)) {
                    c.id = v;
                }
            }
            SchedulerUndoInner::GroupStarted(gi, v) => {
                if let Some(g) = self.groups.get_mut(gi) {
                    g.started = v;
                }
            }
            SchedulerUndoInner::PendingSyncPop => {
                self.pending_sync.pop();
            }
            SchedulerUndoInner::Budget(v) => self.engine.kv_budget = v,
        }
    }

    /// Verification only: break one prefix-cache invariant (see
    /// [`crate::prefix::PrefixCorrupt`]) on this scheduler's prefix cache.
    #[doc(hidden)]
    pub fn prefix_corrupt_for_test(&mut self, c: crate::prefix::PrefixCorrupt) -> Result<crate::prefix::PrefixUndo, String> {
        let engine = &self.engine;
        match self.prefix.as_mut() {
            Some(pc) => pc.corrupt_for_test(engine, c),
            None => Err("no prefix cache is enabled".into()),
        }
    }

    /// Verification only: undo [`Scheduler::prefix_corrupt_for_test`].
    #[doc(hidden)]
    pub fn prefix_restore_for_test(&mut self, undo: crate::prefix::PrefixUndo) {
        if let Some(pc) = self.prefix.as_mut() {
            pc.restore_for_test(undo);
        }
    }

    /// Verification only: break one prefix-store invariant (see
    /// [`crate::prefixstore::StoreCorrupt`]) on this scheduler's prefix store.
    #[doc(hidden)]
    pub fn store_corrupt_for_test(&mut self, c: crate::prefixstore::StoreCorrupt) -> Result<crate::prefixstore::StoreUndo, String> {
        let engine = &self.engine;
        match self.prefix.as_mut() {
            Some(pc) => pc.store_corrupt_for_test(engine, c),
            None => Err("no prefix cache is enabled".into()),
        }
    }

    /// Verification only: undo [`Scheduler::store_corrupt_for_test`].
    #[doc(hidden)]
    pub fn store_restore_for_test(&mut self, undo: crate::prefixstore::StoreUndo) {
        if let Some(pc) = self.prefix.as_mut() {
            pc.store_restore_for_test(undo);
        }
    }
}

/// `TENYAK_SPEC_TRACE=1`: log every multi-sequence speculative step.
fn spec_trace() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("TENYAK_SPEC_TRACE").as_deref() == Ok("1"))
}

/// The first index of the largest value, ties going to the lowest index.
///
/// Deliberately the same rule the engine's own `greedy` uses, so a request that
/// asks for greedy sampling through hooks and one that does not get the same
/// tokens.
fn greedy_row(row: &[f32]) -> u32 {
    crate::pick::argmax(row)
}

/// The `(start, length)` of each contiguous run of one placeholder id (an image,
/// or one frame pair of a video), in prompt order.  One run per image; the
/// engine rejects a call whose placeholder count does not match the images'
/// merged token count, so a mismatch surfaces as an error rather than as a
/// silent mis-splice.
fn placeholder_runs(
    tokens: &[u32],
    images: &[ImageInput],
    placeholder_ids: &[Option<u64>],
) -> VecDeque<(usize, usize)> {
    let mut runs = VecDeque::new();
    if images.is_empty() {
        return runs;
    }
    let is_ph = |t: u32| placeholder_ids.contains(&Some(t as u64));
    let mut start: Option<usize> = None;
    for (i, &t) in tokens.iter().enumerate() {
        if let Some(s) = start {
            if t == tokens[s] {
                continue;
            }
            runs.push_back((s, i - s));
            start = None;
        }
        if is_ph(t) {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        runs.push_back((s, tokens.len() - s));
    }
    runs
}

/// Grow or shrink a chunk so that it does not split a placeholder run.
///
/// `off` is how much of the prompt has been consumed, `want` the chunk the
/// planner would like and `limit` the rows it may use.  Returns 0 when the next
/// run cannot fit in what is left, in which case the sequence waits a step.
fn adjust_for_runs(
    runs: &VecDeque<(usize, usize)>,
    off: usize,
    want: usize,
    limit: usize,
) -> usize {
    if runs.is_empty() {
        return want;
    }
    let end = off + want;
    for &(s, l) in runs.iter() {
        if s >= end {
            break;
        }
        if s + l <= off {
            continue; // already consumed; cannot happen, but be explicit
        }
        if s >= off {
            // The run starts inside this chunk: take all of it, or stop before it.
            let whole = s + l - off;
            return if whole <= limit { whole } else { s - off };
        }
        // The run started before this chunk, which the planner never does.
        let need = s + l - off;
        return need.min(limit);
    }
    want
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> ImageInput {
        ImageInput {
            pixel_values: Vec::new(),
            grid: [1, 2, 2],
        }
    }

    #[test]
    fn placeholder_runs_are_contiguous_and_ordered() {
        // no images: nothing to plan around
        let img = [Some(2), None];
        assert!(placeholder_runs(&[1, 2, 3], &[], &img).is_empty());
        // one run in the middle
        let r = placeholder_runs(&[1, 2, 2, 2, 3], &[image()], &img);
        assert_eq!(r, VecDeque::from([(1, 3)]));
        // two runs, in prompt order
        let r = placeholder_runs(&[2, 9, 2, 2, 9], &[image(), image()], &img);
        assert_eq!(r, VecDeque::from([(0, 1), (2, 2)]));
        // a run at the very end
        let r = placeholder_runs(&[9, 2, 2], &[image()], &img);
        assert_eq!(r, VecDeque::from([(1, 2)]));
        // no image token id: nothing to plan around
        assert!(placeholder_runs(&[1, 2, 3], &[image()], &[None, None]).is_empty());
        // image (2) and video (5) runs; a change of id ends a run even when
        // the two touch, and video frame pairs separated by text are separate
        let both = [Some(2), Some(5)];
        let r = placeholder_runs(&[2, 2, 5, 5, 9, 5, 5, 1], &[image(), image(), image()], &both);
        assert_eq!(r, VecDeque::from([(0, 2), (2, 2), (5, 2)]));
    }

    #[test]
    fn a_chunk_never_splits_a_placeholder_run() {
        // no runs: the chunk is whatever was asked for
        assert_eq!(adjust_for_runs(&VecDeque::new(), 0, 8, 16), 8);
        // the run fits: the chunk grows to swallow it whole
        let runs = VecDeque::from([(4, 6)]);
        assert_eq!(adjust_for_runs(&runs, 0, 8, 16), 10);
        // the run does not fit in the budget: stop before it
        let runs = VecDeque::from([(4, 6)]);
        assert_eq!(adjust_for_runs(&runs, 0, 8, 8), 4);
        // ... and if it starts at the offset, the sequence waits a step
        let runs = VecDeque::from([(0, 6)]);
        assert_eq!(adjust_for_runs(&runs, 0, 8, 4), 0);
        // the run is beyond the chunk: the chunk is unchanged
        let runs = VecDeque::from([(20, 4)]);
        assert_eq!(adjust_for_runs(&runs, 0, 8, 16), 8);
        // already consumed runs are skipped
        let runs = VecDeque::from([(0, 2), (6, 3)]);
        assert_eq!(adjust_for_runs(&runs, 4, 4, 16), 5);
    }

    #[test]
    fn the_planner_spends_rows_best_first_within_the_cap() {
        // no drafts: every sequence verifies its own token only
        assert_eq!(plan_rows(&[vec![], vec![]], 16), vec![0, 0]);
        // certain drafts fill the cap, best chains first
        let ks = plan_rows(&[vec![1.0; 7], vec![1.0; 7], vec![0.99; 7], vec![0.98; 7]], 16);
        assert_eq!(ks.iter().sum::<usize>() + 4, 16);
        // an unlikely draft is not worth a row
        assert_eq!(plan_rows(&[vec![0.02], vec![0.01]], 16), vec![0, 0]);
        // a chain is taken in order, and the likelier stream gets more of it
        let ks = plan_rows(&[vec![0.95, 0.9, 0.85, 0.2], vec![0.6, 0.3, 0.1]], 16);
        assert!(ks[0] >= 3 && ks[0] <= 4 && ks[1] <= 2, "{ks:?}");
        // the cap is honoured even when every row would pay
        assert_eq!(plan_rows(&vec![vec![1.0; 7]; 4], 8).iter().sum::<usize>(), 4);
    }

    #[test]
    fn greedy_row_matches_the_engines_own_rule() {
        // ties go to the lowest index, NaN is ignored
        assert_eq!(greedy_row(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(greedy_row(&[f32::NAN, 0.5]), 1);
        assert_eq!(greedy_row(&[f32::NEG_INFINITY; 3]), 0);
    }
}
