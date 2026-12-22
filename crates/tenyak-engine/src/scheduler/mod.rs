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
//! With a pooled KV cache ([`crate::EngineOptions::kv_pool`], `--kv-cache-gb`) the slots' KV pages come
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
//! * **Floor and live guard.**  `--kv-slot-floor N` (#136) keeps at least
//!   `kv_fresh(N)` bytes per slot inside the budget: admission reserves the
//!   other slots' floors, idle slots below their floor cannot be evicted for
//!   budget growth, and an `n > 1` fork credits the destination's unfilled floor
//!   while protecting source and destination.  Pooled growth also reads
//!   `MemAvailable` once per step (#185): under 8 GiB it releases idle
//!   pages, under 1 GiB it refuses (preempt or end with `Length`) before
//!   mapping, map-ahead maps only above 8 GiB, and admission/forks wait for
//!   memory to recover (the worker backs off 50 ms on its command channel).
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

mod fork;
mod invariants;
mod kv_manager;
mod lookup;
mod spec;
mod vision_plan;

pub use fork::{ForkFault, ForkInfo};
#[doc(hidden)]
pub use invariants::{SchedulerCorrupt, SchedulerUndo};
pub use kv_manager::KvCounts;
pub use lookup::LookupCfg;
pub use spec::{SPEC_MAX_K, SPEC_MAX_ROWS, SpecCounts, lookup_supported};

use std::collections::VecDeque;

use crate::forward::Engine;
use crate::runner::ImageInput;
use crate::kvfloor::{self, KvFloor};
use crate::prefix::{Admission, CachePoint, Owed, PrefixCache, PrefixConfig};

use fork::ForkGroup;
use spec::{spec_multi_fits, spec_multi_on, spec_multi_rows};
pub(crate) use spec::plan_rows;
#[cfg(test)]
pub(crate) use spec::lookup_rows;
use vision_plan::{adjust_for_runs, placeholder_runs, MistralRows};

pub(super) struct Live {
    pub(super) id: u64,
    pub(super) slot: usize,
    /// The prompt token buffer: the tokens not yet fed are `remaining[remaining_off..]`.
    pub(super) remaining: Vec<u32>,
    /// The read cursor into `remaining`: how many of its tokens have been fed.
    pub(super) remaining_off: usize,
    /// Tokens generated so far, including the first one sampled from the prompt.
    pub(super) generated: Vec<u32>,
    pub(super) max_new_tokens: usize,
    /// Set once the sequence has produced its last token.
    pub(super) finished: bool,
    /// Why it finished, once it has.
    pub(super) finish: Option<FinishReason>,
    /// Per-request sampling and observation, when the caller supplied any.
    pub(super) hooks: Option<Box<dyn RequestHooks>>,
    /// Images whose placeholder rows have not been fed yet, in prompt order.
    pub(super) images: VecDeque<ImageInput>,
    /// `(start offset in the prompt, length)` of the placeholder run of each
    /// pending image, in the same order.
    pub(super) runs: VecDeque<(usize, usize)>,
    pub(super) prompt_len: usize,
    /// Whether the MTP head has seen every row of this sequence, so a
    /// speculative step may draft from it.  The head is filled after every
    /// call (before the next forward overwrites the trunk's hidden states),
    /// image rows included.
    pub(super) head_synced: bool,
    /// Running share of this sequence's tokens (prompt and output) whose id
    /// is at or past `DRAFT_PREFIX`; see [`Scheduler::draft_cols`].
    pub(super) hi_share: f32,
    /// Admitted through the prefix cache: `fed` is kept and the slot is
    /// handed back to the cache when the request ends.
    pub(super) via_cache: bool,
    /// Every token fed to the trunk for this sequence, from position 0
    /// (only with `via_cache`).
    pub(super) fed: Vec<u32>,
    /// Prompt positions where a prefill call must end, and the cache point
    /// to snapshot there (`None`: a forced split, see
    /// [`Scheduler::submit_split`]).  Sorted.
    pub(super) cuts: Vec<(usize, Option<CachePoint>)>,
    /// Ends of the prefill calls of this sequence's history: the calls that
    /// built the state it resumed, then its own (with
    /// `PrefixCache::set_record`).
    pub(super) calls: Vec<usize>,
    /// The hooks want the logits of the prompt rows.
    pub(super) prompt_logits: bool,
    /// Prompt tokens reused from the prefix cache at admission.
    pub(super) cached: usize,
    /// Pooled KV cache only (else empty): the prompt as submitted and its
    /// message boundaries, to queue the request again if it is preempted.
    pub(super) prompt: Vec<u32>,
    pub(super) cache_points: Vec<usize>,
    /// The prompt carried images: never preempted (their embeddings are
    /// not kept).
    pub(super) has_images: bool,
    /// Admitted again after a preemption: the prompt was the original one
    /// plus the tokens generated before it but the last, which is the next
    /// input, so the prompt's end is not sampled.
    pub(super) resumed: bool,
    /// Prompt-lookup history and statistics (see `lookup.rs`); `None` when
    /// lookup is off.
    pub(super) lookup: Option<Box<lookup::Lookup>>,
}

impl Live {
    /// The prompt tokens not yet fed to the model.
    pub(super) fn rest(&self) -> &[u32] {
        &self.remaining[self.remaining_off..]
    }

    pub(super) fn is_prefilling(&self) -> bool {
        !self.rest().is_empty()
    }

    /// Choose this sequence's next token from `row`, record it, and finish
    /// the sequence if it ends here.  Returns the token and whether the
    /// sequence is now finished.
    pub(super) fn commit(
        &mut self,
        row: &mut [f32],
        eos: u32,
        policy: &crate::DraftVocabPolicy,
    ) -> (u32, bool) {
        let tok = match self.hooks.as_mut() {
            Some(h) => h.sample(row),
            None => greedy_row(row),
        };
        self.generated.push(tok);
        self.note_tokens(&[tok], policy);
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
    /// Set when the step ran nothing because an admission or a fork waited
    /// on live KV room (the worker backs off 50 ms instead of spinning).
    pub kv_waiting: bool,
}

pub(super) struct Pending {
    pub(super) id: u64,
    pub(super) tokens: Vec<u32>,
    pub(super) max_new_tokens: usize,
    pub(super) images: Vec<ImageInput>,
    /// `(start offset in the prompt, length)` of each image's placeholder run.
    pub(super) runs: VecDeque<(usize, usize)>,
    pub(super) hooks: Option<Box<dyn RequestHooks>>,
    /// Forced ends of prefill calls; non-empty only from `submit_split`,
    /// which also keeps the request from resuming from the prefix cache.
    pub(super) splits: Vec<usize>,
    pub(super) cold: bool,
    /// Message boundaries from the chat encoder (see
    /// [`Scheduler::submit_with`]).
    pub(super) cache_points: Vec<usize>,
    /// Already counted as waiting for a running prefill.
    pub(super) waited: bool,
    /// The hooks want prompt logits: no prefix-cache hit.
    pub(super) prompt_logits: bool,
    /// A preempted request queued again: the tokens it had generated
    /// (`tokens` is its prompt plus all of them but the last).
    pub(super) resume: Option<Vec<u32>>,
}

pub struct Scheduler {
    /// The prefix cache, when enabled ([`Scheduler::enable_prefix_cache`]).
    /// Declared BEFORE `engine` so `PrefixCache` (and its `DiskTier` writer
    /// thread) flushes and joins before `Engine` frees device buffers/stream.
    pub(super) prefix: Option<PrefixCache>,
    pub(super) engine: Engine,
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
    pub(super) pending: VecDeque<Pending>,
    pub(super) live: Vec<Live>,
    /// Generated tokens of every request that has finished, in completion order.
    pub(super) finished: Vec<(u64, Vec<u32>)>,
    pub(super) next_id: u64,
    /// When set, a step still plans and runs its batch but does not sample: a
    /// sequence is finished as soon as its prompt is consumed.  This exercises
    /// the whole admission / chunking / batching path on a model that is stopped
    /// early (`TENYAK_CHECK=max-layers`) and therefore produces no logits.
    dry_run: bool,
    /// Draft length of a speculative step (0 = off).  See [`Scheduler::step`].
    pub(super) spec_k: usize,
    /// The single-stream drafter plans its own depth per step (NemoChonk MTP
    /// until an explicit draft length is set).
    pub(super) spec_planned: bool,
    /// Speculative steps run and drafts accepted, for reporting.
    pub(super) spec_steps: u64,
    pub(super) spec_accepted: u64,
    /// A head fill owed by the last call: `(request id, slot, the call's
    /// tokens, the token after them)`.  It runs at the start of the next step
    /// — the hidden states it reads stay in the engine's workspace until the
    /// next forward — so a prompt's fill (~90 ms at 8k) is not part of its
    /// time to first token.
    pub(super) pending_sync: Vec<(u64, usize, Vec<u32>, u32)>,
    /// Draft rows verified by multi-sequence steps, for reporting.
    pub(super) spec_rows: u64,
    /// Per-sequence draft totals (see [`SpecCounts`]).
    pub(super) spec_counts: SpecCounts,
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
    pub(super) fork_fault: ForkFault,
    /// Verification: see [`Scheduler::set_fork_copy`].
    pub(super) fork_copy: bool,
    /// Forks, kept for checks ([`Scheduler::set_fork_record`]).
    pub(super) fork_log: Option<Vec<ForkInfo>>,
    /// Decode-only steps run between steps that carry prefill rows, while
    /// both kinds of sequence are live (`TENYAK_DECODE_STEPS`; 0: off), and
    /// how many have run since the last prefill step.
    decode_steps: usize,
    decode_streak: usize,
    /// The pooled KV cache: what made room (see [`KvCounts`]).
    pub(super) kv_counts: KvCounts,
    /// The per-slot KV floor (`--kv-slot-floor`, issue #136), when set.
    pub(super) kv_floor: Option<KvFloor>,
    /// An admission or fork waited on live room in the current step (#185).
    pub(super) live_wait: bool,
    /// Prompt-lookup drafting (see [`LookupCfg`], [`Scheduler::set_lookup`]).
    pub(super) lookup_cfg: LookupCfg,
}

/// Decode-only steps between steps that carry prefill rows, while both kinds
/// of sequence are live: `TENYAK_DECODE_STEPS` (default 2, 0 turns it off).
/// A step with prefill rows costs ~0.3-0.4 s whatever it verifies (it reads
/// every expert), a step of decoders alone ~0.06-0.13 s for ~2 tokens each.
/// Raise it (with `--prefill-chunk`) to favour decode over time to first
/// token; see `docs/bench/qwen4-35b-a3b.md`.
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
        let max_tokens = engine.max_tokens();
        let slots = engine.slots();
        let logits_rows = engine.logits_rows();
        let arch = engine.arch();
        // the pooled KV cache: a slot maps ahead only within what admission
        // reserved for it (see `kv_grow`)
        for s in 0..slots {
            engine.set_kv_ahead(s, 0);
        }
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
        if logits_rows < slots {
            return Err(format!(
                "engine keeps {logits_rows} logits rows but there are {slots} slots"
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
            spec_planned: false,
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
            kv_floor: None,
            live_wait: false,
            lookup_cfg: LookupCfg::from_env(arch),
        })
        .and_then(|mut sc| {
            let k = sc.engine.spec_k();
            let planned = sc.engine.spec_k_explicit().is_none()
                && sc.engine.drafter_caps().planned_single;
            sc.try_set_speculative(k)?;
            sc.spec_planned = planned;
            Ok(sc)
        })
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
        let eff = self.engine.prepare_prefix_config(&cfg)?;
        self.prefix = Some(PrefixCache::new_prepared(&self.engine, eff)?);
        self.engine.set_spec_settle(true);
        Ok(())
    }
    /// Set the per-slot KV floor (`--kv-slot-floor N`, issue #136).  Must be
    /// called before any request is submitted, on a pooled KV cache; refuses
    /// `N == 0`, `N >= max_len` and a budget below `slots * kv_fresh(N)`.
    pub fn set_kv_floor(&mut self, rows: usize) -> Result<(), String> {
        if self.engine.kv_budget().is_none() {
            return Err("--kv-slot-floor needs a pooled KV cache (--kv-cache-gb)".into());
        }
        if self.next_id != 0 || !self.is_idle() {
            return Err("set --kv-slot-floor before submitting any request".into());
        }
        let slots = self.engine.slots();
        let max_len = self.engine.max_len();
        let slot_bytes = self.engine.kv_fresh(rows);
        let floor = KvFloor { rows, slot_bytes };
        let budget = self.engine.kv_budget().unwrap_or(0);
        kvfloor::validate(budget, slots, floor, max_len)?;
        self.kv_floor = Some(floor);
        Ok(())
    }

    /// The configured per-slot KV floor rows, if any.
    pub fn kv_floor(&self) -> Option<usize> {
        self.kv_floor.map(|f| f.rows)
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
            if !self.engine.has_vision() {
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
            let mistral = self.engine.mistral_rows_layout().map(|(img, brk, end, merge)| {
                MistralRows {
                    image_token: img,
                    break_token: brk,
                    end_token: end,
                    merge,
                }
            });
            if let Some(layout) = mistral {
                if layout.image_token as u64 != image_token {
                    return Err(format!(
                        "the request's image_token_id {image_token} does not match the model's {}",
                        layout.image_token
                    ));
                }
            }
            runs = placeholder_runs(&tokens, &images, &ids, mistral);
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
            let limit = if let Some(floor) = self.kv_floor {
                let slots = self.engine.slots();
                budget.saturating_sub(slots.saturating_sub(1).saturating_mul(floor.slot_bytes))
            } else {
                budget
            };
            if need > limit {
                return Err(format!(
                    "a prompt of {} tokens needs {:.1} MiB of KV cache; the {} is {:.1} MiB ({})",
                    tokens.len(),
                    need as f64 / 1048576.0,
                    if self.kv_floor.is_some() { "per-slot cap" } else { "whole budget" },
                    limit as f64 / 1048576.0,
                    if self.kv_floor.is_some() { "--kv-slot-floor" } else { "--kv-cache-gb" },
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

    /// How many requests (choices) hold a slot (prefilling or decoding).
    pub fn running(&self) -> usize {
        self.live.len()
    }

    /// Run one batched step.  Returns an empty report when there is nothing to
    /// do (no queued or live sequences).
    pub fn step(&mut self) -> Result<StepReport, String> {
        self.live_wait = false;
        let mut r = self.step_inner();
        if let Ok(report) = &mut r {
            if report.rows == 0 && self.live_wait {
                report.kv_waiting = true;
            }
        }
        self.live_wait = false;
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
        if self.engine.kv_budget().is_some() && !self.is_idle() {
            self.engine.refresh_kv_live();
        }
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
            self.kv_grow_unified(self.kv_floor)?;
        }

        // ---- admit: fill free slots from the queue ----------------------
        // A request whose prompt shares a cache point that a running prefill
        // is about to reach waits for it (and then copies the state) rather
        // than prefilling the same tokens alongside it.
        self.admit_queued(&mut report)?;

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
            && spec_multi_fits(self.live.len(), spec_multi_rows().min(self.engine.logits_rows()))
            && spec_multi_on()
            && (self.pending.is_empty() || self.live.len() == self.engine.slots())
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
                        spec_multi_on()
                            && spec_multi_fits(
                                idx.len(),
                                spec_multi_rows().min(self.engine.logits_rows()),
                            )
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
            let off = seq.prompt_len - seq.rest().len();
            // A prompt that still carries placeholder rows is not chunked below
            // the size of its largest run, so that no image is ever split
            // across two calls.
            let want = if seq.runs.is_empty() {
                seq.rest().len().min(chunk_cap).min(budget)
            } else {
                seq.rest().len().min(budget)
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
            // the prompt cursor: the chunk is a slice of `remaining`, and the
            // cursor only truncates the buffer once the whole prompt is fed
            debug_assert!(take <= seq.rest().len());
            let start = seq.remaining_off;
            seq.remaining_off += take;
            let chunk = &seq.remaining[start..start + take];
            if seq.via_cache {
                seq.fed.extend_from_slice(chunk);
                if self.prefix.as_ref().is_some_and(|p| p.recording()) {
                    seq.calls.push(off + take);
                }
            }
            // Sample only once the whole prompt has been consumed, and only if
            // the request asked for any tokens at all (and was not preempted:
            // its next input is then the last token it generated).
            let last = seq.rest().is_empty() && seq.max_new_tokens > 0 && !seq.resumed;
            if chunk_images.is_empty() {
                text_tokens.extend_from_slice(chunk);
                text_slots.extend(std::iter::repeat_n(seq.slot, take));
                text_plan.push((i, take, last));
            } else {
                img_tokens.extend_from_slice(chunk);
                img_slots.extend(std::iter::repeat_n(seq.slot, take));
                img_images.extend(chunk_images);
                img_plan.push((i, take, last));
            }
            if seq.remaining_off == seq.remaining.len() {
                seq.remaining.clear();
                seq.remaining_off = 0;
            }
            budget -= take;
        }

        if text_plan.is_empty() && img_plan.is_empty() {
            // everything live is finished but not yet reaped
            self.reap(&mut report);
            return Ok(report);
        }

        let calls = [(&text_tokens, &text_plan), (&img_tokens, &img_plan)];
        self.prefetch_next_calls(calls, chunk_cap);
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

    fn admit_queued(&mut self, report: &mut StepReport) -> Result<(), String> {
        let mut next = 0usize;
        let slots = self.engine.slots();
        let max_len = self.engine.max_len();
        while self.live.len() < slots && next < self.pending.len() {
            if next < 4 * slots && self.should_wait(next) {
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
            let mut pick = next;
            if let Some(floor) = self.kv_floor {
                // A3: when the head is blocked on shared room under a floor,
                // the first later request in the 4*slots window whose delta is
                // zero may start; the head keeps its place.
                if next == 0 && self.pending.len() > 1 {
                    let eligible = {
                        let head = &self.pending[0];
                        !head.tokens.is_empty() && head.tokens.len() < max_len
                    };
                    if eligible {
                        let budget = self.engine.kv_budget().unwrap_or(0);
                        let cap = budget.saturating_sub(slots.saturating_sub(1).saturating_mul(floor.slot_bytes));
                        let head = &self.pending[0];
                        let need = self.engine.kv_fresh(head.tokens.len() + SPEC_MAX_K + 1).min(cap);
                        let protect = match self.prefix.as_ref() {
                            Some(pc) if !self.dry_run && !head.cold => pc.sources(&self.engine, &head.tokens),
                            _ => Vec::new(),
                        };
                        if !self.kv_admit_fits(floor, need, &protect) && !self.kv_admit_fits(floor, need, &[]) {
                            let limit = (4 * slots).min(self.pending.len());
                            let mut deltas = vec![1i128; limit];
                            for j in 1..limit {
                                let pj = &self.pending[j];
                                if pj.tokens.is_empty() || pj.tokens.len() >= max_len {
                                    continue;
                                }
                                let nj = self.engine.kv_fresh(pj.tokens.len() + SPEC_MAX_K + 1).min(cap);
                                if nj <= floor.slot_bytes && !self.should_wait(j) {
                                    deltas[j] = 0;
                                }
                            }
                            let (held, pre, in_use, idle) = self.kv_pool_components();
                            let view = self.kv_view(Some(floor), &held, &pre, &in_use, &idle, 0);
                            if let Some(j) = kvfloor::bypass(&view, &deltas) {
                                pick = j;
                            }
                        }
                    }
                }
            }
            let Some(p) = self.pending.remove(pick) else {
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
            if p.tokens.len() >= max_len {
                return Err(format!(
                    "request {}: prompt of {} tokens does not leave room in max_len {max_len}",
                    p.id,
                    p.tokens.len(),
                ));
            }
            // The pooled KV cache: admit only a prompt that fits with its
            // first decode step (otherwise a resumed request would be admitted
            // only to be preempted again at its next step), making room from
            // idle slots' cached state (the slots this prompt could resume
            // from last); otherwise it waits at the head of the queue.
            if let Some(budget) = self.engine.kv_budget() {
                if let Some(floor) = self.kv_floor {
                    let cap = budget.saturating_sub(slots.saturating_sub(1).saturating_mul(floor.slot_bytes));
                    if self.engine.kv_fresh(p.tokens.len()) > cap {
                        self.kv_unfit_pending(p, report);
                        continue;
                    }
                    let need = self.engine.kv_fresh(p.tokens.len() + SPEC_MAX_K + 1).min(cap);
                    let protect = match self.prefix.as_ref() {
                        Some(pc) if !self.dry_run && !p.cold => pc.sources(&self.engine, &p.tokens),
                        _ => Vec::new(),
                    };
                    if !self.kv_admit_room(floor, need, &protect)? && !self.kv_admit_room(floor, need, &[])? {
                        self.pending.insert(pick, p);
                        break;
                    }
                } else {
                    if self.engine.kv_fresh(p.tokens.len()) > budget {
                        // a preempted request that has outgrown the whole budget
                        self.kv_unfit_pending(p, report);
                        continue;
                    }
                    let need = self.engine.kv_fresh(p.tokens.len() + SPEC_MAX_K + 1).min(budget);
                    let protect = match self.prefix.as_ref() {
                        Some(pc) if !self.dry_run && !p.cold => pc.sources(&self.engine, &p.tokens),
                        _ => Vec::new(),
                    };
                    if !self.kv_room(need, &protect)? && !self.kv_room(need, &[])? {
                        self.pending.insert(pick, p);
                        break;
                    }
                }
            }
            let mut head_synced = self.spec_k > 0 && self.needs_head_sync();
            let mut tokens = p.tokens;
            // the whole prompt, before a prefix-cache hit takes its head off
            let lookup = self.new_lookup(&tokens, p.resume.as_ref().map_or(0, |g| g.len().saturating_sub(1)));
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
                    // a placeholder in the prompt ends every match (`resume_limit`),
                    // so nothing past it can be hit: no reply snapshot is owed
                    // (a text-only prompt can hold a literal `<|image_pad|>` id)
                    if first_image < tokens.len() {
                        pc.reply_stop(a.slot);
                    }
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
                remaining_off: 0,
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
                lookup,
            });
            let policy = self.engine.draft_vocab_policy();
            if let Some(l) = self.live.last_mut() {
                if cached > 0 {
                    let prompt = std::mem::take(&mut l.fed);
                    l.note_tokens(&prompt, &policy);
                    l.fed = prompt;
                }
                let prompt = std::mem::take(&mut l.remaining);
                l.note_tokens(&prompt, &policy);
                l.remaining = prompt;
            }
        }
        Ok(())
    }

    /// Before the forwards of `calls` (each: the tokens and the plan), queue
    /// readahead for the n-gram rows of every prompt's *following* chunk, so
    /// a table that is not in the page cache is read while the GPU works on
    /// this one.  A prompt's first chunk gets nothing.
    fn prefetch_next_calls(&self, calls: [(&Vec<u32>, &Vec<(usize, usize, bool)>); 2], chunk_cap: usize) {
        let mut items: Vec<(usize, &[u32], &[u32])> = Vec::new();
        for (tokens, plan) in calls {
            let mut off = 0usize;
            for &(i, rows, _) in plan {
                let fed = &tokens[off..off + rows];
                off += rows;
                let seq = &self.live[i];
                if seq.rest().is_empty() {
                    continue;
                }
                // the next chunk: up to the cap, ending at the next cut
                let done = seq.prompt_len - seq.rest().len();
                let mut next = seq.rest().len().min(chunk_cap);
                if let Some(&(c, _)) = seq.cuts.iter().find(|(c, _)| *c > done) {
                    next = next.min(c - done);
                }
                if next > 0 {
                    items.push((seq.slot, fed, &seq.rest()[..next]));
                }
            }
        }
        if !items.is_empty() {
            self.engine.prefetch_ngram_ahead(&items);
        }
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
            let done = l.prompt_len - l.rest().len();
            for &(c, kind) in &l.cuts {
                if kind.is_none() || c <= done || c > limit || c <= deepest {
                    continue;
                }
                // the prompts agree up to c (l was fed `fed`, the rest is `rest()`)
                let fed = l.fed.len().min(done);
                if p.tokens[..fed] == l.fed[..fed] && p.tokens[fed..c] == l.rest()[..c - fed] {
                    deepest = c;
                }
            }
        }
        deepest > 0 && deepest > pc.peek(&self.engine, &p.tokens)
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
        // A parent that still owes fork choices may hand this row to a child
        // with sampling hooks, so keep full logits for it.
        let fork_due: Vec<u64> = self.groups.iter().filter(|g| g.point.is_none()).map(|g| g.parent).collect();
        let greedy = !self.dry_run
            && plan.iter().all(|&(i, _, _)| {
                let seq = &self.live[i];
                seq.hooks.is_none() && !seq.prompt_logits && !fork_due.contains(&seq.id)
            });
        let fwd = self.engine.with_greedy_screen(greedy, |e| {
            e.forward_batch_with_images(tokens, slots, images)
        });
        let mut logits = fwd?;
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
                if self.live[i].rest().is_empty() {
                    self.live[i].finished = true;
                    self.live[i].finish = Some(FinishReason::DryRun);
                }
            }
            return Ok(());
        }
        if logits.is_empty() {
            return Err(
                "forward produced no logits; the model was stopped early (TENYAK_CHECK=max-layers)? \
                 use set_dry_run(true) to exercise the scheduler without sampling"
                    .into(),
            );
        }

        let vocab = self.engine.unpadded_vocab_size();
        let eos = self.engine.eos();
        let policy = self.engine.draft_vocab_policy();
        // Prompt logits for the requests that want them: every row of this
        // call that predicts a prompt token, before anything else runs.
        let mut off = 0usize;
        for &(i, rows, _) in plan {
            let seq = &mut self.live[i];
            if let Some(h) = seq.hooks.as_mut().filter(|_| seq.prompt_logits) {
                let start = self.engine.seq_len(seq.slot) - rows;
                let end = (start + rows).min(seq.prompt_len.saturating_sub(1));
                let mut p = start;
                while p < end {
                    let n = (end - p).min(crate::runner::EXTRA_LOGITS_ROWS);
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
                if seq.rest().is_empty() && seq.max_new_tokens == 0 {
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
            let (tok, _) = seq.commit(row, eos, &policy);
            report.emitted.push((seq.id, tok));
        }
        for (i, off, rows) in sync_after {
            let seq = &mut self.live[i];
            // A finished sequence's head is synced too when its slot goes
            // back to the prefix cache: its live end may be resumed.
            if !seq.finished || seq.via_cache {
                // the token after this call's rows: the next prompt token, or
                // the one just sampled
                let next = match seq.rest().first() {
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
                let pos = self.engine.seq_len(seq.slot);
                if let Some(&(_, Some(kind))) = seq.cuts.iter().find(|c| c.0 == pos) {
                    let head_next = if seq.head_synced {
                        seq.rest().first().or(seq.generated.last()).copied()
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
            if let Err(e) = self.engine.drafter_sync_multi(&items) {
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
            // A decoding slot's live end, every `reply_every` committed tokens,
            // so a next turn that arrives while this reply is still generating
            // resumes near its end.  Here every decoding sequence is between
            // forwards, with its drafter state settled: a step's rows past
            // the committed length are rolled back, and the head fill the last
            // call owed has just run.  So a sequence whose cache length is
            // its committed one is at a boundary a finished request's live
            // end would be at, with the same bits.
            for seq in self.live.iter().filter(|s| s.via_cache && !s.finished && !s.is_prefilling() && !s.has_images && !s.generated.is_empty()) {
                let pos = self.engine.seq_len(seq.slot);
                if pos != seq.fed.len() {
                    continue;
                }
                let Some(from) = pc.reply_due(seq.slot, seq.id, pos, seq.prompt_len) else { continue };
                // a placeholder ends every match (`resume_limit`): nothing
                // past one can be hit, so no snapshot is owed past one
                if seq.fed[from.min(pos)..pos].iter().any(|&t| self.engine.is_vision_placeholder(t)) {
                    pc.reply_stop(seq.slot);
                    continue;
                }
                let head_next = if seq.head_synced { seq.generated.last().copied() } else { None };
                let calls = if pc.recording() { seq.calls.clone() } else { Vec::new() };
                pc.owe(Owed { slot: seq.slot, id: seq.id, pos, kind: CachePoint::Reply, head_next, tokens: seq.fed.clone(), calls, also: Vec::new() });
            }
            pc.take_owed(&self.engine);
        }
        if !self.groups.is_empty() {
            self.save_fork_points();
        }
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
                            seq.rest().first().or(seq.generated.last()).copied()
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
}

/// The first index of the largest value, ties going to the lowest index.
///
/// Deliberately the same rule the engine's own `greedy` uses, so a request that
/// asks for greedy sampling through hooks and one that does not get the same
/// tokens.
fn greedy_row(row: &[f32]) -> u32 {
    crate::pick::argmax(row)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_row_matches_the_engines_own_rule() {
        // ties go to the lowest index, NaN is ignored
        assert_eq!(greedy_row(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(greedy_row(&[f32::NAN, 0.5]), 1);
        assert_eq!(greedy_row(&[f32::NEG_INFINITY; 3]), 0);
    }
}
