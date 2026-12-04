//! Continuous batching over the engine's slots.
//!
//! One [`Scheduler::step`] is one `forward_batch` call that mixes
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

use std::collections::VecDeque;

use crate::forward::Engine;

#[derive(Debug)]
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
}

impl Live {
    fn is_prefilling(&self) -> bool {
        !self.remaining.is_empty()
    }
}

/// What one [`Scheduler::step`] did.
#[derive(Debug, Default)]
pub struct StepReport {
    /// Rows in the batched call (prefill rows + decode rows).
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

pub struct Scheduler {
    engine: Engine,
    /// Maximum rows one step may feed.  Must not exceed the engine's
    /// `max_tokens`, and must leave room for one row per live slot.
    row_budget: usize,
    /// Longest prefill chunk a single sequence may contribute to one step.
    prefill_chunk: usize,
    pending: VecDeque<(u64, Vec<u32>, usize)>,
    live: Vec<Live>,
    /// Generated tokens of every request that has finished, in completion order.
    finished: Vec<(u64, Vec<u32>)>,
    next_id: u64,
    /// When set, a step still plans and runs its batch but does not sample: a
    /// sequence is finished as soon as its prompt is consumed.  This exercises
    /// the whole admission / chunking / batching path on a model that is stopped
    /// early (`TENYAK_MAX_LAYERS`) and therefore produces no logits.
    dry_run: bool,
}

impl Scheduler {
    /// `row_budget` is how many rows one step may use; `prefill_chunk` caps how
    /// much of a single prompt is consumed per step.
    pub fn new(engine: Engine, row_budget: usize, prefill_chunk: usize) -> Result<Self, String> {
        let max_tokens = engine.ws.max_tokens;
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
        })
    }

    /// Plan and run batches without sampling; see [`Scheduler::dry_run`].
    pub fn set_dry_run(&mut self, on: bool) {
        self.dry_run = on;
    }
    pub fn dry_run(&self) -> bool {
        self.dry_run
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }
    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    /// Queue a prompt.  Returns the request id.
    pub fn submit(&mut self, tokens: Vec<u32>, max_new_tokens: usize) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.pending.push_back((id, tokens, max_new_tokens));
        id
    }

    pub fn is_idle(&self) -> bool {
        self.pending.is_empty() && self.live.is_empty()
    }

    /// Tokens generated so far for `id`, if it is live.
    pub fn output(&self, id: u64) -> Option<&[u32]> {
        self.live.iter().find(|l| l.id == id).map(|l| &l.generated[..])
    }

    /// Whether `id` is still queued or running.
    pub fn is_active(&self, id: u64) -> bool {
        self.pending.iter().any(|p| p.0 == id) || self.live.iter().any(|l| l.id == id)
    }

    /// Run one batched step.  Returns an empty report when there is nothing to
    /// do (no queued or live sequences).
    pub fn step(&mut self) -> Result<StepReport, String> {
        let mut report = StepReport::default();
        if self.pending.is_empty() && self.live.is_empty() {
            return Ok(report);
        }

        // ---- admit: fill free slots from the queue ----------------------
        while self.live.len() < self.engine.state.slots {
            let Some((id, tokens, max_new_tokens)) = self.pending.pop_front() else {
                break;
            };
            if tokens.is_empty() {
                // nothing to prefill: the request is vacuous, drop it
                report.finished.push(id);
                self.finished.push((id, Vec::new()));
                continue;
            }
            if tokens.len() >= self.engine.state.max_len {
                return Err(format!(
                    "request {id}: prompt of {} tokens does not leave room in max_len {}",
                    tokens.len(),
                    self.engine.state.max_len
                ));
            }
            let slot = self.engine.new_sequence()?;
            self.live.push(Live {
                id,
                slot,
                remaining: tokens,
                generated: Vec::new(),
                max_new_tokens,
                finished: false,
            });
        }

        // ---- build the batch -------------------------------------------
        // Decoders first: they need exactly one row each and must not be
        // starved by a long prefill.  Whatever budget is left goes to prefill.
        let mut tokens: Vec<u32> = Vec::new();
        let mut slots: Vec<usize> = Vec::new();
        // (index into `live`, rows contributed, is the last row of this group
        //  the one to sample from)
        let mut plan: Vec<(usize, usize, bool)> = Vec::new();

        let mut budget = self.row_budget;
        for (i, seq) in self.live.iter_mut().enumerate() {
            if seq.finished || seq.is_prefilling() {
                continue;
            }
            // a decoding sequence: its next input is the token it just produced
            let next = *seq.generated.last().expect("decoder has a token");
            tokens.push(next);
            slots.push(seq.slot);
            plan.push((i, 1, true));
            budget -= 1;
        }

        for (i, seq) in self.live.iter_mut().enumerate() {
            if seq.finished || !seq.is_prefilling() {
                continue;
            }
            if budget == 0 {
                break;
            }
            let take = seq.remaining.len().min(self.prefill_chunk).min(budget);
            let chunk: Vec<u32> = seq.remaining.drain(..take).collect();
            tokens.extend_from_slice(&chunk);
            slots.extend(std::iter::repeat(seq.slot).take(take));
            // Sample only once the whole prompt has been consumed, and only if
            // the request asked for any tokens at all.
            let last = seq.remaining.is_empty() && seq.max_new_tokens > 0;
            plan.push((i, take, last));
            budget -= take;
        }

        if plan.is_empty() {
            // everything live is finished but not yet reaped
            self.reap(&mut report);
            return Ok(report);
        }

        let logits = self.engine.forward_batch(&tokens, &slots)?;
        report.rows = tokens.len();

        if self.dry_run {
            // no sampling: a sequence is done once its prompt is consumed
            for &(i, _, _) in &plan {
                if self.live[i].remaining.is_empty() {
                    self.live[i].finished = true;
                }
            }
            self.reap(&mut report);
            return Ok(report);
        }
        if logits.is_empty() {
            return Err(
                "forward produced no logits; the model was stopped early (TENYAK_MAX_LAYERS)? \
                 use set_dry_run(true) to exercise the scheduler without sampling"
                    .into(),
            );
        }

        // ---- sample -----------------------------------------------------
        let vocab = self.engine.cfg.vocab_size;
        let eos = self.engine.eos() as u32;
        for (k, &(i, rows, sample)) in plan.iter().enumerate() {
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
                }
                continue;
            }
            let row = &logits[k * vocab..(k + 1) * vocab];
            let mut best = (0usize, f32::NEG_INFINITY);
            for (j, x) in row.iter().enumerate() {
                if *x > best.1 {
                    best = (j, *x);
                }
            }
            let tok = best.0 as u32;
            let seq = &mut self.live[i];
            seq.generated.push(tok);
            report.emitted.push((seq.id, tok));
            if tok == eos || seq.generated.len() >= seq.max_new_tokens {
                seq.finished = true;
            }
        }

        self.reap(&mut report);
        Ok(report)
    }

    /// Free the slots of finished sequences.
    fn reap(&mut self, report: &mut StepReport) {
        let mut i = 0;
        while i < self.live.len() {
            if self.live[i].finished {
                let seq = self.live.swap_remove(i);
                self.engine.free_sequence(seq.slot);
                report.finished.push(seq.id);
                self.finished.push((seq.id, seq.generated));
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
