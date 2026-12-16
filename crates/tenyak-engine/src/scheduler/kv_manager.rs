use std::collections::VecDeque;

use super::spec::SPEC_MAX_K;
use super::{FinishReason, Pending, Scheduler, StepReport};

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

impl Scheduler {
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
        self.live.iter().map(|l| self.engine.seq_len(l.slot)).sum()
    }

    // ---- the pooled KV cache (see the module docs) -------------------------

    /// Make `need` bytes of the KV budget free, releasing idle slots' pages
    /// (their prefix-cache state goes with them): least recently used first,
    /// slots whose rows waiting `n > 1` choices need last, never `protect`.
    /// Releases nothing and returns `false` when even all of them would not
    /// make enough room.
    pub(super) fn kv_room(&mut self, need: usize, protect: &[usize]) -> Result<bool, String> {
        // what prefilling sequences were promised but have not mapped yet
        let need = need + self.kv_reserved();
        let free = self.engine.kv_free();
        if free >= need {
            return Ok(true);
        }
        let slots = self.engine.slots();
        let mut idle: Vec<usize> = (0..slots)
            .filter(|&s| !self.engine.is_slot_in_use(s) && !protect.contains(&s) && self.engine.kv_slot_bytes(s) > 0)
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
    pub(super) fn kv_reserved(&self) -> usize {
        let max_len = self.engine.max_len();
        self.live
            .iter()
            .filter(|l| !l.finished && l.is_prefilling())
            .map(|l| self.engine.kv_need(l.slot, l.prompt_len.min(max_len)))
            .sum()
    }

    /// Release idle `slot`'s pages and everything that relied on its rows.
    pub(super) fn kv_evict(&mut self, slot: usize) -> Result<(), String> {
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
    pub(super) fn kv_grow(&mut self) -> Result<(), String> {
        let max_len = self.engine.max_len();
        for l in &self.live {
            let ahead = if !l.finished && l.is_prefilling() { l.prompt_len.min(max_len) } else { 0 };
            self.engine.set_kv_ahead(l.slot, ahead);
        }
        loop {
            let wants: Vec<(usize, usize)> = self
                .live
                .iter()
                .filter(|l| !l.finished && !l.is_prefilling())
                .map(|l| (l.slot, (self.engine.seq_len(l.slot) + SPEC_MAX_K + 1).min(max_len)))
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
                        let seq_len = self.engine.seq_len(l.slot);
                        let end = (seq_len + SPEC_MAX_K + 1).min(max_len);
                        if self.engine.kv_need(l.slot, end) > 0 {
                            eprintln!(
                                "[tenyak] KV cache: request {} cannot grow past {seq_len} tokens within the budget; it ends here (length)",
                                l.id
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
                        // (after `step_inner` has already advanced the prompt
                        // cursor), so end it here with `Length`, the way
                        // `admit_forks` -> `kv_unfit_pending` ends a queued
                        // one and the arm above ends a decoder: `step_inner`
                        // then skips it without feeding anything and `reap`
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
    pub(super) fn kv_unfit_pending(&mut self, p: Pending, report: &mut StepReport) {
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
}

// ---- per-slot KV floor planner (issue #136) -------------------------------

use crate::kvfloor::{self, KvFloor, PoolView, SeqView, VictimChoice};

impl Scheduler {
    pub(super) fn kv_pool_components(&self) -> (Vec<usize>, Vec<usize>, Vec<bool>, Vec<usize>) {
        let slots = self.engine.slots();
        let max_len = self.engine.max_len();
        let held: Vec<usize> = (0..slots).map(|s| self.engine.kv_slot_bytes(s)).collect();
        let mut pre = vec![0usize; slots];
        for l in self.live.iter().filter(|l| !l.finished && l.is_prefilling()) {
            if l.slot < slots {
                pre[l.slot] += self.engine.kv_need(l.slot, l.prompt_len.min(max_len));
            }
        }
        let in_use: Vec<bool> = (0..slots).map(|s| self.engine.is_slot_in_use(s)).collect();
        let mut idle: Vec<usize> = (0..slots)
            .filter(|&s| !in_use[s] && self.engine.kv_slot_bytes(s) > 0)
            .collect();
        idle.sort_by_key(|&s| {
            let rows_wanted = self
                .groups
                .iter()
                .any(|g| g.point.as_ref().is_some_and(|p| p.row_slots.contains(&s)));
            (rows_wanted, self.prefix.as_ref().map_or(0, |pc| pc.last_used(s)))
        });
        (held, pre, in_use, idle)
    }

    pub(super) fn kv_view<'a>(
        &self,
        floor: Option<KvFloor>,
        held: &'a [usize],
        pre: &'a [usize],
        in_use: &'a [bool],
        idle: &'a [usize],
    ) -> PoolView<'a> {
        PoolView {
            budget: self.engine.kv_budget().unwrap_or(0),
            floor: floor.map_or(0, |f| f.slot_bytes),
            held,
            pre,
            in_use,
            idle_order: idle,
        }
    }

    /// Run the floor planner and apply its idle evictions only when it fits.
    fn kv_plan_room_floor(
        &mut self,
        floor: KvFloor,
        wants: &[(usize, usize)],
        protect: &[usize],
    ) -> Result<bool, String> {
        let (held, pre, in_use, idle) = self.kv_pool_components();
        let plan = {
            let view = self.kv_view(Some(floor), &held, &pre, &in_use, &idle);
            kvfloor::room_plan(&view, wants, protect)
        };
        if !plan.fits {
            return Ok(false);
        }
        for s in plan.evict {
            self.kv_evict(s)?;
        }
        Ok(true)
    }

    pub(super) fn kv_admit_fits(&self, floor: KvFloor, need: usize, protect: &[usize]) -> bool {
        let (held, pre, in_use, idle) = self.kv_pool_components();
        let slots = self.engine.slots();
        let view = self.kv_view(Some(floor), &held, &pre, &in_use, &idle);
        kvfloor::room_plan(&view, &[(slots, need)], protect).fits
    }

    pub(super) fn kv_admit_room(&mut self, floor: KvFloor, need: usize, protect: &[usize]) -> Result<bool, String> {
        let slots = self.engine.slots();
        self.kv_plan_room_floor(floor, &[(slots, need)], protect)
    }

    pub(super) fn kv_fork_room_floor(
        &mut self,
        floor: KvFloor,
        dst: usize,
        held_dst: usize,
        need: usize,
        protect: &[usize],
    ) -> Result<bool, String> {
        if need == 0 {
            return Ok(true);
        }
        let commit = held_dst.saturating_add(need);
        self.kv_plan_room_floor(floor, &[(dst, commit)], protect)
    }

    /// Grow under a per-slot floor (#136): decoders want `held + kv_need`,
    /// prefilling slots reserve their whole unmapped prompt in `pre`, and the
    /// pure planner decides whether the budget and floors hold.
    pub(super) fn kv_grow_floor(&mut self, floor: KvFloor) -> Result<(), String> {
        let max_len = self.engine.max_len();
        for l in &self.live {
            let ahead = if !l.finished && l.is_prefilling() { l.prompt_len.min(max_len) } else { 0 };
            self.engine.set_kv_ahead(l.slot, ahead);
        }
        loop {
            let (held, pre, in_use, idle) = self.kv_pool_components();
            let mut wants: Vec<(usize, usize)> = Vec::new();
            let mut seqs: Vec<SeqView> = Vec::new();
            let view_for_delta = self.kv_view(Some(floor), &held, &pre, &in_use, &idle);
            for l in self.live.iter() {
                if l.finished {
                    continue;
                }
                let slot = l.slot;
                let seq_len = self.engine.seq_len(slot);
                let end = (seq_len + SPEC_MAX_K + 1).min(max_len);
                let is_pre = l.is_prefilling();
                let dec_need = if is_pre { 0 } else { self.engine.kv_need(slot, end) };
                let pre_s = if is_pre { self.engine.kv_need(slot, l.prompt_len.min(max_len)) } else { 0 };
                let cur_held = held.get(slot).copied().unwrap_or(0);
                let commit = cur_held.saturating_add(dec_need);
                let d = kvfloor::delta(&view_for_delta, slot, commit);
                if !is_pre && dec_need > 0 {
                    wants.push((slot, commit));
                }
                let eligible = !l.has_images && !(l.prompt_logits && is_pre);
                seqs.push(SeqView {
                    slot,
                    id: l.id,
                    eligible,
                    held: cur_held,
                    pre: pre_s,
                    dec_need,
                    delta: d,
                });
            }
            let plan = {
                let view = self.kv_view(Some(floor), &held, &pre, &in_use, &idle);
                kvfloor::room_plan(&view, &wants, &[])
            };
            if plan.fits {
                for s in plan.evict {
                    self.kv_evict(s)?;
                }
                for &(slot, _) in &wants {
                    let end = (self.engine.seq_len(slot) + SPEC_MAX_K + 1).min(max_len);
                    if self.engine.kv_need(slot, end) > 0 {
                        self.engine.kv_ensure(slot, end)?;
                    }
                }
                return Ok(());
            }
            let victim = {
                let view = self.kv_view(Some(floor), &held, &pre, &in_use, &idle);
                kvfloor::victim(&view, &seqs)
            };
            match victim {
                VictimChoice::Preempt(idx) => {
                    let sv = seqs[idx];
                    if let Some(i) = self.live.iter().position(|l| l.id == sv.id && l.slot == sv.slot) {
                        self.preempt(i)?;
                        continue;
                    }
                }
                VictimChoice::EndLength(indices) => {
                    let mut ended = 0usize;
                    for idx in indices {
                        let sv = seqs[idx];
                        if let Some(l) = self.live.iter_mut().find(|l| l.id == sv.id && l.slot == sv.slot && !l.finished) {
                            let seq_len = self.engine.seq_len(l.slot);
                            eprintln!(
                                "[tenyak] KV cache: request {} cannot grow past {seq_len} tokens within the budget; it ends here (length)",
                                l.id
                            );
                            l.finished = true;
                            l.finish = Some(FinishReason::Length);
                            self.kv_counts.unfit += 1;
                            ended += 1;
                        }
                    }
                    if ended > 0 {
                        continue;
                    }
                }
                VictimChoice::Nothing => {}
            }
            let mut ended = 0usize;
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
                return Ok(());
            }
        }
    }
}
