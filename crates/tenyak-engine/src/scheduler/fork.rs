use std::collections::VecDeque;

use crate::runner::ImageInput;

use super::spec::SPEC_MAX_K;
use super::{FinishReason, Live, Pending, RequestHooks, Scheduler, StepReport};

/// A choice of an `n > 1` request that has not started yet (see the module
/// docs, "Forking").
pub(super) struct ForkChild {
    pub(super) id: u64,
    max_new_tokens: usize,
    hooks: Option<Box<dyn RequestHooks>>,
}

/// The choices after the first of one `n > 1` request.
pub(super) struct ForkGroup {
    /// The first choice, which prefills the prompt.
    pub(super) parent: u64,
    /// Choices not started yet, in order.
    pub(super) waiting: VecDeque<ForkChild>,
    /// Set once the parent's prompt has been consumed.
    pub(super) point: Option<ForkPoint>,
    /// The prompt and its message boundaries, for a choice that has to
    /// prefill it after all (no saved state: see [`Scheduler::fork_fallback`]).
    tokens: Vec<u32>,
    cache_points: Vec<usize>,
    /// Choices of this group that have already been started (a choice leaves
    /// `waiting` and enters `live` in `Scheduler::started`).
    pub(super) started: Vec<u64>,
}

/// The parent's state at the end of its prompt.
pub(super) struct ForkPoint {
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
    point_meta: Vec<u8>,
    /// Slots whose positional rows `[0, pos)` are this prompt's: the
    /// parent's, and every slot a choice was started in, until another
    /// request claims it.
    pub(super) row_slots: Vec<usize>,
    /// The running state at `pos` is to be saved at the next head fill.
    pub(super) snap_due: bool,
    /// The saved running state (only while choices wait for a slot).
    pub(super) snap: Option<ForkSnap>,
}

pub(super) struct ForkSnap {
    pub(super) buf: Option<tenyak_cuda::DeviceBuf>,
    /// The MTP head's row count when it was taken (`pos` when the head is in
    /// step).
    aux_rows: usize,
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

impl Scheduler {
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
        if n == 1 || !images.is_empty() || !self.engine.model_cfg().caps().supports_sequence_fork() {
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

    /// Choices of `n > 1` requests that have not started yet (not in
    /// [`Scheduler::waiting`]).
    pub fn waiting_choices(&self) -> usize {
        self.groups.iter().map(|g| g.waiting.len()).sum()
    }

    // ---- forking (`n > 1`, see the module docs) ---------------------------

    /// `live[i]`, a parent, has just consumed its prompt in a call whose
    /// rows for it were `call` and whose last logits row was `row`: start
    /// every waiting choice that finds a free slot as a copy of it, and have
    /// the state saved for the rest.
    pub(super) fn fork_now(&mut self, i: usize, row: Vec<f32>, hi_share: f32, call: &[u32], report: &mut StepReport) -> Result<(), String> {
        let (pid, pslot, head_synced, via_cache, cached) = {
            let p = &self.live[i];
            (p.id, p.slot, p.head_synced, p.via_cache, p.cached)
        };
        let Some(gi) = self.groups.iter().position(|g| g.parent == pid) else {
            return Ok(());
        };
        let pos = self.engine.seq_len(pslot);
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
            point_meta: self.engine.capture_point_meta(pslot),
            row_slots: vec![pslot],
            snap_due: false,
            snap: None,
        });
        while !self.groups[gi].waiting.is_empty() {
            let Some(dst) = self.fork_slot(&[]) else { break };
            // the pooled KV cache: a choice that does not fit with its first
            // decode step waits (matching ordinary admission and `kv_grow`)
            let need = self.engine.kv_need(dst, (pos + SPEC_MAX_K + 1).min(self.engine.max_len()));
            if need > 0 {
                let ok = if let Some(floor) = self.kv_floor {
                    let held_dst = self.engine.kv_slot_bytes(dst);
                    self.kv_fork_room_floor(floor, dst, held_dst, need, &[pslot, dst])?
                } else {
                    self.kv_room(need, &[pslot, dst])?
                };
                if !ok {
                    break;
                }
            }
            if let Some(pc) = self.prefix.as_mut() {
                pc.evict(&self.engine, dst);
            }
            if self.fork_fault == ForkFault::SkipRunning {
                self.engine.claim_sequence(dst, crate::runner::SlotReset::Keep)?;
                let aux = self.engine.aux_rows(pslot).min(pos);
                if let Err(e) = self.engine.copy_prefix(pslot, dst, pos, aux) {
                    self.engine.free_sequence(dst);
                    return Err(e);
                }
                let e = &mut self.engine;
                let meta = e.capture_point_meta(pslot);
                e.set_seq_len(dst, pos);
                e.restore_point_meta(dst, &meta);
                e.copy_slot_meta(pslot, dst);
                let lr = e.last_rows(pslot);
                let lo = e.last_off(pslot);
                e.set_last_rows(dst, lr);
                e.set_last_off(dst, lo);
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
        let free: Vec<usize> = (0..self.engine.slots()).filter(|&s| !self.engine.is_slot_in_use(s)).collect();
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
    pub(super) fn slot_taken(&mut self, slot: usize, by: Option<usize>) {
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
        let eos = self.engine.eos();
        let policy = self.engine.draft_vocab_policy();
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
            remaining_off: 0,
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
            lookup: self.new_lookup(&g.tokens, 0),
        };
        if let Some(h) = l.hooks.as_mut() {
            h.on_admit(pt.cached);
        }
        let mut row = pt.row.clone();
        let (tok, done) = l.commit(&mut row, eos, &policy);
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
    pub(super) fn admit_forks(&mut self, report: &mut StepReport) -> Result<(), String> {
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
                let (pos, aux_rows) = (pt.pos, pt.snap.as_ref().map_or(0, |s| s.aux_rows));
                let end = (pos + SPEC_MAX_K + 1).min(self.engine.max_len());
                // The pooled KV cache.  A prompt the whole budget can no
                // longer hold (`set_kv_budget` lowered under the group) can
                // never be forked: queue the choices as requests of their
                // own, so ordinary admission ends them through
                // `kv_unfit_pending` instead of waiting here forever.
                if let Some(budget) = self.engine.kv_budget() {
                    let cap = if let Some(floor) = self.kv_floor {
                        budget.saturating_sub(
                            self.engine.slots().saturating_sub(1).saturating_mul(floor.slot_bytes),
                        )
                    } else {
                        budget
                    };
                    if self.engine.kv_fresh(pos) > cap {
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
                let cap = match self.engine.kv_budget() {
                    Some(b) => match self.kv_floor {
                        Some(floor) => b.saturating_sub(
                            self.engine.slots().saturating_sub(1).saturating_mul(floor.slot_bytes),
                        ),
                        None => b,
                    },
                    None => 0,
                };
                let target = match self.engine.kv_budget() {
                    Some(_) if self.engine.kv_fresh(end) > cap => pos,
                    _ => end,
                };
                let need = self.engine.kv_need(dst, target);
                if need > 0 {
                    // every slot holding this prompt's rows is worth keeping,
                    // but only `src` (the rows the copy reads) and `dst` must
                    // survive: a third idle slot of the group can be evicted.
                    let mut protect = prefer.clone();
                    protect.push(dst);
                    let held_dst = self.engine.kv_slot_bytes(dst);
                    let ok = if let Some(floor) = self.kv_floor {
                        let ok1 = self.kv_fork_room_floor(floor, dst, held_dst, need, &protect)?;
                        room_fallback(ok1, || {
                            self.kv_fork_room_floor(floor, dst, held_dst, need, &[src, dst])
                        })?
                    } else {
                        let ok1 = self.kv_room(need, &protect)?;
                        room_fallback(ok1, || self.kv_room(need, &[src, dst]))?
                    };
                    if !ok {
                        break;
                    }
                }
                if src != dst {
                    if let Some(pc) = self.prefix.as_mut() {
                        pc.evict(&self.engine, dst);
                    }
                }
                self.engine.claim_sequence(dst, crate::runner::SlotReset::Keep)?;
                let r = self.restore_fork(gi, src, dst);
                if let Err(e) = r {
                    self.engine.free_sequence(dst);
                    return Err(e);
                }
                let head = self.spec_k > 0 && self.needs_head_sync() && aux_rows == pos;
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
            self.engine.copy_prefix(src, dst, pos, snap.aux_rows.min(pos))?;
        }
        if self.fork_fault != ForkFault::SkipRestore {
            self.engine.prefix_restore_opt_at(dst, pos, snap.buf.as_ref(), 0, 0)?;
        }
        let e = &mut self.engine;
        e.set_seq_len(dst, pos);
        e.restore_point_meta(dst, &pt.point_meta);
        e.set_aux_rows(dst, snap.aux_rows);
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

    /// One unrounded raw snapshot for a due fork point: the state exactly as
    /// `prefix_snapshot_bytes` reports it.
    fn fork_snapshot_specs(bytes: usize) -> tenyak_cuda::bufspec::BufTable {
        tenyak_cuda::bufspec::BufTable::from_rows(
            "fork point snapshot",
            [tenyak_cuda::bufspec::BufRow::device("fork_snapshot", bytes)],
        )
    }

    fn fork_snapshot_row(bytes: usize) -> Result<tenyak_cuda::DeviceBuf, String> {
        let table = Self::fork_snapshot_specs(bytes);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let buf = cur.alloc_device("fork_snapshot", None).map_err(|e| match e {
            tenyak_cuda::bufspec::BufAllocError::Cuda { row, code } => {
                format!("{} bytes: cuda {code}", row.spec.bytes)
            }
            other => other.to_string(),
        })?;
        cur.finish().map_err(|e| e.to_string())?;
        Ok(buf)
    }

    /// Save the running state of the groups whose choices wait for a slot
    /// (after the head fill of the call that ended their prompt).
    pub(super) fn save_fork_points(&mut self) {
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
            let saved = if bytes == 0 {
                Ok(None)
            } else {
                Self::fork_snapshot_row(bytes)
                    .and_then(|buf| self.engine.prefix_save(pt.parent_slot, &buf, 0).map(|_| Some(buf)))
            };
            match saved {
                Ok(buf) => {
                    let aux_rows = self.engine.aux_rows(pt.parent_slot);
                    pt.snap = Some(ForkSnap { buf, aux_rows });
                }
                Err(e) => eprintln!("[tenyak] n > 1: saving the state at the end of request {}'s prompt failed ({e})", g.parent),
            }
        }
    }

    /// The choices whose first choice ended before its prompt was consumed
    /// (cancelled, `max_new_tokens` 0, a dry run) end with it: `reason`,
    /// no tokens.  `parent` gone with no reason given: cancelled while
    /// queued.
    pub(super) fn end_children(&mut self, parent: u64, reason: FinishReason, report: &mut StepReport) {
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
    pub(super) fn end_orphans(&mut self, report: &mut StepReport) {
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
}

/// Evaluate the fallback room check only when the first check failed.
fn room_fallback(
    ok: bool,
    fallback: impl FnOnce() -> Result<bool, String>,
) -> Result<bool, String> {
    if ok {
        Ok(true)
    } else {
        fallback()
    }
}

#[cfg(test)]
mod bufspec_c4_tests {
    //! CPU only: the fork point snapshot's request.
    use super::*;

    /// One unrounded raw snapshot per due point with waiters.
    #[test]
    fn room_fallback_short_circuits() {
        assert!(room_fallback(true, || panic!("fallback must not run when the first check fits")).unwrap());
        assert!(!room_fallback(false, || Ok(false)).unwrap());
        assert!(room_fallback(false, || Ok(true)).unwrap());
        assert!(room_fallback(false, || Err("boom".into())).is_err());
    }

    #[test]
    fn bufspec_fork_snapshot_row() {
        for bytes in [1usize, 4096, 1 << 20] {
            let ctx = format!("bytes={bytes}");
            let table = Scheduler::fork_snapshot_specs(bytes);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(table.rows().len(), 1, "{ctx}");
            assert_eq!(table.rows()[0].spec.bytes, bytes, "{ctx}");
            assert_eq!(table.total(tenyak_cuda::bufspec::BufBacking::Device).unwrap(), bytes, "{ctx}");
        }
    }
}
