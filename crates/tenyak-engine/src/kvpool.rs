//! The pooled KV cache (`--kv-cache-gb`): one physical budget shared by every
//! slot's KV rows and pooled indexer keys (the trunk's and the MTP head's),
//! committed on demand instead of `slots x max_len` up front.
//!
//! Each slot keeps its KV contiguous in *virtual* address space, at the same
//! offsets as the dense layout (`base(layer) + slot * per`), so the kernels,
//! the MTP head and the captured CUDA graphs address exactly the pointers they
//! always did.  What changes is that the address range is reserved
//! (`cuMemAddressReserve`) and each `(layer, slot)` slice is backed by
//! physical pages (`cuMemCreate` + `cuMemMap`) only up to the rows the slot
//! has used, plus [`crate::state::KV_PAD`] rows of slack, rounded up to the
//! 2 MiB page: one mapping per buffer and layer each time a slot grows.  A
//! graph replay never maps anything; the mapping happens on the host before
//! the forward is queued, and the pointers a graph baked in never move.
//!
//! After an eager pass (a prefill chunk) the call also maps the pages a next
//! call of its size will need while its kernels run (within
//! [`Engine::set_kv_ahead`]), so only a sequence's first call maps on the
//! critical path; and a sequence started in a free slot keeps the first page
//! of each buffer and layer the slot already had.
//!
//! The engine only maps what a call needs (and refuses with an error past
//! the budget); deciding what to give up when the budget is short (an idle
//! slot's cached state, or a running sequence) is the scheduler's job (see
//! [`crate::scheduler`], "The pooled KV cache").  The recurrent state stays
//! allocated per slot.  See `docs/DESIGN.md` §5.6.

use crate::forward::Engine;

/// Verification only (`schedcheck --invariants`): break exactly one pooled-KV
/// invariant on purpose, so the checker has something to catch.  Every variant
/// mutates host-side metadata alone -- never a `DeviceBuf`, never a raw
/// pointer, never a CUDA call -- and [`Engine::restore_for_test`] puts the
/// exact prior value back.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPoolCorrupt {
    /// `kvpool/paged-matches-budget`: a pooled pool with no budget.
    PagedMatchesBudget,
    /// `kvpool/kv-ahead-slots`: one `kv_ahead` entry too few.
    KvAheadSlots,
    /// `kvpool/slot-vectors`: one `state.seq_len` entry too few.
    SlotVectors,
    /// `kvpool/kv-accounting`: bytes mapped that the pool does not hold.
    KvAccounting,
    /// `kvpool/kv-within-budget`: a budget below what is already mapped,
    /// set directly so `kv_budget_shrunk` stays false.
    KvWithinBudget,
    /// `kvpool/kv-rows-in-range`: a slot past `max_len`.
    KvRowsInRange,
}

/// What [`Engine::corrupt_for_test`] replaced, for [`Engine::restore_for_test`].
/// Dropping it leaves the corruption in place.  Opaque on purpose: only
/// [`Engine::corrupt_for_test`] may build one, so a token can never be forged
/// out of a value that is already corrupted.
#[doc(hidden)]
#[must_use = "hand this to Engine::restore_for_test, or the corruption stays"]
pub struct KvPoolUndo(KvPoolUndoInner);

enum KvPoolUndoInner {
    Budget(Option<usize>),
    Ahead(usize),
    SeqLen(usize),
    MappedBytes(u64),
    SeqLenAt(usize, usize),
}

/// `TENYAK_KV_CACHE_GB`: the pooled KV cache's budget for an engine built with
/// [`Engine::new`] (benches and checks); `None` when unset or 0.
pub fn kv_cache_env() -> Result<Option<usize>, String> {
    match std::env::var("TENYAK_KV_CACHE_GB") {
        Err(_) => Ok(None),
        Ok(v) => {
            let gb: f64 = v.trim().parse().map_err(|_| format!("TENYAK_KV_CACHE_GB: not a number: {v:?}"))?;
            Ok(gib_bytes(gb))
        }
    }
}

/// `gb` GiB in bytes; `None` for 0 (the dense layout).
pub fn gib_bytes(gb: f64) -> Option<usize> {
    (gb > 0.0 && gb.is_finite()).then_some((gb * (1u64 << 30) as f64) as usize)
}

/// What the pool has done, for logs and checks.
#[derive(Clone, Copy, Debug, Default)]
pub struct KvStats {
    /// Growth steps (one per slot per call that needed pages) and the
    /// mappings they made.
    pub grows: u64,
    pub mapped_bytes: u64,
    /// Host time spent mapping.
    pub map_ns: u64,
    /// Releases (a slot freed, trimmed or evicted) and bytes released.
    pub releases: u64,
    pub released_bytes: u64,
}

impl Engine {
    /// The KV rows' format (`--kv-cache-dtype`).
    pub fn kv_dtype(&self) -> crate::KvDtype {
        self.state.kv_dtype
    }

    /// The pooled KV cache's budget in bytes, `None` for the dense layout.
    pub fn kv_budget(&self) -> Option<usize> {
        self.kv_budget
    }

    /// Whether [`Engine::set_kv_budget`] has ever lowered the budget below
    /// [`Engine::kv_used`] or while a slot was in use.
    pub fn kv_budget_shrunk(&self) -> bool {
        self.kv_budget_shrunk
    }

    /// Change a pooled KV cache's budget (checks: a budget sized from
    /// [`Engine::kv_fresh`] once the engine exists).  It does not release
    /// anything: a budget below [`Engine::kv_used`] only stops growth.
    pub fn set_kv_budget(&mut self, bytes: usize) -> Result<(), String> {
        if !self.state.paged {
            return Err("the KV cache is not pooled".into());
        }
        self.kv_budget_shrunk |= bytes < self.kv_used()
            || (self.kv_budget.is_some_and(|old| bytes < old)
                && self.state.in_use.iter().any(|&u| u));
        self.kv_budget = Some(bytes);
        Ok(())
    }

    /// All paged KV banks managed by this pool: the trunk's QSA bank, plus the
    /// active drafter's bank when it owns one (e.g. the MTP head).
    fn kv_banks(&self) -> [Option<&crate::state::QsaBank>; 2] {
        [Some(&self.state.qsa), self.drafter.qsa_bank()]
    }

    /// Bytes of KV rows and pooled keys backed for `slot` (trunk and drafter).
    pub fn kv_slot_bytes(&self, slot: usize) -> usize {
        if !self.state.paged {
            return 0;
        }
        self.kv_banks().into_iter().flatten().map(|b| b.kv_committed(slot)).sum()
    }

    /// Bytes backed over every slot (0 for the dense layout).
    pub fn kv_used(&self) -> usize {
        (0..self.state.slots).map(|s| self.kv_slot_bytes(s)).sum()
    }

    /// Budget left (0 for the dense layout).
    pub fn kv_free(&self) -> usize {
        self.kv_budget.map_or(0, |b| b.saturating_sub(self.kv_used()))
    }

    /// Bytes [`Engine::kv_ensure`] of `end` would map for `slot`.
    pub fn kv_need(&self, slot: usize, end: usize) -> usize {
        if !self.state.paged {
            return 0;
        }
        self.kv_banks().into_iter().flatten().map(|b| b.kv_need(slot, end)).sum()
    }

    /// Bytes a slot with nothing backed needs to write rows below `end`.
    pub fn kv_fresh(&self, end: usize) -> usize {
        if !self.state.paged {
            return 0;
        }
        let end = end.min(self.state.max_len);
        self.kv_banks().into_iter().flatten().map(|b| b.kv_fresh(end)).sum()
    }

    /// Rows of `slot` that are backed in the trunk and the drafter alike.
    pub fn kv_rows(&self, slot: usize) -> usize {
        self.kv_banks().into_iter().flatten().map(|b| b.kv_rows(slot)).min().unwrap_or(self.state.max_len)
    }

    /// Back `slot`'s KV rows and pooled keys (trunk and drafter) for every
    /// row below `end`, plus the slack.  Fails, mapping nothing, when the
    /// budget does not cover it.  A no-op for the dense layout and when the
    /// pages are already there (the common case: one comparison per layer).
    pub fn kv_ensure(&mut self, slot: usize, end: usize) -> Result<(), String> {
        let Some(budget) = self.kv_budget else { return Ok(()) };
        let need = self.kv_need(slot, end);
        if need == 0 {
            return Ok(());
        }
        let used = self.kv_used();
        if used + need > budget {
            return Err(format!(
                "KV cache budget exhausted: slot {slot} needs {:.1} MiB more for {end} rows, {:.1} of {:.1} MiB are in use",
                need as f64 / 1048576.0,
                used as f64 / 1048576.0,
                budget as f64 / 1048576.0
            ));
        }
        let t0 = std::time::Instant::now();
        let mut added = 0usize;
        for bank in self.kv_banks().into_iter().flatten() {
            added += bank.kv_commit(slot, end)?;
        }
        let s = &mut self.kv_stats;
        s.grows += 1;
        s.mapped_bytes += added as u64;
        s.map_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Release `slot`'s pages beyond what rows below `keep` need (`None`:
    /// all of them).  Waits for the stream first: a page may not be unmapped
    /// while a queued kernel or copy can still touch it.  Returns the bytes
    /// released.
    pub fn kv_release(&mut self, slot: usize, keep: Option<usize>) -> Result<usize, String> {
        if !self.state.paged {
            return Ok(0);
        }
        // nothing past what `keep` needs (or nothing at all): no sync
        let held = self.kv_slot_bytes(slot);
        if held == 0 || keep.is_some_and(|e| held <= self.kv_fresh(e)) {
            return Ok(0);
        }
        self.kv_quiesce()?;
        let mut freed = 0usize;
        for bank in self.kv_banks().into_iter().flatten() {
            freed += bank.kv_trim(slot, keep)?;
        }
        if freed > 0 {
            self.kv_stats.releases += 1;
            self.kv_stats.released_bytes += freed as u64;
        }
        Ok(freed)
    }

    /// Wait until nothing queued can touch a page: the engine's stream, and
    /// the legacy default stream that slot resets (`cudaMemset`) and host
    /// copies use, which a blocking stream's sync does not cover.
    pub(crate) fn kv_quiesce(&self) -> Result<(), String> {
        self.stream.sync().map_err(|e| format!("kv release: sync: cuda {e}"))?;
        tenyak_cuda::legacy_sync().map_err(|e| format!("kv release: sync: cuda {e}"))
    }

    /// Let calls on `slot` back pages ahead of the rows they write, up to
    /// row `rows` (default: unbounded, i.e. `max_len` and the free budget):
    /// each call then maps the pages of a next call of its size while its
    /// kernels run.  The scheduler bounds it by what it has reserved for the
    /// slot (a prefill's prompt; nothing past a decoder's next step), so
    /// mapping ahead never takes budget it promised elsewhere.
    pub fn set_kv_ahead(&mut self, slot: usize, rows: usize) {
        if let Some(a) = self.kv_ahead.get_mut(slot) {
            *a = rows;
        }
    }

    /// Back `slot` for rows below `end + len` (capped by
    /// [`Engine::set_kv_ahead`]) if the budget has room, else nothing.
    pub(crate) fn kv_map_ahead(&mut self, slot: usize, end: usize, len: usize) -> Result<(), String> {
        let want = end.saturating_add(len).min(self.kv_ahead[slot]).min(self.state.max_len);
        if want <= end {
            return Ok(());
        }
        let need = self.kv_need(slot, want);
        if need == 0 || need > self.kv_free() {
            return Ok(());
        }
        self.kv_ensure(slot, want)
    }

    pub fn kv_stats(&self) -> KvStats {
        self.kv_stats
    }

    /// Verification only (`kvpoolcheck`): swap the physical page under row
    /// `row` of `slot`'s keys in the first sparse-attention layer for a fresh
    /// one, as a growth step that remapped a live page would.
    pub fn kv_remap_for_test(&mut self, slot: usize, row: usize) -> Result<(), String> {
        self.kv_quiesce()?;
        self.state.kv_remap_for_test(0, slot, row)
    }

    /// Verification only: break one pooled-KV invariant (see [`KvPoolCorrupt`])
    /// and hand back the token that undoes it.  Fails without touching
    /// anything when the state it needs is not there.
    ///
    /// Every arm first refuses unless the invariant it is about to break
    /// currently holds, so a second call made without the first undo returns
    /// `Err` instead of capturing an already-corrupted value in its token.
    #[doc(hidden)]
    pub fn corrupt_for_test(&mut self, c: KvPoolCorrupt) -> Result<KvPoolUndo, String> {
        match c {
            KvPoolCorrupt::PagedMatchesBudget => {
                // the invariant itself: a pooled pool has a budget
                if !self.state.paged || self.kv_budget.is_none() {
                    return Err("kvpool/paged-matches-budget: needs a pooled pool that has a budget".into());
                }
                Ok(KvPoolUndo(KvPoolUndoInner::Budget(self.kv_budget.take())))
            }
            KvPoolCorrupt::KvAheadSlots => {
                if self.kv_ahead.len() != self.state.slots {
                    return Err(format!(
                        "kvpool/kv-ahead-slots: kv_ahead already has {} entries for {} slots",
                        self.kv_ahead.len(),
                        self.state.slots
                    ));
                }
                match self.kv_ahead.pop() {
                    Some(v) => Ok(KvPoolUndo(KvPoolUndoInner::Ahead(v))),
                    None => Err("kvpool/kv-ahead-slots: kv_ahead is already empty".into()),
                }
            }
            KvPoolCorrupt::SlotVectors => {
                if self.state.seq_len.len() != self.state.slots {
                    return Err(format!(
                        "kvpool/slot-vectors: state.seq_len already has {} entries for {} slots",
                        self.state.seq_len.len(),
                        self.state.slots
                    ));
                }
                match self.state.seq_len.pop() {
                    Some(v) => Ok(KvPoolUndo(KvPoolUndoInner::SeqLen(v))),
                    None => Err("kvpool/slot-vectors: state.seq_len is already empty".into()),
                }
            }
            KvPoolCorrupt::KvAccounting => {
                let used = self.kv_used() as i128;
                let diff = self.kv_stats.mapped_bytes as i128 - self.kv_stats.released_bytes as i128;
                if diff != used {
                    return Err(format!(
                        "kvpool/kv-accounting: the stats already say {diff} bytes, the pool holds {used}"
                    ));
                }
                let old = self.kv_stats.mapped_bytes;
                self.kv_stats.mapped_bytes = old.wrapping_add(4096);
                Ok(KvPoolUndo(KvPoolUndoInner::MappedBytes(old)))
            }
            KvPoolCorrupt::KvWithinBudget => {
                let used = self.kv_used();
                if !self.state.paged || self.kv_budget.is_none() {
                    return Err("kvpool/kv-within-budget: needs a pooled pool that has a budget".into());
                }
                if self.kv_budget_shrunk {
                    return Err("kvpool/kv-within-budget: kv_budget_shrunk is already set, so the check is off".into());
                }
                if used == 0 {
                    return Err("kvpool/kv-within-budget: nothing is mapped, so no budget is below it".into());
                }
                if !self.kv_budget.is_some_and(|b| used <= b) {
                    return Err(format!(
                        "kvpool/kv-within-budget: the budget {:?} is already below the {used} bytes mapped",
                        self.kv_budget
                    ));
                }
                Ok(KvPoolUndo(KvPoolUndoInner::Budget(self.kv_budget.replace(used - 1))))
            }
            KvPoolCorrupt::KvRowsInRange => {
                if self.state.seq_len.is_empty() {
                    return Err("kvpool/kv-rows-in-range: state.seq_len is empty".into());
                }
                if self.state.seq_len[0] > self.state.max_len {
                    return Err(format!(
                        "kvpool/kv-rows-in-range: slot 0 already has {} positions, max_len is {}",
                        self.state.seq_len[0], self.state.max_len
                    ));
                }
                let old = self.state.seq_len[0];
                self.state.seq_len[0] = self.state.max_len + 1;
                Ok(KvPoolUndo(KvPoolUndoInner::SeqLenAt(0, old)))
            }
        }
    }

    /// Verification only: undo [`Engine::corrupt_for_test`], putting back the
    /// exact value it replaced.
    #[doc(hidden)]
    pub fn restore_for_test(&mut self, undo: KvPoolUndo) {
        match undo.0 {
            KvPoolUndoInner::Budget(v) => self.kv_budget = v,
            KvPoolUndoInner::Ahead(v) => self.kv_ahead.push(v),
            KvPoolUndoInner::SeqLen(v) => self.state.seq_len.push(v),
            KvPoolUndoInner::MappedBytes(v) => self.kv_stats.mapped_bytes = v,
            KvPoolUndoInner::SeqLenAt(i, v) => {
                if let Some(slot) = self.state.seq_len.get_mut(i) {
                    *slot = v;
                }
            }
        }
    }

    /// Check the pooled KV cache and slot-vector invariants at a quiescent point.
    pub fn check_invariants(&self) -> Result<(), String> {
        let slots = self.state.slots;

        // 1. paged-matches-budget
        if self.kv_budget.is_some() != self.state.paged {
            return Err(format!(
                "kvpool/paged-matches-budget: a pooled KV cache has budget {:?} but paged = {}",
                self.kv_budget, self.state.paged
            ));
        }

        // 2. kv-ahead-slots
        if self.kv_ahead.len() != slots {
            return Err(format!(
                "kvpool/kv-ahead-slots: kv_ahead has {} entries for {slots} slots",
                self.kv_ahead.len()
            ));
        }

        // 3. slot-vectors (checked before indexing seq_len / in_use below)
        if self.state.in_use.len() != slots
            || self.state.seq_len.len() != slots
            || self.state.ngram_ctx.len() != slots
        {
            return Err(format!(
                "kvpool/slot-vectors: state vectors disagree with slots = {slots}"
            ));
        }

        // 4. kv-accounting
        let used = self.kv_used();
        let diff = self.kv_stats.mapped_bytes as i128 - self.kv_stats.released_bytes as i128;
        if diff != used as i128 {
            return Err(format!(
                "kvpool/kv-accounting: kv stats say {} mapped - {} released = {diff} bytes, the pool holds {used}",
                self.kv_stats.mapped_bytes, self.kv_stats.released_bytes
            ));
        }

        // 5. kv-within-budget
        if let Some(b) = self.kv_budget {
            if !self.kv_budget_shrunk && used > b {
                return Err(format!(
                    "kvpool/kv-within-budget: KV budget {b} is below the {used} bytes already mapped"
                ));
            }
        }

        // 6. kv-rows-in-range (do NOT check kv_rows(s) <= max_len: quantised paged caches exceed max_len)
        for s in 0..slots {
            let len = self.state.seq_len[s];
            if len > self.state.max_len {
                return Err(format!(
                    "kvpool/kv-rows-in-range: slot {s} has {len} positions, max_len is {}",
                    self.state.max_len
                ));
            }
            if self.state.paged && self.state.in_use[s] {
                let rows = self.kv_rows(s);
                if len > rows {
                    return Err(format!(
                        "kvpool/kv-rows-in-range: slot {s} is in use with {len} positions but only {rows} rows are backed"
                    ));
                }
            }
        }

        Ok(())
    }
}
