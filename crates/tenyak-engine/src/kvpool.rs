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

use knobs::Ns;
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

/// Commit and trim the coupled positional banks of one model or drafter.
pub(crate) trait KvPages {
    fn kv_committed(&self, slot: usize) -> usize;
    fn kv_need(&self, slot: usize, end: usize) -> usize;
    fn kv_fresh(&self, end: usize) -> usize;
    fn kv_rows(&self, slot: usize) -> usize;
    fn kv_commit(&self, slot: usize, end: usize) -> Result<usize, String>;
    fn kv_trim(&self, slot: usize, keep: Option<usize>) -> Result<usize, String>;
}

impl KvPages for crate::state::KvBank {
    fn kv_committed(&self, slot: usize) -> usize { self.kv_committed(slot) }
    fn kv_need(&self, slot: usize, end: usize) -> usize { self.kv_need(slot, end) }
    fn kv_fresh(&self, end: usize) -> usize { self.kv_fresh(end) }
    fn kv_rows(&self, slot: usize) -> usize { self.kv_rows(slot) }
    fn kv_commit(&self, slot: usize, end: usize) -> Result<usize, String> { self.kv_commit(slot, end) }
    fn kv_trim(&self, slot: usize, keep: Option<usize>) -> Result<usize, String> { self.kv_trim(slot, keep) }
}

/// Committed bytes over `slots` of a slice of KV banks: the sum each slot
/// holds in every bank.  Pure; shared by `Engine::kv_used` and the Qwen
/// packing recheck.
pub(crate) fn bank_committed_slots<B: KvPages + ?Sized>(banks: &[&B], slots: usize) -> usize {
    (0..slots)
        .map(|s| banks.iter().map(|b| b.kv_committed(s)).sum::<usize>())
        .sum()
}

impl crate::runner::Runtime {
    pub(crate) fn kv_quiesce(&self) -> Result<(), String> {
        self.stream
            .sync()
            .map_err(|e| format!("kv release: sync: cuda {e}"))?;
        tenyak_cuda::legacy_sync().map_err(|e| format!("kv release: sync: cuda {e}"))
    }

    pub(crate) fn kv_ensure_banks<B: KvPages + ?Sized>(
        &mut self,
        banks: &[&B],
        slots: usize,
        paged: bool,
        slot: usize,
        end: usize,
    ) -> Result<(), String> {
        let Some(budget) = self.kv_budget else { return Ok(()) };
        if !paged {
            return Ok(());
        }
        let need: usize = banks.iter().map(|b| b.kv_need(slot, end)).sum();
        if need == 0 {
            return Ok(());
        }
        let used: usize = (0..slots)
            .map(|s| banks.iter().map(|b| b.kv_committed(s)).sum::<usize>())
            .sum();
        if used + need > budget {
            return Err(format!(
                "KV cache budget exhausted: slot {slot} needs {:.1} MiB more for {end} rows, {:.1} of {:.1} MiB are in use",
                need as f64 / 1048576.0,
                used as f64 / 1048576.0,
                budget as f64 / 1048576.0
            ));
        }
        let nemo = self.common_cfg.arch == tenyak_model::ModelArch::NemoChonk;
        let live = if nemo && !self.kv_live_pinned { crate::memguard::mem_available() } else { self.kv_live };
        if let Some(avail) = live {
            let hard = if nemo { crate::memguard::OPTIONAL_FLOOR } else { crate::memguard::KV_HARD_FLOOR };
            if avail < (need as u64).saturating_add(hard) {
                return Err(format!(
                    "KV growth refused: MemAvailable {avail} < need {need} + {} MiB",
                    hard >> 20
                ));
            }
        }
        let t0 = std::time::Instant::now();
        let pool_owner = match self.common_cfg.arch {
            tenyak_model::ModelArch::Qwen4Moe => "qwen4 kv pool",
            tenyak_model::ModelArch::Inkling2Loop => "inkling2 kv pool",
            tenyak_model::ModelArch::NemoChonk => "nemochonk kv pool",
        };
        let _scope = tenyak_cuda::memledger::scope(pool_owner);
        let mut added = 0usize;
        for bank in banks {
            added += bank.kv_commit(slot, end)?;
        }
        if let Some(a) = self.kv_live.as_mut() {
            *a = a.saturating_sub(added as u64);
        }
        let s = &mut self.kv_stats;
        s.grows += 1;
        s.mapped_bytes += added as u64;
        s.map_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }

    pub(crate) fn kv_map_ahead_banks<B: KvPages + ?Sized>(
        &mut self,
        banks: &[&B],
        slots: usize,
        max_len: usize,
        paged: bool,
        slot: usize,
        end: usize,
        len: usize,
    ) -> Result<(), String> {
        let want = end
            .saturating_add(len)
            .min(self.kv_ahead[slot])
            .min(max_len);
        if want <= end || !paged {
            return Ok(());
        }
        let need: usize = banks.iter().map(|b| b.kv_need(slot, want)).sum();
        let used: usize = (0..slots)
            .map(|s| banks.iter().map(|b| b.kv_committed(s)).sum::<usize>())
            .sum();
        let free = self.kv_budget.map_or(0, |b| b.saturating_sub(used));
        if need == 0 || need > free {
            return Ok(());
        }
        // Map-ahead only above the soft (8 GiB) level; never fail a forward.
        if let Some(avail) = self.kv_live {
            if avail < (need as u64).saturating_add(crate::memguard::OPTIONAL_FLOOR) {
                return Ok(());
            }
        }
        self.kv_ensure_banks(banks, slots, paged, slot, want)
    }
}

impl Engine {
    /// Refresh the pooled-KV live-memory guard from `MemAvailable` (or the
    /// registered `TENYAK_CHECK=kv-mem-available-kib` override), once per
    /// step at the top of `Scheduler::step_inner` (#185).  `None` leaves the
    /// guard off, as for dense layouts and direct `kv_ensure` callers.
    pub fn refresh_kv_live(&mut self) {
        if self.rt.kv_live_pinned {
            return;
        }
        if self.rt.kv_budget.is_none() {
            self.rt.kv_live = None;
            return;
        }
        let override_kib = knobs::ns::value(Ns::Check, "kv-mem-available-kib")
            .and_then(|v| v.parse::<u64>().ok());
        self.rt.kv_live = override_kib
            .map(|kb| kb.saturating_mul(1024))
            .or_else(crate::memguard::mem_available);
    }

    /// Verification only: run the map-ahead path for `slot` up to `end + len`
    /// and return without failing; used by `schedcheck` to check the soft floor.
    #[doc(hidden)]
    pub fn kv_map_ahead_for_test(&mut self, slot: usize, end: usize, len: usize) -> Result<(), String> {
        let slots = self.runner.slots();
        if slot >= slots {
            return Err(format!("slot {slot} out of range for {slots} slots"));
        }
        let max_len = self.runner.max_len();
        let paged = self.runner.is_paged();
        let rt = &mut self.rt;
        self.runner
            .kv_banks_with(|banks| rt.kv_map_ahead_banks(banks, slots, max_len, paged, slot, end, len))
    }

    /// The last live `MemAvailable` reading for the pooled-KV guard.
    pub fn kv_live(&self) -> Option<u64> {
        self.rt.kv_live
    }

    #[doc(hidden)]
    pub fn set_kv_live_for_test(&mut self, bytes: Option<u64>) {
        self.rt.kv_live = bytes;
        self.rt.kv_live_pinned = true;
    }

    /// The KV rows' format (`--kv-cache-dtype`).
    pub fn kv_dtype(&self) -> crate::KvDtype {
        self.rt.kv_dtype
    }

    /// The pooled KV cache's budget in bytes, `None` for the dense layout.
    pub fn kv_budget(&self) -> Option<usize> {
        self.rt.kv_budget
    }

    /// Whether [`Engine::set_kv_budget`] has ever lowered the budget below
    /// [`Engine::kv_used`] or while a slot was in use.
    pub fn kv_budget_shrunk(&self) -> bool {
        self.rt.kv_budget_shrunk
    }

    /// Change a pooled KV cache's budget (checks: a budget sized from
    /// [`Engine::kv_fresh`] once the engine exists).  It does not release
    /// anything: a budget below [`Engine::kv_used`] only stops growth.
    pub fn set_kv_budget(&mut self, bytes: usize) -> Result<(), String> {
        if !self.is_paged() {
            return Err("the KV cache is not pooled".into());
        }
        let any_in_use = (0..self.slots()).any(|s| self.is_slot_in_use(s));
        let used = self.kv_used();
        self.rt.kv_budget_shrunk |=
            bytes < used || (self.rt.kv_budget.is_some_and(|old| bytes < old) && any_in_use);
        self.rt.kv_budget = Some(bytes);
        Ok(())
    }

    fn kv_banks_with<R>(&self, f: impl FnOnce(&[&dyn KvPages]) -> R) -> R {
        self.runner.kv_banks_with(f)
    }

    /// Bytes of KV rows and pooled keys backed for `slot` (trunk and drafter).
    pub fn kv_slot_bytes(&self, slot: usize) -> usize {
        if !self.is_paged() {
            return 0;
        }
        self.kv_banks_with(|banks| banks.iter().map(|b| b.kv_committed(slot)).sum())
    }

    /// Bytes backed over every slot (0 for the dense layout).
    pub fn kv_used(&self) -> usize {
        if !self.is_paged() {
            return 0;
        }
        let slots = self.slots();
        self.kv_banks_with(|banks| bank_committed_slots(banks, slots))
    }

    /// Budget left (0 for the dense layout).
    pub fn kv_free(&self) -> usize {
        self.rt.kv_budget.map_or(0, |b| b.saturating_sub(self.kv_used()))
    }

    /// Bytes [`Engine::kv_ensure`] of `end` would map for `slot`.
    pub fn kv_need(&self, slot: usize, end: usize) -> usize {
        if !self.is_paged() {
            return 0;
        }
        self.kv_banks_with(|banks| banks.iter().map(|b| b.kv_need(slot, end)).sum())
    }

    /// Bytes a slot with nothing backed needs to write rows below `end`.
    pub fn kv_fresh(&self, end: usize) -> usize {
        if !self.is_paged() {
            return 0;
        }
        let end = end.min(self.max_len());
        self.kv_banks_with(|banks| banks.iter().map(|b| b.kv_fresh(end)).sum())
    }

    /// Rows of `slot` that are backed in the trunk and the drafter alike.
    pub fn kv_rows(&self, slot: usize) -> usize {
        let max_len = self.max_len();
        self.kv_banks_with(|banks| {
            banks
                .iter()
                .map(|b| b.kv_rows(slot))
                .min()
                .unwrap_or(max_len)
        })
    }

    /// Back `slot`'s KV rows and pooled keys (trunk and drafter) for every
    /// row below `end`, plus the slack.  Fails, mapping nothing, when the
    /// budget does not cover it.  A no-op for the dense layout and when the
    /// pages are already there (the common case: one comparison per layer).
    pub fn kv_ensure(&mut self, slot: usize, end: usize) -> Result<(), String> {
        let slots = self.runner.slots();
        let paged = self.runner.is_paged();
        let rt = &mut self.rt;
        self.runner
            .kv_banks_with(|banks| rt.kv_ensure_banks(banks, slots, paged, slot, end))
    }

    /// Release `slot`'s pages beyond what rows below `keep` need (`None`:
    /// all of them).  Waits for the stream first: a page may not be unmapped
    /// while a queued kernel or copy can still touch it.  Returns the bytes
    /// released.
    pub fn kv_release(&mut self, slot: usize, keep: Option<usize>) -> Result<usize, String> {
        if !self.is_paged() {
            return Ok(0);
        }
        // nothing past what `keep` needs (or nothing at all): no sync
        let held = self.kv_slot_bytes(slot);
        if held == 0 || keep.is_some_and(|e| held <= self.kv_fresh(e)) {
            return Ok(0);
        }
        self.rt.kv_quiesce()?;
        let mut freed = 0usize;
        self.runner.kv_banks_with(|banks| {
            for bank in banks {
                freed += bank.kv_trim(slot, keep)?;
            }
            Ok::<_, String>(())
        })?;
        if freed > 0 {
            if let Some(a) = self.rt.kv_live.as_mut() {
                *a = a.saturating_add(freed as u64);
            }
            self.rt.kv_stats.releases += 1;
            self.rt.kv_stats.released_bytes += freed as u64;
        }
        Ok(freed)
    }

    /// Wait until nothing queued can touch a page: the engine's stream, and
    /// the legacy default stream that slot resets (`cudaMemset`) and host
    /// copies use, which a blocking stream's sync does not cover.
    pub(crate) fn kv_quiesce(&self) -> Result<(), String> {
        self.rt.kv_quiesce()
    }

    /// Let calls on `slot` back pages ahead of the rows they write, up to
    /// row `rows` (default: unbounded, i.e. `max_len` and the free budget):
    /// each call then maps the pages of a next call of its size while its
    /// kernels run.  The scheduler bounds it by what it has reserved for the
    /// slot (a prefill's prompt; nothing past a decoder's next step), so
    /// mapping ahead never takes budget it promised elsewhere.
    pub fn set_kv_ahead(&mut self, slot: usize, rows: usize) {
        if let Some(a) = self.rt.kv_ahead.get_mut(slot) {
            *a = rows;
        }
    }

    pub fn kv_stats(&self) -> KvStats {
        self.rt.kv_stats
    }

    /// Verification only (`kvpoolcheck`): swap the physical page under row
    /// `row` of `slot`'s keys in the first sparse-attention layer for a fresh
    /// one, as a growth step that remapped a live page would.
    pub fn kv_remap_for_test(&mut self, slot: usize, row: usize) -> Result<(), String> {
        self.kv_quiesce()?;
        self.runner.kv_remap_for_test(0, slot, row)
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
        let slots = self.slots();
        let max_len = self.max_len();
        let paged = self.is_paged();
        match c {
            KvPoolCorrupt::PagedMatchesBudget => {
                // the invariant itself: a pooled pool has a budget
                if !paged || self.rt.kv_budget.is_none() {
                    return Err("kvpool/paged-matches-budget: needs a pooled pool that has a budget".into());
                }
                Ok(KvPoolUndo(KvPoolUndoInner::Budget(self.rt.kv_budget.take())))
            }
            KvPoolCorrupt::KvAheadSlots => {
                if self.rt.kv_ahead.len() != slots {
                    return Err(format!(
                        "kvpool/kv-ahead-slots: kv_ahead already has {} entries for {} slots",
                        self.rt.kv_ahead.len(),
                        slots
                    ));
                }
                match self.rt.kv_ahead.pop() {
                    Some(v) => Ok(KvPoolUndo(KvPoolUndoInner::Ahead(v))),
                    None => Err("kvpool/kv-ahead-slots: kv_ahead is already empty".into()),
                }
            }
            KvPoolCorrupt::SlotVectors => {
                let seq_len = self.runner.seq_len_mut();
                if seq_len.len() != slots {
                    return Err(format!(
                        "kvpool/slot-vectors: state.seq_len already has {} entries for {} slots",
                        seq_len.len(),
                        slots
                    ));
                }
                match seq_len.pop() {
                    Some(v) => Ok(KvPoolUndo(KvPoolUndoInner::SeqLen(v))),
                    None => Err("kvpool/slot-vectors: state.seq_len is already empty".into()),
                }
            }
            KvPoolCorrupt::KvAccounting => {
                let used = self.kv_used() as i128;
                let diff =
                    self.rt.kv_stats.mapped_bytes as i128 - self.rt.kv_stats.released_bytes as i128;
                if diff != used {
                    return Err(format!(
                        "kvpool/kv-accounting: the stats already say {diff} bytes, the pool holds {used}"
                    ));
                }
                let old = self.rt.kv_stats.mapped_bytes;
                self.rt.kv_stats.mapped_bytes = old.wrapping_add(4096);
                Ok(KvPoolUndo(KvPoolUndoInner::MappedBytes(old)))
            }
            KvPoolCorrupt::KvWithinBudget => {
                let used = self.kv_used();
                if !paged || self.rt.kv_budget.is_none() {
                    return Err("kvpool/kv-within-budget: needs a pooled pool that has a budget".into());
                }
                if self.rt.kv_budget_shrunk {
                    return Err("kvpool/kv-within-budget: kv_budget_shrunk is already set, so the check is off".into());
                }
                if used == 0 {
                    return Err("kvpool/kv-within-budget: nothing is mapped, so no budget is below it".into());
                }
                if !self.rt.kv_budget.is_some_and(|b| used <= b) {
                    return Err(format!(
                        "kvpool/kv-within-budget: the budget {:?} is already below the {used} bytes mapped",
                        self.rt.kv_budget
                    ));
                }
                Ok(KvPoolUndo(KvPoolUndoInner::Budget(
                    self.rt.kv_budget.replace(used - 1),
                )))
            }
            KvPoolCorrupt::KvRowsInRange => {
                let seq_len = self.runner.seq_len_mut();
                if seq_len.is_empty() {
                    return Err("kvpool/kv-rows-in-range: state.seq_len is empty".into());
                }
                if seq_len[0] > max_len {
                    return Err(format!(
                        "kvpool/kv-rows-in-range: slot 0 already has {} positions, max_len is {}",
                        seq_len[0], max_len
                    ));
                }
                let old = seq_len[0];
                seq_len[0] = max_len + 1;
                Ok(KvPoolUndo(KvPoolUndoInner::SeqLenAt(0, old)))
            }
        }
    }

    /// Verification only: undo [`Engine::corrupt_for_test`], putting back the
    /// exact value it replaced.
    #[doc(hidden)]
    pub fn restore_for_test(&mut self, undo: KvPoolUndo) {
        match undo.0 {
            KvPoolUndoInner::Budget(v) => self.rt.kv_budget = v,
            KvPoolUndoInner::Ahead(v) => self.rt.kv_ahead.push(v),
            KvPoolUndoInner::SeqLen(v) => self.runner.seq_len_mut().push(v),
            KvPoolUndoInner::MappedBytes(v) => self.rt.kv_stats.mapped_bytes = v,
            KvPoolUndoInner::SeqLenAt(i, v) => {
                if let Some(slot) = self.runner.seq_len_mut().get_mut(i) {
                    *slot = v;
                }
            }
        }
    }

    /// Check the pooled KV cache and slot-vector invariants at a quiescent point.
    pub fn check_invariants(&self) -> Result<(), String> {
        let slots = self.slots();
        let max_len = self.max_len();
        let paged = self.is_paged();

        // 1. paged-matches-budget
        if self.rt.kv_budget.is_some() != paged {
            return Err(format!(
                "kvpool/paged-matches-budget: a pooled KV cache has budget {:?} but paged = {}",
                self.rt.kv_budget, paged
            ));
        }

        // 2. kv-ahead-slots
        if self.rt.kv_ahead.len() != slots {
            return Err(format!(
                "kvpool/kv-ahead-slots: kv_ahead has {} entries for {slots} slots",
                self.rt.kv_ahead.len()
            ));
        }

        // 3. slot-vectors (checked before indexing seq_len / the slot table below)
        self.runner.check_state_lengths(self.rt.slot_table.len())?;

        // 4. kv-accounting
        let used = self.kv_used();
        let diff = self.rt.kv_stats.mapped_bytes as i128 - self.rt.kv_stats.released_bytes as i128;
        if diff != used as i128 {
            return Err(format!(
                "kvpool/kv-accounting: kv stats say {} mapped - {} released = {diff} bytes, the pool holds {used}",
                self.rt.kv_stats.mapped_bytes, self.rt.kv_stats.released_bytes
            ));
        }

        // 5. kv-within-budget
        if let Some(b) = self.rt.kv_budget {
            if !self.rt.kv_budget_shrunk && used > b {
                return Err(format!(
                    "kvpool/kv-within-budget: KV budget {b} is below the {used} bytes already mapped"
                ));
            }
        }

        // 6. kv-rows-in-range (do NOT check kv_rows(s) <= max_len: quantised paged caches exceed max_len)
        for s in 0..slots {
            let len = self.seq_len(s);
            if len > max_len {
                return Err(format!(
                    "kvpool/kv-rows-in-range: slot {s} has {len} positions, max_len is {}",
                    max_len
                ));
            }
            if paged && self.is_slot_in_use(s) {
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
