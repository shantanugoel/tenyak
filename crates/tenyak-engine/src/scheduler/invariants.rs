use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::fork::ForkChild;
use super::Scheduler;

impl Scheduler {
    /// Check the engine, scheduler, prefix cache, and prefix store invariants
    /// at a quiescent point (between `step()` calls, never mid-operation).
    /// Returns the first violation as `"<owner>/<invariant-id>: <detail>"`.
    pub fn check_invariants(&self) -> Result<(), String> {
        self.engine.check_invariants()?;

        let slots = self.engine.slots();

        // 1. in-use-has-live
        for l in &self.live {
            if l.slot >= slots {
                return Err(format!(
                    "scheduler/in-use-has-live: slot {} is held by request {} but is out of range ({slots} slots)",
                    l.slot, l.id
                ));
            }
            if !self.engine.is_slot_in_use(l.slot) {
                return Err(format!(
                    "scheduler/in-use-has-live: slot {} is held by request {} but in_use is false",
                    l.slot, l.id
                ));
            }
        }
        for s in 0..slots {
            if self.engine.is_slot_in_use(s) && !self.live.iter().any(|l| l.slot == s) {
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
                            snap.buf.as_ref().map_or(0, |b| b.bytes())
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

        // 11. kv-floor-valid / kv-floor-reserved (issue #136)
        if let Some(floor) = self.kv_floor {
            let slots = self.engine.slots();
            let Some(budget) = self.engine.kv_budget() else {
                return Err("scheduler/kv-floor-valid: a KV slot floor is set on a dense KV cache".into());
            };
            // The reserved check comes first: the corruption test raises
            // `slot_bytes` host-side to trip this invariant specifically.
            if !self.engine.kv_budget_shrunk() {
                let (held, pre, in_use, idle) = self.kv_pool_components();
                let view = self.kv_view(Some(floor), &held, &pre, &in_use, &idle, 0);
                let sum = crate::kvfloor::foot(&view);
                if sum > budget as i128 {
                    return Err(format!(
                        "scheduler/kv-floor-reserved: floors reserve {sum} bytes of a {budget}-byte budget"
                    ));
                }
            }
            if crate::kvfloor::validate(budget, slots, floor, self.engine.max_len()).is_err()
                || floor.slot_bytes != self.engine.kv_fresh(floor.rows)
            {
                return Err(format!(
                    "scheduler/kv-floor-valid: floor rows={} slot_bytes={} is invalid for {slots} slots, budget {budget}",
                    floor.rows, floor.slot_bytes
                ));
            }
        }

        // 11b. kv-budget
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
    /// `scheduler/kv-floor-reserved`: raise the floor's `slot_bytes`
    /// host-side so the reserved floors exceed the budget.
    KvFloorReserved,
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
    KvFloorSlotBytes(usize),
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
                let slots = self.engine.slots();
                // the invariant itself: every slot in use is held by a live request
                if (0..slots).any(|s| {
                    self.engine.is_slot_in_use(s) && !self.live.iter().any(|l| l.slot == s)
                }) {
                    return Err("scheduler/in-use-has-live: a slot is already in use with no live request".into());
                }
                // an idle slot whose seq_len keeps kvpool/kv-rows-in-range passing
                let pick = (0..slots).find(|&s| {
                    !self.engine.is_slot_in_use(s)
                        && !self.live.iter().any(|l| l.slot == s)
                        && self.engine.seq_len(s) <= self.engine.kv_rows(s)
                });
                let Some(s) = pick else {
                    return Err("scheduler/in-use-has-live: no idle slot with its rows backed".into());
                };
                let old = self.engine.set_slot_in_use_for_test(s, true).unwrap_or(false);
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
                let old_in_use = self.engine.set_slot_in_use_for_test(old_slot, false).unwrap_or(false);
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
                let slots = self.engine.slots();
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
                let old = self.engine.set_kv_budget_for_test(Some(used));
                Ok(SchedulerUndo(SchedulerUndoInner::Budget(old)))
            }
            SchedulerCorrupt::KvFloorReserved => {
                let Some(floor) = self.kv_floor.as_mut() else {
                    return Err("scheduler/kv-floor-reserved: no KV slot floor is set".into());
                };
                if self.engine.kv_budget().is_none() {
                    return Err("scheduler/kv-floor-reserved: the KV cache is not pooled".into());
                }
                if self.engine.kv_budget_shrunk() {
                    return Err("scheduler/kv-floor-reserved: kv_budget_shrunk is already set, so the check is off".into());
                }
                let budget = self.engine.kv_budget().unwrap_or(0);
                let old = floor.slot_bytes;
                floor.slot_bytes = budget.saturating_add(1);
                Ok(SchedulerUndo(SchedulerUndoInner::KvFloorSlotBytes(old)))
            }
        }
    }

    /// Verification only: undo [`Scheduler::corrupt_for_test`], putting back
    /// the exact value it replaced.
    #[doc(hidden)]
    pub fn restore_for_test(&mut self, undo: SchedulerUndo) {
        match undo.0 {
            SchedulerUndoInner::InUse(s, v) => {
                self.engine.set_slot_in_use_for_test(s, v);
            }
            SchedulerUndoInner::LiveSlot { index, slot, in_use } => {
                if let Some(l) = self.live.get_mut(index) {
                    l.slot = slot;
                }
                self.engine.set_slot_in_use_for_test(slot, in_use);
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
            SchedulerUndoInner::Budget(v) => {
                self.engine.set_kv_budget_for_test(v);
            }
            SchedulerUndoInner::KvFloorSlotBytes(v) => {
                if let Some(floor) = self.kv_floor.as_mut() {
                    floor.slot_bytes = v;
                }
            }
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
