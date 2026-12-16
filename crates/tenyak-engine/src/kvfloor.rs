//! Pure per-slot KV floor policy (issue #136).
//!
//! The scheduler computes the pooled-KV floor decisions here without touching
//! the engine, CUDA or the environment: with a floor `F = kv_fresh(rows)` per
//! slot, every slot's footprint is `max(held + pre, F)` and the invariant is
//! `sum_s foot_s <= budget` unless the budget was shrunk.  A new allocation
//! needs `delta = max(commit', F) - foot_s`; evicting an idle slot gains
//! `max(0, held - F)` of shared room.  All sums are `i128`.

/// A per-slot KV floor: `rows` context rows on every slot, costing
/// `slot_bytes = kv_fresh(rows)` bytes of the pooled budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvFloor {
    pub rows: usize,
    pub slot_bytes: usize,
}

/// The pooled pool as the policy sees it: the budget, floor bytes, per-slot
/// mapped pages (`held`), unmapped prompt reservations (`pre`), occupancy and
/// idle slots in eviction order (least recently used first, slots a waiting
/// fork group wants last).
#[derive(Clone, Debug)]
pub struct PoolView<'a> {
    pub budget: usize,
    pub floor: usize,
    pub held: &'a [usize],
    pub pre: &'a [usize],
    pub in_use: &'a [bool],
    pub idle_order: &'a [usize],
}

/// One sequence's growth in a step (used by [`victim`]): held/pre pages, the
/// bytes its next step wants to map and its eligibility for preemption.
#[derive(Clone, Copy, Debug)]
pub struct SeqView {
    pub slot: usize,
    pub id: u64,
    pub eligible: bool,
    pub held: usize,
    pub pre: usize,
    pub dec_need: usize,
    pub delta: i128,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoomPlan {
    pub evict: Vec<usize>,
    pub fits: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VictimChoice {
    Preempt(usize),
    EndLength(Vec<usize>),
    Nothing,
}

/// `sum_s max(held_s + pre_s, F)` (bytes).
pub fn foot(view: &PoolView<'_>) -> i128 {
    view.held
        .iter()
        .zip(view.pre)
        .map(|(&h, &p)| (h + p).max(view.floor) as i128)
        .sum()
}

/// Signed shared room: `budget - sum foot_s` (negative when the budget was
/// shrunk below the reserved floors).
pub fn shared_free(view: &PoolView<'_>) -> i128 {
    view.budget as i128 - foot(view)
}

/// The most one slot can ever hold with every other slot at its floor.
pub fn slot_cap(view: &PoolView<'_>) -> usize {
    let slots = view.held.len();
    view.budget.saturating_sub(slots.saturating_sub(1).saturating_mul(view.floor))
}

/// `delta` for taking `slot` to new commitment `commit`: `max(commit, F) -
/// foot_slot` (signed; within-floor growth has delta 0).
pub fn delta(view: &PoolView<'_>, slot: usize, commit: usize) -> i128 {
    let foot_s = (view.held[slot] + view.pre[slot]).max(view.floor) as i128;
    commit.max(view.floor) as i128 - foot_s
}

/// Budget shared room a slot's idle eviction would gain: `max(0, held - F)`.
/// A floor keeps `F` reserved even after every page above it is released.
pub fn idle_gain(view: &PoolView<'_>, slot: usize) -> i128 {
    view.held[slot].saturating_sub(view.floor) as i128
}

/// Plan room for `wants` (`(slot, new commitment)`; a virtual slot equal to
/// the slot count is a newly admitted slot, whose foot is `F`), protecting
/// `protect`.  Fits when `sum foot + sum delta <= budget + gains`, where an
/// idle slot gains `max(0, held - F)`; all sums are `i128`.  A step that maps
/// nothing (`pre == 0` and no commitment above `held`) always fits.
pub fn room_plan(view: &PoolView<'_>, wants: &[(usize, usize)], protect: &[usize]) -> RoomPlan {
    let maps_nothing = view.pre.iter().all(|&p| p == 0)
        && wants
            .iter()
            .all(|&(slot, commit)| slot < view.held.len() && commit <= view.held[slot]);
    if maps_nothing {
        return RoomPlan { evict: Vec::new(), fits: true };
    }
    let base = foot(view);
    let mut add = 0i128;
    for &(slot, commit) in wants {
        if slot >= view.held.len() {
            add += commit.max(view.floor) as i128 - view.floor as i128;
        } else {
            add += delta(view, slot, commit);
        }
    }
    let needed = base + add;
    let budget = view.budget as i128;
    let allowed: Vec<usize> = view
        .idle_order
        .iter()
        .copied()
        .filter(|&s| {
            s < view.held.len()
                && !view.in_use.get(s).copied().unwrap_or(false)
                && !protect.contains(&s)
                && view.held[s] > 0
        })
        .collect();
    let total_budget_gain: i128 = allowed.iter().map(|&s| idle_gain(view, s)).sum();
    if needed > budget + total_budget_gain {
        return RoomPlan { evict: Vec::new(), fits: false };
    }
    let mut evict = Vec::new();
    let mut b_gain = 0i128;
    if needed > budget {
        for &s in allowed.iter() {
            let gain = idle_gain(view, s);
            if gain <= 0 {
                continue;
            }
            b_gain += gain;
            evict.push(s);
            if needed <= budget + b_gain {
                break;
            }
        }
    }
    RoomPlan { evict, fits: true }
}

/// A5: who gives up room when growth does not fit under the floor.
///
/// Competitors are live sequences holding or reserving shared room
/// (`held + pre > F`) plus growers with `delta > 0`.  With at least two
/// competitors and an eligible one, preempt the youngest eligible competitor
/// (highest id).  Otherwise end the growers with `delta > 0` with `Length`;
/// if none grew, end decoders with `dec_need > 0` (shrunk budget fallback).
pub fn victim(view: &PoolView<'_>, seqs: &[SeqView]) -> VictimChoice {
    let competitors: Vec<usize> = seqs
        .iter()
        .enumerate()
        .filter(|(_, s)| s.held + s.pre > view.floor || s.delta > 0)
        .map(|(i, _)| i)
        .collect();
    if competitors.len() >= 2 {
        if let Some(&i) = competitors
            .iter()
            .filter(|&&i| seqs[i].eligible)
            .max_by_key(|&&i| seqs[i].id)
        {
            return VictimChoice::Preempt(i);
        }
    }
    let end: Vec<usize> = seqs
        .iter()
        .enumerate()
        .filter(|(_, s)| s.delta > 0)
        .map(|(i, _)| i)
        .collect();
    if !end.is_empty() {
        return VictimChoice::EndLength(end);
    }
    let dec: Vec<usize> = seqs
        .iter()
        .enumerate()
        .filter(|(_, s)| s.dec_need > 0)
        .map(|(i, _)| i)
        .collect();
    if !dec.is_empty() {
        return VictimChoice::EndLength(dec);
    }
    VictimChoice::Nothing
}

/// A3 head-of-line bypass: with the head blocked, admit the first later
/// request in the window whose `delta == 0` (an index into `deltas`, where
/// `deltas[0]` is the head).  Returns `None` when none qualifies.
pub fn bypass(_view: &PoolView<'_>, deltas: &[i128]) -> Option<usize> {
    deltas
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, &d)| d == 0)
        .map(|(i, _)| i)
}

/// Validate a floor against the pool: rows below max_len and a budget that
/// reserves the floor on every slot.
pub fn validate(budget: usize, slots: usize, floor: KvFloor, max_len: usize) -> Result<(), String> {
    if slots == 0 {
        return Err("KV slot floor needs at least one slot".into());
    }
    if floor.rows == 0 {
        return Err("--kv-slot-floor must be at least 1 row".into());
    }
    if floor.rows >= max_len {
        return Err(format!("--kv-slot-floor {} must be below --max-len {max_len}", floor.rows));
    }
    let need = slots
        .checked_mul(floor.slot_bytes)
        .ok_or("KV floor reservation overflows usize")?;
    if budget < need {
        return Err(format!(
            "--kv-slot-floor {} needs {:.4} GiB ({} slots x {} bytes) but --kv-cache-gb gives {:.4} GiB",
            floor.rows,
            need as f64 / (1u64 << 30) as f64,
            slots,
            floor.slot_bytes,
            budget as f64 / (1u64 << 30) as f64
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view<'a>(budget: usize, floor: usize, held: &'a [usize], pre: &'a [usize], in_use: &'a [bool], idle: &'a [usize]) -> PoolView<'a> {
        PoolView { budget, floor, held, pre, in_use, idle_order: idle }
    }

    #[test]
    fn foot_shared_free_cap_delta_and_room() {
        let held = [8, 2, 0];
        let pre = [0, 4, 0];
        let in_use = [true, true, false];
        let idle = [2];
        let v = view(20, 4, &held, &pre, &in_use, &idle);
        assert_eq!(foot(&v), 8 + 6 + 4);
        assert_eq!(shared_free(&v), 20 - 18);
        assert_eq!(slot_cap(&v), 20 - 2 * 4);
        assert_eq!(delta(&v, 0, 10), 2);
        assert_eq!(delta(&v, 2, 3), 0);
        let r = room_plan(&v, &[(0, 10)], &[]);
        assert!(r.fits && r.evict.is_empty());
        let r = room_plan(&v, &[(0, 14)], &[]);
        assert!(!r.fits);
        let v24 = view(24, 4, &held, &pre, &in_use, &idle);
        let r = room_plan(&v24, &[(0, 14)], &[]);
        assert!(r.fits && r.evict.is_empty());
        // needs above both floors
        let held = [8, 0, 0];
        let pre = [0, 0, 0];
        let in_use = [true, false, false];
        let idle = [1, 2];
        let v = view(16, 4, &held, &pre, &in_use, &idle);
        assert_eq!(foot(&v), 8 + 4 + 4);
        let r = room_plan(&v, &[(0, 12)], &[]);
        assert!(!r.fits);
        let v = view(20, 4, &held, &pre, &in_use, &idle);
        let r = room_plan(&v, &[(0, 12)], &[]);
        assert!(r.fits && r.evict.is_empty());
        // idle slot with pages above the floor is evicted to gain the excess
        let held = [4, 6, 0];
        let in_use = [true, false, false];
        let idle = [1, 2];
        let v = view(16, 4, &held, &[0, 0, 0], &in_use, &idle);
        let r = room_plan(&v, &[(0, 8)], &[]);
        assert_eq!(r.evict, vec![1]);
        assert!(r.fits);
        // protected idle slots are not evicted
        let r = room_plan(&v, &[(0, 8)], &[1]);
        assert!(!r.fits && r.evict.is_empty());
    }

    #[test]
    fn shrunk_budget_zero_delta_and_maps_nothing() {
        // budget shrunk below sum foot: delta 0 still returns fits = false
        let held = [2, 4];
        let in_use = [true, true];
        let v = view(6, 4, &held, &[0, 0], &in_use, &[]);
        assert_eq!(delta(&v, 0, 3), 0);
        // within-floor growth delta 0 that still maps a page: fails on a shrunk budget
        let r = room_plan(&v, &[(0, 3)], &[]);
        assert!(!r.fits);
        // an unmapped prefill keeps the shrunk budget short even without wants
        let vp = view(6, 4, &held, &[1, 0], &[true, true], &[]);
        let r = room_plan(&vp, &[], &[]);
        assert!(!r.fits);
        // a step that maps nothing (no wants, no reservation) always fits
        let r = room_plan(&v, &[], &[]);
        assert!(r.fits);
        let r = room_plan(&v, &[(0, 2)], &[]);
        assert!(r.fits);
    }

    #[test]
    fn victim_competitor_younger_prefill_and_length_fallback() {
        let held = [8, 2, 2];
        let in_use = [true, true, true];
        let v = view(100, 4, &held, &[0, 3, 0], &in_use, &[]);
        let seqs = [
            SeqView { slot: 0, id: 10, eligible: true, held: 8, pre: 0, dec_need: 2, delta: 2 },
            SeqView { slot: 1, id: 11, eligible: true, held: 2, pre: 3, dec_need: 0, delta: 0 },
            SeqView { slot: 2, id: 12, eligible: true, held: 2, pre: 0, dec_need: 0, delta: 0 },
        ];
        // two competitors: older decoder and younger prefilling slot -> preempt younger
        assert_eq!(victim(&v, &seqs), VictimChoice::Preempt(1));
        // lone over-floor grower ends with Length, never preempted
        let seqs = [
            SeqView { slot: 0, id: 10, eligible: true, held: 8, pre: 0, dec_need: 2, delta: 2 },
            SeqView { slot: 2, id: 12, eligible: true, held: 2, pre: 0, dec_need: 0, delta: 0 },
        ];
        // competitor set is R0 only (R1 within floor, no growth) -> Length
        assert_eq!(victim(&v, &seqs), VictimChoice::EndLength(vec![0]));
        // two competitors but neither eligible (images) -> growers Length
        let seqs = [
            SeqView { slot: 0, id: 10, eligible: false, held: 8, pre: 0, dec_need: 2, delta: 2 },
            SeqView { slot: 1, id: 11, eligible: false, held: 2, pre: 3, dec_need: 0, delta: 0 },
        ];
        assert_eq!(victim(&v, &seqs), VictimChoice::EndLength(vec![0]));
        // shrunk budget with within-floor decoders: dec_need > 0 ends Length
        let held = [2, 2];
        let v = view(4, 4, &held, &[0, 0], &[true, true], &[]);
        let seqs = [
            SeqView { slot: 0, id: 1, eligible: true, held: 2, pre: 0, dec_need: 1, delta: 0 },
            SeqView { slot: 1, id: 2, eligible: true, held: 2, pre: 0, dec_need: 0, delta: 0 },
        ];
        assert_eq!(victim(&v, &seqs), VictimChoice::EndLength(vec![0]));
        assert_eq!(victim(&v, &[]), VictimChoice::Nothing);
    }

    #[test]
    fn bypass_and_validate() {
        let v = view(16, 4, &[4, 4], &[0, 0], &[true, true], &[]);
        assert_eq!(bypass(&v, &[2, 1, 0, 0]), Some(2));
        assert_eq!(bypass(&v, &[2, 1, 3]), None);
        let floor = KvFloor { rows: 128, slot_bytes: 1000 };
        assert!(validate(4000, 4, floor, 1024).is_ok());
        assert!(validate(3999, 4, floor, 1024).is_err());
        assert!(validate(4000, 4, KvFloor { rows: 0, slot_bytes: 0 }, 1024).is_err());
        assert!(validate(4000, 4, KvFloor { rows: 1024, slot_bytes: 1000 }, 1024).is_err());
    }



    #[test]
    fn slot_cap_admission_boundaries_and_shared_free_zero() {
        // slots=3, F=4, budget=14 -> slot_cap = 14 - 2*4 = 6
        let held = [4, 4, 4];
        let pre = [0, 0, 0];
        let in_use = [true, true, true];
        let v = view(14, 4, &held, &pre, &in_use, &[]);
        assert_eq!(slot_cap(&v), 6);
        // shared_free = 14 - 12 = 2; a new slot of need 4 (delta 0) fits
        assert_eq!(shared_free(&v), 2);
        let r = room_plan(&v, &[(3, 4)], &[]);
        assert!(r.fits && r.evict.is_empty());
        // need 6 (delta 2) fits exactly; need 7 does not
        assert!(room_plan(&v, &[(3, 6)], &[]).fits);
        assert!(!room_plan(&v, &[(3, 7)], &[]).fits);
        // A request with kv_fresh(len+K+1) <= F always admits with shared_free=0
        let held2 = [6, 4, 4];
        let v2 = view(14, 4, &held2, &[0, 0, 0], &in_use, &[]);
        assert_eq!(shared_free(&v2), 0);
        assert!(room_plan(&v2, &[(3, 4)], &[]).fits);
        // a page past F crosses the documented edge and needs shared room
        assert!(!room_plan(&v2, &[(3, 5)], &[]).fits);
        let held3 = [5, 4, 4];
        let v3 = view(14, 4, &held3, &[0, 0, 0], &in_use, &[]);
        assert!(room_plan(&v3, &[(3, 5)], &[]).fits);
    }

    #[test]
    fn within_floor_growth_and_prefill_footprint() {
        // long slot 0 exhausted shared room; within-floor slot 1 grows delta 0
        let held = [10, 2, 4];
        let pre = [0, 0, 0];
        let in_use = [true, true, true];
        let v = view(18, 4, &held, &pre, &in_use, &[]);
        // foot = 10 + 4 + 4 = 18, shared_free = 0
        assert_eq!(foot(&v), 18);
        assert_eq!(shared_free(&v), 0);
        assert_eq!(delta(&v, 1, 3), 0);
        assert!(room_plan(&v, &[(1, 3)], &[]).fits);
        // a prefilling slot with held <= F < held + pre counts in foot and is
        // not double-counted
        let held = [4, 1];
        let pre = [0, 5];
        let v = view(10, 4, &held, &pre, &[true, true], &[]);
        // foot = max(4,4) + max(6,4) = 10
        assert_eq!(foot(&v), 10);
        assert_eq!(shared_free(&v), 0);
    }

    #[test]
    fn idle_eviction_gain_and_protection_with_floors() {
        // idle slot 1 holds 6, floor 4: gain = 2, not 6
        let held = [6, 6, 0];
        let pre = [0, 0, 0];
        let in_use = [true, false, false];
        let idle = [1, 2];
        let v = view(16, 4, &held, &pre, &in_use, &idle);
        // foot = 6 + 6 + 4 = 16; add want slot 0 commit 7 -> delta 1
        let r = room_plan(&v, &[(0, 7)], &[]);
        // needed = foot(16) + delta(1) = 17; budget 16 + total gain 2 = 18 ->
        // fits by evicting slot 1
        assert!(r.fits);
        assert_eq!(r.evict, vec![1]);
        // protect slot 1: no gain -> fails
        let r = room_plan(&v, &[(0, 7)], &[1]);
        assert!(!r.fits);
        // within-floor growth of idle? virtual new slot need <= F at full floor
        let held = [4, 0, 0];
        let v2 = view(12, 4, &held, &[0, 0, 0], &[true, false, false], &[1, 2]);
        assert!(room_plan(&v2, &[(3, 4)], &[]).fits);
    }

    #[test]
    fn fork_room_preserves_other_floors_and_clamps_at_slot_cap() {
        // 3 slots, F=4, budget=14, slot_cap=6. dst=1 has held=1, commit=5 ->
        // delta=1; protect src=0 and dst=1; slot 2 idle at floor cannot give
        // up its floor; budget has shared_free=14-(4+4+4)=2 -> fits.
        let held = [4, 1, 4];
        let pre = [0, 0, 0];
        let in_use = [true, true, false];
        let idle = [2];
        let v = view(14, 4, &held, &pre, &in_use, &idle);
        let r = room_plan(&v, &[(1, 5)], &[0, 1]);
        assert!(r.fits, "delta 1 fits in shared_free 2");
        assert_eq!(delta(&v, 1, 5), 1);
        // commit above slot_cap (7 > 6) cannot fit even with idle gains
        let r = room_plan(&v, &[(1, 7)], &[0, 1]);
        assert!(!r.fits);
        // n>1 fork room for dst with src protected still sees another idle
        let held = [4, 4, 0];
        let in_use = [true, false, false];
        let idle = [1, 2];
        let v = view(16, 4, &held, &[0, 0, 0], &in_use, &idle);
        // dst=1 grows 4->8 (commit 8): delta 4; budget 16, foot 12, shared 4
        let r = room_plan(&v, &[(1, 8)], &[0, 1]);
        assert!(r.fits);
        // now budget 15: shared 3, need 4, no idle gain (floor keeps 4) -> false
        let v = view(15, 4, &held, &[0, 0, 0], &in_use, &idle);
        let r = room_plan(&v, &[(1, 8)], &[0, 1]);
        assert!(!r.fits);
    }

    #[test]
    fn bypass_picks_first_zero_delta_in_window_only() {
        let v = view(16, 4, &[4, 4], &[0, 0], &[true, true], &[]);
        assert_eq!(bypass(&v, &[1, 2, 3]), None);
        assert_eq!(bypass(&v, &[1, 2, 0, 3, 0]), Some(2));
    }

    #[test]
    fn random_operations_keep_floor_invariant() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        let floor = 64usize;
        let slots = 4usize;
        let budget = 16 * floor;
        for case in 0..200 {
            let mut held = vec![floor; slots];
            let mut pre = vec![0usize; slots];
            let mut in_use = vec![true; slots];
            for _step in 0..50 {
                // random operation: release an idle slot, evict, grow within
                // floor, admit a new slot, or fork dst
                let op = rnd() % 5;
                let s = rnd() % slots;
                match op {
                    0 => { // release
                        in_use[s] = false;
                        pre[s] = 0;
                        if rnd() % 2 == 0 { held[s] = 0; }
                    }
                    1 => { // grow decoder
                        let add = if rnd() % 2 == 0 { 0 } else { rnd() % (floor + 1) };
                        let commit = held[s] + add;
                        let want = [(s, commit)];
                        let v = PoolView { budget, floor, held: &held, pre: &pre, in_use: &in_use, idle_order: &[] };
                        // idle slots in LRU order: indices not in use
                        let idle: Vec<usize> = (0..slots).filter(|&i| !in_use[i] && held[i] > 0).collect();
                        let v = PoolView { idle_order: &idle, ..v };
                        let plan = room_plan(&v, &want, &[]);
                        if plan.fits {
                            for e in plan.evict { held[e] = 0; pre[e] = 0; }
                            held[s] = commit;
                        }
                    }
                    2 => { // admit into an idle slot with need <= floor
                        let need = rnd() % (floor + 1);
                        let want = [(slots, need)];
                        let idle: Vec<usize> = (0..slots).filter(|&i| !in_use[i] && held[i] > 0).collect();
                        let v = PoolView { budget, floor, held: &held, pre: &pre, in_use: &in_use, idle_order: &idle };
                        if room_plan(&v, &want, &[]).fits {
                            if let Some(&i) = idle.first() { if !in_use[i] {
                                // find any idle index to occupy
                                if let Some(pos) = (0..slots).find(|&i| !in_use[i]) {
                                    in_use[pos] = true; held[pos] = need.max(held[pos]);
                                }}
                            }
                        }
                    }
                    3 => { // start prefill reservation on a slot
                        let p = rnd() % floor;
                        pre[s] = if in_use[s] { p } else { 0 };
                    }
                    _ => { // fork into idle dst
                        let dst = (0..slots).find(|&i| !in_use[i] && held[i] > 0).unwrap_or(s);
                        let commit = held[dst] + rnd() % (floor / 2 + 1);
                        let idle: Vec<usize> = (0..slots).filter(|&i| !in_use[i] && held[i] > 0 && i != dst).collect();
                        let v = PoolView { budget, floor, held: &held, pre: &pre, in_use: &in_use, idle_order: &idle };
                        let plan = room_plan(&v, &[(dst, commit)], &[]);
                        if plan.fits {
                            for e in plan.evict { held[e] = 0; pre[e] = 0; in_use[e] = false; }
                            held[dst] = commit;
                        }
                    }
                }
                let foot: usize = (0..slots).map(|i| (held[i] + pre[i]).max(floor)).sum();
                assert!(foot <= budget, "case {case}: invariant foot={foot} budget={budget} held={held:?} pre={pre:?}");
            }
        }
    }


    #[test]
    fn budget_eviction_skips_below_floor_idle_slots() {
        // slots [live 8, idle below floor 3, idle over floor 6], F=4,
        // budget=16: foot = 8 + 4 + 6 = 18? use budget 18 so foot 18
        // want slot 0 commit 9 (+1); foot=18, budget=18, need gain 1; only
        // slot 2 (gain 6-4=2) can give room; slot 1 held 3 <= F gives 0.
        let held = [8usize, 3, 6];
        let pre = [0usize, 0, 0];
        let in_use = [true, false, false];
        let idle = [1, 2];
        let v = view(18, 4, &held, &pre, &in_use, &idle);
        let r = room_plan(&v, &[(0, 9)], &[]);
        assert!(r.fits);
        assert_eq!(r.evict, vec![2], "a below-floor idle slot must not be evicted for zero budget gain");
        // zero-gain loop: budget 18, only below-floor slot idle and want +1
        let idle = [1];
        let v = view(18, 4, &held, &pre, &in_use, &idle);
        let r = room_plan(&v, &[(0, 9)], &[]);
        assert!(!r.fits);
        assert!(r.evict.is_empty());
    }

    #[test]
    fn thousand_step_floor_simulation_has_no_preempt_readmit_loop() {
        // Two slots, floor 8, budget 24 (slot_cap 16).  Four requests decode
        // in turn; whenever both hold shared room the younger is preempted and
        // re-admitted after the older finishes.  The 1,000-step bound must not
        // see a request preempted/re-admitted endlessly.
        let floor = 8usize;
        let slots = 2usize;
        let budget = 24usize;
        struct Seq { id: u64, slot: usize, held: usize, left: usize }
        let mut live: Vec<Seq> = Vec::new();
        let mut pending: std::collections::VecDeque<u64> = (0..4u64).collect();
        let mut left: std::collections::BTreeMap<u64, usize> = (0..4u64).map(|id| (id, 20)).collect();
        let mut preempted = std::collections::BTreeMap::new();
        let mut finished = 0usize;
        let mut preemptions = 0usize;
        for _step in 0..1000 {
            if finished == 4 {
                break;
            }
            // admit pending into a free slot when it fits at its floor
            while let Some(&id) = pending.front() {
                if live.len() >= slots {
                    break;
                }
                let slot = (0..slots).find(|&s| !live.iter().any(|l| l.slot == s)).unwrap();
                let held: Vec<usize> = (0..slots).map(|s| live.iter().find(|l| l.slot == s).map_or(0, |l| l.held)).collect();
                let in_use: Vec<bool> = (0..slots).map(|s| live.iter().any(|l| l.slot == s)).collect();
                let idle: Vec<usize> = Vec::new();
                let v = PoolView { budget, floor, held: &held, pre: &[0; 2], in_use: &in_use, idle_order: &idle };
                if !room_plan(&v, &[(slots, floor)], &[]).fits {
                    break;
                }
                pending.pop_front();
                live.push(Seq { id, slot, held: floor, left: left[&id] });
                preempted.entry(id).or_insert(0usize);
            }
            // decode each live sequence one step
            let mut idx = 0;
            while idx < live.len() {
                let held: Vec<usize> = (0..slots).map(|s| live.iter().find(|l| l.slot == s).map_or(0, |l| l.held)).collect();
                let in_use: Vec<bool> = (0..slots).map(|s| live.iter().any(|l| l.slot == s)).collect();
                let idle: Vec<usize> = (0..slots).filter(|&s| !in_use[s] && held[s] > 0).collect();
                let v = PoolView { budget, floor, held: &held, pre: &[0; 2], in_use: &in_use, idle_order: &idle };
                let commit = live[idx].held + 1;
                let want = [(live[idx].slot, commit)];
                let plan = room_plan(&v, &want, &[]);
                if plan.fits {
                    live[idx].held = commit;
                    live[idx].left -= 1;
                    if live[idx].left == 0 {
                        let done = live.remove(idx);
                        *left.get_mut(&done.id).unwrap() = 0;
                        finished += 1;
                    } else {
                        idx += 1;
                    }
                    continue;
                }
                // victim choice from the current live set
                let seqs: Vec<SeqView> = live.iter().map(|l| {
                    let h = held[l.slot];
                    SeqView {
                        slot: l.slot,
                        id: l.id,
                        eligible: true,
                        held: h,
                        pre: 0,
                        dec_need: 1,
                        delta: 0,
                    }
                }).collect();
                // only the current sequence is growing; others have delta 0
                let vgrow = PoolView { budget, floor, held: &held, pre: &[0; 2], in_use: &in_use, idle_order: &idle };
                let choice = {
                    let mut sv = seqs.clone();
                    for (i, s) in sv.iter_mut().enumerate() {
                        s.delta = if i == idx { delta(&vgrow, s.slot, s.held + 1) } else { 0 };
                    }
                    victim(&vgrow, &sv)
                };
                match choice {
                    VictimChoice::Preempt(i) => {
                        let done = live.remove(i);
                        *preempted.entry(done.id).or_insert(0) += 1;
                        preemptions += 1;
                        pending.push_back(done.id);
                        if i < idx { idx -= 1; }
                    }
                    VictimChoice::EndLength(vs) => {
                        for i in vs.into_iter().rev() {
                            let done = live.remove(i);
                            *left.get_mut(&done.id).unwrap() = 0;
                            finished += 1;
                            if i < idx { idx -= 1; }
                        }
                    }
                    VictimChoice::Nothing => { idx += 1; }
                }
            }
            assert!(preemptions < 1000, "preemption loop");
        }
        assert_eq!(finished, 4, "all requests must finish within the 1000-step bound");
        assert!(preemptions > 0, "workload should exercise preemption once");
        assert!(preemptions < 100, "preemption loop: {preemptions}");
        for (id, n) in preempted {
            assert!(n < 20, "request {id} preempted {n} times: loop");
        }
    }

}
