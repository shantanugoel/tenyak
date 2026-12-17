//! The sequence-slot lifecycle (#123): which slots are free, live or kept, and the one
//! driver behind `Engine`'s `new_sequence`, `claim_sequence`, `free_sequence` and
//! `release_sequence`.  The per-slot state belongs to its owners (the model's state pool
//! and the drafter), which implement [`SlotState`].

use crate::runner::SlotReset;

/// What a slot holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotStatus {
    /// No sequence.
    Free,
    /// A sequence owns it.
    Live,
    /// Released with its length and state, for the prefix cache to resume.  Allocation
    /// treats it as free.
    Kept,
}

/// The status of every slot.
pub(crate) struct SlotTable {
    status: Vec<SlotStatus>,
}

impl SlotTable {
    pub(crate) fn new(slots: usize) -> Self {
        Self { status: vec![SlotStatus::Free; slots] }
    }

    pub(crate) fn len(&self) -> usize {
        self.status.len()
    }

    pub(crate) fn is_live(&self, slot: usize) -> bool {
        self.status[slot] == SlotStatus::Live
    }

    /// The lowest slot a new sequence may take.
    fn first_not_live(&self) -> Option<usize> {
        self.status.iter().position(|s| *s != SlotStatus::Live)
    }

    fn take(&mut self, slot: usize) -> Result<(), String> {
        if self.is_live(slot) {
            return Err(format!("slot {slot} is in use"));
        }
        self.status[slot] = SlotStatus::Live;
        Ok(())
    }

    fn free(&mut self, slot: usize) {
        self.status[slot] = SlotStatus::Free;
    }

    fn release(&mut self, slot: usize) {
        self.status[slot] = SlotStatus::Kept;
    }

    /// The invariant checks' undo handle: whether `slot` was live before it was set.
    pub(crate) fn set_live_for_test(&mut self, slot: usize, live: bool) -> Option<bool> {
        self.status.get_mut(slot).map(|s| {
            let was = *s == SlotStatus::Live;
            *s = if live { SlotStatus::Live } else { SlotStatus::Free };
            was
        })
    }
}

/// What a claim needs to know beyond the slot.
pub(crate) struct SlotCx {
    /// The token an n-gram context starts from.
    pub eos: u64,
}

/// How much device state a reset clears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResetScope {
    /// Everything.
    All,
    /// Only what is not addressed by position.
    State,
}

/// One owner of per-slot state (a state pool, a drafter).
pub(crate) trait SlotState {
    /// Host bookkeeping for a slot a sequence takes; with `keep` it resumes where it was.
    fn claim(&mut self, slot: usize, keep: bool, cx: &SlotCx);
    /// Clear the slot's device state.
    fn reset(&mut self, slot: usize, scope: ResetScope) -> Result<(), String>;
    /// Host bookkeeping for a slot that is freed.
    fn free(&mut self, slot: usize);
}

/// What the driver needs from its host: `Engine`, or a recorder in the tests.  The
/// `parts_*` calls run on the state pool first, then on the drafter.
pub(crate) trait SlotOps {
    fn table(&mut self) -> &mut SlotTable;
    fn cx(&self) -> SlotCx;
    /// Unmap every pooled KV page the slot holds.
    fn kv_release_all(&mut self, slot: usize) -> Result<(), String>;
    fn parts_claim(&mut self, slot: usize, keep: bool, cx: &SlotCx);
    fn parts_reset(&mut self, slot: usize, scope: ResetScope) -> Result<(), String>;
    fn parts_free(&mut self, slot: usize);
    /// The model's own host state that a claim that reset the slot starts over.
    fn after_claim_reset(&mut self, slot: usize);
    fn zero_last_rows(&mut self, slot: usize);
}

/// A sequence in the lowest slot that is not live, with everything cleared.
pub(crate) fn new_sequence(o: &mut impl SlotOps) -> Result<usize, String> {
    let slot = o.table().first_not_live().ok_or("no free sequence slot")?;
    o.table().take(slot)?;
    let cx = o.cx();
    o.parts_claim(slot, false, &cx);
    let res = o.kv_release_all(slot).and_then(|()| o.parts_reset(slot, ResetScope::All));
    if let Err(e) = res {
        free(o, slot);
        return Err(e);
    }
    o.zero_last_rows(slot);
    Ok(slot)
}

/// A sequence in a chosen slot, clearing as much of its state as `reset` says.  The caller
/// checks the range.
pub(crate) fn claim(o: &mut impl SlotOps, slot: usize, reset: SlotReset) -> Result<(), String> {
    o.table().take(slot)?;
    let cx = o.cx();
    o.parts_claim(slot, reset == SlotReset::Keep, &cx);
    let scope = match reset {
        SlotReset::All => ResetScope::All,
        SlotReset::State => ResetScope::State,
        SlotReset::Keep => return Ok(()),
    };
    if let Err(e) = o.parts_reset(slot, scope) {
        free(o, slot);
        return Err(e);
    }
    o.after_claim_reset(slot);
    o.zero_last_rows(slot);
    Ok(())
}

/// Give a slot back; its length goes to zero.
pub(crate) fn free(o: &mut impl SlotOps, slot: usize) {
    o.table().free(slot);
    o.parts_free(slot);
}

/// Give a slot back but keep its length and state.
pub(crate) fn release(o: &mut impl SlotOps, slot: usize) {
    o.table().release(slot);
}

#[cfg(test)]
mod tests {
    use super::*;

    const EOS: u64 = 7;

    /// Logs every call; `seq_len` stands in for a pool's per-slot length.
    struct Recorder {
        table: SlotTable,
        log: Vec<String>,
        seq_len: Vec<usize>,
        fail_reset: bool,
        fail_release: bool,
    }

    impl Recorder {
        fn new(slots: usize) -> Self {
            Self {
                table: SlotTable::new(slots),
                log: Vec::new(),
                seq_len: vec![0; slots],
                fail_reset: false,
                fail_release: false,
            }
        }

        fn take_log(&mut self) -> Vec<String> {
            std::mem::take(&mut self.log)
        }

        fn status(&self) -> Vec<SlotStatus> {
            self.table.status.clone()
        }
    }

    impl SlotOps for Recorder {
        fn table(&mut self) -> &mut SlotTable {
            &mut self.table
        }
        fn cx(&self) -> SlotCx {
            SlotCx { eos: EOS }
        }
        fn kv_release_all(&mut self, slot: usize) -> Result<(), String> {
            self.log.push(format!("kv_release_all {slot}"));
            if self.fail_release {
                return Err("release failed".into());
            }
            Ok(())
        }
        fn parts_claim(&mut self, slot: usize, keep: bool, cx: &SlotCx) {
            self.log.push(format!("claim {slot} keep={keep} eos={}", cx.eos));
            if !keep {
                self.seq_len[slot] = 0;
            }
        }
        fn parts_reset(&mut self, slot: usize, scope: ResetScope) -> Result<(), String> {
            self.log.push(format!("reset {slot} {scope:?}"));
            if self.fail_reset {
                return Err("reset failed".into());
            }
            Ok(())
        }
        fn parts_free(&mut self, slot: usize) {
            self.log.push(format!("free {slot}"));
            self.seq_len[slot] = 0;
        }
        fn after_claim_reset(&mut self, slot: usize) {
            self.log.push(format!("after_claim_reset {slot}"));
        }
        fn zero_last_rows(&mut self, slot: usize) {
            self.log.push(format!("zero_last_rows {slot}"));
        }
    }

    use SlotStatus::{Free, Kept, Live};

    #[test]
    fn a_fresh_sequence_releases_pages_then_resets_everything() {
        let mut r = Recorder::new(2);
        assert_eq!(new_sequence(&mut r), Ok(0));
        assert_eq!(r.take_log(), ["claim 0 keep=false eos=7", "kv_release_all 0", "reset 0 All", "zero_last_rows 0"]);
        assert_eq!(r.status(), [Live, Free]);
    }

    #[test]
    fn a_cached_admit_keeps_everything() {
        let mut r = Recorder::new(2);
        new_sequence(&mut r).unwrap();
        release(&mut r, 0);
        r.take_log();
        assert_eq!(claim(&mut r, 0, SlotReset::Keep), Ok(()));
        assert_eq!(r.take_log(), ["claim 0 keep=true eos=7"]);
        assert_eq!(r.status(), [Live, Free]);
    }

    #[test]
    fn a_partial_reset_clears_only_the_state() {
        let mut r = Recorder::new(2);
        assert_eq!(claim(&mut r, 1, SlotReset::State), Ok(()));
        assert_eq!(
            r.take_log(),
            ["claim 1 keep=false eos=7", "reset 1 State", "after_claim_reset 1", "zero_last_rows 1"]
        );
        assert_eq!(r.status(), [Free, Live]);
    }

    #[test]
    fn a_full_claim_resets_everything() {
        let mut r = Recorder::new(2);
        assert_eq!(claim(&mut r, 0, SlotReset::All), Ok(()));
        assert_eq!(
            r.take_log(),
            ["claim 0 keep=false eos=7", "reset 0 All", "after_claim_reset 0", "zero_last_rows 0"]
        );
        assert_eq!(r.status(), [Live, Free]);
    }

    #[test]
    fn a_released_slot_resumes_with_its_length() {
        let mut r = Recorder::new(2);
        new_sequence(&mut r).unwrap();
        r.seq_len[0] = 5;
        r.take_log();
        release(&mut r, 0);
        assert!(r.take_log().is_empty(), "release touches no state");
        assert_eq!(r.status(), [Kept, Free]);
        assert!(!r.table.is_live(0));
        claim(&mut r, 0, SlotReset::Keep).unwrap();
        assert_eq!(r.seq_len[0], 5);
    }

    #[test]
    fn a_fork_claims_a_free_slot_and_keeps_what_was_copied() {
        let mut r = Recorder::new(2);
        r.seq_len[1] = 3;
        assert_eq!(claim(&mut r, 1, SlotReset::Keep), Ok(()));
        assert_eq!(r.take_log(), ["claim 1 keep=true eos=7"]);
        assert_eq!(r.seq_len[1], 3);
        assert_eq!(r.status(), [Free, Live]);
    }

    #[test]
    fn a_released_slot_is_reused_from_scratch() {
        let mut r = Recorder::new(2);
        new_sequence(&mut r).unwrap();
        new_sequence(&mut r).unwrap();
        r.seq_len[0] = 9;
        release(&mut r, 0);
        r.take_log();
        assert_eq!(new_sequence(&mut r), Ok(0));
        assert_eq!(r.take_log(), ["claim 0 keep=false eos=7", "kv_release_all 0", "reset 0 All", "zero_last_rows 0"]);
        assert_eq!(r.seq_len[0], 0);
        assert_eq!(new_sequence(&mut r), Err("no free sequence slot".to_string()));
    }

    #[test]
    fn a_failed_release_or_reset_frees_the_slot() {
        let mut r = Recorder::new(2);
        r.fail_reset = true;
        assert_eq!(new_sequence(&mut r), Err("reset failed".to_string()));
        assert_eq!(r.take_log(), ["claim 0 keep=false eos=7", "kv_release_all 0", "reset 0 All", "free 0"]);
        assert_eq!(r.status(), [Free, Free]);
        assert_eq!(claim(&mut r, 1, SlotReset::State), Err("reset failed".to_string()));
        assert_eq!(r.take_log(), ["claim 1 keep=false eos=7", "reset 1 State", "free 1"]);
        assert_eq!(r.status(), [Free, Free]);
        r.fail_release = true;
        assert_eq!(new_sequence(&mut r), Err("release failed".to_string()));
        assert_eq!(r.take_log(), ["claim 0 keep=false eos=7", "kv_release_all 0", "free 0"]);
        assert_eq!(r.status(), [Free, Free]);
    }

    #[test]
    fn a_live_slot_cannot_be_claimed() {
        let mut r = Recorder::new(1);
        new_sequence(&mut r).unwrap();
        r.take_log();
        for reset in [SlotReset::All, SlotReset::State, SlotReset::Keep] {
            assert_eq!(claim(&mut r, 0, reset), Err("slot 0 is in use".to_string()));
        }
        assert!(r.take_log().is_empty());
        assert_eq!(r.status(), [Live]);
    }

    #[test]
    fn only_a_new_sequence_releases_pooled_pages_and_before_its_reset() {
        let mut r = Recorder::new(4);
        new_sequence(&mut r).unwrap();
        let log = r.take_log();
        let at = |what: &str| log.iter().position(|l| l.starts_with(what)).unwrap_or_else(|| panic!("{what}: {log:?}"));
        assert!(at("kv_release_all") < at("reset "), "{log:?}");
        for (slot, reset) in [(1, SlotReset::All), (2, SlotReset::State), (3, SlotReset::Keep)] {
            claim(&mut r, slot, reset).unwrap();
        }
        assert!(!r.take_log().iter().any(|l| l.starts_with("kv_release_all")));
    }

    #[test]
    fn free_and_kept_are_interchangeable() {
        for status in [Free, Kept] {
            let mut t = SlotTable { status: vec![Live, status] };
            assert!(!t.is_live(1), "{status:?}");
            assert_eq!(t.first_not_live(), Some(1), "{status:?}");
            assert_eq!(t.take(1), Ok(()), "{status:?}");
            // the invariant checks' flip and undo leaves a kept slot free: allocation is the same
            let mut t = SlotTable { status: vec![status] };
            assert_eq!(t.set_live_for_test(0, true), Some(false));
            assert_eq!(t.set_live_for_test(0, false), Some(true));
            assert!(!t.is_live(0));
            assert_eq!(t.first_not_live(), Some(0));
        }
    }
}
