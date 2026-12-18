//! Inkling-2's half of the speculative verify (`spec.rs` holds the shared half): the
//! short-conv state is snapshotted and rolled back, and DSpark ingests the committed rows.

use crate::forward::Engine;
use crate::spec::{Packed, RollbackOut, SpecSeq, SpecStep, VerifyModel};

pub(crate) struct Inkling2Verify;

impl VerifyModel for Inkling2Verify {
    type Saved = ();

    fn precheck(seqs: &[SpecSeq]) -> Result<(), String> {
        for q in seqs {
            let m_j = q.drafts.len() + 1;
            if m_j > crate::arch::inkling2::dspark::SWA_RING_SLACK {
                return Err(format!(
                    "inkling2 verify: sequence row count {m_j} exceeds SWA_RING_SLACK ({})",
                    crate::arch::inkling2::dspark::SWA_RING_SLACK
                ));
            }
        }
        Ok(())
    }

    fn snapshot(e: &mut Engine, seqs: &[SpecSeq], p: &Packed<'_>) -> Result<(), String> {
        let t = p.t;
        let n = seqs.len();
        {
            let (rt, i) = e.split_inkling2_mut();
            i.ensure_verify_sconv(rt, t, n)?;
            let seg = i.sconv_snapshot_bytes();
            let snap_buf = &i
                .verify_sconv
                .as_ref()
                .ok_or("missing verify_sconv record")?
                .snap_buf;
            for (j, seq) in seqs.iter().enumerate() {
                i.snapshot_sconv_at(seq.slot, &rt.stream, snap_buf, j * seg)?;
            }
        }

        Ok(())
    }

    fn rollback(
        e: &mut Engine,
        seqs: &[SpecSeq],
        p: &Packed<'_>,
        steps: &[SpecStep],
        stopped: &[bool],
        _: (),
    ) -> Result<RollbackOut, String> {
        let &Packed { offs, lens, .. } = p;
        let mut rollbacks = 0usize;
        {
            let (rt, i) = e.split_inkling2_mut();
            let seg = i.sconv_snapshot_bytes();
            let snap_buf = &i
                .verify_sconv
                .as_ref()
                .ok_or("missing verify_sconv record")?
                .snap_buf;
            for (j, seq) in seqs.iter().enumerate() {
                if stopped[j] {
                    continue;
                }
                let m_j = seq.drafts.len() + 1;
                let committed = steps[j].accepted + 1;
                i.state.seq_len[seq.slot] = lens[j] + committed;
                rt.last_rows[seq.slot] = committed;
                if committed < m_j {
                    rollbacks += 1;
                    i.rollback_sconv(seq.slot, &rt.stream, snap_buf, j * seg, offs[j], committed)?;
                }
            }
        }
        Ok(RollbackOut {
            rollbacks,
            head_rewinds: 0,
        })
    }

    fn sync(
        e: &mut Engine,
        seqs: &[SpecSeq],
        p: &Packed<'_>,
        steps: &[SpecStep],
        stopped: &[bool],
    ) -> Result<(), String> {
        let &Packed { offs, lens, .. } = p;
        {
            let (rt, i) = e.split_inkling2_mut();
            if let Some(ds) = i.drafter.get_mut::<crate::arch::inkling2::dspark::DsparkDrafter>() {
                let active: Vec<(usize, usize, usize, usize)> = seqs
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| !stopped[j])
                    .map(|(j, seq)| (seq.slot, lens[j], offs[j], steps[j].accepted + 1))
                    .collect();
                if active.len() == 1 {
                    let (slot, _, row_off, committed) = active[0];
                    let pos_dev = unsafe { (i.ws.positions.as_ptr() as *const i32).add(row_off) };
                    let slot_dev = unsafe { (i.ws.slots.as_ptr() as *const i32).add(row_off) };
                    ds.ingest_taps_range(
                        &rt.stream,
                        row_off,
                        committed,
                        pos_dev,
                        slot_dev,
                        &[(slot, row_off + committed - 1)],
                    )?;
                } else if active.len() > 1 {
                    ds.ingest_taps_packed(&rt.stream, &active)?;
                }
            }
            rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        }
        Ok(())
    }
}
