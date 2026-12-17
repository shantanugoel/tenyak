//! Qwen4's half of the speculative verify (`spec.rs` holds the shared half): the recurrent
//! state is snapshotted and the accepted rows replayed from the verify's record, and the MTP
//! head is rewound past rows it did not draft and then filled.

use crate::forward::Engine;
use crate::spec::{Packed, RollbackOut, SpecSeq, SpecStep, VerifyModel};

pub(crate) struct Qwen4Verify;

impl VerifyModel for Qwen4Verify {
    /// Each sequence's n-gram context before the verify.
    type Saved = Vec<Vec<u64>>;

    fn snapshot(e: &mut Engine, seqs: &[SpecSeq], p: &Packed<'_>) -> Result<Self::Saved, String> {
        let t = p.t;
        let n = seqs.len();
        e.ensure_snap_segments(n)?;
        let ctxs: Vec<Vec<u64>> = {
            let (rt, q) = e.split_qwen4();
            if let Some(snap_buf) = rt.snap_buf.as_ref() {
                for (j, seq) in seqs.iter().enumerate() {
                    q.state
                        .snapshot_at(seq.slot, &rt.stream, snap_buf, j * rt.snap_seg, false)?;
                }
            }
            seqs.iter()
                .map(|seq| q.state.ngram_ctx[seq.slot].clone())
                .collect()
        };
        {
            let (rt, q) = e.split_qwen4_mut();
            q.ensure_spec_record(rt, t)?;
        }
        Ok(ctxs)
    }

    fn rollback(
        e: &mut Engine,
        seqs: &[SpecSeq],
        p: &Packed<'_>,
        steps: &[SpecStep],
        stopped: &[bool],
        ctxs: Self::Saved,
    ) -> Result<RollbackOut, String> {
        let &Packed {
            toks, offs, lens, ..
        } = p;
        let mut segs: Vec<crate::forward::ReplaySeg> = Vec::new();
        {
            let (rt, q) = e.split_qwen4();
            for (j, seq) in seqs.iter().enumerate() {
                let acc = steps[j].accepted;
                if stopped[j] || acc == seq.drafts.len() {
                    continue;
                }
                if let Some(snap_buf) = rt.snap_buf.as_ref() {
                    crate::state::Qwen4StateSnapshot::restore_at(
                        &q.state,
                        seq.slot,
                        &rt.stream,
                        snap_buf,
                        j * rt.snap_seg,
                    )?;
                }
                segs.push(crate::forward::ReplaySeg {
                    slot: seq.slot,
                    pos0: lens[j],
                    r0: offs[j],
                    n: acc + 1,
                });
            }
        }
        let rollbacks = segs.len();
        {
            let (rt, q) = e.split_qwen4_mut();
            q.replay_multi(rt, &segs)?;
        }
        for (j, seq) in seqs.iter().enumerate() {
            let acc = steps[j].accepted;
            if stopped[j] || acc == seq.drafts.len() {
                continue;
            }
            let kept = &toks[offs[j]..offs[j] + acc + 1];
            let (rt, q) = e.split_qwen4_mut();
            q.state.ngram_ctx[seq.slot] = q.ngram_ctx_after(&ctxs[j], kept);
            q.state.seq_len[seq.slot] = lens[j] + acc + 1;
            rt.last_rows[seq.slot] = acc + 1;
        }
        let mut head_rewinds = 0usize;
        {
            let (rt, q) = e.split_qwen4_mut();
            for (j, seq) in seqs.iter().enumerate() {
                let acc = steps[j].accepted;
                if !seq.sync_head || stopped[j] {
                    continue;
                }
                let head = q
                    .drafter
                    .get_mut::<crate::arch::qwen4::mtp::MtpHead>()
                    .ok_or("no MTP head")?;
                // The head's row `p` was made from the drafted token at `p + 1`:
                // only the rows below `lens + min(acc, head_valid)` are for
                // tokens that were committed *and* drafted by the head itself.
                let keep = lens[j] + acc.min(seq.head_valid);
                if head.rows[seq.slot] > keep {
                    let st = head.slot_state(seq.slot);
                    head.load_snapshot(seq.slot, keep - 1, &st, &rt.stream)?;
                    head_rewinds += (head.rows[seq.slot] <= lens[j] + acc) as usize;
                    head.rows[seq.slot] = keep;
                }
            }
        }
        Ok(RollbackOut {
            rollbacks,
            head_rewinds,
        })
    }

    fn sync(
        e: &mut Engine,
        seqs: &[SpecSeq],
        p: &Packed<'_>,
        steps: &[SpecStep],
        stopped: &[bool],
    ) -> Result<(), String> {
        let &Packed { toks, offs, .. } = p;
        let items: Vec<(usize, &[u32], u32)> = seqs
            .iter()
            .enumerate()
            .filter(|(j, q)| q.sync_head && !stopped[*j])
            .map(|(j, q)| {
                let acc = steps[j].accepted;
                (
                    q.slot,
                    &toks[offs[j]..offs[j] + acc + 1],
                    steps[j].tokens[acc],
                )
            })
            .collect();
        if !items.is_empty() {
            e.drafter_sync_multi(&items)?;
        }
        e.rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        Ok(())
    }
}
