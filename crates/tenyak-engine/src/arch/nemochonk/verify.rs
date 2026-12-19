//! NemoChonk's half of the speculative verify (`spec.rs` holds the shared
//! half). The GDP input bank is untouched by a verify, so no state snapshot is
//! copied: a partial acceptance replays the recorded projections through the
//! same conv and state kernels over the accepted rows.

use super::mtp::NemoMtp;
use crate::forward::Engine;
use crate::spec::{Packed, RollbackOut, SpecSeq, SpecStep, VerifyModel};

pub(crate) struct NemoVerify;

impl VerifyModel for NemoVerify {
    type Saved = ();

    fn snapshot(e: &mut Engine, _seqs: &[SpecSeq], _p: &Packed<'_>) -> Result<(), String> {
        let (_, n) = e.split_nemo();
        if !n.has_record() {
            return Err("NemoChonk verify needs the verify record (build with the MTP drafter)".into());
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
        let mut head_rewinds = 0usize;
        {
            let (rt, n) = e.split_nemo_mut();
            let gdp_layers = n.gdp_layer_count();
            for (j, seq) in seqs.iter().enumerate() {
                let acc = steps[j].accepted;
                if stopped[j] || acc == seq.drafts.len() {
                    continue;
                }
                let rows = acc + 1;
                let input_bank = 1 - n.state.live_bank(seq.slot);
                n.upload_replay_rows(rows, seq.slot, input_bank)?;
                for layer in 0..gdp_layers {
                    n.replay_gdp(rt, layer, offs[j], rows)?;
                }
                n.state.seq_len[seq.slot] = lens[j] + rows;
                rt.last_rows[seq.slot] = rows;
                rt.last_off[seq.slot] = offs[j];
                rollbacks += 1;
            }
            if let Some(mtp) = n.drafter.get_mut::<NemoMtp>() {
                for (j, seq) in seqs.iter().enumerate() {
                    if !seq.sync_head || stopped[j] {
                        continue;
                    }
                    let acc = steps[j].accepted;
                    let keep = lens[j] + acc.min(seq.head_valid);
                    let old = mtp.rows[seq.slot];
                    if old > keep {
                        head_rewinds += (old <= lens[j] + acc) as usize;
                        mtp.rows[seq.slot] = keep;
                    }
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
