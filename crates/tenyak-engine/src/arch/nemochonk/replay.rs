//! Replay captured inputs through the NemoChonk trunk operations.

use super::{cuda, Batch, NemoRunner};
use crate::runner::Runtime;
use tenyak_model::nemochonk::{NemoConfig as C, NemoMixer};

pub(crate) struct ReplayBlock {
    pub streams_after_mixer: Vec<f32>,
    pub streams_after_ffn: Option<Vec<f32>>,
    pub selected: Option<Vec<i32>>,
}

impl NemoRunner {
    fn stage_decode(&self, slot: usize, pos: usize) -> Result<(), String> {
        cuda("", "replay slot", self.ws.slots.copy_from_host(&[slot as i32]))?;
        cuda("", "replay position", self.ws.positions.copy_from_host(&[pos as i32]))?;
        cuda("", 
            "replay bank",
            self.ws
                .banks
                .copy_from_host(&[self.state.live_bank(slot) as i32]),
        )?;
        cuda("", "replay groups", self.ws.groups.copy_from_host(&[0i32, 1]))?;
        Ok(())
    }

    /// Replay the mixer on the exact inputs captured by a different partition.
    pub(crate) fn replay_mixer(
        &self,
        rt: &Runtime,
        index: usize,
        bank: usize,
        slot: usize,
        pos: usize,
        input: &[u16],
        prefill: bool,
    ) -> Result<Vec<f32>, String> {
        let rows = input.len() / self.cfg.hidden;
        assert_eq!(input.len(), rows * self.cfg.hidden);
        cuda("", "check mixer input", self.ws.input.copy_from_host(input))?;
        if !prefill {
            assert_eq!(rows, 1);
            self.stage_decode(slot, pos)?;
        }
        self.mixer(
            rt,
            Batch {
                start: 0,
                rows,
                origin: prefill.then_some((slot, pos)),
                max_vis: self.max_vis(pos + rows),
                ngroups: 1,
                tree: None,
            },
            index,
            bank,
        )?;
        Ok(rt.download_bf16(self.ws.update.as_ptr(), input.len()))
    }

    /// Replay one block's full wiring (both entry reads, mixer, mixer write,
    /// FFN read, FFN/MoE, FFN write) on captured input streams.  Test-only:
    /// `wrong_shortcut` feeds the router and experts the post-mixer read instead
    /// of the block-entry shortcut read (the check's negative control).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn replay_block(
        &self,
        rt: &Runtime,
        index: usize,
        bank: usize,
        slot: usize,
        pos: usize,
        input: &[u16],
        prefill: bool,
        wrong_shortcut: bool,
    ) -> Result<ReplayBlock, String> {
        let h = self.cfg.hidden;
        let width = C::STREAMS * h;
        let rows = input.len() / width;
        assert_eq!(input.len(), rows * width);
        cuda("", "replay streams", self.ws.streams.copy_from_host(input))?;
        if !prefill {
            assert_eq!(rows, 1);
            self.stage_decode(slot, pos)?;
        }
        let spec = &self.cfg.blocks[index];
        let batch = Batch {
            start: 0,
            rows,
            origin: prefill.then_some((slot, pos)),
            max_vis: self.max_vis(pos + rows),
            ngroups: 1,
            tree: None,
        };
        if !self.expert_tables_ready {
            self.fill_expert_table(rt, index)?;
        }
        self.next_reads(rt, batch, index, None)?;
        let shortcut = if wrong_shortcut {
            self.ws.input.as_ptr()
        } else {
            self.ws.shortcut.as_ptr()
        };
        self.block(rt, batch, index, bank, shortcut)?;

        let captures = std::mem::take(&mut *rt.captures.borrow_mut());
        rt.captures_i.borrow_mut().clear();
        let mut streams_after_mixer = None;
        let mut streams_after_ffn = None;
        for (name, values) in captures {
            if name.ends_with(".streams_after_mixer") {
                streams_after_mixer = Some(values);
            } else if name.ends_with(".streams_after_ffn") {
                streams_after_ffn = Some(values);
            }
        }
        if spec.ffn.is_some() && streams_after_ffn.is_none() {
            return Err("NemoChonk replay: missing FFN capture".into());
        }
        let selected = if spec.mixer == NemoMixer::Sparse {
            cuda("", "replay sync", rt.stream.sync())?;
            let mut v = vec![0i32; rows * self.cfg.index_topk];
            self.ws
                .sparse
                .as_ref()
                .unwrap()
                .selected
                .copy_to_host(&mut v)
                .map_err(|e| format!("NemoChonk replay selected: {e}"))?;
            Some(v)
        } else {
            None
        };
        Ok(ReplayBlock {
            streams_after_mixer: streams_after_mixer.ok_or("NemoChonk replay: missing mixer capture")?,
            streams_after_ffn,
            selected,
        })
    }

    /// The final wide-residual readout and head on captured last streams.
    pub(crate) fn replay_tail(
        &self,
        rt: &Runtime,
        streams: &[u16],
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let h = self.cfg.hidden;
        assert_eq!(streams.len(), rows * C::STREAMS * h);
        cuda("", "replay tail streams", self.ws.streams.copy_from_host(streams))?;
        let hidden = self.ws.hidden.as_ptr();
        self.residual(rt, rows, None, &self.readout, None, hidden)?;
        let hidden_vals = rt.download_bf16(hidden, rows * h);
        let idx: Vec<usize> = (0..rows).collect();
        self.ws.head.stage_rows(&idx)?;
        self.ws.head.project(
            &rt.stream,
            &rt.lt,
            &rt.store,
            &self.head,
            None,
            hidden,
            rows,
            self.ws.logits.as_ptr().cast(),
            false,
        )?;
        cuda("", "replay tail sync", rt.stream.sync())?;
        let mut logits = vec![0f32; rows * self.cfg.vocab];
        let rc = unsafe {
            tenyak_cuda::device_to_host(
                logits.as_mut_ptr().cast(),
                self.ws.logits.as_ptr(),
                rows * self.cfg.vocab * 4,
            )
        };
        if rc != 0 {
            return Err(format!("NemoChonk replay logits: CUDA error {rc}"));
        }
        Ok((hidden_vals, logits))
    }

}
