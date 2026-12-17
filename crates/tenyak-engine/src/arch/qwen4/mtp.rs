//! The MTP (multi-token prediction) head and the speculative decode loop.
//!
//! `Qwen/Qwen4-35B-A3B` ships a one-layer MTP head (`mtp.*`): a full copy of
//! the trunk's architecture — its own hyper-connections, its own QSA sparse
//! attention (indexer included) and its own 256-expert MoE — that predicts
//! *several* tokens ahead of the trunk.
//!
//! # What the head computes
//!
//! One draft step consumes a **pair**:
//!
//! * the embedding of the token whose successor is being predicted, and
//! * the trunk's *pre-final-mixer* hc-wide hidden state (`hc_count * hidden`).
//!
//! and produces another pair:
//!
//! * `sample_hidden` — one stream, the input of the **shared** `lm_head`, and
//! * `multi_hidden` — the hc-wide pre-final-mixer state, the input of the
//!   *next* draft step.
//!
//! ```text
//! x  = embed_tokens(t)                       # [T, H]
//! x~ = RMS(x ; pre_fc_norm_embedding)        # 1 + w, reduction over H
//! S~ = RMS(S ; pre_fc_norm_hidden)           # 1 + w, reduction over HC*H
//! Z  = fc_embedding(x~)                      # [T, H]
//! F  = fc_hidden(S~)                         # [T, HC, H], weight shared by all streams
//! S' = F + Z                                 # broadcast over the streams
//! (sample_hidden, multi_hidden) = MTP_layer(S')
//! draft = argmax(lm_head(sample_hidden))
//! ```
//!
//! The fusion is an **addition** (not a concatenation and not a gate), the
//! `fc_hidden` weight is shared by the `hc_count` streams, and the hidden-side
//! pre-FC norm takes **one** RMS over all `hc_count * hidden` elements (the
//! reading vLLM and SGLang both implement; llama.cpp differs — see
//! `docs/DESIGN.md` §2.3, "Norms").
//!
//! # The one-position-ahead shift
//!
//! The head reads *one position ahead of the target*: the draft step at row
//! `p` fuses the trunk's hidden state at position `p` with the embedding of
//! the token at position `p + 1`, and predicts the token at position `p + 2`.
//! So the head's row `p` consumes the token at `p + 1` and the hidden at `p`.
//!
//! # The head's own attention
//!
//! The head's QSA layer has its own KV cache and its own indexer side
//! tables, indexed by the same position numbers as the trunk's.  Its rows are
//! written in increasing position order, which is what the indexer's
//! compression groups need: group `g` pools the ranks `[g*ratio, (g+1)*ratio)`
//! and the kernel keeps the unfinished group's raw keys in a *tail*.
//!
//! Because the rows are written in order, a rejected draft leaves stale rows
//! behind.  The head therefore keeps a small per-row snapshot of the indexer
//! bookkeeping, so a rejection can rewind it to the accepted length.

use std::os::raw::c_void;

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::{ops, DeviceBuf, Stream};
use tenyak_model::TextConfig;

use crate::scheduler::SPEC_MAX_K;
use crate::prefixstore::{AuxBank, AuxId, AuxRows};
use crate::spec::{spec_mtp_multi_k, DraftBatch, DraftDriver, DrafterCaps, DrafterOps, OneDraft};
use crate::state::{copy_device_to_device as copy_d2d, KvBank, QsaState};
use crate::weights::MtpWeights;
use crate::workspace::Qwen4Workspace;

/// The MTP head: weights, workspace, state.
pub struct MtpHead {
    pub w: MtpWeights,
    /// The head's own activation workspace.
    pub ws: Qwen4Workspace,
    /// The head's own 1-layer QSA state bank (shared implementation with [`crate::state::Qwen4StatePool`]).
    pub state: KvBank,
    /// `hidden_size`.
    h: usize,
    /// `hc_count * hidden_size`.
    hdim: usize,
    /// Per slot: how many rows of the head's KV cache are written.
    pub rows: Vec<usize>,
    /// Per slot: the last row's `multi_hidden`, kept so that a draft step can
    /// continue the recursion without recomputing the row.
    pub last_multi: DeviceBuf,
    /// Per slot: the last row's `sample_hidden` (the lm_head's input).
    pub last_sample: DeviceBuf,
    /// `[max_rows, hidden]` — the projected token embedding.
    pub z: DeviceBuf,
    /// `[max_rows * hc_count, hidden]` — the projected hidden state.
    pub f: DeviceBuf,
    /// `[max_rows, hc_count * hidden]` — the embedding broadcast over the
    /// streams, so the fusion is one elementwise add.
    pub zr: DeviceBuf,
    /// Per slot: the indexer bookkeeping after each of the last `snap_rows`
    /// rows, so a rejection can rewind it.
    snapshots: DeviceBuf,
    /// Bytes of one snapshot: tail, tail_pos, tail_len, ngroups, kv_len.
    snap_layout: [usize; 5],
    /// How many rows of snapshots to keep.
    pub snap_rows: usize,
}

/// The MTP head's own buffers, in the order they are allocated; the workspace
/// and the QSA bank are their own owners' tables.  Pure: no GPU, no
/// environment.
pub(crate) fn mtp_head_specs(cfg: &TextConfig, slots: usize, max_rows: usize, snap_rows: usize) -> BufTable {
    let h = cfg.hidden_size;
    let hdim = cfg.hc_count * h;
    let ratio = cfg.indexer_compress_ratio;
    let idx_dim = cfg.indexer_head_dim;
    let snap_layout = [ratio * idx_dim * 2, ratio * 4, 4, 4, 4];
    let per: usize = snap_layout.iter().sum();
    let snap_rows = snap_rows.max(2);
    BufTable::from_array(
        "mtp head",
        [
            BufRow::device("last_multi", slots * hdim * 2),
            BufRow::device("last_sample", slots * h * 2),
            BufRow::device("z", max_rows * h * 2),
            BufRow::device("f", max_rows * hdim * 2),
            BufRow::device("zr", max_rows * hdim * 2),
            BufRow::device("snapshots", slots * snap_rows * per),
        ],
    )
}

impl MtpHead {
    pub fn new(
        w: MtpWeights,
        cfg: &TextConfig,
        slots: usize,
        max_len: usize,
        max_groups: usize,
        paged: bool,
        kv_dtype: tenyak_cuda::kernels::KvDtype,
        max_rows: usize,
        snap_rows: usize,
    ) -> Result<Self, String> {
        let _scope = tenyak_cuda::memledger::scope("mtp head");
        // logits are only ever taken for a few rows (a draft is one row; the
        // checks take a chunk's worth), so the buffer is not sized by
        // max_rows: at 2048 rows it would be 1 GB
        let h = cfg.hidden_size;
        let hdim = cfg.hc_count * h;
        let ratio = cfg.indexer_compress_ratio;
        let idx_dim = cfg.indexer_head_dim;
        let snap_layout = [ratio * idx_dim * 2, ratio * 4, 4, 4, 4];
        let snap_rows = snap_rows.max(2);
        // The head's own buffers, in the order they are allocated; the
        // workspace and the QSA bank are their own owners' tables.
        let table = mtp_head_specs(cfg, slots, max_rows, snap_rows);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let mut next = |name: &'static str, what: &str| -> Result<DeviceBuf, String> {
            let bytes = cur.next_device(name, None).map_err(|e| e.to_string())?;
            DeviceBuf::new(bytes).map_err(|e| format!("mtp {what}: {e}"))
        };
        let ws = Qwen4Workspace::new(cfg, max_rows, max_rows.min(256))?;
        let state = KvBank::new(cfg, 1, slots, max_len, max_groups, paged, kv_dtype, "mtp")?;
        let last_multi = next("last_multi", "multi")?;
        let last_sample = next("last_sample", "sample")?;
        let z = next("z", "z")?;
        let f = next("f", "f")?;
        let zr = next("zr", "zr")?;
        let snapshots = next("snapshots", "snapshot")?;
        cur.finish().map_err(|e| e.to_string())?;
        Ok(Self {
            w,
            ws,
            state,
            h,
            hdim,
            rows: vec![0; slots],
            last_multi,
            last_sample,
            z,
            f,
            zr,
            snapshots,
            snap_layout,
            snap_rows,
        })
    }

    /// Zero one slot's head state, so a reused slot never inherits the previous
    /// sequence's rows, indexer groups or row counter.
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        self.state.reset_slot(slot)?;
        tenyak_cuda::memset(
            unsafe { self.last_multi.as_ptr().add(slot * self.hdim * 2) },
            0,
            self.hdim * 2,
        )
        .map_err(|e| format!("mtp reset multi: {e}"))?;
        tenyak_cuda::memset(
            unsafe { self.last_sample.as_ptr().add(slot * self.h * 2) },
            0,
            self.h * 2,
        )
        .map_err(|e| format!("mtp reset sample: {e}"))?;
        self.rows[slot] = 0;
        Ok(())
    }

    /// [`MtpHead::reset_slot`] without the positional buffers (see
    /// [`crate::state::Qwen4StatePool::reset_slot_state`]).
    pub fn reset_slot_state(&mut self, slot: usize) -> Result<(), String> {
        self.state.reset_slot_state(slot)?;
        for (buf, n) in [(&self.last_multi, self.hdim * 2), (&self.last_sample, self.h * 2)] {
            tenyak_cuda::memset(unsafe { buf.as_ptr().add(slot * n) }, 0, n)
                .map_err(|e| format!("mtp reset: {e}"))?;
        }
        self.rows[slot] = 0;
        Ok(())
    }

    /// The device pieces of one slot's head state that are not addressed by
    /// position: the indexer tail, tail positions, tail length, group count
    /// and `kv_len`, then the last row's `multi_hidden` and `sample_hidden`.
    /// A prefix-cache snapshot saves these next to the trunk's.
    pub(crate) fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        let st = self.slot_state(slot);
        let l = self.snap_layout;
        vec![
            (st.idx_tail, l[0]),
            (st.idx_tail_pos as *mut c_void, l[1]),
            (st.idx_tail_len as *mut c_void, l[2]),
            (st.idx_ngroups as *mut c_void, l[3]),
            (st.kv_len as *mut c_void, l[4]),
            (unsafe { self.last_multi.as_ptr().add(slot * self.hdim * 2) }, self.hdim * 2),
            (unsafe { self.last_sample.as_ptr().add(slot * self.h * 2) }, self.h * 2),
        ]
    }

    /// The head's per-slot state for a digest (`Engine::slot_digest`), piece by
    /// piece, with the indexer tail cut to its live entries `0..idx_tail_len`.
    /// `k_qsa_tail_update` writes only those, so the slots past them hold
    /// whatever an earlier call left (dead bytes nothing reads, and which differ
    /// between runs that reached the same length in different steps).  The
    /// caller has synced the stream.
    pub(crate) fn digest_parts(&self, slot: usize) -> Vec<(&'static str, Vec<(*mut c_void, usize)>)> {
        let p = self.prefix_pieces(slot);
        let l = self.snap_layout;
        let ratio = l[1] / 4;
        let mut len = 0i32;
        let rc = unsafe { tenyak_cuda::device_to_host(&mut len as *mut i32 as *mut c_void, p[2].0 as *const c_void, 4) };
        // (a failed read hashes the whole tail: the digest then differs loudly)
        let live = if rc == 0 { (len.max(0) as usize).min(ratio) } else { ratio };
        let entry = l[0] / ratio;
        vec![
            ("head tail (live)", if live > 0 { vec![(p[0].0, live * entry)] } else { Vec::new() }),
            ("head tail pos (live)", if live > 0 { vec![(p[1].0, live * 4)] } else { Vec::new() }),
            ("head tail len, groups, kv_len", vec![p[2], p[3], p[4]]),
            ("head last row", vec![p[5], p[6]]),
        ]
    }

    /// The head's QSA state for one slot.
    pub fn slot_state(&self, slot: usize) -> QsaState {
        self.state.qsa_state_slot(0, slot)
    }

    /// Save the head's indexer bookkeeping for `slot` after row `row`.
    pub fn save_snapshot(
        &self,
        slot: usize,
        row: usize,
        st: &QsaState,
        stream: &Stream,
    ) -> Result<(), String> {
        let per: usize = self.snap_layout.iter().sum();
        let base = (slot * self.snap_rows + row % self.snap_rows) * per;
        let dst = self.snapshots.as_ptr() as *mut u8;
        let mut off = base;
        for (i, n) in self.snap_layout.iter().enumerate() {
            let src = match i {
                0 => st.idx_tail,
                1 => st.idx_tail_pos as *const c_void,
                2 => st.idx_tail_len as *const c_void,
                3 => st.idx_ngroups as *const c_void,
                _ => st.kv_len as *const c_void,
            };
            let d = unsafe { dst.add(off) } as *mut c_void;
            copy_d2d(stream, d, src, *n)?;
            off += n;
        }
        Ok(())
    }

    /// Restore the head's indexer bookkeeping for `slot` from the snapshot
    /// taken after row `row`.
    pub fn load_snapshot(
        &self,
        slot: usize,
        row: usize,
        st: &QsaState,
        stream: &Stream,
    ) -> Result<(), String> {
        let per: usize = self.snap_layout.iter().sum();
        let base = (slot * self.snap_rows + row % self.snap_rows) * per;
        let src = self.snapshots.as_ptr() as *mut u8;
        let mut off = base;
        for (i, n) in self.snap_layout.iter().enumerate() {
            let dst = match i {
                0 => st.idx_tail,
                1 => st.idx_tail_pos as *mut c_void,
                2 => st.idx_tail_len as *mut c_void,
                3 => st.idx_ngroups as *mut c_void,
                _ => st.kv_len as *mut c_void,
            };
            let s = unsafe { src.add(off) } as *const c_void;
            copy_d2d(stream, dst, s, *n)?;
            off += n;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The head, on the engine
// ---------------------------------------------------------------------------

use crate::forward::Engine;
use crate::hc::hyper_connection;
use crate::pick::argmax;

pub(crate) use crate::spec::SpecRecord;
pub use crate::spec::{SpecSeq, SpecStep, SpecTiming};

impl DrafterOps for MtpHead {
    fn caps(&self, logits_rows: usize) -> DrafterCaps {
        DrafterCaps {
            name: DrafterCaps::MTP,
            max_k: logits_rows.saturating_sub(1).min(SPEC_MAX_K),
            needs_post_sync: true,
            has_kv_bank: true,
        }
    }

    fn multi_k_cap(&self, n: usize, _spec_k: usize) -> usize {
        spec_mtp_multi_k(n)
    }

    fn state_device_bytes(&self) -> usize {
        self.state.device_bytes()
    }

    fn reset_slot(&mut self, slot: usize, include_positional: bool) -> Result<(), String> {
        if include_positional {
            MtpHead::reset_slot(self, slot)
        } else {
            self.reset_slot_state(slot)
        }
    }

    fn aux_rows(&self, slot: usize) -> usize {
        self.rows[slot]
    }

    fn set_aux_rows(&mut self, slot: usize, rows: usize) {
        self.rows[slot] = rows;
    }

    #[allow(private_interfaces)]
    fn prefix_banks(&self) -> Vec<AuxBank<'_>> {
        vec![AuxBank { id: AuxId::MtpKv, bank: &self.state, keys: true, rows: AuxRows::Own }]
    }

    fn copy_slot_meta(&mut self, src: usize, dst: usize) {
        self.rows[dst] = self.rows[src];
    }

    fn kv_bank(&self) -> Option<&KvBank> {
        Some(&self.state)
    }

    fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        MtpHead::prefix_pieces(self, slot)
    }

    fn digest_parts(&self, slot: usize) -> Vec<(&'static str, Vec<(*mut c_void, usize)>)> {
        MtpHead::digest_parts(self, slot)
    }

    #[allow(private_interfaces)]
    fn driver(&self) -> &'static dyn DraftDriver {
        &MtpDriver
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Drafting with the MTP head.
pub(crate) struct MtpDriver;

/// A sequence's MTP head drafts deeper only while its chain so far is at least
/// this likely to be accepted.
const MTP_CHAIN_MIN: f64 = 0.3;

impl DraftDriver for MtpDriver {
    fn draft_one(
        &self,
        e: &mut Engine,
        slot: usize,
        token: u32,
        k: usize,
        draft_cols: usize,
    ) -> Result<OneDraft, String> {
        let snap_rows = e
            .mtp()
            .ok_or("this checkpoint has no MTP head")?
            .snap_rows;
        if k + 1 > snap_rows {
            return Err(format!(
                "a draft of {k} tokens needs {} snapshot rows, but the head keeps {snap_rows}",
                k + 1
            ));
        }

        let t_draft = std::time::Instant::now();
        let drafts = e.mtp_draft_cols(slot, token, k, draft_cols)?;
        e.rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        let draft_s = t_draft.elapsed().as_secs_f64();
        Ok(OneDraft { drafts, chain: None, draft_s, mtp: true })
    }

    fn draft_multi(
        &self,
        e: &mut Engine,
        b: &DraftBatch<'_>,
        drafts: &mut [Vec<u32>],
        chains: &mut [Vec<f64>],
    ) -> Result<(), String> {
        let &DraftBatch { slots, kmax, ready, n, kcap, cap, cols, calib, .. } = b;
        let ready_slots: Vec<usize> = ready.iter().map(|&j| slots[j]).collect();
        let t_draft = std::time::Instant::now();
        let d1 = e.mtp_draft1_multi(&ready_slots, cols)?;
        for (&j, (tok, p)) in ready.iter().zip(d1) {
            drafts[j] = vec![tok];
            chains[j] = vec![(p as f64 * calib).min(1.0)];
        }
        for depth in 1..kcap {
            let rows_now: usize = n + chains.iter().map(|c| c.len()).sum::<usize>();
            let next: Vec<usize> = ready
                .iter()
                .copied()
                .filter(|&j| {
                    kmax[j] > depth
                        && chains[j].len() == depth
                        && chains[j][depth - 1] >= MTP_CHAIN_MIN
                })
                .collect();
            if next.is_empty() || rows_now >= cap {
                break;
            }
            let q: Vec<(usize, u32)> = next
                .iter()
                .map(|&j| (slots[j], drafts[j][depth - 1]))
                .collect();
            let dn = e.mtp_draft_next_multi(&q, cols)?;
            for (&j, (tok, p)) in next.iter().zip(dn) {
                let prev = chains[j][depth - 1];
                drafts[j].push(tok);
                chains[j].push(prev * (p as f64 * calib).min(1.0));
            }
        }
        e.note_draft_time(t_draft.elapsed().as_secs_f64());
        Ok(())
    }

    fn sync_multi(&self, e: &mut Engine, items: &[(usize, &[u32], u32)]) -> Result<(), String> {
        e.mtp_sync_multi(items)
    }
}

impl Engine {
    /// Run the MTP head's layer over `t` rows.
    ///
    /// `hidden` is the hc-wide input state, `[t, hc_count * hidden]` bf16 on
    /// the device.  On return the head's workspace holds the `sample_hidden`
    /// in `ws.mixed` and the `multi_hidden` in `ws.hidden`.
    pub fn mtp_layer(
        &self,
        tokens: &[u32],
        positions: &[usize],
        slot: usize,
        hidden: *const c_void,
        t: usize,
    ) -> Result<(), String> {
        self.mtp_layer_rows(tokens, positions, &vec![slot; t], hidden, t)
    }

    /// [`Engine::mtp_layer`] over rows of several sequences: row `i` belongs
    /// to `slots[i]`, and each slot's rows must be contiguous and in position
    /// order.
    pub fn mtp_layer_rows(
        &self,
        tokens: &[u32],
        positions: &[usize],
        slots: &[usize],
        hidden: *const c_void,
        t: usize,
    ) -> Result<(), String> {
        self.mtp_layer_rows_emb(tokens, positions, slots, hidden, t, &[])
    }

    /// [`Engine::mtp_layer_rows`], with the input embedding of some rows
    /// taken from the trunk's last forward instead of the token table:
    /// `(row, trunk_row)` copies row `trunk_row` of the trunk's spliced
    /// embedding matrix.  That is how an image token reaches the head: its
    /// embedding is the vision tower's output, not a table row (vLLM's MTP
    /// takes the target's multimodal embeddings the same way).
    pub fn mtp_layer_rows_emb(
        &self,
        tokens: &[u32],
        positions: &[usize],
        slots: &[usize],
        hidden: *const c_void,
        t: usize,
        emb_from: &[(usize, usize)],
    ) -> Result<(), String> {
        let (rt, q) = self.split_qwen4();
        let mtp = q.drafter.get::<crate::arch::qwen4::mtp::MtpHead>().ok_or("this checkpoint has no MTP head")?;
        if t > mtp.ws.max_tokens {
            return Err(format!(
                "the MTP head's workspace holds {} rows, but {t} were requested",
                mtp.ws.max_tokens
            ));
        }
        if q.state.paged {
            if let Some((&p, &s)) = positions.iter().zip(slots).find(|&(&p, &s)| p >= mtp.state.kv_rows(s)) {
                return Err(format!("MTP head: row {p} of slot {s} is not backed ({} rows are)", mtp.state.kv_rows(s)));
            }
        }
        let cfg = &q.cfg;
        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hdim = hc * h;
        let eps = cfg.rms_norm_eps;
        let low = cfg.hc_lowrank;
        let s = &rt.stream;
        let ws = &mtp.ws;

        let ids: Vec<i32> = tokens.iter().map(|x| *x as i32).collect();
        let pos: Vec<i32> = positions.iter().map(|x| *x as i32).collect();
        q.set_rope_rows(ws, slots.iter().copied().zip(positions.iter().copied()))?;
        let slots: Vec<i32> = slots.iter().map(|x| *x as i32).collect();
        ws.token_ids.copy_from_host(&ids).map_err(|e| format!("mtp ids: {e}"))?;
        ws.positions.copy_from_host(&pos).map_err(|e| format!("mtp pos: {e}"))?;
        ws.slots.copy_from_host(&slots).map_err(|e| format!("mtp slots: {e}"))?;

        let emb = rt.store.device_ptr(q.w.embed_tokens.data_id())?;
        ops::gather_rows(
            s,
            emb as *const c_void,
            ws.token_ids.as_ptr(),
            ws.emb.as_ptr(),
            t,
            h,
        )
        .map_err(|e| format!("mtp embed: {e}"))?;
        let mut i = 0;
        while i < emb_from.len() {
            let mut e = i + 1;
            while e < emb_from.len() && emb_from[e].0 == emb_from[e - 1].0 + 1 && emb_from[e].1 == emb_from[e - 1].1 + 1 {
                e += 1;
            }
            let (dst, src) = emb_from[i];
            if dst + (e - i) > t || src + (e - i) > q.ws.max_tokens {
                return Err("mtp: embedding rows out of range".into());
            }
            copy_d2d(
                s,
                unsafe { (ws.emb.as_ptr() as *mut u8).add(dst * h * 2) } as *mut c_void,
                unsafe { (q.ws.emb.as_ptr() as *const u8).add(src * h * 2) } as *const c_void,
                (e - i) * h * 2,
            )?;
            i = e;
        }
        rt.cap("mtp.emb_raw", ws.emb.as_ptr(), t * h);

        let w_pe = rt.store.device_ptr(mtp.w.pre_fc_norm_embedding)?;
        rt.cap("mtp.w_emb", w_pe as *mut c_void, h);
        let w_ph = rt.store.device_ptr(mtp.w.pre_fc_norm_hidden)?;
        ops::rmsnorm(s, ws.emb.as_ptr(), w_pe as *const c_void, ws.emb.as_ptr(), t, h, eps, true)
            .map_err(|e| format!("mtp norm emb: {e}"))?;
        rt.cap("mtp.normed_emb", ws.emb.as_ptr(), t * h);
        ops::rmsnorm(
            s,
            hidden,
            w_ph as *const c_void,
            ws.normed.as_ptr(),
            t,
            hdim,
            eps,
            true,
        )
        .map_err(|e| format!("mtp norm hidden: {e}"))?;
        rt.cap("mtp.normed_hidden", ws.normed.as_ptr(), t * hdim);

        let w_fe = rt.store.device_ptr(mtp.w.fc_embedding.data_id())?;
        rt.lt
            .gemm_bf16_raw(
                s,
                ws.emb.as_ptr() as *const c_void,
                w_fe as *const c_void,
                mtp.z.as_ptr(),
                t,
                h,
                h,
            )
            .map_err(|e| format!("mtp fc_embedding: {e}"))?;
        rt.cap("mtp.z", mtp.z.as_ptr(), t * h);

        let w_fh = rt.store.device_ptr(mtp.w.fc_hidden.data_id())?;
        rt.lt
            .gemm_bf16_raw(
                s,
                ws.normed.as_ptr() as *const c_void,
                w_fh as *const c_void,
                mtp.f.as_ptr(),
                t * hc,
                h,
                h,
            )
            .map_err(|e| format!("mtp fc_hidden: {e}"))?;
        rt.cap("mtp.f", mtp.f.as_ptr(), t * hdim);

        ops::repeat_streams(
            s,
            mtp.z.as_ptr() as *const c_void,
            mtp.zr.as_ptr(),
            t,
            h,
            hc,
        )
        .map_err(|e| format!("mtp repeat: {e}"))?;
        ops::add(
            s,
            mtp.f.as_ptr() as *const c_void,
            mtp.zr.as_ptr() as *const c_void,
            ws.hidden.as_ptr(),
            t * hdim,
        )
        .map_err(|e| format!("mtp fuse: {e}"))?;
        rt.cap("mtp.fused", ws.hidden.as_ptr(), t * hdim);

        hyper_connection(
            &rt.lt,
            s,
            &rt.store,
            &mtp.w.attn_hc,
            q.coded.hc(&mtp.w.attn_hc),
            ws.hidden.as_ptr() as *const c_void,
            ws.normed.as_ptr(),
            ws.lowrank.as_ptr(),
            ws.mix_w.as_ptr(),
            ws.mixed.as_ptr(),
            ws.inj.as_ptr(),
            t,
            hdim,
            h,
            hc,
            low,
            eps,
            ws.hc_inv.as_ptr() as *mut f32,
            false,
        )?;
        rt.cap("mtp.attn_mixed", ws.mixed.as_ptr(), t * h);
        q.qsa_block(
            rt,
            ws,
            &mtp.state.qsa_state(0),
            &mtp.w.qsa,
            "mtp",
            q.inject_mtp_dir.as_deref(),
            t,
            h,
        )?;
        rt.cap("mtp.attn_block", ws.block_out.as_ptr(), t * h);
        ops::hc_post(
            s,
            ws.hidden.as_ptr() as *const c_void,
            ws.block_out.as_ptr() as *const c_void,
            ws.inj.as_ptr() as *const c_void,
            ws.hidden.as_ptr(),
            t,
            h,
            hc,
        )
        .map_err(|e| format!("mtp attn post: {e}"))?;
        rt.cap("mtp.after_attn", ws.hidden.as_ptr(), t * hdim);
        let width = cfg.indexer_budget + cfg.indexer_compress_ratio - 1;
        rt.cap_i32("qsa.mtp.topk_indices", ws.idx_out.as_ptr(), t * width);

        hyper_connection(
            &rt.lt,
            s,
            &rt.store,
            &mtp.w.mlp_hc,
            q.coded.hc(&mtp.w.mlp_hc),
            ws.hidden.as_ptr() as *const c_void,
            ws.normed.as_ptr(),
            ws.lowrank.as_ptr(),
            ws.mix_w.as_ptr(),
            ws.mixed.as_ptr(),
            ws.inj.as_ptr(),
            t,
            hdim,
            h,
            hc,
            low,
            eps,
            ws.hc_inv.as_ptr() as *mut f32,
            false,
        )?;
        rt.cap("mtp.mlp_mixed", ws.mixed.as_ptr(), t * h);
        q.moe_block(rt, ws, &mtp.w.moe, "mtp", q.inject_mtp_dir.as_deref(), t, h)?;
        rt.cap("mtp.mlp_block", ws.block_out.as_ptr(), t * h);
        ops::hc_post(
            s,
            ws.hidden.as_ptr() as *const c_void,
            ws.block_out.as_ptr() as *const c_void,
            ws.inj.as_ptr() as *const c_void,
            ws.hidden.as_ptr(),
            t,
            h,
            hc,
        )
        .map_err(|e| format!("mtp mlp post: {e}"))?;

        hyper_connection(
            &rt.lt,
            s,
            &rt.store,
            &mtp.w.mixer,
            q.coded.hc(&mtp.w.mixer),
            ws.hidden.as_ptr() as *const c_void,
            ws.normed.as_ptr(),
            ws.lowrank.as_ptr(),
            ws.mix_w.as_ptr(),
            ws.mixed.as_ptr(),
            ws.inj.as_ptr(),
            t,
            hdim,
            h,
            hc,
            low,
            eps,
            ws.hc_inv.as_ptr() as *mut f32,
            false,
        )?;
        rt.cap("mtp.sample_hidden", ws.mixed.as_ptr(), t * h);
        rt.cap("mtp.multi_hidden", ws.hidden.as_ptr(), t * hdim);
        Ok(())
    }

    pub fn mtp_logits(&mut self, rows: usize) -> Result<Vec<f32>, String> {
        let src = self.mtp().ok_or("this checkpoint has no MTP head")?.ws.mixed.as_ptr() as *const c_void;
        self.mtp_logits_from(src, rows)
    }

    pub fn mtp_logits_from(&mut self, src: *const c_void, rows: usize) -> Result<Vec<f32>, String> {
        let vocab = self.unpadded_vocab_size();
        self.mtp_logits_cols(src, rows, vocab)
    }

    fn mtp_logits_cols(&mut self, src: *const c_void, rows: usize, vocab: usize) -> Result<Vec<f32>, String> {
        // the full-vocabulary callers: no control tail
        Ok(self.mtp_head_logits(src, rows, vocab, false)?.data)
    }

    /// The head's logits for `rows` rows over the first `cols` token ids, and
    /// (with `ctrl`, when `cols` leaves the tail out) over the tokenizer's
    /// control tokens too, `ctrl_first..vocab` (#58: the draft vocabulary
    /// stops at `DRAFT_PREFIX`, so `</think>`, `<tool_call>` and `<|im_end|>`
    /// could never be proposed).  Costs one more small GEMM of 276 columns.
    fn mtp_head_logits(&mut self, src: *const c_void, rows: usize, cols: usize, ctrl: bool) -> Result<HeadLogits, String> {
        let vocab = self.unpadded_vocab_size();
        let (ctrl_first, nctrl) = if ctrl { ctrl_span(cols, vocab) } else { (cols, 0) };
        let logits_ptr = {
            let (rt, q) = self.split_qwen4();
            let mtp = q.drafter.get::<crate::arch::qwen4::mtp::MtpHead>().ok_or("this checkpoint has no MTP head")?;
            if rows > mtp.ws.logits_rows {
                return Err(format!("{rows} rows of head logits, the head keeps {}", mtp.ws.logits_rows));
            }
            let h = q.cfg.hidden_size;
            let head = rt.store.device_ptr(q.w.lm_head.data_id())?;
            let dst = mtp.ws.logits.as_ptr();
            // the first `cols` rows of the head are a row prefix of its coded copy (the draft vocabulary
            // prefix); the control-token tail below is a slice from the middle of the head: raw
            q.gemm_w(rt, src, q.w.lm_head.data_id(), head as *const c_void, dst, rows, cols, h)
                .map_err(|e| format!("mtp lm_head: {e}"))?;
            if nctrl > 0 {
                // rows * (cols + nctrl) <= rows * vocab: the buffer is
                // sized for full-vocabulary rows
                let head_ctrl = unsafe { (head as *const u8).add(ctrl_first * h * 2) } as *const c_void;
                let dst_ctrl = unsafe { (dst as *mut u8).add(rows * cols * 2) } as *mut c_void;
                rt.lt
                    .gemm_bf16_raw(&rt.stream, src, head_ctrl, dst_ctrl, rows, nctrl, h)
                    .map_err(|e| format!("mtp lm_head ctrl: {e}"))?;
            }
            dst as *const c_void
        };
        let data = self.download_bf16_logits_ptr(logits_ptr, rows * (cols + nctrl), "mtp logits d2h")?;
        Ok(HeadLogits { data, rows, cols, ctrl_first, nctrl })
    }
}

impl Engine {
    fn mtp_write_row(
        &mut self,
        slot: usize,
        p: usize,
        token: u32,
        hidden: *const c_void,
    ) -> Result<(), String> {
        let hdim = self.as_qwen4().cfg.hc_count * self.as_qwen4().cfg.hidden_size;
        let h = self.as_qwen4().cfg.hidden_size;
        self.mtp_layer(&[token], &[p], slot, hidden, 1)?;
        let (rt, q) = self.split_qwen4_mut();
        let mtp = q.drafter.get_mut::<crate::arch::qwen4::mtp::MtpHead>().ok_or("no MTP head")?;
        let multi = unsafe { mtp.last_multi.as_ptr().add(slot * hdim * 2) } as *mut c_void;
        let sample = unsafe { mtp.last_sample.as_ptr().add(slot * h * 2) } as *mut c_void;
        copy_d2d(&rt.stream, multi, mtp.ws.hidden.as_ptr() as *const c_void, hdim * 2)?;
        copy_d2d(&rt.stream, sample, mtp.ws.mixed.as_ptr() as *const c_void, h * 2)?;
        mtp.rows[slot] = p + 1;
        let st = mtp.slot_state(slot);
        mtp.save_snapshot(slot, p, &st, &rt.stream)?;
        Ok(())
    }

    pub fn mtp_draft_cols(&mut self, slot: usize, token: u32, k: usize, cols: usize) -> Result<Vec<u32>, String> {
        let vocab = self.unpadded_vocab_size();
        let cols = cols.clamp(1, vocab);
        let l = self.seq_len(slot);
        if l == 0 {
            return Err("cannot draft before the trunk has seen a token".into());
        }
        if self.mtp().is_none() {
            return Err("this checkpoint has no MTP head".into());
        }
        let hdim = self.as_qwen4().cfg.hc_count * self.as_qwen4().cfg.hidden_size;
        let h = self.as_qwen4().cfg.hidden_size;
        let mut drafts = Vec::with_capacity(k);
        let mut cur = token;
        for i in 0..k {
            let p = l - 1 + i;
            let written = self.mtp().unwrap().rows[slot];
            let logits = if written == p + 1 {
                let mtp = self.mtp().unwrap();
                let src = unsafe { mtp.last_sample.as_ptr().add(slot * h * 2) } as *const c_void;
                self.mtp_head_logits(src, 1, cols, true)?
            } else if written == p {
                let hidden: *const c_void = if i == 0 {
                    let rows = self.rt.last_rows[slot];
                    if rows == 0 {
                        return Err("the trunk has not run yet".into());
                    }
                    let base = self.as_qwen4().ws.hidden.as_ptr() as *mut u8;
                    let row = self.rt.last_off[slot] + rows - 1;
                    unsafe { base.add(row * hdim * 2) as *const c_void }
                } else {
                    let mtp = self.mtp().unwrap();
                    unsafe { mtp.last_multi.as_ptr().add(slot * hdim * 2) as *const c_void }
                };
                self.mtp_write_row(slot, p, cur, hidden)?;
                let src = self.mtp().unwrap().ws.mixed.as_ptr() as *const c_void;
                self.mtp_head_logits(src, 1, cols, true)?
            } else {
                return Err(format!(
                    "the MTP head is at row {written} but the draft needs row {p}"
                ));
            };
            let d = logits.argmax(0).0;
            drafts.push(d);
            cur = d;
        }
        Ok(drafts)
    }

    pub fn mtp_sync(&mut self, slot: usize, tokens: &[u32], next_token: u32) -> Result<(), String> {
        self.mtp_sync_multi(&[(slot, tokens, next_token)])
    }

    pub fn mtp_sync_multi(&mut self, items: &[(usize, &[u32], u32)]) -> Result<(), String> {
        if self.mtp().is_none() {
            return Ok(());
        }
        struct Row {
            slot: usize,
            p: usize,
            tok: u32,
            src: usize,
            next_in_call: bool,
        }
        let mut rows: Vec<Row> = Vec::new();
        for &(slot, tokens, next) in items {
            let n = self.rt.last_rows[slot];
            if n == 0 {
                continue;
            }
            let b = self.seq_len(slot);
            let a = b - n;
            let head = self.mtp().unwrap().rows[slot];
            if head + 1 > b {
                continue;
            }
            if head < a {
                return Err(format!(
                    "the MTP head is at row {head} but the trunk's last forward of slot {slot} started at {a}"
                ));
            }
            if tokens.len() < b - a {
                return Err(format!("slot {slot}: {} tokens for a forward of {} rows", tokens.len(), b - a));
            }
            let off = self.rt.last_off[slot];
            for q in head..b {
                let tok = if q + 1 == b { next } else { tokens[q - a + 1] };
                rows.push(Row { slot, p: q, tok, src: off + q - a, next_in_call: q + 1 < b });
            }
        }
        if rows.is_empty() {
            return Ok(());
        }
        let hdim = self.as_qwen4().cfg.hc_count * self.as_qwen4().cfg.hidden_size;
        let h = self.as_qwen4().cfg.hidden_size;
        let chunk = self.mtp().unwrap().ws.max_tokens;
        let mut i0 = 0;
        while i0 < rows.len() {
            let part = &rows[i0..(i0 + chunk).min(rows.len())];
            let n = part.len();
            let toks: Vec<u32> = part.iter().map(|r| r.tok).collect();
            let positions: Vec<usize> = part.iter().map(|r| r.p).collect();
            let slots: Vec<usize> = part.iter().map(|r| r.slot).collect();
            let base = self.as_qwen4().ws.hidden.as_ptr() as *mut u8;
            let contiguous = part.windows(2).all(|w| w[1].src == w[0].src + 1);
            let hidden: *const c_void = if contiguous {
                unsafe { base.add(part[0].src * hdim * 2) as *const c_void }
            } else {
                let (rt, q) = self.split_qwen4();
                let mtp = q.drafter.get::<crate::arch::qwen4::mtp::MtpHead>().unwrap();
                let dst = mtp.ws.hidden.as_ptr() as *mut u8;
                let mut j = 0;
                while j < n {
                    let mut e = j + 1;
                    while e < n && part[e].src == part[e - 1].src + 1 {
                        e += 1;
                    }
                    copy_d2d(
                        &rt.stream,
                        unsafe { dst.add(j * hdim * 2) } as *mut c_void,
                        unsafe { base.add(part[j].src * hdim * 2) } as *const c_void,
                        (e - j) * hdim * 2,
                    )?;
                    j = e;
                }
                dst as *const c_void
            };
            let emb_from: Vec<(usize, usize)> = part
                .iter()
                .enumerate()
                .filter(|(_, r)| r.next_in_call && self.is_vision_placeholder(r.tok))
                .map(|(j, r)| (j, r.src + 1))
                .collect();
            self.mtp_layer_rows_emb(&toks, &positions, &slots, hidden, n, &emb_from)?;
            let (rt, q) = self.split_qwen4_mut();
            let mtp = q.drafter.get_mut::<crate::arch::qwen4::mtp::MtpHead>().unwrap();
            for (j, r) in part.iter().enumerate() {
                if j + 1 < n && part[j + 1].slot == r.slot {
                    continue;
                }
                let multi = unsafe { mtp.last_multi.as_ptr().add(r.slot * hdim * 2) } as *mut c_void;
                let sample = unsafe { mtp.last_sample.as_ptr().add(r.slot * h * 2) } as *mut c_void;
                let src_multi = unsafe { mtp.ws.hidden.as_ptr().add(j * hdim * 2) };
                let src_sample = unsafe { mtp.ws.mixed.as_ptr().add(j * h * 2) };
                copy_d2d(&rt.stream, multi, src_multi as *const c_void, hdim * 2)?;
                copy_d2d(&rt.stream, sample, src_sample as *const c_void, h * 2)?;
                mtp.rows[r.slot] = r.p + 1;
                let st = mtp.slot_state(r.slot);
                mtp.save_snapshot(r.slot, r.p, &st, &rt.stream)?;
            }
            i0 += n;
        }
        Ok(())
    }

    pub fn mtp_draft1_multi(&mut self, slots: &[usize], cols: usize) -> Result<Vec<(u32, f32)>, String> {
        let n = slots.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let h = self.as_qwen4().cfg.hidden_size;
        let vocab = self.unpadded_vocab_size();
        let src = {
            let (rt, q) = self.split_qwen4();
            let mtp = q.drafter.get::<crate::arch::qwen4::mtp::MtpHead>().ok_or("this checkpoint has no MTP head")?;
            if n > mtp.ws.logits_rows {
                return Err(format!("{n} rows of head logits, the head keeps {}", mtp.ws.logits_rows));
            }
            for &slot in slots {
                if mtp.rows[slot] != q.state.seq_len[slot] || q.state.seq_len[slot] == 0 {
                    return Err(format!(
                        "slot {slot}: the MTP head is at row {} but the trunk at {}",
                        mtp.rows[slot], q.state.seq_len[slot]
                    ));
                }
            }
            if slots.iter().enumerate().all(|(j, &s)| s == j) {
                mtp.last_sample.as_ptr() as *const c_void
            } else {
                let dst = mtp.ws.mixed.as_ptr() as *mut u8;
                let src_base = mtp.last_sample.as_ptr() as *const u8;
                for (j, &slot) in slots.iter().enumerate() {
                    copy_d2d(
                        &rt.stream,
                        unsafe { dst.add(j * h * 2) } as *mut c_void,
                        unsafe { src_base.add(slot * h * 2) } as *const c_void,
                        h * 2,
                    )?;
                }
                mtp.ws.mixed.as_ptr() as *const c_void
            }
        };
        let cols = cols.clamp(1, vocab);
        let logits = self.mtp_head_logits(src, n, cols, true)?;
        Ok((0..n).map(|j| logits.draft(j)).collect())
    }

    pub fn mtp_draft_next_multi(&mut self, seqs: &[(usize, u32)], cols: usize) -> Result<Vec<(u32, f32)>, String> {
        let n = seqs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let hdim = self.as_qwen4().cfg.hc_count * self.as_qwen4().cfg.hidden_size;
        let h = self.as_qwen4().cfg.hidden_size;
        let cols = cols.clamp(1, self.unpadded_vocab_size());
        let positions: Vec<usize> = {
            let (rt, q) = self.split_qwen4();
            let mtp = q.drafter.get::<crate::arch::qwen4::mtp::MtpHead>().ok_or("this checkpoint has no MTP head")?;
            let positions: Vec<usize> = seqs.iter().map(|&(slot, _)| mtp.rows[slot]).collect();
            for (&(slot, _), &p) in seqs.iter().zip(&positions) {
                if p < q.state.seq_len[slot] {
                    return Err(format!("slot {slot}: the MTP head is behind its trunk"));
                }
            }
            let dst = mtp.ws.hidden.as_ptr() as *mut u8;
            for (j, &(slot, _)) in seqs.iter().enumerate() {
                copy_d2d(
                    &rt.stream,
                    unsafe { dst.add(j * hdim * 2) } as *mut c_void,
                    unsafe { (mtp.last_multi.as_ptr() as *const u8).add(slot * hdim * 2) } as *const c_void,
                    hdim * 2,
                )?;
            }
            positions
        };
        let toks: Vec<u32> = seqs.iter().map(|q| q.1).collect();
        let slots: Vec<usize> = seqs.iter().map(|q| q.0).collect();
        let hidden = self.mtp().unwrap().ws.hidden.as_ptr() as *const c_void;
        self.mtp_layer_rows(&toks, &positions, &slots, hidden, n)?;
        let src = {
            let (rt, q) = self.split_qwen4_mut();
            let mtp = q.drafter.get_mut::<crate::arch::qwen4::mtp::MtpHead>().unwrap();
            for (j, &(slot, _)) in seqs.iter().enumerate() {
                let multi = unsafe { mtp.last_multi.as_ptr().add(slot * hdim * 2) } as *mut c_void;
                let sample = unsafe { mtp.last_sample.as_ptr().add(slot * h * 2) } as *mut c_void;
                copy_d2d(&rt.stream, multi, unsafe { mtp.ws.hidden.as_ptr().add(j * hdim * 2) } as *const c_void, hdim * 2)?;
                copy_d2d(&rt.stream, sample, unsafe { mtp.ws.mixed.as_ptr().add(j * h * 2) } as *const c_void, h * 2)?;
                mtp.rows[slot] = positions[j] + 1;
                let st = mtp.slot_state(slot);
                mtp.save_snapshot(slot, positions[j], &st, &rt.stream)?;
            }
            mtp.ws.mixed.as_ptr() as *const c_void
        };
        let logits = self.mtp_head_logits(src, n, cols, true)?;
        Ok((0..n).map(|j| logits.draft(j)).collect())
    }
}

/// The tokenizer's control tokens start here (`DraftVocabPolicy::special_first`).
const CTRL_FIRST: usize = 248044;

/// The id range `[first, vocab)` appended to a draft over the first `cols`
/// ids: the control tokens, but never ids the main span already covers.
fn ctrl_span(cols: usize, vocab: usize) -> (usize, usize) {
    let first = CTRL_FIRST.max(cols);
    (first, vocab.saturating_sub(first))
}

/// The best of two spans: the main prefix's argmax and the control tail's.
/// A tie goes to the lower id (the main span), as `pick::argmax` does.
fn merged_argmax(main: &[f32], ctrl: &[f32], ctrl_first: usize) -> (u32, f32) {
    let d = argmax(main);
    let m = main.get(d as usize).copied().unwrap_or(f32::NEG_INFINITY);
    if ctrl.is_empty() {
        return (d, m);
    }
    let c = argmax(ctrl);
    let cm = ctrl[c as usize];
    if cm > m || !(m > f32::NEG_INFINITY) && cm > f32::NEG_INFINITY {
        (ctrl_first as u32 + c, cm)
    } else {
        (d, m)
    }
}

/// Head logits for `rows` rows: `rows * cols` main values, then
/// `rows * nctrl` control-tail values (ids from `ctrl_first`).
struct HeadLogits {
    data: Vec<f32>,
    rows: usize,
    cols: usize,
    ctrl_first: usize,
    nctrl: usize,
}

impl HeadLogits {
    fn parts(&self, j: usize) -> (&[f32], &[f32]) {
        let main = &self.data[j * self.cols..(j + 1) * self.cols];
        let base = self.rows * self.cols;
        (main, &self.data[base + j * self.nctrl..base + (j + 1) * self.nctrl])
    }

    /// Greedy token of row `j` and its logit.
    fn argmax(&self, j: usize) -> (u32, f32) {
        let (main, ctrl) = self.parts(j);
        merged_argmax(main, ctrl, self.ctrl_first)
    }

    /// The draft of row `j` and its confidence (the softmax mass of the
    /// winner over the columns the draft considers).
    fn draft(&self, j: usize) -> (u32, f32) {
        let (main, ctrl) = self.parts(j);
        let (d, m) = merged_argmax(main, ctrl, self.ctrl_first);
        let z: f32 = main.iter().chain(ctrl).map(|x| (x - m).exp()).sum();
        (d, 1.0 / z)
    }
}

#[cfg(test)]
mod ctrl_tests {
    use super::*;

    #[test]
    fn the_control_tail_never_overlaps_the_main_span() {
        assert_eq!(ctrl_span(65536, 248320), (248044, 276));
        assert_eq!(ctrl_span(250000, 248320), (250000, 0));
        assert_eq!(ctrl_span(248320, 248320), (248320, 0));
        assert_eq!(ctrl_span(248100, 248320), (248100, 220));
    }

    #[test]
    fn merged_argmax_picks_the_best_across_both_spans() {
        let main = [0.1f32, 0.9, 0.3];
        assert_eq!(merged_argmax(&main, &[], 100), (1, 0.9));
        assert_eq!(merged_argmax(&main, &[0.2, 1.5, 0.0], 100), (101, 1.5));
        assert_eq!(merged_argmax(&main, &[0.9, 0.1], 100), (1, 0.9), "a tie keeps the lower id");
        assert_eq!(merged_argmax(&main, &[0.5], 100), (1, 0.9));
    }

    #[test]
    fn a_draft_row_reads_its_own_slice_of_both_spans() {
        let l = HeadLogits { data: vec![0.0, 2.0, 5.0, 1.0, /*ctrl*/ 3.0, 0.0, 0.0, 4.0], rows: 2, cols: 2, ctrl_first: 10, nctrl: 2 };
        assert_eq!(l.argmax(0), (10, 3.0));
        assert_eq!(l.argmax(1), (0, 5.0));
        let (d, conf) = l.draft(0);
        assert_eq!(d, 10);
        let z = (0.0f32 - 3.0).exp() + (2.0f32 - 3.0).exp() + 1.0 + (0.0f32 - 3.0).exp();
        assert!((conf - 1.0 / z).abs() < 1e-6);
    }
}

#[cfg(test)]
mod bufspec_tests {
    //! CPU only: the MTP head's request table.
    use super::*;
    use crate::testcfg;
    use tenyak_cuda::bufspec::BufBacking;

    /// Six device rows in allocation order, sized by the config, the slots and
    /// the rows; a snapshot keeps at least two rows.
    #[test]
    fn bufspec_mtp_head_table() {
        for (name, cfg) in testcfg::all() {
            for (slots, max_rows, snap_rows) in [(1usize, 1usize, 1usize), (2, 16, 8), (4, 2048, 2)] {
                let ctx = format!("{name} slots={slots} rows={max_rows} snap={snap_rows}");
                let table = mtp_head_specs(&cfg, slots, max_rows, snap_rows);
                table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
                let r = table.rows();
                assert_eq!(r.len(), 6, "{ctx}");
                let h = cfg.hidden_size;
                let hdim = cfg.hc_count * h;
                let per: usize = [
                    cfg.indexer_compress_ratio * cfg.indexer_head_dim * 2,
                    cfg.indexer_compress_ratio * 4,
                    4,
                    4,
                    4,
                ]
                .iter()
                .sum();
                let want = [
                    slots * hdim * 2,
                    slots * h * 2,
                    max_rows * h * 2,
                    max_rows * hdim * 2,
                    max_rows * hdim * 2,
                    slots * snap_rows.max(2) * per,
                ];
                for (row, w) in r.iter().zip(want) {
                    assert_eq!(row.spec.bytes, w, "{ctx}: {}", row.spec.name);
                }
                assert!(
                    r.iter().all(|row| row.backing == BufBacking::Device && !row.is_alias() && row.index.is_none()),
                    "{ctx}"
                );
                assert_eq!(table.total(BufBacking::Device).unwrap(), want.iter().sum::<usize>(), "{ctx}");
                // the cursor hands the rows out in that order
                let mut cur = table.cursor().unwrap();
                for row in r {
                    assert_eq!(cur.next_device(row.spec.name, None).unwrap(), row.spec.bytes, "{ctx}");
                }
                cur.finish().unwrap();
            }
        }
    }
}
