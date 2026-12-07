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
//! `docs/MTP.md` §9.1).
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

use tenyak_cuda::{ops, DeviceBuf, Stream};
use tenyak_model::TextConfig;

use crate::state::{Layered, QsaState};
use crate::weights::MtpWeights;
use crate::workspace::Workspace;

/// The head's own QSA layer state (one sparse-attention layer).
///
/// The layout mirrors the trunk's: `[slots, ...]` per layer, so the kernels
/// can index it by slot.
pub struct MtpState {
    /// `[slots, max_len, row]` in the trunk's KV format (see
    /// [`crate::state::StatePool`]'s `kv_k`)
    kv_k: Layered,
    kv_v: Layered,
    /// bf16 `[slots, max_groups, indexer_head_dim]`
    idx_k: Layered,
    /// bf16 `[slots, ratio, indexer_head_dim]`
    idx_tail: Layered,
    /// i32 `[slots, ratio]`
    idx_tail_pos: Layered,
    /// i32 `[slots]`
    idx_tail_len: Layered,
    /// i32 `[slots]`
    idx_ngroups: Layered,
    /// i32 `[slots]`
    kv_len: Layered,
    /// Bytes of one KV row and of one pooled indexer key, and tokens per key.
    row: usize,
    group: usize,
    ratio: usize,
    /// The trunk pool's per-slot strides.
    max_len: usize,
    max_groups: usize,
    /// The KV rows' format (the trunk's).
    kv_dtype: tenyak_cuda::kernels::KvDtype,
}

impl MtpState {
    /// `max_len` and `max_groups` are the trunk's (the kernels take the
    /// trunk pool's strides for the head's layer too); `paged`: the KV rows
    /// and pooled keys are backed on demand, as the trunk's are.
    pub fn new(
        cfg: &TextConfig,
        slots: usize,
        max_len: usize,
        max_groups: usize,
        paged: bool,
        kv_dtype: tenyak_cuda::kernels::KvDtype,
    ) -> Result<Self, String> {
        let ratio = cfg.indexer_compress_ratio;
        let idx_dim = cfg.indexer_head_dim;
        let positional = if paged { Layered::new_paged } else { Layered::new };
        let row = crate::state::StatePool::kv_row_bytes(cfg, kv_dtype)?;
        let kv_per = crate::state::kv_slice_bytes(max_len, row, paged);
        Ok(Self {
            kv_k: positional(1, slots, kv_per, "mtp kv_k")?,
            kv_v: positional(1, slots, kv_per, "mtp kv_v")?,
            idx_k: positional(1, slots, max_groups * idx_dim * 2, "mtp idx_k")?,
            idx_tail: Layered::new(1, slots, ratio * idx_dim * 2, "mtp idx_tail")?,
            idx_tail_pos: Layered::new(1, slots, ratio * 4, "mtp idx_tail_pos")?,
            idx_tail_len: Layered::new(1, slots, 4, "mtp idx_tail_len")?,
            idx_ngroups: Layered::new(1, slots, 4, "mtp idx_ngroups")?,
            kv_len: Layered::new(1, slots, 4, "mtp kv_len")?,
            row,
            group: idx_dim * 2,
            ratio,
            max_len,
            max_groups,
            kv_dtype,
        })
    }

    /// Per-layer bytes `(KV rows, pooled keys)` for rows below `end` plus
    /// [`crate::state::KV_PAD`] (the trunk's rule, see `StatePool::kv_want`).
    fn kv_want(&self, end: usize) -> (usize, usize) {
        let rows = (end + crate::state::KV_PAD).min(self.max_len);
        (rows * self.row, (rows.div_ceil(self.ratio) + 1).min(self.max_groups) * self.group)
    }
    /// See [`crate::state::StatePool::kv_need`].
    pub fn kv_need(&self, slot: usize, end: usize) -> usize {
        let (kv, idx) = self.kv_want(end);
        self.kv_k.need(slot, kv) + self.kv_v.need(slot, kv) + self.idx_k.need(slot, idx)
    }
    /// See [`crate::state::StatePool::kv_commit`].
    pub fn kv_commit(&self, slot: usize, end: usize) -> Result<usize, String> {
        let (kv, idx) = self.kv_want(end);
        Ok(self.kv_k.commit(slot, kv)? + self.kv_v.commit(slot, kv)? + self.idx_k.commit(slot, idx)?)
    }
    /// See [`crate::state::StatePool::kv_trim`].
    pub fn kv_trim(&self, slot: usize, keep: Option<usize>) -> Result<usize, String> {
        let (kv, idx) = keep.map_or((0, 0), |e| self.kv_want(e));
        Ok(self.kv_k.trim(slot, kv)? + self.kv_v.trim(slot, kv)? + self.idx_k.trim(slot, idx)?)
    }
    /// See [`crate::state::StatePool::kv_committed`].
    pub fn kv_committed(&self, slot: usize) -> usize {
        self.kv_k.committed(slot) + self.kv_v.committed(slot) + self.idx_k.committed(slot)
    }
    /// See [`crate::state::StatePool::kv_rows`].
    pub fn kv_rows(&self, slot: usize) -> usize {
        if !self.kv_k.is_paged() {
            return self.max_len;
        }
        let kv = self.kv_k.committed_per_layer(slot).min(self.kv_v.committed_per_layer(slot)) / self.row;
        let groups = self.idx_k.committed_per_layer(slot) / self.group;
        kv.min(groups.saturating_sub(1) * self.ratio)
    }
    /// See [`crate::state::StatePool::kv_fresh`].
    pub fn kv_fresh(&self, end: usize) -> usize {
        if !self.kv_k.is_paged() {
            return 0;
        }
        let (kv, idx) = self.kv_want(end);
        let g = tenyak_cuda::VmmRange::granularity().max(1);
        let r = |b: usize, per: usize| b.next_multiple_of(g).min(per);
        2 * r(kv, self.kv_k.per) + r(idx, self.idx_k.per)
    }

    /// The head's KV rows `[0, r)` (k, then v) and the pooled indexer keys of
    /// the `r / ratio` complete groups of one slot (see
    /// [`crate::state::StatePool::positional`]).  `kv` / `idx` select them.
    pub(crate) fn positional(&self, slot: usize, r: usize, kv: bool, idx: bool) -> Vec<(*mut c_void, usize)> {
        let mut v = Vec::new();
        if kv {
            v.push((self.kv_k.at(0, slot), r * self.row));
            v.push((self.kv_v.at(0, slot), r * self.row));
        }
        if idx {
            v.push((self.idx_k.at(0, slot), (r / self.ratio) * self.group));
        }
        v
    }

    /// The layer-base pointers the QSA kernels index by slot.
    pub fn qsa_state(&self) -> QsaState {
        QsaState {
            kv_k: self.kv_k.at(0, 0),
            kv_v: self.kv_v.at(0, 0),
            idx_k: self.idx_k.at(0, 0),
            idx_tail: self.idx_tail.at(0, 0),
            idx_tail_pos: self.idx_tail_pos.at(0, 0) as *mut i32,
            idx_tail_len: self.idx_tail_len.at(0, 0) as *mut i32,
            idx_ngroups: self.idx_ngroups.at(0, 0) as *mut i32,
            kv_len: self.kv_len.at(0, 0) as *mut i32,
            kv_dtype: self.kv_dtype,
            kv_slot: self.kv_k.per,
        }
    }

    pub fn device_bytes(&self) -> usize {
        self.kv_k.bytes()
            + self.kv_v.bytes()
            + self.idx_k.bytes()
            + self.idx_tail.bytes()
            + self.idx_tail_pos.bytes()
            + self.idx_tail_len.bytes()
            + self.idx_ngroups.bytes()
            + self.kv_len.bytes()
    }

    /// Zero one slot's head state (`TENYAK_RESET_POISON`: see
    /// [`crate::state::StatePool::reset_slot`]).
    pub fn reset_slot(&self, slot: usize) -> Result<(), String> {
        for (l, positional) in [
            (&self.kv_k, true),
            (&self.kv_v, true),
            (&self.idx_k, true),
            (&self.idx_tail, false),
            (&self.idx_tail_pos, false),
            (&self.idx_tail_len, false),
            (&self.idx_ngroups, false),
            (&self.kv_len, false),
        ] {
            let value = if crate::state::reset_poison(positional) { 0xFF } else { 0 };
            // (a paged buffer: the pages it has)
            tenyak_cuda::memset(l.at(0, slot), value, l.committed_per_layer(slot)).map_err(|e| format!("mtp reset: {e}"))?;
        }
        Ok(())
    }

    /// [`MtpState::reset_slot`] without the positional buffers (KV rows,
    /// pooled indexer keys); see [`crate::state::StatePool::reset_slot_state`].
    pub fn reset_slot_state(&self, slot: usize) -> Result<(), String> {
        for l in [&self.idx_tail, &self.idx_tail_pos, &self.idx_tail_len, &self.idx_ngroups, &self.kv_len] {
            tenyak_cuda::memset(l.at(0, slot), 0, l.per).map_err(|e| format!("mtp reset: {e}"))?;
        }
        Ok(())
    }
}

/// The MTP head: weights, workspace, state.
pub struct MtpHead {
    pub w: MtpWeights,
    /// The head's own activation workspace.
    pub ws: Workspace,
    /// The head's own QSA layer state.
    pub state: MtpState,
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
        // logits are only ever taken for a few rows (a draft is one row; the
        // checks take a chunk's worth), so the buffer is not sized by
        // max_rows: at 2048 rows it would be 1 GB
        let ws = Workspace::new(cfg, max_rows, max_rows.min(256))?;
        let state = MtpState::new(cfg, slots, max_len, max_groups, paged, kv_dtype)?;
        let h = cfg.hidden_size;
        let hdim = cfg.hc_count * h;
        let last_multi =
            DeviceBuf::new(slots * hdim * 2).map_err(|e| format!("mtp multi: {e}"))?;
        let last_sample = DeviceBuf::new(slots * h * 2).map_err(|e| format!("mtp sample: {e}"))?;
        let ratio = cfg.indexer_compress_ratio;
        let idx_dim = cfg.indexer_head_dim;
        let z = DeviceBuf::new(max_rows * h * 2).map_err(|e| format!("mtp z: {e}"))?;
        let f = DeviceBuf::new(max_rows * hdim * 2).map_err(|e| format!("mtp f: {e}"))?;
        let zr = DeviceBuf::new(max_rows * hdim * 2).map_err(|e| format!("mtp zr: {e}"))?;
        let snap_layout = [ratio * idx_dim * 2, ratio * 4, 4, 4, 4];
        let per: usize = snap_layout.iter().sum();
        let snap_rows = snap_rows.max(2);
        let snapshots = DeviceBuf::new(slots * snap_rows * per)
            .map_err(|e| format!("mtp snapshot: {e}"))?;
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

    pub fn device_bytes(&self) -> usize {
        self.ws.device_bytes()
            + self.state.device_bytes()
            + self.snapshots.bytes()
            + self.z.bytes()
            + self.f.bytes()
            + self.zr.bytes()
            + self.last_multi.bytes()
            + self.last_sample.bytes()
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
    /// [`crate::state::StatePool::reset_slot_state`]).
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

    /// The head's QSA state for one slot.
    pub fn slot_state(&self, slot: usize) -> QsaState {
        let s = self.state.qsa_state();
        let per = |l: &Layered| l.per;
        QsaState {
            kv_k: unsafe { (s.kv_k as *mut u8).add(slot * per(&self.state.kv_k)) as *mut c_void },
            kv_v: unsafe { (s.kv_v as *mut u8).add(slot * per(&self.state.kv_v)) as *mut c_void },
            idx_k: unsafe { (s.idx_k as *mut u8).add(slot * per(&self.state.idx_k)) as *mut c_void },
            idx_tail: unsafe {
                (s.idx_tail as *mut u8).add(slot * per(&self.state.idx_tail)) as *mut c_void
            },
            idx_tail_pos: unsafe {
                s.idx_tail_pos.add(slot * per(&self.state.idx_tail_pos) / 4)
            },
            idx_tail_len: unsafe {
                s.idx_tail_len.add(slot * per(&self.state.idx_tail_len) / 4)
            },
            idx_ngroups: unsafe {
                s.idx_ngroups.add(slot * per(&self.state.idx_ngroups) / 4)
            },
            kv_len: unsafe { s.kv_len.add(slot * per(&self.state.kv_len) / 4) },
            kv_dtype: s.kv_dtype,
            kv_slot: s.kv_slot,
        }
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

/// `cudaMemcpyDeviceToDevice`.
const MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

/// Copy `bytes` from one device range to another.
fn copy_d2d(
    stream: &Stream,
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
) -> Result<(), String> {
    tenyak_cuda::memcpy_async(dst, src, bytes, MEMCPY_DEVICE_TO_DEVICE, stream)
        .map_err(|e| format!("device copy: {e}"))
}

// ---------------------------------------------------------------------------
// The head, on the engine
// ---------------------------------------------------------------------------

use crate::forward::Engine;
use crate::hc::hyper_connection;

/// What one speculative step produced.
#[derive(Debug, Clone)]
pub struct SpecStep {
    /// How many of the drafted tokens the trunk accepted.
    pub accepted: usize,
    /// The tokens this step commits: the accepted drafts, then the bonus
    /// token the trunk sampled from the first rejected position.
    pub tokens: Vec<u32>,
    /// Rows the verify forward ran (the drafts plus the token before them).
    pub verified_rows: usize,
}

/// Where one speculative step's wall clock went.
///
/// A speculative step is *two* trunk forwards whenever the head is not fully
/// accepted (the rollback replay), so this is what decides whether the head
/// pays for itself.
/// One sequence of a [`Engine::spec_verify_multi`].
#[derive(Debug, Clone)]
pub struct SpecSeq {
    pub slot: usize,
    /// The token at position `seq_len[slot]`, not yet run through the trunk.
    pub token: u32,
    /// The drafted tokens after it (may be empty: a plain decode row).
    pub drafts: Vec<u32>,
    /// Keep this sequence's MTP head in step with its trunk.
    pub sync_head: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SpecTiming {
    /// The head's `k` draft rows plus their `lm_head` GEMMs.
    pub draft_s: f64,
    /// The trunk's batched verify forward over `k + 1` tokens.
    pub verify_s: f64,
    /// Restoring the state snapshot and replaying the accepted tokens.
    pub rollback_s: f64,
    /// Filling the head's rows the step made fillable.
    pub sync_s: f64,
    /// How many times a rollback happened.
    pub rollbacks: usize,
    /// How many steps this covers.
    pub steps: usize,
}

use crate::pick::argmax;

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
        let mtp = self.mtp.as_ref().ok_or("this checkpoint has no MTP head")?;
        if t > mtp.ws.max_tokens {
            return Err(format!(
                "the MTP head's workspace holds {} rows, but {t} were requested",
                mtp.ws.max_tokens
            ));
        }
        // A pooled KV cache: the trunk's forward backed these rows (the head
        // writes at most the draft length past the trunk, inside the slack);
        // refuse rather than let a kernel touch an unmapped page.
        if self.state.paged {
            if let Some((&p, &s)) = positions.iter().zip(slots).find(|&(&p, &s)| p >= mtp.state.kv_rows(s)) {
                return Err(format!("MTP head: row {p} of slot {s} is not backed ({} rows are)", mtp.state.kv_rows(s)));
            }
        }
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hdim = hc * h;
        let eps = cfg.rms_norm_eps;
        let low = cfg.hc_lowrank;
        let s = &self.stream;
        let ws = &mtp.ws;

        let ids: Vec<i32> = tokens.iter().map(|x| *x as i32).collect();
        let pos: Vec<i32> = positions.iter().map(|x| *x as i32).collect();
        // the head's attention rotates by the trunk's rotary rows (M-RoPE
        // after an image), as vLLM's MTP does with the target's positions
        self.set_rope_rows(ws, slots.iter().copied().zip(positions.iter().copied()))?;
        let slots: Vec<i32> = slots.iter().map(|x| *x as i32).collect();
        ws.token_ids.copy_from_host(&ids).map_err(|e| format!("mtp ids: {e}"))?;
        ws.positions.copy_from_host(&pos).map_err(|e| format!("mtp pos: {e}"))?;
        ws.slots.copy_from_host(&slots).map_err(|e| format!("mtp slots: {e}"))?;

        // the token embedding
        let emb = self.store.device_ptr(self.w.embed_tokens)?;
        ops::gather_rows(
            s,
            emb as *const c_void,
            ws.token_ids.as_ptr(),
            ws.emb.as_ptr(),
            t,
            h,
        )
        .map_err(|e| format!("mtp embed: {e}"))?;
        // runs of rows whose embedding comes from the trunk
        let mut i = 0;
        while i < emb_from.len() {
            let mut e = i + 1;
            while e < emb_from.len() && emb_from[e].0 == emb_from[e - 1].0 + 1 && emb_from[e].1 == emb_from[e - 1].1 + 1 {
                e += 1;
            }
            let (dst, src) = emb_from[i];
            if dst + (e - i) > t || src + (e - i) > self.ws.max_tokens {
                return Err("mtp: embedding rows out of range".into());
            }
            copy_d2d(
                s,
                unsafe { (ws.emb.as_ptr() as *mut u8).add(dst * h * 2) } as *mut c_void,
                unsafe { (self.ws.emb.as_ptr() as *const u8).add(src * h * 2) } as *const c_void,
                (e - i) * h * 2,
            )?;
            i = e;
        }
        self.cap("mtp.emb_raw", ws.emb.as_ptr(), t * h);

        // the two pre-FC norms: `1 + w`, the hidden one over all hc*hidden
        // elements (one RMS, not one per stream)
        let w_pe = self.store.device_ptr(mtp.w.pre_fc_norm_embedding)?;
        self.cap("mtp.w_emb", w_pe as *mut c_void, h);
        let w_ph = self.store.device_ptr(mtp.w.pre_fc_norm_hidden)?;
        ops::rmsnorm(s, ws.emb.as_ptr(), w_pe as *const c_void, ws.emb.as_ptr(), t, h, eps, true)
            .map_err(|e| format!("mtp norm emb: {e}"))?;
        self.cap("mtp.normed_emb", ws.emb.as_ptr(), t * h);
        // `docs/MTP.md` §9.1 leaves one real ambiguity: vLLM and SGLang take a
        // single RMS over all `hc_count * hidden` elements, llama.cpp takes one
        // per stream.  The checkpoint's `[hc_count * hidden]` gamma fits both,
        // so the reading has to be settled by measurement — hence the switch.
        // `TENYAK_MTP_HIDDEN_NORM=stream` selects llama.cpp's reading.
        let per_stream = std::env::var("TENYAK_MTP_HIDDEN_NORM").as_deref() == Ok("stream");
        if per_stream {
            ops::rmsnorm_grouped(
                s,
                hidden,
                w_ph as *const c_void,
                ws.normed.as_ptr(),
                t,
                hdim,
                h,
                eps,
            )
            .map_err(|e| format!("mtp norm hidden (stream): {e}"))?;
        } else {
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
        }
        self.cap("mtp.normed_hidden", ws.normed.as_ptr(), t * hdim);

        // Z = fc_embedding(x~)
        let w_fe = self.store.device_ptr(mtp.w.fc_embedding)?;
        self.lt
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
        self.cap("mtp.z", mtp.z.as_ptr(), t * h);

        // F = fc_hidden(S~), one row per (token, stream): the weight is shared
        // by all hc_count streams
        let w_fh = self.store.device_ptr(mtp.w.fc_hidden)?;
        self.lt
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
        self.cap("mtp.f", mtp.f.as_ptr(), t * hdim);

        // S' = F + Z, the embedding broadcast over the streams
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
        self.cap("mtp.fused", ws.hidden.as_ptr(), t * hdim);

        // ---- the MTP decoder layer ---------------------------------------
        hyper_connection(
            &self.lt,
            s,
            &self.store,
            &mtp.w.attn_hc,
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
        self.cap("mtp.attn_mixed", ws.mixed.as_ptr(), t * h);
        // The QSA kernels index the state by the per-token slot id in
        // `ws.slots`, so they must be handed the **layer base** — handing them
        // a slot's slice as well would offset twice and walk off the end of the
        // allocation for any slot but 0.
        self.qsa_block(
            ws,
            &mtp.state.qsa_state(),
            &mtp.w.qsa,
            "mtp",
            self.inject_mtp_dir.as_deref(),
            t,
            h,
        )?;
        self.cap("mtp.attn_block", ws.block_out.as_ptr(), t * h);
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
        self.cap("mtp.after_attn", ws.hidden.as_ptr(), t * hdim);
        let width = cfg.indexer_budget + cfg.indexer_compress_ratio - 1;
        self.cap_i32("qsa.mtp.topk_indices", ws.idx_out.as_ptr(), t * width);

        hyper_connection(
            &self.lt,
            s,
            &self.store,
            &mtp.w.mlp_hc,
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
        self.cap("mtp.mlp_mixed", ws.mixed.as_ptr(), t * h);
        self.moe_block(ws, &mtp.w.moe, "mtp", self.inject_mtp_dir.as_deref(), t, h)?;
        self.cap("mtp.mlp_block", ws.block_out.as_ptr(), t * h);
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

        // the final mixer collapses the multi stream into the lm_head's input
        hyper_connection(
            &self.lt,
            s,
            &self.store,
            &mtp.w.mixer,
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
        // the two outputs: the lm_head's input and the next draft step's input
        self.cap("mtp.sample_hidden", ws.mixed.as_ptr(), t * h);
        self.cap("mtp.multi_hidden", ws.hidden.as_ptr(), t * hdim);
        Ok(())
    }

    /// The MTP head's logits for the rows the layer just produced.
    ///
    /// The head shares the trunk's `lm_head`, so this is one GEMM over the
    /// `sample_hidden` the layer produced.
    pub fn mtp_logits(&self, rows: usize) -> Result<Vec<f32>, String> {
        let mtp = self.mtp.as_ref().ok_or("this checkpoint has no MTP head")?;
        self.mtp_logits_from(mtp.ws.mixed.as_ptr() as *const c_void, rows)
    }

    /// The MTP head's logits for a `sample_hidden` already held elsewhere.
    pub fn mtp_logits_from(&self, src: *const c_void, rows: usize) -> Result<Vec<f32>, String> {
        self.mtp_logits_cols(src, rows, self.cfg.vocab_size)
    }

    /// The head's logits over the first `vocab` token ids only.
    fn mtp_logits_cols(&self, src: *const c_void, rows: usize, vocab: usize) -> Result<Vec<f32>, String> {
        let mtp = self.mtp.as_ref().ok_or("this checkpoint has no MTP head")?;
        if rows > mtp.ws.logits_rows {
            return Err(format!("{rows} rows of head logits, the head keeps {}", mtp.ws.logits_rows));
        }
        let h = self.cfg.hidden_size;
        let head = self.store.device_ptr(self.w.lm_head)?;
        self.lt.gemm_bf16_raw(
            &self.stream,
            src,
            head as *const c_void,
            mtp.ws.logits.as_ptr(),
            rows,
            vocab,
            h,
        )
        .map_err(|e| format!("mtp lm_head: {e}"))?;
        let mut bits = vec![0u16; rows * vocab];
        mtp.ws
            .logits
            .copy_to_host(&mut bits)
            .map_err(|e| format!("mtp logits d2h: {e}"))?;
        Ok(bits.into_iter().map(tenyak_cuda::bf16_to_f32).collect())
    }

    /// The head's logits for the last row it wrote in `slot`.
    ///
    /// A draft step whose row is already in the head's cache reads the row's
    /// `sample_hidden` from here rather than from the head's workspace, which
    /// may since have been overwritten by a longer chunk.
    pub fn mtp_logits_slot(&self, slot: usize) -> Result<Vec<f32>, String> {
        let mtp = self.mtp.as_ref().ok_or("this checkpoint has no MTP head")?;
        let h = self.cfg.hidden_size;
        let src = unsafe { mtp.last_sample.as_ptr().add(slot * h * 2) } as *const c_void;
        self.mtp_logits_from(src, 1)
    }
}

impl Engine {
    /// The head's row `p`: the token at position `p + 1` and the trunk's
    /// hidden state at position `p`.
    ///
    /// The row is written into the head's own KV cache and indexer tables,
    /// and the head's `multi_hidden` (the next draft step's input) and
    /// `sample_hidden` (the lm_head's input) are kept.
    fn mtp_write_row(
        &mut self,
        slot: usize,
        p: usize,
        token: u32,
        hidden: *const c_void,
    ) -> Result<(), String> {
        let hdim = self.cfg.hc_count * self.cfg.hidden_size;
        let h = self.cfg.hidden_size;
        self.mtp_layer(&[token], &[p], slot, hidden, 1)?;
        // keep the row's outputs for the next draft step
        {
            let mtp = self.mtp.as_ref().ok_or("no MTP head")?;
            let multi = unsafe { mtp.last_multi.as_ptr().add(slot * hdim * 2) } as *mut c_void;
            let sample = unsafe { mtp.last_sample.as_ptr().add(slot * h * 2) } as *mut c_void;
            copy_d2d(&self.stream, multi, mtp.ws.hidden.as_ptr() as *const c_void, hdim * 2)?;
            copy_d2d(&self.stream, sample, mtp.ws.mixed.as_ptr() as *const c_void, h * 2)?;
        }
        {
            let mtp = self.mtp.as_mut().ok_or("no MTP head")?;
            mtp.rows[slot] = p + 1;
        }
        let mtp = self.mtp.as_ref().ok_or("no MTP head")?;
        let st = mtp.slot_state(slot);
        mtp.save_snapshot(slot, p, &st, &self.stream)?;
        Ok(())
    }

    /// Draft `k` tokens with the MTP head.
    ///
    /// `token` is the token at position `l` (the trunk's next token); the
    /// head's row `l - 1` fuses it with the trunk's hidden state at position
    /// `l - 1`, and the recursion continues with the head's own
    /// `multi_hidden`.
    pub fn mtp_draft(&mut self, slot: usize, token: u32, k: usize) -> Result<Vec<u32>, String> {
        let cols = draft_vocab(self.cfg.vocab_size);
        self.mtp_draft_cols(slot, token, k, cols)
    }

    /// [`Engine::mtp_draft`] over the first `cols` token ids only.
    pub fn mtp_draft_cols(&mut self, slot: usize, token: u32, k: usize, cols: usize) -> Result<Vec<u32>, String> {
        let cols = cols.clamp(1, self.cfg.vocab_size);
        let l = self.state.seq_len[slot];
        if l == 0 {
            return Err("cannot draft before the trunk has seen a token".into());
        }
        if self.mtp.is_none() {
            return Err("this checkpoint has no MTP head".into());
        }
        let hdim = self.cfg.hc_count * self.cfg.hidden_size;
        let mut drafts = Vec::with_capacity(k);
        let mut cur = token;
        for i in 0..k {
            let p = l - 1 + i;
            let written = self.mtp.as_ref().unwrap().rows[slot];
            let logits = if written == p + 1 {
                // The row is already in the head's cache (the context fill
                // wrote it, and it is the head's last row for this slot): reuse
                // its outputs.  `last_sample`/`last_multi` hold exactly that
                // row, whereas the head's workspace may hold a longer chunk.
                let mtp = self.mtp.as_ref().unwrap();
                let h = self.cfg.hidden_size;
                let src = unsafe { mtp.last_sample.as_ptr().add(slot * h * 2) } as *const c_void;
                self.mtp_logits_cols(src, 1, cols)?
            } else if written == p {
                // the row is the next one to write
                let hidden: *const c_void = if i == 0 {
                    // The trunk's pre-final-mixer state at position l - 1.
                    // The last forward's output holds `last_rows` rows
                    // starting at that forward's first position, and position
                    // l - 1 is its last one.
                    let rows = self.last_rows[slot];
                    if rows == 0 {
                        return Err("the trunk has not run yet".into());
                    }
                    let base = self.ws.hidden.as_ptr() as *mut u8;
                    let row = self.last_off[slot] + rows - 1;
                    unsafe { base.add(row * hdim * 2) as *const c_void }
                } else {
                    let mtp = self.mtp.as_ref().unwrap();
                    unsafe { mtp.last_multi.as_ptr().add(slot * hdim * 2) as *const c_void }
                };
                self.mtp_write_row(slot, p, cur, hidden)?;
                let mtp = self.mtp.as_ref().unwrap();
                self.mtp_logits_cols(mtp.ws.mixed.as_ptr() as *const c_void, 1, cols)?
            } else {
                return Err(format!(
                    "the MTP head is at row {written} but the draft needs row {p}"
                ));
            };
            // the head's logits -> the drafted token
            let d = argmax(&logits);
            drafts.push(d);
            cur = d;
        }
        Ok(drafts)
    }

    /// Fill the head's rows that the last forward made fillable.
    ///
    /// The head's row `p` needs the trunk's hidden state at position `p` and
    /// the token at position `p + 1`.  After a forward over the positions
    /// `[a, b)` the token at position `b` is `next_token`, so the rows up to
    /// `b - 1` can be filled: the hidden state is the forward's output and
    /// the tokens are the forward's input, shifted by one.
    ///
    /// The fill starts at the head's current row, not at `a`: a draft step
    /// has already written rows past `a` (the recursion's own rows), and
    /// those rows must not be rewritten.  The head's indexer pools
    /// consecutive positions into compression groups, so a row rewritten at a
    /// lower position would corrupt its bookkeeping.
    ///
    /// This must be called after every forward that extends the context,
    /// before the first draft.
    pub fn mtp_sync(&mut self, slot: usize, tokens: &[u32], next_token: u32) -> Result<(), String> {
        if self.mtp.is_none() {
            return Ok(());
        }
        let rows = self.last_rows[slot];
        if rows == 0 {
            return Ok(());
        }
        let b = self.state.seq_len[slot];
        let a = b - rows;
        let hdim = self.cfg.hc_count * self.cfg.hidden_size;
        let head = self.mtp.as_ref().unwrap().rows[slot];
        if head > b - 1 {
            // the head is already ahead of the trunk (a draft wrote rows the
            // trunk has not reached yet): nothing to fill
            return Ok(());
        }
        if head < a {
            return Err(format!(
                "the MTP head is at row {head} but the trunk's last forward started at {a}"
            ));
        }
        // chunked so the head's workspace stays small
        let chunk = self.mtp.as_ref().unwrap().ws.max_tokens;
        let mut p = head;
        while p < b {
            let n = (b - p).min(chunk);
            // the row q needs the token at q + 1: the forward's tokens shifted
            // by one, and the token sampled at `b` for the last row
            let mut toks: Vec<u32> = Vec::with_capacity(n);
            for q in p..p + n {
                toks.push(if q + 1 == b {
                    next_token
                } else {
                    tokens[q - a + 1]
                });
            }
            let positions: Vec<usize> = (p..p + n).collect();
            let base = self.ws.hidden.as_ptr() as *mut u8;
            let row = self.last_off[slot] + p - a;
            let hidden = unsafe { base.add(row * hdim * 2) as *const c_void };
            self.mtp_layer(&toks, &positions, slot, hidden, n)?;
            // keep the last row's outputs and the indexer bookkeeping.  The
            // chunk's *last* row is the one the next draft step continues
            // from, and it is `n - 1` rows into the head's workspace.
            {
                let mtp = self.mtp.as_ref().unwrap();
                let h = self.cfg.hidden_size;
                let multi = unsafe { mtp.last_multi.as_ptr().add(slot * hdim * 2) } as *mut c_void;
                let sample =
                    unsafe { mtp.last_sample.as_ptr().add(slot * h * 2) } as *mut c_void;
                let src_multi = unsafe { mtp.ws.hidden.as_ptr().add((n - 1) * hdim * 2) };
                let src_sample = unsafe { mtp.ws.mixed.as_ptr().add((n - 1) * h * 2) };
                copy_d2d(&self.stream, multi, src_multi as *const c_void, hdim * 2)?;
                copy_d2d(&self.stream, sample, src_sample as *const c_void, h * 2)?;
            }
            {
                let mtp = self.mtp.as_mut().unwrap();
                mtp.rows[slot] = p + n;
            }
            let mtp = self.mtp.as_ref().unwrap();
            let st = mtp.slot_state(slot);
            mtp.save_snapshot(slot, p + n - 1, &st, &self.stream)?;
            p += n;
        }
        Ok(())
    }

    /// One speculative decode step.
    ///
    /// `token` is the token the trunk has not processed yet (the token at
    /// position `l`).  The head drafts `k` tokens, the trunk verifies them in
    /// one forward, the longest matching prefix is accepted, and the state is
    /// rolled back to the accepted length.
    ///
    /// The rollback restores the trunk's recurrent state and replays the
    /// accepted tokens: the DeltaNet recurrence and the conv histories have
    /// no inverse, so the only way back to the state at the accepted length is
    /// to recompute it.  The KV cache needs no replay — its rows are
    /// addressed by position — but the indexer's compression groups do, which
    /// is why the head's bookkeeping is snapshotted per row.
    pub fn speculative_step(
        &mut self,
        slot: usize,
        token: u32,
        k: usize,
    ) -> Result<SpecStep, String> {
        let cols = draft_vocab(self.cfg.vocab_size);
        self.speculative_step_with(slot, token, k, cols, |_, row| (argmax(row), false))
    }

    /// [`Engine::speculative_step`] with the caller choosing the tokens.
    ///
    /// `pick(i, row)` is called for the verify's logits rows in order and
    /// returns the token committed at that position and whether the sequence
    /// stops there.  Row `i + 1` is only offered when row `i`'s token equals
    /// draft `i`: the row was computed from that draft, so it is the true
    /// next-token distribution only then.  Sampling each row and accepting a
    /// draft iff the sample equals it commits exactly the sequence that
    /// sampling one token at a time would — for a deterministic draft this is
    /// the same law as speculative rejection sampling — so `pick` may be any
    /// sampler, not only argmax.
    ///
    /// When `pick` stops the sequence, the state is left as the verify left it
    /// (the slot is about to be freed) and the head is not synced.
    ///
    /// The head drafts over the first `draft_cols` token ids (see
    /// [`Engine::mtp_draft_cols`]); the verify always scores all of them.
    pub fn speculative_step_with(
        &mut self,
        slot: usize,
        token: u32,
        k: usize,
        draft_cols: usize,
        pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<SpecStep, String> {
        if self.mtp.is_none() {
            return Err("this checkpoint has no MTP head".into());
        }
        {
            let mtp = self.mtp.as_ref().unwrap();
            if k + 1 > mtp.snap_rows {
                return Err(format!(
                    "a draft of {k} tokens needs {} snapshot rows, but the head keeps {}",
                    k + 1,
                    mtp.snap_rows
                ));
            }
        }

        // ---- draft -------------------------------------------------------
        let t_draft = std::time::Instant::now();
        let drafts = self.mtp_draft_cols(slot, token, k, draft_cols)?;
        self.stream.sync().map_err(|e| format!("sync: {e}"))?;
        let draft_s = t_draft.elapsed().as_secs_f64();
        self.spec_verify(slot, token, drafts, draft_s, true, pick)
    }

    /// A speculative step drafted by the DFlash2 drafter (see
    /// [`Engine::enable_dflash`]): `block - 1` tokens in one draft forward,
    /// verified, accepted and rolled back exactly like
    /// [`Engine::speculative_step_with`].
    pub fn dflash_step_with(
        &mut self,
        slot: usize,
        token: u32,
        max_k: usize,
        draft_cols: usize,
        pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<SpecStep, String> {
        let t_draft = std::time::Instant::now();
        let mut drafts = self.dflash_draft(slot, token, draft_cols)?;
        drafts.truncate(max_k.max(1));
        // verify only the prefix the drafter is confident in: every extra
        // verify row costs most of a MoE layer's expert reads
        let tau = dflash_tau();
        if tau > 0.0 {
            let conf = &self.dflash.as_ref().unwrap().conf;
            let mut c = 1.0f32;
            let mut keep = 0;
            while keep < drafts.len() {
                c *= conf[keep];
                if c < tau {
                    break;
                }
                keep += 1;
            }
            drafts.truncate(keep.max(1));
        }
        let draft_s = t_draft.elapsed().as_secs_f64();
        self.spec_verify(slot, token, drafts, draft_s, false, pick)
    }

    /// Verify `drafts` after `token`, commit the accepted prefix plus the
    /// bonus token, and roll the trunk back past a rejection.  `mtp` keeps
    /// the MTP head's rows in step with the trunk.
    fn spec_verify(
        &mut self,
        slot: usize,
        token: u32,
        drafts: Vec<u32>,
        draft_s: f64,
        mtp: bool,
        mut pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<SpecStep, String> {
        let k = drafts.len();
        let l = self.state.seq_len[slot];
        let v = self.cfg.vocab_size;
        if self.ws.logits_rows < k + 1 {
            return Err(format!(
                "the engine was built with {} logits rows, but a speculative step with k={k} needs {}",
                self.ws.logits_rows,
                k + 1
            ));
        }

        // ---- verify ------------------------------------------------------
        let mut toks = Vec::with_capacity(k + 1);
        toks.push(token);
        toks.extend_from_slice(&drafts);
        let replay = spec_replay();
        // A recording verify saves the DeltaNet states itself (see `gdn_block`)
        if replay {
            self.state.snapshot_into_except_gdn(slot, &self.stream, &self.snap_buf)?;
        } else {
            self.state.snapshot_into(slot, &self.stream, &self.snap_buf)?;
        }
        let ngram_ctx = self.state.ngram_ctx[slot].clone();
        if replay {
            self.ensure_spec_record(k + 1)?;
        }
        let t_verify = std::time::Instant::now();
        self.recording = replay;
        let r = self.forward(slot, &toks);
        self.recording = false;
        let mut logits = r?;
        let verify_s = t_verify.elapsed().as_secs_f64();

        // ---- accept the longest matching prefix ---------------------------
        // `out[i]` is the token committed at position l + 1 + i; drafts
        // 0..accepted matched, and out[accepted] is the bonus (the trunk's own
        // token at the first mismatch, or after the last draft).
        let mut out: Vec<u32> = Vec::with_capacity(k + 1);
        let mut stopped = false;
        for i in 0..=k {
            let (tok, stop) = pick(i, &mut logits[i * v..(i + 1) * v]);
            out.push(tok);
            if stop {
                stopped = true;
                break;
            }
            if i == k || tok != drafts[i] {
                break;
            }
        }
        let accepted = out.len() - 1;
        if stopped && !self.spec_settle {
            if let Some(t) = self.spec_timing.as_mut() {
                t.draft_s += draft_s;
                t.verify_s += verify_s;
                t.steps += 1;
            }
            return Ok(SpecStep { accepted, tokens: out, verified_rows: k + 1 });
        }

        // ---- roll back ----------------------------------------------------
        // The forward covered the positions [l, l + k]; the accepted tokens
        // are the ones at [l + 1, l + accepted], so the state has to go back
        // to the start of the forward and the accepted tokens have to be
        // replayed.
        let t_roll = std::time::Instant::now();
        let mut kept = toks.clone();
        let mut rollbacks = 0usize;
        if accepted < k {
            rollbacks = 1;
            crate::state::StateSnapshot::restore(&self.state, slot, &self.stream, &self.snap_buf)?;
            kept = toks[..=accepted].to_vec();
            if replay {
                // re-run only the stateful ops on the accepted rows; the
                // verify's logits for those rows stand
                self.replay_stateful(slot, l, 0, accepted + 1)?;
                self.state.ngram_ctx[slot] = self.ngram_ctx_after(&ngram_ctx, &kept);
                self.state.seq_len[slot] = l + accepted + 1;
                self.last_rows[slot] = accepted + 1;
            } else {
                self.state.ngram_ctx[slot] = ngram_ctx;
                self.state.seq_len[slot] = l;
                // the rows' logits were already picked from the verify
                self.forward(slot, &kept)?;
            }
            // The head's rows past the accepted length are stale: they were
            // written from the rejected draft tokens.  The head's indexer
            // bookkeeping is rewound to the last good row, so the next row
            // can be written as if it had never been.
            if mtp {
                let head = self.mtp.as_mut().unwrap();
                let st = head.slot_state(slot);
                head.load_snapshot(slot, l + accepted - 1, &st, &self.stream)?;
                head.rows[slot] = l + accepted;
            }
        }
        let rollback_s = t_roll.elapsed().as_secs_f64();

        // ---- the bonus token ----------------------------------------------
        // The trunk's token at the new sequence length, which replaces the
        // first rejected draft.
        let bonus = out[accepted];

        // ---- fill the head's rows ------------------------------------------
        // The head's rows up to the new sequence length can now be filled with
        // the trunk's hidden state; the rows the draft already wrote stay.
        let t_sync = std::time::Instant::now();
        if mtp {
            self.mtp_sync(slot, &kept, bonus)?;
        }
        self.stream.sync().map_err(|e| format!("sync: {e}"))?;
        let sync_s = t_sync.elapsed().as_secs_f64();

        if let Some(t) = self.spec_timing.as_mut() {
            t.draft_s += draft_s;
            t.verify_s += verify_s;
            t.rollback_s += rollback_s;
            t.sync_s += sync_s;
            t.rollbacks += rollbacks;
            t.steps += 1;
        }

        Ok(SpecStep {
            accepted,
            tokens: out,
            verified_rows: k + 1,
        })
    }

    /// [`Engine::mtp_sync`] for several sequences of the last forward at
    /// once: `(slot, tokens, next_token)` per sequence, with `tokens` that
    /// sequence's rows of the forward.  The rows of all of them go through
    /// the head's layer together, so its weights are read once.
    pub fn mtp_sync_multi(&mut self, items: &[(usize, &[u32], u32)]) -> Result<(), String> {
        if self.mtp.is_none() {
            return Ok(());
        }
        struct Row {
            slot: usize,
            p: usize,
            tok: u32,
            src: usize,
            /// The next token is a row of the same forward (not the sampled one).
            next_in_call: bool,
        }
        let mut rows: Vec<Row> = Vec::new();
        for &(slot, tokens, next) in items {
            let n = self.last_rows[slot];
            if n == 0 {
                continue;
            }
            let b = self.state.seq_len[slot];
            let a = b - n;
            let head = self.mtp.as_ref().unwrap().rows[slot];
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
            let off = self.last_off[slot];
            for q in head..b {
                let tok = if q + 1 == b { next } else { tokens[q - a + 1] };
                rows.push(Row { slot, p: q, tok, src: off + q - a, next_in_call: q + 1 < b });
            }
        }
        if rows.is_empty() {
            return Ok(());
        }
        let hdim = self.cfg.hc_count * self.cfg.hidden_size;
        let h = self.cfg.hidden_size;
        let chunk = self.mtp.as_ref().unwrap().ws.max_tokens;
        let mut i0 = 0;
        while i0 < rows.len() {
            let part = &rows[i0..(i0 + chunk).min(rows.len())];
            let n = part.len();
            let toks: Vec<u32> = part.iter().map(|r| r.tok).collect();
            let positions: Vec<usize> = part.iter().map(|r| r.p).collect();
            let slots: Vec<usize> = part.iter().map(|r| r.slot).collect();
            let base = self.ws.hidden.as_ptr() as *mut u8;
            let contiguous = part.windows(2).all(|w| w[1].src == w[0].src + 1);
            let hidden: *const c_void = if contiguous {
                unsafe { base.add(part[0].src * hdim * 2) as *const c_void }
            } else {
                // gather the rows into the head's own hidden buffer: the
                // layer reads its input (the pre-FC norm) before it writes
                // that buffer
                let mtp = self.mtp.as_ref().unwrap();
                let dst = mtp.ws.hidden.as_ptr() as *mut u8;
                let mut j = 0;
                while j < n {
                    let mut e = j + 1;
                    while e < n && part[e].src == part[e - 1].src + 1 {
                        e += 1;
                    }
                    copy_d2d(
                        &self.stream,
                        unsafe { dst.add(j * hdim * 2) } as *mut c_void,
                        unsafe { base.add(part[j].src * hdim * 2) } as *const c_void,
                        (e - j) * hdim * 2,
                    )?;
                    j = e;
                }
                dst as *const c_void
            };
            // a row whose next token is an image placeholder inside this
            // forward takes that row's spliced (vision) embedding
            let emb_from: Vec<(usize, usize)> = part
                .iter()
                .enumerate()
                .filter(|(_, r)| r.next_in_call && self.is_vision_placeholder(r.tok))
                .map(|(j, r)| (j, r.src + 1))
                .collect();
            self.mtp_layer_rows_emb(&toks, &positions, &slots, hidden, n, &emb_from)?;
            // per slot: keep its last row's outputs and bookkeeping
            let mtp = self.mtp.as_mut().unwrap();
            for (j, r) in part.iter().enumerate() {
                if j + 1 < n && part[j + 1].slot == r.slot {
                    continue;
                }
                let multi = unsafe { mtp.last_multi.as_ptr().add(r.slot * hdim * 2) } as *mut c_void;
                let sample = unsafe { mtp.last_sample.as_ptr().add(r.slot * h * 2) } as *mut c_void;
                let src_multi = unsafe { mtp.ws.hidden.as_ptr().add(j * hdim * 2) };
                let src_sample = unsafe { mtp.ws.mixed.as_ptr().add(j * h * 2) };
                copy_d2d(&self.stream, multi, src_multi as *const c_void, hdim * 2)?;
                copy_d2d(&self.stream, sample, src_sample as *const c_void, h * 2)?;
                mtp.rows[r.slot] = r.p + 1;
                let st = mtp.slot_state(r.slot);
                mtp.save_snapshot(r.slot, r.p, &st, &self.stream)?;
            }
            i0 += n;
        }
        Ok(())
    }

    /// The MTP head's first draft for each of `slots`, in one `lm_head` GEMM
    /// over the first `cols` token ids: `(token, probability)` per slot, the
    /// probability being the draft's softmax share over those columns.  Every
    /// slot's head must be in step with its trunk (its last row written).
    pub fn mtp_draft1_multi(&mut self, slots: &[usize], cols: usize) -> Result<Vec<(u32, f32)>, String> {
        let mtp = self.mtp.as_ref().ok_or("this checkpoint has no MTP head")?;
        for &slot in slots {
            if mtp.rows[slot] != self.state.seq_len[slot] || self.state.seq_len[slot] == 0 {
                return Err(format!(
                    "slot {slot}: the MTP head is at row {} but the trunk at {}",
                    mtp.rows[slot], self.state.seq_len[slot]
                ));
            }
        }
        let Some(&hi) = slots.iter().max() else { return Ok(Vec::new()) };
        let cols = cols.clamp(1, self.cfg.vocab_size);
        let logits = self.mtp_logits_cols(mtp.last_sample.as_ptr() as *const c_void, hi + 1, cols)?;
        Ok(slots
            .iter()
            .map(|&slot| {
                let row = &logits[slot * cols..(slot + 1) * cols];
                let d = argmax(row);
                let m = row[d as usize];
                let z: f32 = row.iter().map(|x| (x - m).exp()).sum();
                (d, 1.0 / z)
            })
            .collect())
    }

    /// The head's next draft for each `(slot, token)`, `token` being the
    /// slot's latest draft (the token at `seq_len + i`): one head row per
    /// slot, all in one layer call, continuing each slot's recursion from its
    /// `last_multi`, then one `lm_head` GEMM.  The rows written here are
    /// rewound by [`Engine::spec_verify_multi`] if not accepted.
    pub fn mtp_draft_next_multi(&mut self, seqs: &[(usize, u32)], cols: usize) -> Result<Vec<(u32, f32)>, String> {
        let n = seqs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let hdim = self.cfg.hc_count * self.cfg.hidden_size;
        let h = self.cfg.hidden_size;
        let cols = cols.clamp(1, self.cfg.vocab_size);
        let mtp = self.mtp.as_ref().ok_or("this checkpoint has no MTP head")?;
        let positions: Vec<usize> = seqs.iter().map(|&(slot, _)| mtp.rows[slot]).collect();
        for (&(slot, _), &p) in seqs.iter().zip(&positions) {
            if p < self.state.seq_len[slot] {
                return Err(format!("slot {slot}: the MTP head is behind its trunk"));
            }
        }
        {
            // the recursion's input rows, gathered from the per-slot last_multi
            let mtp = self.mtp.as_ref().unwrap();
            let dst = mtp.ws.hidden.as_ptr() as *mut u8;
            for (j, &(slot, _)) in seqs.iter().enumerate() {
                copy_d2d(
                    &self.stream,
                    unsafe { dst.add(j * hdim * 2) } as *mut c_void,
                    unsafe { (mtp.last_multi.as_ptr() as *const u8).add(slot * hdim * 2) } as *const c_void,
                    hdim * 2,
                )?;
            }
        }
        let toks: Vec<u32> = seqs.iter().map(|q| q.1).collect();
        let slots: Vec<usize> = seqs.iter().map(|q| q.0).collect();
        let hidden = self.mtp.as_ref().unwrap().ws.hidden.as_ptr() as *const c_void;
        self.mtp_layer_rows(&toks, &positions, &slots, hidden, n)?;
        let mtp = self.mtp.as_mut().unwrap();
        for (j, &(slot, _)) in seqs.iter().enumerate() {
            let multi = unsafe { mtp.last_multi.as_ptr().add(slot * hdim * 2) } as *mut c_void;
            let sample = unsafe { mtp.last_sample.as_ptr().add(slot * h * 2) } as *mut c_void;
            copy_d2d(&self.stream, multi, unsafe { mtp.ws.hidden.as_ptr().add(j * hdim * 2) } as *const c_void, hdim * 2)?;
            copy_d2d(&self.stream, sample, unsafe { mtp.ws.mixed.as_ptr().add(j * h * 2) } as *const c_void, h * 2)?;
            mtp.rows[slot] = positions[j] + 1;
            let st = mtp.slot_state(slot);
            mtp.save_snapshot(slot, positions[j], &st, &self.stream)?;
        }
        let mtp = self.mtp.as_ref().unwrap();
        let logits = self.mtp_logits_cols(mtp.ws.mixed.as_ptr() as *const c_void, n, cols)?;
        Ok((0..n)
            .map(|j| {
                let row = &logits[j * cols..(j + 1) * cols];
                let d = argmax(row);
                let m = row[d as usize];
                let z: f32 = row.iter().map(|x| (x - m).exp()).sum();
                (d, 1.0 / z)
            })
            .collect())
    }

    /// One speculative verify over several sequences at once.
    ///
    /// Each sequence contributes `token` and its drafts as one contiguous
    /// group of a single batched forward; then, per sequence, the longest
    /// prefix the trunk agrees with is committed (`pick(i, row)` is called
    /// for sequence `i`'s rows in order, exactly as in
    /// [`Engine::speculative_step_with`]), and the sequences that rejected a
    /// draft are rolled back together: their snapshots are restored and the
    /// stateful ops replayed over their accepted rows in one batch.  A
    /// sequence with no drafts is a plain decode row.
    ///
    /// With `sync_head` set on a sequence, its MTP head is kept in step with
    /// the trunk (all such sequences' rows go through the head together).
    pub fn spec_verify_multi(
        &mut self,
        seqs: &[SpecSeq],
        mut pick: impl FnMut(usize, &mut [f32]) -> (u32, bool),
    ) -> Result<Vec<SpecStep>, String> {
        if !spec_replay() {
            return Err("a multi-sequence verify needs the stateful replay (TENYAK_SPEC_REPLAY)".into());
        }
        let n = seqs.len();
        let t: usize = seqs.iter().map(|q| q.drafts.len() + 1).sum();
        if n == 0 {
            return Ok(Vec::new());
        }
        if t > self.ws.logits_rows {
            return Err(format!("a verify of {t} rows, but the engine keeps {} logits rows", self.ws.logits_rows));
        }
        let v = self.cfg.vocab_size;
        let mut toks: Vec<u32> = Vec::with_capacity(t);
        let mut slots: Vec<usize> = Vec::with_capacity(t);
        let mut offs: Vec<usize> = Vec::with_capacity(n);
        let mut lens: Vec<usize> = Vec::with_capacity(n);
        for q in seqs {
            offs.push(toks.len());
            lens.push(self.state.seq_len[q.slot]);
            toks.push(q.token);
            toks.extend_from_slice(&q.drafts);
            slots.extend(std::iter::repeat_n(q.slot, q.drafts.len() + 1));
        }

        // ---- verify ------------------------------------------------------
        self.ensure_snap_segments(n)?;
        for (j, q) in seqs.iter().enumerate() {
            // the DeltaNet states are saved by the recording verify itself
            self.state.snapshot_at(q.slot, &self.stream, &self.snap_buf, j * self.snap_seg, false)?;
        }
        let ctxs: Vec<Vec<u64>> = seqs.iter().map(|q| self.state.ngram_ctx[q.slot].clone()).collect();
        self.ensure_spec_record(t)?;
        let t_verify = std::time::Instant::now();
        self.recording = true;
        let rows: Vec<usize> = (0..t).collect();
        let r = self.forward_rows(&toks, &slots, &rows);
        self.recording = false;
        let mut logits = r?;
        let verify_s = t_verify.elapsed().as_secs_f64();

        // ---- accept ------------------------------------------------------
        let mut steps: Vec<SpecStep> = Vec::with_capacity(n);
        let mut stopped: Vec<bool> = Vec::with_capacity(n);
        for (j, q) in seqs.iter().enumerate() {
            let k = q.drafts.len();
            let mut out: Vec<u32> = Vec::with_capacity(k + 1);
            let mut stop = false;
            for i in 0..=k {
                let r0 = (offs[j] + i) * v;
                let (tok, s) = pick(j, &mut logits[r0..r0 + v]);
                out.push(tok);
                if s {
                    stop = true;
                    break;
                }
                if i == k || tok != q.drafts[i] {
                    break;
                }
            }
            steps.push(SpecStep { accepted: out.len() - 1, tokens: out, verified_rows: k + 1 });
            stopped.push(stop);
        }

        // ---- roll back -----------------------------------------------------
        let t_roll = std::time::Instant::now();
        let mut segs: Vec<crate::forward::ReplaySeg> = Vec::new();
        // with `spec_settle`, a stopped sequence is settled like the others
        let settle = self.spec_settle;
        let stopped: Vec<bool> = stopped.into_iter().map(|s| s && !settle).collect();
        for (j, q) in seqs.iter().enumerate() {
            let acc = steps[j].accepted;
            if stopped[j] || acc == q.drafts.len() {
                continue;
            }
            crate::state::StateSnapshot::restore_at(&self.state, q.slot, &self.stream, &self.snap_buf, j * self.snap_seg)?;
            segs.push(crate::forward::ReplaySeg { slot: q.slot, pos0: lens[j], r0: offs[j], n: acc + 1 });
        }
        let rollbacks = segs.len();
        self.replay_multi(&segs)?;
        for (j, q) in seqs.iter().enumerate() {
            let acc = steps[j].accepted;
            if stopped[j] || acc == q.drafts.len() {
                continue;
            }
            let kept = &toks[offs[j]..offs[j] + acc + 1];
            self.state.ngram_ctx[q.slot] = self.ngram_ctx_after(&ctxs[j], kept);
            self.state.seq_len[q.slot] = lens[j] + acc + 1;
            self.last_rows[q.slot] = acc + 1;
        }
        for (j, q) in seqs.iter().enumerate() {
            let acc = steps[j].accepted;
            if !q.sync_head || stopped[j] {
                continue;
            }
            // Head rows past the accepted length were drafted from tokens the
            // trunk did not commit (or did not verify): rewind its bookkeeping
            // to the last good row.
            let head = self.mtp.as_mut().ok_or("no MTP head")?;
            if head.rows[q.slot] > lens[j] + acc {
                let st = head.slot_state(q.slot);
                head.load_snapshot(q.slot, lens[j] + acc - 1, &st, &self.stream)?;
                head.rows[q.slot] = lens[j] + acc;
            }
        }
        let rollback_s = t_roll.elapsed().as_secs_f64();

        // ---- fill the heads' rows ------------------------------------------
        let t_sync = std::time::Instant::now();
        let items: Vec<(usize, &[u32], u32)> = seqs
            .iter()
            .enumerate()
            .filter(|(j, q)| q.sync_head && !stopped[*j])
            .map(|(j, q)| {
                let acc = steps[j].accepted;
                (q.slot, &toks[offs[j]..offs[j] + acc + 1], steps[j].tokens[acc])
            })
            .collect();
        if !items.is_empty() {
            self.mtp_sync_multi(&items)?;
        }
        self.stream.sync().map_err(|e| format!("sync: {e}"))?;
        let sync_s = t_sync.elapsed().as_secs_f64();
        if let Some(tm) = self.spec_timing.as_mut() {
            tm.verify_s += verify_s;
            tm.rollback_s += rollback_s;
            tm.sync_s += sync_s;
            tm.rollbacks += rollbacks;
            tm.steps += 1;
        }
        Ok(steps)
    }

    /// Add a draft's wall clock to the speculative-step timing, if kept.
    pub fn note_draft_time(&mut self, secs: f64) {
        if let Some(t) = self.spec_timing.as_mut() {
            t.draft_s += secs;
        }
    }

    /// Start (or restart) the speculative-step timing accumulator.
    pub fn reset_spec_timing(&mut self) {
        self.spec_timing = Some(SpecTiming::default());
    }

    /// The accumulated speculative-step timing, if `reset_spec_timing` was
    /// called.
    pub fn spec_timing(&self) -> Option<SpecTiming> {
        self.spec_timing
    }

    /// An exact test of the stateful replay.
    ///
    /// Runs a recorded forward over `tokens` and keeps the state it ends in
    /// (`F`).  Then, from the snapshot taken before it:
    ///
    /// 1. replaying all rows must give `F` bit for bit;
    /// 2. replaying all rows but the last must *not* give `F` (the negative
    ///    control: the comparison can see a one-row difference);
    /// 3. replaying the last row on top of (2) must give `F` bit for bit,
    ///    which is what a rollback to an accepted prefix relies on.
    ///
    /// Leaves the slot at the end of `tokens`.  Returns the three outcomes.
    pub fn replay_selftest(&mut self, slot: usize, tokens: &[u32]) -> Result<(bool, bool, bool), String> {
        let n = tokens.len();
        if n < 2 {
            return Err("the replay self-test needs at least 2 tokens".into());
        }
        let l = self.state.seq_len[slot];
        let bytes = self.state.snapshot_bytes(slot);
        let tmp = DeviceBuf::new(bytes).map_err(|e| format!("selftest buffer: {e}"))?;
        let download = |eng: &Self| -> Result<Vec<u8>, String> {
            eng.state.snapshot_into(slot, &eng.stream, &tmp)?;
            eng.stream.sync().map_err(|e| format!("sync: {e}"))?;
            let mut v = vec![0u8; bytes];
            tmp.copy_to_host(&mut v).map_err(|e| format!("d2h: {e}"))?;
            Ok(v)
        };
        self.state.snapshot_into(slot, &self.stream, &self.snap_buf)?;
        self.ensure_spec_record(n)?;
        self.recording = true;
        let r = self.forward(slot, tokens);
        self.recording = false;
        r?;
        let f = download(self)?;

        crate::state::StateSnapshot::restore(&self.state, slot, &self.stream, &self.snap_buf)?;
        self.replay_stateful(slot, l, 0, n)?;
        let full = download(self)? == f;

        crate::state::StateSnapshot::restore(&self.state, slot, &self.stream, &self.snap_buf)?;
        self.replay_stateful(slot, l, 0, n - 1)?;
        let differs = download(self)? != f;
        self.replay_stateful(slot, l, n - 1, 1)?;
        let composed = download(self)? == f;
        self.last_rows[slot] = n;
        Ok((full, differs, composed))
    }

    /// An exact test of the rollback machinery.
    ///
    /// `tokens` is a run of at least two tokens: `tokens[0]` is the one the
    /// trunk is asked about and `tokens[1..]` is the "rejected tail" that must
    /// not survive the restore.  The sequence is:
    ///
    /// 1. snapshot the state at the current length;
    /// 2. forward `tokens[0]` alone and keep its logits (`a`);
    /// 3. forward `tokens[1..]`, which advances the DeltaNet recurrence, both
    ///    conv histories, the PLE conv, the KV cache and the indexer's
    ///    compression groups past where they should be;
    /// 4. restore the snapshot, rewind `seq_len` and the n-gram context;
    /// 5. forward `tokens[0]` again and keep its logits (`b`).
    ///
    /// If the snapshot covers every piece of state a forward irreversibly
    /// changes, `a` and `b` are **bit-identical** — the same kernels, the same
    /// inputs, the same state.  Any difference at all means the restore missed
    /// something.  Returns the largest elementwise difference.
    pub fn rollback_selftest(&mut self, slot: usize, tokens: &[u32]) -> Result<f32, String> {
        if tokens.len() < 2 {
            return Err("the rollback self-test needs at least 2 tokens".into());
        }
        let v = self.cfg.vocab_size;
        let l = self.state.seq_len[slot];
        let first = tokens[0];

        self.state.snapshot_into(slot, &self.stream, &self.snap_buf)?;
        let ngram_ctx = self.state.ngram_ctx[slot].clone();

        let a = self.forward(slot, &[first])?;
        let a = a[a.len() - v..].to_vec();

        let _ = self.forward(slot, &tokens[1..])?;
        self.stream.sync().map_err(|e| format!("sync: {e}"))?;

        crate::state::StateSnapshot::restore(&self.state, slot, &self.stream, &self.snap_buf)?;
        self.state.ngram_ctx[slot] = ngram_ctx;
        self.state.seq_len[slot] = l;
        let b = self.forward(slot, &[first])?;
        let b = &b[b.len() - v..];

        let mut worst = 0f32;
        let mut n_diff = 0usize;
        for (x, y) in a.iter().zip(b) {
            if x != y {
                n_diff += 1;
            }
            worst = worst.max((x - y).abs());
        }
        let _ = n_diff;
        Ok(worst)
    }
}

/// How many token ids a draft considers: the first `TENYAK_MTP_DRAFT_VOCAB`
/// (default: all; the scheduler picks per request, see
/// `Scheduler::set_speculative`).  The verify still scores the full vocabulary, so this
/// changes only how often a draft is accepted, never what is committed.
pub fn draft_vocab(vocab: usize) -> usize {
    draft_vocab_env().unwrap_or(usize::MAX).min(vocab)
}

/// `TENYAK_MTP_DRAFT_VOCAB`, if set.
pub fn draft_vocab_env() -> Option<usize> {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("TENYAK_MTP_DRAFT_VOCAB").ok().and_then(|v| v.parse().ok()))
}

/// Whether a rejected draft is undone by replaying the stateful ops on the
/// accepted rows (the default) instead of a whole trunk forward
/// (`TENYAK_SPEC_REPLAY=forward`).
pub(crate) fn spec_replay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TENYAK_SPEC_REPLAY").as_deref() != Ok("forward"))
}

/// The inputs of every stateful op of one recorded forward.
///
/// A speculative verify runs the drafted tokens through the trunk in one
/// forward.  When a draft is rejected, the state has to end up where it would
/// be after only the accepted rows.  Everything a forward changes
/// irreversibly is a small sequential op — the DeltaNet conv and recurrence,
/// the PLE conv and the indexer's compression groups — and each of them
/// processes its rows in order, so row `r`'s update depends only on rows
/// `0..=r`.  Recording those ops' inputs during the verify lets the rollback
/// restore the snapshot and re-run just those ops on the accepted rows,
/// instead of a whole trunk forward.  The rows are the verify's own, so the
/// state is exactly the one the verify computed for them.
pub(crate) struct SpecRecord {
    pub(crate) buf: DeviceBuf,
    /// Rows per layer.
    pub(crate) rows: usize,
    pub(crate) conv_dim: usize,
    pub(crate) hv: usize,
    pub(crate) idx_w: usize,
    pub(crate) hdim: usize,
    n_gdn: usize,
    n_qsa: usize,
}

impl SpecRecord {
    pub(crate) fn new(cfg: &TextConfig, rows: usize) -> Result<Self, String> {
        let n_gdn = (0..cfg.num_hidden_layers).filter(|&l| !cfg.is_full_attention(l)).count();
        let n_qsa = cfg.num_hidden_layers - n_gdn;
        let n_ple = cfg.ple_layer_ids.len();
        let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
        let conv_dim = key_dim * 2 + cfg.linear_value_head_dim * cfg.linear_num_value_heads;
        let hv = cfg.linear_num_value_heads;
        let idx_w = (cfg.indexer_n_heads.unwrap_or(0) + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let hdim = cfg.hc_count * cfg.hidden_size;
        let bytes = rows * 2 * (n_gdn * (conv_dim + 2 * hv) + n_qsa * idx_w + n_ple * hdim);
        let buf = DeviceBuf::new(bytes.max(4)).map_err(|e| format!("spec record: {e}"))?;
        Ok(Self { buf, rows, conv_dim, hv, idx_w, hdim, n_gdn, n_qsa })
    }

    fn at(&self, off: usize) -> *mut c_void {
        unsafe { (self.buf.as_ptr() as *mut u8).add(off) as *mut c_void }
    }

    /// DeltaNet layer `gi`: the pre-conv `qkv`, then `a`, then `b`, each
    /// `[rows, ...]` bf16.
    pub(crate) fn gdn(&self, gi: usize) -> (*mut c_void, *mut c_void, *mut c_void) {
        let per = self.rows * 2 * (self.conv_dim + 2 * self.hv);
        let base = gi * per;
        let a = base + self.rows * 2 * self.conv_dim;
        let b = a + self.rows * 2 * self.hv;
        (self.at(base), self.at(a), self.at(b))
    }

    /// QSA layer `qi`: the indexer's `idx_qk` projection, `[rows, idx_w]`.
    pub(crate) fn qsa(&self, qi: usize) -> *mut c_void {
        let base = self.n_gdn * self.rows * 2 * (self.conv_dim + 2 * self.hv);
        self.at(base + qi * self.rows * 2 * self.idx_w)
    }

    /// PLE layer `pi`: the dilated conv's input, `[rows, hdim]`.
    pub(crate) fn ple(&self, pi: usize) -> *mut c_void {
        let base = self.n_gdn * self.rows * 2 * (self.conv_dim + 2 * self.hv)
            + self.n_qsa * self.rows * 2 * self.idx_w;
        self.at(base + pi * self.rows * 2 * self.hdim)
    }
}

/// `TENYAK_DF_TAU` (default 0.3): verify a DFlash draft only while the
/// running product of its per-token confidences stays at or above this
/// (0 = verify the whole block).  Each extra verify row costs ~7-8 ms of
/// expert reads on real text, so a long unlikely tail is not worth checking.
fn dflash_tau() -> f32 {
    static T: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("TENYAK_DF_TAU").ok().and_then(|v| v.parse().ok()).unwrap_or(0.3))
}
