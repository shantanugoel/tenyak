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

use crate::state::{copy_device_to_device as copy_d2d, QsaBank, QsaState};
use crate::weights::MtpWeights;
use crate::workspace::Workspace;

/// The MTP head: weights, workspace, state.
pub struct MtpHead {
    pub w: MtpWeights,
    /// The head's own activation workspace.
    pub ws: Workspace,
    /// The head's own 1-layer QSA state bank (shared implementation with [`crate::state::StatePool`]).
    pub state: QsaBank,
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
        let state = QsaBank::new(cfg, 1, slots, max_len, max_groups, paged, kv_dtype, "mtp")?;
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

fn mtp_hidden_norm_per_stream() -> bool {
    static PER_STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PER_STREAM.get_or_init(|| std::env::var("TENYAK_MTP_HIDDEN_NORM").as_deref() == Ok("stream"))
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
        let mtp = self.mtp().ok_or("this checkpoint has no MTP head")?;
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
        let per_stream = mtp_hidden_norm_per_stream();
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
            &mtp.state.qsa_state(0),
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
    pub fn mtp_logits(&mut self, rows: usize) -> Result<Vec<f32>, String> {
        let src = self.mtp().ok_or("this checkpoint has no MTP head")?.ws.mixed.as_ptr() as *const c_void;
        self.mtp_logits_from(src, rows)
    }

    /// The MTP head's logits for a `sample_hidden` already held elsewhere.
    pub fn mtp_logits_from(&mut self, src: *const c_void, rows: usize) -> Result<Vec<f32>, String> {
        self.mtp_logits_cols(src, rows, self.cfg.vocab_size)
    }

    /// The head's logits over the first `vocab` token ids only.
    fn mtp_logits_cols(&mut self, src: *const c_void, rows: usize, vocab: usize) -> Result<Vec<f32>, String> {
        let logits_ptr = {
            let mtp = self.mtp().ok_or("this checkpoint has no MTP head")?;
            if rows > mtp.ws.logits_rows {
                return Err(format!("{rows} rows of head logits, the head keeps {}", mtp.ws.logits_rows));
            }
            let h = self.cfg.hidden_size;
            let head = self.store.device_ptr(self.w.lm_head)?;
            let dst = mtp.ws.logits.as_ptr();
            self.lt.gemm_bf16_raw(
                &self.stream,
                src,
                head as *const c_void,
                dst,
                rows,
                vocab,
                h,
            )
            .map_err(|e| format!("mtp lm_head: {e}"))?;
            dst as *const c_void
        };
        self.download_bf16_logits_ptr(logits_ptr, rows * vocab, "mtp logits d2h")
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
            let mtp = self.mtp().ok_or("no MTP head")?;
            let multi = unsafe { mtp.last_multi.as_ptr().add(slot * hdim * 2) } as *mut c_void;
            let sample = unsafe { mtp.last_sample.as_ptr().add(slot * h * 2) } as *mut c_void;
            copy_d2d(&self.stream, multi, mtp.ws.hidden.as_ptr() as *const c_void, hdim * 2)?;
            copy_d2d(&self.stream, sample, mtp.ws.mixed.as_ptr() as *const c_void, h * 2)?;
        }
        {
            let mtp = self.mtp_mut().ok_or("no MTP head")?;
            mtp.rows[slot] = p + 1;
        }
        let mtp = self.mtp().ok_or("no MTP head")?;
        let st = mtp.slot_state(slot);
        mtp.save_snapshot(slot, p, &st, &self.stream)?;
        Ok(())
    }

    /// Draft `k` tokens with the MTP head over the first `cols` token ids.
    ///
    /// `token` is the token at position `l` (the trunk's next token); the
    /// head's row `l - 1` fuses it with the trunk's hidden state at position
    /// `l - 1`, and the recursion continues with the head's own
    /// `multi_hidden`.
    pub fn mtp_draft_cols(&mut self, slot: usize, token: u32, k: usize, cols: usize) -> Result<Vec<u32>, String> {
        let cols = cols.clamp(1, self.cfg.vocab_size);
        let l = self.state.seq_len[slot];
        if l == 0 {
            return Err("cannot draft before the trunk has seen a token".into());
        }
        if self.mtp().is_none() {
            return Err("this checkpoint has no MTP head".into());
        }
        let hdim = self.cfg.hc_count * self.cfg.hidden_size;
        let mut drafts = Vec::with_capacity(k);
        let mut cur = token;
        for i in 0..k {
            let p = l - 1 + i;
            let written = self.mtp().unwrap().rows[slot];
            let logits = if written == p + 1 {
                // The row is already in the head's cache (the context fill
                // wrote it, and it is the head's last row for this slot): reuse
                // its outputs.  `last_sample`/`last_multi` hold exactly that
                // row, whereas the head's workspace may hold a longer chunk.
                let mtp = self.mtp().unwrap();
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
                    let mtp = self.mtp().unwrap();
                    unsafe { mtp.last_multi.as_ptr().add(slot * hdim * 2) as *const c_void }
                };
                self.mtp_write_row(slot, p, cur, hidden)?;
                let src = self.mtp().unwrap().ws.mixed.as_ptr() as *const c_void;
                self.mtp_logits_cols(src, 1, cols)?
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
    /// Thin wrapper over [`Engine::mtp_sync_multi`].
    pub fn mtp_sync(&mut self, slot: usize, tokens: &[u32], next_token: u32) -> Result<(), String> {
        self.mtp_sync_multi(&[(slot, tokens, next_token)])
    }

    /// [`Engine::mtp_sync`] for several sequences of the last forward at
    /// once: `(slot, tokens, next_token)` per sequence, with `tokens` that
    /// sequence's rows of the forward.  The rows of all of them go through
    /// the head's layer together, so its weights are read once.
    pub fn mtp_sync_multi(&mut self, items: &[(usize, &[u32], u32)]) -> Result<(), String> {
        if self.mtp().is_none() {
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
        let chunk = self.mtp().unwrap().ws.max_tokens;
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
                let mtp = self.mtp().unwrap();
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
            let mtp = self.drafter.mtp_mut().unwrap();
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
        let n = slots.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let h = self.cfg.hidden_size;
        let src = {
            let mtp = self.mtp().ok_or("this checkpoint has no MTP head")?;
            if n > mtp.ws.logits_rows {
                return Err(format!("{n} rows of head logits, the head keeps {}", mtp.ws.logits_rows));
            }
            for &slot in slots {
                if mtp.rows[slot] != self.state.seq_len[slot] || self.state.seq_len[slot] == 0 {
                    return Err(format!(
                        "slot {slot}: the MTP head is at row {} but the trunk at {}",
                        mtp.rows[slot], self.state.seq_len[slot]
                    ));
                }
            }
            if slots.iter().enumerate().all(|(j, &s)| s == j) {
                mtp.last_sample.as_ptr() as *const c_void
            } else {
                // Gather only the active slots into `ws.mixed` so we never run
                // `lm_head` or D2H over inactive slots.
                let dst = mtp.ws.mixed.as_ptr() as *mut u8;
                let src_base = mtp.last_sample.as_ptr() as *const u8;
                for (j, &slot) in slots.iter().enumerate() {
                    copy_d2d(
                        &self.stream,
                        unsafe { dst.add(j * h * 2) } as *mut c_void,
                        unsafe { src_base.add(slot * h * 2) } as *const c_void,
                        h * 2,
                    )?;
                }
                mtp.ws.mixed.as_ptr() as *const c_void
            }
        };
        let cols = cols.clamp(1, self.cfg.vocab_size);
        let logits = self.mtp_logits_cols(src, n, cols)?;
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
        let positions: Vec<usize> = {
            let mtp = self.mtp().ok_or("this checkpoint has no MTP head")?;
            let positions: Vec<usize> = seqs.iter().map(|&(slot, _)| mtp.rows[slot]).collect();
            for (&(slot, _), &p) in seqs.iter().zip(&positions) {
                if p < self.state.seq_len[slot] {
                    return Err(format!("slot {slot}: the MTP head is behind its trunk"));
                }
            }
            // the recursion's input rows, gathered from the per-slot last_multi
            let dst = mtp.ws.hidden.as_ptr() as *mut u8;
            for (j, &(slot, _)) in seqs.iter().enumerate() {
                copy_d2d(
                    &self.stream,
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
            let mtp = self.drafter.mtp_mut().unwrap();
            for (j, &(slot, _)) in seqs.iter().enumerate() {
                let multi = unsafe { mtp.last_multi.as_ptr().add(slot * hdim * 2) } as *mut c_void;
                let sample = unsafe { mtp.last_sample.as_ptr().add(slot * h * 2) } as *mut c_void;
                copy_d2d(&self.stream, multi, unsafe { mtp.ws.hidden.as_ptr().add(j * hdim * 2) } as *const c_void, hdim * 2)?;
                copy_d2d(&self.stream, sample, unsafe { mtp.ws.mixed.as_ptr().add(j * h * 2) } as *const c_void, h * 2)?;
                mtp.rows[slot] = positions[j] + 1;
                let st = mtp.slot_state(slot);
                mtp.save_snapshot(slot, positions[j], &st, &self.stream)?;
            }
            mtp.ws.mixed.as_ptr() as *const c_void
        };
        let logits = self.mtp_logits_cols(src, n, cols)?;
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
