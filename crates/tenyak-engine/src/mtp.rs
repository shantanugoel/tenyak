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
    /// bf16 `[slots, max_len, nkv, head_dim]`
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
}

impl MtpState {
    pub fn new(cfg: &TextConfig, slots: usize, max_len: usize) -> Result<Self, String> {
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim();
        let ratio = cfg.indexer_compress_ratio;
        let max_groups = max_len.div_ceil(ratio) + 1;
        let idx_dim = cfg.indexer_head_dim;
        Ok(Self {
            kv_k: Layered::new(1, slots, max_len * nkv * hd * 2, "mtp kv_k")?,
            kv_v: Layered::new(1, slots, max_len * nkv * hd * 2, "mtp kv_v")?,
            idx_k: Layered::new(1, slots, max_groups * idx_dim * 2, "mtp idx_k")?,
            idx_tail: Layered::new(1, slots, ratio * idx_dim * 2, "mtp idx_tail")?,
            idx_tail_pos: Layered::new(1, slots, ratio * 4, "mtp idx_tail_pos")?,
            idx_tail_len: Layered::new(1, slots, 4, "mtp idx_tail_len")?,
            idx_ngroups: Layered::new(1, slots, 4, "mtp idx_ngroups")?,
            kv_len: Layered::new(1, slots, 4, "mtp kv_len")?,
        })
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

    /// Zero one slot's head state.
    pub fn reset_slot(&self, slot: usize) -> Result<(), String> {
        for l in [
            &self.kv_k,
            &self.kv_v,
            &self.idx_k,
            &self.idx_tail,
            &self.idx_tail_pos,
            &self.idx_tail_len,
            &self.idx_ngroups,
            &self.kv_len,
        ] {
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
        max_rows: usize,
        snap_rows: usize,
    ) -> Result<Self, String> {
        let ws = Workspace::new(cfg, max_rows, max_rows)?;
        let state = MtpState::new(cfg, slots, max_len)?;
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
                (s.idx_tail_pos as *mut i32).add(slot * per(&self.state.idx_tail_pos) / 4)
            },
            idx_tail_len: unsafe {
                (s.idx_tail_len as *mut i32).add(slot * per(&self.state.idx_tail_len) / 4)
            },
            idx_ngroups: unsafe {
                (s.idx_ngroups as *mut i32).add(slot * per(&self.state.idx_ngroups) / 4)
            },
            kv_len: unsafe { (s.kv_len as *mut i32).add(slot * per(&self.state.kv_len) / 4) },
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

/// The row-major bf16 element count of `[rows, cols]`.
fn bf16_bytes(rows: usize, cols: usize) -> usize {
    rows * cols * 2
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
}

/// The greedy token of one logits row.
fn argmax(row: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, x) in row.iter().enumerate() {
        if *x > best.1 {
            best = (i, *x);
        }
    }
    best.0 as u32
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
        let mtp = self.mtp.as_ref().ok_or("this checkpoint has no MTP head")?;
        if t > mtp.ws.max_tokens {
            return Err(format!(
                "the MTP head's workspace holds {} rows, but {t} were requested",
                mtp.ws.max_tokens
            ));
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
        let slots: Vec<i32> = vec![slot as i32; t];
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
        self.cap("mtp.emb_raw", ws.emb.as_ptr(), t * h);

        // the two pre-FC norms: `1 + w`, the hidden one over all hc*hidden
        // elements (one RMS, not one per stream)
        let w_pe = self.store.device_ptr(mtp.w.pre_fc_norm_embedding)?;
        self.cap("mtp.w_emb", w_pe as *mut c_void, h);
        let w_ph = self.store.device_ptr(mtp.w.pre_fc_norm_hidden)?;
        ops::rmsnorm(s, ws.emb.as_ptr(), w_pe as *const c_void, ws.emb.as_ptr(), t, h, eps, true)
            .map_err(|e| format!("mtp norm emb: {e}"))?;
        self.cap("mtp.normed_emb", ws.emb.as_ptr(), t * h);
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
        )?;
        self.qsa_block(
            ws,
            &mtp.slot_state(slot),
            &mtp.w.qsa,
            "mtp",
            self.inject_mtp_dir.as_deref(),
            t,
            h,
        )?;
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
        )?;
        self.moe_block(ws, &mtp.w.moe, "mtp", self.inject_mtp_dir.as_deref(), t, h)?;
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
        )?;
        // the two outputs: the lm_head's input and the next draft step's input
        self.cap("mtp.sample_hidden", ws.mixed.as_ptr(), t * h);
        self.cap("mtp.multi_hidden", ws.hidden.as_ptr(), t * hdim);
        Ok(())
    }

    /// The MTP head's logits for the rows it just processed.
    ///
    /// The head shares the trunk's `lm_head`, so this is one GEMM over the
    /// `sample_hidden` the layer produced.
    pub fn mtp_logits(&self, rows: usize) -> Result<Vec<f32>, String> {
        let mtp = self.mtp.as_ref().ok_or("this checkpoint has no MTP head")?;
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let head = self.store.device_ptr(self.w.lm_head)?;
        self.lt.gemm_bf16_raw(
            &self.stream,
            mtp.ws.mixed.as_ptr() as *const c_void,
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
        let l = self.state.seq_len[slot];
        if l == 0 {
            return Err("cannot draft before the trunk has seen a token".into());
        }
        let hdim = self.cfg.hc_count * self.cfg.hidden_size;
        let mut drafts = Vec::with_capacity(k);
        let mut cur = token;
        for i in 0..k {
            let p = l - 1 + i;
            let written = self.mtp.as_ref().unwrap().rows[slot];
            if written == p + 1 {
                // the row is already in the head's cache (the context fill
                // wrote it): reuse its outputs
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
                    unsafe { base.add((rows - 1) * hdim * 2) as *const c_void }
                } else {
                    let mtp = self.mtp.as_ref().unwrap();
                    unsafe { mtp.last_multi.as_ptr().add(slot * hdim * 2) as *const c_void }
                };
                self.mtp_write_row(slot, p, cur, hidden)?;
            } else {
                return Err(format!(
                    "the MTP head is at row {written} but the draft needs row {p}"
                ));
            }
            // the head's logits -> the drafted token
            let logits = self.mtp_logits(1)?;
            let d = argmax(&logits[..self.cfg.vocab_size]);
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
            let hidden = unsafe { base.add((p - a) * hdim * 2) as *const c_void };
            self.mtp_layer(&toks, &positions, slot, hidden, n)?;
            // keep the last row's outputs and the indexer bookkeeping
            {
                let mtp = self.mtp.as_ref().unwrap();
                let multi = unsafe { mtp.last_multi.as_ptr().add(slot * hdim * 2) } as *mut c_void;
                let sample =
                    unsafe { mtp.last_sample.as_ptr().add(slot * self.cfg.hidden_size * 2) }
                        as *mut c_void;
                copy_d2d(&self.stream, multi, mtp.ws.hidden.as_ptr() as *const c_void, hdim * 2)?;
                copy_d2d(
                    &self.stream,
                    sample,
                    mtp.ws.mixed.as_ptr() as *const c_void,
                    self.cfg.hidden_size * 2,
                )?;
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
        if self.mtp.is_none() {
            return Err("this checkpoint has no MTP head".into());
        }
        let l = self.state.seq_len[slot];
        let v = self.cfg.vocab_size;
        if self.ws.logits_rows < k + 1 {
            return Err(format!(
                "the engine was built with {} logits rows, but a speculative step with k={k} needs {}",
                self.ws.logits_rows,
                k + 1
            ));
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
        let drafts = self.mtp_draft(slot, token, k)?;

        // ---- verify ------------------------------------------------------
        let mut toks = Vec::with_capacity(k + 1);
        toks.push(token);
        toks.extend_from_slice(&drafts);
        self.state.snapshot_into(slot, &self.stream, &self.snap_buf)?;
        let ngram_ctx = self.state.ngram_ctx[slot].clone();
        let mut logits = self.forward(slot, &toks)?;

        // ---- accept the longest matching prefix ---------------------------
        let mut accepted = 0usize;
        for i in 0..k {
            let row = &logits[i * v..(i + 1) * v];
            if argmax(row) == drafts[i] {
                accepted += 1;
            } else {
                break;
            }
        }

        // ---- roll back ----------------------------------------------------
        // The forward covered the positions [l, l + k]; the accepted tokens
        // are the ones at [l + 1, l + accepted], so the state has to go back
        // to the start of the forward and the accepted tokens have to be
        // replayed.
        let mut kept = toks.clone();
        if accepted < k {
            crate::state::StateSnapshot::restore(&self.state, slot, &self.stream, &self.snap_buf)?;
            self.state.ngram_ctx[slot] = ngram_ctx;
            self.state.seq_len[slot] = l;
            kept = toks[..=accepted].to_vec();
            logits = self.forward(slot, &kept)?;
            // The head's rows past the accepted length are stale: they were
            // written from the rejected draft tokens.  The head's indexer
            // bookkeeping is rewound to the last good row, so the next row
            // can be written as if it had never been.
            let mtp = self.mtp.as_mut().unwrap();
            let st = mtp.slot_state(slot);
            mtp.load_snapshot(slot, l + accepted - 1, &st, &self.stream)?;
            mtp.rows[slot] = l + accepted;
        }

        // ---- the bonus token ----------------------------------------------
        // The last logits row is the trunk's prediction for the token at the
        // new sequence length — the bonus that replaces the first rejected
        // draft.
        let bonus = argmax(&logits[logits.len() - v..]);

        // ---- fill the head's rows ------------------------------------------
        // The head's rows up to the new sequence length can now be filled with
        // the trunk's hidden state; the rows the draft already wrote stay.
        self.mtp_sync(slot, &kept, bonus)?;

        let mut out = drafts[..accepted].to_vec();
        out.push(bonus);
        Ok(SpecStep {
            accepted,
            tokens: out,
        })
    }
}
