//! NemoChonk's built-in MTP drafter: one sparse-attention MoE layer applied up
//! to three times, plus its KV/indexer rows in the ninth sparse-bank slice.

use std::ffi::c_void;
use std::time::Instant;

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::{dflash, nemochonk, ops, DeviceBuf};
use tenyak_model::nemochonk::NemoConfig as C;
use tenyak_model::ModelStore;

use super::ffn::FfnWeights;
use super::head::HeadWeights;
use super::moe::{MoeWeights, MoeWorkspace};
use super::runner::{NemoRunner, Workspace};
use super::sparse::SparseWeights;
use super::state::SparseStateView;
use crate::forward::Engine;
use crate::spec::{DraftBatch, DraftDriver, DrafterCaps, DrafterOps, OneDraft};
use crate::state::copy_device_to_device;
use crate::{ModelRunner, ROW_INVARIANT_MAX_T};
use crate::scheduler::SPEC_MAX_K;

/// Most rows one MTP layer call handles; the fill path chunks to this.
pub(crate) fn max_rows(max_tokens: usize) -> usize {
    max_tokens.clamp(1, 256)
}

/// The cumulative acceptance below which a multi-sequence draft stops going
/// deeper (the same threshold the Qwen4 MTP head uses).
const MTP_CHAIN_MIN: f64 = 0.3;

/// Draft vocabulary prefix: 131,072 ids cover 95.9% of tokens on the measured
/// English/code/Chinese/tool-JSON sample (and keep the share past it under the
/// scheduler's 5% fallback threshold for three of the four); see
/// `tmp/nemo-mtp/draft-prefix-share.log`.
pub(crate) const DRAFT_PREFIX: usize = 131_072;

/// Every per-drafter buffer, in allocation order. Pure: no GPU, no environment.
pub(crate) fn specs(cfg: &C, slots: usize, max_rows: usize) -> BufTable {
    let h = cfg.hidden;
    let rows = max_rows.max(1);
    let mut rows_out = Vec::new();
    let mut push = |name: &'static str, n: usize| rows_out.push(BufRow::device(name, n.max(4)));
    push("pending", slots * h * 2);
    push("expert_table", cfg.experts * 4 * size_of::<u64>());
    push("mtp_ids", rows * 4);
    push("mtp_positions", rows * 4);
    push("mtp_slots", rows * 4);
    for name in [
        "hidden_in",
        "emb",
        "norm_e",
        "norm_h",
        "x0",
        "normed_attn",
        "mixer_out",
        "residual_attn",
        "normed_ffn",
        "routed_in",
        "shared_out",
        "ffn_out",
        "final_sum",
        "final_hidden",
    ] {
        push(name, rows * h * 2);
    }
    push("inp2h", rows * 2 * h * 2);
    push("quant_q", rows * 2 * h);
    push("quant_s", rows * (2 * h / 32));
    BufTable::from_rows("nemochonk MTP", rows_out)
}

pub(crate) struct NemoMtp {
    pub(crate) depth: usize,
    pub(crate) h: usize,
    pub(crate) max_rows: usize,
    pub(crate) norm: usize,
    pub(crate) norm_e: usize,
    pub(crate) norm_h: usize,
    pub(crate) linear: usize,
    pub(crate) linear_s: usize,
    pub(crate) attn_norm: usize,
    pub(crate) ffn_norm: usize,
    pub(crate) shortcut_norm: usize,
    pub(crate) expert_table: DeviceBuf,
    pub(crate) pending: DeviceBuf,
    pub(crate) pending_valid: Vec<bool>,
    /// Positions whose trunk hidden is synced (including the deferred last one).
    pub(crate) rows: Vec<usize>,
    /// MTP KV/indexer rows written (positions 0..filled are valid).
    pub(crate) filled: Vec<usize>,
    pub(crate) ids: DeviceBuf,
    pub(crate) positions: DeviceBuf,
    pub(crate) slots: DeviceBuf,
    pub(crate) hidden_in: DeviceBuf,
    pub(crate) emb: DeviceBuf,
    pub(crate) norm_e_buf: DeviceBuf,
    pub(crate) norm_h_buf: DeviceBuf,
    pub(crate) inp2h: DeviceBuf,
    pub(crate) x0: DeviceBuf,
    pub(crate) normed_attn: DeviceBuf,
    pub(crate) mixer_out: DeviceBuf,
    pub(crate) residual_attn: DeviceBuf,
    pub(crate) normed_ffn: DeviceBuf,
    pub(crate) routed_in: DeviceBuf,
    pub(crate) shared_out: DeviceBuf,
    pub(crate) ffn_out: DeviceBuf,
    pub(crate) final_sum: DeviceBuf,
    pub(crate) final_hidden: DeviceBuf,
    pub(crate) quant_q: DeviceBuf,
    pub(crate) quant_s: DeviceBuf,
}

impl NemoMtp {
    pub(crate) fn new(
        cfg: &C,
        store: &ModelStore,
        slots: usize,
        max_rows: usize,
    ) -> Result<Self, String> {
        let table = specs(cfg, slots, max_rows);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        macro_rules! alloc {
            ($name:literal) => {
                cur.alloc_device($name, None).map_err(|e| e.to_string())?
            };
        }
        let pending = alloc!("pending");
        let expert_table = alloc!("expert_table");
        let ids = alloc!("mtp_ids");
        let positions = alloc!("mtp_positions");
        let slots_buf = alloc!("mtp_slots");
        macro_rules! hbuf {
            ($name:literal) => {{
                let bytes = cur.next_device($name, None).map_err(|e| e.to_string())?;
                DeviceBuf::new(bytes).map_err(|e| format!("mtp {}: {e}", $name))?
            }};
        }
        let hidden_in = hbuf!("hidden_in");
        let emb = hbuf!("emb");
        let norm_e_buf = hbuf!("norm_e");
        let norm_h_buf = hbuf!("norm_h");
        let x0 = hbuf!("x0");
        let normed_attn = hbuf!("normed_attn");
        let mixer_out = hbuf!("mixer_out");
        let residual_attn = hbuf!("residual_attn");
        let normed_ffn = hbuf!("normed_ffn");
        let routed_in = hbuf!("routed_in");
        let shared_out = hbuf!("shared_out");
        let ffn_out = hbuf!("ffn_out");
        let final_sum = hbuf!("final_sum");
        let final_hidden = hbuf!("final_hidden");
        let inp2h = {
            let bytes = cur.next_device("inp2h", None).map_err(|e| e.to_string())?;
            DeviceBuf::new(bytes).map_err(|e| format!("mtp inp2h: {e}"))?
        };
        let quant_q = {
            let bytes = cur.next_device("quant_q", None).map_err(|e| e.to_string())?;
            DeviceBuf::new(bytes).map_err(|e| format!("mtp quant_q: {e}"))?
        };
        let quant_s = {
            let bytes = cur.next_device("quant_s", None).map_err(|e| e.to_string())?;
            DeviceBuf::new(bytes).map_err(|e| format!("mtp quant_s: {e}"))?
        };
        cur.finish().map_err(|e| e.to_string())?;
        let id = |name: &str| store.require(name).map(|t| t.id);
        let weights = MoeWeights::resolve(store, "mtp_layers.0", cfg)?;
        MoeWorkspace::fill_table(&weights, &expert_table)?;
        Ok(Self {
            depth: cfg.mtp_depth.max(1),
            h: cfg.hidden,
            max_rows: max_rows.max(1),
            norm: id("mtp_norm.weight")?,
            norm_e: id("mtp_norm_e.weight")?,
            norm_h: id("mtp_norm_h.weight")?,
            linear: id("mtp_linear.weight")?,
            linear_s: id("mtp_linear.weight_scale")?,
            attn_norm: id("mtp_layers.0.attention_norm.weight")?,
            ffn_norm: id("mtp_layers.0.ffn_norm.weight")?,
            shortcut_norm: id("mtp_layers.0.shortcut_moe_pre_norm.weight")?,
            expert_table,
            pending,
            pending_valid: vec![false; slots],
            rows: vec![0; slots],
            filled: vec![0; slots],
            ids,
            positions,
            slots: slots_buf,
            hidden_in,
            emb,
            norm_e_buf,
            norm_h_buf,
            inp2h,
            x0,
            normed_attn,
            mixer_out,
            residual_attn,
            normed_ffn,
            routed_in,
            shared_out,
            ffn_out,
            final_sum,
            final_hidden,
            quant_q,
            quant_s,
        })
    }

    /// Snapshot metadata: the synced row count (logical, including the
    /// deferred pending row). Filled rows are always one fewer.
    pub(crate) fn capture_meta(&self, slot: usize) -> Vec<u8> {
        (self.rows[slot] as u64).to_le_bytes().to_vec()
    }

    pub(crate) fn restore_meta(&mut self, slot: usize, meta: &[u8]) {
        let rows = if meta.len() >= 8 {
            u64::from_le_bytes(meta[..8].try_into().unwrap()) as usize
        } else {
            0
        };
        self.rows[slot] = rows;
        self.filled[slot] = rows.saturating_sub(1);
        self.pending_valid[slot] = rows > 0;
    }

    pub(crate) fn pending_ptr(&self, slot: usize) -> *mut c_void {
        unsafe { (self.pending.as_ptr() as *mut u8).add(slot * self.h * 2) as *mut c_void }
    }

    pub(crate) fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        tenyak_cuda::memset(self.pending_ptr(slot), 0, self.h * 2)
            .map_err(|e| format!("mtp reset slot {slot}: {e}"))?;
        self.pending_valid[slot] = false;
        self.rows[slot] = 0;
        self.filled[slot] = 0;
        Ok(())
    }
}

impl DrafterOps for NemoMtp {
    fn caps(&self, logits_rows: usize) -> DrafterCaps {
        DrafterCaps {
            name: DrafterCaps::MTP,
            max_k: self.depth.min(logits_rows.saturating_sub(1)).min(SPEC_MAX_K),
            needs_post_sync: true,
            has_kv_bank: false,
        }
    }

    fn multi_k_cap(&self, n: usize, _spec_k: usize) -> usize {
        // The scheduler's shared multi-stream MTP cap (2 at <= 2 streams,
        // else 1; `TENYAK_SPEC_MTP_K` overrides), capped by this layer's depth.
        crate::spec::spec_mtp_multi_k(n).min(self.depth).min(SPEC_MAX_K)
    }

    fn state_device_bytes(&self) -> usize {
        self.pending.bytes()
    }

    fn reset_slot(&mut self, slot: usize, _include_positional: bool) -> Result<(), String> {
        NemoMtp::reset_slot(self, slot)
    }

    fn aux_rows(&self, slot: usize) -> usize {
        self.rows[slot]
    }

    fn set_aux_rows(&mut self, slot: usize, rows: usize) {
        self.rows[slot] = rows;
        self.filled[slot] = rows.saturating_sub(1);
        self.pending_valid[slot] = rows > 0;
    }

    fn copy_slot_meta(&mut self, src: usize, dst: usize) {
        self.rows[dst] = self.rows[src];
        self.filled[dst] = self.filled[src];
        self.pending_valid[dst] = self.pending_valid[src];
    }

    fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        vec![(self.pending_ptr(slot), self.h * 2)]
    }

    fn digest_parts(&self, slot: usize) -> Vec<(&'static str, Vec<(*mut c_void, usize)>)> {
        vec![("mtp pending hidden", vec![(self.pending_ptr(slot), self.h * 2)])]
    }

    #[allow(private_interfaces)]
    fn driver(&self) -> &'static dyn DraftDriver {
        &NemoMtpDriver
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

struct NemoMtpDriver;

impl DraftDriver for NemoMtpDriver {
    fn draft_one(
        &self,
        e: &mut Engine,
        slot: usize,
        token: u32,
        k: usize,
        cols: usize,
    ) -> Result<OneDraft, String> {
        e.ensure_nemo_mtp()?;
        if k == 0 {
            return Ok(OneDraft { drafts: Vec::new(), chain: None, draft_s: 0.0, mtp: true });
        }
        let t = Instant::now();
        let out = e.nemo_draft_core(&[(slot, token, k)], cols, 1.0, None)?;
        e.rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        let (drafts, _) = out.into_iter().next().expect("one draft result");
        Ok(OneDraft {
            drafts,
            chain: None,
            draft_s: t.elapsed().as_secs_f64(),
            mtp: true,
        })
    }

    fn draft_multi(
        &self,
        e: &mut Engine,
        b: &DraftBatch<'_>,
        drafts: &mut [Vec<u32>],
        chains: &mut [Vec<f64>],
    ) -> Result<(), String> {
        let &DraftBatch { slots, anchors, kmax, ready, n, cap, cols, calib, .. } = b;
        if ready.is_empty() {
            return Ok(());
        }
        e.ensure_nemo_mtp()?;
        let t = Instant::now();
        let items: Vec<(usize, u32, usize)> = ready
            .iter()
            .map(|&j| (slots[j], anchors[j], kmax[j]))
            .collect();
        let out = e.nemo_draft_core(&items, cols, calib, Some((cap, n)))?;
        for (&j, (d, c)) in ready.iter().zip(out) {
            drafts[j] = d;
            chains[j] = c;
        }
        e.note_draft_time(t.elapsed().as_secs_f64());
        Ok(())
    }

    fn sync_multi(&self, e: &mut Engine, items: &[(usize, &[u32], u32)]) -> Result<(), String> {
        e.nemo_mtp_sync_multi(items)
    }
}

fn cuda<T>(op: &'static str, r: tenyak_cuda::CudaResult<T>) -> Result<T, String> {
    r.map_err(|e| format!("NemoChonk MTP {op}: CUDA error {e}"))
}

fn checkpoint<T>(op: &'static str, r: Result<T, String>) -> Result<T, String> {
    r.map_err(|e| format!("NemoChonk MTP {op}: {e}"))
}

enum LayerMode<'a> {
    Fill { slot: usize, pos0: usize },
    Full {
        positions: &'a [usize],
        slots: &'a [usize],
        prefill: bool,
    },
}

/// Run the shared MTP layer input path (`mtp_norm_e`, `mtp_norm_h`,
/// `mtp_linear`, `attention_norm`) and either fill only the KV/indexer rows
/// (`Fill`) or run the whole sparse+MoE layer (`Full`).
fn layer_core(
    rt: &crate::runner::Runtime,
    n: &NemoRunner,
    mtp: &NemoMtp,
    rows: usize,
    tokens: &[u32],
    hidden: *const c_void,
    mode: LayerMode<'_>,
) -> Result<(), String> {
    if rows == 0 || rows > mtp.max_rows || tokens.len() != rows {
        return Err(format!(
            "NemoChonk MTP: {rows} rows (tokens {}) outside 1..={}",
            tokens.len(),
            mtp.max_rows
        ));
    }
    let s = &rt.stream;
    let cfg = &n.cfg;
    let h = cfg.hidden;
    let eps = 1e-5f32;
    let ws: &Workspace = &n.ws;
    let prefill = match &mode {
        LayerMode::Fill { .. } => true,
        LayerMode::Full { prefill, .. } => *prefill || rows > ROW_INVARIANT_MAX_T,
    };
    let ids: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
    mtp.ids.copy_from_host(&ids).map_err(|e| e.to_string())?;
    let w = |id: usize| rt.store.device_ptr(id);
    // emb = embed(token)
    cuda(
        "embed",
        ops::gather_rows(
            s,
            w(n.embed)?,
            mtp.ids.as_ptr(),
            mtp.emb.as_ptr(),
            rows,
            h,
        ),
    )?;
    cuda(
        "norm e",
        nemochonk::mtp_norm(
            s,
            mtp.emb.as_ptr(),
            w(mtp.norm_e)?,
            mtp.norm_e_buf.as_ptr(),
            rows,
            h,
            eps,
        ),
    )?;
    cuda(
        "norm h",
        nemochonk::mtp_norm(
            s,
            hidden,
            w(mtp.norm_h)?,
            mtp.norm_h_buf.as_ptr(),
            rows,
            h,
            eps,
        ),
    )?;
    cuda(
        "concat e",
        dflash::tap_copy(
            s,
            mtp.norm_e_buf.as_ptr(),
            mtp.inp2h.as_ptr(),
            rows,
            h,
            2,
            0,
        ),
    )?;
    cuda(
        "concat h",
        dflash::tap_copy(
            s,
            mtp.norm_h_buf.as_ptr(),
            mtp.inp2h.as_ptr(),
            rows,
            h,
            2,
            1,
        ),
    )?;
    cuda(
        "linear quant",
        nemochonk::mxfp8_quant(
            s,
            mtp.inp2h.as_ptr(),
            mtp.quant_q.as_ptr(),
            mtp.quant_s.as_ptr(),
            rows,
            2 * h,
        ),
    )?;
    if !prefill {
        cuda(
            "linear decode",
            nemochonk::fp8_linear_decode(
                s,
                mtp.quant_q.as_ptr(),
                mtp.quant_s.as_ptr(),
                w(mtp.linear)?,
                w(mtp.linear_s)?,
                mtp.x0.as_ptr(),
                rows,
                h,
                2 * h,
            ),
        )?;
    } else {
        cuda(
            "linear prefill",
            nemochonk::fp8_prefill_gemm(
                s,
                mtp.quant_q.as_ptr(),
                mtp.quant_s.as_ptr(),
                w(mtp.linear)?,
                w(mtp.linear_s)?,
                mtp.x0.as_ptr(),
                rows,
                h,
                2 * h,
            ),
        )?;
    }
    cuda(
        "attention norm",
        nemochonk::mtp_norm(
            s,
            mtp.x0.as_ptr(),
            w(mtp.attn_norm)?,
            mtp.normed_attn.as_ptr(),
            rows,
            h,
            eps,
        ),
    )?;

    let mtp_slice = cfg.attention_layers().count();
    let state: SparseStateView = n.state.sparse_state(mtp_slice, 0);
    let sparse_weights = SparseWeights::resolve(&rt.store, "mtp_layers.0.attention")?;
    let sparse = ws
        .sparse
        .as_ref()
        .ok_or("NemoChonk MTP needs the sparse workspace")?;
    let moe_weights = MoeWeights::resolve(&rt.store, "mtp_layers.0", cfg)?;
    let shared_weights = FfnWeights::resolve(&rt.store, "mtp_layers.0.shared_experts")?;
    let moe = ws.moe.as_ref().ok_or("NemoChonk MTP needs the MoE workspace")?;
    let ffn = ws.ffn.as_ref().ok_or("NemoChonk MTP needs the FFN workspace")?;

    match mode {
        LayerMode::Fill { slot, pos0 } => {
            checkpoint(
                "prepare",
                sparse.prepare(
                    s,
                    &sparse_weights,
                    state,
                    mtp.normed_attn.as_ptr(),
                    rows,
                    slot as i32,
                    pos0 as i32,
                    std::ptr::null(),
                    std::ptr::null(),
                    true,
                ),
            )?;
            Ok(())
        }
        LayerMode::Full { positions, slots, .. } => {
            if positions.len() != rows || slots.len() != rows {
                return Err("NemoChonk MTP: position/slot arrays do not match the rows".into());
            }
            if !prefill {
                let pos: Vec<i32> = positions.iter().map(|&x| x as i32).collect();
                let sl: Vec<i32> = slots.iter().map(|&x| x as i32).collect();
                mtp.positions.copy_from_host(&pos).map_err(|e| e.to_string())?;
                mtp.slots.copy_from_host(&sl).map_err(|e| e.to_string())?;
                let max_vis = positions.iter().copied().max().unwrap_or(0) + 1;
                checkpoint(
                    "attention decode",
                    sparse.decode(
                        s,
                        &sparse_weights,
                        state,
                        mtp.normed_attn.as_ptr(),
                        mtp.mixer_out.as_ptr(),
                        rows,
                        mtp.slots.as_ptr().cast(),
                        mtp.positions.as_ptr().cast(),
                        max_vis,
                    ),
                )?;
            } else {
                let slot = slots[0];
                if slots.iter().any(|&x| x != slot)
                    || positions.windows(2).any(|w| w[1] != w[0] + 1)
                {
                    return Err("NemoChonk MTP prefill needs one contiguous sequence".into());
                }
                checkpoint(
                    "attention prefill",
                    sparse.prefill(
                        s,
                        &sparse_weights,
                        state,
                        slot,
                        mtp.normed_attn.as_ptr(),
                        mtp.mixer_out.as_ptr(),
                        positions[0],
                        rows,
                    ),
                )?;
            }
            cuda(
                "ffn norm",
                nemochonk::mtp_add_norm(
                    s,
                    mtp.mixer_out.as_ptr(),
                    mtp.x0.as_ptr(),
                    w(mtp.ffn_norm)?,
                    mtp.residual_attn.as_ptr(),
                    mtp.normed_ffn.as_ptr(),
                    rows,
                    h,
                    eps,
                ),
            )?;
            cuda(
                "shortcut norm",
                nemochonk::mtp_norm(
                    s,
                    mtp.x0.as_ptr(),
                    w(mtp.shortcut_norm)?,
                    mtp.routed_in.as_ptr(),
                    rows,
                    h,
                    eps,
                ),
            )?;
            if !prefill {
                checkpoint(
                    "routed decode",
                    moe.routed_decode(
                        s,
                        &moe_weights,
                        &mtp.expert_table,
                        mtp.routed_in.as_ptr(),
                        rows,
                    ),
                )?;
                checkpoint(
                    "shared decode",
                    ffn.decode(
                        s,
                        &shared_weights,
                        mtp.normed_ffn.as_ptr(),
                        mtp.shared_out.as_ptr(),
                        rows,
                    ),
                )?;
            } else {
                checkpoint(
                    "routed prefill",
                    moe.routed_prefill(
                        s,
                        &rt.lt,
                        &moe_weights,
                        &mtp.expert_table,
                        mtp.routed_in.as_ptr(),
                        rows,
                    ),
                )?;
                checkpoint(
                    "shared prefill",
                    ffn.prefill(
                        s,
                        &shared_weights,
                        mtp.normed_ffn.as_ptr(),
                        mtp.shared_out.as_ptr(),
                        rows,
                    ),
                )?;
            }
            cuda(
                "ffn out",
                ops::add(
                    s,
                    moe.routed_out.as_ptr(),
                    mtp.shared_out.as_ptr(),
                    mtp.ffn_out.as_ptr(),
                    rows * h,
                ),
            )?;
            cuda(
                "final norm",
                nemochonk::mtp_add_norm(
                    s,
                    mtp.ffn_out.as_ptr(),
                    mtp.residual_attn.as_ptr(),
                    w(mtp.norm)?,
                    mtp.final_sum.as_ptr(),
                    mtp.final_hidden.as_ptr(),
                    rows,
                    h,
                    eps,
                ),
            )?;
            Ok(())
        }
    }
}

fn argmax_conf(row: &[f32], need_conf: bool) -> (u32, f32) {
    let d = crate::pick::argmax(row);
    if !need_conf {
        return (d, 1.0);
    }
    let m = row.get(d as usize).copied().unwrap_or(f32::NEG_INFINITY);
    if !m.is_finite() {
        return (d, 0.0);
    }
    let z: f32 = row.iter().map(|&x| (x - m).exp()).sum();
    (d, if z > 0.0 { 1.0 / z } else { 0.0 })
}

impl Engine {
    pub(crate) fn ensure_nemo_mtp(&self) -> Result<(), String> {
        let ModelRunner::Nemo(n) = &self.runner else {
            return Err("not a NemoChonk engine".into());
        };
        if n.drafter.get::<NemoMtp>().is_some() {
            Ok(())
        } else {
            Err("this checkpoint has no MTP drafter".into())
        }
    }

    fn nemo_mtp_head_logits(&mut self, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
        let (rt, n) = self.split_nemo_mut();
        let mtp = n
            .drafter
            .get::<NemoMtp>()
            .ok_or("this checkpoint has no MTP drafter")?;
        if cols == 0 || cols > n.cfg.vocab {
            return Err(format!("NemoChonk MTP: {cols} draft columns outside 1..={}", n.cfg.vocab));
        }
        let idx: Vec<usize> = (0..rows).collect();
        n.ws.head.stage_rows(&idx)?;
        let weights = HeadWeights::resolve(&rt.store)?;
        n.ws.head.project_cols(
            &rt.stream,
            &rt.lt,
            &weights,
            mtp.final_hidden.as_ptr(),
            rows,
            n.ws.logits.as_ptr().cast(),
            cols,
        )?;
        rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        rt.download_f32_logits_ptr(
            n.ws.logits.as_ptr(),
            rows * cols,
            "NemoChonk MTP logits",
        )
    }

    pub(crate) fn nemo_mtp_debug_full(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        slots: &[usize],
        hidden: *const c_void,
        prefill: bool,
    ) -> Result<(), String> {
        let rows = tokens.len();
        let (rt, n) = self.split_nemo();
        let mtp = n.drafter.get::<NemoMtp>().ok_or("this checkpoint has no MTP drafter")?;
        layer_core(
            rt,
            n,
            mtp,
            rows,
            tokens,
            hidden,
            LayerMode::Full { positions, slots, prefill },
        )
    }

    pub(crate) fn nemo_mtp_debug_logits(
        &mut self,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, String> {
        self.nemo_mtp_head_logits(rows, cols)
    }

    fn nemo_draft_core(
        &mut self,
        items: &[(usize, u32, usize)],
        cols: usize,
        calib: f64,
        adaptive: Option<(usize, usize)>,
    ) -> Result<Vec<(Vec<u32>, Vec<f64>)>, String> {
        let n_items = items.len();
        if n_items == 0 {
            return Ok(Vec::new());
        }
        if n_items > ROW_INVARIANT_MAX_T {
            return Err(format!(
                "NemoChonk MTP drafts at most {} slots at once, got {n_items}",
                ROW_INVARIANT_MAX_T
            ));
        }
        let mut drafts = vec![Vec::<u32>::new(); n_items];
        let mut chains = vec![Vec::<f64>::new(); n_items];
        let mut last_row = vec![0usize; n_items];
        let depth_limit = {
            let (_, n) = self.split_nemo();
            let mtp = n.drafter.get::<NemoMtp>().ok_or("this checkpoint has no MTP drafter")?;
            mtp.depth
        };
        let max_k = items.iter().map(|&(_, _, k)| k.min(depth_limit)).max().unwrap_or(0);
        if max_k == 0 {
            return Ok(drafts.into_iter().zip(chains).collect());
        }
        let mut active: Vec<usize> = (0..n_items).filter(|&j| items[j].2 > 0).collect();
        for depth in 0..max_k {
            if depth > 0 {
                if let Some((cap, total_n)) = adaptive {
                    let rows_now = total_n + drafts.iter().map(Vec::len).sum::<usize>();
                    if rows_now >= cap {
                        break;
                    }
                    active.retain(|&j| {
                        items[j].2 > depth
                            && chains[j].last().copied().unwrap_or(0.0) >= MTP_CHAIN_MIN
                    });
                } else {
                    active.retain(|&j| items[j].2 > depth);
                }
                if active.is_empty() {
                    break;
                }
            }
            let rows = active.len();
            let mut toks = Vec::with_capacity(rows);
            let mut positions = Vec::with_capacity(rows);
            let mut slots = Vec::with_capacity(rows);
            {
                let (rt, n) = self.split_nemo_mut();
                let mtp = n
                    .drafter
                    .get::<NemoMtp>()
                    .ok_or("this checkpoint has no MTP drafter")?;
                let h = n.cfg.hidden;
                let hidden_in = mtp.hidden_in.as_ptr() as *mut u8;
                for (r, &item) in active.iter().enumerate() {
                    let (slot, anchor, _) = items[item];
                    let len = n.state.seq_len[slot];
                    if len == 0 {
                        return Err(format!("slot {slot}: cannot draft before the trunk has run"));
                    }
                    if depth == 0
                        && (!mtp.pending_valid[slot] || mtp.filled[slot] + 1 != len)
                    {
                        return Err(format!(
                            "slot {slot}: the MTP pending hidden state is not at row {} (filled {}, len {len})",
                            len - 1,
                            mtp.filled[slot]
                        ));
                    }
                    let tok = if depth == 0 { anchor } else { *drafts[item].last().expect("prior draft") };
                    let pos = len - 1 + depth;
                    let src: *const c_void = if depth == 0 {
                        mtp.pending_ptr(slot)
                    } else {
                        let row = last_row[item];
                        unsafe { (mtp.final_hidden.as_ptr() as *const u8).add(row * h * 2) as *const c_void }
                    };
                    copy_device_to_device(
                        &rt.stream,
                        unsafe { hidden_in.add(r * h * 2) as *mut c_void },
                        src,
                        h * 2,
                    )?;
                    toks.push(tok);
                    positions.push(pos);
                    slots.push(slot);
                }
                layer_core(
                    rt,
                    n,
                    mtp,
                    rows,
                    &toks,
                    mtp.hidden_in.as_ptr(),
                    LayerMode::Full { positions: &positions, slots: &slots, prefill: false },
                )?;
            }
            let logits = self.nemo_mtp_head_logits(rows, cols)?;
            {
                let (_, n) = self.split_nemo_mut();
                let mtp = n
                    .drafter
                    .get_mut::<NemoMtp>()
                    .ok_or("this checkpoint has no MTP drafter")?;
                for (r, &item) in active.iter().enumerate() {
                    let row = &logits[r * cols..(r + 1) * cols];
                    let (tok, conf) = argmax_conf(row, adaptive.is_some());
                    drafts[item].push(tok);
                    let p = ((conf as f64) * calib).min(1.0);
                    let chain = if depth == 0 {
                        p
                    } else {
                        chains[item].last().copied().unwrap_or(1.0) * p
                    };
                    chains[item].push(chain);
                    last_row[item] = r;
                    let slot = items[item].0;
                    let len = n.state.seq_len[slot];
                    let pos = len - 1 + depth;
                    mtp.rows[slot] = mtp.rows[slot].max(pos + 1);
                    mtp.filled[slot] = mtp.filled[slot].max(pos + 1);
                }
            }
        }
        Ok(drafts.into_iter().zip(chains).collect())
    }

    pub(crate) fn nemo_mtp_sync_multi(
        &mut self,
        items: &[(usize, &[u32], u32)],
    ) -> Result<(), String> {
        if !self.runner.drafter().is::<NemoMtp>() {
            return Ok(());
        }
        for &(slot, tokens, _next) in items {
            let (b, nrows, off, h, chunk_cap, mtp_slice, pending_valid, pending_ptr) = {
                let (rt, n) = self.split_nemo();
                let mtp = n.drafter.get::<NemoMtp>().ok_or("no MTP drafter")?;
                (
                    n.state.seq_len[slot],
                    rt.last_rows[slot],
                    rt.last_off[slot],
                    n.cfg.hidden,
                    mtp.max_rows,
                    n.cfg.attention_layers().count(),
                    mtp.pending_valid[slot],
                    mtp.pending_ptr(slot) as usize,
                )
            };
            if nrows == 0 {
                continue;
            }
            if tokens.len() < nrows {
                return Err(format!(
                    "slot {slot}: {} tokens for a forward of {nrows} rows",
                    tokens.len()
                ));
            }
            let a = b.checked_sub(nrows).ok_or_else(|| {
                format!("slot {slot}: forward of {nrows} rows is past seq_len {b}")
            })?;
            if a > 0 && !pending_valid {
                return Err(format!(
                    "slot {slot}: the MTP pending hidden state is missing at row {}",
                    a - 1
                ));
            }
            // The deferred pending row (position a - 1) pairs its stored trunk
            // hidden with the token at position a.
            if a > 0 {
                let ptr = pending_ptr as *mut c_void;
                let (rt, n) = self.split_nemo_mut();
                let mtp = n.drafter.get::<NemoMtp>().ok_or("no MTP drafter")?;
                layer_core(
                    rt,
                    n,
                    mtp,
                    1,
                    &tokens[..1],
                    ptr,
                    LayerMode::Fill { slot, pos0: a - 1 },
                )?;
            }
            // Rows a..b-2 use the trunk hidden states of this forward and the
            // shifted tokens (position q pairs hidden q with token q + 1).
            let main_rows = b.saturating_sub(1).saturating_sub(a);
            let mut r0 = 0usize;
            while r0 < main_rows {
                let rows = (main_rows - r0).min(chunk_cap);
                let tok_slice = &tokens[1 + r0..1 + r0 + rows];
                let pos0 = a + r0;
                let (rt, n) = self.split_nemo_mut();
                let mtp = n.drafter.get::<NemoMtp>().ok_or("no MTP drafter")?;
                let hidden = unsafe {
                    (n.ws.hidden.as_ptr() as *const u8).add((off + r0) * h * 2)
                        as *const c_void
                };
                layer_core(
                    rt,
                    n,
                    mtp,
                    rows,
                    tok_slice,
                    hidden,
                    LayerMode::Fill { slot, pos0 },
                )?;
                r0 += rows;
            }
            {
                let (rt, n) = self.split_nemo_mut();
                let mtp = n.drafter.get::<NemoMtp>().ok_or("no MTP drafter")?;
                let src = unsafe {
                    (n.ws.hidden.as_ptr() as *const u8).add((off + nrows - 1) * h * 2)
                        as *const c_void
                };
                copy_device_to_device(&rt.stream, mtp.pending_ptr(slot), src, h * 2)?;
                // The deferred row b - 1 is not written until the first draft
                // step; clear it so snapshots and digests are deterministic.
                let state = n.state.sparse_state(mtp_slice, slot);
                let pos = b - 1;
                if !state.kv.is_null() {
                    let row = unsafe {
                        (state.kv as *const u8).add(pos * state.kv_row) as *const c_void
                    };
                    tenyak_cuda::memset(row as *mut c_void, 0, state.kv_row)
                        .map_err(|e| format!("mtp clear kv row: {e}"))?;
                } else {
                    for kl in [state.k, state.v] {
                        if !kl.is_null() {
                            let row = unsafe {
                                (kl as *const u8).add(pos * state.kv_row) as *const c_void
                            };
                            tenyak_cuda::memset(row as *mut c_void, 0, state.kv_row)
                                .map_err(|e| format!("mtp clear kv row: {e}"))?;
                        }
                    }
                }
                let idx = unsafe {
                    (state.indexer as *const u8).add(pos * state.index_row) as *const c_void
                };
                tenyak_cuda::memset(idx as *mut c_void, 0, state.index_row)
                    .map_err(|e| format!("mtp clear indexer row: {e}"))?;
            }
            let (_, n) = self.split_nemo_mut();
            let mtp = n.drafter.get_mut::<NemoMtp>().ok_or("no MTP drafter")?;
            mtp.rows[slot] = b;
            mtp.filled[slot] = b.saturating_sub(1);
            mtp.pending_valid[slot] = true;
        }
        Ok(())
    }
}
