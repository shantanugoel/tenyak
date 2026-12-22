//! NemoChonk's built-in MTP drafter: one sparse-attention MoE layer applied up
//! to three times, with its own sparse bank and a 4-bit draft head copy.

use std::ffi::c_void;
use std::time::Instant;

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::{dflash, nemochonk, ops, DeviceBuf, Lt, Stream};
use tenyak_model::nemochonk::NemoConfig as C;
use tenyak_model::ModelStore;

use super::cuda;
use super::ffn::FfnWeights;
use super::head::HeadWeights;
use super::moe::{MoeWeights, MoeWorkspace};
use super::runner::{NemoRunner, Workspace};
use super::sparse::SparseWeights;
use super::state::{SparseBank, SparsePlan, SparseStateView};
use crate::forward::Engine;
use crate::spec::{DraftBatch, DraftDriver, DrafterCaps, DrafterOps, OneDraft, MTP_CHAIN_MIN};
use crate::prefixstore::{AuxBank, AuxId, AuxRows};
use crate::state::copy_device_to_device;
use crate::vision::at;
use crate::ROW_INVARIANT_MAX_T;
use crate::scheduler::SPEC_MAX_K;

/// Most rows one MTP layer call handles; the fill path chunks to this.
pub(crate) fn max_rows(max_tokens: usize) -> usize {
    max_tokens.clamp(1, 256)
}

/// Draft vocabulary prefix: 131,072 ids cover 95.9% of tokens on the measured
/// English/code/Chinese/tool-JSON sample (and keep the share past it under the
/// scheduler's 5% fallback threshold for three of the four).
pub(crate) const DRAFT_PREFIX: usize = 131_072;

/// The 4-bit draft head's top-token probability overstates how often the trunk
/// agrees with it (measured 0.83-0.86 at depth 1, 0.63-0.70 deeper); scale the
/// confidence before the shared planner weighs it.
const CONF_CALIB: f64 = 0.6;
const CONF_CALIB_SVD: f64 = 0.5;

/// Candidate rows the low-bit head copy sends to the exact BF16 rescore, and
/// the partial-top-k fan-out of that screen.
pub(crate) const HEAD_CAND: usize = 64;
pub(crate) const HEAD_SVD_CAND: usize = 2048;
pub(crate) const HEAD_CHUNKS: usize = 64;
pub(crate) const HEAD_ROWS: usize = ROW_INVARIANT_MAX_T;
const _: () = assert!(HEAD_CHUNKS == 64);
const _: () = assert!(HEAD_CHUNKS * HEAD_CAND >= 2056);

/// Rank of the two-stage low-rank SVD draft LM head (0 falls back to 4-bit).
pub(crate) fn draft_head_rank(vocab: usize, hidden: usize) -> usize {
    if hidden >= 512 && vocab >= 4096 {
        256
    } else {
        0
    }
}

/// Every per-drafter buffer, in allocation order. Pure: no GPU, no environment.
pub(crate) fn specs(cfg: &C, slots: usize, max_rows: usize) -> BufTable {
    let h = cfg.hidden;
    let rows = max_rows.max(1);
    let rank = draft_head_rank(cfg.vocab, h);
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
    // Draft head: either a compact low-rank FP8 SVD factor (V_r + U_fp8 + U_scale)
    // or a 4-bit quantized copy of the BF16 output head, plus top-k and exact-rescore scratch.
    assert!(h >= 64 && h.is_multiple_of(64), "NemoChonk draft head needs hidden % 64 == 0");
    if rank > 0 {
        push("head_vr", rank * h * 2);
        push("head_u_fp8", cfg.vocab * rank);
        push("head_u_scale", cfg.vocab * size_of::<f32>());
        push("head_h_proj", HEAD_ROWS * rank * size_of::<f32>());
    } else {
        push("head_q", cfg.vocab * (h / 2));
        push("head_s", cfg.vocab * (h / 64) * size_of::<f32>());
    }
    let cand_cap = if rank > 0 { HEAD_SVD_CAND } else { HEAD_CAND };
    push("tk_part_v", HEAD_ROWS * HEAD_CHUNKS * HEAD_CAND * size_of::<f32>());
    push("tk_part_i", HEAD_ROWS * HEAD_CHUNKS * HEAD_CAND * size_of::<i32>());
    push("tk_part_m", HEAD_ROWS * HEAD_CHUNKS * size_of::<f32>());
    push("tk_part_s", HEAD_ROWS * HEAD_CHUNKS * size_of::<f32>());
    push("cand_i", HEAD_ROWS * cand_cap * size_of::<i32>());
    push("cand_v", HEAD_ROWS * cand_cap * size_of::<f32>());
    push("cand_scores", HEAD_ROWS * cand_cap * size_of::<f32>());
    push("sm_m", HEAD_ROWS * size_of::<f32>());
    push("sm_s", HEAD_ROWS * size_of::<f32>());
    push("head_tok", HEAD_ROWS * size_of::<i32>());
    push("head_prob", HEAD_ROWS * size_of::<f32>());
    push("head_alt_tok", HEAD_ROWS * size_of::<i32>());
    push("head_alt_prob", HEAD_ROWS * size_of::<f32>());
    push("draft_ids", HEAD_ROWS * size_of::<i32>());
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
    /// The MTP layer's own sparse KV/indexer bank.
    pub(crate) state: SparseBank,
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
    pub(crate) head_weight: usize,
    pub(crate) head_vocab: usize,
    pub(crate) sparse_w: SparseWeights,
    pub(crate) moe_w: MoeWeights,
    pub(crate) shared_w: FfnWeights,
    pub(crate) head_rank: usize,
    pub(crate) head_q: Option<DeviceBuf>,
    pub(crate) head_s: Option<DeviceBuf>,
    pub(crate) head_vr: Option<DeviceBuf>,
    pub(crate) head_u_fp8: Option<DeviceBuf>,
    pub(crate) head_u_scale: Option<DeviceBuf>,
    pub(crate) head_h_proj: Option<DeviceBuf>,
    pub(crate) tk_part_v: DeviceBuf,
    pub(crate) tk_part_i: DeviceBuf,
    pub(crate) tk_part_m: DeviceBuf,
    pub(crate) tk_part_s: DeviceBuf,
    pub(crate) cand_i: DeviceBuf,
    pub(crate) cand_v: DeviceBuf,
    pub(crate) cand_scores: DeviceBuf,
    pub(crate) sm_m: DeviceBuf,
    pub(crate) sm_s: DeviceBuf,
    pub(crate) head_tok: DeviceBuf,
    pub(crate) head_prob: DeviceBuf,
    pub(crate) head_alt_tok: DeviceBuf,
    pub(crate) head_alt_prob: DeviceBuf,
    pub(crate) draft_ids: DeviceBuf,
}

impl NemoMtp {
    pub(crate) fn new(
        cfg: &C,
        store: &ModelStore,
        slots: usize,
        max_rows: usize,
        sparse_plan: SparsePlan,
        lt: &Lt,
        stream: &Stream,
    ) -> Result<Self, String> {
        let state = SparseBank::new(sparse_plan, "nemochonk MTP state")?;
        let head_rank = draft_head_rank(cfg.vocab, cfg.hidden);
        let table = specs(cfg, slots, max_rows);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let mut alloc = |name: &'static str| {
            cur.alloc_device(name, None).map_err(|e| e.to_string())
        };
        let pending = alloc("pending")?;
        let expert_table = alloc("expert_table")?;
        let ids = alloc("mtp_ids")?;
        let positions = alloc("mtp_positions")?;
        let slots_buf = alloc("mtp_slots")?;
        let hidden_in = alloc("hidden_in")?;
        let emb = alloc("emb")?;
        let norm_e_buf = alloc("norm_e")?;
        let norm_h_buf = alloc("norm_h")?;
        let x0 = alloc("x0")?;
        let normed_attn = alloc("normed_attn")?;
        let mixer_out = alloc("mixer_out")?;
        let residual_attn = alloc("residual_attn")?;
        let normed_ffn = alloc("normed_ffn")?;
        let routed_in = alloc("routed_in")?;
        let shared_out = alloc("shared_out")?;
        let ffn_out = alloc("ffn_out")?;
        let final_sum = alloc("final_sum")?;
        let final_hidden = alloc("final_hidden")?;
        let inp2h = alloc("inp2h")?;
        let quant_q = alloc("quant_q")?;
        let quant_s = alloc("quant_s")?;
        let (head_q, head_s, head_vr, head_u_fp8, head_u_scale, head_h_proj) = if head_rank > 0 {
            (
                None,
                None,
                Some(alloc("head_vr")?),
                Some(alloc("head_u_fp8")?),
                Some(alloc("head_u_scale")?),
                Some(alloc("head_h_proj")?),
            )
        } else {
            (
                Some(alloc("head_q")?),
                Some(alloc("head_s")?),
                None,
                None,
                None,
                None,
            )
        };
        let tk_part_v = alloc("tk_part_v")?;
        let tk_part_i = alloc("tk_part_i")?;
        let tk_part_m = alloc("tk_part_m")?;
        let tk_part_s = alloc("tk_part_s")?;
        let cand_i = alloc("cand_i")?;
        let cand_v = alloc("cand_v")?;
        let cand_scores = alloc("cand_scores")?;
        let sm_m = alloc("sm_m")?;
        let sm_s = alloc("sm_s")?;
        let head_tok = alloc("head_tok")?;
        let head_prob = alloc("head_prob")?;
        let head_alt_tok = alloc("head_alt_tok")?;
        let head_alt_prob = alloc("head_alt_prob")?;
        let draft_ids = alloc("draft_ids")?;
        cur.finish().map_err(|e| e.to_string())?;
        let id = |name: &str| store.require(name).map(|t| t.id);
        let sparse_w = SparseWeights::resolve(store, "mtp_layers.0.attention")?;
        let moe_w = MoeWeights::resolve(store, "mtp_layers.0", cfg)?;
        let shared_w = FfnWeights::resolve(store, "mtp_layers.0.shared_experts")?;
        MoeWorkspace::fill_table(store, &moe_w, &expert_table)?;
        let head = HeadWeights::resolve(store)?;
        if head.hidden != cfg.hidden || head.vocab != cfg.vocab {
            return Err("NemoChonk MTP: output head shape differs from the config".into());
        }
        let head_ptr = store.device_ptr(head.weight)?;
        if head_rank > 0 {
            build_svd_draft_head(
                lt,
                stream,
                head_ptr,
                cfg.vocab,
                cfg.hidden,
                head_rank,
                head_vr.as_ref().unwrap(),
                head_u_fp8.as_ref().unwrap(),
                head_u_scale.as_ref().unwrap(),
            )?;
        } else {
            nemochonk::head_quantize(
                stream,
                head_ptr,
                head_q.as_ref().unwrap().as_ptr(),
                head_s.as_ref().unwrap().as_ptr(),
                cfg.vocab,
                cfg.hidden,
            )
            .map_err(|e| format!("NemoChonk MTP head quantize: CUDA error {e}"))?;
            stream
                .sync()
                .map_err(|e| format!("NemoChonk MTP head quantize sync: {e}"))?;
        }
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
            state,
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
            head_weight: head.weight,
            head_vocab: head.vocab,
            sparse_w,
            moe_w,
            shared_w,
            head_rank,
            head_q,
            head_s,
            head_vr,
            head_u_fp8,
            head_u_scale,
            head_h_proj,
            tk_part_v,
            tk_part_i,
            tk_part_m,
            tk_part_s,
            cand_i,
            cand_v,
            cand_scores,
            sm_m,
            sm_s,
            head_tok,
            head_prob,
            head_alt_tok,
            head_alt_prob,
            draft_ids,
        })
    }

    pub(crate) fn pending_ptr(&self, slot: usize) -> *mut c_void {
        unsafe { (self.pending.as_ptr() as *mut u8).add(slot * self.h * 2) as *mut c_void }
    }

    pub(crate) fn reset_slot(&mut self, slot: usize, include_positional: bool) -> Result<(), String> {
        if include_positional {
            self.state.reset_slot(slot)?;
        }
        tenyak_cuda::memset(self.pending_ptr(slot), 0, self.h * 2)
            .map_err(|e| format!("mtp reset slot {slot}: {e}"))?;
        self.pending_valid[slot] = false;
        self.rows[slot] = 0;
        self.filled[slot] = 0;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn head_round(
        &self,
        store: &ModelStore,
        stream: &Stream,
        logits: *mut f32,
        hidden: *const c_void,
        rows: usize,
        cols: usize,
        out_tok: *mut i32,
        out_prob: *mut f32,
        out_alt_tok: *mut i32,
        out_alt_prob: *mut f32,
    ) -> Result<(), String> {
        if rows == 0 || rows > HEAD_ROWS {
            return Err(format!(
                "NemoChonk MTP: {rows} draft rows outside 1..={HEAD_ROWS}"
            ));
        }
        if cols == 0 || cols > self.head_vocab {
            return Err(format!(
                "NemoChonk MTP: {cols} draft columns outside 1..={}",
                self.head_vocab
            ));
        }
        let w = store.device_ptr(self.head_weight)?;
        if self.head_rank > 0 {
            let h_proj = self.head_h_proj.as_ref().unwrap().as_ptr() as *mut f32;
            cuda(
                "MTP head ",
                "svd project",
                nemochonk::head_svd_project(
                    stream,
                    hidden,
                    self.head_vr.as_ref().unwrap().as_ptr(),
                    h_proj,
                    rows,
                    self.head_rank,
                    self.h,
                ),
            )?;
            cuda(
                "MTP head ",
                "svd score",
                nemochonk::head_svd_score(
                    stream,
                    h_proj,
                    self.head_u_fp8.as_ref().unwrap().as_ptr(),
                    self.head_u_scale.as_ref().unwrap().as_ptr() as *const f32,
                    logits,
                    rows,
                    cols,
                    self.head_rank,
                ),
            )?;
            return cuda(
                "MTP head ",
                "svd select/rescore",
                nemochonk::head_svd_select_rescore(
                    stream,
                    logits,
                    hidden,
                    w,
                    self.tk_part_i.as_ptr().cast(),
                    self.cand_i.as_ptr().cast(),
                    self.cand_v.as_ptr().cast(),
                    self.cand_scores.as_ptr().cast(),
                    self.tk_part_m.as_ptr().cast(),
                    self.tk_part_s.as_ptr().cast(),
                    out_tok,
                    out_prob,
                    out_alt_tok,
                    out_alt_prob,
                    rows,
                    cols,
                    self.h,
                    HEAD_SVD_CAND.min(cols),
                ),
            );
        }
        cuda(
            "MTP head ",
            "score",
            nemochonk::head_score(
                stream,
                hidden,
                self.head_q.as_ref().unwrap().as_ptr(),
                self.head_s.as_ref().unwrap().as_ptr(),
                logits,
                rows,
                cols,
                self.h,
            ),
        )?;
        cuda("MTP head ", 
            "topk",
            nemochonk::head_topk(
                stream,
                logits,
                self.tk_part_v.as_ptr().cast(),
                self.tk_part_i.as_ptr().cast(),
                self.tk_part_m.as_ptr().cast(),
                self.tk_part_s.as_ptr().cast(),
                self.cand_i.as_ptr().cast(),
                self.cand_v.as_ptr().cast(),
                self.sm_m.as_ptr().cast(),
                self.sm_s.as_ptr().cast(),
                rows,
                cols,
            ),
        )?;
        cuda("MTP head ", 
            "rescore",
            nemochonk::head_rescore(
                stream,
                hidden,
                w,
                self.cand_i.as_ptr().cast(),
                self.cand_v.as_ptr().cast(),
                self.sm_m.as_ptr().cast(),
                self.sm_s.as_ptr().cast(),
                self.cand_scores.as_ptr().cast(),
                out_tok,
                out_prob,
                out_alt_tok,
                out_alt_prob,
                rows,
                cols,
                self.h,
            ),
        )
    }

    pub(crate) fn per_slot_bytes(&self) -> (usize, usize) {
        (self.h * 2, self.state.per_token_bytes())
    }
}

impl DrafterOps for NemoMtp {
    fn caps(&self, logits_rows: usize) -> DrafterCaps {
        DrafterCaps {
            name: DrafterCaps::MTP,
            max_k: self.depth.min(logits_rows.saturating_sub(1)).min(SPEC_MAX_K),
            needs_post_sync: true,
            has_kv_bank: true,
            planned_single: true,
        }
    }

    fn multi_k_cap(&self, n: usize, _spec_k: usize) -> usize {
        // The scheduler's shared multi-stream MTP cap (2 at <= 2 streams,
        // else 1; `TENYAK_SPEC_MTP_K` overrides), capped by this layer's depth.
        crate::spec::spec_mtp_multi_k(n).min(self.depth).min(SPEC_MAX_K)
    }

    fn state_device_bytes(&self) -> usize {
        self.state.device_bytes() + self.pending.bytes()
    }

    fn reset_slot(&mut self, slot: usize, include_positional: bool) -> Result<(), String> {
        NemoMtp::reset_slot(self, slot, include_positional)
    }

    fn aux_rows(&self, slot: usize) -> usize {
        self.rows[slot]
    }

    fn set_aux_rows(&mut self, slot: usize, rows: usize) {
        self.rows[slot] = rows;
        self.filled[slot] = rows.saturating_sub(1);
        self.pending_valid[slot] = rows > 0;
    }

    #[allow(private_interfaces)]
    fn prefix_banks(&self) -> Vec<AuxBank<'_>> {
        vec![AuxBank { id: AuxId::MtpKv, bank: &self.state, keys: true, rows: AuxRows::Own }]
    }

    fn copy_slot_meta(&mut self, src: usize, dst: usize) {
        self.rows[dst] = self.rows[src];
        self.filled[dst] = self.filled[src];
        self.pending_valid[dst] = self.pending_valid[src];
    }

    #[allow(private_interfaces)]
    fn kv_bank(&self) -> Option<&dyn crate::state::PositionalBank> {
        Some(&self.state)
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
            return Ok(OneDraft { drafts: Vec::new(), chain: None, alt: None, draft_s: 0.0, mtp: true });
        }
        let t = Instant::now();
        let out = e.nemo_draft_core(&[(slot, token, k)], cols, 1.0, None, false)?;
        e.rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        let (drafts, chain, alt) = out.into_iter().next().expect("one draft result");
        Ok(OneDraft {
            drafts,
            chain: Some(chain),
            alt,
            draft_s: t.elapsed().as_secs_f64(),
            mtp: true,
        })
    }

    fn draft_one_planned(
        &self,
        e: &mut Engine,
        slot: usize,
        token: u32,
        k: usize,
        cols: usize,
        calib: f64,
    ) -> Result<OneDraft, String> {
        e.ensure_nemo_mtp()?;
        if k == 0 {
            return Ok(OneDraft { drafts: Vec::new(), chain: None, alt: None, draft_s: 0.0, mtp: true });
        }
        let t = Instant::now();
        let out = e.nemo_draft_core(&[(slot, token, k)], cols, calib, None, true)?;
        let (drafts, chain, alt) = out.into_iter().next().expect("one draft result");
        Ok(OneDraft {
            drafts,
            chain: Some(chain),
            alt,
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
        let out = e.nemo_draft_core(&items, cols, calib, Some((cap, n)), false)?;
        for (&j, (d, c, _)) in ready.iter().zip(out) {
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

fn checkpoint<T>(op: &'static str, r: Result<T, String>) -> Result<T, String> {
    r.map_err(|e| format!("NemoChonk MTP {op}: {e}"))
}

enum LayerTokens<'a> {
    Host(&'a [u32]),
    Device(*const i32),
}

enum LayerMode<'a> {
    Fill {
        slot: usize,
        pos0: usize,
    },
    FillRows {
        slots: &'a [usize],
        positions: &'a [usize],
    },
    Full {
        positions: &'a [usize],
        slots: &'a [usize],
        prefill: bool,
    },
    FullDevice {
        positions: *const i32,
        slots: *const i32,
        max_vis: usize,
    },
}

/// The image embedding row of the chunk's token `rel`, from its sorted splice map.
fn image_embed_row(map: &[(usize, usize)], rel: usize) -> Option<usize> {
    map.binary_search_by_key(&rel, |&(r, _)| r).ok().map(|i| map[i].1)
}

/// Run the shared MTP layer input path (`mtp_norm_e`, `mtp_norm_h`,
/// `mtp_linear`, `attention_norm`) and either fill only the KV/indexer rows
/// (`Fill`) or run the whole sparse+MoE layer (`Full`).
/// `splices` replaces token embeddings: `(row, image embedding row)`.
#[allow(clippy::too_many_arguments)]
fn layer_core(
    rt: &crate::runner::Runtime,
    n: &NemoRunner,
    mtp: &NemoMtp,
    rows: usize,
    tokens: LayerTokens<'_>,
    hidden: *const c_void,
    mode: LayerMode<'_>,
    splices: &[(usize, usize)],
) -> Result<(), String> {
    if rows == 0 || rows > mtp.max_rows {
        return Err(format!(
            "NemoChonk MTP: {rows} rows outside 1..={}",
            mtp.max_rows
        ));
    }
    let s = &rt.stream;
    let cfg = &n.cfg;
    let h = cfg.hidden;
    let eps = 1e-5f32;
    let ws: &Workspace = &n.ws;
    let prefill = match mode {
        LayerMode::Fill { .. } | LayerMode::FillRows { .. } => rows > ROW_INVARIANT_MAX_T,
        LayerMode::Full { prefill, .. } => prefill || rows > ROW_INVARIANT_MAX_T,
        LayerMode::FullDevice { .. } => false,
    };
    let ids_ptr: *const c_void = match tokens {
        LayerTokens::Host(tokens) => {
            if tokens.len() != rows {
                return Err(format!(
                    "NemoChonk MTP: {rows} rows but {} tokens",
                    tokens.len()
                ));
            }
            let ids: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
            mtp.ids.copy_from_host(&ids).map_err(|e| e.to_string())?;
            mtp.ids.as_ptr().cast_const()
        }
        LayerTokens::Device(ids) => ids.cast(),
    };
    let w = |id: usize| rt.store.device_ptr(id);
    // emb = embed(token)
    cuda("MTP ", 
        "embed",
        ops::gather_rows(
            s,
            w(n.embed)?,
            ids_ptr,
            mtp.emb.as_ptr(),
            rows,
            h,
        ),
    )?;
    if !splices.is_empty() {
        let out = n
            .vision_out
            .as_ref()
            .ok_or("NemoChonk MTP: vision_out missing for image embeddings")?;
        for &(row, embed_row) in splices {
            if row >= rows {
                return Err(format!("NemoChonk MTP: splice row {row} outside {rows}"));
            }
            if (embed_row + 1) * h * 2 > out.bytes() {
                return Err(format!(
                    "NemoChonk MTP: image embedding row {embed_row} outside vision_out"
                ));
            }
            let src = unsafe { at(out.as_ptr(), embed_row * h * 2) } as *const c_void;
            let dst = unsafe { at(mtp.emb.as_ptr(), row * h * 2) };
            copy_device_to_device(s, dst, src, h * 2)?;
        }
    }
    cuda("MTP ", 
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
    cuda("MTP ", 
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
    cuda("MTP ", 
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
    cuda("MTP ", 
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
    cuda("MTP ", 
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
        cuda("MTP ", 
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
        cuda("MTP ", 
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
    cuda("MTP ", 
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

    let state: SparseStateView = mtp.state.sparse_state(0, 0);
    let sparse_weights = &mtp.sparse_w;
    let sparse = ws
        .sparse
        .as_ref()
        .ok_or("NemoChonk MTP needs the sparse workspace")?;
    let moe_weights = &mtp.moe_w;
    let shared_weights = &mtp.shared_w;
    let moe = ws.moe.as_ref().ok_or("NemoChonk MTP needs the MoE workspace")?;
    let ffn = ws.ffn.as_ref().ok_or("NemoChonk MTP needs the FFN workspace")?;

    match mode {
        LayerMode::Fill { slot, pos0 } => {
            checkpoint(
                "prepare",
                sparse.prepare_fill(
                    s,
                    &rt.store,
                    sparse_weights,
                    state,
                    mtp.normed_attn.as_ptr(),
                    rows,
                    slot as i32,
                    pos0 as i32,
                    std::ptr::null(),
                    std::ptr::null(),
                    prefill,
                ),
            )?;
            return Ok(());
        }
        LayerMode::FillRows { slots, positions } => {
            if slots.len() != rows || positions.len() != rows {
                return Err("NemoChonk MTP: slot/position arrays do not match the rows".into());
            }
            let pos: Vec<i32> = positions.iter().map(|&x| x as i32).collect();
            let sl: Vec<i32> = slots.iter().map(|&x| x as i32).collect();
            mtp.positions.copy_from_host(&pos).map_err(|e| e.to_string())?;
            mtp.slots.copy_from_host(&sl).map_err(|e| e.to_string())?;
            checkpoint(
                "prepare",
                sparse.prepare_fill(
                    s,
                    &rt.store,
                    sparse_weights,
                    state,
                    mtp.normed_attn.as_ptr(),
                    rows,
                    0,
                    0,
                    mtp.slots.as_ptr().cast(),
                    mtp.positions.as_ptr().cast(),
                    false,
                ),
            )?;
            return Ok(());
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
                        &rt.store,
                        sparse_weights,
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
                        &rt.store,
                        sparse_weights,
                        state,
                        slot,
                        mtp.normed_attn.as_ptr(),
                        mtp.mixer_out.as_ptr(),
                        positions[0],
                        rows,
                    ),
                )?;
            }
        }
        LayerMode::FullDevice {
            positions,
            slots,
            max_vis,
        } => {
            checkpoint(
                "attention decode",
                sparse.decode(
                    s,
                    &rt.store,
                    sparse_weights,
                    state,
                    mtp.normed_attn.as_ptr(),
                    mtp.mixer_out.as_ptr(),
                    rows,
                    slots,
                    positions,
                    max_vis,
                ),
            )?;
        }
    }
    cuda("MTP ", 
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
    cuda("MTP ", 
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
        let coded_input = n.coded.get(moe_weights.input);
        let coded_up = n.coded.get(moe_weights.up).map(|cm| (rt.lt.as_ref(), cm));
        checkpoint(
            "routed decode",
            moe.routed_decode(
                s,
                &rt.store,
                moe_weights,
                coded_input,
                coded_up,
                &mtp.expert_table,
                mtp.routed_in.as_ptr(),
                rows,
            ),
        )?;
        checkpoint(
            "shared decode",
            ffn.decode(
                s,
                &rt.store,
                shared_weights,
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
                &rt.store,
                moe_weights,
                &mtp.expert_table,
                mtp.routed_in.as_ptr(),
                rows,
            ),
        )?;
        checkpoint(
            "shared prefill",
            ffn.prefill(
                s,
                &rt.store,
                shared_weights,
                mtp.normed_ffn.as_ptr(),
                mtp.shared_out.as_ptr(),
                rows,
            ),
        )?;
    }
    cuda("MTP ", 
        "ffn out",
        ops::add(
            s,
            moe.routed_out.as_ptr(),
            mtp.shared_out.as_ptr(),
            mtp.ffn_out.as_ptr(),
            rows * h,
        ),
    )?;
    cuda("MTP ", 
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

impl NemoRunner {
    pub(crate) fn mtp(&self) -> Result<&NemoMtp, String> {
        self.drafter
            .get::<NemoMtp>()
            .ok_or_else(|| "this checkpoint has no MTP drafter".into())
    }

    pub(crate) fn mtp_mut(&mut self) -> Result<&mut NemoMtp, String> {
        self.drafter
            .get_mut::<NemoMtp>()
            .ok_or_else(|| "this checkpoint has no MTP drafter".into())
    }
}


fn clear_deferred_row(
    stream: &Stream,
    state: SparseStateView,
    pos: usize,
) -> Result<(), String> {
    if !state.kv.is_null() {
        let row = unsafe { (state.kv as *const u8).add(pos * state.kv_row) };
        tenyak_cuda::memset_async(row as *mut c_void, 0, state.kv_row, stream)
            .map_err(|e| format!("mtp clear kv row: {e}"))?;
    } else {
        for kl in [state.k, state.v] {
            if !kl.is_null() {
                let row = unsafe { (kl as *const u8).add(pos * state.kv_row) };
                tenyak_cuda::memset_async(row as *mut c_void, 0, state.kv_row, stream)
                    .map_err(|e| format!("mtp clear kv row: {e}"))?;
            }
        }
    }
    let idx = unsafe { (state.indexer as *const u8).add(pos * state.index_row) };
    tenyak_cuda::memset_async(idx as *mut c_void, 0, state.index_row, stream)
        .map_err(|e| format!("mtp clear indexer row: {e}"))?;
    Ok(())
}

impl Engine {
    fn nemo_mtp(&self) -> Result<&NemoMtp, String> {
        self.split_nemo().1.mtp()
    }

    fn split_nemo_mtp(&self) -> Result<(&crate::runner::Runtime, &NemoRunner, &NemoMtp), String> {
        let (rt, n) = self.split_nemo();
        let mtp = n.mtp()?;
        Ok((rt, n, mtp))
    }

    pub(crate) fn ensure_nemo_mtp(&self) -> Result<(), String> {
        if !matches!(self.runner, crate::runner::ModelRunner::Nemo(_)) {
            return Err("not a NemoChonk engine".into());
        }
        self.nemo_mtp().map(|_| ())
    }

    fn nemo_head_round_from(
        &mut self,
        rows: usize,
        cols: usize,
        row_off: usize,
        out_tok: *mut i32,
        out_prob: *mut f32,
        out_alt_tok: *mut i32,
        out_alt_prob: *mut f32,
    ) -> Result<(), String> {
        let (rt, n) = self.split_nemo();
        let mtp = n.mtp()?;
        if row_off + rows > mtp.max_rows {
            return Err(format!(
                "NemoChonk MTP: head rows {row_off}+{rows} exceed {}",
                mtp.max_rows
            ));
        }
        let hidden = unsafe {
            (mtp.final_hidden.as_ptr() as *const u8).add(row_off * mtp.h * 2)
        }
        .cast();
        mtp.head_round(
            &rt.store,
            &rt.stream,
            n.ws.logits.as_ptr().cast(),
            hidden,
            rows,
            cols,
            out_tok,
            out_prob,
            out_alt_tok,
            out_alt_prob,
        )
    }

    /// Debug view of the draft head: chosen tokens, confidences and the exact
    /// rescored candidate scores and ids of every row.
    pub(crate) fn nemo_mtp_debug_head(
        &mut self,
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<i32>, Vec<f32>, Vec<f32>, Vec<i32>), String> {
        let mut toks = Vec::with_capacity(rows);
        let mut probs = Vec::with_capacity(rows);
        let mut scores = Vec::with_capacity(rows * HEAD_CAND);
        let mut ids = Vec::with_capacity(rows * HEAD_CAND);
        let mut r0 = 0usize;
        while r0 < rows {
            let n = (rows - r0).min(HEAD_ROWS);
            let (tok_ptr, prob_ptr) = {
                let (_, _, mtp) = self.split_nemo_mtp()?;
                (
                    mtp.head_tok.as_ptr() as *mut i32,
                    mtp.head_prob.as_ptr() as *mut f32,
                )
            };
            self.nemo_head_round_from(
                n,
                cols,
                r0,
                tok_ptr,
                prob_ptr,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )?;
            let (rt, _, mtp) = self.split_nemo_mtp()?;
            rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
            let mut t = vec![0i32; n];
            mtp.head_tok.copy_to_host(&mut t[..n]).map_err(|e| e.to_string())?;
            let mut p = vec![0f32; n];
            mtp.head_prob.copy_to_host(&mut p[..n]).map_err(|e| e.to_string())?;
            let k_cand = if mtp.head_rank > 0 {
                HEAD_SVD_CAND.min(cols)
            } else {
                HEAD_CAND
            };
            let mut i = vec![0i32; n * k_cand];
            mtp.cand_i.copy_to_host(&mut i[..]).map_err(|e| e.to_string())?;
            let mut sc = vec![0f32; n * k_cand];
            mtp.cand_scores.copy_to_host(&mut sc[..]).map_err(|e| e.to_string())?;
            toks.extend(t);
            probs.extend(p);
            for r in 0..n {
                ids.extend_from_slice(&i[r * k_cand..r * k_cand + HEAD_CAND.min(k_cand)]);
                scores.extend_from_slice(&sc[r * k_cand..r * k_cand + HEAD_CAND.min(k_cand)]);
            }
            r0 += n;
        }
        Ok((toks, probs, scores, ids))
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
        let (rt, n, mtp) = self.split_nemo_mtp()?;
        layer_core(
            rt,
            n,
            mtp,
            rows,
            LayerTokens::Host(tokens),
            hidden,
            LayerMode::Full { positions, slots, prefill },
            &[],
        )
    }

    fn nemo_draft_core(
        &mut self,
        items: &[(usize, u32, usize)],
        cols: usize,
        calib: f64,
        adaptive: Option<(usize, usize)>,
        planned: bool,
    ) -> Result<Vec<(Vec<u32>, Vec<f64>, Option<(u32, f64)>)>, String> {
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
        let head_calib = if self.nemo_mtp()?.head_rank > 0 {
            CONF_CALIB_SVD
        } else {
            CONF_CALIB
        };
        let calib = calib * head_calib;
        let mut drafts = vec![Vec::<u32>::new(); n_items];
        let mut chains = vec![Vec::<f64>::new(); n_items];
        let mut alts: Vec<Option<(u32, f64)>> = vec![None; n_items];
        let mut last_row = vec![0usize; n_items];
        let depth_limit = self.nemo_mtp()?.depth;
        let max_k = items.iter().map(|&(_, _, k)| k.min(depth_limit)).max().unwrap_or(0);
        if max_k == 0 {
            return Ok(drafts.into_iter().zip(chains).zip(alts).map(|((d, c), a)| (d, c, a)).collect());
        }
        let device_chain = n_items == 1 && adaptive.is_none() && !planned;
        let dev = if device_chain {
            let (slot, anchor, k) = items[0];
            let k = k.min(depth_limit);
            if k > HEAD_ROWS {
                return Err(format!(
                    "NemoChonk MTP: {k} draft rows exceed the {HEAD_ROWS}-row head scratch"
                ));
            }
            let (_, n, mtp) = self.split_nemo_mtp()?;
            let len = n.state.seq_len[slot];
            if len == 0 {
                return Err(format!("slot {slot}: cannot draft before the trunk has run"));
            }
            if !mtp.pending_valid[slot] || mtp.filled[slot] + 1 != len {
                return Err(format!(
                    "slot {slot}: the MTP pending hidden state is not at row {} (filled {}, len {len})",
                    len - 1,
                    mtp.filled[slot]
                ));
            }
            let pos: Vec<i32> = (0..k).map(|d| (len - 1 + d) as i32).collect();
            mtp.positions.copy_from_host(&pos).map_err(|e| e.to_string())?;
            mtp.slots.copy_from_host(&[slot as i32]).map_err(|e| e.to_string())?;
            Some((slot, anchor, len))
        } else {
            None
        };
        let mut active: Vec<usize> = if device_chain {
            vec![0]
        } else {
            (0..n_items).filter(|&j| items[j].2 > 0).collect()
        };
        for depth in 0..max_k {
            if depth > 0 && !device_chain {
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
            }
            if active.is_empty() {
                break;
            }
            let rows = active.len();
            let mut toks_buf = Vec::with_capacity(rows);
            let mut positions_buf = Vec::with_capacity(rows);
            let mut slots_buf = Vec::with_capacity(rows);
            let (tokens, hidden, mode, out_tok, out_prob, out_alt_tok, out_alt_prob) =
                if device_chain {
                let (slot, anchor, len) = dev.unwrap();
                let (_, _, mtp) = self.split_nemo_mtp()?;
                let hidden = if depth == 0 {
                    mtp.pending_ptr(slot)
                } else {
                    mtp.final_hidden.as_ptr().cast_const()
                };
                let tokens = if depth == 0 {
                    toks_buf.push(anchor);
                    LayerTokens::Host(&toks_buf)
                } else {
                    LayerTokens::Device(unsafe {
                        (mtp.draft_ids.as_ptr() as *const i32).add(depth - 1)
                    })
                };
                let pos_ptr = unsafe { (mtp.positions.as_ptr() as *const i32).add(depth) };
                let slot_ptr = mtp.slots.as_ptr() as *const i32;
                (
                    tokens,
                    hidden,
                    LayerMode::FullDevice {
                        positions: pos_ptr,
                        slots: slot_ptr,
                        max_vis: len + depth,
                    },
                    unsafe { (mtp.draft_ids.as_ptr() as *mut i32).add(depth) },
                    unsafe { (mtp.head_prob.as_ptr() as *mut f32).add(depth) },
                    if depth == 0 {
                        unsafe { (mtp.head_alt_tok.as_ptr() as *mut i32).add(depth) }
                    } else {
                        std::ptr::null_mut()
                    },
                    if depth == 0 {
                        unsafe { (mtp.head_alt_prob.as_ptr() as *mut f32).add(depth) }
                    } else {
                        std::ptr::null_mut()
                    },
                )
            } else {
                let (rt, n) = self.split_nemo();
                let mtp = n.mtp()?;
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
                    let tok = if depth == 0 {
                        anchor
                    } else {
                        *drafts[item].last().expect("prior draft")
                    };
                    let pos = len - 1 + depth;
                    let src: *const c_void = if depth == 0 {
                        mtp.pending_ptr(slot)
                    } else {
                        let row = last_row[item];
                        unsafe {
                            (mtp.final_hidden.as_ptr() as *const u8).add(row * h * 2)
                                as *const c_void
                        }
                    };
                    copy_device_to_device(
                        &rt.stream,
                        unsafe { hidden_in.add(r * h * 2) as *mut c_void },
                        src,
                        h * 2,
                    )?;
                    toks_buf.push(tok);
                    positions_buf.push(pos);
                    slots_buf.push(slot);
                }
                (
                    LayerTokens::Host(&toks_buf),
                    mtp.hidden_in.as_ptr().cast_const(),
                    LayerMode::Full {
                        positions: &positions_buf,
                        slots: &slots_buf,
                        prefill: false,
                    },
                    mtp.head_tok.as_ptr() as *mut i32,
                    mtp.head_prob.as_ptr() as *mut f32,
                    if n_items == 1 && depth == 0 {
                        mtp.head_alt_tok.as_ptr() as *mut i32
                    } else {
                        std::ptr::null_mut()
                    },
                    if n_items == 1 && depth == 0 {
                        mtp.head_alt_prob.as_ptr() as *mut f32
                    } else {
                        std::ptr::null_mut()
                    },
                )
            };
            {
                let (rt, n, mtp) = self.split_nemo_mtp()?;
                layer_core(rt, n, mtp, rows, tokens, hidden, mode, &[])?;
            }
            self.nemo_head_round_from(rows, cols, 0, out_tok, out_prob, out_alt_tok, out_alt_prob)?;
            if device_chain {
                continue;
            }
            let (toks_out, probs_out, alt_toks, alt_probs) = {
                let (rt, _, mtp) = self.split_nemo_mtp()?;
                rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
                let mut toks_out = vec![0i32; rows];
                mtp.head_tok
                    .copy_to_host(&mut toks_out[..rows])
                    .map_err(|e| e.to_string())?;
                let probs_out = if adaptive.is_some() || planned {
                    let mut p = vec![0f32; rows];
                    mtp.head_prob
                        .copy_to_host(&mut p[..rows])
                        .map_err(|e| e.to_string())?;
                    p
                } else {
                    Vec::new()
                };
                let (alt_toks, alt_probs) = if n_items == 1 && depth == 0 {
                    let mut at = vec![-1i32; rows];
                    let mut ap = vec![0f32; rows];
                    mtp.head_alt_tok
                        .copy_to_host(&mut at[..rows])
                        .map_err(|e| e.to_string())?;
                    mtp.head_alt_prob
                        .copy_to_host(&mut ap[..rows])
                        .map_err(|e| e.to_string())?;
                    (at, ap)
                } else {
                    (Vec::new(), Vec::new())
                };
                (toks_out, probs_out, alt_toks, alt_probs)
            };
            {
                let (_, n) = self.split_nemo_mut();
                let mtp = n.drafter.get_mut::<NemoMtp>().ok_or("this checkpoint has no MTP drafter")?;
                for (r, &item) in active.iter().enumerate() {
                    let tok = toks_out[r] as u32;
                    let conf = if adaptive.is_some() || planned { probs_out[r] } else { 1.0 };
                    if depth == 0
                        && n_items == 1
                        && !alt_toks.is_empty()
                        && alt_toks[r] >= 0
                        && alt_toks[r] as u32 != tok
                    {
                        alts[item] = Some((alt_toks[r] as u32, alt_probs[r] as f64));
                    }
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
                    let pos = positions_buf[r];
                    mtp.rows[slot] = mtp.rows[slot].max(pos + 1);
                    mtp.filled[slot] = mtp.filled[slot].max(pos + 1);
                }
            }
            if planned {
                let chain = chains[0].clone();
                let plan = {
                    let cost = |r: usize| self.step_cost(r);
                    crate::scheduler::plan_rows(&[chain], max_k + 1, cost)[0]
                };
                if plan < drafts[0].len() {
                    drafts[0].truncate(plan);
                    chains[0].truncate(plan);
                    break;
                }
            }
        }
        if device_chain {
            let (slot, _, len) = dev.unwrap();
            let k = items[0].2.min(depth_limit);
            let (rt, _, mtp) = self.split_nemo_mtp()?;
            rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
            let mut toks = vec![0i32; k];
            mtp.draft_ids
                .copy_to_host(&mut toks[..k])
                .map_err(|e| e.to_string())?;
            let mut probs = vec![0f32; k];
            mtp.head_prob
                .copy_to_host(&mut probs[..k])
                .map_err(|e| e.to_string())?;
            let mut alt_tok = [-1i32; 1];
            mtp.head_alt_tok
                .copy_to_host(&mut alt_tok[..1])
                .map_err(|e| e.to_string())?;
            let mut alt_prob = [0f32; 1];
            mtp.head_alt_prob
                .copy_to_host(&mut alt_prob[..1])
                .map_err(|e| e.to_string())?;
            let (_, n) = self.split_nemo_mut();
            let mtp = n.mtp_mut()?;
            let last = len - 1 + (k - 1);
            mtp.rows[slot] = mtp.rows[slot].max(last + 1);
            mtp.filled[slot] = mtp.filled[slot].max(last + 1);
            let drafts: Vec<u32> = toks.into_iter().map(|x| x as u32).collect();
            let mut chains = Vec::with_capacity(k);
            let mut chain = 1.0f64;
            for p in probs {
                chain *= ((p as f64) * calib).min(1.0);
                chains.push(chain);
            }
            let alt = if alt_tok[0] >= 0 && alt_tok[0] as u32 != drafts[0] {
                Some((alt_tok[0] as u32, alt_prob[0] as f64))
            } else {
                None
            };
            return Ok(vec![(drafts, chains, alt)]);
        }
        Ok(drafts.into_iter().zip(chains).zip(alts).map(|((d, c), a)| (d, c, a)).collect())
    }

    pub(crate) fn nemo_mtp_sync_multi(
        &mut self,
        items: &[(usize, &[u32], u32)],
    ) -> Result<(), String> {
        if !self.runner.drafter().is::<NemoMtp>() {
            return Ok(());
        }
        struct Plan<'a> {
            slot: usize,
            tokens: &'a [u32],
            b: usize,
            nrows: usize,
            off: usize,
            a: usize,
            main_rows: usize,
            pending_ptr: usize,
            chunk_cap: usize,
        }
        let limit = {
            let (_, n) = self.split_nemo();
            ROW_INVARIANT_MAX_T.min(n.mtp()?.max_rows).min(n.ws.max_tokens)
        };
        let mut plans: Vec<Plan<'_>> = Vec::new();
        let mut total = 0usize;
        for &(slot, tokens, _next) in items {
            let (b, nrows, off, chunk_cap, pending_valid, pending_ptr) = {
                let (rt, n) = self.split_nemo();
                let mtp = n.mtp()?;
                (
                    n.state.seq_len[slot],
                    rt.last_rows[slot],
                    rt.last_off[slot],
                    mtp.max_rows,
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
            let main_rows = b.saturating_sub(1).saturating_sub(a);
            total += (a > 0) as usize + main_rows;
            plans.push(Plan {
                slot,
                tokens,
                b,
                nrows,
                off,
                a,
                main_rows,
                pending_ptr,
                chunk_cap,
            });
        }
        if plans.is_empty() {
            return Ok(());
        }
        let h = self.split_nemo().1.cfg.hidden;
        let (image_token, maps) = {
            let (_, n) = self.split_nemo();
            (
                n.image_token_id.map(|t| t as u32),
                plans
                    .iter()
                    .map(|p| n.image_sync_for(p.slot).to_vec())
                    .collect::<Vec<_>>(),
            )
        };
        if total > 0 && total <= limit {
            let (ws_hidden, hidden_in) = {
                let (_, n) = self.split_nemo();
                (
                    n.ws.hidden.as_ptr(),
                    n.mtp()?.hidden_in.as_ptr() as *mut u8,
                )
            };
            let mut toks = Vec::with_capacity(total);
            let mut slots = Vec::with_capacity(total);
            let mut positions = Vec::with_capacity(total);
            let mut splices: Vec<(usize, usize)> = Vec::new();
            let mut row = 0usize;
            {
                let (rt, _) = self.split_nemo();
                for (pi, p) in plans.iter().enumerate() {
                    let map = &maps[pi];
                    if p.a > 0 {
                        let dst = unsafe { hidden_in.add(row * h * 2) } as *mut c_void;
                        copy_device_to_device(
                            &rt.stream,
                            dst,
                            p.pending_ptr as *const c_void,
                            h * 2,
                        )?;
                        if Some(p.tokens[0]) == image_token {
                            if let Some(emb) = image_embed_row(map, 0) {
                                splices.push((row, emb));
                            }
                        }
                        toks.push(p.tokens[0]);
                        slots.push(p.slot);
                        positions.push(p.a - 1);
                        row += 1;
                    }
                    for r in 0..p.main_rows {
                        let src = unsafe {
                            (ws_hidden as *const u8).add((p.off + r) * h * 2)
                                as *const c_void
                        };
                        let dst = unsafe { hidden_in.add(row * h * 2) } as *mut c_void;
                        copy_device_to_device(&rt.stream, dst, src, h * 2)?;
                        let rel = 1 + r;
                        if Some(p.tokens[rel]) == image_token {
                            if let Some(emb) = image_embed_row(map, rel) {
                                splices.push((row, emb));
                            }
                        }
                        toks.push(p.tokens[rel]);
                        slots.push(p.slot);
                        positions.push(p.a + r);
                        row += 1;
                    }
                }
            }
            debug_assert_eq!(row, total);
            {
                let (rt, n, mtp) = self.split_nemo_mtp()?;
                layer_core(
                    rt,
                    n,
                    mtp,
                    total,
                    LayerTokens::Host(&toks),
                    mtp.hidden_in.as_ptr(),
                    LayerMode::FillRows {
                        slots: &slots,
                        positions: &positions,
                    },
                    &splices,
                )?;
            }
            for p in &plans {
                let (rt, n) = self.split_nemo();
                let mtp = n.mtp()?;
                let src = unsafe {
                    (ws_hidden as *const u8).add((p.off + p.nrows - 1) * h * 2)
                        as *const c_void
                };
                copy_device_to_device(&rt.stream, mtp.pending_ptr(p.slot), src, h * 2)?;
                // The deferred row b - 1 is not written until the first draft
                // step; clear it so snapshots and digests are deterministic.
                let state = mtp.state.sparse_state(0, p.slot);
                clear_deferred_row(&rt.stream, state, p.b - 1)?;
            }
            let (_, n) = self.split_nemo_mut();
            let mtp = n.mtp_mut()?;
            for p in &plans {
                mtp.rows[p.slot] = p.b;
                mtp.filled[p.slot] = p.b.saturating_sub(1);
                mtp.pending_valid[p.slot] = true;
            }
            return Ok(());
        }
        for p in plans {
            if p.a > 0 {
                let ptr = p.pending_ptr as *mut c_void;
                let (rt, n) = self.split_nemo();
                let mtp = n.mtp()?;
                let mut splices = Vec::new();
                if Some(p.tokens[0]) == image_token {
                    if let Some(emb) = image_embed_row(n.image_sync_for(p.slot), 0) {
                        splices.push((0, emb));
                    }
                }
                layer_core(
                    rt,
                    n,
                    mtp,
                    1,
                    LayerTokens::Host(&p.tokens[..1]),
                    ptr,
                    LayerMode::Fill {
                        slot: p.slot,
                        pos0: p.a - 1,
                    },
                    &splices,
                )?;
            }
            let mut r0 = 0usize;
            while r0 < p.main_rows {
                let rows = (p.main_rows - r0).min(p.chunk_cap);
                let tok_slice = &p.tokens[1 + r0..1 + r0 + rows];
                let (rt, n) = self.split_nemo();
                let mtp = n.mtp()?;
                let map = n.image_sync_for(p.slot);
                let mut splices = Vec::new();
                if image_token.is_some() {
                    for (i, &tok) in tok_slice.iter().enumerate() {
                        if Some(tok) == image_token {
                            if let Some(emb) = image_embed_row(map, 1 + r0 + i) {
                                splices.push((i, emb));
                            }
                        }
                    }
                }
                let hidden = unsafe {
                    (n.ws.hidden.as_ptr() as *const u8).add((p.off + r0) * h * 2)
                        as *const c_void
                };
                layer_core(
                    rt,
                    n,
                    mtp,
                    rows,
                    LayerTokens::Host(tok_slice),
                    hidden,
                    LayerMode::Fill {
                        slot: p.slot,
                        pos0: p.a + r0,
                    },
                    &splices,
                )?;
                r0 += rows;
            }
            {
                let (rt, n) = self.split_nemo();
                let mtp = n.mtp()?;
                let src = unsafe {
                    (n.ws.hidden.as_ptr() as *const u8).add((p.off + p.nrows - 1) * h * 2)
                        as *const c_void
                };
                copy_device_to_device(&rt.stream, mtp.pending_ptr(p.slot), src, h * 2)?;
                let state = mtp.state.sparse_state(0, p.slot);
                clear_deferred_row(&rt.stream, state, p.b - 1)?;
            }
            let (_, n) = self.split_nemo_mut();
            let mtp = n.mtp_mut()?;
            mtp.rows[p.slot] = p.b;
            mtp.filled[p.slot] = p.b.saturating_sub(1);
            mtp.pending_valid[p.slot] = true;
        }
        Ok(())
    }
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7fff);
    (bits.wrapping_add(round) >> 16) as u16
}

/// Two-pass modified Gram-Schmidt orthonormalization on `k` row vectors of length `dim`.
fn mgs_orthonormalize(q: &mut [f32], k: usize, dim: usize) {
    for i in 0..k {
        for _pass in 0..2 {
            for j in 0..i {
                let mut dot = 0.0f64;
                for d in 0..dim {
                    dot += (q[i * dim + d] as f64) * (q[j * dim + d] as f64);
                }
                let dot = dot as f32;
                for d in 0..dim {
                    q[i * dim + d] -= dot * q[j * dim + d];
                }
            }
        }
        let mut n2 = 0.0f64;
        for d in 0..dim {
            let v = q[i * dim + d] as f64;
            n2 += v * v;
        }
        let inv = if n2 > 1e-24 { (1.0 / n2.sqrt()) as f32 } else { 0.0 };
        for d in 0..dim {
            q[i * dim + d] *= inv;
        }
    }
}

/// Cyclic Jacobi eigendecomposition of symmetric `k x k` matrix `g`, returning
/// the top `rank` eigenvectors as a `[rank, k]` row-major f64 matrix.
fn jacobi_top_k(g_in: &[f32], k: usize, rank: usize) -> Vec<f64> {
    let mut a: Vec<f64> = g_in.iter().map(|&v| v as f64).collect();
    // Symmetrize for numerical hygiene.
    for i in 0..k {
        for j in (i + 1)..k {
            let avg = 0.5 * (a[i * k + j] + a[j * k + i]);
            a[i * k + j] = avg;
            a[j * k + i] = avg;
        }
    }
    let mut v = vec![0.0f64; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    for _sweep in 0..24 {
        let mut max_off = 0.0f64;
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p * k + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-12 {
                    continue;
                }
                let app = a[p * k + p];
                let aqq = a[q * k + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * k + p] = app - t * apq;
                a[q * k + q] = aqq + t * apq;
                a[p * k + q] = 0.0;
                a[q * k + p] = 0.0;
                for r in 0..k {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * k + p];
                    let arq = a[r * k + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a[r * k + p] = nrp;
                    a[p * k + r] = nrp;
                    a[r * k + q] = nrq;
                    a[q * k + r] = nrq;
                }
                for r in 0..k {
                    let vrp = v[r * k + p];
                    let vrq = v[r * k + q];
                    v[r * k + p] = c * vrp - s * vrq;
                    v[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-9 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&i, &j| {
        a[j * k + j]
            .partial_cmp(&a[i * k + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut out = vec![0.0f64; rank * k];
    for (r_idx, &col) in order.iter().take(rank).enumerate() {
        for i in 0..k {
            out[r_idx * k + i] = v[i * k + col];
        }
    }
    out
}

/// Build the compact low-rank FP8 SVD draft head (`V_r [rank, h]` BF16,
/// `U_fp8 [vocab, rank]` FP8, `U_scale [vocab]` FP32) on GPU in ~100 ms.
#[allow(clippy::too_many_arguments)]
fn build_svd_draft_head(
    lt: &Lt,
    stream: &Stream,
    head_ptr: *const c_void,
    vocab: usize,
    hidden: usize,
    rank: usize,
    vr_buf: &DeviceBuf,
    u_fp8_buf: &DeviceBuf,
    u_scale_buf: &DeviceBuf,
) -> Result<(), String> {
    let k = (rank + 16).min(hidden).min(vocab);
    let chunk = vocab.min(32768);
    let d_q = DeviceBuf::new(k * hidden * 2)
        .map_err(|e| format!("NemoChonk MTP SVD alloc Q: {e}"))?;
    let d_y = DeviceBuf::new(chunk * k * 2)
        .map_err(|e| format!("NemoChonk MTP SVD alloc Y: {e}"))?;
    let d_acc = DeviceBuf::new(k * hidden * 4)
        .map_err(|e| format!("NemoChonk MTP SVD alloc acc: {e}"))?;
    let d_g = DeviceBuf::new(k * k * 4)
        .map_err(|e| format!("NemoChonk MTP SVD alloc G: {e}"))?;
    let d_u = DeviceBuf::new(chunk * rank * 4)
        .map_err(|e| format!("NemoChonk MTP SVD alloc U: {e}"))?;

    // Deterministic Rademacher initial basis Omega [k, hidden].
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    let scale = 1.0f32 / (hidden as f32).sqrt();
    let mut q_f32 = vec![0.0f32; k * hidden];
    for v in &mut q_f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        *v = if (rng & 1) == 0 { scale } else { -scale };
    }
    let mut q_bf16: Vec<u16> = q_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    d_q.copy_from_host(&q_bf16)
        .map_err(|e| format!("NemoChonk MTP SVD upload Omega: {e}"))?;

    // Two power iterations of Q <- orth(W^T (W Q)).
    for _ in 0..2 {
        for r0 in (0..vocab).step_by(chunk) {
            let nr = (vocab - r0).min(chunk);
            let w_chunk = unsafe { (head_ptr as *const u8).add(r0 * hidden * 2) as *const c_void };
            lt.gemm_bf16_raw(stream, w_chunk, d_q.as_ptr(), d_y.as_ptr(), nr, k, hidden)
                .map_err(|e| format!("NemoChonk MTP SVD W*Q: CUDA error {e}"))?;
            let beta = if r0 == 0 { 0.0f32 } else { 1.0f32 };
            lt.gemm_tn_bf16_f32(
                stream,
                d_y.as_ptr(),
                w_chunk,
                d_acc.as_ptr() as *mut f32,
                k,
                hidden,
                nr,
                beta,
            )
            .map_err(|e| format!("NemoChonk MTP SVD W^T*Y: CUDA error {e}"))?;
        }
        stream
            .sync()
            .map_err(|e| format!("NemoChonk MTP SVD power sync: {e}"))?;
        d_acc
            .copy_to_host(&mut q_f32)
            .map_err(|e| format!("NemoChonk MTP SVD copy Q: {e}"))?;
        mgs_orthonormalize(&mut q_f32, k, hidden);
        for (dst, &src) in q_bf16.iter_mut().zip(&q_f32) {
            *dst = f32_to_bf16(src);
        }
        d_q.copy_from_host(&q_bf16)
            .map_err(|e| format!("NemoChonk MTP SVD upload Q: {e}"))?;
    }

    // Gram matrix G = (W Q)^T (W Q) [k, k].
    for r0 in (0..vocab).step_by(chunk) {
        let nr = (vocab - r0).min(chunk);
        let w_chunk = unsafe { (head_ptr as *const u8).add(r0 * hidden * 2) as *const c_void };
        lt.gemm_bf16_raw(stream, w_chunk, d_q.as_ptr(), d_y.as_ptr(), nr, k, hidden)
            .map_err(|e| format!("NemoChonk MTP SVD Gram W*Q: CUDA error {e}"))?;
        let beta = if r0 == 0 { 0.0f32 } else { 1.0f32 };
        lt.gemm_tn_bf16_f32(
            stream,
            d_y.as_ptr(),
            d_y.as_ptr(),
            d_g.as_ptr() as *mut f32,
            k,
            k,
            nr,
            beta,
        )
        .map_err(|e| format!("NemoChonk MTP SVD Gram Y^T*Y: CUDA error {e}"))?;
    }
    stream
        .sync()
        .map_err(|e| format!("NemoChonk MTP SVD Gram sync: {e}"))?;
    let mut g_f32 = vec![0.0f32; k * k];
    d_g.copy_to_host(&mut g_f32)
        .map_err(|e| format!("NemoChonk MTP SVD copy G: {e}"))?;

    // Top-rank right singular vectors V_r [rank, hidden] = E_r @ Q.
    let e_r = jacobi_top_k(&g_f32, k, rank);
    let mut vr_bf16 = vec![0u16; rank * hidden];
    for r_idx in 0..rank {
        let er_row = &e_r[r_idx * k..(r_idx + 1) * k];
        for d in 0..hidden {
            let mut sum = 0.0f64;
            for j in 0..k {
                sum += er_row[j] * (q_f32[j * hidden + d] as f64);
            }
            vr_bf16[r_idx * hidden + d] = f32_to_bf16(sum as f32);
        }
    }
    vr_buf
        .copy_from_host(&vr_bf16)
        .map_err(|e| format!("NemoChonk MTP SVD upload Vr: {e}"))?;

    // Project U = W @ V_r^T in chunks and quantize rows to FP8 E4M3 + FP32 scale.
    for r0 in (0..vocab).step_by(chunk) {
        let nr = (vocab - r0).min(chunk);
        let w_chunk = unsafe { (head_ptr as *const u8).add(r0 * hidden * 2) as *const c_void };
        lt.gemm_bf16_f32(
            stream,
            w_chunk,
            vr_buf.as_ptr(),
            d_u.as_ptr() as *mut f32,
            nr,
            rank,
            hidden,
        )
        .map_err(|e| format!("NemoChonk MTP SVD U=W*Vr: CUDA error {e}"))?;
        let u_dst = unsafe { (u_fp8_buf.as_ptr() as *mut u8).add(r0 * rank) as *mut c_void };
        let s_dst = unsafe { (u_scale_buf.as_ptr() as *mut f32).add(r0) };
        nemochonk::head_svd_quant_u(stream, d_u.as_ptr() as *const f32, u_dst, s_dst, nr, rank)
            .map_err(|e| format!("NemoChonk MTP SVD quant U: CUDA error {e}"))?;
    }
    stream
        .sync()
        .map_err(|e| format!("NemoChonk MTP SVD sync: {e}"))?;
    Ok(())
}
