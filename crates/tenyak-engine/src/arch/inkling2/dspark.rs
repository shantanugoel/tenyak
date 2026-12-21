//! Inkling-2-Mini DSpark MTP drafter (`Inkling2ForConditionalGenerationMTP`).
//!
//! A multi-layer non-causal block-diffusion drafter with hybrid SWA + full
//! attention and a recurrent Markov head (`rnn_hidden`), sharing the target's
//! `embed`, `embed_norm`, and `unembed` (LM head).
//!
//! At each trunk forward / verify commit, target hidden taps at
//! `mtp_cfg.target_layer_ids` (`[5, 23, 41, 48]` real, `[1, 5, 7, 10]` tiny)
//! are copied into `taps`, mixed per draft layer via `softmax(fuse_weight)` +
//! `dflare_norm`, and written into each layer's context KV cache (SWA layers in
//! a contiguous per-slot ring, full layers in a [`KvBank`]).  The last tap row
//! of each sequence also updates the per-slot `f_rnn` state using the last row
//! of `alpha`.
//!
//! A draft step builds `[embed_norm(embed[anchor]), mask_embed, ...]` (`block_size`
//! rows), runs `num_hidden_layers` non-causal attention+SwiGLU layers over
//! `[lo, anchor_pos - 1]` context plus all `block_size` block rows, projects the
//! `gamma = block_size - 1` proposal rows through `unembed` to obtain
//! `base_logits`, and steps the Markov RNN (`s = 0..k`) using pre-folded FP64
//! `fold_w` / `fold_b` weights.
//!
//! Reference oracle: `tools/oracle/dspark_ref.py`.

use std::os::raw::{c_int, c_void};
use std::rc::Rc;
use std::sync::Arc;

use tenyak_cuda::kernels::KvDtype;
use tenyak_cuda::{
    bf16_to_f32, dflash as dk, f32_to_bf16, memcpy_async, memset, ops, DeviceBuf, Event, Lt,
    PinnedBuf, Stream, MEMCPY_DEVICE_TO_DEVICE, MEMCPY_DEVICE_TO_HOST, MEMCPY_HOST_TO_DEVICE,
};
use tenyak_model::safetensors::Dtype;
use tenyak_model::{Inkling2MtpConfig, Inkling2TextConfig, ModelStore, TensorId};

use crate::forward::Engine;
use crate::prefixstore::{AuxBank, AuxId, AuxRows};
use crate::spec::{dspark_tau, running_products, DraftBatch, DraftDriver, DrafterCaps, DrafterOps, OneDraft};
use crate::state::KvBank;

const NSPLIT: usize = 8;
pub const SWA_RING_SLACK: usize = 32;
const SPECIAL_FIRST: usize = 199_998;

use tenyak_cuda::bufspec::{
    check_drift, observe, observe_device, BufAllocError, BufBacking, BufRow, BufTable,
};

fn dbuf(bytes: usize, what: &str) -> Result<DeviceBuf, String> {
    DeviceBuf::new(bytes.max(16)).map_err(|e| format!("dspark {what}: cuda {e}"))
}

fn pbuf(bytes: usize, what: &str) -> Result<PinnedBuf, String> {
    PinnedBuf::new(bytes.max(16)).map_err(|e| format!("dspark {what}: cuda {e}"))
}

/// The two buffers one ingest growth allocates, in allocation order, both with
/// the 16-byte floor `dbuf` / `pbuf` apply.  Pure: no GPU, no environment.
pub(crate) fn ingest_cap_specs(bytes: usize) -> BufTable {
    BufTable::from_rows(
        "dspark ingest",
        [
            BufRow::device("ingest_meta", bytes.max(16)),
            BufRow::pinned("ingest_stage", bytes.max(16)),
        ],
    )
}

fn req_mtp_tensor(
    store: &ModelStore,
    name: &str,
    expected_shape: &[usize],
) -> Result<TensorId, String> {
    let info = store.require(name)?;
    if info.dtype != Dtype::BF16 {
        return Err(format!(
            "dspark {name}: expected BF16, got {:?}",
            info.dtype
        ));
    }
    if info.shape != expected_shape {
        return Err(format!(
            "dspark {name}: expected shape {expected_shape:?}, got {:?}",
            info.shape
        ));
    }
    Ok(info.id)
}

struct DsparkLayerWeights {
    dflare_norm: *const c_void,
    input_layernorm: *const c_void,
    post_attention_layernorm: *const c_void,
    qkv_proj: DeviceBuf,
    o_proj: *const c_void,
    kv_proj_ctx: DeviceBuf,
    q_norm: *const c_void,
    k_norm: *const c_void,
    k_norm_ctx: *const c_void,
    gate_up_proj: DeviceBuf,
    down_proj: *const c_void,
    /// `(is_swa, cache_layer_idx)` into either `swa_ring` (`true`) or `full_kv` (`false`).
    cache_target: (bool, usize),
}

struct DsparkWeights {
    _store: Arc<ModelStore>,
    alpha_f32: DeviceBuf,
    mask_embed: *const c_void,
    norm: *const c_void,
    layers: Vec<DsparkLayerWeights>,
    markov_dflare_norm: *const c_void,
    markov_w1: *const c_void,
    rnn_proj_w: *const c_void,
    rnn_proj_b: *const c_void,
    fold_w: DeviceBuf,
    fold_b: DeviceBuf,
    embed: tenyak_model::WeightMatrix,
    embed_norm: TensorId,
    unembed: tenyak_model::WeightMatrix,
}

// SAFETY: device pointers inside `DsparkWeights` point into `DeviceBuf`s owned by
// `_store` or `DsparkWeights` itself, all of which stay immutable and alive for
// `DsparkWeights`'s lifetime.
unsafe impl Send for DsparkWeights {}
unsafe impl Sync for DsparkWeights {}

/// Per-slot recurrent and KV state owned by [`DsparkDrafter`].
pub struct DsparkState {
    pub full_kv: Option<KvBank>,
    swa_ring: Option<DeviceBuf>,
    f_rnn: DeviceBuf,
    slots: usize,
    h: usize,
    num_swa: usize,
    ring_cap: usize,
    swa_slot_elems: usize,
    swa_slot_bytes: usize,
}

impl DsparkState {
    /// Device memory slices for `slot` that belong to a prefix snapshot
    /// (`swa_ring` slice if present, plus `f_rnn` slice). Full-attention KV is
    /// stored in `full_kv` (`KvBank`) and snapshotted through [`Self::full_kv`].
    pub fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        assert!(
            slot < self.slots,
            "dspark slot {slot} out of range {}",
            self.slots
        );
        let mut out = Vec::with_capacity(2);
        if let Some(ref ring) = self.swa_ring {
            let ptr = unsafe {
                (ring.as_ptr() as *mut u8).add(slot * self.swa_slot_bytes) as *mut c_void
            };
            out.push((ptr, self.swa_slot_bytes));
        }
        let f_ptr =
            unsafe { (self.f_rnn.as_ptr() as *mut u8).add(slot * self.h * 2) as *mut c_void };
        out.push((f_ptr, self.h * 2));
        out
    }

    pub fn full_kv(&self) -> Option<&KvBank> {
        self.full_kv.as_ref()
    }

    /// Reset slot state. `swa_ring` is always zeroed (even when
    /// `include_positional == false`) to match `Inkling2StatePool::reset_slot_state`
    /// and keep `prefix_pieces` deterministic across short prompts.
    pub fn reset_slot(&mut self, slot: usize, include_positional: bool) -> Result<(), String> {
        if slot >= self.slots {
            return Err(format!("dspark: slot {slot} out of range {}", self.slots));
        }
        let f_ptr =
            unsafe { (self.f_rnn.as_ptr() as *mut u8).add(slot * self.h * 2) as *mut c_void };
        memset(f_ptr, 0, self.h * 2)
            .map_err(|e| format!("dspark reset f_rnn slot {slot}: cuda {e}"))?;
        if let Some(ref ring) = self.swa_ring {
            let r_ptr = unsafe {
                (ring.as_ptr() as *mut u8).add(slot * self.swa_slot_bytes) as *mut c_void
            };
            memset(r_ptr, 0, self.swa_slot_bytes)
                .map_err(|e| format!("dspark reset swa slot {slot}: cuda {e}"))?;
        }
        if let Some(ref bank) = self.full_kv {
            if include_positional {
                bank.reset_slot(slot)?;
            } else {
                bank.reset_slot_state(slot)?;
            }
        }
        Ok(())
    }

    pub fn device_bytes(&self) -> usize {
        self.full_kv.as_ref().map_or(0, KvBank::device_bytes)
            + self.swa_ring.as_ref().map_or(0, DeviceBuf::bytes)
            + self.f_rnn.bytes()
    }

    pub fn per_slot_bytes(&self) -> (usize, usize) {
        let fixed = self.swa_ring.as_ref().map_or(0, |_| self.swa_slot_bytes)
            + self.h * 2
            + self
                .full_kv
                .as_ref()
                .map_or(0, KvBank::fixed_per_slot_bytes);
        let per_tok = self.full_kv.as_ref().map_or(0, KvBank::per_token_bytes);
        (fixed, per_tok)
    }
}

struct DsparkWorkspace {
    taps: DeviceBuf,
    ctx_mix: DeviceBuf,
    ctx_kv: DeviceBuf,

    ingest_cap: usize,
    ingest_seq_cap: usize,
    ingest_meta: DeviceBuf,
    ingest_stage: PinnedBuf,
    ingest_event: Event,

    anchor_ids: DeviceBuf,
    anchor_stage: PinnedBuf,
    draft_event: Event,
    anchor_emb: DeviceBuf,
    x: DeviceBuf,
    n: DeviceBuf,
    n2: DeviceBuf,
    qkv: DeviceBuf,
    att: DeviceBuf,
    gu: DeviceBuf,
    act: DeviceBuf,
    ml: DeviceBuf,
    acc: DeviceBuf,

    draft_hidden: DeviceBuf,
    base_logits: DeviceBuf,
    step_logits_f32: Option<DeviceBuf>,
    f_rnn_batch: DeviceBuf,
    rnn_state_a: DeviceBuf,
    rnn_state_b: DeviceBuf,
    latent: DeviceBuf,
    rnn_in: DeviceBuf,
    rnn_proj_out: DeviceBuf,
    prev_tok: DeviceBuf,
    out_toks: DeviceBuf,
    out_probs: DeviceBuf,
    out_tok_stage: PinnedBuf,
    out_prob_stage: PinnedBuf,
    fold_val: DeviceBuf,
    fold_idx: DeviceBuf,
}

impl DsparkWorkspace {
    fn device_bytes(&self) -> usize {
        self.taps.bytes()
            + self.ctx_mix.bytes()
            + self.ctx_kv.bytes()
            + self.ingest_meta.bytes()
            + self.anchor_ids.bytes()
            + self.anchor_emb.bytes()
            + self.x.bytes()
            + self.n.bytes()
            + self.n2.bytes()
            + self.qkv.bytes()
            + self.att.bytes()
            + self.gu.bytes()
            + self.act.bytes()
            + self.ml.bytes()
            + self.acc.bytes()
            + self.draft_hidden.bytes()
            + self.base_logits.bytes()
            + self.step_logits_f32.as_ref().map_or(0, DeviceBuf::bytes)
            + self.f_rnn_batch.bytes()
            + self.rnn_state_a.bytes()
            + self.rnn_state_b.bytes()
            + self.latent.bytes()
            + self.rnn_in.bytes()
            + self.rnn_proj_out.bytes()
            + self.prev_tok.bytes()
            + self.out_toks.bytes()
            + self.out_probs.bytes()
            + self.fold_val.bytes()
            + self.fold_idx.bytes()
    }
}

/// No limit: each request's `draft_cols` decides how much of the vocabulary a draft scores
/// (65c048a); [`DsparkDrafter::set_draft_vocab_limit`] overrides it.
const DEFAULT_DRAFT_VOCAB_LIMIT: Option<usize> = None;

/// Inkling-2-Mini DSpark speculative drafter.
pub struct DsparkDrafter {
    w: DsparkWeights,
    state: DsparkState,
    ws: DsparkWorkspace,
    lt: Rc<Lt>,
    target_layer_ids: Vec<usize>,
    block_size: usize,
    gamma: usize,
    h: usize,
    nq: usize,
    nkv: usize,
    hd: usize,
    inter: usize,
    rank: usize,
    ntaps: usize,
    vocab_padded: usize,
    vocab_unpadded: usize,
    draft_vocab_limit: Option<usize>,
    kv_fmt: KvDtype,
    window: usize,
    eps: f32,
    theta: f32,
    softcap: f32,
    slots: usize,
    max_tokens: usize,
}

/// The drafter's per-sequence state as arithmetic: what `load_with_lt`
/// allocates, with no GPU, no allocation and no driver query.  Pure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsparkStatePlan {
    pub slots: usize,
    /// `max_len`, after a paged layout's rounding.
    pub max_len: usize,
    pub paged: bool,
    pub num_full: usize,
    pub num_swa: usize,
    pub kv_fmt: KvDtype,
    /// Bytes of one full-attention layer's K (or V) row.
    pub kv_row: usize,
    /// Bytes of one `(layer, slot)` slice of the full-attention K (or V) rows.
    pub kv_slice: usize,
    /// The `kv_len` tables' bytes.
    pub kv_len_bytes: usize,
    pub ring_cap: usize,
    /// The SWA rings' bytes (0 without local layers).
    pub swa_bytes: usize,
    pub f_rnn_bytes: usize,
    /// The VMM granularity the layout was made for (read by `kv_fresh` only).
    pub granularity: usize,
}

impl DsparkStatePlan {
    /// The bytes of the full-attention K/V rows at `max_len` for every slot.
    pub fn kv_bytes(&self) -> usize {
        2 * self.num_full * self.slots * self.kv_slice
    }

    /// What `load` backs up front: everything but a paged pool's KV rows.
    pub fn committed(&self) -> usize {
        self.kv_len_bytes + self.swa_bytes + self.f_rnn_bytes + if self.paged { 0 } else { self.kv_bytes() }
    }

    /// Bytes one slot's full-attention rows map to write rows below `end` (0
    /// when not paged), for the pooled-KV clamp of #113.
    pub fn kv_fresh(&self, end: usize) -> usize {
        if !self.paged || self.num_full == 0 {
            return 0;
        }
        let rows = (end + crate::state::KV_PAD).min(self.max_len);
        let g = self.granularity.max(1);
        self.num_full * 2 * (rows * self.kv_row).next_multiple_of(g).min(self.kv_slice)
    }

    /// The ordered requests the state is allocated from: the full-attention
    /// bank's three rows (a reservation when paged), then the SWA rings and
    /// the recurrent row.  Pure.
    pub fn specs(&self) -> Vec<BufRow> {
        let mut rows = Vec::with_capacity(5);
        if self.num_full > 0 {
            rows.extend(crate::state::dense_rows(
                self.kv_slice,
                self.num_full,
                self.slots,
                self.paged,
                self.granularity,
            ));
        }
        if self.num_swa > 0 {
            rows.push(BufRow::device("swa_ring", self.swa_bytes));
        }
        rows.push(BufRow::device("f_rnn", self.f_rnn_bytes));
        rows
    }
}

/// [`DsparkStatePlan`] for a VMM granularity `g`: pure, no driver query.
pub fn plan_state_with_granularity(
    mtp_cfg: &Inkling2MtpConfig,
    slots: usize,
    max_len: usize,
    paged: bool,
    g: usize,
    kv_dtype: KvDtype,
) -> Result<DsparkStatePlan, String> {
    let nl = mtp_cfg.num_hidden_layers;
    let num_swa = (0..nl).filter(|l| mtp_cfg.local_layer_ids.contains(l)).count();
    let num_full = nl - num_swa;
    let nkv = mtp_cfg.num_key_value_heads;
    let hd = mtp_cfg.head_dim;
    let kv_dim = nkv * hd;
    // Only FP8 changes DSpark's full-attention bank. The SWA ring and
    // the drafter paired with an NVFP4 trunk keep the BF16 layout.
    let kv_fmt = if kv_dtype == KvDtype::Fp8 { KvDtype::Fp8 } else { KvDtype::Bf16 };
    let kv_row = crate::state::kv_row_bytes(nkv, hd, kv_fmt)?;
    let (max_len, kv_slice, kv_len_bytes) = if num_full > 0 {
        let len = if paged { KvBank::paged_max_len_g(nkv, hd, max_len, g) } else { max_len };
        (len, crate::state::kv_slice_bytes_g(len, kv_row, paged, g), num_full * slots * 4)
    } else {
        (max_len, 0, 0)
    };
    let ring_cap = mtp_cfg.sliding_window_size + SWA_RING_SLACK;
    let swa_bytes = if num_swa > 0 { (slots * num_swa * ring_cap * 2 * kv_dim * 2).max(16) } else { 0 };
    Ok(DsparkStatePlan {
        slots,
        max_len,
        paged,
        num_full,
        num_swa,
        kv_fmt,
        kv_row,
        kv_slice,
        kv_len_bytes,
        ring_cap,
        swa_bytes,
        f_rnn_bytes: (slots * mtp_cfg.hidden_size * 2).max(16),
        granularity: g,
    })
}

/// The initial ingest capacity and sequence capacity for `slots` and
/// `max_tokens`; shared by the loader and the planner.
pub(crate) fn ingest_initial_caps(slots: usize, max_tokens: usize) -> (usize, usize) {
    let cap_tokens = max_tokens.max(1);
    let max_batch = slots.max(1);
    ((max_batch * SWA_RING_SLACK).min(cap_tokens).max(64), max_batch)
}

/// The two ingest metadata/staging buffer bytes for `(rows, seqs)`.
pub(crate) fn ingest_buffer_bytes(rows: usize, seqs: usize) -> usize {
    (3 * rows + 2 * seqs) * 4
}

/// The workspace table the DSpark drafter allocates for `slots` and
/// `max_tokens`, pure from the configs.  Used by the planner and checked
/// against the loader's allocation (`dspark_workspace_rows`).
pub(crate) fn dspark_workspace_table(
    text_cfg: &Inkling2TextConfig,
    mtp_cfg: &Inkling2MtpConfig,
    slots: usize,
    max_tokens: usize,
) -> Result<BufTable, String> {
    if mtp_cfg.hidden_size != text_cfg.hidden_size {
        return Err(format!(
            "dspark: mtp hidden_size {} != text hidden_size {}",
            mtp_cfg.hidden_size, text_cfg.hidden_size
        ));
    }
    if !mtp_cfg.hidden_size.is_multiple_of(8) {
        return Err(format!("dspark: hidden_size {} must be divisible by 8", mtp_cfg.hidden_size));
    }
    if !mtp_cfg.local_layer_ids.is_empty() && mtp_cfg.sliding_window_size == 0 {
        return Err("dspark: sliding_window_size must be > 0 when local_layer_ids is non-empty".into());
    }
    if mtp_cfg.q_bias || mtp_cfg.o_bias {
        return Err("dspark: q_bias / o_bias are not supported".into());
    }
    if mtp_cfg.block_size < 2 {
        return Err(format!("dspark: block_size {} must be >= 2", mtp_cfg.block_size));
    }
    if mtp_cfg.num_hidden_layers == 0 || mtp_cfg.markov_rank == 0 {
        return Err("dspark: num_hidden_layers and markov_rank must be > 0".into());
    }
    let h = mtp_cfg.hidden_size;
    let nq = mtp_cfg.num_attention_heads;
    let nkv = mtp_cfg.num_key_value_heads;
    let hd = mtp_cfg.head_dim;
    let inter = mtp_cfg.intermediate_size;
    let rank = mtp_cfg.markov_rank;
    let ntaps = mtp_cfg.target_layer_ids.len();
    let block_size = mtp_cfg.block_size;
    let gamma = block_size - 1;
    let vocab_unpadded = text_cfg.unpadded_vocab_size();
    let q_dim = nq * hd;
    let kv_dim = nkv * hd;
    let qkv_dim = q_dim + 2 * kv_dim;
    let cap_tokens = max_tokens.max(1);
    let max_batch = slots.max(1);
    let max_rows = max_batch * block_size;
    let (ingest_cap, ingest_seq_cap) = ingest_initial_caps(slots, max_tokens);
    let ingest_meta_bytes = ingest_buffer_bytes(ingest_cap, ingest_seq_cap);
    let (fold_val, fold_idx) = tenyak_cuda::dflash::dspark_fold_scratch_bytes(max_batch);
    Ok(dspark_workspace_rows(&DsparkWorkspaceSizes {
        cap_tokens,
        ntaps,
        h,
        kv_dim,
        ingest_meta_bytes,
        max_batch,
        max_rows,
        qkv_dim,
        q_dim,
        inter,
        block_size,
        nq,
        hd,
        gamma,
        vocab_unpadded,
        rank,
        fold_val,
        fold_idx,
    }))
}

/// The drafter's derived weight copies as `(name, bytes, count)` rows, read
/// from the store's metadata only (no device allocation or promotion).
pub(crate) fn dspark_derived_rows(
    store: &ModelStore,
    text_cfg: &Inkling2TextConfig,
    mtp_cfg: &Inkling2MtpConfig,
) -> Result<Vec<(&'static str, u64, u64)>, String> {
    let h = mtp_cfg.hidden_size;
    let nl = mtp_cfg.num_hidden_layers;
    let nq = mtp_cfg.num_attention_heads;
    let nkv = mtp_cfg.num_key_value_heads;
    let hd = mtp_cfg.head_dim;
    let q_dim = nq * hd;
    let kv_dim = nkv * hd;
    let ntaps = mtp_cfg.target_layer_ids.len();
    let rank = mtp_cfg.markov_rank;
    let vocab_unpadded = text_cfg.unpadded_vocab_size();
    let alpha = (((nl + 1) * ntaps * 4).max(16)) as u64;
    let mut qkv = 0u64;
    let mut kv_ctx = 0u64;
    let mut gate_up = 0u64;
    for l in 0..nl {
        let p = |s: &str| format!("mtp.layers.{l}.{s}");
        let g = |name: &str, shape: &[usize]| -> Result<u64, String> {
            let id = req_mtp_tensor(store, name, shape)?;
            Ok(store.infos()[id].nbytes as u64)
        };
        let q = g(&p("self_attn.q_proj.weight"), &[q_dim, h])?;
        let k = g(&p("self_attn.k_proj.weight"), &[kv_dim, h])?;
        let v = g(&p("self_attn.v_proj.weight"), &[kv_dim, h])?;
        let kc = g(&p("self_attn.k_proj_ctx.weight"), &[kv_dim, h])?;
        let vc = g(&p("self_attn.v_proj_ctx.weight"), &[kv_dim, h])?;
        let gate = g(&p("mlp.gate_proj.weight"), &[mtp_cfg.intermediate_size, h])?;
        let up = g(&p("mlp.up_proj.weight"), &[mtp_cfg.intermediate_size, h])?;
        qkv += q + k + v;
        kv_ctx += kc + vc;
        gate_up += gate + up;
    }
    let fold_w = (vocab_unpadded as u64 * rank as u64 * 2).max(16);
    let fold_b = (vocab_unpadded as u64 * 2).max(16);
    Ok(vec![
        ("alpha_f32", alpha, 1),
        ("qkv_proj", qkv, 1),
        ("kv_proj_ctx", kv_ctx, 1),
        ("gate_up_proj", gate_up, 1),
        ("fold_w", fold_w, 1),
        ("fold_b", fold_b, 1),
    ])
}

/// The resolved sizes the DSpark workspace's table is built from.
pub(crate) struct DsparkWorkspaceSizes {
    pub cap_tokens: usize,
    pub ntaps: usize,
    pub h: usize,
    pub kv_dim: usize,
    pub ingest_meta_bytes: usize,
    pub max_batch: usize,
    pub max_rows: usize,
    pub qkv_dim: usize,
    pub q_dim: usize,
    pub inter: usize,
    pub block_size: usize,
    pub nq: usize,
    pub hd: usize,
    pub gamma: usize,
    pub vocab_unpadded: usize,
    pub rank: usize,
    pub fold_val: usize,
    pub fold_idx: usize,
}

/// The DSpark workspace's buffers, in the order they are allocated (every
/// row carries the 16-byte floor `dbuf` / `pbuf` apply).  Pure: no GPU, no
/// environment.
pub(crate) fn dspark_workspace_rows(s: &DsparkWorkspaceSizes) -> BufTable {
    let mut rows = BufTable::new("dspark workspace");
    rows.push(BufRow::device("taps", (s.cap_tokens * s.ntaps * s.h * 2).max(16)));
    rows.push(BufRow::device("ctx_mix", (s.cap_tokens * s.h * 2).max(16)));
    rows.push(BufRow::device("ctx_kv", (s.cap_tokens * 2 * s.kv_dim * 2).max(16)));
    rows.push(BufRow::device("ingest_meta", s.ingest_meta_bytes.max(16)));
    rows.push(BufRow::pinned("ingest_stage", s.ingest_meta_bytes.max(16)));
    rows.push(BufRow::device("anchor_ids", (s.max_batch * 4).max(16)));
    rows.push(BufRow::pinned("anchor_stage", (s.max_batch * 4).max(16)));
    rows.push(BufRow::device("anchor_emb", (s.max_batch * s.h * 2).max(16)));
    rows.push(BufRow::device("x", (s.max_rows * s.h * 2).max(16)));
    rows.push(BufRow::device("n", (s.max_rows * s.h * 2).max(16)));
    rows.push(BufRow::device("n2", (s.max_rows * s.h * 2).max(16)));
    rows.push(BufRow::device("qkv", (s.max_rows * s.qkv_dim * 2).max(16)));
    rows.push(BufRow::device("att", (s.max_rows * s.q_dim * 2).max(16)));
    rows.push(BufRow::device("gu", (s.max_rows * 2 * s.inter * 2).max(16)));
    rows.push(BufRow::device("act", (s.max_rows * s.inter * 2).max(16)));
    rows.push(BufRow::device("ml", (s.block_size * s.nq * NSPLIT * 2 * 4).max(16)));
    rows.push(BufRow::device("acc", (s.block_size * s.nq * NSPLIT * s.hd * 4).max(16)));
    rows.push(BufRow::device("draft_hidden", (s.max_batch * s.gamma * s.h * 2).max(16)));
    rows.push(BufRow::device("base_logits", (s.max_batch * s.gamma * s.vocab_unpadded * 2 + 32).max(16)));
    rows.push(BufRow::device("f_rnn_batch", (s.max_batch * s.h * 2).max(16)));
    rows.push(BufRow::device("rnn_state_a", (s.max_batch * s.rank * 2).max(16)));
    rows.push(BufRow::device("rnn_state_b", (s.max_batch * s.rank * 2).max(16)));
    rows.push(BufRow::device("latent", (s.max_batch * s.rank * 2).max(16)));
    rows.push(BufRow::device("rnn_in", (s.max_batch * (2 * s.rank + 2 * s.h) * 2).max(16)));
    rows.push(BufRow::device("rnn_proj_out", (s.max_batch * 3 * s.rank * 2).max(16)));
    rows.push(BufRow::device("prev_tok", (s.max_batch * 4).max(16)));
    rows.push(BufRow::device("out_toks", (s.max_batch * s.gamma * 4).max(16)));
    rows.push(BufRow::device("out_probs", (s.max_batch * s.gamma * 4).max(16)));
    rows.push(BufRow::pinned("out_tok_stage", (s.max_batch * s.gamma * 4).max(16)));
    rows.push(BufRow::pinned("out_prob_stage", (s.max_batch * s.gamma * 4).max(16)));
    rows.push(BufRow::device("fold_val", s.fold_val.max(16)));
    rows.push(BufRow::device("fold_idx", s.fold_idx.max(16)));
    rows
}

/// Committed and reachable full-attention state bytes for the selected KV dtype.
pub fn plan_state_bytes(
    mtp_cfg: &Inkling2MtpConfig,
    slots: usize,
    max_len: usize,
    paged: bool,
    kv_dtype: KvDtype,
) -> Result<(usize, usize), String> {
    let g = if paged { tenyak_cuda::VmmRange::granularity() } else { 1 };
    let plan = plan_state_with_granularity(mtp_cfg, slots, max_len, paged, g, kv_dtype)?;
    Ok((plan.committed(), plan.kv_bytes()))
}

impl DsparkDrafter {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        store: Arc<ModelStore>,
        text_cfg: &Inkling2TextConfig,
        mtp_cfg: &Inkling2MtpConfig,
        slots: usize,
        max_len: usize,
        max_tokens: usize,
        paged: bool,
        kv_dtype: KvDtype,
        stream: &Stream,
    ) -> Result<Self, String> {
        let lt = Rc::new(Lt::new(32).ok_or("dspark: cuBLASLt init failed")?);
        Self::load_with_lt(
            store, text_cfg, mtp_cfg, slots, max_len, max_tokens, paged, kv_dtype, stream, lt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_lt(
        store: Arc<ModelStore>,
        text_cfg: &Inkling2TextConfig,
        mtp_cfg: &Inkling2MtpConfig,
        slots: usize,
        max_len: usize,
        max_tokens: usize,
        paged: bool,
        kv_dtype: KvDtype,
        stream: &Stream,
        lt: Rc<Lt>,
    ) -> Result<Self, String> {
        let mut scope = tenyak_cuda::memledger::scope("dspark weights");
        if mtp_cfg.hidden_size != text_cfg.hidden_size {
            return Err(format!(
                "dspark: mtp hidden_size {} != text hidden_size {}",
                mtp_cfg.hidden_size, text_cfg.hidden_size
            ));
        }
        if !mtp_cfg.hidden_size.is_multiple_of(8) {
            return Err(format!(
                "dspark: hidden_size {} must be divisible by 8",
                mtp_cfg.hidden_size
            ));
        }
        if !mtp_cfg.local_layer_ids.is_empty() && mtp_cfg.sliding_window_size == 0 {
            return Err(
                "dspark: sliding_window_size must be > 0 when local_layer_ids is non-empty".into(),
            );
        }
        if mtp_cfg.q_bias || mtp_cfg.o_bias {
            return Err("dspark: q_bias / o_bias are not supported".into());
        }
        if mtp_cfg.block_size < 2 {
            return Err(format!(
                "dspark: block_size {} must be >= 2",
                mtp_cfg.block_size
            ));
        }
        if mtp_cfg.num_hidden_layers == 0 || mtp_cfg.markov_rank == 0 {
            return Err("dspark: num_hidden_layers and markov_rank must be > 0".into());
        }
        if mtp_cfg.num_key_value_heads == 0
            || !mtp_cfg
                .num_attention_heads
                .is_multiple_of(mtp_cfg.num_key_value_heads)
        {
            return Err(
                "dspark: num_attention_heads must be divisible by num_key_value_heads".into(),
            );
        }
        if mtp_cfg.head_dim != 64 && mtp_cfg.head_dim != 128 {
            return Err(format!(
                "dspark: unsupported head_dim {} (expected 64 or 128)",
                mtp_cfg.head_dim
            ));
        }
        if mtp_cfg.target_layer_ids.len() < 2 {
            return Err("dspark: target_layer_ids must have >= 2 entries".into());
        }

        let h = mtp_cfg.hidden_size;
        let nl = mtp_cfg.num_hidden_layers;
        let nq = mtp_cfg.num_attention_heads;
        let nkv = mtp_cfg.num_key_value_heads;
        let hd = mtp_cfg.head_dim;
        let inter = mtp_cfg.intermediate_size;
        let rank = mtp_cfg.markov_rank;
        let ntaps = mtp_cfg.target_layer_ids.len();
        let block_size = mtp_cfg.block_size;
        let gamma = block_size - 1;
        let vocab_padded = text_cfg.vocab_size;
        let vocab_unpadded = text_cfg.unpadded_vocab_size();
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let qkv_dim = q_dim + 2 * kv_dim;

        let embed = tenyak_model::WeightMatrix::bf16(req_mtp_tensor(
            &store,
            "model.llm.embed.weight",
            &[vocab_padded, h],
        )?);
        let embed_norm = req_mtp_tensor(&store, "model.llm.embed_norm.weight", &[h])?;
        let unembed = tenyak_model::WeightMatrix::bf16(req_mtp_tensor(
            &store,
            "model.llm.unembed.weight",
            &[vocab_padded, h],
        )?);

        // fuse_weight -> alpha = softmax(fuse_weight.float(), dim=-1) rounded to BF16 -> FP32
        let fuse_id = req_mtp_tensor(&store, "mtp.fuse_weight", &[nl + 1, ntaps])?;
        // (from the resident copy: the mmap's pages may have been evicted; #54)
        let fuse_raw = crate::weights::resident_bytes(&store, fuse_id, "mtp.fuse_weight")?;
        let mut alpha_host = Vec::with_capacity((nl + 1) * ntaps);
        for row in 0..=nl {
            let mut vals = Vec::with_capacity(ntaps);
            let mut max_v = f32::NEG_INFINITY;
            for t in 0..ntaps {
                let off = (row * ntaps + t) * 2;
                let bits = u16::from_le_bytes([fuse_raw[off], fuse_raw[off + 1]]);
                let v = bf16_to_f32(bits);
                max_v = max_v.max(v);
                vals.push(v);
            }
            let exps: Vec<f32> = vals.into_iter().map(|v| (v - max_v).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for e in exps {
                alpha_host.push(bf16_to_f32(f32_to_bf16(e / sum)));
            }
        }
        let alpha_table = BufTable::from_rows("dspark alpha", [BufRow::device("alpha_f32", (alpha_host.len() * 4).max(16))]);
        let mut alpha_cur = alpha_table.cursor().map_err(|e| e.to_string())?;
        let alpha_f32 = dbuf(alpha_cur.next_device("alpha_f32", None).map_err(|e| e.to_string())?, "alpha_f32")?;
        alpha_cur.finish().map_err(|e| e.to_string())?;
        alpha_f32
            .copy_from_host(&alpha_host)
            .map_err(|e| format!("dspark alpha upload: {e}"))?;

        let mask_embed_id = req_mtp_tensor(&store, "mtp.mask_embed", &[h])?;
        let norm_id = req_mtp_tensor(&store, "mtp.norm.weight", &[h])?;
        let mask_embed = store.device_ptr(mask_embed_id)? as *const c_void;
        let norm = store.device_ptr(norm_id)? as *const c_void;

        let mut layers = Vec::with_capacity(nl);
        let mut num_swa = 0usize;
        let mut num_full = 0usize;
        for l in 0..nl {
            let is_swa = mtp_cfg.local_layer_ids.contains(&l);
            let cache_target = if is_swa {
                let idx = num_swa;
                num_swa += 1;
                (true, idx)
            } else {
                let idx = num_full;
                num_full += 1;
                (false, idx)
            };

            let p = |s: &str| format!("mtp.layers.{l}.{s}");
            let dflare_id = req_mtp_tensor(&store, &p("dflare_norm.weight"), &[h])?;
            let in_ln_id = req_mtp_tensor(&store, &p("input_layernorm.weight"), &[h])?;
            let post_ln_id = req_mtp_tensor(&store, &p("post_attention_layernorm.weight"), &[h])?;
            let q_id = req_mtp_tensor(&store, &p("self_attn.q_proj.weight"), &[q_dim, h])?;
            let k_id = req_mtp_tensor(&store, &p("self_attn.k_proj.weight"), &[kv_dim, h])?;
            let v_id = req_mtp_tensor(&store, &p("self_attn.v_proj.weight"), &[kv_dim, h])?;
            let o_id = req_mtp_tensor(&store, &p("self_attn.o_proj.weight"), &[h, q_dim])?;
            let k_ctx_id = req_mtp_tensor(&store, &p("self_attn.k_proj_ctx.weight"), &[kv_dim, h])?;
            let v_ctx_id = req_mtp_tensor(&store, &p("self_attn.v_proj_ctx.weight"), &[kv_dim, h])?;
            let q_norm_id = req_mtp_tensor(&store, &p("self_attn.q_norm.weight"), &[hd])?;
            let k_norm_id = req_mtp_tensor(&store, &p("self_attn.k_norm.weight"), &[hd])?;
            let k_norm_ctx_id = req_mtp_tensor(&store, &p("self_attn.k_norm_ctx.weight"), &[hd])?;
            let gate_id = req_mtp_tensor(&store, &p("mlp.gate_proj.weight"), &[inter, h])?;
            let up_id = req_mtp_tensor(&store, &p("mlp.up_proj.weight"), &[inter, h])?;
            let down_id = req_mtp_tensor(&store, &p("mlp.down_proj.weight"), &[h, inter])?;

            // This layer's fused copies, in the order they are allocated: every
            // row's bytes come from the checkpoint's own tensor lengths and the
            // caller's 16-byte minimum.
            let mut lrows = BufTable::new("dspark layer weights");
            lrows.push(crate::weights::concat_row(&store, &[q_id, k_id, v_id], 16, "qkv_proj"));
            lrows.push(crate::weights::concat_row(&store, &[k_ctx_id, v_ctx_id], 16, "kv_proj_ctx"));
            lrows.push(crate::weights::concat_row(&store, &[gate_id, up_id], 16, "gate_up_proj"));
            let mut lcur = lrows.cursor().map_err(|e| e.to_string())?;

            // Fuse [q_proj; k_proj; v_proj] into one contiguous weight for single-GEMM QKV.
            // (packed on the device from the resident weights, not from the
            // mmap, whose pages a holder or the warmer has evicted; #54)
            let qkv_bytes = lcur.next_device("qkv_proj", None).map_err(|e| e.to_string())?;
            let qkv_proj = crate::weights::concat_resident_row(&store, &[q_id, k_id, v_id], qkv_bytes, "dspark qkv_proj")?;

            // Fuse [k_proj_ctx; v_proj_ctx] into one contiguous weight for single-GEMM context KV.
            let kvc_bytes = lcur.next_device("kv_proj_ctx", None).map_err(|e| e.to_string())?;
            let kv_proj_ctx = crate::weights::concat_resident_row(
                &store,
                &[k_ctx_id, v_ctx_id],
                kvc_bytes,
                "dspark kv_proj_ctx",
            )?;

            // Fuse [gate_proj; up_proj] into one contiguous weight for single-GEMM MLP.
            let gu_bytes = lcur.next_device("gate_up_proj", None).map_err(|e| e.to_string())?;
            let gate_up_proj =
                crate::weights::concat_resident_row(&store, &[gate_id, up_id], gu_bytes, "dspark gate_up_proj")?;
            lcur.finish().map_err(|e| e.to_string())?;

            layers.push(DsparkLayerWeights {
                dflare_norm: store.device_ptr(dflare_id)? as *const c_void,
                input_layernorm: store.device_ptr(in_ln_id)? as *const c_void,
                post_attention_layernorm: store.device_ptr(post_ln_id)? as *const c_void,
                qkv_proj,
                o_proj: store.device_ptr(o_id)? as *const c_void,
                kv_proj_ctx,
                q_norm: store.device_ptr(q_norm_id)? as *const c_void,
                k_norm: store.device_ptr(k_norm_id)? as *const c_void,
                k_norm_ctx: store.device_ptr(k_norm_ctx_id)? as *const c_void,
                gate_up_proj,
                down_proj: store.device_ptr(down_id)? as *const c_void,
                cache_target,
            });
        }

        let markov_dflare_id = req_mtp_tensor(&store, "mtp.markov_head.dflare_norm.weight", &[h])?;
        let markov_w1_id = req_mtp_tensor(
            &store,
            "mtp.markov_head.markov_w1.weight",
            &[vocab_padded, rank],
        )?;
        let rnn_proj_w_id = req_mtp_tensor(
            &store,
            "mtp.markov_head.rnn_proj.weight",
            &[3 * rank, 2 * rank + 2 * h],
        )?;
        let rnn_proj_b_id = req_mtp_tensor(&store, "mtp.markov_head.rnn_proj.bias", &[3 * rank])?;
        let hidden_out_w_id =
            req_mtp_tensor(&store, "mtp.markov_head.hidden_out.weight", &[h, rank])?;
        let hidden_out_b_id = req_mtp_tensor(&store, "mtp.markov_head.hidden_out.bias", &[h])?;

        let unembed_ptr = store.device_ptr(unembed.data_id())? as *const c_void;
        let hidden_out_w_ptr = store.device_ptr(hidden_out_w_id)? as *const c_void;
        let hidden_out_b_ptr = store.device_ptr(hidden_out_b_id)? as *const c_void;

        let fold_table = BufTable::from_rows(
            "dspark fold",
            [
                BufRow::device("fold_w", (vocab_unpadded * rank * 2).max(16)),
                BufRow::device("fold_b", (vocab_unpadded * 2).max(16)),
            ],
        );
        let mut fold_cur = fold_table.cursor().map_err(|e| e.to_string())?;
        let fold_w = dbuf(fold_cur.next_device("fold_w", None).map_err(|e| e.to_string())?, "fold_w")?;
        let fold_b = dbuf(fold_cur.next_device("fold_b", None).map_err(|e| e.to_string())?, "fold_b")?;
        fold_cur.finish().map_err(|e| e.to_string())?;
        // The fold is ~118 G FP64 FMAs (1.3 s on GB10) and depends only on the
        // checkpoint: take it from the on-disk cache when it is there (#54).
        let (w_bytes, b_bytes) = (vocab_unpadded * rank * 2, vocab_unpadded * 2);
        let fold_key = crate::foldcache::key(
            &store,
            &[unembed.data_id(), hidden_out_w_id, hidden_out_b_id],
            vocab_unpadded,
            h,
            rank,
            stream,
        )
        .ok();
        let cached = fold_key.as_ref().is_some_and(|k| {
            crate::foldcache::load(k, fold_w.as_ptr(), w_bytes, fold_b.as_ptr(), b_bytes, stream)
        });
        if !cached {
            dk::dspark_fold_fp64(
                stream,
                unembed_ptr,
                hidden_out_w_ptr,
                hidden_out_b_ptr,
                fold_w.as_ptr(),
                fold_b.as_ptr(),
                vocab_unpadded,
                h,
                rank,
            )
            .map_err(|e| format!("dspark fold fp64: cuda {e}"))?;
            stream
                .sync()
                .map_err(|e| format!("dspark fold fp64 sync: cuda {e}"))?;
            if let Some(k) = &fold_key {
                crate::foldcache::store(k, fold_w.as_ptr(), w_bytes, fold_b.as_ptr(), b_bytes, stream);
            }
        }
        crate::profile::load_mark(if cached { "dspark: fold (from cache)" } else { "dspark: fold (computed)" });

        let w = DsparkWeights {
            alpha_f32,
            mask_embed,
            norm,
            layers,
            markov_dflare_norm: store.device_ptr(markov_dflare_id)? as *const c_void,
            markov_w1: store.device_ptr(markov_w1_id)? as *const c_void,
            rnn_proj_w: store.device_ptr(rnn_proj_w_id)? as *const c_void,
            rnn_proj_b: store.device_ptr(rnn_proj_b_id)? as *const c_void,
            fold_w,
            fold_b,
            embed,
            embed_norm,
            unembed,
            _store: store,
        };

        scope.set("dspark state");
        // every state buffer below comes from the pure state plan's table
        let state_plan = plan_state_with_granularity(
            mtp_cfg,
            slots,
            max_len,
            paged,
            if paged { tenyak_cuda::VmmRange::granularity() } else { 1 },
            kv_dtype,
        )?;
        let state_table = BufTable::from_rows("dspark state", state_plan.specs());
        let mut state_cur = state_table.cursor().map_err(|e| e.to_string())?;
        let full_kv = if num_full > 0 {
            Some(KvBank::from_dense_cursor(
                &mut state_cur,
                state_plan.kv_slice,
                num_full,
                slots,
                state_plan.max_len,
                state_plan.kv_row,
                paged,
                state_plan.kv_fmt,
            )?)
        } else {
            None
        };
        let ring_cap = mtp_cfg.sliding_window_size + SWA_RING_SLACK;
        let swa_slot_elems = num_swa * ring_cap * 2 * kv_dim;
        let swa_slot_bytes = swa_slot_elems * 2;
        let swa_ring = if num_swa > 0 {
            let b = dbuf(state_cur.next_device("swa_ring", None).map_err(|e| e.to_string())?, "swa_ring")?;
            b.zero()
                .map_err(|e| format!("dspark swa_ring zero: cuda {e}"))?;
            Some(b)
        } else {
            None
        };
        let f_rnn = dbuf(state_cur.next_device("f_rnn", None).map_err(|e| e.to_string())?, "f_rnn")?;
        state_cur.finish().map_err(|e| e.to_string())?;
        f_rnn
            .zero()
            .map_err(|e| format!("dspark f_rnn zero: cuda {e}"))?;
        let state = DsparkState {
            full_kv,
            swa_ring,
            f_rnn,
            slots,
            h,
            num_swa,
            ring_cap,
            swa_slot_elems,
            swa_slot_bytes,
        };
        let planned = plan_state_bytes(mtp_cfg, slots, max_len, paged, kv_dtype)?.0;
        if state.device_bytes() != planned {
            return Err(format!(
                "dspark state plan drifted: planned {planned} B, allocated {} B",
                state.device_bytes()
            ));
        }

        scope.set("dspark workspace");
        let cap_tokens = max_tokens.max(1);
        let max_batch = slots.max(1);
        let max_rows = max_batch * block_size;
        let (ingest_cap, ingest_seq_cap) = ingest_initial_caps(slots, max_tokens);
        let ingest_meta_bytes = ingest_buffer_bytes(ingest_cap, ingest_seq_cap);
        let (fv, fi) = dk::dspark_fold_scratch_bytes(max_batch);
        // the workspace's buffers, in the order they are allocated (every row
        // carries the 16-byte floor `dbuf` / `pbuf` apply)
        let wrows = dspark_workspace_rows(&DsparkWorkspaceSizes {
            cap_tokens,
            ntaps,
            h,
            kv_dim,
            ingest_meta_bytes,
            max_batch,
            max_rows,
            qkv_dim,
            q_dim,
            inter,
            block_size,
            nq,
            hd,
            gamma,
            vocab_unpadded,
            rank,
            fold_val: fv,
            fold_idx: fi,
        });
        let mut wcur = wrows.cursor().map_err(|e| e.to_string())?;
        let mut wbytes = |name: &'static str, pinned: bool| -> Result<usize, String> {
            if pinned {
                wcur.next_pinned(name, None)
            } else {
                wcur.next_device(name, None)
            }
            .map_err(|e| e.to_string())
        };
        let ws = DsparkWorkspace {
            taps: dbuf(wbytes("taps", false)?, "taps")?,
            ctx_mix: dbuf(wbytes("ctx_mix", false)?, "ctx_mix")?,
            ctx_kv: dbuf(wbytes("ctx_kv", false)?, "ctx_kv")?,
            ingest_cap,
            ingest_seq_cap,
            ingest_meta: dbuf(wbytes("ingest_meta", false)?, "ingest_meta")?,
            ingest_stage: pbuf(wbytes("ingest_stage", true)?, "ingest_stage")?,
            ingest_event: Event::new().map_err(|e| format!("dspark ingest_event: cuda {e}"))?,
            anchor_ids: dbuf(wbytes("anchor_ids", false)?, "anchor_ids")?,
            anchor_stage: pbuf(wbytes("anchor_stage", true)?, "anchor_stage")?,
            draft_event: Event::new().map_err(|e| format!("dspark draft_event: cuda {e}"))?,
            anchor_emb: dbuf(wbytes("anchor_emb", false)?, "anchor_emb")?,
            x: dbuf(wbytes("x", false)?, "x")?,
            n: dbuf(wbytes("n", false)?, "n")?,
            n2: dbuf(wbytes("n2", false)?, "n2")?,
            qkv: dbuf(wbytes("qkv", false)?, "qkv")?,
            att: dbuf(wbytes("att", false)?, "att")?,
            gu: dbuf(wbytes("gu", false)?, "gu")?,
            act: dbuf(wbytes("act", false)?, "act")?,
            ml: dbuf(wbytes("ml", false)?, "ml")?,
            acc: dbuf(wbytes("acc", false)?, "acc")?,
            draft_hidden: dbuf(wbytes("draft_hidden", false)?, "draft_hidden")?,
            base_logits: dbuf(wbytes("base_logits", false)?, "base_logits")?,
            step_logits_f32: None,
            f_rnn_batch: dbuf(wbytes("f_rnn_batch", false)?, "f_rnn_batch")?,
            rnn_state_a: dbuf(wbytes("rnn_state_a", false)?, "rnn_state_a")?,
            rnn_state_b: dbuf(wbytes("rnn_state_b", false)?, "rnn_state_b")?,
            latent: dbuf(wbytes("latent", false)?, "latent")?,
            rnn_in: dbuf(wbytes("rnn_in", false)?, "rnn_in")?,
            rnn_proj_out: dbuf(wbytes("rnn_proj_out", false)?, "rnn_proj_out")?,
            prev_tok: dbuf(wbytes("prev_tok", false)?, "prev_tok")?,
            out_toks: dbuf(wbytes("out_toks", false)?, "out_toks")?,
            out_probs: dbuf(wbytes("out_probs", false)?, "out_probs")?,
            out_tok_stage: pbuf(wbytes("out_tok_stage", true)?, "out_tok_stage")?,
            out_prob_stage: pbuf(wbytes("out_prob_stage", true)?, "out_prob_stage")?,
            fold_val: dbuf(wbytes("fold_val", false)?, "fold_val")?,
            fold_idx: dbuf(wbytes("fold_idx", false)?, "fold_idx")?,
        };
        wcur.finish().map_err(|e| e.to_string())?;

        Ok(Self {
            w,
            state,
            ws,
            lt,
            target_layer_ids: mtp_cfg.target_layer_ids.clone(),
            block_size,
            gamma,
            h,
            nq,
            nkv,
            hd,
            inter,
            rank,
            ntaps,
            vocab_padded,
            vocab_unpadded,
            draft_vocab_limit: DEFAULT_DRAFT_VOCAB_LIMIT,
            kv_fmt: state_plan.kv_fmt,
            window: mtp_cfg.sliding_window_size,
            eps: mtp_cfg.rms_norm_eps,
            theta: mtp_cfg.rope_theta as f32,
            softcap: text_cfg.final_logit_softcapping,
            slots,
            max_tokens: cap_tokens,
        })
    }

    pub fn target_layer_ids(&self) -> &[usize] {
        &self.target_layer_ids
    }

    pub fn tap_index(&self, visit_idx: usize) -> Option<usize> {
        self.target_layer_ids.iter().position(|&id| id == visit_idx)
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn gamma(&self) -> usize {
        self.gamma
    }

    pub fn tap_buf(&self) -> *mut c_void {
        self.ws.taps.as_ptr()
    }

    pub fn capture_tap(
        &self,
        stream: &Stream,
        src_bf16: *const c_void,
        rows: usize,
        tap_idx: usize,
    ) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        if rows > self.max_tokens {
            return Err(format!(
                "dspark capture_tap: rows={rows} exceeds max_tokens={}",
                self.max_tokens
            ));
        }
        if tap_idx >= self.ntaps {
            return Err(format!(
                "dspark capture_tap: tap_idx={tap_idx} >= ntaps={}",
                self.ntaps
            ));
        }
        dk::tap_copy(
            stream,
            src_bf16,
            self.ws.taps.as_ptr(),
            rows,
            self.h,
            self.ntaps,
            tap_idx,
        )
        .map_err(|e| format!("dspark tap_copy: cuda {e}"))
    }

    /// Ingest `rows` tapped rows into every draft layer's context KV cache and
    /// update `f_rnn[slot]` from each sequence's last committed row.
    ///
    /// `last_row_per_seq` holds `(slot, row_idx)` pairs.
    pub fn ingest_taps(
        &mut self,
        stream: &Stream,
        rows: usize,
        pos_dev: *const i32,
        slot_dev: *const i32,
        last_row_per_seq: &[(usize, usize)],
    ) -> Result<(), String> {
        self.ingest_taps_range(stream, 0, rows, pos_dev, slot_dev, last_row_per_seq)
    }

    /// Ingest `rows` tapped rows starting at `row_off` in `self.tap_buf()`
    /// into every draft layer's context KV cache and update `f_rnn[slot]` from
    /// each sequence's last committed row (`abs_row_in_tap_buf` in `row_off..row_off + rows`).
    pub fn ingest_taps_range(
        &mut self,
        stream: &Stream,
        row_off: usize,
        rows: usize,
        pos_dev: *const i32,
        slot_dev: *const i32,
        last_row_per_seq: &[(usize, usize)],
    ) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        if row_off + rows > self.max_tokens {
            return Err(format!(
                "dspark ingest_taps_range: {}..{} exceeds max_tokens={}",
                row_off,
                row_off + rows,
                self.max_tokens
            ));
        }
        for &(slot, row_idx) in last_row_per_seq {
            if slot >= self.slots {
                return Err(format!(
                    "dspark ingest: slot {slot} out of range {}",
                    self.slots
                ));
            }
            if row_idx < row_off || row_idx >= row_off + rows {
                return Err(format!(
                    "dspark ingest: row_idx {row_idx} out of range {row_off}..{}",
                    row_off + rows
                ));
            }
        }

        let taps_ptr = unsafe {
            (self.ws.taps.as_ptr() as *const u8).add(row_off * self.ntaps * self.h * 2)
                as *const c_void
        };
        let mut frnn_row_dev = std::ptr::null();
        let mut frnn_slot_dev = std::ptr::null();
        let mut single_frnn = None;
        if last_row_per_seq.len() == 1 {
            single_frnn = Some(last_row_per_seq[0]);
        } else if last_row_per_seq.len() > 1 {
            let n_seq = last_row_per_seq.len();
            self.ensure_ingest_cap(0, n_seq)?;
            self.ws
                .ingest_event
                .sync()
                .map_err(|c| format!("dspark ingest event_sync: cuda {c}"))?;
            let staged = unsafe { self.ws.ingest_stage.host_slice_mut::<i32>(2 * n_seq) };
            for (j, &(slot, row_idx)) in last_row_per_seq.iter().enumerate() {
                staged[j] = (row_idx - row_off) as i32;
                staged[n_seq + j] = slot as i32;
            }
            memcpy_async(
                self.ws.ingest_meta.as_ptr(),
                self.ws.ingest_stage.host_ptr(),
                2 * n_seq * 4,
                MEMCPY_HOST_TO_DEVICE,
                stream,
            )
            .map_err(|c| format!("dspark ingest meta_h2d: cuda {c}"))?;
            let meta_base = self.ws.ingest_meta.as_ptr() as *const i32;
            frnn_row_dev = meta_base;
            frnn_slot_dev = unsafe { meta_base.add(n_seq) };
        }

        self.ingest_layers_and_frnn(
            stream,
            taps_ptr,
            rows,
            std::ptr::null(),
            pos_dev,
            slot_dev,
            last_row_per_seq.len(),
            frnn_row_dev,
            frnn_slot_dev,
            single_frnn,
        )?;
        self.ws
            .ingest_event
            .record(stream)
            .map_err(|c| format!("dspark ingest event_rec: cuda {c}"))?;
        Ok(())
    }

    /// Pack and ingest multiple non-contiguous committed tap segments
    /// `(slot, pos0, tap_row_off, count)` in a single pass across all draft layers
    /// plus a single batched `f_rnn` update.
    pub fn ingest_taps_packed(
        &mut self,
        stream: &Stream,
        items: &[(usize, usize, usize, usize)],
    ) -> Result<(), String> {
        let total_rows: usize = items.iter().map(|&(_, _, _, count)| count).sum();
        if total_rows == 0 {
            return Ok(());
        }
        if total_rows > self.max_tokens {
            return Err(format!(
                "dspark ingest_taps_packed: total_rows={total_rows} exceeds max_tokens={}",
                self.max_tokens
            ));
        }
        for &(slot, _, tap_row_off, count) in items {
            if slot >= self.slots {
                return Err(format!(
                    "dspark ingest_taps_packed: slot {slot} out of range {}",
                    self.slots
                ));
            }
            if count == 0 {
                return Err("dspark ingest_taps_packed: count must be > 0".into());
            }
            if tap_row_off + count > self.max_tokens {
                return Err(format!(
                    "dspark ingest_taps_packed: {}..{} exceeds max_tokens={}",
                    tap_row_off,
                    tap_row_off + count,
                    self.max_tokens
                ));
            }
        }

        let n_seq = items.len();
        self.ensure_ingest_cap(total_rows, n_seq)?;
        self.ws
            .ingest_event
            .sync()
            .map_err(|c| format!("dspark ingest event_sync: cuda {c}"))?;
        let total_ints = 3 * total_rows + 2 * n_seq;
        let staged = unsafe { self.ws.ingest_stage.host_slice_mut::<i32>(total_ints) };
        let (pos_slice, rest) = staged.split_at_mut(total_rows);
        let (slot_slice, rest) = rest.split_at_mut(total_rows);
        let (row_slice, rest) = rest.split_at_mut(total_rows);
        let (frnn_row_slice, frnn_slot_slice) = rest.split_at_mut(n_seq);

        let mut cursor = 0usize;
        for (j, &(slot, pos0, tap_row_off, count)) in items.iter().enumerate() {
            for r in 0..count {
                pos_slice[cursor] = (pos0 + r) as i32;
                slot_slice[cursor] = slot as i32;
                row_slice[cursor] = (tap_row_off + r) as i32;
                cursor += 1;
            }
            frnn_row_slice[j] = (tap_row_off + count - 1) as i32;
            frnn_slot_slice[j] = slot as i32;
        }

        memcpy_async(
            self.ws.ingest_meta.as_ptr(),
            self.ws.ingest_stage.host_ptr(),
            total_ints * 4,
            MEMCPY_HOST_TO_DEVICE,
            stream,
        )
        .map_err(|c| format!("dspark ingest meta_h2d: cuda {c}"))?;

        let meta_base = self.ws.ingest_meta.as_ptr() as *const i32;
        let pos_dev = meta_base;
        let slot_dev = unsafe { meta_base.add(total_rows) };
        let row_idx_dev = unsafe { meta_base.add(2 * total_rows) };
        let frnn_row_dev = unsafe { meta_base.add(3 * total_rows) };
        let frnn_slot_dev = unsafe { meta_base.add(3 * total_rows + n_seq) };

        self.ingest_layers_and_frnn(
            stream,
            self.ws.taps.as_ptr() as *const c_void,
            total_rows,
            row_idx_dev,
            pos_dev,
            slot_dev,
            n_seq,
            frnn_row_dev,
            frnn_slot_dev,
            None,
        )?;
        self.ws
            .ingest_event
            .record(stream)
            .map_err(|c| format!("dspark ingest event_rec: cuda {c}"))?;
        Ok(())
    }

    fn ensure_ingest_cap(&mut self, rows: usize, n_seq: usize) -> Result<(), String> {
        if rows <= self.ws.ingest_cap && n_seq <= self.ws.ingest_seq_cap {
            return Ok(());
        }
        self.ws
            .ingest_event
            .sync()
            .map_err(|c| format!("dspark ingest resize sync: cuda {c}"))?;
        let new_rows = rows.max(self.ws.ingest_cap);
        let new_seqs = n_seq.max(self.ws.ingest_seq_cap);
        let bytes = (3 * new_rows + 2 * new_seqs) * 4;
        // the growth's two buffers, in allocation order; each field is replaced
        // as its row is consumed, exactly as before
        let table = ingest_cap_specs(bytes);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        self.ws.ingest_meta = cur.alloc_device("ingest_meta", None).map_err(|e| match e {
            BufAllocError::Cuda { row, code } => {
                format!("dspark ingest_meta: cuda {code} ({} bytes)", row.spec.bytes)
            }
            other => other.to_string(),
        })?;
        self.ws.ingest_stage = cur.alloc_pinned("ingest_stage", None).map_err(|e| match e {
            BufAllocError::Cuda { row, code } => {
                format!("dspark ingest_stage: cuda {code} ({} bytes)", row.spec.bytes)
            }
            other => other.to_string(),
        })?;
        cur.finish().map_err(|e| e.to_string())?;
        let observed = [
            observe_device("ingest_meta", None, &self.ws.ingest_meta, None),
            observe(
                "ingest_stage",
                None,
                BufBacking::Pinned,
                self.ws.ingest_stage.bytes(),
                self.ws.ingest_stage.host_ptr() as *mut c_void,
                true,
                None,
            ),
        ];
        check_drift("dspark ingest", table.rows(), &observed).map_err(|e| e.to_string())?;
        self.ws.ingest_cap = new_rows;
        self.ws.ingest_seq_cap = new_seqs;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ingest_layers_and_frnn(
        &self,
        stream: &Stream,
        taps_ptr: *const c_void,
        rows: usize,
        row_idx_dev: *const c_int,
        pos_dev: *const i32,
        slot_dev: *const i32,
        frnn_n: usize,
        frnn_row_dev: *const c_int,
        frnn_slot_dev: *const c_int,
        single_frnn: Option<(usize, usize)>,
    ) -> Result<(), String> {
        let kv_dim = self.nkv * self.hd;
        let e = |w: &'static str| move |c| format!("dspark ingest {w}: cuda {c}");

        for (l, layer) in self.w.layers.iter().enumerate() {
            let alpha_ptr =
                unsafe { (self.w.alpha_f32.as_ptr() as *const f32).add(l * self.ntaps) };
            dk::dspark_mix_rmsnorm_indexed(
                stream,
                taps_ptr,
                alpha_ptr,
                layer.dflare_norm,
                self.ws.ctx_mix.as_ptr(),
                rows,
                self.ntaps,
                self.h,
                self.eps,
                row_idx_dev,
                std::ptr::null(),
            )
            .map_err(e("mix_rmsnorm"))?;
            self.lt
                .gemm_bf16_raw(
                    stream,
                    self.ws.ctx_mix.as_ptr(),
                    layer.kv_proj_ctx.as_ptr(),
                    self.ws.ctx_kv.as_ptr(),
                    rows,
                    2 * kv_dim,
                    self.h,
                )
                .map_err(e("kv_proj_ctx"))?;

            match layer.cache_target {
                (true, swa_idx) => {
                    let ring = self
                        .state
                        .swa_ring
                        .as_ref()
                        .ok_or("dspark: swa_ring missing")?;
                    let cache_k = unsafe {
                        (ring.as_ptr() as *mut u8)
                            .add(swa_idx * self.state.ring_cap * 2 * kv_dim * 2)
                            as *mut c_void
                    };
                    dk::ctx_write_ex(
                        stream,
                        self.ws.ctx_kv.as_ptr(),
                        std::ptr::null(),
                        rows,
                        layer.k_norm_ctx,
                        pos_dev,
                        slot_dev,
                        cache_k,
                        std::ptr::null_mut(),
                        true,
                        self.state.swa_slot_elems,
                        0,
                        self.state.ring_cap,
                        self.nkv,
                        self.hd,
                        2 * kv_dim,
                        self.theta,
                        self.eps,
                    )
                    .map_err(e("ctx_write_swa"))?;
                }
                (false, full_idx) => {
                    let bank = self
                        .state
                        .full_kv
                        .as_ref()
                        .ok_or("dspark: full_kv missing")?;
                    let write = if self.kv_fmt == KvDtype::Fp8 {
                        dk::ctx_write_kvq(
                            stream,
                            self.ws.ctx_kv.as_ptr(),
                            rows,
                            layer.k_norm_ctx,
                            pos_dev,
                            slot_dev,
                            bank.kv_k_layer(full_idx),
                            bank.kv_v_layer(full_idx),
                            bank.kv_slot_bytes(),
                            self.nkv,
                            self.hd,
                            self.theta,
                            self.eps,
                        )
                    } else {
                        let slot_stride = bank.kv_slot_bytes() / 2;
                        dk::ctx_write_ex(
                            stream,
                            self.ws.ctx_kv.as_ptr(),
                            std::ptr::null(),
                            rows,
                            layer.k_norm_ctx,
                            pos_dev,
                            slot_dev,
                            bank.kv_k_layer(full_idx),
                            bank.kv_v_layer(full_idx),
                            false,
                            slot_stride,
                            slot_stride,
                            0,
                            self.nkv,
                            self.hd,
                            2 * kv_dim,
                            self.theta,
                            self.eps,
                        )
                    };
                    write.map_err(e("ctx_write_full"))?;
                }
            }
        }

        let nl = self.w.layers.len();
        let alpha_rnn = unsafe { (self.w.alpha_f32.as_ptr() as *const f32).add(nl * self.ntaps) };
        if let Some((slot, row_idx)) = single_frnn {
            let taps_row = unsafe {
                (self.ws.taps.as_ptr() as *const u8).add(row_idx * self.ntaps * self.h * 2)
                    as *const c_void
            };
            let f_slot = unsafe {
                (self.state.f_rnn.as_ptr() as *mut u8).add(slot * self.h * 2) as *mut c_void
            };
            dk::dspark_mix_rmsnorm(
                stream,
                taps_row,
                alpha_rnn,
                self.w.markov_dflare_norm,
                f_slot,
                1,
                self.ntaps,
                self.h,
                self.eps,
            )
            .map_err(e("f_rnn"))?;
        } else if frnn_n > 0 {
            dk::dspark_mix_rmsnorm_indexed(
                stream,
                taps_ptr,
                alpha_rnn,
                self.w.markov_dflare_norm,
                self.state.f_rnn.as_ptr(),
                frnn_n,
                self.ntaps,
                self.h,
                self.eps,
                frnn_row_dev,
                frnn_slot_dev,
            )
            .map_err(e("f_rnn_batch"))?;
        }
        Ok(())
    }

    pub fn draft(
        &mut self,
        stream: &Stream,
        slot: usize,
        anchor_token: u32,
        anchor_pos: usize,
        k: usize,
    ) -> Result<Vec<u32>, String> {
        let (mut toks, _, _) = self.draft_batch_inner(
            stream,
            &[(slot, anchor_token, anchor_pos)],
            k,
            self.vocab_unpadded,
            false,
            false,
        )?;
        Ok(toks.pop().unwrap_or_default())
    }

    pub fn draft_with_conf(
        &mut self,
        stream: &Stream,
        slot: usize,
        anchor_token: u32,
        anchor_pos: usize,
        k: usize,
        draft_cols: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let (mut toks, probs, _) = self.draft_batch_inner(
            stream,
            &[(slot, anchor_token, anchor_pos)],
            k,
            draft_cols,
            false,
            true,
        )?;
        Ok((
            toks.pop().unwrap_or_default(),
            probs.and_then(|mut p| p.pop()).unwrap_or_default(),
        ))
    }

    pub fn draft_with_logits(
        &mut self,
        stream: &Stream,
        slot: usize,
        anchor_token: u32,
        anchor_pos: usize,
        k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let (mut toks, _, logits) = self.draft_batch_inner(
            stream,
            &[(slot, anchor_token, anchor_pos)],
            k,
            self.vocab_unpadded,
            true,
            false,
        )?;
        Ok((toks.pop().unwrap_or_default(), logits.unwrap_or_default()))
    }

    pub fn draft_batch(
        &mut self,
        stream: &Stream,
        reqs: &[(usize, u32, usize)],
        k: usize,
    ) -> Result<Vec<Vec<u32>>, String> {
        let (toks, _, _) =
            self.draft_batch_inner(stream, reqs, k, self.vocab_unpadded, false, false)?;
        Ok(toks)
    }

    pub fn draft_batch_with_conf(
        &mut self,
        stream: &Stream,
        reqs: &[(usize, u32, usize)],
        k: usize,
        draft_cols: usize,
    ) -> Result<Vec<(Vec<u32>, Vec<f32>)>, String> {
        let (toks, probs, _) = self.draft_batch_inner(stream, reqs, k, draft_cols, false, true)?;
        let probs = probs.unwrap_or_else(|| vec![Vec::new(); toks.len()]);
        Ok(toks.into_iter().zip(probs).collect())
    }

    fn draft_batch_inner(
        &mut self,
        stream: &Stream,
        reqs: &[(usize, u32, usize)],
        k: usize,
        draft_cols: usize,
        return_logits: bool,
        return_probs: bool,
    ) -> Result<(Vec<Vec<u32>>, Option<Vec<Vec<f32>>>, Option<Vec<f32>>), String> {
        let bs = reqs.len();
        if bs == 0 {
            return Ok((
                Vec::new(),
                return_probs.then(Vec::new),
                return_logits.then(Vec::new),
            ));
        }
        if k == 0 {
            return Ok((
                vec![Vec::new(); bs],
                return_probs.then(|| vec![Vec::new(); bs]),
                return_logits.then(Vec::new),
            ));
        }
        if k > self.gamma {
            return Err(format!("dspark draft: k={k} exceeds gamma={}", self.gamma));
        }
        if bs > self.slots.max(1) {
            return Err(format!(
                "dspark draft: batch {bs} exceeds slots {}",
                self.slots
            ));
        }
        if return_logits && bs != 1 {
            return Err("dspark draft_with_logits requires bs == 1".into());
        }
        for &(slot, tok, _) in reqs {
            if slot >= self.slots {
                return Err(format!(
                    "dspark draft: slot {slot} out of range {}",
                    self.slots
                ));
            }
            if (tok as usize) >= self.vocab_padded {
                return Err(format!(
                    "dspark draft: anchor_token {tok} >= vocab {}",
                    self.vocab_padded
                ));
            }
        }

        let b = self.block_size;
        let rows = bs * b;
        let q_dim = self.nq * self.hd;
        let kv_dim = self.nkv * self.hd;
        let qkv_dim = q_dim + 2 * kv_dim;
        let e = |w: &'static str| move |c| format!("dspark draft {w}: cuda {c}");

        self.ws.draft_event.sync().map_err(e("draft_event_sync"))?;
        let staged_anchors = unsafe { self.ws.anchor_stage.host_slice_mut::<i32>(bs) };
        for (j, &(_, tok, _)) in reqs.iter().enumerate() {
            staged_anchors[j] = tok as i32;
        }
        memcpy_async(
            self.ws.anchor_ids.as_ptr(),
            self.ws.anchor_stage.host_ptr(),
            bs * 4,
            MEMCPY_HOST_TO_DEVICE,
            stream,
        )
        .map_err(e("anchor_ids"))?;
        self.ws
            .draft_event
            .record(stream)
            .map_err(e("draft_event_rec"))?;

        let embed_ptr = self.w._store.device_ptr(self.w.embed.data_id())? as *const c_void;
        let embed_norm_ptr = self.w._store.device_ptr(self.w.embed_norm)? as *const c_void;
        let unembed_ptr = self.w._store.device_ptr(self.w.unembed.data_id())? as *const c_void;

        ops::gather_rows(
            stream,
            embed_ptr,
            self.ws.anchor_ids.as_ptr() as *const c_void,
            self.ws.anchor_emb.as_ptr(),
            bs,
            self.h,
        )
        .map_err(e("gather_anchor"))?;

        dk::dspark_build_block_embeds(
            stream,
            self.ws.anchor_emb.as_ptr(),
            embed_norm_ptr,
            self.w.mask_embed,
            self.ws.x.as_ptr(),
            bs,
            b,
            self.h,
            self.eps,
        )
        .map_err(e("build_block_embeds"))?;

        for layer in &self.w.layers {
            self.draft_layer(stream, layer, reqs, rows, b, q_dim, kv_dim, qkv_dim)?;
        }

        let (draft_hidden_ptr, prefix_cols, tail_start, tail_len, base_tail_ptr, f_rnn_batch_ptr) = self.draft_tail_inputs(stream, reqs, rows, bs, k, b, return_logits, draft_cols, unembed_ptr)?;
        if return_logits && self.ws.step_logits_f32.is_none() {
            let _scope = tenyak_cuda::memledger::scope("dspark step logits");
            // the lazily allocated per-step logits, as its own one-row request
            let table = BufTable::from_rows(
                "dspark step logits",
                [BufRow::device("step_logits_f32", (self.gamma * self.vocab_unpadded * 4).max(16))],
            );
            let mut cur = table.cursor().map_err(|e| e.to_string())?;
            let buf = dbuf(cur.next_device("step_logits_f32", None).map_err(|e| e.to_string())?, "step_logits_f32")?;
            cur.finish().map_err(|e| e.to_string())?;
            self.ws.step_logits_f32 = Some(buf);
        }

        let mut state_a_is_in = true;
        for s in 0..k {
            let (state_in_ptr, state_out_ptr) = if s == 0 {
                (std::ptr::null(), self.ws.rnn_state_a.as_ptr())
            } else if state_a_is_in {
                (
                    self.ws.rnn_state_a.as_ptr() as *const c_void,
                    self.ws.rnn_state_b.as_ptr(),
                )
            } else {
                (
                    self.ws.rnn_state_b.as_ptr() as *const c_void,
                    self.ws.rnn_state_a.as_ptr(),
                )
            };
            if s > 0 {
                state_a_is_in = !state_a_is_in;
            }

            self.draft_step(stream, s, state_in_ptr, state_out_ptr, draft_hidden_ptr, f_rnn_batch_ptr, base_tail_ptr, prefix_cols, tail_start, tail_len, bs, k, return_probs, return_logits)?;
        }

        self.draft_readback(stream, k, bs, return_probs, return_logits, prefix_cols)
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_layer(&self, stream: &Stream, layer: &DsparkLayerWeights, reqs: &[(usize, u32, usize)], rows: usize, b: usize, q_dim: usize, kv_dim: usize, qkv_dim: usize) -> Result<(), String> {
        let e = |w: &'static str| move |c| format!("dspark draft {w}: cuda {c}");
        ops::rmsnorm(
            stream,
            self.ws.x.as_ptr(),
            layer.input_layernorm,
            self.ws.n.as_ptr(),
            rows,
            self.h,
            self.eps,
            false,
        )
        .map_err(e("input_layernorm"))?;

        self.lt
            .gemm_bf16_raw(
                stream,
                self.ws.n.as_ptr(),
                layer.qkv_proj.as_ptr(),
                self.ws.qkv.as_ptr(),
                rows,
                qkv_dim,
                self.h,
            )
            .map_err(e("qkv_proj"))?;

        for (j, &(slot, _, anchor_pos)) in reqs.iter().enumerate() {
            let qkv_j = unsafe {
                (self.ws.qkv.as_ptr() as *mut u8).add(j * b * qkv_dim * 2) as *mut c_void
            };
            let att_j = unsafe {
                (self.ws.att.as_ptr() as *mut u8).add(j * b * q_dim * 2) as *mut c_void
            };
            dk::qk_norm_rope_ex(
                stream,
                qkv_j,
                b,
                qkv_dim,
                layer.q_norm,
                layer.k_norm,
                self.nq,
                self.nkv,
                self.hd,
                anchor_pos,
                self.theta,
                self.eps,
            )
            .map_err(e("qk_norm_rope"))?;

            match layer.cache_target {
                (true, swa_idx) => {
                    let ring = self
                        .state
                        .swa_ring
                        .as_ref()
                        .ok_or("dspark: swa_ring missing")?;
                    let layer_off = (slot * self.state.num_swa + swa_idx)
                        * self.state.ring_cap
                        * 2
                        * kv_dim
                        * 2;
                    let cache_k =
                        unsafe { (ring.as_ptr() as *const u8).add(layer_off) as *const c_void };
                    dk::attn_ex(
                        stream,
                        qkv_j as *const c_void,
                        qkv_dim,
                        cache_k,
                        std::ptr::null(),
                        true,
                        self.state.ring_cap,
                        anchor_pos,
                        b,
                        self.window,
                        false,
                        true,
                        self.nq,
                        self.nkv,
                        self.hd,
                        NSPLIT,
                        self.ws.ml.as_ptr(),
                        self.ws.acc.as_ptr(),
                        att_j,
                    )
                    .map_err(e("attn_swa"))?;
                }
                (false, full_idx) => {
                    let bank = self
                        .state
                        .full_kv
                        .as_ref()
                        .ok_or("dspark: full_kv missing")?;
                    let slot_off = slot * bank.kv_slot_bytes();
                    let cache_k = unsafe {
                        (bank.kv_k_layer(full_idx) as *const u8).add(slot_off) as *const c_void
                    };
                    let cache_v = unsafe {
                        (bank.kv_v_layer(full_idx) as *const u8).add(slot_off) as *const c_void
                    };
                    let attend = if self.kv_fmt == KvDtype::Fp8 {
                        dk::attn_kvq(
                            stream,
                            qkv_j as *const c_void,
                            qkv_dim,
                            cache_k,
                            cache_v,
                            bank.kv_row,
                            anchor_pos,
                            b,
                            self.nq,
                            self.nkv,
                            self.hd,
                            NSPLIT,
                            self.ws.ml.as_ptr(),
                            self.ws.acc.as_ptr(),
                            att_j,
                        )
                    } else {
                        dk::attn_ex(
                            stream,
                            qkv_j as *const c_void,
                            qkv_dim,
                            cache_k,
                            cache_v,
                            false,
                            0,
                            anchor_pos,
                            b,
                            0,
                            false,
                            false,
                            self.nq,
                            self.nkv,
                            self.hd,
                            NSPLIT,
                            self.ws.ml.as_ptr(),
                            self.ws.acc.as_ptr(),
                            att_j,
                        )
                    };
                    attend.map_err(e("attn_full"))?;
                }
            }
        }

        self.lt
            .gemm_bf16_raw(
                stream,
                self.ws.att.as_ptr(),
                layer.o_proj,
                self.ws.n2.as_ptr(),
                rows,
                self.h,
                q_dim,
            )
            .map_err(e("o_proj"))?;

        ops::add(
            stream,
            self.ws.x.as_ptr(),
            self.ws.n2.as_ptr(),
            self.ws.x.as_ptr(),
            rows * self.h,
        )
        .map_err(e("attn_res"))?;

        ops::rmsnorm(
            stream,
            self.ws.x.as_ptr(),
            layer.post_attention_layernorm,
            self.ws.n.as_ptr(),
            rows,
            self.h,
            self.eps,
            false,
        )
        .map_err(e("post_attn_ln"))?;

        self.lt
            .gemm_bf16_raw(
                stream,
                self.ws.n.as_ptr(),
                layer.gate_up_proj.as_ptr(),
                self.ws.gu.as_ptr(),
                rows,
                2 * self.inter,
                self.h,
            )
            .map_err(e("gate_up_proj"))?;
        dk::dspark_swiglu_concat(
            stream,
            self.ws.gu.as_ptr(),
            self.ws.act.as_ptr(),
            rows,
            self.inter,
        )
        .map_err(e("swiglu_concat"))?;
        self.lt
            .gemm_bf16_raw(
                stream,
                self.ws.act.as_ptr(),
                layer.down_proj,
                self.ws.n2.as_ptr(),
                rows,
                self.h,
                self.inter,
            )
            .map_err(e("down_proj"))?;
        ops::add(
            stream,
            self.ws.x.as_ptr(),
            self.ws.n2.as_ptr(),
            self.ws.x.as_ptr(),
            rows * self.h,
        )
        .map_err(e("mlp_res"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_tail_inputs(&self, stream: &Stream, reqs: &[(usize, u32, usize)], rows: usize, bs: usize, k: usize, b: usize, return_logits: bool, draft_cols: usize, unembed_ptr: *const c_void) -> Result<(*const c_void, usize, usize, usize, *mut c_void, *const c_void), String> {
        let e = |w: &'static str| move |c| format!("dspark draft {w}: cuda {c}");
        ops::rmsnorm(
            stream,
            self.ws.x.as_ptr(),
            self.w.norm,
            self.ws.n.as_ptr(),
            rows,
            self.h,
            self.eps,
            false,
        )
        .map_err(e("final_norm"))?;

        // Drop anchor row 0 of each sequence's block: draft_hidden [bs, k, h].
        let draft_hidden_ptr: *const c_void = if bs == 1 {
            unsafe { (self.ws.n.as_ptr() as *const u8).add(self.h * 2) as *const c_void }
        } else {
            for j in 0..bs {
                let src = unsafe {
                    (self.ws.n.as_ptr() as *const u8).add((j * b + 1) * self.h * 2) as *const c_void
                };
                let dst = unsafe {
                    (self.ws.draft_hidden.as_ptr() as *mut u8).add(j * k * self.h * 2)
                        as *mut c_void
                };
                memcpy_async(dst, src, k * self.h * 2, MEMCPY_DEVICE_TO_DEVICE, stream)
                    .map_err(e("copy_draft_hidden"))?;
            }
            self.ws.draft_hidden.as_ptr() as *const c_void
        };

        let (prefix_cols, tail_start, tail_len) = if return_logits {
            (self.vocab_unpadded, 0usize, 0usize)
        } else {
            let req_cols = self
                .draft_vocab_limit
                .unwrap_or(draft_cols)
                .clamp(1, self.vocab_unpadded);
            if req_cols >= self.vocab_unpadded {
                (self.vocab_unpadded, 0usize, 0usize)
            } else if self.vocab_unpadded > SPECIAL_FIRST && req_cols < SPECIAL_FIRST {
                (req_cols, SPECIAL_FIRST, self.vocab_unpadded - SPECIAL_FIRST)
            } else if self.vocab_unpadded > SPECIAL_FIRST {
                (req_cols, req_cols, self.vocab_unpadded - req_cols)
            } else {
                (req_cols, 0usize, 0usize)
            }
        };
        self.lt
            .gemm_bf16_raw(
                stream,
                draft_hidden_ptr,
                unembed_ptr,
                self.ws.base_logits.as_ptr(),
                bs * k,
                prefix_cols,
                self.h,
            )
            .map_err(e("base_logits"))?;
        let base_tail_ptr: *mut c_void = if tail_len > 0 {
            let unembed_tail_ptr =
                unsafe { (unembed_ptr as *const u8).add(tail_start * self.h * 2) as *const c_void };
            let tail_off = (bs * k * prefix_cols * 2).next_multiple_of(16);
            let dst =
                unsafe { (self.ws.base_logits.as_ptr() as *mut u8).add(tail_off) as *mut c_void };
            self.lt
                .gemm_bf16_raw(
                    stream,
                    draft_hidden_ptr,
                    unembed_tail_ptr,
                    dst,
                    bs * k,
                    tail_len,
                    self.h,
                )
                .map_err(e("base_logits_tail"))?;
            dst
        } else {
            std::ptr::null_mut()
        };

        let f_rnn_batch_ptr: *const c_void = if bs == 1 {
            let slot = reqs[0].0;
            unsafe {
                (self.state.f_rnn.as_ptr() as *const u8).add(slot * self.h * 2) as *const c_void
            }
        } else {
            for (j, &(slot, _, _)) in reqs.iter().enumerate() {
                let src = unsafe {
                    (self.state.f_rnn.as_ptr() as *const u8).add(slot * self.h * 2) as *const c_void
                };
                let dst = unsafe {
                    (self.ws.f_rnn_batch.as_ptr() as *mut u8).add(j * self.h * 2) as *mut c_void
                };
                memcpy_async(dst, src, self.h * 2, MEMCPY_DEVICE_TO_DEVICE, stream)
                    .map_err(e("copy_f_rnn"))?;
            }
            self.ws.f_rnn_batch.as_ptr() as *const c_void
        };

        Ok((draft_hidden_ptr, prefix_cols, tail_start, tail_len, base_tail_ptr, f_rnn_batch_ptr))
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_step(&self, stream: &Stream, s: usize, state_in_ptr: *const c_void, state_out_ptr: *mut c_void, draft_hidden_ptr: *const c_void, f_rnn_batch_ptr: *const c_void, base_tail_ptr: *const c_void, prefix_cols: usize, tail_start: usize, tail_len: usize, bs: usize, k: usize, return_probs: bool, return_logits: bool) -> Result<(), String> {
        let e = |w: &'static str| move |c| format!("dspark draft {w}: cuda {c}");
        let prev_tok_ptr = if s == 0 {
            self.ws.anchor_ids.as_ptr() as *const c_int
        } else {
            self.ws.prev_tok.as_ptr() as *const c_int
        };
        let hidden_s_ptr =
            unsafe { (draft_hidden_ptr as *const u8).add(s * self.h * 2) as *const c_void };
        dk::dspark_rnn_inputs(
            stream,
            state_in_ptr,
            prev_tok_ptr,
            self.w.markov_w1,
            hidden_s_ptr,
            f_rnn_batch_ptr,
            self.ws.rnn_in.as_ptr(),
            bs,
            self.rank,
            self.h,
            k * self.h,
        )
        .map_err(e("rnn_inputs"))?;

        self.lt
            .linear_bias(
                stream,
                self.ws.rnn_in.as_ptr(),
                self.w.rnn_proj_w,
                self.w.rnn_proj_b,
                self.ws.rnn_proj_out.as_ptr(),
                bs,
                3 * self.rank,
                2 * self.rank + 2 * self.h,
            )
            .map_err(e("rnn_proj"))?;

        dk::dspark_rnn_gates(
            stream,
            self.ws.rnn_proj_out.as_ptr(),
            state_in_ptr,
            state_out_ptr,
            self.ws.latent.as_ptr(),
            bs,
            self.rank,
        )
        .map_err(e("rnn_gates"))?;

        let base_s_ptr = unsafe {
            (self.ws.base_logits.as_ptr() as *const u8).add(s * prefix_cols * 2)
                as *const c_void
        };
        let base_tail_s_ptr = if tail_len > 0 {
            unsafe { (base_tail_ptr as *const u8).add(s * tail_len * 2) as *const c_void }
        } else {
            std::ptr::null()
        };
        let out_prob_s = if return_probs {
            unsafe { (self.ws.out_probs.as_ptr() as *mut f32).add(s * bs) }
        } else {
            std::ptr::null_mut()
        };
        let out_logits_s = if return_logits {
            let buf = self.ws.step_logits_f32.as_ref().expect("allocated above");
            unsafe { (buf.as_ptr() as *mut f32).add(s * prefix_cols) }
        } else {
            std::ptr::null_mut()
        };
        dk::dspark_fold_step_argmax_ex(
            stream,
            base_s_ptr,
            false,
            base_tail_s_ptr,
            tail_start,
            tail_len,
            k * tail_len,
            self.ws.latent.as_ptr(),
            self.w.fold_w.as_ptr(),
            self.w.fold_b.as_ptr(),
            self.ws.prev_tok.as_ptr() as *mut c_int,
            out_prob_s,
            out_logits_s,
            self.ws.fold_val.as_ptr(),
            self.ws.fold_idx.as_ptr(),
            bs,
            prefix_cols,
            k * prefix_cols,
            self.rank,
            self.softcap,
        )
        .map_err(e("fold_step_argmax"))?;

        let out_s_ptr =
            unsafe { (self.ws.out_toks.as_ptr() as *mut u8).add(s * bs * 4) as *mut c_void };
        memcpy_async(
            out_s_ptr,
            self.ws.prev_tok.as_ptr(),
            bs * 4,
            MEMCPY_DEVICE_TO_DEVICE,
            stream,
        )
        .map_err(e("copy_out_toks"))?;
        Ok(())
    }

    fn draft_readback(&mut self, stream: &Stream, k: usize, bs: usize, return_probs: bool, return_logits: bool, prefix_cols: usize) -> Result<(Vec<Vec<u32>>, Option<Vec<Vec<f32>>>, Option<Vec<f32>>), String> {
        let e = |w: &'static str| move |c| format!("dspark draft {w}: cuda {c}");
        memcpy_async(
            self.ws.out_tok_stage.host_ptr(),
            self.ws.out_toks.as_ptr(),
            k * bs * 4,
            MEMCPY_DEVICE_TO_HOST,
            stream,
        )
        .map_err(e("d2h_toks_async"))?;
        if return_probs {
            memcpy_async(
                self.ws.out_prob_stage.host_ptr(),
                self.ws.out_probs.as_ptr(),
                k * bs * 4,
                MEMCPY_DEVICE_TO_HOST,
                stream,
            )
            .map_err(e("d2h_probs_async"))?;
        }
        stream.sync().map_err(e("sync"))?;

        let flat_toks = unsafe { self.ws.out_tok_stage.host_slice_mut::<i32>(k * bs) };
        let mut per_seq = vec![Vec::with_capacity(k); bs];
        for s in 0..k {
            for j in 0..bs {
                per_seq[j].push(flat_toks[s * bs + j] as u32);
            }
        }

        let probs_out = if return_probs {
            let flat_probs = unsafe { self.ws.out_prob_stage.host_slice_mut::<f32>(k * bs) };
            let mut per_seq_probs = vec![Vec::with_capacity(k); bs];
            for s in 0..k {
                for j in 0..bs {
                    per_seq_probs[j].push(flat_probs[s * bs + j]);
                }
            }
            Some(per_seq_probs)
        } else {
            None
        };

        let logits_out = if return_logits {
            let mut lvec = vec![0f32; k * prefix_cols];
            self.ws
                .step_logits_f32
                .as_ref()
                .expect("allocated above")
                .copy_to_host(&mut lvec)
                .map_err(e("d2h_logits"))?;
            Some(lvec)
        } else {
            None
        };

        Ok((per_seq, probs_out, logits_out))
    }

    pub fn full_kv(&self) -> Option<&KvBank> {
        self.state.full_kv()
    }

    pub fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        self.state.prefix_pieces(slot)
    }

    pub fn state_device_bytes(&self) -> usize {
        self.state.device_bytes()
    }

    pub fn per_slot_bytes(&self) -> (usize, usize) {
        self.state.per_slot_bytes()
    }

    pub fn ws_device_bytes(&self) -> usize {
        self.ws.device_bytes()
    }

    pub fn weight_device_bytes(&self) -> usize {
        let layer_bytes: usize = self
            .w
            .layers
            .iter()
            .map(|l| l.qkv_proj.bytes() + l.kv_proj_ctx.bytes() + l.gate_up_proj.bytes())
            .sum();
        self.w.fold_w.bytes() + self.w.fold_b.bytes() + layer_bytes + self.w.alpha_f32.bytes()
    }

    /// Reset slot state. `swa_ring` is always zeroed (even when
    /// `include_positional == false`) to match `Inkling2StatePool::reset_slot_state`
    /// and keep `prefix_pieces` deterministic across short prompts.
    pub fn reset_slot(&mut self, slot: usize, include_positional: bool) -> Result<(), String> {
        self.state.reset_slot(slot, include_positional)
    }

    pub fn set_draft_vocab_limit(&mut self, limit: Option<usize>) {
        self.draft_vocab_limit = limit.map(|v| v.clamp(1, self.vocab_unpadded));
    }

    /// Integration tests only (`tests/common`): the drafter's recurrent state buffer.
    #[doc(hidden)]
    pub fn f_rnn_for_test(&self) -> &DeviceBuf {
        &self.state.f_rnn
    }
}

impl DrafterOps for DsparkDrafter {
    fn caps(&self, logits_rows: usize) -> DrafterCaps {
        DrafterCaps {
            name: DrafterCaps::DSPARK,
            max_k: self.gamma().min(logits_rows.saturating_sub(1)),
            needs_post_sync: false,
            has_kv_bank: self.full_kv().is_some(),
            planned_single: false,
        }
    }

    fn multi_k_cap(&self, _n: usize, spec_k: usize) -> usize {
        spec_k
    }

    fn state_device_bytes(&self) -> usize {
        DsparkDrafter::state_device_bytes(self)
    }

    fn reset_slot(&mut self, slot: usize, include_positional: bool) -> Result<(), String> {
        DsparkDrafter::reset_slot(self, slot, include_positional)
    }

    #[allow(private_interfaces)]
    fn kv_bank(&self) -> Option<&dyn crate::state::PositionalBank> {
        self.full_kv().map(|b| b as &dyn crate::state::PositionalBank)
    }

    #[allow(private_interfaces)]
    fn prefix_banks(&self) -> Vec<AuxBank<'_>> {
        let bank = self.full_kv().map(|bank| AuxBank { id: AuxId::DsparkKv, bank, keys: false, rows: AuxRows::Trunk });
        bank.into_iter().collect()
    }

    fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        DsparkDrafter::prefix_pieces(self, slot)
    }

    #[allow(private_interfaces)]
    fn driver(&self) -> &'static dyn DraftDriver {
        &DsparkDriver
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// Drafting with the DSpark drafter.
pub(crate) struct DsparkDriver;

impl DraftDriver for DsparkDriver {
    fn draft_one(
        &self,
        e: &mut Engine,
        slot: usize,
        token: u32,
        max_k: usize,
        draft_cols: usize,
    ) -> Result<OneDraft, String> {
        let anchor_pos = e.seq_len(slot);
        let t_draft = std::time::Instant::now();
        let (drafts, chain) = {
            let (rt, i) = e.split_inkling2_mut();
            let ds = i
                .drafter
                .get_mut::<crate::arch::inkling2::dspark::DsparkDrafter>()
                .ok_or("no speculative drafter is enabled")?;
            let k = max_k.min(ds.gamma());
            if k == 0 {
                (Vec::new(), Vec::new())
            } else {
                let (mut d, probs) =
                    ds.draft_with_conf(&rt.stream, slot, token, anchor_pos, k, draft_cols)?;
                let tau = dspark_tau();
                if tau > 0.0 && !d.is_empty() {
                    let mut c = 1.0f32;
                    let mut keep = 0;
                    while keep < d.len() {
                        c *= probs[keep];
                        if c < tau {
                            break;
                        }
                        keep += 1;
                    }
                    d.truncate(keep.max(1));
                }
                (d, running_products(&probs))
            }
        };
        let draft_s = t_draft.elapsed().as_secs_f64();
        let chain = chain[..drafts.len().min(chain.len())].to_vec();
        Ok(OneDraft { drafts, chain: Some(chain), alt: None, draft_s, mtp: false })
    }

    fn draft_multi(
        &self,
        e: &mut Engine,
        b: &DraftBatch<'_>,
        drafts: &mut [Vec<u32>],
        chains: &mut [Vec<f64>],
    ) -> Result<(), String> {
        let &DraftBatch { slots, anchors, kmax, ready, cols, calib, .. } = b;
        let reqs: Vec<(usize, u32, usize)> = ready
            .iter()
            .map(|&j| (slots[j], anchors[j], e.seq_len(slots[j])))
            .collect();
        let k_req = ready.iter().map(|&j| kmax[j]).max().unwrap_or(0);
        let t_draft = std::time::Instant::now();
        let out = {
            let (rt, i) = e.split_inkling2_mut();
            let ds = i
                .drafter
                .get_mut::<crate::arch::inkling2::dspark::DsparkDrafter>()
                .ok_or("no speculative drafter is enabled")?;
            let k = k_req.min(ds.gamma());
            if k == 0 {
                vec![(Vec::new(), Vec::new()); reqs.len()]
            } else {
                ds.draft_batch_with_conf(&rt.stream, &reqs, k, cols)?
            }
        };
        e.note_draft_time(t_draft.elapsed().as_secs_f64());
        for (&j, (mut d, probs)) in ready.iter().zip(out) {
            d.truncate(kmax[j]);
            let mut c = 1.0f64;
            chains[j] = probs[..d.len()]
                .iter()
                .map(|&p| {
                    c *= (p as f64 * calib).min(1.0);
                    c
                })
                .collect();
            drafts[j] = d;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        dspark_workspace_rows, ingest_cap_specs, plan_state_with_granularity, DsparkStatePlan,
        DsparkWorkspaceSizes, KvDtype,
    };
    use tenyak_cuda::bufspec::{BufBacking, BufTable};

    /// The two buffers one ingest growth allocates, in allocation order, both
    /// with the 16-byte floor `dbuf` / `pbuf` apply.
    #[test]
    fn bufspec_dspark_ingest_rows() {
        for bytes in [0usize, 8, 4096] {
            let ctx = format!("bytes={bytes}");
            let table = ingest_cap_specs(bytes);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let rows = table.rows();
            assert_eq!(rows.len(), 2, "{ctx}");
            assert_eq!(rows[0].key(), ("ingest_meta", None), "{ctx}");
            assert_eq!(rows[0].backing, BufBacking::Device, "{ctx}");
            assert_eq!(rows[1].key(), ("ingest_stage", None), "{ctx}");
            assert_eq!(rows[1].backing, BufBacking::Pinned, "{ctx}");
            assert_eq!(rows[0].spec.bytes, bytes.max(16), "{ctx}");
            assert_eq!(rows[1].spec.bytes, bytes.max(16), "{ctx}");
            assert_eq!(table.total(BufBacking::Device).unwrap(), bytes.max(16), "{ctx}");
            assert_eq!(table.total(BufBacking::Pinned).unwrap(), bytes.max(16), "{ctx}");
            // the pinned staging is host memory, not device payload
            assert_eq!(table.committed().unwrap(), bytes.max(16), "{ctx}");
        }
    }

    /// The tracked tiny Inkling checkpoint's DSpark drafter config.
    fn tiny_mtp() -> tenyak_model::Inkling2MtpConfig {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle/tiny-inkling2");
        tenyak_model::ModelConfig::from_dir(&dir)
            .expect("tools/oracle/tiny-inkling2")
            .mtp
            .expect("the tiny checkpoint has a DSpark drafter")
    }

    #[test]
    fn dspark_full_attention_follows_fp8_only() {
        let mut mtp = tiny_mtp();
        mtp.num_key_value_heads = 8;
        mtp.head_dim = 128;
        let plan = |dtype| plan_state_with_granularity(&mtp, 4, 32768, false, 1, dtype).unwrap();
        let bf16 = plan(KvDtype::Bf16);
        let fp8 = plan(KvDtype::Fp8);
        assert_eq!(bf16.kv_row, 2048);
        assert_eq!(fp8.kv_row, 1056);
        assert_eq!(fp8.swa_bytes, bf16.swa_bytes);
        assert_eq!(plan(KvDtype::Nvfp4), bf16);
    }

    /// The drafter's state plan is pure: its table's committed bytes are the
    /// plan's own arithmetic, only the full-attention rows can be a
    /// reservation, and `kv_fresh` rounds like the bank does.
    #[test]
    fn bufspec_dspark_state_plan() {
        let base = tiny_mtp();
        let nl = base.num_hidden_layers;
        let mut all_local = base.clone();
        all_local.local_layer_ids = (0..nl).collect();
        let mut no_local = base.clone();
        no_local.local_layer_ids = Vec::new();
        for (label, mtp) in [("mixed", base), ("all-local", all_local), ("no-local", no_local)] {
        for (slots, len, paged, g) in [
            (1usize, 64usize, false, 1usize),
            (2, 256, false, 1),
            (2, 4096, true, 2 << 20),
            (2, 4096, true, 64 << 10),
            (0, 64, false, 1),
        ] {
            let ctx = format!("{label} {slots}x{len} paged={paged} g={g}");
            let plan: DsparkStatePlan = plan_state_with_granularity(&mtp, slots, len, paged, g, KvDtype::Bf16).unwrap();
            let table = BufTable::from_rows("dspark state", plan.specs());
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let r = table.rows();
            let mut want: Vec<&str> = if plan.num_full > 0 { vec!["kv_k", "kv_v", "kv_len"] } else { Vec::new() };
            if plan.num_swa > 0 {
                want.push("swa_ring");
            }
            want.push("f_rnn");
            let names: Vec<&str> = r.iter().map(|row| row.spec.name).collect();
            assert_eq!(names, want, "{ctx}");
            for row in r {
                let positional = row.spec.name == "kv_k" || row.spec.name == "kv_v";
                let backing = if paged && positional { BufBacking::Reserve } else { BufBacking::Device };
                assert_eq!(row.backing, backing, "{ctx}: {}", row.spec.name);
                assert!(row.spec.bytes >= 16 || row.spec.name.starts_with("kv_"), "{ctx}: {}", row.spec.name);
            }
            // the table's committed bytes are the plan's own arithmetic
            assert_eq!(table.total(BufBacking::Device).unwrap(), plan.committed(), "{ctx}");
            assert_eq!(table.committed().unwrap(), plan.committed(), "{ctx}");
            if paged {
                assert_eq!(table.total(BufBacking::Device).unwrap(), plan.kv_len_bytes + plan.swa_bytes + plan.f_rnn_bytes, "{ctx}");
                assert_eq!(plan.committed(), plan.kv_len_bytes + plan.swa_bytes + plan.f_rnn_bytes, "{ctx}");
                assert!(plan.num_full == 0 || plan.kv_fresh(0) > 0, "{ctx}");
                assert!(plan.kv_fresh(plan.max_len) >= plan.kv_fresh(0), "{ctx}");
            } else {
                assert_eq!(table.total(BufBacking::Reserve).unwrap(), 0, "{ctx}");
                assert_eq!(plan.kv_fresh(0), 0, "{ctx}");
                assert_eq!(plan.committed(), plan.kv_len_bytes + plan.swa_bytes + plan.f_rnn_bytes + plan.kv_bytes(), "{ctx}");
            }
        }
        }
    }

    /// The workspace's rows, in allocation order, each with the 16-byte floor;
    /// the ingest pair is device metadata plus pinned staging.
    #[test]
    fn bufspec_dspark_workspace_rows() {
        let s = DsparkWorkspaceSizes {
            cap_tokens: 8,
            ntaps: 2,
            h: 64,
            kv_dim: 32,
            ingest_meta_bytes: 1024,
            max_batch: 2,
            max_rows: 16,
            qkv_dim: 96,
            q_dim: 64,
            inter: 128,
            block_size: 8,
            nq: 4,
            hd: 16,
            gamma: 7,
            vocab_unpadded: 1000,
            rank: 8,
            fold_val: 4096,
            fold_idx: 2048,
        };
        let table = dspark_workspace_rows(&s);
        table.validate().unwrap();
        let r = table.rows();
        assert_eq!(r.len(), 32);
        assert_eq!(r[0].key(), ("taps", None));
        assert_eq!(r[0].spec.bytes, 8 * 2 * 64 * 2);
        assert!(r.iter().all(|row| row.spec.bytes >= 16));
        let meta = r.iter().find(|x| x.spec.name == "ingest_meta").unwrap();
        let stage = r.iter().find(|x| x.spec.name == "ingest_stage").unwrap();
        assert_eq!(meta.backing, BufBacking::Device);
        assert_eq!(stage.backing, BufBacking::Pinned);
        assert_eq!(meta.spec.bytes, 1024);
        assert_eq!(stage.spec.bytes, 1024);
        // the pinned rows are host staging, not device payload
        let pinned: usize = r.iter().filter(|x| x.backing == BufBacking::Pinned).map(|x| x.spec.bytes).sum();
        assert_eq!(table.total(BufBacking::Pinned).unwrap(), pinned);
        assert_eq!(table.committed().unwrap(), table.total(BufBacking::Device).unwrap());
        // the cursor hands the rows out in that order
        let mut cur = table.cursor().unwrap();
        for row in r {
            let bytes = if row.backing == BufBacking::Pinned {
                cur.next_pinned(row.spec.name, None).unwrap()
            } else {
                cur.next_device(row.spec.name, None).unwrap()
            };
            assert_eq!(bytes, row.spec.bytes);
        }
        cur.finish().unwrap();
        // a zero-sized request still asks for the floor
        let zero = DsparkWorkspaceSizes {
            cap_tokens: 0,
            ntaps: 0,
            h: 0,
            kv_dim: 0,
            ingest_meta_bytes: 0,
            max_batch: 0,
            max_rows: 0,
            qkv_dim: 0,
            q_dim: 0,
            inter: 0,
            block_size: 0,
            nq: 0,
            hd: 0,
            gamma: 0,
            vocab_unpadded: 0,
            rank: 0,
            fold_val: 0,
            fold_idx: 0,
        };
        let t0 = dspark_workspace_rows(&zero);
        t0.validate().unwrap();
        assert!(t0.rows().iter().all(|row| row.spec.bytes >= 16));
    }
}
