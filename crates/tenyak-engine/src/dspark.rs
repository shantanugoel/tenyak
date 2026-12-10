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
    bf16_to_f32, dflash as dk, f32_to_bf16, legacy_sync, memcpy_async, memset, ops, DeviceBuf, Lt,
    Stream, MEMCPY_DEVICE_TO_DEVICE,
};
use tenyak_model::safetensors::Dtype;
use tenyak_model::{Inkling2MtpConfig, Inkling2TextConfig, ModelStore, TensorId};

use crate::state::KvBank;

const NSPLIT: usize = 8;
pub(crate) const SWA_RING_SLACK: usize = 32;

fn dbuf(bytes: usize, what: &str) -> Result<DeviceBuf, String> {
    DeviceBuf::new(bytes.max(16)).map_err(|e| format!("dspark {what}: cuda {e}"))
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
    k_proj_ctx: *const c_void,
    v_proj_ctx: *const c_void,
    q_norm: *const c_void,
    k_norm: *const c_void,
    k_norm_ctx: *const c_void,
    gate_proj: *const c_void,
    up_proj: *const c_void,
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
    embed: TensorId,
    embed_norm: TensorId,
    unembed: TensorId,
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
            + self.full_kv.as_ref().map_or(0, KvBank::fixed_per_slot_bytes);
        let per_tok = self.full_kv.as_ref().map_or(0, KvBank::per_token_bytes);
        (fixed, per_tok)
    }
}

struct DsparkWorkspace {
    taps: DeviceBuf,
    ctx_mix: DeviceBuf,
    ctx_k: DeviceBuf,
    ctx_v: DeviceBuf,

    anchor_ids: DeviceBuf,
    anchor_emb: DeviceBuf,
    x: DeviceBuf,
    n: DeviceBuf,
    n2: DeviceBuf,
    qkv: DeviceBuf,
    att: DeviceBuf,
    g: DeviceBuf,
    u: DeviceBuf,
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
    fold_val: DeviceBuf,
    fold_idx: DeviceBuf,
}

impl DsparkWorkspace {
    fn device_bytes(&self) -> usize {
        self.taps.bytes()
            + self.ctx_mix.bytes()
            + self.ctx_k.bytes()
            + self.ctx_v.bytes()
            + self.anchor_ids.bytes()
            + self.anchor_emb.bytes()
            + self.x.bytes()
            + self.n.bytes()
            + self.n2.bytes()
            + self.qkv.bytes()
            + self.att.bytes()
            + self.g.bytes()
            + self.u.bytes()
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
            + self.fold_val.bytes()
            + self.fold_idx.bytes()
    }
}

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
    window: usize,
    eps: f32,
    theta: f32,
    softcap: f32,
    slots: usize,
    max_tokens: usize,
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
        stream: &Stream,
    ) -> Result<Self, String> {
        let lt = Rc::new(Lt::new(32).ok_or("dspark: cuBLASLt init failed")?);
        Self::load_with_lt(
            store, text_cfg, mtp_cfg, slots, max_len, max_tokens, paged, stream, lt,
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
        stream: &Stream,
        lt: Rc<Lt>,
    ) -> Result<Self, String> {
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

        let embed = req_mtp_tensor(&store, "model.llm.embed.weight", &[vocab_padded, h])?;
        let embed_norm = req_mtp_tensor(&store, "model.llm.embed_norm.weight", &[h])?;
        let unembed = req_mtp_tensor(&store, "model.llm.unembed.weight", &[vocab_padded, h])?;

        // fuse_weight -> alpha = softmax(fuse_weight.float(), dim=-1) rounded to BF16 -> FP32
        let fuse_id = req_mtp_tensor(&store, "mtp.fuse_weight", &[nl + 1, ntaps])?;
        let fuse_raw = store.host_copy(fuse_id);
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
        let alpha_f32 = dbuf(alpha_host.len() * 4, "alpha_f32")?;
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

            // Fuse [q_proj; k_proj; v_proj] into one contiguous weight for single-GEMM QKV.
            let mut qkv_host = Vec::with_capacity(qkv_dim * h * 2);
            qkv_host.extend_from_slice(&store.host_copy(q_id));
            qkv_host.extend_from_slice(&store.host_copy(k_id));
            qkv_host.extend_from_slice(&store.host_copy(v_id));
            let qkv_proj = dbuf(qkv_host.len(), "qkv_proj")?;
            qkv_proj
                .copy_from_host(&qkv_host)
                .map_err(|e| format!("dspark qkv upload: {e}"))?;

            layers.push(DsparkLayerWeights {
                dflare_norm: store.device_ptr(dflare_id)? as *const c_void,
                input_layernorm: store.device_ptr(in_ln_id)? as *const c_void,
                post_attention_layernorm: store.device_ptr(post_ln_id)? as *const c_void,
                qkv_proj,
                o_proj: store.device_ptr(o_id)? as *const c_void,
                k_proj_ctx: store.device_ptr(k_ctx_id)? as *const c_void,
                v_proj_ctx: store.device_ptr(v_ctx_id)? as *const c_void,
                q_norm: store.device_ptr(q_norm_id)? as *const c_void,
                k_norm: store.device_ptr(k_norm_id)? as *const c_void,
                k_norm_ctx: store.device_ptr(k_norm_ctx_id)? as *const c_void,
                gate_proj: store.device_ptr(gate_id)? as *const c_void,
                up_proj: store.device_ptr(up_id)? as *const c_void,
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

        let unembed_ptr = store.device_ptr(unembed)? as *const c_void;
        let hidden_out_w_ptr = store.device_ptr(hidden_out_w_id)? as *const c_void;
        let hidden_out_b_ptr = store.device_ptr(hidden_out_b_id)? as *const c_void;

        let fold_w = dbuf(vocab_unpadded * rank * 2, "fold_w")?;
        let fold_b = dbuf(vocab_unpadded * 2, "fold_b")?;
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

        let full_kv = if num_full > 0 {
            Some(KvBank::new_dense(
                slots,
                max_len,
                num_full,
                nkv,
                hd,
                KvDtype::Bf16,
                paged,
            )?)
        } else {
            None
        };
        let ring_cap = mtp_cfg.sliding_window_size + SWA_RING_SLACK;
        let swa_slot_elems = num_swa * ring_cap * 2 * kv_dim;
        let swa_slot_bytes = swa_slot_elems * 2;
        let swa_ring = if num_swa > 0 {
            let b = dbuf(slots * swa_slot_bytes, "swa_ring")?;
            b.zero()
                .map_err(|e| format!("dspark swa_ring zero: cuda {e}"))?;
            Some(b)
        } else {
            None
        };
        let f_rnn = dbuf(slots * h * 2, "f_rnn")?;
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

        let cap_tokens = max_tokens.max(1);
        let max_batch = slots.max(1);
        let max_rows = max_batch * block_size;
        let (fv, fi) = dk::dspark_fold_scratch_bytes(max_batch);
        let ws = DsparkWorkspace {
            taps: dbuf(cap_tokens * ntaps * h * 2, "taps")?,
            ctx_mix: dbuf(cap_tokens * h * 2, "ctx_mix")?,
            ctx_k: dbuf(cap_tokens * kv_dim * 2, "ctx_k")?,
            ctx_v: dbuf(cap_tokens * kv_dim * 2, "ctx_v")?,
            anchor_ids: dbuf(max_batch * 4, "anchor_ids")?,
            anchor_emb: dbuf(max_batch * h * 2, "anchor_emb")?,
            x: dbuf(max_rows * h * 2, "x")?,
            n: dbuf(max_rows * h * 2, "n")?,
            n2: dbuf(max_rows * h * 2, "n2")?,
            qkv: dbuf(max_rows * qkv_dim * 2, "qkv")?,
            att: dbuf(max_rows * q_dim * 2, "att")?,
            g: dbuf(max_rows * inter * 2, "g")?,
            u: dbuf(max_rows * inter * 2, "u")?,
            act: dbuf(max_rows * inter * 2, "act")?,
            ml: dbuf(block_size * nq * NSPLIT * 2 * 4, "ml")?,
            acc: dbuf(block_size * nq * NSPLIT * hd * 4, "acc")?,
            draft_hidden: dbuf(max_batch * gamma * h * 2, "draft_hidden")?,
            base_logits: dbuf(max_batch * gamma * vocab_unpadded * 2, "base_logits")?,
            step_logits_f32: None,
            f_rnn_batch: dbuf(max_batch * h * 2, "f_rnn_batch")?,
            rnn_state_a: dbuf(max_batch * rank * 2, "rnn_state_a")?,
            rnn_state_b: dbuf(max_batch * rank * 2, "rnn_state_b")?,
            latent: dbuf(max_batch * rank * 2, "latent")?,
            rnn_in: dbuf(max_batch * (2 * rank + 2 * h) * 2, "rnn_in")?,
            rnn_proj_out: dbuf(max_batch * 3 * rank * 2, "rnn_proj_out")?,
            prev_tok: dbuf(max_batch * 4, "prev_tok")?,
            out_toks: dbuf(max_batch * gamma * 4, "out_toks")?,
            fold_val: dbuf(fv, "fold_val")?,
            fold_idx: dbuf(fi, "fold_idx")?,
        };

        let draft_vocab_limit = std::env::var("TENYAK_DSPARK_VOCAB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .map(|v| v.clamp(1, vocab_unpadded));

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
            draft_vocab_limit,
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
        let taps_ptr = unsafe {
            (self.ws.taps.as_ptr() as *const u8).add(row_off * self.ntaps * self.h * 2)
                as *const c_void
        };
        let kv_dim = self.nkv * self.hd;
        let e = |w: &'static str| move |c| format!("dspark ingest {w}: cuda {c}");

        for (l, layer) in self.w.layers.iter().enumerate() {
            let alpha_ptr =
                unsafe { (self.w.alpha_f32.as_ptr() as *const f32).add(l * self.ntaps) };
            dk::dspark_mix_rmsnorm(
                stream,
                taps_ptr,
                alpha_ptr,
                layer.dflare_norm,
                self.ws.ctx_mix.as_ptr(),
                rows,
                self.ntaps,
                self.h,
                self.eps,
            )
            .map_err(e("mix_rmsnorm"))?;
            self.lt
                .gemm_bf16_raw(
                    stream,
                    self.ws.ctx_mix.as_ptr(),
                    layer.k_proj_ctx,
                    self.ws.ctx_k.as_ptr(),
                    rows,
                    kv_dim,
                    self.h,
                )
                .map_err(e("k_proj_ctx"))?;
            self.lt
                .gemm_bf16_raw(
                    stream,
                    self.ws.ctx_mix.as_ptr(),
                    layer.v_proj_ctx,
                    self.ws.ctx_v.as_ptr(),
                    rows,
                    kv_dim,
                    self.h,
                )
                .map_err(e("v_proj_ctx"))?;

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
                        self.ws.ctx_k.as_ptr(),
                        self.ws.ctx_v.as_ptr(),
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
                    let slot_stride = bank.kv_slot_bytes() / 2;
                    dk::ctx_write_ex(
                        stream,
                        self.ws.ctx_k.as_ptr(),
                        self.ws.ctx_v.as_ptr(),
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
                        self.theta,
                        self.eps,
                    )
                    .map_err(e("ctx_write_full"))?;
                }
            }
        }

        let nl = self.w.layers.len();
        let alpha_rnn = unsafe { (self.w.alpha_f32.as_ptr() as *const f32).add(nl * self.ntaps) };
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
        let (mut toks, _) =
            self.draft_batch_inner(stream, &[(slot, anchor_token, anchor_pos)], k, false)?;
        Ok(toks.pop().unwrap_or_default())
    }

    pub fn draft_with_logits(
        &mut self,
        stream: &Stream,
        slot: usize,
        anchor_token: u32,
        anchor_pos: usize,
        k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let (mut toks, logits) =
            self.draft_batch_inner(stream, &[(slot, anchor_token, anchor_pos)], k, true)?;
        Ok((toks.pop().unwrap_or_default(), logits.unwrap_or_default()))
    }

    pub fn draft_batch(
        &mut self,
        stream: &Stream,
        reqs: &[(usize, u32, usize)],
        k: usize,
    ) -> Result<Vec<Vec<u32>>, String> {
        let (toks, _) = self.draft_batch_inner(stream, reqs, k, false)?;
        Ok(toks)
    }

    fn draft_batch_inner(
        &mut self,
        stream: &Stream,
        reqs: &[(usize, u32, usize)],
        k: usize,
        return_logits: bool,
    ) -> Result<(Vec<Vec<u32>>, Option<Vec<f32>>), String> {
        let bs = reqs.len();
        if bs == 0 {
            return Ok((Vec::new(), return_logits.then(Vec::new)));
        }
        if k == 0 {
            return Ok((vec![Vec::new(); bs], return_logits.then(Vec::new)));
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

        let anchors_i32: Vec<i32> = reqs.iter().map(|&(_, tok, _)| tok as i32).collect();
        self.ws
            .anchor_ids
            .copy_from_host(&anchors_i32)
            .map_err(e("anchor_ids"))?;
        self.ws
            .prev_tok
            .copy_from_host(&anchors_i32)
            .map_err(e("prev_tok"))?;
        legacy_sync().map_err(e("legacy_sync"))?;

        let embed_ptr = self.w._store.device_ptr(self.w.embed)? as *const c_void;
        let embed_norm_ptr = self.w._store.device_ptr(self.w.embed_norm)? as *const c_void;
        let unembed_ptr = self.w._store.device_ptr(self.w.unembed)? as *const c_void;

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
                        .map_err(e("attn_full"))?;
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
                    layer.gate_proj,
                    self.ws.g.as_ptr(),
                    rows,
                    self.inter,
                    self.h,
                )
                .map_err(e("gate_proj"))?;
            self.lt
                .gemm_bf16_raw(
                    stream,
                    self.ws.n.as_ptr(),
                    layer.up_proj,
                    self.ws.u.as_ptr(),
                    rows,
                    self.inter,
                    self.h,
                )
                .map_err(e("up_proj"))?;
            ops::silu_mul(
                stream,
                self.ws.g.as_ptr(),
                self.ws.u.as_ptr(),
                self.ws.act.as_ptr(),
                rows * self.inter,
            )
            .map_err(e("silu_mul"))?;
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
        }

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

        let v_eval = self
            .draft_vocab_limit
            .unwrap_or(self.vocab_unpadded)
            .min(self.vocab_unpadded);
        self.lt
            .gemm_bf16_raw(
                stream,
                draft_hidden_ptr,
                unembed_ptr,
                self.ws.base_logits.as_ptr(),
                bs * k,
                v_eval,
                self.h,
            )
            .map_err(e("base_logits"))?;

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

        if return_logits && self.ws.step_logits_f32.is_none() {
            self.ws.step_logits_f32 = Some(dbuf(
                self.gamma * self.vocab_unpadded * 4,
                "step_logits_f32",
            )?);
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

            let hidden_s_ptr =
                unsafe { (draft_hidden_ptr as *const u8).add(s * self.h * 2) as *const c_void };
            dk::dspark_rnn_inputs(
                stream,
                state_in_ptr,
                self.ws.prev_tok.as_ptr() as *const c_int,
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
                (self.ws.base_logits.as_ptr() as *const u8).add(s * v_eval * 2) as *const c_void
            };
            let out_logits_s = if return_logits {
                let buf = self.ws.step_logits_f32.as_ref().expect("allocated above");
                unsafe { (buf.as_ptr() as *mut f32).add(s * v_eval) }
            } else {
                std::ptr::null_mut()
            };
            dk::dspark_fold_step_argmax(
                stream,
                base_s_ptr,
                false,
                self.ws.latent.as_ptr(),
                self.w.fold_w.as_ptr(),
                self.w.fold_b.as_ptr(),
                self.ws.prev_tok.as_ptr() as *mut c_int,
                out_logits_s,
                self.ws.fold_val.as_ptr(),
                self.ws.fold_idx.as_ptr(),
                bs,
                v_eval,
                k * v_eval,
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
        }

        stream.sync().map_err(e("sync"))?;
        let mut flat_toks = vec![0i32; k * bs];
        self.ws
            .out_toks
            .copy_to_host(&mut flat_toks)
            .map_err(e("d2h_toks"))?;

        let mut per_seq = vec![Vec::with_capacity(k); bs];
        for s in 0..k {
            for j in 0..bs {
                per_seq[j].push(flat_toks[s * bs + j] as u32);
            }
        }

        let logits_out = if return_logits {
            let mut lvec = vec![0f32; k * v_eval];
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

        Ok((per_seq, logits_out))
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
        let qkv_bytes: usize = self.w.layers.iter().map(|l| l.qkv_proj.bytes()).sum();
        self.w.fold_w.bytes() + self.w.fold_b.bytes() + qkv_bytes + self.w.alpha_f32.bytes()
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tenyak_cuda::{memcpy_async, MEMCPY_HOST_TO_DEVICE};
    use tenyak_model::{ModelConfig, StoreOptions, StorePolicy};

    use crate::golden::Golden;

    fn compare_metrics(got: &[f32], want: &[f32]) -> (f64, f64, f32) {
        assert_eq!(got.len(), want.len());
        let mut dot = 0.0f64;
        let mut norm_g = 0.0f64;
        let mut norm_w = 0.0f64;
        let mut diff_sq = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&g, &w) in got.iter().zip(want.iter()) {
            let gf = g as f64;
            let wf = w as f64;
            dot += gf * wf;
            norm_g += gf * gf;
            norm_w += wf * wf;
            let d = gf - wf;
            diff_sq += d * d;
            max_abs = max_abs.max((g - w).abs());
        }
        let cos = dot / (norm_g.sqrt() * norm_w.sqrt());
        let rel_l2 = diff_sq.sqrt() / norm_w.sqrt();
        (cos, rel_l2, max_abs)
    }

    fn verify_dspark_case(model_dir: &Path, ref_path: &Path, label: &str) {
        let mcfg = ModelConfig::from_dir(model_dir).expect("model config");
        let text_cfg = mcfg.as_inkling2().expect("inkling2 text config");
        let mtp_cfg = mcfg.mtp.as_ref().expect("inkling2 mtp config");

        let policy = StorePolicy::from_config(&mcfg, true);
        let store = Arc::new(
            ModelStore::open_with_policy(model_dir, policy, StoreOptions { include_mtp: true })
                .expect("open store with mtp"),
        );

        let g = Golden::open(ref_path).expect("open dspark_ref.safetensors");
        let taps_f32 = g.f32s("taps").expect("taps");
        let anchor_tok = g.ints("anchor_token").expect("anchor_token")[0] as u32;
        let anchor_pos = g.ints("anchor_pos").expect("anchor_pos")[0] as usize;
        let want_tokens: Vec<u32> = g
            .ints("draft_tokens")
            .expect("draft_tokens")
            .into_iter()
            .map(|x| x as u32)
            .collect();
        let want_logits = g.f32s("step_logits").expect("step_logits");

        let ntaps = mtp_cfg.target_layer_ids.len();
        let h = mtp_cfg.hidden_size;
        let t_len = taps_f32.len() / (ntaps * h);
        assert_eq!(taps_f32.len(), t_len * ntaps * h);

        let stream = Stream::new().expect("stream");
        let mut drafter = DsparkDrafter::load(
            store,
            text_cfg,
            mtp_cfg,
            1,
            t_len + 64,
            t_len.max(64),
            false,
            &stream,
        )
        .expect("load DsparkDrafter");

        let taps_bf16: Vec<u16> = taps_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        memcpy_async(
            drafter.tap_buf(),
            taps_bf16.as_ptr() as *const c_void,
            taps_bf16.len() * 2,
            MEMCPY_HOST_TO_DEVICE,
            &stream,
        )
        .expect("upload taps");

        let pos_host: Vec<i32> = (0..t_len as i32).collect();
        let slot_host = vec![0i32; t_len];
        let pos_dev = DeviceBuf::new(t_len * 4).expect("pos_dev");
        let slot_dev = DeviceBuf::new(t_len * 4).expect("slot_dev");
        pos_dev.copy_from_host(&pos_host).expect("pos h2d");
        slot_dev.copy_from_host(&slot_host).expect("slot h2d");

        drafter
            .ingest_taps(
                &stream,
                t_len,
                pos_dev.as_ptr() as *const i32,
                slot_dev.as_ptr() as *const i32,
                &[(0, t_len - 1)],
            )
            .expect("ingest_taps");
        stream.sync().expect("sync ingest");

        let gamma = drafter.gamma();
        assert_eq!(want_tokens.len(), gamma);
        let (got_tokens, got_logits) = drafter
            .draft_with_logits(&stream, 0, anchor_tok, anchor_pos, gamma)
            .expect("draft_with_logits");

        let (cos, rel_l2, max_abs) = compare_metrics(&got_logits, &want_logits);
        let want_frnn = g.f32s("f_rnn").expect("f_rnn");
        let mut frnn_bits = vec![0u16; h];
        drafter.state.f_rnn.copy_to_host(&mut frnn_bits).expect("f_rnn d2h");
        let got_frnn: Vec<f32> = frnn_bits.into_iter().map(bf16_to_f32).collect();
        let (f_cos, f_rel, f_max) = compare_metrics(&got_frnn, &want_frnn);
        eprintln!(
            "[{label}] dspark vs oracle: tokens={got_tokens:?} (want={want_tokens:?}), step_logits cos={cos:.6}, rel_l2={rel_l2:.6}, max_abs={max_abs:.6} | f_rnn cos={f_cos:.6}, rel_l2={f_rel:.6}, max_abs={f_max:.6}"
        );
        assert_eq!(got_tokens, want_tokens, "[{label}] draft_tokens mismatch");
        assert!(cos > 0.999, "[{label}] step_logits cos={cos}");
        assert!(rel_l2 < 0.03, "[{label}] step_logits rel_l2={rel_l2}");

        // Negative control 1: wrong anchor token must diverge.
        let wrong_anchor = (anchor_tok + 1) % (text_cfg.unpadded_vocab_size() as u32);
        let (bad_toks_anchor, bad_logits_anchor) = drafter
            .draft_with_logits(&stream, 0, wrong_anchor, anchor_pos, gamma)
            .expect("draft wrong anchor");
        let (bad_cos_a, bad_rel_a, _) = compare_metrics(&bad_logits_anchor, &want_logits);
        eprintln!(
            "[{label}] neg control (wrong anchor {wrong_anchor}): tokens={bad_toks_anchor:?}, cos={bad_cos_a:.6}, rel_l2={bad_rel_a:.6}"
        );
        assert!(
            bad_toks_anchor != want_tokens || bad_rel_a > 0.05,
            "[{label}] wrong anchor negative control did not diverge"
        );

        // Negative control 2: corrupted f_rnn must diverge.
        memset(drafter.state.f_rnn.as_ptr(), 0x42, h * 2).expect("corrupt f_rnn");
        let (bad_toks_frnn, bad_logits_frnn) = drafter
            .draft_with_logits(&stream, 0, anchor_tok, anchor_pos, gamma)
            .expect("draft corrupt f_rnn");
        let (bad_cos_f, bad_rel_f, _) = compare_metrics(&bad_logits_frnn, &want_logits);
        eprintln!(
            "[{label}] neg control (corrupt f_rnn): tokens={bad_toks_frnn:?}, cos={bad_cos_f:.6}, rel_l2={bad_rel_f:.6}"
        );
        assert!(
            bad_toks_frnn != want_tokens || bad_rel_f > 0.05,
            "[{label}] corrupt f_rnn negative control did not diverge"
        );
    }

    #[test]
    #[ignore]
    fn gpu_dspark_matches_oracle() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        verify_dspark_case(
            &root.join("tools/oracle/tiny-inkling2"),
            &root.join("tmp/tiny-dspark-ref/dspark_ref.safetensors"),
            "tiny-inkling2",
        );
        verify_dspark_case(
            &root.join("models/inkling-2-mini"),
            &root.join("refdata/oracle/inkling2/dspark-real/dspark_ref.safetensors"),
            "inkling-2-mini",
        );
    }
}
