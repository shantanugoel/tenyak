//! Qwen3 dense GQA runner: tied embeddings, per-head q/k RMSNorm, SwiGLU MLP,
//! full causal attention on the shared KvBank layout.

use std::os::raw::c_void;
use std::sync::Arc;

use tenyak_cuda::kernels::{self, KvDtype};
use tenyak_cuda::{ops, Stream};
use tenyak_model::{Dtype, ModelConfig, ModelStore, Qwen3TextConfig, TextConfig};

use crate::rope::RopeTable;
use crate::runner::{DraftVocabPolicy, ImageInput, Runtime};
use crate::spec::ActiveDrafter;
use crate::state::{Qwen4StatePlan, Qwen4StatePool};
use crate::workspace::Qwen4Workspace;

struct Qwen3LayerWeights {
    input_norm: usize,
    post_norm: usize,
    q_proj: usize,
    k_proj: usize,
    v_proj: usize,
    o_proj: usize,
    q_norm: usize,
    k_norm: usize,
    gate_proj: usize,
    up_proj: usize,
    down_proj: usize,
}

struct Qwen3Weights {
    embed: usize,
    lm_head: usize,
    final_norm: usize,
    layers: Vec<Qwen3LayerWeights>,
}

fn tensor(store: &ModelStore, name: &str, want: &[usize]) -> Result<usize, String> {
    let t = store.require(name)?;
    if t.shape != want {
        return Err(format!("{name}: shape {:?} does not match {want:?}", t.shape));
    }
    if t.dtype != Dtype::BF16 {
        return Err(format!("{name}: dtype {:?}, but Qwen3 trial reads BF16", t.dtype));
    }
    Ok(t.id)
}

impl Qwen3Weights {
    fn resolve(store: &ModelStore, cfg: &Qwen3TextConfig) -> Result<Self, String> {
        let (h, hd, nh, nkv, v) = (
            cfg.hidden_size,
            cfg.head_dim(),
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.vocab_size,
        );
        let inter = cfg.intermediate_size;
        let embed = tensor(store, "model.embed_tokens.weight", &[v, h])?;
        let lm_head = if store.tensor("lm_head.weight").is_some() {
            tensor(store, "lm_head.weight", &[v, h])?
        } else if cfg.tie_word_embeddings {
            embed
        } else {
            return Err("lm_head.weight: missing while tie_word_embeddings is false".into());
        };
        let final_norm = tensor(store, "model.norm.weight", &[h])?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}.");
            let sa = format!("{p}self_attn.");
            let mlp = format!("{p}mlp.");
            layers.push(Qwen3LayerWeights {
                input_norm: tensor(store, &format!("{p}input_layernorm.weight"), &[h])?,
                post_norm: tensor(store, &format!("{p}post_attention_layernorm.weight"), &[h])?,
                q_proj: tensor(store, &format!("{sa}q_proj.weight"), &[nh * hd, h])?,
                k_proj: tensor(store, &format!("{sa}k_proj.weight"), &[nkv * hd, h])?,
                v_proj: tensor(store, &format!("{sa}v_proj.weight"), &[nkv * hd, h])?,
                o_proj: tensor(store, &format!("{sa}o_proj.weight"), &[h, nh * hd])?,
                q_norm: tensor(store, &format!("{sa}q_norm.weight"), &[hd])?,
                k_norm: tensor(store, &format!("{sa}k_norm.weight"), &[hd])?,
                gate_proj: tensor(store, &format!("{mlp}gate_proj.weight"), &[inter, h])?,
                up_proj: tensor(store, &format!("{mlp}up_proj.weight"), &[inter, h])?,
                down_proj: tensor(store, &format!("{mlp}down_proj.weight"), &[h, inter])?,
            });
        }
        Ok(Self { embed, lm_head, final_norm, layers })
    }
}

pub struct Qwen3Runner {
    pub cfg: Qwen3TextConfig,
    pub syn: TextConfig,
    w: Qwen3Weights,
    pub rope: RopeTable,
    pub ws: Qwen4Workspace,
    pub state: Qwen4StatePool,
    pub drafter: ActiveDrafter,
    pub max_layers: usize,
}

impl Qwen3Runner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        model_cfg: &ModelConfig,
        store: &Arc<ModelStore>,
        stream: &Stream,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
        kv_cache: Option<usize>,
        kv_dtype: KvDtype,
        include_mtp: bool,
        plan: &crate::memplan::MemoryPlan,
    ) -> Result<Self, String> {
        let _ = include_mtp;
        let cfg = model_cfg
            .as_qwen3()
            .ok_or("Qwen3Runner requires a Qwen3Dense ModelConfig")?
            .clone();
        if kv_cache.is_some() {
            return Err("Qwen3 trial: pooled KV cache is not implemented".into());
        }
        if kv_dtype != KvDtype::Bf16 {
            return Err("Qwen3 trial supports bf16 KV only".into());
        }
        let syn = cfg.qwen4_view();
        let w = Qwen3Weights::resolve(store, &cfg)?;
        let state_plan = Qwen4StatePlan::new(&syn, slots, max_len, false, kv_dtype)?;
        if state_plan.max_len != plan.layout.layout_max_len {
            return Err(format!(
                "qwen3 memory plan drift: state layout max_len {} vs plan {}",
                state_plan.max_len, plan.layout.layout_max_len
            ));
        }
        let rope = RopeTable::new(&syn, stream, max_len)?;
        let ws = Qwen4Workspace::new(&syn, max_tokens, logits_rows)?;
        let state = Qwen4StatePool::build_from(&syn, &state_plan)?;
        if tenyak_cuda::device_info().is_ok() {
            let margin = 8usize << 30;
            let actual = state.device_bytes() + ws.device_bytes() + margin;
            if plan.layout.warm_claim_without_slab as usize != actual {
                return Err(format!(
                    "qwen3 memory plan drift: warmer claim {} vs actual {}",
                    plan.layout.warm_claim_without_slab, actual
                ));
            }
        }
        Ok(Self {
            cfg,
            syn,
            w,
            rope,
            ws,
            state,
            drafter: ActiveDrafter::default(),
            max_layers: usize::MAX,
        })
    }

    pub fn step_cost(&self, _t: usize) -> f64 {
        0.0
    }

    pub fn draft_vocab_policy(&self) -> DraftVocabPolicy {
        DraftVocabPolicy {
            draft_prefix: 0,
            special_first: u32::MAX,
            unpadded_vocab: self.cfg.vocab_size,
        }
    }

    pub fn capture_point_meta(&self, _slot: usize) -> Vec<u8> {
        Vec::new()
    }

    pub fn restore_point_meta(&mut self, _slot: usize, _meta: &[u8]) {}

    pub fn prefix_fingerprint(&self, rt: &Runtime) -> [u8; 32] {
        let mut h = crate::fingerprint::base(rt.common_cfg.arch, &rt.model_cfg.quant, &rt.store.dir);
        for v in [
            self.syn.hidden_size,
            self.syn.num_hidden_layers,
            self.syn.head_dim(),
            self.syn.num_attention_heads,
            self.syn.num_key_value_heads,
            self.syn.vocab_size,
        ] {
            h.update_u64(v as u64);
        }
        crate::fingerprint::shard_manifest(&mut h, &rt.store.shards);
        let (range_count, pieces) = if self.state.slots == 0 {
            (0, None)
        } else {
            let sizes: Vec<usize> = self.prefix_pieces(0).iter().map(|p| p.1).collect();
            (self.prefix_store_ranges(0, 0).len(), Some(sizes))
        };
        crate::fingerprint::kv_geometry(
            &mut h,
            self.state.kv_dtype,
            self.state.kv_row,
            range_count,
            self.prefix_kv_token_bytes(),
            pieces.as_deref(),
        );
        h.finish()
    }

    pub(crate) fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        self.state.pieces(slot)
    }

    pub fn prefix_kv_token_bytes(&self) -> usize {
        self.state.n_full * 2 * self.state.kv_row
    }

    pub(crate) fn prefix_store_ranges(
        &self,
        slot: usize,
        r: usize,
    ) -> Vec<(*mut c_void, usize, crate::prefixstore::Part)> {
        use crate::prefixstore::Part;
        let mut v: Vec<(*mut c_void, usize, Part)> = Vec::new();
        v.extend(self.state.positional(slot, r, false).into_iter().map(|(p, n)| (p, n, Part::Kv)));
        v.extend(self.state.pooled_keys(slot, r).into_iter().map(|(p, n)| (p, n, Part::Idx)));
        v
    }

    pub fn enable_vision(&mut self, _rt: &mut Runtime, _max_patches: usize) -> Result<(), String> {
        Err("Qwen3 has no vision tower".into())
    }

    pub fn rope_row(&self, _slot: usize, row: usize) -> i32 {
        row as i32
    }

    fn gemm(
        &self,
        rt: &Runtime,
        a: *const c_void,
        id: usize,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        let w = rt.store.device_ptr(id)?;
        rt.lt
            .gemm_bf16_raw(&rt.stream, a, w as *const c_void, c, m, n, k)
            .map_err(|e| format!("gemm: {e}"))
    }

    fn device_pass(&self, rt: &Runtime, t: usize, nrows: usize) -> Result<(), String> {
        let cfg = &self.cfg;
        let s = &rt.stream;
        let h = cfg.hidden_size;
        let hd = cfg.head_dim();
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let eps = cfg.rms_norm_eps;
        let ws = &self.ws;

        let embed = rt.store.device_ptr(self.w.embed)? as *const c_void;
        ops::gather_rows(s, embed, ws.token_ids.as_ptr() as *const c_void, ws.hidden.as_ptr(), t, h)
            .map_err(|e| format!("embed: {e}"))?;
        rt.cap("embed_tokens", ws.hidden.as_ptr(), t * h);

        let cos = self.rope.cos.as_ptr() as *const f32;
        let sin = self.rope.sin.as_ptr() as *const f32;
        let pos = ws.positions.as_ptr() as *const i32;

        for l in 0..self.w.layers.len().min(self.max_layers) {
            let lw = &self.w.layers[l];
            let input_norm = rt.store.device_ptr(lw.input_norm)? as *const c_void;
            ops::rmsnorm(s, ws.hidden.as_ptr() as *const c_void, input_norm, ws.normed.as_ptr(), t, h, eps, false)
                .map_err(|e| format!("layer {l} input norm: {e}"))?;
            rt.cap(&format!("layer.{l}.input_layernorm"), ws.normed.as_ptr(), t * h);

            self.gemm(rt, ws.normed.as_ptr() as *const c_void, lw.q_proj, ws.q.as_ptr(), t, nh * hd, h)?;
            self.gemm(rt, ws.normed.as_ptr() as *const c_void, lw.k_proj, ws.k.as_ptr(), t, nkv * hd, h)?;
            self.gemm(rt, ws.normed.as_ptr() as *const c_void, lw.v_proj, ws.v.as_ptr(), t, nkv * hd, h)?;

            let qn = rt.store.device_ptr(lw.q_norm)? as *const c_void;
            let kn = rt.store.device_ptr(lw.k_norm)? as *const c_void;
            ops::rmsnorm(s, ws.q.as_ptr() as *const c_void, qn, ws.q.as_ptr(), t * nh, hd, eps, false)
                .map_err(|e| format!("layer {l} q norm: {e}"))?;
            ops::rmsnorm(s, ws.k.as_ptr() as *const c_void, kn, ws.k.as_ptr(), t * nkv, hd, eps, false)
                .map_err(|e| format!("layer {l} k norm: {e}"))?;
            ops::rope_partial(s, ws.q.as_ptr() as *const c_void, cos, sin, pos, ws.q.as_ptr(), t, nh, hd, hd)
                .map_err(|e| format!("layer {l} q rope: {e}"))?;
            ops::rope_partial(s, ws.k.as_ptr() as *const c_void, cos, sin, pos, ws.k.as_ptr(), t, nkv, hd, hd)
                .map_err(|e| format!("layer {l} k rope: {e}"))?;
            rt.cap(&format!("layer.{l}.self_attn.q_norm_rope"), ws.q.as_ptr(), t * nh * hd);
            rt.cap(&format!("layer.{l}.self_attn.k_norm_rope"), ws.k.as_ptr(), t * nkv * hd);

            let kcache = self.state.qsa.kv_k_layer(l);
            let vcache = self.state.qsa.kv_v_layer(l);
            let kv_len = self.state.qsa.kv_len_layer(l);
            let slot_bytes = self.state.qsa.kv_slot_bytes();
            kernels::qsa_kv_write(
                s,
                ws.k.as_ptr() as *const c_void,
                ws.v.as_ptr() as *const c_void,
                kcache,
                vcache,
                ws.slots.as_ptr() as *const i32,
                ws.positions.as_ptr() as *const i32,
                kv_len,
                t,
                nkv,
                hd,
                self.state.max_len,
                KvDtype::Bf16,
                slot_bytes,
            )
            .map_err(|e| format!("layer {l} kv write: {e}"))?;

            if t <= 16 {
                tenyak_cuda::inkling2::attn_decode(
                    s,
                    ws.q.as_ptr() as *const c_void,
                    kcache as *const c_void,
                    vcache as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.attn.as_ptr(),
                    ws.slots.as_ptr() as *const i32,
                    ws.positions.as_ptr() as *const i32,
                    std::ptr::null_mut(),
                    0,
                    t,
                    nh,
                    nkv,
                    hd,
                    0,
                    0,
                    0,
                    KvDtype::Bf16,
                    slot_bytes as i64,
                    false,
                    1,
                )
                .map_err(|e| format!("layer {l} attention: {e}"))?;
            } else {
                tenyak_cuda::inkling2::attn_prefill(
                    s,
                    ws.q.as_ptr() as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    kcache as *const c_void,
                    vcache as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.attn.as_ptr(),
                    ws.slots.as_ptr() as *const i32,
                    ws.positions.as_ptr() as *const i32,
                    t,
                    nh,
                    nkv,
                    hd,
                    0,
                    0,
                    0,
                    0,
                    KvDtype::Bf16,
                    slot_bytes as i64,
                    false,
                )
                .map_err(|e| format!("layer {l} attention: {e}"))?;
            }
            rt.cap(&format!("layer.{l}.self_attn.attn_out"), ws.attn.as_ptr(), t * nh * hd);

            self.gemm(rt, ws.attn.as_ptr() as *const c_void, lw.o_proj, ws.block_out.as_ptr(), t, h, nh * hd)?;
            ops::add(
                s,
                ws.hidden.as_ptr() as *const c_void,
                ws.block_out.as_ptr() as *const c_void,
                ws.hidden.as_ptr(),
                t * h,
            )
            .map_err(|e| format!("layer {l} residual: {e}"))?;

            let post_norm = rt.store.device_ptr(lw.post_norm)? as *const c_void;
            ops::rmsnorm(s, ws.hidden.as_ptr() as *const c_void, post_norm, ws.normed.as_ptr(), t, h, eps, false)
                .map_err(|e| format!("layer {l} post norm: {e}"))?;
            rt.cap(&format!("layer.{l}.post_attention_layernorm"), ws.normed.as_ptr(), t * h);

            self.gemm(rt, ws.normed.as_ptr() as *const c_void, lw.gate_proj, ws.sh_gate.as_ptr(), t, inter, h)?;
            self.gemm(rt, ws.normed.as_ptr() as *const c_void, lw.up_proj, ws.sh_up.as_ptr(), t, inter, h)?;
            ops::silu_mul(
                s,
                ws.sh_gate.as_ptr() as *const c_void,
                ws.sh_up.as_ptr() as *const c_void,
                ws.sh_gate.as_ptr(),
                t * inter,
            )
            .map_err(|e| format!("layer {l} silu_mul: {e}"))?;
            self.gemm(rt, ws.sh_gate.as_ptr() as *const c_void, lw.down_proj, ws.block_out.as_ptr(), t, h, inter)?;
            rt.cap(&format!("layer.{l}.mlp_out"), ws.block_out.as_ptr(), t * h);
            ops::add(
                s,
                ws.hidden.as_ptr() as *const c_void,
                ws.block_out.as_ptr() as *const c_void,
                ws.hidden.as_ptr(),
                t * h,
            )
            .map_err(|e| format!("layer {l} mlp residual: {e}"))?;
            rt.cap(&format!("layer.{l}.hidden_out"), ws.hidden.as_ptr(), t * h);
        }

        let final_norm = rt.store.device_ptr(self.w.final_norm)? as *const c_void;
        ops::rmsnorm(s, ws.hidden.as_ptr() as *const c_void, final_norm, ws.normed.as_ptr(), t, h, eps, false)
            .map_err(|e| format!("final norm: {e}"))?;
        rt.cap("final_norm", ws.normed.as_ptr(), t * h);

        ops::gather_rows(
            s,
            ws.normed.as_ptr() as *const c_void,
            ws.row_idx.as_ptr() as *const c_void,
            ws.logits_in.as_ptr(),
            nrows,
            h,
        )
        .map_err(|e| format!("logits gather: {e}"))?;
        self.gemm(rt, ws.logits_in.as_ptr() as *const c_void, self.w.lm_head, ws.logits.as_ptr(), nrows, vocab, h)?;
        rt.cap("logits", ws.logits.as_ptr(), nrows * vocab);
        Ok(())
    }

    pub(crate) fn forward_impl_inner(
        &mut self,
        rt: &mut Runtime,
        tokens: &[u32],
        slots: &[usize],
        rows: &[usize],
        images: &[ImageInput],
    ) -> Result<Vec<f32>, String> {
        if !images.is_empty() {
            return Err("Qwen3 has no image input".into());
        }
        let t = tokens.len();
        if t == 0 {
            return Err("empty token list".into());
        }
        if t > self.ws.max_tokens {
            return Err(format!("{t} tokens exceeds max_tokens {}", self.ws.max_tokens));
        }
        let groups = Engine::groups(t, slots)?;
        for g in &groups {
            if g.slot >= self.state.slots {
                return Err(format!("slot {} out of range {}", g.slot, self.state.slots));
            }
            let end = self.state.seq_len[g.slot] + g.len;
            if end > self.state.max_len {
                return Err(format!("sequence length {end} exceeds max_len {}", self.state.max_len));
            }
        }
        if rows.is_empty() {
            return Err("no logits rows requested".into());
        }
        if rows.len() > self.ws.logits_rows {
            return Err(format!("{} logits rows requested, workspace holds {}", rows.len(), self.ws.logits_rows));
        }
        if let Some(bad) = rows.iter().find(|&&r| r >= t) {
            return Err(format!("logits row {bad} out of range for {t} tokens"));
        }
        let nrows = rows.len();
        let ids: Vec<i32> = tokens.iter().map(|x| *x as i32).collect();
        let mut positions: Vec<i32> = Vec::with_capacity(t);
        for g in &groups {
            let base = self.state.seq_len[g.slot];
            positions.extend((base..base + g.len).map(|p| p as i32));
        }
        let slot_ids: Vec<i32> = slots.iter().map(|s| *s as i32).collect();
        let gstart: Vec<i32> = groups.iter().map(|g| g.start as i32).collect();
        let gslot: Vec<i32> = groups.iter().map(|g| g.slot as i32).collect();
        let ridx: Vec<i32> = rows.iter().map(|r| *r as i32).collect();
        self.ws.token_ids.copy_from_host(&ids).map_err(|e| format!("ids: {e}"))?;
        self.ws.positions.copy_from_host(&positions).map_err(|e| format!("pos: {e}"))?;
        self.ws.slots.copy_from_host(&slot_ids).map_err(|e| format!("slots: {e}"))?;
        self.ws.group_start.copy_from_host(&gstart).map_err(|e| format!("group_start: {e}"))?;
        self.ws.group_slot.copy_from_host(&gslot).map_err(|e| format!("group_slot: {e}"))?;
        self.ws.row_idx.copy_from_host(&ridx).map_err(|e| format!("row_idx: {e}"))?;
        rt.cap_slot = groups[0].slot;
        self.device_pass(rt, t, nrows)?;
        rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        for g in &groups {
            self.state.seq_len[g.slot] += g.len;
        }
        let logits_ptr = self.ws.logits.as_ptr() as *const c_void;
        let vocab = self.cfg.vocab_size;
        rt.download_bf16_logits_ptr(logits_ptr, nrows * vocab, "logits d2h")
    }

    pub(crate) fn logits_of_rows(
        &mut self,
        rt: &mut Runtime,
        rows: &[usize],
        out: &mut Vec<u16>,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        out.clear();
        out.resize(rows.len() * vocab, 0);
        if rows.is_empty() {
            return Ok(());
        }
        let n = rows.len().min(self.ws.logits_rows);
        let idx: Vec<i32> = rows.iter().take(n).map(|&r| r as i32).collect();
        self.ws.row_idx.copy_from_host(&idx).map_err(|e| format!("rows: {e}"))?;
        ops::gather_rows(
            &rt.stream,
            self.ws.normed.as_ptr() as *const c_void,
            self.ws.row_idx.as_ptr() as *const c_void,
            self.ws.logits_in.as_ptr(),
            n,
            h,
        )
        .map_err(|e| format!("rows gather: {e}"))?;
        self.gemm(rt, self.ws.logits_in.as_ptr() as *const c_void, self.w.lm_head, self.ws.logits.as_ptr(), n, vocab, h)?;
        rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        self.ws.logits.copy_to_host(&mut out[..n * vocab]).map_err(|e| format!("logits d2h: {e}"))?;
        Ok(())
    }
}

use crate::forward::Engine;
