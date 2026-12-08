//! Activation workspace: every per-token buffer the forward pass needs,
//! allocated once for `max_tokens` and reused by every call.
//!
//! Nothing here is per-sequence; the sequence-dependent state lives in
//! [`crate::state::StatePool`].

use tenyak_cuda::DeviceBuf;
use tenyak_model::TextConfig;

pub struct Workspace {
    pub max_tokens: usize,

    // hyper-connection
    pub hidden: DeviceBuf,
    pub normed: DeviceBuf,
    pub mix_w: DeviceBuf,
    pub lowrank: DeviceBuf,
    pub mixed: DeviceBuf,
    pub inj: DeviceBuf,
    /// fp32 `[T, hc_count]`: per-stream inverse RMS of `hidden`, the input of
    /// the fused hyper-connection kernels (`kernels/tenyak_hc.cu`).
    pub hc_inv: DeviceBuf,
    pub block_out: DeviceBuf,
    pub emb: DeviceBuf,

    // DeltaNet
    pub qkv: DeviceBuf,
    pub z: DeviceBuf,
    pub a: DeviceBuf,
    pub b: DeviceBuf,
    pub core: DeviceBuf,
    /// The conv output split into contiguous q / k / v.
    pub gdn_q: DeviceBuf,
    pub gdn_k: DeviceBuf,
    pub gdn_v: DeviceBuf,

    // QSA
    pub q: DeviceBuf,
    pub k: DeviceBuf,
    pub v: DeviceBuf,
    pub attn: DeviceBuf,
    /// `index_qk_proj` output, `[T, (indexer_q_heads + indexer_kv_heads) * dim]`.
    pub idx_qk: DeviceBuf,
    /// i32 `[T, budget + ratio - 1]`
    pub idx_out: DeviceBuf,

    // MoE
    pub router_logits: DeviceBuf,
    pub route_w: DeviceBuf,
    pub route_w_bf16: DeviceBuf,
    pub route_idx: DeviceBuf,
    pub expert_out: DeviceBuf,
    pub sh_gate: DeviceBuf,
    pub sh_up: DeviceBuf,
    pub sh_out: DeviceBuf,
    pub sh_gate_sig: DeviceBuf,

    // PLE
    pub ple_emb: DeviceBuf,
    pub ple_key: DeviceBuf,
    pub ple_val: DeviceBuf,
    pub ple_gated: DeviceBuf,
    pub ple_gated_n: DeviceBuf,
    pub ple_conv_out: DeviceBuf,

    // host -> device inputs
    pub token_ids: DeviceBuf,
    pub positions: DeviceBuf,
    /// i32 `[T]`: each row's rotary-table row, when [`Workspace::mrope`] is
    /// set (a sequence that has seen an image); otherwise the rotary rows are
    /// the positions and this is not read.
    pub rope_pos: DeviceBuf,
    pub mrope: std::cell::Cell<bool>,
    pub slots: DeviceBuf,
    /// i32 `[n_groups]` — first row of each sequence group in this call.
    pub group_start: DeviceBuf,
    /// i32 `[n_groups]` — the slot each group belongs to.
    pub group_slot: DeviceBuf,

    // output
    pub logits: DeviceBuf,
    pub argmax_idx: DeviceBuf,
    /// bf16 `[logits_rows, hidden]` — the rows the head is applied to, gathered
    /// out of `mixed` by `row_idx`.
    pub logits_in: DeviceBuf,
    /// i32 `[logits_rows]` — which token rows `logits_in` holds.
    pub row_idx: DeviceBuf,
    pub logits_rows: usize,
}

fn b(bytes: usize, what: &str) -> Result<DeviceBuf, String> {
    DeviceBuf::new(bytes).map_err(|e| format!("alloc {what} ({bytes} bytes): {e}"))
}

impl Workspace {
    /// `logits_rows` is how many rows of logits to keep: 1 is enough for
    /// decode and for prefill (only the last position is sampled), and avoids
    /// allocating `max_tokens * vocab` which is gigabytes for a long prefill.
    pub fn new(cfg: &TextConfig, max_tokens: usize, logits_rows: usize) -> Result<Self, String> {
        let t = max_tokens;
        let h = cfg.hidden_size;
        let hdim = cfg.hc_count * h;
        let hv = cfg.linear_num_value_heads;
        let val_dim = cfg.linear_value_head_dim * hv;
        let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
        let conv_dim = key_dim * 2 + val_dim;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim();
        let e = cfg.num_experts;
        let k = cfg.num_experts_per_tok;
        let si = cfg.shared_expert_intermediate_size;
        let pe = cfg.ple_embed_dim();
        let idx_width = cfg.indexer_budget + cfg.indexer_compress_ratio - 1;

        let bf = |rows: usize, cols: usize| rows * cols * 2;

        // `ple_conv_out` aliases `ple_key`.  Their liveness is disjoint inside
        // a forward: `ple_key` is written at forward.rs:1808, re-normed in
        // place at :1813 and last read by the signed-sqrt gate at :1819;
        // `ple_conv_out` is written by the dilated conv at :1838 and read by
        // the add at :1843.  `replay_multi` (:2620) also writes `ple_conv_out`
        // and never touches `ple_key`, and every PLE execution rewrites
        // `ple_key` from scratch, so nothing survives across calls.
        //
        // Do NOT alias `ple_gated_n` here instead: `k_causal_conv1d_dilated_slots`
        // reads rows `t-9..t` in the same thread loop that writes row `t`, so an
        // in-place alias would corrupt the result.
        let ple_key = b(bf(t, hdim), "ple_key")?;
        // SAFETY: the view is the same size as `ple_key` and does not outlive
        // it -- both are fields of this struct, and `ple_key` owns the bytes.
        let ple_conv_out = unsafe { DeviceBuf::borrowed(ple_key.as_ptr(), bf(t, hdim)) };

        Ok(Self {
            max_tokens: t,
            ple_key,
            ple_conv_out,
            hidden: b(bf(t, hdim), "hidden")?,
            normed: b(bf(t, hdim), "normed")?,
            mix_w: b(bf(t, hdim), "mix_w")?,
            lowrank: b(bf(t, cfg.hc_lowrank), "lowrank")?,
            mixed: b(bf(t, h), "mixed")?,
            inj: b(bf(t, cfg.hc_count), "inj")?,
            hc_inv: b(t * cfg.hc_count * 4, "hc_inv")?,
            block_out: b(bf(t, h), "block_out")?,
            emb: b(bf(t, h), "emb")?,

            qkv: b(bf(t, conv_dim), "qkv")?,
            z: b(bf(t, val_dim), "z")?,
            a: b(bf(t, hv), "a")?,
            b: b(bf(t, hv), "b")?,
            core: b(bf(t, val_dim), "core")?,
            gdn_q: b(bf(t, key_dim), "gdn_q")?,
            gdn_k: b(bf(t, key_dim), "gdn_k")?,
            gdn_v: b(bf(t, val_dim), "gdn_v")?,

            q: b(bf(t, nh * hd * 2), "q")?,
            k: b(bf(t, nkv * hd), "k")?,
            v: b(bf(t, nkv * hd), "v")?,
            attn: b(bf(t, nh * hd), "attn")?,
            idx_qk: b(bf(t, (cfg.indexer_n_heads.unwrap_or(0) + cfg.indexer_kv_heads) * cfg.indexer_head_dim), "idx_qk")?,
            idx_out: b(t * idx_width * 4, "idx_out")?,

            router_logits: b(bf(t, e), "router_logits")?,
            route_w: b(t * k * 4, "route_w")?,
            route_w_bf16: b(bf(t, k), "route_w_bf16")?,
            route_idx: b(t * k * 4, "route_idx")?,
            expert_out: b(bf(t, h), "expert_out")?,
            sh_gate: b(bf(t, si), "sh_gate")?,
            sh_up: b(bf(t, si), "sh_up")?,
            sh_out: b(bf(t, h), "sh_out")?,
            sh_gate_sig: b(bf(t, 1), "sh_gate_sig")?,

            ple_emb: b(bf(t, pe), "ple_emb")?,

            ple_val: b(bf(t, h), "ple_val")?,
            ple_gated: b(bf(t, hdim), "ple_gated")?,
            ple_gated_n: b(bf(t, hdim), "ple_gated_n")?,

            token_ids: b(t * 4, "token_ids")?,
            positions: b(t * 4, "positions")?,
            rope_pos: b(t * 4, "rope_pos")?,
            mrope: std::cell::Cell::new(false),
            slots: b(t * 4, "slots")?,
            // at most one group per row
            group_start: b(t * 4, "group_start")?,
            group_slot: b(t * 4, "group_slot")?,

            logits: b(bf(logits_rows, cfg.vocab_size), "logits")?,
            argmax_idx: b(logits_rows * 4, "argmax_idx")?,
            logits_in: b(bf(logits_rows, h), "logits_in")?,
            row_idx: b(logits_rows * 4, "row_idx")?,
            logits_rows,
        })
    }

    /// The rotary rows the kernels read: [`Workspace::rope_pos`] or the
    /// positions.
    pub fn rope_rows(&self) -> *const i32 {
        if self.mrope.get() {
            self.rope_pos.as_ptr() as *const i32
        } else {
            self.positions.as_ptr() as *const i32
        }
    }

    pub fn device_bytes(&self) -> usize {
        [
            &self.hidden, &self.normed, &self.mix_w, &self.lowrank, &self.mixed, &self.inj,
            &self.hc_inv, &self.block_out, &self.emb, &self.qkv, &self.z, &self.a, &self.b, &self.core,
            &self.q, &self.k, &self.v, &self.attn, &self.idx_qk,
            &self.gdn_q, &self.gdn_k, &self.gdn_v, &self.idx_out, &self.router_logits,
            &self.route_w, &self.route_w_bf16, &self.route_idx, &self.expert_out,
            &self.sh_gate, &self.sh_up, &self.sh_out, &self.sh_gate_sig, &self.ple_emb,
            &self.ple_key, &self.ple_val, &self.ple_gated, &self.ple_gated_n,
            &self.ple_conv_out, &self.token_ids, &self.positions, &self.rope_pos, &self.slots,
            &self.group_start, &self.group_slot,
            &self.logits, &self.argmax_idx, &self.logits_in, &self.row_idx,
        ]
        .iter()
        // Skip aliased views: `ple_conv_out` is a non-owning view of `ple_key`,
        // so counting it would double-count 0.25 GiB at T=16384.
        .filter(|b| b.is_owned())
        .map(|b| b.bytes())
        .sum()
    }
}
