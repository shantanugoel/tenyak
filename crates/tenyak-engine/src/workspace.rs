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
    /// bf16 `[logits_rows, hidden]` — the rows the head is applied to, gathered
    /// out of `mixed` by `row_idx`.
    pub logits_in: DeviceBuf,
    /// i32 `[logits_rows]` — which token rows `logits_in` holds.
    pub row_idx: DeviceBuf,
    pub logits_rows: usize,
}

/// Bytes of every buffer of a [`Workspace`], one field per buffer, as
/// arithmetic: no GPU, no allocation.  [`Workspace::new`] allocates exactly
/// these and returns an error if what it allocated differs, so
/// [`Workspace::plan_bytes`] (what `memplan` and `Qwen4Runner::check_memory`
/// plan with) cannot drift from the allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceSizes {
    // hyper-connection
    pub hidden: usize,
    pub normed: usize,
    pub mix_w: usize,
    pub lowrank: usize,
    pub mixed: usize,
    pub inj: usize,
    pub hc_inv: usize,
    pub block_out: usize,
    pub emb: usize,
    // DeltaNet
    pub qkv: usize,
    pub z: usize,
    pub a: usize,
    pub b: usize,
    pub core: usize,
    pub gdn_q: usize,
    pub gdn_k: usize,
    pub gdn_v: usize,
    // QSA
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub attn: usize,
    pub idx_qk: usize,
    pub idx_out: usize,
    // MoE
    pub router_logits: usize,
    pub route_w: usize,
    pub route_w_bf16: usize,
    pub route_idx: usize,
    pub expert_out: usize,
    pub sh_gate: usize,
    pub sh_up: usize,
    pub sh_out: usize,
    pub sh_gate_sig: usize,
    // PLE
    pub ple_emb: usize,
    pub ple_key: usize,
    pub ple_val: usize,
    pub ple_gated: usize,
    pub ple_gated_n: usize,
    /// An alias of `ple_key`'s bytes, not an allocation: left out of
    /// [`WorkspaceSizes::owned_total`].
    pub ple_conv_out: usize,
    // host -> device inputs
    pub token_ids: usize,
    pub positions: usize,
    pub rope_pos: usize,
    pub slots: usize,
    pub group_start: usize,
    pub group_slot: usize,
    // output
    pub logits: usize,
    pub logits_in: usize,
    pub row_idx: usize,
}

impl WorkspaceSizes {
    pub fn new(cfg: &TextConfig, max_tokens: usize, logits_rows: usize) -> Self {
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

        Self {
            hidden: bf(t, hdim),
            normed: bf(t, hdim),
            mix_w: bf(t, hdim),
            lowrank: bf(t, cfg.hc_lowrank),
            mixed: bf(t, h),
            inj: bf(t, cfg.hc_count),
            hc_inv: t * cfg.hc_count * 4,
            block_out: bf(t, h),
            emb: bf(t, h),

            qkv: bf(t, conv_dim),
            z: bf(t, val_dim),
            a: bf(t, hv),
            b: bf(t, hv),
            core: bf(t, val_dim),
            gdn_q: bf(t, key_dim),
            gdn_k: bf(t, key_dim),
            gdn_v: bf(t, val_dim),

            q: bf(t, nh * hd * 2),
            k: bf(t, nkv * hd),
            v: bf(t, nkv * hd),
            attn: bf(t, nh * hd),
            idx_qk: bf(t, (cfg.indexer_n_heads.unwrap_or(0) + cfg.indexer_kv_heads) * cfg.indexer_head_dim),
            idx_out: t * idx_width * 4,

            router_logits: bf(t, e),
            route_w: t * k * 4,
            route_w_bf16: bf(t, k),
            route_idx: t * k * 4,
            expert_out: bf(t, h),
            sh_gate: bf(t, si),
            sh_up: bf(t, si),
            sh_out: bf(t, h),
            sh_gate_sig: bf(t, 1),

            ple_emb: bf(t, pe),
            ple_key: bf(t, hdim),
            ple_val: bf(t, h),
            ple_gated: bf(t, hdim),
            ple_gated_n: bf(t, hdim),
            ple_conv_out: bf(t, hdim),

            token_ids: t * 4,
            positions: t * 4,
            rope_pos: t * 4,
            slots: t * 4,
            // at most one group per row
            group_start: t * 4,
            group_slot: t * 4,

            logits: bf(logits_rows, cfg.vocab_size),
            logits_in: bf(logits_rows, h),
            row_idx: logits_rows * 4,
        }
    }

    /// The bytes [`Workspace::device_bytes`] counts: every buffer but the
    /// `ple_conv_out` alias.
    pub fn owned_total(&self) -> usize {
        [
            self.hidden, self.normed, self.mix_w, self.lowrank, self.mixed, self.inj,
            self.hc_inv, self.block_out, self.emb, self.qkv, self.z, self.a, self.b, self.core,
            self.q, self.k, self.v, self.attn, self.idx_qk,
            self.gdn_q, self.gdn_k, self.gdn_v, self.idx_out, self.router_logits,
            self.route_w, self.route_w_bf16, self.route_idx, self.expert_out,
            self.sh_gate, self.sh_up, self.sh_out, self.sh_gate_sig, self.ple_emb,
            self.ple_key, self.ple_val, self.ple_gated, self.ple_gated_n,
            self.token_ids, self.positions, self.rope_pos, self.slots,
            self.group_start, self.group_slot,
            self.logits, self.logits_in, self.row_idx,
        ]
        .iter()
        .sum()
    }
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
        let sz = WorkspaceSizes::new(cfg, max_tokens, logits_rows);

        // `ple_conv_out` aliases `ple_key`.  Their liveness is disjoint inside
        // a forward: in `Qwen4Runner::ple_device`, `ple_key` is written by the
        // key projection, re-normed in place and last read by the signed-sqrt
        // gate, while `ple_conv_out` is written by the dilated conv and read
        // by the add that follows.  `Qwen4Runner::replay_multi` also writes
        // `ple_conv_out` and never touches `ple_key`, and every PLE execution
        // rewrites `ple_key` from scratch, so nothing survives across calls.
        //
        // Do NOT alias `ple_gated_n` here instead: `k_causal_conv1d_dilated_slots`
        // reads rows `t-9..t` in the same thread loop that writes row `t`, so an
        // in-place alias would corrupt the result.
        let ple_key = b(sz.ple_key, "ple_key")?;
        // SAFETY: the view is the same size as `ple_key` and does not outlive
        // it -- both are fields of this struct, and `ple_key` owns the bytes.
        let ple_conv_out = unsafe { DeviceBuf::borrowed(ple_key.as_ptr(), sz.ple_conv_out) };

        let ws = Self {
            max_tokens: t,
            ple_key,
            ple_conv_out,
            hidden: b(sz.hidden, "hidden")?,
            normed: b(sz.normed, "normed")?,
            mix_w: b(sz.mix_w, "mix_w")?,
            lowrank: b(sz.lowrank, "lowrank")?,
            mixed: b(sz.mixed, "mixed")?,
            inj: b(sz.inj, "inj")?,
            hc_inv: b(sz.hc_inv, "hc_inv")?,
            block_out: b(sz.block_out, "block_out")?,
            emb: b(sz.emb, "emb")?,

            qkv: b(sz.qkv, "qkv")?,
            z: b(sz.z, "z")?,
            a: b(sz.a, "a")?,
            b: b(sz.b, "b")?,
            core: b(sz.core, "core")?,
            gdn_q: b(sz.gdn_q, "gdn_q")?,
            gdn_k: b(sz.gdn_k, "gdn_k")?,
            gdn_v: b(sz.gdn_v, "gdn_v")?,

            q: b(sz.q, "q")?,
            k: b(sz.k, "k")?,
            v: b(sz.v, "v")?,
            attn: b(sz.attn, "attn")?,
            idx_qk: b(sz.idx_qk, "idx_qk")?,
            idx_out: b(sz.idx_out, "idx_out")?,

            router_logits: b(sz.router_logits, "router_logits")?,
            route_w: b(sz.route_w, "route_w")?,
            route_w_bf16: b(sz.route_w_bf16, "route_w_bf16")?,
            route_idx: b(sz.route_idx, "route_idx")?,
            expert_out: b(sz.expert_out, "expert_out")?,
            sh_gate: b(sz.sh_gate, "sh_gate")?,
            sh_up: b(sz.sh_up, "sh_up")?,
            sh_out: b(sz.sh_out, "sh_out")?,
            sh_gate_sig: b(sz.sh_gate_sig, "sh_gate_sig")?,

            ple_emb: b(sz.ple_emb, "ple_emb")?,

            ple_val: b(sz.ple_val, "ple_val")?,
            ple_gated: b(sz.ple_gated, "ple_gated")?,
            ple_gated_n: b(sz.ple_gated_n, "ple_gated_n")?,

            token_ids: b(sz.token_ids, "token_ids")?,
            positions: b(sz.positions, "positions")?,
            rope_pos: b(sz.rope_pos, "rope_pos")?,
            mrope: std::cell::Cell::new(false),
            slots: b(sz.slots, "slots")?,
            group_start: b(sz.group_start, "group_start")?,
            group_slot: b(sz.group_slot, "group_slot")?,

            logits: b(sz.logits, "logits")?,
            logits_in: b(sz.logits_in, "logits_in")?,
            row_idx: b(sz.row_idx, "row_idx")?,
            logits_rows,
        };
        // the plan (`Workspace::plan_bytes`) is what `memplan` and the
        // startup memory check count: it must be what was allocated
        if ws.device_bytes() != sz.owned_total() {
            return Err(format!(
                "qwen4 workspace plan drifted from the workspace: planned {} bytes, allocated {}",
                sz.owned_total(),
                ws.device_bytes()
            ));
        }
        Ok(ws)
    }

    /// What [`Workspace::new`] allocates, in bytes, without allocating or
    /// touching the GPU.
    pub fn plan_bytes(cfg: &TextConfig, max_tokens: usize, logits_rows: usize) -> usize {
        WorkspaceSizes::new(cfg, max_tokens, logits_rows).owned_total()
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
            &self.logits, &self.logits_in, &self.row_idx,
        ]
        .iter()
        // Skip aliased views: `ple_conv_out` is a non-owning view of `ple_key`,
        // so counting it would double-count 0.25 GiB at T=16384.
        .filter(|b| b.is_owned())
        .map(|b| b.bytes())
        .sum()
    }
}

#[cfg(test)]
mod tests {
    //! CPU only.  `Workspace::new` checks the plan against what it allocated on
    //! every engine start (the `fast` and `correct` gate stages build real ones).
    use super::*;
    use crate::testcfg;

    /// Bytes per token row of every buffer that scales with `max_tokens`,
    /// written out from the field list above (bf16 unless noted).  `ple_key`
    /// counts once: `ple_conv_out` is a view of it.
    fn row_bytes(c: &TextConfig) -> usize {
        let (h, hdim) = (c.hidden_size, c.hc_count * c.hidden_size);
        let (hv, hd) = (c.linear_num_value_heads, c.head_dim());
        let val_dim = c.linear_value_head_dim * hv;
        let key_dim = c.linear_key_head_dim * c.linear_num_key_heads;
        let (nh, nkv, k) = (c.num_attention_heads, c.num_key_value_heads, c.num_experts_per_tok);
        let hc_group = 2 * hdim * 3 // hidden, normed, mix_w
            + 2 * c.hc_lowrank + 2 * h + 2 * c.hc_count + 4 * c.hc_count + 2 * h + 2 * h; // lowrank, mixed, inj, hc_inv (f32), block_out, emb
        let gdn = 2 * (key_dim * 2 + val_dim) + 2 * val_dim + 2 * hv + 2 * hv + 2 * val_dim // qkv, z, a, b, core
            + 2 * key_dim + 2 * key_dim + 2 * val_dim; // gdn_q, gdn_k, gdn_v
        let qsa = 2 * nh * hd * 2 + 2 * nkv * hd + 2 * nkv * hd + 2 * nh * hd // q (with its gate), k, v, attn
            + 2 * (c.indexer_n_heads.unwrap_or(0) + c.indexer_kv_heads) * c.indexer_head_dim // idx_qk
            + 4 * (c.indexer_budget + c.indexer_compress_ratio - 1); // idx_out (i32)
        let moe = 2 * c.num_experts + 4 * k + 2 * k + 4 * k + 2 * h // router_logits, route_w (f32), route_w_bf16, route_idx (i32), expert_out
            + 2 * c.shared_expert_intermediate_size * 2 + 2 * h + 2; // sh_gate, sh_up, sh_out, sh_gate_sig
        let ple = 2 * c.ple_embed_dim() + 2 * hdim + 2 * h + 2 * hdim + 2 * hdim; // ple_emb, ple_key, ple_val, ple_gated, ple_gated_n
        let inputs = 6 * 4; // token_ids, positions, rope_pos, slots, group_start, group_slot (i32)
        hc_group + gdn + qsa + moe + ple + inputs
    }

    #[test]
    fn plan_bytes_matches_rows() {
        for (name, cfg) in testcfg::all() {
            for t in [1, 8, 2048, 16384] {
                for rows in [1, 16, 256] {
                    // `logits`, `logits_in` (bf16) and `row_idx` (i32) per logits row
                    let want = t * row_bytes(&cfg) + rows * (2 * cfg.vocab_size + 2 * cfg.hidden_size + 4);
                    assert_eq!(Workspace::plan_bytes(&cfg, t, rows), want, "{name} t={t} rows={rows}");
                }
            }
        }
    }

    /// The alias is a view, not bytes of its own: counting it would double-count `ple_key`.
    #[test]
    fn owned_total_leaves_out_the_alias() {
        let cfg = testcfg::real();
        let sz = WorkspaceSizes::new(&cfg, 16384, 16);
        assert_eq!(sz.ple_conv_out, sz.ple_key);
        let mut shifted = sz;
        shifted.ple_conv_out += 1 << 20;
        assert_eq!(shifted.owned_total(), sz.owned_total());
        let mut grown = sz;
        grown.ple_key += 1 << 20;
        assert_eq!(grown.owned_total(), sz.owned_total() + (1 << 20));
    }
}
