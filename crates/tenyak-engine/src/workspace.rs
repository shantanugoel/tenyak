//! Activation workspace: every per-token buffer the forward pass needs,
//! allocated once for `max_tokens` and reused by every call.
//!
//! Nothing here is per-sequence; the sequence-dependent state lives in
//! [`crate::state::Qwen4StatePool`].

use tenyak_cuda::bufspec::{check_drift, observe_device, BufBacking, BufObservation, BufRow, BufTable};
use tenyak_cuda::DeviceBuf;
use tenyak_model::TextConfig;

pub struct Qwen4Workspace {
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
    /// i32 `[T]`: each row's rotary-table row, when [`Qwen4Workspace::mrope`] is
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

/// Bytes of every buffer of a [`Qwen4Workspace`], one field per buffer, as
/// arithmetic: no GPU, no allocation.  [`Qwen4Workspace::new`] allocates exactly
/// these and returns an error if what it allocated differs, so
/// [`Qwen4Workspace::plan_bytes`] (what `memplan` and `Qwen4Runner::check_memory`
/// plan with) cannot drift from the allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4WorkspaceSizes {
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
    /// [`Qwen4WorkspaceSizes::owned_total`].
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

impl Qwen4WorkspaceSizes {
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

    /// The ordered requests [`Qwen4Workspace::new`] allocates from: `ple_key`, its
    /// `ple_conv_out` view, then `hidden` through `row_idx` (46 roots and one
    /// view).  Pure arithmetic: no GPU, no allocation.
    pub fn specs(&self) -> [BufRow; 47] {
        [
            BufRow::device("ple_key", self.ple_key),
            BufRow::alias("ple_conv_out", BufBacking::Device, "ple_key", self.ple_conv_out),
            BufRow::device("hidden", self.hidden),
            BufRow::device("normed", self.normed),
            BufRow::device("mix_w", self.mix_w),
            BufRow::device("lowrank", self.lowrank),
            BufRow::device("mixed", self.mixed),
            BufRow::device("inj", self.inj),
            BufRow::device("hc_inv", self.hc_inv),
            BufRow::device("block_out", self.block_out),
            BufRow::device("emb", self.emb),
            BufRow::device("qkv", self.qkv),
            BufRow::device("z", self.z),
            BufRow::device("a", self.a),
            BufRow::device("b", self.b),
            BufRow::device("core", self.core),
            BufRow::device("gdn_q", self.gdn_q),
            BufRow::device("gdn_k", self.gdn_k),
            BufRow::device("gdn_v", self.gdn_v),
            BufRow::device("q", self.q),
            BufRow::device("k", self.k),
            BufRow::device("v", self.v),
            BufRow::device("attn", self.attn),
            BufRow::device("idx_qk", self.idx_qk),
            BufRow::device("idx_out", self.idx_out),
            BufRow::device("router_logits", self.router_logits),
            BufRow::device("route_w", self.route_w),
            BufRow::device("route_w_bf16", self.route_w_bf16),
            BufRow::device("route_idx", self.route_idx),
            BufRow::device("expert_out", self.expert_out),
            BufRow::device("sh_gate", self.sh_gate),
            BufRow::device("sh_up", self.sh_up),
            BufRow::device("sh_out", self.sh_out),
            BufRow::device("sh_gate_sig", self.sh_gate_sig),
            BufRow::device("ple_emb", self.ple_emb),
            BufRow::device("ple_val", self.ple_val),
            BufRow::device("ple_gated", self.ple_gated),
            BufRow::device("ple_gated_n", self.ple_gated_n),
            BufRow::device("token_ids", self.token_ids),
            BufRow::device("positions", self.positions),
            BufRow::device("rope_pos", self.rope_pos),
            BufRow::device("slots", self.slots),
            BufRow::device("group_start", self.group_start),
            BufRow::device("group_slot", self.group_slot),
            BufRow::device("logits", self.logits),
            BufRow::device("logits_in", self.logits_in),
            BufRow::device("row_idx", self.row_idx),
        ]
    }

    /// The bytes [`Qwen4Workspace::device_bytes`] counts: the table's device roots,
    /// which is every buffer but the `ple_conv_out` view (checked arithmetic).
    pub fn owned_total(&self) -> Result<usize, String> {
        BufTable::from_array("qwen4 workspace", self.specs())
            .total(BufBacking::Device)
            .map_err(|e| e.to_string())
    }
}

fn b(bytes: usize, what: &str) -> Result<DeviceBuf, String> {
    DeviceBuf::new(bytes).map_err(|e| format!("alloc {what} ({bytes} bytes): {e}"))
}

impl Qwen4Workspace {
    /// `logits_rows` is how many rows of logits to keep: 1 is enough for
    /// decode and for prefill (only the last position is sampled), and avoids
    /// allocating `max_tokens * vocab` which is gigabytes for a long prefill.
    ///
    /// Every buffer is allocated from [`Qwen4WorkspaceSizes::specs`], in the table's
    /// order, and checked against it afterwards.
    pub fn new(cfg: &TextConfig, max_tokens: usize, logits_rows: usize) -> Result<Self, String> {
        let t = max_tokens;
        let sz = Qwen4WorkspaceSizes::new(cfg, max_tokens, logits_rows);
        let table = BufTable::from_array("qwen4 workspace", sz.specs());
        let mut cur = table.cursor().map_err(|e| e.to_string())?;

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
        let ple_key = b(cur.next_device("ple_key", None).map_err(|e| e.to_string())?, "ple_key")?;
        // SAFETY: the view is the same size as `ple_key` and does not outlive
        // it -- both are fields of this struct, and `ple_key` owns the bytes.
        let ple_conv_out = unsafe {
            cur.borrow("ple_conv_out", None, &ple_key, 0)
                .map_err(|e| e.to_string())?
        };

        let mut d = |name: &'static str| -> Result<DeviceBuf, String> {
            let bytes = cur.next_device(name, None).map_err(|e| e.to_string())?;
            b(bytes, name)
        };
        let ws = Self {
            max_tokens: t,
            ple_key,
            ple_conv_out,
            hidden: d("hidden")?,
            normed: d("normed")?,
            mix_w: d("mix_w")?,
            lowrank: d("lowrank")?,
            mixed: d("mixed")?,
            inj: d("inj")?,
            hc_inv: d("hc_inv")?,
            block_out: d("block_out")?,
            emb: d("emb")?,

            qkv: d("qkv")?,
            z: d("z")?,
            a: d("a")?,
            b: d("b")?,
            core: d("core")?,
            gdn_q: d("gdn_q")?,
            gdn_k: d("gdn_k")?,
            gdn_v: d("gdn_v")?,

            q: d("q")?,
            k: d("k")?,
            v: d("v")?,
            attn: d("attn")?,
            idx_qk: d("idx_qk")?,
            idx_out: d("idx_out")?,

            router_logits: d("router_logits")?,
            route_w: d("route_w")?,
            route_w_bf16: d("route_w_bf16")?,
            route_idx: d("route_idx")?,
            expert_out: d("expert_out")?,
            sh_gate: d("sh_gate")?,
            sh_up: d("sh_up")?,
            sh_out: d("sh_out")?,
            sh_gate_sig: d("sh_gate_sig")?,

            ple_emb: d("ple_emb")?,

            ple_val: d("ple_val")?,
            ple_gated: d("ple_gated")?,
            ple_gated_n: d("ple_gated_n")?,

            token_ids: d("token_ids")?,
            positions: d("positions")?,
            rope_pos: d("rope_pos")?,
            mrope: std::cell::Cell::new(false),
            slots: d("slots")?,
            group_start: d("group_start")?,
            group_slot: d("group_slot")?,

            logits: d("logits")?,
            logits_in: d("logits_in")?,
            row_idx: d("row_idx")?,
            logits_rows,
        };
        cur.finish().map_err(|e| e.to_string())?;

        // The table is what `Qwen4Workspace::plan_bytes` (and so `memplan` and the
        // startup memory check) counts: what was allocated must be exactly
        // what it asked for, key for key, and the view must really be a view
        // of `ple_key`.  The observations come from the live buffers alone, so
        // a buffer the table does not know about is drift, not a truncated zip.
        check_drift("qwen4 workspace", table.rows(), &ws.observations()).map_err(|e| e.to_string())?;
        Ok(ws)
    }

    /// The live buffers as `check_drift` observations, in the order
    /// [`Qwen4WorkspaceSizes::specs`] asks for them: the ownership comes from each
    /// buffer, and the one view says which root it points into.
    pub fn observations(&self) -> Vec<BufObservation> {
        self.buffers()
            .into_iter()
            .map(|(name, buf)| {
                let root = if name == "ple_conv_out" { Some(("ple_key", None)) } else { None };
                observe_device(name, None, buf, root)
            })
            .collect()
    }

    /// The live buffers in the order [`Qwen4WorkspaceSizes::specs`] asks for them.
    pub fn buffers(&self) -> [(&'static str, &DeviceBuf); 47] {
        [
            ("ple_key", &self.ple_key),
            ("ple_conv_out", &self.ple_conv_out),
            ("hidden", &self.hidden),
            ("normed", &self.normed),
            ("mix_w", &self.mix_w),
            ("lowrank", &self.lowrank),
            ("mixed", &self.mixed),
            ("inj", &self.inj),
            ("hc_inv", &self.hc_inv),
            ("block_out", &self.block_out),
            ("emb", &self.emb),
            ("qkv", &self.qkv),
            ("z", &self.z),
            ("a", &self.a),
            ("b", &self.b),
            ("core", &self.core),
            ("gdn_q", &self.gdn_q),
            ("gdn_k", &self.gdn_k),
            ("gdn_v", &self.gdn_v),
            ("q", &self.q),
            ("k", &self.k),
            ("v", &self.v),
            ("attn", &self.attn),
            ("idx_qk", &self.idx_qk),
            ("idx_out", &self.idx_out),
            ("router_logits", &self.router_logits),
            ("route_w", &self.route_w),
            ("route_w_bf16", &self.route_w_bf16),
            ("route_idx", &self.route_idx),
            ("expert_out", &self.expert_out),
            ("sh_gate", &self.sh_gate),
            ("sh_up", &self.sh_up),
            ("sh_out", &self.sh_out),
            ("sh_gate_sig", &self.sh_gate_sig),
            ("ple_emb", &self.ple_emb),
            ("ple_val", &self.ple_val),
            ("ple_gated", &self.ple_gated),
            ("ple_gated_n", &self.ple_gated_n),
            ("token_ids", &self.token_ids),
            ("positions", &self.positions),
            ("rope_pos", &self.rope_pos),
            ("slots", &self.slots),
            ("group_start", &self.group_start),
            ("group_slot", &self.group_slot),
            ("logits", &self.logits),
            ("logits_in", &self.logits_in),
            ("row_idx", &self.row_idx),
        ]
    }

    /// What [`Qwen4Workspace::new`] allocates, in bytes, without allocating or
    /// touching the GPU.
    pub fn plan_bytes(cfg: &TextConfig, max_tokens: usize, logits_rows: usize) -> Result<usize, String> {
        Qwen4WorkspaceSizes::new(cfg, max_tokens, logits_rows).owned_total()
    }

    /// The rotary rows the kernels read: [`Qwen4Workspace::rope_pos`] or the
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
    //! CPU only.  `Qwen4Workspace::new` checks the plan against what it allocated on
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
                    assert_eq!(Qwen4Workspace::plan_bytes(&cfg, t, rows).unwrap(), want, "{name} t={t} rows={rows}");
                }
            }
        }
    }

    /// The alias is a view, not bytes of its own: counting it would double-count `ple_key`.
    #[test]
    fn owned_total_leaves_out_the_alias() {
        let cfg = testcfg::real();
        let sz = Qwen4WorkspaceSizes::new(&cfg, 16384, 16);
        assert_eq!(sz.ple_conv_out, sz.ple_key);
        let mut shifted = sz;
        shifted.ple_conv_out += 1 << 20;
        assert_eq!(shifted.owned_total(), sz.owned_total());
        let mut grown = sz;
        grown.ple_key += 1 << 20;
        assert_eq!(grown.owned_total().unwrap(), sz.owned_total().unwrap() + (1 << 20));
    }

    /// The request table [`Qwen4Workspace::new`] allocates from: 46 device roots in
    /// allocation order and one view of `ple_key`, summing to the old
    /// arithmetic (`row_bytes`, written out above from the field list).
    #[test]
    fn bufspec_workspace_table() {
        for (name, cfg) in testcfg::all() {
            for t in [1, 8, 2048, 16384] {
                for rows in [1, 16, 256] {
                    let ctx = format!("{name} t={t} rows={rows}");
                    let sz = Qwen4WorkspaceSizes::new(&cfg, t, rows);
                    let table = BufTable::from_array("qwen4 workspace", sz.specs());
                    table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
                    let r = table.rows();
                    assert_eq!(r.len(), 47, "{ctx}");
                    // `ple_key` first, then its view, then the rest
                    assert_eq!(r[0].key(), ("ple_key", None), "{ctx}");
                    assert_eq!(r[1].spec.alias_of, Some("ple_key"), "{ctx}");
                    assert_eq!(r[1].spec.bytes, sz.ple_conv_out, "{ctx}");
                    assert!(r[1..].iter().all(|row| row.index.is_none()), "{ctx}");
                    assert!(r[2..].iter().all(|row| !row.is_alias()), "{ctx}");
                    // every root is device memory; nothing else is allocated here
                    assert!(r.iter().all(|row| row.backing == BufBacking::Device), "{ctx}");
                    for backing in [BufBacking::Pinned, BufBacking::Reserve, BufBacking::Map, BufBacking::External] {
                        assert_eq!(table.total(backing).unwrap(), 0, "{ctx}: {backing:?}");
                    }
                    // the roots sum to the independent arithmetic, the view adds nothing
                    let want = t * row_bytes(&cfg) + rows * (2 * cfg.vocab_size + 2 * cfg.hidden_size + 4);
                    assert_eq!(table.total(BufBacking::Device).unwrap(), want, "{ctx}");
                    assert_eq!(table.committed().unwrap(), want, "{ctx}");
                    assert_eq!(sz.owned_total().unwrap(), want, "{ctx}");
                    // and the cursor hands them out in the order `Qwen4Workspace::new` allocates
                    let mut cur = table.cursor().unwrap();
                    assert_eq!(cur.next_device("ple_key", None).unwrap(), sz.ple_key, "{ctx}");
                    assert_eq!(cur.next_alias("ple_conv_out", None, sz.ple_key, 0).unwrap().spec.bytes, sz.ple_conv_out, "{ctx}");
                    for (row, field) in r[2..].iter().zip([
                        sz.hidden, sz.normed, sz.mix_w, sz.lowrank, sz.mixed, sz.inj, sz.hc_inv, sz.block_out, sz.emb,
                        sz.qkv, sz.z, sz.a, sz.b, sz.core, sz.gdn_q, sz.gdn_k, sz.gdn_v,
                        sz.q, sz.k, sz.v, sz.attn, sz.idx_qk, sz.idx_out,
                        sz.router_logits, sz.route_w, sz.route_w_bf16, sz.route_idx, sz.expert_out,
                        sz.sh_gate, sz.sh_up, sz.sh_out, sz.sh_gate_sig,
                        sz.ple_emb, sz.ple_val, sz.ple_gated, sz.ple_gated_n,
                        sz.token_ids, sz.positions, sz.rope_pos, sz.slots, sz.group_start, sz.group_slot,
                        sz.logits, sz.logits_in, sz.row_idx,
                    ]) {
                        assert_eq!(cur.next_device(row.spec.name, None).unwrap(), field, "{ctx}: {}", row.spec.name);
                    }
                    cur.finish().unwrap_or_else(|e| panic!("{ctx}: {e}"));
                }
            }
        }
    }
}
