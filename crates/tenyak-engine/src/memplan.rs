//! The Qwen4 memory plan as arithmetic: what the engine allocates for a
//! configuration, computed with no GPU, no allocation and no holder.
//!
//! `memplan` (the binary) prints it, and [`crate::Qwen4Runner::check_memory`]
//! refuses a configuration that does not fit with it before the engine
//! allocates anything (issue #86; Inkling-2 does the same with
//! `Inkling2StatePool::plan`).  The plan and the allocations cannot drift: the
//! allocators take their sizes from the same functions
//! ([`StatePlan`], [`Workspace::plan_bytes`], [`forward_workspaces`],
//! [`pinned_bytes`]) and return an error if what they allocated differs.

use std::path::Path;

use tenyak_cuda::kernels::{self, KvDtype};
use tenyak_model::TextConfig;

use crate::memguard;
use crate::state::StatePlan;
use crate::workspace::Workspace;

/// The VMM mapping granularity `memplan` plans a pooled KV cache with: 2 MiB,
/// GB10's (see [`crate::state::StatePool::paged_layout`]).  The binary takes
/// no driver query so that it never touches the GPU; the engine's own check
/// asks the driver.
pub const PLAN_VMM_GRANULARITY: usize = 2 << 20;

/// The per-forward workspaces `Qwen4Runner::build` allocates *outside*
/// `Workspace`: the MoE grouped-GEMM scratch, the GDN chunk pre-pass and the
/// QSA workspace (`qsa_ws` = the larger of the indexer's row-batched score
/// buffer and the attention's split-K scratch; the indexer's part is returned
/// too).  `memplan` used to omit all of them, which is most of why its total
/// read ~6 GiB low.  The pinned n-gram staging ([`pinned_bytes`]) is separate:
/// it needs the store's real row size.
pub fn forward_workspaces(tc: &TextConfig, max_tokens: usize, slots: usize, max_groups: usize) -> (u64, u64, u64, u64) {
    let moe = kernels::moe_workspace_bytes(
        max_tokens,
        tc.num_experts,
        tc.num_experts_per_tok,
        tc.hidden_size,
        tc.moe_intermediate_size,
    ) as u64;
    let gdn = kernels::gdn_chunk_workspace_bytes_ex(
        max_tokens + 64 * slots,
        tc.linear_num_value_heads,
        64,
    ) as u64;
    let qsa_idx = kernels::qsa_indexer_workspace_bytes(max_tokens, slots, max_groups) as u64;
    let qsa_attn = kernels::qsa_attention_workspace_bytes(
        max_tokens,
        slots,
        tc.num_attention_heads,
        tc.num_key_value_heads,
        tc.head_dim(),
        tc.indexer_budget + tc.indexer_compress_ratio - 1,
    ) as u64;
    let qsa = qsa_idx.max(qsa_attn);
    (moe.max(256), gdn.max(256), qsa.max(256), qsa_idx)
}

/// Pinned n-gram staging: `max_tokens x ngram_heads() x row_bytes x layers`.
/// The row size comes from the store when it has an n-gram table (128 dims x
/// 2 B); without one it is 0 and this is the 4096-byte floor.
pub fn pinned_bytes(tc: &TextConfig, max_tokens: usize, ngram_row_bytes: usize) -> u64 {
    ((max_tokens as u64)
        * (tc.ngram_heads() as u64)
        * ngram_row_bytes as u64
        * (tc.ple_layer_ids.len().max(1) as u64))
        .max(4096)
}

/// What one slot of a pooled KV cache maps when it holds `end` rows: the
/// trunk's [`StatePlan::kv_fresh`] plus the MTP head's share of it (the head
/// is one layer, `n_full` of them make the trunk), 0 without the head.
/// `memplan` prints this as "one at max_len"; [`Qwen4Plan::kv_pool_max`] counts
/// it for every slot.  0 for a dense pool (its rows are in `device_bytes`).
pub fn kv_at(pool: &StatePlan, mtp: bool, end: usize) -> u64 {
    let fresh = pool.kv_fresh(end) as u64;
    fresh + if mtp { fresh / pool.n_full.max(1) as u64 } else { 0 }
}

/// Rows of the MTP head's own `Workspace` (`MtpHead::new`, as
/// `Qwen4Runner::build` calls it): `max_tokens.clamp(8, 2048)`, with
/// `rows.min(256)` logits rows.
pub fn mtp_rows(max_tokens: usize) -> usize {
    max_tokens.clamp(8, 2048)
}

/// The DFlash2 drafter's resident footprint, when it is the drafter: `None`
/// when `dir` holds no `.safetensors` (the drafter then has no weights to
/// count, and `enable_dflash` fails later anyway).
///
/// `DflashDraft::device_bytes` is
/// `w.bytes() + slots*NL*RING*KVROW*2 + max_rows*(NTAP*H + H + NL*512)*2`, and
/// `DflashDraft::load` uploads a *repacked* buffer (the file plus a duplicate
/// `kv_all`), so the file size alone under-counts by ~0.5 GiB.  The caller
/// resolves the directory (`drafter::resolve`).
pub fn dflash_bytes(dflash_dir: &Path, max_rows: usize, slots: usize, vocab: usize) -> Option<u64> {
    let fp8 = std::env::var("TENYAK_DFLASH_FP8").map(|v| v == "1").unwrap_or(false);
    dflash_bytes_with(dflash_dir, max_rows, slots, vocab, fp8)
}

/// [`dflash_bytes`] with `TENYAK_DFLASH_FP8` given.
pub fn dflash_bytes_with(dflash_dir: &Path, max_rows: usize, slots: usize, vocab: usize, fp8: bool) -> Option<u64> {
    const NL: u64 = 5;
    const NTAP: u64 = 5;
    const WINDOW: u64 = 2048;
    const RING: u64 = WINDOW + 64;
    const KVROW: u64 = 512;
    const H: u64 = 2048;
    let mut file = 0u64;
    if let Ok(rd) = std::fs::read_dir(dflash_dir) {
        for e in rd.flatten() {
            if e.path().extension().and_then(|s| s.to_str()) == Some("safetensors") {
                file += e.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    if file == 0 {
        return None;
    }
    // `load` repacks the file's K/V into one contiguous `kv_all`, so the
    // resident weights are the file plus that duplicate.
    let weights = file + 10 * 1024 * 1024;
    let ring = slots as u64 * NL * RING * KVROW * 2;
    let taps = max_rows as u64 * (NTAP * H + H + NL * 512) * 2;
    // the draft step's own logits buffer (`MAX_BLOCK` rows per slot, bf16)
    let logits = 8 * slots as u64 * vocab as u64 * 2;
    // `TENYAK_DFLASH_FP8=1` adds an E4M3 copy of the GEMM weights (half the
    // repacked file's bytes) and of the first `<= 65536` rows of `lm_head`
    // (`dflash_draft_multi`: 2048 columns each, one byte)
    let fp8 = if fp8 { file / 2 + vocab.min(65536) as u64 * 2048 } else { 0 };
    Some(weights + ring + taps + logits + fp8)
}

/// What a Qwen4 configuration is built from.
pub struct Qwen4PlanArgs<'a> {
    pub slots: usize,
    pub max_len: usize,
    /// `--row-budget`: rows one forward may feed.
    pub max_tokens: usize,
    pub logits_rows: usize,
    /// `--kv-cache-gb` is set: the KV rows are a shared budget, not reserved.
    pub paged: bool,
    pub kv_dtype: KvDtype,
    /// The MTP head is built: the MTP drafter is wanted and the checkpoint has one.
    pub mtp: bool,
    /// The DFlash2 checkpoint directory, when it is the drafter.
    pub dflash: Option<&'a Path>,
    /// Bytes of one n-gram table row (0 without a table).
    pub ngram_row_bytes: usize,
    /// The VMM granularity a paged pool is laid out with (ignored when dense).
    pub granularity: usize,
}

/// Everything the engine allocates for a Qwen4 configuration besides the
/// weights, the prefix cache and the KV budget, in bytes, one field per
/// buffer.  Every field is the formula `memplan` printed before the plan
/// moved here, so its output is unchanged.
#[derive(Clone, Copy, Debug)]
pub struct Qwen4Plan {
    pub state: StatePlan,
    /// The trunk's `Workspace`.
    pub ws: u64,
    /// The MTP head is built (and so takes its KV rows from a pooled budget).
    pub mtp: bool,
    /// The MTP head's KV rows (dense only: a paged head takes its rows from
    /// the KV budget).
    pub head_kv: u64,
    /// Rows of the MTP head's own workspace.
    pub mtp_rows: usize,
    /// The MTP head's own `Workspace` (0 without the head).
    pub mtp_ws: u64,
    pub moe_ws: u64,
    pub gdn_ws: u64,
    pub qsa_ws: u64,
    /// The indexer's part of `qsa_ws` (printed, not added).
    pub qsa_idx_ws: u64,
    pub pinned: u64,
    pub rope: u64,
    /// The speculative rollback snapshot buffer.
    pub snap_buf: u64,
    /// The DFlash2 drafter (weights, ring, tap buffers); 0 when none is
    /// planned or its directory holds no weights.
    pub drafter: u64,
}

impl Qwen4Plan {
    pub fn new(tc: &TextConfig, a: &Qwen4PlanArgs) -> Result<Self, String> {
        let state = StatePlan::with_granularity(tc, a.slots, a.max_len, a.paged, a.kv_dtype, a.granularity)?;
        let mtp_rows = mtp_rows(a.max_tokens);
        let (moe_ws, gdn_ws, qsa_ws, qsa_idx_ws) = forward_workspaces(tc, a.max_tokens, a.slots, state.max_groups);
        let (per_token, n_full) = (state.per_slot_bytes().1, state.n_full.max(1));
        Ok(Self {
            mtp: a.mtp,
            ws: Workspace::plan_bytes(tc, a.max_tokens, a.logits_rows) as u64,
            head_kv: if a.mtp && !a.paged { (per_token * state.max_len / n_full) as u64 * a.slots as u64 } else { 0 },
            mtp_rows,
            mtp_ws: if a.mtp { Workspace::plan_bytes(tc, mtp_rows, mtp_rows.min(256)) as u64 } else { 0 },
            moe_ws,
            gdn_ws,
            qsa_ws,
            qsa_idx_ws,
            pinned: pinned_bytes(tc, a.max_tokens, a.ngram_row_bytes),
            // two `max_len x rotary_dim` fp32 tables; a pooled cache's
            // `max_len` is the layout's (`Qwen4Runner::build` builds the table
            // at it)
            rope: (2 * state.max_len * tc.rotary_dim() * 4) as u64,
            snap_buf: state.snapshot_bytes().max(4).next_multiple_of(256) as u64,
            drafter: a
                .dflash
                .and_then(|d| dflash_bytes(d, a.max_tokens, a.slots, tc.vocab_size))
                .unwrap_or(0),
            state,
        })
    }

    /// The trunk's and the MTP head's workspaces, the forward scratch, the
    /// pinned staging, the rotary table and the rollback snapshot buffer.
    pub fn workspaces(&self) -> u64 {
        self.ws + self.mtp_ws + self.moe_ws + self.gdn_ws + self.qsa_ws + self.pinned + self.rope + self.snap_buf
    }

    /// What the speculative drafter holds besides its weights' share of the
    /// store: the MTP head's KV rows, or the DFlash2 drafter.
    pub fn drafter_bytes(&self) -> u64 {
        self.head_kv + self.drafter
    }

    /// Everything the engine allocates besides the weights, the KV budget and
    /// the prefix cache and store (which have their own guard).
    pub fn engine_bytes(&self) -> u64 {
        self.state.device_bytes() as u64 + self.workspaces() + self.drafter_bytes()
    }

    /// The most a pooled KV cache can ever map: every slot at the layout's
    /// `max_len`, the MTP head's share included ([`kv_at`]).  0 for a dense
    /// pool, whose rows are counted in `state.device_bytes()`.
    ///
    /// The pool has no runtime guard on its growth, and an idle slot keeps its
    /// cached pages until the room is needed, so a busy server fills the pool
    /// up to `--kv-cache-gb`.  This is that ceiling's physical bound: each
    /// slice is capped at the slice's own size and the rows at `max_len`
    /// (`Layered::commit`, `KvBank::kv_want`), so no budget can map more.
    pub fn kv_pool_max(&self) -> u64 {
        if !self.state.paged {
            return 0;
        }
        (self.state.slots as u64).saturating_mul(kv_at(&self.state, self.mtp, self.state.max_len))
    }

    /// What the start-up check counts for the KV cache: the `--kv-cache-gb`
    /// budget, or [`Qwen4Plan::kv_pool_max`] when the slots cannot reach it.
    /// A cap above the reach is a ceiling the pool never hits, so counting it
    /// would refuse a configuration that fits; where the slots do reach it, it
    /// counts in full.
    pub fn kv_counted(&self, kv_budget: u64) -> u64 {
        kv_budget.min(self.kv_pool_max())
    }
}

/// The `what` of the start-up check: the terms in parentheses sum to `need`.
/// The coded copy (never counted when it does not fit) and the KV cap (when
/// the pool cannot reach it) are named outside the sum.
pub fn qwen4_what(
    plan: &Qwen4Plan,
    slots: usize,
    max_len: usize,
    kv_budget: u64,
    coded: u64,
    weights_left: u64,
) -> String {
    let counted = plan.kv_counted(kv_budget);
    // only a pooled cache can fall short of its cap: a dense plan has no pool to clamp
    let cap = if plan.state.paged && counted < kv_budget {
        format!(" (all {slots} slots at max_len; the cap is {:.1} GiB)", memguard::gib(kv_budget))
    } else {
        String::new()
    };
    format!(
        "{slots} slots x {max_len} tokens (state {:.1} GiB, workspaces {:.1} GiB, drafter {:.1} GiB, KV budget {:.1} GiB{cap}, weights still to load {:.1} GiB{})",
        memguard::gib(plan.state.device_bytes() as u64),
        memguard::gib(plan.workspaces()),
        memguard::gib(plan.drafter_bytes()),
        memguard::gib(counted),
        memguard::gib(weights_left),
        // never part of the sum above: a copy that does not fit is not allocated
        if coded > 0 {
            format!("; the {:.1} GiB coded copy of the decode weights is not counted, it turns itself off when it does not fit", memguard::gib(coded))
        } else {
            String::new()
        }
    )
}

/// Whether `plan` (plus the KV budget and the weights still to load) fits
/// `avail` less [`memguard::MARGIN`]; `Ok` carries the coded copy's bytes that
/// were counted.  Pure: `avail` and `skip` (`TENYAK_SKIP_MEMGUARD=1`) are
/// passed in.
///
/// The KV budget counts as [`Qwen4Plan::kv_counted`]: the budget, or all slots
/// at `--max-len` when the pool cannot reach it.
///
/// The coded copy of the decode weights (#60) is counted only when it fits
/// with the margin.  When it does not, `Qwen4Runner::build` turns it off
/// before allocating it (`coded::headroom_verdict`), and so does the packer
/// later (its own late check): a copy that would not fit is never allocated,
/// so it must not cause a refusal.  The two estimates can differ a little,
/// because `build` samples `MemAvailable` after allocating; that is harmless
/// here, as the copy never turns a fitting configuration into a refusal.
pub fn qwen4_fit(
    plan: &Qwen4Plan,
    kv_budget: u64,
    coded_planned: u64,
    weights_left: u64,
    avail: Option<u64>,
    skip: bool,
    what: &str,
) -> Result<u64, String> {
    let base = plan.engine_bytes().saturating_add(plan.kv_counted(kv_budget)).saturating_add(weights_left);
    let coded = match avail {
        Some(a) if base.saturating_add(coded_planned).saturating_add(memguard::MARGIN) > a => 0,
        _ => coded_planned,
    };
    memguard::check_fits_avail(base.saturating_add(coded), memguard::MARGIN, avail, skip, what)?;
    Ok(coded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testcfg::real;

    fn args(slots: usize, max_len: usize) -> Qwen4PlanArgs<'static> {
        Qwen4PlanArgs {
            slots,
            max_len,
            max_tokens: 16384,
            logits_rows: slots.max(8),
            paged: false,
            kv_dtype: KvDtype::Bf16,
            mtp: true,
            dflash: None,
            ngram_row_bytes: 256,
            granularity: 1,
        }
    }

    /// The same, pooled: the 2 MiB pages `memplan` plans with.
    fn pooled(slots: usize, max_len: usize, mtp: bool) -> Qwen4PlanArgs<'static> {
        Qwen4PlanArgs { paged: true, mtp, granularity: PLAN_VMM_GRANULARITY, ..args(slots, max_len) }
    }

    /// One slot's KV at the layout's `max_len`, written out from the layout
    /// (nothing here calls a `StatePlan` helper): `max_len` rows of `row`
    /// bytes and the pooled indexer keys, each rounded up to a whole page,
    /// for every full-attention layer.  A paged pool rounds `max_len` up until
    /// a slot's bf16 rows are whole pages, and `max_groups` until its pooled
    /// keys are.
    fn want_slot(tc: &TextConfig, len: usize, dt: KvDtype, g: usize) -> u64 {
        let full = tc.layer_types.iter().filter(|t| t.as_str() == "full_attention").count();
        let (ratio, idx_dim) = (tc.indexer_compress_ratio, tc.indexer_head_dim);
        let row = dt.row_bytes(tc.num_key_value_heads, tc.head_dim()).unwrap();
        let bf16_row = tc.num_key_value_heads * tc.head_dim() * 2;
        let rows_unit = (1..).find(|n| (n * bf16_row).is_multiple_of(g)).unwrap();
        let groups_unit = (1..).find(|n| (n * idx_dim * 2).is_multiple_of(g)).unwrap();
        let max_len = len.div_ceil(rows_unit) * rows_unit;
        let max_groups = (max_len.div_ceil(ratio) + 1).div_ceil(groups_unit) * groups_unit;
        let kv_slice = (max_len * row).div_ceil(g) * g;
        let idx_slice = max_groups * idx_dim * 2;
        let page = |bytes: usize, slice: usize| (bytes.div_ceil(g) * g).min(slice);
        // at `end` = max_len the speculative pad rows are clamped to the slice
        let kv = page(max_len * row, kv_slice);
        let idx = page((max_len.div_ceil(ratio) + 1).min(max_groups) * idx_dim * 2, idx_slice);
        (full * (2 * kv + idx)) as u64
    }

    /// The pool's reachable maximum: every slot at `--max-len`, the MTP head's
    /// share included, and nothing at all for a dense pool.
    #[test]
    fn kv_pool_max_matches_formula() {
        let tc = real();
        const G: usize = 2 << 20;
        let mib = 1u64 << 20;
        // a dense pool has no budget to bound: its rows are in `device_bytes`
        assert_eq!(Qwen4Plan::new(&tc, &args(4, 10432)).unwrap().kv_pool_max(), 0);
        // 4 x 10432 rounds to max_len 12288: 260 MiB a slot, 286 MiB with the head
        let slot = want_slot(&tc, 10432, KvDtype::Bf16, G);
        assert_eq!(slot, 260 * mib);
        // what `memplan` prints as "one at max_len"
        assert_eq!(format!("{:.2}", memguard::gib(slot)), "0.25");
        assert_eq!(Qwen4Plan::new(&tc, &pooled(4, 10432, false)).unwrap().kv_pool_max(), 4 * 260 * mib);
        assert_eq!(Qwen4Plan::new(&tc, &pooled(4, 10432, true)).unwrap().kv_pool_max(), 4 * 286 * mib);
        // 32 x 131072: 2660 MiB a slot
        let slot = want_slot(&tc, 131072, KvDtype::Bf16, G);
        assert_eq!(slot, 2660 * mib);
        assert_eq!(format!("{:.2}", memguard::gib(slot)), "2.60");
        assert_eq!(Qwen4Plan::new(&tc, &pooled(32, 131072, false)).unwrap().kv_pool_max(), 32 * 2660 * mib);
        // fp8 rows in the same layout (the pooled `--kv-cache-dtype fp8` plan)
        let slot = want_slot(&tc, 131072, KvDtype::Fp8, G);
        assert_eq!(format!("{:.2}", memguard::gib(slot)), "1.39");
        let p = Qwen4Plan::new(&tc, &Qwen4PlanArgs { kv_dtype: KvDtype::Fp8, ..pooled(32, 131072, false) }).unwrap();
        assert_eq!(p.kv_pool_max(), 32 * slot);
        // the count is the cap below the reach, the reach above it
        assert_eq!(p.kv_counted(8 << 30), 8 << 30);
        assert_eq!(p.kv_counted(u64::MAX), p.kv_pool_max());
    }

    /// `engine_bytes` is the sum of its parts, and the message's three groups
    /// (`state`, `workspaces`, `drafter`) cover every one of them once.
    #[test]
    fn qwen4_plan_sums() {
        let tc = real();
        let p = Qwen4Plan::new(&tc, &args(4, 524288)).unwrap();
        let sum = p.state.device_bytes() as u64
            + p.ws + p.head_kv + p.mtp_ws + p.moe_ws + p.gdn_ws + p.qsa_ws + p.pinned + p.rope + p.snap_buf + p.drafter;
        assert_eq!(p.engine_bytes(), sum);
        assert_eq!(p.state.device_bytes() as u64 + p.workspaces() + p.drafter_bytes(), sum);
        // the MTP head: its KV rows are one layer of the trunk's per-token rows
        assert_eq!(p.head_kv, (p.state.per_slot_bytes().1 * 524288 / p.state.n_full) as u64 * 4);
        assert!(p.mtp_ws > 0 && p.mtp_rows == 2048);
        // without the head, neither its rows nor its workspace
        let q = Qwen4Plan::new(&tc, &Qwen4PlanArgs { mtp: false, ..args(4, 524288) }).unwrap();
        assert_eq!((q.head_kv, q.mtp_ws), (0, 0));
        assert_eq!(p.engine_bytes() - q.engine_bytes(), p.head_kv + p.mtp_ws);
        // a rotary table is two `max_len x 64` fp32 tables
        assert_eq!(p.rope, 2 * 524288 * 64 * 4);
        // pinned from the binary before the function moved here (its output at
        // row budget 16384, 4 slots x 128k reads 0.63, 0.27 and 0.51 GiB)
        let (moe, gdn, qsa, qsa_idx) = forward_workspaces(&tc, 16384, 4, 131072 / 4 + 1);
        assert_eq!((moe, gdn, qsa, qsa_idx), (672_503_040, 294_128_656, 547_655_936, 547_655_936));
    }

    /// The coded copy is counted only when it fits with the margin; a
    /// refusal never counts it.
    #[test]
    fn fit_boundary() {
        let tc = real();
        let p = Qwen4Plan::new(&tc, &args(4, 524288)).unwrap();
        let (coded, weights_left) = ((2.8 * (1u64 << 30) as f64) as u64, 60u64 << 30);
        let base = p.engine_bytes() + weights_left;
        let fit = |avail: u64, skip: bool| qwen4_fit(&p, 0, coded, weights_left, Some(avail), skip, "x");
        // the base fits exactly, the copy does not: it turns itself off
        assert_eq!(fit(base + memguard::MARGIN, false), Ok(0));
        // the copy fits too
        assert_eq!(fit(base + coded + memguard::MARGIN, false), Ok(coded));
        // one byte short of the base: refused, with the copy not counted
        let e = fit(base + memguard::MARGIN - 1, false).unwrap_err();
        assert!(e.contains("does not fit"), "{e}");
        assert!(e.contains(&format!("{:.1} GiB", memguard::gib(base))), "{e}");
        // `TENYAK_SKIP_MEMGUARD=1`: the same refusal passes
        assert!(fit(base + memguard::MARGIN - 1, true).is_ok());
        assert!(fit(0, true).is_ok());
        // no /proc/meminfo: nothing to compare against
        assert_eq!(qwen4_fit(&p, 0, coded, weights_left, None, false, "x"), Ok(coded));
        // a dense plan has no pool to bound: whatever budget is passed counts 0
        assert_eq!(qwen4_fit(&p, u64::MAX, 0, weights_left, Some(base + memguard::MARGIN), false, "x"), Ok(0));
        assert!(qwen4_fit(&p, u64::MAX, 0, weights_left, Some(base + memguard::MARGIN - 1), false, "x").is_err());

        // a pooled cache counts its budget, or all slots at max_len when the
        // pool cannot reach the cap
        let cap_below = Qwen4Plan::new(&tc, &pooled(32, 131072, false)).unwrap();
        let rest = cap_below.engine_bytes();
        assert!(cap_below.kv_pool_max() > 8 << 30, "32 x 131072 reaches past an 8 GiB cap");
        let fit = |avail: u64| qwen4_fit(&cap_below, 8 << 30, 0, 0, Some(avail), false, "x");
        assert_eq!(fit(rest + (8 << 30) + memguard::MARGIN), Ok(0));
        assert!(fit(rest + (8 << 30) + memguard::MARGIN - 1).is_err());
        // the cap is above the reach: the pool's maximum counts, and the cap is not in the sum
        let cap_above = Qwen4Plan::new(&tc, &pooled(4, 10432, false)).unwrap();
        let (rest, reach) = (cap_above.engine_bytes(), cap_above.kv_pool_max());
        assert!(reach < 64 << 30);
        let fit = |avail: u64| qwen4_fit(&cap_above, 64 << 30, 0, 0, Some(avail), false, "x");
        assert_eq!(fit(rest + reach + memguard::MARGIN), Ok(0));
        assert!(fit(rest + reach + memguard::MARGIN - 1).is_err());
        // no overflow at the top of the range
        assert_eq!(qwen4_fit(&cap_above, u64::MAX, 0, 0, Some(rest + reach + memguard::MARGIN), false, "x"), Ok(0));
        // the gate's `kvpoolcheck` shape: 4 x 10432, a 64 GiB cap, row budget
        // 512, the MTP head on, the weights already resident, 46 GiB available
        let gate = Qwen4Plan::new(&tc, &Qwen4PlanArgs { max_tokens: 512, ..pooled(4, 10432, true) }).unwrap();
        assert_eq!(qwen4_fit(&gate, 64 << 30, 0, 0, Some(46 << 30), false, "x"), Ok(0));
    }

    /// The refusal message's terms sum to the `needs` it prints; the KV cap
    /// (when the pool cannot reach it) and the coded copy are named outside
    /// the sum.
    #[test]
    fn refusal_message_sums() {
        let tc = real();
        let p = Qwen4Plan::new(&tc, &pooled(4, 10432, false)).unwrap();
        let (budget, coded, weights) = (64u64 << 30, (2.8 * (1u64 << 30) as f64) as u64, 60u64 << 30);
        let what = qwen4_what(&p, 4, 10432, budget, coded, weights);
        let e = qwen4_fit(&p, budget, coded, weights, Some(0), false, &what).unwrap_err();
        let term = |label: &str| -> f64 {
            let i = what.find(label).unwrap_or_else(|| panic!("{label} in {what}"));
            what[i + label.len()..].split(" GiB").next().unwrap().trim().parse().unwrap()
        };
        let sum = term("state ") + term("workspaces ") + term("drafter ") + term("KV budget ") + term("weights still to load ");
        let need: f64 = e.split("it needs ").nth(1).unwrap().split(" GiB").next().unwrap().parse().unwrap();
        // five terms rounded to 0.1 GiB
        assert!((sum - need).abs() <= 0.3, "{sum} against {need}: {e}");
        assert_eq!(term("KV budget "), format!("{:.1}", memguard::gib(p.kv_pool_max())).parse::<f64>().unwrap());
        // the cap is named, outside the sum
        assert!(what.contains("(all 4 slots at max_len; the cap is 64.0 GiB)"), "{what}");
        assert!(what.contains("the 2.8 GiB coded copy of the decode weights is not counted"), "{what}");
        // a cap the slots can reach counts in full, and says nothing
        let p = Qwen4Plan::new(&tc, &pooled(32, 131072, false)).unwrap();
        let what = qwen4_what(&p, 32, 131072, 8 << 30, 0, 0);
        assert!(what.contains("KV budget 8.0 GiB,"), "{what}");
        assert!(!what.contains("the cap is"), "{what}");
    }

    #[test]
    fn dflash_bytes_formula() {
        let dir = std::env::temp_dir().join(format!("tenyak-memplan-dflash-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // no weights: nothing to count
        assert_eq!(dflash_bytes_with(&dir, 16384, 4, 248320, false), None);
        assert_eq!(dflash_bytes_with(&dir.join("absent"), 16384, 4, 248320, false), None);
        std::fs::write(dir.join("x.safetensors"), vec![0u8; 1 << 20]).unwrap();
        std::fs::write(dir.join("config.json"), b"{}").unwrap(); // not a weight file
        let (slots, rows, vocab) = (4u64, 16384u64, 248320u64);
        let want = (1 << 20) + (10 << 20)                                        // file + the repacked `kv_all`
            + slots * 5 * (2048 + 64) * 512 * 2                                  // rings
            + rows * (5 * 2048 + 2048 + 5 * 512) * 2                             // taps
            + 8 * slots * vocab * 2;                                             // draft logits
        assert_eq!(dflash_bytes_with(&dir, 16384, 4, 248320, false), Some(want));
        // the fp8 copy: half the file plus the first 65536 `lm_head` rows, one byte each
        assert_eq!(
            dflash_bytes_with(&dir, 16384, 4, 248320, true),
            Some(want + (1 << 19) + 65536 * 2048)
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
