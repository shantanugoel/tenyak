//! The one memory plan for both models (issue #113): pure layouts, row
//! ledger, phases and policy, used by `Engine::build`, `memplan` and
//! `tenyak-serve`.
//!
//! The engine and the server project [`MemoryPlan`] (built by
//! [`MemoryPlan::build`]/[`MemoryPlan::check`]); the binary prints its static
//! and live report.  Nothing in the plan reads the environment, files, procfs,
//! CUDA or a mutable store: adapters in [`meta`] resolve those facts.

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_model::TextConfig;

use crate::forward::GDN_CHUNK_ROWS;
use crate::state::Qwen4StatePlan;

pub mod layout;
pub mod meta;
pub mod model;
pub mod plan;
pub mod report;

pub use crate::dense_kv::DenseKvConfig;
pub use crate::state::{DenseKvStatePlan, DenseKvStatePool};
pub use model::{
    AutoOff, CandidateCheck, CodedInfo, DflashInfo, DrafterInfo, EffectiveChoices, GranularitySource,
    InklingInfo, MemoryMinima, MemoryPlan, MemorySnapshot, PlanArch, PlanError, PlanInputs, PrefixInfo,
    Projections, QwenInfo, VisionInfo, WeightInfo,
};
pub use plan::{Ledger, Lifetime, Phase, PhaseKind, PlanBacking, PlannedRow, RowKind};

/// The VMM mapping granularity `memplan` plans a pooled KV cache with: 2 MiB,
/// GB10's (see [`crate::state::Qwen4StatePool::paged_layout`]).  The binary takes
/// no driver query so that it never touches the GPU; the engine's own check
/// asks the driver.
pub const PLAN_VMM_GRANULARITY: usize = 2 << 20;

/// The per-forward workspaces `Qwen4Runner::build` allocates *outside*
/// `Qwen4Workspace`: the MoE grouped-GEMM scratch, the GDN chunk pre-pass and the
/// QSA workspace (`qsa_ws` = the larger of the indexer's row-batched score
/// buffer and the attention's split-K scratch; the indexer's part is returned
/// too).  Pure: no GPU, no allocation.
pub fn forward_workspaces(
    tc: &TextConfig,
    max_tokens: usize,
    slots: usize,
    max_groups: usize,
) -> Result<(u64, u64, u64, u64), String> {
    let moe = tenyak_cuda::kernels::moe_workspace_bytes(
        max_tokens,
        tc.num_experts,
        tc.num_experts_per_tok,
        tc.hidden_size,
        tc.moe_intermediate_size,
    ) as u64;
    // one spare chunk per slot: chunks restart at every sequence's segment of a call
    let gdn_rows = slots
        .checked_mul(GDN_CHUNK_ROWS)
        .and_then(|v| max_tokens.checked_add(v))
        .ok_or("gdn workspace rows overflow usize")?;
    let gdn = tenyak_cuda::kernels::gdn_chunk_workspace_bytes_ex(
        gdn_rows,
        tc.linear_num_value_heads,
        GDN_CHUNK_ROWS,
    ) as u64;
    let qsa_idx = tenyak_cuda::kernels::qsa_indexer_workspace_bytes(max_tokens, slots, max_groups) as u64;
    let budget_rows = tc
        .indexer_budget
        .checked_add(tc.indexer_compress_ratio)
        .and_then(|v| v.checked_sub(1))
        .ok_or("indexer budget rows overflow usize")?;
    let qsa_attn = tenyak_cuda::kernels::qsa_attention_workspace_bytes(
        max_tokens,
        slots,
        tc.num_attention_heads,
        tc.num_key_value_heads,
        tc.head_dim(),
        budget_rows,
    ) as u64;
    let qsa = qsa_idx.max(qsa_attn);
    Ok((moe.max(256), gdn.max(256), qsa.max(256), qsa_idx))
}

/// Pinned n-gram staging: `max_tokens x ngram_heads() x row_bytes x layers`.
/// The row size comes from the store when it has an n-gram table (128 dims x
/// 2 B); without one it is 0 and this is the 4096-byte floor.
pub fn pinned_bytes(tc: &TextConfig, max_tokens: usize, ngram_row_bytes: usize) -> Result<u64, String> {
    let mut bytes = max_tokens as u64;
    for (value, what) in [
        (tc.ngram_heads() as u64, "pinned n-gram bytes"),
        (ngram_row_bytes as u64, "pinned n-gram bytes"),
        (tc.ple_layer_ids.len().max(1) as u64, "pinned n-gram bytes"),
    ] {
        bytes = bytes
            .checked_mul(value)
            .ok_or_else(|| format!("{what} overflow u64"))?;
    }
    Ok(bytes.max(4096))
}

/// What one slot of a pooled KV cache maps when it holds `end` rows: the
/// trunk's [`Qwen4StatePlan::kv_fresh`] plus the MTP head's share of it (the head
/// is one layer, `n_full` of them make the trunk), 0 without the head.
/// 0 for a dense pool (its rows are in `device_bytes`).
pub fn kv_at(pool: &Qwen4StatePlan, mtp: bool, end: usize) -> Result<u64, String> {
    let fresh = u64::try_from(pool.kv_fresh(end)).map_err(|_| "KV fresh bytes exceed u64".to_string())?;
    if mtp {
        let share = fresh / pool.n_full.max(1) as u64;
        fresh.checked_add(share).ok_or_else(|| "KV bytes overflow u64".to_string())
    } else {
        Ok(fresh)
    }
}

/// The runner's own buffers, outside `Qwen4Workspace` and `Qwen4StatePool`, in the order
/// `Qwen4Runner::build` allocates them: one fp32 `A_log`/`dt_bias` pair per
/// DeltaNet layer that has one (`gdn_layers`, `8 * Hv` bytes each), the MoE
/// grouped-GEMM scratch, the GDN chunk pre-pass, the shared QSA workspace and
/// the pinned n-gram staging.  Pure: no GPU, no allocation.
pub fn forward_rows(
    tc: &TextConfig,
    max_tokens: usize,
    slots: usize,
    max_groups: usize,
    ngram_row_bytes: usize,
    gdn_layers: &[usize],
) -> Result<BufTable, String> {
    let (moe, gdn, qsa, _) = forward_workspaces(tc, max_tokens, slots, max_groups)?;
    let mut table = BufTable::new("qwen4 runner");
    for &l in gdn_layers {
        let bytes = tc
            .linear_num_value_heads
            .checked_mul(8)
            .ok_or("gdn parameter bytes overflow usize")?;
        table.push(BufRow::device_at("gdn_params", l, bytes));
    }
    let to_usize = |v: u64, what: &str| usize::try_from(v).map_err(|_| format!("{what} exceeds usize"));
    table.push(BufRow::device("moe_ws", to_usize(moe, "moe_ws")?));
    table.push(BufRow::device("gdn_ws", to_usize(gdn, "gdn_ws")?));
    table.push(BufRow::device("qsa_ws", to_usize(qsa, "qsa_ws")?));
    let pinned = pinned_bytes(tc, max_tokens, ngram_row_bytes)?;
    table.push(BufRow::pinned("pinned", to_usize(pinned, "pinned bytes")?));
    Ok(table)
}

/// Rows of the MTP head's own `Qwen4Workspace` (`MtpHead::new`, as
/// `Qwen4Runner::build` calls it): `max_tokens.clamp(8, 2048)`.
pub fn mtp_rows(max_tokens: usize) -> usize {
    max_tokens.clamp(8, 2048)
}

/// [`kv_at`] over the design's state plan: what a pooled KV cache can ever
/// map (0 for a dense pool).
pub fn kv_pool_max_for(state: &Qwen4StatePlan, mtp: bool) -> Result<u64, String> {
    if !state.paged {
        return Ok(0);
    }
    let per_slot = kv_at(state, mtp, state.max_len)?;
    (state.slots as u64)
        .checked_mul(per_slot)
        .ok_or_else(|| "KV pool reach overflows u64".to_string())
}

/// The `--kv-cache-gb` budget clamped to the reachable maximum: a cap above the
/// reach is a ceiling the pool never hits.
pub fn kv_counted_for(state: &Qwen4StatePlan, mtp: bool, kv_budget: u64) -> Result<u64, String> {
    Ok(kv_budget.min(kv_pool_max_for(state, mtp)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testcfg::real;
    use tenyak_cuda::bufspec::{check_drift, BufBacking, BufObservation, BufRow, BufSpec};
    use tenyak_cuda::kernels::KvDtype;
    use tenyak_cuda::bufspec::BufSpecError;

    #[test]
    fn the_gdn_workspace_is_sized_in_chunks_of_the_launched_size() {
        let tc = real();
        assert_eq!(tc.linear_num_value_heads, 32);
        let gdn = |tokens, slots| forward_workspaces(&tc, tokens, slots, 1).map(|w| w.1);
        // header 16 * ceil((1 + 3 rows) / 4) plus 303,104 bytes per chunk of 32 rows,
        // rows = tokens + 32 slots
        for (tokens, one, four) in [
            (31, 606_976, 1_517_440),
            (32, 606_992, 1_517_456),
            (33, 910_096, 1_820_560),
            (63, 910_464, 1_820_928),
            (64, 910_480, 1_820_944),
            (65, 1_213_584, 2_124_048),
        ] {
            assert_eq!((gdn(tokens, 1), gdn(tokens, 4)), (Ok(one), Ok(four)), "tokens={tokens}");
        }
        assert_eq!(gdn(16384, 4), Ok(156_599_824), "the real preset");
        assert!(gdn(16, usize::MAX).unwrap_err().contains("gdn workspace rows"), "overflow");
    }

    #[test]
    fn bufspec_forward_rows() {
        let tc = real();
        let hv = tc.linear_num_value_heads;
        for (tokens, slots, groups, ngram) in [
            (16384usize, 4usize, 131072 / 4 + 1, 256usize),
            (512, 4, 8192, 256),
            (16384, 1, 1, 0),
            (1, 0, 0, 0),
        ] {
            let ctx = format!("tokens={tokens} slots={slots} groups={groups} ngram={ngram}");
            let layers: Vec<usize> = (0..tc.num_hidden_layers).filter(|l| !tc.is_full_attention(*l)).collect();
            let table = forward_rows(&tc, tokens, slots, groups, ngram, &layers).unwrap();
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let (moe, gdn, qsa, _) = forward_workspaces(&tc, tokens, slots, groups).unwrap();
            assert_eq!(table.total(BufBacking::Pinned).unwrap(), pinned_bytes(&tc, tokens, ngram).unwrap() as usize, "{ctx}");
            assert_eq!(
                table.total(BufBacking::Device).unwrap(),
                layers.len() * 8 * hv + (moe + gdn + qsa) as usize,
                "{ctx}"
            );
            assert_eq!(table.committed().unwrap(), table.total(BufBacking::Device).unwrap(), "{ctx}");
            if ngram == 0 {
                assert_eq!(table.total(BufBacking::Pinned).unwrap(), 4096, "{ctx}");
            }
            let r = table.rows();
            assert_eq!(r.len(), layers.len() + 4, "{ctx}");
            for (row, l) in r.iter().zip(&layers) {
                assert_eq!(row.key(), ("gdn_params", Some(*l)), "{ctx}");
                assert_eq!(row.spec.bytes, 8 * hv, "{ctx}");
            }
            let names: Vec<&str> = r[layers.len()..].iter().map(|row| row.spec.name).collect();
            assert_eq!(names, ["moe_ws", "gdn_ws", "qsa_ws", "pinned"], "{ctx}");
        }
    }

    #[test]
    fn bufspec_kv_helpers_are_pure() {
        let tc = real();
        const G: usize = 2 << 20;
        let mib = 1u64 << 20;
        let p = Qwen4StatePlan::with_granularity(&tc, 4, 10432, true, KvDtype::Bf16, G).unwrap();
        let reach = kv_pool_max_for(&p, false).unwrap();
        assert_eq!(reach, 4 * 260 * mib);
        assert_eq!(kv_pool_max_for(&p, true).unwrap(), 4 * 286 * mib);
        assert_eq!(kv_counted_for(&p, false, reach - 1).unwrap(), reach - 1);
        assert_eq!(kv_counted_for(&p, false, reach).unwrap(), reach);
        assert_eq!(kv_counted_for(&p, false, reach + 1).unwrap(), reach);
        assert_eq!(kv_counted_for(&p, false, u64::MAX).unwrap(), reach);
        let d = Qwen4StatePlan::with_granularity(&tc, 4, 10432, false, KvDtype::Bf16, 1).unwrap();
        assert_eq!(kv_pool_max_for(&d, true).unwrap(), 0);
        assert_eq!(kv_counted_for(&d, true, u64::MAX).unwrap(), 0);
        let q = Qwen4StatePlan::with_granularity(&tc, 32, 131072, true, KvDtype::Fp8, G).unwrap();
        assert!(kv_pool_max_for(&q, false).unwrap() > 8 << 30);
        assert_eq!(kv_counted_for(&q, false, 8 << 30).unwrap(), 8 << 30);
        assert_eq!(kv_counted_for(&q, false, u64::MAX).unwrap(), kv_pool_max_for(&q, false).unwrap());
    }

    #[test]
    fn bufspec_rejects_size_drift() {
        let at = |n: usize| (0x1000usize + n) as *mut std::ffi::c_void;
        let rows = vec![
            BufRow::device("ple_val", 256),
            BufRow::device("ple_key", 128),
            BufRow::alias("ple_conv_out", BufBacking::Device, "ple_key", 128),
            BufRow::device("hidden", 64),
            BufRow::device("normed", 64),
            BufRow::device_at("kv_k", 0, 32),
            BufRow::device_at("kv_k", 1, 32),
            BufRow::device_at("idx_k", 0, 32),
        ];
        let observed = vec![
            BufObservation::root("ple_val", None, BufBacking::Device, 256, at(0)),
            BufObservation::root("ple_key", None, BufBacking::Device, 128, at(256)),
            BufObservation::view("ple_conv_out", None, BufBacking::Device, 128, at(256), ("ple_key", None)),
            BufObservation::root("hidden", None, BufBacking::Device, 64, at(384)),
            BufObservation::root("normed", None, BufBacking::Device, 64, at(448)),
            BufObservation::root("kv_k", Some(0), BufBacking::Device, 32, at(512)),
            BufObservation::root("kv_k", Some(1), BufBacking::Device, 32, at(544)),
            BufObservation::root("idx_k", Some(0), BufBacking::Device, 32, at(576)),
        ];
        check_drift("qwen4 workspace", &rows, &observed).unwrap();
        BufTable::from_rows("qwen4 workspace", rows.clone()).validate().unwrap();

        let refused = |rows: &[BufRow], what: &str| {
            let e = check_drift("qwen4 workspace", rows, &observed).expect_err(what);
            assert_eq!(e.owner, "qwen4 workspace", "{what}: {e}");
            e
        };
        let mut r = rows.clone();
        r[1].spec.bytes += 1;
        let e = refused(&r, "ple_key +1");
        assert_eq!(e.key, Some(("ple_key", None)), "{e}");
        assert!(e.message.contains("expected 129 bytes, allocated 128"), "{e}");
        let mut r = rows.clone();
        r.swap(3, 4);
        let e = refused(&r, "equal-size swap");
        assert_eq!(e.key, Some(("normed", None)), "{e}");
        assert!(e.message.contains("found hidden"), "{e}");
        let mut r = rows.clone();
        r[2].spec.alias_of = Some("ple_val");
        let e = refused(&r, "misbound alias");
        assert_eq!(e.key, Some(("ple_conv_out", None)), "{e}");
        assert!(e.message.contains("ple_val") && e.message.contains("ple_key"), "{e}");
        let mut o = observed.clone();
        o.pop();
        let e = check_drift("qwen4 workspace", &rows, &o).unwrap_err();
        assert!(e.message.contains("the table has 8 rows, the allocation has 7"), "{e}");
        let mut o = observed.clone();
        o.push(BufObservation::root("extra", None, BufBacking::Device, 1, at(1024)));
        let e = check_drift("qwen4 workspace", &rows, &o).unwrap_err();
        assert_eq!(e.key, Some(("extra", None)), "{e}");
        let mut r = rows.clone();
        r.push(BufRow::device("hidden", 64));
        let e = BufTable::from_rows("qwen4 workspace", r).validate().unwrap_err();
        assert!(e.message.contains("duplicate"), "{e}");
        let _: Option<BufSpecError> = None;
        let _: Option<BufSpec> = None;
    }
}

#[cfg(test)]
mod pinned_tests;
