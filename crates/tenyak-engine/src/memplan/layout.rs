//! Pure architecture layouts for the one memory plan (issue #113).
//!
//! Every row comes from the planners' own tables (`BufTable`s or the extracted
//! size helpers); nothing here allocates, queries CUDA or reads the
//! environment.

use tenyak_cuda::bufspec::{BufBacking, BufRow, BufTable};

use crate::arch::qwen4::mtp::mtp_head_specs;
use crate::dflash::dflash_rows;
use crate::memplan::model::{CandidateKind, PlanArch, PlanError, PlanInputs};
use crate::memplan::plan::{
    make_phase, make_substep, Confidence, Ledger, Lifetime, Phase, PhaseKind, PlanBacking, PlannedRow, RowKind,
};
use crate::memplan::{forward_rows, mtp_rows};
use crate::prefix;
use crate::runner::inkling2::{
    self as inkling_runner, workspace_rows as inkling_workspace_rows, Inkling2StatePlan,
};
use crate::state::{self, StatePlan};
use crate::vision::TowerConfig;
use crate::workspace::WorkspaceSizes;

const STAGE_BYTES: u64 = 16 << 20;
const DIRECT_ALIGN: u64 = 4096;
const STAGE_BUF_BYTES: u64 = STAGE_BYTES + 2 * DIRECT_ALIGN;

/// Facts the projections and rechecks need after the ledger and required
/// phases are built.  Row ids stay valid when the ledger's rows move into
/// `MemoryPlan::rows`.
#[derive(Clone, Debug, Default)]
pub struct LayoutFacts {
    pub ledger: Ledger,
    pub phases: Vec<Phase>,
    pub layout_max_len: usize,
    /// Bytes of the baseline required substep (for incremental demand).
    pub base_bytes: u64,
    /// Historical total-based subtotal `H` without optional slab/RAM.
    pub historical_base: u64,
    /// Qwen/Inkling warmer claim without the coded slab.
    pub warm_claim_without_slab: u64,
    /// Reachable/counted pooled KV bytes (0 for dense).
    pub kv_counted: u64,
    /// Required peak `P` (bytes).
    pub required_peak: u64,
    /// Required rows live at packing (workers gone: foreground TLS kept).
    pub pack_base_bytes: u64,
    /// Required rows live when the prefix RAM arena may be allocated.
    pub ram_base_bytes: u64,
    /// Dense-only slab bytes and total packer rows (slab + scratch + pinned).
    pub dense_slab_bytes: u64,
    pub dense_pack_bytes: u64,
    /// Maximum future required-lazy increment over the attached steady rows.
    pub lazy_extra_bytes: u64,
    /// Full (dense + HC) slab bytes and total packer rows.
    pub both_slab_bytes: u64,
    pub both_pack_bytes: u64,
    pub prefix_snapshot_seg: u64,
    pub prefix_snapshot_bytes: u64,
    pub disk_ring_bytes: u64,
    pub ram_store_max: u64,
    pub prefix_info: Option<crate::memplan::model::PrefixInfo>,
    pub warmable_for_coding: u64,
}

impl LayoutFacts {
    pub fn selected_slab_bytes(&self, hc: bool) -> u64 {
        if hc {
            self.both_slab_bytes
        } else {
            self.dense_slab_bytes
        }
    }

    pub fn dense_pack_bytes(&self) -> u64 {
        self.dense_pack_bytes
    }

    pub fn hc_pack_bytes(&self) -> u64 {
        self.both_pack_bytes
    }

    pub fn ram_attach_bytes(&self) -> u64 {
        self.ram_base_bytes
    }

    /// Whole-machine peak of an optional candidate (bytes, before allowance
    /// and optional floor): the maximum of the required peak, the pack peak
    /// with its slab/scratch, and (when a RAM arena is selected) the attach
    /// and pack peaks with the arena.
    pub fn candidate_peak(&self, kind: CandidateKind, ram: u64) -> u64 {
        let pack = match kind {
            CandidateKind::Dense => self.pack_base_bytes.saturating_add(self.dense_pack_bytes),
            CandidateKind::Hc => self.pack_base_bytes.saturating_add(self.both_pack_bytes),
            CandidateKind::Ram => self.pack_base_bytes,
        };
        let mut p = self.required_peak.max(pack);
        if ram > 0 {
            p = p.max(self.ram_base_bytes.saturating_add(ram));
            p = p.max(pack.saturating_add(ram));
        }
        p
    }

    pub fn effective_peak(&self, dense: bool, hc: bool, ram: u64) -> u64 {
        let kind = if hc {
            CandidateKind::Hc
        } else if dense {
            CandidateKind::Dense
        } else {
            CandidateKind::Ram
        };
        self.candidate_peak(kind, ram)
    }
}

/// Build the pure layout for the model described by `inputs`.
pub fn build_layout(inputs: &PlanInputs) -> Result<LayoutFacts, PlanError> {
    if inputs.slots > 1_000_000 || inputs.max_len > 1 << 30 || inputs.max_tokens > 1 << 30 {
        return Err(PlanError::Invalid("plan dimensions are out of range".into()));
    }
    match inputs.arch {
        PlanArch::Qwen4Moe => build_qwen(inputs),
        PlanArch::Inkling2Loop => build_inkling(inputs),
    }
}

fn push_from_row(
    ledger: &mut Ledger,
    owner: &'static str,
    row: &BufRow,
    index: Option<usize>,
    lifetime: Lifetime,
    kind: RowKind,
    historical: bool,
    transient: bool,
) -> usize {
    let alias_of = row.spec.alias_of.map(|r| (r, row.index));
    ledger.push(PlannedRow {
        owner,
        name: row.spec.name,
        index: index.or(row.index),
        backing: row.backing.into(),
        alias_of,
        bytes: row.spec.bytes as u64,
        count: 1,
        stride_bytes: 0,
        lifetime,
        kind,
        historical: historical && !row.is_alias() && PlanBacking::from(row.backing).is_committed(),
        transient,
        confidence: Confidence::Exact,
    })
}

fn variant(base: &[usize], remove: &[usize], add: &[usize]) -> Vec<usize> {
    let rm: std::collections::HashSet<usize> = remove.iter().copied().collect();
    let mut v: Vec<usize> = base.iter().copied().filter(|id| !rm.contains(id)).collect();
    for &a in add {
        if !v.contains(&a) {
            v.push(a);
        }
    }
    v
}

fn historical_base(ledger: &Ledger) -> Result<u64, String> {
    let mut sum = 0u64;
    for r in &ledger.rows {
        if r.historical && r.kind == RowKind::Required && !r.transient {
            sum = sum.checked_add(r.charge()?).ok_or("historical subtotal overflows u64")?;
        }
    }
    Ok(sum)
}

fn staging_rows(
    ledger: &mut Ledger,
    inputs: &PlanInputs,
) -> (Vec<usize>, Vec<usize>) {
    if inputs.weights.imported || inputs.weights.warmable == 0 {
        return (Vec::new(), Vec::new());
    }
    let worker_pairs = if inputs.warm_mode == 1 { inputs.warm_threads.max(1) } else { 0 };
    let mut w = Vec::new();
    if worker_pairs > 0 {
        let id = ledger.add(
            "store thread staging",
            "stage",
            PlanBacking::Pinned,
            STAGE_BUF_BYTES,
            (worker_pairs * 2) as u64,
            STAGE_BUF_BYTES,
            Lifetime::Warm,
            RowKind::Required,
            false,
            false,
        );
        w.push(id);
    }
    let fg = ledger.add(
        "store thread staging",
        "stage",
        PlanBacking::Pinned,
        STAGE_BUF_BYTES,
        2,
        STAGE_BUF_BYTES,
        Lifetime::Warm,
        RowKind::Required,
        false,
        false,
    );
    (w, vec![fg])
}

fn add_pre_prefix(
    ledger: &mut Ledger,
    inputs: &PlanInputs,
    snapshot_raw: u64,
) -> Result<(Vec<usize>, Vec<usize>, u64, u64, u64), String> {
    let mut pre = Vec::new();
    let mut ring = Vec::new();
    let mut pre_seg = 0u64;
    let mut pre_bytes = 0u64;
    let mut ring_bytes = 0u64;
    let Some(p) = inputs.prefix.as_ref() else {
        return Ok((pre, ring, pre_seg, pre_bytes, ring_bytes));
    };
    if p.checkpoints > 0 && inputs.slots > 0 && snapshot_raw > 0 {
        let seg = snapshot_raw.next_multiple_of(256);
        let count = (p.checkpoints * inputs.slots) as u64;
        pre_seg = seg;
        pre_bytes = seg.checked_mul(count).ok_or("prefix snapshot bytes overflow")?;
        let id = ledger.add(
            "prefix cache",
            "snapshot",
            PlanBacking::Device,
            seg,
            count,
            seg,
            Lifetime::Steady,
            RowKind::Required,
            true,
            false,
        );
        pre.push(id);
    }
    if p.disk_dir {
        let slot_bytes: u64 = if p.disk_budget < (512u64 << 20) {
            4 << 20
        } else {
            64 << 20
        };
        ring_bytes = slot_bytes * 4;
        let id = ledger.add(
            "prefix disk ring",
            "staging",
            PlanBacking::Pinned,
            slot_bytes,
            4,
            slot_bytes,
            Lifetime::Steady,
            RowKind::Required,
            false,
            false,
        );
        ring.push(id);
    }
    Ok((pre, ring, pre_seg, pre_bytes, ring_bytes))
}

fn add_packer_rows(
    ledger: &mut Ledger,
    rows: &[BufRow],
) -> Result<(Vec<usize>, u64, u64), String> {
    let mut ids = Vec::new();
    let mut slab = 0u64;
    let mut total = 0u64;
    for row in rows {
        if row.is_alias() {
            continue;
        }
        let kind = if row.spec.name == "slab" {
            RowKind::OptionalDense
        } else {
            RowKind::OptionalScratch
        };
        let bytes = row.spec.bytes as u64;
        if row.spec.name == "slab" {
            slab = bytes;
        }
        total = total.checked_add(bytes).ok_or("coded packer bytes overflow")?;
        let id = ledger.push(PlannedRow {
            owner: "coded packer",
            name: row.spec.name,
            index: row.index,
            backing: row.backing.into(),
            alias_of: None,
            bytes,
            count: 1,
            stride_bytes: 0,
            lifetime: Lifetime::Warm,
            kind,
            historical: false,
            transient: false,
            confidence: Confidence::Exact,
        });
        ids.push(id);
    }
    Ok((ids, slab, total))
}

fn phase_by_peak(mut phases: Vec<Phase>, required_peak: &mut u64) -> Result<Vec<Phase>, String> {
    for p in &phases {
        if p.peak_bytes > *required_peak {
            *required_peak = p.peak_bytes;
        }
    }
    if phases.len() != 4 {
        return Err("plan must have four phases".into());
    }
    phases.sort_by_key(|p| PhaseKind::ALL.iter().position(|&k| k == p.kind).unwrap_or(9));
    Ok(phases)
}

// ------------------------------------------------------------------ Qwen4

fn qwen_snapshot_head_bytes(cfg: &tenyak_model::TextConfig) -> u64 {
    let ratio = cfg.indexer_compress_ratio;
    (ratio * cfg.indexer_head_dim * 2 + ratio * 4 + 12 + (cfg.hc_count + 1) * cfg.hidden_size * 2) as u64
}

fn build_qwen(inputs: &PlanInputs) -> Result<LayoutFacts, PlanError> {
    let qinfo = inputs
        .qwen
        .as_ref()
        .ok_or_else(|| PlanError::Invalid("Qwen4 plan needs QwenInfo".into()))?;
    let cfg = &qinfo.cfg;
    let slots = inputs.slots;
    let max_tokens = inputs.max_tokens;
    let logits_rows = inputs.logits_rows;
    let paged = inputs.kv_pool.is_some();
    if paged && inputs.granularity == 0 {
        return Err(PlanError::Invalid("paged KV cache needs a VMM granularity".into()));
    }
    let g = if paged { inputs.granularity as usize } else { 1 };
    let state_plan = StatePlan::with_granularity(cfg, slots, inputs.max_len, paged, inputs.kv_dtype, g)
        .map_err(PlanError::Invalid)?;
    let layout_max_len = state_plan.max_len;
    let mtp = inputs.mtp_built() && qinfo.has_mtp;
    if mtp && cfg.mtp_num_hidden_layers.unwrap_or(0) == 0 {
        return Err(PlanError::Invalid("MTP requested on a checkpoint without a head".into()));
    }
    let dflash = inputs.dflash();
    let speculative = mtp || dflash.is_some();
    let mut ledger = Ledger::new();

    // weights (remaining after resident credit)
    let remaining = inputs.weights.warmable.saturating_sub(inputs.weights.resident);
    let weights_id = ledger.add(
        "model weights",
        "weights",
        PlanBacking::Device,
        remaining,
        1,
        0,
        Lifetime::Boot,
        RowKind::Required,
        true,
        false,
    );

    // state rows
    let state_table = BufTable::from_array("qwen4 state", state_plan.specs());
    let mut state_ids = ledger
        .add_table("qwen4 state", &state_table, Lifetime::Boot, RowKind::Required, false, |_| true)
        .map_err(PlanError::Invalid)?;
    let kv_pool_cap = inputs.kv_pool.unwrap_or(0);
    let kv_counted = if paged {
        crate::memplan::kv_counted_for(&state_plan, mtp, kv_pool_cap)
    } else {
        0
    };
    if paged && kv_counted > 0 {
        let id = ledger.add(
            "qwen4 kv pool",
            "mapped_reachable",
            PlanBacking::Map,
            kv_counted,
            1,
            0,
            Lifetime::Boot,
            RowKind::Required,
            true,
            false,
        );
        state_ids.push(id);
    }

    // workspace rows
    let ws_sizes = WorkspaceSizes::new(cfg, max_tokens, logits_rows);
    let ws_table = BufTable::from_array("qwen4 workspace", ws_sizes.specs());
    let ws_device = ws_table.total(BufBacking::Device).map(|v| v as u64).unwrap_or(0);
    let ws_ids = ledger
        .add_table("qwen4 workspace", &ws_table, Lifetime::Boot, RowKind::Required, false, |_| true)
        .map_err(PlanError::Invalid)?;

    // runner forward rows
    let fwd_table = forward_rows(cfg, max_tokens, slots, state_plan.max_groups, qinfo.ngram_row_bytes, &qinfo.gdn_layers);
    let fwd_ids = ledger
        .add_table(
            "qwen4 runner",
            &fwd_table,
            Lifetime::Boot,
            RowKind::Required,
            false,
            |row| row.spec.name != "gdn_params",
        )
        .map_err(PlanError::Invalid)?;

    // rotary table (initial)
    let rope_table = BufTable::from_array(
        "rope table",
        crate::rope::RopeTable::specs(cfg, layout_max_len, 0).map_err(PlanError::Invalid)?,
    );
    let rope_old_ids = ledger
        .add_table("rope table", &rope_table, Lifetime::Boot, RowKind::Required, false, |_| true)
        .map_err(PlanError::Invalid)?;

    // rollback snapshot (initial one segment)
    let head_bytes = if mtp { qwen_snapshot_head_bytes(cfg) } else { 0 };
    let raw_snap = if slots == 0 { 0 } else { state_plan.snapshot_bytes() as u64 + head_bytes };
    let snap_seg = if raw_snap == 0 { 0 } else { raw_snap.max(4).next_multiple_of(256) };
    let snap_init_id = if snap_seg > 0 {
        Some(ledger.add(
            "rollback snapshot",
            "snap_buf",
            PlanBacking::Device,
            snap_seg,
            1,
            0,
            Lifetime::Boot,
            RowKind::Required,
            true,
            false,
        ))
    } else {
        None
    };

    // drafter rows
    let mut drafter_complete_ids: Vec<usize> = Vec::new();
    let mut drafter_w_ids: Vec<usize> = Vec::new();
    let mut upload_host_ids: Vec<usize> = Vec::new();
    if let Some(df) = dflash {
        let table = dflash_rows(df.packed_len as usize, df.fp8, slots, max_tokens, cfg.vocab_size);
        if !table.is_empty() && table.total(BufBacking::Device).is_err() {
            return Err(PlanError::Invalid("DFlash2 rows overflow".into()));
        }
        let ids = ledger
            .add_table(
                "dflash drafter",
                &table,
                Lifetime::Boot,
                RowKind::Required,
                false,
                |_| true,
            )
            .map_err(PlanError::Invalid)?;
        for &id in &ids {
            let r = &ledger.rows[id];
            if r.name == "w" || r.name == "wq" {
                drafter_w_ids.push(id);
            }
        }
        drafter_complete_ids = ids;
        let file_id = ledger.push(PlannedRow {
            owner: "dflash upload",
            name: "file",
            index: None,
            backing: PlanBacking::Host,
            alias_of: None,
            bytes: df.file_len,
            count: 1,
            stride_bytes: 0,
            lifetime: Lifetime::Boot,
            kind: RowKind::Required,
            historical: false,
            transient: true,
            confidence: Confidence::Exact,
        });
        let host_id = ledger.push(PlannedRow {
            owner: "dflash upload",
            name: "packed_host",
            index: None,
            backing: PlanBacking::Host,
            alias_of: None,
            bytes: df.packed_len,
            count: 1,
            stride_bytes: 0,
            lifetime: Lifetime::Boot,
            kind: RowKind::Required,
            historical: false,
            transient: true,
            confidence: Confidence::Exact,
        });
        upload_host_ids.push(file_id);
        upload_host_ids.push(host_id);
    } else if mtp {
        let mrows = mtp_rows(max_tokens);
        let slices = state_plan.qsa_slices();
        let bank_table = BufTable::from_array(
            "qwen4 mtp state",
            state::qsa_rows(&slices, 1, slots, paged, g),
        );
        let bank_ids = ledger
            .add_table(
                "qwen4 mtp state",
                &bank_table,
                Lifetime::Boot,
                RowKind::Required,
                false,
                |_| true,
            )
            .map_err(PlanError::Invalid)?;
        let mws_sizes = WorkspaceSizes::new(cfg, mrows, mrows.min(256));
        let mws_table = BufTable::from_array("qwen4 mtp workspace", mws_sizes.specs());
        let mws_ids = ledger
            .add_table(
                "qwen4 mtp workspace",
                &mws_table,
                Lifetime::Boot,
                RowKind::Required,
                false,
                |_| true,
            )
            .map_err(PlanError::Invalid)?;
        let head_table = mtp_head_specs(cfg, slots, mrows, mrows);
        let head_ids = ledger
            .add_table(
                "mtp head",
                &head_table,
                Lifetime::Boot,
                RowKind::Required,
                false,
                |_| true,
            )
            .map_err(PlanError::Invalid)?;
        drafter_complete_ids.extend(bank_ids);
        drafter_complete_ids.extend(mws_ids);
        drafter_complete_ids.extend(head_ids);
    }

    // cuBLASLt workspace + initial logits staging
    let lt_table = tenyak_cuda::Lt::specs(64).ok_or_else(|| PlanError::Invalid("Lt(64) overflow".into()))?;
    let lt_ids = ledger
        .add_table("lt workspace", &lt_table, Lifetime::Boot, RowKind::Required, false, |_| false)
        .map_err(PlanError::Invalid)?;
    let init_stage_id = ledger.add(
        "logits staging",
        "logits_stage",
        PlanBacking::Pinned,
        4096,
        1,
        0,
        Lifetime::Boot,
        RowKind::Required,
        false,
        false,
    );

    let (worker_stage_ids, fg_stage_ids) = staging_rows(&mut ledger, inputs);
    let mut staging_ids = worker_stage_ids.clone();
    staging_ids.extend(fg_stage_ids.iter().copied());

    // vision workspace + rope growth
    let mut vision_ws_ids = Vec::new();
    let mut vision_rope_ids = Vec::new();
    let mut vision_zeros_id = None;
    let vision_enabled = inputs.vision.is_some();
    if let Some(vinfo) = inputs.vision {
        let vcfg = qinfo
            .vision
            .as_ref()
            .ok_or_else(|| PlanError::Invalid("vision requested but the checkpoint has no vision_config".into()))?;
        let tcfg = TowerConfig::from_config(vcfg).map_err(PlanError::Invalid)?;
        let ws_rows = crate::vision::VisionWorkspace::specs(&tcfg, vinfo.max_patches);
        let vt = BufTable::from_rows("vision workspace", ws_rows);
        vision_ws_ids = ledger
            .add_table(
                "vision workspace",
                &vt,
                Lifetime::Steady,
                RowKind::Required,
                false,
                |_| false,
            )
            .map_err(PlanError::Invalid)?;
        let merge = tcfg.spatial_merge_size.max(1);
        let cap = qinfo
            .mrope_pool
            .unwrap_or_else(|| slots.saturating_mul((vinfo.max_patches.max(1) / (merge * merge)).max(1)));
        let grown = BufTable::from_array(
            "rope table (vision)",
            crate::rope::RopeTable::specs(cfg, layout_max_len, cap).map_err(PlanError::Invalid)?,
        );
        vision_rope_ids = ledger
            .add_table(
                "rope table",
                &grown,
                Lifetime::Steady,
                RowKind::Required,
                false,
                |_| false,
            )
            .map_err(PlanError::Invalid)?;
        let zeros = (cap as u64)
            .checked_mul(cfg.rotary_dim() as u64)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| PlanError::Invalid("vision rope zero fill overflows".into()))?;
        vision_zeros_id = Some(ledger.push(PlannedRow {
            owner: "rope grow",
            name: "zeros",
            index: None,
            backing: PlanBacking::Host,
            alias_of: None,
            bytes: zeros,
            count: 1,
            stride_bytes: 0,
            lifetime: Lifetime::Boot,
            kind: RowKind::Required,
            historical: false,
            transient: true,
            confidence: Confidence::Exact,
        }));
    }

    // prefix snapshots + disk ring
    let raw_prefix_snap = if slots == 0 || inputs.prefix.is_none() {
        0
    } else {
        prefix::snapshot_bytes(&state_plan, cfg, mtp, dflash.is_some()) as u64
    };
    let (pre_ids, ring_ids, pre_seg, pre_bytes, ring_bytes) =
        add_pre_prefix(&mut ledger, inputs, raw_prefix_snap).map_err(PlanError::Invalid)?;

    // lazy rows
    let prompt_table = crate::runner::prompt_logits_specs(cfg.hidden_size, cfg.vocab_size);
    let prompt_ids = ledger
        .add_table(
            "qwen4 prompt logits",
            &prompt_table,
            Lifetime::LongPrefill,
            RowKind::RequiredLazy,
            false,
            |_| false,
        )
        .map_err(PlanError::Invalid)?;
    let mut spec_id = None;
    if speculative {
        let bytes = crate::spec::SpecRecord::bytes_for(cfg, 16) as u64;
        spec_id = Some(ledger.push(PlannedRow {
            owner: "spec record",
            name: "record",
            index: None,
            backing: PlanBacking::Device,
            alias_of: None,
            bytes,
            count: 1,
            stride_bytes: 0,
            lifetime: Lifetime::LongPrefill,
            kind: RowKind::RequiredLazy,
            historical: false,
            transient: false,
            confidence: Confidence::Exact,
        }));
    }
    let mut snap_old_id = None;
    let mut snap_new_id = None;
    let max_n = slots.min(16);
    if speculative && max_n >= 2 && snap_seg > 0 {
        let old_segs = (max_n - 1) as u64;
        let new_segs = max_n as u64;
        snap_old_id = Some(ledger.push(PlannedRow {
            owner: "rollback snapshot",
            name: "snap_buf_prior",
            index: None,
            backing: PlanBacking::Device,
            alias_of: None,
            bytes: old_segs * snap_seg,
            count: 1,
            stride_bytes: 0,
            lifetime: Lifetime::LongPrefill,
            kind: RowKind::RequiredLazy,
            historical: false,
            transient: true,
            confidence: Confidence::Exact,
        }));
        snap_new_id = Some(ledger.push(PlannedRow {
            owner: "rollback snapshot",
            name: "snap_buf_grown",
            index: None,
            backing: PlanBacking::Device,
            alias_of: None,
            bytes: new_segs * snap_seg,
            count: 1,
            stride_bytes: 0,
            lifetime: Lifetime::LongPrefill,
            kind: RowKind::RequiredLazy,
            historical: false,
            transient: false,
            confidence: Confidence::Exact,
        }));
    }
    let stage_new_bytes = (logits_rows.max(1) as u64)
        .checked_mul(cfg.vocab_size as u64)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| PlanError::Invalid("logits staging bytes overflow".into()))?;
    let stage_new_id = ledger.add(
        "logits staging",
        "logits_stage_grown",
        PlanBacking::Pinned,
        stage_new_bytes,
        1,
        0,
        Lifetime::LongPrefill,
        RowKind::RequiredLazy,
        false,
        false,
    );

    // optional coded slab rows + prefix RAM row
    let (_dense_pack_ids, dense_slab_bytes, dense_pack_bytes) =
        add_packer_rows(&mut ledger, &inputs.coded.dense_rows).map_err(PlanError::Invalid)?;
    let (_both_pack_ids, both_slab_bytes, both_pack_bytes) =
        add_packer_rows(&mut ledger, &inputs.coded.both_rows).map_err(PlanError::Invalid)?;
    let ram_requested = inputs.prefix.as_ref().map_or(0, |p| p.store_ram_requested);
    if ram_requested > 0 {
        ledger.add(
            "prefix store arena",
            "arena",
            PlanBacking::Device,
            ram_requested,
            1,
            0,
            Lifetime::Steady,
            RowKind::OptionalRam,
            false,
            false,
        );
    }

    let mut base_ids: Vec<usize> = vec![weights_id];
    base_ids.extend(state_ids);
    base_ids.extend(ws_ids);
    base_ids.extend(fwd_ids);
    base_ids.extend(rope_old_ids.iter().copied());
    if let Some(id) = snap_init_id {
        base_ids.push(id);
    }
    base_ids.extend(drafter_complete_ids.iter().copied());
    base_ids.extend(lt_ids);
    base_ids.push(init_stage_id);

    let base_total = ledger.totals(&base_ids).map_err(PlanError::Invalid)?.bytes;
        let boot_base_ids = variant(&base_ids, &[], &staging_ids);
    let boot_base_bytes = ledger.totals(&boot_base_ids).map_err(PlanError::Invalid)?.bytes;

    // Replacements for the long-prefill peak.
    let mut long_remove = vec![init_stage_id];
    let mut long_add = vec![stage_new_id];
    long_add.extend(prompt_ids.iter().copied());
    if let Some(id) = spec_id {
        long_add.push(id);
    }
    if let (Some(old), Some(new)) = (snap_old_id, snap_new_id) {
        if let Some(init) = snap_init_id {
            long_remove.push(init);
        }
        long_add.push(old);
        long_add.push(new);
    }
    if vision_enabled {
        long_remove.extend(rope_old_ids.iter().copied());
        long_add.extend(vision_rope_ids.iter().copied());
    }
    let mut long_ids = variant(&base_ids, &long_remove, &long_add);
    long_ids.extend(staging_ids.iter().copied());
    long_ids.extend(pre_ids.iter().copied());
    long_ids.extend(ring_ids.iter().copied());
    long_ids.extend(vision_ws_ids.iter().copied());

    let mut phases = Vec::new();
    // Boot substeps
    let mut boot_substeps = Vec::new();
    boot_substeps.push(make_substep(&ledger, "warm load", boot_base_ids.clone(), base_total).map_err(PlanError::Invalid)?);
    if let Some(df) = dflash {
        // The worker attaches vision before DFlash2 uploads its weights, so a
        // vision workspace already exists during the upload transient.
        let mut remove = drafter_complete_ids.clone();
        let mut add = drafter_w_ids.clone();
        if vision_enabled {
            remove.extend(rope_old_ids.iter().copied());
            add.extend(vision_rope_ids.iter().copied());
        }
        let mut upload = variant(&base_ids, &remove, &add);
        upload.extend(staging_ids.iter().copied());
        upload.extend(upload_host_ids.iter().copied());
        upload.extend(vision_ws_ids.iter().copied());
        boot_substeps.push(make_substep(&ledger, "dflash upload", upload, base_total).map_err(PlanError::Invalid)?);
        let _ = df;
    }
    if vision_enabled {
        let mut vg = variant(&base_ids, &[], &vision_ws_ids);
        vg.extend(staging_ids.iter().copied());
        vg.extend(vision_rope_ids.iter().copied());
        if let Some(z) = vision_zeros_id {
            vg.push(z);
        }
        boot_substeps.push(make_substep(&ledger, "vision growth", vg, base_total).map_err(PlanError::Invalid)?);
    }
    if !pre_ids.is_empty() || !ring_ids.is_empty() || vision_enabled {
        let mut attach: Vec<usize> = Vec::new();
        let mut remove = Vec::new();
        let mut add = Vec::new();
        if vision_enabled {
            remove.extend(rope_old_ids.iter().copied());
            add.extend(vision_rope_ids.iter().copied());
        }
        attach.extend(variant(&base_ids, &remove, &add));
        attach.extend(staging_ids.iter().copied());
        attach.extend(pre_ids.iter().copied());
        attach.extend(ring_ids.iter().copied());
        attach.extend(vision_ws_ids.iter().copied());
        boot_substeps.push(make_substep(&ledger, "attachments", attach, base_total).map_err(PlanError::Invalid)?);
    }
    phases.push(make_phase(PhaseKind::Boot, boot_substeps).map_err(PlanError::Invalid)?);

    // Warm substeps
    let mut warm_substeps = Vec::new();
    {
        let mut remove = Vec::new();
        let mut add = Vec::new();
        if vision_enabled {
            remove.extend(rope_old_ids.iter().copied());
            add.extend(vision_rope_ids.iter().copied());
        }
        let mut ids = variant(&base_ids, &remove, &add);
        ids.extend(staging_ids.iter().copied());
        ids.extend(pre_ids.iter().copied());
        ids.extend(ring_ids.iter().copied());
        ids.extend(vision_ws_ids.iter().copied());
        warm_substeps.push(make_substep(&ledger, "loading", ids, base_total).map_err(PlanError::Invalid)?);
    }
    phases.push(make_phase(PhaseKind::Warm, warm_substeps).map_err(PlanError::Invalid)?);

    // Steady substeps
    let mut steady_substeps = Vec::new();
    {
        let mut remove = Vec::new();
        let mut add = Vec::new();
        if vision_enabled {
            remove.extend(rope_old_ids.iter().copied());
            add.extend(vision_rope_ids.iter().copied());
        }
        let mut ids = variant(&base_ids, &remove, &add);
        ids.extend(fg_stage_ids.iter().copied());
        ids.extend(pre_ids.iter().copied());
        ids.extend(ring_ids.iter().copied());
        ids.extend(vision_ws_ids.iter().copied());
        steady_substeps.push(make_substep(&ledger, "steady", ids, base_total).map_err(PlanError::Invalid)?);
    }
    phases.push(make_phase(PhaseKind::Steady, steady_substeps).map_err(PlanError::Invalid)?);

    // LongPrefill substeps
    let long_substeps = vec![
        make_substep(&ledger, "long prefill", long_ids.clone(), base_total).map_err(PlanError::Invalid)?,
    ];
    phases.push(make_phase(PhaseKind::LongPrefill, long_substeps).map_err(PlanError::Invalid)?);

    let mut required_peak = 0u64;
    phases = phase_by_peak(phases, &mut required_peak).map_err(PlanError::Invalid)?;

    let pack_remove = &worker_stage_ids[..];
    let pack_ids = variant(&long_ids, pack_remove, &[]);
    let pack_base_bytes = ledger.totals(&pack_ids).map_err(PlanError::Invalid)?.bytes;

    let mut ram_remove = Vec::new();
    ram_remove.extend(worker_stage_ids.iter().copied());
    let mut ram_ids = variant(&long_ids, &ram_remove, &[]);
    // also the busy attach substep with workers and attachments
    let mut attach_workers = variant(&base_ids, &[], &[]);
    if vision_enabled {
        attach_workers = variant(&base_ids, &rope_old_ids, &vision_rope_ids);
    }
    attach_workers.extend(staging_ids.iter().copied());
    attach_workers.extend(pre_ids.iter().copied());
    attach_workers.extend(ring_ids.iter().copied());
    attach_workers.extend(vision_ws_ids.iter().copied());
    let attach_workers_bytes = ledger.totals(&attach_workers).map_err(PlanError::Invalid)?.bytes;
    let pack_no_workers_bytes = pack_base_bytes;
    if attach_workers_bytes > ledger.totals(&ram_ids).map_err(PlanError::Invalid)?.bytes {
        ram_ids.push(usize::MAX); // placeholder not used; recompute bytes separately
        ram_ids.pop();
    }
    let ram_base_bytes = pack_no_workers_bytes.max(attach_workers_bytes);

    let historical_base = historical_base(&ledger).map_err(PlanError::Invalid)?;
    let warm_claim_without_slab = state_plan.device_bytes() as u64
        + kv_counted
        + ws_device
        + (8u64 << 30);
    let long_peak_bytes = phases
        .iter()
        .find(|p| p.kind == PhaseKind::LongPrefill)
        .map_or(0, |p| p.peak_bytes);
    let steady_attach_bytes = phases
        .iter()
        .find(|p| p.kind == PhaseKind::Steady)
        .map_or(0, |p| p.peak_bytes);
    // Only the future lazy rows count as outstanding at a late check;
    // background worker staging is gone by packing and already excluded from
    // `pack_base_bytes`, so take its difference out of the phase delta.
    let worker_bytes = ledger.totals(&worker_stage_ids).map_err(PlanError::Invalid)?.bytes;
    let lazy_extra_bytes = long_peak_bytes
        .saturating_sub(worker_bytes)
        .saturating_sub(steady_attach_bytes);

    Ok(LayoutFacts {
        ledger,
        phases,
        layout_max_len,
        base_bytes: boot_base_bytes,
        historical_base,
        warm_claim_without_slab,
        kv_counted,
        required_peak,
        pack_base_bytes,
        ram_base_bytes,
        dense_slab_bytes,
        dense_pack_bytes,
        lazy_extra_bytes,
        both_slab_bytes,
        both_pack_bytes,
        prefix_snapshot_seg: pre_seg,
        prefix_snapshot_bytes: pre_bytes,
        disk_ring_bytes: ring_bytes,
        ram_store_max: ram_requested,
        prefix_info: inputs.prefix.clone(),
        warmable_for_coding: if inputs.weights.imported { 0 } else { inputs.weights.warmable },
    })
}

// --------------------------------------------------------------- Inkling-2

fn build_inkling(inputs: &PlanInputs) -> Result<LayoutFacts, PlanError> {
    let iinfo = inputs
        .inkling
        .as_ref()
        .ok_or_else(|| PlanError::Invalid("Inkling plan needs InklingInfo".into()))?;
    let cfg = &iinfo.cfg;
    let slots = inputs.slots;
    let max_tokens = inputs.max_tokens;
    let logits_rows = inputs.logits_rows;
    let paged = inputs.kv_pool.is_some();
    if paged && inputs.granularity == 0 {
        return Err(PlanError::Invalid("paged KV cache needs a VMM granularity".into()));
    }
    let g = if paged { inputs.granularity as usize } else { 1 };
    let state_plan = Inkling2StatePlan::with_granularity(cfg, slots, inputs.max_len, paged, inputs.kv_dtype, g)
        .map_err(PlanError::Invalid)?;
    let layout_max_len = state_plan.max_len;
    let n_block = cfg.n_layers_per_attn_res_block.max(1);
    let num_pre_loop_blocks = (0..cfg.loop_config.core_start)
        .filter(|l| l.is_multiple_of(n_block))
        .count();
    let mtp_cfg = iinfo.mtp.as_ref();
    let dspark = inputs.mtp_built() && mtp_cfg.is_some() && iinfo.has_fuse;
    let dspark_plan = if dspark {
        let m = mtp_cfg.unwrap();
        Some(crate::dspark::plan_state_with_granularity(m, slots, state_plan.max_len, paged, g))
    } else {
        None
    };
    let kv_reach = if paged && slots > 0 {
        let end = layout_max_len;
        let trunk = state_plan.kv_fresh(end) as u64;
        let draft = dspark_plan.as_ref().map_or(0, |d| d.kv_fresh(end) as u64);
        (slots as u64).saturating_mul(trunk.saturating_add(draft))
    } else {
        0
    };
    let kv_counted = if paged {
        inputs.kv_pool.unwrap_or(0).min(kv_reach)
    } else {
        0
    };
    let mut ledger = Ledger::new();

    let remaining = inputs.weights.warmable.saturating_sub(inputs.weights.resident);
    let weights_id = ledger.add(
        "model weights",
        "weights",
        PlanBacking::Device,
        remaining,
        1,
        0,
        Lifetime::Boot,
        RowKind::Required,
        true,
        false,
    );

    let state_table = BufTable::from_rows("inkling2 state", state_plan.specs());
    let mut state_ids = ledger
        .add_table("inkling2 state", &state_table, Lifetime::Boot, RowKind::Required, false, |_| true)
        .map_err(PlanError::Invalid)?;
    if paged && kv_counted > 0 {
        let id = ledger.add(
            "inkling2 kv pool",
            "mapped_reachable",
            PlanBacking::Map,
            kv_counted,
            1,
            0,
            Lifetime::Boot,
            RowKind::Required,
            true,
            false,
        );
        state_ids.push(id);
    }

    let ws_table = inkling_workspace_rows(cfg, max_tokens, logits_rows, num_pre_loop_blocks, iinfo.moed_max_t);
    let ws_device = ws_table.total(BufBacking::Device).map(|v| v as u64).unwrap_or(0);
    let ws_ids = ledger
        .add_table("inkling2 workspace", &ws_table, Lifetime::Boot, RowKind::Required, false, |_| true)
        .map_err(PlanError::Invalid)?;

    // derived trunk copies per physical layer
    let mut derived_ids = Vec::new();
    let mut derived_bytes = 0u64;
    for (l, rows) in iinfo.derived_layers.iter().enumerate() {
        for row in rows {
            let id = push_from_row(
                &mut ledger,
                "inkling2 derived weights",
                row,
                Some(l),
                Lifetime::Boot,
                RowKind::Required,
                false,
                false,
            );
            derived_bytes = derived_bytes
                .checked_add(ledger.rows[id].bytes * ledger.rows[id].count)
                .ok_or_else(|| PlanError::Invalid("derived weight bytes overflow".into()))?;
            derived_ids.push(id);
        }
    }

    // DSpark rows
    let mut dspark_state_ids = Vec::new();
    let mut dspark_ws_ids = Vec::new();
    let mut dspark_derived_ids = Vec::new();
    let mut ingest_initial_ids = Vec::new();
    let mut ingest_grown_ids = Vec::new();
    let mut ingest_growth = false;
    let mut dspark_ws_device = 0u64;
    let mut dspark_state_bytes = 0u64;
    let mut step_logits_id = None;
    let mut packed_id = None;
    let mut desc_id = None;
    let mut sconv_old_id = None;
    let mut sconv_new_id = None;
    let mut old_stage_id = None;
    let mut old_stage_rows_used = 0usize;
    if dspark {
        let m = mtp_cfg.unwrap();
        let dp = dspark_plan.unwrap();
        dspark_state_bytes = dp.committed() as u64;
        let st = BufTable::from_rows("dspark state", dp.specs());
        dspark_state_ids = ledger
            .add_table("dspark state", &st, Lifetime::Boot, RowKind::Required, false, |_| true)
            .map_err(PlanError::Invalid)?;
        let wt = crate::dspark::dspark_workspace_table(cfg, m, slots, max_tokens).map_err(PlanError::Invalid)?;
        dspark_ws_device = wt.total(BufBacking::Device).map(|v| v as u64).unwrap_or(0);
        dspark_ws_ids = ledger
            .add_table("dspark workspace", &wt, Lifetime::Boot, RowKind::Required, false, |_| false)
            .map_err(PlanError::Invalid)?;
        for &id in &dspark_ws_ids {
            let r = &ledger.rows[id];
            if r.name == "ingest_meta" || r.name == "ingest_stage" {
                ingest_initial_ids.push(id);
            }
        }
        if let Some(dd) = &iinfo.dspark_derived {
            for &(name, bytes, count) in &dd.rows {
                let id = ledger.push(PlannedRow {
                    owner: "dspark weights",
                    name,
                    index: None,
                    backing: PlanBacking::Device,
                    alias_of: None,
                    bytes,
                    count,
                    stride_bytes: 0,
                    lifetime: Lifetime::Boot,
                    kind: RowKind::Required,
                    historical: false,
                    transient: false,
                    confidence: Confidence::Exact,
                });
                dspark_derived_ids.push(id);
            }
        }
        // ingest growth
        let (cap, seq_cap) = crate::dspark::ingest_initial_caps(slots, max_tokens);
        let old_bytes = crate::dspark::ingest_buffer_bytes(cap, seq_cap).max(16);
        let new_rows = max_tokens.max(cap);
        let new_seqs = slots.max(seq_cap);
        let new_bytes = crate::dspark::ingest_buffer_bytes(new_rows, new_seqs).max(16);
        if new_bytes > old_bytes {
            ingest_growth = true;
            let meta = ledger.push(PlannedRow {
                owner: "dspark ingest",
                name: "ingest_meta_grown",
                index: None,
                backing: PlanBacking::Device,
                alias_of: None,
                bytes: new_bytes as u64,
                count: 1,
                stride_bytes: 0,
                lifetime: Lifetime::LongPrefill,
                kind: RowKind::RequiredLazy,
                historical: false,
                transient: false,
                confidence: Confidence::Exact,
            });
            let stage = ledger.push(PlannedRow {
                owner: "dspark ingest",
                name: "ingest_stage_grown",
                index: None,
                backing: PlanBacking::Pinned,
                alias_of: None,
                bytes: new_bytes as u64,
                count: 1,
                stride_bytes: 0,
                lifetime: Lifetime::LongPrefill,
                kind: RowKind::RequiredLazy,
                historical: false,
                transient: false,
                confidence: Confidence::Exact,
            });
            ingest_grown_ids.push(meta);
            ingest_grown_ids.push(stage);
        }
        // step logits
        let gamma = m.block_size.saturating_sub(1) as u64;
        let step_bytes = (gamma * cfg.unpadded_vocab_size() as u64 * 4).max(16);
        step_logits_id = Some(ledger.add(
            "dspark step logits",
            "step_logits_f32",
            PlanBacking::Device,
            step_bytes,
            1,
            0,
            Lifetime::LongPrefill,
            RowKind::RequiredLazy,
            false,
            false,
        ));
        // verify_sconv packed + desc
        let visits = cfg.effective_visits();
        let mut packed = 0u64;
        for &(_, phys, _) in &visits {
            let kv_dim = if cfg.is_global_layer(phys) {
                cfg.num_key_value_heads * cfg.head_dim
            } else {
                cfg.swa_num_key_value_heads * cfg.swa_head_dim
            };
            packed += 16u64 * ((2 * kv_dim * 2 + 2 * cfg.hidden_size * 2) as u64);
        }
        let desc = (visits.len() as u64) * 4 * std::mem::size_of::<tenyak_cuda::inkling2::SconvDesc>() as u64;
        packed_id = Some(ledger.add(
            "inkling2 verify_sconv",
            "packed",
            PlanBacking::Device,
            packed,
            1,
            0,
            Lifetime::LongPrefill,
            RowKind::RequiredLazy,
            false,
            false,
        ));
        desc_id = Some(ledger.add(
            "inkling2 verify_sconv",
            "desc",
            PlanBacking::Device,
            desc,
            1,
            0,
            Lifetime::LongPrefill,
            RowKind::RequiredLazy,
            false,
            false,
        ));
        // sconv snapshot bytes per slot (computed below for the rollback)
        let sconv_slot_bytes = state_plan.fixed_per_slot() as u64
            - (2 * state_plan.num_swa_visits * state_plan.swa_kv_slice) as u64;
        let max_n = slots.min(16);
        let new_slots = max_n as u64;
        let old_slots = if max_n > 1 { (max_n - 1) as u64 } else { 0 };
        if old_slots > 0 {
            sconv_old_id = Some(ledger.add(
                "inkling2 verify_sconv",
                "snap_buf_prior",
                PlanBacking::Device,
                old_slots * sconv_slot_bytes,
                1,
                0,
                Lifetime::LongPrefill,
                RowKind::RequiredLazy,
                false,
                true,
            ));
        }
        if new_slots > 0 {
            sconv_new_id = Some(ledger.add(
                "inkling2 verify_sconv",
                "snap_buf_grown",
                PlanBacking::Device,
                new_slots * sconv_slot_bytes,
                1,
                0,
                Lifetime::LongPrefill,
                RowKind::RequiredLazy,
                false,
                false,
            ));
        }
        let _ = old_slots;
    }

    // rollback snapshot and prefix snapshot raw
    let sconv_slot_bytes_base = state_plan.fixed_per_slot() as u64
        - (2 * state_plan.num_swa_visits * state_plan.swa_kv_slice) as u64;
    let swa_kv_slot = (2 * state_plan.num_swa_visits * state_plan.swa_kv_slice) as u64;
    let kv_len_slot = (state_plan.num_global_visits * 4) as u64;
    let state_snap_raw = swa_kv_slot + sconv_slot_bytes_base + kv_len_slot;
    let dspark_snap_raw = if dspark {
        let m = mtp_cfg.unwrap();
        let dp = dspark_plan.unwrap();
        let kv_dim = m.num_key_value_heads * m.head_dim;
        let ring = (dp.num_swa * dp.ring_cap * 2 * kv_dim * 2) as u64;
        let frnn = (m.hidden_size * 2) as u64;
        ring + frnn
    } else {
        0
    };
    let raw_snap = if slots == 0 { 0 } else { state_snap_raw + dspark_snap_raw };
    let snap_seg = if raw_snap == 0 { 0 } else { raw_snap.max(4).next_multiple_of(256) };
    let snap_init_id = if snap_seg > 0 {
        Some(ledger.add(
            "rollback snapshot",
            "snap_buf",
            PlanBacking::Device,
            snap_seg,
            1,
            0,
            Lifetime::Boot,
            RowKind::Required,
            true,
            false,
        ))
    } else {
        None
    };

    // vision rows
    let mut vision_ids = Vec::new();
    let vision_enabled = inputs.vision.is_some();
    if let Some(vinfo) = inputs.vision {
        let vcfg = iinfo
            .vision
            .as_ref()
            .ok_or_else(|| PlanError::Invalid("vision requested but the checkpoint has no vision_config".into()))?;
        let merge = vcfg.adapter_merge_size.max(1);
        let max_tokens_img = vinfo.max_patches.div_ceil(merge * merge).max(1);
        let ws_rows = crate::vision_inkling2::vision_workspace_rows(vcfg, max_tokens_img)
            .map_err(PlanError::Invalid)?;
        let vwt = BufTable::from_rows("inkling2 vision workspace", ws_rows);
        vision_ids.extend(
            ledger
                .add_table(
                    "inkling2 vision workspace",
                    &vwt,
                    Lifetime::Steady,
                    RowKind::Required,
                    false,
                    |_| false,
                )
                .map_err(PlanError::Invalid)?,
        );
        let wrows = crate::vision_inkling2::vision_weight_rows(vcfg).map_err(PlanError::Invalid)?;
        // two rows (qkv_w, qkv_b) per vision layer: keep the layer index so
        // repeated names stay distinct
        for (i, row) in wrows.iter().enumerate() {
            let id = push_from_row(
                &mut ledger,
                "inkling2 vision weights",
                row,
                Some(i / 2),
                Lifetime::Steady,
                RowKind::Required,
                false,
                false,
            );
            vision_ids.push(id);
        }
        let out_bytes = (max_tokens_img as u64)
            .checked_mul(vcfg.text_hidden_size as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| PlanError::Invalid("vision_out bytes overflow".into()))?
            .max(256);
        vision_ids.push(ledger.add(
            "inkling2 vision_out",
            "vision_out",
            PlanBacking::Device,
            out_bytes,
            1,
            0,
            Lifetime::Steady,
            RowKind::Required,
            false,
            false,
        ));
    }

    // prefix snapshots + ring
    let raw_prefix_snap = if slots == 0 || inputs.prefix.is_none() {
        0
    } else {
        raw_snap
    };
    let (pre_ids, ring_ids, pre_seg, pre_bytes, ring_bytes) =
        add_pre_prefix(&mut ledger, inputs, raw_prefix_snap).map_err(PlanError::Invalid)?;

    // Lt + init staging + staging rows
    let lt_table = tenyak_cuda::Lt::specs(64).ok_or_else(|| PlanError::Invalid("Lt(64) overflow".into()))?;
    let lt_ids = ledger
        .add_table("lt workspace", &lt_table, Lifetime::Boot, RowKind::Required, false, |_| false)
        .map_err(PlanError::Invalid)?;
    let init_stage_id = ledger.add(
        "logits staging",
        "logits_stage",
        PlanBacking::Pinned,
        4096,
        1,
        0,
        Lifetime::Boot,
        RowKind::Required,
        false,
        false,
    );
    let (worker_stage_ids, fg_stage_ids) = staging_rows(&mut ledger, inputs);
    let mut staging_ids = worker_stage_ids.clone();
    staging_ids.extend(fg_stage_ids.iter().copied());

    // lazy prompt logits + stage rows
    let v_unpad = cfg.unpadded_vocab_size();
    let prompt_table = inkling_runner::prompt_logits_specs(cfg.hidden_size, v_unpad);
    let prompt_dev_ids = ledger
        .add_table(
            "inkling2 prompt logits",
            &prompt_table,
            Lifetime::LongPrefill,
            RowKind::RequiredLazy,
            false,
            |_| false,
        )
        .map_err(PlanError::Invalid)?;
    let prompt_host_id = ledger.push(PlannedRow {
        owner: "inkling2 prompt logits host",
        name: "mirror",
        index: None,
        backing: PlanBacking::Host,
        alias_of: None,
        bytes: (crate::runner::EXTRA_LOGITS_ROWS as u64) * (v_unpad as u64) * 4,
        count: 1,
        stride_bytes: 0,
        lifetime: Lifetime::LongPrefill,
        kind: RowKind::RequiredLazy,
        historical: false,
        transient: false,
        confidence: Confidence::Exact,
    });
    let stage_rows = logits_rows.max(1) as u64;
    let stage_new_bytes = stage_rows * v_unpad as u64 * 4;
    let stage_new_id = ledger.add(
        "logits staging",
        "logits_stage_grown",
        PlanBacking::Pinned,
        stage_new_bytes,
        1,
        0,
        Lifetime::LongPrefill,
        RowKind::RequiredLazy,
        false,
        false,
    );
    if dspark && slots.min(16) > 1 {
        old_stage_rows_used = logits_rows.max(1).saturating_sub(1);
        if old_stage_rows_used > 0 {
            old_stage_id = Some(ledger.add(
                "logits staging",
                "logits_stage_prior",
                PlanBacking::Pinned,
                (old_stage_rows_used as u64) * v_unpad as u64 * 4,
                1,
                0,
                Lifetime::LongPrefill,
                RowKind::RequiredLazy,
                false,
                true,
            ));
        }
    }
    let _ = old_stage_rows_used;

    let ram_requested = inputs.prefix.as_ref().map_or(0, |p| p.store_ram_requested);
    if ram_requested > 0 {
        ledger.add(
            "prefix store arena",
            "arena",
            PlanBacking::Device,
            ram_requested,
            1,
            0,
            Lifetime::Steady,
            RowKind::OptionalRam,
            false,
            false,
        );
    }

    let mut base_ids: Vec<usize> = vec![weights_id];
    base_ids.extend(state_ids);
    base_ids.extend(ws_ids);
    base_ids.extend(derived_ids);
    base_ids.extend(dspark_state_ids);
    base_ids.extend(dspark_ws_ids);
    let dspark_derived_bytes: u64 = dspark_derived_ids
        .iter()
        .map(|&id| ledger.rows[id].charge().unwrap_or(0))
        .sum();
    base_ids.extend(dspark_derived_ids.iter().copied());
    if let Some(id) = snap_init_id {
        base_ids.push(id);
    }
    base_ids.extend(lt_ids);
    base_ids.push(init_stage_id);
    let base_total = ledger.totals(&base_ids).map_err(PlanError::Invalid)?.bytes;

    // long-prefill common rows: remove initial stage and initial ingest rows,
    // add prompt, grown ingest, step logits, verify packed/desc
    let mut long_remove = vec![init_stage_id];
    if ingest_growth {
        long_remove.extend(ingest_initial_ids.iter().copied());
    }
    let mut long_add = Vec::new();
    long_add.extend(prompt_dev_ids.iter().copied());
    long_add.push(prompt_host_id);
    long_add.extend(ingest_grown_ids.iter().copied());
    if let Some(id) = packed_id {
        long_add.push(id);
    }
    if let Some(id) = desc_id {
        long_add.push(id);
    }
    if let Some(id) = step_logits_id {
        long_add.push(id);
    }
    let mut long_base = variant(&base_ids, &long_remove, &long_add);
    long_base.extend(staging_ids.iter().copied());
    long_base.extend(pre_ids.iter().copied());
    long_base.extend(ring_ids.iter().copied());
    long_base.extend(vision_ids.iter().copied());

    // Boot substeps
    let mut boot_substeps = Vec::new();
    {
        let mut warm = base_ids.clone();
        warm.extend(staging_ids.iter().copied());
        boot_substeps.push(make_substep(&ledger, "warm load", warm, base_total).map_err(PlanError::Invalid)?);
    }
    if vision_enabled {
        let mut ids = base_ids.clone();
        ids.extend(staging_ids.iter().copied());
        ids.extend(vision_ids.iter().copied());
        boot_substeps.push(make_substep(&ledger, "vision load", ids, base_total).map_err(PlanError::Invalid)?);
    }
    if !pre_ids.is_empty() || !ring_ids.is_empty() || vision_enabled {
        let mut ids = base_ids.clone();
        ids.extend(staging_ids.iter().copied());
        ids.extend(pre_ids.iter().copied());
        ids.extend(ring_ids.iter().copied());
        ids.extend(vision_ids.iter().copied());
        boot_substeps.push(make_substep(&ledger, "attachments", ids, base_total).map_err(PlanError::Invalid)?);
    }
    let mut phases = vec![make_phase(PhaseKind::Boot, boot_substeps).map_err(PlanError::Invalid)?];

    // Warm loading
    let mut warm_ids = base_ids.clone();
    warm_ids.extend(staging_ids.iter().copied());
    warm_ids.extend(pre_ids.iter().copied());
    warm_ids.extend(ring_ids.iter().copied());
    warm_ids.extend(vision_ids.iter().copied());
    let warm_substeps = vec![make_substep(&ledger, "loading", warm_ids, base_total).map_err(PlanError::Invalid)?];
    phases.push(make_phase(PhaseKind::Warm, warm_substeps).map_err(PlanError::Invalid)?);

    // Steady
    let mut steady_ids = base_ids.clone();
    steady_ids.extend(fg_stage_ids.iter().copied());
    steady_ids.extend(pre_ids.iter().copied());
    steady_ids.extend(ring_ids.iter().copied());
    steady_ids.extend(vision_ids.iter().copied());
    let steady_substeps = vec![make_substep(&ledger, "steady", steady_ids, base_total).map_err(PlanError::Invalid)?];
    phases.push(make_phase(PhaseKind::Steady, steady_substeps).map_err(PlanError::Invalid)?);

    // LongPrefill substeps
    let mut long_substeps = Vec::new();
    if dspark {
        // sconv growth with the prior logits stage live
        let mut a = long_base.clone();
        if let Some(id) = sconv_old_id {
            a.push(id);
        }
        if let Some(id) = sconv_new_id {
            a.push(id);
        }
        if let Some(id) = old_stage_id {
            a.push(id);
        } else {
            a.push(init_stage_id);
        }
        long_substeps.push(make_substep(&ledger, "verify_sconv growth", a, base_total).map_err(PlanError::Invalid)?);
        // logits stage growth 15->16 with the grown sconv snapshot live
        let mut b = long_base.clone();
        if let Some(id) = sconv_new_id {
            b.push(id);
        }
        if let Some(id) = old_stage_id {
            b.push(id);
        }
        b.push(stage_new_id);
        long_substeps.push(make_substep(&ledger, "logits stage growth", b, base_total).map_err(PlanError::Invalid)?);
    } else {
        let mut b = long_base.clone();
        b.push(stage_new_id);
        long_substeps.push(make_substep(&ledger, "long prefill", b, base_total).map_err(PlanError::Invalid)?);
    }
    phases.push(make_phase(PhaseKind::LongPrefill, long_substeps).map_err(PlanError::Invalid)?);

    let mut required_peak = 0u64;
    phases = phase_by_peak(phases, &mut required_peak).map_err(PlanError::Invalid)?;

    // pack base for RAM candidate: the longest required substep without workers
    let long_phase = phases.iter().find(|p| p.kind == PhaseKind::LongPrefill).unwrap();
    let long_peak_rows = &long_phase.substeps[long_phase.peak].rows;
    let pack_ids = variant(long_peak_rows, &worker_stage_ids, &[]);
    let pack_base_bytes = ledger.totals(&pack_ids).map_err(PlanError::Invalid)?.bytes;
    let mut attach_workers = base_ids.clone();
    attach_workers.extend(staging_ids.iter().copied());
    attach_workers.extend(pre_ids.iter().copied());
    attach_workers.extend(ring_ids.iter().copied());
    attach_workers.extend(vision_ids.iter().copied());
    let attach_workers_bytes = ledger.totals(&attach_workers).map_err(PlanError::Invalid)?.bytes;
    let ram_base_bytes = pack_base_bytes.max(attach_workers_bytes);

    let historical_base = historical_base(&ledger).map_err(PlanError::Invalid)?;
    let warm_claim_without_slab = state_plan.device_bytes() as u64
        + kv_counted
        + ws_device
        + derived_bytes
        + dspark_state_bytes
        + dspark_ws_device
        + dspark_derived_bytes
        + (8u64 << 30);
    let long_peak_bytes = phases
        .iter()
        .find(|p| p.kind == PhaseKind::LongPrefill)
        .map_or(0, |p| p.peak_bytes);
    let steady_attach_bytes = phases
        .iter()
        .find(|p| p.kind == PhaseKind::Steady)
        .map_or(0, |p| p.peak_bytes);
    // Only the future lazy rows count as outstanding at a late check;
    // background worker staging is gone by packing and already excluded from
    // `pack_base_bytes`, so take its difference out of the phase delta.
    let worker_bytes = ledger.totals(&worker_stage_ids).map_err(PlanError::Invalid)?.bytes;
    let lazy_extra_bytes = long_peak_bytes
        .saturating_sub(worker_bytes)
        .saturating_sub(steady_attach_bytes);

    Ok(LayoutFacts {
        ledger,
        phases,
        layout_max_len,
        base_bytes: base_total,
        historical_base,
        warm_claim_without_slab,
        kv_counted,
        required_peak,
        pack_base_bytes,
        ram_base_bytes,
        dense_slab_bytes: 0,
        dense_pack_bytes: 0,
        lazy_extra_bytes,
        both_slab_bytes: 0,
        both_pack_bytes: 0,
        prefix_snapshot_seg: pre_seg,
        prefix_snapshot_bytes: pre_bytes,
        disk_ring_bytes: ring_bytes,
        ram_store_max: ram_requested,
        prefix_info: inputs.prefix.clone(),
        warmable_for_coding: 0,
    })
}
