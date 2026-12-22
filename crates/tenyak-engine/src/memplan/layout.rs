//! Pure architecture layouts for the one memory plan (issue #113).
//!
//! Every row comes from the planners' own tables (`BufTable`s or the extracted
//! size helpers); nothing here allocates, queries CUDA or reads the
//! environment.

use tenyak_cuda::bufspec::{BufBacking, BufRow, BufTable};

use crate::arch::qwen4::mtp::mtp_head_specs;
use crate::arch::qwen4::dflash::dflash_rows;
use crate::memguard::MarginPolicy;
use crate::memplan::model::{CandidateKind, DrafterInfo, PlanArch, PlanError, PlanInputs};
use crate::memplan::plan::{
    make_phase, make_substep, Confidence, Ledger, Lifetime, Phase, PhaseKind, PlanBacking, PlannedRow, RowKind,
};
use crate::memplan::{forward_rows, mtp_rows};
use crate::prefix;
use crate::arch::inkling2::runner::{
    self as inkling_runner, workspace_rows as inkling_workspace_rows, Inkling2StatePlan,
};
use crate::state::{self, DenseKvStatePlan, Qwen4StatePlan};
use crate::vision::TowerConfig;
use crate::workspace::{DenseKvWorkspaceSizes, Qwen4WorkspaceSizes};

use crate::arch::nemochonk::state::SparsePlan as NemoSparsePlan;
use crate::arch::nemochonk::StatePlan as NemoStatePlan;

const STAGE_BYTES: u64 = 16 << 20;
const DIRECT_ALIGN: u64 = 4096;
const STAGE_BUF_BYTES: u64 = STAGE_BYTES + 2 * DIRECT_ALIGN;

fn checked_add(a: u64, b: u64, what: &str) -> Result<u64, String> {
    a.checked_add(b).ok_or_else(|| format!("{what} overflows u64"))
}

fn checked_mul(a: u64, b: u64, what: &str) -> Result<u64, String> {
    a.checked_mul(b).ok_or_else(|| format!("{what} overflows u64"))
}

fn align_up(v: u64, align: u64) -> Result<u64, String> {
    if align == 0 || !align.is_power_of_two() {
        return Err(format!("invalid alignment {align}"));
    }
    v.checked_add(align - 1)
        .map(|x| x & !(align - 1))
        .ok_or_else(|| format!("alignment of {v} overflows u64"))
}

/// The pooled-KV slot model of a plan (issue #136): the state plan of the
/// trunk and of its checkpoint-owned drafter, with the bytes a slot with
/// nothing backed maps to write rows below `end` (`#136` A4/A6, T10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvSlotModel {
    NemoChonk { state: NemoStatePlan, mtp: Option<NemoSparsePlan> },
    Qwen { state: Qwen4StatePlan, mtp: bool },
    Inkling {
        state: Inkling2StatePlan,
        dspark: Option<crate::arch::inkling2::dspark::DsparkStatePlan>,
    },
    DenseKv { state: DenseKvStatePlan },
}

impl KvSlotModel {
    /// Bytes a slot with nothing backed maps to write rows below `end` (0
    /// when dense).
    pub fn bytes_at(&self, end: usize) -> u64 {
        match self {
            KvSlotModel::NemoChonk { state, mtp } => {
                state.bytes_at(end) as u64 + mtp.map_or(0, |m| m.bytes_at(end)) as u64
            }
            KvSlotModel::Qwen { state, mtp } => {
                let fresh = state.kv_fresh(end) as u64;
                let share = if *mtp { fresh / state.n_full.max(1) as u64 } else { 0 };
                fresh + share
            }
            KvSlotModel::Inkling { state, dspark } => {
                let trunk = state.kv_fresh(end) as u64;
                let draft = dspark.map_or(0, |d| d.kv_fresh(end) as u64);
                trunk + draft
            }
            KvSlotModel::DenseKv { state } => state.kv_fresh(end) as u64,
        }
    }

    /// The state plan's paged `max_len` (end clamped here by `kv_fresh`).
    pub fn max_len(&self) -> usize {
        match self {
            KvSlotModel::NemoChonk { state, .. } => state.max_len,
            KvSlotModel::Qwen { state, .. } => state.max_len,
            KvSlotModel::Inkling { state, .. } => state.max_len,
            KvSlotModel::DenseKv { state } => state.max_len,
        }
    }
}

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
    /// Qwen/Inkling warmer claim without the coded slab.
    pub warm_claim_without_slab: u64,
    /// Reachable/counted pooled KV bytes (0 for dense).
    pub kv_counted: u64,
    /// The per-slot KV model when the cache is pooled (`#136`).
    pub kv_slot: Option<KvSlotModel>,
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
    /// Snapshot/ring bytes added by a later `prepare_prefix` when the plan
    /// was built without `PlannedStartup::prefix`.
    pub prefix_prepared_extra_bytes: u64,
    pub prefix_prepared_snap_extra_bytes: u64,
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

    /// Whole-machine peak of an optional candidate (bytes, before allowance
    /// and optional floor): the maximum of the required peak, the pack peak
    /// with its slab/scratch, and (when a RAM arena is selected) the attach
    /// and pack peaks with the arena.
    pub fn candidate_peak(&self, kind: CandidateKind, ram: u64) -> Result<u64, String> {
        let pack = match kind {
            CandidateKind::Dense => checked_add(self.pack_base_bytes, self.dense_pack_bytes, "dense pack peak")?,
            CandidateKind::Hc => checked_add(self.pack_base_bytes, self.both_pack_bytes, "HC pack peak")?,
            CandidateKind::Ram => self.pack_base_bytes,
        };
        let mut p = self.required_peak.max(pack);
        if ram > 0 {
            p = p.max(checked_add(self.ram_base_bytes, ram, "prefix RAM attach peak")?);
            p = p.max(checked_add(pack, ram, "prefix RAM pack peak")?);
        }
        Ok(p)
    }

    pub fn effective_peak(&self, dense: bool, hc: bool, ram: u64) -> Result<u64, String> {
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
pub fn build_layout(inputs: &PlanInputs, nemo_screen: bool) -> Result<LayoutFacts, PlanError> {
    if inputs.slots > 1_000_000
        || inputs.max_len > 1 << 30
        || inputs.max_tokens > 1 << 30
        || inputs.logits_rows > 1 << 30
        || inputs.prefix.as_ref().is_some_and(|p| p.checkpoints > 1_000_000)
        || inputs.vision.is_some_and(|v| v.max_patches > 1 << 30)
    {
        return Err(PlanError::Invalid("plan dimensions are out of range".into()));
    }
    match inputs.arch {
        PlanArch::Qwen4Moe => build_qwen(inputs),
        PlanArch::Inkling2Loop => build_inkling(inputs),
        PlanArch::NemoChonk => build_nemochonk(inputs, nemo_screen),
        PlanArch::DenseKv => build_dense_kv(inputs),
    }
}

fn push_from_row(
    ledger: &mut Ledger,
    owner: &'static str,
    row: &BufRow,
    index: Option<usize>,
    lifetime: Lifetime,
    kind: RowKind,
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


fn staging_rows(
    ledger: &mut Ledger,
    inputs: &PlanInputs,
) -> Result<(Vec<usize>, Vec<usize>), String> {
    if inputs.weights.imported || inputs.weights.warmable == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let worker_pairs = if inputs.warm_mode == 1 { inputs.warm_threads.max(1) } else { 0 };
    let mut w = Vec::new();
    if worker_pairs > 0 {
        let count = u64::try_from(worker_pairs)
            .ok()
            .and_then(|v| v.checked_mul(2))
            .ok_or("worker staging count overflows u64")?;
        let id = ledger.add(
            "store thread staging",
            "stage",
            PlanBacking::Pinned,
            STAGE_BUF_BYTES,
            count,
            STAGE_BUF_BYTES,
            Lifetime::Warm,
            RowKind::Required,
            false);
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
        false);
    Ok((w, vec![fg]))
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
        let seg = align_up(snapshot_raw, 256)?;
        let count = p
            .checkpoints
            .checked_mul(inputs.slots)
            .and_then(|v| u64::try_from(v).ok())
            .ok_or("prefix snapshot count overflows")?;
        pre_seg = seg;
        pre_bytes = checked_mul(seg, count, "prefix snapshot bytes")?;
        let id = ledger.add(
            "prefix cache",
            "snapshot",
            PlanBacking::Device,
            seg,
            count,
            seg,
            Lifetime::Steady,
            RowKind::Required,
            false);
        pre.push(id);
    }
    if p.disk_dir {
        let slot_bytes: u64 = if p.disk_budget < (512u64 << 20) {
            4 << 20
        } else {
            64 << 20
        };
        ring_bytes = checked_mul(slot_bytes, 4, "prefix disk ring")?;
        let id = ledger.add(
            "prefix disk ring",
            "staging",
            PlanBacking::Pinned,
            slot_bytes,
            4,
            slot_bytes,
            Lifetime::Steady,
            RowKind::Required,
            false);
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

fn qwen_snapshot_head_bytes(cfg: &tenyak_model::TextConfig) -> Result<u64, String> {
    let ratio = cfg.indexer_compress_ratio as u64;
    let head_dim = cfg.indexer_head_dim as u64;
    let hc = cfg.hc_count as u64;
    let hidden = cfg.hidden_size as u64;
    let a = checked_mul(checked_mul(ratio, head_dim, "snapshot head")?, 2, "snapshot head")?;
    let b = checked_mul(ratio, 4, "snapshot head")?;
    let c = checked_mul(checked_add(hc, 1, "snapshot head")?, hidden, "snapshot head")?;
    let c = checked_mul(c, 2, "snapshot head")?;
    checked_add(checked_add(checked_add(a, b, "snapshot head")?, 12, "snapshot head")?, c, "snapshot head")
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
    let state_plan = Qwen4StatePlan::with_granularity(cfg, slots, inputs.max_len, paged, inputs.kv_dtype, g)
        .map_err(PlanError::Invalid)?;
    let layout_max_len = state_plan.max_len;
    let mtp = inputs.mtp_built() && qinfo.has_mtp;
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
        false);

    // state rows
    let state_table = BufTable::from_array("qwen4 state", state_plan.specs());
    let mut state_ids = ledger
        .add_table("qwen4 state", &state_table, Lifetime::Boot, RowKind::Required, false)
        .map_err(PlanError::Invalid)?;
    let kv_slot = paged.then_some(KvSlotModel::Qwen { state: state_plan, mtp });
    let kv_pool_cap = inputs.kv_pool.unwrap_or(0);
    let kv_counted = if paged {
        let reach = checked_mul(slots as u64, kv_slot.expect("paged").bytes_at(layout_max_len), "KV pool reach")
            .map_err(PlanError::Invalid)?;
        kv_pool_cap.min(reach)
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
            false);
        state_ids.push(id);
    }

    // workspace rows
    let ws_sizes = Qwen4WorkspaceSizes::new(cfg, max_tokens, logits_rows);
    let ws_table = BufTable::from_array("qwen4 workspace", ws_sizes.specs());
    let ws_device = ws_table
        .total(BufBacking::Device)
        .map_err(|e| PlanError::Invalid(e.to_string()))
        .and_then(|v| u64::try_from(v).map_err(|_| PlanError::Invalid("workspace bytes exceed u64".into())))?;
    let ws_ids = ledger
        .add_table("qwen4 workspace", &ws_table, Lifetime::Boot, RowKind::Required, false)
        .map_err(PlanError::Invalid)?;

    // runner forward rows
    let fwd_table = forward_rows(cfg, max_tokens, slots, state_plan.max_groups, qinfo.ngram_row_bytes, &qinfo.gdn_layers)
        .map_err(PlanError::Invalid)?;
    let fwd_ids = ledger
        .add_table(
            "qwen4 runner",
            &fwd_table,
            Lifetime::Boot,
            RowKind::Required,
            false)
        .map_err(PlanError::Invalid)?;

    // rotary table (initial)
    let rope_table = BufTable::from_array(
        "rope table",
        crate::rope::RopeTable::specs(cfg, layout_max_len, 0).map_err(PlanError::Invalid)?,
    );
    let rope_old_ids = ledger
        .add_table("rope table", &rope_table, Lifetime::Boot, RowKind::Required, false)
        .map_err(PlanError::Invalid)?;

    // rollback snapshot (initial one segment)
    let head_bytes = if mtp { qwen_snapshot_head_bytes(cfg).map_err(PlanError::Invalid)? } else { 0 };
    let raw_snap = if slots == 0 {
        0
    } else {
        let state_snap = u64::try_from(state_plan.snapshot_bytes())
            .map_err(|_| PlanError::Invalid("snapshot bytes exceed u64".into()))?;
        checked_add(state_snap, head_bytes, "snapshot bytes").map_err(PlanError::Invalid)?
    };
    let snap_seg = if raw_snap == 0 {
        0
    } else {
        align_up(raw_snap.max(4), 256).map_err(PlanError::Invalid)?
    };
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
            false))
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
                false)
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
            transient: true,
            confidence: Confidence::Exact,
        });
        upload_host_ids.push(file_id);
        upload_host_ids.push(host_id);
        if df.fp8 {
            // Both packed host copies coexist while quantise_all fills them.
            for (device_name, name) in [("wq", "packed_fp8_host"), ("head_q", "packed_head_host")] {
                let bytes = table.rows().iter().find(|r| r.spec.name == device_name).unwrap().spec.bytes;
                upload_host_ids.push(ledger.push(PlannedRow {
                    owner: "dflash upload",
                    name,
                    index: None,
                    backing: PlanBacking::Host,
                    alias_of: None,
                    bytes: bytes as u64,
                    count: 1,
                    stride_bytes: 0,
                    lifetime: Lifetime::Boot,
                    kind: RowKind::Required,
                    transient: true,
                    confidence: Confidence::Exact,
                }));
            }
        }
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
                false)
            .map_err(PlanError::Invalid)?;
        let mws_sizes = Qwen4WorkspaceSizes::new(cfg, mrows, mrows.min(256));
        let mws_table = BufTable::from_array("qwen4 mtp workspace", mws_sizes.specs());
        let mws_ids = ledger
            .add_table(
                "qwen4 mtp workspace",
                &mws_table,
                Lifetime::Boot,
                RowKind::Required,
                false)
            .map_err(PlanError::Invalid)?;
        let head_table = mtp_head_specs(cfg, slots, mrows, mrows);
        let head_ids = ledger
            .add_table(
                "mtp head",
                &head_table,
                Lifetime::Boot,
                RowKind::Required,
                false)
            .map_err(PlanError::Invalid)?;
        drafter_complete_ids.extend(bank_ids);
        drafter_complete_ids.extend(mws_ids);
        drafter_complete_ids.extend(head_ids);
    }

    // cuBLASLt workspace + initial logits staging
    let lt_table = tenyak_cuda::Lt::specs(64).ok_or_else(|| PlanError::Invalid("Lt(64) overflow".into()))?;
    let lt_ids = ledger
        .add_table("lt workspace", &lt_table, Lifetime::Boot, RowKind::Required, false)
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
        false);

    let (worker_stage_ids, fg_stage_ids) = staging_rows(&mut ledger, inputs).map_err(PlanError::Invalid)?;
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
                false)
            .map_err(PlanError::Invalid)?;
        let merge = tcfg.spatial_merge_size.max(1);
        let cap = match qinfo.mrope_pool {
            Some(cap) => cap,
            None => {
                let merge2 = merge.checked_mul(merge).ok_or_else(|| {
                    PlanError::Invalid("vision merge size overflows".into())
                })?;
                let per_slot = (vinfo.max_patches.max(1) / merge2).max(1);
                slots
                    .checked_mul(per_slot)
                    .ok_or_else(|| PlanError::Invalid("vision rope pool overflows".into()))?
            }
        };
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
                false)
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
            false)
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
        let prior_bytes = checked_mul(old_segs, snap_seg, "rollback snapshot prior").map_err(PlanError::Invalid)?;
        let grown_bytes = checked_mul(new_segs, snap_seg, "rollback snapshot grown").map_err(PlanError::Invalid)?;
        snap_old_id = Some(ledger.push(PlannedRow {
            owner: "rollback snapshot",
            name: "snap_buf_prior",
            index: None,
            backing: PlanBacking::Device,
            alias_of: None,
            bytes: prior_bytes,
            count: 1,
            stride_bytes: 0,
            lifetime: Lifetime::LongPrefill,
            kind: RowKind::RequiredLazy,
            transient: true,
            confidence: Confidence::Exact,
        }));
        snap_new_id = Some(ledger.push(PlannedRow {
            owner: "rollback snapshot",
            name: "snap_buf_grown",
            index: None,
            backing: PlanBacking::Device,
            alias_of: None,
            bytes: grown_bytes,
            count: 1,
            stride_bytes: 0,
            lifetime: Lifetime::LongPrefill,
            kind: RowKind::RequiredLazy,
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
        false);

    // optional coded slab rows + prefix RAM row
    let (_dense_pack_ids, dense_slab_bytes, dense_pack_bytes) =
        add_packer_rows(&mut ledger, &inputs.coded.dense_rows).map_err(PlanError::Invalid)?;
    let (_both_pack_ids, both_slab_bytes, both_pack_bytes) =
        add_packer_rows(&mut ledger, &inputs.coded.both_rows).map_err(PlanError::Invalid)?;
    let ram_requested = crate::memplan::model::normalize_prefix_ram(
        inputs.prefix.as_ref().map_or(0, |p| p.store_ram_requested),
    )?;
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
            false);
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
    let ram_base_bytes = pack_base_bytes.max(attach_workers_bytes);

    let warm_claim_without_slab = {
        let state_bytes = u64::try_from(state_plan.device_bytes())
            .map_err(|_| PlanError::Invalid("state bytes exceed u64".into()))?;
        let a = checked_add(state_bytes, kv_counted, "warmer claim").map_err(PlanError::Invalid)?;
        let b = checked_add(a, ws_device, "warmer claim").map_err(PlanError::Invalid)?;
        checked_add(b, 8u64 << 30, "warmer claim").map_err(PlanError::Invalid)?
    };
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
        .checked_sub(worker_bytes)
        .and_then(|v| v.checked_sub(steady_attach_bytes))
        .ok_or_else(|| PlanError::Invalid("lazy growth underflows phase peak".into()))?;

    Ok(LayoutFacts {
        ledger,
        phases,
        layout_max_len,
        base_bytes: boot_base_bytes,
        warm_claim_without_slab,
        kv_counted,
        kv_slot,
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
        prefix_prepared_extra_bytes: 0,
        prefix_prepared_snap_extra_bytes: 0,
        ram_store_max: ram_requested,
        prefix_info: inputs.prefix.clone(),
        warmable_for_coding: if inputs.weights.imported { 0 } else { inputs.weights.warmable },
    })
}

// --------------------------------------------------------------- Dense-KV

fn build_dense_kv(inputs: &PlanInputs) -> Result<LayoutFacts, PlanError> {
    let invalid = PlanError::Invalid;
    let cfg = inputs
        .dense
        .as_ref()
        .ok_or_else(|| invalid("Dense-KV plan needs DenseKvConfig".into()))?;
    cfg.validate().map_err(invalid)?;
    if inputs.slots == 0 || inputs.max_len == 0 || inputs.max_tokens == 0 || inputs.logits_rows == 0 {
        return Err(invalid(
            "Dense-KV plan needs positive slots, max_len, max_tokens and logits_rows".into(),
        ));
    }
    if inputs.vision.is_some() {
        return Err(invalid("Dense-KV plan has no vision tower".into()));
    }
    if !matches!(inputs.drafter, DrafterInfo::Off) {
        return Err(invalid("Dense-KV plan has no drafter".into()));
    }
    if inputs.coded.requested || !inputs.coded.dense_rows.is_empty() || !inputs.coded.both_rows.is_empty() {
        return Err(invalid("Dense-KV plan has no coded weight packer".into()));
    }
    let paged = inputs.kv_pool.is_some();
    if paged && inputs.granularity == 0 {
        return Err(invalid("paged KV cache needs a VMM granularity".into()));
    }
    let g = if paged { inputs.granularity as usize } else { 1 };
    let state_plan = DenseKvStatePlan::with_granularity(
        cfg,
        inputs.slots,
        inputs.max_len,
        paged,
        inputs.kv_dtype,
        g,
    )
    .map_err(invalid)?;
    let layout_max_len = state_plan.max_len;
    let kv_slot = paged.then_some(KvSlotModel::DenseKv { state: state_plan });
    let kv_reach = if paged {
        checked_mul(
            inputs.slots as u64,
            state_plan.kv_fresh(layout_max_len) as u64,
            "Dense-KV KV reach",
        )
        .map_err(invalid)?
    } else {
        0
    };
    let kv_counted = if paged { inputs.kv_pool.unwrap_or(0).min(kv_reach) } else { 0 };
    let mut ledger = Ledger::new();

    let remaining = inputs.weights.warmable.saturating_sub(inputs.weights.resident);
    let weights_id = (remaining > 0).then(|| {
        ledger.add(
            "model weights",
            "weights",
            PlanBacking::Device,
            remaining,
            1,
            0,
            Lifetime::Boot,
            RowKind::Required,
            false,
        )
    });

    let state_table = BufTable::from_array("dense kv state", state_plan.specs());
    let mut state_ids = ledger
        .add_table("dense kv state", &state_table, Lifetime::Boot, RowKind::Required, false)
        .map_err(invalid)?;
    if paged && kv_counted > 0 {
        state_ids.push(ledger.add(
            "dense kv pool",
            "mapped_reachable",
            PlanBacking::Map,
            kv_counted,
            1,
            0,
            Lifetime::Boot,
            RowKind::Required,
            false,
        ));
    }

    let ws_sizes = DenseKvWorkspaceSizes::new(cfg, inputs.max_tokens, inputs.logits_rows).map_err(invalid)?;
    let ws_table = BufTable::from_array("dense kv workspace", ws_sizes.specs());
    let ws_device = ws_table
        .total(BufBacking::Device)
        .map_err(|e| invalid(e.to_string()))
        .and_then(|v| u64::try_from(v).map_err(|_| invalid("Dense-KV workspace bytes exceed u64".into())))?;
    let ws_ids = ledger
        .add_table("dense kv workspace", &ws_table, Lifetime::Boot, RowKind::Required, false)
        .map_err(invalid)?;

    let rope_table = BufTable::from_array(
        "rope table",
        crate::rope::RopeTable::specs_for(cfg.rotary_dim, layout_max_len, 0).map_err(invalid)?,
    );
    let rope_ids = ledger
        .add_table("rope table", &rope_table, Lifetime::Boot, RowKind::Required, false)
        .map_err(invalid)?;

    let raw_snap = state_plan.snapshot_bytes() as u64;
    let snap_seg = align_up(raw_snap.max(4), 256).map_err(invalid)?;
    let snap_id = ledger.add(
        "rollback snapshot",
        "snap_buf",
        PlanBacking::Device,
        snap_seg,
        1,
        0,
        Lifetime::Boot,
        RowKind::Required,
        false,
    );

    let lt_table = tenyak_cuda::Lt::specs(64).ok_or_else(|| invalid("Lt(64) overflow".into()))?;
    let lt_ids = ledger
        .add_table("lt workspace", &lt_table, Lifetime::Boot, RowKind::Required, false)
        .map_err(invalid)?;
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
    );
    let (worker_stage_ids, fg_stage_ids) = staging_rows(&mut ledger, inputs).map_err(invalid)?;
    let mut staging_ids = worker_stage_ids.clone();
    staging_ids.extend(fg_stage_ids.iter().copied());

    let raw_prefix_snap = if inputs.prefix.is_none() { 0 } else { raw_snap };
    let (pre_ids, ring_ids, pre_seg, pre_bytes, ring_bytes) =
        add_pre_prefix(&mut ledger, inputs, raw_prefix_snap).map_err(invalid)?;
    let ram_requested = crate::memplan::model::normalize_prefix_ram(
        inputs.prefix.as_ref().map_or(0, |p| p.store_ram_requested),
    )?;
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
        );
    }

    let mut base_ids: Vec<usize> = Vec::new();
    if let Some(id) = weights_id {
        base_ids.push(id);
    }
    base_ids.extend(state_ids.iter().copied());
    base_ids.extend(ws_ids.iter().copied());
    base_ids.extend(rope_ids.iter().copied());
    base_ids.push(snap_id);
    base_ids.extend(lt_ids.iter().copied());
    base_ids.push(init_stage_id);
    let base_total = ledger.totals(&base_ids).map_err(invalid)?.bytes;

    let stage_rows = inputs.logits_rows.max(1) as u64;
    let stage_new_bytes = checked_mul(stage_rows, cfg.vocab_size as u64, "logits staging growth")
        .and_then(|v| checked_mul(v, 2, "logits staging growth"))
        .map_err(invalid)?;
    let stage_new_id = (stage_new_bytes > 4096).then(|| {
        ledger.add(
            "logits staging",
            "logits_stage_grown",
            PlanBacking::Pinned,
            stage_new_bytes,
            1,
            0,
            Lifetime::LongPrefill,
            RowKind::RequiredLazy,
            false,
        )
    });
    // A grow still holds the previous allocation until the new one succeeds;
    // the largest reachable previous allocation is max(4096, (rows-1)*vocab*2).
    let stage_prior_bytes = checked_mul(stage_rows.saturating_sub(1), cfg.vocab_size as u64,
                                        "logits staging prior")
        .and_then(|v| checked_mul(v, 2, "logits staging prior"))
        .map_err(invalid)?
        .max(4096);
    let stage_prior_id = (stage_new_id.is_some() && stage_prior_bytes > 4096).then(|| {
        ledger.add(
            "logits staging",
            "logits_stage_prior",
            PlanBacking::Pinned,
            stage_prior_bytes,
            1,
            0,
            Lifetime::LongPrefill,
            RowKind::RequiredLazy,
            true,
        )
    });

    let mut long_base = base_ids.clone();
    long_base.extend(staging_ids.iter().copied());
    long_base.extend(pre_ids.iter().copied());
    long_base.extend(ring_ids.iter().copied());
    let mut long_final = long_base.clone();
    if let Some(grown) = stage_new_id {
        long_final = variant(&long_base, &[init_stage_id], &[grown]);
    }

    let mut phases = Vec::new();
    let mut warm_load = base_ids.clone();
    warm_load.extend(staging_ids.iter().copied());
    let mut boot_substeps = vec![make_substep(&ledger, "warm load", warm_load.clone(), base_total).map_err(invalid)?];
    if !pre_ids.is_empty() || !ring_ids.is_empty() {
        let mut attach = warm_load;
        attach.extend(pre_ids.iter().copied());
        attach.extend(ring_ids.iter().copied());
        boot_substeps.push(make_substep(&ledger, "attachments", attach, base_total).map_err(invalid)?);
    }
    phases.push(make_phase(PhaseKind::Boot, boot_substeps).map_err(invalid)?);

    let mut warm_ids = base_ids.clone();
    warm_ids.extend(staging_ids.iter().copied());
    warm_ids.extend(pre_ids.iter().copied());
    warm_ids.extend(ring_ids.iter().copied());
    phases.push(
        make_phase(
            PhaseKind::Warm,
            vec![make_substep(&ledger, "loading", warm_ids, base_total).map_err(invalid)?],
        )
        .map_err(invalid)?,
    );

    let mut steady_ids = base_ids.clone();
    steady_ids.extend(fg_stage_ids.iter().copied());
    steady_ids.extend(pre_ids.iter().copied());
    steady_ids.extend(ring_ids.iter().copied());
    phases.push(
        make_phase(
            PhaseKind::Steady,
            vec![make_substep(&ledger, "steady", steady_ids, base_total).map_err(invalid)?],
        )
        .map_err(invalid)?,
    );

    let mut long_substeps = Vec::new();
    if let Some(grown) = stage_new_id {
        let mut growth = long_base.clone();
        if let Some(prior) = stage_prior_id {
            growth = variant(&long_base, &[init_stage_id], &[grown, prior]);
        } else {
            growth.push(grown);
        }
        long_substeps.push(make_substep(&ledger, "logits stage growth", growth, base_total).map_err(invalid)?);
    }
    long_substeps.push(make_substep(&ledger, "long prefill", long_final.clone(), base_total).map_err(invalid)?);
    phases.push(make_phase(PhaseKind::LongPrefill, long_substeps).map_err(invalid)?);

    let mut required_peak = 0u64;
    phases = phase_by_peak(phases, &mut required_peak).map_err(invalid)?;

    let long_phase = phases.iter().find(|p| p.kind == PhaseKind::LongPrefill).unwrap();
    let long_peak_rows = &long_phase.substeps[long_phase.peak].rows;
    let pack_ids = variant(long_peak_rows, &worker_stage_ids, &[]);
    let pack_base_bytes = ledger.totals(&pack_ids).map_err(invalid)?.bytes;
    let mut attach_workers = base_ids.clone();
    attach_workers.extend(staging_ids.iter().copied());
    attach_workers.extend(pre_ids.iter().copied());
    attach_workers.extend(ring_ids.iter().copied());
    let attach_workers_bytes = ledger.totals(&attach_workers).map_err(invalid)?.bytes;
    let ram_base_bytes = pack_base_bytes.max(attach_workers_bytes);

    let state_bytes = u64::try_from(state_plan.device_bytes())
        .map_err(|_| invalid("Dense-KV state bytes exceed u64".into()))?;
    let warm_claim_without_slab = checked_add(state_bytes, kv_counted, "Dense-KV warmer claim")
        .and_then(|v| checked_add(v, ws_device, "Dense-KV warmer claim"))
        .and_then(|v| checked_add(v, MarginPolicy::DEFAULT.optional_floor, "Dense-KV warmer claim"))
        .map_err(invalid)?;
    let long_peak_bytes = phases
        .iter()
        .find(|p| p.kind == PhaseKind::LongPrefill)
        .map_or(0, |p| p.peak_bytes);
    let steady_attach_bytes = phases
        .iter()
        .find(|p| p.kind == PhaseKind::Steady)
        .map_or(0, |p| p.peak_bytes);
    let worker_bytes = ledger.totals(&worker_stage_ids).map_err(invalid)?.bytes;
    let lazy_extra_bytes = long_peak_bytes
        .checked_sub(worker_bytes)
        .and_then(|v| v.checked_sub(steady_attach_bytes))
        .ok_or_else(|| invalid("Dense-KV lazy growth underflows phase peak".into()))?;

    Ok(LayoutFacts {
        ledger,
        phases,
        layout_max_len,
        base_bytes: base_total,
        warm_claim_without_slab,
        kv_counted,
        kv_slot,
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
        prefix_prepared_extra_bytes: 0,
        prefix_prepared_snap_extra_bytes: 0,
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
        Some(
            crate::arch::inkling2::dspark::plan_state_with_granularity(
                m, slots, state_plan.max_len, paged, g, inputs.kv_dtype,
            )
            .map_err(PlanError::Invalid)?,
        )
    } else {
        None
    };
    let kv_slot = paged.then_some(KvSlotModel::Inkling { state: state_plan, dspark: dspark_plan });
    let kv_reach = if paged && slots > 0 {
        let per_slot = kv_slot.expect("paged").bytes_at(layout_max_len);
        checked_mul(slots as u64, per_slot, "Inkling reachable KV").map_err(PlanError::Invalid)?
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
        false);

    let state_table = BufTable::from_rows("inkling2 state", state_plan.specs());
    let mut state_ids = ledger
        .add_table("inkling2 state", &state_table, Lifetime::Boot, RowKind::Required, false)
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
            false);
        state_ids.push(id);
    }

    let ws_table = inkling_workspace_rows(cfg, max_tokens, logits_rows, num_pre_loop_blocks, iinfo.moed_max_t);
    let ws_device = ws_table
        .total(BufBacking::Device)
        .map_err(|e| PlanError::Invalid(e.to_string()))
        .and_then(|v| u64::try_from(v).map_err(|_| PlanError::Invalid("workspace bytes exceed u64".into())))?;
    let ws_ids = ledger
        .add_table("inkling2 workspace", &ws_table, Lifetime::Boot, RowKind::Required, false)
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
                false);
            let row_bytes = ledger.rows[id]
                .bytes
                .checked_mul(ledger.rows[id].count)
                .ok_or_else(|| PlanError::Invalid("derived weight bytes overflow".into()))?;
            derived_bytes = derived_bytes
                .checked_add(row_bytes)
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
    if dspark {
        let m = mtp_cfg.unwrap();
        let dp = dspark_plan.unwrap();
        dspark_state_bytes = dp.committed() as u64;
        let st = BufTable::from_rows("dspark state", dp.specs());
        dspark_state_ids = ledger
            .add_table("dspark state", &st, Lifetime::Boot, RowKind::Required, false)
            .map_err(PlanError::Invalid)?;
        let wt = crate::arch::inkling2::dspark::dspark_workspace_table(cfg, m, slots, max_tokens).map_err(PlanError::Invalid)?;
        dspark_ws_device = wt
            .total(BufBacking::Device)
            .map_err(|e| PlanError::Invalid(e.to_string()))
            .and_then(|v| u64::try_from(v).map_err(|_| PlanError::Invalid("DSpark workspace bytes exceed u64".into())))?;
        dspark_ws_ids = ledger
            .add_table("dspark workspace", &wt, Lifetime::Boot, RowKind::Required, false)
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
                    transient: false,
                    confidence: Confidence::Exact,
                });
                dspark_derived_ids.push(id);
            }
        }
        // ingest growth
        let (cap, seq_cap) = crate::arch::inkling2::dspark::ingest_initial_caps(slots, max_tokens);
        let old_bytes = crate::arch::inkling2::dspark::ingest_buffer_bytes(cap, seq_cap).max(16);
        let new_rows = max_tokens.max(cap);
        let new_seqs = slots.max(seq_cap);
        let new_bytes = crate::arch::inkling2::dspark::ingest_buffer_bytes(new_rows, new_seqs).max(16);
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
                transient: false,
                confidence: Confidence::Exact,
            });
            ingest_grown_ids.push(meta);
            ingest_grown_ids.push(stage);
        }
        // step logits
        let gamma = m.block_size.saturating_sub(1) as u64;
        let step_bytes = checked_mul(gamma, cfg.unpadded_vocab_size() as u64, "dspark step logits")
            .and_then(|v| checked_mul(v, 4, "dspark step logits"))
            .map_err(PlanError::Invalid)?
            .max(16);
        step_logits_id = Some(ledger.add(
            "dspark step logits",
            "step_logits_f32",
            PlanBacking::Device,
            step_bytes,
            1,
            0,
            Lifetime::LongPrefill,
            RowKind::RequiredLazy,
            false));
        // verify_sconv packed + desc
        let visits = cfg.effective_visits();
        let mut packed = 0u64;
        for &(_, phys, _) in &visits {
            let (heads, head_dim) = if cfg.is_global_layer(phys) {
                (cfg.num_key_value_heads, cfg.head_dim)
            } else {
                (cfg.swa_num_key_value_heads, cfg.swa_head_dim)
            };
            let kv_dim = checked_mul(heads as u64, head_dim as u64, "verify_sconv kv_dim")
                .map_err(PlanError::Invalid)?;
            let hidden = cfg.hidden_size as u64;
            let a = checked_mul(kv_dim, 2, "verify_sconv packed").map_err(PlanError::Invalid)?;
            let b = checked_mul(hidden, 2, "verify_sconv packed").map_err(PlanError::Invalid)?;
            let per_layer = checked_mul(
                checked_add(
                    checked_mul(a, 2, "verify_sconv packed").map_err(PlanError::Invalid)?,
                    checked_mul(b, 2, "verify_sconv packed").map_err(PlanError::Invalid)?,
                    "verify_sconv packed",
                )
                .map_err(PlanError::Invalid)?,
                16,
                "verify_sconv packed",
            )
            .map_err(PlanError::Invalid)?;
            packed = checked_add(packed, per_layer, "verify_sconv packed").map_err(PlanError::Invalid)?;
        }
        let desc = checked_mul(visits.len() as u64, 4, "verify_sconv desc")
            .and_then(|v| {
                checked_mul(
                    v,
                    std::mem::size_of::<tenyak_cuda::inkling2::SconvDesc>() as u64,
                    "verify_sconv desc",
                )
            })
            .map_err(PlanError::Invalid)?;
        packed_id = Some(ledger.add(
            "inkling2 verify_sconv",
            "packed",
            PlanBacking::Device,
            packed,
            1,
            0,
            Lifetime::LongPrefill,
            RowKind::RequiredLazy,
            false));
        desc_id = Some(ledger.add(
            "inkling2 verify_sconv",
            "desc",
            PlanBacking::Device,
            desc,
            1,
            0,
            Lifetime::LongPrefill,
            RowKind::RequiredLazy,
            false));
        // sconv snapshot bytes per slot (computed below for the rollback)
        let sconv_kv = checked_mul(state_plan.num_swa_visits as u64, 2, "sconv slot bytes")
            .and_then(|v| {
                checked_mul(v, state_plan.swa_kv_slice as u64, "sconv slot bytes")
            })
            .map_err(PlanError::Invalid)?;
        let fixed = u64::try_from(state_plan.fixed_per_slot())
            .map_err(|_| PlanError::Invalid("Inkling fixed state bytes exceed u64".into()))?;
        let sconv_slot_bytes = fixed
            .checked_sub(sconv_kv)
            .ok_or_else(|| PlanError::Invalid("Inkling sconv slot bytes underflow".into()))?;
        let max_n = slots.min(16);
        let new_slots = max_n as u64;
        let old_slots = if max_n > 1 { (max_n - 1) as u64 } else { 0 };
        if old_slots > 0 {
            let bytes = checked_mul(old_slots, sconv_slot_bytes, "verify_sconv prior")
                .map_err(PlanError::Invalid)?;
            sconv_old_id = Some(ledger.add(
                "inkling2 verify_sconv",
                "snap_buf_prior",
                PlanBacking::Device,
                bytes,
                1,
                0,
                Lifetime::LongPrefill,
                RowKind::RequiredLazy,
                true));
        }
        if new_slots > 0 {
            let bytes = checked_mul(new_slots, sconv_slot_bytes, "verify_sconv grown")
                .map_err(PlanError::Invalid)?;
            sconv_new_id = Some(ledger.add(
                "inkling2 verify_sconv",
                "snap_buf_grown",
                PlanBacking::Device,
                bytes,
                1,
                0,
                Lifetime::LongPrefill,
                RowKind::RequiredLazy,
                false));
        }
    }

    // rollback snapshot and prefix snapshot raw
    let swa_kv_slot = checked_mul(state_plan.num_swa_visits as u64, 2, "Inkling snapshot")
        .and_then(|v| checked_mul(v, state_plan.swa_kv_slice as u64, "Inkling snapshot"))
        .map_err(PlanError::Invalid)?;
    let fixed_slot = u64::try_from(state_plan.fixed_per_slot())
        .map_err(|_| PlanError::Invalid("Inkling fixed state bytes exceed u64".into()))?;
    let sconv_slot_bytes_base = fixed_slot
        .checked_sub(swa_kv_slot)
        .ok_or_else(|| PlanError::Invalid("Inkling rollback snapshot underflows".into()))?;
    let kv_len_slot = checked_mul(state_plan.num_global_visits as u64, 4, "Inkling snapshot")
        .map_err(PlanError::Invalid)?;
    let state_snap_raw = checked_add(
        checked_add(swa_kv_slot, sconv_slot_bytes_base, "Inkling snapshot").map_err(PlanError::Invalid)?,
        kv_len_slot,
        "Inkling snapshot",
    )
    .map_err(PlanError::Invalid)?;
    let dspark_snap_raw = if dspark {
        let m = mtp_cfg.unwrap();
        let dp = dspark_plan.unwrap();
        let kv_dim = checked_mul(m.num_key_value_heads as u64, m.head_dim as u64, "DSpark snapshot")
            .map_err(PlanError::Invalid)?;
        let a = checked_mul(dp.num_swa as u64, dp.ring_cap as u64, "DSpark snapshot")
            .and_then(|v| checked_mul(v, 2, "DSpark snapshot"))
            .and_then(|v| checked_mul(v, kv_dim, "DSpark snapshot"))
            .and_then(|v| checked_mul(v, 2, "DSpark snapshot"))
            .map_err(PlanError::Invalid)?;
        let frnn = checked_mul(m.hidden_size as u64, 2, "DSpark snapshot").map_err(PlanError::Invalid)?;
        checked_add(a, frnn, "DSpark snapshot").map_err(PlanError::Invalid)?
    } else {
        0
    };
    let raw_snap = if slots == 0 {
        0
    } else {
        checked_add(state_snap_raw, dspark_snap_raw, "Inkling snapshot").map_err(PlanError::Invalid)?
    };
    let snap_seg = if raw_snap == 0 {
        0
    } else {
        align_up(raw_snap.max(4), 256).map_err(PlanError::Invalid)?
    };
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
            false))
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
        let merge2 = merge
            .checked_mul(merge)
            .ok_or_else(|| PlanError::Invalid("vision merge size overflows".into()))?;
        let max_tokens_img = vinfo.max_patches.div_ceil(merge2).max(1);
        let ws_rows = crate::arch::inkling2::vision_inkling2::vision_workspace_rows(vcfg, max_tokens_img)
            .map_err(PlanError::Invalid)?;
        let vwt = BufTable::from_rows("inkling2 vision workspace", ws_rows);
        vision_ids.extend(
            ledger
                .add_table(
                    "inkling2 vision workspace",
                    &vwt,
                    Lifetime::Steady,
                    RowKind::Required,
                    false)
                .map_err(PlanError::Invalid)?,
        );
        let wrows = crate::arch::inkling2::vision_inkling2::vision_weight_rows(vcfg).map_err(PlanError::Invalid)?;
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
                false);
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
            false));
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
        .add_table("lt workspace", &lt_table, Lifetime::Boot, RowKind::Required, false)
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
        false);
    let (worker_stage_ids, fg_stage_ids) = staging_rows(&mut ledger, inputs).map_err(PlanError::Invalid)?;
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
            false)
        .map_err(PlanError::Invalid)?;
    let prompt_host_id = ledger.push(PlannedRow {
        owner: "inkling2 prompt logits host",
        name: "mirror",
        index: None,
        backing: PlanBacking::Host,
        alias_of: None,
        bytes: checked_mul(crate::runner::EXTRA_LOGITS_ROWS as u64, v_unpad as u64, "prompt logits host")
            .and_then(|v| checked_mul(v, 4, "prompt logits host"))
            .map_err(PlanError::Invalid)?,
        count: 1,
        stride_bytes: 0,
        lifetime: Lifetime::LongPrefill,
        kind: RowKind::RequiredLazy,
        transient: false,
        confidence: Confidence::Exact,
    });
    let stage_rows = logits_rows.max(1) as u64;
    let stage_new_bytes = checked_mul(stage_rows, v_unpad as u64, "logits staging growth")
        .and_then(|v| checked_mul(v, 4, "logits staging growth"))
        .map_err(PlanError::Invalid)?;
    let stage_new_id = ledger.add(
        "logits staging",
        "logits_stage_grown",
        PlanBacking::Pinned,
        stage_new_bytes,
        1,
        0,
        Lifetime::LongPrefill,
        RowKind::RequiredLazy,
        false);
    if dspark && slots.min(16) > 1 {
        let old_stage_rows_used = logits_rows.max(1).saturating_sub(1);
        if old_stage_rows_used > 0 {
            let old_stage_bytes = checked_mul(old_stage_rows_used as u64, v_unpad as u64, "logits staging prior")
                .and_then(|v| checked_mul(v, 4, "logits staging prior"))
                .map_err(PlanError::Invalid)?;
            old_stage_id = Some(ledger.add(
                "logits staging",
                "logits_stage_prior",
                PlanBacking::Pinned,
                old_stage_bytes,
                1,
                0,
                Lifetime::LongPrefill,
                RowKind::RequiredLazy,
                true));
        }
    }
    let (_dense_pack_ids, dense_slab_bytes, dense_pack_bytes) =
        add_packer_rows(&mut ledger, &inputs.coded.dense_rows).map_err(PlanError::Invalid)?;
    let ram_requested = crate::memplan::model::normalize_prefix_ram(
        inputs.prefix.as_ref().map_or(0, |p| p.store_ram_requested),
    )?;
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
            false);
    }

    let mut base_ids: Vec<usize> = vec![weights_id];
    base_ids.extend(state_ids);
    base_ids.extend(ws_ids);
    base_ids.extend(derived_ids);
    base_ids.extend(dspark_state_ids);
    base_ids.extend(dspark_ws_ids);
    let mut dspark_derived_bytes = 0u64;
    for &id in &dspark_derived_ids {
        let bytes = ledger.rows[id].charge().map_err(PlanError::Invalid)?;
        dspark_derived_bytes = dspark_derived_bytes
            .checked_add(bytes)
            .ok_or_else(|| PlanError::Invalid("DSpark derived bytes overflow".into()))?;
    }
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

    let warm_claim_without_slab = {
        let state_bytes = u64::try_from(state_plan.device_bytes())
            .map_err(|_| PlanError::Invalid("Inkling state bytes exceed u64".into()))?;
        let sums = [
            (state_bytes, "warmer claim"),
            (kv_counted, "warmer claim"),
            (ws_device, "warmer claim"),
            (derived_bytes, "warmer claim"),
            (dspark_state_bytes, "warmer claim"),
            (dspark_ws_device, "warmer claim"),
            (dspark_derived_bytes, "warmer claim"),
            (8u64 << 30, "warmer claim"),
        ];
        let mut total = 0u64;
        for (v, what) in sums {
            total = checked_add(total, v, what).map_err(PlanError::Invalid)?;
        }
        total
    };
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
        .checked_sub(worker_bytes)
        .and_then(|v| v.checked_sub(steady_attach_bytes))
        .ok_or_else(|| PlanError::Invalid("lazy growth underflows phase peak".into()))?;

    Ok(LayoutFacts {
        ledger,
        phases,
        layout_max_len,
        base_bytes: base_total,
        warm_claim_without_slab,
        kv_counted,
        kv_slot,
        required_peak,
        pack_base_bytes,
        ram_base_bytes,
        dense_slab_bytes,
        dense_pack_bytes,
        lazy_extra_bytes,
        both_slab_bytes: dense_slab_bytes,
        both_pack_bytes: dense_pack_bytes,
        prefix_snapshot_seg: pre_seg,
        prefix_snapshot_bytes: pre_bytes,
        disk_ring_bytes: ring_bytes,
        prefix_prepared_extra_bytes: 0,
        prefix_prepared_snap_extra_bytes: 0,
        ram_store_max: ram_requested,
        prefix_info: inputs.prefix.clone(),
        warmable_for_coding: 0,
    })
}

fn build_nemochonk(inputs: &PlanInputs, screen: bool) -> Result<LayoutFacts, PlanError> {
    let invalid = PlanError::Invalid;
    let cfg = inputs.nemo.as_ref().ok_or_else(|| invalid("NemoChonk plan needs model geometry".into()))?;
    if inputs.slots == 0 || !(1..=cfg.max_context).contains(&inputs.max_len) {
        return Err(invalid(format!("NemoChonk needs a positive slot count and a context of 1..={} tokens", cfg.max_context)));
    }
    if !tenyak_model::ModelArch::NemoChonk.caps().supports_kv(inputs.kv_dtype) {
        return Err(invalid(tenyak_model::ModelArch::NemoChonk.caps().kv_refusal(inputs.kv_dtype)));
    }
    let paged = inputs.kv_pool.is_some();
    if paged && (!inputs.granularity.is_power_of_two() || inputs.granularity > 1 << 30) {
        return Err(invalid("NemoChonk pooled KV requires a valid VMM granularity".into()));
    }
    let mtp_built = inputs.mtp_built();
    let g = if paged { inputs.granularity as usize } else { 1 };
    let state = NemoStatePlan::with_granularity(
        cfg,
        inputs.slots,
        inputs.max_len,
        paged,
        inputs.kv_dtype,
        g,
    )
    .map_err(invalid)?;
    let mtp_state = if mtp_built {
        Some(
            NemoSparsePlan::new(
                inputs.slots,
                inputs.max_len,
                cfg.mtp_layers,
                paged,
                inputs.kv_dtype,
                g,
            )
            .map_err(invalid)?,
        )
    } else {
        None
    };
    let kv_slot = paged.then_some(KvSlotModel::NemoChonk { state, mtp: mtp_state });
    let kv_per_slot = state.bytes_at(inputs.max_len)
        + mtp_state.map_or(0, |m| m.bytes_at(inputs.max_len));
    let kv_counted = inputs.kv_pool.unwrap_or(0).min(
        checked_mul(kv_per_slot as u64, inputs.slots as u64, "NemoChonk KV")
            .map_err(invalid)?,
    );
    let mut ledger = Ledger::new();
    let table = state.specs(cfg);
    let mut base = ledger.add_table("nemochonk state", &table, Lifetime::Boot, RowKind::Required, false)
        .map_err(invalid)?;
    if paged {
        base.push(ledger.add("nemochonk kv pool", "mapped_reachable", PlanBacking::Map,
            kv_counted, 1, 0, Lifetime::Boot, RowKind::Required, false));
    }
    use crate::arch::nemochonk::runner::{capacity, workspace_tables};
    let with_record = mtp_built;
    let max_tokens = capacity(inputs.max_tokens).max(1);
    for table in workspace_tables(cfg, max_tokens, inputs.max_len, inputs.logits_rows.max(1), with_record, screen) {
        base.extend(ledger.add_table(table.owner(), &table, Lifetime::Boot, RowKind::Required, false)
            .map_err(invalid)?);
    }
    if let Some(mtp_state) = mtp_state {
        let table = mtp_state.table("nemochonk MTP state");
        base.extend(ledger.add_table(table.owner(), &table, Lifetime::Boot, RowKind::Required, false)
            .map_err(invalid)?);
        let table = crate::arch::nemochonk::mtp::specs(
            cfg,
            inputs.slots,
            crate::arch::nemochonk::mtp::max_rows(max_tokens),
        );
        base.extend(ledger.add_table(table.owner(), &table, Lifetime::Boot, RowKind::Required, false)
            .map_err(invalid)?);
    }
    for table in [
        tenyak_cuda::Lt::specs(64).expect("Lt workspace"),
        crate::runner::logits_stage_specs(inputs.logits_rows.max(crate::runner::EXTRA_LOGITS_ROWS) * cfg.vocab * 4),
    ] {
        base.extend(ledger.add_table(table.owner(), &table, Lifetime::Boot, RowKind::Required, false).map_err(invalid)?);
    }
    // Vision tower workspace, lazy vision weights, and its output buffer.
    if let Some(vinfo) = inputs.vision {
        let vcfg = inputs
            .nemo_vision
            .as_ref()
            .ok_or_else(|| invalid("vision requested but the checkpoint has no vision_config".into()))?;
        let ws_rows = crate::arch::nemochonk::vision::vision_workspace_rows(vcfg, vinfo.max_patches);
        let vwt = BufTable::from_rows("nemochonk vision workspace", ws_rows);
        base.extend(
            ledger
                .add_table("nemochonk vision workspace", &vwt, Lifetime::Steady, RowKind::Required, false)
                .map_err(invalid)?,
        );
        if !inputs.weights.imported {
            let vw = vcfg.weight_bytes() as u64;
            if vw > 0 {
                base.push(ledger.add(
                    "nemochonk vision weights",
                    "vision_weights",
                    PlanBacking::Device,
                    vw,
                    1,
                    0,
                    Lifetime::Steady,
                    RowKind::Required,
                    false,
                ));
            }
        }
        let out_bytes = (vinfo.max_patches.max(1).div_ceil(4) as u64)
            .checked_mul(cfg.hidden as u64)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| invalid("NemoChonk vision_out bytes overflow".into()))?
            .max(256);
        base.push(ledger.add(
            "nemochonk vision_out",
            "vision_out",
            PlanBacking::Device,
            out_bytes,
            1,
            0,
            Lifetime::Steady,
            RowKind::Required,
            false,
        ));
    }
    // The same rows the runner's snapshot buffer and the prefix pool hold:
    // one live GDP bank plus conv history per GDP layer.
    let state_bytes = ledger.totals(&base).map_err(invalid)?.bytes;
    let raw_snap = if inputs.slots == 0 {
        0
    } else {
        state.snapshot_bytes() as u64
            + if mtp_built { cfg.hidden as u64 * 2 } else { 0 }
    };
    if raw_snap > 0 {
        let snap_seg = align_up(raw_snap.max(4), 256).map_err(invalid)?;
        base.push(ledger.add(
            "rollback snapshot",
            "snap_buf",
            PlanBacking::Device,
            snap_seg,
            1,
            0,
            Lifetime::Boot,
            RowKind::Required,
            false,
        ));
    }
    let (_dense_pack_ids, dense_slab_bytes, dense_pack_bytes) =
        add_packer_rows(&mut ledger, &inputs.coded.dense_rows).map_err(PlanError::Invalid)?;
    let raw_prefix_snap = if inputs.slots == 0 || inputs.prefix.is_none() { 0 } else { raw_snap };
    let (pre_ids, ring_ids, pre_seg, pre_bytes, ring_bytes) =
        add_pre_prefix(&mut ledger, inputs, raw_prefix_snap).map_err(invalid)?;
    let ram_requested = crate::memplan::model::normalize_prefix_ram(
        inputs.prefix.as_ref().map_or(0, |p| p.store_ram_requested),
    )?;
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
        );
    }
    base.push(ledger.add("model weights", "weights", PlanBacking::Device,
        inputs.weights.warmable.saturating_sub(inputs.weights.resident), 1, 0,
        Lifetime::Boot, RowKind::Required, false));
    let mut base_ids = base.clone();
    base_ids.extend(pre_ids.iter().copied());
    base_ids.extend(ring_ids.iter().copied());
    let base_bytes = ledger.totals(&base_ids).map_err(invalid)?.bytes;
    let (workers, foreground) = staging_rows(&mut ledger, inputs).map_err(invalid)?;
    let steady = variant(&base_ids, &[], &foreground);
    let loading = variant(&steady, &[], &workers);
    let phases = [
        (PhaseKind::Boot, "load weights", &loading),
        (PhaseKind::Warm, "loading", &loading),
        (PhaseKind::Steady, "resident", &steady),
        (PhaseKind::LongPrefill, "resident and state", &steady),
    ].into_iter().map(|(kind, name, rows)| {
        make_phase(kind, vec![make_substep(&ledger, name, rows.clone(), base_bytes)?])
    }).collect::<Result<Vec<_>, _>>().map_err(invalid)?;
    let required_peak = phases.iter().map(|p| p.peak_bytes).max().unwrap();
    Ok(LayoutFacts {
        ledger,
        phases,
        layout_max_len: inputs.max_len,
        base_bytes,
        warm_claim_without_slab: checked_add(state_bytes, crate::memguard::MarginPolicy::DEFAULT.optional_floor, "NemoChonk warmer claim").map_err(invalid)?,
        kv_counted,
        kv_slot,
        required_peak,
        pack_base_bytes: required_peak,
        ram_base_bytes: required_peak,
        dense_slab_bytes,
        dense_pack_bytes,
        both_slab_bytes: dense_slab_bytes,
        both_pack_bytes: dense_pack_bytes,
        prefix_snapshot_seg: pre_seg,
        prefix_snapshot_bytes: pre_bytes,
        disk_ring_bytes: ring_bytes,
        prefix_prepared_extra_bytes: 0,
        prefix_prepared_snap_extra_bytes: 0,
        ram_store_max: ram_requested,
        prefix_info: inputs.prefix.clone(),
        warmable_for_coding: if inputs.weights.imported { 0 } else { inputs.weights.warmable },
        ..Default::default()
    })
}
