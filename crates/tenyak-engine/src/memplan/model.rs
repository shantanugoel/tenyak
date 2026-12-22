//! `MemoryPlan`: the one pure memory plan for Qwen4 and Inkling-2 (issue #113).
//!
//! [`MemoryPlan::build`] takes resolved [`PlanInputs`], a [`MemorySnapshot`]
//! and the [`MarginPolicy`]; it reads no environment, files, procfs or CUDA
//! and owns no device pointer or mutable store.  The engine, `memplan` and
//! `tenyak-serve` all project this object.

use std::fmt;

use tenyak_model::{
    Inkling2MtpConfig, Inkling2TextConfig, Inkling2VisionConfig, TextConfig, VisionConfig,
};

use crate::dense_kv::DenseKvConfig;
use crate::memguard::{gib128, MarginPolicy};
use crate::memplan::plan::{Phase, PhaseKind, PlannedRow};
use crate::memplan::layout;

/// Which architecture the inputs describe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanArch {
    Qwen4Moe,
    Inkling2Loop,
    NemoChonk,
    /// A dense, full-attention KV model with its own state/workspace rows (issue #237).
    DenseKv,
}

impl PlanArch {
    pub const fn name(self) -> &'static str {
        match self {
            PlanArch::Qwen4Moe => "Qwen4",
            PlanArch::Inkling2Loop => "Inkling-2",
            PlanArch::NemoChonk => "NemoChonk",
            PlanArch::DenseKv => "Dense-KV",
        }
    }
}

/// Where the VMM granularity came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GranularitySource {
    /// The driver (paged engine).
    Driver,
    /// A planning assumption (the CLI assumes 2 MiB for a pooled cache).
    Assumed,
    /// Dense layout: no VMM granularity needed.
    Dense,
}

/// What the state/workspace layouts need to know about the resolved drafter.
#[derive(Clone, Debug)]
pub enum DrafterInfo {
    Off,
    /// Qwen4's MTP head or Inkling-2's DSpark (built at engine build).
    CheckpointOwn,
    Dflash2(DflashInfo),
}

/// Resolved DFlash2 checkpoint facts, read from the header (no payload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DflashInfo {
    pub file_len: u64,
    /// Length of the packed device weight vector (`DflashDraft::load`'s walk).
    pub packed_len: u64,
    pub fp8: bool,
    /// The checkpoint's own MTP head is kept beside DFlash2 (`--mtp-head`), so
    /// the MTP aux rows count in the pooled reach.
    pub include_mtp: bool,
}

/// Prefix-cache configuration relevant to memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixInfo {
    /// Snapshots per slot (`--prefix-checkpoints`); 0 keeps only live ends.
    pub checkpoints: usize,
    /// Requested RAM arena bytes: a positive sub-block request is invalid and
    /// requests of at least one 2 MiB block round down to whole blocks in the
    /// plan, matching `Store::new`.
    pub store_ram_requested: u64,
    /// Disk tier configured: the tier's ring is allocated.
    pub disk_dir: bool,
    pub disk_budget: u64,
}


/// Match `Store::new`: zero stays zero; an explicit positive request
/// smaller than one 2 MiB block is an input error; larger requests round down
/// to whole 2 MiB blocks.
pub fn normalize_prefix_ram(raw: u64) -> Result<u64, PlanError> {
    let block = crate::prefixstore::BLOCK as u64;
    if raw == 0 {
        return Ok(0);
    }
    if raw < block {
        return Err(PlanError::Invalid(format!(
            "prefix store: {raw} bytes is less than one {block}-byte block"
        )));
    }
    Ok((raw / block) * block)
}

/// Resolved weight-store facts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightInfo {
    /// Logical warmable bytes the store will promote (n-grams excluded).
    pub warmable: u64,
    /// Logical bytes already resident (holder or warming credit).
    pub resident: u64,
    /// Weights imported from a holder: no local warm budget/promotion.
    pub imported: bool,
    /// The checkpoint's weights are not fully present: totals are partial and
    /// must never be reported as a verified fit.
    pub partial: bool,
    /// Streamed n-gram table bytes (reclaimable page cache; excluded from
    /// warmable bytes).
    pub ngram_bytes: u64,
}

/// Resolved coded-copy projections (metadata only; zero when not planned).
/// `dense_rows` / `both_rows` are the packer's rows (slab, device scratch and
/// the two pinned mirrors) from the one shared layout walk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodedInfo {
    pub dense_rows: Vec<tenyak_cuda::bufspec::BufRow>,
    pub both_rows: Vec<tenyak_cuda::bufspec::BufRow>,
    /// `TENYAK_CODED` requests coding (false for Off or when nothing is planned).
    pub requested: bool,
}

impl CodedInfo {
    pub fn none() -> Self {
        Self { dense_rows: Vec::new(), both_rows: Vec::new(), requested: false }
    }
    pub fn dense_bytes(&self) -> u64 {
        self.dense_rows.first().map_or(0, |r| r.spec.bytes as u64)
    }
    pub fn both_bytes(&self) -> u64 {
        self.both_rows.first().map_or(0, |r| r.spec.bytes as u64)
    }

}

/// Resolved Qwen4 metadata the pure layout needs.
#[derive(Clone, Debug)]
pub struct QwenInfo {
    pub cfg: TextConfig,
    pub vision: Option<VisionConfig>,
    /// Physical layers with a DeltaNet `A_log`/`dt_bias` pair.
    pub gdn_layers: Vec<usize>,
    /// Bytes of one n-gram table row (0 without a table).
    pub ngram_row_bytes: usize,
    /// `TENYAK_CHECK=mrope-pool` override, resolved by the adapter.
    pub mrope_pool: Option<usize>,
    /// The checkpoint carries an MTP head (`mtp.fc_embedding.weight` in the store), matching `Qwen4Weights::resolve`.
    pub has_mtp: bool,
}

/// Resolved Inkling-2 metadata the pure layout needs.
#[derive(Clone, Debug)]
pub struct InklingInfo {
    pub cfg: Inkling2TextConfig,
    pub mtp: Option<Inkling2MtpConfig>,
    /// The store carries `mtp.fuse_weight` (DSpark can actually load).
    pub has_fuse: bool,
    pub vision: Option<Inkling2VisionConfig>,
    /// Resolved `TENYAK_CHECK=moed-max-t` (default 16; 0 = tensor-core path).
    pub moed_max_t: usize,
    /// Physical-layer derived copies (one table per physical layer), pure
    /// metadata from the store index.
    pub derived_layers: Vec<Vec<tenyak_cuda::bufspec::BufRow>>,
    /// DSpark derived copies (alpha, per-layer fused copies, fold); None when
    /// no DSpark can run.
    pub dspark_derived: Option<DsparkDerivedInfo>,
}

#[derive(Clone, Debug, Default)]
pub struct DsparkDerivedInfo {
    /// `(name, bytes, count)` rows of the drafter's own device copies.
    pub rows: Vec<(&'static str, u64, u64)>,
}

/// The requested vision configuration (`--vision`/`--no-vision` resolved).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionInfo {
    pub max_patches: usize,
}

/// Everything the pure planner takes; the adapter resolves files, procfs,
/// CUDA and the environment before calling the plan.
#[derive(Clone, Debug)]
pub struct PlanInputs {
    pub arch: PlanArch,
    pub slots: usize,
    pub max_len: usize,
    pub max_tokens: usize,
    pub logits_rows: usize,
    pub kv_dtype: tenyak_cuda::kernels::KvDtype,
    /// Normalized pooled-KV budget (`None`: dense).
    pub kv_pool: Option<u64>,
    /// VMM granularity (1 for dense).
    pub granularity: u64,
    pub granularity_source: GranularitySource,
    pub drafter: DrafterInfo,
    pub warm_mode: u8,
    pub warm_threads: usize,
    pub vision: Option<VisionInfo>,
    pub prefix: Option<PrefixInfo>,
    pub weights: WeightInfo,
    pub coded: CodedInfo,
    pub qwen: Option<QwenInfo>,
    pub inkling: Option<InklingInfo>,
    pub dense: Option<DenseKvConfig>,
    pub nemo: Option<tenyak_model::nemochonk::NemoConfig>,
    pub nemo_vision: Option<tenyak_model::NemoVisionConfig>,
    /// Assumptions printed with the report (e.g. cold CLI has no holder).
    pub assumptions: Vec<String>,
}

impl PlanInputs {
    pub fn mtp_built(&self) -> bool {
        match &self.drafter {
            DrafterInfo::CheckpointOwn => match self.arch {
                PlanArch::Qwen4Moe => self.qwen.as_ref().is_some_and(|q| q.has_mtp),
                PlanArch::NemoChonk => self.nemo.as_ref().is_some_and(|n| n.mtp_layers > 0),
                PlanArch::Inkling2Loop => self.inkling.as_ref().is_some_and(|i| i.mtp.is_some() && i.has_fuse),
                PlanArch::DenseKv => false,
            },
            DrafterInfo::Dflash2(d) => match self.arch {
                PlanArch::Qwen4Moe => d.include_mtp && self.qwen.as_ref().is_some_and(|q| q.has_mtp),
                PlanArch::Inkling2Loop | PlanArch::NemoChonk | PlanArch::DenseKv => false,
            },
            DrafterInfo::Off => false,
        }
    }
    pub fn dflash(&self) -> Option<&DflashInfo> {
        match &self.drafter {
            DrafterInfo::Dflash2(d) => Some(d),
            _ => None,
        }
    }
    pub fn prefix_enabled(&self) -> bool {
        self.prefix.is_some()
    }
}

/// The machine snapshot: total/available are optional (unknown means no total
/// comparison and no definitive capacity claim); skip is `TENYAK_SKIP_MEMGUARD`.
#[derive(Clone, Copy, Debug, Default)]
pub struct MemorySnapshot {
    pub total: Option<u64>,
    pub available: Option<u64>,
    pub skip: bool,
    /// `tenyak-hold` import or a partially resident store.
    pub holder: bool,
    /// The granularity came from the driver (false: assumed/sentinel).
    pub granularity_from_driver: bool,
}

/// Why a plan could not be built or refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// Invalid resolved inputs (dimensions, granularity, explicit sub-block
    /// prefix-store request, incompatible options).  Structural: never bypassed.
    Invalid(String),
    /// The required configuration does not fit: carries the plan for the table
    /// and the deficit in bytes.
    DoesNotFit {
        required_peak: u64,
        allowance: u64,
        available: u64,
        deficit: u64,
        reason: String,
    },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanError::Invalid(s) => f.write_str(s),
            PlanError::DoesNotFit { required_peak, allowance, available, deficit, reason } => write!(
                f,
                "{reason}: required peak {:.4} GiB + {:.4} GiB allowance > MemAvailable {:.4} GiB (deficit {:.4} GiB, {} bytes)",
                crate::memguard::gib(*required_peak),
                crate::memguard::gib(*allowance),
                crate::memguard::gib(*available),
                crate::memguard::gib(*deficit),
                deficit
            ),
        }
    }
}
impl std::error::Error for PlanError {}

/// One automatic downgrade: requested, effective and the failed comparison.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutoOff {
    pub feature: &'static str,
    pub requested: String,
    pub effective: String,
    pub reason: String,
}

impl AutoOff {
    /// The one-line format both `memplan` and the server startup log use.
    /// Existing `[coded]` prefixes are kept; the prefix RAM line uses the
    /// `[memory] prefix RAM` form from the plan.
    pub fn line(&self) -> String {
        match self.feature {
            "coded" => format!(
                "[coded] off for this run: requested={} effective={} reason={}",
                self.requested, self.effective, self.reason
            ),
            "coded hc" => format!(
                "[coded] hc off for this run: requested={} effective={} reason={}",
                self.requested, self.effective, self.reason
            ),
            "prefix RAM" => format!(
                "[memory] prefix RAM requested={} effective={} reason={}",
                self.requested, self.effective, self.reason
            ),
            _ => format!(
                "[memory] {} requested={} effective={} reason={}",
                self.feature, self.requested, self.effective, self.reason
            ),
        }
    }
}

/// The effective optional choices after both projections.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EffectiveChoices {
    pub dense_coded: bool,
    pub hc_coded: bool,
    pub ram_store_bytes: u64,
    pub snapshots: bool,
    pub disk: bool,
}

impl EffectiveChoices {
    pub fn coding_name(&self, planned_dense: u64, planned_both: u64) -> &'static str {
        if planned_dense == 0 {
            "off"
        } else if self.dense_coded && self.hc_coded && planned_both > planned_dense {
            "dense+hc"
        } else if self.dense_coded {
            "dense"
        } else {
            "raw"
        }
    }
}

/// One optional candidate's evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateCheck {
    pub name: &'static str,
    pub whole_peak: u64,
    pub floor: u64,
    pub static_ok: bool,
    pub live_ok: bool,
    pub reason: Option<String>,
    /// The forecast's own reason (even when live admission succeeds).
    pub static_reason: Option<String>,
    /// Printed keep minimum: whole peak + startup allowance + floor, never
    /// below the required boundary (D3; the live check uses peak + floor).
    pub min_available: u64,
}

/// The per-slot KV floor report (issue #136): floor bytes for `rows`, the
/// smallest pooled budget that keeps this floor and one slot at max context,
/// and the slot cap at the plan's budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvFloorReport {
    pub rows: usize,
    pub floor_bytes: u64,
    /// The plan's pooled budget (clamped to reach: `layout.kv_counted`).
    pub budget: u64,
    /// `budget - (slots - 1) * floor_bytes`, saturating at 0.
    pub slot_cap: u64,
    /// `kv_fresh(max_len) + (slots - 1) * floor_bytes`: the budget that
    /// admits one slot at max context with the other slots at their floor.
    pub needed: u64,
    /// `slots * kv_fresh(max_len)`: the largest budget the pool can use.
    pub reach: u64,
}

/// The two projections of the same candidate rows (C4.4).
#[derive(Clone, Debug, Default)]
pub struct Projections {
    pub required_peak: u64,
    pub required_min_available: u64,
    pub required_static_ok: bool,
    pub required_static_reason: Option<String>,
    /// Required admission refused (with the winning rows, allowance and
    /// deficit in the plan): `build` retains the plan, `check` returns Err.
    pub required_refusal: Option<String>,
    pub required_deficit: u64,
    pub dense: Option<CandidateCheck>,
    pub hc: Option<CandidateCheck>,
    pub ram: Option<CandidateCheck>,
    pub available: Option<u64>,
    pub total: Option<u64>,
    pub effective: EffectiveChoices,
    pub static_choices: EffectiveChoices,
}

/// What one phase/substep contributes and its margins.
#[derive(Clone, Debug)]
pub struct PhaseReport {
    pub kind: PhaseKind,
    pub peak_substep: String,
    pub bytes: u64,
    pub incremental_bytes: u64,
    pub headroom_total: Option<i128>,
    pub headroom_available: Option<i128>,
    pub limiting: Option<(&'static str, &'static str, u64)>,
}

/// The complete memory plan.
#[derive(Clone, Debug)]
pub struct MemoryPlan {
    pub arch: PlanArch,
    pub slots: usize,
    pub max_len: usize,
    pub layout_max_len: usize,
    pub max_tokens: usize,
    pub logits_rows: usize,
    pub kv_dtype: tenyak_cuda::kernels::KvDtype,
    pub rows: Vec<PlannedRow>,
    pub phases: [Phase; 4],
    pub required_peak: u64,
    pub required_min_available: u64,
    pub layout: layout::LayoutFacts,
    pub projections: Projections,
    /// Winning substep of the required peak (index in its phase).
    pub peak_phase: PhaseKind,
    pub peak_substep: String,
    pub auto_offs: Vec<AutoOff>,
    /// Number of auto-off lines already emitted by a logger (`log_pending`).
    pub logged_auto_offs: usize,
    pub assumptions: Vec<String>,
    pub snapshot: MemorySnapshot,
    pub policy: MarginPolicy,
    pub effective_peak_bytes: u64,
    /// Whether the NemoChonk optional INT8 head screen workspace was kept.
    nemo_screen: bool,
}

impl MemoryPlan {
    /// Build and check one plan.  Pure: environment, files, procfs and CUDA
    /// facts are already resolved in `inputs` and `snapshot`.
    pub fn build(
        inputs: &PlanInputs,
        snapshot: &MemorySnapshot,
        policy: &MarginPolicy,
    ) -> Result<Self, PlanError> {
        let screen_supported = inputs.arch == PlanArch::NemoChonk
            && inputs
                .nemo
                .as_ref()
                .is_some_and(|c| crate::arch::nemochonk::head::ScreenWorkspace::supported(c.hidden, c.vocab));
        if !screen_supported {
            return Self::build_inner(inputs, snapshot, policy, false);
        }
        let with = Self::build_inner(inputs, snapshot, policy, true)?;
        if with.projections.required_refusal.is_some() {
            return Self::build_inner(inputs, snapshot, policy, false);
        }
        let without = Self::build_inner(inputs, snapshot, policy, false)?;
        if without.projections.required_refusal.is_some()
            || with.effective() == without.effective()
        {
            Ok(with)
        } else {
            Ok(without)
        }
    }

    fn build_inner(
        inputs: &PlanInputs,
        snapshot: &MemorySnapshot,
        policy: &MarginPolicy,
        nemo_screen: bool,
    ) -> Result<Self, PlanError> {
        let mut layout = layout::build_layout(inputs, nemo_screen)?;
        crate::memplan::plan::validate_phases(&layout.ledger, &layout.phases)
            .map_err(PlanError::Invalid)?;
        let rows = std::mem::take(&mut layout.ledger.rows);
        let phases: [Phase; 4] = layout.phases.clone().try_into().map_err(|_| {
            PlanError::Invalid("plan must have exactly four phases".into())
        })?;
        let mut peak_phase = PhaseKind::Boot;
        let mut required_peak = 0u64;
        let mut peak_substep = String::new();
        for p in &phases {
            if p.peak_bytes > required_peak {
                required_peak = p.peak_bytes;
                peak_phase = p.kind;
                peak_substep = p.substeps[p.peak].name.to_string();
            }
        }
        let required_min = policy.required_min(required_peak);
        let mut plan = MemoryPlan {
            arch: inputs.arch,
            slots: inputs.slots,
            max_len: inputs.max_len,
            layout_max_len: layout.layout_max_len,
            max_tokens: inputs.max_tokens,
            logits_rows: inputs.logits_rows,
            kv_dtype: inputs.kv_dtype,
            rows,
            phases,
            required_peak,
            required_min_available: required_min,
            layout,
            projections: Projections {
                required_peak,
                required_min_available: required_min,
                ..Projections::default()
            },
            peak_phase,
            peak_substep,
            auto_offs: Vec::new(),
            logged_auto_offs: 0,
            assumptions: inputs.assumptions.clone(),
            snapshot: *snapshot,
            policy: *policy,
            effective_peak_bytes: 0,
            nemo_screen,
        };
        plan.project(inputs, snapshot, policy)?;
        Ok(plan)
    }

    pub fn nemo_screen(&self) -> bool {
        self.nemo_screen
    }

    pub fn phases(&self) -> &[Phase; 4] {
        &self.phases
    }

    pub fn phase(&self, kind: PhaseKind) -> &Phase {
        &self.phases[PhaseKind::ALL.iter().position(|&k| k == kind).unwrap_or(0)]
    }

    pub fn effective(&self) -> &EffectiveChoices {
        &self.projections.effective
    }

    /// Minimum initial available memory for the three actionable thresholds.
    pub fn minima(&self) -> MemoryMinima {
        MemoryMinima {
            boot: self.projections.required_min_available,
            dense: self.projections.dense.as_ref().map(|c| c.min_available),
            hc: self.projections.hc.as_ref().map(|c| c.min_available),
        }
    }

    /// Per-slot KV floor report for `rows` (issue #136): requires a pooled
    /// plan, `0 < rows < max_len`.  The floor bytes are what one fresh slot
    /// maps at `rows`; `needed` is the smallest pooled budget that keeps the
    /// floor and admits one slot at max context; `needed - 1` does not.
    pub fn kv_floor_report(&self, rows: usize) -> Result<KvFloorReport, PlanError> {
        let model = self
            .layout
            .kv_slot
            .ok_or_else(|| PlanError::Invalid("a KV slot floor needs a pooled KV cache (--kv-cache-gb)".into()))?;
        if rows == 0 {
            return Err(PlanError::Invalid("--kv-slot-floor must be at least 1 row".into()));
        }
        if rows >= self.max_len {
            return Err(PlanError::Invalid(format!(
                "--kv-slot-floor {rows} must be below --max-len {}",
                self.max_len
            )));
        }
        let slots = self.slots as u64;
        let floor_bytes = model.bytes_at(rows);
        let max_fresh = model.bytes_at(self.max_len);
        let needed = max_fresh
            .checked_add((slots.saturating_sub(1)).saturating_mul(floor_bytes))
            .ok_or_else(|| PlanError::Invalid("KV floor needed budget overflows u64".into()))?;
        let reach = slots
            .checked_mul(max_fresh)
            .ok_or_else(|| PlanError::Invalid("KV pool reach overflows u64".into()))?;
        let budget = self.layout.kv_counted;
        let slot_cap = budget.saturating_sub(slots.saturating_sub(1).saturating_mul(floor_bytes));
        Ok(KvFloorReport { rows, floor_bytes, budget, slot_cap, needed, reach })
    }

    /// Log auto-off lines not emitted yet (returns them too).
    pub fn log_pending_auto_offs(&mut self) -> Vec<AutoOff> {
        let start = self.logged_auto_offs.min(self.auto_offs.len());
        let fresh = self.auto_offs[start..].to_vec();
        for a in &fresh {
            eprintln!("{}", a.line());
        }
        self.logged_auto_offs = self.auto_offs.len();
        fresh
    }

    /// The winning substep's reconcilable rows and limiting row for a refusal
    /// or diagnostic (owner, row, bytes, phase, sum).
    pub fn peak_summary(&self) -> String {
        crate::memplan::report::format_peak_table(self)
    }

    /// Project static and live checks and choose effective options.  This is
    /// the single policy switch (C4.4): both -> dense -> raw with requested
    /// whole-block RAM first, then repeat with RAM zero.
    fn project(
        &mut self,
        inputs: &PlanInputs,
        snapshot: &MemorySnapshot,
        policy: &MarginPolicy,
    ) -> Result<(), PlanError> {
        let required_peak = self.required_peak;
        let required_min = self.required_min_available;
        let avail = snapshot.available;
        let total = snapshot.total;
        let skip = snapshot.skip;

        // Structural validation of the requested RAM store happens even under
        // pressure: 0 is valid, a positive sub-block request is invalid, and
        // requests of at least one block round down exactly as `Store::new`.
        let raw_ram = inputs.prefix.as_ref().map(|p| p.store_ram_requested).unwrap_or(0);
        let ram_requested = normalize_prefix_ram(raw_ram)?;
        let snapshots = inputs.prefix.is_some();
        let disk = inputs.prefix.as_ref().is_some_and(|p| p.disk_dir);
        let coded = &inputs.coded;
        let hc_planned = coded.both_bytes() > coded.dense_bytes();
        let dense_planned = coded.dense_bytes() > 0 && coded.requested;

        // Required static capacity: total >= P + startup allowance.
        if inputs.weights.partial {
            let reason = "weights not fully present: partial/unknown (not a fit claim)".to_string();
            self.projections.required_peak = required_peak;
            self.projections.required_min_available = required_min;
            self.projections.required_static_ok = false;
            self.projections.required_static_reason = Some(reason.clone());
            self.projections.required_refusal = Some(reason.clone());
            self.projections.required_deficit = 0;
            self.projections.total = total;
            self.projections.available = avail;
            self.projections.effective = EffectiveChoices {
                dense_coded: false,
                hc_coded: false,
                ram_store_bytes: 0,
                snapshots,
                disk,
            };
            self.projections.static_choices = EffectiveChoices {
                dense_coded: false,
                hc_coded: false,
                ram_store_bytes: 0,
                snapshots,
                disk,
            };
            self.effective_peak_bytes = required_peak;
            self.auto_offs = Vec::new();
            return Ok(());
        }
        let required_min_u128 = required_peak as u128 + policy.startup_unmodeled as u128;
        let required_static_ok = match total {
            Some(t) => required_min_u128 <= t as u128,
            None => true,
        };
        let required_static_reason = if required_static_ok {
            None
        } else {
            let t = total.unwrap_or(0);
            Some(format!(
                "static capacity: total {:.4} GiB < required peak {:.4} GiB + {:.4} GiB allowance",
                crate::memguard::gib(t),
                crate::memguard::gib(required_peak),
                crate::memguard::gib(policy.startup_unmodeled)
            ))
        };
        if !required_static_ok {
            let t = total.unwrap_or(0);
            self.projections.required_peak = required_peak;
            self.projections.required_min_available = required_min;
            self.projections.required_static_ok = false;
            self.projections.required_static_reason = required_static_reason.clone();
            self.projections.required_refusal = required_static_reason;
            self.projections.required_deficit =
                required_min_u128.saturating_sub(t as u128).min(u64::MAX as u128) as u64;
            self.projections.total = total;
            self.projections.available = avail;
            self.projections.effective = EffectiveChoices {
                dense_coded: false,
                hc_coded: false,
                ram_store_bytes: 0,
                snapshots,
                disk,
            };
            self.projections.static_choices = EffectiveChoices {
                dense_coded: false,
                hc_coded: false,
                ram_store_bytes: 0,
                snapshots,
                disk,
            };
            self.effective_peak_bytes = required_peak;
            self.auto_offs = Vec::new();
            return Ok(());
        }
        // Required live check: available >= P + startup allowance (unless skip/unknown).
        // A live refusal still retains the plan and the static-capacity projection.
        let live_refusal = if !policy.required_fits(required_peak, avail, skip) {
            let a = avail.unwrap_or(0);
            Some(format!(
                "the required plan does not fit: peak {:.4} GiB + {:.4} GiB allowance > MemAvailable {:.4} GiB",
                crate::memguard::gib(required_peak),
                crate::memguard::gib(policy.startup_unmodeled),
                crate::memguard::gib(a)
            ))
        } else {
            None
        };
        if let Some(reason) = &live_refusal {
            let a = avail.unwrap_or(0);
            self.projections.required_peak = required_peak;
            self.projections.required_min_available = required_min;
            self.projections.required_static_ok = true;
            self.projections.required_refusal = Some(reason.clone());
            self.projections.required_deficit =
                required_min_u128.saturating_sub(a as u128).min(u64::MAX as u128) as u64;
            self.projections.total = total;
            self.projections.available = avail;
        }

        // Candidate checks are evaluated against the static forecast and the
        // live sample; D3: the forecast is display/static-only, not a veto.
        let warmable_for_budget = if inputs.weights.imported { 0 } else { inputs.weights.warmable };
        let warm_claim_base = self.layout.warm_claim_without_slab;
        let warmer_ok = |slab: u64| -> Result<(), String> {
            let Some(t) = total else { return Ok(()) };
            let claimed = warm_claim_base
                .checked_add(slab)
                .ok_or_else(|| "warmer claim overflows u64".to_string())?;
            let budget = t.saturating_sub(claimed);
            if (budget as u128) < warmable_for_budget as u128 {
                Err(format!(
                    "the warmer needs {:.4} GiB of weights but the budget would be {:.4} GiB (total {:.4} GiB - claimed {:.4} GiB)",
                    crate::memguard::gib(warmable_for_budget),
                    crate::memguard::gib(budget),
                    crate::memguard::gib(t),
                    crate::memguard::gib(claimed)
                ))
            } else {
                Ok(())
            }
        };

        // optional candidate check: T whole peak, static forecast S - (T + U),
        // and the live whole-peak test.  The forecast feeds the static column
        // and printed minima; it is not a veto (D3): the live check picks the
        // effective choice.
        let check_candidate = |name: &'static str,
                               kind: CandidateKind,
                               ram: u64,
                               _slope_h: u64|
         -> Result<CandidateCheck, String> {
            let whole_peak = self.layout.candidate_peak(kind, ram)?;
            // Both the forecast and live admission hold HC to 9 GiB (its
            // 1 GiB drift) and the other optional candidates to 8 GiB.
            let live_floor = match kind {
                CandidateKind::Hc => policy.hc_floor(),
                _ => policy.optional_floor,
            };
            let static_floor = live_floor;
            let min_available = policy.optional_min(whole_peak, live_floor, required_min);
            let mut static_reason = None;
            let start = avail.or_else(|| total.map(|t| t.saturating_sub(crate::memguard::HOST_BASELINE)));
            let static_ok = match (start, policy.optional_forecast(avail, total, whole_peak)) {
                (Some(s), Some(forecast)) if forecast < static_floor as i128 => {
                    static_reason = Some(format!(
                        "static forecast {:.4} GiB < {:.4} GiB floor (T {:.4} GiB, S {:.4} GiB, U {:.4} GiB)",
                        forecast as f64 / (1u64 << 30) as f64,
                        crate::memguard::gib(static_floor),
                        crate::memguard::gib(whole_peak),
                        crate::memguard::gib(s),
                        crate::memguard::gib(policy.startup_unmodeled)
                    ));
                    false
                }
                _ => true,
            };
            // warmer constraint applies only to coding candidates
            let mut live_reason = None;
            if matches!(kind, CandidateKind::Dense | CandidateKind::Hc) {
                if let Err(why) = warmer_ok(match kind {
                    CandidateKind::Hc => coded.both_bytes(),
                    CandidateKind::Dense => coded.dense_bytes(),
                    _ => 0,
                }) {
                    live_reason = Some(why.clone());
                    if static_reason.is_none() {
                        static_reason = Some(why);
                    }
                }
            }
            let static_ok = static_ok && static_reason.is_none();
            let live_ok = if live_reason.is_some() {
                false
            } else if skip {
                true
            } else if let Some(a) = avail {
                if (whole_peak as u128) + (live_floor as u128) > a as u128 {
                    let head = (a as u128).saturating_sub(whole_peak as u128);
                    live_reason = Some(format!(
                        "live headroom {:.4} GiB < {:.4} GiB floor (peak {:.4} GiB, MemAvailable {:.4} GiB)",
                        gib128(head),
                        crate::memguard::gib(live_floor),
                        crate::memguard::gib(whole_peak),
                        crate::memguard::gib(a)
                    ));
                    false
                } else {
                    true
                }
            } else {
                true
            };
            let reason = live_reason.or_else(|| static_reason.clone());
            Ok(CandidateCheck {
                name,
                whole_peak,
                floor: live_floor,
                static_ok,
                live_ok,
                reason,
                static_reason,
                min_available,
            })
        };

        // Candidate order: both (if requested) -> dense (if requested) -> raw,
        // for requested RAM first, then RAM zero (if requested).
        let ram_modes: Vec<u64> = if ram_requested > 0 { vec![ram_requested, 0] } else { vec![0] };
        #[derive(Clone)]
        struct Opt {
            dense: bool,
            hc: bool,
            ram: u64,
            kind: Option<CandidateKind>,
        }
        let build_opts = |ram: u64| -> Vec<Opt> {
            let mut v = Vec::new();
            if dense_planned && hc_planned {
                v.push(Opt { dense: true, hc: true, ram, kind: Some(CandidateKind::Hc) });
            }
            if dense_planned {
                v.push(Opt { dense: true, hc: false, ram, kind: Some(CandidateKind::Dense) });
            }
            v.push(Opt {
                dense: false,
                hc: false,
                ram,
                kind: if ram > 0 { Some(CandidateKind::Ram) } else { None },
            });
            v
        };
        let mut cache: Vec<(CandidateKind, u64, CandidateCheck)> = Vec::new();
        for &ram in &ram_modes {
            if dense_planned && hc_planned {
                let c = check_candidate("dense+hc", CandidateKind::Hc, ram, coded.both_bytes())
                    .map_err(PlanError::Invalid)?;
                cache.push((CandidateKind::Hc, ram, c));
            }
            if dense_planned {
                let c = check_candidate("dense", CandidateKind::Dense, ram, coded.dense_bytes())
                    .map_err(PlanError::Invalid)?;
                cache.push((CandidateKind::Dense, ram, c));
            }
            if ram > 0 {
                let c = check_candidate("prefix RAM", CandidateKind::Ram, ram, 0)
                    .map_err(PlanError::Invalid)?;
                cache.push((CandidateKind::Ram, ram, c));
            }
        }
        let check_of = |kind: CandidateKind, ram: u64| -> CandidateCheck {
            cache
                .iter()
                .find(|(k, r, _)| *k == kind && *r == ram)
                .map(|(_, _, c)| c.clone())
                .expect("candidate cache is populated before selection")
        };
        let eval_opt = |o: &Opt, live: bool, check_of: &dyn Fn(CandidateKind, u64) -> CandidateCheck| -> bool {
            match o.kind {
                None => true, // raw with no RAM can never fail an optional check
                Some(kind) => {
                    let c = check_of(kind, o.ram);
                    if live { c.live_ok } else { c.static_ok }
                }
            }
        };
        let mut static_eff = None;
        'outer_static: for &ram in &ram_modes {
            for o in build_opts(ram) {
                if eval_opt(&o, false, &check_of) {
                    static_eff = Some(EffectiveChoices {
                        dense_coded: o.dense,
                        hc_coded: o.hc,
                        ram_store_bytes: o.ram,
                        snapshots,
                        disk,
                    });
                    break 'outer_static;
                }
            }
        }
        let static_eff = static_eff.unwrap_or(EffectiveChoices {
            dense_coded: false,
            hc_coded: false,
            ram_store_bytes: 0,
            snapshots,
            disk,
        });
        let mut eff_opt = None;
        'outer_live: for &ram in &ram_modes {
            for o in build_opts(ram) {
                if eval_opt(&o, true, &check_of) {
                    eff_opt = Some(EffectiveChoices {
                        dense_coded: o.dense,
                        hc_coded: o.hc,
                        ram_store_bytes: o.ram,
                        snapshots,
                        disk,
                    });
                    break 'outer_live;
                }
            }
        }
        let eff = eff_opt.ok_or_else(|| PlanError::Invalid("no candidate matched".into()))?;
        // Candidate minima are invariant figures: report the dense/HC checks
        // at the requested RAM setting (not the live-dependent effective one)
        // so neither the peaks nor the minima drift with MemAvailable.
        let fixed_ram = ram_modes[0];
        let dense_check = if dense_planned {
            Some(check_of(CandidateKind::Dense, fixed_ram))
        } else {
            None
        };
        let hc_check = if dense_planned && hc_planned {
            Some(check_of(CandidateKind::Hc, fixed_ram))
        } else {
            None
        };
        let ram_check = if ram_requested > 0 {
            Some(check_of(CandidateKind::Ram, ram_requested))
        } else {
            None
        };

        // Failure reasons at the requested RAM setting, for the drop lines.
        let first_ram_reasons = if ram_requested > 0 {
            let mut v = Vec::new();
            for kind in [CandidateKind::Hc, CandidateKind::Dense, CandidateKind::Ram] {
                if let Some((_, _, c)) = cache.iter().find(|(k, r, _)| *k == kind && *r == ram_requested) {
                    if let Some(r) = &c.reason {
                        v.push(r.clone());
                    }
                }
            }
            v
        } else {
            Vec::new()
        };
        let mut auto_offs = Vec::new();
        if coded.requested && dense_planned && !eff.dense_coded {
            let reason = cache
                .iter()
                .find(|(k, r, _)| *k == CandidateKind::Dense && *r == eff.ram_store_bytes)
                .and_then(|(_, _, c)| c.reason.clone())
                .or_else(|| first_ram_reasons.first().cloned())
                .unwrap_or_else(|| "not selected".into());
            auto_offs.push(AutoOff {
                feature: "coded",
                requested: if hc_planned { "dense+hc".into() } else { "dense".into() },
                effective: "raw".into(),
                reason,
            });
        } else if coded.requested && dense_planned && hc_planned && eff.dense_coded && !eff.hc_coded {
            let reason = cache
                .iter()
                .find(|(k, r, _)| *k == CandidateKind::Hc && *r == eff.ram_store_bytes)
                .and_then(|(_, _, c)| c.reason.clone())
                .or_else(|| first_ram_reasons.first().cloned())
                .unwrap_or_else(|| "not selected".into());
            auto_offs.push(AutoOff {
                feature: "coded hc",
                requested: "dense+hc".into(),
                effective: "dense".into(),
                reason,
            });
        }
        if ram_requested > 0 && eff.ram_store_bytes == 0 {
            let reason = cache
                .iter()
                .find(|(k, r, _)| *k == CandidateKind::Ram && *r == ram_requested)
                .and_then(|(_, _, c)| c.reason.clone())
                .or_else(|| first_ram_reasons.first().cloned())
                .unwrap_or_else(|| "not selected".into());
            auto_offs.push(AutoOff {
                feature: "prefix RAM",
                requested: format_gib(ram_requested),
                effective: "0".into(),
                reason,
            });
        }

        let (eff, mut auto_offs) = if self.projections.required_refusal.is_some() {
            (static_eff.clone(), Vec::new())
        } else {
            (eff, auto_offs)
        };
        let eff_peak = self
            .layout
            .effective_peak(eff.dense_coded, eff.hc_coded, eff.ram_store_bytes)
            .map_err(PlanError::Invalid)?;
        self.effective_peak_bytes = eff_peak;
        self.auto_offs = std::mem::take(&mut auto_offs);
        self.projections = Projections {
            required_peak,
            required_min_available: required_min,
            required_static_ok,
            required_static_reason: None,
            required_refusal: self.projections.required_refusal.clone(),
            required_deficit: self.projections.required_deficit,
            dense: dense_check,
            hc: hc_check,
            ram: ram_check,
            available: avail,
            total,
            effective: eff,
            static_choices: static_eff,
        };
        Ok(())
    }

    /// Convenience check: build and return only the plan (refusals as Err).
    pub fn check(
        inputs: &PlanInputs,
        snapshot: &MemorySnapshot,
        policy: &MarginPolicy,
    ) -> Result<Self, PlanError> {
        let plan = Self::build(inputs, snapshot, policy)?;
        if let Some(reason) = &plan.projections.required_refusal {
            let avail = plan.projections.available.or(plan.projections.total).unwrap_or(0);
            let detail = plan.peak_summary();
            return Err(PlanError::DoesNotFit {
                required_peak: plan.required_peak,
                allowance: plan.policy.startup_unmodeled,
                available: avail,
                deficit: plan.projections.required_deficit,
                reason: format!("{reason}; {detail}; allowance={} bytes", plan.policy.startup_unmodeled),
            });
        }
        Ok(plan)
    }

    /// Recheck the selected optional slab before packing with a fresh sample
    /// and the live state: `mapped` pooled KV pages are already charged by the
    /// OS, `pending_warm` weights are still promoting, and `outstanding_extra`
    /// rows are still to allocate.  Downgrades only still-unallocated choices
    /// (HC first, then dense); never re-enables.  Returns the drops.
    pub fn recheck_packing(
        &mut self,
        available: Option<u64>,
        skip: bool,
        mapped_pool_bytes: u64,
        pending_warm_bytes: u64,
        outstanding_extra: u64,
    ) -> Result<Vec<AutoOff>, PlanError> {
        let mut drops = Vec::new();
        if !self.projections.effective.dense_coded {
            return Ok(drops);
        }
        let floor_dense = self.policy.optional_floor;
        let floor_hc = self.policy.hc_floor();
        let kv_remaining = self.layout.kv_counted.saturating_sub(mapped_pool_bytes);
        let base_out = (outstanding_extra as u128)
            + (kv_remaining as u128)
            + (pending_warm_bytes as u128);
        let test = |slab: u64, floor: u64| -> Option<String> {
            if skip {
                return None;
            }
            let avail = available?;
            let need = base_out + slab as u128;
            if need + floor as u128 > avail as u128 {
                let head = (avail as u128).saturating_sub(need);
                Some(format!(
                    "live headroom {:.4} GiB < {:.4} GiB floor (outstanding {:.4} GiB, MemAvailable {:.4} GiB)",
                    gib128(head),
                    crate::memguard::gib(floor),
                    gib128(need),
                    crate::memguard::gib(avail)
                ))
            } else {
                None
            }
        };
        if self.projections.effective.hc_coded {
            let slab = self.layout.hc_pack_bytes();
            if let Some(reason) = test(slab, floor_hc) {
                self.projections.effective.hc_coded = false;
                let a = AutoOff {
                    feature: "coded hc",
                    requested: "dense+hc".into(),
                    effective: "dense".into(),
                    reason,
                };
                self.auto_offs.push(a.clone());
                drops.push(a);
            }
        }
        if self.projections.effective.dense_coded {
            let slab = self.layout.dense_pack_bytes();
            if let Some(reason) = test(slab, floor_dense) {
                self.projections.effective.dense_coded = false;
                let a = AutoOff {
                    feature: "coded",
                    requested: "dense".into(),
                    effective: "raw".into(),
                    reason,
                };
                self.auto_offs.push(a.clone());
                drops.push(a);
            }
        }
        let eff = self.projections.effective.clone();
        self.effective_peak_bytes = self
            .layout
            .effective_peak(eff.dense_coded, eff.hc_coded, eff.ram_store_bytes)
            .map_err(PlanError::Invalid)?;
        Ok(drops)
    }

    /// Record that the runtime dropped coding after a packer failure: the
    /// retained effective choices and peak must describe the raw run.
    pub fn record_runtime_coded_off(&mut self) -> Result<(), PlanError> {
        self.projections.effective.dense_coded = false;
        self.projections.effective.hc_coded = false;
        let eff = self.projections.effective.clone();
        self.effective_peak_bytes = self
            .layout
            .effective_peak(eff.dense_coded, eff.hc_coded, eff.ram_store_bytes)
            .map_err(PlanError::Invalid)?;
        Ok(())
    }

    /// Prepare the prefix RAM store before allocation: validate and apply the
    /// 8 GiB floor against the fresh sample, dropping the whole request to 0
    /// (never shrinking to an intermediate value) while retaining snapshots
    /// and the disk tier.  Mandatory snapshot/ring rows are checked against
    /// LATE_MARGIN separately; a shortfall there is an error.
    ///
    /// The live comparison uses only outstanding increments still to come
    /// (`mandatory` snapshots/ring/KV/pending weights + future lazy rows +
    /// the selected coded pack + the requested RAM arena), on the same basis
    /// as [`Self::recheck_packing`].  Snapshot and ring bytes are computed
    /// from the supplied raw snapshot size and disk budget, so attaching a
    /// prefix cache to an engine built without `PlannedStartup::prefix`
    /// charges them too.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_prefix(
        &mut self,
        checkpoints: usize,
        requested_ram: u64,
        disk_dir: bool,
        disk_budget: u64,
        raw_snapshot_bytes: u64,
        available: Option<u64>,
        skip: bool,
        pending_warm: u64,
        mapped_pool_bytes: u64,
    ) -> Result<u64, PlanError> {
        let requested = normalize_prefix_ram(requested_ram)?;
        let snap_seg = if raw_snapshot_bytes == 0 {
            0
        } else {
            raw_snapshot_bytes
                .checked_add(255)
                .map(|v| v & !255)
                .ok_or_else(|| PlanError::Invalid("prefix snapshot segment overflows u64".into()))?
        };
        let count = checkpoints
            .checked_mul(self.slots)
            .and_then(|v| u64::try_from(v).ok())
            .ok_or_else(|| PlanError::Invalid("prefix snapshot count overflows".into()))?;
        let snap_rows = if checkpoints > 0 && self.slots > 0 && snap_seg > 0 {
            snap_seg
                .checked_mul(count)
                .ok_or_else(|| PlanError::Invalid("prefix snapshot bytes overflow u64".into()))?
        } else {
            0
        };
        let ring = if disk_dir {
            let slot_bytes: u64 = if disk_budget < (512u64 << 20) { 4 << 20 } else { 64 << 20 };
            slot_bytes
                .checked_mul(4)
                .ok_or_else(|| PlanError::Invalid("prefix disk ring overflows u64".into()))?
        } else {
            0
        };
        let kv_remaining = self.layout.kv_counted.saturating_sub(mapped_pool_bytes);
        let mandatory = snap_rows
            .checked_add(ring)
            .and_then(|v| v.checked_add(kv_remaining))
            .and_then(|v| v.checked_add(pending_warm))
            .ok_or_else(|| PlanError::Invalid("prefix mandatory demand overflows u64".into()))?;
        let late = self.policy.late_margin;
        if !skip {
            if let Some(a) = available {
                let need = mandatory as u128 + late as u128;
                if need > a as u128 {
                    let deficit = (need - a as u128).min(u64::MAX as u128) as u64;
                    return Err(PlanError::DoesNotFit {
                        required_peak: mandatory,
                        allowance: late,
                        available: a,
                        deficit,
                        reason: format!(
                            "prefix snapshots/ring mandatory shortfall; {}",
                            self.peak_summary()
                        ),
                    });
                }
            }
        }
        // Snapshot/ring bytes added beyond the plan's original rows (e.g. an
        // engine built without `PlannedStartup::prefix`) are not in the
        // original candidate peaks; carry them across repeated preparations.
        let snap_delta = snap_rows.saturating_sub(self.layout.prefix_snapshot_bytes);
        let ring_delta = ring.saturating_sub(self.layout.disk_ring_bytes);
        let extra = self
            .layout
            .prefix_prepared_extra_bytes
            .checked_add(snap_delta)
            .and_then(|v| v.checked_add(ring_delta))
            .ok_or_else(|| PlanError::Invalid("prefix prepared peak overflows u64".into()))?;
        let snap_extra = self
            .layout
            .prefix_prepared_snap_extra_bytes
            .checked_add(snap_delta)
            .ok_or_else(|| PlanError::Invalid("prefix prepared snapshot bytes overflow u64".into()))?;
        let mut effective = requested;
        if requested > 0 {
            let floor = self.policy.optional_floor;
            let pending_slab_pack = if self.projections.effective.hc_coded {
                self.layout.both_pack_bytes
            } else if self.projections.effective.dense_coded {
                self.layout.dense_pack_bytes
            } else {
                0
            };
            let outstanding = mandatory
                .checked_add(self.layout.lazy_extra_bytes)
                .and_then(|v| v.checked_add(pending_slab_pack))
                .and_then(|v| v.checked_add(requested))
                .ok_or_else(|| PlanError::Invalid("prefix outstanding demand overflows u64".into()))?;
            let mut fail: Option<String> = None;
            if !skip {
                if let Some(a) = available {
                    if (outstanding as u128) + (floor as u128) > a as u128 {
                        let head = (a as u128).saturating_sub(outstanding as u128);
                        fail = Some(format!(
                            "live headroom {:.4} GiB < {:.4} GiB floor (outstanding {:.4} GiB, MemAvailable {:.4} GiB)",
                            gib128(head),
                            crate::memguard::gib(floor),
                            crate::memguard::gib(outstanding),
                            crate::memguard::gib(a)
                        ));
                    }
                }
            }
            if let Some(reason) = fail {
                effective = 0;
                let a = AutoOff {
                    feature: "prefix RAM",
                    requested: format_gib(requested),
                    effective: "0".into(),
                    reason,
                };
                self.auto_offs.push(a);
            }
        }
        self.projections.effective.ram_store_bytes = effective;
        self.projections.effective.snapshots = checkpoints > 0;
        self.projections.effective.disk = disk_dir;
        let eff = self.projections.effective.clone();
        let base_peak = self
            .layout
            .effective_peak(eff.dense_coded, eff.hc_coded, eff.ram_store_bytes)
            .map_err(PlanError::Invalid)?;
        self.effective_peak_bytes = base_peak
            .checked_add(extra)
            .ok_or_else(|| PlanError::Invalid("prefix effective peak overflows u64".into()))?;
        self.layout.prefix_snapshot_seg = snap_seg;
        self.layout.prefix_snapshot_bytes = snap_rows;
        self.layout.disk_ring_bytes = ring;
        self.layout.prefix_prepared_extra_bytes = extra;
        self.layout.prefix_prepared_snap_extra_bytes = snap_extra;
        self.layout.prefix_info = Some(PrefixInfo {
            checkpoints,
            store_ram_requested: requested,
            disk_dir,
            disk_budget,
        });
        self.layout.ram_store_max = requested;
        Ok(effective)
    }

    /// A stable, normalized report (the one formatter used by refusal, CLI
    /// and startup).
    pub fn report(&self) -> String {
        crate::memplan::report::format_plan(self)
    }

    /// Compact actionable lines for `memplan` and the server startup log.
    pub fn report_lines(&self) -> Vec<String> {
        crate::memplan::report::format_lines(self)
    }
}

/// Minimum initial `MemAvailable` for the three actionable thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryMinima {
    pub boot: u64,
    pub dense: Option<u64>,
    pub hc: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateKind {
    Dense,
    Hc,
    Ram,
}

pub fn format_gib(bytes: u64) -> String {
    let g = bytes as f64 / (1u64 << 30) as f64;
    if g >= 1.0 {
        format!("{g:.1}GiB")
    } else {
        format!("{:.0}MiB", bytes as f64 / (1u64 << 20) as f64)
    }
}
