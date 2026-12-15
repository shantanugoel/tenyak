//! One memory plan for both models (issue #113): the pure row ledger, the
//! four phases and their simultaneous substeps.  No GPU, no device pointer,
//! no environment, filesystem, procfs or mutable store is touched here.

use tenyak_cuda::bufspec::{BufBacking, BufRow, BufTable};

/// The backing of a planned row.  [`BufBacking`] covers the allocators'
/// storage; `Host` is a real host allocation (a Rust `Vec`, e.g. the DFlash2
/// packed weights, Inkling's prompt-logits mirror or a growth's zero fill)
/// that counts once on this shared-memory box.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlanBacking {
    Device,
    Pinned,
    Reserve,
    Map,
    External,
    Host,
}

impl PlanBacking {
    pub const fn name(self) -> &'static str {
        match self {
            PlanBacking::Device => "device",
            PlanBacking::Pinned => "pinned",
            PlanBacking::Reserve => "reserve",
            PlanBacking::Map => "map",
            PlanBacking::External => "external",
            PlanBacking::Host => "host",
        }
    }

    /// Whether this row commits physical memory on the shared host/device
    /// pool.  Reserve is address space only; External is already paid.
    pub const fn is_committed(self) -> bool {
        matches!(self, PlanBacking::Device | PlanBacking::Pinned | PlanBacking::Map | PlanBacking::Host)
    }
}

impl From<BufBacking> for PlanBacking {
    fn from(b: BufBacking) -> Self {
        match b {
            BufBacking::Device => PlanBacking::Device,
            BufBacking::Pinned => PlanBacking::Pinned,
            BufBacking::Reserve => PlanBacking::Reserve,
            BufBacking::Map => PlanBacking::Map,
            BufBacking::External => PlanBacking::External,
        }
    }
}

/// When a row is live in the four phases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifetime {
    Boot,
    Warm,
    Steady,
    LongPrefill,
}

impl Lifetime {
    pub const fn name(self) -> &'static str {
        match self {
            Lifetime::Boot => "Boot",
            Lifetime::Warm => "Warm",
            Lifetime::Steady => "Steady",
            Lifetime::LongPrefill => "LongPrefill",
        }
    }
}

/// The four phases of the plan; they can overlap in wall time, and a phase's
/// peak is the maximum simultaneous row sum of its substeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseKind {
    Boot,
    Warm,
    Steady,
    LongPrefill,
}

impl PhaseKind {
    pub const ALL: [PhaseKind; 4] = [PhaseKind::Boot, PhaseKind::Warm, PhaseKind::Steady, PhaseKind::LongPrefill];
    pub const fn name(self) -> &'static str {
        match self {
            PhaseKind::Boot => "Boot",
            PhaseKind::Warm => "Warm",
            PhaseKind::Steady => "Steady",
            PhaseKind::LongPrefill => "LongPrefill",
        }
    }
}

/// What a row belongs to for policy accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowKind {
    /// Required boot/steady row: always in the required peak.
    Required,
    /// Required lazy growth row (LongPrefill or a replacement predecessor).
    RequiredLazy,
    /// Dense coded slab row (optional).
    OptionalDense,
    /// Hyper-connection part of the coded slab (optional).
    OptionalHc,
    /// Pack scratch (optional, lives with the slab).
    OptionalScratch,
    /// Prefix-store RAM arena (optional).
    OptionalRam,
}

impl RowKind {
    pub const fn is_required(self) -> bool {
        matches!(self, RowKind::Required | RowKind::RequiredLazy)
    }
}

/// How sure the plan is that a row is really charged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Confidence {
    /// Exact bytes from a layout table or a fixed formula.
    Exact,
    /// Conservative bound (e.g. a host temporary or rounded stride).
    Conservative,
}

/// One planned row: a buffer (or a compressed run of identical buffers)
/// owned by an instance of an owner.  Alias rows carry the root they view
/// and contribute nothing; Reserve is VA only; External is already paid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedRow {
    pub owner: &'static str,
    pub name: &'static str,
    pub index: Option<usize>,
    pub backing: PlanBacking,
    pub alias_of: Option<(&'static str, Option<usize>)>,
    /// Bytes of one instance.
    pub bytes: u64,
    /// How many identical instances this row stands for (1 unless compressed).
    pub count: u64,
    /// Stride between instances, when `count > 1`.
    pub stride_bytes: u64,
    pub lifetime: Lifetime,
    pub kind: RowKind,
    /// Included in the historical total-based subtotal `H` (old plan
    /// composition: raw weights, engine, prefix, selected slab/RAM, rollback).
    pub historical: bool,
    /// A transient overlap row (replacement predecessor, upload file/host,
    /// vision rope overlap) live only in one substep.
    pub transient: bool,
    pub confidence: Confidence,
}

impl PlannedRow {
    pub fn is_alias(&self) -> bool {
        self.alias_of.is_some()
    }

    /// Bytes this row contributes to a physical sum: aliases, Reserve and
    /// External contribute nothing; everything else is `bytes * count`,
    /// checked.
    pub fn charge(&self) -> Result<u64, String> {
        if self.is_alias() || !self.backing.is_committed() {
            return Ok(0);
        }
        self.bytes
            .checked_mul(self.count)
            .ok_or_else(|| format!("{}:{} byte count overflows u64", self.owner, self.name))
    }

    pub fn total(&self) -> Result<u64, String> {
        self.bytes
            .checked_mul(self.count)
            .ok_or_else(|| format!("{}:{} byte count overflows u64", self.owner, self.name))
    }

    pub fn label(&self) -> String {
        match (self.alias_of, self.index) {
            (Some((root, _)), Some(i)) => format!("{}[{}] -> {}", self.name, i, root),
            (Some((root, _)), None) => format!("{} -> {}", self.name, root),
            (None, Some(i)) => format!("{}[{}]", self.name, i),
            (None, None) => self.name.to_string(),
        }
    }
}

/// A row range in [`MemoryPlan::rows`], with the checked sum of its physical
/// bytes and totals by owner/backing.
#[derive(Clone, Debug, Default)]
pub struct RowTotals {
    pub bytes: u64,
    pub by_owner: Vec<(&'static str, u64)>,
    pub by_backing: Vec<(PlanBacking, u64)>,
    pub host_bytes: u64,
    pub pinned_bytes: u64,
    pub committed_device_bytes: u64,
}

impl RowTotals {
    pub fn add_row(&mut self, row: &PlannedRow) -> Result<(), String> {
        let n = row.charge()?;
        self.bytes = self.bytes.checked_add(n).ok_or("plan row sum overflows u64")?;
        if n > 0 {
            match self.by_owner.iter_mut().find(|(o, _)| *o == row.owner) {
                Some(e) => e.1 += n,
                None => self.by_owner.push((row.owner, n)),
            }
            match self.by_backing.iter_mut().find(|(b, _)| *b == row.backing) {
                Some(e) => e.1 += n,
                None => self.by_backing.push((row.backing, n)),
            }
            match row.backing {
                PlanBacking::Host => self.host_bytes += n,
                PlanBacking::Pinned => self.pinned_bytes += n,
                PlanBacking::Device | PlanBacking::Map => self.committed_device_bytes += n,
                PlanBacking::Reserve | PlanBacking::External => {}
            }
        }
        Ok(())
    }
}

/// One simultaneous allocation substep within a phase.
#[derive(Clone, Debug)]
pub struct Substep {
    pub name: &'static str,
    /// Row ids into [`MemoryPlan::rows`].
    pub rows: Vec<usize>,
    /// Checked physical sum of the referenced rows.
    pub bytes: u64,
    pub totals: RowTotals,
    /// Incremental demand beyond the plan's baseline (the stable required
    /// steady/boot rows), signed; 0 when the substep is the baseline.
    pub incremental_bytes: u64,
    /// Winning/limiting row (owner, name, bytes) for diagnostics.
    pub limiting: Option<(&'static str, &'static str, u64)>,
}

/// One phase: named simultaneous substeps; its peak is the largest substep,
/// never their sum.
#[derive(Clone, Debug)]
pub struct Phase {
    pub kind: PhaseKind,
    pub substeps: Vec<Substep>,
    pub peak: usize,
    pub peak_bytes: u64,
    pub totals: RowTotals,
}

impl Phase {
    pub fn peak_substep(&self) -> Option<&Substep> {
        self.substeps.get(self.peak)
    }
}

/// Stable owner/row/index summary for reporting.
#[derive(Clone, Debug, Default)]
pub struct PlanSummary {
    pub rows: usize,
    pub expanded_rows: usize,
    pub peak_substep: String,
    pub required_peak_bytes: u64,
}

/// A ledger builder: rows are added once, phases reference row ids.
#[derive(Clone, Debug, Default)]
pub struct Ledger {
    pub rows: Vec<PlannedRow>,
}

impl Ledger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, row: PlannedRow) -> usize {
        let id = self.rows.len();
        self.rows.push(row);
        id
    }

    /// Add a table's rows, mapping each [`BufRow`] to a [`PlannedRow`].
    /// `historical` decides the historical-subtotal flag per row (name/index
    /// aware) so GDN parameter pairs and repacked rows can be excluded.
    #[allow(clippy::too_many_arguments)]
    pub fn add_table(
        &mut self,
        owner: &'static str,
        table: &BufTable,
        lifetime: Lifetime,
        kind: RowKind,
        transient: bool,
        mut historical: impl FnMut(&BufRow) -> bool,
    ) -> Result<Vec<usize>, String> {
        table.validate().map_err(|e| format!("{owner}: {e}"))?;
        let mut ids = Vec::with_capacity(table.rows().len());
        for row in table.rows() {
            let alias_of = row.spec.alias_of.map(|root| {
                let root_index = table
                    .rows()
                    .iter()
                    .find(|r| r.spec.name == root && (r.index.is_none() || r.index == row.index) && !r.is_alias())
                    .and_then(|r| r.index);
                (root, root_index)
            });
            let hist = historical(row) && !row.is_alias() && PlanBacking::from(row.backing).is_committed();
            let bytes = u64::try_from(row.spec.bytes).map_err(|_| format!("{owner}: row bytes exceed u64"))?;
            ids.push(self.push(PlannedRow {
                owner,
                name: row.spec.name,
                index: row.index,
                backing: row.backing.into(),
                alias_of,
                bytes,
                count: 1,
                stride_bytes: 0,
                lifetime,
                kind,
                historical: hist,
                transient,
                confidence: Confidence::Exact,
            }));
        }
        Ok(ids)
    }

    /// Add a single synthetic or compressed row.
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &mut self,
        owner: &'static str,
        name: &'static str,
        backing: PlanBacking,
        bytes: u64,
        count: u64,
        stride_bytes: u64,
        lifetime: Lifetime,
        kind: RowKind,
        historical: bool,
        transient: bool,
    ) -> usize {
        self.push(PlannedRow {
            owner,
            name,
            index: None,
            backing,
            alias_of: None,
            bytes,
            count,
            stride_bytes,
            lifetime,
            kind,
            historical: historical && backing.is_committed(),
            transient,
            confidence: Confidence::Exact,
        })
    }

    /// Add a compressed run of identical rows (count + stride); expansion
    /// yields one row per instance for diagnostics.
    #[allow(clippy::too_many_arguments)]
    pub fn add_run(
        &mut self,
        owner: &'static str,
        name: &'static str,
        backing: PlanBacking,
        bytes: u64,
        count: u64,
        stride_bytes: u64,
        lifetime: Lifetime,
        kind: RowKind,
        historical: bool,
        transient: bool,
    ) -> usize {
        self.add(owner, name, backing, bytes, count, stride_bytes, lifetime, kind, historical, transient)
    }

    /// Sum a set of row ids, checked, into totals.
    pub fn totals(&self, ids: &[usize]) -> Result<RowTotals, String> {
        let mut t = RowTotals::default();
        for &id in ids {
            let row = self.rows.get(id).ok_or_else(|| format!("plan row id {id} out of range"))?;
            t.add_row(row)?;
        }
        Ok(t)
    }

    /// Sum only the rows flagged historical among `ids`.
    pub fn historical_bytes(&self, ids: &[usize]) -> Result<u64, String> {
        let mut sum = 0u64;
        for &id in ids {
            let row = self.rows.get(id).ok_or_else(|| format!("plan row id {id} out of range"))?;
            if row.historical {
                sum = sum.checked_add(row.charge()?).ok_or("historical subtotal overflows u64")?;
            }
        }
        Ok(sum)
    }

    /// Sum only the rows of the given kind(s) among `ids`.
    pub fn kind_bytes(&self, ids: &[usize], keep: impl Fn(RowKind) -> bool) -> Result<u64, String> {
        let mut sum = 0u64;
        for &id in ids {
            let row = self.rows.get(id).ok_or_else(|| format!("plan row id {id} out of range"))?;
            if keep(row.kind) {
                sum = sum.checked_add(row.charge()?).ok_or("plan row sum overflows u64")?;
            }
        }
        Ok(sum)
    }

    /// Expand a (possibly compressed) row into its individual instances for
    /// diagnostics.
    pub fn expand(&self, id: usize) -> Result<Vec<PlannedRow>, String> {
        let row = self.rows.get(id).ok_or_else(|| format!("plan row id {id} out of range"))?;
        let mut out = Vec::new();
        let n = usize::try_from(row.count).map_err(|_| "row count exceeds usize")?;
        if n > 1_000_000 {
            return Err(format!("{}:{}: refusing to expand {n} rows", row.owner, row.name));
        }
        for i in 0..n {
            let mut r = row.clone();
            r.index = row.index.map(|base| base + i);
            r.count = 1;
            r.stride_bytes = 0;
            out.push(r);
        }
        Ok(out)
    }
}

/// Build one substep from row ids, computing bytes, totals and limiting row.
pub fn make_substep(
    ledger: &Ledger,
    name: &'static str,
    ids: Vec<usize>,
    base_bytes: u64,
) -> Result<Substep, String> {
    let totals = ledger.totals(&ids)?;
    let mut limiting: Option<(&'static str, &'static str, u64)> = None;
    for &id in &ids {
        let row = &ledger.rows[id];
        let n = row.charge()?;
        if n == 0 {
            continue;
        }
        let total = row.total()?;
        if limiting.is_none_or(|(_, _, b)| total > b) {
            limiting = Some((row.owner, row.name, total));
        }
    }
    let bytes = totals.bytes;
    Ok(Substep {
        name,
        rows: ids,
        bytes,
        totals,
        incremental_bytes: bytes.saturating_sub(base_bytes),
        limiting,
    })
}

/// Finish a phase from its substeps: pick the largest as peak (first on ties).
pub fn make_phase(kind: PhaseKind, substeps: Vec<Substep>) -> Result<Phase, String> {
    if substeps.is_empty() {
        return Err(format!("phase {} has no substeps", kind.name()));
    }
    let mut peak = 0usize;
    for (i, s) in substeps.iter().enumerate() {
        if s.bytes > substeps[peak].bytes {
            peak = i;
        }
    }
    let totals = substeps[peak].totals.clone();
    let peak_bytes = substeps[peak].bytes;
    Ok(Phase { kind, substeps, peak, peak_bytes, totals })
}

/// Validate the row invariants a plan must keep: every substep's referenced
/// rows exist, no alias/reserve/external contributes bytes, no row is listed
/// twice in one substep, and every phase's peak is its largest substep.
pub fn validate_phases(ledger: &Ledger, phases: &[Phase]) -> Result<(), String> {
    for phase in phases {
        for s in &phase.substeps {
            let mut seen = std::collections::HashSet::new();
            let mut sum = 0u64;
            for &id in &s.rows {
                let row = ledger.rows.get(id).ok_or_else(|| format!("phase {}: row {id} missing", phase.kind.name()))?;
                if !seen.insert(id) {
                    return Err(format!("phase {} substep {}: row {id} listed twice", phase.kind.name(), s.name));
                }
                if row.is_alias() || !row.backing.is_committed() {
                    continue;
                }
                sum = sum.checked_add(row.charge()?).ok_or("substep sum overflows u64")?;
            }
            if sum != s.bytes {
                return Err(format!(
                    "phase {} substep {}: recorded {} bytes, rows sum {sum}",
                    phase.kind.name(),
                    s.name,
                    s.bytes
                ));
            }
        }
        let max = phase.substeps.iter().map(|s| s.bytes).max().unwrap_or(0);
        if max != phase.peak_bytes || phase.substeps[phase.peak].bytes != max {
            return Err(format!("phase {} peak drifted from its largest substep", phase.kind.name()));
        }
    }
    Ok(())
}
