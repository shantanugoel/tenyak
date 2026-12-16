//! The single formatting path for refusal, `memplan` and the server startup
//! report (issue #113 C4/C5).
use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::memplan::model::{format_gib, MemoryPlan};
use crate::memplan::plan::{PhaseKind, RowKind};

fn headroom(v: Option<i128>) -> String {
    match v {
        Some(b) => format!("{:.4} GiB", b as f64 / (1u64 << 30) as f64),
        None => "unknown".into(),
    }
}

/// The winning substep's reconcilable per-buffer table: every charged row
/// (owner, name/index, backing, count, bytes), owner subtotals, the limiting
/// row and a sum check.
pub fn format_peak_table(plan: &MemoryPlan) -> String {
    let phase = plan.phase(plan.peak_phase);
    let Some(s) = phase.peak_substep() else {
        return format!("phase={} peak {} bytes", phase.kind.name(), phase.peak_bytes);
    };
    let limit = s
        .limiting
        .map(|(o, n, b)| format!("limiting row {o}:{n} = {b} bytes"))
        .unwrap_or_else(|| "no limiting row".into());
    let mut out = String::new();
    let _ = writeln!(
        out,
        "phase={} substep={} bytes={} sum_check={} {}",
        phase.kind.name(),
        s.name,
        s.bytes,
        s.totals.bytes,
        limit,
    );
    let mut sum = 0u128;
    for &id in &s.rows {
        let r = &plan.rows[id];
        let charged = r.charge().unwrap_or(0);
        sum += charged as u128;
        if charged == 0 {
            continue;
        }
        let index = r.index.map(|i| format!("[{i}]")).unwrap_or_default();
        let _ = writeln!(
            out,
            "  row owner={} buffer={}{} backing={} count={} bytes={}",
            r.owner,
            r.name,
            index,
            r.backing.name(),
            r.count,
            charged,
        );
    }
    let mut by_owner: BTreeMap<&'static str, u64> = BTreeMap::new();
    for (owner, bytes) in &s.totals.by_owner {
        *by_owner.entry(owner).or_insert(0) += *bytes;
    }
    let owners: Vec<String> = by_owner
        .iter()
        .map(|(o, b)| format!("{o}={b}"))
        .collect();
    let _ = writeln!(out, "  owner_totals: {}", owners.join(" "));
    let _ = writeln!(
        out,
        "  sum_check: {} (rows={} bytes, recorded={} bytes)",
        if sum == s.bytes as u128 { "ok" } else { "MISMATCH" },
        sum,
        s.bytes,
    );
    out
}

fn phase_headroom(plan: &MemoryPlan, include_live: bool) -> String {
    let mut out = String::new();
    for p in plan.phases() {
        let mut by_owner: BTreeMap<&'static str, u64> = BTreeMap::new();
        for (owner, bytes) in &p.totals.by_owner {
            *by_owner.entry(owner).or_insert(0) += *bytes;
        }
        let owners: Vec<String> = by_owner
            .iter()
            .map(|(o, b)| format!("{o}={b}"))
            .collect();
        let total_head = plan
            .projections
            .total
            .map(|t| t as i128 - p.peak_bytes as i128);
        let live_head = plan
            .projections
            .available
            .map(|a| a as i128 - p.peak_bytes as i128);
        if include_live {
            let _ = writeln!(
                out,
                "phase {:<11} peak {} : {} bytes ({:.4} GiB) planned_headroom_total={} planned_headroom_live={} owners[{}]",
                p.kind.name(),
                p.substeps[p.peak].name,
                p.peak_bytes,
                crate::memguard::gib(p.peak_bytes),
                headroom(total_head),
                headroom(live_head),
                owners.join(" "),
            );
        } else {
            let _ = writeln!(
                out,
                "phase {:<11} peak {} : {} bytes ({:.4} GiB) planned_headroom_total={} owners[{}]",
                p.kind.name(),
                p.substeps[p.peak].name,
                p.peak_bytes,
                crate::memguard::gib(p.peak_bytes),
                headroom(total_head),
                owners.join(" "),
            );
        }
    }
    out
}

/// Planned headroom per phase including the live sample, with each phase
/// peak's owner subtotals (the compact startup summary's per-phase lines).
pub fn format_phase_headroom(plan: &MemoryPlan) -> String {
    phase_headroom(plan, true)
}

/// Sample-invariant per-phase planned headroom for `memplan`'s invariant section.
pub fn format_phase_headroom_static(plan: &MemoryPlan) -> String {
    phase_headroom(plan, false)
}

/// Full human-readable plan summary (heading, per-buffer peak table, phase
/// headroom, minima, effective choices and auto-offs).
pub fn format_plan(plan: &MemoryPlan) -> String {
    let mut out = String::new();
    let p = &plan.projections;
    let _ = writeln!(
        out,
        "memory plan: {} {} slots x {} tokens, required peak {} ({:.4} GiB, {:.4} GiB with {:.4} GiB startup allowance)",
        plan.arch.name(),
        plan.slots,
        plan.layout_max_len,
        plan.required_peak,
        crate::memguard::gib(plan.required_peak),
        crate::memguard::gib(plan.required_min_available),
        crate::memguard::gib(plan.policy.startup_unmodeled),
    );
    out.push_str(&format_peak_table(plan));
    out.push_str(&format_phase_headroom(plan));
    let _ = write!(
        out,
        "minimum MemAvailable: boot {:.4} GiB",
        crate::memguard::gib(plan.minima().boot)
    );
    if let Some(d) = &p.dense {
        let _ = write!(
            out,
            ", keep dense (plan-level) {:.4} GiB",
            crate::memguard::gib(d.min_available)
        );
    }
    if let Some(h) = &p.hc {
        let _ = write!(
            out,
            ", keep HC (plan-level) {:.4} GiB",
            crate::memguard::gib(h.min_available)
        );
    }
    out.push('\n');
    let _ = writeln!(
        out,
        "effective: coded {}, prefix RAM {}, snapshots {}, disk {}",
        p.effective.coding_name(
            plan.layout.dense_slab_bytes,
            plan.layout.both_slab_bytes
        ),
        format_gib(p.effective.ram_store_bytes),
        p.effective.snapshots,
        p.effective.disk
    );
    for a in &plan.auto_offs {
        let _ = writeln!(out, "{}", a.line());
    }
    out
}

/// Compact normal-startup summary: required peak/allowance, four per-phase
/// owner-subtotal/headroom lines and the effective line.  No per-buffer rows,
/// minima or auto-off duplicates (those are printed once by `report_lines`
/// and `log_pending_auto_offs`).
pub fn format_startup_summary(plan: &MemoryPlan) -> String {
    let p = &plan.projections;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "memory plan: {} {} slots x {} tokens, required peak {} ({:.4} GiB, {:.4} GiB with {:.4} GiB startup allowance)",
        plan.arch.name(),
        plan.slots,
        plan.layout_max_len,
        plan.required_peak,
        crate::memguard::gib(plan.required_peak),
        crate::memguard::gib(plan.required_min_available),
        crate::memguard::gib(plan.policy.startup_unmodeled),
    );
    out.push_str(&format_phase_headroom(plan));
    let _ = writeln!(
        out,
        "effective: coded {}, prefix RAM {}, snapshots {}, disk {}",
        p.effective.coding_name(
            plan.layout.dense_slab_bytes,
            plan.layout.both_slab_bytes
        ),
        format_gib(p.effective.ram_store_bytes),
        p.effective.snapshots,
        p.effective.disk
    );
    out
}

pub fn format_lines(plan: &MemoryPlan) -> Vec<String> {
    let m = plan.minima();
    let mut v = vec![format!(
        "[memory] minimum MemAvailable: boot {:.4} GiB keep_dense {} (plan-level) keep_hc {} (plan-level)",
        crate::memguard::gib(m.boot),
        m.dense
            .map(|b| format!("{:.4} GiB", crate::memguard::gib(b)))
            .unwrap_or_else(|| "n/a".into()),
        m.hc.map(|b| format!("{:.4} GiB", crate::memguard::gib(b)))
            .unwrap_or_else(|| "n/a".into()),
    )];
    v.push(format!("[memory] required_peak_bytes={}", plan.required_peak));
    let phases = plan
        .phases()
        .iter()
        .map(|p| format!("{}={}", p.kind.name(), p.peak_bytes))
        .collect::<Vec<_>>()
        .join(" ");
    v.push(format!("[memory] phases: {phases}"));
    v.push(format!("[memory] effective_peak_bytes={}", plan.effective_peak_bytes));
    v
}

/// The plan's Steady rows by owner under the effective choices, for the
/// runtime memory ledger (issue #114).  Optional rows are included only when
/// the effective plan keeps that feature; aliases, reserves and external rows
/// charge nothing.
pub fn steady_owner_rows(plan: &MemoryPlan) -> Vec<(&'static str, u64)> {
    let eff = plan.effective();
    let mut by: BTreeMap<&'static str, u64> = BTreeMap::new();
    let Some(sub) = plan.phase(PhaseKind::Steady).peak_substep() else {
        return Vec::new();
    };
    for &id in &sub.rows {
        let row = &plan.rows[id];
        if row.is_alias() || !row.backing.is_committed() {
            continue;
        }
        let active = match row.kind {
            RowKind::OptionalDense => eff.dense_coded,
            RowKind::OptionalHc => eff.hc_coded,
            RowKind::OptionalScratch => eff.dense_coded,
            RowKind::OptionalRam => eff.ram_store_bytes > 0,
            _ => true,
        };
        if !active {
            continue;
        }
        if row.owner == "prefix cache" && !eff.snapshots {
            continue;
        }
        if row.owner == "prefix disk ring" && !eff.disk {
            continue;
        }
        let bytes = row.charge().unwrap_or(0);
        *by.entry(row.owner).or_default() += bytes;
    }
    // The coded slab lives in the Warm phase's ledger rows but stays resident
    // at Steady; include the effective choice's slab + scratch (dense or both).
    if eff.dense_coded {
        let (want_slab, want_pack) = if eff.hc_coded && plan.layout.both_slab_bytes > 0 {
            (plan.layout.both_slab_bytes, plan.layout.both_pack_bytes)
        } else {
            (plan.layout.dense_slab_bytes, plan.layout.dense_pack_bytes)
        };
        let scratch_bytes = want_pack.saturating_sub(want_slab);
        let mut slab_added = false;
        for row in plan.rows.iter().filter(|r| r.owner == "coded packer") {
            if row.name == "slab" && row.bytes == want_slab && !slab_added {
                slab_added = true;
                *by.entry("coded packer").or_default() += row.charge().unwrap_or(0);
            } else if slab_added && row.name == "scratch" && row.bytes == scratch_bytes {
                *by.entry("coded packer").or_default() += row.charge().unwrap_or(0);
                break;
            }
        }
    }
    by.into_iter().collect()
}

/// Print the runtime memory ledger table for `stage` with `plan`'s Steady rows.
pub fn print_memledger(stage: &str, plan: &MemoryPlan) {
    let rows = steady_owner_rows(plan);
    tenyak_cuda::memledger::print_table(stage, &rows);
}
