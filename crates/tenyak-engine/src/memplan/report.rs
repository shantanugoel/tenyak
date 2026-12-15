//! The single formatting path for refusal, `memplan` and the server startup
//! report (issue #113 C4/C5).
use crate::memplan::model::{format_gib, MemoryPlan};

pub fn format_plan(plan: &MemoryPlan) -> String {
    let mut out = String::new();
    let p = &plan.projections;
    out.push_str(&format!(
        "memory plan: {} {} slots x {} tokens, required peak {:.4} GiB ({:.4} GiB with {:.4} GiB startup allowance)\n",
        plan.arch.name(),
        plan.slots,
        plan.layout_max_len,
        crate::memguard::gib(plan.required_peak),
        crate::memguard::gib(plan.required_min_available),
        crate::memguard::gib(plan.policy.startup_unmodeled),
    ));
    let peak = plan.phase(plan.peak_phase);
    if let Some(s) = peak.peak_substep() {
        out.push_str(&format!(
            "  limiting substep: {} / {}: {:.4} GiB\n",
            peak.kind.name(),
            s.name,
            crate::memguard::gib(s.bytes)
        ));
        for (owner, bytes) in &s.totals.by_owner {
            out.push_str(&format!("    {owner}: {:.4} GiB\n", crate::memguard::gib(*bytes)));
        }
    }
    out.push_str(&format!(
        "  minimum MemAvailable: boot {:.4} GiB",
        crate::memguard::gib(plan.minima().boot)
    ));
    if let Some(d) = &p.dense {
        out.push_str(&format!(", keep dense (plan-level) {:.4} GiB", crate::memguard::gib(d.min_available)));
    }
    if let Some(h) = &p.hc {
        out.push_str(&format!(", keep HC (plan-level) {:.4} GiB", crate::memguard::gib(h.min_available)));
    }
    out.push('\n');
    out.push_str(&format!(
        "  effective: coded {}, prefix RAM {}, snapshots {}, disk {}\n",
        p.effective.coding_name(
            plan.layout.dense_slab_bytes,
            plan.layout.both_slab_bytes
        ),
        format_gib(p.effective.ram_store_bytes),
        p.effective.snapshots,
        p.effective.disk
    ));
    for a in &plan.auto_offs {
        out.push_str(&format!("  {}\n", a.line()));
    }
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
