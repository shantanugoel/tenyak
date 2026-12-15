//! Prints the engine's memory plan for a configuration: the one
//! `tenyak_engine::memplan::MemoryPlan` the engine and the server use.
//!
//! GPU-free for both models (no CUDA context, no allocation, no holder import,
//! no device info), so it is safe next to a server or a holder.  Needs only
//! `config.json`; the weight headers are read for metadata, never payloads.
//!
//! Run with:
//!   ./target/release/memplan models/qwen4-35b-a3b [--slots 4] [--len 131072] [--tokens 16384]
//!       [--prefix-checkpoints 4] [--drafter auto|dflash2|mtp|off] [--drafter-dir DIR]
//!       [--kv-cache-gb G] [--seq N] [--kv-cache-dtype bf16|fp8|nvfp4]
//!       [--prefix-cache-gb G] [--no-prefix-cache] [--prefix-store-dir DIR]
//!       [--prefix-store-gb G] [--vision | --no-vision] [--vision-max-patches N]

use std::path::Path;

use tenyak_engine::memguard::MarginPolicy;
use tenyak_engine::memplan::meta::{collect_snapshot, open_and_collect, PlanRequest};
use tenyak_engine::memplan::model::{
    format_gib, MemoryPlan, MemorySnapshot, PlanError, PrefixInfo,
};
use tenyak_engine::memplan::PLAN_VMM_GRANULARITY;
use tenyak_engine::KvDtype;
use tenyak_model::{ArchConfig, ModelConfig};

fn usage() -> ! {
    eprintln!(
        "memplan: print the one memory plan (GPU-free for both models)\n\
\n\
usage: memplan MODEL_DIR [options]\n\
  --slots N                  sequences (default 8)\n\
  --len N                    max context per sequence in tokens (default 32768)\n\
  --tokens N, --row-budget N rows one forward may feed (default 16384)\n\
  --seq N                    prompt length for store-capacity estimates (default 4096)\n\
  --kv-cache-gb G            pooled KV cache budget in GiB; normalized like tenyak-serve\n\
  --kv-cache-dtype T         bf16 (default), fp8 or nvfp4 (Inkling: bf16 or fp8)\n\
  --drafter D                auto (default), dflash2, mtp or off\n\
  --drafter-dir DIR          DFlash2 checkpoint directory\n\
  --dflash [DIR]             same as --drafter dflash2 [--drafter-dir DIR]\n\
  --prefix-checkpoints N     snapshots per slot in the prefix pool (default 4)\n\
  --no-prefix-cache          disable the prefix cache, snapshots and disk tier\n\
  --prefix-cache-gb G        prefix store RAM arena in GiB (auto-off to 0 under\n\
                             the 8 GiB floor; whole 2 MiB blocks)\n\
  --prefix-store-dir DIR     O_DIRECT prefix disk tier (plans the pinned ring; no I/O)\n\
  --prefix-store-gb G        disk tier budget in GiB (default 64 with the directory)\n\
  --vision / --no-vision     plan the vision tower (default: on when the checkpoint has one)\n\
  --vision-max-patches N     patches the vision tower allocates for (default 4096)\n\
  -h, --help                 show this help and exit\n\
\n\
Both models plan GPU-free.  The report has a static-capacity section (invariant\n\
across MemAvailable samples) and a live-admission section (what this machine\n\
admits now), plus minimum MemAvailable to boot and the plan-level figures to keep dense / keep HC and one\n\
line for every automatic downgrade."
    );
    std::process::exit(0);
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        usage();
    }
    if args.len() == 2 && (args[1] == "-h" || args[1] == "--help") {
        usage();
    }
    let mut model_arg: Option<String> = None;
    let mut slots = 8usize;
    let mut max_len = 32768usize;
    let mut max_tokens = 16384usize;
    let mut checkpoints = tenyak_engine::prefix::DEFAULT_CHECKPOINTS;
    let mut choice = tenyak_engine::drafter::DrafterChoice::Auto;
    let mut kv_gb: Option<f64> = None;
    let mut seq = 4096usize;
    let mut dtype = KvDtype::Bf16;
    let mut prefix_ram_gb = 0.0f64;
    let mut prefix_disk_gb: Option<f64> = None;
    let mut store_dir: Option<std::path::PathBuf> = None;
    let mut prefix_cache = true;
    let mut vision_flag: Option<bool> = None;
    let mut vision_patches = 4096usize;
    let mut dflash_dir: Option<std::path::PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "-h" || flag == "--help" {
            usage();
        }
        if flag == "--dflash" {
            choice = tenyak_engine::drafter::DrafterChoice::Dflash2;
            if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                dflash_dir = Some(std::path::PathBuf::from(&args[i + 1]));
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if flag == "--no-prefix-cache" {
            prefix_cache = false;
            i += 1;
            continue;
        }
        if flag == "--vision" {
            vision_flag = Some(true);
            i += 1;
            continue;
        }
        if flag == "--no-vision" {
            vision_flag = Some(false);
            i += 1;
            continue;
        }
        if flag.starts_with("--") {
            let value = args.get(i + 1).unwrap_or_else(|| {
                eprintln!("memplan: {flag} needs a value");
                std::process::exit(2);
            });
            let parse_usize = |v: &str| -> usize {
                v.parse().unwrap_or_else(|_| {
                    eprintln!("memplan: {flag}: not a valid number: {v:?}");
                    std::process::exit(2);
                })
            };
            let parse_f64 = |v: &str| -> f64 {
                v.parse().unwrap_or_else(|_| {
                    eprintln!("memplan: {flag}: not a valid number: {v:?}");
                    std::process::exit(2);
                })
            };
            match flag {
                "--slots" => slots = parse_usize(value),
                "--len" => max_len = parse_usize(value),
                "--tokens" | "--row-budget" => max_tokens = parse_usize(value),
                "--prefix-checkpoints" => checkpoints = parse_usize(value),
                "--kv-cache-gb" => kv_gb = Some(parse_f64(value)),
                "--seq" => seq = parse_usize(value),
                "--kv-cache-dtype" => {
                    dtype = KvDtype::parse(value).unwrap_or_else(|e| {
                        eprintln!("memplan: --kv-cache-dtype: {e}");
                        std::process::exit(2);
                    })
                }
                "--prefix-cache-gb" => prefix_ram_gb = parse_f64(value),
                "--prefix-store-dir" => store_dir = Some(std::path::PathBuf::from(value)),
                "--prefix-store-gb" => prefix_disk_gb = Some(parse_f64(value)),
                "--drafter" => {
                    choice = value.parse().unwrap_or_else(|e| {
                        eprintln!("memplan: --drafter: {e}");
                        std::process::exit(2);
                    })
                }
                "--drafter-dir" => dflash_dir = Some(std::path::PathBuf::from(value)),
                "--vision-max-patches" => vision_patches = parse_usize(value),
                other => {
                    eprintln!("memplan: unknown argument {other}");
                    std::process::exit(2);
                }
            }
            i += 2;
            continue;
        }
        if model_arg.is_none() {
            model_arg = Some(args[i].clone());
            i += 1;
            continue;
        }
        eprintln!("memplan: unknown argument {flag}");
        std::process::exit(2);
    }
    let model_dir = Path::new(model_arg.as_deref().unwrap_or("models/qwen4-35b-a3b"));
    let model_cfg = match ModelConfig::from_dir(model_dir) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("memplan: {e}");
            std::process::exit(2);
        }
    };
    let resolved = tenyak_engine::drafter::resolve(
        model_dir,
        &model_cfg,
        choice,
        dflash_dir.as_deref(),
        std::env::var("TENYAK_DFLASH").ok().as_deref(),
        std::env::var("TENYAK_MTP").ok().as_deref(),
    )
    .unwrap_or_else(|e| {
        eprintln!("memplan: --drafter: {e}");
        std::process::exit(2);
    });
    let mtp_wanted = resolved.include_mtp.unwrap_or_else(tenyak_engine::mtp_head_wanted);
    let active = match &resolved.kind {
        tenyak_engine::drafter::Kind::Dflash2(_) => "dflash2",
        tenyak_engine::drafter::Kind::Off => "none",
        tenyak_engine::drafter::Kind::Mtp => match model_cfg.common.arch {
            tenyak_model::ModelArch::Qwen4Moe => "mtp",
            tenyak_model::ModelArch::Inkling2Loop => {
                if model_cfg.mtp.is_some() { "dspark" } else { "none" }
            }
        },
    };
    println!("{}", resolved.describe(active, None));
    match &model_cfg.arch {
        ArchConfig::Qwen4Moe(tc) => {
            println!(
                "config: Qwen4 {} layers ({} DeltaNet, {} QSA), hidden {}, hc {}x{}, vocab {}, {} experts top-{}",
                tc.num_hidden_layers,
                (0..tc.num_hidden_layers).filter(|&l| !tc.is_full_attention(l)).count(),
                (0..tc.num_hidden_layers).filter(|&l| tc.is_full_attention(l)).count(),
                tc.hidden_size,
                tc.hc_count,
                tc.hc_lowrank,
                tc.vocab_size,
                tc.num_experts,
                tc.num_experts_per_tok
            );
        }
        ArchConfig::Inkling2Loop(tc) => {
            let visits = tc.effective_visits();
            let glob = visits.iter().filter(|&&(_, p, _)| tc.is_global_layer(p)).count();
            println!(
                "config: Inkling2Loop {} physical layers ({} visits: {} SWA, {} global), hidden {}, vocab {} (unpadded {}), {} experts top-{}",
                tc.num_hidden_layers,
                visits.len(),
                visits.len() - glob,
                glob,
                tc.hidden_size,
                tc.vocab_size,
                tc.unpadded_vocab_size(),
                tc.n_routed_experts,
                tc.num_experts_per_tok
            );
        }
    }
    let total = tenyak_engine::memguard::mem_total();
    if let Some(t) = total {
        println!(
            "memory: MemTotal {} MiB, shared by the GPU and the host (memplan does not touch the GPU)",
            t >> 20
        );
    } else {
        println!("memory: MemTotal unknown; static capacity unverified");
    }

    let kv_pool = kv_gb.and_then(tenyak_engine::kvpool::gib_bytes);
    let paged = kv_pool.is_some();
    let ram_requested = if prefix_cache {
        tenyak_engine::kvpool::gib_bytes(prefix_ram_gb).map(|b| b as u64).unwrap_or(0)
    } else {
        0
    };
    let disk_budget = if prefix_cache && store_dir.is_some() {
        match prefix_disk_gb {
            Some(gb) => match tenyak_engine::kvpool::gib_bytes(gb) {
                Some(b) if b > 0 => b as u64,
                _ => {
                    eprintln!("memplan: --prefix-store-gb must be a positive finite number (got {gb})");
                    std::process::exit(2);
                }
            },
            None => tenyak_engine::prefixdisk::DEFAULT_DISK_BYTES,
        }
    } else {
        0
    };
    let vision_on = vision_flag.unwrap_or(model_cfg.vision.is_some());
    let logits_rows = slots
        .max(tenyak_engine::scheduler::SPEC_MAX_K + 1)
        .max(tenyak_engine::scheduler::SPEC_MAX_ROWS);
    let req = PlanRequest {
        slots,
        max_len,
        max_tokens,
        logits_rows,
        kv_dtype: dtype,
        kv_pool: kv_pool.map(|v| v as u64),
        granularity: if paged { PLAN_VMM_GRANULARITY as u64 } else { 1 },
        granularity_source: if paged {
            tenyak_engine::memplan::GranularitySource::Assumed
        } else {
            tenyak_engine::memplan::GranularitySource::Dense
        },
        drafter: Some(resolved.kind.clone()),
        dflash_dir: match &resolved.kind {
            tenyak_engine::drafter::Kind::Dflash2(d) => Some(d.clone()),
            _ => None,
        },
        include_mtp: mtp_wanted,
        warm_mode: std::env::var("TENYAK_WARM").ok().and_then(|v| v.parse().ok()).unwrap_or(1usize) as u8,
        warm_threads: std::env::var("TENYAK_WARM_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(16usize),
        vision_patches: vision_on.then_some(vision_patches),
        prefix: prefix_cache.then_some(PrefixInfo {
            checkpoints,
            store_ram_requested: ram_requested,
            disk_dir: store_dir.is_some(),
            disk_budget,
        }),
        dflash_fp8: tenyak_engine::memplan::meta::dflash_fp8_from_env(),
        mrope_pool: tenyak_engine::memplan::meta::mrope_pool_from_env(),
        moed_max_t: tenyak_engine::memplan::meta::moed_max_t_from_env(),
        assumptions: vec![
            "cold CLI plan: no tenyak-hold credit (weights counted as not resident)".into(),
        ],
        ..Default::default()
    };

    let (store, inputs) = match open_and_collect(model_dir, &model_cfg, &req) {
        Ok(v) => v,
        Err(e) => {
            println!("weights not fully present: {e}");
            println!("memory plan: partial/unknown (metadata or weights missing; not a fit claim)");
            return;
        }
    };
    let snapshot = collect_snapshot(false, false, paged && matches!(req.granularity_source, tenyak_engine::memplan::GranularitySource::Driver));
    let snapshot = MemorySnapshot {
        total: snapshot.total,
        available: snapshot.available,
        skip: snapshot.skip,
        holder: false,
        granularity_from_driver: snapshot.granularity_from_driver,
    };
    let plan = match MemoryPlan::build(&inputs, &snapshot, &MarginPolicy::DEFAULT) {
        Ok(p) => p,
        Err(PlanError::Invalid(e)) => {
            println!("cannot plan: {e}");
            std::process::exit(1);
        }
        Err(e) => {
            println!("cannot plan: {e}");
            std::process::exit(1);
        }
    };
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    // weights line
    let raw = inputs.weights.warmable;
    let resident = inputs.weights.resident;
    let coded_eff = if plan.effective().dense_coded {
        if plan.effective().hc_coded { plan.layout.both_slab_bytes } else { plan.layout.dense_slab_bytes }
    } else {
        0
    };
    println!(
        "weights: {:.2} GiB raw warmable ({} resident), n-gram table {:.2} GiB streamed (reclaimable){}, coded copy {}",
        gib(raw),
        format_gib(resident),
        gib(inputs.weights.ngram_bytes),
        match &req.prefix { Some(_) => "", None => " (prefix cache off)" },
        if coded_eff > 0 {
            format!("{:.2} GiB effective ({})", gib(coded_eff), plan.projections.effective.coding_name(plan.layout.dense_slab_bytes, plan.layout.both_slab_bytes))
        } else {
            "off (raw decode)".into()
        }
    );
    // State/workspace summary from plan rows (owner subtotals of the limiting substep)
    let peak_phase = plan.phase(plan.peak_phase);
    let peak = peak_phase.peak_substep();
    if let Some(s) = peak {
        let mut by_owner = std::collections::BTreeMap::new();
        for &id in &s.rows {
            let r = &plan.rows[id];
            if let Ok(b) = r.charge() {
                if b > 0 {
                    *by_owner.entry(r.owner).or_insert(0u64) += b;
                }
            }
        }
    }
    // ---- actionable lines (same three minima + auto-off lines as startup) ----
    for line in plan.report_lines() {
        println!("{line}");
    }
    for a in &plan.auto_offs {
        println!("{}", a.line());
    }
    // ---- static capacity section (invariant across MemAvailable samples) ----
    println!("--- Static capacity (total-based; invariant across live samples) ---");
    println!(
        "total {} | required peak P {} ({:.4} GiB) | boot minimum P + {:.4} GiB = {} ({:.4} GiB)",
        snapshot
            .total
            .map(|t| format!("{:.4} GiB", gib(t)))
            .unwrap_or_else(|| "unknown".into()),
        plan.required_peak,
        gib(plan.required_peak),
        gib(plan.policy.startup_unmodeled),
        plan.required_min_available,
        gib(plan.required_min_available)
    );
    for p in plan.phases() {
        println!(
            "  phase {:<11} peak {} : {} ({:.4} GiB){}",
            p.kind.name(),
            p.substeps[p.peak].name,
            p.peak_bytes,
            gib(p.peak_bytes),
            if p.kind == plan.peak_phase && p.peak == peak_phase.peak && p.peak_bytes == plan.required_peak {
                "  <- limiting"
            } else {
                ""
            }
        );
    }
    if let Some(s) = peak {
        println!("  limiting substep {} / {} rows:", plan.peak_phase.name(), s.name);
        let mut by_owner = std::collections::BTreeMap::new();
        for &id in &s.rows {
            let r = &plan.rows[id];
            if let Ok(b) = r.charge() {
                if b > 0 {
                    *by_owner.entry(r.owner).or_insert(0u64) += b;
                }
            }
        }
        for (owner, b) in by_owner {
            println!("    {owner}: {b} ({:.4} GiB)", gib(b));
        }
    }
    let sc = &plan.projections.static_choices;
    let coding_static = if plan.layout.dense_slab_bytes == 0 {
        "n/a".to_string()
    } else if sc.dense_coded && sc.hc_coded {
        "dense+hc".to_string()
    } else if sc.dense_coded {
        "dense".to_string()
    } else {
        "raw".to_string()
    };
    println!(
        "  optional static selection: coded={}, prefix RAM={}, snapshots={}, disk={}",
        coding_static,
        format_gib(sc.ram_store_bytes),
        sc.snapshots,
        sc.disk
    );
    if let Some(d) = &plan.projections.dense {
        println!(
            "  dense peak {} ({:.4} GiB): static {}; plan-level min MemAvailable to keep dense {:.4} GiB{}",
            d.whole_peak,
            gib(d.whole_peak),
            if d.static_ok { "ok" } else { "blocked" },
            gib(d.min_available),
            if let Some(r) = &d.reason { format!(" ({r})") } else { String::new() }
        );
    }
    if let Some(h) = &plan.projections.hc {
        println!(
            "  HC peak {} ({:.4} GiB): static {}; plan-level min MemAvailable to keep HC {:.4} GiB{}",
            h.whole_peak,
            gib(h.whole_peak),
            if h.static_ok { "ok" } else { "blocked" },
            gib(h.min_available),
            if let Some(r) = &h.reason { format!(" ({r})") } else { String::new() }
        );
    }
    if let Some(r) = &plan.projections.ram {
        println!(
            "  requested prefix RAM {}: static {}; min MemAvailable {:.4} GiB{}",
            format_gib(inputs.prefix.as_ref().map_or(0, |p| p.store_ram_requested)),
            if r.static_ok { "ok" } else { "blocked" },
            gib(r.min_available),
            if let Some(re) = &r.reason { format!(" ({re})") } else { String::new() }
        );
    }
    // assumptions
    if !plan.assumptions.is_empty() {
        println!("  assumptions: {}", plan.assumptions.join("; "));
    }
    // ---- live admission section ----
    println!("--- Live admission (MemAvailable sample) ---");
    match snapshot.available {
        Some(a) => println!("MemAvailable: {} ({:.4} GiB)", a, gib(a)),
        None => println!("MemAvailable: unknown (live admission unverified)"),
    }
    let total_headroom = snapshot.total.map(|t| t as i128 - plan.required_peak as i128);
    let live_headroom = snapshot.available.map(|a| a as i128 - plan.required_peak as i128);
    if let Some(h) = total_headroom {
        println!(
            "  total headroom after required peak: {} ({:.4} GiB)",
            h,
            h as f64 / (1u64 << 30) as f64
        );
    }
    if let Some(h) = live_headroom {
        println!(
            "  live headroom after required peak: {} ({:.4} GiB)",
            h,
            h as f64 / (1u64 << 30) as f64
        );
    }
    if let Some(reason) = &plan.projections.required_refusal {
        println!("*** DOES NOT FIT: {reason} (deficit {} bytes / {:.4} GiB) ***", plan.projections.required_deficit, gib(plan.projections.required_deficit));
    }
    let eff = plan.effective();
    println!(
        "  effective: coded={}, prefix RAM={}, snapshots={}, disk={}, effective_peak_bytes={}",
        if plan.layout.dense_slab_bytes == 0 {
            "n/a".into()
        } else {
            plan.projections
                .effective
                .coding_name(plan.layout.dense_slab_bytes, plan.layout.both_slab_bytes)
                .to_string()
        },
        format_gib(eff.ram_store_bytes),
        eff.snapshots,
        eff.disk,
        plan.effective_peak_bytes
    );
    // reclaimable n-gram / sequence diagnostics
    if let Some(a) = snapshot.available {
        let used = plan.effective_peak_bytes as i128;
        let hard = a as i128 - used;
        let soft = hard - inputs.weights.ngram_bytes as i128;
        println!(
            "  live headroom with the n-gram table resident {:.2} GiB; with it evicted {:.2} GiB{}",
            soft as f64 / (1u64 << 30) as f64,
            hard as f64 / (1u64 << 30) as f64,
            if soft < 0 && hard < 0 {
                "  *** DOES NOT FIT ***"
            } else if soft < 0 {
                "  (fits only by evicting the n-gram table -- expect gather I/O)"
            } else {
                ""
            }
        );
    }
    // KV format/stream diagnostics as projections of the state plan
    let n = plan.rows.iter().filter(|r| r.owner == "qwen4 state" || r.owner == "inkling2 state").count();
    let _ = (store, n, seq);
}
