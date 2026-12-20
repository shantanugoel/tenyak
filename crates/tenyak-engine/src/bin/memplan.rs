//! Prints the engine's memory plan for a configuration: the one
//! `tenyak_engine::memplan::MemoryPlan` the engine and the server use.
//!
//! GPU-free for both models (no CUDA context, no allocation, no holder import,
//! no device info), so it is safe next to a server or a holder.  Needs only
//! `config.json`; the weight headers are read for metadata, never payloads.
//!
//! Run with:
//!   ./target/release/memplan models/qwen4-35b-a3b [--slots 4] [--len 131072] [--tokens 16384]
//!       [--prefix-checkpoints 4] [--drafter auto|dflash2|mtp|off] [--drafter-dir DIR] [--spec-k N]
//!       [--kv-cache-gb G] [--kv-cache-dtype bf16|fp8|nvfp4]
//!       [--prefix-cache-gb G] [--no-prefix-cache] [--prefix-store-dir DIR]
//!       [--prefix-store-gb G] [--vision | --no-vision] [--vision-max-patches N]

use std::path::Path;

use tenyak_engine::memguard::MarginPolicy;
use tenyak_engine::memplan::meta::{collect_snapshot, open_and_collect};
use tenyak_engine::memplan::model::{format_gib, MemoryPlan, MemorySnapshot};
use tenyak_engine::memplan::PLAN_VMM_GRANULARITY;
use tenyak_engine::prefix::PrefixConfig;
use tenyak_engine::scheduler::SPEC_MAX_K;
use tenyak_engine::{EngineOptions, KvDtype, PlannedStartup};
use tenyak_model::{ArchConfig, ModelConfig};

fn usage() -> ! {
    eprintln!(
        "memplan: print the one memory plan (GPU-free for both models)\n\
\n\
usage: memplan MODEL_DIR [options]\n\
  --slots N                  sequences (default 8)\n\
  --len N                    max context per sequence in tokens (default 32768)\n\
  --tokens N, --row-budget N rows one forward may feed (default 16384)\n\
  --kv-cache-gb G            pooled KV cache budget in GiB; normalized like tenyak-serve\n\
  --kv-cache-dtype T         bf16, fp8 or nvfp4 (default: model-specific)\n\
  --kv-slot-floor N          per-slot KV floor rows (requires a pooled cache; without\n\
                             --kv-cache-gb prints the needed budget rounded up at 4 decimals)\n\
  --drafter D                auto (default), dflash2, mtp or off\n\
  --drafter-dir DIR          DFlash2 checkpoint directory\n\
  --spec-k N                 draft length, 0..=7, as tenyak-serve takes it (the plan is the same)\n\
  --prefix-checkpoints N     snapshots per slot in the prefix pool (default 4)\n\
  --no-prefix-cache          disable the prefix cache, snapshots and disk tier\n\
  --prefix-cache-gb G        prefix store RAM arena in GiB (auto-off to 0 under\n\
                             the 8 GiB floor; whole 2 MiB blocks)\n\
  --prefix-store-dir DIR     O_DIRECT prefix disk tier (plans the pinned ring; no I/O)\n\
  --prefix-store-gb G        disk tier budget in GiB (default 64 with the directory)\n\
  --vision / --no-vision     plan the vision tower (default: on when the checkpoint has one)\n\
  --vision-max-patches N     patches the vision tower allocates for (default 4096;\n\
                             12100 for NemoChonk, its largest image)\n\
  -h, --help                 show this help and exit\n\
\n\
Both models plan GPU-free.  The report has an invariant figures section (peaks\n\
and minima independent of MemAvailable samples) and a live-admission section\n\
(what this machine admits now, including the informational startup forecast\n\
from S, its own reason, and the plan-level figures to keep dense / keep HC),\n\
plus minimum MemAvailable to boot and one line for every automatic downgrade."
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
    let mut kv_slot_floor: Option<usize> = None;
    let mut dtype = None;
    let mut prefix_ram_gb = 0.0f64;
    let mut prefix_disk_gb: Option<f64> = None;
    let mut store_dir: Option<std::path::PathBuf> = None;
    let mut prefix_cache = true;
    let mut vision_flag: Option<bool> = None;
    let mut vision_patches = None;
    let mut dflash_dir: Option<std::path::PathBuf> = None;
    let mut spec_k: Option<usize> = None;
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "-h" || flag == "--help" {
            usage();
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
                "--kv-cache-gb" => {
                    let gb = parse_f64(value);
                    if !gb.is_finite() || gb < 0.0 {
                        eprintln!("memplan: --kv-cache-gb must be a non-negative finite number (got {value})");
                        std::process::exit(2);
                    }
                    kv_gb = Some(gb);
                }
                "--kv-slot-floor" => kv_slot_floor = Some(parse_usize(value)),
                "--kv-cache-dtype" => {
                    dtype = Some(KvDtype::parse(value).unwrap_or_else(|e| {
                        eprintln!("memplan: --kv-cache-dtype: {e}");
                        std::process::exit(2);
                    }));
                }
                "--prefix-cache-gb" => {
                    let gb = parse_f64(value);
                    if !gb.is_finite() || gb < 0.0 {
                        eprintln!("memplan: --prefix-cache-gb must be a non-negative finite number (got {value})");
                        std::process::exit(2);
                    }
                    prefix_ram_gb = gb;
                }
                "--prefix-store-dir" => store_dir = Some(std::path::PathBuf::from(value)),
                "--prefix-store-gb" => prefix_disk_gb = Some(parse_f64(value)),
                "--drafter" => {
                    choice = value.parse().unwrap_or_else(|e| {
                        eprintln!("memplan: --drafter: {e}");
                        std::process::exit(2);
                    })
                }
                "--drafter-dir" => dflash_dir = Some(std::path::PathBuf::from(value)),
                "--spec-k" => {
                    let k = parse_usize(value);
                    if k > SPEC_MAX_K {
                        eprintln!("memplan: --spec-k: 0..={SPEC_MAX_K}, got {k}");
                        std::process::exit(2);
                    }
                    spec_k = Some(k);
                }
                "--vision-max-patches" => vision_patches = Some(parse_usize(value)),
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
    )
    .unwrap_or_else(|e| {
        eprintln!("memplan: --drafter: {e}");
        std::process::exit(2);
    });
    let active = match &resolved.kind {
        tenyak_engine::drafter::Kind::Dflash2(_) => "dflash2",
        tenyak_engine::drafter::Kind::Off => "none",
        tenyak_engine::drafter::Kind::Mtp => {
            let caps = model_cfg.caps();
            if caps.supports_drafter(tenyak_model::DrafterKind::Mtp) {
                "mtp"
            } else if caps.supports_drafter(tenyak_model::DrafterKind::Dspark) && model_cfg.mtp.is_some() {
                "dspark"
            } else {
                "none"
            }
        }
    };
    println!("{}", resolved.describe(active, None));
    match &model_cfg.arch {
        ArchConfig::NemoChonk(tc) => {
            let sparse = tc.attention_layers().count();
            println!("config: NemoChonk {} blocks ({} GDP, {sparse} sparse), hidden {}, vocab {}, {} experts top-{}",
                tc.blocks.len(), tc.blocks.len() - sparse, tc.hidden, tc.vocab, tc.experts, tc.expert_topk);
        }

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

    let mut kv_pool = kv_gb.and_then(tenyak_engine::kvpool::gib_bytes);
    let mut paged = kv_pool.is_some();
    if kv_slot_floor.is_some() && !paged {
        // plan twice: first with a zero pooled budget to get the slot model,
        // then with the needed budget rounded up at 4 decimals.
        kv_pool = Some(0);
        paged = true;
    }
    let ram_requested = if prefix_cache {
        tenyak_engine::kvpool::gib_bytes(prefix_ram_gb).unwrap_or(0)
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
    // the server's sizing and the engine's own refusals, from the one place
    let spec = EngineOptions::serving(model_dir, slots, max_len, max_tokens)
        .kv_dtype_override(dtype)
        .kv_pool(kv_pool)
        .drafter(resolved.into())
        .spec_k(spec_k)
        .startup(PlannedStartup {
            vision_max_patches: vision_on.then(|| {
                vision_patches
                    .or(model_cfg.vision.as_ref().map(|v| v.default_max_patches()))
                    .unwrap_or(4096)
            }),
            prefix: prefix_cache.then(|| PrefixConfig {
                checkpoints,
                store_bytes: ram_requested,
                store_dir,
                store_disk_bytes: disk_budget,
                ..PrefixConfig::default()
            }),
        })
        .resolve()
        .unwrap_or_else(|e| {
            eprintln!("memplan: {e}");
            std::process::exit(1);
        });
    let (granularity, source) = if paged {
        (PLAN_VMM_GRANULARITY as u64, tenyak_engine::memplan::GranularitySource::Assumed)
    } else {
        (1, tenyak_engine::memplan::GranularitySource::Dense)
    };
    let mut req = spec.plan_request(granularity, source);
    req.assumptions = vec!["cold CLI plan: no tenyak-hold credit (weights counted as not resident)".into()];

    let (store, mut inputs) = match open_and_collect(model_dir, &model_cfg, &req) {
        Ok(v) => v,
        Err(e) => {
            let missing_weights = e.contains("no model.safetensors")
                || e.contains("missing shard ")
                || e.contains("no shard in ")
                || e.contains("No such file or directory");
            if missing_weights {
                println!("weights not fully present: {e}");
                println!("memory plan: partial/unknown (metadata or weights missing; not a fit claim)");
                return;
            }
            eprintln!("memplan: {e}");
            std::process::exit(1);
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
    let mut plan = match MemoryPlan::build(&inputs, &snapshot, &MarginPolicy::DEFAULT) {
        Ok(p) => p,
        Err(e) => {
            println!("cannot plan: {e}");
            std::process::exit(1);
        }
    };
    if let Some(rows) = kv_slot_floor {
        let first = match plan.kv_floor_report(rows) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("memplan: --kv-slot-floor: {e}");
                std::process::exit(1);
            }
        };
        if kv_gb.is_none() {
            let mut gb = ((first.needed as f64 / (1u64 << 30) as f64) * 10000.0).ceil() / 10000.0;
            let mut bytes = tenyak_engine::kvpool::gib_bytes(gb);
            while bytes.is_none_or(|b| (b as u64) < first.needed) {
                gb += 0.0001;
                bytes = tenyak_engine::kvpool::gib_bytes(gb);
            }
            println!("kv floor budget: --kv-cache-gb {:.4} (needed {} bytes)", gb, first.needed);
            let mut req2 = req.clone();
            req2.kv_pool = bytes.map(|b| b as u64);
            let (_store2, inputs2) = match open_and_collect(model_dir, &model_cfg, &req2) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("memplan: {e}");
                    std::process::exit(1);
                }
            };
            inputs = inputs2;
            plan = match MemoryPlan::build(&inputs, &snapshot, &MarginPolicy::DEFAULT) {
                Ok(p) => p,
                Err(e) => {
                    println!("cannot plan: {e}");
                    std::process::exit(1);
                }
            };
        }
        let report = match plan.kv_floor_report(rows) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("memplan: --kv-slot-floor: {e}");
                std::process::exit(1);
            }
        };
        let slots = plan.slots;
        let reserve = (slots as u64).saturating_mul(report.floor_bytes);
        if report.budget < reserve {
            eprintln!(
                "memplan: --kv-slot-floor {rows}: budget {} is below {} slots x {} floor bytes = {}",
                report.budget, slots, report.floor_bytes, reserve
            );
            std::process::exit(1);
        }
        println!("{}", tenyak_engine::memplan::report::format_kv_floor(&plan, &report));
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    // weights line
    let raw = inputs.weights.warmable;
    if let (Some(inv), Some(cfg)) = (store.nemo_inventory(), &inputs.nemo) {
        use tenyak_model::nemochonk::NemoConfig as C;
        let sparse = cfg.attention_layers().count();
        let row_bytes = C::kv_row_bytes(inputs.kv_dtype) + C::INDEX_ROW_BYTES;
        let gdp = cfg.blocks.len() - sparse;
        println!("NemoChonk checkpoint: {} tensors, {:.2} GiB packed including deferred vision {:.2} GiB ({} tensors) and MTP {:.2} GiB ({} tensors)",
            inv.source_tensors, gib(raw + inv.vision_bytes + inv.mtp_bytes),
            gib(inv.vision_bytes), inv.vision_tensors, gib(inv.mtp_bytes), inv.mtp_tensors);
        println!("NemoChonk KV: {} bytes/token across {sparse} sparse layers ({}, including the indexer); {} bytes/token with {} deferred MTP layer(s) at the same dtype",
            sparse * row_bytes, inputs.kv_dtype.name(), (sparse + cfg.mtp_layers) * row_bytes, cfg.mtp_layers);
        println!("NemoChonk state per slot: GDP {:.3} MiB in each of two buffers, conv {:.3} MiB",
            (gdp * C::GDP_STATE_BYTES) as f64 / (1 << 20) as f64,
            (gdp * C::CONV_STATE_BYTES) as f64 / (1 << 20) as f64);
    }
    let resident = inputs.weights.resident;
    let coded_eff = if plan.effective().dense_coded {
        if plan.effective().hc_coded { plan.layout.both_slab_bytes } else { plan.layout.dense_slab_bytes }
    } else {
        0
    };
    let coded_state = if plan.layout.dense_slab_bytes == 0 {
        "n/a".to_string()
    } else if coded_eff > 0 {
        format!(
            "{:.2} GiB effective ({})",
            gib(coded_eff),
            plan.projections
                .effective
                .coding_name(plan.layout.dense_slab_bytes, plan.layout.both_slab_bytes)
        )
    } else {
        "off (raw decode)".to_string()
    };
    println!(
        "weights: {:.2} GiB raw warmable ({} resident), n-gram table {:.2} GiB streamed (reclaimable){}, coded copy {}",
        gib(raw),
        format_gib(resident),
        gib(inputs.weights.ngram_bytes),
        match &req.prefix { Some(_) => "", None => " (prefix cache off)" },
        coded_state
    );
    // ---- actionable lines (same three minima + auto-off lines as startup) ----
    for line in plan.report_lines() {
        println!("{line}");
    }
    for a in &plan.auto_offs {
        println!("{}", a.line());
    }
    // ---- invariant peaks and minima (independent of the live sample) ----
    println!("--- Invariant peaks and minima (across MemAvailable samples) ---");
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
    print!("{}", tenyak_engine::memplan::report::format_phase_headroom_static(&plan));
    println!("  limiting substep {} / {} rows:", plan.peak_phase.name(), plan.phase(plan.peak_phase).substeps[plan.phase(plan.peak_phase).peak].name);
    print!("{}", tenyak_engine::memplan::report::format_peak_table(&plan));
    if let Some(d) = &plan.projections.dense {
        println!(
            "  dense peak {} ({:.4} GiB): plan-level min MemAvailable to keep dense {:.4} GiB",
            d.whole_peak,
            gib(d.whole_peak),
            gib(d.min_available),
        );
    }
    if let Some(h) = &plan.projections.hc {
        println!(
            "  HC peak {} ({:.4} GiB): plan-level min MemAvailable to keep HC {:.4} GiB",
            h.whole_peak,
            gib(h.whole_peak),
            gib(h.min_available),
        );
    }
    if let Some(r) = &plan.projections.ram {
        println!(
            "  requested prefix RAM {}: min MemAvailable {:.4} GiB",
            format_gib(plan.layout.ram_store_max),
            gib(r.min_available),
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
    // The startup forecast choice from S (the starting MemAvailable, or
    // total - host baseline when unknown): informational, not a veto.
    let s_start = snapshot
        .available
        .or_else(|| snapshot.total.map(|t| t.saturating_sub(tenyak_engine::memguard::HOST_BASELINE)));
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
        "  startup coding choice (forecast from S = {}): coded={}, prefix RAM={}, snapshots={}, disk={}",
        s_start.map(|s| format!("{:.4} GiB", gib(s))).unwrap_or_else(|| "unknown".into()),
        coding_static,
        format_gib(sc.ram_store_bytes),
        sc.snapshots,
        sc.disk
    );
    if let Some(d) = &plan.projections.dense {
        println!(
            "  dense forecast: {} (T {:.4} GiB, S {}, U {:.4} GiB){}",
            if d.static_ok { "ok" } else { "blocked" },
            gib(d.whole_peak),
            s_start.map(|s| format!("{:.4} GiB", gib(s))).unwrap_or_else(|| "unknown".into()),
            gib(plan.policy.startup_unmodeled),
            if let Some(r) = &d.static_reason { format!(" ({r})") } else { String::new() }
        );
    }
    if let Some(h) = &plan.projections.hc {
        println!(
            "  HC forecast: {} (T {:.4} GiB, S {}, U {:.4} GiB){}",
            if h.static_ok { "ok" } else { "blocked" },
            gib(h.whole_peak),
            s_start.map(|s| format!("{:.4} GiB", gib(s))).unwrap_or_else(|| "unknown".into()),
            gib(plan.policy.startup_unmodeled),
            if let Some(r) = &h.static_reason { format!(" ({r})") } else { String::new() }
        );
    }
    if let Some(r) = &plan.projections.ram {
        println!(
            "  prefix RAM forecast: {} (S {}, U {:.4} GiB){}",
            if r.static_ok { "ok" } else { "blocked" },
            s_start.map(|s| format!("{:.4} GiB", gib(s))).unwrap_or_else(|| "unknown".into()),
            gib(plan.policy.startup_unmodeled),
            if let Some(re) = &r.static_reason { format!(" ({re})") } else { String::new() }
        );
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

}
