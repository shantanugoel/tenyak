//! Prints the engine's memory plan for a config: weights, per-sequence state,
//! activation workspace, and how many concurrent full-context streams fit.
//!
//! Needs only `config.json`, so it can be run before the weights finish
//! downloading.  It plans both models arithmetically and allocates nothing; for
//! Qwen4 it does not touch the GPU either (no CUDA context, no holder import),
//! so it is safe to run next to a server.
//!
//! Run with:
//!   ./target/release/memplan models/qwen4-35b-a3b [--slots 8] [--len 32768] [--tokens 2048]
//!       [--prefix-checkpoints 4] [--drafter auto|dflash2|mtp|off] [--drafter-dir DIR]
//!       [--kv-cache-gb G] [--seq N]
//!       [--kv-cache-dtype bf16|fp8|nvfp4] [--prefix-cache-gb G]
//!
//! The drafter is resolved as `tenyak-serve` resolves it (`--drafter`, default
//! `auto`: DFlash2 when its checkpoint is next to the model, else the MTP
//! head), so `memplan M` plans what `tenyak-serve --model M` will run.
//! `--dflash [DIR]` is `--drafter dflash2 [--drafter-dir DIR]`.
//!
//! `--kv-cache-gb G` plans a pooled KV cache (`tenyak-serve --kv-cache-gb`):
//! the per-slot fixed state for every slot plus one KV budget of G GiB, and
//! how many sequences of `--seq` tokens (default 4096) it holds.
//! `--kv-cache-dtype` plans the KV rows in that format; the dense plan also
//! prints every format's bytes per token, tokens per GiB and streams at
//! 128k / 512k / 1M side by side.
//! `--prefix-cache-gb G` adds the prefix store (`tenyak-serve
//! --prefix-cache-gb`): G GiB allocated at startup, and how many stored
//! conversations of `--seq` tokens it holds.

use std::path::Path;

use tenyak_cuda::device_info;
use tenyak_engine::memguard;
use tenyak_engine::memplan::{kv_at, Qwen4Plan, Qwen4PlanArgs, PLAN_VMM_GRANULARITY};
use tenyak_engine::runner::inkling2::{Inkling2StatePool, Inkling2Workspace};
use tenyak_engine::state::StatePlan;
use tenyak_engine::KvDtype;
use tenyak_model::{ArchConfig, ModelConfig, ModelStore};

fn gib(b: u64) -> f64 {
    b as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// What of the coded decode copy (#60, #71) this plan counts, after the two decisions `memplan`
/// makes about it: the start-up fit (`fit_verdict`, the engine's own rule) and then the
/// hyper-connection floor of this plan's headroom.  `used_base` is everything the plan takes but the
/// slab.  The returned `line` is the only line the report prints about the copy, and it never claims
/// a copy the plan does not count.
struct CodedPlan {
    /// the weights line's byte count: the raw weights plus the coded copy the plan counts
    weight_bytes: u64,
    /// the coded copy the plan counts (0 when it is off)
    coded_bytes: u64,
    line: String,
}

fn coded_plan(
    total_mem: u64,
    used_base: u64,
    weight_raw_bytes: u64,
    coded_dense_bytes: u64,
    coded_both_bytes: u64,
    fit: &tenyak_engine::coded::CodedFit,
) -> CodedPlan {
    if coded_both_bytes == 0 {
        // no store (weights not present): nothing planned, nothing to say
        return CodedPlan { weight_bytes: weight_raw_bytes, coded_bytes: 0, line: String::new() };
    }
    let hc_bytes = coded_both_bytes.saturating_sub(coded_dense_bytes);
    // The hyper-connection part is held to the presets' floor of 8 GiB real `MemAvailable`, and a
    // plan's headroom overstates the real minimum by `PLAN_GAP` (8.0-8.7 GiB on the nine Qwen4
    // configs that ran), so it goes when the plan headroom with it would be under floor + gap.  The
    // dense copy stays: that is the engine's two-stage rule (`CodedState::fit`, `late_verdict`).
    let hc_floor_plan = tenyak_engine::coded::HC_FLOOR + tenyak_engine::coded::PLAN_GAP;
    let headroom_with_hc = total_mem as i128 - (used_base + coded_both_bytes) as i128;
    let gib_i = |b: i128| b as f64 / (1024.0 * 1024.0 * 1024.0);
    let (coded_bytes, line) = match (&fit.dense, &fit.hc) {
        (Some(why), _) => (
            0,
            format!("coded decode copy: OFF at this configuration, so not counted in the plan: {why}"),
        ),
        (None, Some(why)) => (
            coded_dense_bytes,
            format!(
                "coded decode copy: the hyper-connection part ({:.2} GiB) is OFF at this configuration and not counted in the plan, the dense copy ({:.2} GiB) stays on: {why}",
                gib(hc_bytes),
                gib(coded_dense_bytes)
            ),
        ),
        (None, None) if hc_bytes > 0 && headroom_with_hc < hc_floor_plan as i128 => (
            coded_dense_bytes,
            format!(
                "coded decode copy: the hyper-connection part ({:.2} GiB) is OFF at this configuration and not counted in the plan, the dense copy ({:.2} GiB) stays on: \
                 the plan headroom with it would be {:.1} GiB, under the {:.1} GiB the {:.0} GiB floor plus the {:.1} GiB by which this plan overstates the real minimum takes",
                gib(hc_bytes),
                gib(coded_dense_bytes),
                gib_i(headroom_with_hc),
                gib_i(hc_floor_plan as i128),
                gib(tenyak_engine::coded::HC_FLOOR),
                gib(tenyak_engine::coded::PLAN_GAP)
            ),
        ),
        (None, None) => (
            coded_both_bytes,
            format!(
                "coded decode copy: {:.2} GiB resident, counted above (each tenyak-hold client pays its own slab; \
                 the engine also turns it off at start-up when MemAvailable would drop under the {:.0} GiB margin, \
                 its hyper-connection part ({:.2} GiB) under {:.0} GiB)",
                gib(coded_both_bytes),
                gib(tenyak_engine::memguard::MARGIN),
                gib(hc_bytes),
                gib(tenyak_engine::coded::HC_MARGIN)
            ),
        ),
    };
    CodedPlan { weight_bytes: weight_raw_bytes + coded_bytes, coded_bytes, line }
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let model_dir = Path::new(args.get(1).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b"));
    let mut slots = 8usize;
    let mut max_len = 32768usize;
    // `tenyak-serve`'s `--row-budget` default.  This used to default to 2048,
    // which planned qsa_ws at 0.33 GiB instead of 2.64 and the trunk workspace
    // at 0.44 instead of 3.54 -- ~5.8 GiB under the shipped configuration.
    let mut max_tokens = 16384usize;
    let mut checkpoints = tenyak_engine::prefix::DEFAULT_CHECKPOINTS;
    let mut choice = tenyak_engine::drafter::DrafterChoice::Auto;
    let mut kv_gb: Option<f64> = None;
    let mut seq = 4096usize;
    let mut dtype = KvDtype::Bf16;
    let mut store_gb = 0.0f64;
    // Every flag below takes exactly one value.  The old loop did `i += 2`
    // unconditionally and `_ => {}` for anything unrecognised, so a typo or a
    // flag with a different arity silently swallowed the next flag *and* its
    // value -- `--dflash DIR --prefix-cache-gb 8` planned without the prefix
    // store.  Parse explicitly, bounds-check, and reject anything unknown.
    let mut dflash_dir: Option<std::path::PathBuf> = None;
    let mut i = 2;
    while i < args.len() {
        let flag = args[i].as_str();
        // `--dflash` accepts an optional directory.  A following token that
        // starts with `--` is the next flag, so treat that form as bare.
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
        let value = args.get(i + 1).unwrap_or_else(|| {
            eprintln!("memplan: {flag} needs a value");
            std::process::exit(2);
        });
        match flag {
            "--slots" => slots = value.parse().unwrap(),
            "--len" => max_len = value.parse().unwrap(),
            "--tokens" | "--row-budget" => max_tokens = value.parse().unwrap(),
            "--prefix-checkpoints" => checkpoints = value.parse().unwrap(),
            "--kv-cache-gb" => kv_gb = Some(value.parse().unwrap()),
            "--seq" => seq = value.parse().unwrap(),
            "--kv-cache-dtype" => dtype = KvDtype::parse(value).unwrap(),
            "--prefix-cache-gb" => store_gb = value.parse().unwrap(),
            "--drafter" => {
                choice = value.parse().unwrap_or_else(|e| {
                    eprintln!("memplan: --drafter: {e}");
                    std::process::exit(2);
                })
            }
            "--drafter-dir" => dflash_dir = Some(std::path::PathBuf::from(value)),
            other => {
                eprintln!("memplan: unknown argument {other}");
                std::process::exit(2);
            }
        }
        i += 2;
    }
    let model_cfg = ModelConfig::from_dir(model_dir).expect("config");
    // One drafter decision (the one `tenyak-serve` makes), used for the KV
    // rows, the workspace AND the weights: `warmable_bytes()` and the store
    // take `include_mtp` explicitly, so they cannot disagree with it.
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
    let (dflash, dflash_path) = match &resolved.kind {
        tenyak_engine::drafter::Kind::Dflash2(d) => (true, d.clone()),
        _ => (false, std::path::PathBuf::new()),
    };
    let mtp_wanted = match resolved.kind {
        tenyak_engine::drafter::Kind::Off => false,
        _ => resolved.include_mtp.unwrap_or_else(tenyak_engine::mtp_head_wanted),
    };
    let active = if dflash {
        "dflash2"
    } else if !mtp_wanted {
        "none"
    } else if model_cfg.common.arch == tenyak_model::ModelArch::Qwen4Moe {
        "mtp"
    } else if model_cfg.mtp.is_some() {
        "dspark"
    } else {
        "none"
    };
    println!("{}", resolved.describe(active, None));

    let tc = match &model_cfg.arch {
        ArchConfig::Qwen4Moe(tc) => tc.as_ref(),
        ArchConfig::Inkling2Loop(tc) => {
            let info = device_info().expect("device");
            println!("device: {} ({} MiB), {} SMs", info.name, info.total_mem >> 20, info.sm_count);
            let visits = tc.effective_visits();
            let glob_visits = visits.iter().filter(|&&(_, p, _)| tc.is_global_layer(p)).count();
            let swa_visits = visits.len() - glob_visits;
            println!(
                "config: Inkling2Loop {} physical layers ({} visits: {} SWA, {} global), hidden {}, vocab {} (unpadded {}), {} experts top-{}",
                tc.num_hidden_layers,
                visits.len(),
                swa_visits,
                glob_visits,
                tc.hidden_size,
                tc.vocab_size,
                tc.unpadded_vocab_size(),
                tc.n_routed_experts,
                tc.num_experts_per_tok
            );
            // The engine opens an Inkling checkpoint with its own policy (the
            // DSpark drafter's `mtp.safetensors` included when wanted), not
            // Qwen4's.
            let mtp_wanted = mtp_wanted && model_cfg.mtp.is_some();
            let policy = tenyak_model::StorePolicy::from_config(&model_cfg, mtp_wanted);
            // Opening the store maps a running `tenyak-hold`'s weights; those
            // are already out of MemAvailable, so only the rest count against it.
            let (weight_bytes, held_bytes, has_drafter) = match ModelStore::open_with_policy(
                model_dir,
                policy,
                tenyak_model::StoreOptions { include_mtp: mtp_wanted },
            ) {
                Ok(s) => (
                    s.warmable_bytes(),
                    if s.is_imported() { s.resident_bytes().min(s.warmable_bytes()) } else { 0 },
                    mtp_wanted && s.index.contains_key("mtp.fuse_weight"),
                ),
                Err(e) => {
                    println!("(weights not fully present: {e})");
                    (0, 0, false)
                }
            };
            if held_bytes > 0 {
                println!("(a tenyak-hold holder is running: {:.1} GiB of the weights are already resident)", gib(held_bytes));
            }
            if weight_bytes > 0 {
                println!(
                    "weights: {:.1} GiB warmable{}",
                    gib(weight_bytes),
                    if has_drafter { " (DSpark drafter included)" } else { "" }
                );
            }
            let paged = kv_gb.is_some();
            // Plan the state arithmetically: building it really allocates and
            // zeroes it, and an oversized plan (4 x 1M is ~128 GiB) got memplan
            // OOM-killed before it printed anything (issue #55).
            let plan = match Inkling2StatePool::plan(tc, slots, max_len, paged, dtype) {
                Ok(p) => p,
                Err(e) => {
                    println!("cannot plan: {e}");
                    std::process::exit(1);
                }
            };
            let logits_rows = slots
                .max(tenyak_engine::scheduler::SPEC_MAX_K + 1)
                .max(tenyak_engine::scheduler::SPEC_MAX_ROWS);
            let n_block = tc.n_layers_per_attn_res_block.max(1);
            let num_pre_loop_blocks = (0..tc.loop_config.core_start)
                .filter(|l| l.is_multiple_of(n_block))
                .count();
            // memplan allocates nothing for Inkling: the workspace is planned
            // arithmetically too (`Inkling2Workspace::new` checks itself
            // against the same function).
            let ws_bytes = Inkling2Workspace::plan_bytes(tc, max_tokens, logits_rows, num_pre_loop_blocks) as u64;
            let state_bytes = plan.device_bytes() as u64;
            println!(
                "state ({} KV rows): {} slots x {} tokens = {:.2} GiB{}  (fixed {:.1} MiB/seq, {:.2} KiB/token)",
                dtype.name(),
                slots,
                plan.max_len,
                gib(state_bytes),
                if paged { " allocated (KV rows from the budget)" } else { "" },
                plan.fixed_per_slot() as f64 / (1024.0 * 1024.0),
                plan.per_token() as f64 / 1024.0
            );
            let (drafter_state, drafter_kv) = match (has_drafter, model_cfg.mtp.as_ref()) {
                (true, Some(m)) => tenyak_engine::dspark::plan_state_bytes(m, slots, plan.max_len, paged),
                _ => (0, 0),
            };
            if has_drafter {
                println!(
                    "DSpark drafter state: {:.2} GiB{} ({:.2} KiB/token of full-attention KV)",
                    gib(drafter_state as u64),
                    if paged { " allocated" } else { "" },
                    drafter_kv as f64 / (slots * plan.max_len).max(1) as f64 / 1024.0
                );
            }
            println!(
                "workspace: {} tokens = {:.2} GiB",
                max_tokens,
                gib(ws_bytes)
            );
            // The prefix cache's snapshot pool (`--prefix-checkpoints` per
            // slot, default on in tenyak-serve): a snapshot is a slot's
            // fixed-size state (SWA rings, sconv histories, kv_len) plus the
            // drafter's ring and recurrent row.  Plus the engine's one
            // speculative rollback snapshot.
            let drafter_fixed = if slots > 0 && has_drafter {
                (drafter_state - if paged { 0 } else { drafter_kv }) / slots
            } else {
                0
            };
            let snap = (plan.fixed_per_slot() + 4 * plan.num_global_visits + drafter_fixed).next_multiple_of(256) as u64;
            let prefix_bytes = (slots * checkpoints) as u64 * snap;
            println!(
                "prefix cache: {} snapshots ({checkpoints} per slot) x {:.1} MiB = {:.2} GiB, + a {:.1} MiB rollback snapshot",
                slots * checkpoints,
                snap as f64 / 1048576.0,
                gib(prefix_bytes),
                snap as f64 / 1048576.0
            );
            let kv_budget = kv_gb
                .and_then(tenyak_engine::kvpool::gib_bytes)
                .unwrap_or(0) as u64;
            let store = tenyak_engine::kvpool::gib_bytes(store_gb).unwrap_or(0) as u64;
            let used = weight_bytes
                + state_bytes
                + drafter_state as u64
                + ws_bytes
                + prefix_bytes
                + snap
                + kv_budget
                + store;
            let headroom = info.total_mem as i128 - used as i128;
            println!(
                "total {:.1} GiB, planned {:.1} GiB, headroom {:.1} GiB",
                gib(info.total_mem as u64),
                gib(used),
                headroom as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            // As for Qwen4: the device total is not what a run can claim, the
            // OS already holds some of it.  Judge against MemAvailable too,
            // less the guard's margin for the CUDA context and the buffers no
            // plan itemises (the startup guard in the runner uses the same).
            let margin = tenyak_engine::memguard::MARGIN;
            let mem_available = memguard::mem_available();
            let avail_headroom =
                mem_available.map(|a| a as i128 - (used - held_bytes) as i128 - margin as i128);
            if let Some(h) = avail_headroom {
                println!(
                    "MemAvailable {:.1} GiB: headroom {:.1} GiB after a {:.0} GiB margin",
                    gib(mem_available.unwrap_or(0)),
                    h as f64 / (1024.0 * 1024.0 * 1024.0),
                    gib(margin)
                );
            }
            if headroom < 0 || avail_headroom.is_some_and(|h| h < 0) {
                let over = -(headroom.min(avail_headroom.unwrap_or(headroom)));
                println!(
                    "*** DOES NOT FIT: over budget by {:.1} GiB ***",
                    over as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            } else if !paged {
                let per_seq = plan.fixed_per_slot() as u64
                    + (plan.per_token() * plan.max_len) as u64
                    + if slots > 0 { drafter_state as u64 / slots as u64 } else { 0 };
                let free = headroom.min(avail_headroom.unwrap_or(headroom)).max(0) as u64;
                println!(
                    "with this plan, {} more full-context ({}-token) sequences fit",
                    free / per_seq.max(1),
                    plan.max_len
                );
            }
            println!(
                "(not counted: the vision tower's weights and workspace when images are on, the DSpark drafter's workspace, derived/repacked weight copies, CUDA graphs)"
            );

            // Every KV format Inkling accepts, side by side (issue #62).  Only the
            // global-attention rows are quantised; the SWA rings and the DSpark
            // drafter's KV (4 KiB/token) stay bf16, so they are in every row of the
            // table.  The state budget is what the weights, the workspace and the
            // prefix pools leave of the smaller of the device total and MemAvailable
            // less the guard's margin (the `headroom` lines above).  A `--kv-cache-gb`
            // budget is not subtracted: it is the part of this that the KV rows take.
            // The prefix pools are held at the CLI `--slots` count, so the stream
            // columns do not add `checkpoints * snap` per extra stream.
            let avail_total = match mem_available {
                Some(a) => (info.total_mem as u64).min((a + held_bytes).saturating_sub(margin)),
                None => info.total_mem as u64,
            };
            let state_budget = avail_total.saturating_sub(weight_bytes + ws_bytes + prefix_bytes + snap + store);
            let drafter_per_token = drafter_kv as f64 / (slots * plan.max_len).max(1) as f64;
            let drafter_per_token = drafter_per_token.round() as usize;
            println!(
                "KV formats ({} global-attention visits quantised; SWA rings{} stay bf16; {:.1} GiB for state):",
                plan.num_global_visits,
                if has_drafter { " and the DSpark drafter's KV" } else { "" },
                gib(state_budget)
            );
            println!("  dtype   row B   KiB/token   (+drafter)   tokens/GiB   x bf16   streams at 128k / 384k / 512k / 1M");
            let plan_of = |d: KvDtype| Inkling2StatePool::plan(tc, 1, 1, false, d);
            let bf16_tok = plan_of(KvDtype::Bf16).map(|p| p.per_token() + drafter_per_token).unwrap_or(0);
            for d in KvDtype::ALL {
                let Ok(p) = plan_of(d) else { continue };
                let row = p.kv_row;
                let tok = p.per_token() + drafter_per_token;
                let fixed = p.fixed_per_slot() + drafter_fixed;
                let streams = |len: usize| state_budget / (fixed + tok * len).max(1) as u64;
                println!(
                    "  {:<6} {:>6} {:>11.2} {:>12.2} {:>12} {:>7.2}x   {} / {} / {} / {}",
                    d.name(),
                    row,
                    p.per_token() as f64 / 1024.0,
                    drafter_per_token as f64 / 1024.0,
                    (1usize << 30) / tok.max(1),
                    bf16_tok as f64 / tok.max(1) as f64,
                    streams(131072),
                    streams(393216),
                    streams(524288),
                    streams(1 << 20)
                );
            }
            return;
        }
    };

    // The GPU and the host share one pool, so the device's total memory is
    // `MemTotal` (to the MiB); reading it from /proc keeps memplan off the GPU.
    let Some(total_mem) = memguard::mem_total() else {
        eprintln!("memplan: cannot read MemTotal from /proc/meminfo");
        std::process::exit(2);
    };
    println!("memory: MemTotal {} MiB, shared by the GPU and the host (memplan does not touch the GPU)", total_mem >> 20);

    println!(
        "config: {} layers ({} DeltaNet, {} QSA), hidden {}, hc {}x{}, vocab {}, {} experts top-{}",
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

    // weights, if the store can be opened (all shards present)
    let (weight_bytes, ngram_bytes, ngram_row_bytes, coded_dense_bytes, coded_bytes) =
        // no holder import: that would open a CUDA IPC handle, and a plan needs only the index
        match ModelStore::open_index(model_dir, tenyak_model::StoreOptions { include_mtp: mtp_wanted }) {
            Ok(s) => {
                let row = s.ngram.as_ref().map(|t| t.row_bytes);
                let (warmable, ngram) = (s.warmable_bytes(), s.ngram_bytes());
                // the coded copy of the decode weights (#60, with the hyper-connection matrices of #71) is a
                // second resident slab, planned from shapes: with and without the HC part
                let store = std::sync::Arc::new(s);
                let (dense, both) = match tenyak_engine::weights::Weights::resolve(store.clone(), tc) {
                    Ok(w) => {
                        let c = tenyak_engine::coded::CodedState::new(&w, &store, tc, tenyak_engine::coded::coded_mode());
                        (c.planned_bytes_dense() as u64, c.planned_bytes() as u64)
                    }
                    Err(_) => (0, 0),
                };
                (warmable, ngram, row, dense, both)
            }
            Err(e) => {
                println!("(weights not fully present: {e})");
                (0, 0, None, 0, 0)
            }
        };
    let weight_raw_bytes = weight_bytes;
    // The coded slab is resident too, but what of it this plan counts is decided further down (the
    // start-up fit, then the hyper-connection floor of the plan's own headroom), so the weights line
    // and the copy's one line are printed there, once both decisions are made.
    let print_weights = |weight_bytes: u64, coded_bytes: u64, coded_dense_bytes: u64| {
        if weight_bytes == 0 {
            return;
        }
        println!(
            "weights: {:.1} GiB resident (experts + dense{}), n-gram table {:.1} GiB streamed, total params {:.2}B",
            gib(weight_bytes),
            if coded_bytes > 0 {
                format!(
                    ", of which {:.2} GiB the coded decode copy ({:.2} GiB of it the hyper-connection part), TENYAK_CODED=0 to drop it",
                    gib(coded_bytes),
                    gib(coded_bytes.saturating_sub(coded_dense_bytes))
                )
            } else {
                String::new()
            },
            gib(ngram_bytes),
            (weight_raw_bytes + ngram_bytes) as f64 / 2.0 / 1e9
        );
    };

    // The drafter decision above (`drafter::resolve`, the one `tenyak-serve`
    // makes) sets `mtp_wanted`: the engine builds no MTP head when DFlash2 or
    // nothing serves, so the plan must not count its KV or workspace.  One
    // decision, used for the KV rows, the workspace AND the weights
    // (`warmable_bytes()` is given it explicitly; it would otherwise read the
    // environment, which cannot see `--drafter`).
    let mtp = tc.mtp_num_hidden_layers.unwrap_or(0) > 0 && mtp_wanted;
    // the prefix store: a conversation of `seq` tokens is stored with its
    // rows (KV, pooled keys, the head's) and three running-state copies (its
    // live end, prompt end and prompt tail), each rounded up to the store's
    // blocks
    let store = tenyak_engine::kvpool::gib_bytes(store_gb).unwrap_or(0) as u64;
    let print_store = |pool: &StatePlan| {
        if store == 0 {
            return;
        }
        let per_token = pool.per_slot_bytes().1;
        let per_token = per_token + if mtp { per_token / pool.n_full.max(1) } else { 0 };
        let blk = tenyak_engine::prefixstore::BLOCK as u64;
        let snap = tenyak_engine::prefix::snapshot_bytes(pool, tc, mtp, dflash) as u64;
        let conv = |n: usize| (per_token as u64 * n as u64).next_multiple_of(blk) + 3 * snap.next_multiple_of(blk);
        println!(
            "prefix store: {:.2} GiB allocated; a stored {seq}-token conversation takes {:.1} MiB ({} fit), a 32k one {:.1} MiB ({} fit)",
            gib(store),
            conv(seq) as f64 / 1048576.0,
            store / conv(seq),
            conv(32768) as f64 / 1048576.0,
            store / conv(32768)
        );
    };
    if let Some(gb) = kv_gb {
        // pooled: the address space only; nothing per-token is backed
        let pool = StatePlan::with_granularity(tc, slots, max_len, true, dtype, PLAN_VMM_GRANULARITY).expect("paged state plan");
        let budget = tenyak_engine::kvpool::gib_bytes(gb).unwrap_or(0) as u64;
        // a pooled plan does not judge the fit, so it names the whole planned copy
        print_weights(weight_raw_bytes + coded_bytes, coded_bytes, coded_dense_bytes);
        // one slot's KV rows, the MTP head's included: the same formula the
        // start-up check bounds the pool with (`Qwen4Plan::kv_pool_max`)
        let at = |n: usize| kv_at(&pool, mtp, n);
        let fixed = pool.device_bytes() as u64;
        // the same slots x max_len, dense, as today (trunk + MTP head)
        let dense = StatePlan::with_granularity(tc, 1, max_len, false, dtype, 1).expect("state plan");
        let (f1, t1) = dense.per_slot_bytes();
        let dense_slot = (f1 + t1 * max_len) as u64 + if mtp { (t1 * max_len / dense.n_full.max(1)) as u64 } else { 0 };
        println!(
            "pooled KV cache ({} rows): {slots} slots, max_len {}: per-slot state {:.2} GiB allocated + a {:.2} GiB KV budget = {:.2} GiB",
            dtype.name(),
            pool.max_len,
            gib(fixed),
            gib(budget),
            gib(fixed + budget)
        );
        println!(
            "  a {seq}-token sequence takes {:.1} MiB of the budget ({} fit at once), one at max_len {:.2} GiB ({} fit)",
            at(seq) as f64 / 1048576.0,
            budget / at(seq).max(1),
            gib(at(pool.max_len)),
            budget / at(pool.max_len).max(1)
        );
        println!(
            "  dense, for comparison: {slots} x {max_len} = {:.2} GiB; 4 x {max_len} = {:.2} GiB",
            gib(dense_slot * slots as u64),
            gib(dense_slot * 4)
        );
        print_store(&pool);
        return;
    }
    // `tenyak-serve` builds the trunk workspace with
    // `slots.max(SPEC_MAX_K+1).max(SPEC_MAX_ROWS)` logits rows (see
    // `worker::build`), not 1.
    let logits_rows = slots
        .max(tenyak_engine::scheduler::SPEC_MAX_K + 1)
        .max(tenyak_engine::scheduler::SPEC_MAX_ROWS);
    // Pinned n-gram staging: the row size comes from the store when it opened
    // (128 dims x 2 B); the engine falls back to 0 (-> the 4096 floor) when
    // there is no table.
    let plan = Qwen4Plan::new(
        tc,
        &Qwen4PlanArgs {
            slots,
            max_len,
            max_tokens,
            logits_rows,
            paged: false,
            kv_dtype: dtype,
            mtp,
            dflash: dflash.then_some(dflash_path.as_path()),
            ngram_row_bytes: ngram_row_bytes.unwrap_or(0),
            granularity: 1,
        },
    )
    .expect("state plan");
    let state = plan.state;
    let ws_bytes = plan.ws;
    // The engine decides the coded slab's fit from this very rule (`Qwen4Runner::build`): the
    // hyper-connection part goes first and alone, then the dense copy.  Neither stays when it would cut the
    // warm budget below the weights (the 8 GiB margin is the warmer's).  The second decision, the
    // hyper-connection floor of this plan's own headroom, needs the whole plan: [`coded_plan`].
    let fit = tenyak_engine::coded::fit_verdict(
        total_mem,
        state.device_bytes() as u64 + ws_bytes + (8u64 << 30),
        weight_raw_bytes,
        0,
        coded_dense_bytes,
        coded_bytes,
        None,
    );
    let (fixed, per_token) = state.per_slot_bytes();

    // the prefix cache's snapshot pool, shared by all slots (tenyak-serve:
    // --prefix-checkpoints per slot, off with --no-prefix-cache)
    let snap = tenyak_engine::prefix::snapshot_bytes(&state, tc, mtp, dflash).next_multiple_of(256);
    let prefix_bytes = (slots * checkpoints * snap) as u64;

    // What `memplan` used to omit and the plan now adds, each from `Qwen4Plan`:
    // the MTP head's KV rows (`StatePool::device_bytes()` covers the trunk's QSA
    // rows, the pooled indexer keys and the recurrent state, *not* the head's
    // own layer: the engine allocates that separately, which is why memplan
    // reported 13.78 GiB of state where the server allocates 15.13), the MTP
    // head's own `Workspace`, the forward scratch, the pinned staging, the
    // rotary table and the rollback snapshot buffer.
    let Qwen4Plan { head_kv, mtp_rows, mtp_ws, moe_ws, gdn_ws, qsa_ws, qsa_idx_ws, pinned, rope, snap_buf, drafter, .. } = plan;
    if dflash && drafter == 0 {
        eprintln!("(no DFlash2 drafter found at {}; its weights are not in the plan)", dflash_path.display());
    }
    // everything the plan takes but the coded slab
    let used_base = weight_raw_bytes + plan.engine_bytes() + prefix_bytes + store;
    // Both coded-copy decisions are made now, and the report says what the plan counts of the copy
    // exactly once: the weights line and the copy's line below are the only places that name it.
    // (`saturating_sub` used to clamp an over-budget plan to "headroom 0.0 GiB", which is
    // indistinguishable from exactly fitting: the overage is reported instead.)
    let coded = coded_plan(total_mem, used_base, weight_raw_bytes, coded_dense_bytes, coded_bytes, &fit);
    let (weight_bytes, coded_bytes) = (coded.weight_bytes, coded.coded_bytes);
    let used = used_base + coded_bytes;
    print_weights(weight_bytes, coded_bytes, coded_dense_bytes);
    if !coded.line.is_empty() {
        println!("{}", coded.line);
    }
    println!(
        "state ({} KV rows): {} slots x {} tokens = {:.2} GiB  (fixed {:.1} MiB/seq, {:.2} KiB/token)",
        dtype.name(),
        slots,
        max_len,
        gib(state.device_bytes() as u64),
        fixed as f64 / (1024.0 * 1024.0),
        per_token as f64 / 1024.0
    );
    println!(
        "workspace: {} tokens = {:.2} GiB",
        max_tokens,
        gib(ws_bytes)
    );
    println!(
        "prefix cache: a pool of {} snapshots ({checkpoints} per slot) x {:.1} MiB{} = {:.2} GiB",
        slots * checkpoints,
        snap as f64 / (1024.0 * 1024.0),
        if dflash { " (with the DFlash2 ring)" } else { "" },
        gib(prefix_bytes)
    );
    print_store(&state);
    let headroom = total_mem as i128 - used as i128;
    let memguard_margin = tenyak_engine::memguard::MARGIN;
    println!("--- what the engine allocates that memplan used to omit ---");
    if mtp {
        println!("MTP head KV rows ({slots} x {max_len} x one layer): {:.2} GiB", gib(head_kv));
        println!("MTP head workspace ({mtp_rows} rows): {:.2} GiB", gib(mtp_ws));
    }
    println!(
        "QSA workspace (qsa_ws = max(indexer in row batches, attention), {max_tokens} rows x {} groups; the indexer alone: {:.2} GiB): {:.2} GiB",
        state.max_groups,
        gib(qsa_idx_ws),
        gib(qsa_ws)
    );
    println!("MoE grouped-GEMM scratch: {:.2} GiB", gib(moe_ws));
    println!("GDN chunk pre-pass: {:.2} GiB", gib(gdn_ws));
    println!("n-gram pinned staging: {:.2} GiB", gib(pinned));
    println!("rotary table: {:.2} GiB", gib(rope));
    println!("speculative rollback snapshot buffer: {:.2} GiB", gib(snap_buf));
    if dflash {
        println!("DFlash2 drafter (weights + ring + tap buffers): {:.2} GiB", gib(drafter));
    }
    // `total_mem` is what the pool holds, but the OS is already using some of
    // it.  /proc/meminfo's MemAvailable is the number a run can actually
    // claim, so print both and judge the plan against the smaller.
    let mem_available = memguard::mem_available();
    println!(
        "total {:.1} GiB, planned {:.1} GiB, headroom {:.1} GiB",
        gib(total_mem),
        gib(used),
        headroom as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    if let Some(avail) = mem_available {
        let hard = avail as i128 - used as i128;
        // The n-gram table is mmap'd page cache, so it is reclaimable: under
        // pressure the kernel drops the pages and re-reads them from NVMe.  It
        // is therefore not a hard requirement, but a run that evicts it pays
        // disk reads on the gather.  Report both bounds rather than picking one
        // -- this is exactly the gap that made 4x512k look like it fit (98.2
        // GiB) when the run actually wanted 118 GiB.
        let soft = hard - ngram_bytes as i128;
        println!(
            "MemAvailable {:.1} GiB: headroom {:.1} GiB with the n-gram table resident, {:.1} GiB with it evicted{}",
            gib(avail),
            soft as f64 / (1024.0 * 1024.0 * 1024.0),
            hard as f64 / (1024.0 * 1024.0 * 1024.0),
            if soft < 0 && hard < 0 {
                "  *** DOES NOT FIT ***"
            } else if soft < 0 {
                "  (fits only by evicting the n-gram table -- expect gather I/O)"
            } else {
                ""
            }
        );
    }
    if coded_bytes > 0 && headroom < memguard_margin as i128 {
        println!(
            "note: headroom {:.1} GiB with the coded copy ({:.1} GiB without) is under the {:.0} GiB margin: the engine's late check (MemAvailable, once the weights are resident) \
             will most likely turn coding off, logged as `[coded] off: ... does not fit`; decode then reads the raw weights",
            headroom as f64 / (1024.0 * 1024.0 * 1024.0),
            (headroom + coded_bytes as i128) as f64 / (1024.0 * 1024.0 * 1024.0),
            gib(memguard_margin)
        );
    }
    if headroom < 0 {
        println!(
            "*** DOES NOT FIT: over budget by {:.1} GiB ***",
            -(headroom as f64) / (1024.0 * 1024.0 * 1024.0)
        );
    }
    println!(
        "(still not counted: the MTP head's bookkeeping buffers, the DFlash2 SpecRecord, the lazily-allocated 127 MB prompt-logits buffer, and the CUDA context / allocator fragmentation / cuBLASLt workspace)"
    );
    if per_token > 0 && weight_bytes > 0 {
        let head_kv_per_seq = if mtp { per_token * max_len / state.n_full.max(1) } else { 0 };
        let extra_seqs = (headroom.max(0) as u64 / (fixed + per_token * max_len + head_kv_per_seq) as u64) as usize;
        println!(
            "with this plan, {} more full-context ({}-token) sequences fit",
            extra_seqs, max_len
        );

        // Every KV format side by side (the trunk's QSA layers and the MTP
        // head's; the pooled indexer keys stay bf16 in all of them).  The
        // state budget is what the weights and the workspace leave.
        // The state budget is what the weights, the workspaces and the
        // prefix pool leave -- not just weights and the trunk workspace, which
        // over-stated it by ~42%.
        let fixed_overhead = plan.workspaces() + drafter + prefix_bytes + store;
        let state_budget = total_mem.saturating_sub(weight_bytes + fixed_overhead);
        let idx_per_token = state.n_full * tc.indexer_head_dim * 2 / tc.indexer_compress_ratio.max(1);
        let layers = state.n_full + usize::from(mtp);
        println!(
            "KV formats ({} QSA layers{}; pooled indexer keys bf16; {:.1} GiB for state):",
            state.n_full,
            if mtp { " + the MTP head's" } else { "" },
            gib(state_budget)
        );
        println!("  dtype   row B   KiB/token   tokens/GiB   x bf16   streams at 128k / 512k / 1M");
        let bf16_tok = layers * (2 * KvDtype::Bf16.row_bytes(tc.num_key_value_heads, tc.head_dim()).unwrap_or(0))
            + idx_per_token * layers / state.n_full.max(1);
        for d in KvDtype::ALL {
            let Some(row) = d.row_bytes(tc.num_key_value_heads, tc.head_dim()) else { continue };
            let tok = layers * 2 * row + idx_per_token * layers / state.n_full.max(1);
            let streams = |len: usize| state_budget / (fixed + tok * len).max(1) as u64;
            println!(
                "  {:<6} {:>6} {:>11.2} {:>12} {:>7.2}x   {} / {} / {}",
                d.name(),
                row,
                tok as f64 / 1024.0,
                (1usize << 30) / tok.max(1),
                bf16_tok as f64 / tok.max(1) as f64,
                streams(131072),
                streams(524288),
                streams(1 << 20)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{coded_plan, gib};
    use tenyak_engine::coded::{CodedFit, HC_FLOOR, PLAN_GAP};

    const GIB: u64 = 1 << 30;
    fn g(x: f64) -> u64 {
        (x * GIB as f64) as u64
    }

    /// The DFlash2 (no MTP head) coded copy on Qwen4: 2.76 GiB of decode GEMM matrices and 0.66 GiB
    /// of the 162 trunk hyper-connection matrices.  Binary GiB throughout: `memplan` prints these.
    const DENSE: f64 = 2.76;
    const BOTH: f64 = 3.42;
    const RAW: f64 = 66.0;
    const FIXED: f64 = 20.0;

    /// The KV-formats table's budget: what the weights line and the fixed overhead leave.  It used to
    /// keep subtracting the hyper-connection bytes after they were dropped from the plan.
    fn state_budget(total: u64, weight_bytes: u64) -> u64 {
        total.saturating_sub(weight_bytes + g(FIXED))
    }

    #[test]
    fn hc_short_drops_hc_from_the_plan_and_from_the_weights_line() {
        let total = g(121.0);
        // a plan whose headroom with the whole copy is 16 GiB: under the 16.7 GiB line (the 8 GiB
        // floor plus the 8.7 GiB by which a plan overstates the real minimum)
        let used_base = total - g(BOTH) - g(16.0);
        let plan = coded_plan(total, used_base, g(RAW), g(DENSE), g(BOTH), &CodedFit::default());
        assert_eq!(plan.coded_bytes, g(DENSE), "only the HC part goes: {}", plan.line);
        assert_eq!(plan.weight_bytes, g(RAW) + g(DENSE), "the weights line must not count the dropped HC bytes");
        // the KV table's budget follows the weights line, not the planned-then-dropped slab
        assert_eq!(state_budget(total, plan.weight_bytes), total - g(RAW) - g(DENSE) - g(FIXED));
        assert_ne!(state_budget(total, plan.weight_bytes), state_budget(total, g(RAW) + g(BOTH)));
        // one line, and it does not claim the copy it dropped
        assert!(plan.line.contains("hyper-connection part (0.66 GiB) is OFF"), "{}", plan.line);
        assert!(plan.line.contains("16.0 GiB") && plan.line.contains("16.7 GiB"), "{}", plan.line);
        assert!(!plan.line.contains("resident"), "{}", plan.line);
    }

    #[test]
    fn a_plan_at_the_line_keeps_the_whole_copy() {
        let total = g(121.0);
        let floor = HC_FLOOR + PLAN_GAP;
        // exactly at the line: the pair stays; one byte under it: the HC part goes alone
        let used_base = total - g(BOTH) - floor;
        let plan = coded_plan(total, used_base, g(RAW), g(DENSE), g(BOTH), &CodedFit::default());
        assert_eq!((plan.coded_bytes, plan.weight_bytes), (g(BOTH), g(RAW) + g(BOTH)));
        assert!(plan.line.contains("3.42 GiB resident"), "{}", plan.line);
        let plan = coded_plan(total, used_base + 1, g(RAW), g(DENSE), g(BOTH), &CodedFit::default());
        assert_eq!((plan.coded_bytes, plan.weight_bytes), (g(DENSE), g(RAW) + g(DENSE)));
        // the line's floor is 16.7 GiB, not the 16.1 an SI-gigabyte gap would give
        assert_eq!(format!("{:.1}", gib(floor)), "16.7");
    }

    #[test]
    fn the_start_up_fit_decides_first_and_the_line_names_what_the_plan_counts() {
        let total = g(121.0);
        let used_base = total - g(BOTH) - g(30.0);
        let dense_off = CodedFit { dense: Some("would cut the warm budget".into()), hc: None };
        let plan = coded_plan(total, used_base, g(RAW), g(DENSE), g(BOTH), &dense_off);
        assert_eq!((plan.coded_bytes, plan.weight_bytes), (0, g(RAW)));
        assert!(plan.line.contains("OFF at this configuration"), "{}", plan.line);

        let hc_off = CodedFit { dense: None, hc: Some("would breach the margin".into()) };
        let plan = coded_plan(total, used_base, g(RAW), g(DENSE), g(BOTH), &hc_off);
        assert_eq!((plan.coded_bytes, plan.weight_bytes), (g(DENSE), g(RAW) + g(DENSE)));
        assert!(plan.line.contains("hyper-connection part") && plan.line.contains("would breach the margin"), "{}", plan.line);

        // no store: nothing planned, nothing printed
        let plan = coded_plan(total, used_base, 0, 0, 0, &CodedFit::default());
        assert_eq!((plan.coded_bytes, plan.weight_bytes, plan.line.is_empty()), (0, 0, true));
    }
}
