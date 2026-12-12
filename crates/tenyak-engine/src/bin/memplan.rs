//! Prints the engine's memory plan for a config: weights, per-sequence state,
//! activation workspace, and how many concurrent full-context streams fit.
//!
//! Needs only `config.json`, so it can be run before the weights finish
//! downloading.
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

use tenyak_cuda::{device_info, kernels, Stream};
use tenyak_engine::runner::inkling2::{Inkling2StatePool, Inkling2Workspace};
use tenyak_engine::state::StatePool;
use tenyak_engine::workspace::Workspace;
use tenyak_engine::KvDtype;
use tenyak_model::{ArchConfig, ModelConfig, ModelStore};

fn gib(b: u64) -> f64 {
    b as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// The per-forward workspaces `forward.rs` allocates *outside* `Workspace`:
/// the MoE grouped-GEMM scratch, the GDN chunk pre-pass and the QSA workspace
/// (`qsa_ws` = the larger of the indexer's row-batched score buffer and the
/// attention's split-K scratch; the indexer's part is returned too).  `memplan`
/// used to omit all of them, which is most of why its total read ~6 GiB low.
/// The pinned n-gram staging is added by the caller, which has the store and so
/// knows the real row size.
fn forward_workspaces(tc: &tenyak_model::TextConfig, max_tokens: usize, slots: usize, max_groups: usize) -> (u64, u64, u64, u64) {
    let moe = kernels::moe_workspace_bytes(
        max_tokens,
        tc.num_experts,
        tc.num_experts_per_tok,
        tc.hidden_size,
        tc.moe_intermediate_size,
    ) as u64;
    let gdn = kernels::gdn_chunk_workspace_bytes_ex(
        max_tokens + 64 * slots,
        tc.linear_num_value_heads,
        64,
    ) as u64;
    let qsa_idx = kernels::qsa_indexer_workspace_bytes(max_tokens, slots, max_groups) as u64;
    let qsa_attn = kernels::qsa_attention_workspace_bytes(
        max_tokens,
        slots,
        tc.num_attention_heads,
        tc.num_key_value_heads,
        tc.head_dim(),
        tc.indexer_budget + tc.indexer_compress_ratio - 1,
    ) as u64;
    let qsa = qsa_idx.max(qsa_attn);
    (moe.max(256), gdn.max(256), qsa.max(256), qsa_idx)
}

/// The DFlash2 drafter's resident footprint, when it is the drafter.
///
/// `DflashDraft::device_bytes()` (`dflash.rs:255`) is
/// `w.bytes() + slots*NL*RING*KVROW*2 + max_rows*(NTAP*H + H + NL*512)*2`, and
/// `load` uploads a *repacked* buffer (the file plus a duplicate `kv_all`), so
/// the file size alone under-counts by ~0.5 GiB.  The engine reads the drafter
/// directory by `drafter::resolve`.
fn dflash_bytes(dflash_dir: &Path, max_rows: usize, slots: usize, vocab: usize) -> u64 {
    const NL: u64 = 5;
    const NTAP: u64 = 5;
    const WINDOW: u64 = 2048;
    const RING: u64 = WINDOW + 64;
    const KVROW: u64 = 512;
    const H: u64 = 2048;
    // The caller resolves the directory: `--dflash DIR` when given, else
    // `TENYAK_DFLASH`, else `<model_dir>/../dflash2`.  Resolving it here from
    // the environment alone silently ignored the flag's argument.
    let dir = dflash_dir.to_path_buf();
    let mut file = 0u64;
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            if e.path().extension().and_then(|s| s.to_str()) == Some("safetensors") {
                file += e.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    if file == 0 {
        eprintln!("(no DFlash2 drafter found at {}; its weights are not in the plan)", dir.display());
        return 0;
    }
    // `load` repacks the file's K/V into one contiguous `kv_all`, so the
    // resident weights are the file plus that duplicate.
    let weights = file + 10 * 1024 * 1024;
    let ring = slots as u64 * NL * RING * KVROW * 2;
    let taps = max_rows as u64 * (NTAP * H + H + NL * 512) * 2;
    // the draft step's own logits buffer (`MAX_BLOCK` rows per slot, bf16)
    let logits = 8 * slots as u64 * vocab as u64 * 2;
    // `TENYAK_DFLASH_FP8=1` adds an E4M3 copy of the GEMM weights (half the
    // repacked file's bytes) and of the first `<= 65536` rows of `lm_head`
    // (`dflash_draft_multi`: 2048 columns each, one byte)
    let fp8 = if std::env::var("TENYAK_DFLASH_FP8").map(|v| v == "1").unwrap_or(false) {
        file / 2 + vocab.min(65536) as u64 * 2048
    } else {
        0
    };
    weights + ring + taps + logits + fp8
}

/// MemAvailable from /proc/meminfo, in bytes.  None where /proc is absent.
fn read_mem_available() -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

fn main() {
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
    let info = device_info().expect("device");
    println!("device: {} ({} MiB), {} SMs", info.name, info.total_mem >> 20, info.sm_count);

    let tc = match &model_cfg.arch {
        ArchConfig::Qwen4Moe(tc) => tc.as_ref(),
        ArchConfig::Inkling2Loop(tc) => {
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
            let mem_available = read_mem_available();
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
    let (weight_bytes, ngram_bytes, ngram_row_bytes, coded_bytes) =
        match ModelStore::open_with_options(model_dir, tenyak_model::StoreOptions { include_mtp: mtp_wanted }) {
            Ok(s) => {
                let row = s.ngram.as_ref().map(|t| t.row_bytes as u64);
                let (warmable, ngram) = (s.warmable_bytes(), s.ngram_bytes());
                // the coded copy of the decode weights (#60) is a second resident slab, planned from shapes
                let store = std::sync::Arc::new(s);
                let coded = match tenyak_engine::weights::Weights::resolve(store.clone(), tc) {
                    Ok(w) => tenyak_engine::coded::CodedState::new(&w, &store, tenyak_engine::coded::coded_mode()).planned_bytes() as u64,
                    Err(_) => 0,
                };
                (warmable, ngram, row, coded)
            }
            Err(e) => {
                println!("(weights not fully present: {e})");
                (0, 0, None, 0)
            }
        };
    let weight_raw_bytes = weight_bytes;
    // everything below budgets `weight_bytes` as resident: the coded slab is resident too
    let weight_bytes = weight_bytes + coded_bytes;
    if weight_bytes > 0 {
        println!(
            "weights: {:.1} GiB resident (experts + dense{}), n-gram table {:.1} GiB streamed, total params {:.2}B",
            gib(weight_bytes),
            if coded_bytes > 0 { format!(", of which {:.2} GiB the coded decode copy, TENYAK_CODED=0 to drop it", gib(coded_bytes)) } else { String::new() },
            gib(ngram_bytes),
            (weight_raw_bytes + ngram_bytes) as f64 / 2.0 / 1e9
        );
    }

    let _s = Stream::new().expect("stream");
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
    let print_store = |pool: &StatePool| {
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
        // pooled: reserve the address space only; nothing per-token is backed
        let pool = StatePool::new_paged(tc, slots, max_len, dtype).expect("paged state pool");
        let budget = tenyak_engine::kvpool::gib_bytes(gb).unwrap_or(0) as u64;
        let head = |b: usize| if mtp { b / pool.n_full.max(1) } else { 0 };
        let at = |n: usize| pool.kv_fresh(n) + head(pool.kv_fresh(n));
        let fixed = pool.device_bytes() as u64;
        // the same slots x max_len, dense, as today (trunk + MTP head)
        let dense = StatePool::new(tc, 1, max_len, dtype).expect("state pool");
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
            budget / at(seq).max(1) as u64,
            gib(at(pool.max_len) as u64),
            budget / at(pool.max_len).max(1) as u64
        );
        println!(
            "  dense, for comparison: {slots} x {max_len} = {:.2} GiB; 4 x {max_len} = {:.2} GiB",
            gib(dense_slot * slots as u64),
            gib(dense_slot * 4)
        );
        print_store(&pool);
        return;
    }
    let state = StatePool::new(tc, slots, max_len, dtype).expect("state pool");
    // `tenyak-serve` builds the trunk workspace with
    // `slots.max(SPEC_MAX_K+1).max(SPEC_MAX_ROWS)` logits rows (`worker.rs:350`),
    // not 1.
    let logits_rows = slots
        .max(tenyak_engine::scheduler::SPEC_MAX_K + 1)
        .max(tenyak_engine::scheduler::SPEC_MAX_ROWS);
    let ws = Workspace::new(tc, max_tokens, logits_rows).expect("workspace");
    // The engine decides the coded slab's fit from this very rule (`Qwen4Runner::build`): it stays
    // off when it would cut the warm budget below the weights (the 8 GiB margin is the warmer's).
    let (weight_bytes, coded_bytes) = match tenyak_engine::coded::headroom_verdict(
        info.total_mem as u64,
        (state.device_bytes() + ws.device_bytes()) as u64 + (8u64 << 30),
        weight_raw_bytes,
        0,
        coded_bytes,
        None,
    ) {
        Some(why) => {
            println!("coded decode copy: OFF at this configuration, so not counted below: {why}");
            (weight_raw_bytes, 0)
        }
        None => (weight_bytes, coded_bytes),
    };
    if coded_bytes > 0 {
        println!(
            "coded decode copy: {:.2} GiB resident, counted above (each tenyak-hold client pays its own slab; \
             the engine also turns it off at start-up when MemAvailable would drop under the {:.0} GiB margin)",
            gib(coded_bytes),
            gib(tenyak_engine::memguard::MARGIN)
        );
    }
    let (fixed, per_token) = state.per_slot_bytes();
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
        gib(ws.device_bytes() as u64)
    );

    // the prefix cache's snapshot pool, shared by all slots (tenyak-serve:
    // --prefix-checkpoints per slot, off with --no-prefix-cache)
    let snap = tenyak_engine::prefix::snapshot_bytes(&state, tc, mtp, dflash).next_multiple_of(256);
    let prefix_bytes = (slots * checkpoints * snap) as u64;
    println!(
        "prefix cache: a pool of {} snapshots ({checkpoints} per slot) x {:.1} MiB{} = {:.2} GiB",
        slots * checkpoints,
        snap as f64 / (1024.0 * 1024.0),
        if dflash { " (with the DFlash2 ring)" } else { "" },
        gib(prefix_bytes)
    );

    print_store(&state);
    let total_mem = info.total_mem as u64;
    // The MTP head's KV rows.  `StatePool::device_bytes()` covers the trunk's
    // QSA rows, the pooled indexer keys and the recurrent state, but *not* the
    // head's own layer -- the engine allocates that separately, which is why
    // memplan reported 13.78 GiB of state where the server allocates 15.13.
    let head_kv = if mtp {
        (state.per_slot_bytes().1 * max_len / state.n_full.max(1)) as u64 * slots as u64
    } else {
        0
    };
    let (moe_ws, gdn_ws, qsa_ws, qsa_idx_ws) = forward_workspaces(tc, max_tokens, slots, state.max_groups);
    // Pinned n-gram staging: `max_tokens x ngram_heads() x row_bytes x layers`.
    // The row size comes from the store when it opened (128 dims x 2 B); the
    // engine falls back to 0 (-> the 4096 floor) when there is no table.
    let ngram_row_bytes = ngram_row_bytes.unwrap_or(0);
    let pinned = ((max_tokens as u64)
        * (tc.ngram_heads() as u64)
        * ngram_row_bytes
        * (tc.ple_layer_ids.len().max(1) as u64))
        .max(4096);
    // The MTP head's own `Workspace` (`mtp.rs:299`): `max_rows` is
    // `max_tokens.clamp(8, 2048)` (`forward.rs:515`), with `max_rows.min(256)`
    // logits rows.
    let mtp_rows = max_tokens.clamp(8, 2048);
    let mtp_ws = if mtp {
        Workspace::new(tc, mtp_rows, mtp_rows.min(256)).map(|w| w.device_bytes() as u64).unwrap_or(0)
    } else {
        0
    };
    // The rotary table: two `max_len x 64` fp32 tables (`forward.rs` rope pool).
    let rope = (2 * max_len * 64 * 4) as u64;
    // The speculative rollback snapshot buffer: one segment per slot's state.
    let snap_buf = state.snapshot_bytes(0).max(4).next_multiple_of(256) as u64;
    let drafter = if dflash { dflash_bytes(&dflash_path, max_tokens, slots, tc.vocab_size) } else { 0 };
    let used = weight_bytes
        + state.device_bytes() as u64
        + head_kv
        + ws.device_bytes() as u64
        + moe_ws
        + gdn_ws
        + qsa_ws
        + pinned
        + mtp_ws
        + rope
        + snap_buf
        + prefix_bytes
        + store
        + drafter;
    // `saturating_sub` here used to clamp an over-budget plan to "headroom
    // 0.0 GiB", which is indistinguishable from exactly fitting.  Report the
    // overage instead: a planner reading this must be able to see that a
    // configuration does not fit.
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
    // `total_mem` is what the device reports, but the OS is already using some
    // of it.  /proc/meminfo's MemAvailable is the number a run can actually
    // claim, so print both and judge the plan against the smaller.
    let mem_available = read_mem_available();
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
        let fixed_overhead = ws.device_bytes() as u64
            + moe_ws
            + gdn_ws
            + qsa_ws
            + pinned
            + mtp_ws
            + rope
            + snap_buf
            + prefix_bytes
            + store
            + drafter;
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
