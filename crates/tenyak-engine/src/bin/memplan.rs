//! Prints the engine's memory plan for a config: weights, per-sequence state,
//! activation workspace, and how many concurrent full-context streams fit.
//!
//! Needs only `config.json`, so it can be run before the weights finish
//! downloading.
//!
//! Run with:
//!   ./target/release/memplan models/qwen4-35b-a3b [--slots 8] [--len 32768] [--tokens 2048]
//!       [--prefix-checkpoints 4] [--dflash]

use std::path::Path;

use tenyak_cuda::{device_info, Stream};
use tenyak_engine::state::StatePool;
use tenyak_engine::workspace::Workspace;
use tenyak_model::{Config, ModelStore};

fn gib(b: u64) -> f64 {
    b as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = Path::new(args.get(1).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b"));
    let mut slots = 8usize;
    let mut max_len = 32768usize;
    let mut max_tokens = 2048usize;
    let mut checkpoints = tenyak_engine::prefix::DEFAULT_CHECKPOINTS;
    let mut dflash = false;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--dflash" => {
                dflash = true;
                i += 1;
                continue;
            }
            "--slots" => slots = args[i + 1].parse().unwrap(),
            "--len" => max_len = args[i + 1].parse().unwrap(),
            "--tokens" => max_tokens = args[i + 1].parse().unwrap(),
            "--prefix-checkpoints" => checkpoints = args[i + 1].parse().unwrap(),
            _ => {}
        }
        i += 2;
    }

    let cfg = Config::load(model_dir).expect("config");
    let tc = &cfg.text_config;
    let info = device_info().expect("device");
    println!("device: {} ({} MiB), {} SMs", info.name, info.total_mem >> 20, info.sm_count);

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
    let (weight_bytes, ngram_bytes) = match ModelStore::open(model_dir) {
        Ok(s) => (s.warmable_bytes(), s.ngram_bytes()),
        Err(e) => {
            println!("(weights not fully present: {e})");
            (0, 0)
        }
    };
    if weight_bytes > 0 {
        println!(
            "weights: {:.1} GiB resident (experts + dense), n-gram table {:.1} GiB streamed, total params {:.2}B",
            gib(weight_bytes),
            gib(ngram_bytes),
            (weight_bytes + ngram_bytes) as f64 / 2.0 / 1e9
        );
    }

    let _s = Stream::new().expect("stream");
    let state = StatePool::new(tc, slots, max_len).expect("state pool");
    let ws = Workspace::new(tc, max_tokens, 1).expect("workspace");
    let (fixed, per_token) = state.per_slot_bytes();
    println!(
        "state: {} slots x {} tokens = {:.2} GiB  (fixed {:.1} MiB/seq, {:.2} KiB/token)",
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
    let mtp = tc.mtp_num_hidden_layers.unwrap_or(0) > 0;
    let snap = tenyak_engine::prefix::snapshot_bytes(&state, tc, mtp, dflash).next_multiple_of(256);
    let prefix_bytes = (slots * checkpoints * snap) as u64;
    println!(
        "prefix cache: a pool of {} snapshots ({checkpoints} per slot) x {:.1} MiB{} = {:.2} GiB",
        slots * checkpoints,
        snap as f64 / (1024.0 * 1024.0),
        if dflash { " (with the DFlash2 ring)" } else { "" },
        gib(prefix_bytes)
    );

    let total_mem = info.total_mem as u64;
    let used = weight_bytes + state.device_bytes() as u64 + ws.device_bytes() as u64 + prefix_bytes;
    let headroom = total_mem.saturating_sub(used);
    println!(
        "total {:.1} GiB, planned {:.1} GiB, headroom {:.1} GiB",
        gib(total_mem),
        gib(used),
        gib(headroom)
    );
    if per_token > 0 && weight_bytes > 0 {
        let extra_seqs = headroom as usize / (fixed + per_token * max_len);
        println!(
            "with this plan, {} more full-context ({}-token) sequences fit",
            extra_seqs, max_len
        );

        // Projection only, NOT implemented: an NVFP4 KV cache would hold the
        // attention KV at 4 bits plus a per-16-element scale (~4.5 bits per
        // element) instead of bf16's 16.  The pooled indexer keys stay bf16,
        // since they are 32x smaller per token and the indexer reads them
        // directly.
        let kv_per_token =
            (state.n_full * 2 * tc.num_key_value_heads * tc.head_dim() * 2) as f64;
        let idx_per_token = (state.n_full * tc.indexer_head_dim * 2) as f64
            / tc.indexer_compress_ratio.max(1) as f64;
        let nvfp4_per_token = kv_per_token * 4.5 / 16.0 + idx_per_token;
        let state_budget = total_mem
            .saturating_sub(weight_bytes + ws.device_bytes() as u64)
            as f64;
        let nvfp4_seqs =
            (state_budget / (fixed as f64 + nvfp4_per_token * max_len as f64)).floor() as usize;
        println!(
            "projection, NVFP4 KV (not implemented): {:.2} KiB/token -> {nvfp4_seqs} streams at \
             {max_len} tokens ({:.2} GiB/slot)",
            nvfp4_per_token / 1024.0,
            (fixed as f64 + nvfp4_per_token * max_len as f64) / (1024.0 * 1024.0 * 1024.0)
        );
    }
}
