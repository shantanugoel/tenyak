//! Prints the engine's memory plan for a config: weights, per-sequence state,
//! activation workspace, and how many concurrent full-context streams fit.
//!
//! Needs only `config.json`, so it can be run before the weights finish
//! downloading.
//!
//! Run with:
//!   ./target/release/memplan models/qwen4-35b-a3b [--slots 8] [--len 32768] [--tokens 2048]
//!       [--prefix-checkpoints 4] [--dflash] [--kv-cache-gb G] [--seq N]
//!       [--kv-cache-dtype bf16|fp8|nvfp4] [--prefix-cache-gb G]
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

use tenyak_cuda::{device_info, Stream};
use tenyak_engine::state::StatePool;
use tenyak_engine::KvDtype;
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
    let mut kv_gb: Option<f64> = None;
    let mut seq = 4096usize;
    let mut dtype = KvDtype::Bf16;
    let mut store_gb = 0.0f64;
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
            "--kv-cache-gb" => kv_gb = Some(args[i + 1].parse().unwrap()),
            "--seq" => seq = args[i + 1].parse().unwrap(),
            "--kv-cache-dtype" => dtype = KvDtype::parse(&args[i + 1]).unwrap(),
            "--prefix-cache-gb" => store_gb = args[i + 1].parse().unwrap(),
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
    let mtp = tc.mtp_num_hidden_layers.unwrap_or(0) > 0;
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
        let snap = tenyak_engine::prefix::snapshot_bytes(pool, tc, mtp, false) as u64;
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
    let ws = Workspace::new(tc, max_tokens, 1).expect("workspace");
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
    let used = weight_bytes + state.device_bytes() as u64 + ws.device_bytes() as u64 + prefix_bytes + store;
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

        // Every KV format side by side (the trunk's QSA layers and the MTP
        // head's; the pooled indexer keys stay bf16 in all of them).  The
        // state budget is what the weights and the workspace leave.
        let state_budget = total_mem.saturating_sub(weight_bytes + ws.device_bytes() as u64);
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
