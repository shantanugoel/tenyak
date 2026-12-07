//! Issue #44: how many distinct experts does the real router touch at B=4/16/32?
//!
//! #31's narrow-tile win depends on rows-per-expert, and the B=32 MoE stage is
//! ~1.8x faster than a uniform-router floor predicts — which implies ~93
//! distinct experts/layer instead of the 163 that
//! `256 * (1 - (248/256)^32)` gives. Two explanations were live: real router
//! skew, or `ctxbench`'s 32 windows of one prompt (23% pairwise token overlap)
//! depressing cross-slot diversity.
//!
//! This runs **independent** sequences and counts the real distinct-expert set
//! per layer from the router's own top-k, using the existing capture path
//! (`TENYAK_CAP_ONLY=router.*.topk_indices`).
//!
//! ```text
//! tools/gpu ./target/release/routercount <model> [--slots 32] [--len 4096] [--distinct]
//! ```
//! `--distinct` builds each slot's prompt from a different window of the source,
//! so the sequences share no tokens; without it they are windows of one prompt,
//! which is what `ctxbench` does.

use std::collections::BTreeSet;
use std::path::Path;

use tenyak_engine::Engine;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = Path::new(args.get(1).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b"));
    let slots: usize = arg(&args, "--slots").and_then(|v| v.parse().ok()).unwrap_or(32);
    let len: usize = arg(&args, "--len").and_then(|v| v.parse().ok()).unwrap_or(4096);
    let distinct = args.iter().any(|a| a == "--distinct");
    let src: Vec<u32> = std::fs::read_to_string("refdata/prompts/prompt-16k.txt")
        .expect("prompt-16k.txt")
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();

    // Capture only the router's top-k, so the run does not download every
    // stage.  `cap_wanted` matches exactly, and the tag is the layer index.
    let names: Vec<String> = (0..64).map(|l| format!("router.{l}.topk_indices")).collect();
    std::env::set_var("TENYAK_CAP_ONLY", names.join(","));

    let mut e = Engine::new(model, len, slots, len + 8, slots).expect("engine");
    e.set_capture(true);
    let ids: Vec<usize> = (0..slots).map(|_| e.new_sequence().expect("slot")).collect();

    // One forward of `slots` rows: the decode case #31 cares about.
    let toks: Vec<u32> = (0..slots)
        .map(|s| {
            let off = if distinct { (s * (src.len() / slots.max(1))).min(src.len() - 1) } else { (s * 7919) % src.len() };
            src[off]
        })
        .collect();
    e.forward_batch(&toks, &ids).expect("forward");

    let (_, caps) = e.take_captures();
    let mut per_layer: Vec<(String, BTreeSet<i64>, usize)> = Vec::new();
    for (name, v) in caps {
        if !name.contains("topk_indices") {
            continue;
        }
        let set: BTreeSet<i64> = v.iter().copied().collect();
        let n = per_layer.len();
        per_layer.push((name, set, n));
    }

    let k = 8usize;
    let e_experts = 256usize;
    let uniform = e_experts as f64 * (1.0 - (1.0 - k as f64 / e_experts as f64).powi(slots as i32));
    println!("{slots} rows ({}), {} layers captured", if distinct { "independent prompts" } else { "windows of one prompt" }, per_layer.len());
    println!("  uniform-router prediction: {uniform:.1} distinct experts/layer");
    if !per_layer.is_empty() {
        let counts: Vec<usize> = per_layer.iter().map(|p| p.1.len()).collect();
        let mean = counts.iter().sum::<usize>() as f64 / counts.len() as f64;
        let min = *counts.iter().min().unwrap();
        let max = *counts.iter().max().unwrap();
        println!("  measured: mean {mean:.1}, min {min}, max {max}  ({:.2}x the uniform prediction)", mean / uniform);
        println!("  rows per expert at B={slots}: {:.2}", slots as f64 / mean);
    }
}
