//! Concurrent generation through the scheduler: submit several prompts at
//! once, generate `--decode` tokens for each, and report the aggregate decode
//! rate and what speculative decoding did.
//!
//! ```text
//! ./target/release/multibench models/qwen4-35b-a3b --prompts bench/prompts/write.ids,bench/prompts/code.ids,... --decode 256
//!
//! A prompt is a `.ids` file, a `.json` chat request or a `.txt` text; for a
//! model whose tokenizer is not Qwen4's, a `.ids` file is replaced by its
//! `.json` / `.txt` source tokenized with the model's own tokenizer
//! (`tenyak_engine::benchprompt`).
//! TENYAK_SPEC_K=0 ./target/release/multibench ... --save tmp/multi/plain   # plain decoding, keep the outputs
//! ./target/release/multibench ... --cmp tmp/multi/plain                    # speculative, compare
//! ```
//!
//! Prompt files hold token ids, whitespace-separated.  `--save DIR` writes
//! each request's output to `DIR/<n>.out`; `--cmp DIR` reports, per request,
//! whether it is identical to the saved one.  The batch runs `--repeat` times
//! (default 2) on one engine.  Pass 1 is cold: it warms the weights from disk.  Every later
//! pass first waits for the steady-state barrier (every weight resident, the coded copy
//! settled: `tenyak_engine::benchstate`), prints a `state` line, and fails (exit 2) if that
//! state changes while it is timed.  A run whose weights can never become resident
//! (`TENYAK_WARM=0`, or a pooled KV cache that leaves the warm budget too small) therefore
//! fails at pass 2: `--repeat 1` times the cold pass alone.  The closing `decode tok/s:` line
//! keeps the cold pass apart from the steady ones.  Each pass also prints a `graphs:` line,
//! which shows what the CUDA-graph cache did during it (see `GraphStats`).
//!
//! Many sequences in a pooled KV cache (`--kv-cache-gb`):
//!
//! ```text
//! ./target/release/multibench M --synth 32:4096:refdata/prompts/prompt-16k.txt --decode 256 \
//!     --slots 32 --max-len 131072 --kv-cache-gb 8 --budget 4096
//! ```
//!
//! `--synth N:LEN:FILE` makes N prompts of LEN tokens from windows of FILE
//! at evenly spaced offsets; `--slots` (default: one per prompt) and
//! `--max-len` (default: the longest prompt plus `--decode`) size the
//! engine; `--kv-cache-gb G` pools the KV cache in G GiB.  The report then
//! adds the memory the state took and what the pool did.

use std::path::Path;
use std::time::Instant;

use tenyak_engine::benchstate::{self, BenchState};
use tenyak_engine::scheduler::{SPEC_MAX_K, SPEC_MAX_ROWS};
use tenyak_engine::{Engine, Scheduler};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn read_ids(p: &str) -> Vec<u32> {
    std::fs::read_to_string(p)
        .unwrap_or_else(|e| panic!("{p}: {e}"))
        .split_whitespace()
        .map(|x| x.parse().expect("token id"))
        .collect()
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: multibench <model-dir> --prompts F1,F2,.. [--decode N] [--repeat N] [--len N] [--save DIR] [--cmp DIR]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    // prompts in this model's ids: saved Qwen4 `.ids` as they are for Qwen4,
    // their `.json` / `.txt` source re-tokenized for any other model (#53)
    let loader = tenyak_engine::benchprompt::PromptLoader::new(dir).expect("prompt loader");
    let (files, mut prompts): (Vec<String>, Vec<Vec<u32>>) = match arg(&args, "--synth") {
        Some(spec) => {
            let parts: Vec<&str> = spec.splitn(3, ':').collect();
            let (n, len): (usize, usize) = (
                parts[0].parse().expect("--synth N"),
                parts[1].parse().expect("--synth LEN"),
            );
            let src = loader.must(parts[2]);
            assert!(
                src.len() >= len,
                "--synth: {} has {} ids, fewer than {len}",
                parts[2],
                src.len()
            );
            let stride = (src.len() - len) / n.max(1);
            let ps = (0..n)
                .map(|k| src[k * stride..k * stride + len].to_vec())
                .collect();
            (
                (0..n)
                    .map(|k| format!("{}@{}", parts[2], k * stride))
                    .collect(),
                ps,
            )
        }
        None => {
            let files: Vec<String> = arg(&args, "--prompts")
                .expect("--prompts")
                .split(',')
                .map(|s| s.to_string())
                .collect();
            let prompts = files.iter().map(|f| loader.must(f)).collect();
            (files, prompts)
        }
    };
    if let Some(n) = arg(&args, "--len").and_then(|v| v.parse::<usize>().ok()) {
        for p in &mut prompts {
            p.truncate(n);
        }
    }
    let decode: usize = arg(&args, "--decode")
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let repeat: usize = arg(&args, "--repeat")
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let n = prompts.len();
    let longest = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
    let budget: usize = arg(&args, "--budget")
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| {
            prompts
                .iter()
                .map(|p| p.len())
                .sum::<usize>()
                .max(SPEC_MAX_ROWS)
                .max(n)
        });
    let max_len = arg(&args, "--max-len")
        .and_then(|v| v.parse().ok())
        .unwrap_or(longest + decode + 16);
    let slots: usize = arg(&args, "--slots")
        .and_then(|v| v.parse().ok())
        .unwrap_or(n);
    let kv = match arg(&args, "--kv-cache-gb") {
        Some(g) => tenyak_engine::kvpool::gib_bytes(g.parse().expect("--kv-cache-gb")),
        None => tenyak_engine::kvpool::kv_cache_env().expect("TENYAK_KV_CACHE_GB"),
    };

    let mut engine = Engine::with_kv_cache(
        dir,
        budget,
        slots,
        max_len,
        slots.max(SPEC_MAX_K + 1).max(SPEC_MAX_ROWS),
        kv,
    )
    .expect("engine");
    let state_bytes = engine.state_device_bytes();
    engine.enable_dflash_from_env().expect("dflash");
    let mut sched = Scheduler::new(engine, budget, budget).expect("scheduler");
    println!(
        "{n} prompts ({} tokens), decode {decode} each, speculative k={}{}",
        prompts
            .iter()
            .map(|p| p.len().to_string())
            .collect::<Vec<_>>()
            .join("/"),
        sched.speculative(),
        if sched.speculative() > 0 && !sched.engine().drafter_caps().needs_post_sync {
            format!(" ({})", sched.engine().drafter_caps().name)
        } else {
            String::new()
        }
    );
    let mut first: Option<Vec<Vec<u32>>> = None;
    let mut decode_tps: Vec<f64> = Vec::new();
    for pass in 1..=repeat {
        // pass 1 is the cold pass; every later one is timed in a steady state
        let steady = pass >= 2;
        if steady {
            match benchstate::steady_barrier(sched.engine_mut()) {
                Ok(s) => println!("  barrier: steady state after {s:.2} s"),
                Err(e) => benchstate::fail(&format!(
                    "multibench: pass {pass}: {e}; --repeat 1 times the cold pass only"
                )),
            }
        }
        let (s0, a0) = sched.spec_stats();
        let r0 = sched.spec_rows();
        let c0 = sched.spec_counts();
        sched.engine_mut().reset_spec_timing();
        let before = BenchState::read(sched.engine());
        let g0 = sched.engine().graph_stats();
        let t0 = Instant::now();
        let ids: Vec<u64> = prompts
            .iter()
            .map(|p| sched.submit(p.clone(), decode))
            .collect();
        let mut t_dec: Option<Instant> = None;
        let mut emitted = 0usize;
        let mut steps = 0usize;
        let mut started = 0usize;
        let mut kv_peak = 0usize;
        let mut live_peak = 0usize;
        while !sched.is_idle() {
            let r = sched.step().expect("step");
            kv_peak = kv_peak.max(sched.engine().kv_used());
            live_peak = live_peak.max(sched.running());
            if t_dec.is_some() {
                emitted += r.emitted.len();
                steps += 1;
            } else {
                started += r.emitted.len();
                if started >= n {
                    // every request has its first token: decoding from here
                    t_dec = Some(Instant::now());
                }
            }
        }
        let t_end = Instant::now();
        let after = BenchState::read(sched.engine());
        let g1 = sched.engine().graph_stats();
        let done = sched.take_finished();
        let outs: Vec<Vec<u32>> = ids
            .iter()
            .map(|id| {
                done.iter()
                    .find(|(i, _)| i == id)
                    .map(|(_, v)| v.clone())
                    .unwrap()
            })
            .collect();
        let td = t_dec.unwrap_or(t_end);
        let dec = (t_end - td).as_secs_f64();
        let (s1, a1) = sched.spec_stats();
        let r1 = sched.spec_rows();
        let tps = emitted as f64 / dec.max(1e-9);
        decode_tps.push(tps);
        println!(
            "pass {pass}: prefill+first tokens {:.1} ms; decode {emitted} tokens in {:.1} ms = {:.2} tok/s total over {steps} steps; spec steps {} drafts {} accepted {}",
            (td - t0).as_secs_f64() * 1e3,
            dec * 1e3,
            tps,
            s1 - s0,
            r1 - r0,
            a1 - a0,
        );
        println!(
            "  state pass={pass} {} before: {} after: {}",
            if steady { "steady" } else { "cold" },
            before.kv(),
            after.kv()
        );
        // what the CUDA-graph cache did during the pass, and whether its counters add up to
        // the graph count the `state` line reports (print-only: a counting bug must not fail
        // an exactness row)
        let d = g1.since(&g0);
        println!("  graphs: {d}");
        if !d.explains(before.graphs, after.graphs) {
            println!(
                "  graphs: counters INCONSISTENT with the cache ({} + {} captured - {} evicted - {} invalidated != {})",
                before.graphs, d.captures, d.evicted_entries, d.invalidated_entries, after.graphs
            );
        }
        if sched.lookup_cfg().on {
            let c = sched.spec_counts();
            println!(
                "  lookup: drafts {} tokens {} accepted {}",
                c.lookup_drafts - c0.lookup_drafts,
                c.lookup_tokens - c0.lookup_tokens,
                c.lookup_accepted - c0.lookup_accepted
            );
        }
        if let Some(b) = sched.engine().kv_budget() {
            let g = |x: usize| x as f64 / (1u64 << 30) as f64;
            let k = sched.kv_counts();
            let st = sched.engine().kv_stats();
            println!(
                "  pooled KV: peak {:.2} of {:.2} GiB, {live_peak} sequences at once; per-slot state {:.2} GiB; peak total {:.2} GiB; \
                 {} growth steps ({:.1} ms mapping), {} releases, {} preemptions, {} evictions, {} unfit",
                g(kv_peak),
                g(b),
                g(state_bytes),
                g(state_bytes + kv_peak),
                st.grows,
                st.map_ns as f64 / 1e6,
                st.releases,
                k.preemptions,
                k.evictions,
                k.unfit
            );
        } else {
            println!("  dense KV: state {:.2} GiB allocated ({slots} slots x {max_len}), {live_peak} sequences at once", state_bytes as f64 / (1u64 << 30) as f64);
        }
        if let Some(t) = sched.engine().spec_timing() {
            if t.steps > 0 {
                let m = |x: f64| x * 1e3 / t.steps as f64;
                println!(
                    "  per spec step: verify {:.2} ms, rollback {:.2} ms ({} rollbacks), head sync {:.2} ms, draft {:.2} ms; step {:.2} ms",
                    m(t.verify_s), m(t.rollback_s), t.rollbacks, m(t.sync_s), m(t.draft_s), dec * 1e3 / steps.max(1) as f64
                );
            }
        }
        match &first {
            None => first = Some(outs),
            Some(f) if *f != outs => println!("  note: pass {pass} output differs from pass 1"),
            _ => {}
        }
        // a steady pass starts settled and `all_resident` is sticky, so this should never fire
        if steady {
            if let Err(e) = benchstate::check_steady("multibench", pass, &[("timing", &before, &after)]) {
                benchstate::fail(&e);
            }
        }
    }
    println!("{}", benchstate::decode_summary(&decode_tps));
    let dropped = sched.engine().store().ngram_prefetch_dropped();
    if dropped > 0 {
        println!("n-gram readahead hints dropped: {dropped}");
    }
    let first = first.unwrap();
    if let Some(d) = arg(&args, "--save") {
        std::fs::create_dir_all(&d).unwrap();
        for (i, o) in first.iter().enumerate() {
            let s: Vec<String> = o.iter().map(|t| t.to_string()).collect();
            std::fs::write(format!("{d}/{i}.out"), s.join("\n")).unwrap();
        }
    }
    if let Some(d) = arg(&args, "--cmp") {
        for (i, o) in first.iter().enumerate() {
            let r = read_ids(&format!("{d}/{i}.out"));
            let m = r.len().min(o.len());
            match (0..m).find(|&j| r[j] != o[j]) {
                None if r.len() == o.len() => {
                    println!("request {i} ({}): identical over {m} tokens", files[i])
                }
                None => println!(
                    "request {i} ({}): identical over {m} tokens, lengths {} vs {}",
                    files[i],
                    o.len(),
                    r.len()
                ),
                Some(j) => println!(
                    "request {i} ({}): DIFFERS at token {j} of {m}: {} vs {}",
                    files[i], o[j], r[j]
                ),
            }
        }
    }
}
