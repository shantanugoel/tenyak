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
//! ./target/release/multibench ... --spec-k 0 --save tmp/multi/plain   # plain decoding, keep the outputs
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
//! Two latency modes branch to `tenyak_engine::mixload` before anything else:
//!
//! ```text
//! ./target/release/multibench M --mixed --prompts bench/prompts/agent-edit-rs.ids,bench/prompts/agent-write.ids,bench/prompts/agent-fresh.ids \
//!     --long refdata/prompts/essay.txt --long-len 65536 --long-after 16 --long-decode 32 --decode 896 --repeat 1
//! ./target/release/multibench M --trace bench/prompts/agent/trace-4agent.tsv
//! ```
//!
//! `--mixed` decodes the agents while a large uncached prompt is prefilled beside them and
//! reports TTFT, inter-token latency percentiles, queue time and the minimum `MemAvailable`;
//! `--trace` replays a scripted sequence of agent turns with wall-clock arrivals.  Both take
//! `--budget` (default 16384) and `--prefill-chunk` (default 1024), the server's values, and
//! refuse `--synth`, `--save`, `--cmp` and `--len`.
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
//!
//! `--json PATH` writes the run's provenance and printed metrics (schema:
//! `tenyak_engine::provenance`); stdout is unchanged.

use std::path::Path;
use std::time::Instant;

use serde_json::Value;
use tenyak_engine::checkkit;
use tenyak_engine::benchstate::{self, BenchState};
use tenyak_engine::provenance::{self, PathArg, Run};
use tenyak_engine::scheduler::{SPEC_MAX_K, SPEC_MAX_ROWS};
use tenyak_engine::{GraphStats, Scheduler};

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

/// The KV line one pass prints, as raw values.
enum KvSnap {
    Dense { state_gib: f64, live_peak: usize },
    Pooled {
        used_peak_gib: f64,
        budget_gib: f64,
        state_gib: f64,
        total_peak_gib: f64,
        live_peak: usize,
        grows: u64,
        map_ms: f64,
        releases: u64,
        preemptions: u64,
        evictions: u64,
        unfit: u64,
    },
}

impl KvSnap {
    fn json(&self) -> Value {
        match self {
            KvSnap::Dense { state_gib, live_peak } => serde_json::json!({
                "kind": "dense",
                "state_gib": provenance::num(*state_gib),
                "live_peak": live_peak,
            }),
            KvSnap::Pooled {
                used_peak_gib,
                budget_gib,
                state_gib,
                total_peak_gib,
                live_peak,
                grows,
                map_ms,
                releases,
                preemptions,
                evictions,
                unfit,
            } => serde_json::json!({
                "kind": "pooled",
                "used_peak_gib": provenance::num(*used_peak_gib),
                "budget_gib": provenance::num(*budget_gib),
                "state_gib": provenance::num(*state_gib),
                "total_peak_gib": provenance::num(*total_peak_gib),
                "live_peak": live_peak,
                "grows": grows,
                "map_ms": provenance::num(*map_ms),
                "releases": releases,
                "preemptions": preemptions,
                "evictions": evictions,
                "unfit": unfit,
            }),
        }
    }
}

/// Everything one pass prints, typed until the run's last timer has stopped.
struct Pass {
    pass: usize,
    steady: bool,
    barrier_s: Option<f64>,
    prefill_first_ms: f64,
    decode_tokens: usize,
    decode_ms: f64,
    decode_tps: f64,
    steps: usize,
    spec_steps: u64,
    drafts: u64,
    accepted: u64,
    before: BenchState,
    after: BenchState,
    graphs: GraphStats,
    graphs_before: usize,
    graphs_after: usize,
    lookup: Option<(u64, u64, u64)>,
    spec_timing: Option<(f64, f64, usize, f64, f64, f64)>,
    kv: KvSnap,
    matches_pass1: Option<bool>,
}

fn pass_json(p: &Pass) -> Value {
    serde_json::json!({
        "pass": p.pass,
        "steady": p.steady,
        "barrier_s": p.barrier_s.map_or(Value::Null, provenance::num),
        "prefill_first_ms": provenance::num(p.prefill_first_ms),
        "decode_tokens": p.decode_tokens,
        "decode_ms": provenance::num(p.decode_ms),
        "decode_tps": provenance::num(p.decode_tps),
        "steps": p.steps,
        "spec_steps": p.spec_steps,
        "drafts": p.drafts,
        "accepted": p.accepted,
        "state": {
            "before": provenance::state(&p.before),
            "after": provenance::state(&p.after),
        },
        "graphs": provenance::graphs(&p.graphs, p.graphs_before, p.graphs_after),
        "lookup": p.lookup.map_or(Value::Null, |(drafts, tokens, accepted)| serde_json::json!({
            "drafts": drafts, "tokens": tokens, "accepted": accepted,
        })),
        "spec_timing": p.spec_timing.map_or(Value::Null, |(verify, rollback, rollbacks, sync, draft, step)| serde_json::json!({
            "verify_ms": provenance::num(verify),
            "rollback_ms": provenance::num(rollback),
            "rollbacks": rollbacks,
            "sync_ms": provenance::num(sync),
            "draft_ms": provenance::num(draft),
            "step_ms": provenance::num(step),
        })),
        "kv": p.kv.json(),
        "matches_pass1": p.matches_pass1,
    })
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::SIZING);
    if args.len() < 2 {
        eprintln!("usage: multibench <model-dir> --prompts F1,F2,.. [--decode N] [--repeat N] [--len N] [--save DIR] [--cmp DIR]");
        eprintln!("       multibench <model-dir> --mixed --prompts F1,.. [--long FILE] [--long-len N] [--decode N] [--repeat N]");
        eprintln!("       multibench <model-dir> --trace FILE [--slots N] [--repeat N]");
        std::process::exit(2);
    }
    // `--json PATH` (refused before any model work; without it nothing is recorded)
    let synth_arg = arg(&args, "--synth");
    let synth_src = synth_arg.as_deref().and_then(|s| s.splitn(3, ':').nth(2).map(str::to_string));
    let prompts_arg = arg(&args, "--prompts");
    let prompt_files: Vec<String> = prompts_arg
        .as_deref()
        .map(|s| s.split(',').map(str::to_string).collect())
        .unwrap_or_default();
    let save_arg = arg(&args, "--save");
    let cmp_arg = arg(&args, "--cmp");
    let mut others: Vec<PathArg<'_>> = prompt_files.iter().map(|f| PathArg::File(f.as_str())).collect();
    if let Some(s) = synth_src.as_deref() {
        others.push(PathArg::File(s));
    }
    for d in [save_arg.as_deref(), cmp_arg.as_deref()].into_iter().flatten() {
        others.push(PathArg::Dir(d));
    }
    // the latency modes' own inputs (#105): a `--json` path must not collide with them either
    let long_arg = arg(&args, "--long");
    let trace_arg = arg(&args, "--trace");
    for f in [long_arg.as_deref(), trace_arg.as_deref()].into_iter().flatten() {
        others.push(PathArg::File(f));
    }
    // `--mixed` without `--long` reads the default source (mixload.rs)
    if args.iter().any(|a| a == "--mixed") && long_arg.is_none() {
        others.push(PathArg::File("refdata/prompts/essay.txt"));
    }
    let run = match provenance::parse_json_arg(&args, &others) {
        Ok(Some(path)) => Some(Run::start("multibench", path)),
        Ok(None) => None,
        Err(e) => benchstate::fail(&format!("multibench: {e}")),
    };
    let capturing = run.is_some();

    let dir = Path::new(&args[1]);
    // the latency modes (#105) own their arguments and refuse the ones above
    if args.iter().any(|a| a == "--mixed" || a == "--trace") {
        std::process::exit(tenyak_engine::mixload::main(dir, &args[2..], run));
    }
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
    let sizing = checkkit::sizing();
    let max_len = sizing.max_len.unwrap_or(longest + decode + 16);
    let slots: usize = sizing.slots.unwrap_or(n);
    let kv = checkkit::kv_pool();
    let prompt_tokens: Option<Vec<usize>> = capturing.then(|| prompts.iter().map(|p| p.len()).collect());

    let logits_rows = slots.max(SPEC_MAX_K + 1).max(SPEC_MAX_ROWS);
    let mut engine = checkkit::build(checkkit::options(dir, budget, slots, max_len, logits_rows)).expect("engine");
    let state_bytes = engine.state_device_bytes();
    engine.enable_planned_dflash().expect("dflash");
    // `--prefill-chunk` defaults to the whole budget, which is what every row ran with
    let prefill_chunk: usize = arg(&args, "--prefill-chunk")
        .and_then(|v| v.parse().ok())
        .unwrap_or(budget);
    let mut sched = Scheduler::new(engine, budget, prefill_chunk).expect("scheduler");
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
    let mut passes: Vec<Pass> = Vec::new();
    for pass in 1..=repeat {
        // pass 1 is the cold pass; every later one is timed in a steady state
        let steady = pass >= 2;
        let mut barrier_s: Option<f64> = None;
        if steady {
            match benchstate::steady_barrier(sched.engine_mut()) {
                Ok(s) => {
                    println!("  barrier: steady state after {s:.2} s");
                    if capturing {
                        barrier_s = Some(s);
                    }
                }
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
        let prefill_first_ms = (td - t0).as_secs_f64() * 1e3;
        let decode_ms = dec * 1e3;
        let spec_steps = s1 - s0;
        let drafts = r1 - r0;
        let accepted = a1 - a0;
        println!(
            "pass {pass}: prefill+first tokens {:.1} ms; decode {emitted} tokens in {:.1} ms = {:.2} tok/s total over {steps} steps; spec steps {} drafts {} accepted {}",
            prefill_first_ms,
            decode_ms,
            tps,
            spec_steps,
            drafts,
            accepted,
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
        let mut lookup: Option<(u64, u64, u64)> = None;
        if sched.lookup_cfg().on {
            let c = sched.spec_counts();
            let (lookup_drafts, lookup_tokens, lookup_accepted) = (
                c.lookup_drafts - c0.lookup_drafts,
                c.lookup_tokens - c0.lookup_tokens,
                c.lookup_accepted - c0.lookup_accepted,
            );
            println!(
                "  lookup: drafts {} tokens {} accepted {}",
                lookup_drafts, lookup_tokens, lookup_accepted
            );
            if capturing {
                lookup = Some((lookup_drafts, lookup_tokens, lookup_accepted));
            }
        }
        {
            let c = sched.spec_counts();
            let (sd, st, sa, sj) = (
                c.lookup_stitch_drafts - c0.lookup_stitch_drafts,
                c.lookup_stitch_tokens - c0.lookup_stitch_tokens,
                c.lookup_stitch_accepted - c0.lookup_stitch_accepted,
                c.lookup_stitch_joins - c0.lookup_stitch_joins,
            );
            if sd > 0 || sj > 0 {
                println!("  stitch: joins {sj} drafts {sd} tokens {st} accepted {sa}");
            }
        }
        let kv_snap = if let Some(b) = sched.engine().kv_budget() {
            let g = |x: usize| x as f64 / (1u64 << 30) as f64;
            let k = sched.kv_counts();
            let st = sched.engine().kv_stats();
            let used_peak_gib = g(kv_peak);
            let budget_gib = g(b);
            let state_gib = g(state_bytes);
            let total_peak_gib = g(state_bytes + kv_peak);
            let map_ms = st.map_ns as f64 / 1e6;
            println!(
                "  pooled KV: peak {:.2} of {:.2} GiB, {live_peak} sequences at once; per-slot state {:.2} GiB; peak total {:.2} GiB; \
                 {} growth steps ({:.1} ms mapping), {} releases, {} preemptions, {} evictions, {} unfit",
                used_peak_gib,
                budget_gib,
                state_gib,
                total_peak_gib,
                st.grows,
                map_ms,
                st.releases,
                k.preemptions,
                k.evictions,
                k.unfit
            );
            KvSnap::Pooled {
                used_peak_gib,
                budget_gib,
                state_gib,
                total_peak_gib,
                live_peak,
                grows: st.grows,
                map_ms,
                releases: st.releases,
                preemptions: k.preemptions,
                evictions: k.evictions,
                unfit: k.unfit,
            }
        } else {
            let state_gib = state_bytes as f64 / (1u64 << 30) as f64;
            println!("  dense KV: state {:.2} GiB allocated ({slots} slots x {max_len}), {live_peak} sequences at once", state_gib);
            KvSnap::Dense { state_gib, live_peak }
        };
        let mut spec_timing: Option<(f64, f64, usize, f64, f64, f64)> = None;
        if let Some(t) = sched.engine().spec_timing() {
            if t.steps > 0 {
                let m = |x: f64| x * 1e3 / t.steps as f64;
                let verify_ms = m(t.verify_s);
                let rollback_ms = m(t.rollback_s);
                let sync_ms = m(t.sync_s);
                let draft_ms = m(t.draft_s);
                let step_ms = dec * 1e3 / steps.max(1) as f64;
                println!(
                    "  per spec step: verify {:.2} ms, rollback {:.2} ms ({} rollbacks), head sync {:.2} ms, draft {:.2} ms; step {:.2} ms",
                    verify_ms, rollback_ms, t.rollbacks, sync_ms, draft_ms, step_ms
                );
                if capturing {
                    spec_timing = Some((verify_ms, rollback_ms, t.rollbacks, sync_ms, draft_ms, step_ms));
                }
            }
        }
        let mut matches_pass1: Option<bool> = None;
        match &first {
            None => first = Some(outs),
            Some(f) if *f != outs => {
                println!("  note: pass {pass} output differs from pass 1");
                if capturing {
                    matches_pass1 = Some(false);
                }
            }
            _ => {
                if capturing {
                    matches_pass1 = Some(true);
                }
            }
        }
        // a steady pass starts settled and `all_resident` is sticky, so this should never fire
        if steady {
            if let Err(e) = benchstate::check_steady("multibench", pass, &[("timing", &before, &after)]) {
                benchstate::fail(&e);
            }
        }
        if capturing {
            passes.push(Pass {
                pass,
                steady,
                barrier_s,
                prefill_first_ms,
                decode_tokens: emitted,
                decode_ms,
                decode_tps: tps,
                steps,
                spec_steps,
                drafts,
                accepted,
                before,
                after,
                graphs: d,
                graphs_before: before.graphs,
                graphs_after: after.graphs,
                lookup,
                spec_timing,
                kv: kv_snap,
                matches_pass1,
            });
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
    let mut cmp_rows: Option<Vec<provenance::CmpRow>> = None;
    if let Some(d) = arg(&args, "--cmp") {
        let mut rows: Vec<provenance::CmpRow> = Vec::new();
        for (i, o) in first.iter().enumerate() {
            let r = read_ids(&format!("{d}/{i}.out"));
            let m = r.len().min(o.len());
            // one scan, used by both the text and the row
            let row = provenance::cmp_row(i, &r, o);
            match row.first_diff {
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
            if capturing {
                rows.push(row);
            }
        }
        if capturing {
            cmp_rows = Some(rows);
        }
    }
    if let Some(run) = run {
        // after DFlash attachment, before the scheduler is dropped
        let last = BenchState::read(sched.engine());
        let summary = benchstate::decode_stats(&decode_tps).map(|s| {
            serde_json::json!({
                "cold_tps": provenance::num(s.cold),
                "steady_mean_tps": s.steady.map_or(Value::Null, |x| provenance::num(x.0)),
                "steady_min_tps": s.steady.map_or(Value::Null, |x| provenance::num(x.1)),
                "steady_max_tps": s.steady.map_or(Value::Null, |x| provenance::num(x.2)),
            })
        });
        let metrics = serde_json::json!({
            "prompt_tokens": prompt_tokens.unwrap_or_default(),
            "decode": decode,
            "repeat": repeat,
            "slots": slots,
            "max_len": max_len,
            "budget": budget,
            "kv_cache_bytes": kv,
            "spec_k": sched.speculative(),
            // the drafter whenever one is drafting: the header's own condition would report
            // `spec_k: 2, drafter: null` for MTP
            "drafter": if sched.speculative() > 0 {
                Value::from(sched.engine().drafter_caps().name)
            } else {
                Value::Null
            },
            "readahead_dropped": dropped,
            "cmp": cmp_rows.map_or(Value::Null, |rows| Value::Array(rows.iter().map(|r| serde_json::json!({
                "request": r.request,
                "len": r.len,
                "ref_len": r.ref_len,
                "matched": r.matched,
                "identical": r.identical,
                "first_diff": r.first_diff,
            })).collect::<Vec<_>>())),
            "summary": summary.unwrap_or(Value::Null),
            "passes": passes.iter().map(pass_json).collect::<Vec<_>>(),
        });
        run.finish(sched.engine(), &last, metrics);
    }
}
