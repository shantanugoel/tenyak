//! Long-context prefill and decode on a real checkpoint.
//!
//! Prefills `N` sequences to `--len` tokens in `--chunk`-token calls, printing
//! each chunk's cost so the prefill scaling with context is visible, then runs
//! `--decode` decode steps.  This is the full-context path: the state pool is
//! allocated for the whole context up front, so a run here proves the memory
//! plan as well as the speed.
//!
//! ```text
//! ./target/release/ctxbench models/qwen4-35b-a3b --len 32768 --chunk 2048 --decode 8
//! ./target/release/ctxbench models/qwen4-35b-a3b --slots 2 --len 524288 --chunk 2048
//! ./target/release/ctxbench models/qwen4-35b-a3b --len 8 --chunk 8 --decode 1 --wait-resident
//! ```
//!
//! `--warm-first` runs the steady-state barrier (every weight resident, the coded copy
//! settled: `tenyak_engine::benchstate`) before the first prefill chunk.  Without it pass 1
//! is cold: it decodes while the background warmer is still running, so no CUDA graphs are
//! captured.  Every later pass runs the barrier first, prints a `state` line, and fails
//! (exit 2) if that state changes while it is timed.  Profile decode with `--warm-first` or
//! in pass 2.  Each pass also prints a `graphs:` line showing what the CUDA-graph cache did
//! (a cold/eager pass shows `eager_miss` where a graphed one shows `hit`).

use std::path::Path;
use std::time::Instant;

use tenyak_engine::benchstate::{self, BenchState};
use tenyak_engine::Engine;
use tenyak_model::ModelConfig;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn gib(b: usize) -> f64 {
    b as f64 / 1024.0 / 1024.0 / 1024.0
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage: ctxbench <model-dir> [--slots N] [--len N] [--chunk N] [--decode N] [--repeat N] \
             [--prompt FILE] [--warm-first] [--wait-resident]"
        );
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let slots: usize = arg(&args, "--slots").map(|v| v.parse().unwrap()).unwrap_or(1);
    let len: usize = arg(&args, "--len").map(|v| v.parse().unwrap()).unwrap_or(32768);
    let chunk: usize = arg(&args, "--chunk").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let decode: usize = arg(&args, "--decode").map(|v| v.parse().unwrap()).unwrap_or(8);
    let repeat: usize = arg(&args, "--repeat").map(|v| v.parse().unwrap()).unwrap_or(1);

    let cfg = ModelConfig::from_dir(model_dir).expect("config");
    let vocab = cfg.common.unpadded_vocab_size;
    let eos = cfg.common.eos_token_ids.first().copied().unwrap_or(0);

    let t_load = Instant::now();
    // one batched call carries `slots * chunk` rows; the pool has to hold the
    // context *plus* the decode steps that follow it
    let mut engine =
        Engine::new(model_dir, slots * chunk, slots, len + decode, slots).expect("engine");
    let load = t_load.elapsed();
    println!(
        "engine load: {:?}  (state {:.2} GiB, workspace {:.2} GiB, {slots} slots x {len} tokens)",
        load,
        gib(engine.state_device_bytes()),
        gib(engine.ws_device_bytes()),
    );

    // `--warm-first`: pass 1 is steady too, so the barrier runs before it (it also releases the
    // expert warmer, which otherwise waits for the first forward to return)
    let steady_first = args.iter().any(|a| a == "--warm-first");
    if steady_first {
        match benchstate::steady_barrier(&mut engine) {
            Ok(s) => println!(
                "warm-first: all weights resident ({:.1} GiB), coded={}, after {:.2} s",
                gib(engine.store().resident_bytes() as usize),
                benchstate::phase_name(engine.coded_phase()),
                s
            ),
            Err(e) => benchstate::fail(&format!("--warm-first: {e}")),
        }
    }

    // `--prompt FILE` (saved ids, a `.json` chat request or `.txt` text) feeds real text, cycled if
    // shorter than the context and offset per slot; otherwise a deterministic
    // synthetic stream, distinct per slot, never EOS during prefill.  The
    // synthetic stream is not text: attention and indexer selections on it do
    // not look like they do on a real prompt.
    // (in this model's ids: `tenyak_engine::benchprompt`, issue #53)
    let prompt: Option<Vec<u32>> = arg(&args, "--prompt").map(|p| {
        tenyak_engine::benchprompt::PromptLoader::new(model_dir).expect("prompt loader").must(&p)
    });
    let stream = |slot: usize, step: usize| -> u32 {
        match &prompt {
            Some(ids) => ids[(slot * 7919 + step) % ids.len()],
            None => ((slot * 7919 + step * 31 + 5) % (vocab - 1)) as u32,
        }
    };

    for pass in 0..repeat {
        println!("\n=== pass {} ===", pass + 1);
        // pass 1 is cold unless `--warm-first` ran the barrier; every later pass is steady
        let steady = pass > 0 || steady_first;
        if pass > 0 {
            match benchstate::steady_barrier(&mut engine) {
                Ok(s) => println!("  barrier: steady state after {s:.2} s"),
                Err(e) => benchstate::fail(&format!("ctxbench: pass {}: {e}", pass + 1)),
            }
        }
        for _ in 0..slots {
            engine.new_sequence().expect("slot");
        }

        // ---- chunked prefill ---------------------------------------------
        let mut logits: Vec<f32> = Vec::new();
        let s0 = BenchState::read(&engine);
        let g0 = engine.graph_stats();
        let t_pre = Instant::now();
        if let Some(p) = engine.profile() {
            p.reset();
        }
        let mut done = 0usize;
        let mut first_chunk_ms = 0f64;
        let mut last_chunk_ms = 0f64;
        while done < len {
            let n = chunk.min(len - done);
            let mut toks = Vec::with_capacity(slots * n);
            let mut ids = Vec::with_capacity(slots * n);
            for s in 0..slots {
                for t in 0..n {
                    toks.push(stream(s, done + t));
                    ids.push(s);
                }
            }
            // Overlap the next chunk's n-gram disk reads with this chunk's GPU
            // work.  Without this the 38 GiB table's page faults are paid in
            // full before every chunk, serially.
            let ahead = chunk.min(len - (done + n));
            if ahead > 0 {
                for s in 0..slots {
                    let next: Vec<u32> =
                        (0..ahead).map(|t| stream(s, done + n + t)).collect();
                    engine.prefetch_ngram(s, &next);
                }
            }
            let t0 = Instant::now();
            logits = engine.forward_batch(&toks, &ids).expect("prefill chunk");
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if done == 0 {
                first_chunk_ms = ms;
            }
            last_chunk_ms = ms;
            done += n;
            println!(
                "  prefill {:>8} / {len}: {:>9.2} ms  ({:>8.1} tok/s, chunk {n})",
                done,
                ms,
                (slots * n) as f64 / (ms / 1e3)
            );
        }
        let prefill = t_pre.elapsed();
        println!(
            "prefill {slots} x {len} tokens: {:?}  ({:.1} tok/s overall, {:.3} ms/token)",
            prefill,
            (slots * len) as f64 / prefill.as_secs_f64(),
            prefill.as_secs_f64() * 1e3 / (slots * len) as f64
        );
        println!(
            "  first chunk {:.1} ms vs last chunk {:.1} ms  ({:.2}x growth over the context)",
            first_chunk_ms,
            last_chunk_ms,
            last_chunk_ms / first_chunk_ms.max(1e-9)
        );

        // Capture the prefill attribution before the decode loop resets it.
        let prefill_profile = engine.profile().map(|p| p.report());
        let mut next: Vec<u32> = Vec::with_capacity(slots);
        for s in 0..slots {
            if logits.is_empty() {
                next.push(stream(s, len));
            } else {
                let row = &logits[s * vocab..(s + 1) * vocab];
                let mut best = (0usize, f32::NEG_INFINITY);
                for (i, x) in row.iter().enumerate() {
                    if *x > best.1 {
                        best = (i, *x);
                    }
                }
                next.push(best.0 as u32);
            }
        }
        // the lossless coded copy of the decode weights packs on a side stream after the first
        // forward: wait for it, so the decode below is never a raw/coded mix (#60)
        // (a run of at most one decode step times a boot, not a steady state: it does not wait)
        let t_coded = Instant::now();
        if decode > 1 {
            if let Err(e) = engine.wait_coded() {
                eprintln!("warning: {e}: the decode below runs on the raw weights");
            }
        }
        if let Some((n, ready_s)) = engine.coded_info() {
            println!("coded weights: {n} matrices, ready {ready_s:.3} s after the first forward ({:.3} s waited)", t_coded.elapsed().as_secs_f64());
        }
        let s1 = BenchState::read(&engine);
        let t_dec = Instant::now();
        if let Some(p) = engine.profile() {
            p.reset();
        }
        for _ in 0..decode {
            logits = engine
                .forward_batch(&next, &(0..slots).collect::<Vec<_>>())
                .expect("decode");
            for s in 0..slots {
                if logits.is_empty() {
                    next[s] = stream(s, len + 1);
                } else {
                    let row = &logits[s * vocab..(s + 1) * vocab];
                    let mut best = (0usize, f32::NEG_INFINITY);
                    for (i, x) in row.iter().enumerate() {
                        if *x > best.1 {
                            best = (i, *x);
                        }
                    }
                    next[s] = best.0 as u32;
                }
            }
        }
        let dec = t_dec.elapsed();
        let s2 = BenchState::read(&engine);
        let g2 = engine.graph_stats();
        let _ = eos;
        println!(
            "decode {decode} steps x {slots} streams at context {len}: {:?}  \
             {:.2} ms/step, {:.1} tok/s aggregate, {:.3} ms/token",
            dec,
            dec.as_secs_f64() * 1e3 / decode.max(1) as f64,
            (decode * slots) as f64 / dec.as_secs_f64(),
            dec.as_secs_f64() * 1e3 / (decode * slots).max(1) as f64
        );
        println!(
            "  state pass={} {} prefill: {} decode: {} after: {}",
            pass + 1,
            if steady { "steady" } else { "cold" },
            s0.kv(),
            s1.kv(),
            s2.kv()
        );
        // what the CUDA-graph cache did during the pass, and whether its counters add up to
        // the graph count the `state` line reports (print-only: a counting bug must not fail
        // an exactness row)
        let d = g2.since(&g0);
        println!("  graphs: {d}");
        if !d.explains(s0.graphs, s2.graphs) {
            println!(
                "  graphs: counters INCONSISTENT with the cache ({} + {} captured - {} evicted - {} invalidated != {})",
                s0.graphs, d.captures, d.evicted_entries, d.invalidated_entries, s2.graphs
            );
        }
        // a steady pass starts settled and `all_resident` is sticky, so this should never fire
        if steady {
            if let Err(e) = benchstate::check_steady("ctxbench", pass + 1, &[("prefill", &s0, &s1), ("decode", &s1, &s2)]) {
                benchstate::fail(&e);
            }
        }

        if let Some(p) = engine.profile() {
            println!("\nstage profile, pass {} DECODE:", pass + 1);
            print!("{}", p.report());
        }
        if let Some(r) = prefill_profile {
            println!("\nstage profile, pass {} PREFILL:", pass + 1);
            print!("{r}");
        }
        // A cold load is almost entirely one of cudaMalloc, the H2D copy (which
        // is where a cold page-cache read happens) or MADV_DONTNEED.  Which one
        // decides the fix, so split them.
        let (t_malloc, t_copy, t_drop, n) = engine.store().promote_breakdown();
        if n > 0 {
            println!(
                "\nweight promotion over {n} tensors: cudaMalloc {:.2}s, H2D copy {:.2}s, \
                 MADV_DONTNEED {:.2}s  (total {:.2}s, {:.2} GiB -> {:.2} GB/s)",
                t_malloc,
                t_copy,
                t_drop,
                t_malloc + t_copy + t_drop,
                engine.store().resident_bytes() as f64 / 1024.0 / 1024.0 / 1024.0,
                engine.store().resident_bytes() as f64 / (t_malloc + t_copy + t_drop).max(1e-9) / 1e9
            );
        }

        for s in 0..slots {
            engine.free_sequence(s);
        }
    }
    // `--wait-resident`: how long after engine start every weight is on the
    // device (the background warmer streams in what the prompt did not route
    // to), i.e. "cold process to fully loaded".
    if args.iter().any(|a| a == "--wait-resident") {
        while engine.store().warming() || !engine.store().all_resident() {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        println!(
            "all weights resident ({:.1} GiB) {:.2} s after engine start",
            engine.store().resident_bytes() as f64 / (1u64 << 30) as f64,
            t_load.elapsed().as_secs_f64()
        );
    }
}
