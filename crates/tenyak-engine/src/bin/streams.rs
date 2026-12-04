//! Multi-stream throughput on a real checkpoint.
//!
//! Prefills `N` sequences, then runs `D` decode steps two ways and reports both:
//!
//! * **batched** — all `N` live slots in one `forward_batch` call per step, so
//!   the MoE experts and every dense projection are read once for the whole
//!   batch;
//! * **sequential** — the same steps one slot at a time through `forward`.
//!
//! The ratio is what continuous batching buys on this model, where a decode step
//! is bandwidth-bound on weights rather than on compute.
//!
//! ```text
//! ./target/release/streams models/qwen4-35b-a3b --slots 8 --tokens 128 --decode 8
//! TENYAK_MAX_LAYERS=3 ./target/release/streams models/qwen4-35b-a3b --slots 32
//! ```
//!
//! With `TENYAK_MAX_LAYERS` set there are no logits, so the decode steps feed a
//! deterministic token stream instead of the greedy one; the timings are still
//! the real per-step cost of the layers that did run.

use std::path::Path;
use std::time::Instant;

use tenyak_engine::Engine;
use tenyak_model::Config;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: streams <model-dir> [--slots N] [--tokens N] [--decode N] [--len N] [--repeat N]");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let slots: usize = arg(&args, "--slots").map(|v| v.parse().unwrap()).unwrap_or(8);
    let tokens: usize = arg(&args, "--tokens").map(|v| v.parse().unwrap()).unwrap_or(128);
    let decode: usize = arg(&args, "--decode").map(|v| v.parse().unwrap()).unwrap_or(8);
    let max_len: usize = arg(&args, "--len").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let repeat: usize = arg(&args, "--repeat").map(|v| v.parse().unwrap()).unwrap_or(1);

    let cfg = Config::load(model_dir).expect("config");
    let vocab = cfg.text_config.vocab_size;
    let eos = cfg.text_config.eos_token_id().unwrap_or(0);

    let t_load = Instant::now();
    // one batched prefill holds every sequence's tokens at once
    let mut engine = Engine::new(model_dir, slots * tokens, slots, max_len, slots).expect("engine");
    println!(
        "engine load: {:?}  (state {:.2} GiB, workspace {:.2} GiB, {slots} slots x {max_len} tokens)",
        t_load.elapsed(),
        engine.state.device_bytes() as f64 / 1024.0 / 1024.0 / 1024.0,
        engine.ws.device_bytes() as f64 / 1024.0 / 1024.0 / 1024.0,
    );

    // distinct token streams per slot
    let stream = |slot: usize, step: usize| -> u32 {
        if step % 11 == 10 {
            return eos as u32;
        }
        ((slot * 7919 + step * 31 + 5) % (vocab - 1)) as u32
    };

    for pass in 0..repeat {
        println!("\n=== pass {} ===", pass + 1);

        // ---- batched ----------------------------------------------------
        for _ in 0..slots {
            engine.new_sequence().expect("slot");
        }
        let mut toks = Vec::with_capacity(slots * tokens);
        let mut ids = Vec::with_capacity(slots * tokens);
        for s in 0..slots {
            for t in 0..tokens {
                toks.push(stream(s, t));
                ids.push(s);
            }
        }
        let t0 = Instant::now();
        let mut logits = engine.forward_batch(&toks, &ids).expect("batched prefill");
        let prefill = t0.elapsed();
        println!(
            "batched prefill   {slots} x {tokens} tokens: {:?}  ({:.2} ms/token overall)",
            prefill,
            prefill.as_secs_f64() * 1e3 / (slots * tokens) as f64
        );

        let mut step_tokens: Vec<Vec<u32>> = Vec::with_capacity(decode);
        let t0 = Instant::now();
        for d in 0..decode {
            let mut t: Vec<u32> = Vec::with_capacity(slots);
            for s in 0..slots {
                let next = if logits.is_empty() {
                    stream(s, tokens + d)
                } else {
                    let row = &logits[s * vocab..(s + 1) * vocab];
                    let mut best = (0usize, f32::NEG_INFINITY);
                    for (i, x) in row.iter().enumerate() {
                        if *x > best.1 {
                            best = (i, *x);
                        }
                    }
                    best.0 as u32
                };
                t.push(next);
            }
            step_tokens.push(t.clone());
            logits = engine
                .forward_batch(&t, &(0..slots).collect::<Vec<_>>())
                .expect("batched decode");
        }
        let batched = t0.elapsed();
        println!(
            "batched decode    {decode} steps x {slots} streams: {:?}  \
             {:.2} ms/step, {:.1} tok/s aggregate, {:.2} ms/token",
            batched,
            batched.as_secs_f64() * 1e3 / decode.max(1) as f64,
            (decode * slots) as f64 / batched.as_secs_f64(),
            batched.as_secs_f64() * 1e3 / (decode * slots).max(1) as f64
        );
        for s in 0..slots {
            engine.free_sequence(s);
        }

        // ---- sequential -------------------------------------------------
        for _ in 0..slots {
            engine.new_sequence().expect("slot");
        }
        let t0 = Instant::now();
        for s in 0..slots {
            let pre: Vec<u32> = (0..tokens).map(|t| stream(s, t)).collect();
            engine.forward(s, &pre).expect("prefill");
        }
        let prefill_seq = t0.elapsed();
        let t0 = Instant::now();
        for d in 0..decode {
            for s in 0..slots {
                engine
                    .forward(s, &[step_tokens[d][s]])
                    .expect("sequential decode");
            }
        }
        let sequential = t0.elapsed();
        for s in 0..slots {
            engine.free_sequence(s);
        }
        println!(
            "sequential prefill {slots} x {tokens} tokens: {:?}  ({:.2} ms/token overall)",
            prefill_seq,
            prefill_seq.as_secs_f64() * 1e3 / (slots * tokens) as f64
        );
        println!(
            "sequential decode  {decode} steps x {slots} streams: {:?}  \
             {:.2} ms/step, {:.1} tok/s aggregate, {:.2} ms/token",
            sequential,
            sequential.as_secs_f64() * 1e3 / decode.max(1) as f64,
            (decode * slots) as f64 / sequential.as_secs_f64(),
            sequential.as_secs_f64() * 1e3 / (decode * slots).max(1) as f64
        );
        println!(
            "batching speedup: {:.2}x decode, {:.2}x prefill",
            sequential.as_secs_f64() / batched.as_secs_f64(),
            prefill_seq.as_secs_f64() / prefill.as_secs_f64()
        );
    }
}
