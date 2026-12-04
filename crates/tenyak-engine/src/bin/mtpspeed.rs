//! Speculative decode with the MTP head: accept length and end-to-end speed.
//!
//! The head drafts `k` tokens, the trunk verifies them in one batched
//! forward, the longest matching prefix is accepted, and the state is rolled
//! back to the accepted length.  This measures what that is worth against
//! the same trunk decoding one token at a time:
//!
//! * the accept length — how many of the `k` drafted tokens the trunk
//!   confirms, on average;
//! * the end-to-end speed — the wall clock per committed token, with and
//!   without the head.
//!
//! The two runs get their own prefill, so both decode at the same context.
//! The prefill is not timed.
//!
//! ```text
//! ./target/release/mtpspeed models/qwen4-35b-a3b --len 16384 --chunk 2048 --decode 32 --k 4
//! ```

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

fn argmax(row: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, x) in row.iter().enumerate() {
        if *x > best.1 {
            best = (i, *x);
        }
    }
    best.0 as u32
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage: mtpspeed <model-dir> [--len N] [--chunk N] [--decode N] [--k N] [--repeat N]"
        );
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let len: usize = arg(&args, "--len").map(|v| v.parse().unwrap()).unwrap_or(16384);
    let chunk: usize = arg(&args, "--chunk").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let decode: usize = arg(&args, "--decode").map(|v| v.parse().unwrap()).unwrap_or(32);
    let k: usize = arg(&args, "--k").map(|v| v.parse().unwrap()).unwrap_or(4);
    let repeat: usize = arg(&args, "--repeat").map(|v| v.parse().unwrap()).unwrap_or(2);
    // A real-text prompt: on random token ids every prediction is arbitrary
    // and the accept length is noise.  `tools/oracle/mtp_prompt.py` writes one.
    let prompt_file = arg(&args, "--prompt");

    let cfg = Config::load(model_dir).expect("config");
    let vocab = cfg.text_config.vocab_size;

    let t_load = Instant::now();
    // the workspace holds one prefill chunk or one speculative step
    let mut engine = Engine::new(model_dir, chunk.max(k + 1), 1, len + decode * (k + 2), k + 1)
        .expect("engine");
    println!(
        "engine load: {:?}  (state {:.2} GiB, workspace {:.2} GiB)",
        t_load.elapsed(),
        engine.state.device_bytes() as f64 / 1024.0 / 1024.0 / 1024.0,
        engine.ws.device_bytes() as f64 / 1024.0 / 1024.0 / 1024.0,
    );
    if engine.mtp.is_none() {
        eprintln!("this checkpoint has no MTP head");
        std::process::exit(1);
    }

    // deterministic, never EOS
    let stream = |step: usize| -> u32 { ((step * 31 + 5) % (vocab - 1)) as u32 };

    // the prompt: the real text when there is one, the deterministic stream
    // otherwise (the speed is the same either way; the accept length is not)
    let real: Option<Vec<u32>> = prompt_file.as_ref().map(|path| {
        let text = std::fs::read_to_string(path).expect("prompt file");
        let ids: Vec<u32> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().parse().expect("prompt id"))
            .collect();
        println!(
            "prompt: {} tokens from {}",
            ids.len(),
            path
        );
        ids
    });
    let prompt: Vec<u32> = match &real {
        Some(ids) => ids.iter().copied().take(len).collect(),
        None => (0..len).map(stream).collect(),
    };
    if real.is_none() {
        println!("prompt: {len} deterministic ids (no --prompt given)");
    }

    for pass in 0..repeat {
        println!("\n=== pass {} ===", pass + 1);

        // ---- the baseline: the trunk alone --------------------------------
        let slot = engine.new_sequence().expect("slot");
        let prompt: Vec<u32> = (0..len).map(stream).collect();
        let mut sampled = 0u32;
        let t_pre = Instant::now();
        let mut done = 0usize;
        while done < len {
            let n = chunk.min(len - done);
            let toks = &prompt[done..done + n];
            let lg = engine.forward(slot, toks).expect("prefill chunk");
            if done + n == len {
                sampled = argmax(&lg[lg.len() - vocab..]);
            }
            done += n;
        }
        println!(
            "prefill {len} tokens: {:?}  ({:.1} tok/s)",
            t_pre.elapsed(),
            len as f64 / t_pre.elapsed().as_secs_f64()
        );

        let ctx_base = engine.state.seq_len[slot];
        let mut token = sampled;
        let t_base = Instant::now();
        for _ in 0..decode {
            let lg = engine.forward(slot, &[token]).expect("decode");
            token = argmax(&lg[lg.len() - vocab..]);
        }
        let base = t_base.elapsed();
        println!(
            "baseline:      {decode} tokens in {base:?}  ->  {:.2} ms/token  ({:.2} tok/s) \
             at context {ctx_base}",
            base.as_secs_f64() * 1e3 / decode as f64,
            decode as f64 / base.as_secs_f64()
        );
        engine.free_sequence(slot);

        // ---- the speculative run: the trunk and the head ------------------
        let slot = engine.new_sequence().expect("slot");
        let t_pre = Instant::now();
        let mut done = 0usize;
        let mut sampled = 0u32;
        while done < len {
            let n = chunk.min(len - done);
            let toks = &prompt[done..done + n];
            let lg = engine.forward(slot, toks).expect("prefill chunk");
            if done + n == len {
                sampled = argmax(&lg[lg.len() - vocab..]);
            }
            // the head's rows: one per prompt position, the last one taking
            // the token the trunk sampled
            let next = if done + n < len {
                prompt[done + n]
            } else {
                sampled
            };
            engine.mtp_sync(slot, toks, next).expect("mtp sync");
            done += n;
        }
        println!(
            "prefill {len} tokens + the head's rows: {:?}",
            t_pre.elapsed()
        );

        let ctx_spec = engine.state.seq_len[slot];
        let mut token = sampled;
        let t_spec = Instant::now();
        let mut steps = 0usize;
        let mut committed = 0usize;
        let mut accepted_total = 0usize;
        let mut hist = vec![0usize; k + 1];
        while committed < decode {
            let step = engine
                .speculative_step(slot, token, k)
                .expect("speculative step");
            accepted_total += step.accepted;
            hist[step.accepted] += 1;
            committed += step.tokens.len();
            token = *step.tokens.last().expect("no token");
            steps += 1;
        }
        let spec = t_spec.elapsed();
        println!(
            "speculative:   {committed} tokens in {steps} steps, {spec:?}  ->  {:.2} ms/token  \
             ({:.2} tok/s) at context {ctx_spec}",
            spec.as_secs_f64() * 1e3 / committed as f64,
            committed as f64 / spec.as_secs_f64()
        );
        println!(
            "  accept length: {:.3} of {k} drafted tokens  ({:.3} tokens committed per step)",
            accepted_total as f64 / steps as f64,
            committed as f64 / steps as f64
        );
        print!("  accept histogram:");
        for (a, n) in hist.iter().enumerate() {
            if *n > 0 {
                print!("  {a}: {n}");
            }
        }
        println!();
        println!(
            "  speedup vs the baseline: {:.3}x",
            (base.as_secs_f64() / decode as f64) / (spec.as_secs_f64() / committed as f64)
        );
        engine.free_sequence(slot);
    }
}
