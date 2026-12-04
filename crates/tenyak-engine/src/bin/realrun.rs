//! Runs the engine on a real checkpoint: loads it, prefills a tokenised prompt
//! and reports load/prefill timings and device memory.
//!
//! ```text
//! ./target/release/realrun models/qwen4-35b-a3b --tokens 256 --len 2048 --slots 1
//! ./target/release/realrun models/qwen4-35b-a3b --prompt "hello world" --decode 8
//! ```
//!
//! `TENYAK_MAX_LAYERS=n` stops the forward after `n` layers, which is how a
//! partial run can be timed while a later layer's kernel is still being fixed.

use std::path::Path;
use std::time::Instant;

use tenyak_engine::Engine;
use tenyak_tokenizer::{ChatOptions, Message, Tokenizer};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: realrun <model-dir> [--prompt TEXT] [--tokens N] [--len N] [--slots N] [--decode N]");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let slots: usize = arg(&args, "--slots").map(|v| v.parse().unwrap()).unwrap_or(1);
    let max_len: usize = arg(&args, "--len").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let decode: usize = arg(&args, "--decode").map(|v| v.parse().unwrap()).unwrap_or(0);
    let want_tokens: usize = arg(&args, "--tokens").map(|v| v.parse().unwrap()).unwrap_or(128);

    // ---- tokens -------------------------------------------------------
    let t_tok = Instant::now();
    let tok = Tokenizer::load(model_dir).expect("tokenizer");
    let ids: Vec<u32> = match arg(&args, "--prompt") {
        Some(p) => {
            let messages = vec![Message::new("user", &p)];
            let mut v = tok
                .apply_chat_template(&messages, &ChatOptions::new())
                .expect("chat template");
            // Pad up to --tokens with a repeating pattern so the prefill length
            // is exactly what was asked for.
            while v.len() < want_tokens {
                let n = v.len();
                v.push(v[n - 1].wrapping_add(1) % 200_000);
            }
            v.truncate(want_tokens);
            v
        }
        None => (0..want_tokens).map(|i| (i * 7 + 11) as u32 % 200_000).collect(),
    };
    println!(
        "tokenizer: {} tokens in {:?}",
        ids.len(),
        t_tok.elapsed()
    );

    // ---- load ---------------------------------------------------------
    let t_load = Instant::now();
    let mut engine = Engine::new(model_dir, ids.len().max(2), slots, max_len, 1).expect("engine");
    let load = t_load.elapsed();
    println!(
        "engine load: {:?}  (state {:.2} GiB, workspace {:.2} GiB, {} slots x {} tokens)",
        load,
        engine.state.device_bytes() as f64 / 1024.0 / 1024.0 / 1024.0,
        engine.ws.device_bytes() as f64 / 1024.0 / 1024.0 / 1024.0,
        slots,
        max_len
    );

    // ---- prefill ------------------------------------------------------
    // The first pass streams every weight it touches from the mmapped shards to
    // the device; later passes run entirely from device memory, so the two
    // numbers answer different questions.
    let repeat: usize = arg(&args, "--repeat").map(|v| v.parse().unwrap()).unwrap_or(1);
    let mut logits = Vec::new();
    for pass in 0..repeat {
        let slot = engine.new_sequence().expect("slot");
        let t_pre = Instant::now();
        logits = engine.forward(slot, &ids).expect("prefill");
        let prefill = t_pre.elapsed();
        engine.free_sequence(slot);
        println!(
            "prefill pass {} ({} tokens): {:?}  ({:.1} tok/s, {:.3} ms/token){}",
            pass + 1,
            ids.len(),
            prefill,
            ids.len() as f64 / prefill.as_secs_f64(),
            prefill.as_secs_f64() * 1e3 / ids.len() as f64,
            if pass == 0 { "  [cold: weights streamed from disk]" } else { "  [warm]" }
        );
    }
    if logits.is_empty() {
        println!("(TENYAK_MAX_LAYERS stopped the forward early: no logits)");
        return;
    }

    // ---- decode -------------------------------------------------------
    let v = engine.cfg.vocab_size;
    let mut next = {
        let row = &logits[logits.len() - v..];
        let mut best = (0usize, f32::NEG_INFINITY);
        for (i, x) in row.iter().enumerate() {
            if *x > best.1 {
                best = (i, *x);
            }
        }
        best.0 as u32
    };
    println!("first token: {next}");
    if decode == 0 {
        return;
    }
    let mut out = vec![next];
    let slot = engine.new_sequence().expect("slot for decode");
    let t_dec = Instant::now();
    for _ in 0..decode {
        next = engine.greedy(slot, &[next]).expect("decode");
        out.push(next);
    }
    let dt = t_dec.elapsed();
    println!(
        "decode {decode} tokens: {:?}  ({:.1} tok/s, {:.2} ms/token)",
        dt,
        decode as f64 / dt.as_secs_f64(),
        dt.as_secs_f64() * 1e3 / decode as f64
    );
    println!("generated: {}", tok.decode(&out));
}
