//! Speculative decode with the MTP head: accept length and end-to-end speed.
//!
//! The head drafts `k` tokens, the trunk verifies them in one forward, the
//! longest matching prefix is accepted, and the state is rolled back to the
//! accepted length.  This measures what that is worth against the same trunk
//! decoding one token at a time:
//!
//! * the accept length — how many of the `k` drafted tokens the trunk
//!   confirms, on average;
//! * the end-to-end speed — the wall clock per committed token, with and
//!   without the head;
//! * with `--verify`, whether the speculative loop commits **the same tokens**
//!   as plain greedy decoding.  The rollback is the part that can silently go
//!   wrong, so this is the check that it did not.
//!
//! The two runs get their own prefill of the same prompt, so both decode at the
//! same context.  The prefill is not timed.  Pass 1 warms the weights from
//! disk, so only a later pass is a fair measurement.
//!
//! ```text
//! ./target/release/mtpspeed models/qwen4-35b-a3b --prompt refdata/prompts/prompt-16k.txt \
//!     --len 16384 --chunk 2048 --decode 64 --k 4 --repeat 2 --verify
//! ```

use std::path::Path;
use std::time::Instant;

use tenyak_cuda::testutil::worse;
use tenyak_engine::checkkit;
use tenyak_engine::Engine;
use tenyak_model::Config;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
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

/// The two largest values of one logits row and the index of the larger.
fn top2(row: &[f32]) -> (u32, f32, f32) {
    let (mut i1, mut v1, mut v2) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, x) in row.iter().enumerate() {
        if *x > v1 {
            v2 = v1;
            v1 = *x;
            i1 = i;
        } else if *x > v2 {
            v2 = *x;
        }
    }
    (i1 as u32, v1, v2)
}

/// Prefill `prompt` in chunks of `chunk` and return the token the trunk samples
/// at the end.  When `head` is set, the MTP head's rows are filled after every
/// chunk (the head's row `p` needs the trunk's hidden state at `p` and the
/// token at `p + 1`, and the last row of a chunk takes the token the trunk
/// sampled — or the next chunk's first token when there is one).
fn prefill(
    engine: &mut Engine,
    slot: usize,
    prompt: &[u32],
    chunk: usize,
    vocab: usize,
    head: bool,
) -> u32 {
    let len = prompt.len();
    let mut sampled = 0u32;
    let mut done = 0usize;
    while done < len {
        let n = chunk.min(len - done);
        let toks = &prompt[done..done + n];
        let lg = engine.forward(slot, toks).expect("prefill chunk");
        if done + n == len {
            sampled = argmax(&lg[lg.len() - vocab..]);
        }
        if head {
            let next = if done + n < len {
                prompt[done + n]
            } else {
                sampled
            };
            engine.mtp_sync(slot, toks, next).expect("mtp sync");
        }
        done += n;
    }
    sampled
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 2 {
        eprintln!(
            "usage: mtpspeed <model-dir> [--len N] [--chunk N] [--decode N] [--k N] [--repeat N] \
             [--prompt FILE] [--verify] [--selftest]"
        );
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let len: usize = arg(&args, "--len").map(|v| v.parse().unwrap()).unwrap_or(16384);
    let chunk: usize = arg(&args, "--chunk").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let decode: usize = arg(&args, "--decode").map(|v| v.parse().unwrap()).unwrap_or(64);
    // `--k` takes one depth or a comma-separated sweep; every depth shares one
    // baseline measurement, so a sweep costs one extra speculative run each.
    let ks: Vec<usize> = arg(&args, "--k")
        .unwrap_or_else(|| "4".to_string())
        .split(',')
        .map(|v| v.trim().parse().expect("k"))
        .collect();
    let kmax = *ks.iter().max().expect("no k");
    let repeat: usize = arg(&args, "--repeat").map(|v| v.parse().unwrap()).unwrap_or(2);
    let verify = flag(&args, "--verify");
    let selftest = flag(&args, "--selftest");
    // A real-text prompt: on random token ids every prediction is arbitrary
    // and the accept length is noise.  `tools/oracle/mtp_prompt.py` writes one.
    let prompt_file = arg(&args, "--prompt");

    let cfg = Config::load(model_dir).expect("config");
    let vocab = cfg.text_config.vocab_size;

    let t_load = Instant::now();
    // the workspace holds one prefill chunk or one speculative step
    let mut engine = checkkit::build(checkkit::options(model_dir, chunk.max(kmax + 1), 1, len + decode * (kmax + 2), kmax + 1))
    .expect("engine");
    println!(
        "engine load: {:?}  (state {:.2} GiB, workspace {:.2} GiB)",
        t_load.elapsed(),
        engine.state_device_bytes() as f64 / 1024.0 / 1024.0 / 1024.0,
        engine.ws_device_bytes() as f64 / 1024.0 / 1024.0 / 1024.0,
    );
    if engine.mtp().is_none() {
        eprintln!("this checkpoint has no MTP head");
        std::process::exit(1);
    }

    // deterministic, never EOS — only used when no real prompt is given
    let synth = |step: usize| -> u32 { ((step * 31 + 5) % (vocab - 1)) as u32 };
    let prompt: Vec<u32> = match &prompt_file {
        Some(path) => {
            let text = std::fs::read_to_string(path).expect("prompt file");
            let ids: Vec<u32> = text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| l.trim().parse().expect("prompt id"))
                .collect();
            println!("prompt: {} tokens from {path}", ids.len());
            ids.into_iter().take(len).collect()
        }
        None => {
            println!("prompt: {len} deterministic ids (no --prompt given)");
            (0..len).map(synth).collect()
        }
    };
    let len = prompt.len();

    let mut last_base_ms = f64::NAN;
    // per k: (ms/token, accept length, tokens per step)
    let mut last: Vec<(f64, f64, f64)> = vec![(f64::NAN, f64::NAN, f64::NAN); ks.len()];

    for pass in 0..repeat {
        println!("\n=== pass {} ===", pass + 1);

        // ---- the baseline: the trunk alone --------------------------------
        let slot = engine.new_sequence().expect("slot");
        let t_pre = Instant::now();
        let sampled = prefill(&mut engine, slot, &prompt, chunk, vocab, false);
        println!(
            "prefill {len} tokens: {:?}  ({:.1} tok/s)",
            t_pre.elapsed(),
            len as f64 / t_pre.elapsed().as_secs_f64()
        );

        let ctx_base = engine.seq_len(slot);
        let mut token = sampled;
        let mut base_tokens: Vec<u32> = Vec::with_capacity(decode);
        // the top-2 gap of every baseline row, so a speculative mismatch can be
        // judged against how close the call was
        let mut base_gap: Vec<f32> = Vec::with_capacity(decode);
        let t_base = Instant::now();
        for _ in 0..decode {
            let lg = engine.forward(slot, &[token]).expect("decode");
            let row = &lg[lg.len() - vocab..];
            let (t1, v1, v2) = top2(row);
            base_tokens.push(t1);
            base_gap.push(v1 - v2);
            token = t1;
        }
        let base = t_base.elapsed();
        let base_ms = base.as_secs_f64() * 1e3 / decode as f64;
        println!(
            "baseline:      {decode} tokens in {base:?}  ->  {base_ms:.2} ms/token  \
             ({:.2} tok/s) at context {ctx_base}",
            decode as f64 / base.as_secs_f64()
        );
        engine.free_sequence(slot);
        last_base_ms = base_ms;

        for (ki, &k) in ks.iter().enumerate() {
            println!("\n--- k = {k} ---");
            // ---- the speculative run: the trunk and the head --------------
            let slot = engine.new_sequence().expect("slot");
            let t_pre = Instant::now();
            let sampled = prefill(&mut engine, slot, &prompt, chunk, vocab, true);
            println!(
                "prefill {len} tokens + the head's rows: {:?}",
                t_pre.elapsed()
            );

            let ctx_spec = engine.seq_len(slot);
            let mut token = sampled;
            engine.reset_spec_timing();
            let t_spec = Instant::now();
            let mut steps = 0usize;
            let mut committed = 0usize;
            let mut accepted_total = 0usize;
            let mut hist = vec![0usize; k + 1];
            let mut spec_tokens: Vec<u32> = Vec::with_capacity(decode);
            while committed < decode {
                let step = engine
                    .speculative_step(slot, token, k)
                    .expect("speculative step");
                accepted_total += step.accepted;
                hist[step.accepted] += 1;
                committed += step.tokens.len();
                spec_tokens.extend_from_slice(&step.tokens);
                token = *step.tokens.last().expect("no token");
                steps += 1;
            }
            let spec = t_spec.elapsed();
            let spec_ms = spec.as_secs_f64() * 1e3 / committed as f64;
            println!(
                "speculative:   {committed} tokens in {steps} steps, {spec:?}  ->  {spec_ms:.2} ms/token  \
                 ({:.2} tok/s) at context {ctx_spec}",
                committed as f64 / spec.as_secs_f64()
            );
            let accept = accepted_total as f64 / steps as f64;
            println!(
                "  accept length: {accept:.3} of {k} drafted tokens  ({:.3} tokens committed per step)",
                committed as f64 / steps as f64
            );
            print!("  accept histogram:");
            for (a, n) in hist.iter().enumerate() {
                if *n > 0 {
                    print!("  {a}: {n}");
                }
            }
            println!();
            if let Some(t) = engine.spec_timing() {
                let n = t.steps.max(1) as f64;
                println!(
                    "  per step: draft {:.2} ms, verify {:.2} ms, rollback {:.2} ms \
                     ({:.1}% of steps rolled back), head sync {:.2} ms  =  {:.2} ms total",
                    t.draft_s * 1e3 / n,
                    t.verify_s * 1e3 / n,
                    t.rollback_s * 1e3 / n,
                    100.0 * t.rollbacks as f64 / n,
                    t.sync_s * 1e3 / n,
                    (t.draft_s + t.verify_s + t.rollback_s + t.sync_s) * 1e3 / n,
                );
            }
            let speedup = base_ms / spec_ms;
            println!("  speedup vs the baseline: {speedup:.3}x");
            last[ki] = (spec_ms, accept, committed as f64 / steps as f64);

            if verify {
                // The speculative loop must commit the same tokens greedy
                // decoding does, except where the two runs' bf16 arithmetic
                // genuinely differs: the baseline advances the trunk one token
                // at a time (the recurrent DeltaNet path, T=1 GEMMs) while the
                // speculative loop advances it k+1 tokens at a time (the chunked
                // path).  So a divergence is only meaningful on a row whose own
                // top-2 gap is large.  Once one token differs the two
                // trajectories are different sequences and every later token
                // differs too, so the *first* divergence is the one that says
                // anything.
                let n = base_tokens.len().min(spec_tokens.len());
                let mut first: Option<(usize, u32, u32, f32)> = None;
                let mut n_diff = 0usize;
                for i in 0..n {
                    if base_tokens[i] != spec_tokens[i] {
                        n_diff += 1;
                        if first.is_none() {
                            first = Some((i, base_tokens[i], spec_tokens[i], base_gap[i]));
                        }
                    }
                }
                println!("  verify: {n_diff} of {n} committed tokens differ from greedy decoding");
                match first {
                    None => println!("    the two runs commit the same tokens"),
                    Some((i, a, b, gap)) => println!(
                        "    first divergence at token {i}: greedy {a}, speculative {b}; that \
                         row's own top-2 gap is {gap:.3e} logits (one bf16 ulp at the logits' \
                         magnitude is ~6.7e-2), so {}",
                        if gap <= 0.3 {
                            "this is a tie at the bf16 resolution limit"
                        } else {
                            "THIS IS NOT A TIE -- investigate"
                        }
                    ),
                }
            }
            engine.free_sequence(slot);
        }
    }

    if selftest {
        // The exact test of the rollback: a forward that has advanced the
        // state past the accepted length, then a restore, then the same
        // forward again.  The logits must be bit-identical.
        println!("\n=== rollback self-test ===");
        let slot = engine.new_sequence().expect("slot");
        let n = 64.min(len);
        let _ = prefill(&mut engine, slot, &prompt[..n], chunk, vocab, false);
        let mut worst = 0f32;
        for trial in 0..4 {
            // a run of tokens: the first is replayed, the rest are the
            // "rejected" tail that must not survive the restore
            let mut toks: Vec<u32> = Vec::new();
            for j in 0..(2 + trial) {
                toks.push(prompt[(n + trial * 7 + j) % len]);
            }
            let d = engine
                .rollback_selftest(slot, &toks)
                .expect("rollback self-test");
            println!(
                "  trial {trial}: snapshot, forward 1 token, forward {} more, restore, \
                 forward 1 token again -> max |logit difference| {d:.3e}",
                toks.len() - 1
            );
            if worse(d, worst) {
                worst = d;
            }
        }
        println!(
            "  rollback self-test: {}",
            if worst == 0.0 {
                "ok (bit-identical)"
            } else {
                "FAIL (the restore missed some state)"
            }
        );
        // the stateful replay that a rejected draft uses instead of a forward
        let mut replay_ok = true;
        for trial in 0..4 {
            let toks: Vec<u32> = (0..(2 + trial)).map(|j| prompt[(n + 40 + trial * 5 + j) % len]).collect();
            let (full, differs, composed) = engine.replay_selftest(slot, &toks).expect("replay self-test");
            println!(
                "  replay trial {trial} ({} rows): all rows {}, all but the last {} (negative control), \
                 then the last {}",
                toks.len(),
                if full { "bit-identical" } else { "DIFFERENT" },
                if differs { "differ" } else { "DO NOT DIFFER" },
                if composed { "bit-identical" } else { "DIFFERENT" },
            );
            replay_ok &= full && differs && composed;
        }
        println!("  replay self-test: {}", if replay_ok { "ok" } else { "FAIL" });
        engine.free_sequence(slot);
        if worst != 0.0 || !replay_ok {
            std::process::exit(1);
        }
    }

    println!("\n=== last pass, context {len} ===");
    println!("baseline {last_base_ms:.2} ms/token");
    for (ki, &k) in ks.iter().enumerate() {
        let (ms, accept, per_step) = last[ki];
        println!(
            "k={k}: {ms:.2} ms/token, speedup {:.3}x, accept length {accept:.3}, \
             {per_step:.3} tokens/step",
            last_base_ms / ms
        );
    }
}
