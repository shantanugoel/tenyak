//! Batched-vs-sequential equivalence check.
//!
//! The engine can run several sequences in one `forward_batch` call: one token
//! per live slot (decode), or a mix of prefill chunks.  Every stateful kernel
//! (DeltaNet conv + recurrence, PLE dilated conv, QSA indexer / KV cache) has to
//! keep each slot's history separate while sharing the weight reads, so this
//! check runs the same token streams twice —
//!
//! 1. all slots together, in batched calls, and
//! 2. one slot at a time, through the single-sequence `forward` path —
//!
//! and compares every captured intermediate of every sequence at every step,
//! plus the logits when the whole model runs.
//!
//! The two paths are not expected to be bit-identical (cuBLASLt picks different
//! algorithms for different batch sizes, and the MoE groups tokens differently),
//! so the test is a 2 % relative tolerance per tensor, exact agreement on the
//! router's expert selection, and exact agreement on the greedy token.
//!
//! Run with:
//!   ./target/release/batchcheck tools/oracle/tiny-model-stacked
//!
//! `TENYAK_CHECK=max-layers=n` stops the forward after `n` layers; the per-layer
//! captures still work then, which is how the QSA layer can be skipped while its
//! kernel is being fixed.  Logits are only compared when the model ran to the end.

use std::collections::HashMap;
use std::path::Path;

use tenyak_engine::checkkit;
use tenyak_engine::Engine;

const SLOTS: usize = 4;
const STEPS: usize = 4;

struct Call {
    caps: Vec<(String, Vec<f32>)>,
    caps_i: Vec<(String, Vec<i64>)>,
    /// first row and row count of each group in this call
    groups: Vec<(usize, usize)>,
    /// logits rows, if the forward reached the head
    logits: Vec<f32>,
}

impl Call {
    fn take(engine: &mut Engine, groups: Vec<(usize, usize)>, logits: Vec<f32>) -> Self {
        let (caps, caps_i) = engine.take_captures();
        Call { caps, caps_i, groups, logits }
    }
    fn map(&self) -> HashMap<&str, &Vec<f32>> {
        self.caps.iter().map(|(n, v)| (n.as_str(), v)).collect()
    }
    fn map_i(&self) -> HashMap<&str, &Vec<i64>> {
        self.caps_i.iter().map(|(n, v)| (n.as_str(), v)).collect()
    }
}

/// Deterministic, distinct per slot, with EOS tokens so the PLE n-gram context
/// reset is exercised inside a batch too.
fn token(seed: usize, step: usize, vocab: usize, eos: u64) -> u32 {
    if step % 5 == 4 {
        return eos as u32;
    }
    ((seed * 131 + step * 17 + 7) % (vocab - 1)) as u32
}

fn argmax(row: &[f32]) -> usize {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, x) in row.iter().enumerate() {
        if *x > best.1 {
            best = (i, *x);
        }
    }
    best.0
}

/// Captures that describe one slot's state rather than a row of the batch.
fn is_state(name: &str) -> bool {
    name.ends_with("conv_state") || name.ends_with("recurrent_state")
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 2 {
        eprintln!("usage: batchcheck <model-dir> [--control]");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let control = args.iter().skip(2).any(|a| a == "--control");

    // prefill lengths: all different, one of them a single token
    let lens = [5usize, 1, 9, 3];
    let max_tokens = lens.iter().sum::<usize>().max(SLOTS);
    let mut engine = checkkit::build(checkkit::options(model_dir, max_tokens, SLOTS, 512, SLOTS)).expect("engine");
    let vocab = engine.unpadded_vocab_size();
    let eos = engine.eos() as u64;
    engine.set_capture(true);

    // ---- run 1: batched ------------------------------------------------
    let mut batched: Vec<Call> = Vec::new();
    for _ in 0..SLOTS {
        engine.new_sequence().expect("slot");
    }

    let mut toks: Vec<u32> = Vec::new();
    let mut ids: Vec<usize> = Vec::new();
    let mut groups = Vec::new();
    for (i, &n) in lens.iter().enumerate() {
        groups.push((toks.len(), n));
        for s in 0..n {
            toks.push(token(i, s, vocab, eos));
            ids.push(i);
        }
    }
    let out = engine.forward_batch(&toks, &ids).expect("batched prefill");
    batched.push(Call::take(&mut engine, groups.clone(), out));

    for step in 0..STEPS {
        let t: Vec<u32> = (0..SLOTS).map(|i| token(i, 100 + step, vocab, eos)).collect();
        let g = (0..SLOTS).map(|i| (i, 1)).collect();
        let out = engine
            .forward_batch(&t, &(0..SLOTS).collect::<Vec<_>>())
            .expect("batched decode");
        batched.push(Call::take(&mut engine, g, out));
    }

    // a mixed call: one slot takes a 3-token chunk, another a single token
    let mixed_toks = vec![
        token(0, 200, vocab, eos),
        token(0, 201, vocab, eos),
        token(0, 202, vocab, eos),
        token(1, 200, vocab, eos),
    ];
    let out = engine
        .forward_batch(&mixed_toks, &[0usize, 0, 0, 1])
        .expect("mixed");
    batched.push(Call::take(&mut engine, vec![(0, 3), (3, 1)], out));

    for s in 0..SLOTS {
        engine.free_sequence(s);
    }

    // ---- run 2: one slot at a time ------------------------------------
    // sequential[slot][call]; call 0 is the prefill, 1..=STEPS the decode steps,
    // and the last entry is the mixed call's slice for that slot.
    let mut sequential: Vec<Vec<Call>> = Vec::new();
    for i in 0..SLOTS {
        let slot = engine.new_sequence().expect("slot");
        let mut calls = Vec::new();
        let pre: Vec<u32> = (0..lens[i]).map(|s| token(i, s, vocab, eos)).collect();
        let out = engine.forward(slot, &pre).expect("prefill");
        calls.push(Call::take(&mut engine, vec![(0, lens[i])], out));
        for step in 0..STEPS {
            let t = [token(i, 100 + step, vocab, eos)];
            let out = engine.forward(slot, &t).expect("decode");
            calls.push(Call::take(&mut engine, vec![(0, 1)], out));
        }
        if i < 2 {
            let (t, n) = if i == 0 {
                (
                    vec![
                        token(0, 200, vocab, eos),
                        token(0, 201, vocab, eos),
                        token(0, 202, vocab, eos),
                    ],
                    3,
                )
            } else {
                (vec![token(1, 200, vocab, eos)], 1)
            };
            let out = engine.forward(slot, &t).expect("mixed slice");
            calls.push(Call::take(&mut engine, vec![(0, n)], out));
        }
        engine.free_sequence(slot);
        sequential.push(calls);
    }

    // ---- compare -------------------------------------------------------
    let mut ok = true;
    let mut checked = 0usize;
    let mut worst = (0f32, 0f32, String::new());

    // batched call index -> (slot, sequential call index)
    let plan: Vec<Vec<(usize, usize)>> = {
        let mut p: Vec<Vec<(usize, usize)>> = Vec::new();
        p.push((0..SLOTS).map(|i| (i, 0)).collect());
        for s in 0..STEPS {
            p.push((0..SLOTS).map(|i| (i, 1 + s)).collect());
        }
        p.push(vec![(0, 1 + STEPS), (1, 1 + STEPS)]);
        p
    };

    for (bi, call) in batched.iter().enumerate() {
        let total_rows: usize = call.groups.iter().map(|g| g.1).sum();
        let bm = call.map();
        let bmi = call.map_i();
        for &(slot, si) in &plan[bi] {
            let (start, len) = call.groups[slot];
            let seq = &sequential[slot][si];
            let sm = seq.map();

            for (name, want) in &sm {
                let Some(got) = bm.get(name) else {
                    println!("FAIL: batched call {bi} has no capture {name}");
                    ok = false;
                    continue;
                };
                if is_state(name) {
                    // group-0-only state: only slot 0's is captured in the batch
                    if slot != 0 {
                        continue;
                    }
                    let (m, scale) = diff(got, want);
                    note(&mut ok, &mut checked, &mut worst, name, bi, slot, m, scale);
                    continue;
                }
                let per = got.len() / total_rows;
                assert_eq!(per * total_rows, got.len(), "{name}: not row-divisible");
                let g = &got[start * per..(start + len) * per];
                let (m, scale) = diff(g, want);
                note(&mut ok, &mut checked, &mut worst, name, bi, slot, m, scale);
            }

            for (name, want) in &seq.map_i() {
                let Some(got) = bmi.get(name) else {
                    println!("FAIL: batched call {bi} has no int capture {name}");
                    ok = false;
                    continue;
                };
                let per = got.len() / total_rows;
                let g = &got[start * per..(start + len) * per];
                checked += 1;
                if g != want.as_slice() {
                    ok = false;
                    println!("FAIL {name} call {bi} slot {slot}: selection differs");
                }
            }

            // logits: one row per group
            if !call.logits.is_empty() && !seq.logits.is_empty() {
                let g = &call.logits[slot * vocab..(slot + 1) * vocab];
                let w = &seq.logits[seq.logits.len() - vocab..];
                let (m, scale) = diff(g, w);
                note(&mut ok, &mut checked, &mut worst, "logits", bi, slot, m, scale);
                checked += 1;
                if argmax(g) != argmax(w) {
                    ok = false;
                    println!(
                        "FAIL logits call {bi} slot {slot}: argmax {} vs {}",
                        argmax(g),
                        argmax(w)
                    );
                }
            }
        }
    }

    // ---- negative control: perturb one batched slot's prefill token ----
    let mut control_differ = 0usize;
    if control {
        let mut ctoks = toks.clone();
        // slot 1's first prefill token is the second group's first row
        let idx = lens[0];
        ctoks[idx] = (ctoks[idx] + 1) % (vocab as u32 - 1);
        for _ in 0..SLOTS {
            engine.new_sequence().expect("slot");
        }
        let out = engine.forward_batch(&ctoks, &ids).expect("control prefill");
        let ccall = Call::take(&mut engine, groups.clone(), out);
        let bm = ccall.map();
        let bmi = ccall.map_i();
        let seq = &sequential[1][0];
        for (name, want) in &seq.map() {
            if is_state(name) {
                continue;
            }
            let Some(got) = bm.get(name) else {
                control_differ += 1;
                continue;
            };
            let (start, len) = ccall.groups[1];
            let per = got.len() / lens.iter().sum::<usize>();
            let g = &got[start * per..(start + len) * per];
            let (m, scale) = diff(g, want);
            if m / scale.max(1e-6) > 0.02 {
                control_differ += 1;
            }
        }
        for (name, want) in &seq.map_i() {
            let Some(got) = bmi.get(name) else {
                control_differ += 1;
                continue;
            };
            let (start, len) = ccall.groups[1];
            let per = got.len() / lens.iter().sum::<usize>();
            let g = &got[start * per..(start + len) * per];
            if g != want.as_slice() {
                control_differ += 1;
            }
        }
        for i in 0..SLOTS {
            engine.free_sequence(i);
        }
        println!(
            "negative control: slot 1 token changed: {} tensors differ -> {}",
            control_differ,
            if control_differ > 0 { "detected" } else { "NOT DETECTED" }
        );
        if control_differ == 0 {
            ok = false;
        }
    }

    println!(
        "batchcheck: {checked} tensors compared over {SLOTS} slots x {} calls, \
         worst rel {:.3e} (abs {:.3e} at {})",
        batched.len(),
        worst.0,
        worst.1,
        worst.2
    );

    // ---- error paths ---------------------------------------------------
    let mut errs = 0;
    let s0 = engine.new_sequence().expect("slot");
    let s1 = engine.new_sequence().expect("slot");
    if engine.forward_batch(&[1, 2, 3], &[s0, s1, s0]).is_ok() {
        println!("FAIL: non-contiguous slot ids were accepted");
        errs += 1;
    }
    if engine.forward_batch(&[1, 2], &[s0]).is_ok() {
        println!("FAIL: token/slot length mismatch was accepted");
        errs += 1;
    }
    if engine.forward_batch(&[], &[]).is_ok() {
        println!("FAIL: empty batch was accepted");
        errs += 1;
    }
    engine.free_sequence(s0);
    engine.free_sequence(s1);

    if ok && errs == 0 {
        println!("batchcheck: PASS ({checked} tensors, 3 error paths rejected)");
    } else {
        println!("batchcheck: FAIL");
        std::process::exit(1);
    }
}

fn diff(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let mut m = 0f32;
    let mut scale = 0f32;
    for (a, b) in got.iter().zip(want) {
        m = m.max((a - b).abs());
        scale = scale.max(b.abs());
    }
    (m, scale)
}

fn note(
    ok: &mut bool,
    checked: &mut usize,
    worst: &mut (f32, f32, String),
    name: &str,
    call: usize,
    slot: usize,
    m: f32,
    scale: f32,
) {
    let rel = m / scale.max(1e-6);
    *checked += 1;
    if rel > worst.0 {
        *worst = (rel, m, format!("{name} call {call} slot {slot}"));
    }
    if rel > 0.02 {
        *ok = false;
        println!(
            "FAIL {name} call {call} slot {slot}: max_abs {m:.3e} vs scale {scale:.3e} (rel {rel:.2e})"
        );
    }
}
