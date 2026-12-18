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
//!   ./target/release/batchcheck tools/oracle/tiny-inkling2 --lens 5,1,7,3 --control --isolation
//!
//! `--lens a,b,c,d` sets the four prefill lengths (default `5,1,9,3`).  `--isolation` adds a phase
//! that runs the 18-row batch (`5,1,9,3`) and its four decode steps again with each slot's tokens
//! changed in turn, and requires every other slot's captures and carried state to stay
//! bit-identical.
//!
//! Tiny Inkling's gate row keeps the batched prefill inside the 16-row window (`--lens 5,1,7,3`)
//! because across it the NVFP4 experts turn the two attention families' bf16-level differences
//! into whole FP4 steps (docs/DEVELOPING.md, the `batchcheck` paragraph; #190).
//!
//! `TENYAK_CHECK=max-layers=n` stops the forward after `n` layers; the per-layer
//! captures still work then, which is how the QSA layer can be skipped while its
//! kernel is being fixed.  Logits are only compared when the model ran to the end.

use std::collections::HashMap;
use std::path::Path;

use tenyak_engine::checkkit;
use tenyak_engine::{Engine, ROW_INVARIANT_MAX_T};

const SLOTS: usize = 4;
const STEPS: usize = 4;
/// The isolation phase's batched prefill: above the 16-row window, whatever `--lens` says.
const ISOLATION_LENS: [usize; SLOTS] = [5, 1, 9, 3];
const _: () = assert!(
    ISOLATION_LENS[0] + ISOLATION_LENS[1] + ISOLATION_LENS[2] + ISOLATION_LENS[3] > ROW_INVARIANT_MAX_T
);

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

fn usage() -> ! {
    eprintln!("usage: batchcheck <model-dir> [--lens a,b,c,d] [--control] [--isolation]");
    std::process::exit(2);
}

/// Exactly `SLOTS` comma-separated lengths, each at least 1.
fn parse_lens(v: &str) -> Option<[usize; SLOTS]> {
    let n = v.split(',').map(|x| x.parse().ok()).collect::<Option<Vec<usize>>>()?;
    let n: [usize; SLOTS] = n.try_into().ok()?;
    n.iter().all(|&x| x >= 1).then_some(n)
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 2 || args[1].starts_with("--") {
        usage();
    }
    let model_dir = Path::new(&args[1]);
    // prefill lengths: all different, one of them a single token
    let mut lens = [5usize, 1, 9, 3];
    let (mut control, mut isolate) = (false, false);
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--control" => control = true,
            "--isolation" => isolate = true,
            "--lens" => {
                i += 1;
                lens = args.get(i).and_then(|v| parse_lens(v)).unwrap_or_else(|| usage());
            }
            _ => usage(),
        }
        i += 1;
    }
    let max_tokens = lens.iter().sum::<usize>().max(ISOLATION_LENS.iter().sum()).max(SLOTS);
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

    // ---- where each slot's batched prefill first leaves its sequential one (diagnostic only) ----
    for slot in 0..SLOTS {
        first_difference(&batched[0], &sequential[slot][0], slot);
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
            if over_bound(rel_err(m, scale)) {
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

    if isolate {
        ok &= isolation(&mut engine, vocab, eos);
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
    let mut nan = false;
    for (a, b) in got.iter().zip(want) {
        let d = (a - b).abs();
        nan |= d.is_nan();
        m = m.max(d);
        scale = scale.max(b.abs());
    }
    (if nan { f32::NAN } else { m }, scale)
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
    let rel = rel_err(m, scale);
    *checked += 1;
    if worse_than(worst.0, rel) {
        *worst = (rel, m, format!("{name} call {call} slot {slot}"));
    }
    if over_bound(rel) {
        *ok = false;
        println!(
            "FAIL {name} call {call} slot {slot}: max_abs {m:.3e} vs scale {scale:.3e} (rel {rel:.2e})"
        );
    }
}

/// Any element whose bits differ, or either side is NaN (a NaN is always a failure).
/// `diff` cannot say for -0.0 against 0.0: it reads 0.
fn bits_differ(a: &[f32], b: &[f32]) -> bool {
    a.len() != b.len()
        || a.iter()
            .zip(b)
            .any(|(x, y)| x.is_nan() || y.is_nan() || x.to_bits() != y.to_bits())
}

/// Relative error for `diff`'s output; a NaN difference (either side) or `inf / inf` is NaN.
fn rel_err(m: f32, scale: f32) -> f32 {
    m / scale.max(1e-6)
}

/// The 2 % bound: a NaN relative error fails, and so does anything above 2 %.
fn over_bound(rel: f32) -> bool {
    rel.is_nan() || rel > 0.02
}

/// Whether `rel` replaces `worst`; a NaN worst sticks against later finite values.
fn worse_than(worst: f32, rel: f32) -> bool {
    (!worst.is_nan() && rel.is_nan()) || rel > worst
}

/// Print, for the prefill call, the first float capture (in forward order) of `slot` that differs
/// at all and the first one over the 2 % bound.  Never changes the verdict.
fn first_difference(call: &Call, seq: &Call, slot: usize) {
    let total: usize = call.groups.iter().map(|g| g.1).sum();
    let (start, len) = call.groups[slot];
    let bm = call.map();
    let (mut first, mut over) = (None, None);
    for (name, want) in &seq.caps {
        let Some(got) = bm.get(name.as_str()) else { continue }; // already a FAIL line
        let g = if is_state(name) {
            if slot != 0 {
                continue;
            }
            got.as_slice()
        } else {
            let per = got.len() / total;
            &got[start * per..(start + len) * per]
        };
        if !bits_differ(g, want) {
            continue;
        }
        let (m, scale) = diff(g, want);
        let rel = rel_err(m, scale); // as `note`
        if first.is_none() {
            first = Some(format!("{name} (max_abs {m:.3e}, rel {rel:.2e})"));
        }
        if over.is_none() && over_bound(rel) {
            over = Some(format!("{name} (rel {rel:.2e})"));
        }
    }
    match first {
        None => println!("call 0 slot {slot}: every capture bit-identical"),
        Some(f) => println!(
            "call 0 slot {slot}: first difference at {f}; first over 2 % at {}",
            over.as_deref().unwrap_or("none")
        ),
    }
}

/// One isolation run: four new sequences, the batched prefill at `ISOLATION_LENS`, then the
/// `STEPS` batched decode calls of run 1.  `changed` replaces every prefill token of one slot; the
/// decode tokens are the same in every run.
fn isolation_run(engine: &mut Engine, changed: Option<usize>, vocab: usize, eos: u64) -> Vec<Call> {
    for _ in 0..SLOTS {
        engine.new_sequence().expect("slot");
    }
    let (mut toks, mut ids, mut groups) = (Vec::new(), Vec::new(), Vec::new());
    for (i, &n) in ISOLATION_LENS.iter().enumerate() {
        groups.push((toks.len(), n));
        for s in 0..n {
            let t = token(i, s, vocab, eos);
            toks.push(if changed == Some(i) { (t + 1) % (vocab as u32 - 1) } else { t });
            ids.push(i);
        }
    }
    let out = engine.forward_batch(&toks, &ids).expect("isolation prefill");
    let mut calls = vec![Call::take(engine, groups, out)];
    let slots: Vec<usize> = (0..SLOTS).collect();
    for step in 0..STEPS {
        let t: Vec<u32> = (0..SLOTS).map(|i| token(i, 100 + step, vocab, eos)).collect();
        let out = engine.forward_batch(&t, &slots).expect("isolation decode");
        calls.push(Call::take(engine, (0..SLOTS).map(|i| (i, 1)).collect(), out));
    }
    for s in 0..SLOTS {
        engine.free_sequence(s);
    }
    calls
}

/// `slot`'s rows of a capture with `total` rows; None when it is not row-divisible.
fn rows_of<T>(v: &[T], (start, len): (usize, usize), total: usize) -> Option<&[T]> {
    let per = v.len() / total;
    (per * total == v.len()).then(|| &v[start * per..(start + len) * per])
}

/// Slot separation, bit for bit: the same calls with one slot's prefill tokens changed must leave
/// every other slot's captures and logits unchanged, through the decode steps that read the state.
fn isolation(engine: &mut Engine, vocab: usize, eos: u64) -> bool {
    let mut ok = true;
    let a = isolation_run(engine, None, vocab, eos);
    for p in 0..SLOTS {
        let b = isolation_run(engine, Some(p), vocab, eos);
        let (mut same, mut moved) = (0usize, 0usize);
        for (c, (ca, cb)) in a.iter().zip(&b).enumerate() {
            let total: usize = ca.groups.iter().map(|g| g.1).sum();
            let (bf, bi) = (cb.map(), cb.map_i());
            if ca.caps.len() != cb.caps.len() || ca.caps_i.len() != cb.caps_i.len() || ca.logits.len() != cb.logits.len() {
                println!("FAIL isolation call {c} (slot {p} changed): the two runs captured different tensors");
                ok = false;
                continue;
            }
            for s in 0..SLOTS {
                // (capture, None = bit-identical, Some(why) = not)
                let mut found: Vec<(&str, Option<String>)> = Vec::new();
                let float = |x: Option<&[f32]>, y: Option<&[f32]>| match (x, y) {
                    (Some(x), Some(y)) if x.len() == y.len() => {
                        bits_differ(x, y).then(|| format!("max_abs {:.3e}", diff(x, y).0))
                    }
                    _ => Some("missing or length mismatch".to_string()),
                };
                for (name, x) in &ca.caps {
                    let y = bf.get(name.as_str()).map(|y| y.as_slice());
                    if is_state(name) {
                        // slot 0's state only; the changed slot's own state is not evidence
                        if s == 0 && p != 0 {
                            found.push((name, float(Some(x), y)));
                        }
                        continue;
                    }
                    let at = ca.groups[s];
                    found.push((name, float(rows_of(x, at, total), y.and_then(|y| rows_of(y, at, total)))));
                }
                for (name, x) in &ca.caps_i {
                    let x = rows_of(x, ca.groups[s], total);
                    let y = bi.get(name.as_str()).and_then(|y| rows_of(y, ca.groups[s], total));
                    found.push((name, match (x, y) {
                        (Some(x), Some(y)) if x.len() == y.len() => {
                            let n = x.iter().zip(y).filter(|(x, y)| x != y).count();
                            (n > 0).then(|| format!("{n} of {} int entries differ", x.len()))
                        }
                        _ => Some("missing or length mismatch".to_string()),
                    }));
                }
                if !ca.logits.is_empty() {
                    let at = s * vocab..(s + 1) * vocab;
                    found.push(("logits", float(ca.logits.get(at.clone()), cb.logits.get(at))));
                }
                for (name, why) in found {
                    match why {
                        _ if s == p => moved += (c == 0 && why.is_some()) as usize,
                        None => same += 1,
                        Some(why) => {
                            println!("FAIL isolation {name} call {c} slot {s} (slot {p} changed): {why}");
                            ok = false;
                        }
                    }
                }
            }
        }
        let detected = same > 0 && moved > 0;
        println!(
            "isolation: slot {p} changed: the other slots bit-identical ({same} tensors over {} calls); \
             slot {p} differs in {moved} tensors -> {}",
            a.len(),
            if detected { "detected" } else { "NOT DETECTED" }
        );
        ok &= detected;
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exceeds(got: &[f32], want: &[f32]) -> bool {
        let (m, scale) = diff(got, want);
        over_bound(rel_err(m, scale))
    }

    #[test]
    fn nan_and_infinite_differences_fail_the_bound() {
        assert!(exceeds(&[f32::NAN], &[0.0]), "pure NaN");
        assert!(exceeds(&[f32::NAN], &[f32::NAN]), "NaN on both sides");
        assert!(exceeds(&[f32::NAN, 10.0], &[0.0, 1.0]), "NaN plus over 2 %");
        assert!(exceeds(&[1.0], &[f32::INFINITY]), "finite against infinity");
        assert!(exceeds(&[f32::INFINITY], &[1.0]), "infinity against finite");
        assert!(!exceeds(&[1.0, 2.0], &[1.0, 2.0]), "clean tensor");
        assert!(bits_differ(&[f32::NAN], &[f32::NAN]), "NaN always differs");
    }

    #[test]
    fn nan_worst_sticks() {
        assert!(worse_than(0.0, f32::NAN));
        assert!(!worse_than(f32::NAN, 0.5));
        assert!(!worse_than(f32::NAN, f32::NAN));
        assert!(!worse_than(0.02, 0.02));
        assert!(worse_than(0.01, 0.03));
    }
}
