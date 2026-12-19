//! CUDA-graph replay against eager launches: the same prompt, the same
//! greedy decode, once with graphs off and once with them on, compared
//! bitwise step by step.  Covers single-stream decode (T=1, positions moving
//! every step), a two-stream batched decode (T=2) and an MTP-verify-shaped
//! call (one group of 3 rows).  A replayed graph keeps every host-side kernel
//! argument it was captured with, so a kernel that takes something per-step
//! by value (a position, a length) shows up here as a mismatch from the
//! third step on.
//!
//! The permutation proof feeds different group-length compositions through one
//! captured graph for every same-key case (four slots, all rows requested so
//! `nrows` stays fixed, plus a last-row-per-group trace through `forward_batch`
//! that changes `row_idx`): every logits value must be bit-identical to eager,
//! and the graph counters must show miss, capture, hit, hit for `A,A,B,C`.
//! The boundary traces pin the two key dimensions derived from groups: Qwen4
//! splits at 16->17 rows in a group and at four->two groups, while Inkling2
//! reuses one key across both.
//!
//! Negative control: the eager run repeated with one decode token changed
//! must differ, so the comparison is not vacuous.
//!
//! The coded-gating arm (#115), first: while the coded copy of the decode weights is being
//! packed (Qwen4, `TENYAK_CODED` on, real checkpoints) no pass is captured, although the
//! graph key has been seen before; once it is packed the next pass is.  It prints `n/a` for
//! a model or mode with no asynchronous pack and fails `VACUOUS` when the pack ends before a
//! repeated key was observed.
//!
//! It also checks the graph-cache counters (`Engine::graph_stats`): every run
//! makes the same calls, each counted once, and the graph count moves by
//! exactly what they say.
//!
//! ```text
//! ./target/release/graphcheck models/qwen4-35b-a3b [--prompt 300] [--steps 12]
//! ```

use std::path::Path;

use tenyak_engine::checkkit;
use tenyak_engine::benchprompt::fold_into_vocab;
use tenyak_engine::coded::{coded_mode, CodedMode, CodedPhase};
use tenyak_engine::{benchstate, Engine, GraphStats};
use tenyak_engine::checkkit::driver::{self, GraphExpectation as Expect};

fn arg(args: &[String], name: &str, d: usize) -> usize {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(d)
}

fn argmax(v: &[f32]) -> u32 {
    let mut b = (0usize, f32::NEG_INFINITY);
    for (i, x) in v.iter().enumerate() {
        if *x > b.1 {
            b = (i, *x);
        }
    }
    b.0 as u32
}

/// Prompt, then `steps` single-token steps on slot A, then `steps` batched
/// steps on A and B, then `steps` 3-row steps on A.  Returns every logits
/// vector in order.  `flip`: replace the token of single step 2.
fn run(e: &mut Engine, prompt: &[u32], steps: usize, flip: bool, slots_only: bool) -> Vec<Vec<f32>> {
    let v = e.unpadded_vocab_size();
    let mut out = Vec::new();
    let a = e.new_sequence().unwrap();
    let b = e.new_sequence().unwrap();
    let c = slots_only.then(|| e.new_sequence().unwrap());
    let la = e.forward(a, prompt).unwrap();
    let lb = e.forward(b, &prompt[..prompt.len() / 2]).unwrap();
    let lc = c.map(|c| e.forward(c, &prompt[..prompt.len() / 2]).unwrap());
    let mut ta = argmax(&la[la.len() - v..]);
    let mut tb = argmax(&lb[lb.len() - v..]);
    let mut tc = lc.as_ref().map(|l| argmax(&l[l.len() - v..]));
    out.push(la);
    out.push(lb);
    for i in 0..steps {
        let tok = if flip && i == 2 { (ta + 1) % v as u32 } else { ta };
        let l = e.forward(a, &[tok]).unwrap();
        ta = argmax(&l);
        out.push(l);
    }
    for _ in 0..steps {
        let l = e.forward_batch(&[ta, tb], &[a, b]).unwrap();
        ta = argmax(&l[..v]);
        tb = argmax(&l[v..]);
        out.push(l);
    }
    for _ in 0..steps {
        if let (Some(c), Some(tc0)) = (c, tc) {
            // NemoChonk's decode path takes one row per slot: a 3-row decode
            // batch uses three slots, not three rows of one slot.
            let l = e.forward_batch(&[ta, tb, tc0], &[a, b, c]).unwrap();
            ta = argmax(&l[..v]);
            tb = argmax(&l[v..2 * v]);
            tc = Some(argmax(&l[2 * v..]));
            out.push(l);
        } else {
            let toks = [ta, (ta + 7) % v as u32, (ta + 13) % v as u32];
            let l = e.forward(a, &toks).unwrap();
            ta = argmax(&l[l.len() - v..]);
            out.push(l);
        }
    }
    if let Some(l) = lc {
        out.push(l);
    }
    e.free_sequence(a);
    e.free_sequence(b);
    if let Some(c) = c {
        e.free_sequence(c);
    }
    out
}

fn first_diff(x: &[Vec<f32>], y: &[Vec<f32>]) -> Option<(usize, usize)> {
    if x.len() != y.len() {
        return Some((x.len().min(y.len()), usize::MAX));
    }
    for (i, (p, q)) in x.iter().zip(y).enumerate() {
        if p.len() != q.len() {
            return Some((i, usize::MAX));
        }
        let n = p.iter().zip(q).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        if n > 0 {
            return Some((i, n));
        }
    }
    None
}

// ------------------------------------------------------------ coded gating

/// Single-token decode calls the arm makes at most while the pack is in flight.
const ARM_MAX: usize = 256;

/// One forward and its graph-counter delta; no capture and no replay may happen.
fn uncaptured(e: &mut Engine, slot: usize, tokens: &[u32], call: &str) -> Result<GraphStats, String> {
    let before = e.graph_stats();
    e.forward(slot, tokens).map_err(|err| format!("{call}: {err}"))?;
    let d = e.graph_stats().since(&before);
    if d.captures != 0 || d.hits != 0 || d.capture_failures != 0 {
        return Err(format!("{call}: captured while the coded copy is unsettled: {d}"));
    }
    Ok(d)
}

fn coded_gating_arm(e: &mut Engine, slot: usize, prompt: &[u32]) -> Result<String, String> {
    // call 1: the prefill; its advance() starts the pack
    uncaptured(e, slot, &prompt[..32.min(prompt.len())], "call 1 (prefill)")?;
    let mut calls = 0;
    // a T=1 key is new on the first call: only from the second on could it be captured
    let mut repeated = false;
    while calls < ARM_MAX && e.coded_phase() == CodedPhase::Packing {
        calls += 1;
        let d = uncaptured(e, slot, &[prompt[0]], &format!("decode call {calls}"))?;
        repeated |= calls >= 2 && d.misses_eager == 1;
    }
    if !repeated {
        return Err(format!("VACUOUS (pack finished in {calls} calls)"));
    }
    e.wait_coded()?;
    let phase = e.coded_phase();
    if phase != CodedPhase::Ready {
        return Err(format!("phase {phase:?} after wait_coded, expected Ready"));
    }
    let before = e.graph_stats();
    e.forward(slot, &[prompt[0]]).map_err(|err| format!("call after the pack: {err}"))?;
    let d = e.graph_stats().since(&before);
    if d.captures != 1 {
        return Err(format!("call after the pack was not captured: {d}"));
    }
    Ok(format!("{calls} decode calls while packing, none captured; captured once packed"))
}

/// Runs before the warm forward, while the coded copy is still pending; `set_graph_max_t(0)`
/// later drops the graph it captured.
fn coded_gating(e: &mut Engine, prompt: &[u32]) -> bool {
    let phase = e.coded_phase();
    let na = match (phase, coded_mode()) {
        (CodedPhase::Absent, _) => Some("no coded copy for this model"),
        (_, CodedMode::Force | CodedMode::ZeroTrailer) => Some("the test mode packs synchronously"),
        (CodedPhase::Off, _) => Some("coding is off"),
        _ => None,
    };
    if let Some(why) = na {
        println!("coded gating: n/a ({why})");
        return true;
    }
    let result = (|| -> Result<String, String> {
        if phase != CodedPhase::Pending {
            return Err(format!("phase {phase:?} before the first forward, expected Pending"));
        }
        // residency first, while no forward has run: the pack then starts after call 1
        benchstate::wait_resident(e)?;
        let slot = e.new_sequence()?;
        let r = coded_gating_arm(e, slot, prompt);
        e.free_sequence(slot);
        r
    })();
    match result {
        Ok(detail) => {
            println!("coded gating: PASS ({detail})");
            true
        }
        Err(why) => {
            println!("coded gating: FAIL ({why})");
            false
        }
    }
}

// ------------------------------------------------------------ permutation proof

const SLOTS: usize = 4;

#[derive(Clone)]
struct Call {
    tokens: Vec<u32>,
    slots: Vec<usize>,
    /// Rows requested by `forward_rows_with_images` (empty for `forward_batch`).
    rows: Vec<usize>,
    /// Number of logits rows the call returns.
    out_rows: usize,
}

#[derive(Clone)]
struct Trace {
    name: &'static str,
    calls: Vec<Call>,
    use_batch: bool,
    expected: Vec<Expect>,
    boundary: bool,
}

struct ArmOutput {
    calls: Vec<Vec<f32>>,
    probes: Vec<Vec<f32>>,
    stats_errs: Vec<String>,
}

/// Deterministic, distinct in-vocab tokens: `case` and `call` shift the block,
/// and the row within the call (which fixes slot and position in that slot)
/// takes consecutive ids, so one call never repeats a token while every arm of
/// a trace sees the same inputs.
fn token_id(case: usize, call: usize, row: usize, vocab: usize) -> u32 {
    let span = (vocab - 8) as u32;
    let base = ((case as u32).wrapping_mul(997) + (call as u32).wrapping_mul(101)) % span;
    8 + (base + row as u32) % span
}

fn build_trace(
    name: &'static str,
    case: usize,
    groups_per_call: &[&[usize]],
    use_batch: bool,
    expected: Vec<Expect>,
    boundary: bool,
    vocab: usize,
) -> Trace {
    let mut calls = Vec::new();
    for (ci, groups) in groups_per_call.iter().enumerate() {
        assert!(groups.len() <= SLOTS, "{name}: more groups than slots");
        let t: usize = groups.iter().sum();
        let mut tokens = Vec::with_capacity(t);
        let mut slots = Vec::with_capacity(t);
        let mut row = 0usize;
        for (slot, &len) in groups.iter().enumerate() {
            for _ in 0..len {
                tokens.push(token_id(case, ci, row, vocab));
                slots.push(slot);
                row += 1;
            }
        }
        let rows: Vec<usize> = (0..t).collect();
        let out_rows = if use_batch { groups.len() } else { t };
        calls.push(Call { tokens, slots, rows, out_rows });
    }
    Trace { name, calls, use_batch, expected, boundary }
}

fn probe_tokens(case: usize, vocab: usize) -> Vec<u32> {
    (0..SLOTS).map(|s| token_id(case + 17, 0, s * 3 + 1, vocab)).collect()
}

fn check_out(label: &str, got: &[f32], want: &[f32], expected_len: usize) -> Result<(), String> {
    if want.is_empty() || want.len() != expected_len {
        return Err(format!(
            "{label}: eager output has {} values, expected {expected_len} (nonempty)",
            want.len()
        ));
    }
    if got.len() != want.len() {
        return Err(format!("{label}: graph output has {} values, eager has {}", got.len(), want.len()));
    }
    if let Some(i) = want.iter().position(|x| !x.is_finite()) {
        return Err(format!("{label}: eager value {i} is not finite ({})", want[i]));
    }
    if let Some(i) = got.iter().position(|x| !x.is_finite()) {
        return Err(format!("{label}: graph value {i} is not finite ({})", got[i]));
    }
    for (i, (a, b)) in want.iter().zip(got).enumerate() {
        if a.to_bits() != b.to_bits() {
            return Err(format!(
                "{label}: value {i} differs: eager {:e} (0x{:08x}) vs graph {:e} (0x{:08x})",
                a,
                a.to_bits(),
                b,
                b.to_bits()
            ));
        }
    }
    Ok(())
}

fn check_call_stats(
    trace: &str,
    ci: usize,
    d: GraphStats,
    held_before: usize,
    held_after: usize,
    expect: Expect,
    boundary: bool,
) -> Result<(), String> {
    let kind_ok = match expect {
        Expect::Miss => d.hits == 0 && d.captures == 0 && d.misses_eager == 1,
        Expect::Capture => d.hits == 0 && d.captures == 1 && d.misses_eager == 0,
        Expect::Hit => d.hits == 1 && d.captures == 0 && d.misses_eager == 0,
    };
    let clean = d.steps() == 1
        && d.capture_failures == 0
        && d.flushes == 0
        && d.evicted_entries == 0
        && d.invalidated_entries == 0
        && d.eager_steps_ungraphable == 0;
    let want_held = held_before + usize::from(expect == Expect::Capture);
    if kind_ok && clean && held_after == want_held && d.explains(held_before, held_after) {
        return Ok(());
    }
    let what = match (expect, d.hits, d.misses_eager) {
        (Expect::Hit, _, 1) if boundary => "unexpected boundary miss",
        (Expect::Miss, 1, _) if boundary => "unexpected boundary hit",
        (Expect::Hit, _, 1) => "unexpected graph-cache miss",
        (Expect::Miss, 1, _) => "unexpected graph-cache hit",
        _ => "unexpected graph-cache transition",
    };
    Err(format!(
        "{what}: {trace} call {ci}: expected {expect:?}, delta {d}, graphs {held_before}->{held_after}"
    ))
}

/// Run one arm of a trace in freshly reset slots, allocate/deallocate them in
/// fixed order, and (for the graphed arm) check each call's counter delta.
fn run_arm(
    e: &mut Engine,
    trace: &Trace,
    probes: &[u32],
    graph_max_t: usize,
    expected: Option<&[Expect]>,
) -> Result<ArmOutput, String> {
    e.set_graph_max_t(graph_max_t);
    let mut alloc = Vec::with_capacity(SLOTS);
    for _ in 0..SLOTS {
        match e.new_sequence() {
            Ok(slot) => alloc.push(slot),
            Err(err) => {
                for &s in &alloc {
                    e.free_sequence(s);
                }
                return Err(format!("{}: new_sequence: {err}", trace.name));
            }
        }
    }
    if alloc != (0..SLOTS).collect::<Vec<_>>() {
        for &s in &alloc {
            e.free_sequence(s);
        }
        return Err(format!("{}: fresh slots allocated as {alloc:?}, expected 0..4", trace.name));
    }
    let result = (|| -> Result<ArmOutput, String> {
        let mut call_outs = Vec::with_capacity(trace.calls.len());
        let mut stats_errs = Vec::new();
        for (ci, call) in trace.calls.iter().enumerate() {
            let before = e.graph_stats();
            let held_before = e.graph_count();
            let out = if trace.use_batch {
                e.forward_batch(&call.tokens, &call.slots)
            } else {
                e.forward_rows_with_images(&call.tokens, &call.slots, &call.rows, &[])
            }
            .map_err(|err| format!("{} call {ci}: {err}", trace.name))?;
            if graph_max_t > 0 {
                let delta = e.graph_stats().since(&before);
                let held_after = e.graph_count();
                if let Some(exp) = expected {
                    if let Err(err) = check_call_stats(
                        trace.name,
                        ci,
                        delta,
                        held_before,
                        held_after,
                        exp[ci],
                        trace.boundary,
                    ) {
                        stats_errs.push(err);
                    }
                }
            }
            call_outs.push(out);
        }
        // The next decode per slot exposes state a wrong replay left behind.
        let mut probe_outs = Vec::with_capacity(SLOTS);
        for (si, &slot) in alloc.iter().enumerate() {
            let out = e
                .forward(slot, &[probes[si]])
                .map_err(|err| format!("{} continuation slot {slot}: {err}", trace.name))?;
            probe_outs.push(out);
        }
        Ok(ArmOutput { calls: call_outs, probes: probe_outs, stats_errs })
    })();
    for &s in &alloc {
        e.free_sequence(s);
    }
    result
}

/// Peak tokens any slot accumulates across a trace (plus its continuation probe).
fn longest_slot(groups_per_call: &[&[usize]]) -> usize {
    let mut lens = [0usize; SLOTS];
    for groups in groups_per_call {
        for (slot, &len) in groups.iter().enumerate() {
            lens[slot] += len;
        }
    }
    lens.into_iter().max().unwrap_or(0) + 1
}

// Run with the tiny Inkling checkpoint and --drafter off so Runtime owns the
// only store reference before packing. A DSpark clone would mask this path.
fn drop_mid_pack(model: &Path, token: u32) {
    let mut engine = checkkit::build(checkkit::options(model, 16, 1, 64, 16)).expect("engine");
    let slot = engine.new_sequence().expect("drop-mid-pack slot");
    assert_eq!(std::sync::Arc::strong_count(engine.store()), 1, "store owners before packing");
    for _ in 0..16 {
        if engine.coded_phase() != CodedPhase::Pending {
            break;
        }
        engine.forward(slot, &[token]).expect("drop-mid-pack forward");
    }
    assert_eq!(engine.coded_phase(), CodedPhase::Packing);
    assert_eq!(std::sync::Arc::strong_count(engine.store()), 2, "store owners during packing");
    drop(engine);
    tenyak_cuda::legacy_sync().expect("drop-mid-pack device sync");
    println!("drop-mid-pack: PASS");
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    let model = Path::new(&args[1]);
    let plen = arg(&args, "--prompt", 300);
    let steps = arg(&args, "--steps", 12);
    // the synthetic prompt is Qwen4-sized; fold it into this checkpoint's
    // vocabulary (ids inside it come back unchanged)
    let cfg = driver::model_config(model);
    let graph = driver::require(&cfg, "graphcheck", |d| d.graph);
    let vocab = cfg.common.unpadded_vocab_size;
    if args.iter().any(|arg| arg == "--drop-mid-pack") {
        drop_mid_pack(model, fold_into_vocab(13, vocab));
        return;
    }
    let prompt: Vec<u32> = (0..plen).map(|i| fold_into_vocab(((i * 7919 + 13) % 150000) as u32, vocab)).collect();

    let slots_only = cfg.caps().decode_slots_only;
    // The permutation cases (T, A, B, C) and the two boundary shapes.  For a
    // slots-only decode path the shapes are active-slot counts (one row per
    // slot), not row counts of one slot.
    let cases: [(usize, &[usize], &[usize], &[usize]); 4] = if slots_only {
        [
            (4, &[1, 1, 1, 1], &[1, 1, 1, 1], &[1, 1, 1, 1]),
            (3, &[1, 1, 1], &[1, 1, 1], &[1, 1, 1]),
            (2, &[1, 1], &[1, 1], &[1, 1]),
            (1, &[1], &[1], &[1]),
        ]
    } else {
        [
            (16, &[1, 3, 8, 4], &[4, 4, 4, 4], &[8, 1, 4, 3]),
            (20, &[16, 2, 1, 1], &[5, 5, 5, 5], &[1, 16, 2, 1]),
            (32, &[17, 5, 6, 4], &[4, 6, 5, 17], &[20, 4, 4, 4]),
            (64, &[32, 16, 8, 8], &[8, 8, 16, 32], &[17, 17, 15, 15]),
        ]
    };
    let row_boundary_groups: [&[usize]; 5] = if slots_only {
        [&[1, 1, 1, 1], &[1, 1, 1, 1], &[1, 1, 1], &[1, 1, 1], &[1, 1, 1, 1]]
    } else {
        [
            &[16, 2, 1, 1],
            &[16, 2, 1, 1],
            &[17, 1, 1, 1],
            &[17, 1, 1, 1],
            &[1, 1, 1, 17],
        ]
    };
    let group_boundary_groups: [&[usize]; 4] = if slots_only {
        [&[1, 1, 1, 1], &[1, 1, 1, 1], &[1, 1], &[1, 1]]
    } else {
        [&[1, 3, 8, 4], &[1, 3, 8, 4], &[8, 8], &[8, 8]]
    };
    let long_boundary_groups: [&[usize]; 5] = if slots_only {
        [&[1, 1, 1, 1], &[1, 1, 1, 1], &[1, 1, 1], &[1, 1, 1], &[1, 1, 1, 1]]
    } else {
        [
            &[16, 16, 16, 16],
            &[16, 16, 16, 16],
            &[61, 1, 1, 1],
            &[61, 1, 1, 1],
            &[1, 1, 1, 61],
        ]
    };
    let mut longest = longest_slot(&[&[1, 3, 8, 4]]);
    for (_, a, b, c) in cases {
        let groups = [a, a, b, c];
        longest = longest.max(longest_slot(&groups));
    }
    for groups in [&row_boundary_groups[..], &group_boundary_groups[..], &long_boundary_groups[..]] {
        longest = longest.max(longest_slot(groups));
    }
    let max_tokens = plen.max(64);
    let max_len = (plen + 5 * steps + 16).max(longest + 16).max(32 + ARM_MAX + 16);
    let mut e = checkkit::build(checkkit::options(model, max_tokens, SLOTS, max_len, 64)).expect("engine");

    let coded_ok = coded_gating(&mut e, &prompt);

    // Warm once, free every slot and wait for the steady state before measuring.
    {
        let s = e.new_sequence().expect("warm slot");
        let warm: Vec<u32> = [8u32, 9].iter().map(|&x| fold_into_vocab(x, vocab)).collect();
        e.forward(s, &warm).expect("warm forward");
        e.free_sequence(s);
    }
    benchstate::steady_barrier(&mut e).expect("steady barrier");

    // the counters are never reset, so each window is read as a delta
    let s0 = e.graph_stats();
    e.set_graph_max_t(0);
    let eager = run(&mut e, &prompt, steps, false, slots_only);
    let s1 = e.graph_stats();
    let eager2 = run(&mut e, &prompt, steps, false, slots_only);
    let flipped = run(&mut e, &prompt, steps, true, slots_only);
    e.set_graph_max_t(64);
    let s2 = e.graph_stats();
    let held_before = e.graph_count();
    let graphed = run(&mut e, &prompt, steps, false, slots_only);
    let s3 = e.graph_stats();
    let ngraphs = e.graph_count();
    let graphed2 = run(&mut e, &prompt, steps, false, slots_only);
    let s4 = e.graph_stats();
    let ngraphs2 = e.graph_count();

    let det = first_diff(&eager, &eager2);
    let g1 = first_diff(&eager, &graphed);
    let g2 = first_diff(&eager, &graphed2);
    let neg = first_diff(&eager, &flipped);
    println!("calls per run {}; graphs held after run 1: {ngraphs}", eager.len());
    println!("eager vs eager:       {}", det.map(|(i, n)| format!("call {i}: {n} differ")).unwrap_or("identical".into()));
    println!("eager vs graphs (1):  {}", g1.map(|(i, n)| format!("call {i}: {n} differ")).unwrap_or("identical".into()));
    println!("eager vs graphs (2):  {}", g2.map(|(i, n)| format!("call {i}: {n} differ")).unwrap_or("identical".into()));
    println!("negative control:     {}", neg.map(|(i, n)| format!("call {i}: {n} differ -> detected")).unwrap_or("NOT DETECTED".into()));
    // the counters: every run makes the same calls, each counted once, and the graph count
    // moves by exactly what they say
    let (de, d1, d2) = (s1.since(&s0), s3.since(&s2), s4.since(&s3));
    let calls = eager.len() as u64;
    let counts_ok = de.steps() == calls
        && de.eager_steps_ungraphable == calls // graphs off: every pass ungraphable
        && d1.steps() == calls
        && d2.steps() == calls // the same calls are counted once each
        && d1.eager_steps_ungraphable == d2.eager_steps_ungraphable // the long prefills
        && d1.capture_failures == 0
        && d2.capture_failures == 0
        && d1.explains(held_before, ngraphs)
        && d2.explains(ngraphs, ngraphs2)
        && d2.misses_eager == 0 // once captured, steady state is fully graphed
        && d2.hits > 0;
    println!(
        "graph counters: eager {de}; graphed (1) {d1}; graphed (2) {d2}: {}",
        if counts_ok { "consistent" } else { "INCONSISTENT" }
    );
    let mut ok = coded_ok && det.is_none() && g1.is_none() && g2.is_none() && neg.map(|(i, _)| i == 4).unwrap_or(false) && ngraphs >= 3 && counts_ok;

    // ---- permutation replay + group-boundary proof -----------------------
    let mut traces: Vec<Trace> = Vec::new();
    for (case_idx, (_, a, b, c)) in cases.into_iter().enumerate() {
        for &use_batch in &[false, true] {
            let groups = [a, a, b, c];
            let name: &'static str = if slots_only {
                if use_batch {
                    ["slots=4 batch", "slots=3 batch", "slots=2 batch", "slots=1 batch"][case_idx]
                } else {
                    ["slots=4 rows", "slots=3 rows", "slots=2 rows", "slots=1 rows"][case_idx]
                }
            } else if use_batch {
                ["T=16 batch", "T=20 batch", "T=32 batch", "T=64 batch"][case_idx]
            } else {
                ["T=16 all rows", "T=20 all rows", "T=32 all rows", "T=64 all rows"][case_idx]
            };
            traces.push(build_trace(
                name,
                case_idx,
                &groups,
                use_batch,
                vec![Expect::Miss, Expect::Capture, Expect::Hit, Expect::Hit],
                false,
                vocab,
            ));
        }
    }
    traces.push(build_trace(
        "T=20 16->17 rows boundary",
        10,
        &row_boundary_groups,
        false,
        graph.row_boundary.to_vec(),
        true,
        vocab,
    ));
    traces.push(build_trace(
        "T=16 4->2 groups boundary",
        11,
        &group_boundary_groups,
        false,
        graph.group_boundary.to_vec(),
        true,
        vocab,
    ));
    traces.push(build_trace(
        "T=64 16->61 rows boundary",
        12,
        &long_boundary_groups,
        false,
        graph.long_boundary.to_vec(),
        true,
        vocab,
    ));

    let mut traces_ok = 0usize;
    let mut identical_calls = 0usize;
    let mut boundary_ok = true;
    for (ti, trace) in traces.iter().enumerate() {
        let probes = probe_tokens(ti, vocab);
        let eager = run_arm(&mut e, trace, &probes, 0, None);
        let graphed = run_arm(&mut e, trace, &probes, 64, Some(&trace.expected));
        match (eager, graphed) {
            (Ok(eager), Ok(graphed)) => {
                let mut trace_ok = true;
                for err in &eager.stats_errs {
                    println!("{err}");
                    trace_ok = false;
                }
                for err in &graphed.stats_errs {
                    println!("{err}");
                    trace_ok = false;
                }
                if eager.calls.len() != trace.calls.len() || graphed.calls.len() != trace.calls.len() {
                    println!("permutation {}: call count differs", trace.name);
                    trace_ok = false;
                }
                if eager.probes.len() != SLOTS || graphed.probes.len() != SLOTS {
                    println!("permutation {}: continuation count differs", trace.name);
                    trace_ok = false;
                }
                for (ci, ((eout, gout), call)) in eager
                    .calls
                    .iter()
                    .zip(&graphed.calls)
                    .zip(&trace.calls)
                    .enumerate()
                {
                    let label = format!("permutation {} call {ci}", trace.name);
                    match check_out(&label, gout, eout, call.out_rows * vocab) {
                        Ok(()) => identical_calls += 1,
                        Err(err) => {
                            println!("{err}");
                            trace_ok = false;
                        }
                    }
                }
                for (si, (eout, gout)) in eager.probes.iter().zip(&graphed.probes).enumerate() {
                    let label = format!("permutation {} continuation slot {si}", trace.name);
                    match check_out(&label, gout, eout, vocab) {
                        Ok(()) => identical_calls += 1,
                        Err(err) => {
                            println!("{err}");
                            trace_ok = false;
                        }
                    }
                }
                if trace_ok {
                    traces_ok += 1;
                } else {
                    ok = false;
                    if trace.boundary {
                        boundary_ok = false;
                    }
                }
            }
            (e_err, g_err) => {
                if let Err(err) = e_err {
                    println!("{err}");
                }
                if let Err(err) = g_err {
                    println!("{err}");
                }
                ok = false;
                if trace.boundary {
                    boundary_ok = false;
                }
            }
        }
    }
    println!("permutation replay: {traces_ok} traces, {identical_calls} calls bit-identical to eager");
    if boundary_ok {
        println!("group boundary ({}): {}", graph.name, graph.verdict);
    } else {
        ok = false;
    }
    println!("graphcheck: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
