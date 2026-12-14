//! CUDA-graph replay against eager launches: the same prompt, the same
//! greedy decode, once with graphs off and once with them on, compared
//! bitwise step by step.  Covers single-stream decode (T=1, positions moving
//! every step), a two-stream batched decode (T=2) and an MTP-verify-shaped
//! call (one group of 3 rows).  A replayed graph keeps every host-side kernel
//! argument it was captured with, so a kernel that takes something per-step
//! by value (a position, a length) shows up here as a mismatch from the
//! third step on.
//!
//! Negative control: the eager run repeated with one decode token changed
//! must differ, so the comparison is not vacuous.
//!
//! It also checks the graph-cache counters (`Engine::graph_stats`): every run
//! makes the same calls, each counted once, and the graph count moves by
//! exactly what they say.
//!
//! ```text
//! ./target/release/graphcheck models/qwen4-35b-a3b [--prompt 300] [--steps 12]
//! ```

use std::path::Path;

use tenyak_engine::benchprompt::fold_into_vocab;
use tenyak_engine::Engine;
use tenyak_model::ModelConfig;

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
fn run(e: &mut Engine, prompt: &[u32], steps: usize, flip: bool) -> Vec<Vec<f32>> {
    let v = e.unpadded_vocab_size();
    let mut out = Vec::new();
    let a = e.new_sequence().unwrap();
    let b = e.new_sequence().unwrap();
    let la = e.forward(a, prompt).unwrap();
    let lb = e.forward(b, &prompt[..prompt.len() / 2]).unwrap();
    let mut ta = argmax(&la[la.len() - v..]);
    let mut tb = argmax(&lb[lb.len() - v..]);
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
        let toks = [ta, (ta + 7) % v as u32, (ta + 13) % v as u32];
        let l = e.forward(a, &toks).unwrap();
        ta = argmax(&l[l.len() - v..]);
        out.push(l);
    }
    e.free_sequence(a);
    e.free_sequence(b);
    out
}

fn first_diff(x: &[Vec<f32>], y: &[Vec<f32>]) -> Option<(usize, usize)> {
    for (i, (p, q)) in x.iter().zip(y).enumerate() {
        let n = p.iter().zip(q).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        if n > 0 || p.len() != q.len() {
            return Some((i, n));
        }
    }
    None
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let model = Path::new(&args[1]);
    let plen = arg(&args, "--prompt", 300);
    let steps = arg(&args, "--steps", 12);
    // the synthetic prompt is Qwen4-sized; fold it into this checkpoint's
    // vocabulary (ids inside it come back unchanged)
    let vocab = ModelConfig::from_dir(model).expect("config").common.unpadded_vocab_size;
    let prompt: Vec<u32> = (0..plen).map(|i| fold_into_vocab(((i * 7919 + 13) % 150000) as u32, vocab)).collect();
    let mut e = Engine::new(model, plen.max(64), 2, plen + 4 * steps + 16, 4).expect("engine");

    // the counters are never reset, so each window is read as a delta
    let s0 = e.graph_stats();
    e.set_graph_max_t(0);
    let eager = run(&mut e, &prompt, steps, false);
    let s1 = e.graph_stats();
    let eager2 = run(&mut e, &prompt, steps, false);
    let flipped = run(&mut e, &prompt, steps, true);
    e.set_graph_max_t(64);
    let s2 = e.graph_stats();
    let held_before = e.graph_count();
    let graphed = run(&mut e, &prompt, steps, false);
    let s3 = e.graph_stats();
    let ngraphs = e.graph_count();
    let graphed2 = run(&mut e, &prompt, steps, false);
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
    let ok = det.is_none() && g1.is_none() && g2.is_none() && neg.map(|(i, _)| i == 4).unwrap_or(false) && ngraphs >= 3 && counts_ok;
    println!("graphcheck: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
