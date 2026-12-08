//! #33: how often does a tie at the threshold decide the indexer's selection?
//!
//! The current tie-break in `k_qsa_select` is traversal-order, not lowest-index,
//! so a slab-streaming merge that used lowest-index would pick a different set.
//! This counts how often ties actually reach the k boundary.
//!
//! ```text
//! TENYAK_QSA_TIE_COUNT=1 tools/gpu ./target/release/tiecount <model> [--len 65536] [--chunk 16384]
//! ```
use std::path::Path;
use tenyak_cuda::kernels;
use tenyak_engine::Engine;

fn arg(a: &[String], n: &str, d: usize) -> usize {
    a.iter().position(|x| x == n).and_then(|i| a.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(d)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let model = Path::new(a.get(1).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b"));
    let len = arg(&a, "--len", 65536);
    let chunk = arg(&a, "--chunk", 16384);
    let mut e = Engine::new(model, chunk, 1, len + 8, chunk).expect("engine");
    let slot = e.new_sequence().unwrap();
    let ids: Vec<u32> = std::fs::read_to_string("refdata/prompts/prompt-16k.txt")
        .unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect();
    let mut pos = 0usize;
    while pos < len {
        let n = chunk.min(len - pos);
        let c: Vec<u32> = (0..n).map(|i| ids[(pos + i) % ids.len()]).collect();
        e.forward(slot, &c).expect("forward");
        pos += n;
    }
    let mut st = [0u64; 4];
    kernels::qsa_tie_stats(&mut st).expect("tie stats");
    // [queries, queries where n_eq > need, sum n_eq, sum need]
    let (q, tk, neq, need) = (st[0], st[1], st[2], st[3]);
    println!("queries                     {q}");
    println!("rows where n_eq > need      {tk}  ({:.6}%)", 100.0 * tk as f64 / q.max(1) as f64);
    println!("mean n_eq (groups at v)     {:.4}", neq as f64 / q.max(1) as f64);
    println!("mean need (ties taken)      {:.4}", need as f64 / q.max(1) as f64);
    if tk == 0 {
        println!("\nNo query has a tie at the threshold, so the tie-break never decides a");
        println!("selection and a lowest-index merge would be bit-identical.");
    } else {
        let pct = 100.0 * tk as f64 / q.max(1) as f64;
        println!(
            "\n{pct:.4}% of queries have a tie at the k boundary, so the tie-break DOES\ndecide a selection for them: a slab merge must reproduce the current\ntraversal order, or the output changes."
        );
    }
}
