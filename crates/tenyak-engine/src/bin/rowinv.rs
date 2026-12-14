//! Row-count invariance: is row `i` of a T-row forward bit-identical to the
//! `i`-th of T single-row forwards?  Speculative verify relies on it: when it
//! fails, a spec step can pick a different token than plain decoding at a
//! near-tie.  Two slots get the same prefix; slot A then takes the T tokens
//! one at a time, slot B in one call, and every per-row capture is compared.
//!
//! ```text
//! rowinv <model> --prompt IDS [--cont IDS] [--skip N] [--t 8]
//! ```
//! `--cont` supplies the T tokens (after skipping N of them); without it the
//! prompt's last T tokens are used.

use std::path::Path;

use tenyak_engine::Engine;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn ids(p: &str) -> Vec<u32> {
    std::fs::read_to_string(p).expect("ids").split_whitespace().map(|s| s.parse().unwrap()).collect()
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let model = Path::new(&args[1]);
    let t: usize = arg(&args, "--t").map(|v| v.parse().unwrap()).unwrap_or(8);
    let mut prefix = ids(&arg(&args, "--prompt").expect("--prompt"));
    let toks: Vec<u32> = match arg(&args, "--cont") {
        Some(c) => {
            let c = ids(&c);
            let skip: usize = arg(&args, "--skip").map(|v| v.parse().unwrap()).unwrap_or(0);
            prefix.extend_from_slice(&c[..skip]);
            c[skip..skip + t].to_vec()
        }
        None => prefix.split_off(prefix.len() - t),
    };
    let mut e = Engine::new(model, 8192, 2, prefix.len() + t + 16, t).expect("engine");
    let a = e.new_sequence().unwrap();
    let b = e.new_sequence().unwrap();
    for c in prefix.chunks(8192) {
        e.forward(a, c).unwrap();
        e.forward(b, c).unwrap();
    }
    e.set_capture(!args.iter().any(|a| a == "--nocap"));
    let mut single: Vec<Vec<(String, Vec<f32>)>> = Vec::new();
    let mut single_logits = Vec::new();
    for &tok in &toks {
        let l = e.forward(a, &[tok]).unwrap();
        single_logits.push(l[l.len() - e.unpadded_vocab_size()..].to_vec());
        single.push(e.take_captures().0);
    }
    let lb = e.forward(b, &toks).unwrap();
    let (multi, _) = e.take_captures();
    let v = e.unpadded_vocab_size();
    let mut shown = 0;
    let mut first: Option<String> = None;
    for (n, m) in &multi {
        let Some(k) = single[0].iter().position(|(n1, _)| n1 == n) else { continue };
        let w = single[0][k].1.len();
        if m.len() != w * t {
            continue;
        }
        for i in 0..t {
            let s = &single[i].get(k).filter(|(n1, _)| n1 == n).map(|x| &x.1);
            let Some(s) = s else { continue };
            let row = &m[i * w..(i + 1) * w];
            let d = row.iter().zip(s.iter()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            if d > 0 {
                if first.is_none() {
                    first = Some(format!("{n} row {i}: {d} of {w} differ"));
                }
                if shown < 20 {
                    println!("{n} row {i}: {d} of {w} differ");
                    shown += 1;
                }
                break;
            }
        }
    }
    for i in 0..t {
        let row = &lb[i * v..(i + 1) * v];
        let d = row.iter().zip(&single_logits[i]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        println!("logits row {i}: {d} of {v} differ");
    }
    println!("T={t}: first differing capture: {}", first.unwrap_or("none".into()));
}
