//! Causality: row `i` of a forward may only depend on tokens `0..=i`.  Slot A
//! prefills the first `--n1` tokens, slot B the first `--n2` (> n1) in one
//! call each; every capture's first `n1` rows are compared.  Different `T`
//! picks different GEMM tilings, so small rounding differences are expected;
//! a leak shows up as a jump in the relative difference at the stage that
//! reads future rows.  A non-finite value in a compared capture or in the logits
//! exits 1; in the KV slot state (`qsa.*.keys`, `qsa.*.values`) it is only a note.
//!
//! ```text
//! causalcheck <model> --ids FILE [--n1 1024] [--n2 2048] [--all]
//! ```

use std::path::Path;

use tenyak_cuda::testutil::diff;
use tenyak_engine::checkkit;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    let model = Path::new(&args[1]);
    let ids: Vec<u32> = std::fs::read_to_string(arg(&args, "--ids").expect("--ids"))
        .expect("ids")
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let n1: usize = arg(&args, "--n1").map(|v| v.parse().unwrap()).unwrap_or(1024);
    let n2: usize = arg(&args, "--n2").map(|v| v.parse().unwrap()).unwrap_or(2048);
    let all = args.iter().any(|a| a == "--all");
    let mut e = checkkit::build(checkkit::options(model, n2, 2, n2 + 1, n2)).expect("engine");
    let v = e.unpadded_vocab_size();
    let a = e.new_sequence().unwrap();
    let b = e.new_sequence().unwrap();
    e.set_capture(true);
    let la = e.forward(a, &ids[..n1]).unwrap();
    let (ca, _) = e.take_captures();
    let lb = e.forward(b, &ids[..n2]).unwrap();
    let (cb, _) = e.take_captures();
    let mut non_finite = 0usize;
    for (n, x) in &ca {
        let Some((_, y)) = cb.iter().find(|(m, _)| m == n) else { continue };
        if x.len() % n1 != 0 || y.len() % n2 != 0 || x.len() / n1 != y.len() / n2 {
            continue;
        }
        let w = x.len() / n1;
        let y = &y[..n1 * w];
        let bad = diff(x, y).non_finite;
        if bad > 0 {
            // sized by committed rows, not by `t`: rows past the sequence can be unwritten memory
            if n.starts_with("qsa.") && (n.ends_with(".keys") || n.ends_with(".values")) {
                println!("note {n}: {bad} non-finite values in slot state (rows past the sequence may be unwritten)");
            } else {
                println!("FAIL {n}: {bad} non-finite values");
                non_finite += bad;
            }
            continue;
        }
        let (mut num, mut den, mut worst, mut wrow) = (0f64, 0f64, 0f64, 0usize);
        for r in 0..n1 {
            let (mut rn, mut rd) = (0f64, 0f64);
            for k in 0..w {
                let d = (x[r * w + k] - y[r * w + k]) as f64;
                rn += d * d;
                rd += (x[r * w + k] as f64).powi(2);
            }
            num += rn;
            den += rd;
            let rel = (rn / rd.max(1e-30)).sqrt();
            if rel > worst {
                worst = rel;
                wrow = r;
            }
        }
        let rel = (num / den.max(1e-30)).sqrt();
        if all || rel > 2e-2 || worst > 0.1 {
            println!("{n:<36} rel {rel:.3e}  worst row {wrow} {worst:.3e}");
        }
    }
    let (mut agree, mut dl) = (0, 0f64);
    for r in 0..n1 {
        let x = &la[r * v..(r + 1) * v];
        let y = &lb[r * v..(r + 1) * v];
        let am = |z: &[f32]| z.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &q)| if q > m.1 { (i, q) } else { m }).0;
        agree += (am(x) == am(y)) as usize;
        let d = diff(x, y);
        non_finite += d.non_finite;
        dl += d.max_abs as f64;
    }
    println!("logits rows 0..{n1}: argmax agree {agree}/{n1}, mean max|dlogit| {:.3}", dl / n1 as f64);
    if non_finite > 0 {
        println!("FAIL: {non_finite} non-finite values");
        std::process::exit(1);
    }
}
