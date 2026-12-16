//! Run-to-run determinism: the same prompt through a fresh sequence `--runs`
//! times in one process, with captures on, and report the first captured
//! tensor (in forward order) that differs bitwise from run 0.  Every kernel on
//! the prefill path is meant to be deterministic, so any difference is a race
//! or an uninitialised read.  A difference in the logits, in a float capture
//! or in a router index all count as a bad run.
//!
//! `--control` adds one run with one prompt token changed, which must differ
//! from run 0 in its logits: the comparison is not vacuous.
//!
//! ```text
//! ./target/release/detcheck models/qwen4-35b-a3b [--t 301] [--runs 4] [--nocap] [--control]
//! ```

use std::path::Path;

use tenyak_engine::checkkit;
use tenyak_engine::benchprompt::fold_into_vocab;
use tenyak_model::ModelConfig;

fn arg(args: &[String], name: &str, d: usize) -> usize {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(d)
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    let model = Path::new(&args[1]);
    let t = arg(&args, "--t", 301);
    let runs = arg(&args, "--runs", 4);
    let cap = !args.iter().any(|a| a == "--nocap");
    // --dump FILE: write run 0's captures (name, len, f32 bits) for a
    // cross-process comparison with --cmp FILE
    let dump = args.iter().position(|a| a == "--dump").map(|i| args[i + 1].clone());
    let cmpf = args.iter().position(|a| a == "--cmp").map(|i| args[i + 1].clone());
    // the synthetic prompt is Qwen4-sized; fold it into this checkpoint's
    // vocabulary (ids inside it come back unchanged)
    let vocab = ModelConfig::from_dir(model).expect("config").common.unpadded_vocab_size;
    let toks: Vec<u32> = (0..t).map(|i| fold_into_vocab(((i * 7919 + 13) % 150000) as u32, vocab)).collect();
    let mut engine = checkkit::build(checkkit::options(model, t, 2, 512, t)).expect("engine");
    engine.set_capture(cap);
    let mut base: Option<(Vec<f32>, Vec<(String, Vec<f32>)>, Vec<(String, Vec<i64>)>)> = None;
    let mut bad = 0;
    for r in 0..runs {
        let slot = engine.new_sequence().expect("slot");
        let logits = engine.forward(slot, &toks).expect("forward");
        engine.free_sequence(slot);
        let (f, i) = engine.take_captures();
        if r == 0 {
            if let Some(path) = &dump {
                let mut out = Vec::new();
                for (n, v) in f.iter().chain(std::iter::once(&("logits".to_string(), logits.clone()))) {
                    out.extend_from_slice(&(n.len() as u32).to_le_bytes());
                    out.extend_from_slice(n.as_bytes());
                    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        out.extend_from_slice(&x.to_bits().to_le_bytes());
                    }
                }
                std::fs::write(path, out).expect("dump");
            }
            if let Some(path) = &cmpf {
                let b = std::fs::read(path).expect("cmp file");
                let mut o = 0usize;
                let mut theirs: Vec<(String, Vec<u32>)> = Vec::new();
                while o < b.len() {
                    let nl = u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
                    o += 4;
                    let n = String::from_utf8(b[o..o + nl].to_vec()).unwrap();
                    o += nl;
                    let vl = u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as usize;
                    o += 8;
                    let v: Vec<u32> = (0..vl).map(|k| u32::from_le_bytes(b[o + 4 * k..o + 4 * k + 4].try_into().unwrap())).collect();
                    o += 4 * vl;
                    theirs.push((n, v));
                }
                let mine: Vec<(String, Vec<f32>)> = f.iter().cloned().chain(std::iter::once(("logits".to_string(), logits.clone()))).collect();
                let mut shown = 0;
                for ((n0, v0), (n1, v1)) in theirs.iter().zip(&mine) {
                    assert_eq!(n0, n1);
                    let d: Vec<usize> = (0..v0.len().min(v1.len())).filter(|&k| v0[k] != v1[k].to_bits()).collect();
                    if !d.is_empty() && shown < 12 {
                        let k = d[0];
                        let nan = v1.iter().filter(|x| x.is_nan()).count();
                        println!("cross-process diff {n0}: {} of {} differ, first at {k} ({} vs {}), nan here {nan}", d.len(), v0.len(), f32::from_bits(v0[k]), v1[k]);
                        shown += 1;
                    }
                }
                if shown == 0 {
                    println!("cross-process: identical to {path}");
                }
            }
        }
        match &base {
            None => base = Some((logits, f, i)),
            Some((l0, f0, i0)) => {
                let nl = l0.iter().zip(&logits).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                let mut first: Option<String> = None;
                let mut ndiff = 0usize;
                for ((n0, v0), (n1, v1)) in f0.iter().zip(&f) {
                    assert_eq!(n0, n1);
                    let d: Vec<usize> = (0..v0.len().min(v1.len())).filter(|&k| v0[k].to_bits() != v1[k].to_bits()).collect();
                    if !d.is_empty() {
                        ndiff += 1;
                        if first.is_none() {
                            let k = d[0];
                            first = Some(format!("{n0}: {} of {} differ, first at {k} ({} vs {})", d.len(), v0.len(), v0[k], v1[k]));
                        }
                    }
                }
                let mut ifirst: Option<String> = None;
                for ((n0, v0), (_, v1)) in i0.iter().zip(&i) {
                    let d = v0.iter().zip(v1).filter(|(a, b)| a != b).count();
                    if d > 0 && ifirst.is_none() {
                        ifirst = Some(format!("{n0}: {d} differ"));
                    }
                }
                // the logits, a float capture or a router index: any of them
                // differing bitwise makes the run bad
                let differs = nl > 0 || ndiff > 0 || ifirst.is_some();
                println!(
                    "run {r}: logits {nl} differ; {ndiff} float captures differ; first: {}; first int: {}",
                    first.unwrap_or("-".into()),
                    ifirst.unwrap_or("-".into())
                );
                if differs {
                    bad += 1;
                }
            }
        }
    }
    if args.iter().any(|a| a == "--control") {
        assert!(!toks.is_empty(), "--control needs at least one token");
        let k = if t <= 1 { 0 } else { t / 2 };
        let mut alt = fold_into_vocab(toks[k] + 1, vocab);
        if alt == toks[k] {
            alt = fold_into_vocab(toks[k] + 2, vocab);
        }
        assert!(alt != toks[k], "the control token must differ from the original");
        let mut ctoks = toks.clone();
        ctoks[k] = alt;
        let slot = engine.new_sequence().expect("slot");
        let logits = engine.forward(slot, &ctoks).expect("forward");
        engine.free_sequence(slot);
        engine.take_captures();
        let nl = base.as_ref().map_or(0, |(l0, _, _)| l0.iter().zip(&logits).filter(|(a, b)| a.to_bits() != b.to_bits()).count());
        println!(
            "negative control: token {k} changed: logits {nl} differ -> {}",
            if nl > 0 { "detected" } else { "NOT DETECTED" }
        );
        if nl == 0 {
            std::process::exit(1);
        }
    }
    println!("detcheck: {}", if bad == 0 { "DETERMINISTIC" } else { "NONDETERMINISTIC" });
}
