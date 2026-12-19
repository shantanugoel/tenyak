//! Row-count invariance: is row `i` of a T-row forward bit-identical to the
//! `i`-th of T single-row forwards?  Speculative verify relies on it: when it
//! fails, a spec step can pick a different token than plain decoding at a
//! near-tie.  Two slots get the same prefix; slot A then takes the T tokens
//! one at a time, slot B in one call, and every per-row capture is compared.
//!
//! The verdict is `rowinv: PASS` when every logits row and every compared
//! capture is identical (and at least one capture was compared, unless
//! `--nocap`), and `rowinv: FAIL` with exit 1 otherwise.
//!
//! ```text
//! rowinv <model> --prompt IDS [--cont IDS] [--skip N] [--t 8] [--nocap] [--control]
//! ```
//! `--cont` supplies the T tokens (after skipping N of them); without it the
//! prompt's last T tokens are used.  Ids are folded into the checkpoint's
//! vocabulary, so a Qwen4-tokenized prompt also runs on a smaller model.
//! `--control` adds a third slot that takes the same T tokens with token 0
//! changed: its logits row 0 (and the first compared capture's row 0) must
//! differ, so the comparison is not vacuous.

use std::path::Path;

use tenyak_engine::checkkit;
use tenyak_engine::benchprompt::fold_into_vocab;
use tenyak_model::ModelConfig;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn ids(p: &str) -> Vec<u32> {
    let text = std::fs::read_to_string(p).unwrap_or_else(|err| {
        eprintln!("rowinv: cannot read {p}: {err}");
        std::process::exit(1);
    });
    text.split_whitespace().map(|s| s.parse().unwrap()).collect()
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    let model = Path::new(&args[1]);
    let t: usize = arg(&args, "--t").map(|v| v.parse().unwrap()).unwrap_or(8);
    let cfg = ModelConfig::from_dir(model).expect("config");
    let vocab = cfg.common.unpadded_vocab_size;
    let slots_only = cfg.caps().decode_slots_only;
    let nocap = args.iter().any(|a| a == "--nocap");
    let control = args.iter().any(|a| a == "--control");
    let mut prefix: Vec<u32> = ids(&arg(&args, "--prompt").expect("--prompt"))
        .iter()
        .map(|&i| fold_into_vocab(i, vocab))
        .collect();
    let toks: Vec<u32> = match arg(&args, "--cont") {
        Some(c) => {
            let c: Vec<u32> = ids(&c).iter().map(|&i| fold_into_vocab(i, vocab)).collect();
            let skip: usize = arg(&args, "--skip").map(|v| v.parse().unwrap()).unwrap_or(0);
            let Some(toks) = c.get(skip..).and_then(|rest| rest.get(..t)) else {
                eprintln!("rowinv: --skip {skip} with --t {t} exceeds the continuation's {} tokens", c.len());
                std::process::exit(1);
            };
            prefix.extend_from_slice(&c[..skip]);
            toks.to_vec()
        }
        None => prefix.split_off(prefix.len() - t),
    };
    if slots_only {
        // A model whose decode path takes one row per slot cannot put T rows
        // of one sequence through the decode kernels: its prefill path would
        // round differently and is not the row-invariance contract.  Give each
        // of the T rows its own slot with the same prefix, then run them in one
        // batched decode call against T one-row calls.
        let slots = t + if control { 2 } else { 1 };
        let mut e = checkkit::build(checkkit::options(model, 8192, slots, prefix.len() + t + 16, t)).expect("engine");
        let a = e.new_sequence().unwrap();
        let bs: Vec<usize> = (0..t).map(|_| e.new_sequence().unwrap()).collect();
        let ctrl = control.then(|| e.new_sequence().unwrap());
        for c in prefix.chunks(8192) {
            e.forward(a, c).unwrap();
            if let Some(cslot) = ctrl {
                e.forward(cslot, c).unwrap();
            }
        }
        // Each batch row i stands at position prefix.len() + i: its slot has
        // been through the same prefix calls and the first i single-token
        // calls as slot a, so only the row it adds differs.
        for (i, &b) in bs.iter().enumerate() {
            for c in prefix.chunks(8192) {
                e.forward(b, c).unwrap();
            }
            for &tok in &toks[..i] {
                e.forward(b, &[tok]).unwrap();
            }
        }
        e.set_capture(!nocap);
        let mut single: Vec<Vec<(String, Vec<f32>)>> = Vec::new();
        let mut single_logits = Vec::new();
        for &tok in &toks {
            let l = e.forward(a, &[tok]).unwrap();
            single_logits.push(l[l.len() - e.unpadded_vocab_size()..].to_vec());
            single.push(e.take_captures().0);
        }
        let lb = e.forward_batch(&toks, &bs).unwrap();
        let (multi, _) = e.take_captures();
        let v = e.unpadded_vocab_size();
        let mut compared = 0usize;
        let mut first: Option<String> = None;
        let mut shown = 0;
        let mut logit_diffs = 0usize;
        for i in 0..t {
            let row = &lb[i * v..(i + 1) * v];
            let d = row.iter().zip(&single_logits[i]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            logit_diffs += d;
            println!("logits row {i}: {d} of {v} differ");
        }
        for (n, m) in &multi {
            let Some(k) = single[0].iter().position(|(n1, _)| n1 == n) else { continue };
            let w = single[0][k].1.len();
            if m.len() != w * t {
                continue;
            }
            compared += 1;
            for i in 0..t {
                let Some(s) = single[i].get(k).filter(|(n1, _)| n1 == n).map(|x| &x.1) else { continue };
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
        println!("T={t}: first differing capture: {}", first.clone().unwrap_or("none".into()));
        println!("T={t}: {compared} captures compared");
        let mut detected = true;
        if let Some(cslot) = ctrl {
            e.set_capture(false);
            // prefix was already fed to `ctrl` before captures went on; prime
            // the same slot again from scratch for the control token.
            e.free_sequence(cslot);
            let cslot = e.new_sequence().unwrap();
            for c in prefix.chunks(8192) {
                e.forward(cslot, c).unwrap();
            }
            e.set_capture(!nocap);
            let mut alt = fold_into_vocab(toks[0] + 1, vocab);
            if alt == toks[0] {
                alt = fold_into_vocab(toks[0] + 2, vocab);
            }
            assert!(alt != toks[0], "the control token must differ from the original");
            let lc = e.forward(cslot, &[alt]).unwrap();
            let (multi_c, _) = e.take_captures();
            let nd = lc[..v].iter().zip(&single_logits[0]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            detected = nd > 0;
            let mut extra = String::new();
            if !nocap {
                let mut seen = false;
                for (n, m) in &multi_c {
                    let Some(k) = single[0].iter().position(|(n1, _)| n1 == n) else { continue };
                    let w = single[0][k].1.len();
                    if m.len() != w {
                        continue;
                    }
                    let d = m[..w].iter().zip(&single[0][k].1).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    extra = format!("; {n} row 0: {d} of {w} differ");
                    detected &= d > 0;
                    seen = true;
                    break;
                }
                if !seen {
                    extra = "; no capture was compared".into();
                    detected = false;
                }
            }
            println!("negative control: token 0 changed: logits row 0: {nd} of {v} differ{extra} -> {}", if detected { "detected" } else { "NOT DETECTED" });
        }
        let ok = compared > 0 && (!control || detected) && (logit_diffs == 0) && first.is_none();
        println!("rowinv: {}", if ok { "PASS" } else { "FAIL" });
        if !ok {
            std::process::exit(1);
        }
        return;
    }
    let slots = if control { 3 } else { 2 };
    let mut e = checkkit::build(checkkit::options(model, 8192, slots, prefix.len() + t + 16, t)).expect("engine");
    let a = e.new_sequence().unwrap();
    let b = e.new_sequence().unwrap();
    for c in prefix.chunks(8192) {
        e.forward(a, c).unwrap();
        e.forward(b, c).unwrap();
    }
    e.set_capture(!nocap);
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
    let mut compared = 0usize;
    let mut first: Option<String> = None;
    for (n, m) in &multi {
        let Some(k) = single[0].iter().position(|(n1, _)| n1 == n) else { continue };
        let w = single[0][k].1.len();
        if m.len() != w * t {
            continue;
        }
        compared += 1;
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
    let mut logit_diffs = 0usize;
    for i in 0..t {
        let row = &lb[i * v..(i + 1) * v];
        let d = row.iter().zip(&single_logits[i]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        logit_diffs += d;
        println!("logits row {i}: {d} of {v} differ");
    }
    println!("T={t}: first differing capture: {}", first.clone().unwrap_or("none".into()));
    println!("T={t}: {compared} captures compared");

    // ---- negative control: one token changed must change the row ----------
    let mut detected = true;
    if control {
        let c = e.new_sequence().unwrap();
        // the prefix goes in before captures are on, exactly as for slots a and b
        e.set_capture(false);
        for ch in prefix.chunks(8192) {
            e.forward(c, ch).unwrap();
        }
        e.set_capture(!nocap);
        let mut alt = fold_into_vocab(toks[0] + 1, vocab);
        if alt == toks[0] {
            alt = fold_into_vocab(toks[0] + 2, vocab);
        }
        assert!(alt != toks[0], "the control token must differ from the original");
        let mut ctoks = toks.clone();
        ctoks[0] = alt;
        let lc = e.forward(c, &ctoks).unwrap();
        let (multi_c, _) = e.take_captures();
        let nd = lc[..v].iter().zip(&single_logits[0]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let mut extra = String::new();
        detected = nd > 0;
        if !nocap {
            // the first capture the comparison above actually looked at
            let mut seen = false;
            for (n, m) in &multi_c {
                let Some(k) = single[0].iter().position(|(n1, _)| n1 == n) else { continue };
                let w = single[0][k].1.len();
                if m.len() != w * t {
                    continue;
                }
                let d = m[..w].iter().zip(&single[0][k].1).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                extra = format!("; {n} row 0: {d} of {w} differ");
                detected &= d > 0;
                seen = true;
                break;
            }
            if !seen {
                extra = "; no capture was compared".into();
                detected = false;
            }
        }
        println!(
            "negative control: token 0 changed: logits row 0: {nd} of {v} differ{extra} -> {}",
            if detected { "detected" } else { "NOT DETECTED" }
        );
    }

    let ok = first.is_none() && logit_diffs == 0 && (compared > 0 || nocap) && detected;
    println!("rowinv: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
