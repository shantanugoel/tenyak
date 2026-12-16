//! Verifies the MTP head against the oracle's goldens, layer by layer.
//!
//! The goldens come from `tools/oracle/mtp_dump.py`, whose reference
//! implementation is built on upstream's own modules (transformers has no MTP
//! support — it drops the `mtp.*` weights).
//!
//! The check follows `forwardcheck.rs`'s pattern: the input runs **twice**,
//! once replaying the goldens' own discrete decisions (the router's top-k and
//! the indexer's selection) and once letting the engine choose for itself.
//! The difference between the two runs measures what a different-but-equally
//! valid selection changes, and the bound is `drift + |own - injected|` —
//! exact rather than fitted.
//!
//! ```text
//! ./target/release/mtpcheck tools/oracle/tiny-model-mtp tools/oracle/goldens/tiny-mtp
//! ```

use std::path::{Path, PathBuf};

use knobs::Ns;

use tenyak_cuda::DeviceBuf;
use tenyak_engine::checkkit;
use tenyak_engine::golden::Golden;
use tenyak_model::Config;

/// Largest elementwise disagreement between two equally shaped tensors.
fn spread(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// Write the goldens' own discrete decisions in the engine's injection format.
///
/// The dump stores bf16 tensors widened to fp32, so truncating to the top 16
/// bits recovers the exact bf16 the reference used.
fn write_injections(g: &Golden, dir: &Path) {
    std::fs::create_dir_all(dir).expect("injection dir");
    let i32_bytes = |v: Vec<i64>| -> Vec<u8> {
        v.iter().flat_map(|x| (*x as i32).to_le_bytes()).collect()
    };
    let bf16_bytes = |v: Vec<f32>| -> Vec<u8> {
        v.iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    };
    std::fs::write(
        dir.join("router.mtp.idx.i32"),
        i32_bytes(g.ints("router.mtp.topk_indices").expect("router indices")),
    )
    .expect("write router idx");
    std::fs::write(
        dir.join("router.mtp.w.bf16"),
        bf16_bytes(g.f32s("router.mtp.topk_weights").expect("router weights")),
    )
    .expect("write router weights");
    std::fs::write(
        dir.join("qsa.mtp.i32"),
        i32_bytes(g.ints("qsa.mtp.topk_indices").expect("indexer selection")),
    )
    .expect("write indexer selection");
}

/// Compare one tensor across both runs.
///
/// `got` is the engine choosing for itself, `want` the golden.  `flip` is
/// `|own - injected|`, measured by running the same input twice, and `inj` is
/// the injected run's own distance from the golden.
///
/// The bound is `drift + flip`, which is exact rather than estimated: the
/// injected run made the reference's choices, so
/// `|own - want| <= |own - inj| + |inj - want| <= flip + drift`.  `inj <=
/// drift` is checked separately and is what keeps the bound honest.
fn compare_terms(
    name: &str,
    got: &[f32],
    want: &[f32],
    drift: f32,
    flip: Option<f32>,
    inj: Option<f32>,
) -> bool {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let own = spread(got, want);
    let scale = want.iter().fold(0f32, |m, w| m.max(w.abs()));
    let strict = own <= (0.02 * scale).max(1e-6);
    let flip = flip.unwrap_or(0.0);
    let bound = drift + flip;
    let own_ok = own <= bound.max(1e-6);
    let inj_ok = inj.is_none_or(|a| a <= drift.max(1e-6));
    let ok = own_ok && inj_ok;
    let verdict = match (own_ok, inj_ok, strict) {
        (false, _, _) => "FAIL",
        (_, false, _) => "FAIL (injected)",
        (true, true, true) => "ok",
        (true, true, false) if flip > 0.0 => "ok (selection flip)",
        (true, true, false) => "ok (drift)",
    };
    println!(
        "{:<40} own {:>9.3e} inj {:>9.3e} max|ref| {:>9.3e} {:<19} \
         [bound {:.3e} = drift {:.3e} + flip {:.3e}; strict 2%: {}]",
        name,
        own,
        inj.unwrap_or(f32::NAN),
        scale,
        verdict,
        bound,
        drift,
        flip,
        if strict { "ok" } else { "over" }
    );
    ok
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 3 {
        eprintln!("usage: mtpcheck <model-dir> <mtp-dump-dir> [inject-dir]");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let dump_dir = Path::new(&args[2]);
    let inject_dir = args
        .get(3)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("tmp/mtpcheck-inject"));

    let cfg = Config::load(model_dir).expect("config");
    let tc = &cfg.text_config;
    let g = Golden::open(&dump_dir.join("mtp.safetensors")).expect("golden");
    let shift: Vec<u32> = g
        .i64s("mtp.shift_ids")
        .expect("shift ids")
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let t = shift.len();
    let vocab = tc.vocab_size;

    // the trunk's pre-final-mixer hc-wide state, as the reference saw it
    let trunk_hidden = g.f32s("mtp.trunk_hidden").expect("trunk hidden");
    let hdim = tc.hc_count * tc.hidden_size;
    assert_eq!(trunk_hidden.len(), t * hdim);

    let mut engine = checkkit::build(checkkit::options(model_dir, t.max(8), 2, 512, t)).expect("engine");
    if engine.mtp().is_none() {
        eprintln!("this checkpoint has no MTP head");
        std::process::exit(1);
    }
    engine.set_capture(true);

    // the goldens' hidden state, as bf16 (the goldens widened it from bf16, so
    // this is lossless)
    let mut hidden_bits = vec![0u16; trunk_hidden.len()];
    for (i, v) in trunk_hidden.iter().enumerate() {
        hidden_bits[i] = (v.to_bits() >> 16) as u16;
    }
    let hidden = DeviceBuf::new(hidden_bits.len() * 2).expect("hidden buf");
    hidden
        .copy_from_host(&hidden_bits)
        .expect("copy hidden");

    let positions: Vec<usize> = (0..t).collect();

    // ---- run 1: replay the goldens' discrete decisions -------------------
    write_injections(&g, &inject_dir);
    engine.set_mtp_injection(Some(inject_dir.display().to_string()));
    let slot_inj = engine.new_sequence().expect("slot");
    engine
        .mtp_layer(
            &shift,
            &positions,
            slot_inj,
            hidden.as_ptr() as *const std::os::raw::c_void,
            t,
        )
        .expect("injected mtp");
    let logits_inj = engine.mtp_logits(t).expect("injected logits");
    let _ = &logits_inj;
    let (caps_inj, caps_inj_i) = engine.take_captures();

    // ---- run 2: the engine chooses for itself ----------------------------
    engine.set_mtp_injection(None);
    let slot = engine.new_sequence().expect("slot");
    engine
        .mtp_layer(
            &shift,
            &positions,
            slot,
            hidden.as_ptr() as *const std::os::raw::c_void,
            t,
        )
        .expect("mtp");
    let logits = engine.mtp_logits(t).expect("logits");
    let (caps, caps_i) = engine.take_captures();
    let caps_inj: std::collections::HashMap<String, Vec<f32>> = caps_inj.into_iter().collect();
    let caps_inj_i: std::collections::HashMap<String, Vec<i64>> =
        caps_inj_i.into_iter().collect();

    // ---- compare ----------------------------------------------------------
    let mut ok = true;
    let mut checked = 0usize;

    // the float tensors
    let mut floats: Vec<(String, Vec<f32>)> = caps.clone();
    floats.push(("mtp.logits".to_string(), logits.clone()));
    for (name, got) in &floats {
        let Some(golden) = g.f32s(name).ok() else {
            println!("{name}: not in the goldens (skipped)");
            continue;
        };
        if golden.len() != got.len() {
            println!("{name}: length mismatch ({} vs {})", got.len(), golden.len());
            ok = false;
            continue;
        }
        if knobs::ns::flag(Ns::Debug, "mtp-debug") {
            println!("  {name}: got  {:?}", &got[..8.min(got.len())]);
            println!("  {name}: want {:?}", &golden[..8.min(golden.len())]);
        }
        let scale = golden.iter().fold(0f32, |m, w| m.max(w.abs()));
        // the head is one layer deep, so the drift is the single-stage bound
        let drift = 0.02 * scale;
        let (flip, inj) = if name == "mtp.logits" {
            // the logits are not a capture: the injected run's logits are
            // returned by the run itself
            (
                Some(spread(got, &logits_inj)),
                Some(spread(&logits_inj, &golden)),
            )
        } else {
            match caps_inj.get(name) {
                Some(b) if b.len() == golden.len() => {
                    (Some(spread(got, b)), Some(spread(b, &golden)))
                }
                _ => (None, None),
            }
        };
        ok &= compare_terms(name, got, &golden, drift, flip, inj);
        checked += 1;
    }

    // the integer tensors: the router's top-k and the indexer's selection
    let ints: Vec<(String, Vec<i64>)> = caps_i.clone();
    for (name, got) in &ints {
        let Some(golden) = g.ints(name).ok() else {
            println!("{name}: not in the goldens (skipped)");
            continue;
        };
        checked += 1;
        if name.starts_with("router.") {
            // the engine's picks must be optimal for its own logits, and a pick
            // upstream did not make must be within the engine's own logit
            // error of the goldens' weakest pick
            let lg_name = "router.mtp.logits";
            let (Some(mine_lg), Some(gold_lg)) = (
                caps.iter().find(|(n, _)| n == lg_name).map(|(_, v)| v),
                g.f32s(lg_name).ok(),
            ) else {
                println!("{name}: FAIL (no router logits to judge the tie-break)");
                ok = false;
                continue;
            };
            let e = gold_lg.len() / t;
            let k = golden.len() / t;
            let tol = mine_lg
                .iter()
                .zip(&gold_lg)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let ulp = gold_lg.iter().fold(0f32, |m, x| m.max(x.abs())) * 2f32.powi(-8);
            let mut n_diff = 0usize;
            let mut n_tok_diff = 0usize;
            let mut worst_deficit = 0f32;
            let mut worst_own = f32::NEG_INFINITY;
            let mut bad = false;
            for tok in 0..t {
                let my_row = &mine_lg[tok * e..(tok + 1) * e];
                let g_row = &gold_lg[tok * e..(tok + 1) * e];
                let my_idx = &got[tok * k..(tok + 1) * k];
                let g_idx = &golden[tok * k..(tok + 1) * k];
                let d = my_idx.iter().zip(g_idx).filter(|(a, b)| a != b).count();
                if d > 0 {
                    n_diff += d;
                    n_tok_diff += 1;
                }
                let weak = g_idx
                    .iter()
                    .map(|&i| g_row[i as usize])
                    .fold(f32::INFINITY, f32::min);
                for &i in my_idx {
                    if !g_idx.contains(&i) {
                        let deficit = weak - g_row[i as usize];
                        worst_deficit = worst_deficit.max(deficit);
                        if deficit > tol {
                            bad = true;
                        }
                    }
                }
                let own_weak = my_idx
                    .iter()
                    .map(|&i| my_row[i as usize])
                    .fold(f32::INFINITY, f32::min);
                let best_unpicked = (0..e)
                    .filter(|j| !my_idx.contains(&(*j as i64)))
                    .map(|j| my_row[j])
                    .fold(f32::NEG_INFINITY, f32::max);
                worst_own = worst_own.max(best_unpicked - own_weak);
            }
            if worst_own > ulp {
                bad = true;
            }
            println!(
                "{:<40} {} ({} of {} entries differ over {} tokens; worst deficit {:.3e} vs logit \
                 error {:.3e}; optimal for own logits: {:.3e} <= ulp {:.3e})",
                name,
                if bad { "FAIL" } else { "ok (within logit error)" },
                n_diff,
                golden.len(),
                n_tok_diff,
                worst_deficit,
                tol,
                worst_own,
                ulp
            );
            ok &= !bad;
            continue;
        }

        if name.starts_with("qsa.") {
            // the indexer's selection is a top-k over scores that are often
            // within a few thousandths of each other, so a bf16 run and the
            // reference's own run legitimately select different groups.  The
            // bar is the reference's own sensitivity: the engine may not
            // differ from the injected run in more rows than the injected run
            // differs from the golden.
            let width = golden.len() / t;
            let rows = |a: &[i64], b: &[i64]| -> usize {
                (0..t)
                    .filter(|&r| a[r * width..(r + 1) * width] != b[r * width..(r + 1) * width])
                    .count()
            };
            let n_entry = got.iter().zip(&golden).filter(|(a, b)| a != b).count();
            let own_vs_gold = rows(got, &golden);
            let (inj_vs_gold, own_vs_inj) = match caps_inj_i.get(name) {
                Some(b) if b.len() == golden.len() => (rows(b, &golden), rows(got, b)),
                _ => (0, 0),
            };
            // the engine may differ from the golden in no more rows than the
            // injected run does
            let pass = own_vs_gold <= inj_vs_gold.max(1);
            println!(
                "{:<40} {} ({} of {} entries differ; engine vs golden: {} rows, injected vs \
                 golden: {} rows, engine vs injected: {} rows)",
                name,
                if pass { "ok (within the reference's own sensitivity)" } else { "FAIL" },
                n_entry,
                golden.len(),
                own_vs_gold,
                inj_vs_gold,
                own_vs_inj
            );
            ok &= pass;
            continue;
        }

        let same = got == &golden;
        println!(
            "{:<40} {} ({} of {} entries differ)",
            name,
            if same { "ok" } else { "FAIL" },
            got.iter().zip(&golden).filter(|(a, b)| a != b).count(),
            golden.len()
        );
        ok &= same;
    }

    // The drafted token: the argmax of the head's logits.
    //
    // Two separate questions, and they are not the same question:
    //
    //  * **injected run** — the head made the reference's own routing and
    //    indexer decisions, so its logits carry only the head's arithmetic
    //    drift.  Its error budget is `drift`, the same single-stage bound every
    //    other tensor here is held to.
    //  * **own run** — the engine chose its own experts, and on the real
    //    checkpoint 29 of 48 tokens legitimately route differently at the bf16
    //    resolution limit, so its logits move by `drift + flip`.
    //
    // A row whose goldens' top-2 gap is inside that budget may pick the other
    // token: the head's own logits are a bf16 GEMM and a 2-ulp gap is a coin
    // flip.  Two sharper tests have to hold regardless:
    //
    //  1. the goldens' argmax must be in the engine's **top two** on every row
    //     (a wrong head drops it much further down), and
    //  2. the engine's error on the row must stay inside the budget.
    let want_logits = g.f32s("mtp.logits").expect("logits golden");
    let logit_scale = want_logits.iter().fold(0f32, |m, w| m.max(w.abs()));
    let logit_drift = 0.02 * logit_scale;
    let logit_flip = spread(&logits, &logits_inj);

    let rank = |row_logits: &[f32], tok: usize| -> usize {
        let v = row_logits[tok];
        row_logits.iter().filter(|x| **x > v).count()
    };

    let report = |label: &str, run: &[f32], budget: f32| -> bool {
        let mut n_flip = 0usize;
        let mut n_explained = 0usize;
        let mut n_outside_top2 = 0usize;
        let mut worst: Option<(usize, f32, f32, f32, f32)> = None;
        for row in 0..t {
            let r = &run[row * vocab..(row + 1) * vocab];
            let g = &want_logits[row * vocab..(row + 1) * vocab];
            let a = argmax(r);
            let b = argmax(g);
            let rk = rank(r, b);
            if rk >= 2 {
                n_outside_top2 += 1;
            }
            if a == b {
                continue;
            }
            n_flip += 1;
            let (mut t1, mut t2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for x in g {
                if *x > t1 {
                    t2 = t1;
                    t1 = *x;
                } else if *x > t2 {
                    t2 = *x;
                }
            }
            let gap = t1 - t2;
            let err = spread(r, g);
            // the error at exactly the two tokens the swap is between: a flip
            // needs `e_engine_pick - e_golden_pick > gap`
            let swap = (r[a] - g[a]) - (r[b] - g[b]);
            if gap <= budget {
                n_explained += 1;
            }
            if worst.is_none_or(|(_, w, _, _, _)| gap - err > w) {
                worst = Some((row, gap - err, gap, err, swap));
            }
        }
        let pass = n_outside_top2 == 0 && n_explained == n_flip;
        let verdict = if n_flip == 0 && n_outside_top2 == 0 {
            "ok".to_string()
        } else if pass {
            format!(
                "ok ({n_flip} of {t} rows pick a different token, all inside the \
                 {budget:.3e} logit budget; the goldens' argmax is in the engine's top 2 on \
                 every row)"
            )
        } else {
            format!(
                "FAIL ({n_flip} of {t} rows pick a different token, {n_explained} inside the \
                 {budget:.3e} budget; {n_outside_top2} row(s) drop the goldens' argmax out of \
                 the top 2)"
            )
        };
        println!("{:<40} {verdict}", label);
        if let Some((row, _, gap, err, swap)) = worst {
            println!(
                "    closest row {row}: the goldens' top-2 gap {gap:.3e} vs this run's own \
                 largest logit error on that row {err:.3e} (the error difference between the \
                 two tokens swapped is {swap:.3e}; one bf16 ulp at this magnitude is {:.3e})",
                logit_scale / 256.0
            );
        }
        pass
    };

    let inj_pass = report("mtp drafted token (injected)", &logits_inj, logit_drift);
    ok &= inj_pass;
    checked += 1;
    let own_pass = report(
        "mtp drafted token (own)",
        &logits,
        logit_drift + logit_flip,
    );
    ok &= own_pass;
    checked += 1;

    println!("\n{checked} checks, {}", if ok { "all passed" } else { "SOME FAILED" });
    if !ok {
        std::process::exit(1);
    }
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
