//! Prefill-then-decode check: runs the oracle's prefill tokens through the
//! engine, then feeds the oracle's own decode-step tokens one at a time, and
//! diffs every intermediate the oracle captured for the PLE layer, the
//! DeltaNet layers and the MoE routers.
//!
//! This is the only check that exercises the T=1 recurrent DeltaNet path and
//! the state carry-over between calls.
//!
//! Run with:
//!   tools/gpu --needs-gib 4 ./target/release/decodecheck tools/oracle/tiny-model-stacked \
//!       tools/oracle/goldens/tiny-fp32
//!
//! `TENYAK_CHECK=max-layers=n` stops the forward after `n` layers; the gate's capped
//! rows use n=3 to skip the QSA layer.  The uncapped rows run every layer on the FP32
//! and BF16 fixtures and prove every captured integer tensor.  A QSA row may list the
//! same groups in another order only where it selects every position the query can see
//! (`golden::qsa_row`); where the budget binds, the order is compared exactly.

use std::path::Path;

use tenyak_engine::checkkit;
use tenyak_engine::golden::{compare, qsa_row, Golden, QsaRow};
use tenyak_engine::Engine;
use tenyak_model::Config;

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 3 {
        eprintln!("usage: decodecheck <model-dir> <oracle-dump-dir>");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let dump_dir = Path::new(&args[2]);

    let cfg = Config::load(model_dir).expect("config");
    let tc = &cfg.text_config;
    let g = Golden::open(&dump_dir.join("decode.safetensors")).expect("golden");

    let prefill: Vec<u32> = g
        .i64s("prefill.input_ids")
        .unwrap()
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let steps: Vec<u32> = g
        .i64s("decode.input_ids")
        .unwrap()
        .into_iter()
        .map(|v| v as u32)
        .collect();

    let conv_dim = tc.linear_key_head_dim * tc.linear_num_key_heads * 2
        + tc.linear_value_head_dim * tc.linear_num_value_heads;
    let k = tc.linear_conv_kernel_dim;
    let nkv = tc.num_key_value_heads;
    let hd = tc.head_dim();
    let group = tc.indexer_compress_ratio;

    let mut engine = checkkit::build(checkkit::options(model_dir, prefill.len().max(2), 1, 512, 1)).expect("engine");
    engine.set_capture(true);
    let slot = engine.new_sequence().expect("slot");

    let mut ok = true;
    let mut checked = 0usize;
    let mut skipped: Vec<String> = Vec::new();

    let check = |prefix: &str,
                     engine: &mut Engine,
                     ok: &mut bool,
                     checked: &mut usize,
                     skipped: &mut Vec<String>,
                     rows: usize,
                     pos0: usize| {
        let (caps, caps_i) = engine.take_captures();
        for (name, got) in caps {
            let full = format!("{prefix}{name}");
            if !g.has(&full) {
                skipped.push(full);
                continue;
            }
            let want = g.f32s(&full).unwrap();
            if name.contains(".keys") || name.contains(".values") {
                // engine: [max_len, nkv, hd]; oracle: [1, nkv, kv_len, hd]
                let kv_len = want.len() / (nkv * hd);
                let mut a = Vec::with_capacity(want.len());
                let mut b = Vec::with_capacity(want.len());
                for hh in 0..nkv {
                    for p in 0..kv_len {
                        for d in 0..hd {
                            a.push(got[(p * nkv + hh) * hd + d]);
                            b.push(want[(hh * kv_len + p) * hd + d]);
                        }
                    }
                }
                *ok &= compare(&full, &a, &b);
            } else if name.ends_with(".conv") && name.starts_with("deltanet.") {
                // goldens: conv output before SiLU, channel-major [conv_dim, T]
                let mut b = Vec::with_capacity(want.len());
                for p in 0..rows {
                    for c in 0..conv_dim {
                        let x = want[c * rows + p];
                        b.push(x / (1.0 + (-x).exp()));
                    }
                }
                *ok &= compare(&full, &got, &b);
            } else if name.contains("conv_state") {
                // engine keeps the last k-1 tokens, oracle the last k
                let mut a = Vec::with_capacity(want.len());
                let mut b = Vec::with_capacity(want.len());
                for c in 0..conv_dim {
                    for j in 0..k {
                        if j == 0 {
                            continue;
                        }
                        a.push(got[c * (k - 1) + (j - 1)]);
                        b.push(want[c * k + j]);
                    }
                }
                *ok &= compare(&full, &a, &b);
            } else {
                *ok &= compare(&full, &got, &want);
            }
            *checked += 1;
        }
        for (name, got) in caps_i {
            let full = format!("{prefix}{name}");
            if !g.has(&full) {
                skipped.push(full);
                continue;
            }
            match g.ints(&full) {
                Err(e) => {
                    let head = format!("{full}: ");
                    let reason = e.strip_prefix(&head).unwrap_or(&e);
                    println!("{:<40} FAIL ({reason})", full);
                    *ok = false;
                }
                Ok(want) => {
                    if got.len() != want.len() {
                        println!(
                            "{:<40} FAIL (length: engine {}, golden {})",
                            full,
                            got.len(),
                            want.len()
                        );
                        *ok = false;
                    } else if name.starts_with("qsa.") && name.ends_with("topk_indices") {
                        *ok &= qsa_capture(&full, &got, &want, rows, pos0, group);
                    } else {
                        let n_diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                        let same = n_diff == 0;
                        println!(
                            "{:<40} {} ({} of {} entries differ)",
                            full,
                            if same { "ok" } else { "FAIL" },
                            n_diff,
                            want.len()
                        );
                        *ok &= same;
                    }
                }
            }
            *checked += 1;
        }
    };

    // ---- prefill -------------------------------------------------------
    engine.forward(slot, &prefill).expect("prefill");
    check("prefill.", &mut engine, &mut ok, &mut checked, &mut skipped, prefill.len(), 0);

    // ---- one token at a time -------------------------------------------
    for (i, tok) in steps.iter().enumerate() {
        engine.forward(slot, &[*tok]).expect("decode step");
        check(
            &format!("step.{i}."),
            &mut engine,
            &mut ok,
            &mut checked,
            &mut skipped,
            1,
            prefill.len() + i,
        );
    }

    if !skipped.is_empty() {
        let mut uniq = skipped.clone();
        uniq.sort();
        uniq.dedup();
        println!("\nnot in the goldens (skipped): {}", uniq.join(", "));
    }
    println!(
        "\n{checked} checks over {} prefill tokens + {} decode steps, {}",
        prefill.len(),
        steps.len(),
        if ok { "all passed" } else { "SOME FAILED" }
    );
    if !ok {
        std::process::exit(1);
    }
}

/// One QSA selection capture: `rows` rows, the first for the query at position `pos0`.  Prints its
/// one line; the caller has already checked `got.len() == want.len()`.
fn qsa_capture(full: &str, got: &[i64], want: &[i64], rows: usize, pos0: usize, group: usize) -> bool {
    let len = want.len();
    if rows == 0 || len == 0 || !len.is_multiple_of(rows) {
        println!("{full:<40} FAIL ({len} entries are not {rows} rows)");
        return false;
    }
    let width = len / rows;
    let n_diff = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let mut order_only = false;
    for r in 0..rows {
        let at = r * width..(r + 1) * width;
        match qsa_row(&got[at.clone()], &want[at], pos0 + r, group) {
            QsaRow::Same => {}
            QsaRow::OrderOnly => order_only = true,
            QsaRow::Differs(why) => {
                println!("{full:<40} FAIL ({n_diff} of {len} entries differ; row {r}: {why})");
                return false;
            }
        }
    }
    if order_only {
        println!(
            "{full:<40} ok (immaterial: {n_diff} of {len} entries differ in order only, every causal position selected)"
        );
    } else {
        println!("{full:<40} ok ({n_diff} of {len} entries differ)");
    }
    true
}
