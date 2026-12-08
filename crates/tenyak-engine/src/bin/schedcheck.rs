//! Scheduler check: continuous batching must not change any sequence's output.
//!
//! Submits several prompts of different lengths, runs them through the
//! scheduler (so they share batches, get admitted as slots free up, and have
//! their prefills chunked), then runs each prompt again on its own through a
//! fresh scheduler and requires the same tokens.
//!
//! This is the end-to-end guard on the scheduler's row planning: a sequence that
//! is chunked across steps, admitted late, or batched next to a much longer
//! prompt must still see exactly the token stream it would have seen alone.
//!
//! Run with:
//!   ./target/release/schedcheck tools/oracle/tiny-model-stacked
//!
//! `TENYAK_MAX_LAYERS=n` stops the forward after `n` layers.  Without logits the
//! scheduler cannot sample, so the check then only verifies the row planning
//! (every sequence reaches its target length and the batch never exceeds the
//! budget).

use std::path::Path;

use tenyak_engine::prefix::PrefixConfig;
use tenyak_engine::scheduler::{FinishReason, RequestHooks, SPEC_MAX_K, SPEC_MAX_ROWS};
use tenyak_engine::{Engine, Scheduler};

/// Temperature sampling with a seeded generator, so two runs that sample the
/// same rows in the same order produce the same tokens.
struct Seeded {
    state: u64,
    temp: f32,
}
impl RequestHooks for Seeded {
    fn sample(&mut self, row: &mut [f32]) -> u32 {
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f64;
        for x in row.iter_mut() {
            *x = ((*x - m) / self.temp).exp();
            sum += *x as f64;
        }
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        let u = (self.state >> 11) as f64 / (1u64 << 53) as f64 * sum;
        let mut acc = 0f64;
        for (i, x) in row.iter().enumerate() {
            acc += *x as f64;
            if acc >= u {
                return i as u32;
            }
        }
        (row.len() - 1) as u32
    }
    fn on_token(&mut self, _token: u32) -> bool {
        false
    }
    fn on_finish(&mut self, _tokens: &[u32], _reason: FinishReason) {}
}
use tenyak_model::Config;

fn prompt(seed: usize, len: usize, vocab: usize) -> Vec<u32> {
    (0..len).map(|i| ((seed * 977 + i * 13 + 3) % (vocab - 1)) as u32).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: schedcheck <model-dir>");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let cfg = Config::load(model_dir).expect("config");
    let vocab = cfg.text_config.vocab_size;

    // `--invariants-smoke`: drive the scheduler through the prefix cache, the
    // store, `n > 1` forks, cancels and a shrunk pooled KV budget, checking
    // `Scheduler::check_invariants` after every mutating call and every step.
    // Not part of the gate: it reports, it does not pass or fail.
    if args.iter().any(|a| a == "--invariants-smoke") {
        run_invariants_smoke(model_dir, vocab);
        return;
    }

    // More requests than slots, so admission has to wait for slots to free up;
    // prompt lengths straddle the prefill chunk size.
    let requests: Vec<(Vec<u32>, usize)> = vec![
        (prompt(0, 5, vocab), 6),
        (prompt(1, 1, vocab), 4),
        (prompt(2, 23, vocab), 3),
        (prompt(3, 9, vocab), 8),
        (prompt(4, 17, vocab), 2),
        (prompt(5, 3, vocab), 5),
        (prompt(6, 31, vocab), 1),
    ];

    let slots = 3;
    let row_budget = 16;
    let prefill_chunk = 8;
    let max_len = 256;
    // Without logits (an early-stopped model) the scheduler runs in dry-run mode
    // and only the row planning is checked.
    let dry = std::env::var("TENYAK_MAX_LAYERS").is_ok();
    // `--spec-only`: just the speculative section (the batched-vs-solo section
    // needs batch-invariant kernels, which the tiny model has and the real
    // checkpoint's T > 2 paths do not)
    let spec_only = args.iter().any(|a| a == "--spec-only");
    let mut ok = true;

    // ---- batched through the scheduler --------------------------------
    if !spec_only {
    let engine = Engine::new(model_dir, row_budget, slots, max_len, slots).expect("engine");
    let mut sched = Scheduler::new(engine, row_budget, prefill_chunk).expect("scheduler");
    sched.set_dry_run(dry);
    let mut ids = Vec::new();
    for (p, n) in &requests {
        ids.push(sched.submit(p.clone(), *n));
    }

    let mut max_rows = 0usize;
    let mut steps = 0usize;
    let mut emitted_total = 0usize;
    while !sched.is_idle() {
        let r = sched.step().expect("step");
        max_rows = max_rows.max(r.rows);
        emitted_total += r.emitted.len();
        steps += 1;
        assert!(
            r.rows <= row_budget,
            "step used {} rows, budget is {row_budget}",
            r.rows
        );
        assert!(r.rows > 0 || !r.finished.is_empty(), "step did nothing");
        if steps > 10_000 {
            println!("FAIL: scheduler did not converge");
            std::process::exit(1);
        }
    }
    let batched = sched.take_finished();
    drop(sched); // one engine at a time: the real model fits only once
    println!(
        "scheduler: {} requests in {steps} steps, max {max_rows} rows/step, {emitted_total} tokens emitted",
        requests.len()
    );

    // ---- each request alone -------------------------------------------
    if dry {
        // planning-only: every prompt must have been consumed and every request
        // finished, with nothing left queued or live
        let got_ids: Vec<u64> = batched.iter().map(|(i, _)| *i).collect();
        for id in &ids {
            if !got_ids.contains(id) {
                println!("FAIL request {id}: never finished");
                ok = false;
            }
        }
        println!(
            "dry run: {} of {} requests completed, all prompts consumed",
            got_ids.len(),
            ids.len()
        );
    } else {
        for ((p, n), id) in requests.iter().zip(&ids) {
            let engine = Engine::new(model_dir, row_budget, 1, max_len, 1).expect("engine");
            let mut solo = Scheduler::new(engine, row_budget, prefill_chunk).expect("scheduler");
            let sid = solo.submit(p.clone(), *n);
            while !solo.is_idle() {
                solo.step().expect("solo step");
            }
            let want = solo.take_finished().into_iter().find(|(i, _)| *i == sid).map(|(_, v)| v);
            let got = batched.iter().find(|(i, _)| i == id).map(|(_, v)| v.clone());

            let (Some(want), Some(got)) = (want, got) else {
                println!("FAIL request {id}: missing output");
                ok = false;
                continue;
            };
            if want != got {
                ok = false;
                println!(
                    "FAIL request {id}: {} tokens batched vs {} solo\n  batched {:?}\n  solo    {:?}",
                    got.len(),
                    want.len(),
                    got,
                    want
                );
            } else {
                println!("request {id}: {} tokens, identical to solo run", got.len());
            }
            if got.len() > *n {
                println!("FAIL request {id}: generated {} tokens, asked for {n}", got.len());
                ok = false;
            }
        }
    }

    }

    // ---- speculative decoding (MTP head) --------------------------------
    // One request alone, plain decoding against speculative steps of k = 1, 3
    // and 7: the committed tokens must be identical, greedy and sampled.  That
    // holds bitwise because every kernel computes a row of a verify of up to 16
    // rows exactly as it computes a 1-row call (the QSA split, the skinny GEMM,
    // the fused small-T MoE, the decode hyper-connection kernels up to
    // `TENYAK_HC_SMALL_MAX_T` = 16; `rowinv` checks it tensor by tensor).  With
    // `TENYAK_DFLASH` set the same comparison runs for the DFlash2 drafter.
    // The positive control is that speculative steps ran.
    if !dry {
        let probe = Engine::new(model_dir, row_budget, 1, max_len, SPEC_MAX_K + 1).expect("engine");
        let has_head = probe.mtp.is_some();
        drop(probe);
        if !has_head {
            // Distinguish "this checkpoint has no head" from "the head was
            // skipped because TENYAK_DFLASH is set" -- the latter is a
            // configuration choice, and silently skipping MTP coverage under
            // it would let a gate stay green while testing less.
            if tenyak_model::mtp_head_wanted() {
                println!("speculative: the checkpoint has no MTP head, skipped");
            } else {
                println!(
                    "speculative: MTP head NOT built (TENYAK_DFLASH is set, so Engine::new skipped it); \
                     MTP coverage SKIPPED -- set TENYAK_MTP=1 to keep it"
                );
            }
        } else {
            // one engine for every run (the real model fits only once)
            let mut eng = Some(Engine::new(model_dir, row_budget, 1, max_len, SPEC_MAX_K + 1).expect("engine"));
            let mut run = |p: &[u32], n: usize, k: usize, sampled: bool| -> (Vec<u32>, (u64, u64)) {
                let mut sc = Scheduler::new(eng.take().unwrap(), row_budget, prefill_chunk).expect("scheduler");
                sc.set_speculative(k);
                assert_eq!(sc.speculative(), k, "speculative k={k} was not enabled");
                let hooks: Option<Box<dyn RequestHooks>> = if sampled {
                    Some(Box::new(Seeded { state: 0x9E3779B97F4A7C15, temp: 1.5 }))
                } else {
                    None
                };
                let id = sc.submit_with(p.to_vec(), n, Vec::new(), None, Vec::new(), hooks).expect("submit");
                while !sc.is_idle() {
                    sc.step().expect("step");
                }
                let out = sc.take_finished().into_iter().find(|(i, _)| *i == id).map(|(_, v)| v).unwrap();
                let st = sc.spec_stats();
                eng = Some(sc.into_engine());
                (out, st)
            };
            let (mut steps, mut acc) = (0u64, 0u64);
            let pattern: Vec<u32> = (0..48).map(|i| (100 + (i % 12) * 7) as u32 % (vocab as u32 - 1)).collect();
            for (seed, len) in [(10usize, 5usize), (11, 19), (12, 1), (0, 0)] {
                let p = if len == 0 { pattern.clone() } else { prompt(seed, len, vocab) };
                for sampled in [false, true] {
                    let (want, _) = run(&p, 40, 0, sampled);
                    for k in [1usize, 3, 7] {
                        let (got, (s, a)) = run(&p, 40, k, sampled);
                        steps += s;
                        acc += a;
                        if got != want {
                            ok = false;
                            println!(
                                "FAIL speculative k={k} sampled={sampled} prompt {seed}: tokens differ\n  spec  {got:?}\n  plain {want:?}"
                            );
                        }
                    }
                }
            }
            // A random head (the tiny oracle) never has a draft accepted, so
            // only the rejection path runs there; the real checkpoint covers
            // acceptance.  Steps must have run either way.
            if steps == 0 {
                ok = false;
                println!("FAIL speculative: no speculative step ran");
            } else {
                println!("speculative: k=1/3/7, greedy and sampled, identical to plain decoding ({steps} steps, {acc} drafts accepted)");
            }
        }
    }
    if !dry {
        if let Ok(dir) = std::env::var("TENYAK_DFLASH") {
            let mut e = Engine::new(model_dir, row_budget, 1, max_len, SPEC_MAX_K + 1).expect("engine");
            e.enable_dflash(Path::new(&dir), tenyak_engine::dflash::MAX_BLOCK).expect("dflash");
            let mut eng = Some(e);
            let mut run = |p: &[u32], n: usize, spec: bool, sampled: bool| -> (Vec<u32>, (u64, u64)) {
                let mut sc = Scheduler::new(eng.take().unwrap(), row_budget, prefill_chunk).expect("scheduler");
                sc.set_speculative(spec as usize);
                assert_eq!(sc.speculative() > 0, spec, "DFlash2 speculation was not enabled");
                let hooks: Option<Box<dyn RequestHooks>> = if sampled {
                    Some(Box::new(Seeded { state: 0x9E3779B97F4A7C15, temp: 1.5 }))
                } else {
                    None
                };
                let id = sc.submit_with(p.to_vec(), n, Vec::new(), None, Vec::new(), hooks).expect("submit");
                while !sc.is_idle() {
                    sc.step().expect("step");
                }
                let out = sc.take_finished().into_iter().find(|(i, _)| *i == id).map(|(_, v)| v).unwrap();
                let st = sc.spec_stats();
                eng = Some(sc.into_engine());
                (out, st)
            };
            let (mut steps, mut acc) = (0u64, 0u64);
            let pattern: Vec<u32> = (0..48).map(|i| (100 + (i % 12) * 7) as u32 % (vocab as u32 - 1)).collect();
            for (seed, len) in [(10usize, 5usize), (11, 19), (12, 1), (0, 0)] {
                let p = if len == 0 { pattern.clone() } else { prompt(seed, len, vocab) };
                for sampled in [false, true] {
                    let (want, _) = run(&p, 40, false, sampled);
                    let (got, (s, a)) = run(&p, 40, true, sampled);
                    steps += s;
                    acc += a;
                    if got != want {
                        ok = false;
                        println!(
                            "FAIL dflash sampled={sampled} prompt {seed}: tokens differ\n  spec  {got:?}\n  plain {want:?}"
                        );
                    }
                }
            }
            if steps == 0 || acc == 0 {
                ok = false;
                println!("FAIL dflash: {steps} speculative steps, {acc} drafts accepted");
            } else {
                println!("dflash: greedy and sampled, identical to plain decoding ({steps} steps, {acc} drafts accepted)");
            }
        }
    }

    // ---- speculative decoding over several sequences at once ------------
    // Three requests submitted together (prefilled in shared chunks, then
    // decoded in one batch): every request's tokens with speculation on must
    // equal its tokens with it off.  Once every sequence is decoding, a step
    // is one verify carrying all of them, each with the draft rows the
    // planner gave it (up to SPEC_MAX_ROWS in all, the row-invariant range).
    // Runs for the MTP head, and for DFlash2 when `TENYAK_DFLASH` is set.
    if !dry {
        let dflash = std::env::var("TENYAK_DFLASH").ok();
        let mut drafters: Vec<Option<String>> = vec![None];
        if dflash.is_some() {
            drafters.push(dflash.clone());
        }
        for drafter in drafters {
            let mut e = Engine::new(model_dir, row_budget, slots, max_len, SPEC_MAX_ROWS).expect("engine");
            if e.mtp.is_none() && drafter.is_none() {
                println!("multi-sequence speculative: the checkpoint has no MTP head, skipped");
                continue;
            }
            if let Some(dir) = &drafter {
                e.enable_dflash(Path::new(dir), tenyak_engine::dflash::MAX_BLOCK).expect("dflash");
            }
            let name = if drafter.is_some() { "dflash" } else { "mtp" };
            let mut eng = Some(e);
            let mut run = |ps: &[Vec<u32>], n: usize, spec: bool, sampled: bool| -> (Vec<Vec<u32>>, (u64, u64)) {
                let mut sc = Scheduler::new(eng.take().unwrap(), row_budget, prefill_chunk).expect("scheduler");
                sc.set_speculative(spec as usize);
                let ids: Vec<u64> = ps
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let hooks: Option<Box<dyn RequestHooks>> = if sampled {
                            Some(Box::new(Seeded { state: 0x9E3779B97F4A7C15 ^ (i as u64 + 1), temp: 1.5 }))
                        } else {
                            None
                        };
                        sc.submit_with(p.clone(), n, Vec::new(), None, Vec::new(), hooks).expect("submit")
                    })
                    .collect();
                while !sc.is_idle() {
                    sc.step().expect("step");
                }
                let done = sc.take_finished();
                let outs = ids.iter().map(|id| done.iter().find(|(i, _)| i == id).map(|(_, v)| v.clone()).unwrap()).collect();
                let st = sc.spec_stats();
                eng = Some(sc.into_engine());
                (outs, st)
            };
            let pattern: Vec<u32> = (0..48).map(|i| (100 + (i % 12) * 7) as u32 % (vocab as u32 - 1)).collect();
            let sets: Vec<Vec<Vec<u32>>> = vec![
                vec![prompt(10, 5, vocab), prompt(11, 19, vocab), pattern.clone()],
                vec![prompt(12, 1, vocab), pattern.clone()],
            ];
            let (mut steps, mut acc) = (0u64, 0u64);
            for ps in &sets {
                for sampled in [false, true] {
                    let (want, _) = run(ps, 40, false, sampled);
                    let (got, (s, a)) = run(ps, 40, true, sampled);
                    steps += s;
                    acc += a;
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        if g != w {
                            ok = false;
                            println!("FAIL multi-sequence {name} sampled={sampled} request {i}: tokens differ\n  spec  {g:?}\n  plain {w:?}");
                        }
                    }
                }
            }
            if steps == 0 {
                ok = false;
                println!("FAIL multi-sequence {name}: no speculative step ran");
            } else {
                println!("multi-sequence speculative ({name}): 3 and 2 requests, greedy and sampled, identical to plain decoding ({steps} steps, {acc} drafts accepted)");
            }
        }
    }

    // ---- speculative decoding alongside a prefill ------------------------
    // While one request prefills, the others decode: `TENYAK_DECODE_STEPS`
    // steps of the decoders alone run between the steps that carry prefill
    // rows, and speculation is used in those (a step with prefill rows is too
    // expensive to give a decoder more than one token).  Plain and
    // speculative runs of the same requests must commit the same tokens, with
    // the interleave on and off: whether a step is decode-only does not
    // depend on speculation.  Controls: decode-only steps ran only with the
    // interleave on, and speculative steps ran.  (The interleave changes
    // which rows share a call, so on the real checkpoint its output may
    // differ from the non-interleaved one in a near tie; that is reported,
    // not failed.)
    if !dry {
        let dflash = std::env::var("TENYAK_DFLASH").ok();
        let mut drafters: Vec<Option<String>> = vec![None];
        if dflash.is_some() {
            drafters.push(dflash.clone());
        }
        for drafter in drafters {
            let mut e = Engine::new(model_dir, row_budget, slots, max_len, SPEC_MAX_ROWS).expect("engine");
            if e.mtp.is_none() && drafter.is_none() {
                println!("speculation alongside a prefill: the checkpoint has no MTP head, skipped");
                continue;
            }
            if let Some(dir) = &drafter {
                e.enable_dflash(Path::new(dir), tenyak_engine::dflash::MAX_BLOCK).expect("dflash");
            }
            let name = if drafter.is_some() { "dflash" } else { "mtp" };
            let mut eng = Some(e);
            let mut run = |ps: &[Vec<u32>], ns: &[usize], spec: bool, sampled: bool, interleave: bool| -> (Vec<Vec<u32>>, u64, u64, u64, u64) {
                std::env::set_var("TENYAK_DECODE_STEPS", if interleave { "1" } else { "0" });
                let mut sc = Scheduler::new(eng.take().unwrap(), row_budget, prefill_chunk).expect("scheduler");
                sc.set_speculative(spec as usize);
                let ids: Vec<u64> = ps
                    .iter()
                    .zip(ns)
                    .enumerate()
                    .map(|(i, (p, n))| {
                        let hooks: Option<Box<dyn RequestHooks>> = if sampled {
                            Some(Box::new(Seeded { state: 0x9E3779B97F4A7C15 ^ (i as u64 + 1), temp: 1.5 }))
                        } else {
                            None
                        };
                        sc.submit_with(p.clone(), *n, Vec::new(), None, Vec::new(), hooks).expect("submit")
                    })
                    .collect();
                // decode-only steps taken while the long prompt is still
                // being prefilled (before it emits its first token)
                let (mut decode_only, mut mixed, mut spec_while_prefilling) = (0u64, 0u64, 0u64);
                let mut prefilling = true;
                while !sc.is_idle() {
                    let before = sc.spec_stats().0;
                    let r = sc.step().expect("step");
                    if r.decoding > 0 && r.prefilling == 0 && prefilling {
                        decode_only += 1;
                        spec_while_prefilling += sc.spec_stats().0 - before;
                    }
                    if r.decoding > 0 && r.prefilling > 0 {
                        mixed += 1;
                    }
                    if prefilling && r.emitted.iter().any(|(id, _)| *id == ids[1]) {
                        prefilling = false;
                    }
                }
                let done = sc.take_finished();
                let outs = ids.iter().map(|id| done.iter().find(|(i, _)| i == id).map(|(_, v)| v.clone()).unwrap()).collect();
                let st = sc.spec_stats();
                eng = Some(sc.into_engine());
                (outs, spec_while_prefilling, decode_only, mixed, st.0)
            };
            let ps = vec![prompt(30, 5, vocab), prompt(31, 31, vocab), prompt(32, 9, vocab)];
            let ns = vec![40usize, 6, 24];
            let (mut steps, mut only_on, mut only_off, mut mixed) = (0u64, 0u64, 0u64, 0u64);
            for sampled in [false, true] {
                for interleave in [false, true] {
                    let (want, _, _, m0, _) = run(&ps, &ns, false, sampled, interleave);
                    let (got, s, d1, m1, all) = run(&ps, &ns, true, sampled, interleave);
                    steps += s;
                    mixed += m0.max(m1);
                    if all == 0 {
                        ok = false;
                        println!("FAIL alongside a prefill ({name}) sampled={sampled} interleave={interleave}: no speculative step ran");
                    }
                    if interleave {
                        only_on += d1;
                    } else {
                        only_off += d1;
                    }
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        if g != w {
                            ok = false;
                            println!(
                                "FAIL alongside a prefill ({name}) sampled={sampled} interleave={interleave} request {i}: tokens differ\n  spec  {g:?}\n  plain {w:?}"
                            );
                        }
                    }
                }
            }
            std::env::remove_var("TENYAK_DECODE_STEPS");
            if steps == 0 || only_on == 0 || only_off != 0 || mixed == 0 {
                ok = false;
                println!(
                    "FAIL alongside a prefill ({name}): {steps} speculative steps, {only_on} decode-only steps interleaved against {only_off} without, {mixed} mixed"
                );
            } else {
                println!(
                    "speculation alongside a prefill ({name}): greedy and sampled, identical to plain decoding with the interleave on and off ({steps} speculative steps taken while the long prompt prefilled; {only_on} decode-only steps interleaved against {only_off} without; {mixed} mixed)"
                );
            }
        }
    }

    // ---- error paths ---------------------------------------------------
    let engine = Engine::new(model_dir, row_budget, slots, max_len, slots).expect("engine");
    if Scheduler::new(engine, row_budget + 1, prefill_chunk).is_ok() {
        println!("FAIL: row_budget above max_tokens was accepted");
        ok = false;
    }
    let engine = Engine::new(model_dir, row_budget, slots, max_len, slots).expect("engine");
    if Scheduler::new(engine, 2, prefill_chunk).is_ok() {
        println!("FAIL: row_budget below the slot count was accepted");
        ok = false;
    }
    let engine = Engine::new(model_dir, row_budget, slots, max_len, slots).expect("engine");
    let mut sched = Scheduler::new(engine, row_budget, prefill_chunk).expect("scheduler");
    if sched.submit(vec![1, 2, 3], 4) != 0 {
        println!("FAIL: request ids are not sequential from 0");
        ok = false;
    }
    if sched.is_idle() {
        println!("FAIL: a queued request reported idle");
        ok = false;
    }

    if ok {
        println!("schedcheck: PASS");
    } else {
        println!("schedcheck: FAIL");
        std::process::exit(1);
    }
}

/// The `--invariants-smoke` driver: a scheduler whose invariants are checked
/// after every mutating call and every step.
struct Smoke {
    sc: Scheduler,
    steps: usize,
    checks: usize,
    violations: usize,
}

impl Smoke {
    fn check(&mut self, label: &str) {
        self.checks += 1;
        if let Err(err) = self.sc.check_invariants() {
            self.violations += 1;
            println!("violation step={} ({label}): {err}", self.steps);
        }
    }

    fn step(&mut self, label: &str) {
        self.steps += 1;
        if let Err(e) = self.sc.step() {
            println!("step error step={} ({label}): {e}", self.steps);
        }
        self.check(label);
    }

    fn drain(&mut self, label: &str, max: usize) {
        let mut n = 0usize;
        while !self.sc.is_idle() && n < max {
            self.step(label);
            n += 1;
        }
        // `step` already checked; only check again when nothing was stepped
        if n == 0 {
            self.check(label);
        }
    }
}

/// Drive a small scheduler through the prefix cache, the prefix store,
/// `n > 1` forks, cancels and a lowered pooled-KV budget, checking
/// `Scheduler::check_invariants` at every quiescent point.  Prints every
/// violation it finds and a summary line; never decides a pass or a fail.
fn run_invariants_smoke(model_dir: &Path, vocab: usize) {
    let mut engine = Engine::with_kv_cache(model_dir, 32, 3, 256, SPEC_MAX_ROWS, Some(64 << 20)).expect("engine");
    let unit = engine.kv_fresh(1);
    if unit > 0 {
        // nothing is mapped and no slot is in use, so the budget invariants
        // stay assertable
        engine.set_kv_budget(3 * unit).expect("budget");
    }
    let mut sc = Scheduler::new(engine, 16, 8).expect("scheduler");
    sc.enable_prefix_cache(PrefixConfig {
        checkpoints: 2,
        tail_min_prompt: 16,
        tail: 4,
        min_spacing: 16,
        min_split: 8,
        store_bytes: 16 << 20,
    })
    .expect("prefix cache");

    // token ids below 4 are BOS (0), EOS (1), image (2) and video (3)
    let smoke_prompt = |seed: usize, len: usize| -> Vec<u32> {
        let span = vocab.saturating_sub(4).max(1);
        (0..len).map(|i| (4 + (seed * 37 + i * 13) % span) as u32).collect()
    };
    let join = |a: Vec<u32>, b: Vec<u32>| -> Vec<u32> {
        let mut v = a;
        v.extend_from_slice(&b);
        v
    };

    let mut smoke = Smoke { sc, steps: 0, checks: 0, violations: 0 };

    // ---- phase 0: a fresh scheduler -----------------------------------
    smoke.check("init");

    // ---- phase 1: shared prefixes, misses, a store spill and a restore --
    let shared = smoke_prompt(1, 16);
    let p_a = join(shared.clone(), smoke_prompt(2, 8));
    let p_b = join(shared.clone(), smoke_prompt(3, 8));
    let p_m1 = smoke_prompt(10, 20);
    smoke.sc.submit_with(p_a, 4, Vec::new(), None, vec![16], None).expect("submit");
    smoke.check("phase1 submit a");
    smoke.sc.submit_with(p_b, 4, Vec::new(), None, vec![16], None).expect("submit");
    smoke.check("phase1 submit b");
    smoke.sc.submit_with(p_m1, 4, Vec::new(), None, Vec::new(), None).expect("submit");
    smoke.check("phase1 submit miss");
    smoke.drain("phase1", 64);

    for seed in [11usize, 12] {
        smoke
            .sc
            .submit_with(smoke_prompt(seed, 20), 3, Vec::new(), None, Vec::new(), None)
            .expect("submit");
        smoke.check("phase1 disjoint miss");
    }
    smoke.drain("phase1 spill", 64);

    let p_c = join(shared.clone(), smoke_prompt(4, 8));
    smoke.sc.submit_with(p_c, 3, Vec::new(), None, vec![16], None).expect("submit");
    smoke.check("phase1 restore");
    smoke.drain("phase1 restore", 64);

    // ---- phase 2: `n > 1` with more choices than slots ------------------
    let hooks: Vec<Option<Box<dyn RequestHooks>>> = (0..5).map(|_| None).collect();
    let p_n = join(shared, smoke_prompt(5, 8));
    smoke.sc.submit_n(p_n, 4, Vec::new(), None, vec![16], hooks).expect("submit_n");
    smoke.check("phase2 submit_n");
    smoke.drain("phase2", 64);

    // ---- phase 3: cancels, a queued one and a live one ------------------
    let mut ids = Vec::new();
    for seed in 20..24usize {
        ids.push(
            smoke
                .sc
                .submit_with(smoke_prompt(seed, 20), 5, Vec::new(), None, Vec::new(), None)
                .expect("submit"),
        );
        smoke.check("phase3 submit");
    }
    smoke.step("phase3 step");
    smoke.sc.cancel(ids[3]);
    smoke.check("phase3 cancel queued");
    smoke.sc.cancel(ids[0]);
    smoke.check("phase3 cancel live");
    smoke.drain("phase3", 64);

    // ---- phase 4: a KV budget lowered under running sequences -----------
    for seed in 30..33usize {
        smoke
            .sc
            .submit_with(smoke_prompt(seed, 24), 6, Vec::new(), None, Vec::new(), None)
            .expect("submit");
        smoke.check("phase4 submit");
    }
    smoke.step("phase4 step");
    let shrunk_before = smoke.sc.engine().kv_budget_shrunk();
    if unit > 0 {
        smoke.sc.engine_mut().set_kv_budget(unit).expect("budget");
        smoke.check("phase4 shrink");
    }
    let shrunk_after = smoke.sc.engine().kv_budget_shrunk();
    smoke.drain("phase4", 96);

    println!(
        "invariants-smoke: {} steps, {} checks, {} violations (kv_budget_shrunk: {shrunk_before} -> {shrunk_after})",
        smoke.steps, smoke.checks, smoke.violations
    );
}
