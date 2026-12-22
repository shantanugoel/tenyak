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
//! `TENYAK_CHECK=max-layers=n` stops the forward after `n` layers.  Without logits the
//! scheduler cannot sample, so the check then only verifies the row planning
//! (every sequence reaches its target length and the batch never exceeds the
//! budget).

use std::path::{Path, PathBuf};

use knobs::Ns;
use std::sync::{Arc, Mutex};

use tenyak_engine::checkkit;
use tenyak_engine::kvpool::KvPoolCorrupt;
use tenyak_engine::memplan::{layout::build_layout, meta::open_and_collect, GranularitySource};
use tenyak_engine::prefix::{CopyFault, PrefixConfig, PrefixCorrupt};
use tenyak_engine::prefixstore::StoreCorrupt;
use tenyak_engine::scheduler::{
    FinishReason, ForkFault, RequestHooks, SchedulerCorrupt, SPEC_MAX_K, SPEC_MAX_ROWS,
};
use tenyak_engine::state::{Qwen4StatePool, KV_PAD};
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

/// A request that repeats a script, except that every `every`-th token is the
/// model's own pick (greedy, or `pick`'s sample): the script gives prompt
/// lookup matches that are right most of the time, the model's tokens end each
/// run of them and depend on the logits, so a draft that is verified, rejected
/// and rolled back must leave the trunk (and the MTP head) exactly where plain
/// decoding would be, or the next pick differs.
struct Echo {
    script: Vec<u32>,
    every: usize,
    n: usize,
    pick: Option<Seeded>,
}
impl RequestHooks for Echo {
    fn sample(&mut self, row: &mut [f32]) -> u32 {
        let t = self.n;
        self.n += 1;
        if t % self.every != self.every - 1 {
            return self.script[t % self.script.len()];
        }
        match self.pick.as_mut() {
            Some(s) => s.sample(row),
            None => {
                let mut best = 0usize;
                for (i, &x) in row.iter().enumerate() {
                    if x > row[best] {
                        best = i;
                    }
                }
                best as u32
            }
        }
    }
    fn on_token(&mut self, _token: u32) -> bool {
        false
    }
    fn on_finish(&mut self, _tokens: &[u32], _reason: FinishReason) {}
}
use tenyak_model::ModelConfig;

fn prompt(seed: usize, len: usize, vocab: usize) -> Vec<u32> {
    (0..len).map(|i| ((seed * 977 + i * 13 + 3) % (vocab - 1)) as u32).collect()
}

/// The driver seed `--invariants` uses when none is given.
const DEFAULT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const INVARIANTS_KV_BUDGET_MIB: usize = 64;

/// `--seed <u64>` / `--seed=<u64>` after the model dir; decimal or `0x...`.
fn parse_seed(args: &[String]) -> u64 {
    let mut i = 2usize;
    while i < args.len() {
        let raw = if args[i] == "--seed" {
            i += 1;
            match args.get(i) {
                Some(v) => v.as_str(),
                None => {
                    eprintln!("--seed requires a u64 argument (decimal or 0x...)");
                    std::process::exit(2);
                }
            }
        } else if let Some(v) = args[i].strip_prefix("--seed=") {
            v
        } else {
            i += 1;
            continue;
        };
        let parsed = if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
            u64::from_str_radix(hex, 16)
        } else {
            raw.parse::<u64>()
        };
        return match parsed {
            Ok(s) => s,
            Err(e) => {
                eprintln!("invalid --seed {raw:?}: {e}");
                std::process::exit(2);
            }
        };
    }
    DEFAULT_SEED
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    let print_options = args.iter().any(|a| a == "--print-options");
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 2 {
        eprintln!("usage: schedcheck <model-dir> [--spec-only | --invariants [--seed <u64>] | --invariants-smoke]");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let cfg = ModelConfig::from_dir(model_dir).expect("config");
    let vocab = cfg.common.unpadded_vocab_size;

    // `--invariants-smoke`: drive the scheduler through the prefix cache, the
    // store, `n > 1` forks, cancels and a shrunk pooled KV budget, checking
    // `Scheduler::check_invariants` after every mutating call and every step.
    // Not part of the gate: it reports, it does not pass or fail.
    if args.iter().any(|a| a == "--invariants-smoke") {
        run_invariants_smoke(model_dir, vocab);
        return;
    }

    // `--invariants`: the red tests for the cancel / fork-slot / fork-KV-sizing
    // defects, then the negative controls and the seeded randomized driver.
    // Passes only when every section holds.
    if args.iter().any(|a| a == "--invariants") {
        let seed = parse_seed(&args);
        run_invariants(model_dir, &cfg, seed, print_options);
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
    let dry = knobs::ns::value(Ns::Check, "max-layers").is_some();
    // `--spec-only`: just the speculative section (the batched-vs-solo section
    // needs batch-invariant kernels, which the tiny model has and the real
    // checkpoint's T > 2 paths do not)
    let spec_only = args.iter().any(|a| a == "--spec-only");
    let mut ok = true;

    // ---- batched through the scheduler --------------------------------
    if !spec_only {
    let engine = checkkit::build(checkkit::options(model_dir, row_budget, slots, max_len, slots)).expect("engine");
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
            let engine = checkkit::build(checkkit::options(model_dir, row_budget, 1, max_len, 1)).expect("engine");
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
    // 16 rows; `rowinv` checks it tensor by tensor).  With
    // `--drafter dflash2` the same comparison runs for the DFlash2 drafter.
    // The positive control is that speculative steps ran.
    if !dry {
        let probe = checkkit::build(checkkit::options(model_dir, row_budget, 1, max_len, SPEC_MAX_K + 1)).expect("engine");
        let caps = probe.drafter_caps();
        let has_head = probe.mtp().is_some();
        drop(probe);
        if caps.max_k == 0 {
            let plan = checkkit::drafter(model_dir);
            if plan.head {
                println!("speculative: the checkpoint has no MTP head, skipped");
            } else if plan.dflash.is_some() {
                println!(
                    "speculative: MTP head NOT built (DFlash2 is planned without it); \
                     MTP coverage SKIPPED -- add --mtp-head to keep it"
                );
            } else {
                println!("speculative: no drafter planned (--drafter off), skipped");
            }
        } else if !has_head {
            let mut eng = Some(checkkit::build(checkkit::options(model_dir, row_budget, 1, max_len, SPEC_MAX_K + 1)).expect("engine"));
            let mut run = |p: &[u32], n: usize, spec: bool, sampled: bool| -> (Vec<u32>, (u64, u64)) {
                let mut sc = Scheduler::new(eng.take().unwrap(), row_budget, prefill_chunk).expect("scheduler");
                // the drafter's default depth, fixed or planned per step
                if !spec {
                    sc.set_speculative(0);
                }
                assert_eq!(sc.speculative() > 0, spec, "{} speculation was not enabled", caps.name);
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
                            "FAIL {} sampled={sampled} prompt {seed}: tokens differ\n  spec  {got:?}\n  plain {want:?}",
                            caps.name
                        );
                    }
                }
            }
            if steps == 0 {
                ok = false;
                println!("FAIL {}: no speculative step ran", caps.name);
            } else {
                println!(
                    "speculative ({}): k={}, greedy and sampled, identical to plain decoding ({steps} steps, {acc} drafts accepted)",
                    caps.name, caps.max_k
                );
            }
        } else {
            // one engine for every run (the real model fits only once)
            let mut eng = Some(checkkit::build(checkkit::options(model_dir, row_budget, 1, max_len, SPEC_MAX_K + 1)).expect("engine"));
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
        if let Some(dir) = checkkit::drafter(model_dir).dflash {
            let mut e = checkkit::build(checkkit::options(model_dir, row_budget, 1, max_len, SPEC_MAX_K + 1)).expect("engine");
            e.enable_dflash(Path::new(&dir), tenyak_engine::arch::qwen4::dflash::MAX_BLOCK).expect("dflash");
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
    // Runs for the MTP head, and for DFlash2 when `--drafter dflash2` is given.
    if !dry {
        let dflash = checkkit::drafter(model_dir).dflash;
        let mut drafters: Vec<Option<PathBuf>> = vec![None];
        if dflash.is_some() {
            drafters.push(dflash.clone());
        }
        for drafter in drafters {
            let mut e = checkkit::build(checkkit::options(model_dir, row_budget, slots, max_len, SPEC_MAX_ROWS)).expect("engine");
            let caps = e.drafter_caps();
            if caps.max_k == 0 && drafter.is_none() {
                println!("multi-sequence speculative: the checkpoint has no MTP head, skipped");
                continue;
            }
            if let Some(dir) = &drafter {
                e.enable_dflash(Path::new(dir), tenyak_engine::arch::qwen4::dflash::MAX_BLOCK).expect("dflash");
            }
            let name = if drafter.is_some() { "dflash" } else { caps.name };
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

    // ---- prompt lookup (#61), forced -------------------------------------
    // The scheduler verifies drafts taken from the request's own history
    // (`scheduler/lookup.rs`) in place of the drafter's, up to 16 rows of one
    // sequence.  A draft is a guess whatever its source: the committed tokens
    // must equal plain decoding's, greedy and sampled, one sequence alone and
    // two together (request 0 repeats a script except for every 11th token, which
    // is the model's own pick: matches that are right for a stretch and then not).  The reference is plain non-speculative decoding with
    // lookup off (whatever `TENYAK_LOOKUP` says); the other run speculates
    // with two drafts per sequence (the MTP head then writes a draft row of
    // its own: with one draft it writes none, and a rewind of the head's
    // rows never has anything to do) and `strong: 4` makes every match win
    // over the model's draft, `full_width` verifies the whole proposal, so
    // the wide verify, its rollback and the MTP head's rewind
    // (`SpecSeq::head_valid`) all run.  Controls: lookup drafts were
    // accepted, one sequence verified more than `SPEC_MAX_K + 1` rows in a
    // step, and (MTP) the head's rewind that `head_valid` alone requires ran
    // (`SpecTiming::head_rewinds`; with the rewind broken to `lens + acc` the
    // block fails, see impl-notes).  Runs for the MTP head, and for DFlash2
    // when `--drafter dflash2` is given.
    if !dry {
        let dflash = checkkit::drafter(model_dir).dflash;
        let mut drafters: Vec<Option<PathBuf>> = vec![None];
        if dflash.is_some() {
            drafters.push(dflash.clone());
        }
        if !tenyak_engine::scheduler::lookup_supported(cfg.common.arch) {
            println!("prompt lookup: not applicable: the model does not support it");
            drafters.clear();
        }
        for drafter in drafters {
            // one engine with 16 logits rows: a single-stream lookup verify
            // is clamped to `logits_rows - 1` drafts
            let mut e = checkkit::build(checkkit::options(model_dir, row_budget, slots, max_len, SPEC_MAX_ROWS)).expect("engine");
            let caps = e.drafter_caps();
            if caps.max_k == 0 && drafter.is_none() {
                println!("prompt lookup: no drafter, skipped");
                continue;
            }
            if let Some(dir) = &drafter {
                e.enable_dflash(Path::new(dir), tenyak_engine::arch::qwen4::dflash::MAX_BLOCK).expect("dflash");
            }
            let name = if drafter.is_some() { "dflash" } else { caps.name };
            let mut eng = Some(e);
            let forced = tenyak_engine::scheduler::LookupCfg {
                on: true,
                min: 4,
                k: 15,
                strong: 4,
                full_width: true,
            };
            // a text that repeats itself, so that matches exist from the start; request 0
            // goes on repeating it (`Echo`: all but every 11th token, so a lookup draft
            // is right for a stretch and then wrong), the others are the model's own
            let pattern: Vec<u32> = (0..12).map(|i| (100 + i * 7) as u32 % (vocab as u32 - 1)).collect();
            let rep: Vec<u32> = pattern.iter().cycle().take(36).cloned().collect();
            let mut run = |ps: &[Vec<u32>], n: usize, lookup: bool, sampled: bool| -> (Vec<Vec<u32>>, tenyak_engine::scheduler::SpecCounts, usize) {
                let mut e = eng.take().unwrap();
                e.reset_spec_timing();
                let mut sc = Scheduler::new(e, row_budget, prefill_chunk).expect("scheduler");
                // the reference: plain decoding, no lookup, whatever the environment says
                sc.set_speculative(if lookup { 2 } else { 0 });
                sc.set_lookup(if lookup { forced } else { tenyak_engine::scheduler::LookupCfg::OFF });
                let ids: Vec<u64> = ps
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let seeded = || Seeded { state: 0x9E3779B97F4A7C15 ^ (i as u64 + 1), temp: 0.7 };
                        let hooks: Option<Box<dyn RequestHooks>> = if i == 0 {
                            Some(Box::new(Echo { script: pattern.clone(), every: 11, n: 0, pick: sampled.then(seeded) }))
                        } else if sampled {
                            Some(Box::new(seeded()))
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
                let c = sc.spec_counts();
                let e = sc.into_engine();
                let rewinds = e.spec_timing().map_or(0, |t| t.head_rewinds);
                eng = Some(e);
                (outs, c, rewinds)
            };
            // one sequence alone (the single-stream verify, the head drafts 2) and
            // two (the multi-sequence verify, 2 drafts each), one of them without
            // a match so a lookup draft and a model draft share the step
            let sets: Vec<(&str, Vec<Vec<u32>>)> = vec![
                ("1 sequence", vec![rep.clone()]),
                ("2 sequences", vec![rep.clone(), prompt(11, 19, vocab)]),
            ];
            let mut rewinds = 0usize;
            for (what, ps) in &sets {
                for sampled in [false, true] {
                    let (want, _, _) = run(ps, 48, false, sampled);
                    let (got, c, rw) = run(ps, 48, true, sampled);
                    rewinds += rw;
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        if g != w {
                            ok = false;
                            println!("FAIL prompt lookup ({name}, {what}) sampled={sampled} request {i}: tokens differ\n  lookup {g:?}\n  plain  {w:?}");
                        }
                    }
                    let wide = if ps.len() == 1 { SPEC_MAX_K as u64 + 2 } else { 0 };
                    // request 0 repeats the script in every run, so lookup drafts exist and are
                    // accepted in all of them, and one sequence alone reaches the wide verify
                    if c.lookup_tokens == 0 || c.lookup_accepted == 0 || (ps.len() == 1 && c.lookup_max_rows < wide) {
                        ok = false;
                        println!(
                            "FAIL prompt lookup ({name}, {what}) sampled={sampled}: {} lookup drafts, {} tokens, {} accepted, at most {} rows in a step \
                             (the check must reach {} rows with one sequence)",
                            c.lookup_drafts, c.lookup_tokens, c.lookup_accepted, c.lookup_max_rows, wide
                        );
                    } else {
                        println!(
                            "prompt lookup ({name}, {what}, {}): identical to plain decoding ({} lookup drafts, {} tokens, {} accepted, up to {} rows)",
                            if sampled { "sampled" } else { "greedy" },
                            c.lookup_drafts, c.lookup_tokens, c.lookup_accepted, c.lookup_max_rows
                        );
                    }
                }
            }
            if drafter.is_none() && caps.needs_post_sync && rewinds == 0 {
                ok = false;
                println!("FAIL prompt lookup ({name}): the MTP head's rewind for a draft that was not its own never ran");
            } else if drafter.is_none() && caps.needs_post_sync {
                println!("prompt lookup ({name}): the head's rewind ran {rewinds} times");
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
        let dflash = checkkit::drafter(model_dir).dflash;
        let mut drafters: Vec<Option<PathBuf>> = vec![None];
        if dflash.is_some() {
            drafters.push(dflash.clone());
        }
        for drafter in drafters {
            let mut e = checkkit::build(checkkit::options(model_dir, row_budget, slots, max_len, SPEC_MAX_ROWS)).expect("engine");
            let caps = e.drafter_caps();
            if caps.max_k == 0 && drafter.is_none() {
                println!("speculation alongside a prefill: the checkpoint has no MTP head, skipped");
                continue;
            }
            if let Some(dir) = &drafter {
                e.enable_dflash(Path::new(dir), tenyak_engine::arch::qwen4::dflash::MAX_BLOCK).expect("dflash");
            }
            let name = if drafter.is_some() { "dflash" } else { caps.name };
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

    // ---- multi-speculation concurrency gate (#147) ---------------------
    // With 17 sequences, only the <=12 drain tail is in the row-invariant
    // multi-spec range with four spare rows.  Crossing 16->13->12->1 must
    // resume speculation and keep MTP state synchronized (spec == plain).
    // With a prefill in flight, the decode-only dispatch must speculate with
    // 12 decoders and not with 13.
    if !dry && !spec_only {
        let e = checkkit::build(checkkit::options(model_dir, 64, 17, 64, 17)).expect("engine");
        let caps = e.drafter_caps();
        if caps.max_k == 0 {
            println!("multi-spec concurrency gate: the checkpoint has no drafter, skipped");
        } else {
            let mut eng = Some(e);
            let mut run_drain = |spec: bool| -> (Vec<Vec<u32>>, u64, u64, bool, bool) {
                let mut sc = Scheduler::new(eng.take().unwrap(), 64, 64).expect("scheduler");
                sc.set_speculative(spec as usize);
                let ps: Vec<Vec<u32>> = (0..17).map(|i| prompt(40 + i, 2, vocab)).collect();
                let ids: Vec<u64> = ps.iter().enumerate().map(|(i, p)| sc.submit(p.clone(), 20 - i)).collect();
                let (mut lo, mut hi, mut saw12, mut saw1) = (0u64, 0u64, false, false);
                while !sc.is_idle() {
                    let before = sc.spec_stats().0;
                    let live = sc.running();
                    sc.step().expect("drain step");
                    let ds = sc.spec_stats().0 - before;
                    if live <= 12 {
                        if live == 12 && ds > 0 {
                            saw12 = true;
                        }
                        lo += ds;
                    } else {
                        hi += ds;
                    }
                    if live == 1 && ds > 0 {
                        saw1 = true;
                    }
                }
                let done = sc.take_finished();
                let outs = ids.iter().map(|id| done.iter().find(|(i, _)| i == id).map(|(_, v)| v.clone()).unwrap()).collect();
                eng = Some(sc.into_engine());
                (outs, lo, hi, saw12, saw1)
            };
            let (want, _, _, _, _) = run_drain(false);
            let (got, lo, hi, saw12, saw1) = run_drain(true);
            if got != want || lo == 0 || hi != 0 || !saw12 || !saw1 {
                ok = false;
                println!(
                    "FAIL multi-spec drain gate: lo_steps={lo} hi_steps={hi} saw_live12={saw12} saw_live1={saw1} tokens_equal={}",
                    got == want
                );
            } else {
                println!("multi-spec concurrency gate: drain 16->13->12->1 resumes speculation (lo={lo}, hi={hi}) and equals plain decoding");
            }

            let mut run_side = |decoders: usize| -> (u64, u64) {
                std::env::set_var("TENYAK_DECODE_STEPS", "1");
                let mut sc = Scheduler::new(eng.take().unwrap(), 32, 4).expect("scheduler");
                sc.set_speculative(1);
                for i in 0..decoders {
                    sc.submit(prompt(70 + i, 2, vocab), 24);
                }
                let long = sc.submit(prompt(60, 24, vocab), 1);
                let (mut decode_only, mut spec) = (0u64, 0u64);
                let mut prefilling = true;
                while !sc.is_idle() {
                    let before = sc.spec_stats().0;
                    let r = sc.step().expect("mixed step");
                    if prefilling && r.decoding > 0 && r.prefilling == 0 {
                        decode_only += 1;
                        spec += sc.spec_stats().0 - before;
                    }
                    if prefilling && r.emitted.iter().any(|(id, _)| *id == long) {
                        prefilling = false;
                    }
                }
                eng = Some(sc.into_engine());
                std::env::remove_var("TENYAK_DECODE_STEPS");
                (spec, decode_only)
            };
            let (s12, d12) = run_side(12);
            let (s13, d13) = run_side(13);
            if s12 == 0 || d12 == 0 || s13 != 0 || d13 == 0 {
                ok = false;
                println!(
                    "FAIL multi-spec alongside prefill gate: 12 decoders spec={s12} decode_only={d12}; 13 decoders spec={s13} decode_only={d13}"
                );
            } else {
                println!(
                    "multi-spec concurrency gate: alongside prefill, 12 decoders speculate ({s12} steps) and 13 do not ({s13} steps)"
                );
            }
            drop(eng);
        }
    }

    // ---- error paths ---------------------------------------------------
    let engine = checkkit::build(checkkit::options(model_dir, row_budget, slots, max_len, slots)).expect("engine");
    if Scheduler::new(engine, row_budget + 1, prefill_chunk).is_ok() {
        println!("FAIL: row_budget above max_tokens was accepted");
        ok = false;
    }
    let engine = checkkit::build(checkkit::options(model_dir, row_budget, slots, max_len, slots)).expect("engine");
    if Scheduler::new(engine, 2, prefill_chunk).is_ok() {
        println!("FAIL: row_budget below the slot count was accepted");
        ok = false;
    }
    let engine = checkkit::build(checkkit::options(model_dir, row_budget, slots, max_len, slots)).expect("engine");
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
    let mut engine = checkkit::build(checkkit::options(model_dir, 32, 3, 256, SPEC_MAX_ROWS).kv_pool(Some(64 << 20))).expect("engine");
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
        // reply snapshots on, so the invariants and the pooled-KV budget see
        // them and the rolling drop
        reply_every: 4,
        ..PrefixConfig::default()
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

    // ---- phase 5: the per-slot KV floor (#136), with an n > 1 fork and
    // the KvFloorReserved negative control on a fresh scheduler -----------
    if unit > 0 {
        let max_len = smoke.sc.engine().max_len();
        let rows = (max_len / 2).max(1);
        let eng = checkkit::build(checkkit::options(model_dir, 32, 3, max_len, SPEC_MAX_ROWS).kv_pool(Some(64 << 20)))
            .expect("phase5 engine");
        let floor_bytes = eng.kv_fresh(rows);
        let mut fs = Smoke {
            sc: Scheduler::new(eng, 16, 8).expect("phase5 scheduler"),
            steps: 0,
            checks: 0,
            violations: 0,
        };
        // T11: 0, >= max_len and an insufficient budget are refused
        for (name, bad) in [("rows 0", 0usize), ("rows max_len", max_len)] {
            if fs.sc.set_kv_floor(bad).is_ok() {
                fs.violations += 1;
                println!("violation phase5: set_kv_floor({name}) was accepted");
            }
        }
        fs.sc.engine_mut().set_kv_budget((3 * floor_bytes).saturating_sub(1)).expect("phase5 small budget");
        if fs.sc.set_kv_floor(rows).is_ok() {
            fs.violations += 1;
            println!("violation phase5: set_kv_floor below slots*floor was accepted");
        }
        fs.sc.engine_mut().set_kv_budget(3 * floor_bytes).expect("phase5 budget");
        match fs.sc.set_kv_floor(rows) {
            Ok(()) => {
                fs.check("phase5 floor set");
                let fhooks: Vec<Option<Box<dyn RequestHooks>>> = (0..3).map(|_| None).collect();
                fs.sc
                    .submit_n(smoke_prompt(40, 24), 5, Vec::new(), None, vec![16], fhooks)
                    .expect("phase5 submit_n");
                fs.check("phase5 submit_n");
                fs.drain("phase5 fork", 96);
                let before = fs.sc.check_invariants();
                if before.is_err() {
                    fs.violations += 1;
                    println!("violation phase5: {before:?}");
                }
                match fs.sc.corrupt_for_test(SchedulerCorrupt::KvFloorReserved) {
                    Ok(undo) => {
                        let err = fs.sc.check_invariants();
                        if !matches!(&err, Err(e) if e.contains("kv-floor-reserved")) {
                            fs.violations += 1;
                            println!("violation phase5 negative: expected kv-floor-reserved, got {err:?}");
                        }
                        fs.sc.restore_for_test(undo);
                        fs.check("phase5 restored");
                    }
                    Err(e) => {
                        fs.violations += 1;
                        println!("violation phase5 negative setup: {e}");
                    }
                }
                println!("invariants-smoke floor: rows={rows} reserved=floor_slot");
            }
            Err(e) => {
                fs.violations += 1;
                println!("violation phase5 floor setup: {e}");
            }
        }
        smoke.checks += fs.checks;
        smoke.violations += fs.violations;
    }

    println!(
        "invariants-smoke: {} steps, {} checks, {} violations (kv_budget_shrunk: {shrunk_before} -> {shrunk_after})",
        smoke.steps, smoke.checks, smoke.violations
    );
}

fn invariant_kv_unit(model_dir: &Path) -> Result<u64, String> {
    let spec = checkkit::options(model_dir, 32, 3, 16384, SPEC_MAX_ROWS)
        .kv_pool(Some(INVARIANTS_KV_BUDGET_MIB << 20))
        .resolve()?;
    let granularity = tenyak_cuda::VmmRange::granularity() as u64;
    let req = spec.plan_request(granularity, GranularitySource::Driver);
    let (_, inputs) = open_and_collect(model_dir, spec.model(), &req)?;
    let layout = build_layout(&inputs, false).map_err(|e| e.to_string())?;
    Ok(layout.kv_slot.expect("pooled KV plan").bytes_at(1))
}

/// `--invariants`: the red tests behind the cancel, fork-slot and fork-KV-sizing
/// defects.  Every section asserts; a violation prints a `FAIL` line and the
/// run ends `schedcheck: FAIL`.
fn run_invariants(model_dir: &Path, cfg: &ModelConfig, seed: u64, print_options: bool) {
    let vocab = cfg.common.unpadded_vocab_size;
    // Every section below samples tokens, which a model stopped early cannot
    // produce.  Fail with a message instead of panicking deep in the scheduler.
    if knobs::ns::value(Ns::Check, "max-layers").is_some() {
        println!(
            "invariants: TENYAK_CHECK=max-layers stops the forward before any logits, so --invariants \
             cannot sample; unset it (the default schedcheck path plans rows in dry-run mode instead)"
        );
        println!("schedcheck: FAIL");
        std::process::exit(1);
    }

    if !print_options {
        let kv_unit = invariant_kv_unit(model_dir).unwrap_or_else(|err| {
            eprintln!("schedcheck --invariants: cannot plan KV allocation: {err}");
            std::process::exit(1);
        });
        if kv_unit > (INVARIANTS_KV_BUDGET_MIB as u64) << 20 {
            let unit_mib = kv_unit as f64 / (1 << 20) as f64;
            eprintln!(
                "schedcheck --invariants: KV allocation unit {unit_mib:.2} MiB exceeds the {INVARIANTS_KV_BUDGET_MIB} MiB check budget"
            );
            std::process::exit(1);
        }
    }

    let no_eos_hooks = |n: usize| no_eos_hooks_for(vocab, n);
    let inv_prompt = |seed: usize, len: usize| inv_prompt_for(vocab, seed, len);

    let mut fails = 0usize;
    macro_rules! fail {
        ($($arg:tt)*) => {{
            println!("FAIL {}", format!($($arg)*));
            fails += 1;
        }};
    }
    // `TENYAK_DEBUG=inv-trace`: print the scheduler's shape after every step.
    let trace = knobs::ns::flag(Ns::Debug, "inv-trace");
    let geom = |sc: &Scheduler, label: &str| {
        if trace {
            let in_use: Vec<bool> = (0..sc.engine().slots()).map(|s| sc.engine().is_slot_in_use(s)).collect();
            println!(
                "trace {label}: running={} waiting={} waiting_choices={} is_idle={} in_use={:?}",
                sc.running(),
                sc.waiting(),
                sc.waiting_choices(),
                sc.is_idle(),
                in_use,
            );
        }
    };

    // ---- section 1: a cancelled waiting choice frees its group ----------
    // One 2-slot dense engine, reused across 1a/1b/1c.
    let mut sec_fails = fails;
    let p = inv_prompt(1, 12);
    let mut eng = checkkit::build(checkkit::options(model_dir, 16, 2, 256, SPEC_MAX_ROWS)).expect("section 1 engine");

    // 1a: a saved `ForkSnap` is held and nothing is live.
    {
        let mut sc = Scheduler::new(eng, 16, 8).expect("scheduler");
        let ids = sc.submit_n(p.clone(), 2, Vec::new(), None, Vec::new(), no_eos_hooks(4)).expect("submit_n");
        sc.step().expect("1a step 1");
        geom(&sc, "1a after step 1");
        sc.step().expect("1a step 2");
        geom(&sc, "1a after step 2");
        if !(sc.running() == 0 && sc.waiting() == 0 && sc.waiting_choices() == 2) {
            fail!(
                "1a: the geometry is not the intended one (running={}, waiting={}, waiting_choices={})",
                sc.running(),
                sc.waiting(),
                sc.waiting_choices()
            );
        } else {
            sc.cancel(ids[2]);
            sc.cancel(ids[3]);
            if let Err(e) = sc.check_invariants() {
                fail!("1a: {e}");
            }
            if !sc.is_idle() {
                fail!("1a: the scheduler is not idle after cancelling every waiting choice");
            }
        }
        eng = sc.into_engine();
    }

    // 1b: `snap_due` is set and nothing has been saved yet.
    {
        let mut sc = Scheduler::new(eng, 16, 8).expect("scheduler");
        let ids = sc.submit_n(p.clone(), 2, Vec::new(), None, Vec::new(), no_eos_hooks(4)).expect("submit_n");
        sc.step().expect("1b step 1");
        geom(&sc, "1b after step 1");
        if sc.waiting_choices() != 2 {
            fail!("1b: the geometry is not the intended one (waiting_choices={})", sc.waiting_choices());
        } else {
            sc.cancel(ids[2]);
            sc.cancel(ids[3]);
            if let Err(e) = sc.check_invariants() {
                fail!("1b: {e}");
            }
            sc.step().expect("1b step 2");
            geom(&sc, "1b after step 2");
            if !sc.is_idle() {
                fail!("1b: the scheduler is not idle after the next step");
            }
            if let Err(e) = sc.check_invariants() {
                fail!("1b, after the next step: {e}");
            }
        }
        eng = sc.into_engine();
    }

    // 1c: the group has no fork point yet (nothing has stepped).
    {
        let mut sc = Scheduler::new(eng, 16, 8).expect("scheduler");
        let ids = sc.submit_n(p.clone(), 2, Vec::new(), None, Vec::new(), no_eos_hooks(4)).expect("submit_n");
        sc.cancel(ids[1]);
        sc.cancel(ids[2]);
        sc.cancel(ids[3]);
        if let Err(e) = sc.check_invariants() {
            fail!("1c: {e}");
        }
        sc.cancel(ids[0]);
        if !sc.is_idle() {
            fail!("1c: the scheduler is not idle after cancelling every choice");
        }
        if let Err(e) = sc.check_invariants() {
            fail!("1c, after cancelling the queued parent: {e}");
        }
        drop(sc);
    }
    if fails == sec_fails {
        println!("invariants: a cancelled waiting choice frees its group: snap, snap_due, and pre-fork cases ok");
    }

    // ---- section 2: a forked choice is not preempted at its first step --
    let page = tenyak_cuda::VmmRange::granularity();
    assert!(page > 0, "the CUDA virtual memory API is not available");
    let dtype = checkkit::effective_kv_dtype(cfg);
    let row = Qwen4StatePool::kv_row_bytes_for_model(cfg, dtype).expect("kv row");
    let rows_per_page = page / row;
    let pos = rows_per_page - KV_PAD - 4;
    let max_len = (2 * rows_per_page).max(16384);
    let mut engine =
        checkkit::build(checkkit::options(model_dir, 4096, 2, max_len, SPEC_MAX_ROWS).kv_pool(Some(128 << 20)).kv_dtype(dtype)).expect("fork-sizing engine");
    let fit = engine.kv_fresh(pos);
    let grown = engine.kv_fresh(pos + SPEC_MAX_K + 1);
    assert!(fit > 0 && grown > fit, "pos={pos} must straddle a KV page boundary (fit={fit}, grown={grown})");
    let budget = 2 * fit;
    assert!(
        budget >= grown && budget < fit + grown,
        "budget={budget} must lie in [max(2*fit, grown), fit+grown) (fit={fit}, grown={grown})"
    );
    engine.set_kv_budget(budget).expect("budget");
    assert!(!engine.kv_budget_shrunk(), "setting budget with no slots in use must not mark kv_budget_shrunk");
    let mut sc = Scheduler::new(engine, 2048, 2048).expect("scheduler");
    let ids = sc
        .submit_n(inv_prompt(2, pos), 3, Vec::new(), None, Vec::new(), no_eos_hooks(2))
        .expect("submit_n");
    let mut steps = 0usize;
    let mut violations: Vec<String> = Vec::new();
    while !sc.is_idle() && steps < 64 {
        sc.step().expect("section 2 step");
        steps += 1;
        geom(&sc, &format!("section 2 after step {steps}"));
        if let Err(e) = sc.check_invariants() {
            violations.push(format!("step {steps}: {e}"));
        }
    }
    let done = sc.take_finished();
    let mut bad = Vec::new();
    if !sc.is_idle() {
        bad.push(format!("the scheduler is not idle after {steps} steps"));
    }
    if sc.engine().kv_budget_shrunk() {
        bad.push("kv_budget_shrunk is set".to_string());
    }
    let counts = sc.kv_counts();
    if counts.preemptions != 0 {
        bad.push(format!("preemptions == {}", counts.preemptions));
    }
    if counts.unfit != 0 {
        bad.push(format!("unfit == {}", counts.unfit));
    }
    for &id in &ids {
        match done.iter().find(|(i, _)| *i == id) {
            Some((_, t)) if t.len() == 3 => {}
            Some((_, t)) => bad.push(format!("request {id} finished with {} tokens, not 3", t.len())),
            None => bad.push(format!("request {id} never finished")),
        }
    }
    if let Err(e) = sc.check_invariants() {
        bad.push(format!("final check_invariants: {e}"));
    }
    for v in &violations {
        bad.push(format!("invariant during the run: {v}"));
    }
    for b in &bad {
        fail!("section 2: {b}");
    }
    if bad.is_empty() {
        println!(
            "invariants: a forked choice is not preempted at its first step: pos={pos}, budget={:.1} MiB, 0 preemptions (ok)",
            budget as f64 / 1048576.0
        );
    }
    drop(sc);

    // ---- section 2b: prompt lookup's wide verify stays inside backed KV pages
    // A pooled KV cache backs `SPEC_MAX_K + 1` rows ahead of every decoder
    // (`kv_grow`); a lookup draft of up to 15 tokens goes past that only where
    // the pages are already backed (`Scheduler::lookup_width`, `kv_need`).  The
    // request sits `8` rows below the end of its first page set, so a 16-row
    // verify would map the next one.  With a budget of one page set that is
    // "KV cache budget exhausted" and a failed step; with room for two it is a
    // verify wider than `SPEC_MAX_K + 1` rows before the pages are backed.
    // Controls: lookup drafts ran, no step failed, the narrow verifies stayed
    // narrow, and the wide ones ran once the second page set was backed.  The
    // sampler always picks the same token (`NoEos`), so every draft that
    // repeats it is accepted whole and the output is known.
    {
        let pos = rows_per_page - KV_PAD - 8;
        let n_new = 40usize;
        let mut prompt = inv_prompt(5, pos - 8);
        prompt.extend(std::iter::repeat_n(8u32, 8)); // `NoEos`'s token for request 0
        let forced = tenyak_engine::scheduler::LookupCfg {
            on: true,
            min: 4,
            k: 15,
            strong: 4,
            full_width: true,
        };
        let applicable = tenyak_engine::scheduler::lookup_supported(cfg.common.arch);
        if !applicable {
            println!("invariants: lookup at the KV page boundary: not applicable: the model does not support it");
        }
        for (label, sets) in [("one page set", 1usize), ("two page sets", 2usize)] {
            if !applicable {
                break;
            }
            let mut engine =
                checkkit::build(checkkit::options(model_dir, 4096, 2, max_len, SPEC_MAX_ROWS).kv_pool(Some(128 << 20)).kv_dtype(dtype)).expect("2b engine");
            if engine.drafter_caps().max_k == 0 {
                println!("invariants: lookup at the KV page boundary: no drafter, skipped");
                break;
            }
            let fit = engine.kv_fresh(pos + SPEC_MAX_K + 1);
            let wide = engine.kv_fresh(pos + SPEC_MAX_ROWS);
            assert!(
                fit > 0 && engine.kv_fresh(pos) == fit && wide > fit,
                "pos={pos} must lie 8 rows below a KV page boundary (fit={fit}, wide={wide})"
            );
            engine.set_kv_budget(sets * fit).expect("2b budget");
            let mut sc = Scheduler::new(engine, 2048, 2048).expect("scheduler");
            sc.set_speculative(2);
            sc.set_lookup(forced);
            let hooks = no_eos_hooks(1).pop().unwrap();
            let id = sc.submit_with(prompt.clone(), n_new, Vec::new(), None, Vec::new(), hooks).expect("submit");
            let mut bad: Vec<String> = Vec::new();
            let mut steps = 0usize;
            while !sc.is_idle() && steps < 64 {
                steps += 1;
                if let Err(e) = sc.step() {
                    bad.push(format!("step {steps} failed: {e}"));
                    break;
                }
            }
            let c = sc.spec_counts();
            let done = sc.take_finished();
            let got = done.iter().find(|(i, _)| *i == id).map(|(_, v)| v.clone()).unwrap_or_default();
            let narrow = SPEC_MAX_K as u64 + 1;
            if c.lookup_drafts == 0 {
                bad.push("no lookup draft ran".to_string());
            }
            if got.iter().any(|&t| t != 8) {
                bad.push(format!("tokens are not the sampler's: {got:?}"));
            }
            if sets == 1 {
                // the second page set can never be backed: the request ends there by length
                if c.lookup_max_rows > narrow {
                    bad.push(format!("a lookup verify of {} rows ran with one page set (at most {narrow} are backed)", c.lookup_max_rows));
                }
                if got.is_empty() {
                    bad.push("no token was committed".to_string());
                }
            } else {
                if got.len() != n_new {
                    bad.push(format!("{} tokens, not {n_new}", got.len()));
                }
                if c.lookup_max_rows <= narrow {
                    bad.push(format!("no wide lookup verify ran once the pages were backed (at most {} rows)", c.lookup_max_rows));
                }
                if sc.kv_counts().unfit != 0 || sc.kv_counts().preemptions != 0 {
                    bad.push(format!("unfit {} / preemptions {}", sc.kv_counts().unfit, sc.kv_counts().preemptions));
                }
            }
            if let Err(e) = sc.check_invariants() {
                bad.push(format!("check_invariants: {e}"));
            }
            for b in &bad {
                fail!("section 2b ({label}): {b}");
            }
            if bad.is_empty() {
                println!(
                    "invariants: prompt lookup at a KV page boundary ({label}): {} tokens in {steps} steps, {} lookup drafts, up to {} rows (ok)",
                    got.len(), c.lookup_drafts, c.lookup_max_rows
                );
            }
        }
    }

    // ---- section 3: a failed fork frees its slot ------------------------
    sec_fails = fails;
    // Each fault case starts with a fresh 2-slot dense engine so 3b
    // cannot inherit any state left by 3a's failed fork.
    let p3 = inv_prompt(3, 8);
    for (label, fault) in [("3a", ForkFault::SkipRunning), ("3b", ForkFault::None)] {
        let engine = checkkit::build(checkkit::options(model_dir, 16, 2, 256, SPEC_MAX_ROWS)).expect("section 3 engine");
        let mut sc = Scheduler::new(engine, 16, 8).expect("scheduler");
        sc.set_fork_fault(fault);
        sc.engine().set_copy_fault(CopyFault::Nth { call: 1, after: 0 });
        let ids = sc.submit_n(p3.clone(), 2, Vec::new(), None, Vec::new(), no_eos_hooks(2)).expect("submit_n");
        let r = sc.step();
        geom(&sc, &format!("{label} after the failing step"));
        match &r {
            Err(e) if e.contains("copy_prefix: injected failure after 0 of") => {}
            Err(e) => fail!("{label}: the step failed with an unexpected error: {e}"),
            Ok(_) => fail!("{label}: the step succeeded; the injected copy fault did not fire"),
        }
        if sc.engine().is_slot_in_use(1) {
            fail!("{label}: slot 1 is still in use after the failed fork");
        }
        if !sc.is_active(ids[1]) {
            fail!("{label}: choice {} is no longer active after the failed fork", ids[1]);
        }
        if let Err(e) = sc.check_invariants() {
            fail!("{label}: {e}");
        }
        let mut n = 0usize;
        let mut violations: Vec<String> = Vec::new();
        while !sc.is_idle() && n < 32 {
            if let Err(e) = sc.step() {
                violations.push(format!("step {}: {e}", n + 1));
            }
            n += 1;
            if let Err(e) = sc.check_invariants() {
                violations.push(format!("step {n}: {e}"));
            }
        }
        let done = sc.take_finished();
        if !sc.is_idle() {
            fail!("{label}: the scheduler is not idle after {n} steps");
        }
        for &id in &ids {
            if !done.iter().any(|(i, _)| *i == id) {
                fail!("{label}: request {id} never finished");
            }
        }
        for v in &violations {
            fail!("{label}: {v}");
        }
    }
    if fails == sec_fails {
        println!("invariants: a failed fork frees its slot: SkipRunning and fork_sequence freed slot 1 and kept choice 1 (ok)");
    }

    // ---- section 4: a deferred choice does not livelock on an empty engine ----
    // 4a is the original case; 4b and 4c cover the two other ways `admit_forks`
    // can be left with a choice it can never start (the `fork_fallback` on a
    // budget lowered under the group, and the `[src, dst]` retry that evicts a
    // sibling idle slot of the group).  Every loop below is hard-capped.
    //
    // Section 2's budget (`2 * fit`) covers `grown`, so a deferred choice's
    // `kv_need(dst, pos + SPEC_MAX_K + 1)` always fits.  Ordinary admission
    // clamps its headroom check with `.min(budget)`, so with a budget in
    // `[fit, grown)` it still admits a prompt of `pos` tokens -- and a
    // deferred choice then asks for the *unclamped* need, which the budget can
    // never hold.  Once the parent is gone `pending` and `live` are both
    // empty, slot 0 keeps its pages for the waiting choice's rows, `kv_room`
    // can never succeed and `admit_forks` breaks: `is_idle()` would never
    // become true.  Hard-capped at 64 steps, every one of them an empty step,
    // so this can never hang under the GPU lease.
    let pos4 = rows_per_page - KV_PAD - 4;
    let max_len4 = (2 * rows_per_page).max(16384);
    let mut engine4 =
        checkkit::build(checkkit::options(model_dir, 4096, 2, max_len4, SPEC_MAX_ROWS).kv_pool(Some(128 << 20)).kv_dtype(dtype)).expect("livelock engine");
    let fit4 = engine4.kv_fresh(pos4);
    let grown4 = engine4.kv_fresh(pos4 + SPEC_MAX_K + 1);
    assert!(fit4 > 0 && grown4 > fit4, "pos={pos4} must straddle a KV page boundary (fit={fit4}, grown={grown4})");
    let budget4 = fit4 + (grown4 - fit4) / 2;
    assert!(
        budget4 >= fit4 && budget4 < grown4,
        "budget={budget4} must lie in [fit, grown) (fit={fit4}, grown={grown4})"
    );
    engine4.set_kv_budget(budget4).expect("budget");
    assert!(!engine4.kv_budget_shrunk(), "setting budget with no slots in use must not mark kv_budget_shrunk");
    let mut sc4 = Scheduler::new(engine4, 2048, 2048).expect("scheduler");
    // `max_new_tokens` 1: the parent ends with the call that consumed its
    // prompt, so nothing is live when the deferred choice is considered.
    let ids4 = sc4
        .submit_n(inv_prompt(4, pos4), 1, Vec::new(), None, Vec::new(), no_eos_hooks(2))
        .expect("submit_n");
    let mut steps4 = 0usize;
    let mut violations4: Vec<String> = Vec::new();
    while !sc4.is_idle() && steps4 < 64 {
        sc4.step().expect("section 4 step");
        steps4 += 1;
        geom(&sc4, &format!("section 4 after step {steps4}"));
        if let Err(e) = sc4.check_invariants() {
            violations4.push(format!("step {steps4}: {e}"));
        }
    }
    let done4 = sc4.take_finished();
    let mut bad4 = Vec::new();
    if !sc4.is_idle() {
        bad4.push(format!("still not idle after {steps4} steps (admit_forks livelock)"));
    }
    if sc4.engine().kv_budget_shrunk() {
        bad4.push("kv_budget_shrunk is set".to_string());
    }
    let counts4 = sc4.kv_counts();
    if counts4.preemptions != 0 {
        bad4.push(format!("preemptions == {}", counts4.preemptions));
    }
    if counts4.unfit != 0 {
        bad4.push(format!("unfit == {}", counts4.unfit));
    }
    for &id in &ids4 {
        match done4.iter().find(|(i, _)| *i == id) {
            Some((_, t)) if t.len() == 1 => {}
            Some((_, t)) => bad4.push(format!("request {id} finished with {} tokens, not 1", t.len())),
            None => bad4.push(format!("request {id} never finished")),
        }
    }
    if let Err(e) = sc4.check_invariants() {
        bad4.push(format!("final check_invariants: {e}"));
    }
    for v in &violations4 {
        bad4.push(format!("invariant during the run: {v}"));
    }
    for b in &bad4 {
        fail!("section 4: {b}");
    }
    if bad4.is_empty() {
        println!(
            "invariants: a deferred choice does not livelock on an empty engine: pos={pos4}, budget={:.1} MiB, idle in {steps4} steps, 0 preemptions (ok)",
            budget4 as f64 / 1048576.0
        );
    }
    drop(sc4);

    // ---- 4b: the budget was lowered under the group, so the prompt itself no
    // longer fits: `admit_forks` must fall back instead of waiting forever ----
    // `Engine::set_kv_budget` (through `sc4b.engine_mut()`) drops the budget
    // strictly under `kv_fresh(pos)`, the only quantity Trap 2 compares it
    // with, so the waiting choice can never be forked.  Without `fork_fallback`
    // the outcome depends on `dst`: slot 0 already holds `pos` mapped here, so
    // `kv_need(0, pos) == 0`, admission walks past the `need > 0` guard and
    // admits the choice in place past the lowered budget (`unfit == 0`, one
    // token instead of none); with an unmapped `dst` it would wait forever.
    let mut engine4b = checkkit::build(checkkit::options(model_dir, 4096, 2, max_len4, SPEC_MAX_ROWS).kv_pool(Some(128 << 20)).kv_dtype(dtype))
        .expect("4b engine");
    let fit4b = engine4b.kv_fresh(pos4);
    assert!(fit4b > 0, "pos={pos4} must need a KV page (fit={fit4b})");
    let budget4b = 2 * fit4b;
    engine4b.set_kv_budget(budget4b).expect("4b budget");
    assert!(!engine4b.kv_budget_shrunk(), "setting budget with no slots in use must not mark kv_budget_shrunk");
    let mut sc4b = Scheduler::new(engine4b, 2048, 2048).expect("4b scheduler");
    // `max_new_tokens` 1: the parent ends with the call that consumed its
    // prompt, so nothing is live when the deferred choice is considered.
    let ids4b = sc4b
        .submit_n(inv_prompt(41, pos4), 1, Vec::new(), None, Vec::new(), no_eos_hooks(2))
        .expect("4b submit_n");
    let geometry4b = |sc: &Scheduler| sc.running() == 0 && sc.waiting() == 0 && sc.waiting_choices() == 1;
    let mut setup4b = 0usize;
    let mut steps4b = 0usize;
    let mut violations4b: Vec<String> = Vec::new();
    while !geometry4b(&sc4b) && setup4b < 64 {
        sc4b.step().expect("4b setup step");
        setup4b += 1;
        geom(&sc4b, &format!("4b after setup step {setup4b}"));
        if let Err(e) = sc4b.check_invariants() {
            violations4b.push(format!("setup step {setup4b}: {e}"));
        }
    }
    let mut bad4b: Vec<String> = Vec::new();
    let reached4b = geometry4b(&sc4b);
    if !reached4b {
        bad4b.push(format!(
            "the parent was never reaped with choice 1 still waiting after {setup4b} steps (running={}, waiting={}, waiting_choices={})",
            sc4b.running(),
            sc4b.waiting(),
            sc4b.waiting_choices()
        ));
    }
    // strictly below `kv_fresh(pos)`: Trap 2's comparison, and nothing else
    if reached4b {
        let lowered = fit4b / 2;
        assert!(lowered > 0 && lowered < fit4b, "the lowered budget {lowered} must lie in (0, fit={fit4b})");
        sc4b.engine_mut().set_kv_budget(lowered).expect("4b lowered budget");
        while !sc4b.is_idle() && steps4b < 64 {
            sc4b.step().expect("4b step");
            steps4b += 1;
            geom(&sc4b, &format!("4b after step {steps4b}"));
            if let Err(e) = sc4b.check_invariants() {
                violations4b.push(format!("step {steps4b}: {e}"));
            }
        }
    }
    let done4b = sc4b.take_finished();
    if !sc4b.is_idle() {
        bad4b.push(format!("still not idle after {steps4b} steps (admit_forks livelock)"));
    }
    if !sc4b.engine().kv_budget_shrunk() {
        bad4b.push("kv_budget_shrunk is not set after lowering the budget below kv_used".to_string());
    }
    let counts4b = sc4b.kv_counts();
    if counts4b.unfit != 1 {
        bad4b.push(format!("unfit == {}, not 1", counts4b.unfit));
    }
    match done4b.iter().find(|(i, _)| *i == ids4b[0]) {
        Some((_, t)) if t.len() == 1 => {}
        Some((_, t)) => bad4b.push(format!("request {} finished with {} tokens, not 1", ids4b[0], t.len())),
        None => bad4b.push(format!("request {} never finished", ids4b[0])),
    }
    match done4b.iter().find(|(i, _)| *i == ids4b[1]) {
        Some((_, t)) if t.is_empty() => {}
        Some((_, t)) => bad4b.push(format!("request {} finished with {} tokens, not 0", ids4b[1], t.len())),
        None => bad4b.push(format!("request {} never finished", ids4b[1])),
    }
    if let Err(e) = sc4b.check_invariants() {
        bad4b.push(format!("final check_invariants: {e}"));
    }
    for v in &violations4b {
        bad4b.push(format!("invariant during the run: {v}"));
    }
    for b in &bad4b {
        fail!("4b: {b}");
    }
    if bad4b.is_empty() {
        println!(
            "invariants: a lowered KV budget falls back instead of waiting forever: pos={pos4}, budget {:.1} -> {:.1} MiB, idle in {steps4b} steps, unfit=1 (ok)",
            budget4b as f64 / 1048576.0,
            (fit4b / 2) as f64 / 1048576.0
        );
    }
    drop(sc4b);

    // ---- 4c: both slots are free again but still hold the group's rows, so
    // `kv_room` must evict the sibling idle slot (`[src, dst]`) to start ------
    // No shrink here: the budget is exactly `fit + grown`, so the whole budget
    // is mapped once the parent and choice 1 are reaped and `kv_free == 0`.
    // `kv_room(need, &protect)` protects every slot of the group and can never
    // succeed; only the `[src, dst]` retry (which may evict slot 1, whose rows
    // choice 2 does not need) makes room.
    let mut engine4c = checkkit::build(checkkit::options(model_dir, 4096, 2, max_len4, SPEC_MAX_ROWS).kv_pool(Some(128 << 20)).kv_dtype(dtype))
        .expect("4c engine");
    let fit4c = engine4c.kv_fresh(pos4);
    let grown4c = engine4c.kv_fresh(pos4 + SPEC_MAX_K + 1);
    assert!(fit4c > 0 && grown4c > fit4c, "pos={pos4} must straddle a KV page boundary (fit={fit4c}, grown={grown4c})");
    let budget4c = fit4c + grown4c;
    assert!(
        engine4c.kv_fresh(pos4 + SPEC_MAX_K + 1) <= budget4c,
        "budget={budget4c} must cover the unclamped need so target == end (grown={grown4c})"
    );
    engine4c.set_kv_budget(budget4c).expect("4c budget");
    assert!(!engine4c.kv_budget_shrunk(), "setting budget with no slots in use must not mark kv_budget_shrunk");
    let mut sc4c = Scheduler::new(engine4c, 2048, 2048).expect("4c scheduler");
    let ids4c = sc4c
        .submit_n(inv_prompt(42, pos4), 2, Vec::new(), None, Vec::new(), no_eos_hooks(3))
        .expect("4c submit_n");
    let mut steps4c = 0usize;
    let mut violations4c: Vec<String> = Vec::new();
    let mut bad4c: Vec<String> = Vec::new();
    // the prompt is consumed, choice 1 forks at once onto slot 1, choice 2 waits
    // (how many steps that takes depends on the VMM granularity, so drive it by
    // the geometry rather than a fixed count)
    let geometry4c = |sc: &Scheduler| sc.running() == 2 && sc.waiting_choices() == 1;
    let mut setup4c = 0usize;
    while !geometry4c(&sc4c) && setup4c < 64 {
        sc4c.step().expect("4c setup step");
        setup4c += 1;
        steps4c += 1;
        geom(&sc4c, &format!("4c after setup step {steps4c}"));
        if let Err(e) = sc4c.check_invariants() {
            violations4c.push(format!("setup step {steps4c}: {e}"));
        }
    }
    let reached4c = geometry4c(&sc4c);
    if !reached4c {
        bad4c.push(format!(
            "the geometry is not the intended one after {setup4c} setup steps (running={}, waiting_choices={})",
            sc4c.running(),
            sc4c.waiting_choices()
        ));
    }
    if reached4c {
        // the parent ends without growing slot 0, so slot 0 keeps exactly `fit`
        sc4c.cancel(ids4c[0]);
        sc4c.step().expect("4c reap step");
        steps4c += 1;
        geom(&sc4c, "4c after the reap step");
        if let Err(e) = sc4c.check_invariants() {
            violations4c.push(format!("reap step: {e}"));
        }
        let mut run4c = 0usize;
        while !sc4c.is_idle() && run4c < 64 {
            sc4c.step().expect("4c step");
            run4c += 1;
            steps4c += 1;
            geom(&sc4c, &format!("4c after step {run4c}"));
            if let Err(e) = sc4c.check_invariants() {
                violations4c.push(format!("step {run4c}: {e}"));
            }
        }
        let done4c = sc4c.take_finished();
        if !sc4c.is_idle() {
            bad4c.push(format!("still not idle after {run4c} steps (admit_forks livelock)"));
        }
        if sc4c.engine().kv_budget_shrunk() {
            bad4c.push("kv_budget_shrunk is set".to_string());
        }
        let counts4c = sc4c.kv_counts();
        if counts4c.evictions < 1 {
            bad4c.push(format!("evictions == {}, not >= 1", counts4c.evictions));
        }
        if counts4c.preemptions != 0 {
            bad4c.push(format!("preemptions == {}", counts4c.preemptions));
        }
        if counts4c.unfit != 0 {
            bad4c.push(format!("unfit == {}", counts4c.unfit));
        }
        for &id in &ids4c[1..] {
            match done4c.iter().find(|(i, _)| *i == id) {
                Some((_, t)) if t.len() == 2 => {}
                Some((_, t)) => bad4c.push(format!("request {id} finished with {} tokens, not 2", t.len())),
                None => bad4c.push(format!("request {id} never finished")),
            }
        }
        if let Err(e) = sc4c.check_invariants() {
            bad4c.push(format!("final check_invariants: {e}"));
        }
        for v in &violations4c {
            bad4c.push(format!("invariant during the run: {v}"));
        }
        if bad4c.is_empty() {
            println!(
                "invariants: a sibling idle slot is evicted to start a waiting choice: pos={pos4}, budget={:.1} MiB, idle in {steps4c} steps, {} evictions, 0 preemptions (ok)",
                budget4c as f64 / 1048576.0,
                counts4c.evictions
            );
        }
    }
    for b in &bad4c {
        fail!("4c: {b}");
    }
    drop(sc4c);

    // ---- section 5: a running prefill whose reservation no longer fits ----
    // `kv_grow` builds `wants` from decoders alone and then asks
    // `kv_room(0, &[])`, whose need is `kv_reserved()`: the pages a prefilling
    // sequence was promised at admission and has not mapped yet.  A budget
    // lowered under a *running* prefill therefore leaves `kv_room` failing with
    // nothing for the decoder arm to end (`ended == 0`); before G6c the
    // fallback returned `Ok(())` there and the prefill went on to the
    // forward's `kv_ensure`, which failed the whole step.  This is the
    // deterministic geometry for that arm: one request, alone (`alive == 1`, so
    // `kv_grow` cannot preempt its way out), whose multi-chunk prefill spans a
    // second KV page, lowered between two of its prefill calls.  The gated
    // default seed of the randomized driver does not reach it.
    let len5 = rows_per_page - KV_PAD + 1;
    let max_len5 = (2 * rows_per_page).max(16384);
    let mut engine5 = checkkit::build(checkkit::options(model_dir, 4096, 2, max_len5, SPEC_MAX_ROWS).kv_pool(Some(128 << 20)).kv_dtype(dtype))
        .expect("5 engine");
    // `len5 + KV_PAD` is one row past a page boundary, so the prompt needs a
    // second page that the first prefill call cannot have mapped
    let fit5 = engine5.kv_fresh(len5);
    let below5 = engine5.kv_fresh(len5 - 1);
    let mut bad5: Vec<String> = Vec::new();
    let mut violations5: Vec<String> = Vec::new();
    if !(fit5 > 0 && fit5 > below5) {
        bad5.push(format!(
            "len={len5} must straddle a KV page boundary (kv_fresh={fit5}, one row shorter={below5})"
        ));
    }
    let budget5 = 2 * fit5;
    engine5.set_kv_budget(budget5).expect("5 budget");
    assert!(!engine5.kv_budget_shrunk(), "setting budget with no slots in use must not mark kv_budget_shrunk");
    let mut sc5 = Scheduler::new(engine5, 2048, 2048).expect("5 scheduler");
    let reason5: Arc<Mutex<Option<FinishReason>>> = Arc::new(Mutex::new(None));
    let id5 = sc5
        .submit_with(
            inv_prompt(5, len5),
            4,
            Vec::new(),
            None,
            Vec::new(),
            Some(Box::new(ReasonRecorder(Arc::clone(&reason5))) as Box<dyn RequestHooks>),
        )
        .expect("5 submit");
    // One prefill call: with no decoder live the chunk is `row_budget` rows,
    // so the prompt is far from consumed, and the call maps the next call's
    // pages while it runs (`kv_map_ahead`) -- what is left is reserved only.
    match sc5.step() {
        Ok(_) => {}
        Err(e) => bad5.push(format!("setup step: {e}")),
    }
    geom(&sc5, "5 after the setup step");
    if let Err(e) = sc5.check_invariants() {
        violations5.push(format!("setup step: {e}"));
    }

    // ---- the precondition, asserted before the budget is lowered ---------
    let in_use5: Vec<usize> = (0..sc5.engine().slots()).filter(|&s| sc5.engine().is_slot_in_use(s)).collect();
    let mut pre5: Vec<String> = Vec::new();
    if sc5.running() != 1 {
        pre5.push(format!("running == {}, not 1", sc5.running()));
    }
    if sc5.waiting() != 0 || sc5.waiting_choices() != 0 {
        pre5.push(format!(
            "waiting == {} and waiting_choices == {}, not 0 and 0",
            sc5.waiting(),
            sc5.waiting_choices()
        ));
    }
    if sc5.is_idle() {
        pre5.push("the scheduler is idle".to_string());
    }
    let slot5 = match in_use5.as_slice() {
        [slot] => Some(*slot),
        _ => {
            pre5.push(format!("the in-use slots are {in_use5:?}, not exactly one"));
            None
        }
    };
    // `Scheduler::kv_reserved` is private; it is the sum over live prefilling
    // sequences of `engine.kv_need(slot, prompt_len.min(max_len))`, so with
    // this one prefilling sequence the term below *is* the whole reservation.
    let reserved5 = slot5.map_or(0, |s| sc5.engine().kv_need(s, len5.min(max_len5)));
    if let Some(s) = slot5 {
        let fed5 = sc5.engine().seq_len(s);
        if fed5 >= len5 {
            pre5.push(format!("slot {s} has fed {fed5} rows, so the {len5} token prompt is already consumed"));
        }
        // the first token is sampled only by the call that consumes the whole
        // prompt, so an empty output means the sequence is still prefilling
        match sc5.output(id5) {
            Some([]) => {}
            Some(t) => pre5.push(format!("request {id5} already generated {} tokens", t.len())),
            None => pre5.push(format!("request {id5} is not live")),
        }
        if reserved5 == 0 {
            pre5.push(format!("kv_need(slot {s}, {len5}) == 0: the whole reservation is already mapped"));
        }
        for o in 0..sc5.engine().slots() {
            let held = sc5.engine().kv_slot_bytes(o);
            if o != s && held > 0 {
                pre5.push(format!("idle slot {o} holds {held} bytes, so kv_room could evict its way out"));
            }
        }
    }
    let reached5 = pre5.is_empty();
    for p in &pre5 {
        bad5.push(format!("the precondition was never reached: {p}"));
    }

    if reached5 {
        let used5 = sc5.engine().kv_used();
        // short of `kv_used() + kv_reserved()`: `kv_room(0, &[])` cannot make
        // room (no idle slot holds a page), so `kv_grow` reaches the
        // `ended == 0` arm with a lone prefilling sequence
        let lowered5 = used5 + reserved5 / 2;
        assert!(
            lowered5 < used5 + reserved5,
            "the lowered budget {lowered5} must be short of {used5} mapped + {reserved5} reserved"
        );
        assert!(lowered5 < budget5, "the lowered budget {lowered5} must be below the budget {budget5}");
        sc5.engine_mut().set_kv_budget(lowered5).expect("5 lowered budget");
        if !sc5.engine().kv_budget_shrunk() {
            bad5.push("kv_budget_shrunk is not set after lowering the budget under a running prefill".to_string());
        }
        let unfit_before5 = sc5.kv_counts().unfit;
        let mut step_err5: Option<String> = None;
        let mut run5 = 0usize;
        while !sc5.is_idle() && run5 < 64 {
            match sc5.step() {
                Ok(_) => {}
                Err(e) => {
                    step_err5 = Some(format!("step {}: {e}", run5 + 1));
                    break;
                }
            }
            run5 += 1;
            geom(&sc5, &format!("5 after step {run5}"));
            if let Err(e) = sc5.check_invariants() {
                violations5.push(format!("step {run5}: {e}"));
            }
        }
        if let Some(e) = &step_err5 {
            bad5.push(format!("the step failed: {e}"));
        }
        if run5 >= 64 {
            bad5.push(format!("hit the hard cap of 64 steps (idle={})", sc5.is_idle()));
        }
        if !sc5.is_idle() {
            bad5.push(format!("still not idle after {run5} steps"));
        }
        let done5 = sc5.take_finished();
        let counts5 = sc5.kv_counts();
        if counts5.unfit != unfit_before5 + 1 {
            bad5.push(format!("unfit == {}, not {}", counts5.unfit, unfit_before5 + 1));
        }
        if counts5.preemptions != 0 {
            bad5.push(format!("preemptions == {}", counts5.preemptions));
        }
        if counts5.evictions != 0 {
            bad5.push(format!("evictions == {}", counts5.evictions));
        }
        match done5.iter().find(|(i, _)| *i == id5) {
            Some((_, t)) if t.is_empty() => {}
            Some((_, t)) => bad5.push(format!("request {id5} finished with {} tokens, not 0", t.len())),
            None => bad5.push(format!("request {id5} never finished")),
        }
        if done5.len() != 1 {
            bad5.push(format!("{} requests finished, not 1", done5.len()));
        }
        let ended5 = *reason5.lock().expect("reason recorder lock");
        match ended5 {
            Some(FinishReason::Length) => {}
            Some(r) => bad5.push(format!("request {id5} ended with {r:?}, not Length")),
            None => bad5.push(format!("request {id5} never fired on_finish")),
        }
        let still_in_use: Vec<bool> = (0..sc5.engine().slots()).map(|s| sc5.engine().is_slot_in_use(s)).collect();
        if still_in_use.iter().any(|&u| u) {
            bad5.push(format!("a slot is still in use after the request ended: {:?}", still_in_use));
        }
        if let Err(e) = sc5.check_invariants() {
            bad5.push(format!("final check_invariants: {e}"));
        }
        if bad5.is_empty() {
            println!(
                "invariants: a running prefill whose reservation no longer fits ends instead of failing the step: len={len5}, budget {:.1} -> {:.1} MiB, {:.1} MiB mapped + {:.1} MiB reserved, idle in {run5} steps, unfit=1, 0 preemptions (ok)",
                budget5 as f64 / 1048576.0,
                lowered5 as f64 / 1048576.0,
                used5 as f64 / 1048576.0,
                reserved5 as f64 / 1048576.0
            );
        }
    }
    for v in &violations5 {
        bad5.push(format!("invariant during the run: {v}"));
    }
    for b in &bad5 {
        fail!("5: {b}");
    }
    drop(sc5);

    // ---- section 6b: the per-slot KV floor (#136) ----------------------
    let floor_fails = run_floor_block(model_dir, vocab);
    fails += floor_fails;

    // ---- section 7: the negative controls -----------------------------
    // Every corruptor breaks one invariant on one pooled 3-slot engine and
    // undoes itself, so the next control starts from a clean state.
    let (engine7, neg_fails) = run_negative_controls(model_dir, cfg, vocab);

    // ---- section 8: the seeded randomized driver ----------------------
    // Runs on the engine the negative controls handed back: every slot
    // released, nothing mapped, kv_budget_shrunk still false.
    let (drv_fails, final_line) = run_randomized_driver(engine7, vocab, seed, rows_per_page);

    fails += neg_fails + drv_fails;
    // ---- section 10: the live-memory KV growth guard (#185) --------------
    let guard_fails = run_guard_block(model_dir, vocab);
    if guard_fails > 0 {
        fail!("10: {guard_fails} guard checks failed");
    } else {
        println!("invariants: guard block passed");
    }

    if fails == 0 {
        println!("invariants: all sections passed");
    }
    println!("{final_line}");
    if fails == 0 {
        println!("schedcheck: PASS");
    } else {
        println!("schedcheck: FAIL");
        std::process::exit(1);
    }
}

/// #185 guard block: pooled growth under the live mem guard override levels,
/// a queued request that waits on live room and resumes, and an n > 1 fork
/// under the guard.  Uses the test pin so both levels run in one process.
fn run_guard_block(model_dir: &Path, vocab: usize) -> usize {
    use tenyak_engine::memguard::{KV_HARD_FLOOR, OPTIONAL_FLOOR};
    let page = 2u64 << 20;
    let high = OPTIONAL_FLOOR + ((INVARIANTS_KV_BUDGET_MIB as u64) << 20);
    let mut fails = 0usize;
    let mk_sc = || -> Scheduler {
        let mut eng = checkkit::build(checkkit::options(model_dir, 32, 3, 16384, SPEC_MAX_ROWS).kv_pool(Some(64 << 20)))
            .expect("guard engine");
        if eng.kv_fresh(1) > 0 {
            let unit = eng.kv_fresh(1);
            eng.set_kv_budget(unit * 3).expect("guard budget");
        }
        eng.set_kv_live_for_test(Some(high));
        Scheduler::new(eng, 32, 32).expect("guard scheduler")
    };

    // A: growth just under soft releases idle pages and continues without
    // preemption; the request crosses a KV page boundary so the soft guard
    // actually runs and must evict an idle slot's cached pages.
    let mut sc = {
        let mut eng = checkkit::build(checkkit::options(model_dir, 1024, 3, 16384, SPEC_MAX_ROWS).kv_pool(Some(64 << 20)))
            .expect("guard A engine");
        let unit = eng.kv_fresh(1);
        if unit > 0 {
            eng.set_kv_budget(unit * 3).expect("guard A budget");
        }
        eng.set_kv_live_for_test(Some(high));
        Scheduler::new(eng, 1024, 1024).expect("guard A scheduler")
    };
    let ml = sc.engine().max_len();
    let base_fresh = sc.engine().kv_fresh(1);
    let mut lo = 1usize;
    let mut hi = ml;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if sc.engine().kv_fresh(mid) > base_fresh { hi = mid; } else { lo = mid + 1; }
    }
    // Start the boundary request first (slot 0), then a short request in
    // another slot that finishes and keeps its cached pages in an idle slot.
    let prompt_len = lo.saturating_sub(5).max(2);
    let p2 = inv_prompt_for(vocab, 12, prompt_len);
    let p2_id = sc.submit_with(p2, 8, Vec::new(), None, Vec::new(), Some(Box::new(NoEos(8))))
        .expect("guard A submit boundary");
    let r0 = sc.step().expect("guard A admit boundary");
    let p1 = inv_prompt_for(vocab, 11, 32);
    let p1_id = sc
        .submit_with(p1, 1, Vec::new(), None, Vec::new(), Some(Box::new(NoEos(8))))
        .expect("guard A submit short");
    let mut wait_short = 0usize;
    while sc.is_active(p1_id) && wait_short < 16 {
        sc.step().expect("guard A short steps");
        wait_short += 1;
    }
    let dbg_p2_active = sc.is_active(p2_id);
    let dbg_r0_rows = r0.rows;
    let dbg_lo = lo;
    let idle_pages = sc.engine().kv_used();
    sc.engine_mut().set_kv_live_for_test(Some(OPTIONAL_FLOOR - page));
    let before = sc.kv_counts();
    let mut rows = 0usize;
    let mut err = None;
    let mut steps = 0usize;
    while !sc.is_idle() && steps < 128 {
        match sc.step() {
            Ok(r) => rows += r.rows,
            Err(e) => {
                err = Some(e);
                break;
            }
        }
        steps += 1;
    }
    let after = sc.kv_counts();
    if err.is_some() || after.preemptions != before.preemptions || rows == 0 || !sc.is_idle()
        || after.evictions <= before.evictions
    {
        fails += 1;
        println!(
            "FAIL guard soft-1page: err={err:?} rows={rows} evictions={}->{} preemptions={}->{} idle={} steps={steps} running={} waiting={} used={} lo={dbg_lo} wait_short={wait_short} p2_active={dbg_p2_active} r0_rows={dbg_r0_rows}",
            before.evictions, after.evictions, before.preemptions, after.preemptions, !sc.is_idle(),
            sc.running(), sc.waiting(), sc.engine().kv_used()
        );
    } else {
        println!(
            "guard soft-1page: rows={rows} idle_pages={idle_pages} evictions={} preemptions=0 (ok)",
            after.evictions - before.evictions
        );
    }
    drop(sc);

    // B: hard + 1 page: a running prefill whose next page would cross the
    // hard floor ends with Length before mapping, never errors.
    let mut sc = mk_sc();
    let ml = sc.engine().max_len();
    let base = sc.engine().kv_fresh(1);
    let mut lo = 1usize;
    let mut hi = ml;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if sc.engine().kv_fresh(mid) > base {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    if sc.engine().kv_fresh(lo) == base {
        fails += 1;
        println!("FAIL guard hard+1page: the tiny model has no second KV page at max_len {ml}");
    } else {
        let prompt_len = lo;
        sc.submit_with(
            inv_prompt_for(vocab, 21, prompt_len),
            lo.min(8),
            Vec::new(),
            None,
            Vec::new(),
            Some(Box::new(NoEos(8))),
        )
        .expect("guard B submit");
        sc.step().expect("guard B prefill first chunk");
        sc.engine_mut().set_kv_live_for_test(Some(KV_HARD_FLOOR + page));
        let before = sc.kv_counts();
        let mut err = None;
        let mut steps = 0usize;
        let mut rows_seen = 0usize;
        while !sc.is_idle() && steps < 64 {
            match sc.step() {
                Ok(r) => rows_seen += r.rows,
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
            steps += 1;
        }
        let after = sc.kv_counts();
        if err.is_some() || !sc.is_idle() || (after.preemptions == before.preemptions && after.unfit == before.unfit) {
            fails += 1;
            println!(
                "FAIL guard hard+1page: err={err:?} idle={} preemptions={}->{} unfit={}->{} steps={steps} rows={rows_seen} prompt_len={prompt_len}",
                !sc.is_idle(),
                before.preemptions,
                after.preemptions,
                before.unfit,
                after.unfit,
            );
        } else {
            println!(
                "guard hard+1page: steps={steps} preemptions={} unfit={} (ok)",
                after.preemptions - before.preemptions,
                after.unfit - before.unfit
            );
        }
    }
    drop(sc);

    // C: a queued request waits on live room (kv_waiting, rows == 0) and
    // resumes once memory recovers.
    let mut sc = mk_sc();
    sc.engine_mut().set_kv_live_for_test(Some(0));
    sc.submit_with(
        inv_prompt_for(vocab, 31, 16),
        4,
        Vec::new(),
        None,
        Vec::new(),
        Some(Box::new(NoEos(8))),
    )
    .expect("guard C submit");
    match sc.step() {
        Ok(r) if r.rows == 0 && r.kv_waiting => {
            sc.engine_mut().set_kv_live_for_test(Some(high));
            match sc.step() {
                Ok(r2) if r2.rows > 0 && !r2.kv_waiting => {
                    println!("guard wait/resume: waiting rows=0 kv_waiting=true then rows={} kv_waiting=false (ok)", r2.rows);
                }
                other => {
                    fails += 1;
                    println!("FAIL guard resume: {other:?}");
                }
            }
        }
        other => {
            fails += 1;
            println!("FAIL guard wait: {other:?}");
        }
    }
    while !sc.is_idle() {
        if let Err(e) = sc.step() {
            fails += 1;
            println!("FAIL guard wait drain: {e}");
            break;
        }
    }
    drop(sc);

    // D: an n > 1 fork group under the live guard completes.
    let mut sc = mk_sc();
    let hooks = no_eos_hooks_for(vocab, 3);
    sc.submit_n(inv_prompt_for(vocab, 41, 16), 4, Vec::new(), None, Vec::new(), hooks)
        .expect("guard D submit_n");
    let mut steps = 0usize;
    while !sc.is_idle() && steps < 128 {
        if let Err(e) = sc.step() {
            fails += 1;
            println!("FAIL guard fork: {e}");
            break;
        }
        steps += 1;
    }
    if !sc.is_idle() {
        fails += 1;
        println!("FAIL guard fork: not idle after {steps} steps");
    } else {
        println!("guard fork n=3: steps={steps} preemptions={} (ok)", sc.kv_counts().preemptions);
    }
    drop(sc);

    // E: a waiting fork group, with live and pending empty, waits on the
    // soft level (rows == 0, kv_waiting) and admits once memory recovers.
    {
        let first_change = {
            let mut eng = checkkit::build(checkkit::options(model_dir, 1024, 2, 16384, SPEC_MAX_ROWS).kv_pool(Some(64 << 20)))
                .expect("guard E engine");
            let unit = eng.kv_fresh(1);
            eng.set_kv_budget(unit * 3).expect("guard E budget");
            eng.set_kv_live_for_test(Some(high));
            let ml = eng.max_len();
            let base = eng.kv_fresh(1);
            let mut lo = 1usize;
            let mut hi = ml;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if eng.kv_fresh(mid) > base { hi = mid; } else { lo = mid + 1; }
            }
            let mut sc = Scheduler::new(eng, 1024, 1024).expect("guard E scheduler");
            let hooks = no_eos_hooks_for(vocab, 2);
            // prompt length just below the page change: prefill maps only the
            // first page, and pos + SPEC_MAX_K + 1 needs the next page.
            let prompt_len = lo.saturating_sub(8).max(2);
            sc.submit_n(inv_prompt_for(vocab, 61, prompt_len), 1, Vec::new(), None, Vec::new(), hooks)
                .expect("guard E submit_n");
            // admit and prefill the first chunk at high memory
            sc.step().expect("guard E first step");
            sc.engine_mut().set_kv_live_for_test(Some(0));
            let mut waiting_seen = false;
            let mut err = None;
            let mut steps = 0usize;
            while steps < 128 {
                match sc.step() {
                    Ok(r) => {
                        if r.rows == 0 && r.kv_waiting
                            && sc.running() == 0
                            && sc.waiting() == 0
                            && sc.waiting_choices() > 0
                        {
                            waiting_seen = true;
                            break;
                        }
                    }
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
                steps += 1;
            }
            if !waiting_seen || err.is_some() {
                fails += 1;
                println!("FAIL guard fork-wait: waiting_seen={waiting_seen} err={err:?} steps={steps} running={} waiting={} choices={}",
                    sc.running(), sc.waiting(), sc.waiting_choices());
            } else {
                sc.engine_mut().set_kv_live_for_test(Some(high));
                match sc.step() {
                    Ok(r) if (r.rows > 0 || !r.emitted.is_empty()) && !r.kv_waiting => {
                        let mut drain = 0usize;
                        while !sc.is_idle() && drain < 128 {
                            if let Err(e) = sc.step() {
                                fails += 1;
                                println!("FAIL guard fork-wait drain: {e}");
                                break;
                            }
                            drain += 1;
                        }
                        if !sc.is_idle() {
                            fails += 1;
                            println!("FAIL guard fork-wait: not idle after recovery");
                        } else {
                            println!("guard fork-wait: rows=0 kv_waiting=true then rows={} emitted={} kv_waiting=false (ok)", r.rows, r.emitted.len());
                        }
                    }
                    other => {
                        fails += 1;
                        println!("FAIL guard fork-wait resume: {other:?}");
                    }
                }
            }
            lo
        };
        let _ = first_change;
    }

    // F: two live sequences under a live hard shortfall preempt the younger
    // and the older maps (budget fits; live memory is the constraint).
    {
        let mut eng = checkkit::build(checkkit::options(model_dir, 1024, 2, 16384, SPEC_MAX_ROWS).kv_pool(Some(64 << 20)))
            .expect("guard F engine");
        let unit = eng.kv_fresh(1);
        eng.set_kv_budget(unit * 6).expect("guard F budget");
        eng.set_kv_live_for_test(Some(OPTIONAL_FLOOR + (4u64 << 30)));
        let mut sc = Scheduler::new(eng, 1024, 1024).expect("guard F scheduler");
        let base = sc.engine().kv_fresh(1);
        let ml = sc.engine().max_len();
        let mut lo = 1usize;
        let mut hi = ml;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if sc.engine().kv_fresh(mid) > base { hi = mid; } else { lo = mid + 1; }
        }
        // Prompt crosses into the next page: prefill reserves the second page.
        let prompt_len = lo;
        for seed in [71usize, 72] {
            sc.submit_with(inv_prompt_for(vocab, seed, prompt_len), 4, Vec::new(), None, Vec::new(), Some(Box::new(NoEos(8))))
                .expect("guard F submit");
        }
        sc.step().expect("guard F first chunk");
        // Both prefills still need their next page.  Give just enough for the
        // older slot's remaining reservation (and one page) so the two-live
        // sum is short but the older maps after the younger is preempted.
        let need0 = sc.engine().kv_need(0, prompt_len) as u64;
        let need1 = sc.engine().kv_need(1, prompt_len) as u64;
        let single = need0.max(need1);
        let both = need0.saturating_add(need1);
        if both <= single.saturating_add(page) {
            fails += 1;
            println!("FAIL guard two-live setup: need0={need0} need1={need1} page={page}");
        }
        sc.engine_mut().set_kv_live_for_test(Some(KV_HARD_FLOOR + single + page));
        let before = sc.kv_counts();
        let mut saw_map = false;
        let mut err = None;
        let mut steps = 0usize;
        while steps < 64 {
            let rows_before = sc.engine().kv_used();
            match sc.step() {
                Ok(_r) => {
                    if sc.engine().kv_used() > rows_before {
                        saw_map = true;
                    }
                }
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
            let after = sc.kv_counts();
            if after.preemptions > before.preemptions && saw_map {
                break;
            }
            if sc.is_idle() {
                break;
            }
            steps += 1;
        }
        let after = sc.kv_counts();
        if err.is_some() || after.preemptions == before.preemptions || !saw_map {
            fails += 1;
            println!("FAIL guard two-live hard: err={err:?} preemptions={}->{} unfit={}->{} mapped={saw_map} running={} waiting={} steps={steps} need0={need0} need1={need1}",
                before.preemptions, after.preemptions, before.unfit, after.unfit, sc.running(), sc.waiting());
        } else {
            println!("guard two-live hard: preemptions={} mapped_after_preempt=true (ok)", after.preemptions - before.preemptions);
        }
        sc.engine_mut().set_kv_live_for_test(Some(high));
        let mut drain = 0usize;
        while !sc.is_idle() && drain < 128 {
            if let Err(e) = sc.step() {
                fails += 1;
                println!("FAIL guard two-live drain: {e}");
                break;
            }
            drain += 1;
        }
        drop(sc);
    }

    // G: map-ahead skips below the soft level (no map, no error) and maps
    // above it.
    {
        let mut sc = mk_sc();
        let base = sc.engine().kv_fresh(1);
        let ml = sc.engine().max_len();
        let mut lo = 1usize;
        let mut hi = ml;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if sc.engine().kv_fresh(mid) > base { hi = mid; } else { lo = mid + 1; }
        }
        let end = lo.saturating_sub(32);
        let want = end + 32;
        let need = sc.engine().kv_fresh(want);
        sc.engine_mut().set_kv_ahead(0, want);
        sc.engine_mut().set_kv_live_for_test(Some(OPTIONAL_FLOOR.saturating_sub(1)));
        let used_before = sc.engine().kv_used();
        let skipped = sc.engine_mut().kv_map_ahead_for_test(0, end, want - end);
        let used_after_skip = sc.engine().kv_used();
        sc.engine_mut().set_kv_live_for_test(Some(OPTIONAL_FLOOR.saturating_add(need as u64 + (64 << 20))));
        let mapped = sc.engine_mut().kv_map_ahead_for_test(0, end, want - end);
        let used_after_map = sc.engine().kv_used();
        if skipped.is_err() || mapped.is_err() || used_after_skip != used_before || used_after_map <= used_after_skip {
            fails += 1;
            println!("FAIL guard map-ahead soft: skipped={skipped:?} mapped={mapped:?} used {used_before}->{used_after_skip}->{used_after_map}");
        } else {
            println!("guard map-ahead soft: skipped_below_soft=true mapped_above_soft=true (ok)");
        }
        drop(sc);
    }

    // H: TENYAK_CHECK=kv-mem-available-kib, when set, is parsed as KiB and
    // converted to bytes by refresh_kv_live().
    if let Some(raw) = tenyak_engine::knobs::ns::value(tenyak_engine::knobs::Ns::Check, "kv-mem-available-kib") {
        let expected = raw.parse::<u64>().ok().map(|kib| kib.saturating_mul(1024));
        let mut eng = checkkit::build(checkkit::options(model_dir, 32, 3, 16384, SPEC_MAX_ROWS).kv_pool(Some(64 << 20)))
            .expect("guard H engine");
        let unit = eng.kv_fresh(1);
        eng.set_kv_budget(unit * 3).expect("guard H budget");
        eng.refresh_kv_live();
        if eng.kv_live() != expected {
            fails += 1;
            println!("FAIL guard override: raw={raw:?} expected={expected:?} got={:?}", eng.kv_live());
        } else {
            println!("guard override: kv-mem-available-kib={raw} -> {:?} (ok)", eng.kv_live());
        }
    }

    fails
}

/// #136 floor block: per-slot floor admission, an n > 1 fork under the floor,
/// the KvFloorReserved negative control, and the set_kv_floor errors.
fn run_floor_block(model_dir: &Path, vocab: usize) -> usize {
    let mut fails = 0usize;
    let mut eng = match checkkit::build(checkkit::options(model_dir, 32, 3, 256, SPEC_MAX_ROWS).kv_pool(Some(64 << 20))) {
        Ok(e) => e,
        Err(e) => {
            println!("FAIL floor engine: {e}");
            return 1;
        }
    };
    let unit = eng.kv_fresh(1);
    let rows = (eng.max_len() / 2).max(1);
    let floor_bytes = eng.kv_fresh(rows);
    if unit == 0 || floor_bytes == 0 {
        println!("FAIL floor: the test engine is not pooled");
        return 1;
    }
    eng.set_kv_budget(3 * floor_bytes).expect("floor budget");
    let mut sc = Scheduler::new(eng, 32, 32).expect("floor scheduler");
    if sc.set_kv_floor(0).is_ok() || sc.set_kv_floor(sc.engine().max_len()).is_ok() {
        fails += 1;
        println!("FAIL floor: out-of-range rows accepted");
    }
    if let Err(e) = sc.set_kv_floor(rows) {
        fails += 1;
        println!("FAIL floor set: {e}");
        return fails;
    }
    let hooks = no_eos_hooks_for(vocab, 3);
    if let Err(e) = sc.submit_n(inv_prompt_for(vocab, 51, 16), 4, Vec::new(), None, Vec::new(), hooks) {
        fails += 1;
        println!("FAIL floor submit_n: {e}");
        return fails;
    }
    let mut steps = 0usize;
    while !sc.is_idle() && steps < 256 {
        if let Err(e) = sc.step() {
            fails += 1;
            println!("FAIL floor step {steps}: {e}");
            break;
        }
        steps += 1;
        if let Err(e) = sc.check_invariants() {
            fails += 1;
            println!("FAIL floor invariant step {steps}: {e}");
            break;
        }
    }
    if !sc.is_idle() {
        fails += 1;
        println!("FAIL floor: not idle after {steps} steps");
    }
    match sc.corrupt_for_test(SchedulerCorrupt::KvFloorReserved) {
        Ok(undo) => {
            let err = sc.check_invariants();
            if !matches!(&err, Err(e) if e.contains("kv-floor-reserved")) {
                fails += 1;
                println!("FAIL floor negative: expected kv-floor-reserved, got {err:?}");
            }
            sc.restore_for_test(undo);
            if let Err(e) = sc.check_invariants() {
                fails += 1;
                println!("FAIL floor restore: {e}");
            }
        }
        Err(e) => {
            fails += 1;
            println!("FAIL floor negative setup: {e}");
        }
    }
    if fails == 0 {
        println!("invariants: floor block passed (rows={rows}, floor_bytes={floor_bytes})");
    }
    fails
}

/// Deterministic hook that always picks a fixed non-EOS token (avoiding 0..=5)
/// so `max_new` controls exact step counts without random early EOS stops.
struct NoEos(u32);
impl RequestHooks for NoEos {
    fn sample(&mut self, _row: &mut [f32]) -> u32 {
        self.0
    }
    fn on_token(&mut self, _token: u32) -> bool {
        false
    }
    fn on_finish(&mut self, _tokens: &[u32], _reason: FinishReason) {}
}

/// A deterministic hook that records why its request ended, so a section can
/// assert the scheduler's [`FinishReason`] itself and not just the token count
/// (`Scheduler::take_finished` hands back ids and tokens only).
struct ReasonRecorder(Arc<Mutex<Option<FinishReason>>>);

impl RequestHooks for ReasonRecorder {
    fn sample(&mut self, _row: &mut [f32]) -> u32 {
        // never sampled by the section this hook serves (the request ends
        // while it is still prefilling); a fixed non-EOS id keeps it
        // deterministic if that ever changes
        8
    }
    fn on_token(&mut self, _token: u32) -> bool {
        false
    }
    fn on_finish(&mut self, _tokens: &[u32], reason: FinishReason) {
        *self.0.lock().expect("reason recorder lock") = Some(reason);
    }
}

fn no_eos_hooks_for(vocab: usize, n: usize) -> Vec<Option<Box<dyn RequestHooks>>> {
    (0..n)
        .map(|i| Some(Box::new(NoEos((8 + (i % (vocab.saturating_sub(9).max(1)))) as u32)) as Box<dyn RequestHooks>))
        .collect()
}

fn inv_prompt_for(vocab: usize, seed: usize, len: usize) -> Vec<u32> {
    let span = vocab.saturating_sub(9).max(1);
    (0..len).map(|i| (8 + (seed * 977 + i * 13 + i * i * 7) % span) as u32).collect()
}

/// Deterministic xorshift64* generator (same shift triple as `Seeded::sample`).
/// State 0 is mapped to 1 so `--seed 0` cannot lock up on the zero fixed point.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 1 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform integer in `lo..=hi`.
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        debug_assert!(lo <= hi);
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as usize
    }
}

/// One thing the randomized driver does next.
#[derive(Clone, Copy, Debug)]
enum DriverEvent {
    Submit { len: usize, max_new: usize, sampled: bool },
    SubmitShared { prefix_idx: usize, tail_len: usize, max_new: usize, sampled: bool },
    SubmitMiss { len: usize, max_new: usize, sampled: bool },
    SubmitN { n: usize, shared: bool, len: usize, max_new: usize },
    Cancel,
    TightBudget { bytes: usize },
    Step,
}

impl DriverEvent {
    fn label(&self) -> String {
        match self {
            DriverEvent::Submit { len, max_new, sampled } => {
                format!("Submit len={len} max_new={max_new} sampled={sampled}")
            }
            DriverEvent::SubmitShared { prefix_idx, tail_len, max_new, sampled } => {
                format!("SubmitShared p={prefix_idx} tail={tail_len} max_new={max_new} sampled={sampled}")
            }
            DriverEvent::SubmitMiss { len, max_new, sampled } => {
                format!("SubmitMiss len={len} max_new={max_new} sampled={sampled}")
            }
            DriverEvent::SubmitN { n, shared, len, max_new } => {
                format!("SubmitN n={n} shared={shared} len={len} max_new={max_new}")
            }
            DriverEvent::Cancel => "Cancel".to_string(),
            DriverEvent::TightBudget { bytes } => format!("TightBudget {:.1} MiB", *bytes as f64 / 1048576.0),
            DriverEvent::Step => "Step".to_string(),
        }
    }
}

/// The seeded randomized invariant driver: a scheduler whose invariants are
/// checked after every event, over a mix of hits, misses, `n > 1` groups,
/// cancels and (in phase 2 only) a KV budget lowered under running sequences.
struct Driver {
    sc: Scheduler,
    seed: u64,
    rng: Rng,
    vocab: usize,
    shared_prefixes: Vec<Vec<u32>>,
    tracked_ids: Vec<u64>,
    miss_seq: usize,
    events: usize,
    loop_steps: usize,
    steps: usize,
    checks: usize,
    refused: usize,
    violations: usize,
    step_errors: usize,
    tight_events: usize,
    reported_shrink: bool,
    /// A prompt length that lands just under a KV page boundary, so a decode
    /// can cross it and `kv_grow` has to map a second page.
    long_len: usize,
}

impl Driver {
    fn check(&mut self, label: &str) {
        self.checks += 1;
        if let Err(err) = self.sc.check_invariants() {
            self.violations += 1;
            println!(
                "INVARIANT VIOLATION seed=0x{:x} event={} ({label}) step={}\n  {err}",
                self.seed, self.events, self.steps
            );
            if err.starts_with("scheduler/kv-budget:") {
                println!(
                    "  kv-budget detail: budget={:?} kv_used={} kv_budget_shrunk={}",
                    self.sc.engine().kv_budget(),
                    self.sc.engine().kv_used(),
                    self.sc.engine().kv_budget_shrunk()
                );
            }
        }
    }

    fn make_hook(&mut self, sampled: bool) -> Option<Box<dyn RequestHooks>> {
        if sampled {
            Some(Box::new(Seeded { state: self.rng.next_u64().max(1), temp: 1.5 }))
        } else {
            None
        }
    }

    /// `len` token ids; `hi_half` draws from the half of the vocabulary the
    /// shared prefixes never use, so a miss can never look like a hit.
    fn rand_tokens(&mut self, len: usize, hi_half: bool) -> Vec<u32> {
        let lo = 8usize.min(self.vocab.saturating_sub(1));
        let mid = ((lo + self.vocab) / 2).max(lo);
        let (a, b) = if hi_half && self.vocab > mid { (mid, self.vocab - 1) } else { (lo, mid) };
        (0..len).map(|_| self.rng.range(a, b) as u32).collect()
    }

    fn dispatch(&mut self, ev: DriverEvent) {
        self.events += 1;
        let label = ev.label();
        match ev {
            DriverEvent::Submit { len, max_new, sampled } => {
                let toks = self.rand_tokens(len, false);
                let hook = self.make_hook(sampled);
                match self.sc.submit_with(toks, max_new, Vec::new(), None, Vec::new(), hook) {
                    Ok(id) => self.tracked_ids.push(id),
                    Err(_) => self.refused += 1,
                }
            }
            DriverEvent::SubmitShared { prefix_idx, tail_len, max_new, sampled } => {
                let mut toks = self.shared_prefixes[prefix_idx].clone();
                toks.extend(self.rand_tokens(tail_len, false));
                toks.truncate(24);
                let cp = 16usize;
                let cache_points = if cp < toks.len() { vec![cp] } else { Vec::new() };
                let hook = self.make_hook(sampled);
                match self.sc.submit_with(toks, max_new, Vec::new(), None, cache_points, hook) {
                    Ok(id) => self.tracked_ids.push(id),
                    Err(_) => self.refused += 1,
                }
            }
            DriverEvent::SubmitMiss { len, max_new, sampled } => {
                let mut toks = self.rand_tokens(len, true);
                // stamp the first two tokens, so two misses never share a prefix
                // and every one of them forces a cold admission (and, with the
                // store on, a spill or an eviction)
                let lo = 8usize.min(self.vocab.saturating_sub(1));
                let mid = ((lo + self.vocab) / 2).max(lo);
                let span = self.vocab.saturating_sub(mid).max(1);
                let s = self.miss_seq;
                self.miss_seq += 1;
                if !toks.is_empty() {
                    toks[0] = (mid + (s * 2) % span) as u32;
                }
                if toks.len() > 1 {
                    toks[1] = (mid + (s * 2 + 1) % span) as u32;
                }
                let hook = self.make_hook(sampled);
                match self.sc.submit_with(toks, max_new, Vec::new(), None, Vec::new(), hook) {
                    Ok(id) => self.tracked_ids.push(id),
                    Err(_) => self.refused += 1,
                }
            }
            DriverEvent::SubmitN { n, shared, len, max_new } => {
                let toks = if shared {
                    let mut t = self.shared_prefixes[0].clone();
                    t.extend(self.rand_tokens(len, false));
                    t.truncate(24);
                    t
                } else {
                    self.rand_tokens(len, false)
                };
                let cp = 16usize;
                let cache_points = if shared && cp < toks.len() { vec![cp] } else { Vec::new() };
                let hooks: Vec<Option<Box<dyn RequestHooks>>> = (0..n)
                    .map(|_| Some(Box::new(Seeded { state: self.rng.next_u64().max(1), temp: 1.5 }) as Box<dyn RequestHooks>))
                    .collect();
                match self.sc.submit_n(toks, max_new, Vec::new(), None, cache_points, hooks) {
                    Ok(ids) => self.tracked_ids.extend(ids),
                    Err(_) => self.refused += 1,
                }
            }
            DriverEvent::Cancel => {
                let sc = &self.sc;
                self.tracked_ids.retain(|&id| sc.is_active(id));
                let id = if self.tracked_ids.is_empty() {
                    u64::MAX
                } else {
                    let k = self.rng.range(0, self.tracked_ids.len() - 1);
                    self.tracked_ids[k]
                };
                self.sc.cancel(id);
            }
            DriverEvent::TightBudget { bytes } => {
                self.tight_events += 1;
                if let Err(e) = self.sc.engine_mut().set_kv_budget(bytes) {
                    self.step_errors += 1;
                    println!(
                        "STEP ERROR seed=0x{:x} event={} ({label}) step={}\n  {e}",
                        self.seed, self.events, self.loop_steps
                    );
                }
                if !self.reported_shrink && self.sc.engine().kv_budget_shrunk() {
                    self.reported_shrink = true;
                    println!(
                        "invariants: driver seed=0x{:x} kv_budget_shrunk became true at event={} step={} (budget={:.1} MiB)",
                        self.seed,
                        self.events,
                        self.loop_steps,
                        bytes as f64 / 1048576.0
                    );
                }
            }
            DriverEvent::Step => {
                self.loop_steps += 1;
                self.steps += 1;
                if let Err(e) = self.sc.step() {
                    self.step_errors += 1;
                    println!(
                        "STEP ERROR seed=0x{:x} event={} ({label}) step={}\n  {e}",
                        self.seed, self.events, self.loop_steps
                    );
                }
                let _ = self.sc.take_finished();
            }
        }
        self.check(&label);
    }

    /// A prompt length: usually a short one (1..=24 tokens, so `kv_fresh` is
    /// one page and decode never grows), and now and then one 2-6 tokens
    /// under a KV page boundary (`long_len` is 4 under it), so its prefill
    /// still fits in one page while its first decode step crosses into a
    /// second and `kv_grow` has to map it (preempting, or ending the request
    /// with `Length`, when the budget is short).
    fn draw_len(&mut self) -> usize {
        if self.rng.range(0, 7) == 0 {
            self.rng.range(self.long_len - 2, self.long_len + 2)
        } else {
            self.rng.range(1, 24)
        }
    }

    /// Pick the next event.  `allow_tight` is false in the fixed-budget phase,
    /// so the only budget changes happen after `kv_budget_shrunk` may already
    /// be set (it is a latch with no reset).
    fn draw_event(&mut self, allow_tight: bool, unit: usize) -> DriverEvent {
        // `unit / 2` is below what any prompt needs, so a draw of it refuses
        // every `submit_with` and ends every queued request as unfit until
        // the next TightBudget draw; the loops above stay hard-capped.
        let budgets = [unit / 2, unit, unit + unit / 2, 2 * unit, 3 * unit];
        let roll = self.rng.range(0, 99);
        let step_cut = if allow_tight { 53 } else { 54 };
        if roll <= step_cut && !self.sc.is_idle() {
            return DriverEvent::Step;
        }
        let pick = if roll <= step_cut { self.rng.range(55, 90) } else { roll };
        if allow_tight && pick >= 96 {
            let bytes = if self.tight_events == 0 { unit } else { budgets[self.rng.range(0, budgets.len() - 1)] };
            return DriverEvent::TightBudget { bytes };
        }
        let sampled = self.rng.range(0, 1) == 1;
        if pick <= 63 {
            DriverEvent::Submit { len: self.draw_len(), max_new: self.rng.range(1, 6), sampled }
        } else if pick <= 75 {
            DriverEvent::SubmitShared {
                prefix_idx: self.rng.range(0, self.shared_prefixes.len() - 1),
                tail_len: self.rng.range(1, 12),
                max_new: self.rng.range(1, 6),
                sampled,
            }
        } else if pick <= 83 {
            DriverEvent::SubmitMiss { len: self.draw_len(), max_new: self.rng.range(1, 6), sampled }
        } else if pick <= 89 {
            DriverEvent::SubmitN {
                n: self.rng.range(2, 5),
                shared: self.rng.range(0, 1) == 1,
                len: self.rng.range(1, 12),
                max_new: self.rng.range(1, 4),
            }
        } else {
            DriverEvent::Cancel
        }
    }
}

/// Drive the randomized invariant checker over one pooled 3-slot engine.
/// `rows_per_page` is the engine's KV page in rows, derived from the CUDA
/// granularity and the model's KV row exactly as sections 2 and 4 derive it.
/// Returns `(failures, the final invariants line)`.
fn run_randomized_driver(mut engine: Engine, vocab: usize, seed: u64, rows_per_page: usize) -> (usize, String) {
    const MAX_EVENTS: usize = 1000;
    const MAX_STEPS: usize = 300;
    const PHASE1_STEPS: usize = 150;
    const PHASE1_EVENTS: usize = 500;
    const SETTLE_MAX_STEPS: usize = 1024;
    // A prompt this long needs one page for its rows and a second one for the
    // first decode step (`kv_fresh(pos + SPEC_MAX_K + 1) > kv_fresh(pos)`), so
    // a sequence that has finished prefilling it grows in `kv_grow`.
    let long_pos = rows_per_page - KV_PAD - 4;

    let unit = engine.kv_fresh(1);
    assert!(unit > 0, "the randomized driver needs a pooled KV cache");
    engine.set_kv_budget(2 * unit).expect("phase 1 budget");
    assert!(!engine.kv_budget_shrunk(), "setting the phase 1 budget with nothing mapped must not mark kv_budget_shrunk");
    assert!(
        engine.kv_fresh(long_pos + SPEC_MAX_K + 1) > engine.kv_fresh(long_pos),
        "long_pos={long_pos} must straddle a KV page boundary"
    );

    // The row budget and the prefill chunk are one KV page's worth of rows, so
    // a long prompt is prefilled in a handful of calls instead of 1000 (the
    // driver's own step caps are unchanged).
    let snap_blocks = engine.prefix_snapshot_bytes().div_ceil(tenyak_engine::prefixstore::BLOCK) as u64;
    let store_bytes = (16u64 << 20).max(8 * snap_blocks * tenyak_engine::prefixstore::BLOCK as u64) as usize;
    let mut sc = Scheduler::new(engine, 2048, 2048).expect("driver scheduler");
    sc.enable_prefix_cache(PrefixConfig {
        checkpoints: 2,
        tail_min_prompt: 16,
        tail: 4,
        min_spacing: 16,
        min_split: 8,
        store_bytes,
        // reply snapshots on, so the invariants and the pooled-KV budget see
        // them and the rolling drop
        reply_every: 4,
        ..PrefixConfig::default()
    })
    .expect("driver prefix cache");

    let mut rng = Rng::new(seed);
    let lo = 8usize.min(vocab.saturating_sub(1));
    let mid = ((lo + vocab) / 2).max(lo);
    let mut shared_prefixes: Vec<Vec<u32>> = Vec::new();
    for len in [16usize, 16, 12, 16] {
        shared_prefixes.push((0..len).map(|_| rng.range(lo, mid) as u32).collect());
    }

    println!(
        "invariants: driver start seed=0x{seed:x} (unit={:.1} MiB, phase1_budget={:.1} MiB, max_events={MAX_EVENTS}, max_steps={MAX_STEPS}, rows_per_page={rows_per_page}, long_pos={long_pos})",
        unit as f64 / 1048576.0,
        (2 * unit) as f64 / 1048576.0
    );

    let mut drv = Driver {
        sc,
        seed,
        rng,
        vocab,
        shared_prefixes,
        tracked_ids: Vec::new(),
        miss_seq: 0,
        events: 0,
        loop_steps: 0,
        steps: 0,
        checks: 0,
        refused: 0,
        violations: 0,
        step_errors: 0,
        tight_events: 0,
        reported_shrink: false,
        long_len: long_pos,
    };
    drv.check("init");

    // ---- phase 1: the budget is fixed, so scheduler/kv-budget and
    // kvpool/kv-within-budget are assertable the whole time -------------
    while drv.loop_steps < PHASE1_STEPS && drv.events < PHASE1_EVENTS {
        let ev = drv.draw_event(false, unit);
        drv.dispatch(ev);
    }
    let phase1_steps = drv.loop_steps;
    let phase1_shrunk = drv.sc.engine().kv_budget_shrunk();
    if phase1_shrunk {
        drv.violations += 1;
        println!(
            "INVARIANT VIOLATION seed=0x{:x} event={} (driver/phase1-shrunk) step={}\n  kv_budget_shrunk became true during the fixed-budget phase",
            drv.seed, drv.events, drv.loop_steps
        );
    }

    // ---- phase 2: the budget may be lowered under running sequences -----
    while drv.loop_steps < MAX_STEPS && drv.events < MAX_EVENTS {
        let ev = drv.draw_event(true, unit);
        drv.dispatch(ev);
    }
    let phase2_steps = drv.loop_steps - phase1_steps;
    let phase2_shrunk = drv.sc.engine().kv_budget_shrunk();

    // ---- settle: drain to idle, hard-capped so a livelock fails fast ----
    let mut settle_steps = 0usize;
    while !drv.sc.is_idle() && settle_steps < SETTLE_MAX_STEPS {
        drv.steps += 1;
        settle_steps += 1;
        if let Err(e) = drv.sc.step() {
            drv.step_errors += 1;
            println!("STEP ERROR seed=0x{:x} event={} (Settle) step={}\n  {e}", drv.seed, drv.events, drv.steps);
        }
        let _ = drv.sc.take_finished();
        drv.check("Settle");
    }
    if settle_steps == 0 {
        drv.check("Settle");
    }
    if !drv.sc.is_idle() {
        drv.violations += 1;
        println!(
            "INVARIANT VIOLATION seed=0x{:x} event={} (driver/settle-cap) step={}\n  still not idle after {settle_steps} settle steps",
            drv.seed, drv.events, drv.steps
        );
    }

    // ---- the mandatory assertions --------------------------------------
    assert!(drv.loop_steps <= MAX_STEPS, "the driver ran {} steps, the cap is {MAX_STEPS}", drv.loop_steps);
    assert!(
        drv.steps <= MAX_STEPS + SETTLE_MAX_STEPS,
        "the driver ran {} steps, the cap is {}",
        drv.steps,
        MAX_STEPS + SETTLE_MAX_STEPS
    );
    assert!(drv.events > 0, "the driver ran no events");
    assert!(drv.steps > 0, "the driver ran no steps");
    assert!(drv.checks > 0, "the driver ran no invariant checks");

    let counts = drv.sc.kv_counts();
    let kv_grows = drv.sc.engine().kv_stats().grows;
    let (prefix_hits, store_saves, store_evictions, reply_snaps, pool_evictions) = match drv.sc.prefix_cache() {
        Some(pc) => {
            let st = pc.store_stats();
            let ps = pc.stats();
            (ps.hits, st.map_or(0, |s| s.saves), st.map_or(0, |s| s.evictions), ps.reply_snapshots, ps.evictions)
        }
        None => (0, 0, 0, 0, 0),
    };
    println!(
        "invariants: driver stats phase1={phase1_steps} steps (shrunk={phase1_shrunk}), phase2={phase2_steps} steps (shrunk={phase2_shrunk}), settle={settle_steps}, refused={}, preemptions={}, kv_evictions={}, unfit={}, kv_grows={kv_grows}, prefix_hits={prefix_hits}, store_saves={store_saves}, store_evictions={store_evictions}, reply_snapshots={reply_snaps}, pool_evictions={pool_evictions}, spec_steps={}",
        drv.refused,
        counts.preemptions,
        counts.evictions,
        counts.unfit,
        drv.sc.spec_stats().0
    );

    let word = if drv.violations == 1 { "violation" } else { "violations" };
    let final_line = format!(
        "invariants: seed 0x{:x}, {} events, {} steps, {} invariant checks, {} {word}",
        drv.seed, drv.events, drv.steps, drv.checks, drv.violations
    );
    (drv.violations + drv.step_errors, final_line)
}

/// The closure that undoes one corruption.
type Restore = Box<dyn FnOnce(&mut Scheduler)>;
/// The closure that breaks one invariant and hands back its undo token.
/// `Fn`, not `FnOnce`: every control corrupts twice, to prove that the second
/// call is refused while the first corruption is still in place.
type Corrupt = Box<dyn Fn(&mut Scheduler) -> Result<Restore, String>>;

fn kv_ctl(c: KvPoolCorrupt) -> Corrupt {
    Box::new(move |sc: &mut Scheduler| {
        let undo = sc.engine_mut().corrupt_for_test(c)?;
        Ok(Box::new(move |sc: &mut Scheduler| sc.engine_mut().restore_for_test(undo)) as Restore)
    })
}

fn sched_ctl(c: SchedulerCorrupt) -> Corrupt {
    Box::new(move |sc: &mut Scheduler| {
        let undo = sc.corrupt_for_test(c)?;
        Ok(Box::new(move |sc: &mut Scheduler| sc.restore_for_test(undo)) as Restore)
    })
}

fn prefix_ctl(c: PrefixCorrupt) -> Corrupt {
    Box::new(move |sc: &mut Scheduler| {
        let undo = sc.prefix_corrupt_for_test(c)?;
        Ok(Box::new(move |sc: &mut Scheduler| sc.prefix_restore_for_test(undo)) as Restore)
    })
}

fn store_ctl(c: StoreCorrupt) -> Corrupt {
    Box::new(move |sc: &mut Scheduler| {
        let undo = sc.store_corrupt_for_test(c)?;
        Ok(Box::new(move |sc: &mut Scheduler| sc.store_restore_for_test(undo)) as Restore)
    })
}

/// Break one invariant, check, undo, then judge: the state is always restored
/// before the verdict, so one control can never poison the next.
fn control(sc: &mut Scheduler, fails: &mut usize, tally: &mut (usize, usize), what: &str, corrupt: Corrupt) {
    tally.0 += 1;
    let restore = match corrupt(sc) {
        Ok(r) => r,
        Err(e) => {
            *fails += 1;
            println!("FAIL negative control {what}: the corruptor refused: {e}");
            return;
        }
    };
    // A second corruption, with the first one still in place, must be refused:
    // an arm that accepted it would capture the already-corrupted value in its
    // undo token, so "restoring" it would leave the state broken.
    if let Ok(second) = corrupt(sc) {
        second(sc);
        *fails += 1;
        println!("FAIL negative control {what}: a second corruption without the first undo was accepted");
    }
    let got = sc.check_invariants();
    restore(sc);
    let want = format!("{what}:");
    match got {
        Err(err) if err.starts_with(&want) => tally.1 += 1,
        Err(err) => {
            *fails += 1;
            println!("FAIL negative control {what}: a different invariant fired: {err}");
        }
        Ok(()) => {
            *fails += 1;
            println!("FAIL negative control {what}: no invariant fired");
        }
    }
    if let Err(err) = sc.check_invariants() {
        *fails += 1;
        println!("FAIL negative control {what}: the state did not come back clean: {err}");
    }
}

fn no_eos_hook(vocab: usize, i: usize) -> Option<Box<dyn RequestHooks>> {
    no_eos_hooks_for(vocab, i + 1).remove(i)
}

/// Step until the scheduler is idle, hard-capped.  Returns the steps taken.
/// A step error or a run that is still not idle when the cap is reached is a
/// failure: the caller used to see only the steps, so a swallowed error and a
/// capped drain looked exactly like a clean one.
fn drain_to_idle(sc: &mut Scheduler, label: &str, max: usize, fails: &mut usize) -> usize {
    let mut n = 0usize;
    while !sc.is_idle() && n < max {
        if let Err(e) = sc.step() {
            println!("FAIL {label}: step {} failed: {e}", n + 1);
            *fails += 1;
            return n;
        }
        n += 1;
    }
    if !sc.is_idle() {
        println!("FAIL {label}: still not idle after {n} steps (the cap is {max})");
        *fails += 1;
    }
    n
}

/// The negative controls: 36 of the 37 invariants, each broken on purpose and
/// restored, on one pooled 3-slot engine.  Hands the engine back clean (every
/// slot released, nothing mapped, `kv_budget_shrunk` still false) for the
/// randomized driver.
fn run_negative_controls(model_dir: &Path, cfg: &ModelConfig, vocab: usize) -> (Engine, usize) {
    let mut fails = 0usize;
    let mut tally = (0usize, 0usize);

    // A prompt must be able to straddle a KV page boundary, or `kv_reserved()`
    // is structurally 0 and `scheduler/kv-budget` cannot be controlled.
    let page = tenyak_cuda::VmmRange::granularity();
    let dtype = checkkit::effective_kv_dtype(cfg);
    let row = Qwen4StatePool::kv_row_bytes_for_model(cfg, dtype).expect("kv row");
    let rows_per_page = page / row;
    let max_len = (2 * rows_per_page).max(16384);
    let long_pos = rows_per_page - KV_PAD + 4;

    let mut engine =
        checkkit::build(checkkit::options(model_dir, 2048, 3, max_len, SPEC_MAX_ROWS).kv_pool(Some(64 << 20)).kv_dtype(dtype)).expect("negative-control engine");
    let unit = engine.kv_fresh(1);
    if unit == 0 {
        println!("FAIL negative controls: the KV cache is not pooled");
        return (engine, 1);
    }
    engine.set_kv_budget(3 * unit).expect("negative-control budget");
    if engine.kv_budget_shrunk() {
        println!("FAIL negative controls: setting the budget with nothing mapped marked kv_budget_shrunk");
        fails += 1;
    }

    // ---- stage A: no prefix cache -------------------------------------
    let mut sc = Scheduler::new(engine, 16, 8).expect("stage A scheduler");

    // idle controls
    control(&mut sc, &mut fails, &mut tally, "kvpool/paged-matches-budget", kv_ctl(KvPoolCorrupt::PagedMatchesBudget));
    control(&mut sc, &mut fails, &mut tally, "kvpool/kv-ahead-slots", kv_ctl(KvPoolCorrupt::KvAheadSlots));
    control(&mut sc, &mut fails, &mut tally, "kvpool/slot-vectors", kv_ctl(KvPoolCorrupt::SlotVectors));
    control(&mut sc, &mut fails, &mut tally, "kvpool/kv-accounting", kv_ctl(KvPoolCorrupt::KvAccounting));
    control(&mut sc, &mut fails, &mut tally, "kvpool/kv-rows-in-range", kv_ctl(KvPoolCorrupt::KvRowsInRange));
    control(&mut sc, &mut fails, &mut tally, "scheduler/in-use-has-live", sched_ctl(SchedulerCorrupt::InUseHasLive));
    control(&mut sc, &mut fails, &mut tally, "scheduler/pending-sync-owned", sched_ctl(SchedulerCorrupt::PendingSyncOwned));

    // two queued requests, no step yet
    let a0 = sc
        .submit_with(inv_prompt_for(vocab, 100, 16), 2, Vec::new(), None, Vec::new(), no_eos_hook(vocab, 0))
        .expect("stage A submit 0");
    let a1 = sc
        .submit_with(inv_prompt_for(vocab, 101, 16), 2, Vec::new(), None, Vec::new(), no_eos_hook(vocab, 1))
        .expect("stage A submit 1");
    control(&mut sc, &mut fails, &mut tally, "scheduler/ids-unique", sched_ctl(SchedulerCorrupt::IdsUnique));
    control(&mut sc, &mut fails, &mut tally, "scheduler/ids-issued", sched_ctl(SchedulerCorrupt::IdsIssued));

    // one step: both are live and their pages are mapped
    sc.step().expect("stage A step");
    control(&mut sc, &mut fails, &mut tally, "kvpool/kv-within-budget", kv_ctl(KvPoolCorrupt::KvWithinBudget));
    control(&mut sc, &mut fails, &mut tally, "scheduler/live-slots-unique", sched_ctl(SchedulerCorrupt::LiveSlotsUnique));
    sc.cancel(a0);
    sc.cancel(a1);
    sc.step().expect("stage A reap");

    // an `n > 1` group, driven by its geometry
    let gids = sc
        .submit_n(inv_prompt_for(vocab, 102, 12), 2, Vec::new(), None, Vec::new(), no_eos_hooks_for(vocab, 5))
        .expect("stage A submit_n");
    control(&mut sc, &mut fails, &mut tally, "scheduler/group-non-empty", sched_ctl(SchedulerCorrupt::GroupNonEmpty));
    control(&mut sc, &mut fails, &mut tally, "scheduler/group-children-distinct", sched_ctl(SchedulerCorrupt::GroupChildrenDistinct));
    sc.step().expect("stage A group step 1");
    control(&mut sc, &mut fails, &mut tally, "scheduler/group-snap-due-owned", sched_ctl(SchedulerCorrupt::GroupSnapDueOwned));
    control(&mut sc, &mut fails, &mut tally, "scheduler/group-rows-not-stolen", sched_ctl(SchedulerCorrupt::GroupRowsNotStolen));
    sc.step().expect("stage A group step 2");
    control(&mut sc, &mut fails, &mut tally, "scheduler/group-snap-owned", sched_ctl(SchedulerCorrupt::GroupSnapOwned));
    // drop the choices that still wait, then let the live ones finish
    for &id in gids.iter().skip(1) {
        sc.cancel(id);
    }
    drain_to_idle(&mut sc, "stage A group drain", 32, &mut fails);
    if !sc.is_idle() {
        // `drain_to_idle` already counted the capped drain; this is the
        // geometry of what was left, for the log
        println!(
            "negative controls: after the group stage running={}, waiting={}, waiting_choices={}",
            sc.running(),
            sc.waiting(),
            sc.waiting_choices()
        );
    }

    // `scheduler/kv-budget`: one prompt long enough to need a second KV page,
    // so part of it is still reserved (and nothing is over the budget)
    let long_id = sc
        .submit_with(
            inv_prompt_for(vocab, 103, long_pos),
            1,
            Vec::new(),
            None,
            Vec::new(),
            no_eos_hook(vocab, 0),
        )
        .expect("stage A long submit");
    sc.step().expect("stage A long step");
    control(&mut sc, &mut fails, &mut tally, "scheduler/kv-budget", sched_ctl(SchedulerCorrupt::KvBudget));
    sc.cancel(long_id);
    drain_to_idle(&mut sc, "stage A long drain", 32, &mut fails);

    let mut engine = sc.into_engine();
    for s in 0..engine.slots() {
        engine.kv_release(s, None).expect("stage A release");
    }

    // ---- stage B: the prefix cache and its store ----------------------
    // Two entries must fit: each carries up to three snapshots (the live end
    // and two pool snapshots), whose size is the model's, not a fixed guess.
    let snap_blocks = engine.prefix_snapshot_bytes().div_ceil(tenyak_engine::prefixstore::BLOCK) as u64;
    let store_bytes = (16u64 << 20).max(8 * snap_blocks * tenyak_engine::prefixstore::BLOCK as u64) as usize;
    let mut sc = Scheduler::new(engine, 16, 8).expect("stage B scheduler");
    sc.enable_prefix_cache(PrefixConfig {
        checkpoints: 2,
        tail_min_prompt: 16,
        tail: 4,
        min_spacing: 16,
        min_split: 8,
        store_bytes,
        ..PrefixConfig::default()
    })
    .expect("stage B prefix cache");

    // a prompt with a cache point, drained so its slot is idle and valid
    sc.submit_with(inv_prompt_for(vocab, 110, 20), 1, Vec::new(), None, vec![16], no_eos_hook(vocab, 0))
        .expect("stage B submit 110");
    drain_to_idle(&mut sc, "stage B 110", 64, &mut fails);
    if let Some(pc) = sc.prefix_cache() {
        if pc.snapshots_held().0 == 0 {
            println!("FAIL negative controls: no snapshot was taken for the prefix-cache controls");
            fails += 1;
        }
    }
    control(&mut sc, &mut fails, &mut tally, "prefix/entries-per-slot", prefix_ctl(PrefixCorrupt::EntriesPerSlot));
    control(&mut sc, &mut fails, &mut tally, "prefix/snap-pool-conserved", prefix_ctl(PrefixCorrupt::SnapPoolConserved));
    control(&mut sc, &mut fails, &mut tally, "prefix/snap-has-holder", prefix_ctl(PrefixCorrupt::SnapHasHolder));
    control(&mut sc, &mut fails, &mut tally, "prefix/snap-holders-sized", prefix_ctl(PrefixCorrupt::SnapHoldersSized));
    control(&mut sc, &mut fails, &mut tally, "prefix/snap-within-tokens", prefix_ctl(PrefixCorrupt::SnapWithinTokens));
    control(&mut sc, &mut fails, &mut tally, "prefix/entry-flags", prefix_ctl(PrefixCorrupt::EntryFlags));
    control(&mut sc, &mut fails, &mut tally, "prefix/busy-is-in-use", prefix_ctl(PrefixCorrupt::BusyIsInUse));
    control(&mut sc, &mut fails, &mut tally, "prefix/valid-length", prefix_ctl(PrefixCorrupt::ValidLength));
    control(&mut sc, &mut fails, &mut tally, "prefix/owed-well-formed", prefix_ctl(PrefixCorrupt::OwedWellFormed));

    // a live slot, for valid-is-idle
    sc.submit_with(inv_prompt_for(vocab, 111, 16), 2, Vec::new(), None, Vec::new(), no_eos_hook(vocab, 1))
        .expect("stage B submit 111");
    sc.step().expect("stage B 111 step");
    control(&mut sc, &mut fails, &mut tally, "prefix/valid-is-idle", prefix_ctl(PrefixCorrupt::ValidIsIdle));
    drain_to_idle(&mut sc, "stage B 111", 64, &mut fails);

    // disjoint prompts, so admissions spill slots into the prefix store
    let mut seed = 112usize;
    let mut store_entries = sc.prefix_cache().map_or(0, |pc| pc.store_entries().len());
    let mut rounds = 0usize;
    while store_entries < 2 && rounds < 8 {
        for _ in 0..3 {
            sc.submit_with(inv_prompt_for(vocab, seed, 16), 1, Vec::new(), None, Vec::new(), no_eos_hook(vocab, seed % 4))
                .expect("stage B store submit");
            seed += 1;
        }
        drain_to_idle(&mut sc, "stage B store", 64, &mut fails);
        store_entries = sc.prefix_cache().map_or(0, |pc| pc.store_entries().len());
        rounds += 1;
    }
    if store_entries < 2 {
        println!("FAIL negative controls: the prefix store holds {store_entries} entries, the store controls need 2");
        fails += 1;
    }
    control(&mut sc, &mut fails, &mut tally, "store/blocks-in-range", store_ctl(StoreCorrupt::BlocksInRange));
    control(&mut sc, &mut fails, &mut tally, "store/blocks-disjoint", store_ctl(StoreCorrupt::BlocksDisjoint));
    control(&mut sc, &mut fails, &mut tally, "store/blocks-conserved", store_ctl(StoreCorrupt::BlocksConserved));
    control(&mut sc, &mut fails, &mut tally, "store/entries-have-points", store_ctl(StoreCorrupt::EntriesHavePoints));
    control(&mut sc, &mut fails, &mut tally, "store/uids-unique", store_ctl(StoreCorrupt::UidsUnique));
    control(&mut sc, &mut fails, &mut tally, "store/sizes-match", store_ctl(StoreCorrupt::SizesMatch));
    control(&mut sc, &mut fails, &mut tally, "store/rows-fit", store_ctl(StoreCorrupt::RowsFit));
    control(&mut sc, &mut fails, &mut tally, "store/point-fits", store_ctl(StoreCorrupt::PointFits));
    control(&mut sc, &mut fails, &mut tally, "store/point-state-size", store_ctl(StoreCorrupt::PointStateSize));

    let mut engine = sc.into_engine();
    for s in 0..engine.slots() {
        engine.kv_release(s, None).expect("stage B release");
    }
    if engine.kv_used() != 0 || engine.kv_budget_shrunk() {
        println!(
            "FAIL negative controls: the engine is not clean (kv_used={}, kv_budget_shrunk={})",
            engine.kv_used(),
            engine.kv_budget_shrunk()
        );
        fails += 1;
    }

    if fails == 0 {
        println!(
            "invariants: negative controls: {}/{} invariants tripped and restored cleanly (1 tautological: scheduler/waiting-accounting)",
            tally.1, tally.0
        );
    } else {
        println!(
            "invariants: negative controls: {}/{} invariants tripped and restored cleanly, {} failures (1 tautological: scheduler/waiting-accounting)",
            tally.1, tally.0, fails
        );
    }
    (engine, fails)
}
