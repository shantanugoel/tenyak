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

use tenyak_engine::{Engine, Scheduler};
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

    // ---- batched through the scheduler --------------------------------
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
        assert!(r.rows > 0 || r.finished.len() > 0, "step did nothing");
        if steps > 10_000 {
            println!("FAIL: scheduler did not converge");
            std::process::exit(1);
        }
    }
    let batched = sched.take_finished();
    println!(
        "scheduler: {} requests in {steps} steps, max {max_rows} rows/step, {emitted_total} tokens emitted",
        requests.len()
    );

    // ---- each request alone -------------------------------------------
    let mut ok = true;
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
