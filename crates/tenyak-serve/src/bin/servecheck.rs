//! Scheduler-level checks for the API the server uses.
//!
//! The HTTP transcript exercises the happy path; this exercises the parts of
//! `submit_with` / `RequestHooks` / `cancel` that a transcript cannot reach, and
//! every one of them has a control that must behave differently.
//!
//! ```text
//! tools/gpu ./target/release/servecheck tools/oracle/tiny-model-stacked
//! ```

use std::path::Path;
use std::sync::{Arc, Mutex};

use tenyak_engine::checkkit;
use tenyak_engine::forward::ImageInput;
use tenyak_engine::scheduler::{FinishReason, RequestHooks, Scheduler};
use tenyak_engine::Engine;

const SLOTS: usize = 3;
const MAX_LEN: usize = 128;
const ROW_BUDGET: usize = 16;
const PREFILL_CHUNK: usize = 8;

#[derive(Default)]
struct Observed {
    tokens: Vec<u32>,
    finish: Option<FinishReason>,
    finished_tokens: Vec<u32>,
    cached: Option<usize>,
    /// `on_spec` totals: calls, draft tokens, accepted tokens.
    spec_calls: usize,
    drafted: usize,
    accepted: usize,
}

/// A hook that samples greedily (so its output must equal the scheduler's own
/// greedy path) and optionally stops after N tokens.
struct Recording {
    seen: Arc<Mutex<Observed>>,
    stop_after: Option<usize>,
    /// When set, the hook's own sampling is deliberately wrong.
    wrong: bool,
}

impl RequestHooks for Recording {
    fn sample(&mut self, row: &mut [f32]) -> u32 {
        if self.wrong {
            // Negative control: always the lowest index, whatever the row says.
            return 0;
        }
        let mut best = (0usize, f32::NEG_INFINITY);
        for (i, x) in row.iter().enumerate() {
            if *x > best.1 {
                best = (i, *x);
            }
        }
        best.0 as u32
    }

    fn on_token(&mut self, token: u32) -> bool {
        let mut o = self.seen.lock().unwrap();
        o.tokens.push(token);
        match self.stop_after {
            Some(n) => o.tokens.len() >= n,
            None => false,
        }
    }

    fn on_finish(&mut self, tokens: &[u32], reason: FinishReason) {
        let mut o = self.seen.lock().unwrap();
        o.finish = Some(reason);
        o.finished_tokens = tokens.to_vec();
    }

    fn on_admit(&mut self, cached: usize) {
        self.seen.lock().unwrap().cached = Some(cached);
    }

    fn on_spec(&mut self, drafted: usize, accepted: usize) {
        let mut o = self.seen.lock().unwrap();
        o.spec_calls += 1;
        o.drafted += drafted;
        o.accepted += accepted;
    }
}

fn prompt(seed: usize, len: usize, vocab: usize) -> Vec<u32> {
    (0..len)
        .map(|i| ((seed * 977 + i * 13 + 3) % (vocab - 1)) as u32)
        .collect()
}

fn engine(dir: &Path) -> Engine {
    checkkit::build(checkkit::options(dir, ROW_BUDGET, SLOTS, MAX_LEN, SLOTS)).expect("engine")
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 2 {
        eprintln!("usage: servecheck <model-dir>");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let vocab = tenyak_model::ModelConfig::from_dir(dir)
        .expect("config")
        .common
        .unpadded_vocab_size;
    let mut failures = 0usize;
    let mut check = |name: &str, ok: bool, detail: String| {
        if ok {
            println!("{name}: ok  {detail}");
        } else {
            println!("{name}: FAIL  {detail}");
            failures += 1;
        }
    };

    // ---- 1. images without a vision tower are refused, and the control passes
    let mut sched = Scheduler::new(engine(dir), ROW_BUDGET, PREFILL_CHUNK).expect("scheduler");
    let image = ImageInput {
        pixel_values: Vec::new(),
        grid: [1, 2, 2],
    };
    let err = sched
        .submit_with(vec![1, 2, 3], 4, vec![image.clone()], Some(2), Vec::new(), None)
        .err()
        .unwrap_or_default();
    check(
        "images without a vision tower",
        err.contains("enable_vision"),
        format!("error was {err:?}"),
    );
    // control: the same call without images is accepted
    let id = sched
        .submit_with(vec![1, 2, 3], 4, Vec::new(), None, Vec::new(), None)
        .expect("no images must be accepted");
    check("the same request without images", id == 0, format!("id {id}"));

    // ---- 2. a placeholder count that does not match the images is refused
    // (this needs a vision tower, so it is checked through the planner's own
    //  helper instead; see the unit tests in scheduler.rs)

    // ---- 3. a hook that samples greedily gives the scheduler's own tokens
    drop(sched); // one engine at a time: the real model fits only once
    let mut sched = Scheduler::new(engine(dir), ROW_BUDGET, PREFILL_CHUNK).expect("scheduler");
    let p = prompt(1, 5, vocab);
    let plain = sched.submit(p.clone(), 6);
    let seen = Arc::new(Mutex::new(Observed::default()));
    let hooked = sched.submit_with(
        p.clone(),
        6,
        Vec::new(),
        None,
        Vec::new(),
        Some(Box::new(Recording {
            seen: seen.clone(),
            stop_after: None,
            wrong: false,
        })),
    )
    .expect("submit");
    while !sched.is_idle() {
        sched.step().expect("step");
    }
    let done = sched.take_finished();
    let want = done.iter().find(|(i, _)| *i == plain).map(|(_, v)| v.clone());
    let got = done.iter().find(|(i, _)| *i == hooked).map(|(_, v)| v.clone());
    check(
        "a greedy hook matches the scheduler's greedy path",
        want.is_some() && want == got,
        format!("plain {want:?} hooked {got:?}"),
    );
    let o = seen.lock().unwrap();
    check(
        "the hook saw every token and was told why it ended",
        o.tokens == *got.as_ref().unwrap_or(&Vec::new())
            && matches!(o.finish, Some(FinishReason::Length) | Some(FinishReason::Eos)),
        format!("saw {:?} finish {:?}", o.tokens, o.finish),
    );
    drop(o);

    // ---- 4. negative control: a hook that samples wrongly does not match
    drop(sched); // one engine at a time: the real model fits only once
    let mut sched = Scheduler::new(engine(dir), ROW_BUDGET, PREFILL_CHUNK).expect("scheduler");
    let plain = sched.submit(p.clone(), 4);
    let seen_bad = Arc::new(Mutex::new(Observed::default()));
    let bad = sched.submit_with(
        p.clone(),
        4,
        Vec::new(),
        None,
        Vec::new(),
        Some(Box::new(Recording {
            seen: seen_bad.clone(),
            stop_after: None,
            wrong: true,
        })),
    )
    .expect("submit");
    while !sched.is_idle() {
        sched.step().expect("step");
    }
    let done = sched.take_finished();
    let want = done.iter().find(|(i, _)| *i == plain).map(|(_, v)| v.clone());
    let got = done.iter().find(|(i, _)| *i == bad).map(|(_, v)| v.clone());
    check(
        "NEGATIVE CONTROL: a wrong hook must not match the greedy path",
        want.is_some() && got.is_some() && want != got,
        format!("plain {want:?} wrong {got:?}"),
    );

    // ---- 5. on_token can stop a request early, with the right reason
    drop(sched); // one engine at a time: the real model fits only once
    let mut sched = Scheduler::new(engine(dir), ROW_BUDGET, PREFILL_CHUNK).expect("scheduler");
    let seen = Arc::new(Mutex::new(Observed::default()));
    sched
        .submit_with(
            p.clone(),
            64,
            Vec::new(),
            None,
            Vec::new(),
            Some(Box::new(Recording {
                seen: seen.clone(),
                stop_after: Some(2),
                wrong: false,
            })),
        )
        .expect("submit");
    while !sched.is_idle() {
        sched.step().expect("step");
    }
    let o = seen.lock().unwrap();
    check(
        "on_token stops a request at its own token count",
        o.tokens.len() == 2 && o.finish == Some(FinishReason::Stopped),
        format!("{} tokens, finish {:?}", o.tokens.len(), o.finish),
    );
    drop(o);

    // ---- 6. cancel frees the slot and reports Cancelled
    drop(sched); // one engine at a time: the real model fits only once
    let mut sched = Scheduler::new(engine(dir), ROW_BUDGET, PREFILL_CHUNK).expect("scheduler");
    let seen = Arc::new(Mutex::new(Observed::default()));
    let id = sched
        .submit_with(
            prompt(2, 3, vocab),
            64,
            Vec::new(),
            None,
            Vec::new(),
            Some(Box::new(Recording {
                seen: seen.clone(),
                stop_after: None,
                wrong: false,
            })),
        )
        .expect("submit");
    sched.step().expect("step");
    let cancelled = sched.cancel(id);
    sched.step().expect("step after cancel");
    let o = seen.lock().unwrap();
    check(
        "cancel stops a live request with FinishReason::Cancelled",
        cancelled && o.finish == Some(FinishReason::Cancelled),
        format!("cancelled {cancelled}, finish {:?}", o.finish),
    );
    drop(o);
    check(
        "the scheduler is idle and its slots are free again",
        sched.is_idle(),
        format!("active {}", sched.active()),
    );
    // control: cancelling something that is not there is a no-op
    check(
        "cancelling an unknown id reports false",
        !sched.cancel(9999),
        format!("cancel(9999) returned {}", sched.cancel(9999)),
    );

    // ---- 7. a prompt that does not fit is an error, not a silent truncation
    drop(sched); // one engine at a time: the real model fits only once
    let mut sched = Scheduler::new(engine(dir), ROW_BUDGET, PREFILL_CHUNK).expect("scheduler");
    let too_long = prompt(3, MAX_LEN + 4, vocab);
    let id = sched.submit(too_long, 2);
    let err = sched.step().err().unwrap_or_default();
    check(
        "a prompt longer than max_len is refused",
        err.contains("max_len"),
        format!("error was {err:?}"),
    );
    let _ = id;

    // ---- 8. cancel on a queued request drops it before admission
    drop(sched); // one engine at a time: the real model fits only once
    let mut sched = Scheduler::new(engine(dir), ROW_BUDGET, PREFILL_CHUNK).expect("scheduler");
    let a = sched.submit(prompt(4, 5, vocab), 4);
    let b = sched.submit(prompt(5, 5, vocab), 4);
    let dropped = sched.cancel(b);
    while !sched.is_idle() {
        sched.step().expect("step");
    }
    let done = sched.take_finished();
    let a_tokens = done.iter().find(|(i, _)| *i == a).map(|(_, v)| v.len()).unwrap_or(0);
    let b_tokens = done.iter().find(|(i, _)| *i == b).map(|(_, v)| v.len());
    check(
        "a queued request can be cancelled before it is admitted",
        dropped && a_tokens > 0 && b_tokens == Some(0),
        format!("dropped {dropped}, a generated {a_tokens} tokens, b generated {b_tokens:?}"),
    );
    check(
        "a cancelled queued request is no longer active",
        !sched.is_active(b),
        format!("is_active(b) = {}", sched.is_active(b)),
    );

    // ---- 9. prefix cache: a request cancelled mid-prefill leaves its slot
    // holding exactly what it fed, frees it, and the next request resumes there
    drop(sched); // one engine at a time: the real model fits only once
    let mut sched = Scheduler::new(engine(dir), ROW_BUDGET, PREFILL_CHUNK).expect("scheduler");
    sched.enable_prefix_cache(Default::default()).expect("prefix cache");
    let long = prompt(6, 60, vocab);
    let seen = Arc::new(Mutex::new(Observed::default()));
    let rec = |seen: &Arc<Mutex<Observed>>| -> Option<Box<dyn RequestHooks>> {
        Some(Box::new(Recording { seen: seen.clone(), stop_after: None, wrong: false }))
    };
    let id = sched.submit_with(long.clone(), 4, Vec::new(), None, Vec::new(), rec(&seen)).expect("submit");
    sched.step().expect("step");
    sched.step().expect("step");
    sched.cancel(id);
    sched.step().expect("step after cancel");
    let slots_free = (0..SLOTS).all(|s| !sched.engine().is_slot_in_use(s));
    let held: Vec<(usize, Vec<u32>, bool)> = (0..SLOTS)
        .filter_map(|s| sched.prefix_cache().unwrap().entry(s).map(|e| (sched.engine().seq_len(s), e.tokens, e.valid)))
        .filter(|e| !e.1.is_empty())
        .collect();
    let fed_ok = held.len() == 1 && held[0].2 && held[0].0 == held[0].1.len() && held[0].1[..] == long[..held[0].0]
        && held[0].0 > 0 && held[0].0 < long.len();
    check(
        "prefix cache: a request cancelled mid-prefill leaves its slot holding exactly the fed tokens",
        sched.is_idle() && slots_free && fed_ok && seen.lock().unwrap().finish == Some(FinishReason::Cancelled),
        format!("idle {}, slots free {slots_free}, held {:?}", sched.is_idle(), held.iter().map(|h| (h.0, h.1.len(), h.2)).collect::<Vec<_>>()),
    );
    // control: the same prompt resumes there and reports it as cached; then
    // more requests than slots all run (no slot leaked)
    let seen2 = Arc::new(Mutex::new(Observed::default()));
    sched.submit_with(long.clone(), 4, Vec::new(), None, Vec::new(), rec(&seen2)).expect("submit");
    for k in 0..SLOTS + 1 {
        sched.submit(prompt(20 + k, 9, vocab), 3);
    }
    while !sched.is_idle() {
        sched.step().expect("step");
    }
    let cached = seen2.lock().unwrap().cached;
    let want = held.first().map(|h| h.0);
    let stats = sched.prefix_cache().unwrap().stats();
    check(
        "prefix cache: the same prompt resumes where the cancelled one stopped, and every slot is reused",
        cached.is_some() && cached == want && stats.hits >= 1 && stats.misses >= 1
            && (0..SLOTS).all(|s| !sched.engine().is_slot_in_use(s)),
        format!("cached {cached:?} (fed {want:?}), {} hits, {} misses", stats.hits, stats.misses),
    );

    // ---- 10. per-request draft counts (on_spec) add up to the scheduler's
    // totals, over a lone request (single-sequence speculative steps) and two
    // together (multi-sequence steps); control: with speculation off every
    // request reports no drafts and the tokens are the same
    drop(sched); // one engine at a time: the real model fits only once
    let run = |k: Option<usize>| {
        let mut sched = Scheduler::new(engine(dir), ROW_BUDGET, PREFILL_CHUNK).expect("scheduler");
        if let Some(k) = k {
            sched.set_speculative(k);
        }
        let spec = sched.speculative();
        let mut seen = Vec::new();
        let mut out = Vec::new();
        for group in [vec![7usize], vec![8, 9]] {
            let mut ids = Vec::new();
            for &g in &group {
                let o = Arc::new(Mutex::new(Observed::default()));
                let hook = Recording { seen: o.clone(), stop_after: None, wrong: false };
                ids.push(sched.submit_with(prompt(g, 6, vocab), 24, Vec::new(), None, Vec::new(), Some(Box::new(hook))).expect("submit"));
                seen.push(o);
            }
            while !sched.is_idle() {
                sched.step().expect("step");
            }
            let done = sched.take_finished();
            out.extend(ids.iter().map(|id| done.iter().find(|(i, _)| i == id).map(|(_, v)| v.clone()).unwrap_or_default()));
        }
        let per: Vec<(usize, usize, usize)> = seen.iter().map(|o| {
            let o = o.lock().unwrap();
            (o.spec_calls, o.drafted, o.accepted)
        }).collect();
        (spec, sched.spec_counts(), per, out)
    };
    let (spec, totals, per, toks_spec) = run(None);
    if spec == 0 {
        println!("per-request draft counts: skipped (no MTP head or drafter on this checkpoint)");
    } else {
        let sum = per.iter().fold((0u64, 0u64, 0u64), |a, p| (a.0 + p.0 as u64, a.1 + p.1 as u64, a.2 + p.2 as u64));
        check(
            "per-request draft counts add up to the scheduler's, and some drafts were verified",
            sum == (totals.drafts, totals.draft_tokens, totals.accepted)
                && totals.draft_tokens > 0
                && per.iter().all(|p| p.2 <= p.1 && p.0 <= p.1),
            format!("k {spec}: per request (steps, drafted, accepted) {per:?}, scheduler {totals:?}"),
        );
        let (_, totals0, per0, toks_plain) = run(Some(0));
        check(
            "CONTROL: with speculation off no request reports drafts, and the tokens are the same",
            totals0 == Default::default() && per0.iter().all(|p| *p == (0, 0, 0)) && toks_plain == toks_spec,
            format!("per request {per0:?}, scheduler {totals0:?}, tokens identical {}", toks_plain == toks_spec),
        );
    }

    if failures == 0 {
        println!("servecheck: PASS");
    } else {
        println!("servecheck: FAIL ({failures})");
        std::process::exit(1);
    }
}
