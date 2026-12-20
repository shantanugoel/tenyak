//! `n > 1` check: a prompt prefilled once and forked into `n` sequences
//! computes, for every choice, exactly what a single request computes.
//!
//! The reference of choice `i` is the same prompt as a request of its own
//! on a cleared slot, sampled with choice `i`'s seed, its prefill calls
//! ending where the first choice's did (the prefix-cache rule:
//! `Scheduler::submit_split`).  Every logits row a choice samples from must
//! be bit-identical to its reference's (compared as a hash of the row's
//! bits), and so must the tokens.  Decoding several choices in one call
//! computes each row as a one-row call would (the row-invariant range, up
//! to 16 rows), so this holds for choices decoded side by side.
//!
//! Covered (4 slots):
//!
//! * `n = 4`, sampled, every choice forked at once: each choice equals its
//!   reference; at the fork every copied slot's whole state (KV rows,
//!   pooled indexer keys, the MTP head's rows, the running state) equals
//!   the first choice's; the batches fed the prompt's rows once;
//! * the same request again: the same choices (reproducible with a seed);
//! * greedy `n = 2`: two identical choices, equal to the greedy reference;
//! * `n = 6` on 4 slots: two choices wait and start from the saved state as
//!   slots free up (prefix cache on and off), each equal to its reference,
//!   in the slot a finished choice left or with the rows copied from a
//!   choice still decoding;
//!   a waiting choice cancelled before it starts, and the rest unaffected;
//! * `max_new_tokens` 0: every choice ends without a token;
//! * speculative decoding (MTP k = 1 and 3; DFlash2 with `--drafter dflash2`):
//!   the choices of `n = 4` and `n = 6` are token-identical to plain.
//!
//! Negative controls: a fork that copies the rows but not the running state,
//! and a waiting choice started without restoring the saved state, must make
//! those choices differ from their references.
//!
//! `--bench L[,L...]` instead measures the time to first token of one
//! `L`-token prompt as `n = 1`, as `n = 4`, and as four `n = 1` requests
//! sent at once (four prefills), with tenyak-serve's defaults (row budget
//! 16384, prefill chunk 1024, MTP k = 1, prefix cache off); best of 3.
//!
//! ```text
//! tools/gpu ./target/release/forkcheck tools/oracle/tiny-model-mtp
//! tools/gpu ./target/release/forkcheck models/qwen4-35b-a3b --drafter dflash2 --drafter-dir models/dflash2
//! tools/gpu --exclusive ./target/release/forkcheck models/qwen4-35b-a3b --bench 4096,16384
//! ```

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use tenyak_engine::checkkit;
use tenyak_engine::prefix::PrefixConfig;
use tenyak_engine::scheduler::{FinishReason, ForkFault, ForkInfo, RequestHooks, SPEC_MAX_ROWS};
use tenyak_engine::{Engine, Scheduler};
use tenyak_model::ModelConfig;

/// What one choice produced.
#[derive(Clone, Debug, Default, PartialEq)]
struct Out {
    tokens: Vec<u32>,
    /// FNV-1a of the bits of every logits row the choice sampled from.
    hashes: Vec<u64>,
    finished: Option<FinishReason>,
}

struct Rec {
    out: Rc<RefCell<Out>>,
    /// Seeded temperature sampling instead of greedy.
    seed: Option<u64>,
}

fn fnv(row: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for x in row {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

impl RequestHooks for Rec {
    fn sample(&mut self, row: &mut [f32]) -> u32 {
        self.out.borrow_mut().hashes.push(fnv(row));
        let Some(state) = self.seed.as_mut() else {
            return tenyak_engine::pick::argmax(row);
        };
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f64;
        for x in row.iter_mut() {
            *x = ((*x - m) / 1.2).exp();
            sum += *x as f64;
        }
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        let u = (*state >> 11) as f64 / (1u64 << 53) as f64 * sum;
        let mut acc = 0f64;
        for (i, x) in row.iter().enumerate() {
            acc += *x as f64;
            if acc >= u {
                return i as u32;
            }
        }
        (row.len() - 1) as u32
    }
    fn on_token(&mut self, t: u32) -> bool {
        self.out.borrow_mut().tokens.push(t);
        false
    }
    fn on_finish(&mut self, _tokens: &[u32], reason: FinishReason) {
        self.out.borrow_mut().finished = Some(reason);
    }
}

const SEED: u64 = 0x9E3779B97F4A7C15;

/// The engine is handed from scheduler to scheduler (the real model fits once).
struct Ctx {
    eng: Option<Engine>,
    budget: usize,
    chunk: usize,
    pcfg: PrefixConfig,
    m: usize,
}

/// One `n > 1` run.
struct Group {
    outs: Vec<Out>,
    forks: Vec<ForkInfo>,
    /// Ends of the first choice's prefill calls.
    splits: Vec<usize>,
    /// Parts of the state that differ between a choice forked at once and
    /// the first choice, at the fork.
    digest_diff: Vec<String>,
    /// Rows the batches fed, over the whole run.
    rows: usize,
    spec_steps: u64,
}

impl Ctx {
    fn sched(&mut self, spec: usize, cache: bool) -> Scheduler {
        let mut sc = Scheduler::new(self.eng.take().expect("engine"), self.budget, self.chunk).expect("scheduler");
        sc.set_speculative(spec);
        assert_eq!(sc.speculative() > 0, spec > 0, "speculation {spec} was not enabled");
        if cache {
            sc.enable_prefix_cache(self.pcfg.clone()).expect("prefix cache");
            sc.prefix_cache_mut().unwrap().set_record(true);
        }
        sc
    }
    fn put(&mut self, sc: Scheduler) {
        self.eng = Some(sc.into_engine());
    }

    /// Submit `prompt` with `n` choices (`seeded`: choice `i` samples with
    /// seed `SEED + i`, else greedy) and run it to the end; `cancel` cancels
    /// those choices right after submitting.
    #[allow(clippy::too_many_arguments)]
    fn group(&mut self, prompt: &[u32], n: usize, max_new: usize, seeded: bool, spec: usize, cache: bool, fault: ForkFault, cancel: &[usize]) -> Group {
        self.group_copy(prompt, n, max_new, seeded, spec, cache, fault, cancel, false)
    }

    /// [`Ctx::group`]; `copy`: a choice that waits copies its rows from
    /// another slot of the request (`Scheduler::set_fork_copy`).
    #[allow(clippy::too_many_arguments)]
    fn group_copy(&mut self, prompt: &[u32], n: usize, max_new: usize, seeded: bool, spec: usize, cache: bool, fault: ForkFault, cancel: &[usize], copy: bool) -> Group {
        let mut sc = self.sched(spec, cache);
        sc.set_fork_record(true);
        sc.set_fork_fault(fault);
        sc.set_fork_copy(copy);
        let outs: Vec<Rc<RefCell<Out>>> = (0..n).map(|_| Rc::new(RefCell::new(Out::default()))).collect();
        let hooks: Vec<Option<Box<dyn RequestHooks>>> = outs
            .iter()
            .enumerate()
            .map(|(i, o)| Some(Box::new(Rec { out: o.clone(), seed: seeded.then_some(SEED + i as u64) }) as Box<dyn RequestHooks>))
            .collect();
        let ids = sc.submit_n(prompt.to_vec(), max_new, Vec::new(), None, Vec::new(), hooks).expect("submit_n");
        for &c in cancel {
            assert!(sc.cancel(ids[c]), "choice {c} was not active");
        }
        let mut forks = Vec::new();
        let mut digest_diff = Vec::new();
        let mut splits = Vec::new();
        let mut rows = 0usize;
        let mut guard = 0usize;
        while !sc.is_idle() {
            rows += sc.step().expect("step").rows;
            let f = sc.take_forks();
            if !f.is_empty() && forks.is_empty() {
                // the step that forked: every copy holds the first choice's
                // state (the head fill they owe runs at the next step)
                let parent = sc.engine().slot_digest(f[0].from).expect("digest");
                for fi in f.iter().filter(|x| !x.deferred) {
                    let d = sc.engine().slot_digest(fi.slot).expect("digest");
                    for (a, b) in parent.iter().zip(&d) {
                        if a.1 != b.1 {
                            digest_diff.push(format!("choice {}: {}", fi.id - ids[0], a.0));
                        }
                    }
                }
                if let Some(pc) = sc.prefix_cache() {
                    splits = pc.entry(f[0].slot).expect("entry").calls.iter().copied().filter(|&c| c <= f[0].pos).collect();
                }
            }
            forks.extend(f);
            guard += 1;
            assert!(guard < 100_000, "the scheduler did not converge");
        }
        let finished: Vec<u64> = sc.take_finished().iter().map(|x| x.0).collect();
        for id in &ids {
            assert!(finished.contains(id), "request {id} never finished");
        }
        let spec_steps = sc.spec_stats().0;
        self.put(sc);
        let outs = outs.iter().map(|o| o.borrow().clone()).collect();
        Group { outs, forks, splits, digest_diff, rows, spec_steps }
    }

    /// Choice `i`'s reference: `prompt` alone on a cleared slot with seed
    /// `SEED + i`, its calls ending at `splits`.
    fn reference(&mut self, prompt: &[u32], i: usize, seeded: bool, splits: &[usize], cache: bool) -> Out {
        let mut sc = self.sched(0, cache);
        let out = Rc::new(RefCell::new(Out::default()));
        let hooks: Box<dyn RequestHooks> = Box::new(Rec { out: out.clone(), seed: seeded.then_some(SEED + i as u64) });
        if cache {
            sc.submit_split(prompt.to_vec(), self.m, Vec::new(), None, splits.to_vec(), Some(hooks)).expect("submit");
        } else {
            sc.submit_with(prompt.to_vec(), self.m, Vec::new(), None, Vec::new(), Some(hooks)).expect("submit");
        }
        while !sc.is_idle() {
            sc.step().expect("step");
        }
        if cache {
            let adm = sc.take_admissions().pop().expect("an admission").1;
            assert_eq!(adm.cached, 0, "a reference must not resume");
        }
        self.put(sc);
        let o = out.borrow().clone();
        o
    }
}

/// Greedy, noting when the first token came.
struct Clock {
    first: Rc<RefCell<Option<Instant>>>,
}

impl RequestHooks for Clock {
    fn sample(&mut self, row: &mut [f32]) -> u32 {
        tenyak_engine::pick::argmax(row)
    }
    fn on_token(&mut self, _t: u32) -> bool {
        self.first.borrow_mut().get_or_insert_with(Instant::now);
        false
    }
    fn on_finish(&mut self, _tokens: &[u32], _reason: FinishReason) {}
}

/// `--bench`: time to first token, n = 1 vs n = 4 vs four requests.
fn bench(dir: &Path, lens: &[usize]) {
    // the document in this model's ids (re-tokenized for a non-Qwen4
    // tokenizer, #53); a checkpoint without a tokenizer gets the saved ids,
    // folded into its vocabulary below
    let doc: Vec<u32> = {
        let loader = tenyak_engine::benchprompt::PromptLoader::new(dir).expect("prompt loader");
        if loader.tokenizer().is_some() {
            loader.must("refdata/prompts/longdoc.ids")
        } else {
            tenyak_engine::benchprompt::read_ids(Path::new("refdata/prompts/longdoc.ids")).expect("longdoc.ids")
        }
    };
    // (on models with smaller vocab: fold OOB ids into the model's vocabulary)
    let vocab = ModelConfig::from_dir(dir).expect("config").common.unpadded_vocab_size;
    let doc: Vec<u32> = if vocab < 1024 {
        doc.iter().map(|&t| 8 + t % (vocab as u32 - 9)).collect()
    } else {
        doc.iter().map(|&t| if (t as usize) < vocab { t } else { 8 + t % (vocab as u32 - 9) }).collect()
    };
    let max = lens.iter().copied().max().unwrap_or(0);
    let mut eng = Some(checkkit::build(checkkit::options(dir, 16384, 4, max + 64, SPEC_MAX_ROWS)).expect("engine"));
    println!("| prompt | n=1 | n=4: first choice / all 4 | 4 requests of n=1: first / all 4 |");
    println!("|---|---|---|---|");
    for &len in lens {
        let prompt: Vec<u32> = doc.iter().cycle().take(len).copied().collect();
        // (first token of the first choice, of the last) in ms
        let mut run = |n: usize, fork: bool| -> (f64, f64) {
            let mut sc = Scheduler::new(eng.take().unwrap(), 16384, 1024).expect("scheduler");
            sc.set_speculative(1);
            let firsts: Vec<Rc<RefCell<Option<Instant>>>> = (0..n).map(|_| Rc::new(RefCell::new(None))).collect();
            let hooks = |f: &Rc<RefCell<Option<Instant>>>| Some(Box::new(Clock { first: f.clone() }) as Box<dyn RequestHooks>);
            let t0 = Instant::now();
            if fork {
                sc.submit_n(prompt.clone(), 2, Vec::new(), None, Vec::new(), firsts.iter().map(hooks).collect()).expect("submit_n");
            } else {
                for f in &firsts {
                    sc.submit_with(prompt.clone(), 2, Vec::new(), None, Vec::new(), hooks(f)).expect("submit");
                }
            }
            while !sc.is_idle() {
                sc.step().expect("step");
            }
            eng = Some(sc.into_engine());
            let ms: Vec<f64> = firsts.iter().map(|f| f.borrow().expect("a first token").duration_since(t0).as_secs_f64() * 1e3).collect();
            (ms.iter().cloned().fold(f64::INFINITY, f64::min), ms.iter().cloned().fold(0.0, f64::max))
        };
        run(1, false); // warm-up
        let best = |v: Vec<(f64, f64)>| v.into_iter().fold((f64::INFINITY, f64::INFINITY), |a, b| (a.0.min(b.0), a.1.min(b.1)));
        let one = best((0..3).map(|_| run(1, false)).collect());
        let four = best((0..3).map(|_| run(4, true)).collect());
        let sep = best((0..3).map(|_| run(4, false)).collect());
        println!(
            "| {len} | {:.0} ms | {:.0} / {:.0} ms | {:.0} / {:.0} ms |",
            one.0, four.0, four.1, sep.0, sep.1
        );
    }
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 2 {
        eprintln!("usage: forkcheck <model-dir> [--bench L[,L...]]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    if args.get(2).map(String::as_str) == Some("--bench") {
        let lens: Vec<usize> = args.get(3).expect("--bench L[,L...]").split(',').map(|x| x.parse().expect("a length")).collect();
        bench(dir, &lens);
        return;
    }
    let cfg = ModelConfig::from_dir(dir).expect("config");
    let vocab = cfg.common.unpadded_vocab_size;
    let tiny = vocab < 1024;
    let (budget, chunk, max_len, m) = if tiny { (32, 16, 1024, 12) } else { (1024, 512, 8192, 24) };
    let pcfg = if tiny {
        PrefixConfig { checkpoints: 4, tail_min_prompt: 48, tail: 4, min_spacing: 64, min_split: 16, store_bytes: 0, ..PrefixConfig::default() }
    } else {
        PrefixConfig::default()
    };
    let prompt: Vec<u32> = if tiny {
        // the tiny model's ids 2..=5 are its image/video/vision markers
        (0..100).map(|i| (8 + (977 + i * 13 + i * i * 7) % (vocab - 9)) as u32).collect()
    } else {
        let doc: Vec<u32> = std::fs::read_to_string("refdata/prompts/longdoc.ids")
            .expect("refdata/prompts/longdoc.ids")
            .split_whitespace()
            .map(|t| {
                let t: u32 = t.parse().unwrap();
                if (t as usize) < vocab { t } else { 8 + t % (vocab as u32 - 9) }
            })
            .collect();
        doc[1031..1031 + 2600].to_vec()
    };
    let eng = checkkit::build(checkkit::options(dir, budget, 4, max_len, SPEC_MAX_ROWS)).expect("engine");
    let has_head = eng.drafter_caps().name == "mtp";
    let has_dspark = eng.drafter_caps().name == "dspark";
    let mut ctx = Ctx { eng: Some(eng), budget, chunk, pcfg, m };
    let mut fails = 0usize;
    let mut fail = |msg: String| {
        println!("FAIL {msg}");
        fails += 1;
    };
    let pl = prompt.len();
    let none = ForkFault::None;

    // ---- n = 4, every choice forked at once --------------------------------
    let a = ctx.group(&prompt, 4, m, true, 0, true, none, &[]);
    let immediate = a.forks.iter().filter(|f| !f.deferred).count();
    let decoded: usize = a.outs.iter().map(|o| o.tokens.len().saturating_sub(1)).sum();
    println!(
        "n=4: prompt {pl} tokens in calls ending at {:?}; {immediate} choices forked at once from slot {}; {} rows fed = prompt {pl} + {decoded} decode rows",
        a.splits,
        a.forks.first().map_or(0, |f| f.from),
        a.rows
    );
    if immediate != 3 || a.forks.iter().any(|f| f.pos != pl) {
        fail(format!("n=4: expected 3 forks at {pl}, got {:?}", a.forks));
    }
    if a.rows != pl + decoded {
        fail(format!("n=4: {} rows fed, not one prefill ({pl}) + {decoded} decode rows", a.rows));
    }
    if a.digest_diff.is_empty() {
        println!("n=4: at the fork every copy's state is the first choice's (KV rows, pooled keys, head rows, running state)");
    } else {
        fail(format!("n=4: copied state differs: {:?}", a.digest_diff));
    }
    let mut refs = Vec::new();
    for i in 0..4 {
        let r = ctx.reference(&prompt, i, true, &a.splits, true);
        let same = r.tokens == a.outs[i].tokens && r.hashes == a.outs[i].hashes;
        println!(
            "n=4 choice {i} (seed+{i}): {} tokens, {} logits rows {} its own request split alike",
            a.outs[i].tokens.len(),
            a.outs[i].hashes.len(),
            if same { "bit-identical to" } else { "DIFFER from" }
        );
        if !same || r.hashes.is_empty() {
            fail(format!("n=4 choice {i} differs from its reference"));
        }
        refs.push(r);
    }
    let distinct = (1..4).filter(|&i| a.outs[i].tokens != a.outs[0].tokens).count();
    if distinct == 0 {
        fail("n=4 sampled: every choice is the same (seeds not applied?)".into());
    }
    // reproducible
    let again = ctx.group(&prompt, 4, m, true, 0, true, none, &[]);
    let same = again.outs == a.outs;
    println!("n=4 again with the same seed: {}", if same { "identical choices" } else { "DIFFERENT choices" });
    if !same {
        fail("n=4 is not reproducible".into());
    }

    // ---- greedy n = 2 -------------------------------------------------------
    let g = ctx.group(&prompt, 2, m, false, 0, true, none, &[]);
    let gref = ctx.reference(&prompt, 0, false, &g.splits, true);
    let ok = g.outs[0] == g.outs[1] && g.outs[0].tokens == gref.tokens && g.outs[0].hashes == gref.hashes;
    println!("greedy n=2: two {} choices{}", if g.outs[0] == g.outs[1] { "identical" } else { "DIFFERENT" }, if ok { ", equal to the greedy reference" } else { "" });
    if !ok {
        fail("greedy n=2: the choices differ from each other or from the reference".into());
    }

    // ---- n = 6 on 4 slots ---------------------------------------------------
    let mut runs6: Vec<(bool, Vec<Out>)> = Vec::new();
    for cache in [true, false] {
        let d = ctx.group(&prompt, 6, m, true, 0, cache, none, &[]);
        let waited: Vec<usize> = d.forks.iter().filter(|f| f.deferred).map(|f| (f.id - d.forks[0].parent) as usize).collect();
        let mut same = 0;
        for i in 0..6 {
            let r = if i < 4 && cache { refs[i].clone() } else { ctx.reference(&prompt, i, true, &d.splits, cache) };
            if r.tokens == d.outs[i].tokens && r.hashes == d.outs[i].hashes && !r.hashes.is_empty() {
                same += 1;
            } else {
                fail(format!("n=6 (cache {cache}) choice {i} differs from its reference"));
            }
        }
        println!(
            "n=6 on 4 slots, prefix cache {}: choices {waited:?} waited for a slot ({}); {same} of 6 bit-identical to their references",
            if cache { "on" } else { "off" },
            d.forks.iter().filter(|f| f.deferred).map(|f| format!("slot {} rows from {}", f.slot, f.from)).collect::<Vec<_>>().join(", ")
        );
        if waited.len() != 2 {
            fail(format!("n=6: {} choices waited, expected 2", waited.len()));
        }
        // (with the cache off the prompt is not split at its cache points,
        // so the two runs' numbers differ on the real model)
        runs6.push((cache, d.outs));
    }
    let deferred_outs = runs6.iter().find(|r| r.0).map(|r| r.1.clone()).expect("the cache-on run");
    // rows copied from a slot whose choice is still decoding (what a slot
    // another request freed gets)
    for cache in [true, false] {
        let c = ctx.group_copy(&prompt, 6, m, true, 0, cache, none, &[], true);
        let copied: Vec<String> = c.forks.iter().filter(|f| f.deferred && f.from != f.slot).map(|f| format!("slot {} from slot {}", f.slot, f.from)).collect();
        let same = runs6.iter().any(|(k, o)| *k == cache && c.outs == *o);
        println!(
            "n=6, waiting choices copy their rows ({}), prefix cache {}: choices {} the in-place run's",
            copied.join(", "),
            if cache { "on" } else { "off" },
            if same { "bit-identical to" } else { "DIFFER from" }
        );
        if copied.len() != 2 || !same {
            fail(format!("n=6 with copied rows (cache {cache})"));
        }
    }
    // a waiting choice cancelled before it starts
    {
        let c = ctx.group(&prompt, 6, m, true, 0, true, none, &[5]);
        let rest_ok = (0..5).all(|i| c.outs[i] == deferred_outs[i]);
        let gone = c.outs[5].tokens.is_empty() && c.outs[5].finished.is_none();
        println!(
            "n=6 with choice 5 cancelled while waiting: it never ran: {gone}; choices 0..5 unchanged: {rest_ok}; {} forks",
            c.forks.len()
        );
        if !rest_ok || !gone || c.forks.len() != 4 {
            fail("n=6 with a cancelled waiting choice".into());
        }
    }
    // max_new_tokens 0: the prompt only
    {
        let z = ctx.group(&prompt, 3, 0, true, 0, true, none, &[]);
        let ok = z.outs.iter().all(|o| o.tokens.is_empty() && o.finished == Some(FinishReason::Length)) && z.forks.is_empty() && z.rows == pl;
        println!("n=3 with max_new_tokens 0: every choice ended without a token after {} rows: {ok}", z.rows);
        if !ok {
            fail("n=3 with max_new_tokens 0".into());
        }
    }

    // ---- negative controls ---------------------------------------------------
    {
        let bad = ctx.group(&prompt, 4, m, true, 0, true, ForkFault::SkipRunning, &[]);
        let caught = (1..4).filter(|&i| bad.outs[i].hashes != refs[i].hashes).count();
        let ok = caught == 3 && !bad.digest_diff.is_empty() && bad.outs[0] == a.outs[0];
        println!(
            "NEGATIVE CONTROL fork without the running state: {caught} of 3 copies differ from their references, state differs in {:?}{}",
            bad.digest_diff,
            if ok { " (ok)" } else { "" }
        );
        if !ok {
            fail("negative control SkipRunning was not caught".into());
        }
        let bad = ctx.group(&prompt, 6, m, true, 0, true, ForkFault::SkipRestore, &[]);
        let deferred: Vec<usize> = bad.forks.iter().filter(|f| f.deferred).map(|f| (f.id - f.parent) as usize).collect();
        let caught = deferred.iter().filter(|&&i| bad.outs[i].hashes != deferred_outs[i].hashes).count();
        let others = (0..6).filter(|i| !deferred.contains(i)).all(|i| bad.outs[i] == deferred_outs[i]);
        let ok = deferred.len() == 2 && caught == 2 && others;
        println!(
            "NEGATIVE CONTROL waiting choice started without the saved state: {caught} of {} differ, the others unchanged: {others}{}",
            deferred.len(),
            if ok { " (ok)" } else { "" }
        );
        if !ok {
            fail("negative control SkipRestore was not caught".into());
        }
    }

    // ---- speculation == plain ---------------------------------------------------
    let mut runs: Vec<(String, usize)> = Vec::new();
    if has_head {
        runs.push(("MTP k=1".into(), 1));
        runs.push(("MTP k=3".into(), 3));
    }
    if has_dspark {
        runs.push(("DSpark".into(), 1));
    }
    let check_spec = |name: &str, ctx: &mut Ctx, k: usize, fail: &mut dyn FnMut(String)| {
        let s4 = ctx.group(&prompt, 4, m, true, k, true, none, &[]);
        let s6 = ctx.group(&prompt, 6, m, true, k, true, none, &[]);
        let ok4 = s4.outs.iter().zip(&a.outs).all(|(x, y)| x.tokens == y.tokens);
        let ok6 = s6.outs.iter().zip(&deferred_outs).all(|(x, y)| x.tokens == y.tokens);
        println!(
            "{name}: n=4 {} plain, n=6 on 4 slots {} plain ({} + {} speculative steps)",
            if ok4 { "token-identical to" } else { "DIFFERS from" },
            if ok6 { "token-identical to" } else { "DIFFERS from" },
            s4.spec_steps,
            s6.spec_steps
        );
        if !ok4 || !ok6 {
            fail(format!("{name}: speculative choices differ from plain"));
        }
        if s4.spec_steps == 0 || s6.spec_steps == 0 {
            fail(format!("{name}: no speculative step ran"));
        }
    };
    for (name, k) in &runs {
        check_spec(name, &mut ctx, *k, &mut fail);
    }
    if let Some(df) = ctx.eng.as_ref().and_then(|e| e.planned_dflash()).map(Path::to_path_buf) {
        let mut e = ctx.eng.take().unwrap();
        e.enable_dflash(&df, tenyak_engine::arch::qwen4::dflash::MAX_BLOCK).expect("dflash");
        ctx.eng = Some(e);
        let p = ctx.group(&prompt, 4, m, true, 0, true, none, &[]);
        let same = p.outs == a.outs;
        println!("plain n=4 with the DFlash2 drafter loaded: {}", if same { "identical" } else { "DIFFERS" });
        if !same {
            fail("plain decoding changed with the DFlash2 drafter loaded".into());
        }
        check_spec("DFlash2", &mut ctx, 1, &mut fail);
    }

    if fails == 0 {
        println!("forkcheck: PASS");
    } else {
        println!("forkcheck: FAIL ({fails})");
        std::process::exit(1);
    }
}
