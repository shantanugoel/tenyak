//! Time to first token of a multi-turn chat, with and without the prefix
//! cache.
//!
//! For each history length H: turn 1 is H tokens of text, answered with
//! `--reply` tokens; turn 2 is turn 1's prompt, its reply and `--new` tokens
//! of new message; then turn 2 is sent once more (a regenerate).  Each
//! sequence runs on a scheduler with the prefix cache off (what every request
//! paid before it existed), off with turn 1 split at H - 4 as the cache splits
//! it (`split`), and with the cache on, `--reps` times each, on one slot
//! with the serving defaults (row budget 16384, prefill chunk 1024, MTP
//! speculation).  TTFT is submit to the first emitted token.
//!
//! ```text
//! tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --history 8192,32000,65536
//! ```

use std::path::Path;
use std::time::Instant;

use tenyak_engine::prefix::PrefixConfig;
use tenyak_engine::scheduler::{SPEC_MAX_K, SPEC_MAX_ROWS};
use tenyak_engine::{Engine, Scheduler};

fn read_ids(p: &str) -> Vec<u32> {
    let text = std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    text.split_whitespace().map(|t| t.parse().expect("token id")).collect()
}

/// Submit, step until the request emits, then run it to the end.  Returns
/// (TTFT in seconds, generated tokens, cached prompt tokens).
fn turn(sc: &mut Scheduler, prompt: &[u32], n: usize, splits: Vec<usize>) -> (f64, Vec<u32>, usize) {
    let t0 = Instant::now();
    let id = if splits.is_empty() {
        sc.submit(prompt.to_vec(), n)
    } else {
        sc.submit_split(prompt.to_vec(), n, Vec::new(), None, splits, None).expect("submit")
    };
    let mut ttft = None;
    while !sc.is_idle() {
        let r = sc.step().expect("step");
        if ttft.is_none() && r.emitted.iter().any(|(i, _)| *i == id) {
            ttft = Some(t0.elapsed().as_secs_f64());
        }
    }
    let out = sc.take_finished().into_iter().find(|(i, _)| *i == id).map(|(_, v)| v).unwrap_or_default();
    let cached = sc.take_admissions().last().map_or(0, |a| a.1.cached);
    (ttft.unwrap_or(f64::NAN), out, cached)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(args.get(1).map(String::as_str).unwrap_or("models/qwen4-35b-a3b"));
    let mut hist: Vec<usize> = vec![8192, 32768, 65536];
    let (mut reply, mut new, mut reps) = (64usize, 256usize, 2usize);
    let mut i = 2;
    while i + 1 < args.len() {
        let v = &args[i + 1];
        match args[i].as_str() {
            "--history" => hist = v.split(',').map(|x| x.parse().expect("--history")).collect(),
            "--reply" => reply = v.parse().expect("--reply"),
            "--new" => new = v.parse().expect("--new"),
            "--reps" => reps = v.parse().expect("--reps"),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    // real text, cycled to the longest history plus the new messages
    let mut text: Vec<u32> = Vec::new();
    let sources = ["refdata/prompts/longdoc.ids", "refdata/prompts/essay.ids"];
    let need = hist.iter().max().copied().unwrap_or(0) + 4 * new;
    while text.len() < need {
        for s in sources {
            text.extend(read_ids(s));
        }
    }
    let max_len = hist.iter().max().unwrap() + reply + 2 * new + 64;
    let budget = 16384;
    let engine = Engine::new(dir, budget, 1, max_len, SPEC_MAX_K.max(SPEC_MAX_ROWS) + 1).expect("engine");
    let mut eng = Some(engine);
    println!("history  cache  turn-1 TTFT  turn-2 TTFT (cached)        regenerate TTFT (cached)");
    // warm-up: the first prefill of a process pays the weight promotion
    {
        let mut sc = Scheduler::new(eng.take().unwrap(), budget, 1024).expect("scheduler");
        turn(&mut sc, &text[..4096], 4, Vec::new());
        eng = Some(sc.into_engine());
    }
    for &h in &hist {
        let msg = &text[h..h + new];
        // "split": the cache off, turn 1's prefill split at H - 4 as the cache
        // splits it (the cost of that cache point, without the cache)
        for mode in ["off", "split", "on"] {
            let cache = mode == "on";
            let mut t1s = Vec::new();
            let mut t2s = Vec::new();
            let mut t3s = Vec::new();
            for _ in 0..reps {
                let mut sc = Scheduler::new(eng.take().unwrap(), budget, 1024).expect("scheduler");
                if cache {
                    sc.enable_prefix_cache(PrefixConfig::default()).expect("prefix cache");
                    sc.prefix_cache_mut().unwrap().set_record(true);
                }
                let p1 = &text[..h];
                let split = if mode == "split" { vec![h - 4] } else { Vec::new() };
                let (t1, out1, _) = turn(&mut sc, p1, reply, split);
                t1s.push(t1);
                if mode != "split" {
                    let mut p2 = p1.to_vec();
                    p2.extend(&out1);
                    p2.extend(msg);
                    let (t2, _, c2) = turn(&mut sc, &p2, 8, Vec::new());
                    let (t3, _, c3) = turn(&mut sc, &p2, 8, Vec::new());
                    t2s.push((t2, c2, p2.len()));
                    t3s.push((t3, c3, p2.len()));
                }
                eng = Some(sc.into_engine());
            }
            let best = |v: &[(f64, usize, usize)]| {
                let b = v.iter().cloned().fold((f64::INFINITY, 0, 0), |a, b| if b.0 < a.0 { b } else { a });
                format!("{:>9.0} ms ({:>5} of {})", b.0 * 1e3, b.1, b.2)
            };
            let t1 = t1s.iter().cloned().fold(f64::INFINITY, f64::min);
            let (t2, t3) = if t2s.is_empty() { ("-".to_string(), "-".to_string()) } else { (best(&t2s), best(&t3s)) };
            println!("{h:>7}  {mode:>5}  {:>9.0} ms  {t2:<24}  {t3}", t1 * 1e3);
        }
    }
}
