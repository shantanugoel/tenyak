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
//! `--splitcost N1,N2,...` instead measures what one cache-point split costs
//! a cold prompt of each length: time to first token unsplit, and split at
//! 1024 tokens, at the middle, and 4 tokens before the end.
//!
//! `--shared S1,S2,...` measures two conversations that share a system
//! prompt of S tokens (two slots): the second one's TTFT with the cache off,
//! and on, where its system prompt is copied from the first one's slot.
//!
//! `--interleave N` runs N conversations on `--slots S` slots (default 4),
//! round robin for `--turns T` turns (default 3): turn 1 of each is
//! `--history` tokens of its own text, every later turn the previous prompt,
//! its reply and `--new` tokens; `--store-gb G` gives the prefix cache a
//! prefix store of G GiB (`tenyak-serve --prefix-cache-gb`).  It prints each
//! turn's TTFT and cached tokens per conversation, and the memory the prefix
//! cache holds (`TENYAK_KV_CACHE_GB` pools the KV cache, as elsewhere).
//!
//! ```text
//! tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --history 8192,32000,65536
//! tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --splitcost 1536,3072,8192,16384,32768
//! tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --shared 4096,16384,65536
//! tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --interleave 8 --slots 4 --store-gb 4 --history 4096
//! ```

use std::path::Path;
use std::time::Instant;

use tenyak_engine::prefix::PrefixConfig;
use tenyak_engine::scheduler::{SPEC_MAX_K, SPEC_MAX_ROWS};
use tenyak_engine::{Engine, Scheduler};

/// Submit, step until the request emits, then run it to the end.  Returns
/// (TTFT in seconds, generated tokens, cached prompt tokens).
fn turn(sc: &mut Scheduler, prompt: &[u32], n: usize, splits: Vec<usize>) -> (f64, Vec<u32>, usize) {
    turn_at(sc, prompt, n, splits, Vec::new())
}

/// [`turn`] with message boundaries `points` (see `Scheduler::submit_with`).
fn turn_at(sc: &mut Scheduler, prompt: &[u32], n: usize, splits: Vec<usize>, points: Vec<usize>) -> (f64, Vec<u32>, usize) {
    let t0 = Instant::now();
    let id = if splits.is_empty() {
        sc.submit_with(prompt.to_vec(), n, Vec::new(), None, points, None).expect("submit")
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
    let mut splitcost: Vec<usize> = Vec::new();
    let mut shared: Vec<usize> = Vec::new();
    let (mut reply, mut new, mut reps) = (64usize, 256usize, 2usize);
    let (mut interleave, mut nslots, mut turns, mut store_gb) = (0usize, 4usize, 3usize, 0.0f64);
    let mut store_dir: Option<std::path::PathBuf> = None;
    let mut store_disk_gb: f64 = 64.0;
    let mut i = 2;
    while i + 1 < args.len() {
        let v = &args[i + 1];
        match args[i].as_str() {
            "--history" => hist = v.split(',').map(|x| x.parse().expect("--history")).collect(),
            "--reply" => reply = v.parse().expect("--reply"),
            "--new" => new = v.parse().expect("--new"),
            "--reps" => reps = v.parse().expect("--reps"),
            "--splitcost" => splitcost = v.split(',').map(|x| x.parse().expect("--splitcost")).collect(),
            "--shared" => shared = v.split(',').map(|x| x.parse().expect("--shared")).collect(),
            "--interleave" => interleave = v.parse().expect("--interleave"),
            "--slots" => nslots = v.parse().expect("--slots"),
            "--turns" => turns = v.parse().expect("--turns"),
            "--store-gb" => store_gb = v.parse().expect("--store-gb"),
            "--store-dir" => store_dir = Some(std::path::PathBuf::from(v)),
            "--store-disk-gb" => store_disk_gb = v.parse().expect("--store-disk-gb"),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    // real text, cycled to the longest history plus the new messages, in this
    // model's ids: the saved Qwen4 ids for Qwen4, `longdoc.json` and
    // `essay.txt` tokenized with the model's own tokenizer otherwise (#53)
    let loader = tenyak_engine::benchprompt::PromptLoader::new(dir).expect("prompt loader");
    let sources: Vec<Vec<u32>> = ["refdata/prompts/longdoc.ids", "refdata/prompts/essay.ids"]
        .iter()
        .map(|p| loader.must(p))
        .collect();
    let mut text: Vec<u32> = Vec::new();
    if !splitcost.is_empty() {
        hist = splitcost.clone();
    }
    if !shared.is_empty() {
        hist = shared.clone();
    }
    let need = if interleave > 0 {
        interleave * (hist[0] + turns * new) + 4096
    } else {
        hist.iter().max().copied().unwrap_or(0) + 4 * new
    };
    while text.len() < need {
        for s in &sources {
            text.extend(s);
        }
    }
    let max_len = if interleave > 0 {
        hist[0] + turns * (reply + new) + 64
    } else {
        hist.iter().max().unwrap() + reply + 2 * new + 64
    };
    let budget = 16384;
    let slots = if interleave > 0 {
        nslots
    } else if shared.is_empty() {
        1
    } else {
        2
    };
    let engine = Engine::new(dir, budget, slots, max_len, SPEC_MAX_K.max(SPEC_MAX_ROWS) + 1).expect("engine");
    let mut eng = Some(engine);
    // warm-up: the first prefill of a process pays the weight promotion
    {
        let mut sc = Scheduler::new(eng.take().unwrap(), budget, 1024).expect("scheduler");
        turn(&mut sc, &text[..4096], 4, Vec::new());
        eng = Some(sc.into_engine());
    }
    if interleave > 0 {
        let h = hist[0];
        let store = tenyak_engine::kvpool::gib_bytes(store_gb).unwrap_or(0);
        let disk_bytes = store_dir
            .as_ref()
            .and_then(|_| tenyak_engine::kvpool::gib_bytes(store_disk_gb))
            .map_or(0, |b| b as u64);
        let mut sc = Scheduler::new(eng.take().unwrap(), budget, 1024).expect("scheduler");
        sc.enable_prefix_cache(PrefixConfig {
            store_bytes: store,
            store_dir: store_dir.clone(),
            store_disk_bytes: disk_bytes,
            ..PrefixConfig::default()
        })
        .expect("prefix cache");
        sc.prefix_cache_mut().unwrap().set_record(true);
        let pc = sc.prefix_cache().unwrap();
        let e = sc.engine();
        let state = e.state_device_bytes();
        let mib = |b: usize| b as f64 / 1048576.0;
        println!(
            "{interleave} conversations on {slots} slots, {turns} turns: turn 1 {h} tokens, then +reply (up to {reply}) +{new}; \
             per-slot state {:.0} MiB{}, snapshot pool {:.0} MiB, prefix store {:.0} MiB",
            mib(state),
            if e.kv_budget().is_some() { " (KV pooled)" } else { " (KV dense)" },
            mib(pc.device_bytes()),
            mib(store)
        );
        // each conversation's own text, one after another
        let mut prompts: Vec<Vec<u32>> = (0..interleave).map(|c| text[c * (h + turns * new)..c * (h + turns * new) + h].to_vec()).collect();
        let mut kv_peak = 0usize;
        println!("turn  TTFT mean (min-max)          cached of prompt (sum)   from the store");
        for t in 0..turns {
            let mut ttft = Vec::new();
            let (mut cached, mut total) = (0usize, 0usize);
            let s0 = sc.prefix_cache().unwrap().stats().store_hits;
            let mut short = Vec::new();
            for (c, p) in prompts.iter_mut().enumerate() {
                let (tt, out, got) = turn(&mut sc, p, reply, Vec::new());
                if store_dir.is_some() {
                    sc.flush_prefix_disk();
                }
                ttft.push(tt);
                if t > 0 && got + new + 1 < p.len() {
                    short.push(c);
                }
                cached += got;
                total += p.len();
                kv_peak = kv_peak.max(sc.engine().kv_used());
                let off = c * (h + turns * new) + h + t * new;
                p.extend(&out);
                p.extend(&text[off..off + new]);
            }
            let s1 = sc.prefix_cache().unwrap().stats().store_hits;
            let mean = ttft.iter().sum::<f64>() / ttft.len() as f64;
            let (lo, hi) = ttft.iter().fold((f64::INFINITY, 0f64), |a, &x| (a.0.min(x), a.1.max(x)));
            println!(
                "{:>4}  {:>7.0} ms ({:>5.0}-{:>5.0} ms)  {:>8} of {:>8}        {} of {}{}",
                t + 1,
                mean * 1e3,
                lo * 1e3,
                hi * 1e3,
                cached,
                total,
                s1 - s0,
                interleave,
                if short.is_empty() { String::new() } else { format!("  (conversations {short:?} resumed short of their history)") }
            );
        }
        let pc = sc.prefix_cache().unwrap();
        let p = pc.stats();
        print!("prefix cache: {} hits, {} misses, {} from the store", p.hits, p.misses, p.store_hits);
        if let Some(s) = pc.store_stats() {
            print!(
                "; store: {} saves, {} evicted, {} superseded, {} skipped, {} entries / {} points holding {:.0} of {:.0} MiB",
                s.saves,
                s.evictions,
                s.superseded,
                s.skipped,
                s.entries,
                s.points,
                mib(s.used_bytes as usize),
                mib(s.budget_bytes as usize)
            );
            if s.disk_enabled {
                let mut res_pages = 0usize;
                let mut tot_pages = 0usize;
                for (_, p) in pc.disk_entry_paths() {
                    if let Ok((r, t)) = tenyak_engine::prefixdisk::file_resident_pages(&p) {
                        res_pages += r;
                        tot_pages += t;
                    }
                }
                print!(
                    "; disk: {} writes, {} hits ({} tok), {} evicted, {} corrupt, {} entries / {} points holding {:.0} of {:.0} MiB, mincore {res_pages}/{tot_pages} pages",
                    s.disk_writes,
                    s.disk_hits,
                    s.disk_hit_tokens,
                    s.disk_evictions,
                    s.disk_corrupt,
                    s.disk_entries,
                    s.disk_points,
                    mib(s.disk_used_bytes as usize),
                    mib(s.disk_budget_bytes as usize),
                );
            }
        }
        println!();
        if sc.engine().kv_budget().is_some() {
            println!("pooled KV: peak {:.0} MiB backed", mib(kv_peak));
        }
        return;
    }
    if !shared.is_empty() {
        // two conversations with one system prompt of S tokens and different
        // first messages of `new` tokens: the second one's TTFT, cache off
        // and on (the system prompt copied from the first one's slot)
        println!("system  cache  conversation 1 TTFT  conversation 2 TTFT (cached)");
        for &n in &shared {
            let sys = &text[..n];
            let conv = |k: usize| -> Vec<u32> {
                let mut p = sys.to_vec();
                p.extend(&text[n + k * new..n + (k + 1) * new]);
                p
            };
            for cache in [false, true] {
                let (mut t1, mut t2, mut c2) = (f64::INFINITY, f64::INFINITY, 0);
                for _ in 0..reps {
                    let mut sc = Scheduler::new(eng.take().unwrap(), budget, 1024).expect("scheduler");
                    if cache {
                        sc.enable_prefix_cache(PrefixConfig::default()).expect("prefix cache");
                        sc.prefix_cache_mut().unwrap().set_record(true);
                    }
                    let (a, _, _) = turn_at(&mut sc, &conv(0), reply, Vec::new(), vec![n]);
                    let (b, _, c) = turn_at(&mut sc, &conv(1), 4, Vec::new(), vec![n]);
                    t1 = t1.min(a);
                    if b < t2 {
                        (t2, c2) = (b, c);
                    }
                    eng = Some(sc.into_engine());
                }
                println!(
                    "{n:>6}  {:>5}  {:>16.0} ms  {:>9.0} ms ({c2} of {})",
                    if cache { "on" } else { "off" },
                    t1 * 1e3,
                    t2 * 1e3,
                    n + new
                );
            }
        }
        return;
    }
    if !splitcost.is_empty() {
        // the TTFT cost of one cache-point split on a miss: the prompt cold,
        // unsplit and split at 1024 tokens (a system prompt), at its middle,
        // and 4 tokens before its end
        println!("prompt  split at   TTFT (best of {reps})  cost");
        for &n in &splitcost {
            let mut base = 0.0;
            for at in [None, Some(1024), Some(n / 2), Some(n - 4)] {
                let mut best = f64::INFINITY;
                for _ in 0..reps {
                    let mut sc = Scheduler::new(eng.take().unwrap(), budget, 1024).expect("scheduler");
                    let (t, _, _) = turn(&mut sc, &text[..n], 4, at.map(|c| vec![c]).unwrap_or_default());
                    best = best.min(t);
                    eng = Some(sc.into_engine());
                }
                if at.is_none() {
                    base = best;
                }
                println!(
                    "{n:>6}  {:>8}  {:>12.0} ms  {:>+6.0} ms",
                    at.map_or("-".to_string(), |c| c.to_string()),
                    best * 1e3,
                    (best - base) * 1e3
                );
            }
        }
        return;
    }
    println!("history  cache  turn-1 TTFT  turn-2 TTFT (cached)        regenerate TTFT (cached)");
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
