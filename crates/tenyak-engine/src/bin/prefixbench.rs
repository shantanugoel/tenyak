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
//! cache holds (`--kv-cache-gb` pools the KV cache, as elsewhere).
//!
//! `--snapshot-copy N` times the production `Engine::copy_running` snapshot
//! copy (the live recurrent state, `prefix_snapshot_bytes()`) N times between
//! two slots and prints the mean per copy.
//!
//! `--agent a|b|a,b` reproduces issue #59 (agent clients with long prompts), in
//! two separate phases, each on `--slots` slots (default 4):
//!
//! * **A, the snapshot pool**: four conversations (`--agent-hist`, the long
//!   one last, all behind one `--agent-sys` system block, message boundaries
//!   every `--agent-msg-every`) take their first turns, the long one last,
//!   then `--agent-turns` turns round-robin.  Arms: the eviction policy
//!   (`--evict lru|fair|both`) times how the next turn re-renders the reply
//!   (`--rerender exact|cut|both`; `cut` keeps its first half, as a stop
//!   overshoot or a re-tokenised reply would, so the next turn needs the
//!   conversation's prompt-end snapshot).  Reports each turn's resume point and
//!   TTFT, the pool's evictions, and whether the system block is still cached.
//! * **B, resume from a busy slot**: one `--agent-long` token prompt generating
//!   `--agent-long-reply` tokens; after `--agent-overlap` of them its next turn
//!   is sent (a free slot copies it from the busy one).  Arms:
//!   `--reply-every 0|N|both` (both = 0 and 64), `--agent-reps` times,
//!   alternated.  Reports that turn's resume point and TTFT and the first
//!   turn's solo decode tok/s.
//!
//! Every request masks the EOS and vision placeholder ids, so replies reach
//! their length and never end a match.  `--json FILE` writes one object per arm.
//!
//! ```text
//! tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --agent a,b --json tmp/g8/after.json
//! tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --history 8192,32000,65536
//! tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --splitcost 1536,3072,8192,16384,32768
//! tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --shared 4096,16384,65536
//! tools/gpu --exclusive ./target/release/prefixbench models/qwen4-35b-a3b --interleave 8 --slots 4 --store-gb 4 --history 4096
//! ```

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use tenyak_engine::checkkit;
use tenyak_engine::prefix::{Admission, CachePoint, EvictPolicy, PrefixConfig, PrefixStats};
use tenyak_engine::scheduler::{FinishReason, RequestHooks};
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

// ---------------------------------------------------------------- --agent

/// Greedy decoding with the EOS and vision placeholder ids masked, so a
/// reply always reaches its length (and a placeholder never ends a match).
struct Masked {
    out: Rc<RefCell<Vec<u32>>>,
    ban: Rc<Vec<usize>>,
}

impl RequestHooks for Masked {
    fn sample(&mut self, row: &mut [f32]) -> u32 {
        for &b in self.ban.iter() {
            if let Some(x) = row.get_mut(b) {
                *x = f32::NEG_INFINITY;
            }
        }
        tenyak_engine::pick::argmax(row)
    }
    fn on_token(&mut self, t: u32) -> bool {
        self.out.borrow_mut().push(t);
        false
    }
    fn on_finish(&mut self, _tokens: &[u32], _reason: FinishReason) {}
}

struct AgentArgs {
    phases: String,
    hist: Vec<usize>,
    sys: usize,
    msg_every: usize,
    new: usize,
    reply: usize,
    turns: usize,
    long: usize,
    long_reply: usize,
    overlap: usize,
    reps: usize,
    evict: String,
    rerender: String,
    reply_every: String,
    json: Option<std::path::PathBuf>,
    slots: usize,
}

/// One request run to the end on its own: TTFT, its tokens, its admission.
struct Turn {
    ttft: f64,
    out: Vec<u32>,
    adm: Admission,
}

fn agent_turn(sc: &mut Scheduler, prompt: &[u32], n: usize, points: Vec<usize>, ban: &Rc<Vec<usize>>) -> Turn {
    let t0 = Instant::now();
    let out = Rc::new(RefCell::new(Vec::new()));
    let hooks = Masked { out: out.clone(), ban: ban.clone() };
    let id = sc.submit_with(prompt.to_vec(), n, Vec::new(), None, points, Some(Box::new(hooks))).expect("submit");
    let mut ttft = None;
    while !sc.is_idle() {
        let r = sc.step().expect("step");
        if ttft.is_none() && r.emitted.iter().any(|(i, _)| *i == id) {
            ttft = Some(t0.elapsed().as_secs_f64());
        }
    }
    sc.take_finished();
    let adm = sc.take_admissions().into_iter().find(|a| a.0 == id).expect("an admission").1;
    let out = out.borrow().clone();
    Turn { ttft: ttft.unwrap_or(f64::NAN), out, adm }
}

fn src_name(a: &Admission) -> &'static str {
    a.source.map_or("miss", |s| s.as_str())
}

/// One request of phase A.
#[derive(Clone, Debug)]
struct ReqA {
    conv: usize,
    turn: usize,
    prompt: usize,
    prev_end: usize,
    cached: usize,
    source: &'static str,
    ttft: f64,
}

struct ArmA {
    policy: &'static str,
    rerender: &'static str,
    reqs: Vec<ReqA>,
    stats: PrefixStats,
    sys_held: bool,
    seconds: f64,
}

impl ArmA {
    fn later(&self) -> impl Iterator<Item = &ReqA> {
        self.reqs.iter().filter(|r| r.turn >= 2)
    }
    fn sum_cached(&self) -> usize {
        self.later().map(|r| r.cached).sum()
    }
    fn sum_ttft(&self) -> f64 {
        self.later().map(|r| r.ttft).sum()
    }
    /// Turn >= 2 requests that resumed short of the previous prompt's end.
    fn short(&self) -> Vec<(usize, usize)> {
        self.later().filter(|r| r.cached < r.prev_end).map(|r| (r.conv, r.turn)).collect()
    }
}

#[allow(clippy::too_many_arguments)]
fn phase_a(
    eng: &mut Option<Engine>,
    budget: usize,
    text: &[u32],
    a: &AgentArgs,
    ban: &Rc<Vec<usize>>,
    policy: EvictPolicy,
    cut: bool,
) -> ArmA {
    let t_arm = Instant::now();
    let mut sc = Scheduler::new(eng.take().unwrap(), budget, 1024).expect("scheduler");
    sc.enable_prefix_cache(PrefixConfig { reply_every: 0, ..PrefixConfig::default() }).expect("prefix cache");
    let pc = sc.prefix_cache_mut().unwrap();
    pc.set_record(true);
    pc.set_evict_policy(policy);
    let n = a.hist.len();
    // text layout: the system block, then each conversation's own window (its
    // first-turn body, then `new` tokens for each later turn)
    let sys = &text[..a.sys];
    let mut start = vec![0usize; n];
    let mut at = a.sys;
    for c in 0..n {
        start[c] = at;
        at += (a.hist[c] - a.sys) + a.turns * a.new;
    }
    let mut prompts: Vec<Vec<u32>> = Vec::new();
    let mut points: Vec<Vec<usize>> = Vec::new();
    let mut reqs = Vec::new();
    let mut replies: Vec<Vec<u32>> = vec![Vec::new(); n];
    for t in 1..=a.turns {
        for c in 0..n {
            let (prompt, prev_end) = if t == 1 {
                let mut p = sys.to_vec();
                p.extend(&text[start[c]..start[c] + a.hist[c] - a.sys]);
                let mut pts = vec![a.sys];
                let mut x = a.sys + a.msg_every;
                while x < p.len() {
                    pts.push(x);
                    x += a.msg_every;
                }
                prompts.push(p.clone());
                points.push(pts);
                (p, 0)
            } else {
                let keep = if cut { replies[c].len() / 2 } else { replies[c].len() };
                let prev_end = prompts[c].len();
                let mut p = prompts[c].clone();
                p.extend(&replies[c][..keep]);
                points[c].push(p.len());
                let off = start[c] + (a.hist[c] - a.sys) + (t - 2) * a.new;
                p.extend(&text[off..off + a.new]);
                prompts[c] = p.clone();
                (p, prev_end)
            };
            let r = agent_turn(&mut sc, &prompt, a.reply, points[c].clone(), ban);
            println!(
                "  A {:>4} {:>5} conv {c} turn {t}: prompt {:>6}, resumed at {:>6} ({}{}), TTFT {:>7.0} ms",
                policy_name(policy),
                if cut { "cut" } else { "exact" },
                prompt.len(),
                r.adm.cached,
                src_name(&r.adm),
                if t > 1 && r.adm.cached < prev_end { ", SHORT of the previous prompt" } else { "" },
                r.ttft * 1e3
            );
            reqs.push(ReqA { conv: c, turn: t, prompt: prompt.len(), prev_end, cached: r.adm.cached, source: src_name(&r.adm), ttft: r.ttft });
            replies[c] = r.out;
        }
    }
    let pc = sc.prefix_cache().unwrap();
    let stats = pc.stats();
    let sys_held = (0..sc.engine().slots()).any(|s| pc.entry(s).is_some_and(|e| e.snapshots.iter().any(|&(p, _)| p == a.sys)));
    *eng = Some(sc.into_engine());
    ArmA { policy: policy_name(policy), rerender: if cut { "cut" } else { "exact" }, reqs, stats, sys_held, seconds: t_arm.elapsed().as_secs_f64() }
}

fn policy_name(p: EvictPolicy) -> &'static str {
    match p {
        EvictPolicy::Lru => "lru",
        EvictPolicy::Fair => "fair",
    }
}

struct ArmB {
    reply_every: usize,
    rep: usize,
    /// Turn 2's admission and TTFT.
    adm: Admission,
    ttft: f64,
    prompt2: usize,
    /// Turn 1's decode tok/s from its first to its `overlap`-th token (nothing else running).
    solo_tps: f64,
    stats: PrefixStats,
    seconds: f64,
}

#[allow(clippy::too_many_arguments)]
fn phase_b(
    eng: &mut Option<Engine>,
    budget: usize,
    text: &[u32],
    a: &AgentArgs,
    ban: &Rc<Vec<usize>>,
    reply_every: usize,
    rep: usize,
) -> ArmB {
    let t_arm = Instant::now();
    let mut sc = Scheduler::new(eng.take().unwrap(), budget, 1024).expect("scheduler");
    sc.enable_prefix_cache(PrefixConfig { reply_every, ..PrefixConfig::default() }).expect("prefix cache");
    let pc = sc.prefix_cache_mut().unwrap();
    pc.set_record(true);
    // turn 1: the system block and its own window, boundaries every msg_every
    let mut p1 = text[..a.sys].to_vec();
    p1.extend(&text[a.sys..a.long]);
    let mut points = vec![a.sys];
    let mut x = a.sys + a.msg_every;
    while x < p1.len() {
        points.push(x);
        x += a.msg_every;
    }
    let out1 = Rc::new(RefCell::new(Vec::new()));
    let id1 = sc
        .submit_with(p1.clone(), a.long_reply, Vec::new(), None, points.clone(), Some(Box::new(Masked { out: out1.clone(), ban: ban.clone() })))
        .expect("submit");
    let (mut first, mut last): (Option<(Instant, usize)>, Option<(Instant, usize)>) = (None, None);
    let mut cum = 0usize;
    while cum < a.overlap {
        let r = sc.step().expect("step");
        let k = r.emitted.iter().filter(|(i, _)| *i == id1).count();
        if k > 0 {
            cum += k;
            let now = Instant::now();
            if first.is_none() {
                first = Some((now, cum));
            }
            last = Some((now, cum));
        }
        assert!(!sc.is_idle(), "turn 1 ended before the overlap point");
    }
    let solo_tps = match (first, last) {
        (Some((t0, c0)), Some((t1, c1))) if c1 > c0 => (c1 - c0) as f64 / t1.duration_since(t0).as_secs_f64(),
        _ => f64::NAN,
    };
    // turn 2: turn 1's prompt, the first `overlap` tokens of its reply, a new message
    let mut p2 = p1.clone();
    p2.extend(&out1.borrow()[..a.overlap]);
    points.push(p2.len());
    let off = a.long;
    p2.extend(&text[off..off + a.new]);
    let t0 = Instant::now();
    let out2 = Rc::new(RefCell::new(Vec::new()));
    let id2 = sc
        .submit_with(p2.clone(), 64, Vec::new(), None, points, Some(Box::new(Masked { out: out2.clone(), ban: ban.clone() })))
        .expect("submit");
    let mut ttft = None;
    while !sc.is_idle() {
        let r = sc.step().expect("step");
        if ttft.is_none() && r.emitted.iter().any(|(i, _)| *i == id2) {
            ttft = Some(t0.elapsed().as_secs_f64());
        }
    }
    sc.take_finished();
    let adm = sc.take_admissions().into_iter().find(|x| x.0 == id2).expect("turn 2 admission").1;
    let stats = sc.prefix_cache().unwrap().stats();
    *eng = Some(sc.into_engine());
    ArmB { reply_every, rep, adm, ttft: ttft.unwrap_or(f64::NAN), prompt2: p2.len(), solo_tps, stats, seconds: t_arm.elapsed().as_secs_f64() }
}

/// `--max-len` when given, else the longest conversation plus some slack.
fn max_len_for(given: Option<usize>, longest: usize) -> usize {
    match given {
        Some(n) if n < longest => {
            eprintln!("prefixbench: --max-len {n} is below the longest conversation ({longest} tokens)");
            std::process::exit(2);
        }
        Some(n) => n,
        None => longest + 64,
    }
}

fn agent(dir: &Path, a: &AgentArgs) {
    let cfg = tenyak_model::ModelConfig::from_dir(dir).expect("config");
    let mut ban: Vec<usize> = cfg.common.eos_token_ids.iter().map(|&t| t as usize).collect();
    ban.extend(cfg.image_token_id.map(|t| t as usize));
    ban.extend(cfg.video_token_id.map(|t| t as usize));
    let ban = Rc::new(ban);
    let want_a = a.phases.split(',').any(|x| x == "a");
    let want_b = a.phases.split(',').any(|x| x == "b");
    assert!(want_a || want_b, "--agent takes a, b or a,b");
    assert!(a.hist.iter().all(|&h| h > a.sys), "--agent-hist must exceed --agent-sys");
    if want_b {
        assert!(a.long > a.sys, "--agent-long must exceed --agent-sys");
        assert!(a.overlap <= a.long_reply, "--agent-overlap must not exceed --agent-long-reply");
    }
    let loader = tenyak_engine::benchprompt::PromptLoader::new(dir).expect("prompt loader");
    let sources: Vec<Vec<u32>> = ["refdata/prompts/longdoc.ids", "refdata/prompts/essay.ids"].iter().map(|p| loader.must(p)).collect();
    let need = a.sys + a.hist.iter().map(|h| h - a.sys + a.turns * a.new).sum::<usize>() + a.long + a.new + 4096;
    let mut text: Vec<u32> = Vec::new();
    while text.len() < need {
        for s in &sources {
            text.extend(s);
        }
    }
    let max_a = if want_a { a.hist.iter().max().unwrap() + a.turns * (a.reply + a.new) } else { 0 };
    let max_b = if want_b { a.long + a.long_reply + a.new } else { 0 };
    let max_len = max_len_for(checkkit::sizing().max_len, max_a.max(max_b));
    let budget = 16384;
    let engine = checkkit::build(checkkit::serving(dir, a.slots, max_len, budget)).expect("engine");
    let mut eng = Some(engine);
    {
        let mut sc = Scheduler::new(eng.take().unwrap(), budget, 1024).expect("scheduler");
        turn(&mut sc, &text[..4096], 4, Vec::new());
        eng = Some(sc.into_engine());
    }
    println!(
        "agent bench: {} slots, max_len {max_len}, speculation k={}",
        a.slots,
        // (the scheduler's default)
        eng.as_ref().expect("engine").spec_k()
    );
    let mut json: Vec<serde_json::Value> = Vec::new();
    let mut failed = 0usize;
    let mut check = |name: &str, ok: bool, detail: String| {
        println!("{} {name}: {detail}", if ok { "PASS" } else { "FAIL" });
        if !ok {
            failed += 1;
        }
    };

    if want_a {
        println!("== phase A: {} conversations ({:?} tokens, {} of them system), {} turns of +{} (reply {}) ==", a.hist.len(), a.hist, a.sys, a.turns, a.new, a.reply);
        let policies: Vec<EvictPolicy> = match a.evict.as_str() {
            "lru" => vec![EvictPolicy::Lru],
            "fair" => vec![EvictPolicy::Fair],
            _ => vec![EvictPolicy::Lru, EvictPolicy::Fair],
        };
        let rerenders: Vec<bool> = match a.rerender.as_str() {
            "exact" => vec![false],
            "cut" => vec![true],
            _ => vec![false, true],
        };
        let mut arms: Vec<ArmA> = Vec::new();
        for &cut in &rerenders {
            for &pol in &policies {
                let arm = phase_a(&mut eng, budget, &text, a, &ban, pol, cut);
                println!(
                    "A {} {}: later turns cached {} tokens, TTFT {:.2} s in all; {} resumed short {:?}; pool: {} evictions (mean depth {:.0}), {} of them protected; system block {} ({:.0} s)",
                    arm.policy,
                    arm.rerender,
                    arm.sum_cached(),
                    arm.sum_ttft(),
                    arm.short().len(),
                    arm.short(),
                    arm.stats.evictions,
                    arm.stats.evicted_depth as f64 / arm.stats.evictions.max(1) as f64,
                    arm.stats.evicted_protected,
                    if arm.sys_held { "still cached" } else { "EVICTED" },
                    arm.seconds
                );
                json.push(serde_json::json!({
                    "phase": "A", "policy": arm.policy, "rerender": arm.rerender,
                    "sum_cached": arm.sum_cached(), "sum_ttft_s": arm.sum_ttft(), "short": arm.short().len(),
                    "evictions": arm.stats.evictions, "evicted_depth": arm.stats.evicted_depth,
                    "evicted_protected": arm.stats.evicted_protected, "sys_held": arm.sys_held,
                    "requests": arm.reqs.iter().map(|r| serde_json::json!({
                        "conv": r.conv, "turn": r.turn, "prompt": r.prompt, "prev_end": r.prev_end,
                        "cached": r.cached, "source": r.source, "ttft_s": r.ttft })).collect::<Vec<_>>(),
                }));
                arms.push(arm);
            }
        }
        let find = |p: &str, r: &str| arms.iter().find(|x| x.policy == p && x.rerender == r);
        if let (Some(l), Some(f)) = (find("lru", "cut"), find("fair", "cut")) {
            check(
                "A cut: every conversation resumes at its previous prompt's end under fair",
                f.short().is_empty(),
                format!("fair: {} short {:?}; lru: {} short {:?}", f.short().len(), f.short(), l.short().len(), l.short()),
            );
            check("A cut: lru resumes short somewhere", !l.short().is_empty(), format!("{} short", l.short().len()));
            check("A cut: more cached tokens under fair", f.sum_cached() > l.sum_cached(), format!("fair {} vs lru {}", f.sum_cached(), l.sum_cached()));
            let gain = 1.0 - f.sum_ttft() / l.sum_ttft();
            check("A cut: TTFT (turns >= 2) at least 25% lower under fair", gain >= 0.25, format!("{:.2} s vs {:.2} s: {:.0}% lower", f.sum_ttft(), l.sum_ttft(), gain * 100.0));
        }
        if let (Some(l), Some(f)) = (find("lru", "exact"), find("fair", "exact")) {
            let same = l.reqs.iter().zip(&f.reqs).all(|(x, y)| x.cached == y.cached);
            check("A exact: every request's resume point identical under lru and fair", same, "all live-end hits".to_string());
            let d = (f.sum_ttft() / l.sum_ttft() - 1.0) * 100.0;
            check("A exact: TTFT within 5%", d.abs() <= 5.0, format!("{:.2} s vs {:.2} s ({:+.1}%)", f.sum_ttft(), l.sum_ttft(), d));
        }
        for f in arms.iter().filter(|x| x.policy == "fair") {
            check(
                &format!("A fair {}: no protected snapshot evicted, system block still cached", f.rerender),
                f.stats.evicted_protected == 0 && f.sys_held,
                format!("{} protected evictions, system block {}", f.stats.evicted_protected, f.sys_held),
            );
        }
    }

    if want_b {
        println!(
            "== phase B: a {} token prompt generating {} tokens; its next turn is sent after {} of them (+{} new) ==",
            a.long, a.long_reply, a.overlap, a.new
        );
        let modes: Vec<usize> = match a.reply_every.as_str() {
            "both" => vec![0, 64],
            v => vec![v.parse().expect("--reply-every")],
        };
        let mut arms: Vec<ArmB> = Vec::new();
        for rep in 0..a.reps {
            for &m in &modes {
                let arm = phase_b(&mut eng, budget, &text, a, &ban, m, rep);
                println!(
                    "B rep {} reply-every {:>2}: turn 2 prompt {}, resumed at {} ({}{}{}), TTFT {:.0} ms; turn 1 solo decode {:.2} tok/s; {} reply snapshots, {} reply hits ({:.0} s)",
                    arm.rep,
                    arm.reply_every,
                    arm.prompt2,
                    arm.adm.cached,
                    src_name(&arm.adm),
                    if arm.adm.from_busy { ", from the busy slot" } else { ", NOT from a busy slot" },
                    if arm.adm.copied { ", copied" } else { "" },
                    arm.ttft * 1e3,
                    arm.solo_tps,
                    arm.stats.reply_snapshots,
                    arm.stats.reply_hits,
                    arm.seconds
                );
                json.push(serde_json::json!({
                    "phase": "B", "reply_every": arm.reply_every, "rep": arm.rep, "prompt2": arm.prompt2,
                    "cached": arm.adm.cached, "source": src_name(&arm.adm), "from_busy": arm.adm.from_busy,
                    "ttft_s": arm.ttft, "solo_tps": arm.solo_tps,
                    "reply_snapshots": arm.stats.reply_snapshots, "reply_hits": arm.stats.reply_hits,
                }));
                arms.push(arm);
            }
        }
        let busy_ok = arms.iter().all(|x| x.adm.from_busy);
        check("B: turn 2 was admitted from the busy slot in every arm", busy_ok, format!("{} arms", arms.len()));
        for m in &modes {
            let of: Vec<&ArmB> = arms.iter().filter(|x| x.reply_every == *m).collect();
            if *m == 0 {
                check(
                    "B reply-every 0: turn 2 resumes at the previous prompt's end",
                    of.iter().all(|x| x.adm.cached == a.long && x.adm.source == Some(CachePoint::PromptEnd)),
                    format!("cached {:?}", of.iter().map(|x| x.adm.cached).collect::<Vec<_>>()),
                );
            } else {
                check(
                    &format!("B reply-every {m}: turn 2 resumes from a reply snapshot within {} tokens of the reply it was sent at", m + 16),
                    of.iter().all(|x| x.adm.source == Some(CachePoint::Reply) && x.adm.cached + m + 16 >= a.long + a.overlap),
                    format!("cached {:?} of {}", of.iter().map(|x| x.adm.cached).collect::<Vec<_>>(), a.long + a.overlap),
                );
            }
        }
        if modes.len() == 2 {
            // only arms that were admitted from the busy slot measure what is claimed
            let mean = |m: usize, f: &dyn Fn(&ArmB) -> f64| {
                let v: Vec<f64> = arms.iter().filter(|x| x.reply_every == m && x.adm.from_busy).map(f).collect();
                if v.is_empty() {
                    f64::NAN
                } else {
                    v.iter().sum::<f64>() / v.len() as f64
                }
            };
            let (t0, t1) = (mean(0, &|x| x.ttft), mean(64, &|x| x.ttft));
            println!("B turn 2 TTFT: {:.0} ms with reply snapshots vs {:.0} ms without ({:+.0} ms, {:.0}% lower)", t1 * 1e3, t0 * 1e3, (t1 - t0) * 1e3, (1.0 - t1 / t0) * 100.0);
            let (d0, d1) = (mean(0, &|x| x.solo_tps), mean(64, &|x| x.solo_tps));
            let slow = (1.0 - d1 / d0) * 100.0;
            check("B turn 1 solo decode tok/s slower by at most 2% with reply snapshots", slow <= 2.0, format!("{d1:.2} vs {d0:.2} tok/s ({slow:+.2}% slower)"));
        }
    }
    if let Some(p) = &a.json {
        std::fs::write(p, serde_json::to_string_pretty(&json).unwrap()).expect("--json");
        println!("wrote {}", p.display());
    }
    println!("agent bench: {}", if failed == 0 { "all thresholds met".to_string() } else { format!("{failed} threshold(s) NOT met (numbers above)") });
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::SIZING);
    let dir = Path::new(args.get(1).map(String::as_str).unwrap_or("models/qwen4-35b-a3b"));
    let mut hist: Vec<usize> = vec![8192, 32768, 65536];
    let mut splitcost: Vec<usize> = Vec::new();
    let mut shared: Vec<usize> = Vec::new();
    let (mut reply, mut new, mut reps) = (64usize, 256usize, 2usize);
    // `--slots` and `--max-len` (checkkit's) override what each mode computes
    let sizing = checkkit::sizing();
    let nslots = sizing.slots.unwrap_or(4);
    let (mut interleave, mut turns, mut store_gb) = (0usize, 3usize, 0.0f64);
    let mut snapshot_copy = 0usize;
    let mut store_dir: Option<std::path::PathBuf> = None;
    let mut store_disk_gb: f64 = 64.0;
    let mut ag = AgentArgs {
        phases: String::new(),
        hist: vec![12000, 16000, 24000, 98304],
        sys: 6000,
        msg_every: 4096,
        new: 1024,
        reply: 64,
        turns: 3,
        long: 65536,
        long_reply: 1536,
        overlap: 1024,
        reps: 2,
        evict: "both".into(),
        rerender: "both".into(),
        reply_every: "both".into(),
        json: None,
        slots: 4,
    };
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
            "--turns" => turns = v.parse().expect("--turns"),
            "--store-gb" => store_gb = v.parse().expect("--store-gb"),
            "--store-dir" => store_dir = Some(std::path::PathBuf::from(v)),
            "--store-disk-gb" => store_disk_gb = v.parse().expect("--store-disk-gb"),
            "--snapshot-copy" => snapshot_copy = v.parse().expect("--snapshot-copy"),
            "--agent" => ag.phases = v.clone(),
            "--agent-hist" => ag.hist = v.split(',').map(|x| x.parse().expect("--agent-hist")).collect(),
            "--agent-sys" => ag.sys = v.parse().expect("--agent-sys"),
            "--agent-msg-every" => ag.msg_every = v.parse().expect("--agent-msg-every"),
            "--agent-new" => ag.new = v.parse().expect("--agent-new"),
            "--agent-reply" => ag.reply = v.parse().expect("--agent-reply"),
            "--agent-turns" => ag.turns = v.parse().expect("--agent-turns"),
            "--agent-long" => ag.long = v.parse().expect("--agent-long"),
            "--agent-long-reply" => ag.long_reply = v.parse().expect("--agent-long-reply"),
            "--agent-overlap" => ag.overlap = v.parse().expect("--agent-overlap"),
            "--agent-reps" => ag.reps = v.parse().expect("--agent-reps"),
            "--evict" => ag.evict = v.clone(),
            "--rerender" => ag.rerender = v.clone(),
            "--reply-every" => ag.reply_every = v.clone(),
            "--json" => ag.json = Some(std::path::PathBuf::from(v)),
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }
    if !ag.phases.is_empty() {
        ag.slots = nslots;
        agent(dir, &ag);
        return;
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
    let longest = if interleave > 0 {
        hist[0] + turns * (reply + new)
    } else {
        hist.iter().max().unwrap() + reply + 2 * new
    };
    let max_len = max_len_for(sizing.max_len, longest);
    let budget = 16384;
    let slots = if snapshot_copy > 0 {
        2
    } else if interleave > 0 {
        nslots
    } else if shared.is_empty() {
        sizing.slots.unwrap_or(1)
    } else {
        sizing.slots.unwrap_or(2)
    };
    if !shared.is_empty() && slots < 2 {
        eprintln!("prefixbench: --shared needs at least 2 slots");
        std::process::exit(2);
    }
    let engine = checkkit::build(checkkit::serving(dir, slots, max_len, budget)).expect("engine");
    if snapshot_copy > 0 {
        let mut e = engine;
        for _ in 0..8 {
            e.copy_running(0, 1).expect("copy_running warmup");
        }
        e.slot_digest(0).expect("sync warmup");
        let t0 = Instant::now();
        for _ in 0..snapshot_copy {
            e.copy_running(0, 1).expect("copy_running");
        }
        e.slot_digest(0).expect("sync copies");
        let total = t0.elapsed().as_secs_f64();
        // The digest itself copies the state to the host and hashes it: time it
        // once with the stream idle and take it out of the per-copy figure.
        let t1 = Instant::now();
        e.slot_digest(0).expect("digest baseline");
        let digest = t1.elapsed().as_secs_f64();
        let dt = (total - digest).max(0.0);
        let bytes = e.prefix_snapshot_bytes();
        println!(
            "snapshot copy: {} calls x {} B ({} MiB): {:.3} ms/call, {:.1} GB/s (total {:.1} ms incl. sync, digest baseline {:.1} ms)",
            snapshot_copy,
            bytes,
            bytes as f64 / 1048576.0,
            dt / snapshot_copy as f64 * 1e3,
            bytes as f64 * snapshot_copy as f64 / dt.max(1e-9) / 1e9,
            total * 1e3,
            digest * 1e3
        );
        return;
    }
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
