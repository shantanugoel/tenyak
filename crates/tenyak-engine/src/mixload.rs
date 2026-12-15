//! Mixed-workload latency (#105): what a decoding agent feels while a large
//! uncached prompt is prefilled beside it.
//!
//! `multibench --mixed` runs the gate's one recipe: N agents decode agent-style
//! turns from `bench/prompts/agent-*.ids`, and once every agent has emitted
//! `--long-after` tokens a fourth request arrives with a `--long-len`-token
//! prompt cycled from `--long`.  Everything goes through the scheduler exactly
//! as the server drives it (no hooks, no prefix cache, so the long prompt is
//! uncached), and the pass structure is
//!
//! 1. load, then one `benchstate::steady_barrier`;
//! 2. the **agents-only** pass: the identity reference and the "alone" latency;
//! 3. a **warm mini-mix** (untimed, tokens unchecked): the same agents plus a
//!    one-period long prompt, so the n-gram rows and the 4-sequence decode and
//!    speculative graphs the timed pass needs are already warm;
//! 4. `--repeat` **timed mixed passes**, each bracketed by `BenchState::read` /
//!    `benchstate::check_steady`.
//!
//! Latency is measured in **emission events**: a step that commits k tokens for
//! a stream is one event at the instant `step()` returned (the stall a
//! streaming client sees).  An agent interval `[t_prev, t_curr]` belongs to the
//! **overlap** iff `t_curr > t_submit(long) && t_prev < t_long_first`, so the
//! interval that carries the last prefill chunk is included.  Percentiles are
//! nearest rank, `sorted[ceil(q*n) - 1]`, always with `n` printed.
//!
//! Hard checks (exit 1, the verdict is the last printed line): the agents'
//! tokens equal the agents-only run, pass k equals pass 1, every agent
//! contributes an interval to the overlap window (and the long prompt produced
//! a token at all), and a pooled KV cache neither preempted nor refused a
//! request.  An agent that hits `--decode` before the long prompt's first token
//! is a hard exit 1 (`raise --decode`); only a turn that ends at the model's EOS
//! before that token is a `note:`, because no `--decode` can lengthen it.  A
//! steady-state failure exits 2 (`benchstate::fail`).
//!
//! `multibench --trace FILE` replays a scripted sequence of agent turns with
//! wall-clock arrivals (informational: its pass-to-pass comparison is a note,
//! never a failure).

use std::path::Path;
use std::time::{Duration, Instant};

use crate::benchprompt::PromptLoader;
use crate::benchstate::{self, BenchState};
use crate::memguard::MinAvail;
use crate::provenance::{self, Run};
use crate::scheduler::{KvCounts, Scheduler, StepReport, SPEC_MAX_K, SPEC_MAX_ROWS};
use crate::{Engine, GraphStats};

// ---- pure helpers ---------------------------------------------------------

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Nearest rank: `sorted[ceil(q*n) - 1]`, over a copy sorted ascending.
pub fn percentile(v: &[f64], q: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    let rank = ((q * n as f64).ceil() as usize).clamp(1, n);
    Some(s[rank - 1])
}

/// The arithmetic mean, `None` for an empty sample.
pub fn mean(v: &[f64]) -> Option<f64> {
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

/// p50 / p95 / p99 / mean over one sample, with its size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    pub n: usize,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub mean: f64,
}

pub fn summary(v: &[f64]) -> Option<Summary> {
    if v.is_empty() {
        return None;
    }
    Some(Summary {
        n: v.len(),
        p50: percentile(v, 0.5)?,
        p95: percentile(v, 0.95)?,
        p99: percentile(v, 0.99)?,
        mean: mean(v)?,
    })
}

/// The agent inter-token intervals (ms) that intersect the long request's
/// prefill window: `[t_prev, t_curr]` is in iff `t_curr > t_submit_long` and
/// `t_prev < t_long_first`.  `events` are the stream's emission events, so an
/// interval ending exactly at `t_submit(long)`, or starting at or after
/// `t_long_first`, is out.
pub fn overlap(events: &[(Instant, usize)], t_submit_long: Instant, t_long_first: Instant) -> Vec<f64> {
    events
        .windows(2)
        .filter(|w| w[1].0 > t_submit_long && w[0].0 < t_long_first)
        .map(|w| ms(w[1].0 - w[0].0))
        .collect()
}

/// How two token lists compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Identical,
    /// First differing position `at` of `of` compared tokens, `a` vs `b`.
    Differs { at: usize, of: usize, a: u32, b: u32 },
    /// One is a prefix of the other.
    Lengths { a: usize, b: usize },
}

pub fn compare(a: &[u32], b: &[u32]) -> Verdict {
    let m = a.len().min(b.len());
    match (0..m).find(|&j| a[j] != b[j]) {
        None if a.len() == b.len() => Verdict::Identical,
        None => Verdict::Lengths { a: a.len(), b: b.len() },
        Some(j) => Verdict::Differs { at: j, of: m, a: a[j], b: b[j] },
    }
}

/// Coverage: the agent must contribute at least one interval to the overlap
/// window, i.e. it must still be emitting after the long request was submitted
/// and before the long prompt's first token.  An agent whose turn ends before
/// that first token still overlaps (its intervals up to its last one intersect
/// the window).
pub fn overlapped(events: &[(Instant, usize)], t_submit_long: Instant, t_long_first: Instant) -> bool {
    events.windows(2).any(|w| w[1].0 > t_submit_long && w[0].0 < t_long_first)
}

/// How an agent's turn ended relative to the long prompt's first token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnEnd {
    /// Still emitting after it: the agent outlives the long prompt's prefill.
    Live,
    /// Stopped before it at the `--decode` cap: a hard failure, `--decode` is too small.
    HitDecode(usize),
    /// Stopped before it at the model's EOS: a note, no `--decode` can lengthen it
    /// (Inkling answers these turns in 512 / 48 / 43 tokens, well inside a 64k prefill).
    HitEos(usize),
}

/// What an agent that emitted `tokens` tokens, whose last emission was `last`,
/// did relative to the long prompt's first token.
pub fn turn_end(last: Option<Instant>, tokens: usize, decode: usize, t_long_first: Instant) -> TurnEnd {
    match last {
        Some(l) if l > t_long_first => TurnEnd::Live,
        _ if tokens >= decode => TurnEnd::HitDecode(tokens),
        _ => TurnEnd::HitEos(tokens),
    }
}

/// Whether an agent's next turn may be submitted now: `ready` is when its
/// previous turn finished (or the replay started), and `None` while a turn is
/// still in flight -- a closed loop never releases a second turn before the
/// first one has finished.
pub fn turn_due(ready: Option<Instant>, delay_s: f64, now: Instant) -> bool {
    ready.is_some_and(|d| now >= d + Duration::from_secs_f64(delay_s))
}

/// `len` tokens made by cycling `src` at token level; an empty source is refused.
pub fn cycle_to(src: &[u32], len: usize) -> Result<Vec<u32>, String> {
    if src.is_empty() {
        return Err("the source prompt has no tokens".to_string());
    }
    Ok((0..len).map(|i| src[i % src.len()]).collect())
}

/// Why a pass's pooled-KV deltas make the identity check undefined.
pub fn kv_refusal(before: KvCounts, after: KvCounts) -> Option<String> {
    let n = after.preemptions.saturating_sub(before.preemptions) + after.unfit.saturating_sub(before.unfit);
    (n > 0).then(|| {
        format!("mixed: pooled KV preempted/unfit {n} requests: identity is not defined; give more --kv-cache-gb")
    })
}

/// One turn of a `--trace` file: `agent delay_s prompt max_tokens`.
#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    pub line: usize,
    pub agent: usize,
    pub delay_s: f64,
    pub prompt: TurnPrompt,
    pub max_tokens: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TurnPrompt {
    File(String),
    /// `long:LEN:FILE`: LEN tokens cycled from FILE.
    Long { len: usize, file: String },
}

/// Parse a trace file.  Blank lines and `#` comments are skipped; every error
/// names its line.
pub fn parse_trace(text: &str) -> Result<Vec<Turn>, String> {
    let mut out = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = i + 1;
        let t = raw.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = t.split_whitespace().collect();
        if cols.len() != 4 {
            return Err(format!(
                "trace:{line}: expected 4 columns (agent delay_s prompt max_tokens), found {}",
                cols.len()
            ));
        }
        let agent: usize = cols[0]
            .parse()
            .map_err(|_| format!("trace:{line}: agent {:?} is not a non-negative integer", cols[0]))?;
        let delay_s: f64 = cols[1]
            .parse()
            .map_err(|_| format!("trace:{line}: delay_s {:?} is not a number", cols[1]))?;
        if !delay_s.is_finite() || delay_s < 0.0 {
            return Err(format!("trace:{line}: delay_s must be finite and not negative, not {delay_s}"));
        }
        let max_tokens: usize = cols[3]
            .parse()
            .map_err(|_| format!("trace:{line}: max_tokens {:?} is not a non-negative integer", cols[3]))?;
        if max_tokens == 0 {
            return Err(format!("trace:{line}: max_tokens must be at least 1"));
        }
        let prompt = match cols[2].strip_prefix("long:") {
            Some(rest) => {
                let (len, file) = rest
                    .split_once(':')
                    .ok_or_else(|| format!("trace:{line}: a long prompt is long:LEN:FILE, not {:?}", cols[2]))?;
                let len: usize = len
                    .parse()
                    .map_err(|_| format!("trace:{line}: long length {len:?} is not a positive integer"))?;
                if len == 0 || file.is_empty() {
                    return Err(format!("trace:{line}: a long prompt needs a length and a file"));
                }
                TurnPrompt::Long { len, file: file.to_string() }
            }
            None => TurnPrompt::File(cols[2].to_string()),
        };
        out.push(Turn { line, agent, delay_s, prompt, max_tokens });
    }
    if out.is_empty() {
        return Err("trace: no turns".to_string());
    }
    Ok(out)
}

// ---- one request's timeline ----------------------------------------------

/// What one request did: when it was submitted and admitted, and one entry per
/// emission event (the instant after `step()` returned, and how many tokens
/// that step committed for it).
#[derive(Clone, Debug)]
pub struct Stream {
    pub name: String,
    pub id: u64,
    pub t_submit: Instant,
    pub t_admit: Option<Instant>,
    pub events: Vec<(Instant, usize)>,
    pub tokens: Vec<u32>,
}

impl Stream {
    pub fn new(name: &str, id: u64, t_submit: Instant) -> Self {
        Stream { name: name.to_string(), id, t_submit, t_admit: None, events: Vec::new(), tokens: Vec::new() }
    }

    /// Record what one step did for this request: `t_before` is the instant
    /// taken before the `step()` call, `now` the one after it returned, `toks`
    /// the tokens it emitted and `admitted` whether the request held a slot (or
    /// was admitted and reaped inside that step).
    pub fn record(&mut self, t_before: Instant, now: Instant, toks: &[u32], admitted: bool) {
        if admitted && self.t_admit.is_none() {
            self.t_admit = Some(t_before);
        }
        if !toks.is_empty() {
            self.tokens.extend_from_slice(toks);
            self.events.push((now, toks.len()));
        }
    }

    pub fn first(&self) -> Option<Instant> {
        self.events.first().map(|e| e.0)
    }

    pub fn last(&self) -> Option<Instant> {
        self.events.last().map(|e| e.0)
    }

    /// Time to first token: first emission minus submit.
    pub fn ttft_ms(&self) -> Option<f64> {
        self.first().map(|t| ms(t - self.t_submit))
    }

    /// Queue time: admission minus submit.
    pub fn queue_ms(&self) -> Option<f64> {
        self.t_admit.map(|t| ms(t - self.t_submit))
    }

    /// (last - first) / (tokens - 1).
    pub fn tpot_ms(&self) -> Option<f64> {
        let (f, l) = (self.first()?, self.last()?);
        (self.tokens.len() > 1).then(|| ms(l - f) / (self.tokens.len() - 1) as f64)
    }

    /// tokens / (last - submit).
    pub fn tps(&self) -> Option<f64> {
        let l = self.last()?;
        (!self.tokens.is_empty()).then(|| self.tokens.len() as f64 / (l - self.t_submit).as_secs_f64().max(1e-9))
    }

    /// Tokens emitted at or before `t`.
    pub fn tokens_by(&self, t: Instant) -> usize {
        self.events.iter().filter(|(at, _)| *at <= t).map(|(_, n)| n).sum()
    }

    /// The gaps between consecutive emission events, in ms (a k-token event is
    /// one sample).
    pub fn itls_ms(&self) -> Vec<f64> {
        self.events.windows(2).map(|w| ms(w[1].0 - w[0].0)).collect()
    }
}

/// Whether a request held a slot after this step, or was admitted and reaped
/// inside it (`finished` / `emitted` cover the same-step case).
fn admitted(sched: &Scheduler, r: &StepReport, id: u64) -> bool {
    sched.output(id).is_some() || r.finished.contains(&id) || r.emitted.iter().any(|(rid, _)| *rid == id)
}

fn record_step(sched: &Scheduler, r: &StepReport, s: &mut Stream, t_before: Instant, now: Instant) {
    let toks: Vec<u32> = r.emitted.iter().filter(|(id, _)| *id == s.id).map(|(_, t)| *t).collect();
    s.record(t_before, now, &toks, admitted(sched, r, s.id));
}

/// One request to run: its name, prompt and `max_new_tokens`.
#[derive(Clone, Debug)]
pub struct Job {
    pub name: String,
    pub tokens: Vec<u32>,
    pub max_new: usize,
}

/// One pass: the streams in submission order and the scheduler's own record of
/// what each one generated.
pub struct Pass {
    pub streams: Vec<Stream>,
    pub tokens: Vec<Vec<u32>>,
}

impl Pass {
    fn finish(sched: &mut Scheduler, streams: Vec<Stream>) -> Self {
        let done = sched.take_finished();
        let tokens = streams
            .iter()
            .map(|s| {
                done.iter()
                    .find(|(id, _)| *id == s.id)
                    .map(|(_, v)| v.clone())
                    .expect("a finished request is missing from take_finished")
            })
            .collect();
        Pass { streams, tokens }
    }
}

/// Drive one pass: submit every agent, then `long` (when given) once every
/// agent has emitted `long_after` tokens, and step until the scheduler is idle.
pub fn drive(sched: &mut Scheduler, jobs: &[Job], long: Option<&Job>, long_after: usize) -> Pass {
    let t0 = Instant::now();
    let mut streams: Vec<Stream> = jobs
        .iter()
        .map(|j| Stream::new(&j.name, sched.submit(j.tokens.clone(), j.max_new), t0))
        .collect();
    let mut long_stream: Option<Stream> = None;
    let mut pending = long;
    while !sched.is_idle() {
        let t_before = Instant::now();
        let r = sched.step().expect("step");
        let now = Instant::now();
        for s in streams.iter_mut() {
            record_step(sched, &r, s, t_before, now);
        }
        if let Some(s) = long_stream.as_mut() {
            record_step(sched, &r, s, t_before, now);
        }
        if pending.is_some() && streams.iter().all(|s| s.tokens.len() >= long_after) {
            let j = pending.take().expect("pending");
            let id = sched.submit(j.tokens.clone(), j.max_new);
            long_stream = Some(Stream::new(&j.name, id, Instant::now()));
        }
    }
    if let Some(s) = long_stream {
        streams.push(s);
    }
    Pass::finish(sched, streams)
}

// ---- printing -------------------------------------------------------------

fn itl(s: Option<&Summary>) -> String {
    match s {
        Some(s) => format!(
            "itl p50 {:.1} p95 {:.1} p99 {:.1} mean {:.1} ms (n={})",
            s.p50, s.p95, s.p99, s.mean, s.n
        ),
        None => "itl n/a (n=0)".to_string(),
    }
}

fn pct3(v: &[f64]) -> String {
    match summary(v) {
        Some(s) => format!("p50 {:.1} p95 {:.1} p99 {:.1} ms (n={})", s.p50, s.p95, s.p99, s.n),
        None => "n/a (n=0)".to_string(),
    }
}

fn num(v: Option<f64>) -> String {
    v.map_or("n/a".to_string(), |x| format!("{x:.1}"))
}

fn drafter(sched: &Scheduler) -> String {
    if sched.speculative() > 0 && !sched.engine().drafter_caps().needs_post_sync {
        format!(" ({})", sched.engine().drafter_caps().name)
    } else {
        String::new()
    }
}

fn itl_json(s: Option<&Summary>) -> serde_json::Value {
    match s {
        Some(s) => serde_json::json!({
            "n": s.n,
            "p50_ms": provenance::num(s.p50),
            "p95_ms": provenance::num(s.p95),
            "p99_ms": provenance::num(s.p99),
            "mean_ms": provenance::num(s.mean),
        }),
        None => serde_json::Value::Null,
    }
}

fn opt_num(v: Option<f64>) -> serde_json::Value {
    v.map_or(serde_json::Value::Null, provenance::num)
}

/// Write `--json PATH` (#93): the engine must still be alive, and the call comes after
/// every check, so the file records the run as it finished.
fn finish_run(run: Option<Run>, sched: &Scheduler, metrics: serde_json::Value) {
    if let Some(run) = run {
        let last = BenchState::read(sched.engine());
        run.finish(sched.engine(), &last, metrics);
    }
}

fn memguard_gib(b: u64) -> f64 {
    crate::memguard::gib(b)
}

fn print_min_avail(tag: &str, min: Option<(u64, usize)>) {
    match min {
        Some((b, n)) => println!("{tag} min avail: {:.2} GiB (n={n} samples)", memguard_gib(b)),
        None => println!("{tag} min avail: n/a"),
    }
}

// ---- --mixed --------------------------------------------------------------

/// `multibench --mixed`.
#[derive(Clone, Debug)]
pub struct MixedArgs {
    pub prompts: Vec<String>,
    pub long: String,
    pub long_len: usize,
    pub long_after: usize,
    pub long_decode: usize,
    pub decode: usize,
    pub repeat: usize,
    pub budget: usize,
    pub prefill_chunk: usize,
    pub slots: Option<usize>,
    pub max_len: Option<usize>,
    pub kv_cache_gb: Option<f64>,
}

/// Run the mixed workload.  Returns the process exit status: 0, or 1 when a
/// hard check failed (its verdict is the last printed line).  `run` is #93's
/// `--json` capture, finished with the mixed metrics.
pub fn run_mixed(dir: &Path, a: &MixedArgs, run: Option<Run>) -> i32 {
    let loader = PromptLoader::new(dir).expect("prompt loader");
    let agents: Vec<(String, Vec<u32>)> = a.prompts.iter().map(|f| (f.clone(), loader.must(f))).collect();
    let long_src = loader.must(&a.long);
    let long_tokens = match cycle_to(&long_src, a.long_len) {
        Ok(t) => t,
        Err(e) => {
            println!("mixed: {e}");
            return 1;
        }
    };
    // one source period plus the wrap-around seam, never more than the real prompt
    let warm_len = (long_src.len() + 16).min(a.long_len);
    let warm_tokens = cycle_to(&long_src, warm_len).expect("a non-empty source");
    let n = agents.len();
    let slots = a.slots.unwrap_or(n + 1);
    let longest = agents.iter().map(|(_, p)| p.len()).max().unwrap_or(0);
    let max_len = a.max_len.unwrap_or(longest.max(a.long_len) + a.decode.max(a.long_decode) + 16);
    let kv = match a.kv_cache_gb {
        Some(g) => crate::kvpool::gib_bytes(g),
        None => crate::kvpool::kv_cache_env().expect("TENYAK_KV_CACHE_GB"),
    };
    let mut engine = Engine::with_kv_cache(
        dir,
        a.budget,
        slots,
        max_len,
        slots.max(SPEC_MAX_K + 1).max(SPEC_MAX_ROWS),
        kv,
    )
    .expect("engine");
    engine.enable_dflash_from_env().expect("dflash");
    let mut sched = Scheduler::new(engine, a.budget, a.prefill_chunk).expect("scheduler");
    println!(
        "mixed: {n} agents ({} tokens) decode {} each; long {len} tokens ({src}, {period} source tokens) \
         submitted after {after} agent tokens, decode {ldec}; slots {slots}, max_len {max_len}, \
         budget {budget}, prefill chunk {chunk}, speculative k={k}{d}",
        agents.iter().map(|(_, p)| p.len().to_string()).collect::<Vec<_>>().join("/"),
        a.decode,
        len = a.long_len,
        src = a.long,
        period = long_src.len(),
        after = a.long_after,
        ldec = a.long_decode,
        budget = a.budget,
        chunk = a.prefill_chunk,
        k = sched.speculative(),
        d = drafter(&sched),
    );
    match benchstate::steady_barrier(sched.engine_mut()) {
        Ok(s) => println!("  barrier: steady state after {s:.2} s"),
        Err(e) => benchstate::fail(&format!("mixed: {e}")),
    }

    let jobs: Vec<Job> = agents
        .iter()
        .map(|(f, p)| Job { name: f.clone(), tokens: p.clone(), max_new: a.decode })
        .collect();
    let mut fails: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();

    // ---- pass 2: the agents alone (identity reference, "alone" latency)
    let k0 = sched.kv_counts();
    let g0 = sched.engine().graph_stats();
    let t0 = Instant::now();
    let alone = drive(&mut sched, &jobs, None, 0);
    let alone_secs = t0.elapsed().as_secs_f64();
    let gd = sched.engine().graph_stats().since(&g0);
    println!(
        "  agents alone: {} tokens in {alone_secs:.1} s; graphs: {gd}",
        alone.tokens.iter().map(|t| t.len().to_string()).collect::<Vec<_>>().join("/")
    );
    if let Some(b) = sched.engine().kv_budget() {
        println!("  pooled KV: budget {:.2} GiB", b as f64 / (1u64 << 30) as f64);
    }
    if let Some(why) = kv_refusal(k0, sched.kv_counts()) {
        fails.push(why);
    }
    let alone_itls: Vec<f64> = alone.streams.iter().flat_map(|s| s.itls_ms()).collect();

    // ---- pass 3: the warm mini-mix (untimed, tokens unchecked)
    let warm_chunks = warm_len.div_ceil(a.prefill_chunk);
    let warm_agent_tokens = (a.long_after + 16 * warm_chunks).min(a.decode);
    let warm_jobs: Vec<Job> = agents
        .iter()
        .map(|(f, p)| Job { name: f.clone(), tokens: p.clone(), max_new: warm_agent_tokens })
        .collect();
    let warm_long = Job { name: format!("{}@{warm_len}", a.long), tokens: warm_tokens, max_new: 16 };
    let k0 = sched.kv_counts();
    let g0 = sched.engine().graph_stats();
    let t0 = Instant::now();
    let _ = drive(&mut sched, &warm_jobs, Some(&warm_long), a.long_after);
    let gd = sched.engine().graph_stats().since(&g0);
    println!(
        "  warm mini-mix: long {warm_len} tokens, agents {warm_agent_tokens} tokens each, {:.1} s; graphs: {gd}",
        t0.elapsed().as_secs_f64()
    );
    if let Some(why) = kv_refusal(k0, sched.kv_counts()) {
        fails.push(why);
    }

    // ---- pass 4: the timed mixed passes
    let long_job = Job { name: a.long.clone(), tokens: long_tokens, max_new: a.long_decode };
    let sampler = MinAvail::start();
    let mut overlap_pool: Vec<f64> = Vec::new();
    let mut whole_pool: Vec<f64> = Vec::new();
    let mut agent_ttfts: Vec<f64> = Vec::new();
    let mut long_ttfts: Vec<f64> = Vec::new();
    let mut queues: Vec<f64> = Vec::new();
    let mut long_tpot: Vec<f64> = Vec::new();
    let mut long_tps: Vec<f64> = Vec::new();
    let mut first_pass: Option<Vec<Vec<u32>>> = None;
    for pass in 1..=a.repeat {
        let before = BenchState::read(sched.engine());
        let g0 = sched.engine().graph_stats();
        let k0 = sched.kv_counts();
        let t0 = Instant::now();
        let p = drive(&mut sched, &jobs, Some(&long_job), a.long_after);
        let secs = t0.elapsed().as_secs_f64();
        let after = BenchState::read(sched.engine());
        let gd: GraphStats = sched.engine().graph_stats().since(&g0);
        let long = p.streams.get(n);
        let (t_submit_long, t_long_first) = (long.map(|s| s.t_submit), long.and_then(|s| s.first()));
        let mut pass_overlap: Vec<f64> = Vec::new();
        let mut pass_whole: Vec<f64> = Vec::new();
        for (i, s) in p.streams[..n].iter().enumerate() {
            if let (Some(ts), Some(tf)) = (t_submit_long, t_long_first) {
                pass_overlap.extend(overlap(&s.events, ts, tf));
            }
            pass_whole.extend(s.itls_ms());
            if let Some(v) = s.ttft_ms() {
                agent_ttfts.push(v);
            }
            if let Some(v) = s.queue_ms() {
                queues.push(v);
            }
            match (t_submit_long, t_long_first) {
                (Some(ts), Some(tf)) => {
                    if !overlapped(&s.events, ts, tf) {
                        fails.push(format!(
                            "mixed: agent {i} ({}) never overlapped the long prompt: raise --decode",
                            s.name
                        ));
                    } else {
                        match turn_end(s.last(), s.tokens.len(), a.decode, tf) {
                            TurnEnd::Live => {}
                            TurnEnd::HitDecode(n) => fails.push(format!(
                                "mixed: agent {i} ({}) hit --decode ({n}) before the long prompt's \
                                 first token: raise --decode",
                                s.name
                            )),
                            TurnEnd::HitEos(n) => notes.push(format!(
                                "note: agent {i} ({}) hit EOS at {n} tokens before the long prompt's \
                                 first token",
                                s.name
                            )),
                        }
                    }
                }
                _ => fails.push(
                    "mixed: the long prompt never produced a token (no agent reached --long-after, or \
                     --long-decode is 0): raise --decode"
                        .to_string(),
                ),
            }
            match compare(&p.tokens[i], &alone.tokens[i]) {
                Verdict::Identical => {}
                Verdict::Differs { at, of, a, b } => fails.push(format!(
                    "mixed: agent {i} ({}) DIFFERS at token {at} of {of}: {a} vs {b}",
                    s.name
                )),
                Verdict::Lengths { a, b } => {
                    fails.push(format!("mixed: agent {i} ({}) lengths {a} vs {b}", s.name))
                }
            }
        }
        if let Some(s) = long {
            if let Some(v) = s.ttft_ms() {
                long_ttfts.push(v);
            }
            if let Some(v) = s.queue_ms() {
                queues.push(v);
            }
            long_tpot.extend(s.tpot_ms());
            long_tps.extend(s.tps());
        }
        if let Some(f) = &first_pass {
            for (j, (now, was)) in p.tokens.iter().zip(f).enumerate() {
                let name = p.streams.get(j).map_or("?", |s| s.name.as_str());
                match compare(now, was) {
                    Verdict::Identical => {}
                    Verdict::Differs { at, of, a, b } => fails.push(format!(
                        "mixed: pass {pass} request {j} ({name}) DIFFERS from pass 1 at token {at} of {of}: {a} vs {b}"
                    )),
                    Verdict::Lengths { a, b } => fails.push(format!(
                        "mixed: pass {pass} request {j} ({name}) lengths {a} vs {b} against pass 1"
                    )),
                }
            }
        } else {
            first_pass = Some(p.tokens.clone());
        }
        if let Some(why) = kv_refusal(k0, sched.kv_counts()) {
            fails.push(why);
        }
        let pass_ttfts: Vec<f64> = p.streams[..n].iter().filter_map(|s| s.ttft_ms()).collect();
        let pass_queues: Vec<f64> = p.streams.iter().filter_map(|s| s.queue_ms()).collect();
        // how much of each agent's turn is left once the long prompt has produced its
        // first token: the coverage margin `--decode` has to keep
        let left: Vec<(usize, usize)> = p.streams[..n]
            .iter()
            .map(|s| (s.tokens.len() - t_long_first.map_or(0, |t| s.tokens_by(t)), s.tokens.len()))
            .collect();
        let margin = left
            .iter()
            .map(|(l, total)| if *total == 0 { 0.0 } else { *l as f64 / *total as f64 })
            .fold(f64::INFINITY, f64::min);
        println!(
            "  pass {pass}: overlap {}; whole {}; long ttft {} ms; agents ttft {}; max queue {} ms; \
             coverage {} tokens left ({:.0}% of the shortest turn); {secs:.1} s",
            itl(summary(&pass_overlap).as_ref()),
            itl(summary(&pass_whole).as_ref()),
            num(long.and_then(|s| s.ttft_ms())),
            pct3(&pass_ttfts),
            num(pass_queues.iter().cloned().reduce(f64::max)),
            left.iter().map(|(l, _)| l.to_string()).collect::<Vec<_>>().join("/"),
            margin * 100.0,
        );
        println!("  state pass={pass} steady before: {} after: {}", before.kv(), after.kv());
        println!("  graphs: {gd}");
        if let Some(b) = sched.engine().kv_budget() {
            let g = |x: usize| x as f64 / (1u64 << 30) as f64;
            let k = sched.kv_counts();
            println!(
                "  pooled KV: budget {:.2} GiB, {} preemptions, {} unfit",
                g(b),
                k.preemptions.saturating_sub(k0.preemptions),
                k.unfit.saturating_sub(k0.unfit)
            );
        }
        if let Err(e) = benchstate::check_steady("mixed", pass, &[("timing", &before, &after)]) {
            benchstate::fail(&e);
        }
        overlap_pool.extend(pass_overlap);
        whole_pool.extend(pass_whole);
        // the same pools over the first `pass` timed passes, so an A/A series can read the
        // spread of a 1-, 2- and 3-pass setting off one run
        println!(
            "  pooled m={pass}: overlap {}; whole {}; long ttft {} ms",
            itl(summary(&overlap_pool).as_ref()),
            itl(summary(&whole_pool).as_ref()),
            num(percentile(&long_ttfts, 0.5)),
        );
    }
    let min_avail = sampler.stop();

    // ---- the pooled report
    println!("mixed alone: {}", itl(summary(&alone_itls).as_ref()));
    println!("mixed overlap: {}", itl(summary(&overlap_pool).as_ref()));
    println!("mixed whole: {}", itl(summary(&whole_pool).as_ref()));
    println!("mixed agents ttft: {}", pct3(&agent_ttfts));
    println!(
        "mixed queue: max {} {}",
        num(queues.iter().cloned().reduce(f64::max)),
        pct3(&queues)
    );
    // the pooled long TTFT is the median over the timed passes: with `passes = 2` that is
    // the lower of the two, and the baseline is recorded the same way
    println!(
        "mixed long: ttft {} ms ({}); tpot {} ms; {} tok/s",
        num(percentile(&long_ttfts, 0.5)),
        pct3(&long_ttfts),
        num(mean(&long_tpot)),
        num(mean(&long_tps)),
    );
    print_min_avail("mixed", min_avail);

    // a failed run never reaches `Run::finish` (#93): an older file at PATH survives it
    let json = serde_json::json!({
            "mixed": {
                "agents": n,
                "decode": a.decode,
                "long_len": a.long_len,
                "long_after": a.long_after,
                "long_decode": a.long_decode,
                "repeat": a.repeat,
                "budget": a.budget,
                "prefill_chunk": a.prefill_chunk,
                "overlap": itl_json(summary(&overlap_pool).as_ref()),
                "alone": itl_json(summary(&alone_itls).as_ref()),
                "whole": itl_json(summary(&whole_pool).as_ref()),
                "agents_ttft_ms": itl_json(summary(&agent_ttfts).as_ref()),
                "long_ttft_ms": opt_num(percentile(&long_ttfts, 0.5)),
                "queue_max_ms": opt_num(queues.iter().cloned().reduce(f64::max)),
                "min_avail_gib": min_avail.map_or(serde_json::Value::Null, |(b, _)| provenance::num(memguard_gib(b))),
                "verdict": "identical",
            }
        });

    if fails.is_empty() {
        let mut seen = Vec::new();
        for n in &notes {
            if !seen.contains(n) {
                println!("{n}");
                seen.push(n.clone());
            }
        }
        println!(
            "mixed: agents identical to the agents-only run ({n} streams, {} tokens)",
            alone.tokens.iter().map(|t| t.len().to_string()).collect::<Vec<_>>().join("/")
        );
        finish_run(run, &sched, json);
        return 0;
    }
    for f in &fails {
        println!("{f}");
    }
    1
}

// ---- --trace --------------------------------------------------------------

/// `multibench --trace FILE`.
#[derive(Clone, Debug)]
pub struct TraceArgs {
    pub file: String,
    pub repeat: usize,
    pub budget: usize,
    pub prefill_chunk: usize,
    pub slots: Option<usize>,
    pub max_len: Option<usize>,
    pub kv_cache_gb: Option<f64>,
}

/// Replay one pass of the trace with wall-clock arrivals: an agent's first turn
/// is due `delay_s` after the replay starts, a later one `delay_s` after its
/// previous turn finished.  Returns `(turn index, stream)` in submission order.
fn replay(sched: &mut Scheduler, turns: &[Turn], jobs: &[Job]) -> Vec<(usize, Stream)> {
    let t_start = Instant::now();
    let n_agents = turns.iter().map(|t| t.agent + 1).max().unwrap_or(1);
    let mut per_agent: Vec<Vec<usize>> = vec![Vec::new(); n_agents];
    for (i, t) in turns.iter().enumerate() {
        per_agent[t.agent].push(i);
    }
    let mut pos = vec![0usize; n_agents];
    // `None` while the agent's turn is in flight: a closed loop never releases the next
    // turn before the previous one finished
    let mut ready: Vec<Option<Instant>> = vec![Some(t_start); n_agents];
    let mut streams: Vec<(usize, Stream)> = Vec::new();
    let mut active: Vec<(usize, usize)> = Vec::new(); // (turn, index into `streams`)
    loop {
        let now = Instant::now();
        for a in 0..n_agents {
            if pos[a] >= per_agent[a].len() || !turn_due(ready[a], turns[per_agent[a][pos[a]]].delay_s, now) {
                continue;
            }
            let ti = per_agent[a][pos[a]];
            let id = sched.submit(jobs[ti].tokens.clone(), jobs[ti].max_new);
            streams.push((ti, Stream::new(&jobs[ti].name, id, Instant::now())));
            active.push((ti, streams.len() - 1));
            pos[a] += 1;
            ready[a] = None;
        }
        let all_submitted = (0..n_agents).all(|a| pos[a] >= per_agent[a].len());
        if sched.is_idle() {
            if all_submitted {
                break;
            }
            // nothing running: wait for the next arrival instead of spinning
            let next_due = (0..n_agents)
                .filter(|&a| pos[a] < per_agent[a].len())
                .filter_map(|a| ready[a].map(|d| d + Duration::from_secs_f64(turns[per_agent[a][pos[a]]].delay_s)))
                .min();
            let wait = next_due
                .map(|d| d.saturating_duration_since(Instant::now()))
                .unwrap_or(Duration::from_millis(5))
                .min(Duration::from_millis(5));
            std::thread::sleep(wait);
            continue;
        }
        let t_before = Instant::now();
        let r = sched.step().expect("step");
        let now = Instant::now();
        for &(_, si) in &active {
            record_step(sched, &r, &mut streams[si].1, t_before, now);
        }
        // a finished turn starts its agent's closed-loop clock
        for &(ti, si) in &active {
            if r.finished.contains(&streams[si].1.id) {
                ready[turns[ti].agent] = Some(now);
            }
        }
        active.retain(|&(_, si)| !r.finished.contains(&streams[si].1.id));
    }
    streams
}

/// Run the trace replay.  Exit status 0, or 1 when the trace file does not parse.
pub fn run_trace(dir: &Path, a: &TraceArgs, run: Option<Run>) -> i32 {
    let text = std::fs::read_to_string(&a.file).unwrap_or_else(|e| panic!("{}: {e}", a.file));
    let turns = match parse_trace(&text) {
        Ok(t) => t,
        Err(e) => {
            println!("{e}");
            return 1;
        }
    };
    let loader = PromptLoader::new(dir).expect("prompt loader");
    let jobs: Vec<Job> = turns
        .iter()
        .map(|t| match &t.prompt {
            TurnPrompt::File(f) => Job { name: f.clone(), tokens: loader.must(f), max_new: t.max_tokens },
            TurnPrompt::Long { len, file } => Job {
                name: format!("long:{len}:{file}"),
                tokens: cycle_to(&loader.must(file), *len).expect("a non-empty source"),
                max_new: t.max_tokens,
            },
        })
        .collect();
    let n_agents = turns.iter().map(|t| t.agent + 1).max().unwrap_or(1);
    let slots = a.slots.unwrap_or(4);
    let max_len = a.max_len.unwrap_or(jobs.iter().map(|j| j.tokens.len() + j.max_new).max().unwrap_or(0) + 16);
    let kv = match a.kv_cache_gb {
        Some(g) => crate::kvpool::gib_bytes(g),
        None => crate::kvpool::kv_cache_env().expect("TENYAK_KV_CACHE_GB"),
    };
    let mut engine = Engine::with_kv_cache(
        dir,
        a.budget,
        slots,
        max_len,
        slots.max(SPEC_MAX_K + 1).max(SPEC_MAX_ROWS),
        kv,
    )
    .expect("engine");
    engine.enable_dflash_from_env().expect("dflash");
    let mut sched = Scheduler::new(engine, a.budget, a.prefill_chunk).expect("scheduler");
    println!(
        "trace: {} turns over {n_agents} agents; slots {slots}, max_len {max_len}, budget {}, prefill chunk {}, \
         speculative k={}{}",
        turns.len(),
        a.budget,
        a.prefill_chunk,
        sched.speculative(),
        drafter(&sched),
    );
    match benchstate::steady_barrier(sched.engine_mut()) {
        Ok(s) => println!("  barrier: steady state after {s:.2} s"),
        Err(e) => benchstate::fail(&format!("trace: {e}")),
    }
    let sampler = MinAvail::start();
    let mut ttfts: Vec<f64> = Vec::new();
    let mut itls: Vec<f64> = Vec::new();
    let mut queues: Vec<f64> = Vec::new();
    let mut first_pass: Option<Vec<(usize, Vec<u32>)>> = None;
    for pass in 1..=a.repeat {
        let t0 = Instant::now();
        let streams = replay(&mut sched, &turns, &jobs);
        let done = sched.take_finished();
        let tokens: Vec<(usize, Vec<u32>)> = streams
            .iter()
            .map(|(ti, s)| {
                (*ti, done.iter().find(|(id, _)| *id == s.id).map(|(_, v)| v.clone()).unwrap_or_default())
            })
            .collect();
        println!("  pass {pass}: {:.1} s", t0.elapsed().as_secs_f64());
        for (ti, s) in &streams {
            let v = s.itls_ms();
            println!(
                "    turn {ti} (agent {}, {}): queue {} ms, ttft {} ms, {}, {} tok/s",
                turns[*ti].agent,
                s.name,
                num(s.queue_ms()),
                num(s.ttft_ms()),
                pct3(&v),
                num(s.tps()),
            );
            ttfts.extend(s.ttft_ms());
            itls.extend(v);
            queues.extend(s.queue_ms());
        }
        if let Some(f) = &first_pass {
            for (ti, now) in &tokens {
                if let Some((_, was)) = f.iter().find(|(t, _)| t == ti) {
                    if now != was {
                        println!("  note: turn {ti} differs from pass 1 (wall-clock arrivals; informational)");
                    }
                }
            }
        } else {
            first_pass = Some(tokens);
        }
    }
    println!("trace pooled ttft: {}", pct3(&ttfts));
    println!("trace pooled itl: {}", pct3(&itls));
    println!("trace pooled queue: {}", pct3(&queues));
    let min_avail = sampler.stop();
    print_min_avail("trace", min_avail);
    finish_run(
        run,
        &sched,
        serde_json::json!({
            "trace": {
                "turns": turns.len(),
                "agents": n_agents,
                "slots": slots,
                "repeat": a.repeat,
                "budget": a.budget,
                "prefill_chunk": a.prefill_chunk,
                "ttft_ms": itl_json(summary(&ttfts).as_ref()),
                "itl_ms": itl_json(summary(&itls).as_ref()),
                "queue_ms": itl_json(summary(&queues).as_ref()),
                "min_avail_gib": min_avail.map_or(serde_json::Value::Null, |(b, _)| provenance::num(memguard_gib(b))),
            }
        }),
    );
    0
}

// ---- multibench's entry point --------------------------------------------

fn opt(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn parse_arg<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    opt(args, name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn refuse(what: &str) -> ! {
    eprintln!("mixed: {what}");
    std::process::exit(2);
}

/// `--mixed` / `--trace`: parse the mode's arguments, refuse what it cannot
/// take, and run it.  Returns the process exit status.  `run` is #93's `--json`
/// capture.
pub fn main(dir: &Path, args: &[String], run: Option<Run>) -> i32 {
    let mixed = args.iter().any(|a| a == "--mixed");
    let trace_mode = args.iter().any(|a| a == "--trace");
    let trace = opt(args, "--trace");
    if mixed && trace_mode {
        refuse("--mixed and --trace are exclusive");
    }
    if trace_mode && trace.is_none() {
        refuse("--trace needs a trace file");
    }
    if parse_arg(args, "--prefill-chunk", 1024usize) == 0 {
        refuse("--prefill-chunk must be at least 1");
    }
    for bad in ["--synth", "--save", "--cmp", "--len"] {
        if args.iter().any(|a| a == bad) {
            refuse(&format!("{bad} is not taken in --mixed / --trace mode"));
        }
    }
    let kv_cache_gb = opt(args, "--kv-cache-gb").map(|g| g.parse().expect("--kv-cache-gb"));
    let slots = opt(args, "--slots").map(|v| v.parse().expect("--slots"));
    let max_len = opt(args, "--max-len").map(|v| v.parse().expect("--max-len"));
    if let Some(file) = trace {
        if opt(args, "--prompts").is_some() {
            refuse("--trace takes its prompts from the trace file, not --prompts");
        }
        let repeat: usize = parse_arg(args, "--repeat", 1);
        if repeat < 1 {
            refuse("--repeat must be at least 1");
        }
        return run_trace(
            dir,
            &TraceArgs {
                file,
                repeat,
                budget: parse_arg(args, "--budget", 16384),
                prefill_chunk: parse_arg(args, "--prefill-chunk", 1024),
                slots,
                max_len,
                kv_cache_gb,
            },
            run,
        );
    }
    let Some(prompts) = opt(args, "--prompts") else {
        refuse("--mixed needs --prompts (at least one agent prompt)");
    };
    let prompts: Vec<String> = prompts.split(',').map(|s| s.to_string()).collect();
    if prompts.is_empty() || prompts.iter().any(|p| p.is_empty()) {
        refuse("--mixed needs at least one agent prompt");
    }
    let repeat: usize = parse_arg(args, "--repeat", 1);
    if repeat < 1 {
        refuse("--repeat must be at least 1");
    }
    if let Some(s) = slots {
        if s < prompts.len() + 1 {
            refuse("--slots must leave room for the agents and the long request");
        }
    }
    run_mixed(
        dir,
        &MixedArgs {
            prompts,
            long: opt(args, "--long").unwrap_or_else(|| "refdata/prompts/essay.txt".to_string()),
            long_len: parse_arg(args, "--long-len", 65536),
            long_after: parse_arg(args, "--long-after", 16),
            long_decode: parse_arg(args, "--long-decode", 32),
            decode: parse_arg(args, "--decode", 256),
            repeat,
            budget: parse_arg(args, "--budget", 16384),
            prefill_chunk: parse_arg(args, "--prefill-chunk", 1024),
            slots,
            max_len,
            kv_cache_gb,
        },
        run,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(base: Instant, ms: u64) -> Instant {
        base + Duration::from_millis(ms)
    }

    #[test]
    fn percentiles_are_nearest_rank() {
        let v: Vec<f64> = (1..=100).map(|x| x as f64).collect();
        assert_eq!(percentile(&v, 0.5), Some(50.0));
        assert_eq!(percentile(&v, 0.95), Some(95.0));
        assert_eq!(percentile(&v, 0.99), Some(99.0));
        // n = 101: ceil(0.5*101) = 51, ceil(0.95*101) = 96, ceil(0.99*101) = 100
        let v: Vec<f64> = (1..=101).map(|x| x as f64).collect();
        assert_eq!((percentile(&v, 0.5), percentile(&v, 0.95), percentile(&v, 0.99)), (Some(51.0), Some(96.0), Some(100.0)));
        // n = 20: ceil(0.5*20) = 10, ceil(0.95*20) = 19, ceil(0.99*20) = 20
        let v: Vec<f64> = (1..=20).map(|x| x as f64).collect();
        assert_eq!((percentile(&v, 0.5), percentile(&v, 0.95), percentile(&v, 0.99)), (Some(10.0), Some(19.0), Some(20.0)));
        // n = 1: every quantile is the one sample
        assert_eq!((percentile(&[7.0], 0.5), percentile(&[7.0], 0.95), percentile(&[7.0], 0.99)), (Some(7.0), Some(7.0), Some(7.0)));
        // unsorted input, and an empty sample
        assert_eq!(percentile(&[3.0, 1.0, 2.0], 0.5), Some(2.0));
        assert_eq!(percentile(&[], 0.5), None);
        assert_eq!(mean(&[]), None);
        assert_eq!(mean(&[1.0, 2.0, 6.0]), Some(3.0));
        let s = summary(&[1.0, 2.0, 6.0]).unwrap();
        assert_eq!((s.n, s.p50, s.p95, s.p99, s.mean), (3, 2.0, 6.0, 6.0, 3.0));
        assert_eq!(summary(&[]), None);
    }

    #[test]
    fn a_k_token_event_is_one_sample() {
        let t0 = Instant::now();
        let mut s = Stream::new("x", 0, t0);
        s.record(t0, at(t0, 10), &[1], true);
        s.record(t0, at(t0, 30), &[2, 3, 4], true); // one event, three tokens
        s.record(t0, at(t0, 60), &[5], true);
        assert_eq!(s.itls_ms(), vec![20.0, 30.0]);
        assert_eq!(s.tokens, vec![1, 2, 3, 4, 5]);
        assert_eq!(s.ttft_ms(), Some(10.0));
        assert_eq!(s.queue_ms(), Some(0.0));
        assert_eq!(s.tpot_ms(), Some(50.0 / 4.0));
    }

    #[test]
    fn overlap_is_interval_intersection() {
        let t0 = Instant::now();
        let submit_long = at(t0, 100);
        let first_long = at(t0, 500);
        // (prev, curr) pairs, as emission events
        let ev = |p: u64, c: u64| [(at(t0, p), 1), (at(t0, c), 1)];
        // straddles t_submit(long): in
        assert_eq!(overlap(&ev(50, 150), submit_long, first_long), vec![100.0]);
        // the post-chunk-64 interval (prev < t_long_first < curr): in
        assert_eq!(overlap(&ev(400, 600), submit_long, first_long), vec![200.0]);
        // ends exactly at t_submit(long): out
        assert!(overlap(&ev(0, 100), submit_long, first_long).is_empty());
        // starts at or after t_long_first: out
        assert!(overlap(&ev(500, 600), submit_long, first_long).is_empty());
        assert!(overlap(&ev(600, 700), submit_long, first_long).is_empty());
        // entirely before the long request: out
        assert!(overlap(&ev(0, 50), submit_long, first_long).is_empty());
    }

    #[test]
    fn t_admit_survives_a_same_step_finish() {
        let t0 = Instant::now();
        let mut s = Stream::new("x", 7, t0);
        // admitted and reaped inside the step: the caller reports `admitted`
        s.record(t0, at(t0, 5), &[1], true);
        assert_eq!(s.t_admit, Some(t0));
        // a later step does not move it
        s.record(at(t0, 5), at(t0, 9), &[2], true);
        assert_eq!(s.t_admit, Some(t0));
    }

    #[test]
    fn the_comparator_names_the_difference() {
        assert_eq!(compare(&[1, 2, 3], &[1, 2, 3]), Verdict::Identical);
        assert_eq!(compare(&[1, 2, 3], &[1, 9, 3]), Verdict::Differs { at: 1, of: 3, a: 2, b: 9 });
        assert_eq!(compare(&[1, 2], &[1, 2, 3]), Verdict::Lengths { a: 2, b: 3 });
        assert_eq!(compare(&[], &[]), Verdict::Identical);
        // its own negative control: a one-token perturbation is caught
        let (a, mut b) = (vec![1u32, 2, 3, 4, 5], vec![1u32, 2, 3, 4, 5]);
        b[4] = 6;
        assert_eq!(compare(&a, &b), Verdict::Differs { at: 4, of: 5, a: 5, b: 6 });
    }

    #[test]
    fn a_closed_loop_never_releases_a_turn_while_one_is_in_flight() {
        let t0 = Instant::now();
        // the agent's first turn: due `delay_s` after the replay started
        assert!(!turn_due(Some(t0), 0.5, at(t0, 400)));
        assert!(turn_due(Some(t0), 0.5, at(t0, 500)));
        // its second turn: the previous one finished at 10 s, so the next is due at 10.5 s
        let done = at(t0, 10_000);
        assert!(!turn_due(Some(done), 0.5, at(t0, 10_400)));
        assert!(turn_due(Some(done), 0.5, at(t0, 10_500)));
        // while a turn is in flight the agent is not ready, whatever the clock says: this is
        // what the old replay got wrong (it kept the start instant, so every later turn of an
        // agent was released while its first turn was still running)
        assert!(!turn_due(None, 0.0, at(t0, 10_000)));
        assert!(!turn_due(None, 0.0, t0));
    }

    #[test]
    fn a_turn_that_stops_before_the_long_prompt_is_capped_or_eos() {
        let t0 = Instant::now();
        let tf = at(t0, 500);
        // still emitting after the long prompt's first token: the agent outlives the prefill
        assert_eq!(turn_end(Some(at(t0, 600)), 896, 896, tf), TurnEnd::Live);
        // stopped before it at the --decode cap: a hard failure, --decode is too small
        assert_eq!(turn_end(Some(at(t0, 400)), 24, 24, tf), TurnEnd::HitDecode(24));
        assert_eq!(turn_end(Some(at(t0, 400)), 896, 896, tf), TurnEnd::HitDecode(896));
        // stopped before it at the model's EOS: a note, no --decode can lengthen the turn
        assert_eq!(turn_end(Some(at(t0, 400)), 48, 896, tf), TurnEnd::HitEos(48));
        // no emission at all is not a live turn either
        assert_eq!(turn_end(None, 0, 896, tf), TurnEnd::HitEos(0));
    }

    #[test]
    fn coverage_needs_an_overlapping_interval() {
        let t0 = Instant::now();
        let ev = |p: u64, c: u64| [(at(t0, p), 1), (at(t0, c), 1)];
        let (ts, tf) = (at(t0, 100), at(t0, 500));
        // an agent still emitting inside the window overlaps it
        assert!(overlapped(&ev(400, 600), ts, tf));
        // so does one whose turn ends before the long prompt's first token
        assert!(overlapped(&ev(150, 300), ts, tf));
        // an agent that finished before the long request was submitted does not
        assert!(!overlapped(&ev(0, 50), ts, tf));
        assert!(!overlapped(&ev(0, 100), ts, tf));
        // nor one with a single event (no interval at all)
        assert!(!overlapped(&[(at(t0, 300), 1)], ts, tf));
    }

    #[test]
    fn trace_lines_are_parsed_with_line_numbers() {
        let text = "# a comment\n\n0 0.5 bench/prompts/agent-edit.ids 128\n3 1.0 long:65536:refdata/prompts/essay.txt 32\n";
        let turns = parse_trace(text).unwrap();
        assert_eq!(turns.len(), 2);
        assert_eq!((turns[0].line, turns[0].agent, turns[0].delay_s, turns[0].max_tokens), (3, 0, 0.5, 128));
        assert_eq!(turns[0].prompt, TurnPrompt::File("bench/prompts/agent-edit.ids".into()));
        assert_eq!(turns[1].prompt, TurnPrompt::Long { len: 65536, file: "refdata/prompts/essay.txt".into() });
        for (bad, needle) in [
            ("0 0.5 bench/prompts/agent-edit.ids\n", "trace:1: expected 4 columns"),
            ("x 0.5 a.ids 8\n", "trace:1: agent"),
            ("0 -1 a.ids 8\n", "trace:1: delay_s"),
            ("0 0.5 a.ids 0\n", "trace:1: max_tokens"),
            ("0 0.5 long:65536 8\n", "trace:1: a long prompt is long:LEN:FILE"),
            ("0 0.5 long:0:a.txt 8\n", "trace:1: a long prompt needs a length and a file"),
            ("# only a comment\n", "trace: no turns"),
        ] {
            let e = parse_trace(bad).unwrap_err();
            assert!(e.contains(needle), "{bad:?}: {e}");
        }
        // the error names the offending line, not the first one
        let e = parse_trace("0 0.5 a.ids 8\n0 0.5 b.ids 8\n0 0.5 c.ids\n").unwrap_err();
        assert!(e.starts_with("trace:3:"), "{e}");
    }

    #[test]
    fn cycling_refuses_an_empty_source() {
        assert_eq!(cycle_to(&[1, 2, 3], 7).unwrap(), vec![1, 2, 3, 1, 2, 3, 1]);
        assert_eq!(cycle_to(&[5], 0).unwrap(), Vec::<u32>::new());
        assert!(cycle_to(&[], 4).unwrap_err().contains("no tokens"));
    }

    #[test]
    fn a_pooled_kv_preemption_or_unfit_refuses_the_run() {
        let zero = KvCounts::default();
        assert_eq!(kv_refusal(zero, zero), None);
        // evictions alone are fine: they only release idle slots
        let evicted = KvCounts { evictions: 3, ..Default::default() };
        assert_eq!(kv_refusal(zero, evicted), None);
        for after in [
            KvCounts { preemptions: 1, ..Default::default() },
            KvCounts { unfit: 2, ..Default::default() },
        ] {
            let why = kv_refusal(zero, after).unwrap();
            assert!(why.starts_with("mixed: pooled KV preempted/unfit "), "{why}");
            assert!(why.ends_with("give more --kv-cache-gb"), "{why}");
        }
    }
}
