//! Logprobs through the scheduler with the server's own hooks (`ServeHooks`).
//!
//! ```text
//! ./target/release/logprobcheck tools/oracle/tiny-model-mtp --tokenizer tools/oracle/tiny-qwen4-tokenizer \
//!     --golden tools/oracle/goldens/tiny-bf16
//! tools/gpu ./target/release/logprobcheck models/qwen4-35b-a3b --golden refdata/oracle/real-bf16
//! tools/gpu ./target/release/logprobcheck models/inkling-2-mini \
//!     --golden refdata/oracle/inkling2/real-fp32-w4a4 --ink-floor refdata/oracle/inkling2/real-bf16-w4a4
//! tools/gpu ./target/release/logprobcheck models/qwen4-35b-a3b --spec-only --drafter dflash2 --drafter-dir models/dflash2
//! tools/gpu --exclusive ./target/release/logprobcheck models/qwen4-35b-a3b --bench 2048,8192
//! ```
//!
//! * **Prompt logprobs vs the engine's own logits** (each golden prompt): the
//!   prompt is prefilled through the scheduler in 64-row calls with prompt
//!   logprobs on; the reference is the same calls run directly with every
//!   row's logits returned.  First `Engine::logits_of_rows` is checked to give
//!   bit-identical logits to the forward's own rows (all rows, and every other
//!   row, so the head GEMM runs at other sizes); then every prompt position's
//!   logprob, rank and top-5 must match an f64 log-softmax of the reference
//!   row to 1e-5 (the f32 `exp` is good to 2.5e-7 relative, the sums to 4e-8,
//!   and |logprob| < 40, so f32 rounding of the result is below 4e-6).
//!   Control: the same comparison one row off fails.
//! * **vs Hugging Face**: the same logprobs against `log_softmax` of the
//!   golden's HF logits.  Per position `|Δ logprob| <= 2 max_v |Δ logit|` of
//!   that row (+1e-5) — exact, since a log-softmax moves by at most the
//!   largest logit change plus the log-sum-exp's, itself at most that — and
//!   over all positions within twice forwardcheck's logit drift bound
//!   (`0.02 · sqrt(1 + layers) · max|logit|`).  Mean |Δ| and top-1 agreement
//!   are reported.  On Qwen4 `--golden` holds `forward_seq*.safetensors`
//!   (missing cases are skipped; an explicit directory with no case fails).
//! * **Inkling2**: `--golden` (the fp32-w4a4 oracle) and `--ink-floor` (the
//!   bf16-w4a4 empirical floor) must be given together, and each must hold
//!   `forward.safetensors` (missing is a FAIL, never a skip).  `fp32` is the
//!   HF target and `bf16` the floor, as in forwardcheck: the aggregate logit
//!   bound is `1.5·max|fp32 − bf16| + 0.02·max|fp32|` and the logprob bound is
//!   twice it.  The engine's head returns f32 while the prompt hooks get bf16
//!   rounded once, so the reference is the direct forward at the scheduler's
//!   row shapes (including the last chunk's T−1 predicting rows), rounded once
//!   through `tenyak_engine::bf16::{f32_to_bf16, bf16_to_f32}`.  `--ink-floor`
//!   is a usage error on Qwen4.
//! * **Prefix cache**: a request with prompt logprobs submitted after one
//!   whose prompt it extends is admitted as a miss and its prompt and sampled
//!   logprobs are bit-identical to the same request on a fresh cache;
//!   `max_tokens 0` returns them with no token.  Control: letting it take the
//!   hit (`Scheduler::set_prompt_logits_hits`) leaves rows without logprobs.
//! * **Speculation** (the checkpoint's MTP head, or DFlash2 with
//!   `--drafter dflash2`): four requests started together — greedy with 20
//!   alternatives, sampled with a seed, whole-row sampling with penalties and
//!   a `logit_bias` (one token banned), greedy with a repetition penalty —
//!   give bit-identical tokens and logprobs (value, rank, alternatives) with
//!   speculation off, on (default k) and at MTP k = 3.  The banned token never
//!   appears.  Control: the plain run in `processed` mode gives the same
//!   tokens and different logprobs.
//! * `--bench LENS`: what prompt logprobs cost a cold prefill, and sampled
//!   logprobs a decode step.

use std::path::Path;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Instant;

use serde_json::json;
use tenyak_engine::checkkit;
use tenyak_engine::bf16::{bf16_to_f32, f32_to_bf16};
use tenyak_engine::golden::Golden;
use tenyak_engine::prefix::PrefixConfig;
use tenyak_engine::scheduler::{RequestHooks, Scheduler, SPEC_MAX_K, SPEC_MAX_ROWS};
use tenyak_engine::Engine;
use tenyak_serve::generate::{GenEvent, GenerateRequest, ServeHooks};
use tenyak_serve::logprobs::{LogprobsMode, TokenLogprob};
use tenyak_serve::sampler::SamplingParams;
use tenyak_serve::worker::WorkerStats;
use tenyak_model::{ArchConfig, ModelConfig};
use tenyak_tokenizer::{ChatOptions, Message, Tokenizer};

const SLOTS: usize = 4;
const MAX_LEN: usize = 4096;
const ROW_BUDGET: usize = 512;
/// Rows per prefill call in the prompt-logprob checks, and the logits rows
/// the engine keeps (so the reference forward can return every row).
const CHUNK: usize = 64;

#[derive(Clone, Debug, Default)]
struct Run {
    tokens: Vec<u32>,
    logprobs: Vec<TokenLogprob>,
    prompt: Option<Vec<Option<TokenLogprob>>>,
    cached: usize,
}

fn drain(rx: &Receiver<GenEvent>) -> Run {
    let mut prompt = None;
    loop {
        match rx.recv().expect("events") {
            GenEvent::Prompt { logprobs } => prompt = Some(logprobs),
            GenEvent::Done { token_ids, logprobs, cached_tokens, .. } => {
                return Run { tokens: token_ids, logprobs, prompt, cached: cached_tokens }
            }
            GenEvent::Failed { message } => panic!("request failed: {message}"),
            GenEvent::Token { .. } => {}
        }
    }
}

#[derive(Clone)]
struct Ask {
    tokens: Vec<u32>,
    max_new: usize,
    sampling: SamplingParams,
    seed: Option<u64>,
    logprobs: Option<usize>,
    prompt_logprobs: Option<usize>,
    mode: LogprobsMode,
    bias: Vec<(u32, f32)>,
}

impl Ask {
    fn new(tokens: Vec<u32>, max_new: usize) -> Self {
        Ask {
            tokens,
            max_new,
            sampling: SamplingParams::greedy(),
            seed: None,
            logprobs: None,
            prompt_logprobs: None,
            mode: LogprobsMode::Raw,
            bias: Vec::new(),
        }
    }
}

struct Ctx {
    tok: Arc<Tokenizer>,
    stats: Arc<WorkerStats>,
    stop_tokens: Vec<u32>,
}

impl Ctx {
    fn submit(&self, sc: &mut Scheduler, a: &Ask) -> Receiver<GenEvent> {
        let (tx, rx) = channel();
        let mut req = GenerateRequest::basic(a.tokens.clone(), a.max_new, a.sampling, tx);
        req.seed = a.seed;
        req.stop_tokens = self.stop_tokens.clone();
        req.logprobs = a.logprobs;
        req.prompt_logprobs = a.prompt_logprobs;
        req.logprobs_mode = a.mode;
        req.logit_bias = a.bias.clone();
        let hooks = ServeHooks::new(self.tok.clone(), &req, self.stats.clone(), Arc::default());
        let hooks: Box<dyn RequestHooks> = Box::new(hooks);
        sc.submit_with(a.tokens.clone(), a.max_new, Vec::new(), None, Vec::new(), Some(hooks)).expect("submit");
        rx
    }

    /// Submit all, step to idle, collect.
    fn run(&self, sc: &mut Scheduler, asks: &[Ask]) -> Vec<Run> {
        let rxs: Vec<_> = asks.iter().map(|a| self.submit(sc, a)).collect();
        while !sc.is_idle() {
            sc.step().expect("step");
        }
        rxs.iter().map(drain).collect()
    }
}

fn same_lp(a: &TokenLogprob, b: &TokenLogprob) -> bool {
    a.token == b.token
        && a.logprob.to_bits() == b.logprob.to_bits()
        && a.rank == b.rank
        && a.top.len() == b.top.len()
        && a.top.iter().zip(&b.top).all(|(x, y)| x.0 == y.0 && x.1.to_bits() == y.1.to_bits())
}

fn same_run(a: &Run, b: &Run) -> bool {
    let p = match (&a.prompt, &b.prompt) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            x.len() == y.len()
                && x.iter().zip(y).all(|(u, v)| match (u, v) {
                    (None, None) => true,
                    (Some(u), Some(v)) => same_lp(u, v),
                    _ => false,
                })
        }
        _ => false,
    };
    p && a.tokens == b.tokens && a.logprobs.len() == b.logprobs.len() && a.logprobs.iter().zip(&b.logprobs).all(|(x, y)| same_lp(x, y))
}

/// f64 log-softmax of `row` at `t`, and `t`'s rank.
fn ref_logprob(row: &[f32], t: usize) -> (f64, usize) {
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = row.iter().map(|&x| (x as f64 - m).exp()).sum();
    let rank = row.iter().filter(|&&x| x > row[t]).count() + 1;
    (row[t] as f64 - m - s.ln(), rank)
}

fn ref_top(row: &[f32], k: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..row.len() as u32).collect();
    idx.sort_by(|&a, &b| row[b as usize].partial_cmp(&row[a as usize]).unwrap().then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

fn chat(tok: &Tokenizer, text: &str) -> Vec<u32> {
    let m = Message::from_value(&json!({"role": "user", "content": text})).expect("message");
    let mut o = ChatOptions::new();
    o.add_generation_prompt = true;
    o.enable_thinking = Some(false);
    tok.apply_chat_template(&[m], &o).expect("chat template")
}

struct Checks {
    fails: usize,
}

impl Checks {
    fn check(&mut self, name: &str, ok: bool, detail: String) {
        println!("{} {name}: {detail}", if ok { "ok  " } else { "FAIL" });
        self.fails += !ok as usize;
    }
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 2 {
        eprintln!("usage: logprobcheck <model-dir> [--tokenizer DIR] [--golden DIR] [--ink-floor DIR] [--spec-only] [--bench LEN,LEN]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let mut tok_dir = dir.to_path_buf();
    let mut golden: Option<std::path::PathBuf> = None;
    let mut ink_floor: Option<std::path::PathBuf> = None;
    let mut spec_only = false;
    let mut bench: Option<Vec<usize>> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--tokenizer" => {
                i += 1;
                tok_dir = args[i].clone().into();
            }
            "--golden" => {
                i += 1;
                golden = Some(args[i].clone().into());
            }
            "--ink-floor" => {
                i += 1;
                ink_floor = Some(args[i].clone().into());
            }
            "--spec-only" => spec_only = true,
            "--bench" => {
                i += 1;
                bench = Some(args[i].split(',').map(|v| v.parse().expect("--bench LEN,LEN")).collect());
            }
            other => panic!("unknown argument {other}"),
        }
        i += 1;
    }
    let cfg = ModelConfig::from_dir(dir).expect("config");
    let inkling = matches!(cfg.arch, ArchConfig::Inkling2Loop(_));
    if inkling {
        if golden.is_some() != ink_floor.is_some() {
            eprintln!("usage: logprobcheck <model-dir>: --golden and --ink-floor must be given together on Inkling2");
            std::process::exit(2);
        }
    } else if ink_floor.is_some() {
        eprintln!("usage: logprobcheck <model-dir>: --ink-floor is only for Inkling2");
        std::process::exit(2);
    }
    let tok = Arc::new(cfg.load_tokenizer(&tok_dir).expect("tokenizer"));
    if let Some(lens) = bench {
        run_bench(dir, &tok_dir, tok, &lens);
        return;
    }

    let t0 = Instant::now();
    let mut engine = checkkit::build(checkkit::options(dir, ROW_BUDGET, SLOTS, MAX_LEN, CHUNK.max(SPEC_MAX_K + 1).max(SPEC_MAX_ROWS))).expect("engine");
    let _dflash = engine.enable_planned_dflash().expect("dflash");
    let vocab = engine.unpadded_vocab_size();
    let n_layers = engine.common_cfg().num_hidden_layers;
    let mut stop_tokens = vec![engine.eos()];
    stop_tokens.extend(tok.special_token_id(tok.chat_format().end_of_turn_token()));
    stop_tokens.extend(tok.special_token_id("<|endoftext|>"));
    eprintln!("engine up in {:.1}s", t0.elapsed().as_secs_f64());
    let cx = Ctx { tok: tok.clone(), stats: Arc::new(WorkerStats::new(MAX_LEN)), stop_tokens };
    let mut c = Checks { fails: 0 };

    // ---- prompt logprobs: the engine's own rows, and HF -----------------------
    if let Some(gdir) = golden.as_ref().filter(|_| !inkling && !spec_only) {
        let mut loaded = 0usize;
        for name in ["forward_seq48", "forward_seq300", "forward_seq301"] {
            let path = gdir.join(format!("{name}.safetensors"));
            if !path.exists() {
                continue;
            }
            loaded += 1;
            let g = Golden::open(&path).expect("golden");
            let ids: Vec<u32> = g.i64s("input_ids").expect("ids").into_iter().map(|v| v as u32).collect();
            let hf = g.f32s("logits").expect("logits");
            let t = ids.len();
            assert_eq!(hf.len(), t * vocab, "{name}: logits shape");

            // the reference: the same 64-row calls, every row's logits
            let slot = engine.new_sequence().expect("slot");
            let mut own = vec![0f32; t * vocab];
            let (mut bits_same, mut bits, mut odd_diff, mut odd_n) = (true, Vec::new(), 0f32, 0usize);
            for s in (0..t).step_by(CHUNK) {
                let e = (s + CHUNK).min(t);
                let n = e - s;
                let rows: Vec<usize> = (0..n).collect();
                let lg = engine.forward_rows_with_images(&ids[s..e], &vec![slot; n], &rows, &[]).expect("forward");
                engine.logits_of_rows(&rows, &mut bits).expect("logits_of_rows");
                bits_same &= bits.iter().zip(&lg).all(|(&b, &x)| f32::from_bits((b as u32) << 16).to_bits() == x.to_bits());
                let odd: Vec<usize> = (1..n).step_by(2).collect();
                engine.logits_of_rows(&odd, &mut bits).expect("logits_of_rows");
                for (j, &r) in odd.iter().enumerate() {
                    for (&b, &x) in bits[j * vocab..(j + 1) * vocab].iter().zip(&lg[r * vocab..(r + 1) * vocab]) {
                        let d = (f32::from_bits((b as u32) << 16) - x).abs();
                        odd_diff = odd_diff.max(d);
                        odd_n += (d > 0.0) as usize;
                    }
                }
                own[s * vocab..e * vocab].copy_from_slice(&lg);
            }
            engine.free_sequence(slot);
            c.check(
                &format!("{name}: logits_of_rows equals the forward's own logits rows, bit for bit"),
                bits_same,
                format!(
                    "{t} rows in {CHUNK}-row calls (every other row alone, a GEMM of another size: \
                     {odd_n} logits differ, by at most {odd_diff:.2e})"
                ),
            );

            // served: the scheduler in 64-row calls, prompt logprobs on
            let mut sc = Scheduler::new(engine, CHUNK, CHUNK).expect("scheduler");
            sc.set_speculative(0);
            let mut ask = Ask::new(ids.clone(), 1);
            ask.prompt_logprobs = Some(5);
            let run = cx.run(&mut sc, &[ask]).remove(0);
            engine = sc.into_engine();
            let plp = run.prompt.expect("prompt logprobs");
            let complete = plp.len() == t && plp[0].is_none() && plp[1..].iter().all(Option::is_some);

            let (mut worst_own, mut worst_shift, mut rank_ok, mut top_ok) = (0f64, 0f64, true, true);
            let (mut worst_hf, mut sum_hf, mut ineq_ok, mut agree) = (0f64, 0f64, true, 0usize);
            let mut worst_dl = 0f64;
            for p in 1..t {
                let Some(Some(lp)) = plp.get(p) else { continue };
                let target = ids[p] as usize;
                let row = &own[(p - 1) * vocab..p * vocab];
                let (want, rank) = ref_logprob(row, target);
                worst_own = worst_own.max((lp.logprob as f64 - want).abs());
                rank_ok &= lp.rank == rank && lp.token == ids[p];
                top_ok &= lp.top.iter().map(|x| x.0).collect::<Vec<_>>() == ref_top(row, 5);
                // control: one row off
                let shifted = &own[p * vocab..(p + 1) * vocab];
                worst_shift = worst_shift.max((lp.logprob as f64 - ref_logprob(shifted, target).0).abs());
                // HF
                let hrow = &hf[(p - 1) * vocab..p * vocab];
                let (hlp, _) = ref_logprob(hrow, target);
                let d = (lp.logprob as f64 - hlp).abs();
                let dl = row.iter().zip(hrow).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) as f64;
                ineq_ok &= d <= 2.0 * dl + 1e-5;
                worst_hf = worst_hf.max(d);
                worst_dl = worst_dl.max(dl);
                sum_hf += d;
                agree += (lp.top[0].0 as usize == ref_top(hrow, 1)[0] as usize) as usize;
            }
            c.check(
                &format!("{name}: prompt logprobs, one per position but the first"),
                complete,
                format!("{} entries for {t} tokens", plp.iter().filter(|x| x.is_some()).count()),
            );
            c.check(
                &format!("{name}: logprob, rank and top-5 of every position equal an f64 log-softmax of the engine's own row"),
                worst_own <= 1e-5 && rank_ok && top_ok,
                format!("max |Δ| {worst_own:.2e} (bound 1e-5), ranks {rank_ok}, top-5 ids {top_ok}"),
            );
            c.check(
                &format!("{name}: CONTROL: the same comparison one row off fails"),
                worst_shift > 1e-3,
                format!("max |Δ| {worst_shift:.3}"),
            );
            let scale = hf.iter().fold(0f32, |m, w| m.max(w.abs())) as f64;
            let drift = if n_layers <= 8 { 0.02 * scale } else { 0.02 * (1.0 + n_layers as f64).sqrt() * scale };
            c.check(
                &format!("{name}: vs HF log_softmax: |Δ logprob| <= 2 max|Δ logit| of its row at every position"),
                ineq_ok,
                format!("max |Δ logit| {worst_dl:.3}"),
            );
            c.check(
                &format!("{name}: vs HF log_softmax: within twice forwardcheck's logit drift bound"),
                worst_hf <= 2.0 * drift,
                format!(
                    "max |Δ logprob| {worst_hf:.4}, mean {:.4} over {} positions, top-1 agrees {agree}/{} \
                     [bound {:.3} = 2 x 0.02 x {} x max|logit| {scale:.2}; strict 2% of max|logit|: {}]",
                    sum_hf / (t - 1) as f64,
                    t - 1,
                    t - 1,
                    2.0 * drift,
                    if n_layers <= 8 { "1".to_string() } else { format!("sqrt({})", 1 + n_layers) },
                    if worst_hf <= 0.02 * scale { "ok" } else { "over" }
                ),
            );
        }
        if loaded == 0 {
            c.check("golden", false, format!("no forward_seq* case in {}", gdir.display()));
        }
    }

    if inkling && !spec_only {
        if let (Some(gdir), Some(fdir)) = (golden.as_ref(), ink_floor.as_ref()) {
            let fpath = gdir.join("forward.safetensors");
            let bpath = fdir.join("forward.safetensors");
            let (fg, bg) = match (Golden::open(&fpath), Golden::open(&bpath)) {
                (Ok(f), Ok(b)) => (Some(f), Some(b)),
                (f, b) => {
                    if let Err(e) = f {
                        c.check("golden", false, format!("forward.safetensors: {e}"));
                    }
                    if let Err(e) = b {
                        c.check("ink floor", false, format!("forward.safetensors: {e}"));
                    }
                    (None, None)
                }
            };
            if let (Some(fg), Some(bg)) = (fg, bg) {
                let f_ids = fg.ints("input_ids").map(|v| v.into_iter().map(|x| x as u32).collect::<Vec<_>>());
                let b_ids = bg.ints("input_ids").map(|v| v.into_iter().map(|x| x as u32).collect::<Vec<_>>());
                let f_logits = fg.f32s("logits");
                let b_logits = bg.f32s("logits");
                match (f_ids, b_ids, f_logits, b_logits) {
                    (Ok(ids), Ok(b_ids), Ok(hf), Ok(floor)) => {
                        let t = ids.len();
                        let same_ids = ids.len() == b_ids.len() && ids == b_ids;
                        let shape_ok = t >= 2 && hf.len() == t * vocab && floor.len() == t * vocab;
                        let finite = hf.iter().all(|x| x.is_finite()) && floor.iter().all(|x| x.is_finite());
                        c.check("forward: golden and floor input_ids", same_ids && t >= 2,
                                format!("{t} tokens, identical: {same_ids} (floor {} tokens)", b_ids.len()));
                        c.check("forward: logits shape and finiteness",
                                shape_ok && finite,
                                format!("{t} x {vocab}: shapes {} {}, finite {finite}",
                                        hf.len() == t * vocab, floor.len() == t * vocab));
                        if same_ids && shape_ok && finite {
                            let name = "forward";
                            // the reference: the direct forward at the scheduler's row shapes,
                            // including the last chunk's T-1 predicting rows, rounded once
                            let mut own = vec![0f32; (t - 1) * vocab];
                            let mut bits_same = true;
                            let mut bit_diffs = 0usize;
                            let mut rows_total = 0usize;
                            let mut direct_ok = true;
                            let slot = engine.new_sequence().expect("slot");
                            for s in (0..t).step_by(CHUNK) {
                                let e = (s + CHUNK).min(t);
                                let n = e - s;
                                let pred_end = e.min(t - 1);
                                if pred_end <= s {
                                    break;
                                }
                                let nrows = pred_end - s;
                                let rows: Vec<usize> = (0..nrows).collect();
                                let lg = engine
                                    .forward_rows_with_images(&ids[s..e], &vec![slot; n], &rows, &[])
                                    .expect("forward");
                                let mut bits = Vec::new();
                                engine.logits_of_rows(&rows, &mut bits).expect("logits_of_rows");
                                rows_total += nrows;
                                if lg.len() != nrows * vocab || bits.len() != nrows * vocab {
                                    direct_ok = false;
                                    bits_same = false;
                                    bit_diffs += lg.len().max(bits.len());
                                    continue;
                                }
                                for (&b, &x) in bits.iter().zip(&lg) {
                                    if b != f32_to_bf16(x) {
                                        bits_same = false;
                                        bit_diffs += 1;
                                    }
                                }
                                for r in 0..nrows {
                                    let dst = &mut own[(s + r) * vocab..(s + r + 1) * vocab];
                                    for (d, &b) in dst.iter_mut().zip(&bits[r * vocab..(r + 1) * vocab]) {
                                        *d = bf16_to_f32(b);
                                    }
                                }
                            }
                            engine.free_sequence(slot);
                            let bits_line = format!(
                                "{name}: logits_of_rows equals the forward's own logits rows, bit for bit"
                            );
                            c.check(
                                &bits_line,
                                direct_ok && bits_same && rows_total == t - 1,
                                format!("{rows_total} rows in {CHUNK}-row calls ({bit_diffs} bits differ)"),
                            );

                            // served: the scheduler in 64-row calls, prompt logprobs on
                            let mut sc = Scheduler::new(engine, CHUNK, CHUNK).expect("scheduler");
                            sc.set_speculative(0);
                            let mut ask = Ask::new(ids.clone(), 1);
                            ask.prompt_logprobs = Some(5);
                            let run = cx.run(&mut sc, &[ask]).remove(0);
                            engine = sc.into_engine();
                            let plp = run.prompt.expect("prompt logprobs");
                            let complete = plp.len() == t && plp[0].is_none() && plp[1..].iter().all(Option::is_some);

                            let (mut worst_own, mut worst_shift, mut rank_ok, mut top_ok) = (0f64, 0f64, true, true);
                            let (mut worst_hf, mut sum_hf, mut ineq_ok, mut agree) = (0f64, 0f64, true, 0usize);
                            let mut worst_dl = 0f64;
                            if direct_ok && bits_same && rows_total == t - 1 {
                                for p in 1..t {
                                    let Some(Some(lp)) = plp.get(p) else { continue };
                                    let target = ids[p] as usize;
                                    let row = &own[(p - 1) * vocab..p * vocab];
                                    let (want, rank) = ref_logprob(row, target);
                                    worst_own = worst_own.max((lp.logprob as f64 - want).abs());
                                    rank_ok &= lp.rank == rank && lp.token == ids[p];
                                    top_ok &= lp.top.iter().map(|x| x.0).collect::<Vec<_>>() == ref_top(row, 5);
                                    // control: one row off (cyclically among the predicting rows)
                                    let shifted_idx = p % (t - 1);
                                    let shifted = &own[shifted_idx * vocab..(shifted_idx + 1) * vocab];
                                    worst_shift = worst_shift.max(
                                        (lp.logprob as f64 - ref_logprob(shifted, target).0).abs(),
                                    );
                                    // HF target: the fp32 oracle
                                    let hrow = &hf[(p - 1) * vocab..p * vocab];
                                    let (hlp, _) = ref_logprob(hrow, target);
                                    let d = (lp.logprob as f64 - hlp).abs();
                                    let dl = row.iter().zip(hrow).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) as f64;
                                    ineq_ok &= d <= 2.0 * dl + 1e-5;
                                    worst_hf = worst_hf.max(d);
                                    worst_dl = worst_dl.max(dl);
                                    sum_hf += d;
                                    agree += (lp.top[0].0 as usize == ref_top(hrow, 1)[0] as usize) as usize;
                                }
                            } else {
                                ineq_ok = false;
                            }
                            c.check(
                                &format!("{name}: prompt logprobs, one per position but the first"),
                                complete,
                                format!("{} entries for {t} tokens", plp.iter().filter(|x| x.is_some()).count()),
                            );
                            c.check(
                                &format!("{name}: logprob, rank and top-5 of every position equal an f64 log-softmax of the engine's own row"),
                                worst_own <= 1e-5 && rank_ok && top_ok,
                                format!("max |Δ| {worst_own:.2e} (bound 1e-5), ranks {rank_ok}, top-5 ids {top_ok}"),
                            );
                            c.check(
                                &format!("{name}: CONTROL: the same comparison one row off fails"),
                                worst_shift > 1e-3,
                                format!("max |Δ| {worst_shift:.3}"),
                            );
                            let scale = hf.iter().fold(0f32, |m, w| m.max(w.abs())) as f64;
                            let logit_floor =
                                hf.iter().zip(&floor).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) as f64;
                            let drift = 1.5 * logit_floor + 0.02 * scale;
                            c.check(
                                &format!("{name}: vs HF log_softmax: |Δ logprob| <= 2 max|Δ logit| of its row at every position"),
                                ineq_ok,
                                format!("max |Δ logit| {worst_dl:.3}"),
                            );
                            c.check(
                                &format!("{name}: vs HF log_softmax: within twice forwardcheck's logit drift bound"),
                                worst_hf <= 2.0 * drift,
                                format!(
                                    "max |Δ logprob| {worst_hf:.4}, mean {:.4} over {} positions, top-1 agrees {agree}/{} \
                                     [bound {:.3} = 2 x (1.5 x floor {logit_floor:.3} + 0.02 x max|logit| {scale:.2}); strict 2% of max|logit|: {}]",
                                    sum_hf / (t - 1) as f64,
                                    t - 1,
                                    t - 1,
                                    2.0 * drift,
                                    if worst_hf <= 0.02 * scale { "ok" } else { "over" }
                                ),
                            );
                        }
                    }
                    (f, b, hf, bl) => {
                        if let Err(e) = f {
                            c.check("forward", false, format!("golden input_ids: {e}"));
                        }
                        if let Err(e) = b {
                            c.check("forward", false, format!("floor input_ids: {e}"));
                        }
                        if let Err(e) = hf {
                            c.check("forward", false, format!("golden logits: {e}"));
                        }
                        if let Err(e) = bl {
                            c.check("forward", false, format!("floor logits: {e}"));
                        }
                    }
                }
            }
        }
    }

    // ---- prefix cache: prompt logprobs never take a hit --------------------------
    if !spec_only {
        // text: a golden prompt may hold image placeholder ids, which end a
        // prefix match
        let y = chat(&tok, &"Count the colours of the rainbow, then name them. ".repeat(6));
        let n = y.len();
        let cfg = PrefixConfig { checkpoints: 2, ..PrefixConfig::default() };
        let mut ask_y = Ask::new(y.clone(), 3);
        ask_y.prompt_logprobs = Some(5);
        ask_y.logprobs = Some(5);
        let mut ask_y0 = ask_y.clone();
        ask_y0.max_new = 0;
        let ask_x = Ask::new(y[..n - 8].to_vec(), 4);

        let fresh = |engine: Engine, allow: bool| {
            let mut sc = Scheduler::new(engine, ROW_BUDGET, CHUNK).expect("scheduler");
            sc.enable_prefix_cache(cfg.clone()).expect("prefix cache");
            if let Some(pc) = sc.prefix_cache_mut() {
                pc.set_log(std::env::var("LOGPROBCHECK_LOG").is_ok());
            }
            sc.set_prompt_logits_hits(allow);
            sc
        };
        let mut sc = fresh(engine, false);
        let cold = cx.run(&mut sc, &[ask_y.clone()]).remove(0);
        engine = sc.into_engine();

        let mut sc = fresh(engine, false);
        let x = cx.run(&mut sc, std::slice::from_ref(&ask_x)).remove(0);
        let warm = cx.run(&mut sc, &[ask_y.clone()]).remove(0);
        let zero = cx.run(&mut sc, &[ask_y0]).remove(0);
        let hits = sc.prefix_cache().map(|p| p.stats().hits).unwrap_or(0);
        engine = sc.into_engine();
        c.check(
            "prefix cache: after a request it extends, a prompt-logprobs request is admitted as a miss",
            warm.cached == 0 && !x.tokens.is_empty(),
            format!("cached {} of {n} (cache hits so far {hits})", warm.cached),
        );
        c.check(
            "prefix cache: its prompt and sampled logprobs and tokens are bit-identical to a fresh cache's",
            same_run(&warm, &cold) && cold.prompt.as_ref().is_some_and(|p| p[1..].iter().all(Option::is_some)),
            format!("{} prompt positions, {} tokens", n - 1, cold.tokens.len()),
        );
        c.check(
            "max_tokens 0: the prompt's logprobs and no token",
            zero.tokens.is_empty() && zero.prompt == cold.prompt,
            format!("{} tokens, prompt logprobs equal {}", zero.tokens.len(), zero.prompt == cold.prompt),
        );
        let mut sc = fresh(engine, true);
        let _ = cx.run(&mut sc, &[ask_x]);
        let hit = cx.run(&mut sc, &[ask_y]).remove(0);
        engine = sc.into_engine();
        let missing = hit.prompt.as_ref().map_or(n, |p| p[1..].iter().filter(|x| x.is_none()).count());
        c.check(
            "CONTROL: allowed to take the hit, it resumes and the reused rows have no logprobs",
            hit.cached > 0 && missing > 0 && !same_run(&hit, &cold),
            format!("cached {}, {missing} positions without logprobs", hit.cached),
        );
    }

    // ---- speculation: logprobs bit-identical to plain decoding ------------------
    engine = run_speculation(&cx, engine, &mut c, spec_only);
    drop(engine);

    if c.fails > 0 {
        println!("logprobcheck: FAIL ({})", c.fails);
        std::process::exit(1);
    }
    println!("logprobcheck: PASS");
}

/// The speculation block (the checkpoint's drafter, or DFlash2 with
/// `--drafter dflash2`), used by the normal run and by `--spec-only`: four
/// requests (greedy with alternatives, sampled with a seed, whole-row sampling
/// with penalties and a `logit_bias`, greedy with a repetition penalty) must
/// give bit-identical tokens and logprobs with speculation off, on (default k)
/// and at MTP k = 3, with drafts > 0 and positive acceptance, and the
/// processed-mode control must differ.  An explicit `--spec-only` without a
/// drafter fails.
fn run_speculation(cx: &Ctx, mut engine: Engine, c: &mut Checks, spec_only: bool) -> Engine {
    let caps = engine.drafter_caps();
    let drafter = caps.name;
    let vocab = engine.unpadded_vocab_size();
    let tok = &cx.tok;
    if caps.max_k == 0 {
        if spec_only {
            c.check("speculation", false,
                    "no speculative drafter and no `--drafter dflash2`: cannot test --spec-only".into());
        } else {
            println!("(no speculative drafter and no `--drafter dflash2`: speculation not checked)");
        }
        return engine;
    }
    // different lengths, so the last one also decodes alone (one-sequence
    // speculative steps; the tiny model's multi-sequence planner drafts
    // nothing)
    let max_new = if vocab < 4096 { 32 } else { 96 };
    let space = tok.encode_ordinary(" the");
    let banned = space[0];
    let boosted = *tok.encode_ordinary(" and").last().expect("a token");
    let mut a1 = Ask::new(chat(tok, "Explain in a few sentences why the sky is blue."), max_new * 2);
    a1.logprobs = Some(20);
    let mut a2 = Ask::new(chat(tok, "Write a short poem about the sea."), max_new);
    a2.sampling = SamplingParams { temperature: 0.7, top_k: 20, top_p: 0.95, ..Default::default() };
    a2.seed = Some(7);
    a2.logprobs = Some(5);
    let mut a3 = Ask::new(chat(tok, "Tell me about the history of the bicycle, the steam engine and the telegraph."), max_new);
    a3.sampling = SamplingParams { temperature: 1.0, presence_penalty: 0.5, ..Default::default() };
    a3.seed = Some(3);
    a3.logprobs = Some(3);
    a3.bias = vec![(banned, -100.0), (boosted, 2.0)];
    let mut a4 = Ask::new(chat(tok, "List the planets of the solar system and one fact about each."), max_new);
    a4.sampling = SamplingParams { repetition_penalty: 1.2, ..SamplingParams::greedy() };
    a4.logprobs = Some(5);
    let asks = [a1, a2, a3, a4];

    let run_all = |engine: Engine, k: usize, mode: LogprobsMode| -> (Engine, Vec<Run>, (u64, u64)) {
        let mut sc = Scheduler::new(engine, ROW_BUDGET, ROW_BUDGET).expect("scheduler");
        sc.set_speculative(k);
        let asks: Vec<Ask> = asks.iter().cloned().map(|mut a| {
            a.mode = mode;
            a
        }).collect();
        let runs = cx.run(&mut sc, &asks);
        let sc_counts = sc.spec_counts();
        (sc.into_engine(), runs, (sc_counts.draft_tokens, sc_counts.accepted))
    };
    let (e, plain, _) = run_all(engine, 0, LogprobsMode::Raw);
    engine = e;
    let lens: Vec<usize> = plain.iter().map(|r| r.tokens.len()).collect();
    c.check(
        "plain: one logprobs entry per token, with the alternatives asked for",
        plain.len() == asks.len() && plain.iter().zip([20, 5, 3, 5]).all(|(r, k)| {
            !r.tokens.is_empty() && r.logprobs.len() == r.tokens.len() && r.logprobs.iter().all(|l| l.top.len() == k)
        }),
        format!("tokens {lens:?}"),
    );
    let g = &plain[0];
    c.check(
        "plain, greedy: every token is its row's top-1 (rank 1, logprob = top[0])",
        !g.tokens.is_empty() && g.logprobs.iter().zip(&g.tokens).all(|(l, &t)| l.rank == 1 && l.top[0].0 == t && l.top[0].1.to_bits() == l.logprob.to_bits()),
        format!("{} tokens", g.tokens.len()),
    );
    c.check(
        "plain: logit_bias -100 bans the token",
        !plain[2].tokens.is_empty() && !plain[2].tokens.contains(&banned),
        format!("token {banned} ({:?}) appears {} times; +2 on {boosted} appears {} times",
            tok.decode(&[banned]), plain[2].tokens.iter().filter(|&&t| t == banned).count(),
            plain[2].tokens.iter().filter(|&&t| t == boosted).count()),
    );
    let mut modes: Vec<(String, usize)> = vec![(format!("{drafter} (default k)"), checkkit::spec_k().max(1))];
    if caps.needs_post_sync {
        modes.push(("MTP k=3".into(), 3));
    }
    for (name, k) in &modes {
        let (e, spec, (drafts, accepted)) = run_all(engine, *k, LogprobsMode::Raw);
        engine = e;
        let same: Vec<bool> = spec.iter().zip(&plain).map(|(a, b)| same_run(a, b)).collect();
        c.check(
            &format!("{name}: tokens and logprobs bit-identical to plain decoding"),
            same.len() == asks.len() && same.iter().all(|&s| s) && drafts > 0 && (accepted > 0 || vocab < 4096),
            format!("identical {same:?}; {drafts} draft tokens, {accepted} accepted"),
        );
    }
    let (e, processed, _) = run_all(engine, 0, LogprobsMode::Processed);
    engine = e;
    let tokens_same = processed.len() == asks.len()
        && processed.iter().zip(&plain).all(|(a, b)| a.tokens == b.tokens && !a.tokens.is_empty());
    let lp_differ = processed.len() == asks.len()
        && !same_run(&processed[1], &plain[1]) && !same_run(&processed[2], &plain[2]);
    c.check(
        "CONTROL: processed mode samples the same tokens, and its logprobs (temperature 0.7, bias, penalties) differ",
        tokens_same && lp_differ,
        format!("tokens identical {tokens_same}, logprobs differ {lp_differ}"),
    );
    let banned_lp = processed[2].logprobs.iter().all(|l| l.top.iter().all(|&(t, x)| t != banned || x == f32::NEG_INFINITY));
    c.check("processed mode: a banned token's logprob is -inf", banned_lp, String::new());
    engine
}

/// What prompt logprobs cost a cold prefill (one request, prefix cache off,
/// the server's default chunking), and sampled logprobs a decode step.
fn run_bench(dir: &Path, tok_dir: &Path, tok: Arc<Tokenizer>, lens: &[usize]) {
    let max = lens.iter().copied().max().unwrap_or(2048);
    let row_budget = 2048usize.min(max);
    let engine = checkkit::build(checkkit::options(dir, row_budget, 1, max + 256, SPEC_MAX_K + 1)).expect("engine");
    let mut stop_tokens = vec![engine.eos()];
    stop_tokens.extend(tok.special_token_id(tok.chat_format().end_of_turn_token()));
    // the essay in this model's ids (`essay.txt` re-tokenized for a
    // non-Qwen4 tokenizer, #53)
    let essay: Vec<u32> = tenyak_engine::benchprompt::PromptLoader::with_tokenizer(dir, tok_dir)
        .and_then(|l| l.load("refdata/prompts/essay.ids"))
        .unwrap_or_default();
    let prompt = |n: usize| -> Vec<u32> {
        let src = if essay.is_empty() { (0..1000u32).collect() } else { essay.clone() };
        src.iter().cycle().take(n).copied().collect()
    };
    let cx = Ctx { tok, stats: Arc::new(WorkerStats::new(max + 256)), stop_tokens };
    let mut sc = Scheduler::new(engine, row_budget, row_budget).expect("scheduler");
    let time = |sc: &mut Scheduler, a: &Ask| -> f64 {
        let t = Instant::now();
        let _ = cx.run(sc, std::slice::from_ref(a));
        t.elapsed().as_secs_f64() * 1e3
    };
    // warm the weights and every call shape once
    let mut w = Ask::new(prompt(max), 1);
    w.prompt_logprobs = Some(20);
    let _ = time(&mut sc, &w);
    println!("prefill (one request, {row_budget}-row calls, prefix cache off; best of 2):");
    for &n in lens {
        let mut row = Vec::new();
        for k in [None, Some(1), Some(20)] {
            let mut a = Ask::new(prompt(n), 1);
            a.prompt_logprobs = k;
            let ms = (0..2).map(|_| time(&mut sc, &a)).fold(f64::INFINITY, f64::min);
            row.push(ms);
        }
        println!(
            "  {n:>6} tokens: plain {:.0} ms; prompt_logprobs 1: {:.0} ms (+{:.0} ms, {:.0} us/token); 20: {:.0} ms (+{:.0} ms)",
            row[0], row[1], row[1] - row[0], (row[1] - row[0]) * 1e3 / n as f64, row[2], row[2] - row[0]
        );
    }
    println!("decode (512-token prompt, 256 greedy tokens, default speculation; best of 2):");
    for k in [None, Some(0), Some(20)] {
        let mut a = Ask::new(prompt(512), 257);
        a.logprobs = k;
        a.max_new = 257;
        let mut best = f64::INFINITY;
        for _ in 0..2 {
            let rx = cx.submit(&mut sc, &a);
            let mut t_first = None;
            while !sc.is_idle() {
                let r = sc.step().expect("step");
                if t_first.is_none() && !r.emitted.is_empty() {
                    t_first = Some(Instant::now());
                }
            }
            let run = drain(&rx);
            let ms = t_first.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3) / (run.tokens.len().max(2) - 1) as f64;
            best = best.min(ms);
        }
        println!("  logprobs {:<8} {best:.2} ms/token", k.map_or("off".to_string(), |k| format!("top {k}")));
    }
}
