//! Constrained decoding under speculation: token-identical to plain decoding.
//!
//! ```text
//! tools/gpu ./target/release/structcheck models/qwen4-35b-a3b                          # MTP
//! tools/gpu ./target/release/structcheck models/qwen4-35b-a3b --drafter dflash2 --drafter-dir models/dflash2   # DFlash2
//! ```
//!
//! Four chat requests with grammars go through the scheduler with the
//! server's own hooks (`ServeHooks`: sampler, stop handling, grammar), all
//! four at once on four slots, so both multi-sequence and (once the others
//! have ended) single-sequence speculative steps run.  They start together
//! because a request admitted later prefills in the same forward as the
//! others' decode rows, and on the real checkpoint a forward that size does
//! not compute a row exactly as a small one does (`schedcheck` makes the same
//! point); then plain and speculative runs would differ for a reason that has
//! nothing to do with the grammar.  The requests: a `json_schema` (nested
//! object, enum, array) greedy and sampled with a seed, a forced tool call
//! (`tool_choice: required`, two tools), and `json_object` after a reasoning
//! block.  Every
//! request's tokens with speculation on (the drafter's default, and MTP
//! k = 3) must equal its tokens with speculation off, and every output must
//! parse (JSON, or tool calls of an offered tool); a request with thinking off
//! must come back with no reasoning.
//!
//! Negative control: the same speculative run with each verify's rows all
//! masked from the grammar state at the start of the step (the hooks see a
//! step's tokens only when the next step starts) — the bug a per-step mask
//! would be.  Its output must differ from plain decoding; with speculation
//! off the same wrapper changes nothing.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Value};
use tenyak_engine::checkkit;
use tenyak_engine::scheduler::{FinishReason, RequestHooks, Scheduler, SPEC_MAX_K, SPEC_MAX_ROWS};
use tenyak_model::ModelConfig;
use tenyak_serve::generate::{GenEvent, GenerateRequest, ServeHooks};
use tenyak_serve::grammar::{build_lark, Grammars, Spec, ToolChoice, ToolDef, ToolTokens};
use tenyak_serve::sampler::SamplingParams;
use tenyak_serve::stop::StopSpec;
use tenyak_serve::worker::WorkerStats;
use tenyak_tokenizer::{ChatFormat, ChatOptions, Message, ReasoningEffort, Tokenizer};

const SLOTS: usize = 4;
const MAX_LEN: usize = 4096;
const ROW_BUDGET: usize = 512;
const PREFILL_CHUNK: usize = 512;

struct Case {
    name: &'static str,
    prompt: Vec<u32>,
    thinking: bool,
    spec: Spec,
    sampling: SamplingParams,
    seed: Option<u64>,
    max_new: usize,
}

/// Delays every `on_token` to the start of the next step (a stop token is
/// passed on at once, so a request still ends where it should): within a
/// speculative verify, every row is then sampled against the grammar (and
/// penalty) state of the step's start.  With one token a step it changes
/// nothing.
struct StaleMask {
    inner: ServeHooks,
    stops: Vec<u32>,
    step: Arc<AtomicU64>,
    seen_step: u64,
    held: Vec<u32>,
    stopped: bool,
}

impl StaleMask {
    fn flush(&mut self) {
        for t in std::mem::take(&mut self.held) {
            if !self.stopped && self.inner.on_token(t) {
                self.stopped = true;
            }
        }
    }
}

impl RequestHooks for StaleMask {
    fn sample(&mut self, row: &mut [f32]) -> u32 {
        let now = self.step.load(Ordering::Relaxed);
        if now != self.seen_step {
            self.flush();
            self.seen_step = now;
        }
        self.inner.sample(row)
    }
    fn on_token(&mut self, token: u32) -> bool {
        self.held.push(token);
        if self.stops.contains(&token) {
            self.flush();
        }
        self.stopped
    }
    fn on_finish(&mut self, tokens: &[u32], reason: FinishReason) {
        self.flush();
        self.inner.on_finish(tokens, reason)
    }
    fn on_admit(&mut self, cached: usize) {
        self.inner.on_admit(cached)
    }
    fn on_spec(&mut self, drafted: usize, accepted: usize) {
        self.inner.on_spec(drafted, accepted)
    }
}

struct Out {
    tokens: Vec<u32>,
    content: String,
    reasoning: String,
}

fn chat(tok: &Tokenizer, text: &str, tools: Option<&[Value]>, thinking: bool) -> Vec<u32> {
    let m = Message::from_value(&json!({"role": "user", "content": text})).expect("message");
    let mut o = ChatOptions::new();
    o.add_generation_prompt = true;
    o.tools = tools.map(|t| t.to_vec());
    if thinking {
        o.reasoning_effort = Some(ReasoningEffort::Low);
    } else {
        o.enable_thinking = Some(false);
    }
    tok.apply_chat_template(&[m], &o).expect("chat template")
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 2 {
        eprintln!("usage: structcheck <model-dir>");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let tok = Arc::new(ModelConfig::from_dir(dir).expect("config").load_tokenizer(dir).expect("tokenizer"));

    let t0 = Instant::now();
    let mut engine = checkkit::build(checkkit::options(dir, ROW_BUDGET, SLOTS, MAX_LEN, SLOTS.max(SPEC_MAX_K + 1).max(SPEC_MAX_ROWS)))
        .expect("engine");
    let _dflash = engine.enable_planned_dflash().expect("dflash");
    let caps = engine.drafter_caps();
    let drafter = caps.name;
    if caps.max_k == 0 {
        println!("structcheck: the checkpoint has no speculative drafter and `--drafter dflash2` was not given; nothing to check");
        std::process::exit(1);
    }
    let vocab = engine.unpadded_vocab_size();
    let fmt = tok.chat_format();
    let im_end = tok
        .special_token_id(fmt.end_of_turn_token())
        .expect("end-of-turn special token");
    let mut stop_tokens = vec![engine.eos(), im_end];
    stop_tokens.extend(tok.special_token_id("<|endoftext|>"));
    eprintln!("engine up in {:.1}s ({drafter})", t0.elapsed().as_secs_f64());

    // ---- the requests -------------------------------------------------------
    let person = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer", "minimum": 0, "maximum": 150},
            "occupation": {"enum": ["pirate", "sailor", "merchant", "cartographer"]},
            "skills": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4},
            "ship": {"type": "object", "properties": {"name": {"type": "string"}, "guns": {"type": "integer"}},
                     "required": ["name", "guns"], "additionalProperties": false}
        },
        "required": ["name", "age", "occupation", "skills", "ship"],
        "additionalProperties": false
    });
    let tools_json = vec![
        json!({"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                "required": ["city", "unit"], "additionalProperties": false}}}),
        json!({"type": "function", "function": {"name": "get_time", "description": "Local time in a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}),
    ];
    let tools: Vec<ToolDef> = tools_json.iter().map(|t| ToolDef::from_value(t).expect("tool")).collect();
    let schema = |s: Value| Spec { json: Some(s), tools: Vec::new(), choice: ToolChoice::Auto, parallel: true };
    let sampled = SamplingParams { temperature: 0.8, top_k: 20, top_p: 0.95, ..Default::default() };
    let cases = [
        Case {
            name: "json_schema, greedy",
            prompt: chat(&tok, "Invent a pirate character and describe them.", None, false),
            thinking: false,
            spec: schema(person.clone()),
            sampling: SamplingParams::greedy(),
            seed: None,
            max_new: 200,
        },
        Case {
            name: "json_schema, sampled (seed 7)",
            prompt: chat(&tok, "Describe a sailor from an old sea shanty.", None, false),
            thinking: false,
            spec: schema(person),
            sampling: sampled,
            seed: Some(7),
            max_new: 200,
        },
        Case {
            name: "tool_choice required, two tools",
            prompt: chat(&tok, "What's the weather in Paris and in Tokyo right now, in celsius?", Some(&tools_json), false),
            thinking: false,
            spec: Spec { json: None, tools, choice: ToolChoice::Required, parallel: true },
            sampling: SamplingParams::greedy(),
            seed: None,
            max_new: 200,
        },
        Case {
            name: "json_object after reasoning",
            prompt: chat(&tok, "Give the first five prime numbers as a JSON object with the key \"primes\".", None, true),
            thinking: true,
            spec: schema(json!({"type": "object"})),
            sampling: SamplingParams::greedy(),
            seed: None,
            max_new: 1200,
        },
    ];

    let grammars = Grammars::new(tok.clone(), vocab, im_end);
    let tool_tokens = match fmt {
        ChatFormat::Qwen4 => {
            let (open_name, close_name) = fmt.tool_delimiters();
            Some(ToolTokens {
                open: tok.special_token_id(open_name).expect("tool open"),
                close: tok.special_token_id(close_name).expect("tool close"),
            })
        }
        ChatFormat::Inkling2 | ChatFormat::Qwen3 => None,
    };
    let larks: Vec<String> = cases
        .iter()
        .map(|c| build_lark(fmt, &c.spec, tool_tokens, c.thinking).expect("grammar").expect("a grammar"))
        .collect();

    // ---- one run of all four ------------------------------------------------
    let stats = Arc::new(WorkerStats::new(MAX_LEN));
    let mut eng = Some(engine);
    let mut run = |k: usize, stale: bool| -> (Vec<Out>, (u64, u64, u64)) {
        let mut sc = Scheduler::new(eng.take().unwrap(), ROW_BUDGET, PREFILL_CHUNK).expect("scheduler");
        sc.set_speculative(k);
        let step = Arc::new(AtomicU64::new(0));
        let mut rxs: Vec<Receiver<GenEvent>> = Vec::new();
        for (c, lark) in cases.iter().zip(&larks) {
            let (tx, rx) = channel();
            let req = GenerateRequest {
                tokens: c.prompt.clone(),
                cache_points: Vec::new(),
                prompt_tokens: c.prompt.len(),
                images: Vec::new(),
                image_token_id: None,
                max_new_tokens: c.max_new,
                n: 1,
                min_tokens: 0,
                sampling: c.sampling,
                seed: c.seed,
                stops: StopSpec::default(),
                stop_tokens: stop_tokens.clone(),
                chat_stream: true,
                starts_in_reasoning: c.thinking && fmt.opens_thinking_in_prompt(),
                parse_tools: true,
                grammar: None,
                events: tx,
                arrived: Instant::now(),
                logprobs: None,
                prompt_logprobs: None,
                logprobs_mode: Default::default(),
                logit_bias: Vec::new(),
            };
            let m = grammars.compile(lark).expect("compile");
            let hooks = ServeHooks::new(tok.clone(), &req, stats.clone(), Arc::default())
                .with_grammar(Some(m));
            let hooks: Box<dyn RequestHooks> = if stale {
                Box::new(StaleMask { inner: hooks, stops: stop_tokens.clone(), step: step.clone(), seen_step: 0, held: Vec::new(), stopped: false })
            } else {
                Box::new(hooks)
            };
            sc.submit_with(req.tokens.clone(), c.max_new, Vec::new(), None, Vec::new(), Some(hooks)).expect("submit");
            rxs.push(rx);
        }
        while !sc.is_idle() {
            step.fetch_add(1, Ordering::Relaxed);
            sc.step().expect("step");
        }
        let counts = sc.spec_counts();
        let outs = rxs
            .iter()
            .map(|rx| loop {
                match rx.recv().expect("events") {
                    GenEvent::Done { token_ids, content, reasoning, .. } => {
                        break Out { tokens: token_ids, content, reasoning };
                    }
                    GenEvent::Failed { message } => panic!("request failed: {message}"),
                    GenEvent::Token { .. } | GenEvent::Prompt { .. } => {}
                }
            })
            .collect();
        eng = Some(sc.into_engine());
        (outs, (counts.drafts, counts.draft_tokens, counts.accepted))
    };

    let mut fails = 0usize;
    let mut check = |name: &str, ok: bool, detail: String| {
        println!("{} {name}: {detail}", if ok { "ok  " } else { "FAIL" });
        fails += !ok as usize;
    };

    let t = Instant::now();
    let (plain, c0) = run(0, false);
    eprintln!("plain run {:.1}s", t.elapsed().as_secs_f64());
    check("plain run makes no drafts", c0 == (0, 0, 0), format!("{c0:?}"));
    for (c, o) in cases.iter().zip(&plain) {
        let valid = if c.spec.json.is_some() {
            serde_json::from_str::<Value>(o.content.trim()).map(|v| v.is_object()).unwrap_or(false)
        } else {
            // When the template opened/closed `<think></think>`, the parser wants it back.
            let mut ids = Vec::new();
            if fmt.opens_thinking_in_prompt() {
                let (open, close) = fmt.reasoning_delimiters();
                ids.push(tok.special_token_id(open).expect("reasoning open"));
                ids.push(tok.special_token_id(close).expect("reasoning close"));
            }
            ids.extend(&o.tokens);
            match tok.parse_assistant_response_ids(&ids) {
                Ok(p) => !p.tool_calls.is_empty()
                    && p.tool_calls.iter().all(|tc| tc.name == "get_weather" || tc.name == "get_time"),
                Err(_) => false,
            }
        };
        let ended = o.tokens.last() == Some(&im_end);
        // a thinking-off request has no reasoning (#97: Inkling's effort-0 prompt
        // alone does not stop it, so its grammar admits no thinking message)
        let reasoned = c.thinking || !o.reasoning.is_empty();
        check(
            &format!("plain, {}: output valid{} and ended by {}", c.name, if c.thinking { "" } else { ", no reasoning" }, fmt.end_of_turn_token()),
            valid && ended && (c.thinking || o.reasoning.is_empty()),
            format!(
                "{} tokens{}: {:?}",
                o.tokens.len(),
                if reasoned { format!(", {} chars of reasoning", o.reasoning.len()) } else { String::new() },
                if c.spec.json.is_some() { o.content.clone() } else { tok.decode(&o.tokens) }
            ),
        );
    }

    let mut modes: Vec<(String, usize)> = vec![(format!("{drafter} (default k)"), checkkit::spec_k().max(1))];
    if caps.needs_post_sync {
        modes.push(("MTP k=3".into(), 3));
    }
    for (name, k) in &modes {
        let t = Instant::now();
        let (spec, counts) = run(*k, false);
        eprintln!("{name} run {:.1}s", t.elapsed().as_secs_f64());
        let same: Vec<bool> = spec.iter().zip(&plain).map(|(a, b)| a.tokens == b.tokens).collect();
        check(
            &format!("{name}: every request token-identical to plain decoding under its grammar"),
            same.iter().all(|&s| s),
            format!("identical {same:?}"),
        );
        check(
            &format!("{name}: drafts verified, some accepted, some rejected"),
            counts.1 > 0 && counts.2 > 0 && counts.2 < counts.1,
            format!("{} proposals, {} draft tokens, {} accepted", counts.0, counts.1, counts.2),
        );
        for ((c, a), b) in cases.iter().zip(&spec).zip(&plain) {
            if a.tokens != b.tokens {
                let n = a.tokens.iter().zip(&b.tokens).take_while(|(x, y)| x == y).count();
                println!("    {}: first difference at token {n}: spec {:?} plain {:?}", c.name, &a.tokens[n.min(a.tokens.len())..(n + 4).min(a.tokens.len())], &b.tokens[n.min(b.tokens.len())..(n + 4).min(b.tokens.len())]);
            }
        }
    }

    // ---- negative control -----------------------------------------------------
    let (bad, counts) = run(modes[0].1, true);
    let differ = bad.iter().zip(&plain).filter(|(a, b)| a.tokens != b.tokens).count();
    check(
        "CONTROL: rows of a verify masked from the step's starting state differ from plain decoding",
        differ > 0 && counts.2 > 0,
        format!("{differ} of {} requests differ ({} drafts accepted)", bad.len(), counts.2),
    );
    let (calm, _) = run(0, true);
    let same = calm.iter().zip(&plain).all(|(a, b)| a.tokens == b.tokens);
    check(
        "CONTROL: the same hooks without speculation (one token a step) change nothing",
        same,
        format!("identical {same}"),
    );

    if fails > 0 {
        println!("structcheck: FAIL ({fails})");
        std::process::exit(1);
    }
    println!("structcheck: PASS ({drafter})");
}
