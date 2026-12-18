//! Decode throughput with and without a grammar, through the server's hooks.
//!
//! ```text
//! tools/gpu --exclusive ./target/release/structbench models/qwen4-35b-a3b [--streams 1,4] [--decode 256] [--repeat 2]
//! ```
//!
//! For each stream count, the same chat requests (thinking off, greedy, the
//! scheduler's default speculation) run three ways:
//!
//! * `none` — no grammar: the default path;
//! * `any` — a grammar that allows any text (`start: /(?s:.*)/`): the output is
//!   token-for-token the `none` output, so the difference is the grammar
//!   machinery alone (helper thread, mask, mask application);
//! * `schema` — a `json_schema` the requests are asked for (a long list of
//!   objects), so the output is JSON and differs from `none`.
//!
//! Every request decodes exactly `--decode` tokens (`min_tokens`); decode
//! tok/s counts the tokens generated after the last prompt is prefilled, over
//! the wall time from then to idle.  Also reports the draft acceptance.  With
//! `TENYAK_DEBUG=grammar-trace` each constrained request logs how long sampling
//! spent getting its masks.

use std::path::Path;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Instant;

use serde_json::json;
use tenyak_engine::checkkit;
use tenyak_engine::scheduler::{RequestHooks, Scheduler, SPEC_MAX_K, SPEC_MAX_ROWS};
use tenyak_model::ModelConfig;
use tenyak_serve::generate::{GenEvent, GenerateRequest, ServeHooks};
use tenyak_serve::grammar::{build_lark, Grammars, Spec, ToolChoice};
use tenyak_serve::sampler::SamplingParams;
use tenyak_serve::stop::StopSpec;
use tenyak_serve::worker::WorkerStats;
use tenyak_tokenizer::vocab::{
    CONTENT_INVOKE_TOOL_JSON, CONTENT_INVOKE_TOOL_TEXT, CONTENT_TEXT, CONTENT_THINKING,
    CONTENT_TOOL_ERROR, END_MESSAGE, MESSAGE_MODEL,
};
use tenyak_tokenizer::{ChatFormat, ChatOptions, Message};

const MAX_LEN: usize = 4096;
const ROW_BUDGET: usize = 2048;

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    let dir = Path::new(args.get(1).map(String::as_str).unwrap_or("models/qwen4-35b-a3b"));
    let mut streams = vec![1usize, 4];
    let mut decode = 256usize;
    let mut repeat = 2usize;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--streams" => streams = args[i + 1].split(',').map(|x| x.parse().expect("--streams")).collect(),
            "--decode" => decode = args[i + 1].parse().expect("--decode"),
            "--repeat" => repeat = args[i + 1].parse().expect("--repeat"),
            a => panic!("unknown argument {a}"),
        }
        i += 2;
    }
    let slots = *streams.iter().max().unwrap();
    let tok = Arc::new(ModelConfig::from_dir(dir).expect("config").load_tokenizer(dir).expect("tokenizer"));
    let mut engine =
        checkkit::build(checkkit::options(dir, ROW_BUDGET, slots, MAX_LEN, slots.max(SPEC_MAX_K + 1).max(SPEC_MAX_ROWS))).expect("engine");
    let dflash = engine.enable_planned_dflash().expect("dflash");
    let vocab = engine.unpadded_vocab_size();
    let fmt = tok.chat_format();
    let im_end = tok
        .special_token_id(fmt.end_of_turn_token())
        .expect("end-of-turn special token");
    let mut stop_tokens = vec![engine.eos(), im_end];
    stop_tokens.extend(tok.special_token_id("<|endoftext|>"));
    let grammars = Grammars::new(tok.clone(), vocab, im_end);
    let _ = grammars.compile("start: \"x\"").expect("tables");

    let topics = ["birds of Europe", "programming languages", "chemical elements", "world capitals"];
    let prompt = |k: usize| -> Vec<u32> {
        let text = format!(
            "List forty {} with a one-sentence description of each, as JSON: {{\"items\": [{{\"name\": ..., \"description\": ...}}, ...]}}.",
            topics[k % topics.len()]
        );
        let m = Message::from_value(&json!({"role": "user", "content": text})).expect("message");
        let mut o = ChatOptions::new();
        o.add_generation_prompt = true;
        o.enable_thinking = Some(false);
        tok.apply_chat_template(&[m], &o).expect("template")
    };
    let schema = json!({
        "type": "object",
        "properties": {"items": {"type": "array", "minItems": 40, "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "description": {"type": "string"}},
            "required": ["name", "description"], "additionalProperties": false}}},
        "required": ["items"], "additionalProperties": false
    });
    let any = match fmt {
        ChatFormat::Qwen4 | ChatFormat::Qwen3 => "start: /(?s:.*)/\n".to_string(),
        ChatFormat::Inkling2 => format!(
            "FREE: /(?s:.*)/\n\
             block: {MESSAGE_MODEL} FREE? ({CONTENT_THINKING} | {CONTENT_TEXT} | {CONTENT_TOOL_ERROR} | {CONTENT_INVOKE_TOOL_TEXT} | {CONTENT_INVOKE_TOOL_JSON}) FREE {END_MESSAGE}\n\
             start: block*\n"
        ),
    };
    let json_lark = build_lark(
        fmt,
        &Spec { json: Some(schema), tools: Vec::new(), choice: ToolChoice::Auto, parallel: true },
        None,
        false, // the prompts above have thinking off
    )
    .expect("grammar")
    .expect("a grammar");

    let stats = Arc::new(WorkerStats::new(MAX_LEN));
    let mut eng = Some(engine);
    println!("{} ({}), {decode} tokens a stream", dir.display(), if dflash { "DFlash2" } else { "MTP" });
    println!("{:>7} {:>7} {:>10} {:>9} {:>10}", "streams", "grammar", "decode t/s", "accepted", "identical");
    for &n in &streams {
        let mut ref_tokens: Option<Vec<Vec<u32>>> = None;
        for rep in 0..repeat {
            for (name, lark) in [("none", None), ("any", Some(&any)), ("schema", Some(&json_lark))] {
                let mut sc = Scheduler::new(eng.take().unwrap(), ROW_BUDGET, ROW_BUDGET).expect("scheduler");
                let mut rxs: Vec<Receiver<GenEvent>> = Vec::new();
                for k in 0..n {
                    let (tx, rx) = channel();
                    let p = prompt(k);
                    let req = GenerateRequest {
                        tokens: p.clone(),
                        cache_points: Vec::new(),
                        prompt_tokens: p.len(),
                        images: Vec::new(),
                        image_token_id: None,
                        max_new_tokens: decode,
                        n: 1,
                        min_tokens: decode,
                        sampling: SamplingParams::greedy(),
                        seed: None,
                        stops: StopSpec::default(),
                        stop_tokens: stop_tokens.clone(),
                        chat_stream: true,
                        starts_in_reasoning: false,
                        parse_tools: false,
                        grammar: None,
                        events: tx,
                        arrived: Instant::now(),
                        logprobs: None,
                        prompt_logprobs: None,
                        logprobs_mode: Default::default(),
                        logit_bias: Vec::new(),
                    };
                    let m = lark.map(|l| grammars.compile(l).expect("compile"));
                    let hooks = ServeHooks::new(tok.clone(), &req, stats.clone(), Arc::default())
                        .with_grammar(m);
                    let hooks: Box<dyn RequestHooks> = Box::new(hooks);
                    sc.submit_with(p, decode, Vec::new(), None, Vec::new(), Some(hooks)).expect("submit");
                    rxs.push(rx);
                }
                // prefill everything, then time the decode
                let mut t0 = None;
                let mut gen0 = 0usize;
                let mut gen = 0usize;
                while !sc.is_idle() {
                    let r = sc.step().expect("step");
                    gen += r.emitted.len();
                    if t0.is_none() && r.prefilling == 0 && r.decoding == n {
                        t0 = Some(Instant::now());
                        gen0 = gen;
                    }
                }
                let secs = t0.map(|t| t.elapsed().as_secs_f64()).unwrap_or(f64::NAN);
                let counts = sc.spec_counts();
                eng = Some(sc.into_engine());
                let outs: Vec<Vec<u32>> = rxs
                    .iter()
                    .map(|rx| loop {
                        if let GenEvent::Done { token_ids, .. } = rx.recv().expect("events") {
                            break token_ids;
                        }
                    })
                    .collect();
                let identical = match (name, &ref_tokens) {
                    ("none", _) => {
                        ref_tokens = Some(outs.clone());
                        "-".to_string()
                    }
                    ("any", Some(r)) => (r == &outs).to_string(),
                    _ => "-".to_string(),
                };
                let tps = (gen - gen0) as f64 / secs;
                let acc = if counts.draft_tokens > 0 { counts.accepted as f64 / counts.draft_tokens as f64 } else { 0.0 };
                println!(
                    "{n:>7} {name:>7} {tps:>10.1} {:>8.0}% {identical:>10}{}",
                    acc * 100.0,
                    if rep + 1 < repeat { "  (warm-up)" } else { "" }
                );
            }
        }
    }
}
