//! Single-request generation speed through the scheduler, the path a server
//! takes: prefill a prompt, generate `--decode` tokens greedily, report the
//! decode rate and what speculative decoding did.
//!
//! ```text
//! ./target/release/schedbench models/qwen4-35b-a3b --prompt refdata/prompts/prompt-16k.txt --len 8192 --decode 128
//! ./target/release/schedbench ... --spec-k 0          # plain decoding
//! ```
//!
//! `--prompt` is a file of token ids, one per line.  The request runs
//! `--repeat` times (default 2) on one engine; pass 1 warms the weights from
//! disk, so only a later pass is a fair measurement.

use std::path::Path;
use std::time::Instant;

use tenyak_engine::checkkit;
use tenyak_engine::scheduler::SPEC_MAX_K;
use tenyak_engine::Scheduler;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 2 {
        eprintln!("usage: schedbench <model-dir> --prompt FILE [--len N] [--decode N] [--repeat N] [--budget N]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let file = arg(&args, "--prompt").expect("--prompt FILE");
    // in this model's ids (`tenyak_engine::benchprompt`, issue #53)
    let mut prompt: Vec<u32> = tenyak_engine::benchprompt::PromptLoader::new(dir).expect("prompt loader").must(&file);
    if let Some(n) = arg(&args, "--len").and_then(|v| v.parse::<usize>().ok()) {
        prompt.truncate(n);
    }
    let decode: usize = arg(&args, "--decode").and_then(|v| v.parse().ok()).unwrap_or(128);
    let repeat: usize = arg(&args, "--repeat").and_then(|v| v.parse().ok()).unwrap_or(2);
    let budget: usize = arg(&args, "--budget").and_then(|v| v.parse().ok()).unwrap_or(8192);
    let max_len = prompt.len() + decode + 16;

    let mut engine = checkkit::build(checkkit::options(dir, budget, 1, max_len, SPEC_MAX_K + 1)).expect("engine");
    engine.enable_planned_dflash().expect("dflash");
    let mut sched = Scheduler::new(engine, budget, budget).expect("scheduler");
    println!(
        "prompt {} tokens, decode {decode}, speculative k={}",
        prompt.len(),
        sched.speculative()
    );
    let mut first: Option<Vec<u32>> = None;
    for pass in 1..=repeat {
        let (s0, a0) = sched.spec_stats();
        let t0 = Instant::now();
        let id = sched.submit(prompt.clone(), decode);
        let mut t_first = None;
        let mut steps = 0usize;
        let mut emitted = 0usize;
        while !sched.is_idle() {
            let r = sched.step().expect("step");
            if !r.emitted.is_empty() {
                if t_first.is_none() {
                    t_first = Some(Instant::now());
                    emitted += r.emitted.len() - 1;
                } else {
                    steps += 1;
                    emitted += r.emitted.len();
                }
            }
        }
        let t_end = Instant::now();
        let out = sched.take_finished().into_iter().find(|(i, _)| *i == id).map(|(_, v)| v).unwrap();
        let tf = t_first.unwrap();
        let ttft = (tf - t0).as_secs_f64();
        let dec = (t_end - tf).as_secs_f64();
        let (s1, a1) = sched.spec_stats();
        println!(
            "pass {pass}: prefill+first token {:.1} ms, decode {} tokens in {:.1} ms = {:.2} ms/token over {steps} steps; speculative steps {} accepted {} ({:.3}/step)",
            ttft * 1e3,
            emitted,
            dec * 1e3,
            dec * 1e3 / emitted.max(1) as f64,
            s1 - s0,
            a1 - a0,
            (a1 - a0) as f64 / (s1 - s0).max(1) as f64
        );
        match &first {
            None => first = Some(out),
            Some(f) if *f != out => println!("  note: pass {pass} output differs from pass 1"),
            _ => {}
        }
    }
    if let (Some(f), Some(p)) = (&first, arg(&args, "--save")) {
        std::fs::write(&p, f.iter().map(|t| t.to_string()).collect::<Vec<_>>().join("\n")).unwrap();
    }
    if let (Some(f), Some(p)) = (&first, arg(&args, "--cmp")) {
        let r: Vec<u32> = std::fs::read_to_string(&p).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        let n = r.len().min(f.len());
        match (0..n).find(|&i| r[i] != f[i]) {
            None => println!("identical to {p} over {n} tokens"),
            Some(i) => println!("DIFFERS from {p} at token {i} of {n}: {} vs {}", f[i], r[i]),
        }
    }
    if let Some(f) = first {
        let head: Vec<String> = f.iter().take(16).map(|t| t.to_string()).collect();
        println!("output head: {}", head.join(" "));
    }
}
