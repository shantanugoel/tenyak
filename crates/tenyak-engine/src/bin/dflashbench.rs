//! DFlash2 speculative decoding on the engine directly (no scheduler): greedy
//! generation with the drafter, tokens per step, ms/token, and the step's
//! time split.  The scheduler path (`schedbench` with `TENYAK_DFLASH`) is the
//! one to quote; this one is for drafter experiments.
//!
//! ```text
//! dflashbench <model> --dflash models/dflash2 --prompt FILE [--len N] [--gen G]
//!             [--block B] [--cols C] [--plain | --mtp K | --probe --ref F]
//!             [--save OUT] [--cmp OUT]
//! ```
//! `--plain` times plain decoding (`DF_GAPS=1` also lists near-tied tokens),
//! `--mtp K` the MTP head instead of DFlash2, `--probe` teacher-forces a
//! `dflashdump` reference and reports per-anchor acceptance.  `--save` /
//! `--cmp` compare the generated tokens with another run's; `DF_HOOKS=1` loads
//! the drafter (its trunk hooks run) even for `--plain` / `--mtp`.

use std::path::Path;

use tenyak_engine::Engine;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn argmax(r: &[f32]) -> u32 {
    let mut b = 0usize;
    for i in 1..r.len() {
        if r[i] > r[b] {
            b = i;
        }
    }
    b as u32
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let model = Path::new(&args[1]);
    let ddir = arg(&args, "--dflash").unwrap_or_else(|| "models/dflash2".into());
    let mut prompt: Vec<u32> = std::fs::read_to_string(arg(&args, "--prompt").expect("--prompt"))
        .expect("prompt")
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    if let Some(n) = arg(&args, "--len") {
        prompt.truncate(n.parse().unwrap());
    }
    let gen: usize = arg(&args, "--gen").map(|v| v.parse().unwrap()).unwrap_or(256);
    let block: usize = arg(&args, "--block").map(|v| v.parse().unwrap()).unwrap_or(5);
    let plain = args.iter().any(|a| a == "--plain");
    let mtp_k: usize = arg(&args, "--mtp").map(|v| v.parse().unwrap()).unwrap_or(0);
    let reference: Option<Vec<u32>> = arg(&args, "--ref").map(|p| {
        let b = std::fs::read(p).expect("ref");
        let nl = b.iter().position(|&c| c == b'\n').unwrap();
        let hdr = std::str::from_utf8(&b[..nl]).unwrap();
        let num = |k: &str| -> usize {
            let i = hdr.find(k).unwrap() + k.len();
            hdr[i..].split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap()
        };
        let (pl, nt) = (num("\"prompt_len\":"), num("\"n_tokens\":"));
        let toks: Vec<u32> = (0..nt).map(|i| u32::from_le_bytes(b[nl + 1 + 4 * i..nl + 5 + 4 * i].try_into().unwrap())).collect();
        assert_eq!(pl, prompt.len(), "--ref prompt length differs");
        toks[pl..].to_vec()
    });

    let chunk = 8192;
    let mut e = Engine::new(model, chunk, 1, prompt.len() + gen + 16, 8).expect("engine");
    let cols: usize = arg(&args, "--cols").map(|v| v.parse().unwrap()).unwrap_or(e.unpadded_vocab_size());
    if mtp_k == 0 && (!plain || std::env::var("DF_HOOKS").is_ok()) {
        e.enable_dflash(Path::new(&ddir), block).expect("dflash");
    }
    if mtp_k > 0 && e.mtp().is_none() {
        eprintln!(
            "--mtp {mtp_k} needs the MTP head, but it was not built: TENYAK_DFLASH is set, so \
             Engine::new skipped it. Set TENYAK_MTP=1 to build it for this A/B."
        );
        std::process::exit(2);
    }
    let slot = e.new_sequence().unwrap();
    let mut logits = Vec::new();
    let t0 = std::time::Instant::now();
    let chunks: Vec<&[u32]> = prompt.chunks(chunk).collect();
    let v = e.unpadded_vocab_size();
    for (i, c) in chunks.iter().enumerate() {
        logits = e.forward(slot, c).unwrap();
        if mtp_k > 0 {
            let next = if i + 1 < chunks.len() { chunks[i + 1][0] } else { argmax(&logits[logits.len() - v..]) };
            e.mtp_sync(slot, c, next).unwrap();
        }
    }
    let mut tok = argmax(&logits[logits.len() - v..]);
    eprintln!("prefill {} in {:.2} s", prompt.len(), t0.elapsed().as_secs_f64());
    while e.store().warming() || !e.store().all_resident() {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }

    if args.iter().any(|a| a == "--probe") {
        // teacher-force the reference continuation; draft at every anchor
        let r = reference.clone().expect("--probe needs --ref");
        let nb = block - 1;
        let mut hist = vec![0usize; nb + 1];
        let mut n = 0usize;
        let mut j = 0usize;
        while j + nb < r.len() && j < gen {
            let d = e.dflash_draft(slot, r[j], cols).unwrap();
            let mut a = 0;
            while a < nb && d[a] == r[j + 1 + a] {
                a += 1;
            }
            hist[a] += 1;
            n += 1;
            if std::env::var("DF_PROBE_ALL").is_ok() || j < 3 {
                println!("anchor {}: draft {:?} target {:?}", prompt.len() + j, d, &r[j + 1..j + 1 + nb]);
            }
            e.forward(slot, &[r[j]]).unwrap();
            j += 1;
        }
        let alpha: Vec<String> = (0..nb)
            .map(|k| {
                let ge: usize = hist[k..].iter().sum();
                let gt: usize = hist[k + 1..].iter().sum();
                format!("{:.2}", gt as f64 / ge.max(1) as f64)
            })
            .collect();
        let mean: f64 = hist.iter().enumerate().map(|(a, c)| (a * c) as f64).sum::<f64>() / n as f64;
        println!("probe {n} anchors: mean accept {mean:.3}, alpha {}", alpha.join(" "));
        return;
    }
    let gap = |r: &[f32]| -> f32 {
        let (mut a, mut b) = (f32::MIN, f32::MIN);
        for &x in r { if x > a { b = a; a = x; } else if x > b { b = x; } }
        a - b
    };
    let mut gaps = vec![gap(&logits[logits.len() - v..])];
    let mut out = vec![tok];
    let mut steps = 0usize;
    let mut timed_steps = 0usize;
    let mut timed_tokens = 0usize;
    let mut t_timed = std::time::Duration::ZERO;
    let warm = 8;
    while out.len() < gen {
        let ts = std::time::Instant::now();
        let n = if plain {
            let l = e.forward(slot, &[tok]).unwrap();
            tok = argmax(&l[l.len() - v..]);
            gaps.push(gap(&l[l.len() - v..]));
            out.push(tok);
            1
        } else if mtp_k > 0 {
            let st = e.speculative_step_with(slot, tok, mtp_k, cols, |_, row| { gaps.push(gap(row)); (argmax(row), false) }).unwrap();
            tok = *st.tokens.last().unwrap();
            out.extend_from_slice(&st.tokens);
            st.tokens.len()
        } else {
            let st = e.dflash_step_with(slot, tok, usize::MAX, cols, |_, row| { gaps.push(gap(row)); (argmax(row), false) }).unwrap();
            tok = *st.tokens.last().unwrap();
            out.extend_from_slice(&st.tokens);
            st.tokens.len()
        };
        steps += 1;
        if steps == warm {
            e.reset_spec_timing();
        }
        if steps > warm {
            t_timed += ts.elapsed();
            timed_steps += 1;
            timed_tokens += n;
        }
    }
    let al = (out.len() - 1) as f64 / steps as f64;
    let ms_tok = t_timed.as_secs_f64() * 1e3 / timed_tokens.max(1) as f64;
    let ms_step = t_timed.as_secs_f64() * 1e3 / timed_steps.max(1) as f64;
    println!(
        "{} block {block}: {} tokens in {steps} steps, AL {al:.3}; timed {timed_steps} steps: {ms_step:.2} ms/step, {ms_tok:.2} ms/token",
        if plain { "plain" } else if mtp_k > 0 { "mtp" } else { "dflash" },
        out.len() - 1
    );
    if let Some(t) = e.spec_timing() {
        let n = t.steps.max(1) as f64;
        println!(
            "per step: draft {:.2} ms, verify {:.2} ms, rollback {:.2} ms ({} rollbacks), sync {:.2} ms",
            t.draft_s * 1e3 / n, t.verify_s * 1e3 / n, t.rollback_s * 1e3 / n, t.rollbacks, t.sync_s * 1e3 / n
        );
    }
    if let Some(p) = arg(&args, "--save") {
        std::fs::write(&p, out.iter().map(|t| t.to_string()).collect::<Vec<_>>().join("\n")).unwrap();
    }
    if let Some(p) = arg(&args, "--cmp") {
        let r: Vec<u32> = std::fs::read_to_string(p).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        let n = r.len().min(out.len());
        match (0..n).find(|&i| r[i] != out[i]) {
            None => println!("identical to --cmp over {n} tokens"),
            Some(i) => println!("DIFFERS from --cmp at token {i} of {n}: {} vs {} (our top-2 gap there {:?})", out[i], r[i], gaps.get(i)),
        }
    }
    if plain && std::env::var("DF_GAPS").is_ok() {
        for (i, g) in gaps.iter().enumerate() {
            if *g < 0.25 { println!("near-tie at token {i}: top-2 gap {g}"); }
        }
    }
    if let Some(r) = reference {
        let n = r.len().min(out.len());
        let first_diff = (0..n).find(|&i| r[i] != out[i]);
        match first_diff {
            None => println!("matches the plain greedy reference over {n} tokens"),
            Some(i) => println!("DIFFERS from the plain greedy reference at token {i} of {n}: {} vs {}", out[i], r[i]),
        }
    }
}
