//! Per-token cost of the sampler on a row as wide as the real model's.
//!
//!   ./target/release/samplerbench [--vocab 248320] [--reps 200]
//!
//! Reports microseconds per call for every path, next to the naive
//! "sort the whole row" reference the sampler exists to avoid.  Nothing here
//! touches the GPU.

use std::time::Instant;

use tenyak_serve::sampler::{
    apply_penalties, argmax, inverse_cdf, nucleus_len, select_top_k_into, Sampler, SamplingParams,
    TokenHistory,
};

fn row(n: usize, seed: u64) -> Vec<f32> {
    // xorshift64* spread over +-10: a flat-ish row, the pessimistic case for
    // every path (a real model's row is far more peaked).
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / 16_777_216.0 - 0.5) * 20.0
        })
        .collect()
}

fn time<F: FnMut() -> u64>(reps: usize, mut f: F) -> f64 {
    // one warm-up call so the scratch buffers are allocated before timing
    f();
    let t = Instant::now();
    let mut acc = 0u64;
    for _ in 0..reps {
        acc = acc.wrapping_add(f());
    }
    std::hint::black_box(acc);
    t.elapsed().as_secs_f64() * 1e6 / reps as f64
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let mut vocab = 248_320usize;
    let mut reps = 200usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--vocab" => {
                vocab = args[i + 1].parse().expect("vocab");
                i += 2;
            }
            "--reps" => {
                reps = args[i + 1].parse().expect("reps");
                i += 2;
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
    }

    let base = row(vocab, 0x243F_6A88_85A3_08D3);
    let mut work = base.clone();
    let mut sampler = Sampler::new(SamplingParams::greedy(), Some(1));

    println!("row width {vocab}, {reps} reps, best-effort single-thread timing");
    println!();
    println!("{:<46} {:>10}", "path", "us/call");

    let us = time(reps, || {
        work.copy_from_slice(&base);
        argmax(&work) as u64
    });
    println!("{:<46} {:>10.1}", "argmax (greedy)", us);

    let us = time(reps, || {
        work.copy_from_slice(&base);
        sampler.sample_row(&work) as u64
    });
    println!("{:<46} {:>10.1}", "Sampler greedy", us);

    for k in [50usize, 200, 1024] {
        let mut s = Sampler::new(
            SamplingParams {
                temperature: 1.0,
                top_k: k,
                ..Default::default()
            },
            Some(1),
        );
        let us = time(reps, || {
            work.copy_from_slice(&base);
            s.sample_row(&work) as u64
        });
        println!("{:<46} {:>10.1}", format!("Sampler top_k={k}, top_p=1"), us);
    }

    let mut s = Sampler::new(SamplingParams::default(), Some(1));
    let us = time(reps, || {
        work.copy_from_slice(&base);
        s.sample_row(&work) as u64
    });
    println!("{:<46} {:>10.1}", "Sampler top_k=0, top_p=1 (full softmax)", us);

    for p in [0.9f32, 0.5] {
        let mut s = Sampler::new(
            SamplingParams {
                top_p: p,
                ..Default::default()
            },
            Some(1),
        );
        let us = time(reps, || {
            work.copy_from_slice(&base);
            s.sample_row(&work) as u64
        });
        println!(
            "{:<46} {:>10.1}",
            format!("Sampler top_k=0, top_p={p} (histogram nucleus)"),
            us
        );
    }

    // A peaked row, which is what a real model's logits look like: the same
    // paths, but the histogram's boundary bin is small.
    let peaked: Vec<f32> = base.iter().map(|&x| x * 3.0 + 12.0).collect();
    let mut s = Sampler::new(
        SamplingParams {
            top_p: 0.9,
            ..Default::default()
        },
        Some(1),
    );
    let us = time(reps, || s.sample_row(&peaked) as u64);
    println!("{:<46} {:>10.1}", "Sampler top_k=0, top_p=0.9 (peaked row)", us);

    // min_p without top_k: the candidates above the threshold are gathered
    // and sorted, so the cost follows how many there are
    for (label, row) in [("flat", &base), ("peaked", &peaked)] {
        for mp in [0.05f32, 0.1] {
            let mut s = Sampler::new(SamplingParams { min_p: mp, ..Default::default() }, Some(1));
            let us = time(reps, || {
                work.copy_from_slice(row);
                s.sample_row(&work) as u64
            });
            println!("{:<46} {:>10.1}", format!("Sampler top_k=0, min_p={mp} ({label} row)"), us);
        }
    }
    // min_p with top_k = 20 (the model card's setting): bounded path
    let mut s = Sampler::new(SamplingParams { min_p: 0.05, top_k: 20, top_p: 0.95, ..Default::default() }, Some(1));
    let us = time(reps, || {
        work.copy_from_slice(&peaked);
        s.sample_row(&work) as u64
    });
    println!("{:<46} {:>10.1}", "Sampler top_k=20, top_p=0.95, min_p=0.05 (peaked)", us);

    // Penalties on a realistic history: 4096 distinct tokens.
    let history = TokenHistory::with_tokens(&(0..4096u32).map(|t| t * 7 % vocab as u32).collect::<Vec<_>>());
    let params = SamplingParams {
        repetition_penalty: 1.1,
        presence_penalty: 0.2,
        frequency_penalty: 0.1,
        ..Default::default()
    };
    let us = time(reps, || {
        work.copy_from_slice(&base);
        apply_penalties(&mut work, &history, &params);
        0
    });
    println!("{:<46} {:>10.1}", "apply_penalties, 4096 distinct tokens", us);

    // The reference the sampler avoids: sort the whole row.
    let us = time(reps / 8 + 1, || {
        let mut v: Vec<(f32, u32)> = base
            .iter()
            .enumerate()
            .map(|(i, &x)| (x, i as u32))
            .collect();
        v.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        v[0].1 as u64
    });
    println!("{:<46} {:>10.1}", "REFERENCE: full sort of (logit, index)", us);

    // The bounded path's building blocks, to show where its time goes.
    let mut heap = Vec::new();
    let mut out = Vec::new();
    let us = time(reps, || {
        select_top_k_into(&base, 50, &mut heap, &mut out);
        out[0].0 as u64
    });
    println!("{:<46} {:>10.1}", "  select_top_k(k=50) alone", us);
    let probs: Vec<f32> = out.iter().map(|&(_, x)| (x - out[0].1).exp()).collect();
    let us = time(reps * 100, || nucleus_len(&probs, 0.9) as u64);
    println!("{:<46} {:>10.1}", "  nucleus_len(50 probs) alone", us);
    let us = time(reps * 100, || inverse_cdf(&out, 0.5) as u64);
    println!("{:<46} {:>10.1}", "  inverse_cdf(50 probs) alone", us);

    // The memcpy every path pays to hand the row over (the scheduler owns the
    // logits buffer, so the sampler works in place and this is not paid there;
    // it is here only so the numbers above can be read as "row copy + path").
    let us = time(reps, || {
        work.copy_from_slice(&base);
        0
    });
    println!("{:<46} {:>10.1}", "  (row copy, included in the lines above)", us);
}
